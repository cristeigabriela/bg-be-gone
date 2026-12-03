"""A Segment document's Result, written down for the worker to render.

The window owns the document (segment_document); NumPy is only the
worker's. A recipe is what passes between them: the rows Result is the
union of, and every shape they are made of, as immutable crop files and
the ids that combine and cut them. It fits in one JSON line however large
the photo is.

segment_render evaluates a recipe in tiles. The document's own scalar
``result()`` must give the same alpha at every pixel: compile_recipe writes
down exactly what it reads, in the order it reads it.

Plain Python, like segment_document: the window writes recipes, the worker reads them.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Union

import segment_paint as paint
from segment_document import (
    WHOLE_PHOTO,
    Alpha,
    Crop,
    Document,
    Row,
    SegmentDocumentError,
)
from segment_geometry import HitMask
from segment_paint import Coverage, Stroke

# A crop's place in the photo, as (x, y, width, height).
Box = tuple[int, int, int, int]


class RecipeError(SegmentDocumentError):
    """Base for a recipe that can't be read or can't be evaluated."""


class RecipeFormatError(RecipeError):
    def __init__(self, reason: str) -> None:
        super().__init__(f"malformed recipe: {reason}")
        self.reason = reason


class UnknownShapeError(RecipeError):
    def __init__(self, ident: int) -> None:
        super().__init__(f"recipe names shape {ident} but doesn't define it")
        self.ident = ident


class ShapeCycleError(RecipeError):
    def __init__(self, ident: int) -> None:
        super().__init__(f"shape {ident} is made, at some depth, from itself")
        self.ident = ident


class CropKind(Enum):
    """What a crop file holds, which also names its suffix."""

    # One bit a pixel, rows of (width + 7) // 8 bytes, as HitMask packs them.
    HIT = "bits"
    # One alpha byte a pixel, row by row, as Alpha holds them.
    ALPHA = "alpha8"


@dataclass(frozen=True)
class Asset:
    """An immutable crop file, and the box in the photo it covers."""

    path: str
    box: Box

    def to_json(self) -> dict[str, Any]:
        return {"path": self.path, "box": list(self.box)}

    @classmethod
    def from_json(cls, data: Any) -> Asset:
        try:
            x, y, width, height = (int(value) for value in data["box"])
            return cls(str(data["path"]), (x, y, width, height))
        except (KeyError, TypeError, ValueError) as error:
            raise RecipeFormatError(f"bad crop {data!r}") from error


def _optional(asset: Asset | None) -> dict[str, Any] | None:
    return asset.to_json() if asset is not None else None


def _read_optional(data: Any) -> Asset | None:
    return Asset.from_json(data) if data is not None else None


@dataclass(frozen=True)
class Leaf:
    """A row's own shape: its hard mask, and its soft edge, or None to use the hard mask.

    ``cuts`` are the shapes cut out of it, in the order they apply. ``family``
    names a Split's pieces, which fill seams as one (Document.family); None
    for a row on its own.
    """

    hit: Asset
    alpha: Asset | None
    cuts: tuple[int, ...] = ()
    family: int | None = None


@dataclass(frozen=True)
class Patch:
    """An applied compound edit: inside ``region``, ``mask`` and ``alpha`` replace its parts'."""

    region: Asset
    mask: Asset
    alpha: Asset | None


@dataclass(frozen=True)
class Compound:
    """A compound's shape: the union of its included parts, then its edits, then its cuts."""

    parts: tuple[int, ...]
    edits: tuple[Patch, ...] = ()
    cuts: tuple[int, ...] = ()


@dataclass(frozen=True)
class Photo:
    """Whole photo: every pixel of the image, with no file, then its cuts."""

    cuts: tuple[int, ...] = ()


Shape = Union[Leaf, Compound, Photo]


def _shape_json(ident: int, shape: Shape) -> dict[str, Any]:
    entry: dict[str, Any] = {"id": ident, "cuts": list(shape.cuts)}
    if isinstance(shape, Leaf):
        entry["leaf"] = {"hit": shape.hit.to_json(), "alpha": _optional(shape.alpha)}
        if shape.family is not None:
            entry["leaf"]["family"] = shape.family      # only then: other recipes keep digests
    elif isinstance(shape, Compound):
        entry["compound"] = {
            "parts": list(shape.parts),
            "edits": [{"region": edit.region.to_json(), "mask": edit.mask.to_json(),
                       "alpha": _optional(edit.alpha)} for edit in shape.edits],
        }
    else:
        entry["photo"] = {}
    return entry


def _read_shape(entry: Any) -> tuple[int, Shape]:
    try:
        ident = int(entry["id"])
        cuts = tuple(int(cutter) for cutter in entry.get("cuts", ()))
        if "leaf" in entry:
            leaf = entry["leaf"]
            family = leaf.get("family")
            return ident, Leaf(Asset.from_json(leaf["hit"]), _read_optional(leaf["alpha"]), cuts,
                               int(family) if family is not None else None)
        if "compound" in entry:
            compound = entry["compound"]
            edits = tuple(Patch(Asset.from_json(edit["region"]), Asset.from_json(edit["mask"]),
                                _read_optional(edit["alpha"])) for edit in compound["edits"])
            return ident, Compound(tuple(int(part) for part in compound["parts"]), edits, cuts)
        if "photo" in entry:
            return ident, Photo(cuts)
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise RecipeFormatError(f"bad shape {entry!r}") from error
    raise RecipeFormatError(f"shape {entry!r} is neither a leaf, a compound nor the photo")


@dataclass(frozen=True)
class Recipe:
    """Everything a render needs to know about one document's Result.

    ``result`` lists the rows Result is the union of, in the document's
    order; ``shapes`` defines each of them and every shape they are made
    of, by id. ``source_alpha`` is the photo's own transparency, which
    Result can never exceed; None for an opaque photo.
    """

    width: int
    height: int
    shapes: tuple[tuple[int, Shape], ...]
    result: tuple[int, ...]
    source_alpha: Asset | None = None
    _by_id: Mapping[int, Shape] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_by_id", dict(self.shapes))
        if len(self._by_id) != len(self.shapes):
            raise RecipeFormatError("a shape is defined twice")
        self._check()

    def _check(self) -> None:
        """Refuse an id no shape defines, and a shape made from itself."""
        done: set[int] = set()

        def visit(ident: int, path: tuple[int, ...]) -> None:
            if ident in path:
                raise ShapeCycleError(ident)
            if ident in done:
                return
            shape = self.shape(ident)
            inputs = (shape.parts if isinstance(shape, Compound) else ()) + shape.cuts
            for source in inputs:
                visit(source, (*path, ident))
            done.add(ident)

        for ident in (*self.result, *self._by_id):
            visit(ident, ())

    def shape(self, ident: int) -> Shape:
        try:
            return self._by_id[ident]
        except KeyError as error:
            raise UnknownShapeError(ident) from error

    def family(self, ident: int) -> int | None:
        """The family a shape fills seams with (Leaf.family), or None on its own."""
        shape = self.shape(ident)
        return shape.family if isinstance(shape, Leaf) else None

    def alone(self, idents: Iterable[int]) -> Recipe:
        """This recipe with ``idents`` out of their families: as they fill seams once each
        shows a refine of its own (segment_edges.shown)."""
        idents = frozenset(idents)
        shapes = tuple((ident, dataclasses.replace(shape, family=None)
                        if ident in idents and isinstance(shape, Leaf) else shape)
                       for ident, shape in self.shapes)
        return Recipe(self.width, self.height, shapes, self.result, self.source_alpha)

    def to_json(self) -> dict[str, Any]:
        return {"size": [self.width, self.height], "result": list(self.result),
                "shapes": [_shape_json(ident, shape) for ident, shape in self.shapes],
                "source_alpha": _optional(self.source_alpha)}

    @classmethod
    def from_json(cls, data: Any) -> Recipe:
        try:
            width, height = (int(value) for value in data["size"])
            result = tuple(int(ident) for ident in data["result"])
            shapes = tuple(_read_shape(entry) for entry in data["shapes"])
            source_alpha = _read_optional(data.get("source_alpha"))
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise RecipeFormatError("bad size, result or shapes") from error
        return cls(width, height, shapes, result, source_alpha)

    @property
    def digest(self) -> str:
        """A name for exactly this Result: equal recipes, and only they, share it."""
        text = json.dumps(self.to_json(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()


class AssetStore:
    """The crop files recipes name, one per distinct crop, in one image's folder.

    A crop the worker already published (publish_mask) is adopted under its
    own path. Any other one, such as an edit's or a compound's override, is
    written once, named by its content, and opened to be created, never
    rewritten: a reader holding a path never sees it change.
    """

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self._assets: dict[Crop, Asset] = {}

    def adopt(self, crop: Crop, path: str) -> None:
        """Name a crop by the file the worker already wrote it to."""
        self._assets.setdefault(crop, Asset(path, _box(crop)))

    def asset(self, crop: Crop) -> Asset:
        known = self._assets.get(crop)
        if known is not None:
            return known
        kind = CropKind.HIT if isinstance(crop, HitMask) else CropKind.ALPHA
        data = crop.bits if isinstance(crop, HitMask) else crop.pixels
        box = _box(crop)
        name = hashlib.sha256(f"{kind.value}{box}".encode() + data).hexdigest()[:32]
        path = self.folder / f"{name}.{kind.value}"
        try:
            with open(path, "xb") as stream:
                stream.write(data)
        except FileExistsError:
            pass                        # named by its content: the same crop is already there
        asset = Asset(str(path), box)
        self._assets[crop] = asset
        return asset


def _box(crop: Crop) -> Box:
    return crop.x, crop.y, crop.width, crop.height


@dataclass(frozen=True)
class RowIntent:
    """One row's brush intent (segment_paint.Intent) as crop files: hard masks, or None
    for none."""

    ident: int
    inside: Asset | None
    outside: Asset | None
    footprint: Asset | None

    def to_json(self) -> dict[str, Any]:
        return {"id": self.ident, "inside": _optional(self.inside),
                "outside": _optional(self.outside), "footprint": _optional(self.footprint)}

    @classmethod
    def from_json(cls, data: Any) -> RowIntent:
        try:
            return cls(int(data["id"]), _read_optional(data["inside"]),
                       _read_optional(data["outside"]), _read_optional(data["footprint"]))
        except (KeyError, TypeError, ValueError) as error:
            raise RecipeFormatError(f"bad intent {data!r}") from error


def compile_intent(recipe: Recipe, document: Document, assets: AssetStore,
                   strokes_of: Callable[[Row], Sequence[Stroke]],
                   coverage: Coverage) -> tuple[RowIntent, ...]:
    """The brush intent of every row ``recipe`` reads that has strokes, leaf or compound.

    A compound's own strokes are in its edits, as pixels: this is how they
    still reach a refine as strokes.
    """
    found = []
    for ident, _shape in recipe.shapes:
        if ident == WHOLE_PHOTO or ident not in document.rows:
            continue
        strokes = strokes_of(document.row(ident))
        if not strokes:
            continue
        decided = paint.intent(strokes, document.width, document.height, coverage)
        found.append(RowIntent(ident, *(assets.asset(mask) if mask.area else None
                                        for mask in (decided.inside, decided.outside,
                                                     decided.footprint))))
    return tuple(found)


def own_alpha(row: Row) -> Alpha | None:
    """A row's soft edge as the document reads it: the one it was found or edited with."""
    return row.alpha


def compile_recipe(document: Document, assets: AssetStore,
                   alpha_of: Callable[[Row], Alpha | None] = own_alpha) -> Recipe:
    """The recipe for a document's Result: its contributors and every shape they are made of.

    Args:
        document: the document as Result should show it.
        assets: where the crops go, or are already.
        alpha_of: each row's soft edge. Live matting can name a solved
            matte here instead of SAM's feathered edge; the recipe, and so
            its digest, then names that matte's file.

    Returns:
        A recipe with only the shapes Result reads: a hidden row that
        cuts nothing kept is left out.
    """
    contributors = document.contributors()
    cutters: dict[int, list[int]] = {}
    for cut in document.cuts.values():
        cutters.setdefault(cut.base, []).append(cut.cutter)
    shapes: dict[int, Shape] = {}
    pending: list[int] = list(contributors)
    while pending:
        ident = pending.pop()
        if ident in shapes:
            continue
        cuts = tuple(cutters.get(ident, ()))
        pending.extend(cuts)
        shape: Shape
        if ident == WHOLE_PHOTO:
            shape = Photo(cuts)
        elif ident in document.groups:
            group = document.groups[ident]
            edits = tuple(Patch(assets.asset(edit.region), assets.asset(edit.mask),
                                assets.asset(edit.alpha) if edit.alpha is not None else None)
                          for edit in group.edits)
            shape = Compound(group.included, edits, cuts)
            pending.extend(group.included)
        else:
            row = document.row(ident)
            alpha = alpha_of(row)
            shape = Leaf(assets.asset(row.mask),
                         assets.asset(alpha) if alpha is not None else None, cuts,
                         document.family(ident))
        shapes[ident] = shape
    source = document.source_alpha
    return Recipe(document.width, document.height, tuple(sorted(shapes.items())),
                  contributors, assets.asset(source) if source is not None else None)
