"""One open image's Segment objects, and the selection alpha they make.

The document owns what the Objects list shows: rows with stable ids, their
eyes, the cuts between them, and the compounds Combine makes. It answers in
source pixels: which pixels a row covers, and how opaque Result is at one.

Plain Python, no NumPy, like segment_geometry: the window owns it, on the
system Python. segment_history replays commands into copies of it, and
segment_controller resolves the pointer against it.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from functools import cache, cached_property
from pathlib import Path
from typing import Any, Union

from segment_geometry import PRELOADED, Geometry, HitMask

WHOLE_PHOTO = 0
"""The Whole photo row's id: a virtual base covering every pixel, never a canvas target."""

OPAQUE = 255
"""A fully opaque alpha byte."""

NEAR_MATCH_PERCENT = 85
"""An automatic cutter whose IoU with its base is above this is the base again."""

SEAM_WEIGHTS = (3, 29, 64, 29, 3)
"""One axis of the feather a union of hard masks gets where kept objects touch.

A Gaussian of σ 0.8 px, publish_mask's feather, in whole 128ths of a pixel,
so this scalar Result and the worker's tiled one (segment_render) add up
the same integers. The weight at (dx, dy) is the two axes' weights multiplied.
"""
SEAM_REACH = len(SEAM_WEIGHTS) // 2
"""How far, in pixels, the seam feather reads from the pixel it is for."""
SEAM_TOTAL = sum(SEAM_WEIGHTS) ** 2
"""The seam feather's sum over a window of covered pixels: full coverage."""

# Each alpha byte as a coverage, 0 to 1: a row's own value, as _value reads it.
_BYTE_VALUES = tuple(byte / OPAQUE for byte in range(OPAQUE + 1))

# A source pixel as (x, y), and a box as (left, top, right, bottom).
Point = tuple[int, int]
Bounds = tuple[int, int, int, int]
# A box as the worker writes one: (x, y, width, height).
Box = tuple[int, int, int, int]


class Eye(Enum):
    """Whether a row is in the result: an open eye, or a struck one."""

    ON = "on"
    OFF = "off"


class Shape(Enum):
    """Which hard pixels of a row to read."""

    # Its own mask, or a compound's union of parts.
    AS_DRAWN = "as drawn"
    # With the pixels its own cuts take out.
    AFTER_CUTS = "after cuts"


class Touched(Enum):
    """Whether someone has acted on a row, so a Find all rerun keeps it."""

    UNTOUCHED = "untouched"
    WORKED_ON = "worked on"


class Chosen(Enum):
    """How a cutter was picked, which decides the guards it must pass."""

    # The next shape in the stack: skipped if it's the base again or would erase it.
    AUTOMATICALLY = "automatically"
    # Walked to or named in a menu: only refused if the cut can't exist at all.
    BY_HAND = "by hand"


class Refusal(Enum):
    """Why an action can't happen. Each value is plain wording the UI can start from."""

    OBJECT_REMOVED = "Object removed"
    DEPEND_ON_EACH_OTHER = "Objects depend on each other"
    ALREADY_CUT = "Already cut"
    NO_OVERLAP = "Shapes do not overlap"
    NO_SEPARATE_SHAPE = "No separate shape found"
    WOULD_ERASE_REMAINDER = "Would erase the remainder"
    BASE_HIDDEN = "Cut base is hidden"
    NOTHING_TO_CUT = "Nothing to cut here"
    OUTSIDE_PHOTO = "Outside photo"
    TARGET_CHANGED = "Target changed"
    NOTHING_FOUND = "Nothing found"


class Loss(Enum):
    """What an action does to one pixel of Result. The value is its byte in a hatch tile."""

    # Result keeps its alpha there: no hatch.
    NONE = 0
    # A soft edge loses some of its alpha, and keeps the rest.
    THINNED = 1
    # The pixel leaves Result.
    REMOVED = 2


@dataclass(frozen=True)
class Effect:
    """What an action would do to one pixel of Result: its alpha before and after.

    ``kept_by`` names the rows that still keep the pixel at its new alpha,
    though the action takes another row's coverage away there: the badge's
    "still kept by Shirt". Empty where nothing was taken.
    """

    before: int
    after: int
    kept_by: tuple[int, ...] = ()

    @property
    def loss(self) -> Loss:
        if self.before and not self.after:
            return Loss.REMOVED
        return Loss.THINNED if self.after < self.before else Loss.NONE


class SegmentDocumentError(ValueError):
    """Base for every failure a Segment document, its history or its controller raises."""


class ImageSizeError(SegmentDocumentError):
    def __init__(self, width: int, height: int) -> None:
        super().__init__(f"invalid image size {width} x {height}")
        self.width = width
        self.height = height


class AlphaLayoutError(SegmentDocumentError):
    def __init__(self, width: int, height: int, length: int) -> None:
        super().__init__(f"alpha crop of {width} x {height} has {length} bytes")
        self.width = width
        self.height = height
        self.length = length


class CropOutsideImageError(SegmentDocumentError):
    def __init__(self, crop: Crop, width: int, height: int) -> None:
        box = (crop.x, crop.y, crop.width, crop.height)
        super().__init__(f"crop {box} is outside the {width} x {height} image")
        self.box = box


class IdInUseError(SegmentDocumentError):
    def __init__(self, ident: int) -> None:
        super().__init__(f"id {ident} is already in use")
        self.ident = ident


class UnknownObjectError(SegmentDocumentError):
    def __init__(self, ident: int) -> None:
        super().__init__(f"no object {ident}")
        self.ident = ident


class NotACompoundError(SegmentDocumentError):
    def __init__(self, ident: int) -> None:
        super().__init__(f"object {ident} is not a compound")
        self.ident = ident


class CombineError(SegmentDocumentError):
    def __init__(self, members: tuple[int, ...]) -> None:
        super().__init__(f"combine needs two or more distinct kept canvas objects, got {members}")
        self.members = members


class SplitError(SegmentDocumentError):
    def __init__(self, ident: int, pieces: tuple[int, ...]) -> None:
        super().__init__(f"split needs a leaf outside any group and two or more new ids, "
                         f"got {ident} into {pieces}")
        self.ident = ident
        self.pieces = pieces


class UnknownCutError(SegmentDocumentError):
    def __init__(self, base: int, relation: int) -> None:
        super().__init__(f"cut {relation} no longer belongs to object {base}")
        self.base = base
        self.relation = relation


class CutRefusedError(SegmentDocumentError):
    def __init__(self, base: int, cutter: int, refusal: Refusal) -> None:
        super().__init__(f"cannot cut {cutter} from {base}: {refusal.value.lower()}")
        self.base = base
        self.cutter = cutter
        self.refusal = refusal


@dataclass(frozen=True)
class Alpha:
    """A soft edge's crop at (x, y): one byte a pixel, row by row, 0 to OPAQUE."""

    x: int
    y: int
    width: int
    height: int
    pixels: bytes

    def __post_init__(self) -> None:
        object.__setattr__(self, "pixels", bytes(self.pixels))
        if min(self.width, self.height) < 0 or len(self.pixels) != self.width * self.height:
            raise AlphaLayoutError(self.width, self.height, len(self.pixels))

    def at(self, x: int, y: int) -> int:
        col, row = x - self.x, y - self.y
        if 0 <= col < self.width and 0 <= row < self.height:
            return self.pixels[row * self.width + col]
        return 0


Crop = Union[HitMask, Alpha]


class PointSign(Enum):
    """An Edit shape point: ＋ adds the region around it, − takes it away."""

    PLUS = "plus"
    MINUS = "minus"


@dataclass(frozen=True)
class Prompt:
    sign: PointSign
    x: int
    y: int


@dataclass(frozen=True)
class Draft:
    """An object's prompts, which Edit shape replays from its starting mask.

    NOTE: brush strokes' format arrives with the Edit shape binding.
    """

    prompts: tuple[Prompt, ...] = ()
    strokes: tuple[object, ...] = ()
    box: Bounds | None = None


def _box(values: Sequence[int]) -> Box:
    x, y, width, height = (int(value) for value in values)
    return x, y, width, height


@dataclass(frozen=True)
class MaskAsset:
    """One decode's files, as the worker's publish_mask wrote them.

    The files are never rewritten, so an asset names its pixels for good:
    alpha matting keys its solves by it. ``hit`` is the packed hard mask in
    ``hit_box``, ``stride`` bytes a row; ``alpha`` the soft edge in its own
    ``alpha_box``, or None when it has no pixels.
    """

    hit: str
    hit_box: Box
    stride: int
    area: int
    alpha: str | None
    alpha_box: Box

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> MaskAsset:
        hit, alpha = record["hit"], record["alpha"]
        return cls(hit["path"], _box(hit["box"]), int(hit["stride"]), int(hit["area"]),
                   alpha["path"], _box(alpha["box"]))

    def record(self) -> dict[str, Any]:
        """The publish_mask record again, for a request that sends the asset back."""
        return {"hit": {"path": self.hit, "box": list(self.hit_box), "stride": self.stride,
                        "area": self.area},
                "alpha": {"path": self.alpha, "box": list(self.alpha_box)}}


def preload(record: Mapping[str, Any]) -> dict[str, Any]:
    """``record`` with its crops' bytes read in, so building its row reads no file.

    Run off the GTK thread: a find's crops took 50-60 ms to read on it.
    """
    hit = {**record["hit"], PRELOADED: Path(record["hit"]["path"]).read_bytes()}
    alpha = dict(record["alpha"])
    if alpha.get("path"):
        alpha[PRELOADED] = Path(alpha["path"]).read_bytes()
    return {**record, "hit": hit, "alpha": alpha}


@dataclass(frozen=True)
class AcceptedEdge:
    """The refine an object shows at Refined and Finest: its refined edge, and what it read.

    ``alpha`` is a leaf's coverage before its cuts, or a group's edit layer
    over its first ``strokes`` edits' regions. ``strokes`` (k) counts the
    brush strokes (a leaf's) or edits (a group's) the refine read: later ones
    paint on top of it. ``basis`` names the object's own shape then
    (segment_edges.own_basis): the edge shows only while it holds. ``key``
    names everything the edge read (the worker's row key); ``level`` is the
    Edge quality's value it was refined at.

    ``clipped_from`` names the row whose refine this is, clipped to a piece
    by Split; None for the object's own refine. A piece showing a clipped
    edge fills seams with its family, as that row did (Document.family).
    """

    alpha: Alpha
    strokes: int
    basis: str
    key: str
    level: str
    clipped_from: int | None = None


@dataclass(frozen=True)
class Territory:
    """The pixels one piece of a Split keeps of its parent's soft edge: those nearest
    its hard pixels.

    ``mask`` holds them inside ``box`` (left, top, right, bottom), the map
    the split was worked out over. Past the box, each pixel goes with the
    nearest one on its edge, so a piece's territory and its siblings' share
    every pixel of the photo, each exactly once.
    """

    box: Bounds
    mask: HitMask

    def line(self, y: int, limit: int) -> int:
        """Row ``y`` as _line gives it, bits up to x = ``limit`` - 1."""
        left, top, right, bottom = self.box
        bits = _line(self.mask, min(max(y, top), bottom - 1))
        if bits >> left & 1:
            bits |= (1 << left) - 1
        if right < limit and bits >> (right - 1) & 1:
            bits |= ((1 << limit) - 1) & ~((1 << right) - 1)
        return bits & ((1 << limit) - 1)


@dataclass(frozen=True)
class Partition:
    """How a piece of a Split is made from its parent's decode (Row.asset).

    The parents' brush strokes (``strokes``, as Draft holds them) replay on
    the decode first, then each of ``territories`` clips it: a piece split
    again keeps its first territory and adds the next. The piece's own
    strokes go on top. ``family`` is the first parent's id, retired: its
    pieces fill seams as the one object they were (Document.family).
    """

    family: int
    territories: tuple[Territory, ...]
    strokes: tuple[object, ...] = ()

    def line(self, y: int, limit: int) -> int:
        """The pixels of row ``y`` every territory keeps, as Territory.line gives them."""
        bits = (1 << limit) - 1
        for territory in self.territories:
            bits &= territory.line(y, limit)
        return bits

    @cached_property
    def digest(self) -> str:
        """Names the partition, for a basis (segment_edges): its territories hold megabytes."""
        named = hashlib.sha256(f"{self.family}\0{self.strokes!r}".encode())
        for territory in self.territories:
            mask = territory.mask
            named.update(repr((territory.box, mask.x, mask.y, mask.width, mask.height)).encode())
            named.update(mask.bits)
        return named.hexdigest()


@dataclass(frozen=True)
class Row:
    """One object in the Objects list.

    ``mask`` is its hard pixels, for picking and nesting; ``alpha`` its soft
    edge, for Result, or None to use the hard mask. ``original`` is the mask
    it was found with, before any edit.

    ``asset`` is the decode its shape came from, before brush strokes, or
    None for a shape no decode made. Alpha matting solves the asset, and the
    strokes in ``draft`` replay on the matte, so a stroke never solves again.

    ``edge`` is the refine it shows at Refined and Finest, or None for SAM's.

    ``partition`` says how a piece of a Split is cut from its parent's
    decode, which ``asset`` still names; None for any other object. A new
    decode makes the object whole again: it drops the partition.
    """

    id: int
    name: str
    mask: HitMask
    eye: Eye = Eye.OFF
    alpha: Alpha | None = None
    touched: Touched = Touched.UNTOUCHED
    draft: Draft = Draft()
    original: HitMask | None = None
    asset: MaskAsset | None = None
    edge: AcceptedEdge | None = None
    partition: Partition | None = None

    @classmethod
    def from_record(cls, row_id: int, name: str, record: Mapping[str, Any]) -> Row:
        """A row from the worker's publish_mask record: its hit and alpha crops."""
        hard = HitMask.read(record["hit"])
        asset = MaskAsset.from_record(record)
        pixels = record["alpha"].get(PRELOADED)
        if pixels is None:
            pixels = Path(asset.alpha).read_bytes() if asset.alpha else b""
        return cls(row_id, name, hard, alpha=Alpha(*asset.alpha_box, pixels), asset=asset)


@dataclass(frozen=True)
class Cut:
    """Take ``cutter``'s pixels out of ``base``. The cutter itself is unchanged."""

    base: int
    cutter: int


@dataclass(frozen=True)
class Override:
    """An applied edit to a compound: inside ``region``, these pixels replace the parts'.

    Outside it, the compound still follows its parts, so a later edit to a
    part shows. A zero in ``mask`` or ``alpha`` inside ``region`` is a
    painted hole, and stays one.
    """

    region: HitMask
    mask: HitMask
    alpha: Alpha | None = None

    @classmethod
    def between(cls, before: HitMask, before_alpha: Alpha | None,
                after: HitMask, after_alpha: Alpha | None) -> Override:
        """The override that turns ``before`` into ``after``, over the pixels that differ."""
        crops = [crop for crop in (before, before_alpha, after, after_alpha)
                 if crop and crop.width]
        if not crops:
            return cls(EMPTY, after, after_alpha)
        left, top = min(c.x for c in crops), min(c.y for c in crops)
        right, bottom = max(c.x + c.width for c in crops), max(c.y + c.height for c in crops)

        def changes(y: int) -> int:
            bits = _line(before, y) ^ _line(after, y)
            if before_alpha is not None or after_alpha is not None:
                # _value along the row: Edit's previews run this on the UI thread.
                was = _own_on(before, before_alpha, y, left, right - left)
                now = _own_on(after, after_alpha, y, left, right - left)
                for x, (old, new) in enumerate(zip(was, now), left):
                    if old != new:
                        bits |= 1 << x
            return bits

        return cls(_packed((y, changes(y)) for y in range(top, bottom)), after, after_alpha)


@dataclass(frozen=True)
class Group:
    """A compound's definition.

    ``members`` are its parts in order; ``included`` the ones in its union
    (a part whose own eye is turned off leaves it). ``previous`` is each
    part's eye before Combine, which Separate gives back.
    """

    members: tuple[int, ...]
    included: tuple[int, ...]
    previous: tuple[Eye, ...]
    edits: tuple[Override, ...] = ()


EMPTY = HitMask(0, 0, 0, 0, b"")


def _line(mask: HitMask, y: int) -> int:
    """Row ``y`` of ``mask`` as an int, bit k set where the pixel at x = k is."""
    if not mask.y <= y < mask.y + mask.height:
        return 0
    start = (y - mask.y) * mask.stride
    return int.from_bytes(mask.bits[start:start + mask.stride], "little") << mask.x


def _reach(rows: Sequence[int]) -> int:
    """The pixels of a line whose seam window reaches a set bit of ``rows``, the window's
    lines as _line gives them."""
    merged = 0
    for row in rows:
        merged |= row
    reach = merged
    for dx in range(1, SEAM_REACH + 1):
        reach |= (merged << dx) | (merged >> dx)
    return reach


def _packed(lines: Iterable[tuple[int, int]]) -> HitMask:
    """A mask from (y, row bits) pairs as _line gives them, cropped to its set pixels."""
    nonempty = [(y, bits) for y, bits in lines if bits]
    if not nonempty:
        return EMPTY
    x = min((bits & -bits).bit_length() - 1 for _, bits in nonempty)
    width = max(bits.bit_length() for _, bits in nonempty) - x
    y = nonempty[0][0]
    height = nonempty[-1][0] - y + 1
    stride = (width + 7) // 8
    data = bytearray(stride * height)
    for row, bits in nonempty:
        start = (row - y) * stride
        data[start:start + stride] = (bits >> x).to_bytes(stride, "little")
    return HitMask(x, y, width, height, bytes(data))


def _union(masks: Iterable[HitMask]) -> HitMask:
    masks = [mask for mask in masks if mask.area]
    if not masks:
        return EMPTY
    if len(masks) == 1:
        return masks[0]

    def line(y: int) -> int:
        bits = 0
        for mask in masks:
            bits |= _line(mask, y)
        return bits

    top, bottom = min(m.y for m in masks), max(m.y + m.height for m in masks)
    return _packed((y, line(y)) for y in range(top, bottom))


# Each alpha byte as "1" when it isn't 0, else "0".
_SOME_DIGITS = bytes.maketrans(bytes(range(256)), b"0" + b"1" * OPAQUE)


def _nonzero(alpha: Alpha | None) -> HitMask:
    """The pixels a soft edge covers at all."""
    if alpha is None or not alpha.width:
        return EMPTY

    def line(row: int) -> int:
        start = row * alpha.width
        digits = alpha.pixels[start:start + alpha.width].translate(_SOME_DIGITS)
        return int(digits[::-1], 2) << alpha.x

    return _packed((alpha.y + row, line(row)) for row in range(alpha.height))


def seam_inputs(pieces: Sequence[int],
               family: Callable[[int], int | None]) -> list[tuple[int, ...]]:
    """A union's pieces as the seam fill reads them: each family's together, in the order
    its first piece comes, and every other piece on its own."""
    found: dict[object, list[int]] = {}
    for ident in pieces:
        kin = family(ident)
        found.setdefault(("family", kin) if kin is not None else ("row", ident), []).append(ident)
    return [tuple(members) for members in found.values()]


def shared_pixels(a: HitMask, b: HitMask) -> int:
    """How many pixels two masks have in common, wherever their boxes are."""
    shared: int = Geometry({1: a, 2: b}).overlap(1, 2)
    return shared


def same_support(a: HitMask, b: HitMask) -> bool:
    """Whether two masks cover exactly the same pixels, wherever their boxes are."""
    if a == b:
        return True
    if a.area != b.area:
        return False
    return all(_line(a, y) == _line(b, y)
               for y in range(min(a.y, b.y), max(a.y + a.height, b.y + b.height)))


def _bits_on(mask: HitMask, y: int, left: int, width: int) -> bytes:
    """Row ``y`` of ``mask`` from ``left``, one byte a pixel: OPAQUE where it covers."""
    bits = (_line(mask, y) >> left) & ((1 << width) - 1) if width else 0
    # Most significant first in the text, so reversed: the first byte is ``left``.
    text = format(bits, f"0{width}b")[::-1] if width else ""
    return text.encode("ascii").translate(_BIT_BYTES)


_BIT_BYTES = bytes.maketrans(b"01", bytes((0, OPAQUE)))


def _own_on(mask: HitMask, alpha: Alpha | None, y: int, left: int,
            width: int) -> list[float]:
    """_value along row ``y`` from ``left``: a row's own coverage, its soft edge if it
    has one."""
    if alpha is None:
        return [_BYTE_VALUES[byte] for byte in _bits_on(mask, y, left, width)]
    line = [0.] * width
    row = y - alpha.y
    if 0 <= row < alpha.height:
        start, stop = max(alpha.x, left), min(alpha.x + alpha.width, left + width)
        if start < stop:
            offset = row * alpha.width - alpha.x
            line[start - left:stop - left] = [
                _BYTE_VALUES[byte] for byte in alpha.pixels[offset + start:offset + stop]]
    return line


def _value(mask: HitMask, alpha: Alpha | None, x: int, y: int) -> float:
    """A row's own coverage at a pixel, 0 to 1: its soft edge if it has one."""
    if alpha is not None:
        return alpha.at(x, y) / OPAQUE
    return float(mask.covers(x, y))


class Document:
    """One open image's rows, cuts and compounds.

    Row ids are positive; WHOLE_PHOTO is the virtual row for the entire
    image, with its own eye in ``photo``. A compound's parts keep their rows
    and ids but leave the canvas: ``geometry`` holds only canvas objects.
    """

    def __init__(self, width: int, height: int, source_alpha: Alpha | None = None) -> None:
        if min(width, height) <= 0:
            raise ImageSizeError(width, height)
        self.width, self.height = width, height
        # The photo's own transparency, which Result can never exceed.
        self.source_alpha = source_alpha
        self._check_box(source_alpha)
        self.rows: dict[int, Row] = {}
        self.order: list[int] = []
        self.photo = Eye.OFF
        # A child turned off by its parent -> that parent, whose eye brings it back.
        self.returns: dict[int, int] = {}
        # Cut ids -> cuts. Putting a cut back deletes its entry.
        self.cuts: dict[int, Cut] = {}
        # Compound ids -> definitions. A separated compound stays while a cut uses it.
        self.groups: dict[int, Group] = {}
        # Pieces whose seams count otherwise than their partition says (regroup).
        self._families: dict[int, int | None] = {}
        self._invalidate()

    def clone(self) -> Document:
        other = Document(self.width, self.height, self.source_alpha)
        other.rows = self.rows.copy()
        other.order = self.order.copy()
        other.returns = self.returns.copy()
        other.cuts = self.cuts.copy()
        other.groups = self.groups.copy()
        other.photo = self.photo
        other._families = self._families.copy()
        other._geometry = self._geometry
        other._hard = self._hard.copy()
        other._coverage = self._coverage.copy()
        other._guards = self._guards.copy()
        return other

    def with_soft_edges(self, alphas: Mapping[int, Alpha]) -> Document:
        """A copy whose leaves in ``alphas`` read those soft edges, their hard masks as
        they are: the document as its refines show, for ``coverage``."""
        other = self.clone()
        for ident, alpha in alphas.items():
            other.rows[ident] = replace(other.rows[ident], alpha=alpha)
        other._coverage = {}
        return other

    def adopt(self, staged: Document) -> None:
        """Become ``staged``, a clone that a multi-step change succeeded on."""
        self.__dict__.update(staged.__dict__)

    def _invalidate(self) -> None:
        """Forget what was worked out from the shapes, after one changed."""
        self._geometry: Geometry | None = None
        self._hard: dict[tuple[int, Shape], HitMask] = {}
        # coverage's answers: an open edit's previews each start from the group's.
        self._coverage: dict[tuple[int, Shape], Alpha] = {}
        # (base, cutter) -> whether an automatic cut would erase the base's remainder.
        self._guards: dict[tuple[int, int], Refusal | None] = {}

    def _check_box(self, *crops: Crop | None) -> None:
        for crop in crops:
            if crop and (min(crop.x, crop.y) < 0 or crop.x + crop.width > self.width
                         or crop.y + crop.height > self.height):
                raise CropOutsideImageError(crop, self.width, self.height)

    def add(self, row: Row) -> None:
        self._check_box(row.mask, row.alpha)
        if row.id <= WHOLE_PHOTO or row.id in self.rows or row.id in self.groups:
            raise IdInUseError(row.id)
        self.rows[row.id] = replace(row, original=row.mask) if row.original is None else row
        self.order.append(row.id)
        self._invalidate()

    def row(self, ident: int) -> Row:
        try:
            return self.rows[ident]
        except KeyError as error:
            raise UnknownObjectError(ident) from error

    def family(self, ident: int) -> int | None:
        """The family a row fills seams with (Partition.family), or None on its own.

        Pieces of one Split fill seams as the one object they were, so
        splitting changes no pixel of Result. A piece that shows its own
        refine instead counts alone (regroup): that edge was solved for it.
        """
        if ident in self._families:
            return self._families[ident]
        row = self.rows.get(ident)
        if row is None or row.partition is None or ident in self.groups:
            return None
        return row.partition.family

    def regroup(self, families: Mapping[int, int | None]) -> None:
        """Rows fill seams with these families instead (None: alone), in this view of the
        document only: segment_edges.shown, for the edges each piece shows."""
        self._families.update(families)
        self._coverage = {}

    def _compound_of(self) -> dict[int, int]:
        """Each part of a live compound -> that compound."""
        return {part: compound for compound, group in self.groups.items()
                if compound in self.rows for part in group.members}

    def eye(self, ident: int) -> Eye:
        return self.photo if ident == WHOLE_PHOTO else self.row(ident).eye

    @property
    def geometry(self) -> Geometry:
        """The canvas objects' exact geometry: every row that isn't a compound's part."""
        if self._geometry is None:
            parts = self._compound_of()
            self._geometry = Geometry({ident: self.hard(ident) for ident in self.order
                                       if ident not in parts})
        return self._geometry

    def hard(self, ident: int, shape: Shape = Shape.AS_DRAWN) -> HitMask:
        """A row's hard pixels: its own, or after its cuts take theirs out."""
        key = ident, shape
        if key in self._hard:
            return self._hard[key]
        if shape is Shape.AFTER_CUTS:
            mask = self.hard(ident)
            holes = _union(self.hard(cut.cutter, Shape.AFTER_CUTS)
                           for cut in self.cuts.values() if cut.base == ident)
            if holes.area:
                mask = _packed((y, _line(mask, y) & ~_line(holes, y))
                               for y in range(mask.y, mask.y + mask.height))
        elif ident in self.groups:
            group = self.groups[ident]
            mask = _union(self.hard(part, Shape.AFTER_CUTS) for part in group.included)
            for edit in group.edits:
                ys = range(min(mask.y, edit.region.y),
                           max(mask.y + mask.height, edit.region.y + edit.region.height))
                mask = _packed((y, (_line(mask, y) & ~_line(edit.region, y))
                                | (_line(edit.mask, y) & _line(edit.region, y))) for y in ys)
        else:
            mask = self.row(ident).mask
        self._hard[key] = mask
        return mask

    def parents(self) -> dict[int, int | None]:
        """Each row's parent in the list: its compound, or the object it nests under."""
        return {**self.geometry.parents, **self._compound_of()}

    def _descendants(self, ident: int) -> Iterator[int]:
        parents = self.parents()
        for child in self.rows:
            parent = parents.get(child)
            while parent is not None:
                if parent == ident:
                    yield child
                    break
                parent = parents.get(parent)

    def parts(self, ident: int) -> tuple[int, ...]:
        """A live compound's parts, and theirs, in list order; () for anything else."""
        if ident not in self.groups or ident not in self.rows:
            return ()
        return tuple(nested for part in self.groups[ident].members
                     for nested in (part, *self.parts(part)))

    def _touch(self, ident: int, **changes: Any) -> None:
        """Change a row, and remember it was worked on."""
        self.rows[ident] = replace(self.row(ident), touched=Touched.WORKED_ON, **changes)

    def _returning(self, ident: int) -> tuple[int, ...]:
        """The rows that turning ``ident``'s eye on brings back.

        Its children marked "returns with" it. A compound with none marked
        brings back its whole union, so its parts' eyes agree with what shows.
        """
        marked = tuple(child for child, owner in self.returns.items() if owner == ident)
        if marked or ident not in self.groups:
            return marked
        return tuple(part for part in self.groups[ident].included if self.eye(part) is Eye.OFF)

    def eye_links(self, ident: int, eye: Eye) -> tuple[int, ...]:
        """The other rows whose eyes change with this one's, for a click's promise."""
        if eye is Eye.OFF:
            return tuple(child for child in self._descendants(ident)
                         if self.eye(child) is Eye.ON)
        return self._returning(ident)

    def set_eye(self, ident: int, eye: Eye) -> None:
        """Turn a row's eye on or off, and its branch's with it.

        Off turns every kept descendant off too, marked "returns with" this
        row. On brings those back. A row's own click detaches it from any
        parent's mark.
        """
        if ident == WHOLE_PHOTO:
            self.photo = eye
            return
        current = self.row(ident).eye
        self.returns.pop(ident, None)
        if current is eye:
            self._touch(ident)
            return
        if eye is Eye.OFF:
            for child in list(self._descendants(ident)):
                if self.eye(child) is Eye.ON:
                    self.returns[child] = ident
                    self._touch(child, eye=Eye.OFF)
        else:
            for child in self._returning(ident):
                self.returns.pop(child, None)
                self._touch(child, eye=Eye.ON)
        self._touch(ident, eye=eye)
        compound = self._compound_of().get(ident)
        if compound is not None:
            # A part's own eye decides whether it's in its compound's union.
            group = self.groups[compound]
            included = set(group.included)
            if eye is Eye.ON:
                included.add(ident)
            else:
                included.discard(ident)
            self.groups[compound] = replace(group, included=tuple(
                part for part in group.members if part in included))
            self._invalidate()

    def keep_none(self) -> None:
        """Clear every eye and every "returns with" mark. Shapes and cuts stay."""
        self.photo = Eye.OFF
        self.returns.clear()
        for ident in self.rows:
            if self.eye(ident) is Eye.ON:
                self._touch(ident, eye=Eye.OFF)

    def keep_wholes(self) -> None:
        """Keep every whole: the largest canvas object at some pixel."""
        for whole in self.geometry.winners:
            self.set_eye(whole, Eye.ON)

    def remember_draft(self, ident: int, draft: Draft) -> None:
        self._touch(ident, draft=draft)

    def restack(self, ident: int, edits: tuple[Override, ...]) -> None:
        """A compound's edits, all of them: a view of it with some taken off or laid in
        (segment_edges), never an edit of its own."""
        self._check_box(*(crop for edit in edits for crop in (edit.region, edit.mask, edit.alpha)))
        self.groups[ident] = replace(self.groups[ident], edits=edits)
        self._invalidate()

    def accept_edges(self, edges: Mapping[int, AcceptedEdge]) -> None:
        """Rows show these refines from now on. A row since deleted takes none."""
        for ident, edge in edges.items():
            if ident in self.rows:
                self.rows[ident] = replace(self.rows[ident], edge=edge)

    def rename(self, ident: int, name: str) -> None:
        self._touch(ident, name=name)

    def replace(self, ident: int, mask: HitMask, alpha: Alpha | None = None,
                asset: MaskAsset | None = None) -> None:
        """Give a row a new shape, decoded as ``asset`` (Row.asset).

        A compound keeps following its parts outside the change. A piece of a
        Split decoded anew is whole from then on: it leaves its partition.
        """
        self._check_box(mask, alpha)
        if ident in self.groups:
            before = self.coverage(ident)
            self.override(ident, Override.between(self.hard(ident), before, mask, alpha))
            return
        row = self.row(ident)
        partition = row.partition if asset == row.asset else None
        self._touch(ident, mask=mask, alpha=alpha, asset=asset, partition=partition)
        self._invalidate()

    def coverage(self, ident: int, shape: Shape = Shape.AS_DRAWN) -> Alpha:
        """A row's soft coverage over its bounds, as Result reads it: before its own cuts
        (what Edit starts from, and what replace diffs against), or after them.

        _pixel_values's rule, a row at a time: a group's bounds run to a million
        pixels, and Edit opens on the UI thread. Only the seam fill goes pixel
        by pixel, where it may not be 0 (_seam_pixels).

        Kept until a shape changes, as the hard masks are.
        """
        known = self._coverage.get((ident, shape))
        if known is not None:
            return known
        left, top, right, bottom = self._bounds(ident)
        own_cuts = frozenset(relation for relation, cut in self.cuts.items()
                             if cut.base == ident and shape is Shape.AS_DRAWN)
        width = right - left
        lines = (self._values_on(ident, y, left, width, own_cuts, {})
                 for y in range(top, bottom))
        pixels = b"".join(bytes(round(OPAQUE * value) for value in line) for line in lines)
        found = Alpha(left, top, width, bottom - top, pixels)
        self._coverage[ident, shape] = found
        return found

    def _values_on(self, ident: int, y: int, left: int, width: int, skipped: frozenset[int],
                   known: dict[int, list[float]]) -> list[float]:
        """Each row's coverage along row ``y`` from ``left``, as _pixel_values's ``value``
        gives it a pixel at a time; ``known`` holds the rows done on this line."""
        if ident in known:
            return known[ident]
        if ident == WHOLE_PHOTO:
            line = [float(0 <= y < self.height and 0 <= x < self.width)
                    for x in range(left, left + width)]
        elif ident in self.groups:
            group = self.groups[ident]
            parts = [self._values_on(part, y, left, width, skipped, known)
                     for part in group.included]
            if len(parts) > 1:
                line = list(map(max, *parts))
            else:
                line = list(parts[0]) if parts else [0.] * width
            for x in self._seam_pixels(group.included, y, left, width):
                if line[x - left] >= 1.:
                    continue                    # opaque already: no fill adds to it
                fill = self._seam(x, y, skipped)(group.included,
                                                 self._pixel_values(x, y, skipped))
                line[x - left] = max(line[x - left], fill)
            for edit in group.edits:
                inside = _bits_on(edit.region, y, left, width)
                if inside.count(OPAQUE):
                    own = _own_on(edit.mask, edit.alpha, y, left, width)
                    line = [new if covered else old
                            for old, new, covered in zip(line, own, inside)]
        else:
            row = self.rows[ident]
            line = _own_on(row.mask, row.alpha, y, left, width)
        for relation, cut in self.cuts.items():
            if cut.base == ident and relation not in skipped:
                cutter = self._values_on(cut.cutter, y, left, width, skipped, known)
                line = [value * (1 - taken) for value, taken in zip(line, cutter)]
        known[ident] = line
        return line

    def _seam_pixels(self, pieces: Sequence[int], y: int, left: int,
                     width: int) -> list[int]:
        """The pixels of row ``y`` from ``left`` where _seam's fill may not be 0: their
        window reaches the hard pixels of two pieces or more, and no one piece covers
        every covered pixel in it (as a part nested in another does)."""
        full = (1 << self.width) - 1
        lines: dict[int, list[int]] = {}
        for piece in pieces:
            if piece == WHOLE_PHOTO:
                lines[piece] = [full] * (2 * SEAM_REACH + 1)
            else:
                mask = self.hard(piece, Shape.AFTER_CUTS)
                lines[piece] = [_line(mask, y + dy)
                                for dy in range(-SEAM_REACH, SEAM_REACH + 1)]
        union = [0] * (2 * SEAM_REACH + 1)
        for rows in lines.values():
            union = [covered | row for covered, row in zip(union, rows)]
        once = twice = 0
        for rows in lines.values():
            reach = _reach(rows)
            twice |= once & reach
            once |= reach
        found_bits = twice
        for piece, rows in lines.items():
            if piece == WHOLE_PHOTO and any(cut.base == WHOLE_PHOTO
                                            for cut in self.cuts.values()):
                continue                        # its cuts aren't in its full rows
            # The fill is 0 where this piece covers all the window's covered pixels.
            found_bits &= _reach([covered & ~row for covered, row in zip(union, rows)])
        found_bits = (found_bits >> left) & ((1 << width) - 1)
        found = []
        while found_bits:
            low = found_bits & -found_bits
            found.append(left + low.bit_length() - 1)
            found_bits ^= low
        return found

    def override(self, ident: int, edit: Override) -> None:
        self._check_box(edit.region, edit.mask, edit.alpha)
        if ident not in self.groups:
            raise NotACompoundError(ident)
        group = self.groups[ident]
        self.groups[ident] = replace(group, edits=group.edits + (edit,))
        self._touch(ident)
        self._invalidate()

    def _inputs(self, ident: int) -> Iterator[int]:
        """The rows a row's shape is made from: a compound's parts, and its cutters."""
        if ident in self.groups:
            yield from self.groups[ident].members
        yield from (cut.cutter for cut in self.cuts.values() if cut.base == ident)

    def depends(self, ident: int, other: int) -> bool:
        """Whether ``ident``'s shape is made, at any depth, from ``other``."""
        pending, seen = [ident], set()
        while pending:
            current = pending.pop()
            if current == other:
                return True
            if current not in seen:
                seen.add(current)
                pending.extend(self._inputs(current))
        return False

    def shape_key(self, ident: int) -> tuple[object, ...]:
        """Everything a row's shape depends on, to tell whether it changed."""
        @cache
        def key(current: int) -> tuple[object, ...]:
            group = self.groups.get(current)
            if group is not None:
                shape: tuple[object, ...] = (group.included, group.edits)
            else:
                shape = (self.rows[current].mask, self.rows[current].alpha)
            return shape, tuple((source, key(source)) for source in self._inputs(current))
        return key(ident)

    def combine(self, ident: int, name: str, members: Sequence[int]) -> None:
        """Make a kept compound of kept canvas objects, in the first one's place."""
        members = tuple(members)
        canvas = self.geometry.masks
        if (len(set(members)) < 2 or len(set(members)) != len(members)
                or any(part not in canvas or self.eye(part) is Eye.OFF for part in members)):
            raise CombineError(members)
        self.add(Row(ident, name, EMPTY, Eye.ON, touched=Touched.WORKED_ON))
        self.order.remove(ident)
        self.order.insert(self.order.index(members[0]), ident)
        self.groups[ident] = Group(members=members, included=members,
                                   previous=tuple(self.eye(part) for part in members))
        for part in members:
            self._touch(part)
        self._invalidate()

    def splittable(self, ident: int) -> bool:
        """Whether Split can take a row apart: a leaf, in no group."""
        return (ident in self.rows and ident not in self.groups
                and ident not in self._compound_of())

    def split(self, parent: int, pieces: Sequence[Row], cut_ids: Sequence[int]) -> None:
        """Put ``pieces`` in ``parent``'s place in the list: Split's one step.

        segment_pieces builds the pieces from the parent; this carries the
        rest over, so Result keeps every pixel:
        - each piece takes the parent's eye, and its "returns with" link;
        - a row returning with the parent returns with the piece it overlaps most;
        - a cutter of the parent cuts every piece it reaches;
        - where the parent cuts a row, each piece that reaches it cuts it, with a
          Put back of its own.
        ``cut_ids`` are fresh ids, taken in order for the cuts this makes.
        """
        idents = tuple(row.id for row in pieces)
        if (not self.splittable(parent) or len(idents) < 2 or len(set(idents)) != len(idents)
                or any(i <= WHOLE_PHOTO or i in self.rows or i in self.groups for i in idents)):
            raise SplitError(parent, idents)
        self._check_box(*(crop for row in pieces for crop in (row.mask, row.alpha)))
        old = self.row(parent)
        reach = {row.id: _union((row.mask, _nonzero(row.alpha))) for row in pieces}
        fresh = iter(cut_ids)
        cuts: dict[int, Cut] = {}
        for relation, cut in self.cuts.items():
            if parent not in (cut.base, cut.cutter):
                cuts[relation] = cut
                continue
            other = cut.cutter if cut.base == parent else cut.base
            reached = self._support(other)
            for row in pieces:
                if reached is None or shared_pixels(reached, reach[row.id]):
                    new = Cut(row.id, other) if cut.base == parent else Cut(other, row.id)
                    cuts[next(fresh)] = new
        returns = {}
        for child, owner in self.returns.items():
            if child == parent:
                for row in pieces:
                    returns[row.id] = owner
            elif owner == parent:
                hard = self.hard(child)
                returns[child] = max(pieces, key=lambda row: shared_pixels(hard, row.mask)).id
            else:
                returns[child] = owner
        place = self.order.index(parent)
        del self.rows[parent]
        for row in pieces:
            original = row.mask if row.original is None else row.original
            self.rows[row.id] = replace(row, eye=old.eye, touched=Touched.WORKED_ON,
                                        original=original)
        self.order[place:place + 1] = idents
        self.cuts, self.returns = cuts, returns
        self._families = {ident: kin for ident, kin in self._families.items() if ident != parent}
        self._drop_unused_definitions()

    def _support(self, ident: int) -> HitMask | None:
        """Every pixel a row covers at all, hard or soft; None for Whole photo's every one."""
        if ident == WHOLE_PHOTO:
            return None
        if ident in self.groups:
            return _union((self.hard(ident), _nonzero(self.coverage(ident))))
        row = self.row(ident)
        return _union((row.mask, _nonzero(row.alpha)))

    def _drop_row(self, ident: int) -> None:
        if ident in self.rows:
            del self.rows[ident]
            self.order.remove(ident)
        self.returns = {child: owner for child, owner in self.returns.items()
                        if ident not in (child, owner)}

    def _drop_unused_definitions(self) -> None:
        """Drop separated compounds no cut uses any more, and cuts on rows that are gone."""
        needed = set()
        pending = [WHOLE_PHOTO, *self.rows]
        while pending:
            current = pending.pop()
            if current not in needed:
                needed.add(current)
                pending.extend(self._inputs(current))
        self.groups = {ident: group for ident, group in self.groups.items() if ident in needed}
        self.cuts = {relation: cut for relation, cut in self.cuts.items() if cut.base in needed}
        self._invalidate()

    def separate(self, ident: int) -> None:
        """Give a compound's parts back, with their cuts and their eyes from before Combine.

        A compound a cut still uses stays as that cut's shape, following its parts.
        """
        if ident not in self.groups or ident not in self.rows:
            raise NotACompoundError(ident)
        group = self.groups[ident]
        outer = self._compound_of().get(ident)
        if outer is not None:
            # A compound inside another: its parts take its place in the outer one.
            outer_group = self.groups[outer]
            previous = dict(zip(outer_group.members, outer_group.previous))
            previous.update(zip(group.members, group.previous))
            members = tuple(part for member in outer_group.members
                            for part in (group.members if member == ident else (member,)))
            included = tuple(part for member in outer_group.included
                             for part in (group.included if member == ident else (member,)))
            self.groups[outer] = replace(outer_group, members=members, included=included,
                                         previous=tuple(previous[part] for part in members))
        self._drop_row(ident)
        for part, eye in zip(group.members, group.previous):
            self.returns.pop(part, None)
            self._touch(part, eye=eye)
        self._drop_unused_definitions()

    def delete(self, ident: int) -> None:
        """Delete a row with its cuts; a compound goes with all of its parts (``parts``)."""
        self.row(ident)
        for doomed in (ident, *self.parts(ident)):
            self._drop_row(doomed)
            self.groups.pop(doomed, None)
            for compound, group in list(self.groups.items()):
                previous = dict(zip(group.members, group.previous))
                members = tuple(part for part in group.members if part != doomed)
                self.groups[compound] = replace(
                    group, members=members,
                    included=tuple(part for part in group.included if part != doomed),
                    previous=tuple(previous[part] for part in members))
            self.cuts = {relation: cut for relation, cut in self.cuts.items()
                         if doomed not in (cut.base, cut.cutter)}
        self._drop_unused_definitions()

    def add_cut(self, relation: int, base: int, cutter: int) -> None:
        if relation in self.cuts:
            raise IdInUseError(relation)
        refusal = self.cut_refusal(base, cutter, Chosen.BY_HAND)
        if refusal:
            raise CutRefusedError(base, cutter, refusal)
        self.cuts[relation] = Cut(base, cutter)
        for ident in (base, cutter):
            if ident != WHOLE_PHOTO:
                self._touch(ident)
        self._invalidate()

    def cut_all(self, cuts: Iterable[tuple[int, int]], cutter: int) -> None:
        """Cut ``cutter`` from several bases, as (cut id, base id) pairs: all of them, or none."""
        trial = self.clone()
        for relation, base in cuts:
            trial.add_cut(relation, base, cutter)
        self.cuts, self.rows = trial.cuts, trial.rows
        self._invalidate()

    def restore(self, base: int, relations: Iterable[int]) -> None:
        """Put cuts back in their base."""
        relations = tuple(relations)
        for relation in relations:
            if relation not in self.cuts or self.cuts[relation].base != base:
                raise UnknownCutError(base, relation)
        for relation in relations:
            del self.cuts[relation]
        self._drop_unused_definitions()

    def _pixel_values(self, x: int, y: int,
                      skip: Iterable[int] = ()) -> Callable[[int], float]:
        """Each row's coverage at one pixel, 0 to 1, after its cuts but those in ``skip``."""
        skipped = frozenset(skip)
        seam = self._seam(x, y, skipped)

        @cache
        def value(ident: int) -> float:
            if ident == WHOLE_PHOTO:
                coverage = float(0 <= x < self.width and 0 <= y < self.height)
            elif ident in self.groups:
                group = self.groups[ident]
                coverage = max((value(part) for part in group.included), default=0.)
                coverage = max(coverage, seam(group.included, value))
                for edit in group.edits:
                    if edit.region.covers(x, y):
                        coverage = _value(edit.mask, edit.alpha, x, y)
            else:
                row = self.rows[ident]
                coverage = _value(row.mask, row.alpha, x, y)
            for relation, cut in self.cuts.items():
                if cut.base == ident and relation not in skipped:
                    coverage *= 1 - value(cut.cutter)
            return coverage
        return value

    def _seam(self, x: int, y: int,
              skipped: frozenset[int]) -> Callable[[Sequence[int], Callable[[int], float]], float]:
        """The seam fill at one pixel, for a union of pieces given their coverage there.

        Each piece was feathered on its own, so where two kept objects touch,
        both edges fade and a see-through line shows between them (255, 248,
        196 | 196, 248, 255). Where the pieces' hard masks complement each
        other, the union's feather sums more than any one piece's: there the
        fill is the pieces' alpha added up, at most the union's feather. Two
        edges that fade into each other add up to an opaque pixel again.
        Anywhere else, at an outer edge, a hole or inside one object, the
        fill is 0 and the pieces' own alpha, matted or painted, stays.
        """
        @cache
        def hard(ident: int, px: int, py: int) -> bool:
            """Whether a row's hard pixels, after its cuts but the skipped ones, cover a pixel."""
            if ident == WHOLE_PHOTO:
                covered = True
            elif ident in self.groups:
                group = self.groups[ident]
                covered = any(hard(part, px, py) for part in group.included)
                for edit in group.edits:
                    if edit.region.covers(px, py):
                        covered = edit.mask.covers(px, py)
            else:
                covered = self.rows[ident].mask.covers(px, py)
            return covered and not any(
                hard(cut.cutter, px, py) for relation, cut in self.cuts.items()
                if cut.base == ident and relation not in skipped)

        def near(ident: int) -> bool:
            """Whether a row's hard box reaches the seam window around the pixel."""
            if ident == WHOLE_PHOTO:
                return True
            box = self.hard(ident)
            return (box.x - SEAM_REACH <= x < box.x + box.width + SEAM_REACH
                    and box.y - SEAM_REACH <= y < box.y + box.height + SEAM_REACH)

        def fill(pieces: Sequence[int], value: Callable[[int], float]) -> float:
            # A family is one input: its pieces' hard pixels together, its value their
            # largest. So a split adds no seam where its pieces meet.
            inputs = seam_inputs(pieces, self.family)
            nearby = [members for members in inputs if any(near(i) for i in members)]
            if len(nearby) < 2:
                return 0.
            union, sums = 0, [0] * len(nearby)
            # Past the photo's edge, the edge pixel repeats, as in the blur that
            # feathered each piece: an object cut off by the frame stays opaque up to it.
            for dy, weight_y in enumerate(SEAM_WEIGHTS, -SEAM_REACH):
                py = min(max(y + dy, 0), self.height - 1)
                for dx, weight_x in enumerate(SEAM_WEIGHTS, -SEAM_REACH):
                    px = min(max(x + dx, 0), self.width - 1)
                    covering = [index for index, members in enumerate(nearby)
                                if any(hard(i, px, py) for i in members if near(i))]
                    if covering:
                        union += weight_x * weight_y
                        for index in covering:
                            sums[index] += weight_x * weight_y
            if union <= max(sums):
                return 0.
            added = sum(max(value(ident) for ident in members) for members in inputs)
            return min(added, union / SEAM_TOTAL)
        return fill

    def _contributors(self) -> Iterator[int]:
        """The rows Result is the union of: kept ones, but parts of a kept compound."""
        compounds = self._compound_of()
        for ident in self.order:
            if self.eye(ident) is Eye.ON:
                compound = compounds.get(ident)
                if compound is None or self.eye(compound) is Eye.OFF:
                    yield ident
        if self.photo is Eye.ON:
            yield WHOLE_PHOTO

    def contributors(self) -> tuple[int, ...]:
        """The rows Result is the union of, in list order, Whole photo last when it's kept."""
        return tuple(self._contributors())

    def _scale(self, x: int, y: int) -> int:
        return self.source_alpha.at(x, y) if self.source_alpha is not None else OPAQUE

    def result(self, x: int, y: int, skip: Iterable[int] = ()) -> int:
        """Result's alpha at a pixel, 0 to OPAQUE, as if the cuts in ``skip`` were put back."""
        skip = frozenset(skip)
        value = self._pixel_values(x, y, skip)
        contributors = tuple(self._contributors())
        coverage = max((value(i) for i in contributors), default=0.)
        coverage = max(coverage, self._seam(x, y, skip)(contributors, value))
        return round(self._scale(x, y) * coverage)

    def effect_at(self, proposed: Document, x: int, y: int) -> Effect:
        """What turning this document into ``proposed`` does to Result at one pixel.

        The hatch shows only pixels that really leave Result or thin: where
        another kept row still covers a pixel the action takes from its
        base, the pixel keeps its alpha and names that row instead.
        """
        before, after = self.result(x, y), proposed.result(x, y)
        was, now = self.contributors(), proposed.contributors()
        old, new = self._pixel_values(x, y), proposed._pixel_values(x, y)
        taken = any(new(ident) < old(ident) if ident in now else old(ident) > 0
                    for ident in was)
        if not taken or not after:
            return Effect(before, after)
        scale = proposed._scale(x, y)
        kept_by = tuple(ident for ident in now if ident in was and new(ident) == old(ident)
                        and round(scale * new(ident)) == after)
        return Effect(before, after, kept_by)

    def restore_at(self, x: int, y: int) -> tuple[int, tuple[int, ...]] | None:
        """The put-back a plain click makes at a pixel cuts made empty: (base, cut ids).

        Only for a pixel Result shows nothing at. The base is the largest kept
        one, or a part inside it, whose cuts can bring the pixel back; the cuts
        are the fewest of its own that do.
        """
        if not self.cuts or self.result(x, y):
            return None
        value = self._pixel_values(x, y)
        seen = set()

        def bases(ident: int) -> Iterator[int]:
            if ident not in seen:
                seen.add(ident)
                yield ident
                if ident in self.groups:
                    for part in self.groups[ident].included:
                        yield from bases(part)

        def largest_first(ident: int) -> tuple[bool, int, int]:
            area = self.hard(ident).area if ident != WHOLE_PHOTO else 0
            return ident == WHOLE_PHOTO, -area, ident

        for kept in sorted(self._contributors(), key=largest_first):
            for base in bases(kept):
                relations = tuple(relation for relation, cut in self.cuts.items()
                                  if cut.base == base and value(cut.cutter) > 0)
                if not relations or not self.result(x, y, relations):
                    continue
                # Restoring the strongest attenuation first needs the fewest cuts.
                ranked = sorted(relations,
                                key=lambda relation: (-value(self.cuts[relation].cutter),
                                                      relation))
                needed = []
                for relation in ranked:
                    needed.append(relation)
                    if self.result(x, y, needed):
                        return base, tuple(r for r in relations if r in needed)
        return None

    def _bounds(self, ident: int) -> Bounds:
        """A row's box, soft edge included, as (left, top, right, bottom)."""
        if ident == WHOLE_PHOTO:
            return 0, 0, self.width, self.height
        if ident in self.groups:
            group = self.groups[ident]
            boxes = [self._bounds(part) for part in group.included]
            boxes.extend((edit.region.x, edit.region.y, edit.region.x + edit.region.width,
                          edit.region.y + edit.region.height) for edit in group.edits)
            if not boxes:
                return 0, 0, 0, 0
            return (min(box[0] for box in boxes), min(box[1] for box in boxes),
                    max(box[2] for box in boxes), max(box[3] for box in boxes))
        row = self.rows[ident]
        crop = row.alpha if row.alpha is not None else row.mask
        return crop.x, crop.y, crop.x + crop.width, crop.y + crop.height

    def cut_refusal(self, base: int, cutter: int, chosen: Chosen) -> Refusal | None:
        """Why ``cutter`` can't be cut from ``base``, or None if it can."""
        if (base != WHOLE_PHOTO and base not in self.rows) or cutter not in self.rows:
            return Refusal.OBJECT_REMOVED
        if self.depends(cutter, base):
            return Refusal.DEPEND_ON_EACH_OTHER
        if Cut(base, cutter) in self.cuts.values():
            return Refusal.ALREADY_CUT
        cutter_mask = self.hard(cutter, Shape.AFTER_CUTS)
        if base == WHOLE_PHOTO:
            base_area = self.width * self.height
            overlap = cutter_mask.area
        else:
            base_mask = self.hard(base)
            base_area = base_mask.area
            canvas = self.geometry.masks
            if base in canvas and cutter in canvas and cutter_mask is canvas[cutter]:
                overlap = self.geometry.overlap(base, cutter)
            else:
                overlap = shared_pixels(cutter_mask, base_mask)
        if not overlap:
            return Refusal.NO_OVERLAP
        if chosen is Chosen.BY_HAND:
            return None
        union = base_area + cutter_mask.area - overlap
        if overlap == base_area or 100 * overlap > NEAR_MATCH_PERCENT * union:
            return Refusal.NO_SEPARATE_SHAPE
        if any(cut.base == base for cut in self.cuts.values()):
            key = base, cutter
            if key not in self._guards:
                self._guards[key] = self._erase_guard(base, cutter, cutter_mask)
            return self._guards[key]
        return None

    def _erase_guard(self, base: int, cutter: int, cutter_mask: HitMask) -> Refusal | None:
        """Whether cutting ``cutter`` would leave nothing of a base other cuts already thinned."""
        left, top, right, bottom = self._bounds(base)

        def survives(x: int, y: int) -> bool:
            value = self._pixel_values(x, y)
            return round(self._scale(x, y) * value(base) * (1 - value(cutter))) > 0

        def witnesses() -> Iterator[Point]:
            # A visible hard pixel outside the cutter usually settles this in one query.
            # Feather can cross a hard edge, so that witness is checked in soft alpha.
            if base == WHOLE_PHOTO:
                yield left, top
                yield right - 1, bottom - 1
                return
            remainder = self.hard(base, Shape.AFTER_CUTS)
            for y in range(remainder.y, remainder.y + remainder.height):
                bits = _line(remainder, y) & ~_line(cutter_mask, y)
                if bits:
                    yield (bits & -bits).bit_length() - 1, y

        if any(survives(x, y) for x, y in witnesses()) or any(
                survives(x, y) for y in range(top, bottom) for x in range(left, right)):
            return None
        return Refusal.WOULD_ERASE_REMAINDER

    def scan(self, candidates: Iterable[Row], protected: Iterable[int] = (),
             removed: Iterable[HitMask] = ()) -> None:
        """Adopt a Find all's objects, replacing only the untouched suggestions.

        Rows that are kept, worked on, ``protected`` or part of a "returns
        with" link stay. A candidate with the same pixels as one of them, or
        as a row deleted while the scan ran (``removed``), is dropped.
        """
        links = set(self.returns) | set(self.returns.values())
        keep = set(protected) | links
        retained = [ident for ident, row in self.rows.items()
                    if row.touched is Touched.WORKED_ON or row.eye is Eye.ON or ident in keep]
        excluded = [self.hard(ident) for ident in retained] + list(removed)
        for ident in tuple(self.order):
            if ident not in retained:
                self.delete(ident)
        for row in candidates:
            if row.mask.area and not any(same_support(row.mask, mask) for mask in excluded):
                self.add(replace(row, eye=Eye.OFF, touched=Touched.UNTOUCHED))

    def matches(self, mask: HitMask, seed: Point | None = None) -> tuple[int, ...]:
        """Rows with exactly ``mask``'s pixels; none if the mask misses its seed point."""
        if not mask.area or (seed is not None and not mask.covers(*seed)):
            return ()
        return tuple(ident for ident in self.order if same_support(mask, self.hard(ident)))

    def prepare(self) -> Geometry:
        """Work out geometry and the erase guards before a picking snapshot is published."""
        for base in {cut.base for cut in self.cuts.values()}:
            if base == WHOLE_PHOTO or base in self.geometry.masks:
                for cutter in self.geometry.order:
                    self.cut_refusal(base, cutter, Chosen.AUTOMATICALLY)
        return self.geometry
