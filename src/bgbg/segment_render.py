"""Segment's Result in tiles, from a recipe: one evaluator for preview, hatch and export.

The worker's half of segment_recipe. The window's document answers for one
pixel at a time (``Document.result``); this answers for a rectangle at a
time, with NumPy, and must give the same byte at every pixel. Each step
below mirrors the document's, in the same order and with the same float
arithmetic:

- a leaf is its soft edge over 255, or its hard mask;
- a compound is the max of its parts after their own cuts, with the seam
  fill between them, then its edits, then its own cuts;
- a cut multiplies its base by (1 - the cutter's alpha), the cutter after
  its own cuts;
- Whole photo covers every pixel, then its cuts;
- Result is the max of its rows with the seam fill between them, times the
  photo's own alpha, rounded once.

A rectangle is evaluated over a band grown by the seam's reach, so the fill
at its border reads real neighbours, not padding.

Reads nothing but the recipe and its crop files: never a SAM session.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from segment_document import (
    OPAQUE,
    SEAM_REACH,
    SEAM_TOTAL,
    SEAM_WEIGHTS,
    Loss,
    seam_inputs,
)
from segment_recipe import (
    Asset,
    Compound,
    Leaf,
    Photo,
    Recipe,
    RecipeError,
    RecipeFormatError,
    RowIntent,
)

BAND_ROWS = 256
"""Rows a whole-photo render evaluates at a time; a cancel is checked between bands."""

CROP_CACHE_BYTES = 512 * 1024 * 1024
"""How many bytes of decoded crops stay cached, least recently used going first."""

# A rectangle of the photo, as (left, top, right, bottom).
Region = tuple[int, int, int, int]


class CropFileError(RecipeError):
    def __init__(self, asset: Asset, size: int, expected: int) -> None:
        super().__init__(f"crop {asset.path} holds {size} bytes, its box needs {expected}")
        self.path = asset.path
        self.size = size
        self.expected = expected


class RenderCanceled(RecipeError):
    """A cancel arrived between two bands of a render."""

    def __init__(self) -> None:
        super().__init__("render canceled")


class Crops:
    """Reads crop files once each: hard masks as booleans, soft edges as bytes.

    The files are immutable, so a path is its content for good. The cache
    is shared by every render the worker's render lane runs, within
    CROP_CACHE_BYTES.
    """

    def __init__(self, budget: int = CROP_CACHE_BYTES) -> None:
        self.budget = budget
        self._cache: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
        self._bytes = 0

    def _read(self, asset: Asset, expected: int) -> np.ndarray:
        data = np.fromfile(asset.path, np.uint8) if expected else np.zeros(0, np.uint8)
        if data.size != expected:
            raise CropFileError(asset, data.size, expected)
        return data

    def _keep(self, kind: str, asset: Asset, array: np.ndarray) -> np.ndarray:
        self._cache[kind, asset.path] = array
        self._bytes += array.nbytes
        while self._bytes > self.budget and len(self._cache) > 1:
            _, dropped = self._cache.popitem(last=False)
            self._bytes -= dropped.nbytes
        return array

    def _known(self, kind: str, asset: Asset) -> np.ndarray | None:
        key = kind, asset.path
        known = self._cache.get(key)
        if known is not None:
            self._cache.move_to_end(key)
        return known

    def hit(self, asset: Asset) -> np.ndarray:
        """A hard mask's crop, as a (height, width) bool array."""
        known = self._known("hit", asset)
        if known is not None:
            return known
        _, _, width, height = asset.box
        stride = (width + 7) // 8
        packed = self._read(asset, stride * height).reshape(height, stride)
        bits = np.unpackbits(packed, axis=1, count=width, bitorder="little").astype(bool)
        return self._keep("hit", asset, bits)

    def alpha(self, asset: Asset) -> np.ndarray:
        """A soft edge's crop, as a (height, width) uint8 array."""
        known = self._known("alpha", asset)
        if known is not None:
            return known
        _, _, width, height = asset.box
        pixels = self._read(asset, width * height).reshape(height, width)
        return self._keep("alpha", asset, pixels)


def _sums(mask: np.ndarray) -> np.ndarray:
    """The seam feather's integer sum at every pixel of ``mask``, its edge pixels repeated.

    The weight at (dx, dy) is SEAM_WEIGHTS[dx] times SEAM_WEIGHTS[dy], as in
    the document's scalar sum: one axis, then the other, gives the same integers.
    """
    height, width = mask.shape
    padded = np.pad(mask.astype(np.int32), SEAM_REACH, mode="edge")
    across = np.zeros((height + 2 * SEAM_REACH, width), np.int32)
    for offset, weight in enumerate(SEAM_WEIGHTS):
        across += weight * padded[:, offset:offset + width]
    sums = np.zeros((height, width), np.int32)
    for offset, weight in enumerate(SEAM_WEIGHTS):
        sums += weight * across[offset:offset + height]
    return sums


class _Band:
    """One rectangle's evaluation, over the rectangle grown by the seam's reach.

    Every array covers the grown band. Pixels within the reach of a grown
    edge inside the photo see too few neighbours for their seam fill; they
    are only ever read back as neighbours, never as the rectangle's own.
    """

    def __init__(self, recipe: Recipe, crops: Crops, region: Region) -> None:
        left, top, right, bottom = region
        self.recipe = recipe
        self.crops = crops
        self.band = (max(0, left - SEAM_REACH), max(0, top - SEAM_REACH),
                     min(recipe.width, right + SEAM_REACH), min(recipe.height, bottom + SEAM_REACH))
        band_left, band_top, band_right, band_bottom = self.band
        self.size = band_bottom - band_top, band_right - band_left
        self.inner = (slice(top - band_top, bottom - band_top),
                      slice(left - band_left, right - band_left))
        self._hard: dict[int, np.ndarray] = {}
        self._value: dict[int, np.ndarray] = {}

    def _place(self, crop: np.ndarray, asset: Asset) -> np.ndarray:
        """A crop laid on the band: its own pixels in its box, zero outside it."""
        out = np.zeros(self.size, crop.dtype)
        x, y, width, height = asset.box
        band_left, band_top, band_right, band_bottom = self.band
        x0, y0 = max(x, band_left), max(y, band_top)
        x1, y1 = min(x + width, band_right), min(y + height, band_bottom)
        if x0 < x1 and y0 < y1:
            out[y0 - band_top:y1 - band_top, x0 - band_left:x1 - band_left] = \
                crop[y0 - y:y1 - y, x0 - x:x1 - x]
        return out

    def _bits(self, asset: Asset) -> np.ndarray:
        return self._place(self.crops.hit(asset), asset)

    def _coverage(self, hit: Asset, alpha: Asset | None) -> np.ndarray:
        """A shape's own coverage, 0 to 1: its soft edge if it has one, else its hard mask."""
        if alpha is not None:
            return self._place(self.crops.alpha(alpha), alpha).astype(np.float64) / OPAQUE
        return self._bits(hit).astype(np.float64)

    def base_hard(self, ident: int) -> np.ndarray:
        """A shape's hard pixels before its own cuts."""
        shape = self.recipe.shape(ident)
        if isinstance(shape, Photo):
            return np.ones(self.size, bool)
        if isinstance(shape, Compound):
            covered = np.zeros(self.size, bool)
            for part in shape.parts:
                covered |= self.hard(part)
            for edit in shape.edits:
                covered = np.where(self._bits(edit.region), self._bits(edit.mask), covered)
            return covered
        return self._bits(shape.hit)

    def hard(self, ident: int) -> np.ndarray:
        """A shape's hard pixels after its cuts: Document._seam's ``hard``."""
        known = self._hard.get(ident)
        if known is not None:
            return known
        covered = self.base_hard(ident)
        for cutter in self.recipe.shape(ident).cuts:
            covered = covered & ~self.hard(cutter)
        self._hard[ident] = covered
        return covered

    def _leaf(self, ident: int, shape: Leaf) -> np.ndarray:
        """A leaf's own coverage, 0 to 1."""
        return self._coverage(shape.hit, shape.alpha)

    def _edited(self, ident: int, shape: Compound, coverage: np.ndarray) -> np.ndarray:
        """A compound's coverage with its edits over its parts'."""
        for edit in shape.edits:
            coverage = np.where(self._bits(edit.region),
                                self._coverage(edit.mask, edit.alpha), coverage)
        return coverage

    def base_value(self, ident: int) -> np.ndarray:
        """A shape's coverage before its own cuts, 0 to 1."""
        shape = self.recipe.shape(ident)
        if isinstance(shape, Photo):
            return np.ones(self.size, np.float64)
        if isinstance(shape, Compound):
            coverage = np.zeros(self.size, np.float64)
            for part in shape.parts:
                coverage = np.maximum(coverage, self.value(part))
            coverage = np.maximum(coverage, self.fill(shape.parts))
            return self._edited(ident, shape, coverage)
        return self._leaf(ident, shape)

    def value(self, ident: int) -> np.ndarray:
        """A shape's coverage after its cuts, 0 to 1: Document._pixel_values's ``value``."""
        known = self._value.get(ident)
        if known is not None:
            return known
        coverage = self.base_value(ident)
        for cutter in self.recipe.shape(ident).cuts:
            coverage = coverage * (1 - self.value(cutter))
        self._value[ident] = coverage
        return coverage

    def _drawn_box(self, ident: int) -> Region:
        """A box around a shape's hard pixels, in band coordinates: its cuts only take some away."""
        height, width = self.size
        shape = self.recipe.shape(ident)
        if isinstance(shape, Photo):
            return 0, 0, width, height
        if isinstance(shape, Compound):
            boxes = [self._drawn_box(part) for part in shape.parts]
            boxes += [self._asset_box(edit.mask) for edit in shape.edits]
            boxes = [box for box in boxes if box[0] < box[2] and box[1] < box[3]]
            if not boxes:
                return 0, 0, 0, 0
            return (min(box[0] for box in boxes), min(box[1] for box in boxes),
                    max(box[2] for box in boxes), max(box[3] for box in boxes))
        return self._asset_box(shape.hit)

    def _asset_box(self, asset: Asset) -> Region:
        """A crop's box on the band, clipped to it; empty when it misses the band."""
        x, y, width, height = asset.box
        band_left, band_top, band_right, band_bottom = self.band
        left, top = max(x, band_left) - band_left, max(y, band_top) - band_top
        right = min(x + width, band_right) - band_left
        bottom = min(y + height, band_bottom) - band_top
        return left, top, max(left, right), max(top, bottom)

    def _grown(self, box: Region) -> Region:
        """A box grown by the seam's reach, clipped to the band."""
        height, width = self.size
        left, top, right, bottom = box
        return (max(0, left - SEAM_REACH), max(0, top - SEAM_REACH),
                min(width, right + SEAM_REACH), min(height, bottom + SEAM_REACH))

    def fill(self, pieces: Sequence[int]) -> np.ndarray:
        """The seam fill of a union of pieces: Document._seam's ``fill``.

        A seam needs two pieces' hard pixels within reach, so the fill is
        only worked out where two pieces' boxes, grown by the reach, meet.
        Each such rectangle reads its own neighbours: the same integers as
        over the whole band, at a fraction of the cost.

        A family is one input (seam_inputs): its pieces' hard pixels together,
        its value their largest. Pieces of one family never meet.
        """
        fill = np.zeros(self.size, np.float64)
        inputs = seam_inputs(pieces, self.recipe.family)
        input_of = {ident: index for index, members in enumerate(inputs) for ident in members}
        reach = {ident: self._grown(self._drawn_box(ident)) for ident in pieces}
        nearby = [ident for ident in pieces
                  if reach[ident][0] < reach[ident][2] and reach[ident][1] < reach[ident][3]]
        meetings = []
        for i, first in enumerate(nearby):
            for second in nearby[i + 1:]:
                if input_of[first] == input_of[second]:
                    continue
                a, b = reach[first], reach[second]
                meet = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
                if meet[0] < meet[2] and meet[1] < meet[3]:
                    meetings.append(meet)
        height, width = self.size
        if sum((right - left) * (bottom - top)
               for left, top, right, bottom in meetings) > width * height:
            # They overlap so much that one pass over the band costs less.
            meetings = [(0, 0, width, height)]
        for meet in meetings:
            left, top, right, bottom = self._grown(meet)
            window = slice(top, bottom), slice(left, right)
            hards = [np.logical_or.reduce([self.hard(ident)[window] for ident in members])
                     for members in inputs if any(ident in nearby for ident in members)]
            union_sums = _sums(np.logical_or.reduce(hards))
            best = np.maximum.reduce([_sums(hard) for hard in hards])
            added = np.zeros(union_sums.shape, np.float64)
            for members in inputs:
                added = added + np.maximum.reduce([self.value(ident)[window]
                                                   for ident in members])
            seam = np.where(union_sums > best, np.minimum(added, union_sums / SEAM_TOTAL), 0.)
            inner = (slice(meet[1] - top, meet[3] - top), slice(meet[0] - left, meet[2] - left))
            fill[meet[1]:meet[3], meet[0]:meet[2]] = seam[inner]
        return fill

    def selection(self) -> np.ndarray:
        """Result's coverage over the band, 0 to 1, before the photo's own alpha."""
        coverage: np.ndarray = np.zeros(self.size, np.float64)
        for ident in self.recipe.result:
            coverage = np.maximum(coverage, self.value(ident))
        selected: np.ndarray = np.maximum(coverage, self.fill(self.recipe.result))
        return selected

    def scale(self) -> np.ndarray | float:
        """What Result can be at most: the photo's own alpha byte, or OPAQUE."""
        source = self.recipe.source_alpha
        if source is None:
            return float(OPAQUE)
        return self._place(self.crops.alpha(source), source).astype(np.float64)

    def result(self) -> np.ndarray:
        """Result's alpha bytes over the rectangle, rounded once."""
        alpha = np.rint(self.scale() * self.selection())
        return alpha[self.inner].astype(np.uint8)


def result_alpha(recipe: Recipe, region: Region, crops: Crops) -> np.ndarray:
    """Result's alpha over one rectangle, as Document.result gives it pixel by pixel."""
    return _Band(recipe, crops, region).result()


def bands(width: int, height: int, rows: int = BAND_ROWS) -> Iterator[Region]:
    """The photo as full-width bands of ``rows`` rows, top to bottom."""
    for top in range(0, height, rows):
        yield 0, top, width, min(height, top + rows)


def render_alpha(recipe: Recipe, crops: Crops, cancel: threading.Event | None = None,
                 rows: int = BAND_ROWS) -> np.ndarray:
    """Result's alpha over the whole photo, ``rows`` rows at a time.

    Raises:
        RenderCanceled: ``cancel`` was set between two bands.
    """
    alpha = np.empty((recipe.height, recipe.width), np.uint8)
    for region in bands(recipe.width, recipe.height, rows):
        if cancel is not None and cancel.is_set():
            raise RenderCanceled()
        left, top, right, bottom = region
        alpha[top:bottom, left:right] = result_alpha(recipe, region, crops)
    return alpha


@dataclass(frozen=True)
class Layers:
    """What Edge quality refines Result from, over the whole photo (seg_edges).

    ``coverage`` is Result's before the photo's own alpha, uint8.
    ``source`` is that alpha (uint8), or None for an opaque photo.
    ``objects`` are each kept shape's hard pixels after its cuts, as
    (box, bool crop): they size the band around each. ``cutters`` are the
    hard pixels of everything cut out of a shape Result reads (bool HxW).
    """

    coverage: np.ndarray
    source: np.ndarray | None
    objects: tuple[tuple[Region, np.ndarray], ...]
    cutters: np.ndarray


def source_alpha(recipe: Recipe, crops: Crops) -> np.ndarray | None:
    """The photo's own alpha over the whole photo (uint8 HxW), or None for an opaque one."""
    source = recipe.source_alpha
    if source is None:
        return None
    # Clear outside its box, as _Band.scale places it.
    alpha = np.zeros((recipe.height, recipe.width), np.uint8)
    x, y, width, height = source.box
    alpha[y : y + height, x : x + width] = crops.alpha(source)
    return alpha


def _cutters_of(recipe: Recipe) -> set[int]:
    """Every shape cut out of a shape Result reads, at any depth."""
    found: set[int] = set()
    pending = list(recipe.result)
    seen: set[int] = set()
    while pending:
        ident = pending.pop()
        if ident in seen:
            continue
        seen.add(ident)
        shape = recipe.shape(ident)
        found.update(shape.cuts)
        if isinstance(shape, Compound):
            pending.extend(shape.parts)
    return found


class Role(Enum):
    """How a shape bears on Result: its pixels add to it, or take from it."""

    KEEPS = "keeps"     # Result, a compound's part, or what a cut is taken from
    CUTS = "cuts"       # cut out of a shape that keeps, or a part of such a cutter


def roles(recipe: Recipe) -> dict[int, set[Role]]:
    """Each shape Result reads, and how: a part shares its compound's role, a cutter takes
    the other one. A shape read both ways has both."""
    found: dict[int, set[Role]] = {}
    pending = [(ident, Role.KEEPS) for ident in recipe.result]
    while pending:
        ident, role = pending.pop()
        known = found.setdefault(ident, set())
        if role in known:
            continue
        known.add(role)
        shape = recipe.shape(ident)
        other = Role.CUTS if role is Role.KEEPS else Role.KEEPS
        pending.extend((cutter, other) for cutter in shape.cuts)
        if isinstance(shape, Compound):
            pending.extend((part, role) for part in shape.parts)
    return found


@dataclass(frozen=True)
class ResultIntent:
    """The rows' brush intent as Result sees it, over the whole photo (bool HxW, or None
    where no stroke said anything): edge_refine.intent_constraints and Specks read it."""

    inside: np.ndarray | None
    outside: np.ndarray | None
    footprint: np.ndarray | None


def result_intent(recipe: Recipe, crops: Crops, intents: Sequence[RowIntent]) -> ResultIntent:
    """What the rows' strokes (segment_recipe.RowIntent) decided about Result's pixels.

    A paint-in on a shape that keeps is Result's paint-in, and so is its disc;
    a paint-in on a cutter is Result's paint-out. Painting a cutter out
    decides nothing: what's under it may still be cut by another.
    """
    shape = recipe.height, recipe.width
    found: dict[str, np.ndarray] = {}

    def add(name: str, asset: Asset | None) -> None:
        if asset is None:
            return
        mask = found.setdefault(name, np.zeros(shape, bool))
        x, y, width, height = asset.box
        mask[y:y + height, x:x + width] |= crops.hit(asset)

    bearing = roles(recipe)
    for intent in intents:
        for role in bearing.get(intent.ident, ()):
            if role is Role.KEEPS:
                add("inside", intent.inside)
                add("outside", intent.outside)
                add("footprint", intent.footprint)
            else:
                add("outside", intent.inside)
    return ResultIntent(found.get("inside"), found.get("outside"), found.get("footprint"))


def render_layers(recipe: Recipe, crops: Crops, cancel: threading.Event | None = None,
                  rows: int = BAND_ROWS) -> Layers:
    """Result's coverage, the photo's alpha, the kept shapes and the cutters, ``rows`` at a time.

    Raises:
        RenderCanceled: ``cancel`` was set between two bands.
    """
    width, height = recipe.width, recipe.height
    coverage = np.empty((height, width), np.uint8)
    source = np.empty((height, width), np.uint8) if recipe.source_alpha is not None else None
    kept = {ident: np.zeros((height, width), bool) for ident in recipe.result}
    cutters = np.zeros((height, width), bool)
    cut_ids = _cutters_of(recipe)
    for region in bands(width, height, rows):
        if cancel is not None and cancel.is_set():
            raise RenderCanceled()
        left, top, right, bottom = region
        band = _Band(recipe, crops, region)
        coverage[top:bottom, left:right] = np.rint(band.selection() * OPAQUE)[band.inner]
        if source is not None:
            source[top:bottom, left:right] = np.asarray(band.scale())[band.inner]
        for ident, mask in kept.items():
            mask[top:bottom, left:right] = band.hard(ident)[band.inner]
        for ident in cut_ids:
            cutters[top:bottom, left:right] |= band.hard(ident)[band.inner]
    objects = []
    for mask in kept.values():
        ys, xs = np.nonzero(mask)
        if not len(xs):
            continue
        box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        objects.append((box, mask[box[1] : box[3], box[0] : box[2]].copy()))
    return Layers(coverage, source, tuple(objects), cutters)


@dataclass(frozen=True)
class EffectTile:
    """What an action does to Result over one rectangle: Document.effect_at, pixel by pixel.

    ``loss`` holds a Loss value a pixel; ``kept_by`` the rows that still
    keep, somewhere in the rectangle, a pixel the action takes from another
    row, in Result's order.
    """

    loss: np.ndarray
    kept_by: tuple[int, ...]


def effect_tile(current: Recipe, proposed: Recipe, region: Region, crops: Crops) -> EffectTile:
    """The effect of turning ``current`` into ``proposed``, over one rectangle."""
    if (current.width, current.height) != (proposed.width, proposed.height):
        raise RecipeFormatError("the two recipes are for photos of different sizes")
    old, new = _Band(current, crops, region), _Band(proposed, crops, region)
    before, after = old.result(), new.result()
    loss = np.full(before.shape, Loss.NONE.value, np.uint8)
    loss[after < before] = Loss.THINNED.value
    loss[(before > 0) & (after == 0)] = Loss.REMOVED.value
    was, now = current.result, proposed.result
    taken = np.zeros(before.shape, bool)
    for ident in was:
        then = old.value(ident)[old.inner]
        taken |= new.value(ident)[new.inner] < then if ident in now else then > 0
    taken &= after > 0
    scale = new.scale()
    if isinstance(scale, np.ndarray):
        scale = scale[new.inner]
    kept_by = tuple(
        ident for ident in now if ident in was and np.any(
            taken & (new.value(ident)[new.inner] == old.value(ident)[old.inner])
            & (np.rint(scale * new.value(ident)[new.inner]) == after)))
    return EffectTile(loss, kept_by)


def render_effect(current: Recipe, proposed: Recipe, crops: Crops, region: Region,
                  cancel: threading.Event | None = None, rows: int = BAND_ROWS) -> EffectTile:
    """An action's effect over a rectangle of the photo, ``rows`` rows at a time.

    Raises:
        RenderCanceled: ``cancel`` was set between two bands.
    """
    left, top, right, bottom = region
    loss = np.empty((bottom - top, right - left), np.uint8)
    kept: set[int] = set()
    for band_top in range(top, bottom, rows):
        if cancel is not None and cancel.is_set():
            raise RenderCanceled()
        band_bottom = min(bottom, band_top + rows)
        tile = effect_tile(current, proposed, (left, band_top, right, band_bottom), crops)
        loss[band_top - top:band_bottom - top] = tile.loss
        kept.update(tile.kept_by)
    return EffectTile(loss, tuple(ident for ident in proposed.result if ident in kept))
