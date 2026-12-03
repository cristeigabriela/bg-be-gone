"""A refined Result handed back to the rows it is made of: each row's own refined edge.

A refine solves Result's one trimap, so two kept objects that touch keep
their seam closed. Each row then gets its share of the solved coverage S,
so Source can show it and later strokes paint on top of it. Recomposed
through the recipe, the shares give S back within one level.

The walk, from Result down (the committee's rules, in this order):

- A shape with cuts first takes a target V for what it is before them:
  the solved value on its zone and where it covers, outside the cutters'
  regions; inside them, max(its input, solved).
- A compound's edit layer takes V over its region; its parts keep their
  input under it.
- Siblings in a union (Result's rows, a compound's parts) each take V where
  their own input covers, and on their zone where no other's does. On a
  seam-fill pixel the one with the larger input takes it, the others 0.
  Pieces of a Split's family are one input to the seam test, as Result
  fills it; the rows refined leave theirs first (Recipe.alone), as their
  own edges show alone.
- Cutters go last, in cut order, each against the others' updated values:
  cutter = 1 - min(S / that, 1), where ``that`` is what the cut leaves.

Every share is stored as bytes before the next step reads it, as crop
files hold them. NumPy, the worker's: the window keeps plain Python.
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from edge_refine import Plan, window_count
from segment_document import OPAQUE, seam_inputs
from segment_recipe import Compound, Leaf, Photo, Recipe, UnknownShapeError
from segment_render import Crops, Region, _Band, _sums


def _q8(values: np.ndarray) -> np.ndarray:
    """A 0..1 value as a crop holds it: one byte."""
    return np.rint(np.clip(values, 0.0, 1.0) * OPAQUE) / OPAQUE


@dataclass(frozen=True)
class Layer:
    """A compound's edit layer after a refine: inside ``region`` it is ``values``."""

    region: np.ndarray  # bool, over the band
    values: np.ndarray  # 0..1, over the band


@dataclass(frozen=True)
class Shares:
    """What each row takes over one band (_Band.band): a leaf's own coverage before its
    cuts, and a compound's edit layer. Rows not here keep their input."""

    band: Region
    leaves: Mapping[int, np.ndarray]
    layers: Mapping[int, Layer]


class _Recomposed(_Band):
    """A band evaluated with the shares in place of the rows' inputs."""

    def __init__(self, recipe: Recipe, crops: Crops, region: Region,
                 leaves: Mapping[int, np.ndarray], layers: Mapping[int, Layer]) -> None:
        super().__init__(recipe, crops, region)
        self._leaves = leaves
        self._layers = layers

    def _leaf(self, ident: int, shape: Leaf) -> np.ndarray:
        found = self._leaves.get(ident)
        return found if found is not None else super()._leaf(ident, shape)

    def _edited(self, ident: int, shape: Compound, coverage: np.ndarray) -> np.ndarray:
        coverage = super()._edited(ident, shape, coverage)
        layer = self._layers.get(ident)
        return coverage if layer is None else np.where(layer.region, layer.values, coverage)


class _Walk:
    """One hand-back over one band: the rules, from Result down."""

    def __init__(self, recipe: Recipe, crops: Crops, region: Region,
                 solved: np.ndarray, unknown: np.ndarray, reach: int) -> None:
        self.recipe, self.crops, self.region = recipe, crops, region
        self.inputs = _Band(recipe, crops, region)
        left, top, right, bottom = self.inputs.band
        self.solved = np.asarray(solved, np.float64)[top:bottom, left:right] / OPAQUE
        self.unknown = np.asarray(unknown, bool)[top:bottom, left:right]
        self.reach = reach
        self.leaves: dict[int, np.ndarray] = {}
        self.layers: dict[int, Layer] = {}

    def zone(self, hard: np.ndarray) -> np.ndarray:
        """The undecided pixels along a shape's hard edge."""
        return self.unknown & (window_count(hard, self.reach) > 0)

    def now(self) -> _Recomposed:
        return _Recomposed(self.recipe, self.crops, self.region, self.leaves, self.layers)

    def union(self, idents: tuple[int, ...], target: np.ndarray, where: np.ndarray) -> None:
        """Rules 1-2: siblings share ``target`` where ``where`` holds; elsewhere they keep
        their input."""
        if not idents:
            return
        inputs = [self.inputs.value(ident) for ident in idents]
        hards = [self.inputs.hard(ident) for ident in idents]
        shares = []
        for index, (own, hard) in enumerate(zip(inputs, hards, strict=True)):
            others = [value for at, value in enumerate(inputs) if at != index]
            other = np.maximum.reduce(others) if others else np.zeros_like(own)
            takes = ((own > 0) | (self.zone(hard) & ~(other > 0))) & where
            shares.append(np.where(takes, target, own))
        # A family is one input to the seam test, as Result fills it (seam_inputs).
        families = seam_inputs(idents, self.recipe.family)
        if len(families) > 1:
            joined = [np.logical_or.reduce([hards[idents.index(ident)] for ident in members])
                      for members in families]
            seam = (_sums(np.logical_or.reduce(joined))
                    > np.maximum.reduce([_sums(hard) for hard in joined])) & where
            # The largest input wins: a family's value is its largest piece's, so that piece.
            winner = np.argmax(np.stack(inputs), axis=0)     # the first of equals
            for index in range(len(shares)):
                shares[index] = np.where(seam, np.where(winner == index, target, 0.0),
                                         shares[index])
        for ident, share in zip(idents, shares, strict=True):
            self.settle(ident, _q8(share))

    def settle(self, ident: int, target: np.ndarray) -> None:
        """A shape takes ``target`` for its value after its cuts: rule 4, then its own."""
        shape = self.recipe.shape(ident)
        if not shape.cuts:
            self.base(ident, target)
            return
        before = self.inputs.base_value(ident)
        inputs = {cutter: self.inputs.value(cutter) for cutter in shape.cuts}
        regions = {cutter: self.zone(self.inputs.hard(cutter)) | (inputs[cutter] > 0)
                   for cutter in shape.cuts}
        any_cut = np.logical_or.reduce(list(regions.values()))
        takes = (self.zone(self.inputs.base_hard(ident)) | (before > 0)) & ~any_cut
        wanted = np.where(takes, target, before)
        wanted = np.where(any_cut, np.maximum(before, target), wanted)
        self.base(ident, _q8(wanted))
        left = self.now().base_value(ident)
        new = dict(inputs)
        for cutter in shape.cuts:
            that = left.copy()
            for other in shape.cuts:
                if other != cutter:
                    that = that * (1 - new[other])
            where = regions[cutter] & (that > 0)
            ratio = np.divide(target, that, out=np.ones_like(that), where=where)
            new[cutter] = _q8(np.where(where, 1 - np.minimum(ratio, 1.0), new[cutter]))
        for cutter in shape.cuts:
            self.settle(cutter, new[cutter])

    def base(self, ident: int, target: np.ndarray) -> None:
        """A shape takes ``target`` for its value before its cuts."""
        shape = self.recipe.shape(ident)
        if isinstance(shape, Photo):
            return                          # every pixel already: nothing to hand back
        if isinstance(shape, Leaf):
            self.leaves[ident] = target
            return
        region = np.zeros(self.inputs.size, bool)
        for edit in shape.edits:
            region |= self.inputs._bits(edit.region)
        if region.any():
            self.layers[ident] = Layer(region, np.where(region, target, 0.0))
        self.union(shape.parts, target, ~region)


def hand_back(recipe: Recipe, crops: Crops, region: Region, solved: np.ndarray,
              unknown: np.ndarray, reach: int) -> Shares:
    """Each row's share of a solved Result over ``region`` (left, top, right, bottom).

    Args:
        recipe: Result as the refine read it, strokes and all.
        crops: its crop files.
        region: where the shares are worked out; rows keep their input outside it.
        solved: the refined coverage over the whole photo (uint8 HxW), before the photo's
            own alpha.
        unknown: the trimap's undecided pixels over the whole photo (bool HxW).
        reach: the band's reach (px): a shape's zone is the undecided pixels this near
            its hard edge.
    """
    walk = _Walk(recipe, crops, region, solved, unknown, reach)
    everywhere = np.ones(walk.inputs.size, bool)
    walk.union(recipe.result, walk.solved, everywhere)
    return Shares(walk.inputs.band, dict(walk.leaves), dict(walk.layers))


EDGE_VERSION = 1
"""Changes when the refine or the hand-back gives other pixels for the same inputs: every
row's key changes with it, so no accepted edge outlives it."""


def scope_of(recipe: Recipe, asked: Sequence[int]) -> tuple[int, ...]:
    """The rows a refine of ``asked`` hands its edge to: each, its parts and its cutters,
    all the way down. A row Result doesn't read has no edge there: it's left out.

    A cutter's rim is the shape's edge too, and a group's edge is its parts'.
    """
    found: list[int] = []
    todo = list(asked)
    while todo:
        ident = todo.pop(0)
        if ident in found:
            continue
        try:
            shape = recipe.shape(ident)
        except UnknownShapeError:
            continue
        found.append(ident)
        if isinstance(shape, Compound):
            todo.extend(shape.parts)
        todo.extend(shape.cuts)
    return tuple(found)


def zones(recipe: Recipe, crops: Crops, idents: Sequence[int], unknown: np.ndarray,
          reach: int) -> dict[int, np.ndarray]:
    """Each row's zone (bool HxW): the undecided pixels within ``reach`` of its hard pixels."""
    band = _Band(recipe, crops, (0, 0, recipe.width, recipe.height))
    return {ident: unknown & (window_count(band.hard(ident), reach) > 0) for ident in idents}


def row_keys(recipe: Recipe, crops: Crops, planned: Plan, found: Mapping[int, np.ndarray],
             model: str, image_key: str) -> dict[int, str]:
    """Each row's key: what its refined edge read. The algorithm's version, the model (the
    level), the picture, and per tile along its zone: the tile's key (its trimap) and every
    shape's value and hard pixels there (the hand-back's inputs).

    A change away from those tiles keeps the key; one inside them changes it.
    """
    band = _Band(recipe, crops, (0, 0, recipe.width, recipe.height))
    inputs: dict[int, bytes] = {}

    def tile_inputs(index: int) -> bytes:
        known = inputs.get(index)
        if known is not None:
            return known
        left, top, right, bottom = planned.tiles[index]
        digest = hashlib.sha256()
        for ident, _shape in recipe.shapes:
            hard = band.hard(ident)[top:bottom, left:right]
            value = _q8(band.value(ident)[top:bottom, left:right])
            if hard.any() or value.any():
                digest.update(f"{ident}\0".encode())
                digest.update(np.packbits(hard).tobytes())
                digest.update(np.rint(value * OPAQUE).astype(np.uint8).tobytes())
        inputs[index] = known = digest.digest()
        return known

    keys = {}
    for ident, zone in found.items():
        digest = hashlib.sha256(f"{EDGE_VERSION}\0{model}\0{image_key}\0".encode())
        for index, (rect, key) in enumerate(zip(planned.tiles, planned.keys, strict=True)):
            left, top, right, bottom = rect
            if zone[top:bottom, left:right].any():
                digest.update(key.encode())
                digest.update(tile_inputs(index))
        keys[ident] = digest.hexdigest()
    return keys


@dataclass(frozen=True)
class Edge:
    """A row's refined edge, as a crop: a leaf's coverage before its cuts, or a group's
    edit layer over its edits' region (0 outside it)."""

    box: tuple[int, int, int, int]  # x, y, width, height
    pixels: bytes  # one byte a pixel, row by row


def _crop_of(canvas: np.ndarray, left: int, top: int) -> Edge | None:
    """``canvas`` (uint8, its corner at left, top) trimmed to its nonzero pixels."""
    ys, xs = np.nonzero(canvas)
    if not len(xs):
        return None
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    box = (left + x0, top + y0, x1 - x0, y1 - y0)
    return Edge(box, np.ascontiguousarray(canvas[y0:y1, x0:x1]).tobytes())


def edges_of(recipe: Recipe, crops: Crops, shares: Shares, idents: Sequence[int],
             exactly: np.ndarray) -> dict[int, Edge]:
    """The refined edge of each of ``idents`` that keeps one: its input, with its share over
    the pixels the refine gave exactly (``exactly``, bool HxW).

    A group without edits keeps none: its parts carry its edge. Whole photo keeps none.
    """
    left, top, right, bottom = shares.band
    here = exactly[top:bottom, left:right]
    found = {}
    for ident in idents:
        shape = recipe.shape(ident)
        if isinstance(shape, Leaf) and ident in shares.leaves:
            asset = shape.alpha or shape.hit
            x, y, width, height = asset.box
            x0, y0 = min(x, left), min(y, top)
            x1, y1 = max(x + width, right), max(y + height, bottom)
            canvas = np.zeros((y1 - y0, x1 - x0), np.uint8)
            own = (crops.alpha(shape.alpha) if shape.alpha is not None
                   else crops.hit(shape.hit).astype(np.uint8) * OPAQUE)
            canvas[y - y0:y + height - y0, x - x0:x + width - x0] = own
            share = np.rint(shares.leaves[ident] * OPAQUE).astype(np.uint8)
            inside = canvas[top - y0:bottom - y0, left - x0:right - x0]
            inside[here] = share[here]
            edge = _crop_of(canvas, x0, y0)
        elif isinstance(shape, Compound) and ident in shares.layers:
            edge = _layer_edge(recipe, crops, ident, shape, shares, here)
        else:
            continue
        if edge is not None:
            found[ident] = edge
    return found


def _layer_edge(recipe: Recipe, crops: Crops, ident: int, shape: Compound, shares: Shares,
                here: np.ndarray) -> Edge | None:
    """A group's edit layer, refined where ``here`` holds (over shares.band)."""
    boxes = [edit.region.box for edit in shape.edits]
    x0 = min(x for x, _, _, _ in boxes)
    y0 = min(y for _, y, _, _ in boxes)
    x1 = max(x + width for x, _, width, _ in boxes)
    y1 = max(y + height for _, y, _, height in boxes)
    band = _Band(recipe, crops, (x0, y0, x1, y1))
    region = np.zeros(band.size, bool)
    for edit in shape.edits:
        region |= band._bits(edit.region)
    values = np.where(region, band.base_value(ident), 0.0)[band.inner]
    region = region[band.inner]
    canvas = np.rint(values * OPAQUE).astype(np.uint8)
    left, top, right, bottom = shares.band
    layer = shares.layers[ident]
    # Where the layer's band and this box overlap, the refined values stand.
    ox0, oy0 = max(left, x0), max(top, y0)
    ox1, oy1 = min(right, x1), min(bottom, y1)
    if ox0 < ox1 and oy0 < oy1:
        mine = (slice(oy0 - y0, oy1 - y0), slice(ox0 - x0, ox1 - x0))
        theirs = (slice(oy0 - top, oy1 - top), slice(ox0 - left, ox1 - left))
        take = here[theirs] & layer.region[theirs] & region[mine]
        refined = np.rint(layer.values[theirs] * OPAQUE).astype(np.uint8)
        canvas[mine][take] = refined[take]
    return _crop_of(canvas, x0, y0)


def recomposed(recipe: Recipe, crops: Crops, region: Region, shares: Shares) -> np.ndarray:
    """Result's coverage over ``region`` (uint8) with ``shares`` in place of the inputs:
    what the shares give back, to check against the solved coverage."""
    band = _Recomposed(recipe, crops, region, shares.leaves, shares.layers)
    return np.rint(band.selection() * OPAQUE)[band.inner].astype(np.uint8)
