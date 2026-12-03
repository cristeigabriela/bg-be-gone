"""Split's parts, worked out in the worker (seg_split): which pixels of an object go where.

The window's Split mode sends the object's hard mask and what was done in
the mode so far; this answers each part's hard pixels and its territory:

1. **Cut lines** (a drag from outside across the object) take a 2 px line out
   of the hard mask first. 8-connected pixels can't leak through a line that
   wide; its own pixels go to the nearest side at the end.
2. **Islands** are the 8-connected pieces left. An island under the speck
   floor joins the part nearest it, unless a click promoted it.
3. **Marks** split an island by SAM (Decoder): each mark is decoded with ＋
   itself and − the island's other marks. It takes the largest of SAM's
   shapes that holds it, misses the other marks and leaves at least 10% of
   the island, unless "Other shape" chose another. A pixel goes to the mark
   with the highest positive logit, else to the nearest claimed pixel; a
   scrap cut off from its part joins the part it touches most.
4. **The rest mark:** while an island has one mark, and what that mark leaves
   is 5% of the island or more, a hollow mark at its deepest point takes it.
5. **Repaint drags** give the pixels they cover to their part, last, in order.
6. **Territories:** every pixel of the map box goes to the part whose hard
   pixel is nearest (segment_document.Territory).

NumPy and SciPy, the worker's.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

from segment_splitting import PartKind, RestMark

EIGHT = np.ones((3, 3), bool)
"""8-connectivity, as Separate pieces count."""

KEEP_SHARE = 0.10
"""A mark's shape must leave this share of its island to the other marks."""
REST_SHARE = 0.05
"""What one mark leaves must be this share of its island for a rest mark."""
SPECK_PIXELS = 64
SPECK_SHARE_OF_PHOTO = 0.0005
"""An island under max(SPECK_PIXELS, this share of the photo) is a speck: Find all's floor."""
SPECK_SHARE_OF_OBJECT = 0.05
"""...but never above this share of the object, so a small object's pieces stay pieces."""
LINE_RADIUS = 1.0
"""A cut line's half-width (px): 2 px across, which 8-connected pixels can't step over."""
REST = "rest"
"""The rest mark's id, before ":" and the id of the mark it came with."""


@dataclass(frozen=True)
class Mark:
    """A click in Split mode, in the map box's pixels. ``ident`` names its part.

    ``shape`` is "Other shape"'s choice among its candidates; None takes the rule's.
    """

    ident: str
    x: int
    y: int
    shape: int | None = None
    rest: RestMark = RestMark.SUGGESTED


@dataclass(frozen=True)
class Drag:
    """A repaint drag (to ``part``) or a cut line (``part`` None), in map box pixels."""

    points: tuple[tuple[float, float], ...]
    radius: float
    part: str | None = None


@dataclass(frozen=True)
class Part:
    """One part of the answer: its label in ``labels``, its id, and its mark's choices."""

    label: int
    ident: str
    mark: tuple[int, int] | None
    shapes: int = 0           # how many shapes "Other shape" can switch between
    shape: int = 0            # the one it shows
    kind: PartKind = PartKind.PIECE


@dataclass(frozen=True)
class Answer:
    """Every hard pixel's part (``labels``, 0 off the object) and every pixel's territory."""

    labels: np.ndarray
    territory: np.ndarray
    parts: tuple[Part, ...]
    speck_floor: int
    specks: np.ndarray          # the specks joined to a part, which a click promotes


# A mark's candidates: given (＋ point, − points), SAM's logits for each shape it answers,
# over the map box, in the decoder's order, with their scores.
Decoder = Callable[[tuple[int, int], Sequence[tuple[int, int]]],
                   Sequence[tuple[float, np.ndarray]]]


def speck_floor(photo_area: int, object_area: int) -> int:
    """The size under which an island is a speck."""
    floor = max(SPECK_PIXELS, round(SPECK_SHARE_OF_PHOTO * photo_area))
    return max(1, min(floor, round(SPECK_SHARE_OF_OBJECT * object_area)))


def stroke_pixels(drag: Drag, shape: tuple[int, int]) -> np.ndarray:
    """The pixels a drag's disc covers along its path."""
    height, width = shape
    covered = np.zeros(shape, bool)
    points = drag.points
    if not points:
        return covered
    segments = list(zip(points, points[1:])) or [(points[0], points[0])]
    for (x0, y0), (x1, y1) in segments:
        left = int(np.floor(min(x0, x1) - drag.radius - 1))
        right = int(np.ceil(max(x0, x1) + drag.radius + 2))
        top = int(np.floor(min(y0, y1) - drag.radius - 1))
        bottom = int(np.ceil(max(y0, y1) + drag.radius + 2))
        left, top = max(0, left), max(0, top)
        right, bottom = min(width, right), min(height, bottom)
        if left >= right or top >= bottom:
            continue
        py, px = np.mgrid[top:bottom, left:right] + 0.5
        dx, dy = x1 - x0, y1 - y0
        length = dx * dx + dy * dy
        t = np.clip(((px - x0) * dx + (py - y0) * dy) / length, 0, 1) if length else 0.0
        near = (px - (x0 + t * dx)) ** 2 + (py - (y0 + t * dy)) ** 2 <= drag.radius ** 2
        covered[top:bottom, left:right] |= near
    return covered


def nearest_fill(labels: np.ndarray, where: np.ndarray | None = None) -> np.ndarray:
    """Each pixel (of ``where``, every one by default) the label of its nearest labelled
    pixel."""
    if not labels.any():
        return labels.copy()
    _, (iy, ix) = ndimage.distance_transform_edt(labels == 0, return_indices=True)
    filled = labels[iy, ix]
    return filled if where is None else np.where(where, filled, labels)


def deepest(mask: np.ndarray) -> tuple[int, int]:
    """The pixel (x, y) furthest inside ``mask``."""
    depth = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(int(depth.argmax()), depth.shape)
    return int(x), int(y)


@dataclass(frozen=True)
class _Shape:
    logits: np.ndarray
    shapes: int
    shape: int


def _shape(island: np.ndarray, mark: Mark, others: Sequence[Mark], decode: Decoder) -> _Shape:
    """A mark's shape: "Other shape"'s, else the largest that holds it, misses the other
    marks and leaves KEEP_SHARE of the island."""
    found = decode((mark.x, mark.y), [(other.x, other.y) for other in others])
    size = int(island.sum())
    holding = []
    for score, logits in found:
        inside = (logits > 0) & island
        if inside[mark.y, mark.x]:
            holding.append((score, logits, inside))
    if not holding:            # no shape holds the click: the decoder's best, as decode gives
        score, logits = max(found, key=lambda entry: entry[0])
        return _Shape(logits, 0, 0)
    holding.sort(key=lambda entry: -int(entry[2].sum()))     # largest first
    if mark.shape is not None:
        index = mark.shape % len(holding)
        return _Shape(holding[index][1], len(holding), index)

    def misses(inside: np.ndarray) -> bool:
        return not any(inside[other.y, other.x] for other in others)

    for index, (_score, logits, inside) in enumerate(holding):
        if misses(inside) and int(inside.sum()) <= (1 - KEEP_SHARE) * size:
            return _Shape(logits, len(holding), index)
    for index in range(len(holding) - 1, -1, -1):        # the smallest that misses the others
        if misses(holding[index][2]):
            return _Shape(holding[index][1], len(holding), index)
    return _Shape(holding[-1][1], len(holding), len(holding) - 1)


def _claim(island: np.ndarray, marks: Sequence[Mark],
           shapes: Sequence[_Shape]) -> np.ndarray:
    """Labels 1..len(marks) by the highest positive logit; 0 where none is positive."""
    stack = np.stack([shape.logits for shape in shapes])
    labels = np.where((stack.max(0) > 0) & island, stack.argmax(0) + 1, 0)
    for index, mark in enumerate(marks):
        labels[mark.y, mark.x] = index + 1
    return labels


def _finish(island: np.ndarray, labels: np.ndarray, count: int) -> np.ndarray:
    """Unclaimed pixels to the nearest claimed one; scraps to the part they touch most."""
    labels = np.where(island, nearest_fill(labels), 0)
    for label in range(1, count + 1):
        pieces, found = ndimage.label(labels == label, structure=EIGHT)
        if found < 2:
            continue
        sizes = ndimage.sum(labels == label, pieces, range(1, found + 1))
        main = int(np.argmax(sizes)) + 1
        for piece in range(1, found + 1):
            if piece == main:
                continue
            scrap = pieces == piece
            ring = ndimage.binary_dilation(scrap, EIGHT) & ~scrap & island
            around = np.bincount(labels[ring], minlength=count + 1)
            around[label] = 0
            if around.any():
                labels[scrap] = around.argmax()
    return labels


def _island_parts(island: np.ndarray, marks: Sequence[Mark],
                  decode: Decoder) -> tuple[np.ndarray, list[Part]]:
    """One island split by its marks (labels 1..n), with a rest mark when one is due."""
    def decoded(marks: Sequence[Mark]) -> list[_Shape]:
        return [_shape(island, mark, [other for other in marks if other is not mark], decode)
                for mark in marks]

    marks = list(marks)
    shapes = decoded(marks)
    labels = _claim(island, marks, shapes)
    kinds = [PartKind.CLICK]
    if len(marks) == 1 and marks[0].rest is RestMark.SUGGESTED:
        left = island & (labels == 0)
        if left.sum() >= REST_SHARE * island.sum():
            x, y = deepest(left)
            marks.append(Mark(f"{REST}:{marks[0].ident}", x, y))
            shapes = decoded(marks)
            labels = _claim(island, marks, shapes)
            kinds.append(PartKind.REST)
    labels = _finish(island, labels, len(marks))
    kinds += [PartKind.CLICK] * (len(marks) - len(kinds))
    parts = [Part(index + 1, mark.ident, (mark.x, mark.y), shape.shapes, shape.shape, kind)
             for index, (mark, shape, kind) in enumerate(zip(marks, shapes, kinds, strict=True))]
    return labels, parts


def split(hard: np.ndarray, marks: Sequence[Mark], drags: Sequence[Drag], decode: Decoder,
          photo_area: int) -> Answer:
    """Split's parts of ``hard`` (bool, over the map box), from the mode's gestures."""
    lines = np.zeros(hard.shape, bool)
    for drag in drags:
        if drag.part is None:
            lines |= stroke_pixels(drag, hard.shape)
    cut = hard & ~lines
    islands, count = ndimage.label(cut, structure=EIGHT)
    sizes = np.bincount(islands.ravel(), minlength=count + 1)
    floor = speck_floor(photo_area, int(hard.sum()))
    labels = np.zeros(hard.shape, np.int32)
    specks = np.zeros(hard.shape, bool)
    parts: list[Part] = []
    by_island: dict[int, list[Mark]] = {}
    for mark in marks:
        if 0 <= mark.y < hard.shape[0] and 0 <= mark.x < hard.shape[1] \
                and islands[mark.y, mark.x]:
            by_island.setdefault(int(islands[mark.y, mark.x]), []).append(mark)
    # In raster order of each island's first pixel: the order parts are listed in.
    firsts = ndimage.minimum(np.arange(islands.size).reshape(islands.shape), islands,
                             range(1, count + 1)) if count else []
    for island_id in sorted(range(1, count + 1), key=lambda k: firsts[k - 1]):
        island = islands == island_id
        own = by_island.get(island_id, [])
        first = int(firsts[island_id - 1])
        y, x = divmod(first, hard.shape[1])
        if sizes[island_id] < floor and not own:
            specks |= island                  # a speck: it joins the nearest part
            continue
        if not own or sizes[island_id] < floor:   # a promoted speck is one part, its click's
            label = len(parts) + 1
            labels[island] = label
            ident = own[0].ident if own else f"island:{x},{y}"
            if own:
                parts.append(Part(label, ident, (own[0].x, own[0].y), kind=PartKind.CLICK))
            else:
                parts.append(Part(label, ident, None))
            continue
        found, island_parts = _island_parts(island, own, decode)
        base = len(parts)
        labels[island] = found[island] + base
        parts.extend(replace(part, label=part.label + base) for part in island_parts)
    # Specks and the cut lines' own pixels go to the nearest part.
    if parts:
        labels = np.where(hard & (labels == 0), nearest_fill(labels), labels)
    else:                                         # nothing but specks: one part of them all
        labels[hard] = 1
        ys, xs = np.nonzero(hard)
        parts.append(Part(1, f"island:{int(xs[0])},{int(ys[0])}" if len(xs) else "island",
                          None))
    by_ident = {part.ident: part.label for part in parts}
    for drag in drags:
        if drag.part is not None and drag.part in by_ident:
            labels[stroke_pixels(drag, hard.shape) & hard] = by_ident[drag.part]
    # A repaint can empty a part: it leaves the answer.
    present = [part for part in parts if (labels == part.label).any()]
    if len(present) != len(parts):
        renumber = np.zeros(len(parts) + 1, np.int32)
        for index, part in enumerate(present, 1):
            renumber[part.label] = index
        labels = renumber[labels]
        present = [replace(part, label=index) for index, part in enumerate(present, 1)]
    return Answer(labels, nearest_fill(labels), tuple(present), floor, specks)
