"""Changes to Result that land where no view shows them.

An action can change Result away from where anyone is looking: an edit to a
cutter changes every object it cuts, and a find can land after the view has
moved on. The page asks before Apply, or toasts with Show, only when an
object's change is entirely off screen. A change someone can see needs no word.

Plain Python, like segment_document: it compares hard pixels, the masks
after cuts, so it never reads a soft edge. A pixel another kept object
still covers doesn't change Result, so it isn't a change here either: the
same rule as the hatch's "still kept by Shirt".
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import segment_paint as paint
from segment_document import WHOLE_PHOTO, Bounds, Document, Shape
from segment_geometry import HitMask


@dataclass(frozen=True)
class OffScreen:
    """Objects whose Result changed with none of the change on screen, and where it is.

    ``rows`` are in list order; ``box`` holds every changed pixel of theirs,
    as (left, top, right, bottom) source pixels, for Show.
    """

    rows: tuple[int, ...]
    box: Bounds


def _key(document: Document, ident: int) -> tuple[object, ...]:
    """Everything a kept row's pixels in Result depend on, to tell whether they changed."""
    if ident == WHOLE_PHOTO:
        return tuple((cut.cutter, document.shape_key(cut.cutter))
                     for _, cut in sorted(document.cuts.items()) if cut.base == WHOLE_PHOTO)
    return document.shape_key(ident)


def _pixels(document: Document, ident: int) -> HitMask:
    """A kept row's hard pixels in Result: its shape after its cuts."""
    if ident != WHOLE_PHOTO:
        return document.hard(ident, Shape.AFTER_CUTS)
    holes = paint.union(document.hard(cut.cutter, Shape.AFTER_CUTS)
                        for cut in document.cuts.values() if cut.base == WHOLE_PHOTO)
    return paint.subtract(paint.frame(document.width, document.height), holes)


def _either(a: HitMask, b: HitMask) -> HitMask:
    """The pixels exactly one of two masks covers."""
    return paint.union((paint.subtract(a, b), paint.subtract(b, a)))


def result_changes(before: Document, after: Document) -> dict[int, HitMask]:
    """Each kept row's pixels where Result gains or loses it, from ``before`` to ``after``.

    A row counts when it is kept in either document. Its pixels are the
    ones Result's hard coverage changes at and the row covers before or
    after; a row whose pixels didn't change, or whose change another kept
    row hides, is left out. In list order, Whole photo last.
    """
    was, now = before.contributors(), after.contributors()
    kept_before, kept_after = set(was), set(now)
    rows = (*was, *(ident for ident in now if ident not in kept_before))
    moved = [ident for ident in rows
             if ident not in kept_before or ident not in kept_after
             or _key(before, ident) != _key(after, ident)]
    if not moved:
        return {}
    old = {ident: _pixels(before, ident) if ident in kept_before else paint.EMPTY
           for ident in moved}
    new = {ident: _pixels(after, ident) if ident in kept_after else paint.EMPTY
           for ident in moved}
    region = paint.union((*old.values(), *new.values()))
    if not region.area:
        return {}
    # Rows that didn't move cover the same pixels in both: Result can't change under them.
    still = paint.union(paint.intersect(_pixels(after, ident), region)
                        for ident in now if ident not in old)
    flipped = paint.subtract(_either(paint.union(old.values()), paint.union(new.values())),
                             still)
    changes = {}
    for ident in sorted(moved, key=_order(before, after)):
        share = paint.intersect(flipped, paint.union((old[ident], new[ident])))
        if share.area:
            changes[ident] = share
    return changes


def _order(before: Document, after: Document) -> Callable[[int], tuple[int, int]]:
    """A sort key that puts rows in list order, the newest document's first, Whole photo last."""
    order = {ident: index for index, ident in enumerate((*after.order, *before.order))
             if ident != WHOLE_PHOTO}

    def key(ident: int) -> tuple[int, int]:
        return (1, 0) if ident == WHOLE_PHOTO else (0, order.get(ident, len(order)))
    return key


def _rectangle(bounds: Bounds) -> HitMask:
    left, top, right, bottom = bounds
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        return paint.EMPTY
    stride = (width + 7) // 8
    line = ((1 << width) - 1).to_bytes(stride, "little")
    return HitMask(left, top, width, height, line * height)


def _box(masks: Iterable[HitMask]) -> Bounds:
    masks = list(masks)
    return (min(mask.x for mask in masks), min(mask.y for mask in masks),
            max(mask.x + mask.width for mask in masks),
            max(mask.y + mask.height for mask in masks))


def off_screen(changes: Mapping[int, HitMask], visible: Sequence[Bounds]) -> OffScreen | None:
    """The rows whose change no visible rectangle shows any pixel of; None when every one shows.

    A row with some of its change on screen counts as seen: its change can
    be told from there, and a sliver past the edge isn't worth a word.
    """
    shown = [_rectangle(bounds) for bounds in visible]
    rows = tuple(ident for ident, mask in changes.items()
                 if not any(paint.intersect(mask, rectangle).area for rectangle in shown))
    if not rows:
        return None
    return OffScreen(rows, _box(changes[ident] for ident in rows))
