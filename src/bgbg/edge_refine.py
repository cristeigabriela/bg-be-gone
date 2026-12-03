"""ViTMatte's half of Edge quality, without the model: trimaps, tiles, colors.

The worker's. Refined and Finest solve a mask's edge again with ViTMatte,
in a band around it. Everything here is NumPy (and SciPy), so it is tested
on the CPU with a stand-in for the model (engines/torch_vitmatte.py runs
the real one).

The steps, in order (``plan``, then ``refine``, run them):
- ``trimap``: the band either side of the mask's hard edge, and wherever
  the mask is unsure, grown by the band. Each object gets the band its own
  size asks for, so keeping another object never changes this one's.
  ``BandShape`` says how far it reaches: Segment's the whole band, Single's
  a narrow one, wide only where the cut-out model was unsure.
- ``Constraints``: what the app already knows beats the model. Definite
  pixels (a stroke that fully covers them, the photo's own transparency,
  the inside of a cut) and holes too thin to refine stay as they are.
- The opening rule: beside a narrow opening (a crack between two kept
  objects, a stroke), the band reaches only about as deep as the opening
  is wide, so ViTMatte can't widen it into a see-through stripe.
- ``tiles``: ViTMatte runs in tiles on a grid anchored to the image, only
  where the band is, each cached under exactly what it reads. A small edit
  or a touching keep solves only the tiles whose inputs changed.
- The haze fallback: where ViTMatte made a long, smooth fade the model's
  own edge never had, the refined edge goes back toward the model's.
- colors: under the band, the foreground's own colors, estimated per tile
  over a margin, so a soft edge carries the subject's color, not the
  background's.
- ``with_source``: the photo's own alpha, multiplied in once, at the end.

On Segment the mask is Result itself, so only edges between kept pixels and
transparency are in the band: a seam between nested kept objects is opaque
on both sides and stays as it is, and the edge a cut leaves is refined.
"""

from __future__ import annotations

import enum
import hashlib
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar

import numpy as np

UNKNOWN = 128
"""A trimap's undecided byte; 0 is cut and 255 kept."""
CUT, KEPT = 0, 255

HARD = 128
"""A soft mask's byte from which a pixel is kept, as everywhere in the app."""

# The band around the hard edge, as a share of its object's longer side.
# Measured on the trial's photos (cat, hair, fur, lace, fern, 4K):
SINGLE_BAND = 0.015
"""Single and Batch, around BiRefNet's edge: Soft's band (segmentation.MATTE_BAND)."""
SEGMENT_BAND = 0.015
"""Segment, around Result's edge: Soft's too. Twice that left thin parts (legs, fern
leaflets) all unknown, and ViTMatte erased them."""
BAND_MIN = 4
"""...and at least this many px."""
NARROW_DIVISOR = 4
"""BandShape.NARROW_SOFT's narrow band is an object's band over this, at least BAND_MIN."""
THIN_PAST_NARROW = 2
"""A part is thin under this many px past the narrow band in radius: the contour's px on
its side, and the first radius the narrow bands no longer cover."""


class BandShape(enum.Enum):
    """How far the undecided band reaches from a mask's hard edge (the band trial's variants).

    BiRefNet's alpha is soft only where it was unsure, so Single's band
    can be narrow elsewhere: the trial halved the gray haze ViTMatte left
    on its solid edges, and kept 0.89-0.93 of the strand detail. SAM's
    alpha is 2-3 px soft everywhere, so softness can't tell strands from
    solid edges there: Segment keeps the whole band.
    """

    WHOLE = "whole"
    """The object's band everywhere: Segment's, around Result."""
    NARROW_SOFT = "narrow+soft"
    """A narrow band (the object's over NARROW_DIVISOR) around the hard edge, and the
    object's band around the model's unsure pixels that lie past it, where it left
    something out within that band: Single's and Batch's."""


UNSURE_LOW, UNSURE_HIGH = 5, 250
"""Soft mask bytes strictly between these are unsure, and widen the band around them."""

TINY_HOLE = 16
"""A hole of this many pixels or fewer stays a hole, whole: ViTMatte would fill it."""

TILE = 1024
"""A tile's side, in px: ViTMatte runs on one tile at a time."""
OVERLAP = 128
"""How far neighboring tiles overlap; they're blended across it, and colors read this far
past their tile."""

SOLID = 250
"""A model's coverage from which a pixel counts as solid, for the see-through check."""
SEE_THROUGH = 96
"""...and a refined coverage under which such a pixel has become see-through (more than
62% lost). At 191, Finest's softened fur rims scored like a broken drawing.

NOTE: tuned with edgequality.SEE_THROUGH_WARN on one real broken drawing and
Segment's band breaks, against the lab's photos; the margins are thin."""

# The haze fallback, as the band trial measured it on 13 public cases. Per pixel of the
# model's hard edge, over a window of its band: how much one direction the refined alpha's
# gradients share (coherence: near 1 on a smooth ramp, well under it across strands), and
# how much wider its 10-90% ramp is than the model's own.
COHERENT_LOW, COHERENT_HIGH = 0.88, 0.94
"""Coherence from which the fallback starts, and at which it's whole."""
WIDENED_LOW, WIDENED_HIGH = 2.0, 3.0
"""Ramp width over the model's own from which the fallback starts, and at which it's whole."""
RAMP_LOW, RAMP_HIGH = 26, 229
"""10% and 90% alpha, in bytes: a ramp's pixels are between them."""
COHERENCE_SIGMA = 1.0
"""The Gaussian the refined alpha is smoothed with before its gradients are taken."""
SMOOTHING_REACH = 8
"""Px past its windows the fallback reads: the Gaussian's 4 sigma, the gradient's 1, spare."""

# A rectangle as (left, top, right, bottom).
Rect = tuple[int, int, int, int]
# ViTMatte on one tile: RGB uint8 (h, w, 3) and trimap uint8 (h, w) -> alpha float (h, w), 0 to 1.
Infer = Callable[[np.ndarray, np.ndarray], np.ndarray]
# The foreground's colors under an alpha: RGB float (h, w, 3) and alpha float (h, w), both
# 0 to 1 -> RGB float (h, w, 3), 0 to 1 (pymatting's estimate_foreground_ml in the worker).
Estimate = Callable[[np.ndarray, np.ndarray], np.ndarray]


class RefineCanceled(Exception):
    """A cancel arrived: while the trimap was made, between two tiles, or between two
    tiles' colors."""

    def __init__(self) -> None:
        super().__init__("edge refinement canceled")


class Flag(Protocol):
    """A cancel: a threading.Event, or anything else that says whether it is set."""

    def is_set(self) -> bool: ...


def _check(cancel: Flag | None) -> None:
    """Raise RefineCanceled if ``cancel`` is set."""
    if cancel is not None and cancel.is_set():
        raise RefineCanceled()


class _Either:
    """Set once either of two flags is."""

    def __init__(self, first: Flag | None, second: Flag) -> None:
        self._flags = [flag for flag in (first, second) if flag is not None]

    def is_set(self) -> bool:
        return any(flag.is_set() for flag in self._flags)


Answer = TypeVar("Answer")


class Beside(Generic[Answer]):
    """``work(halt)`` on a thread of its own while the caller goes on: CPU work beside the
    GPU's tiles, or beside other CPU work that waits in C.

    ``halt`` is set once the request's ``cancel`` is, or ``stop`` is called;
    ``work`` checks it between its steps (``_check``), so it ends soon after,
    without anyone waiting for it. ``wait`` gives its answer, or raises what
    it raised.
    """

    def __init__(self, name: str, work: Callable[[Flag], Answer], cancel: Flag | None) -> None:
        self._stopped = threading.Event()
        self._answer: Answer | None = None
        self._error: BaseException | None = None
        self.thread = threading.Thread(
            target=self._run, args=(work, _Either(cancel, self._stopped)), name=name, daemon=True
        )
        self.thread.start()

    def _run(self, work: Callable[[Flag], Answer], halt: Flag) -> None:
        try:
            self._answer = work(halt)
        except BaseException as err:  # noqa: BLE001  (raised again in wait)
            self._error = err

    def wait(self) -> Answer:
        self.thread.join()
        if self._error is not None:
            raise self._error
        return self._answer  # type: ignore[return-value]  (set, as work returned)

    def stop(self) -> None:
        """Its answer isn't wanted: it ends at its next check."""
        self._stopped.set()


def window_count(mask: np.ndarray, r: int) -> np.ndarray:
    """How many pixels of each (2r+1)-square window around a pixel are set.

    Past the edges the mask goes on as it is, so a subject the frame cuts
    off isn't eaten into there (segmentation._window_count's rule).
    """
    padded = np.pad(mask.astype(np.int32), ((r + 1, r), (r + 1, r)), mode="edge")
    padded[0, :] = 0
    padded[:, 0] = 0
    s = padded.cumsum(0).cumsum(1)
    k = 2 * r + 1
    return s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]


def band_px(hard: np.ndarray, share: float = SINGLE_BAND) -> int:
    """The band for a hard mask: ``share`` of its box's longer side, at least BAND_MIN."""
    ys, xs = np.nonzero(hard)
    if not len(xs):
        return BAND_MIN
    longer = max(int(xs.max() - xs.min()) + 1, int(ys.max() - ys.min()) + 1)
    return max(BAND_MIN, round(share * longer))


# ---------------------------------------------------------------- objects and constraints


@dataclass(frozen=True)
class Piece:
    """One object's hard pixels, cropped to ``box``: what sizes its band."""

    box: Rect
    hard: np.ndarray  # bool, the box's size


def pieces_of(soft: np.ndarray) -> list[Piece]:
    """A mask's own objects: its connected pieces (8-connected), as Single and Batch have them."""
    from scipy import ndimage

    hard = np.asarray(soft) >= HARD
    labels, _count = ndimage.label(hard, structure=np.ones((3, 3), bool))
    found = []
    for index, piece in enumerate(ndimage.find_objects(labels), start=1):
        if piece is None:
            continue
        ys, xs = piece
        found.append(Piece((xs.start, ys.start, xs.stop, ys.stop), labels[piece] == index))
    return found


@dataclass(frozen=True)
class Constraints:
    """What the app knows beats the model: pixels ViTMatte never decides.

    ``kept`` and ``cut`` are bool HxW (or None for none). A stroke that fully
    covers a pixel makes it definite either way; the photo's own
    transparency and the inside of a cut make it cut.
    """

    kept: np.ndarray | None = None
    cut: np.ndarray | None = None

    def digest(self) -> bytes:
        parts = [np.packbits(m).tobytes() if m is not None else b"-" for m in (self.kept, self.cut)]
        return hashlib.sha256(b"|".join(parts)).digest()


def stroke_constraints(before: np.ndarray, after: np.ndarray) -> Constraints:
    """Pixels a stroke made fully kept or fully cut: Result ``after`` the strokes, ``before``."""
    before, after = np.asarray(before), np.asarray(after)
    return Constraints(kept=(after == KEPT) & (after > before), cut=(after == CUT) & (before > CUT))


def intent_constraints(
    after: np.ndarray, inside: np.ndarray | None, outside: np.ndarray | None
) -> Constraints:
    """What brush strokes decided, where Result agrees: kept where a paint-in left a pixel
    opaque and Result is, cut where a paint-out left it clear and Result is.

    ``inside`` and ``outside`` are Result's side of each row's strokes (segment_paint.Intent):
    a cutter's paint-in is Result's paint-out. Where two rows disagree, Result has the
    last word.
    """
    after = np.asarray(after)
    return Constraints(
        kept=(after == KEPT) & inside if inside is not None else None,
        cut=(after == CUT) & outside if outside is not None else None,
    )


SPECK_REACH = 5
"""A gap a paint-in left clear is the brush's leftover, not a hole, when all of it lies
this close (px) to pixels the strokes raised."""


@dataclass(frozen=True)
class Specks:
    """What the specks rule reads: every paint-in's disc, and the pixels strokes raised."""

    footprint: np.ndarray  # bool HxW
    raised: np.ndarray  # bool HxW


def released_specks(
    tri: np.ndarray, soft: np.ndarray, specks: Specks, cut: np.ndarray | None
) -> np.ndarray:
    """The pixels of ``tri`` to give back to ViTMatte (bool HxW): the brush's leftovers.

    An edge-following paint-in leaves specks under its disc that its coverage
    didn't reach. The trimap cuts them, and they'd stay holes. A cut component
    inside a paint-in's disc goes back to ViTMatte only when all of it lies
    within SPECK_REACH of raised pixels: a real hole's core lies farther.
    """
    from scipy import ndimage

    candidates = (tri == CUT) & (np.asarray(soft) < HARD) & specks.footprint
    if cut is not None:
        candidates &= ~cut
    out = np.zeros(candidates.shape, bool)
    if not candidates.any():
        return out
    ys, xs = np.nonzero(candidates)
    # Grown past the reach, so a distance up to it is exact inside the crop.
    grow = SPECK_REACH + 1
    top, left = max(0, ys.min() - grow), max(0, xs.min() - grow)
    bottom = min(tri.shape[0], ys.max() + 1 + grow)
    right = min(tri.shape[1], xs.max() + 1 + grow)
    raised = specks.raised[top:bottom, left:right]
    if not raised.any():
        return out
    far = ndimage.distance_transform_edt(~raised)
    labels, count = ndimage.label(candidates[top:bottom, left:right])
    farthest = np.asarray(ndimage.maximum(far, labels, np.arange(1, count + 1)))
    near = np.flatnonzero(farthest <= SPECK_REACH) + 1
    out[top:bottom, left:right] = np.isin(labels, near)
    return out


def merged(*constraints: Constraints) -> Constraints:
    """Several constraints at once: kept where any keeps, cut where any cuts (cut wins)."""

    def union(masks: list[np.ndarray]) -> np.ndarray | None:
        return np.logical_or.reduce(masks) if masks else None

    cut = union([c.cut for c in constraints if c.cut is not None])
    kept = union([c.kept for c in constraints if c.kept is not None])
    if kept is not None and cut is not None:
        kept = kept & ~cut
    return Constraints(kept, cut)


# ---------------------------------------------------------------- the trimap


def narrow_px(own: int) -> int:
    """BandShape.NARROW_SOFT's narrow band, for an object whose band is ``own``."""
    return max(BAND_MIN, round(own / NARROW_DIVISOR))


def thin_px(own: int) -> int:
    """The radius under which a solid part is thin, for BandShape.NARROW_SOFT's band of
    ``own``: a part that thin can lie wholly in the narrow bands of its own two edges."""
    return narrow_px(own) + THIN_PAST_NARROW


def _whole_band(hard: np.ndarray, unsure: np.ndarray, own: int) -> np.ndarray:
    """BandShape.WHOLE over a region: within ``own`` of the hard edge or an unsure pixel."""
    count = window_count(hard, own)
    edge = (count > 0) & (count < (2 * own + 1) ** 2)
    if unsure.any():
        edge |= window_count(unsure, own) > 0
    return edge


def _narrow_soft_band(hard: np.ndarray, unsure: np.ndarray, own: int) -> np.ndarray:
    """BandShape.NARROW_SOFT over a region: within the narrow band of the hard edge and of the
    unsure pixels beside it, and within ``own`` of the unsure pixels past that.

    The band trial's rule (its bands.py, Variant.NARROW_SOFT), with one exception:
    an unsure pixel past the narrow band counts only where a pixel the model
    didn't keep lies within ``own`` of it. A speck the model was nearly sure of,
    deep inside a solid part, gets no band island of its own.
    """
    from scipy import ndimage

    narrow = narrow_px(own)
    # Pixels either side of the hard edge (their 8 neighbors differ): two px thick.
    count = window_count(hard, 1)
    contour = (count > 0) & (count < 9)
    if not contour.any():
        # No hard edge here: every unsure pixel gets the whole band.
        return window_count(unsure, own) > 0
    beside = (ndimage.distance_transform_edt(~contour) <= (narrow + 1) // 2) | contour
    band = window_count((contour | unsure) & beside, narrow) > 0
    far = unsure & ~beside
    if far.any():
        # Only where the model left something out within the band. Otherwise a speck it
        # held at 227-249, deep in a drawing's white hair, gets a band island of its own,
        # and ViTMatte takes the white fill for paper: it cuts a hole there.
        far &= window_count(~hard, own) > 0
    if far.any():
        band |= window_count(far, own) > 0
    return band


def _bands(
    result_hard: np.ndarray,
    soft: np.ndarray,
    pieces: Sequence[Piece],
    share: float,
    shape: BandShape,
    cancel: Flag | None,
) -> np.ndarray:
    """The undecided pixels: near Result's hard edge and its unsure pixels, each object's own
    band around it, the widest where several meet."""
    height, width = result_hard.shape
    unsure = (soft > UNSURE_LOW) & (soft < UNSURE_HIGH)
    undecided = np.zeros(result_hard.shape, bool)
    for piece in pieces:
        _check(cancel)
        own = band_px(piece.hard, share)
        left, top, right, bottom = piece.box
        # The object's box, grown past its band, so its edge sees open ground.
        top, bottom = max(0, top - 2 * own - 1), min(height, bottom + 2 * own + 1)
        left, right = max(0, left - 2 * own - 1), min(width, right + 2 * own + 1)
        region = slice(top, bottom), slice(left, right)
        near = np.zeros((bottom - top, right - left), bool)
        ptop, pleft = piece.box[1] - top, piece.box[0] - left
        near[ptop : ptop + piece.hard.shape[0], pleft : pleft + piece.hard.shape[1]] = piece.hard
        near = window_count(near, own) > 0
        if shape is BandShape.NARROW_SOFT:
            edge = _narrow_soft_band(result_hard[region], unsure[region], own)
        else:
            edge = _whole_band(result_hard[region], unsure[region], own)
        undecided[region] |= edge & near
    return undecided


def _thin_parts_alone(
    inside: np.ndarray,
    depth: np.ndarray,
    deepest: np.ndarray,
    thin_radius: int,
    hard: np.ndarray,
) -> None:
    """``deepest`` (float HxW) lowered, in place, to a thin part's own deepest point within
    ``thin_radius``, at the part's pixels: a thin part is measured by itself, not by a thick
    neighbor. ``depth`` is ``inside``'s distance transform; ``hard`` the mask's hard pixels.

    TRICK: the thick places are the pixels at least ``thin_radius`` deep, and a square
    around each, as wide as the disk that fits there, covers the rest of the thick part.
    Square filters are separable: four passes (0.8 s on a 22 MP photo, beside the clear
    side's work), where an exact disk per radius costs a distance transform apiece (60 s).
    """
    from scipy import ndimage

    window = 2 * thin_radius + 1
    ys, xs = np.nonzero(inside & (depth < thin_radius))
    if not len(ys):
        return
    # Only a shallow pixel can be thin: work in their box, grown by a window.
    height, width = depth.shape
    top, bottom = max(0, int(ys.min()) - window), min(height, int(ys.max()) + window + 1)
    left, right = max(0, int(xs.min()) - window), min(width, int(xs.max()) + window + 1)
    box = slice(top, bottom), slice(left, right)
    near = depth[box]
    alone = inside[box] & ~ndimage.maximum_filter(near >= thin_radius, size=window)
    # Thin in the hard mask too (outside its square opening). Where the model's coverage
    # only hovers about UNSURE_HIGH on a hard ramp, the solid side is thin but no part is:
    # keeping its middle there keeps specks of the background on a photo's hair.
    opened = ndimage.maximum_filter(ndimage.minimum_filter(hard[box], size=window), size=window)
    alone &= ~opened
    own = ndimage.maximum_filter(np.where(alone, near, 0.0), size=window)
    np.minimum(deepest[box], own, out=deepest[box], where=alone)


def _hole_rule(tri: np.ndarray, soft: np.ndarray, reach: int, thin: int | None = None) -> None:
    """Thin parts keep their middle, on both sides of the edge: the band reaches at most
    half the local thickness in, and a tiny hole stays cut whole. Changes ``tri`` in place.

    A hole narrower than two bands would be all unknown, and ViTMatte fills
    it; a kept part as thin (a leg, a fern leaflet) would be all unknown too,
    and ViTMatte erases it. The local thickness at a pixel is the deepest
    point within ``reach`` (the widest band) of it, so a thin part keeps its
    middle even where it joins a thick one, and a thick part's band is as
    before.

    ``thin``, when given (Single's band, ``thin_px``), is the radius under
    which a solid part is thin. A thin part's thickness is its own deepest
    point within ``thin``, not a thick neighbor's within reach. Otherwise a
    strand of white hair 10 px thick, a few px from a far thicker mass of
    hair, keeps none of its middle, and ViTMatte erases a third of it.

    Clear is what the mask leaves out for sure (UNSURE_LOW or less), solid
    what it keeps for sure (UNSURE_HIGH or more). The gaps between strands of
    hair, and the strands, which the mask only half covers, are unsure and
    stay ViTMatte's.
    """
    from scipy import ndimage

    soft = np.asarray(soft)
    size = 2 * reach + 1

    def deep(inside: np.ndarray, thin_radius: int | None = None) -> np.ndarray:
        """``inside``'s pixels deeper than half the deepest point within reach of them; in
        a part thinner than ``thin_radius``, within ``thin_radius`` of them."""
        depth = ndimage.distance_transform_edt(inside)
        deepest = ndimage.maximum_filter(depth, size=size)
        if thin_radius is not None:
            _thin_parts_alone(inside, depth, deepest, thin_radius, soft >= HARD)
        return inside & (depth > deepest / 2.0)

    # The solid side's on a thread of its own, beside the clear side's: the two sides are
    # apart, so neither decides a pixel the other reads.
    solid = Beside("hole-rule", lambda _halt: deep(soft >= UNSURE_HIGH, thin), None)
    try:
        clear = soft <= UNSURE_LOW
        labels, _count = ndimage.label(clear, structure=np.ones((3, 3), bool))
        for index, piece in enumerate(ndimage.find_objects(labels), start=1):
            if piece is None:
                continue
            mine = labels[piece] == index
            if mine.sum() <= TINY_HOLE:
                tri[piece][mine] = CUT
        tri[deep(clear) & (tri == UNKNOWN)] = CUT
    except BaseException:
        # Its one step can't be cut short; let it end before this does, not after.
        solid.thread.join()
        raise
    tri[solid.wait() & (tri == UNKNOWN)] = KEPT


@dataclass(frozen=True)
class _Bound:
    """The solid pixels the opening rule binds, in its box: kept, wherever still undecided."""

    box: tuple[slice, slice]
    pixels: np.ndarray  # bool, the box's size


def _opening_rule(
    soft: np.ndarray, cut: np.ndarray | None, reach: int, cancel: Flag | None = None
) -> _Bound | None:
    """Beside a narrow opening, solid pixels are undecided only about as deep as the opening
    is wide: within max(BAND_MIN, 2 x its half-width) of it. None where it binds none.

    It reads only the mask, so it runs beside the band and the hole rule;
    the pixels it binds are kept where the trimap still has them undecided.

    Two kept objects with a hairline crack between them (two finds of one
    person) each got their whole band on their solid side, and ViTMatte
    could widen the crack into a see-through stripe. A painted-out stroke or
    a cut (``cut``) is an opening too. The rule only ever decides solid
    pixels as kept: it never fills a gap.

    - An opening is a region the mask doesn't keep for sure (under
      UNSURE_HIGH, or cut), narrower than the band (``reach``), with a gap
      in the hard mask in it (under HARD, or cut).
    - So a crack whose middle SAM left at 30 counts, with the unsure pixels
      at its sides; a pocket the model kept at 200 doesn't.
    - A solid pixel is bound by the opening nearest it. One nearer another
      non-solid pixel (open background, hair, such a pocket) keeps its band:
      outer edges stay as they were, and a gap between strands of hair is
      part of the hair, not an opening.

    Distances are chessboard's, as the band's own windows are squares.

    Raises:
        RefineCanceled: ``cancel`` was set: it's checked between the steps.
    """
    from scipy import ndimage

    open_ = soft < UNSURE_HIGH
    gap = soft < HARD
    if cut is not None:
        open_ = open_ | cut
        gap = gap | cut
    if not open_.any() or open_.all():
        return None
    _check(cancel)
    depth = ndimage.distance_transform_cdt(open_, metric="chessboard")
    # A region's half-width at a pixel: its deepest point within half a band. The edge of
    # open background is wide by this, as the background is deep half a band in.
    radius = (reach + 1) // 2
    half_width = ndimage.maximum_filter(depth, size=2 * radius + 1)
    narrow = open_ & (2 * half_width < reach)
    gap &= narrow
    if not gap.any():
        return None
    _check(cancel)
    # Only solid pixels within reach of an opening can be bound: work in its box, grown by
    # reach for them, and by reach again for the other non-solid pixels they may be nearer.
    ys, xs = np.nonzero(gap)
    height, width = soft.shape
    margin = 2 * reach + 1
    top, bottom = max(0, int(ys.min()) - margin), min(height, int(ys.max()) + margin + 1)
    left, right = max(0, int(xs.min()) - margin), min(width, int(xs.max()) + margin + 1)
    box = slice(top, bottom), slice(left, right)
    narrow, open_, half_width, gap = narrow[box], open_[box], half_width[box], gap[box]
    # A narrow region is an opening where a gap is in it: within its own width of one.
    to_gap = ndimage.distance_transform_cdt(~gap, metric="chessboard")
    narrow &= to_gap <= np.maximum(1, 2 * half_width)
    if not narrow.any():
        return None
    _check(cancel)
    to_narrow, nearest = ndimage.distance_transform_cdt(
        ~narrow, metric="chessboard", return_indices=True
    )
    other = open_ & ~narrow
    if other.any():
        to_other = ndimage.distance_transform_cdt(~other, metric="chessboard")
    else:
        to_other = np.full(narrow.shape, np.iinfo(np.int32).max, np.int32)
    limit = np.maximum(BAND_MIN, 2 * half_width[nearest[0], nearest[1]])
    return _Bound(box, ~open_ & (to_narrow < to_other) & (to_narrow > limit))


def trimap(
    soft: np.ndarray,
    band: int | None = None,
    share: float = SINGLE_BAND,
    pieces: Sequence[Piece] | None = None,
    constraints: Constraints = Constraints(),
    shape: BandShape = BandShape.WHOLE,
    cancel: Flag | None = None,
) -> np.ndarray:
    """A trimap from a soft mask (uint8 HxW): 255 kept, 0 cut, UNKNOWN for ViTMatte.

    Undecided: each object's band either side of the mask's hard edge, and
    anywhere the soft mask is unsure, grown by the band; ``shape`` says how
    far it reaches. Outside that the mask's own hard value stands.
    ``pieces`` are the objects that size the bands (``share`` of each one's
    longer side); the mask's own connected pieces by default. ``band``
    names one band for all instead (BandShape.WHOLE's).

    Then the hole rule, on both sides, the opening rule, and ``constraints``
    last: they always win.

    Raises:
        RefineCanceled: ``cancel`` was set: it's checked per object and between the rules.
    """
    soft = np.asarray(soft, np.uint8)
    hard = soft >= HARD
    out = np.where(hard, np.uint8(KEPT), np.uint8(CUT))
    if band is None:
        pieces = pieces if pieces is not None else pieces_of(soft)
        reach = max((band_px(piece.hard, share) for piece in pieces), default=BAND_MIN)
    else:
        reach = band
    cut = constraints.cut
    opening = Beside("opening-rule", lambda halt: _opening_rule(soft, cut, reach, halt), cancel)
    try:
        if band is None:
            undecided = _bands(hard, soft, pieces or (), share, shape, cancel)
        else:
            unsure = (soft > UNSURE_LOW) & (soft < UNSURE_HIGH)
            undecided = _whole_band(hard, unsure, band)
        out[undecided] = UNKNOWN
        _check(cancel)
        narrow_band = band is None and shape is BandShape.NARROW_SOFT
        _hole_rule(out, soft, reach, thin_px(reach) if narrow_band else None)
        _check(cancel)
    except BaseException:
        opening.stop()
        raise
    bound = opening.wait()
    if bound is not None:
        region = out[bound.box]
        region[bound.pixels & (region == UNKNOWN)] = KEPT
    _check(cancel)
    if constraints.kept is not None:
        out[constraints.kept] = KEPT
    if constraints.cut is not None:
        out[constraints.cut] = CUT
    return out


# ---------------------------------------------------------------- tiles


def tile_starts(length: int, tile: int, stride: int) -> list[int]:
    """Where tiles of ``tile`` px start along ``length``, ``stride`` apart, the last flush."""
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile, stride))
    starts.append(length - tile)
    return starts


def grid(height: int, width: int, tile: int = TILE, overlap: int = OVERLAP) -> list[Rect]:
    """Every tile of a picture: a grid anchored to its corner, the last row and column flush.

    It depends only on the picture's size, so a tile covers the same pixels
    whatever the mask: an edit elsewhere changes no tile it doesn't touch.
    """
    th, tw = min(tile, height), min(tile, width)
    return [
        (x, y, x + tw, y + th)
        for y in tile_starts(height, th, th - overlap)
        for x in tile_starts(width, tw, tw - overlap)
    ]


def _ramp(n: int, overlap: int) -> np.ndarray:
    """A tile's blending weight along one axis: rising over the overlap, flat inside."""
    r = np.ones(n, np.float32)
    k = min(overlap, n // 2)
    if k > 0:
        edge = (np.arange(k, dtype=np.float32) + 0.5) / k
        r[:k] = edge
        r[n - k :] = edge[::-1]
    return r


@dataclass(frozen=True)
class Solved:
    """A cached solve: ViTMatte's alpha over a tile (float16), or a tile's colors (uint8 RGB)."""

    data: np.ndarray

    @property
    def nbytes(self) -> int:
        return self.data.nbytes


class TileCache:
    """Solved tiles and their colors, under exactly what they read, within ``budget`` bytes.

    The oldest go first, when a new one is put. One bigger than the budget
    isn't kept.
    """

    def __init__(self, budget: int) -> None:
        self.budget = budget
        self._entries: dict[str, Solved] = {}
        self._bytes = 0

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def get(self, key: str) -> Solved | None:
        return self._entries.get(key)

    def put(self, key: str, solved: Solved) -> None:
        if solved.nbytes > self.budget:
            return
        old = self._entries.pop(key, None)
        if old is not None:
            self._bytes -= old.nbytes
        while self._entries and self._bytes + solved.nbytes > self.budget:
            dropped = self._entries.pop(next(iter(self._entries)))
            self._bytes -= dropped.nbytes
        self._entries[key] = solved
        self._bytes += solved.nbytes

    @property
    def nbytes(self) -> int:
        return self._bytes


def _key(*parts: Any) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part if isinstance(part, bytes) else repr(part).encode())
        digest.update(b"\0")
    return digest.hexdigest()


# ---------------------------------------------------------------- the whole refine


@dataclass(frozen=True)
class Refined:
    """A refined coverage, and what it cost.

    ``coverage`` is before the photo's own alpha (``with_source``).
    ``colors`` is the picture with the foreground's colors under the band,
    when ``refine`` was given an estimate; None otherwise. ``band`` is the
    undecided pixels, for the window's shimmer. ``solved`` and ``cached``
    count tiles.
    """

    coverage: np.ndarray  # uint8 HxW
    band: np.ndarray  # bool HxW
    solved: int
    cached: int
    colors: np.ndarray | None = None


@dataclass(frozen=True)
class Plan:
    """What a refine will run: its trimap, and its tiles, those to solve first."""

    trimap: np.ndarray
    tiles: tuple[Rect, ...]
    keys: tuple[str, ...]
    todo: tuple[int, ...]  # indexes into tiles of those not cached


def plan(
    image: np.ndarray,
    soft: np.ndarray,
    image_key: str,
    model: str,
    cache: TileCache | None = None,
    share: float = SINGLE_BAND,
    pieces: Sequence[Piece] | None = None,
    constraints: Constraints = Constraints(),
    tile: int = TILE,
    overlap: int = OVERLAP,
    shape: BandShape = BandShape.WHOLE,
    cancel: threading.Event | None = None,
    specks: Specks | None = None,
) -> Plan:
    """The trimap, and the tiles a refine of ``soft`` runs: those holding band pixels.

    Needs no model: the worker plans, and shows the band, before it loads ViTMatte.
    ``specks``, when given, hands the brush's leftovers back to ViTMatte (released_specks).

    Raises:
        RefineCanceled: ``cancel`` was set while the trimap was made.
    """
    tri = trimap(
        soft, share=share, pieces=pieces, constraints=constraints, shape=shape, cancel=cancel
    )
    if specks is not None:
        tri[released_specks(tri, soft, specks, constraints.cut)] = UNKNOWN
    unknown = tri == UNKNOWN
    tiles, keys, todo = [], [], []
    height, width = tri.shape
    for rect in grid(height, width, tile, overlap):
        left, top, right, bottom = rect
        if not unknown[top:bottom, left:right].any():
            continue
        key = _key(
            "tile",
            image_key,
            model,
            rect,
            np.ascontiguousarray(tri[top:bottom, left:right]).tobytes(),
        )
        if cache is None or key not in cache:
            todo.append(len(tiles))
        tiles.append(rect)
        keys.append(key)
    return Plan(tri, tuple(tiles), tuple(keys), tuple(todo))


def scoped(planned: Plan, wanted: np.ndarray, cache: TileCache | None = None) -> Plan:
    """``planned`` with only its tiles that hold a pixel of ``wanted`` (bool HxW): a refine
    of some objects runs the tiles along them alone.

    Every tile over a wanted pixel is kept, its overlaps too, so the wanted
    pixels blend exactly as in the whole refine. Those to solve are the ones
    ``cache`` holds now: a plan kept from an earlier request may be reused.
    """
    tiles, keys, todo = [], [], []
    for rect, key in zip(planned.tiles, planned.keys, strict=True):
        left, top, right, bottom = rect
        if not wanted[top:bottom, left:right].any():
            continue
        if cache is None or key not in cache:
            todo.append(len(tiles))
        tiles.append(rect)
        keys.append(key)
    return Plan(planned.trimap, tuple(tiles), tuple(keys), tuple(todo))


def reach(pieces: Sequence[Piece], share: float) -> int:
    """How far any of ``pieces``' bands reaches from its hard edge (px): every undecided
    pixel lies this near some object's hard pixels."""
    return max((band_px(piece.hard, share) for piece in pieces), default=BAND_MIN)


def exact(planned: Plan, part: Plan) -> np.ndarray:
    """Where a refine of ``part``'s tiles alone gives the whole refine's pixels (bool HxW):
    every decided pixel, and the band's pixels whose tiles ``part`` all runs."""
    missing = np.zeros(planned.trimap.shape, bool)
    running = set(part.tiles)
    for left, top, right, bottom in planned.tiles:
        if (left, top, right, bottom) not in running:
            missing[top:bottom, left:right] = True
    return (planned.trimap != UNKNOWN) | ~missing


def refine(
    image: np.ndarray,
    soft: np.ndarray,
    infer: Infer,
    image_key: str,
    model: str,
    cache: TileCache | None = None,
    cancel: threading.Event | None = None,
    progress: Callable[[int, int], None] | None = None,
    tile: int = TILE,
    overlap: int = OVERLAP,
    share: float = SINGLE_BAND,
    estimate: Estimate | None = None,
    pieces: Sequence[Piece] | None = None,
    constraints: Constraints = Constraints(),
    band_ready: Callable[[np.ndarray], None] | None = None,
    shape: BandShape = BandShape.WHOLE,
    planned: Plan | None = None,
    colors_progress: Callable[[int, int], None] | None = None,
    coverage_ready: Callable[[np.ndarray], None] | None = None,
) -> Refined:
    """``soft``'s coverage with its band solved again by ``infer``, tile by tile.

    In order: the plan (unless given), the tiles, blended into one coverage;
    the haze fallback, then the constraints put back; the colors, on that
    final coverage. ``soft`` already holds the brush strokes: what they
    decided comes in as ``constraints``.

    Args:
        image: RGB uint8 HxWx3, the picture.
        soft: uint8 HxW, the coverage to refine, before the photo's own alpha.
        infer: ViTMatte on one tile.
        image_key: names the picture's pixels, for the cache.
        model: names the ViTMatte weights, for the cache.
        cache: solved tiles and colors; read and filled. None solves every tile.
        cancel: checked between tiles, and between two tiles' colors.
        progress: (tiles done, tiles to do), first with none done, then after each tile.
        share: the band's share of each object's longer side (SINGLE_BAND, SEGMENT_BAND).
        estimate: the foreground's colors under the band, per tile over a margin of
            ``overlap``, cached with what they read. None leaves the colors to the caller.
        pieces: the objects that size the bands; the mask's own pieces by default.
        constraints: pixels ViTMatte never decides.
        band_ready: given the band (bool HxW) before any tile runs, for the window's
            shimmer. Only when ``planned`` isn't given: whoever planned showed it.
        shape: how far the band reaches (Segment's whole band, Single's narrow one).
        planned: ``plan``'s answer for these same arguments, when the caller planned first.
        colors_progress: (tiles done, tiles) for the colors, first with none done.
        coverage_ready: given the final coverage (uint8 HxW) before the colors run, so the
            caller can go on with it beside them; it must not change it.

    Raises:
        RefineCanceled: ``cancel`` was set; tiles solved before stay cached.
    """
    soft = np.asarray(soft, np.uint8)
    if planned is None:
        planned = plan(
            image,
            soft,
            image_key,
            model,
            cache,
            share,
            pieces,
            constraints,
            tile,
            overlap,
            shape,
            cancel,
        )
        if band_ready is not None:
            band_ready(planned.trimap == UNKNOWN)
    tri = planned.trimap
    unknown = tri == UNKNOWN
    total = len(planned.todo)
    if progress is not None:
        progress(0, total)
    # The haze fallback's half that reads only the model's coverage runs beside the tiles,
    # on the CPU while they wait for the GPU.
    grounds = None
    if planned.tiles:

        def ground(halt: Flag) -> list[_HazeObject]:
            objects = pieces_of(soft) if pieces is None else pieces
            return _haze_objects(soft, unknown, objects, share, halt)

        grounds = Beside("haze-ground", ground, cancel)
    try:
        acc, weights = _solve_tiles(
            image, tri, planned, infer, cache, cancel, overlap, total, progress
        )
    except BaseException:
        if grounds is not None:
            grounds.stop()
        raise
    coverage = np.where(tri == KEPT, np.uint8(KEPT), np.uint8(CUT))
    # Only the band's pixels are blended: the rest are 0 or 1, cut or kept. A band pixel
    # no tile ran (a scoped refine's, away from its objects) keeps its coverage.
    blended = acc[unknown]
    reached = weights[unknown]
    np.divide(blended, reached, out=blended, where=reached > 0)
    blended[reached <= 0] = soft[unknown][reached <= 0] / KEPT
    coverage[unknown] = np.round(np.clip(blended.astype(np.float64), 0.0, 1.0) * 255).astype(
        np.uint8
    )
    del acc, weights, blended, reached
    if grounds is not None:
        _check(cancel)
        coverage = _haze_fallback(coverage, soft, unknown, grounds.wait())
        # The fallback reads the model's coverage from before any stroke: what the app
        # knows wins again, so it can never bring a painted-out pixel back.
        if constraints.kept is not None:
            coverage[constraints.kept] = KEPT
        if constraints.cut is not None:
            coverage[constraints.cut] = CUT
    if coverage_ready is not None:
        coverage_ready(coverage)
    colors = None
    if estimate is not None:
        colors = _colors(
            image,
            coverage,
            unknown,
            planned.tiles,
            image_key,
            cache,
            estimate,
            overlap,
            cancel,
            colors_progress,
        )
    return Refined(coverage, unknown, total, len(planned.tiles) - total, colors)


def _solve_tiles(
    image: np.ndarray,
    tri: np.ndarray,
    planned: Plan,
    infer: Infer,
    cache: TileCache | None,
    cancel: threading.Event | None,
    overlap: int,
    total: int,
    progress: Callable[[int, int], None] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Every tile's alpha, solved or cached, summed by its blending weight: the sum and the
    weights (float32 HxW)."""
    height, width = tri.shape
    acc = np.zeros((height, width), np.float32)
    weights = np.zeros((height, width), np.float32)
    done = 0
    for rect, key in zip(planned.tiles, planned.keys, strict=True):
        left, top, right, bottom = rect
        known = cache.get(key) if cache is not None else None
        if known is None:
            _check(cancel)
            pred = np.clip(
                infer(image[top:bottom, left:right], tri[top:bottom, left:right]), 0.0, 1.0
            )
            known = Solved(pred.astype(np.float16))
            if cache is not None:
                cache.put(key, known)
            done += 1
            if progress is not None:
                progress(done, total)
        weight = np.outer(_ramp(bottom - top, overlap), _ramp(right - left, overlap))
        acc[top:bottom, left:right] += known.data.astype(np.float32) * weight
        weights[top:bottom, left:right] += weight
    return acc, weights


LINE_THREADS = 4
"""Threads the haze fallback's filters split their lines among (more gained nothing on a
22 MP photo: the passes are bound by memory)."""

_line_pool: Any = None
_line_pool_lock = threading.Lock()


def _each_strip(work: Callable[[slice], None], length: int) -> None:
    """``work`` on LINE_THREADS strips of ``length`` lines at once, back once all are done."""
    global _line_pool
    from concurrent.futures import ThreadPoolExecutor

    with _line_pool_lock:
        if _line_pool is None:
            _line_pool = ThreadPoolExecutor(LINE_THREADS, thread_name_prefix="edge-lines")
    cuts = np.linspace(0, length, min(LINE_THREADS, max(1, length)) + 1).astype(int)
    strips = [slice(int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:], strict=True) if b > a]
    for _ in _line_pool.map(work, strips):
        pass


# A filter of separable passes (SciPy's uniform_filter, gaussian_filter) runs down the
# columns and then along the rows, each line on its own. So it runs here a strip of lines
# per thread, pass by pass: every line's sums are the very ones a single call makes.


def _box_of(
    column: Callable[[slice], np.ndarray], shape: tuple[int, int], radius: int
) -> np.ndarray:
    """The mean of each (2 radius + 1)-square window, the edges repeated past the frame:
    uniform_filter's, of the float64 HxW array ``column`` gives a strip of columns of."""
    from scipy import ndimage

    size = 2 * radius + 1
    out = np.empty(shape, np.float64)

    def down(columns: slice) -> None:
        ndimage.uniform_filter1d(
            column(columns), size, axis=0, output=out[:, columns], mode="nearest"
        )

    def across(rows: slice) -> None:
        ndimage.uniform_filter1d(out[rows], size, axis=1, output=out[rows], mode="nearest")

    _each_strip(down, shape[1])
    _each_strip(across, shape[0])
    return out


def _box(values: np.ndarray, radius: int) -> np.ndarray:
    """The mean of each (2 radius + 1)-square window of ``values``, the edges repeated past
    the frame."""
    return _box_of(lambda columns: values[:, columns].astype(np.float64), values.shape, radius)


def _smoothed(values: np.ndarray, sigma: float) -> np.ndarray:
    """gaussian_filter's of ``values`` (HxW) in float64, its edges reflected."""
    from scipy import ndimage

    out = np.empty(values.shape, np.float64)

    def down(columns: slice) -> None:
        ndimage.gaussian_filter1d(
            values[:, columns].astype(np.float64), sigma, axis=0, output=out[:, columns]
        )

    def across(rows: slice) -> None:
        ndimage.gaussian_filter1d(out[rows], sigma, axis=1, output=out[rows])

    _each_strip(down, values.shape[1])
    _each_strip(across, values.shape[0])
    return out


def _gradient(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """np.gradient's of a float64 HxW array (down the rows, then along the columns), its
    arithmetic exactly, a strip of rows per thread: half the difference of the two
    neighbors inside, the difference with the one neighbor at either end."""
    height, width = values.shape
    if height < 2 or width < 2:
        down, across = np.gradient(values)  # raises, as np.gradient does
        return down, across
    down, across = np.empty_like(values), np.empty_like(values)

    def strip(rows: slice) -> None:
        inner = slice(max(1, rows.start), min(height - 1, rows.stop))
        if inner.stop > inner.start:
            above = slice(inner.start - 1, inner.stop - 1)
            below = slice(inner.start + 1, inner.stop + 1)
            np.subtract(values[below], values[above], out=down[inner])
            np.divide(down[inner], 2.0, out=down[inner])
        if rows.start == 0:
            np.subtract(values[1], values[0], out=down[0])
        if rows.stop == height:
            np.subtract(values[-1], values[-2], out=down[-1])
        np.subtract(values[rows, 2:], values[rows, :-2], out=across[rows, 1:-1])
        np.divide(across[rows, 1:-1], 2.0, out=across[rows, 1:-1])
        np.subtract(values[rows, 1], values[rows, 0], out=across[rows, 0])
        np.subtract(values[rows, -1], values[rows, -2], out=across[rows, -1])

    _each_strip(strip, height)
    return down, across


@dataclass(frozen=True)
class HazeGround:
    """What haze_weight reads of the model's own coverage alone: its half that needs no
    ViTMatte, so it's made while the tiles run.

    Only the contour's pixels (``edge``, as rows and columns) carry a weight
    of their own; every other pixel takes its nearest contour pixel's.
    """

    own: int
    near: np.ndarray
    """bool, the region's size: within the band of the contour."""
    edge: tuple[np.ndarray, np.ndarray]
    per_contour: np.ndarray
    """float64, one per edge pixel: the contour's length over its window."""
    soft_ramp: np.ndarray
    """float64, one per edge pixel: the model's own ramp width there."""
    nearest: np.ndarray
    """int32, the region's size: each pixel's nearest contour pixel, as an index into edge."""


def haze_ground(soft: np.ndarray, own: int, cancel: Flag | None = None) -> HazeGround | None:
    """haze_weight's half that reads only ``soft``, the model's coverage (uint8 HxW), for a
    band of ``own``; None where it has no hard edge, so h is 0 everywhere.

    Raises:
        RefineCanceled: ``cancel`` was set: it's checked between the steps.
    """
    from scipy import ndimage

    # Pixels either side of the hard edge (their 3 x 3 window holds both): two px thick.
    hard = (soft >= HARD).view(np.uint8)
    contour = ndimage.maximum_filter(hard, 3, mode="nearest") != ndimage.minimum_filter(
        hard, 3, mode="nearest"
    )
    if not contour.any():
        return None
    _check(cancel)
    share = _box(contour, own)
    # Within the band of the contour; the least share a window holding one pixel has, halved,
    # stands clear of the running mean's rounding.
    near = share > 0.5 / (2 * own + 1) ** 2
    ys, xs = np.nonzero(contour)
    edge = (ys, xs)
    # The contour is two px thick (both sides of the edge): half its count is its length.
    per_contour = np.maximum(share[edge] / 2, 1e-9)
    del share
    _check(cancel)
    soft_ramp = _ramp_pixels(soft, own)[edge] / per_contour
    _check(cancel)
    nearest = np.empty((2, *contour.shape), np.int32)
    ndimage.distance_transform_edt(
        ~contour, return_distances=False, return_indices=True, indices=nearest
    )
    _check(cancel)
    index = np.zeros(contour.shape, np.int32)
    index[edge] = np.arange(len(edge[0]), dtype=np.int32)
    return HazeGround(own, near, edge, per_contour, soft_ramp, index[nearest[0], nearest[1]])


def _ramp_pixels(alpha: np.ndarray, own: int) -> np.ndarray:
    """How many of each window's pixels are on a ramp (10-90%), over the window: per px of
    edge length once divided by per_contour, a ramp's width."""

    def column(columns: slice) -> np.ndarray:
        part = alpha[:, columns]
        return ((part >= RAMP_LOW) & (part <= RAMP_HIGH)).astype(np.float64)

    return _box_of(column, alpha.shape, own)


def haze_weight(coverage: np.ndarray, ground: HazeGround | None) -> np.ndarray | None:
    """How much of the model's own edge each pixel goes back to, 0 to 1 (float HxW); None
    where that is 0 everywhere.

    The band trial's fallback, exactly. Per pixel of the model's hard edge,
    over a window of ``own`` (the band):
    - coherence C = |sum of the gradients| / sum of their lengths, of
      ``coverage`` smoothed (COHERENCE_SIGMA), over the band's pixels: near
      1 on a smooth ramp, well under it across strands.
    - widening W = ``coverage``'s 10-90% ramp, in px across the edge, over
      the model's own (at least 1 px).

    h = ramp(C, COHERENT_LOW..HIGH) x ramp(W, WIDENED_LOW..HIGH), then every
    pixel takes its nearest edge pixel's h, box-blurred over half a band.

    ``ground`` is haze_ground's for the model's coverage, over the same pixels.
    """
    if ground is None:
        return None
    own, near, edge = ground.own, ground.near, ground.edge
    shape = coverage.shape
    # The windows run over the whole region, in float64 as the trial's, so each sum is the
    # trial's to the last bit; only the edge pixels' are read.
    length, across, down = _gradient_sums(coverage, near, own, edge)
    coherence = np.hypot(across, down) / np.maximum(length, 1e-9)
    weight = np.clip((coherence - COHERENT_LOW) / (COHERENT_HIGH - COHERENT_LOW), 0, 1)
    widened = (_ramp_pixels(coverage, own)[edge] / ground.per_contour) / np.maximum(
        ground.soft_ramp, 1.0
    )
    weight *= np.clip((widened - WIDENED_LOW) / (WIDENED_HIGH - WIDENED_LOW), 0, 1)
    if not (weight > 0).any():
        # Every pixel's nearest edge pixel weighs 0: so does its window, exactly.
        return None
    nearest = ground.nearest
    return _box_of(lambda c: weight[nearest[:, c]], shape, max(2, own // 2))


def _gradient_sums(
    coverage: np.ndarray, near: np.ndarray, own: int, edge: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """haze_weight's window sums at the edge pixels, over the band's pixels (``near``): the
    gradients' lengths, and the gradients across and down, of ``coverage`` smoothed."""
    shape = coverage.shape
    rows, columns = _gradient(_smoothed(coverage, COHERENCE_SIGMA))
    length = _box_of(lambda c: np.hypot(columns[:, c], rows[:, c]) * near[:, c], shape, own)
    across = _box_of(lambda c: columns[:, c] * near[:, c], shape, own)
    down = _box_of(lambda c: rows[:, c] * near[:, c], shape, own)
    return length[edge], across[edge], down[edge]


@dataclass(frozen=True)
class _HazeObject:
    """One object's haze fallback: where its h counts (``region``), what its windows read
    (``grown``), and its ground there."""

    region: tuple[slice, slice]
    grown: tuple[slice, slice]
    ground: HazeGround | None

    @property
    def inner(self) -> tuple[slice, slice]:
        """``region`` within ``grown``."""
        rows, columns = self.region
        grown_rows, grown_columns = self.grown
        return (
            slice(rows.start - grown_rows.start, rows.stop - grown_rows.start),
            slice(columns.start - grown_columns.start, columns.stop - grown_columns.start),
        )


def _haze_objects(
    soft: np.ndarray,
    unknown: np.ndarray,
    pieces: Sequence[Piece],
    share: float,
    cancel: Flag | None = None,
) -> list[_HazeObject]:
    """Every object's haze fallback that has band pixels, its ground made: each object's h
    comes from its own band's size, as its band does.

    Raises:
        RefineCanceled: ``cancel`` was set: it's checked per object.
    """
    height, width = soft.shape
    found = []
    for piece in pieces:
        _check(cancel)
        own = band_px(piece.hard, share)
        left, top, right, bottom = piece.box
        # The object's band reaches 2 own + 1 past its box (as in _bands); haze_weight's
        # windows reach own twice and a half past that, and its smoothing a few px.
        reach, margin = 2 * own + 1, 2 * own + own // 2 + SMOOTHING_REACH
        region = (
            slice(max(0, top - reach), min(height, bottom + reach)),
            slice(max(0, left - reach), min(width, right + reach)),
        )
        if not unknown[region].any():
            continue
        grown = (
            slice(max(0, top - reach - margin), min(height, bottom + reach + margin)),
            slice(max(0, left - reach - margin), min(width, right + reach + margin)),
        )
        found.append(_HazeObject(region, grown, haze_ground(soft[grown], own, cancel)))
    return found


def _haze_fallback(
    coverage: np.ndarray,
    soft: np.ndarray,
    unknown: np.ndarray,
    objects: Sequence[_HazeObject],
) -> np.ndarray:
    """``coverage`` with its band (``unknown``) blended back toward ``soft`` by haze_weight:
    h x soft + (1 - h) x coverage, on the band only. CPU only, no second pass.

    Each object's h comes from its own band's size, as its band does (the
    most where several meet). So a change to one object never moves another
    one's far edge.
    """
    weight = np.zeros(coverage.shape, np.float32)
    for found in objects:
        h = haze_weight(coverage[found.grown], found.ground)
        if h is not None:
            np.maximum(weight[found.region], h[found.inner], out=weight[found.region])
    here = unknown & (weight > 0)
    w = weight[here].astype(np.float64)
    out = coverage.copy()
    out[here] = np.round(w * soft[here] + (1 - w) * coverage[here]).astype(np.uint8)
    return out


def _colors(
    image: np.ndarray,
    coverage: np.ndarray,
    unknown: np.ndarray,
    tiles: Sequence[Rect],
    image_key: str,
    cache: TileCache | None,
    estimate: Estimate,
    margin: int,
    cancel: threading.Event | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """The picture with the foreground's colors on the band where it isn't fully kept, a
    tile at a time.

    Each tile's estimate reads its tile grown by ``margin``, so the colors
    agree across a tile's edge, and is cached under that alpha: a tile
    whose neighborhood didn't change isn't estimated again. ``cancel`` is
    checked before each tile, and ``progress`` told (tiles done, tiles).

    Raises:
        RefineCanceled: ``cancel`` was set between two tiles.
    """
    colors = np.array(image, np.uint8)
    if progress is not None:
        progress(0, len(tiles))
    for done, rect in enumerate(tiles, start=1):
        _check(cancel)
        key = colors_key(image_key, rect, coverage, margin)
        known = cache.get(key) if cache is not None else None
        if known is None:
            known = estimate_colors(image, coverage, rect, margin, estimate)
            if cache is not None:
                cache.put(key, known)
        left, top, right, bottom = rect
        window = (slice(top, bottom), slice(left, right))
        # A fully kept pixel shows the subject alone: the photo's own color is its color.
        # The estimate smooths it toward its neighbors' (by up to 45 of 255 beside 0.5).
        here = unknown[window] & (coverage[window] < KEPT)
        colors[window][here] = known.data[here]
        if progress is not None:
            progress(done, len(tiles))
    return colors


def _grown(rect: Rect, shape: tuple[int, ...], margin: int) -> tuple[slice, slice]:
    """``rect`` grown by ``margin``, within a picture of ``shape``: what its colors read."""
    left, top, right, bottom = rect
    height, width = shape[:2]
    return (
        slice(max(0, top - margin), min(height, bottom + margin)),
        slice(max(0, left - margin), min(width, right + margin)),
    )


def colors_key(image_key: str, rect: Rect, coverage: np.ndarray, margin: int) -> str:
    """What a tile's colors read: the picture, and the coverage over the tile grown by
    ``margin``. A tile whose neighborhood didn't change keeps its colors."""
    grown = _grown(rect, coverage.shape, margin)
    return _key(
        "colors",
        image_key,
        rect,
        (grown[1].start, grown[0].start),
        np.ascontiguousarray(coverage[grown]).tobytes(),
    )


def estimate_colors(
    image: np.ndarray, coverage: np.ndarray, rect: Rect, margin: int, estimate: Estimate
) -> Solved:
    """The foreground's colors over one tile (uint8 RGB, the tile's size), estimated over
    the tile grown by ``margin`` so they agree across its edge."""
    grown = _grown(rect, coverage.shape, margin)
    alpha = coverage[grown].astype(np.float64) / 255.0
    estimated = estimate(image[grown].astype(np.float64) / 255.0, alpha)
    rgb = np.clip(np.round(np.asarray(estimated) * 255.0), 0, 255).astype(np.uint8)
    left, top, right, bottom = rect
    inner = rgb[
        top - grown[0].start : bottom - grown[0].start,
        left - grown[1].start : right - grown[1].start,
    ]
    return Solved(np.ascontiguousarray(inner))


def soft_tiles(coverage: np.ndarray, tile: int = TILE, overlap: int = OVERLAP) -> list[Rect]:
    """The grid's tiles that hold a soft pixel of ``coverage`` (neither 0 nor 255): the
    tiles whose colors a refined Result shows."""
    height, width = coverage.shape
    soft = (coverage > CUT) & (coverage < KEPT)
    return [
        rect
        for rect in grid(height, width, tile, overlap)
        if soft[rect[1] : rect[3], rect[0] : rect[2]].any()
    ]


# ---------------------------------------------------------------- after the refine


def with_source(coverage: np.ndarray, source: np.ndarray | None) -> np.ndarray:
    """The final alpha: coverage times the photo's own alpha, rounded once."""
    if source is None:
        return np.asarray(coverage, np.uint8)
    out = np.asarray(coverage, np.float64) * np.asarray(source, np.float64) / 255.0
    return np.round(out).astype(np.uint8)


def see_through(alpha_before: np.ndarray, alpha_after: np.ndarray, band: np.ndarray) -> float:
    """The share of the model's solid pixels in the band that refining made see-through.

    ``alpha_before`` is the model's coverage, ``alpha_after`` the refined one
    (uint8 HxW), and ``band`` the pixels refining decided (bool HxW). A
    solid pixel (SOLID or more before) is see-through once it's under
    SEE_THROUGH after. 0.0 when the band holds no solid pixel: the gray
    sketch on paper is the case it catches, where ViTMatte takes the
    strokes for background.
    """
    solid = (np.asarray(alpha_before) >= SOLID) & np.asarray(band, bool)
    count = int(solid.sum())
    if count == 0:
        return 0.0
    lost = solid & (np.asarray(alpha_after) < SEE_THROUGH)
    return float(lost.sum()) / count
