"""Edge-aware brush strokes for Segment's Edit shape: where a stroke's paint stops.

The worker's half of the brush (seg_snap). A stroke that follows edges
paints what lies under its path and stops where the photo changes: Paint in
fills up to an object's outline and not past it, Paint out clears the
background and leaves a strand of hair it didn't pass over.

For each stretch of the stroke, inside its brush disc and never past it:
  1. Colours: a small mean of the photo every few pixels along the path.
  2. Fill: the pixels within COLOUR_TOLERANCE of a colour sampled near
     them, connected to the path through such pixels. These are painted
     fully.
  3. Edge: each pixel beside the fill, but not in it, is unmixed between
     the fill's colour and the other side's, both its neighbours' means.
     It's painted as much as it's the fill's colour: an outline's
     antialiasing and a strand's sides get a fraction of the paint.

The answer is one alpha byte a pixel over the stroke's box: its coverage.
The window keeps it under the stroke, and every replay of the stroke paints
those bytes (segment_paint.paint), so the preview and Save read the same
pixels. Every step is fixed float arithmetic in a fixed order: the same
photo and stroke give the same bytes.

NumPy only, like segment_render: the window never imports this. Bump
segment_brush.SNAP_VERSION whenever its output changes.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from segment_document import Alpha
from segment_geometry import HitMask
from segment_paint import Stroke, stroke_mask

COLOUR_TOLERANCE = 0.16
"""How far, in RGB from 0 to 1 (black to white is 1.73), a pixel's colour may be from the path's."""

OTHER_SIDE = 2.0
"""A pixel this many tolerances or more from every path colour is surely the other side's: only
those give the other side's colour, so a mixed pixel never counts as either side."""

MIN_CONTRAST = 0.06
"""Two sides closer in colour than this can't be unmixed: the pixel between them isn't painted."""

SAMPLE_REACH = 2
"""A path colour is the mean of the (2 x this + 1)^2 pixels around its point."""

SAMPLES_PER_RADIUS = 6
"""Path colours are sampled this many times per brush radius along the stroke, at least every
MIN_SAMPLE_STEP pixels."""

MIN_SAMPLE_STEP = 2.0

UNMIX_RADII, MIN_UNMIX_REACH, MAX_UNMIX_REACH = 10.0, 2, 6
"""A pixel beside the fill takes each side's colour from the (2 x reach + 1)^2 pixels around it,
reach one UNMIX_RADII-th of the brush radius, within these bounds: a wider brush is for a softer,
wider edge."""

SMOOTH_REACH = 1
"""Colours are compared after a mean over (2 x this + 1)^2 pixels, so noise doesn't fray
the fill."""

STRETCH_RADII = 4.0
"""A long stroke is worked out in stretches this many radii of path long, each in its own box,
so a diagonal drag doesn't work over the whole rectangle it spans."""


class SnapError(ValueError):
    """Base for a stroke the photo can't be worked out for."""


class PictureShapeError(SnapError):
    def __init__(self, shape: tuple[int, ...]) -> None:
        super().__init__(f"a picture must be height x width x 3 bytes, not {shape}")
        self.shape = shape


@dataclass(frozen=True)
class _Band:
    """A rectangle of the photo, as (x, y, width, height), and boolean masks over it."""

    x: int
    y: int
    width: int
    height: int

    @classmethod
    def around(cls, mask: HitMask) -> _Band:
        return cls(mask.x, mask.y, mask.width, mask.height)

    def array(self, mask: HitMask) -> np.ndarray:
        """``mask``'s pixels inside this band, as booleans."""
        out = np.zeros((self.height, self.width), bool)
        if not mask.area:
            return out
        rows = np.frombuffer(mask.bits, np.uint8).reshape(mask.height, mask.stride)
        # HitMask rows: bit k of the row is the pixel at x + k, least significant bit first.
        bits = np.unpackbits(rows, axis=1, bitorder="little")[:, :mask.width].astype(bool)
        left, top = mask.x - self.x, mask.y - self.y
        out[top:top + mask.height, left:left + mask.width] = bits
        return out


def picture_of(image: Any) -> np.ndarray:
    """A PIL image as snap reads it: height x width x 3 bytes, RGB."""
    return np.ascontiguousarray(np.asarray(image.convert("RGB"), dtype=np.uint8))


def snap(picture: np.ndarray, stroke: Stroke) -> Alpha:
    """A stroke's coverage of ``picture`` (height x width x 3 bytes) over its disc's box.

    Zero outside the disc: a stroke never paints past its brush radius.
    """
    if picture.ndim != 3 or picture.shape[2] != 3 or picture.dtype != np.uint8:
        raise PictureShapeError(picture.shape)
    pieces = [_snap_stretch(picture, stretch) for stretch in _stretches(stroke)]
    pieces = [(band, painted) for band, painted in pieces if band.width and band.height]
    if not pieces:
        return Alpha(0, 0, 0, 0, b"")
    # The stretches' discs together are the stroke's, so their boxes together are its box.
    left = min(band.x for band, _ in pieces)
    top = min(band.y for band, _ in pieces)
    right = max(band.x + band.width for band, _ in pieces)
    bottom = max(band.y + band.height for band, _ in pieces)
    coverage = np.zeros((bottom - top, right - left), np.uint8)
    for band, painted in pieces:
        window = coverage[band.y - top:band.y - top + band.height,
                          band.x - left:band.x - left + band.width]
        np.maximum(window, painted, out=window)
    return Alpha(left, top, right - left, bottom - top, coverage.tobytes())


def _stretches(stroke: Stroke) -> Iterator[Stroke]:
    """The stroke in pieces of at most STRETCH_RADII radii of path, sharing their end points.

    Each piece's disc is the same dabs as the whole stroke's there, so the
    pieces' discs together are exactly the stroke's.
    """
    points = stroke.points
    longest = STRETCH_RADII * max(stroke.radius, 1.0)
    first, length = 0, 0.0
    for index in range(1, len(points)):
        (x0, y0), (x1, y1) = points[index - 1], points[index]
        length += ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        if length >= longest:
            yield replace(stroke, points=points[first:index + 1])
            first, length = index, 0.0
    if first < len(points) - 1 or first == 0:
        yield replace(stroke, points=points[first:])


def _snap_stretch(picture: np.ndarray, stroke: Stroke) -> tuple[_Band, np.ndarray]:
    """One stretch's coverage, over the box of its disc, as bytes."""
    height, width = picture.shape[:2]
    radius = max(stroke.radius, 0.5)
    footprint = stroke_mask(stroke, width, height)
    if not footprint.area:
        # A stretch wholly past the photo's border.
        return _Band(0, 0, 0, 0), np.zeros((0, 0), np.uint8)
    reach = int(min(MAX_UNMIX_REACH, max(MIN_UNMIX_REACH, round(radius / UNMIX_RADII))))
    # The fill is worked out a little past the disc, so a pixel at its rim is unmixed
    # against what's past it, and in a flat area the paint ends at the rim, as the disc does.
    margin = reach + 1
    grown_mask = stroke_mask(replace(stroke, radius=radius + margin), width, height)
    band = _Band.around(grown_mask)
    disc = band.array(footprint)
    grown = band.array(grown_mask)
    image = picture[band.y:band.y + band.height, band.x:band.x + band.width].astype(np.float32)
    image /= 255.0
    seeds = _seeds(stroke, band)
    smooth = _box_sum(image, SMOOTH_REACH) / _box_sum(np.ones(image.shape[:2] + (1,), np.float32),
                                                      SMOOTH_REACH)
    distance = _path_colour_distance(smooth, stroke, band, radius + margin)
    allowed = (distance <= COLOUR_TOLERANCE ** 2) & grown
    allowed[seeds] = True
    filled = _flood(allowed, seeds)
    other = ~filled & grown & (distance >= (OTHER_SIDE * COLOUR_TOLERANCE) ** 2)
    soft = _unmix(image, filled, other, reach)
    soft *= disc
    painted = np.floor(soft * 255.0 + 0.5).astype(np.uint8)
    # Back to the box of the disc alone.
    inner = _Band.around(footprint)
    top, left = inner.y - band.y, inner.x - band.x
    return inner, painted[top:top + inner.height, left:left + inner.width]


def _path(stroke: Stroke, step: float) -> Iterator[tuple[float, float]]:
    """Points along the stroke's path, at most ``step`` apart, its first and last included."""
    points = stroke.points
    yield points[0]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        count = max(1, int(np.ceil(max(abs(x1 - x0), abs(y1 - y0)) / step)))
        for k in range(1, count + 1):
            yield x0 + (x1 - x0) * k / count, y0 + (y1 - y0) * k / count


def _seeds(stroke: Stroke, band: _Band) -> np.ndarray:
    """The pixels the brush's centre passed over: these are always painted.

    A centre past the photo's border paints the border pixels beside it.
    """
    seeds = np.zeros((band.height, band.width), bool)
    path = np.array(list(_path(stroke, 0.5)), np.float64)
    xs = np.clip(np.floor(path[:, 0]).astype(np.int64) - band.x, 0, band.width - 1)
    ys = np.clip(np.floor(path[:, 1]).astype(np.int64) - band.y, 0, band.height - 1)
    seeds[ys, xs] = True
    return seeds


def _path_colour_distance(image: np.ndarray, stroke: Stroke, band: _Band,
                          reach: float) -> np.ndarray:
    """Each pixel's squared RGB distance to the nearest in colour of the path colours sampled
    within ``reach`` of it; infinite with none."""
    step = max(MIN_SAMPLE_STEP, stroke.radius / SAMPLES_PER_RADIUS)
    best = np.full((band.height, band.width), np.inf, np.float32)
    # Each channel on its own, contiguous, in float32: a big brush compares many pixels.
    red, green, blue = (np.ascontiguousarray(image[..., k], np.float32) for k in range(3))
    # |pixel - colour|^2 = |pixel|^2 - 2 pixel . colour + |colour|^2, channels in a fixed order.
    square = red * red + green * green + blue * blue
    span = int(np.ceil(reach))
    taken: tuple[int, int] | None = None
    for px, py in _path(stroke, step):
        cx = min(max(int(np.floor(px)) - band.x, 0), band.width - 1)
        cy = min(max(int(np.floor(py)) - band.y, 0), band.height - 1)
        if taken == (cx, cy):
            continue
        taken = (cx, cy)
        patch = image[max(0, cy - SAMPLE_REACH):cy + SAMPLE_REACH + 1,
                      max(0, cx - SAMPLE_REACH):cx + SAMPLE_REACH + 1]
        cr, cg, cb = (np.float32(value) for value in patch.reshape(-1, 3).mean(axis=0))
        top, bottom = max(0, cy - span), min(band.height, cy + span + 1)
        left, right = max(0, cx - span), min(band.width, cx + span + 1)
        cut = np.s_[top:bottom, left:right]
        dot = red[cut] * cr
        dot += green[cut] * cg
        dot += blue[cut] * cb
        distance = square[cut] - np.float32(2.0) * dot
        distance += cr * cr + cg * cg + cb * cb
        window = best[cut]
        np.minimum(window, distance, out=window)
    return best


def _flood(allowed: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """The allowed pixels connected to a seed through allowed pixels, 4-connected.

    Whole runs along rows, then along columns, take what any of their pixels
    reached, until nothing changes.
    """
    reached = seeds & allowed
    count = int(reached.sum())
    while True:
        reached = _fill_runs(allowed, reached)
        reached = _fill_runs(allowed.T, reached.T).T
        now = int(reached.sum())
        if now == count:
            return reached
        count = now


def _fill_runs(allowed: np.ndarray, reached: np.ndarray) -> np.ndarray:
    """Each run of allowed pixels along the rows, wholly reached when any pixel of it is."""
    rows, cols = allowed.shape
    # A disallowed column at the end of each row, so no run carries on into the next row.
    padded = np.zeros((rows, cols + 1), bool)
    padded[:, :cols] = allowed
    flat = padded.ravel()
    starts = flat.copy()
    starts[1:] &= ~flat[:-1]
    # Each allowed pixel's run, numbered from 1; 0 for a disallowed pixel.
    run = (np.cumsum(starts) * flat).reshape(rows, cols + 1)[:, :cols]
    hit = np.zeros(int(starts.sum()) + 1, bool)
    hit[run[reached]] = True
    hit[0] = False
    return hit[run]


def _box_sum(values: np.ndarray, radius: int) -> np.ndarray:
    """The sum over a (2 radius + 1)^2 window at every pixel, of the window's part inside."""
    out = values
    for axis in (0, 1):
        size = out.shape[axis]
        pad = [(0, 0)] * out.ndim
        pad[axis] = (1, 0)
        sums = np.pad(np.cumsum(out, axis=axis), pad)
        index = np.arange(size)
        upper = np.minimum(index + radius + 1, size)
        lower = np.maximum(index - radius, 0)
        out = np.take(sums, upper, axis=axis) - np.take(sums, lower, axis=axis)
    return out


def _unmix(image: np.ndarray, filled: np.ndarray, other: np.ndarray, reach: int) -> np.ndarray:
    """How much of each pixel is the fill's: 1 in the fill, a fraction beside it, else 0.

    A pixel beside the fill is a mix of the fill's colour F and the other
    side's G, each its neighbours' mean: its share of F is where its colour
    falls on the line from G to F.
    """
    fill = filled.astype(np.float32)
    far = other.astype(np.float32)
    stack = np.concatenate([fill[..., None], image * fill[..., None],
                            far[..., None], image * far[..., None]], axis=-1)
    sums = _box_sum(stack, reach)
    beside = ~filled & (sums[..., 0] > 0) & (sums[..., 4] > 0)
    out = fill
    if not beside.any():
        return out
    pixel = image[beside]
    fill_colour = sums[..., 1:4][beside] / sums[..., 0][beside][:, None]
    other_colour = sums[..., 5:8][beside] / sums[..., 4][beside][:, None]
    towards = fill_colour - other_colour
    along = pixel - other_colour
    # Channels added in a fixed order, as everywhere here.
    contrast = towards[:, 0] ** 2 + towards[:, 1] ** 2 + towards[:, 2] ** 2
    projected = (along[:, 0] * towards[:, 0] + along[:, 1] * towards[:, 1]
                 + along[:, 2] * towards[:, 2])
    share = np.zeros_like(contrast)
    clear = contrast >= MIN_CONTRAST ** 2
    share[clear] = projected[clear] / contrast[clear]
    out[beside] = np.clip(share, 0.0, 1.0)
    return out
