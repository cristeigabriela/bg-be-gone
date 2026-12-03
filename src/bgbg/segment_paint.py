"""Mask pixels for the redesigned Segment page: drawing them, painting them, handing them on.

Plain Python, like segment_geometry: the window runs on the system Python.
Masks are segment_geometry.HitMask crops; each row reads as an int whose
bit k is the pixel at x + k, so a whole row is one operation.

  - expand / outline_bits: a mask's bytes, for an A8 texture on the canvas.
  - intersect, subtract, union: the pixels a cut would remove, what's kept.
  - Stroke / paint: Edit shape's brush, at source resolution. A stroke that
    follows the photo's edges paints the coverage segment_snap worked out,
    stretch by stretch (stretches), merged into one (merge).
  - gray_png: a full-size mask PNG for the worker, which reads masks as files.
"""
from __future__ import annotations

import re
import struct
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from math import ceil, floor
from typing import Any, Optional

from segment_document import Alpha
from segment_geometry import HitMask

OPAQUE = 255
"""A fully opaque alpha byte."""

EMPTY = HitMask(0, 0, 0, 0, b"")

# Each packed byte as the eight alpha bytes it stands for, least significant bit first.
_EXPANDED = tuple(bytes(OPAQUE if value >> bit & 1 else 0 for bit in range(8))
                  for value in range(256))


def _line(mask: HitMask, y: int) -> int:
    """Row ``y`` of ``mask`` as an int, bit k set where the pixel at x = k is."""
    if not mask.y <= y < mask.y + mask.height:
        return 0
    start = (y - mask.y) * mask.stride
    return int.from_bytes(mask.bits[start:start + mask.stride], "little") << mask.x


def _packed(lines: Iterable[tuple[int, int]]) -> HitMask:
    """A mask from (y, row bits) pairs, as _line gives them, cropped to its set pixels."""
    nonempty = [(y, bits) for y, bits in lines if bits]
    if not nonempty:
        return EMPTY
    x = min((bits & -bits).bit_length() - 1 for _, bits in nonempty)
    width = max(bits.bit_length() for _, bits in nonempty) - x
    top = nonempty[0][0]
    height = nonempty[-1][0] - top + 1
    stride = (width + 7) // 8
    data = bytearray(stride * height)
    for y, bits in nonempty:
        start = (y - top) * stride
        data[start:start + stride] = (bits >> x).to_bytes(stride, "little")
    return HitMask(x, top, width, height, bytes(data))


def _rows(masks: Sequence[HitMask]) -> range:
    live = [mask for mask in masks if mask.area]
    if not live:
        return range(0)
    return range(min(m.y for m in live), max(m.y + m.height for m in live))


def union(masks: Iterable[HitMask]) -> HitMask:
    """Every pixel any of ``masks`` covers."""
    masks = [mask for mask in masks if mask.area]
    if len(masks) <= 1:
        return masks[0] if masks else EMPTY

    def line(y: int) -> int:
        bits = 0
        for mask in masks:
            bits |= _line(mask, y)
        return bits

    return _packed((y, line(y)) for y in _rows(masks))


def intersect(a: HitMask, b: HitMask) -> HitMask:
    """The pixels both masks cover."""
    top, bottom = max(a.y, b.y), min(a.y + a.height, b.y + b.height)
    return _packed((y, _line(a, y) & _line(b, y)) for y in range(top, bottom))


def subtract(a: HitMask, b: HitMask) -> HitMask:
    """The pixels of ``a`` that ``b`` doesn't cover."""
    if not b.area:
        return a
    return _packed((y, _line(a, y) & ~_line(b, y)) for y in range(a.y, a.y + a.height))


def expand(mask: HitMask) -> bytes:
    """The mask in its own box as alpha bytes, one a pixel, row by row: an A8 texture."""
    stride, width = mask.stride, mask.width
    bits = mask.bits
    out = bytearray()
    for row in range(mask.height):
        packed = bits[row * stride:(row + 1) * stride]
        out += b"".join(map(_EXPANDED.__getitem__, packed))[:width]
    return bytes(out)


# Each byte's 8 bits ORed in pairs, as the 4 bits they become; and a nibble moved up 4.
_PAIRS = bytes(sum(((value >> (2 * bit)) & 3 != 0) << bit for bit in range(4))
               for value in range(256))
_HIGH_NIBBLE = bytes((value << 4) & 0xFF for value in range(256))


def _halve(bits: int) -> int:
    """A row with each pair of pixels ORed into one: pixel x is 2x or 2x + 1 of ``bits``."""
    if not bits:
        return 0
    data = bits.to_bytes((bits.bit_length() + 15) // 16 * 2, "little").translate(_PAIRS)
    # Byte j now holds 4 output pixels, 4j..4j+3: even bytes go low, odd bytes high.
    return (int.from_bytes(data[0::2], "little")
            | int.from_bytes(data[1::2].translate(_HIGH_NIBBLE), "little"))


def pooled(mask: HitMask, level: int) -> HitMask:
    """``mask`` at 1 / 2**level of its size: a pixel is set where any it covers is.

    Pixel (x, y) stands for source pixels x * 2**level up to the next one. Drawn
    at a zoom where a source pixel is smaller than a screen pixel, the outline
    stays within a screen pixel of the true one.
    """
    if level <= 0 or not mask.area:
        return mask
    step = 1 << level
    stride, data = mask.stride, mask.bits
    # Rows are ORed in the mask's own coordinates, shifted only onto the coarse grid.
    offset, base = mask.x & (step - 1), mask.x >> level
    lines = []
    for top in range(mask.y >> level, ((mask.y + mask.height - 1) >> level) + 1):
        first = max(mask.y, top * step) - mask.y
        last = min(mask.y + mask.height, (top + 1) * step) - mask.y
        bits = 0
        for row in range(first, last):
            bits |= int.from_bytes(data[row * stride:(row + 1) * stride], "little")
        bits <<= offset
        for _ in range(level):
            bits = _halve(bits)
        lines.append((top, bits << base))
    return _packed(lines)


def _spread(bits: int, reach: int) -> int:
    """A row with every set pixel grown ``reach`` pixels both ways."""
    for _ in range(reach):
        bits |= (bits << 1) | (bits >> 1)
    return bits


def ring(mask: HitMask, reach: int) -> HitMask:
    """The pixels within ``reach`` of ``mask`` (a square around each) but not in it: its outline.

    One texture an outline instead of the mask drawn nine times: Cairo pays
    for every texture pixel it reads, on every draw.
    """
    if not mask.area or reach <= 0:
        return EMPTY
    top, bottom = mask.y - reach, mask.y + mask.height + reach
    grown = {y: _spread(_line(mask, y), reach) for y in range(mask.y, mask.y + mask.height)}
    lines = []
    for y in range(max(0, top), bottom):
        bits = 0
        for near in range(y - reach, y + reach + 1):
            bits |= grown.get(near, 0)
        lines.append((y, bits & ~_line(mask, y)))
    return _packed(lines)


def contours(mask: HitMask) -> list[list[tuple[int, int]]]:
    """Every closed outline of ``mask``'s pixels: outer edges and holes, along pixel edges.

    Points are pixel corners in the mask's own coordinates. Each outline runs
    with the mask on its right (clockwise on screen, where y grows down), and
    keeps only its corners.
    """
    if not mask.area:
        return []
    # Each directed edge, start corner -> end corners: the mask is on its right.
    edges: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def add(start: tuple[int, int], end: tuple[int, int]) -> None:
        edges.setdefault(start, []).append(end)

    def runs(bits: int):
        """(first, last) pixel of each run of set bits."""
        starts = bits & ~(bits << 1)
        ends = bits & ~(bits >> 1)
        while starts:
            low = starts & -starts
            high = ends & -ends
            yield low.bit_length() - 1, high.bit_length() - 1
            starts ^= low
            ends ^= high

    def ones(bits: int):
        while bits:
            low = bits & -bits
            yield low.bit_length() - 1
            bits ^= low

    above = 0
    for y in range(mask.y, mask.y + mask.height + 1):
        row = _line(mask, y)
        # A row's top edge runs east; the row above's exposed bottom edge runs west.
        for first, last in runs(row & ~above):
            add((first, y), (last + 1, y))
        for first, last in runs(above & ~row):
            add((last + 1, y), (first, y))
        # A left edge runs north, a right edge south.
        for x in ones(row & ~(row << 1)):
            add((x, y + 1), (x, y))
        for x in ones(row & ~(row >> 1)):
            add((x + 1, y), (x + 1, y + 1))
        above = row

    outlines = []
    while edges:
        start = next(iter(edges))
        points = [start]
        at = start
        while True:
            ends = edges[at]
            end = ends.pop()
            if not ends:
                del edges[at]
            if end == start:
                break
            points.append(end)
            at = end
        outlines.append(_corners(points))
    return outlines


def _corners(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """A closed outline with the points along its straight runs dropped."""
    count = len(points)
    out = []
    for i, (x, y) in enumerate(points):
        px, py = points[i - 1]
        nx, ny = points[(i + 1) % count]
        # Collinear: both neighbours share this point's x, or both its y.
        if (px == x == nx) or (py == y == ny):
            continue
        out.append((x, y))
    return out or points


def centre(mask: HitMask) -> tuple[float, float]:
    """The middle of a mask's box, in source pixels: where a glyph goes."""
    return mask.x + mask.width / 2, mask.y + mask.height / 2


class PaintSign(Enum):
    """Paint in adds the pixels under the brush; Paint out takes them away."""

    IN = "in"
    OUT = "out"


class Edge(Enum):
    """Where a stroke's edge falls inside its brush disc."""

    # Along the photo's edges: the worker works out the stroke's coverage (segment_snap).
    # Until it arrives, the stroke paints its disc exactly.
    FOLLOW = "follow"
    # The disc itself, every pixel fully in or out: Shift held at the press.
    EXACT = "exact"


class StrokeFormatError(ValueError):
    """A stroke sent between the window and the worker that can't be read."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"malformed stroke: {reason}")
        self.reason = reason


@dataclass(frozen=True)
class Stroke:
    """One brush stroke, in source pixels: a disc of ``radius`` along ``points``."""

    sign: PaintSign
    radius: float
    points: tuple[tuple[float, float], ...]
    edge: Edge = Edge.FOLLOW

    def to_json(self) -> dict[str, Any]:
        """The stroke as seg_snap sends it to the worker."""
        return {"sign": self.sign.value, "radius": self.radius, "edge": self.edge.value,
                "points": [[x, y] for x, y in self.points]}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Stroke:
        try:
            points = tuple((float(x), float(y)) for x, y in data["points"])
            stroke = cls(PaintSign(data["sign"]), float(data["radius"]), points,
                         Edge(data["edge"]))
        except (KeyError, TypeError, ValueError) as err:
            raise StrokeFormatError(str(err)) from err
        if not points:
            raise StrokeFormatError("a stroke needs at least one point")
        return stroke


STRETCH_RADII = 4.0
"""A FOLLOW stroke's coverage is worked out in stretches this many radii of path long, each in
its own box, so a diagonal drag doesn't work over the whole rectangle it spans."""


def stretches(stroke: Stroke) -> list[Stroke]:
    """The stroke in pieces of at most STRETCH_RADII radii of path, sharing their end points.

    Each piece's disc is the same dabs as the whole stroke's there, so the
    pieces' discs together are exactly the stroke's.
    """
    closed, last = split_stretches(stroke)
    return [*closed, last] if last is not None else closed


def split_stretches(stroke: Stroke) -> tuple[list[Stroke], Stroke | None]:
    """``stretches``, as the closed ones and the open last one (None when the last closed).

    A closed piece stays the same as points are added to the stroke: only
    the open one grows. So a stroke being dragged has its closed pieces
    worked out while it's still being drawn, and they're its release's too.
    """
    points = stroke.points
    longest = STRETCH_RADII * max(stroke.radius, 1.0)
    closed = []
    first, length = 0, 0.0
    for index in range(1, len(points)):
        (x0, y0), (x1, y1) = points[index - 1], points[index]
        length += ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        if length >= longest:
            closed.append(replace(stroke, points=points[first:index + 1]))
            first, length = index, 0.0
    # The path past the last closed piece; a lone point stands alone only as a whole stroke.
    if first < len(points) - 1 or first == 0:
        return closed, replace(stroke, points=points[first:])
    return closed, None


# What a FOLLOW stroke paints instead of its disc, once the worker worked it out:
# one byte a pixel inside the disc's box. None paints the disc, exactly.
Coverage = Callable[[Stroke], Optional[Alpha]]


def _no_coverage(stroke: Stroke) -> Alpha | None:
    return None


def _disc_spans(stroke: Stroke, width: int, height: int) -> Iterator[tuple[int, int, int]]:
    """(y, first x, last x + 1) for every source row the stroke touches, inside the image."""
    radius = max(0.5, stroke.radius)
    spans: dict[int, tuple[int, int]] = {}
    points = list(stroke.points)
    # Dabs every half radius, so a fast drag leaves no gaps between its points.
    dabs: list[tuple[float, float]] = points[:1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        steps = max(1, int(max(abs(x1 - x0), abs(y1 - y0)) / (radius / 2)))
        dabs.extend((x0 + (x1 - x0) * k / steps, y0 + (y1 - y0) * k / steps)
                    for k in range(1, steps + 1))
    for cx, cy in dabs:
        for y in range(max(0, int(cy - radius)), min(height, int(cy + radius) + 1)):
            dy = y + 0.5 - cy
            reach = radius * radius - dy * dy
            if reach < 0:
                continue
            half = reach ** 0.5
            # Every pixel whose centre the disc covers.
            left = max(0, ceil(cx - half - 0.5))
            right = min(width, floor(cx + half - 0.5) + 1)
            if right <= left:
                continue
            old = spans.get(y)
            spans[y] = (min(old[0], left), max(old[1], right)) if old else (left, right)
    for y in sorted(spans):
        yield (y, *spans[y])


def stroke_mask(stroke: Stroke, width: int, height: int) -> HitMask:
    """The pixels a stroke covers."""
    return _packed((y, ((1 << (right - left)) - 1) << left)
                   for y, left, right in _disc_spans(stroke, width, height))


HALF = 128
"""A coverage byte from here up puts its pixel in the hard mask."""

# Each coverage byte as "1" when it reaches HALF, else "0": a row in base 2, for int().
_HALF_DIGITS = bytes.maketrans(bytes(range(256)), b"0" * HALF + b"1" * (256 - HALF))

# In a coverage row: a run of full bytes, or a run of partial ones. Zero bytes paint nothing.
_COVERAGE_RUNS = re.compile(rb"\xff+|[\x01-\xfe]+")


def _runs(bits: int) -> Iterator[tuple[int, int]]:
    """(first x, last x + 1) of each run of set bits in a row, left to right."""
    while bits:
        start = (bits & -bits).bit_length() - 1
        shifted = bits >> start
        # The lowest clear bit above the run, minus one, is the run's length.
        length = (~shifted & (shifted + 1)).bit_length() - 1
        yield start, start + length
        bits &= ~(((1 << length) - 1) << start)


def over_half(coverage: Alpha) -> HitMask:
    """The pixels a stroke's coverage puts in the hard mask: those of at least HALF."""

    def line(row: int) -> int:
        start = row * coverage.width
        digits = coverage.pixels[start:start + coverage.width].translate(_HALF_DIGITS)
        # Bit k is the pixel at x + k: the row's first pixel is the lowest digit.
        return int(digits[::-1], 2) << coverage.x if coverage.width else 0

    return _packed((coverage.y + row, line(row)) for row in range(coverage.height))


# Each coverage byte as "1" when it is OPAQUE, else "0".
_FULL_DIGITS = bytes.maketrans(bytes(range(256)), b"0" * OPAQUE + b"1")


def full(coverage: Alpha) -> HitMask:
    """The pixels a stroke's coverage takes all of: a paint-in leaves them opaque, a
    paint-out clear, whatever was there before."""

    def line(row: int) -> int:
        start = row * coverage.width
        digits = coverage.pixels[start:start + coverage.width].translate(_FULL_DIGITS)
        return int(digits[::-1], 2) << coverage.x if coverage.width else 0

    return _packed((coverage.y + row, line(row)) for row in range(coverage.height))


@dataclass(frozen=True)
class Intent:
    """What a row's brush strokes decided, the later stroke winning where they overlap.

    ``inside`` holds the pixels a paint-in left opaque, ``outside`` those a
    paint-out left clear, and ``footprint`` every paint-in's disc. A refine
    never lets ViTMatte undo the first two.
    """

    inside: HitMask
    outside: HitMask
    footprint: HitMask


def intent(strokes: Sequence[Stroke], width: int, height: int,
           coverage: Coverage = _no_coverage) -> Intent:
    """The intent of ``strokes``, in order. A stroke without coverage decides its whole disc,
    as paint paints it."""
    inside = outside = footprint = EMPTY
    for stroke in strokes:
        disc = stroke_mask(stroke, width, height)
        soft = coverage(stroke) if stroke.edge is Edge.FOLLOW else None
        decided = disc if soft is None else intersect(full(soft), disc)
        if stroke.sign is PaintSign.IN:
            inside = union((inside, decided))
            outside = subtract(outside, decided)
            footprint = union((footprint, disc))
        else:
            outside = union((outside, decided))
            inside = subtract(inside, decided)
    return Intent(inside, outside, footprint)


@dataclass(frozen=True)
class _Painted:
    """One stroke as paint applies it: its pixels, and its coverage when it has one."""

    sign: PaintSign
    covered: HitMask
    soft: Alpha | None


def paint(mask: HitMask, alpha: Alpha | None, strokes: Sequence[Stroke],
          width: int, height: int,
          coverage: Coverage = _no_coverage) -> tuple[HitMask, Alpha | None]:
    """A shape after its brush strokes, in order.

    A stroke without coverage (Edge.EXACT, or FOLLOW before its coverage
    arrives) sets every pixel of its disc fully in or fully out.

    A stroke with coverage c paints as Result combines shapes: Paint in takes
    max(alpha, c), as rows unite; Paint out takes alpha x (1 - c), as a cut
    does. So over a solved matte, a hair strand the stroke left out keeps the
    matte's alpha. The hard mask gains, or loses, the pixels of c >= HALF.
    """
    if not strokes:
        return mask, alpha
    hard = mask
    painted = []
    for stroke in strokes:
        soft = coverage(stroke) if stroke.edge is Edge.FOLLOW else None
        covered = stroke_mask(stroke, width, height) if soft is None else over_half(soft)
        painted.append(_Painted(stroke.sign, covered, soft))
        hard = union((hard, covered)) if stroke.sign is PaintSign.IN else subtract(hard, covered)
    if alpha is None:
        if all(step.soft is None for step in painted):
            return hard, None
        # A shape with no soft edge of its own: its hard pixels are its alpha.
        alpha = Alpha(mask.x, mask.y, mask.width, mask.height, expand(mask))
    added = [step.soft for step in painted if step.soft is not None and step.sign is PaintSign.IN]
    crops = [crop for crop in (alpha, hard, *added) if crop.width and crop.height]
    if not crops:
        return hard, None
    left, top = min(c.x for c in crops), min(c.y for c in crops)
    right = max(c.x + c.width for c in crops)
    bottom = max(c.y + c.height for c in crops)
    span = right - left
    pixels = bytearray(span * (bottom - top))
    for row in range(alpha.height):
        start = (alpha.y + row - top) * span + alpha.x - left
        pixels[start:start + alpha.width] = alpha.pixels[row * alpha.width:
                                                         (row + 1) * alpha.width]
    canvas = _Canvas(pixels, left, top, right, bottom)
    for step in painted:
        if step.soft is None:
            canvas.fill(step.covered, OPAQUE if step.sign is PaintSign.IN else 0)
        else:
            canvas.blend(step.soft, step.sign)
    return hard, Alpha(left, top, span, bottom - top, bytes(pixels))


@dataclass(frozen=True)
class _Canvas:
    """Alpha bytes in the box [left, right) x [top, bottom), which paint draws strokes onto."""

    pixels: bytearray
    left: int
    top: int
    right: int
    bottom: int

    def fill(self, covered: HitMask, value: int) -> None:
        """Every pixel of ``covered`` set to ``value``: an exact stroke."""
        span = self.right - self.left
        for y in range(max(self.top, covered.y), min(self.bottom, covered.y + covered.height)):
            row = (y - self.top) * span - self.left
            for first, last in _runs(_line(covered, y)):
                first, last = max(first, self.left), min(last, self.right)
                if first < last:
                    self.pixels[row + first:row + last] = bytes([value]) * (last - first)

    def blend(self, soft: Alpha, sign: PaintSign) -> None:
        """A stroke's coverage drawn on: Paint in takes the max, Paint out multiplies."""
        span = self.right - self.left
        full = OPAQUE if sign is PaintSign.IN else 0
        for row in range(max(0, self.top - soft.y), min(soft.height, self.bottom - soft.y)):
            line = soft.pixels[row * soft.width:(row + 1) * soft.width]
            base = (soft.y + row - self.top) * span - self.left
            for run in _COVERAGE_RUNS.finditer(line):
                first, last = max(soft.x + run.start(), self.left), min(soft.x + run.end(),
                                                                       self.right)
                if first >= last:
                    continue
                if line[run.start()] == OPAQUE:
                    self.pixels[base + first:base + last] = bytes([full]) * (last - first)
                    continue
                for x in range(first, last):
                    c, at = line[x - soft.x], base + x
                    old = self.pixels[at]
                    # The same rounding as Result's cut: (a x (255 - c) + 127) // 255.
                    self.pixels[at] = (max(old, c) if sign is PaintSign.IN
                                       else (old * (OPAQUE - c) + 127) // OPAQUE)


def merge(coverages: Iterable[Alpha]) -> Alpha:
    """Coverages as one, each pixel the most any of them gives it, over all their boxes.

    A stroke's stretches merged give the stroke's coverage, byte for byte as
    segment_snap.snap merges them in the worker.
    """
    live = [c for c in coverages if c.width and c.height]
    if not live:
        return Alpha(0, 0, 0, 0, b"")
    left, top = min(c.x for c in live), min(c.y for c in live)
    right = max(c.x + c.width for c in live)
    bottom = max(c.y + c.height for c in live)
    canvas = _Canvas(bytearray((right - left) * (bottom - top)), left, top, right, bottom)
    for coverage in live:
        # Paint in's blend is the max, and it leaves the canvas alone where a coverage is 0.
        canvas.blend(coverage, PaintSign.IN)
    return Alpha(left, top, right - left, bottom - top, bytes(canvas.pixels))


def full_alpha(mask: HitMask, alpha: Alpha | None, width: int, height: int) -> bytes:
    """A shape over the whole image, one alpha byte a pixel: its soft edge, or its hard pixels."""
    rows = bytearray(width * height)
    if alpha is not None and alpha.width:
        for row in range(alpha.height):
            start = (alpha.y + row) * width + alpha.x
            rows[start:start + alpha.width] = alpha.pixels[row * alpha.width:
                                                           (row + 1) * alpha.width]
        return bytes(rows)
    crop = expand(mask)
    for row in range(mask.height):
        start = (mask.y + row) * width + mask.x
        rows[start:start + mask.width] = crop[row * mask.width:(row + 1) * mask.width]
    return bytes(rows)


def frame(width: int, height: int) -> HitMask:
    """Every pixel of a width x height image: Whole photo's shape."""
    full = (1 << width) - 1
    return _packed((y, full) for y in range(height))


def clear(pixels: bytes, width: int, holes: HitMask) -> bytes:
    """Full-image alpha bytes with every pixel of ``holes`` set to 0: a cut, hard-edged."""
    out = bytearray(pixels)
    # 0 where a hole is, 255 elsewhere: ANDed bytewise with the alpha, as one big int a row.
    keep = expand(holes).translate(_INVERTED)
    span = holes.width
    for row in range(holes.height):
        start = (holes.y + row) * width + holes.x
        mask = int.from_bytes(keep[row * span:(row + 1) * span], "little")
        old = int.from_bytes(out[start:start + span], "little")
        out[start:start + span] = (old & mask).to_bytes(span, "little")
    return bytes(out)


_INVERTED = bytes(OPAQUE - value for value in range(256))


def _chunk(kind: bytes, data: bytes) -> bytes:
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))


def gray_png(pixels: bytes, width: int, height: int) -> bytes:
    """An 8-bit grayscale PNG of ``pixels`` (width x height bytes), as the worker reads masks.

    Fast compression: a hand-off file, read once.
    """
    raw = b"".join(b"\0" + pixels[row * width:(row + 1) * width] for row in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header)
            + _chunk(b"IDAT", zlib.compress(raw, 1)) + _chunk(b"IEND", b""))
