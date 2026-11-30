"""Mask pixels for the redesigned Segment page: drawing them, painting them, handing them on.

Plain Python, like segment_geometry: the window runs on the system Python.
Masks are segment_geometry.HitMask crops; each row reads as an int whose
bit k is the pixel at x + k, so a whole row is one operation.

  - expand / outline_bits: a mask's bytes, for an A8 texture on the canvas.
  - intersect, subtract, union: the pixels a cut would remove, what's kept.
  - Stroke / paint: Edit shape's brush, at source resolution.
  - gray_png: a full-size mask PNG for the worker, which reads masks as files.
"""
from __future__ import annotations

import struct
import zlib
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from enum import Enum
from math import ceil, floor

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


def centre(mask: HitMask) -> tuple[float, float]:
    """The middle of a mask's box, in source pixels: where a glyph goes."""
    return mask.x + mask.width / 2, mask.y + mask.height / 2


class PaintSign(Enum):
    """Paint in adds the pixels under the brush; Paint out takes them away."""

    IN = "in"
    OUT = "out"


@dataclass(frozen=True)
class Stroke:
    """One brush stroke, in source pixels: a disc of ``radius`` along ``points``."""

    sign: PaintSign
    radius: float
    points: tuple[tuple[float, float], ...]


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


def paint(mask: HitMask, alpha: Alpha | None, strokes: Sequence[Stroke],
          width: int, height: int) -> tuple[HitMask, Alpha | None]:
    """A shape after its brush strokes, in order: Paint in sets pixels opaque, out clears them.

    The soft edge follows: a painted pixel is fully in or fully out, so the
    artist's final edge is what the brush left.
    """
    if not strokes:
        return mask, alpha
    hard = mask
    painted = []
    for stroke in strokes:
        covered = stroke_mask(stroke, width, height)
        painted.append((stroke.sign, covered))
        hard = union((hard, covered)) if stroke.sign is PaintSign.IN else subtract(hard, covered)
    if alpha is None:
        return hard, None
    crops = [crop for crop in (alpha, hard) if crop.width and crop.height]
    if not crops:
        return hard, None
    left, top = min(c.x for c in crops), min(c.y for c in crops)
    right = max(c.x + c.width for c in crops)
    bottom = max(c.y + c.height for c in crops)
    pixels = bytearray(alpha.at(x, y) for y in range(top, bottom) for x in range(left, right))
    span = right - left
    for sign, covered in painted:
        value = OPAQUE if sign is PaintSign.IN else 0
        for y in range(max(top, covered.y), min(bottom, covered.y + covered.height)):
            bits = _line(covered, y)
            row = (y - top) * span
            while bits:
                low = bits & -bits
                x = low.bit_length() - 1
                bits ^= low
                if left <= x < right:
                    pixels[row + x - left] = value
    return hard, Alpha(left, top, span, bottom - top, bytes(pixels))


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
