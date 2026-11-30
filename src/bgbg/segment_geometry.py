"""Exact source-pixel geometry shared by the worker and the window.

Plain Python, no NumPy: the window runs on the system Python, and NumPy is
only the worker's. Masks come from segmentation.publish_mask's hard crops.
"""
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType


class MaskLayoutError(ValueError):
    """A packed crop and its dimensions disagree."""


# The frontend also supports Python 3.9.
_popcount = getattr(int, "bit_count", lambda bits: bin(bits).count("1"))


PRELOADED = "bytes"
"""A crop record's key for its file's bytes, read ahead off the GTK thread (preload)."""


@dataclass(frozen=True)
class HitMask:
    """An object's hard pixels in its box at (x, y), one bit a pixel.

    ``bits`` holds ``height`` rows of ``stride`` bytes, least significant bit
    first, as np.packbits(bitorder="little") packs them. Bits past ``width``
    pad each row to a byte, and must be 0. ``area`` counts the set pixels.
    """

    x: int
    y: int
    width: int
    height: int
    bits: bytes
    area: int = field(init=False)

    def __post_init__(self):
        stride = self.stride
        bits = bytes(self.bits)
        if min(self.width, self.height) < 0 or len(bits) != stride * self.height:
            raise MaskLayoutError("packed crop dimensions do not match its data")
        if self.width % 8 and any(value >> (self.width % 8) for value in bits[stride-1::stride]):
            raise MaskLayoutError("packed crop contains set padding bits")
        object.__setattr__(self, "bits", bits)
        object.__setattr__(self, "area", _popcount(int.from_bytes(bits, "little")))

    @property
    def stride(self):
        return (self.width + 7) // 8

    @classmethod
    def from_rows(cls, x, y, rows):
        width = None
        height = 0
        packed = bytearray()
        for row in rows:
            row = tuple(row)
            if width is None:
                width = len(row)
            if width != len(row):
                raise MaskLayoutError("packed crop has rows of different lengths")
            value = sum(1 << col for col, covered in enumerate(row) if covered)
            packed.extend(value.to_bytes((width + 7) // 8, "little"))
            height += 1
        return cls(x, y, width or 0, height, bytes(packed))

    @classmethod
    def read(cls, asset):
        """A crop from a publish_mask record: its bytes if they were read ahead, else its file."""
        data = asset.get(PRELOADED)
        if data is None:
            data = Path(asset["path"]).read_bytes()
        x, y, width, height = asset["box"]
        return cls(x, y, width, height, data)

    def covers(self, x, y):
        col, row = x - self.x, y - self.y
        if not (0 <= col < self.width and 0 <= row < self.height):
            return False
        return bool(self.bits[row * self.stride + col // 8] & (1 << (col % 8)))

    def rows(self):
        """Each row as an int: bit k set means the pixel at x + k is."""
        stride = self.stride
        data = memoryview(self.bits)
        for row in range(self.height):
            start = row * stride
            yield int.from_bytes(data[start:start + stride], "little")


def _intersection(a, rows_a, b, rows_b):
    """How many pixels two masks share, from their rows (HitMask.rows)."""
    # Shift the left one's rows so both start at b.x; its bits past b's box
    # meet b's zeros.
    if a.x > b.x:
        a, rows_a, b, rows_b = b, rows_b, a, rows_a
    shift = b.x - a.x
    if shift >= a.width:
        return 0
    top, bottom = max(a.y, b.y), min(a.y + a.height, b.y + b.height)
    return sum(
        _popcount((rows_a[y - a.y] >> shift) & rows_b[y - b.y])
        for y in range(top, bottom)
    )


class Geometry:
    """How a set of objects' masks ({id: HitMask}) lie on each other.

    Built once per set of masks, away from pointer motion: it compares every
    pair. Then:
      - ``order``: the ids by area, largest first; equal areas by lower id.
        A pixel's stack (``stack``) is in this order.
      - ``parents``: {id: the id it nests under, or None}. An object nests
        under the smallest strictly larger one holding at least 90% of its
        pixels, so equal masks never nest under each other.
      - ``winners``: the wholes, for Keep all wholes: every id that comes
        first in some pixel's stack. A part sticking out of its parent wins.
      - ``overlap(a, b)``: how many pixels two objects share.
    """

    def __init__(self, masks):
        self.masks = MappingProxyType(dict(masks))
        self.order = tuple(sorted(masks, key=lambda oid: (-masks[oid].area, oid)))
        rows = {oid: tuple(mask.rows()) for oid, mask in masks.items()}
        self._overlaps = {}
        parents = {}
        winners = []
        occupied = {}
        origin = min((mask.x for mask in masks.values()), default=0)
        for i, oid in enumerate(self.order):
            mask = masks[oid]
            parent = None
            for other_id in self.order[:i]:
                other = masks[other_id]
                count = _intersection(mask, rows[oid], other, rows[other_id])
                if count:
                    pair = (min(oid, other_id), max(oid, other_id))
                    self._overlaps[pair] = count
                    if other.area > mask.area and 10 * count >= 9 * mask.area:
                        candidate = (other.area, other_id)
                        if parent is None or candidate < parent:
                            parent = candidate
            parents[oid] = parent[1] if parent else None
            # occupied: {y: the pixels of the ids before it in order, bit k at
            # x = origin + k};
            # a pixel of this one not in it is a pixel where it comes first.
            wins = False
            for y, row in enumerate(rows[oid], mask.y):
                aligned = row << (mask.x - origin)
                previous = occupied.get(y, 0)
                if aligned & ~previous:
                    wins = True
                    occupied[y] = previous | aligned
            if wins:
                winners.append(oid)
        self.parents = MappingProxyType(parents)
        self.winners = tuple(winners)

    def stack(self, x, y):
        return tuple(oid for oid in self.order if self.masks[oid].covers(x, y))

    def overlap(self, left, right):
        if left == right:
            return self.masks[left].area
        return self._overlaps.get((min(left, right), max(left, right)), 0)
