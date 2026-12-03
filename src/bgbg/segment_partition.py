"""A piece of a Split, cut from its parent's decode: the clip, and the strokes before it.

A piece keeps its parent's decode (Row.asset), so the parent's matte is solved
once for all its pieces. Whatever reads a piece from that decode (its matte,
a refine's basis) replays the parents' strokes, then clips to the piece's
territories (segment_document.Partition); the piece's own strokes go on top.

Plain Python, as the document is.
"""
from __future__ import annotations

import segment_paint as paint
from segment_document import EMPTY, Alpha, Partition, Row, _line, _packed
from segment_geometry import HitMask
from segment_paint import Coverage, Stroke


def clip_mask(mask: HitMask, partition: Partition) -> HitMask:
    """The hard pixels of ``mask`` the partition's territories keep."""
    if not mask.area:
        return EMPTY
    limit = mask.x + mask.width
    return _packed((y, _line(mask, y) & partition.line(y, limit))
                   for y in range(mask.y, mask.y + mask.height))


def clip_alpha(alpha: Alpha | None, partition: Partition) -> Alpha | None:
    """The soft edge ``alpha`` inside the partition's territories, 0 elsewhere, cropped to
    the pixels it keeps."""
    if alpha is None:
        return None
    width = alpha.width
    limit = alpha.x + width
    kept: list[tuple[int, bytes]] = []
    for row in range(alpha.height):
        line = partition.line(alpha.y + row, limit) >> alpha.x
        pixels = alpha.pixels[row * width:(row + 1) * width]
        if not line or not any(pixels):
            kept.append((row, bytes(width)))
            continue
        # One byte a pixel, 0xFF where the territory keeps it: ANDed with the pixels.
        digits = format(line, f"0{width}b")[::-1].encode("ascii")
        keep = digits.translate(_KEEP_BYTES)
        clipped = (int.from_bytes(pixels, "little") & int.from_bytes(keep, "little"))
        kept.append((row, clipped.to_bytes(width, "little")))
    rows = [row for row, pixels in kept if any(pixels)]
    if not rows:
        return Alpha(alpha.x, alpha.y, 0, 0, b"")
    top, bottom = rows[0], rows[-1] + 1
    left = min(len(pixels) - len(pixels.lstrip(b"\0")) for _, pixels in kept[top:bottom]
               if any(pixels))
    right = max(len(pixels.rstrip(b"\0")) for _, pixels in kept[top:bottom] if any(pixels))
    data = b"".join(pixels[left:right] for _, pixels in kept[top:bottom])
    return Alpha(alpha.x + left, alpha.y + top, right - left, bottom - top, data)


_KEEP_BYTES = bytes.maketrans(b"01", b"\x00\xff")


def through_partition(row: Row, mask: HitMask, alpha: Alpha | None, width: int, height: int,
                      coverage: Coverage) -> tuple[HitMask, Alpha | None]:
    """A shape from ``row``'s decode (its matte, or the decode itself) as the piece takes
    it: its parents' strokes replayed, then clipped to its territories. Unchanged for a row
    no Split made."""
    partition = row.partition
    if partition is None:
        return mask, alpha
    strokes = [entry for entry in partition.strokes if isinstance(entry, Stroke)]
    mask, alpha = paint.paint(mask, alpha, strokes, width, height, coverage)
    return clip_mask(mask, partition), clip_alpha(alpha, partition)
