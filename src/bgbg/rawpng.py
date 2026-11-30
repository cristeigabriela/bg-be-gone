"""PNG files from raw pixel rows, and back, with the standard library only.

The automation server (automation.py) writes its screenshots and recorded
frames with this, and tools/uidrive.py reads them back to compare and tile
them, under any Python, with no imaging package installed.

Only 8-bit RGB and RGBA, the two layouts those tools use. Rows are written
unfiltered (filter type 0), which costs some size and saves the time a
filter takes in pure Python; reading undoes every filter, so a PNG another
program wrote reads too.
"""

from __future__ import annotations

import enum
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class Layout(enum.Enum):
    """The pixel layouts this module reads and writes: PNG's colour types."""

    RGB = 2
    RGBA = 6

    @property
    def channels(self) -> int:
        return 3 if self is Layout.RGB else 4


class Speed(enum.IntEnum):
    """zlib's compression level: FAST for frames recorded while the app runs."""

    FAST = 1
    SMALL = 6


class PngError(ValueError):
    """A file this module can't read: not a PNG, or a layout it doesn't support."""


@dataclass(frozen=True)
class Image:
    """Pixels, top row first, each row ``width * layout.channels`` bytes, no padding."""

    width: int
    height: int
    layout: Layout
    pixels: bytes

    @property
    def stride(self) -> int:
        return self.width * self.layout.channels

    def row(self, y: int) -> bytes:
        return self.pixels[y * self.stride : (y + 1) * self.stride]


def _chunk(kind: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    )


def encode(image: Image, speed: Speed = Speed.FAST) -> bytes:
    """``image`` as PNG file bytes."""
    stride = image.stride
    rows = b"".join(
        b"\x00" + image.pixels[y * stride : (y + 1) * stride] for y in range(image.height)
    )
    header = struct.pack(">IIBBBBB", image.width, image.height, 8, image.layout.value, 0, 0, 0)
    return (
        _SIGNATURE
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(rows, int(speed)))
        + _chunk(b"IEND", b"")
    )


def from_rows(width: int, height: int, layout: Layout, data: bytes, stride: int) -> Image:
    """An Image from rows ``stride`` bytes apart, as GDK hands texture bytes over."""
    tight = width * layout.channels
    if stride == tight:
        return Image(width, height, layout, bytes(data[: tight * height]))
    return Image(
        width,
        height,
        layout,
        b"".join(data[y * stride : y * stride + tight] for y in range(height)),
    )


def write(path: str | Path, image: Image, speed: Speed = Speed.FAST) -> None:
    """Write ``image`` to ``path`` aside and rename it, so no reader sees half a file."""
    path = Path(path)
    part = path.with_name(path.name + ".part")
    part.write_bytes(encode(image, speed))
    part.replace(path)


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _unfilter(kind: int, line: bytearray, previous: bytes, bpp: int) -> None:
    """Undo filter ``kind`` on ``line`` in place (PNG spec, section 9)."""
    if kind == 0:
        return
    n = len(line)
    if kind == 1:
        for i in range(bpp, n):
            line[i] = (line[i] + line[i - bpp]) & 0xFF
    elif kind == 2:
        for i in range(n):
            line[i] = (line[i] + previous[i]) & 0xFF
    elif kind == 3:
        for i in range(n):
            left = line[i - bpp] if i >= bpp else 0
            line[i] = (line[i] + ((left + previous[i]) >> 1)) & 0xFF
    elif kind == 4:
        for i in range(n):
            left = line[i - bpp] if i >= bpp else 0
            corner = previous[i - bpp] if i >= bpp else 0
            line[i] = (line[i] + _paeth(left, previous[i], corner)) & 0xFF
    else:
        raise PngError(f"unknown PNG row filter {kind}")


def decode(data: bytes) -> Image:
    """The pixels of PNG file bytes: 8-bit RGB or RGBA, not interlaced."""
    if not data.startswith(_SIGNATURE):
        raise PngError("not a PNG file")
    pos = len(_SIGNATURE)
    header = None
    compressed = []
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        kind = data[pos + 4 : pos + 8]
        body = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            compressed.append(body)
        elif kind == b"IEND":
            break
    if header is None:
        raise PngError("a PNG without a header")
    width, height, depth, colour, _compression, _filter, interlace = header
    try:
        layout = Layout(colour)
    except ValueError:
        raise PngError(f"PNG colour type {colour} isn't RGB or RGBA") from None
    if depth != 8 or interlace != 0:
        raise PngError("only 8-bit, non-interlaced PNGs are read")
    raw = zlib.decompress(b"".join(compressed))
    stride = width * layout.channels
    out = bytearray()
    previous = bytes(stride)
    for y in range(height):
        start = y * (stride + 1)
        line = bytearray(raw[start + 1 : start + 1 + stride])
        _unfilter(raw[start], line, previous, layout.channels)
        out += line
        previous = bytes(line)
    return Image(width, height, layout, bytes(out))


def read(path: str | Path) -> Image:
    return decode(Path(path).read_bytes())
