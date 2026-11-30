"""rawpng: PNG files from raw pixel rows and back, standard library only."""

import struct
import zlib

import rawpng


def test_png_round_trip(tmp_path):
    pixels = bytes(range(256)) * 3
    image = rawpng.Image(16, 16, rawpng.Layout.RGB, pixels[: 16 * 16 * 3])
    rawpng.write(tmp_path / "a.png", image)

    assert rawpng.read(tmp_path / "a.png") == image


def test_png_rows_with_padding_are_trimmed():
    # A GDK download: 2 RGB pixels a row, rows 8 bytes apart.
    data = b"\x01\x02\x03\x04\x05\x06PP" + b"\x07\x08\x09\x0a\x0b\x0cPP"

    image = rawpng.from_rows(2, 2, rawpng.Layout.RGB, data, 8)

    assert image.pixels == bytes(range(1, 13))


def test_png_from_another_writer_reads_with_every_filter():
    # One RGBA row per PNG filter: None, Sub, Up, Average, Paeth, each encoding 1..8.
    width, rows = 2, []
    want = bytes(range(1, 9))
    previous = bytes(8)
    for kind in range(5):
        line = bytearray()
        for i, value in enumerate(want):
            left = want[i - 4] if i >= 4 else 0
            up, corner = previous[i], previous[i - 4] if i >= 4 else 0
            predictor = {
                0: 0,
                1: left,
                2: up,
                3: (left + up) >> 1,
                4: rawpng._paeth(left, up, corner),
            }[kind]
            line.append((value - predictor) & 0xFF)
        rows.append(bytes([kind]) + bytes(line))
        previous = want

    def chunk(kind, body):
        return (
            struct.pack(">I", len(body))
            + kind
            + body
            + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
        )

    data = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, 5, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"".join(rows)))
        + chunk(b"IEND", b"")
    )

    assert rawpng.decode(data).pixels == want * 5
