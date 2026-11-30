# /// script
# requires-python = ">=3.9"
# dependencies = ["pillow>=11.3"]
# ///
"""Write the animated PNG (APNG) fixtures, for tests/test_batch.py and
tests/test_formats.py.

- animated.png: two frames, a disc that moves, on light grey. Its name says
  PNG, and so does its signature; only its acTL chunk says it animates.
- poster.apng: a still poster (a red disc), then two animation frames. An
  APNG shows the poster where animation isn't supported; it isn't a frame.
- late-actl.png: animated.png with 63 text chunks before its acTL chunk,
  which the format allows. A header read that stops early calls it a still.
- bad-length.png: a PNG whose second chunk claims to be 4 GB long, far past
  the end of the file, as in a damaged download.

Run with `uv run tests/testdata/make_apng_fixture.py`.
"""

import struct
import zlib
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).parent
POSTER_DURATIONS = [150, 250]
POSTER_LOOP = 3
# Text chunks before acTL in late-actl.png: with IHDR, one past 64 chunks.
TEXT_CHUNKS = 63
# What bad-length.png's broken chunk claims to hold, in bytes: the most a
# PNG chunk length can say.
BAD_LENGTH = 0xFFFFFFFF
# The PNG signature, then IHDR: its length, type, 13 bytes of data and CRC.
_SIGNATURE_AND_IHDR = 8 + 4 + 4 + 13 + 4


def frame(x, colour=(40, 70, 120)):
    im = Image.new("RGB", (64, 64), (225, 225, 225))
    ImageDraw.Draw(im).ellipse((x, 16, x + 32, 48), fill=colour)
    return im


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def main():
    first, second = frame(4), frame(28)
    first.save(HERE / "animated.png", save_all=True, append_images=[second], duration=200, loop=0)

    poster = frame(16, colour=(170, 30, 30))
    poster.save(
        HERE / "poster.apng",
        format="PNG",
        save_all=True,
        append_images=[first, second],
        default_image=True,
        duration=POSTER_DURATIONS,
        loop=POSTER_LOOP,
    )

    data = (HERE / "animated.png").read_bytes()
    texts = b"".join(chunk(b"tEXt", b"note\x00%d" % i) for i in range(TEXT_CHUNKS))
    (HERE / "late-actl.png").write_bytes(
        data[:_SIGNATURE_AND_IHDR] + texts + data[_SIGNATURE_AND_IHDR:]
    )

    huge = struct.pack(">I", BAD_LENGTH) + b"tEXt" + b"note\x00cut short"
    (HERE / "bad-length.png").write_bytes(data[:_SIGNATURE_AND_IHDR] + huge)


if __name__ == "__main__":
    main()
