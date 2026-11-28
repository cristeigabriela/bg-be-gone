# /// script
# requires-python = ">=3.9"
# dependencies = ["pillow>=11.3"]
# ///
"""Write animated.gif, broken-frame.gif and once.gif, for tests/test_batch.py.

animated.gif: three frames of a dark disc on light grey, as in subject.png
(the disc covers (128, 128), the corner (8, 8) is background), each disc a
different colour so no two frames merge. Each frame has its own duration,
and the loop count isn't the default, so a test can see both are kept.

broken-frame.gif: the same file cut off inside its last frame, as a
download that stopped early. Its first frames still decode.

once.gif: its first two frames with no loop count at all, which a GIF
viewer plays once and stops on the last frame.

Run with `uv run tests/testdata/make_gif_fixture.py`.
"""
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).parent
DISCS = [(40, 70, 120), (120, 40, 50), (40, 100, 60)]
DURATIONS = [70, 110, 150]
LOOP = 2
# Bytes cut off the end for broken-frame.gif: the trailer, and the rest
# inside the last frame's data, which is far longer than this.
CUT_BYTES = 30


def frame(colour):
    im = Image.new("RGB", (256, 256), (225, 225, 225))
    ImageDraw.Draw(im).ellipse((48, 48, 208, 208), fill=colour)
    return im


def main():
    frames = [frame(c) for c in DISCS]
    whole = HERE / "animated.gif"
    frames[0].save(whole, save_all=True, append_images=frames[1:], duration=DURATIONS,
                   loop=LOOP)
    data = whole.read_bytes()
    (HERE / "broken-frame.gif").write_bytes(data[:-CUT_BYTES])
    # No loop argument: Pillow then writes no loop extension.
    frames[0].save(HERE / "once.gif", save_all=True, append_images=frames[1:2],
                   duration=DURATIONS[:2])


if __name__ == "__main__":
    main()
