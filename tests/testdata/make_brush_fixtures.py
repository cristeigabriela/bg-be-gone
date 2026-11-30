# /// script
# requires-python = ">=3.9"
# dependencies = ["pillow>=11.3"]
# ///
"""Write brush-edge.png and brush-strand.png, for tests/test_segment_snap.py.

brush-edge.png: an object's outline. A striped brown object fills x < 48,
light grey fills the rest, with a 2 px soft step between them; the stripes
are the texture a fill must cross. brush-strand.png: a 2 px dark strand of
hair, at x = 60 and 61, on light grey.

Run with `uv run tests/testdata/make_brush_fixtures.py`.
"""
from pathlib import Path

from PIL import Image

HERE = Path(__file__).parent
WIDTH, HEIGHT = 96, 64
EDGE_X = 48
OBJECT = ((150, 82, 40), (128, 70, 34))     # two stripes of brown
BACKGROUND = (230, 226, 216)
STEP = {EDGE_X - 1: 0.33, EDGE_X: 0.67}      # how far each pixel of the step is background
STRAND_X = (60, 61)
STRAND = (70, 48, 30)


def mix(a, b, t):
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b, strict=False))


def main():
    edge = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    for y in range(HEIGHT):
        for x in range(EDGE_X + 1):
            stripe = OBJECT[(y // 4) % 2]
            edge.putpixel((x, y), mix(stripe, BACKGROUND, STEP.get(x, 0.0)))
    edge.save(HERE / "brush-edge.png")
    strand = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    for y in range(HEIGHT):
        for x in STRAND_X:
            strand.putpixel((x, y), STRAND)
    strand.save(HERE / "brush-strand.png")


if __name__ == "__main__":
    main()
