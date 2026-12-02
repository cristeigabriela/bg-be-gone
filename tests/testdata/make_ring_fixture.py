# /// script
# requires-python = ">=3.9"
# dependencies = ["pillow>=11.3"]
# ///
"""Write ring.png, for tests/test_edge_quality_worker.py.

A dark square on light gray, with a light square hole through it, the hole's
edge one pixel of half and half, as a photo's edge is: the photo a cut in
Segment refines, where that soft edge would carry the light background's
color as a gray fringe.

Run with `uv run tests/testdata/make_ring_fixture.py`.
"""

from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).parent
SIZE = 128
LIGHT, DARK, HALF = (230, 230, 230), (20, 20, 20), (125, 125, 125)
SQUARE = (16, 16, 111, 111)  # the dark object, inclusive corners
EDGE = (47, 47, 80, 80)  # the hole's one-pixel edge, half dark and half light
HOLE = (48, 48, 79, 79)  # the light hole through it, inclusive corners


def main():
    picture = Image.new("RGB", (SIZE, SIZE), LIGHT)
    draw = ImageDraw.Draw(picture)
    draw.rectangle(SQUARE, fill=DARK)
    draw.rectangle(EDGE, fill=HALF)
    draw.rectangle(HOLE, fill=LIGHT)
    picture.save(HERE / "ring.png")


if __name__ == "__main__":
    main()
