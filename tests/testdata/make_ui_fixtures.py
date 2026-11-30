# /// script
# requires-python = ">=3.9"
# dependencies = ["pillow>=11.3"]
# ///
"""Write ui-shapes.png, for tests/ui/: five flat shapes, apart, on a soft gradient.

Each shape is one colour, so Segment's model finds it whole from a click or a
box on any device. tests/ui/drive.py names where each one is.

Run with `uv run tests/testdata/make_ui_fixtures.py`.
"""
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).parent
WIDTH, HEIGHT = 600, 400


def main():
    picture = Image.new("RGB", (WIDTH, HEIGHT))
    for y in range(HEIGHT):
        for x in range(WIDTH):
            picture.putpixel((x, y), (200 + 30 * x // WIDTH, 205 + 20 * y // HEIGHT, 190))
    draw = ImageDraw.Draw(picture)
    draw.ellipse((60, 70, 210, 220), fill=(200, 40, 40))             # red disc
    draw.rectangle((260, 80, 410, 190), fill=(40, 70, 190))          # blue block
    draw.polygon([(450, 280), (560, 280), (505, 165)], fill=(30, 140, 60))   # green triangle
    draw.ellipse((280, 235, 380, 335), fill=(240, 190, 30))          # yellow disc
    draw.rectangle((90, 260, 210, 350), fill=(110, 60, 140))         # purple block
    picture.save(HERE / "ui-shapes.png", optimize=True)


if __name__ == "__main__":
    main()
