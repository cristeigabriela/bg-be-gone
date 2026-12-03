# /// script
# requires-python = ">=3.9"
# dependencies = ["pillow>=11.3"]
# ///
"""Write ui-raccoons.png, for tests/ui/'s Split: three drawn cartoon raccoons in a stack.

The top one stands apart, so Split shows it as its own part at once; the
bottom one's ears and head touch the middle one's feet, so those two need a
click each. Drawn here, flat colors with black outlines: no photo.

Run with `uv run tests/testdata/make_split_fixture.py`.
"""

from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).parent
WIDTH, HEIGHT = 600, 1400
BACKGROUND = (236, 244, 250)
OUTLINE = 6
# Each raccoon's middle and top, and its fur.
RACCOONS = [
    ((280, 30), (140, 120, 100)),
    ((270, 500), (150, 130, 112)),
    ((300, 905), (128, 112, 96)),
]
LIGHT, DARK, EAR = (225, 210, 190), (60, 45, 40), (220, 150, 160)


def raccoon(draw: ImageDraw.ImageDraw, cx: int, top: int, fur: tuple[int, int, int]) -> None:
    line = {"outline": "black", "width": OUTLINE}
    for band in range(5):  # the tail, in bands
        x0 = cx + 95 + band * 30
        draw.ellipse(
            [x0, top + 250 - band * 14, x0 + 60, top + 320 - band * 14],
            fill=DARK if band % 2 else fur,
            **line,
        )
    for fx in (-70, 70):  # feet
        draw.ellipse([cx + fx - 40, top + 370, cx + fx + 40, top + 415], fill=DARK, **line)
    draw.ellipse([cx - 115, top + 170, cx + 115, top + 400], fill=fur, **line)
    draw.ellipse([cx - 65, top + 215, cx + 65, top + 380], fill=LIGHT)
    for ax in (-110, 110):  # arms
        draw.ellipse([cx + ax - 28, top + 215, cx + ax + 28, top + 300], fill=DARK, **line)
    for ex in (-85, 85):  # ears
        draw.ellipse([cx + ex - 38, top - 5, cx + ex + 38, top + 75], fill=fur, **line)
        draw.ellipse([cx + ex - 18, top + 15, cx + ex + 18, top + 55], fill=EAR)
    draw.ellipse([cx - 135, top + 25, cx + 135, top + 215], fill=fur, **line)
    for ex in (-58, 58):  # the mask, and eyes
        draw.ellipse([cx + ex - 52, top + 75, cx + ex + 52, top + 150], fill=DARK)
        draw.ellipse([cx + ex - 16, top + 95, cx + ex + 16, top + 130], fill="white")
        draw.ellipse([cx + ex - 7, top + 105, cx + ex + 7, top + 122], fill="black")
    draw.ellipse([cx - 45, top + 130, cx + 45, top + 200], fill=LIGHT)
    draw.ellipse([cx - 14, top + 135, cx + 14, top + 158], fill="black")


def main() -> None:
    picture = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(picture)
    for (cx, top), fur in RACCOONS:
        raccoon(draw, cx, top, fur)
    picture.save(HERE / "ui-raccoons.png", optimize=True)


if __name__ == "__main__":
    main()
