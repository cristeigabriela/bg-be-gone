# /// script
# requires-python = ">=3.9"
# dependencies = ["pillow>=11.3"]
# ///
"""Write tagged.jpg and tagged-6.jpg, for tests/test_seg_input_gtk.py.

subject.png as a JPEG with a color profile embedded (Pillow's built-in
sRGB), once upright and once stored turned with EXIF Orientation 6, as a
phone writes a portrait. Segment's Save must keep the profile of both.

Run with `uv run tests/testdata/make_profile_fixtures.py`.
"""

from pathlib import Path

from PIL import ExifTags, Image, ImageCms

HERE = Path(__file__).parent
TURNED = 6


def main():
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    upright = Image.open(HERE / "subject.png").convert("RGB")
    upright.save(HERE / "tagged.jpg", quality=95, icc_profile=profile)
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = TURNED
    # Stored as a camera would: turned the other way, with the tag that turns it back.
    stored = upright.transpose(Image.Transpose.ROTATE_90)
    stored.save(HERE / f"tagged-{TURNED}.jpg", quality=95, icc_profile=profile, exif=exif)


if __name__ == "__main__":
    main()
