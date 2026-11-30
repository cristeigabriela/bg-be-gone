"""What a batch writes each image as, src/bgbg/batchformat.py, without the worker or GTK.

Original keeps each still's own format, and gives way to PNG only when that
format can't hold the result. The worker runs the same rules over a real
folder in test_batch.py.
"""

import shutil
from pathlib import Path

import pytest

import settings
from batchformat import (
    FORMAT_KEY,
    MIGRATED_KEY,
    BatchFormat,
    Reason,
    batch_target,
    changes_note,
    format_settings,
    restored_choice,
    still_target,
)
from formats import AVIF, BMP, GIF, HEIF, JPEG, PNG, TIFF, WEBP, Alpha

TESTDATA = Path(__file__).parent / "testdata"
SETTINGS = TESTDATA / "settings"
# Without AVIF: a Pillow built without libavif, which the worker's own wheels have.
WITHOUT_AVIF = (PNG, JPEG, WEBP, TIFF, BMP, GIF)


@pytest.mark.parametrize(
    "source, alpha, want_format, want_suffix, want_reason",
    [
        # An alpha channel holds the cut-out: each keeps its own format.
        ("cat.png", Alpha.TRANSPARENT, PNG, ".png", Reason.OWN),
        ("cat.webp", Alpha.TRANSPARENT, WEBP, ".webp", Reason.OWN),
        ("cat.avif", Alpha.TRANSPARENT, AVIF, ".avif", Reason.OWN),
        ("cat.tif", Alpha.TRANSPARENT, TIFF, ".tif", Reason.OWN),
        # No alpha channel: the cut-out would come out on its old background.
        ("cat.jpg", Alpha.TRANSPARENT, PNG, ".png", Reason.NO_TRANSPARENCY),
        ("cat.bmp", Alpha.TRANSPARENT, PNG, ".png", Reason.NO_TRANSPARENCY),
        # The odd one out: GIF has transparency, but only on or off, so soft edges go jagged.
        ("cat.gif", Alpha.TRANSPARENT, PNG, ".png", Reason.NO_TRANSPARENCY),
        # Read, never written: pi-heif only decodes.
        ("cat.heic", Alpha.TRANSPARENT, PNG, ".png", Reason.NOT_WRITABLE),
        # Flattened, every format it writes holds the result.
        ("cat.png", Alpha.FLATTENED, PNG, ".png", Reason.OWN),
        ("cat.webp", Alpha.FLATTENED, WEBP, ".webp", Reason.OWN),
        ("cat.avif", Alpha.FLATTENED, AVIF, ".avif", Reason.OWN),
        ("cat.tif", Alpha.FLATTENED, TIFF, ".tif", Reason.OWN),
        ("cat.jpg", Alpha.FLATTENED, JPEG, ".jpg", Reason.OWN),
        ("cat.bmp", Alpha.FLATTENED, BMP, ".bmp", Reason.OWN),
        ("cat.gif", Alpha.FLATTENED, GIF, ".gif", Reason.OWN),
        # ... but HEIF still can't be written.
        ("cat.heic", Alpha.FLATTENED, PNG, ".png", Reason.NOT_WRITABLE),
        # The source's own spelling of its suffix stays, in any case.
        ("cat.JPEG", Alpha.FLATTENED, JPEG, ".jpeg", Reason.OWN),
        ("cat.tiff", Alpha.TRANSPARENT, TIFF, ".tiff", Reason.OWN),
    ],
    ids=[
        "png-remove",
        "webp-remove",
        "avif-remove",
        "tiff-remove",
        "jpeg-remove",
        "bmp-remove",
        "gif-remove",
        "heif-remove",
        "png-colour",
        "webp-colour",
        "avif-colour",
        "tiff-colour",
        "jpeg-colour",
        "bmp-colour",
        "gif-colour",
        "heif-colour",
        "jpeg-spelled-jpeg",
        "tiff-spelled-tiff",
    ],
)
def test_original_keeps_each_stills_format_unless_it_cant_hold_the_result(
    source, alpha, want_format, want_suffix, want_reason
):
    target = still_target(source, BatchFormat.ORIGINAL, alpha)
    assert (target.format, target.suffix, target.reason) == (want_format, want_suffix, want_reason)


def test_a_format_this_pillow_cant_encode_becomes_png():
    """The worker narrows what it writes to what its Pillow has."""
    target = still_target("cat.avif", BatchFormat.ORIGINAL, Alpha.TRANSPARENT, WITHOUT_AVIF)
    assert (target.format, target.reason) == (PNG, Reason.NOT_WRITABLE), (
        "an AVIF it can't encode is written as PNG, not failed"
    )


@pytest.mark.parametrize(
    "source, choice, want",
    [
        # A picked format is every still's, whatever the source is.
        ("cat.jpg", BatchFormat.WEBP, WEBP),
        ("cat.heic", BatchFormat.PNG, PNG),
        ("cat.png", BatchFormat.JPEG, JPEG),
    ],
    ids=["jpeg-as-webp", "heif-as-png", "png-as-jpeg"],
)
def test_a_picked_format_is_written_for_every_still(source, choice, want):
    target = still_target(source, choice, Alpha.FLATTENED)
    assert (target.format, target.suffix, target.reason) == (want, want.suffix, Reason.PICKED)


@pytest.mark.parametrize(
    "fixture, choice, want_suffix",
    [
        # A still is written in the format picked.
        ("subject.jpg", BatchFormat.PNG, ".png"),
        # An animation keeps its own format, whatever was picked for stills.
        ("animated.gif", BatchFormat.PNG, ".gif"),
        # An APNG keeps the name it came with.
        ("poster.apng", BatchFormat.WEBP, ".apng"),
        ("animated.png", BatchFormat.JPEG, ".png"),
        # An animated WebP keeps WebP; the picked format is for stills.
        ("animated.webp", BatchFormat.PNG, ".webp"),
        # Original's PNG for a transparent GIF is for stills: an animated GIF stays a GIF.
        ("animated.gif", BatchFormat.ORIGINAL, ".gif"),
        # A one-frame GIF is a still, so a transparent one becomes PNG.
        ("subject.gif", BatchFormat.ORIGINAL, ".png"),
    ],
    ids=[
        "still",
        "gif",
        "apng-named-apng",
        "apng-named-png",
        "webp",
        "gif-original",
        "still-gif-original",
    ],
)
def test_a_batch_result_is_named_in_the_format_it_is_written_in(fixture, choice, want_suffix):
    """The rename example reads the file, as the run does, to show the suffix it writes."""
    target = batch_target(str(TESTDATA / fixture), choice, Alpha.TRANSPARENT)
    assert target.suffix == want_suffix


@pytest.mark.parametrize(
    "source, alpha, want",
    [
        # The words the name preview puts after "cat.jpg → cat_nobg.png".
        ("cat.jpg", Alpha.TRANSPARENT, "JPEG has no transparency"),
        ("cat.gif", Alpha.TRANSPARENT, "GIF can't keep soft edges"),
        ("cat.heic", Alpha.FLATTENED, "bg-be-gone can't write HEIF"),
        # Nothing to explain when the format is kept.
        ("cat.webp", Alpha.TRANSPARENT, None),
    ],
    ids=["jpeg", "gif", "heif", "kept"],
)
def test_the_name_preview_says_why_a_format_changed(source, alpha, want):
    assert still_target(source, BatchFormat.ORIGINAL, alpha).note == want


@pytest.mark.parametrize(
    "changed, want",
    [
        # Counted per format, in the order the app lists formats.
        (
            [
                (BMP, Reason.NO_TRANSPARENCY),
                (JPEG, Reason.NO_TRANSPARENCY),
                (JPEG, Reason.NO_TRANSPARENCY),
            ],
            "PNG for 2 JPEGs and 1 BMP, to keep the transparency.",
        ),
        # Both reasons in one run: a sentence each.
        (
            [(JPEG, Reason.NO_TRANSPARENCY), (HEIF, Reason.NOT_WRITABLE)],
            "PNG for 1 JPEG, to keep the transparency. "
            "PNG for 1 HEIF: bg-be-gone can't write HEIF.",
        ),
        # Kept and picked formats aren't changes.
        ([(PNG, Reason.OWN), (JPEG, Reason.PICKED)], ""),
    ],
    ids=["one-reason", "both-reasons", "none"],
)
def test_the_output_card_and_summary_count_what_became_png(changed, want):
    assert changes_note(changed) == want


def launch(path):
    """What a launch does with the Format row's setting: restore the choice,
    then save it, as the Batch page's restore() saves its Output choices."""
    choice = restored_choice(settings.load(str(path)).get)
    settings.update(str(path), **format_settings(choice))
    return choice


@pytest.mark.parametrize(
    "fixture, want",
    [
        # Saved before Original existed: its png was most often the old default.
        ("batch-png-before-original.json", BatchFormat.ORIGINAL),
        # Saved with Original on offer: PNG was picked, and stays.
        ("batch-png-picked.json", BatchFormat.PNG),
    ],
    ids=["before-original", "picked"],
)
def test_a_format_saved_before_original_becomes_original_and_a_picked_one_stays(
    tmp_path, fixture, want
):
    path = tmp_path / "settings.json"
    shutil.copyfile(SETTINGS / fixture, path)
    assert launch(path) is want
    saved = settings.load(str(path))
    assert saved[MIGRATED_KEY] is True, "the marker is written, so the move happens once"
    assert saved[FORMAT_KEY] == want.value, "the restored choice is what's saved"


def test_png_picked_after_the_move_survives_the_next_launch(tmp_path):
    """The move to Original happens once: PNG picked after it is kept."""
    path = tmp_path / "settings.json"
    shutil.copyfile(SETTINGS / "batch-png-before-original.json", path)
    launch(path)
    settings.update(str(path), **format_settings(BatchFormat.PNG))  # she picks PNG
    assert launch(path) is BatchFormat.PNG, "a pick made with Original on offer is never moved"
