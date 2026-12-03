"""Single and Batch, driven in the real window.

Single runs Silueta, the smallest model the window offers (about 44 MB),
picked through the Custom subject so no 1 GB download starts. Each step
waits for the state it leads to, not for a fixed time.
"""

from __future__ import annotations

import pytest
from drive import SUBJECT, TESTDATA, Page

# Not u2netp, the worker tests' 5 MB model: the window doesn't offer it, so it ran
# BiRefNet General instead, which took up to 13 GB of RAM on a CPU worker.
SMALL_MODEL = {"subject": "custom", "model": "silueta"}
GENERATE_TIMEOUT_MS = 300_000  # downloads Silueta on a first run
KEY_TIMEOUT_S = 10.0  # how long a click's effect may take to show


def test_generate_puts_a_cutout_in_result(app):
    single = app(settings=SMALL_MODEL)
    single.open_on(Page.SINGLE, SUBJECT)

    single.session.click({"widget": {"type": "AdwButtonContent", "text": "Generate"}})

    single.wait_for(
        lambda: single.state()["result"], GENERATE_TIMEOUT_MS / 1000, "Generate making a cutout"
    )
    single.settle()
    save = single.widget(type="AdwButtonContent", contains="Save result")
    assert save["sensitive"], "the cutout can be saved"


def test_an_animated_png_is_cut_out_frame_by_frame(app):
    """Single read an animated PNG's name, not its content: it cut out one
    frame, as for a still. GdkPixbuf can't play it, so the footer says why
    it sits still."""
    single = app(settings=SMALL_MODEL)
    single.open_on(Page.SINGLE, TESTDATA / "poster.apng")
    assert single.session.find({"contains": "animated PNG, shown still"}), (
        "the footer says the still picture is an animation"
    )

    single.session.click({"widget": {"type": "AdwButtonContent", "text": "Generate"}})

    single.wait_for(
        lambda: single.session.find({"contains": "Done: 2 frames"}),
        GENERATE_TIMEOUT_MS / 1000,
        "Generate cutting out both frames (the poster isn't one)",
    )


def flat_background(batch, toggle="Blur"):
    """Pick a background with no transparency (Blur or Color), and wait until
    the Format row offers JPEG for it."""
    batch.goto(Page.BATCH)
    batch.on_page(Page.BATCH)
    batch.session.click({"widget": {"text": toggle}})
    batch.wait_for(
        lambda: batch.widget(text="JPEG")["sensitive"], KEY_TIMEOUT_S, f"{toggle} offering JPEG"
    )


def test_a_flat_color_offers_jpeg_as_the_hint_says(app):
    """The JPEG hint says "Pick Blur or Color to write JPEG": Color does that too."""
    flat_background(app(), "Color")


def shows(batch, key):
    """Whether the Format row shows ``key`` picked."""
    return batch.session.find({"type": "AdwToggleGroup", "active_name": key})


@pytest.mark.parametrize(
    "label, key",
    [
        ("Original", "original"),  # each image's own format, where it can hold the result
        ("PNG", "png"),  # always on offer
        ("WebP", "webp"),  # keeps transparency, like PNG
        ("JPEG", "jpeg"),  # offered here because Blur leaves no transparency
    ],
    ids=["original", "png", "webp", "jpeg"],
)
def test_each_format_can_be_picked_on_a_flat_background(app, label, key):
    batch = app()
    flat_background(batch)

    batch.session.click({"widget": {"text": label}})

    batch.wait_for(lambda: shows(batch, key), KEY_TIMEOUT_S, f"the Format row showing {label}")
    assert not batch.session.find({"contains": "can't keep a transparent background"}), (
        "no warning when the format can be written"
    )


def test_jpeg_on_a_transparent_background_writes_png_and_says_why(app):
    batch = app()
    flat_background(batch)
    batch.session.click({"widget": {"text": "JPEG"}})
    batch.wait_for(lambda: shows(batch, "jpeg"), KEY_TIMEOUT_S, "the Format row showing JPEG")

    batch.session.click({"widget": {"text": "Remove"}})

    batch.wait_for(
        lambda: shows(batch, "png"),
        KEY_TIMEOUT_S,
        "a transparent background switching the Format row to PNG",
    )
    assert batch.session.find({"contains": "can't keep a transparent background"}), (
        "the card says why JPEG isn't used"
    )
    jpeg = batch.widget(text="JPEG")
    assert not jpeg["sensitive"], "JPEG can't be picked while the background is removed"
