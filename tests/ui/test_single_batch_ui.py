"""Single and Batch, driven in the real window.

Single runs u2netp, rembg's smallest model (about 5 MB, as the worker tests
use), picked through the Custom subject so no 1 GB download starts.
"""
from __future__ import annotations

import pytest
from drive import SUBJECT, Page

SMALL_MODEL = {"subject": "custom", "model": "u2netp"}
GENERATE_TIMEOUT_MS = 300_000   # downloads u2netp on a first run


def test_generate_puts_a_cutout_in_result(app):
    single = app(settings=SMALL_MODEL)
    single.open_on(Page.SINGLE, SUBJECT)

    single.session.click({"widget": {"type": "AdwButtonContent", "text": "Generate"}})
    single.settle(GENERATE_TIMEOUT_MS)

    assert single.state()["result"], "Generate made a cutout"
    save = single.widget(type="AdwButtonContent", contains="Save result")
    assert save["sensitive"], "the cutout can be saved"


@pytest.mark.parametrize("label, key", [
    ("Original", "original"),   # each image's own format, where it can hold the result
    ("PNG", "png"),       # always on offer
    ("WebP", "webp"),     # keeps transparency, like PNG
    ("JPEG", "jpeg"),     # offered here because Blur leaves no transparency
], ids=["original", "png", "webp", "jpeg"])
def test_each_format_can_be_picked_on_a_flat_background(app, label, key):
    batch = app()
    batch.session.goto(Page.BATCH.value)
    batch.session.click({"widget": {"text": "Blur"}})

    batch.session.click({"widget": {"text": label}})
    batch.session.idle(timeout_ms=10_000)

    group = batch.session.find({"type": "AdwToggleGroup", "active_name": key})
    assert group, f"the Format row shows {label} picked"
    assert not batch.session.find({"contains": "can't keep a transparent background"}), \
        "no warning when the format can be written"


def test_jpeg_on_a_transparent_background_writes_png_and_says_why(app):
    batch = app()
    batch.session.goto(Page.BATCH.value)
    batch.session.click({"widget": {"text": "Blur"}})
    batch.session.click({"widget": {"text": "JPEG"}})

    batch.session.click({"widget": {"text": "Remove"}})
    batch.session.idle(timeout_ms=10_000)

    assert batch.session.find({"type": "AdwToggleGroup", "active_name": "png"}), \
        "a transparent background is written as PNG"
    assert batch.session.find({"contains": "can't keep a transparent background"}), \
        "the card says why JPEG isn't used"
    jpeg = batch.widget(text="JPEG")
    assert not jpeg["sensitive"], "JPEG can't be picked while the background is removed"
