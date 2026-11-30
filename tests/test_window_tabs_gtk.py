"""Switching the window's tabs from the keyboard: Ctrl+Page Up/Down's next tab.

app.py needs GTK 4 and libadwaita to import; without them this skips.
"""

from __future__ import annotations

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Adw", "1")
except ValueError:
    pytest.skip("GTK 4 or libadwaita is missing", allow_module_level=True)

from app import PageStep, page_after  # noqa: E402

ALL = ["single", "batch", "segment"]
WITHOUT_SAM = ["single", "batch"]
ONLY_SEGMENT = ["segment"]  # a segmentation-only build


@pytest.mark.parametrize(
    ("pages", "current", "step", "lands"),
    [
        # The usual step to the right.
        (ALL, "single", PageStep.NEXT, "batch"),
        # And to the left.
        (ALL, "segment", PageStep.PREVIOUS, "batch"),
        # The last tab wraps to the first, as libadwaita's tabs do.
        (ALL, "segment", PageStep.NEXT, "single"),
        # And the first, going left, to the last.
        (ALL, "single", PageStep.PREVIOUS, "segment"),
        # Segment hidden (no SAM): the step after Batch skips it.
        (WITHOUT_SAM, "batch", PageStep.NEXT, "single"),
        # The odd one out: a single tab shown has nowhere to go.
        (ONLY_SEGMENT, "segment", PageStep.NEXT, None),
    ],
    ids=["next", "previous", "last-wraps", "first-wraps", "segment-hidden", "one-tab"],
)
def test_a_tab_step_lands_on_the_neighbouring_shown_tab(pages, current, step, lands):
    assert page_after(pages, current, step) == lands, (
        "a step moves one shown tab over, wrapping at either end"
    )
