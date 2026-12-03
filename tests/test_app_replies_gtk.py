"""The window routes every reply that ends a Segment page request to the page, and ends it.

A reply type the window doesn't know is window-wide state: it never reaches the page,
and its request stays out for good. Segment then never goes idle, and a Save waiting
on that reply waits forever (seg_colors once did: "Finishing colors" never ended).
"""

from __future__ import annotations

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    gi.require_version("Adw", "1")
except ValueError:
    pytest.skip("GTK 4 or libadwaita is missing", allow_module_level=True)

import app  # noqa: E402
import segment_page  # noqa: E402


def test_every_reply_that_ends_a_segment_request_reaches_the_page_and_ends_it():
    assert segment_page._ENDS - app._JOB_REPLIES == set(), "never routed to the page"
    assert segment_page._ENDS - app._JOB_ENDS == set(), "its request would stay out"
