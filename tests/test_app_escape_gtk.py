"""Esc on Segment goes to the page's own order first, before a toast or anything else takes it.

The window's capture-phase handler (app.Window._capture_escape) runs on a small
stand-in window around a real Segment page, since building the app's window
starts a worker. The driver's UI run proves the key's real route.
"""

from __future__ import annotations

import enum

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    gi.require_version("Adw", "1")
except ValueError:
    pytest.skip("GTK 4 or libadwaita is missing", allow_module_level=True)
from gi.repository import Adw, Gdk, GdkPixbuf, Gtk  # noqa: E402

if not Gtk.init_check() or Gdk.Display.get_default() is None:
    pytest.skip("no display to build GTK widgets on", allow_module_level=True)
Adw.init()

import app  # noqa: E402
from segment_binding import Escape  # noqa: E402
from segment_page import SegmentPage, Visibility  # noqa: E402
from test_segment_page_gtk import HEIGHT, WIDTH, Host  # noqa: E402


class Where(enum.Enum):
    """What else is going on when Esc comes."""

    NOTHING = "nothing"  # Segment, a find out: Esc is the page's
    DIALOG = "dialog"  # a dialog open: Esc closes it, as ever
    TEXT_FIELD = "text field"  # typing: Esc is the field's
    SINGLE = "single"  # another tab: its own Esc


class Stack:
    def __init__(self, page: str) -> None:
        self.page = page

    def get_visible_child_name(self) -> str:
        return self.page


class Window(Adw.Window):
    """Just what _capture_escape reads, around a real Segment page and a toast."""

    _capture_escape = app.Window._capture_escape
    _segment_takes_keys = app.Window._segment_takes_keys

    def __init__(self, page: SegmentPage, where: Where) -> None:
        super().__init__()
        self.segment = page
        self.stack = Stack("single" if where is Where.SINGLE else "segment")
        self.toasts = Adw.ToastOverlay(child=page.widget)
        self.set_content(self.toasts)
        self.dialog = Adw.Dialog() if where is Where.DIALOG else None
        self.field = Gtk.Entry() if where is Where.TEXT_FIELD else None

    def get_visible_dialog(self):
        return self.dialog

    def get_focus(self):
        return self.field


@pytest.mark.parametrize(
    "where, cancels",
    [
        (Where.NOTHING, True),
        (Where.DIALOG, False),
        (Where.TEXT_FIELD, False),
        (Where.SINGLE, False),
    ],
    ids=["segment", "dialog-open", "typing", "other-tab"],
)
def test_one_esc_on_segment_stops_the_find_even_with_a_toast_up(tmp_path, where, cancels):
    host = Host(str(tmp_path))
    page = SegmentPage(host)
    page.restore()
    window = Window(page, where)
    window.toasts.add_toast(
        Adw.Toast(title="Segment changed", button_label="What's new", timeout=0)
    )
    window.present()
    pixbuf = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, False, 8, WIDTH, HEIGHT)
    page.show_source(pixbuf)
    page.page_shown(Visibility.SHOWN)
    assert page.binding is not None, "show_source gave the page its image"
    page.binding.find_here((1.5, 0.5))  # out, waiting for the model
    assert page.binding.escape_meaning() is Escape.FINDS
    handled = window._capture_escape(Gdk.KEY_Escape, 0)
    meaning = page.binding.escape_meaning()
    window.destroy()
    assert bool(handled) is cancels, "Esc is the page's only on Segment, with nothing else in it"
    assert (meaning is Escape.NOTHING) is cancels, "one Esc stops the find the footer names"
