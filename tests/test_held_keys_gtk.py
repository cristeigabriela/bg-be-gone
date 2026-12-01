"""A key held for a picture ends when its release can't come: another tab, or another window.

Space held over a picture pans it. Released on another tab, or in another
window, its release goes elsewhere: unless the picture lets go itself, it
stays held, and every plain drag back on it pans. The same goes for Source's
Ctrl and Shift.

These need GTK 4, libadwaita and a display; without them they skip.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    gi.require_version("GdkPixbuf", "2.0")
    gi.require_version("Adw", "1")
except ValueError:
    pytest.skip("GTK 4 or libadwaita is missing", allow_module_level=True)
from gi.repository import Adw, Gdk, GdkPixbuf, Gtk  # noqa: E402

if not Gtk.init_check() or Gdk.Display.get_default() is None:
    pytest.skip("no display to build GTK widgets on", allow_module_level=True)
Adw.init()

from segment_controller import Keys  # noqa: E402
from segment_page import SegmentPage, Visibility  # noqa: E402
from segment_paint import Edge  # noqa: E402
from test_segment_page_gtk import HEIGHT, WIDTH, Host, spin  # noqa: E402
from viewer import ImageView  # noqa: E402

NO_MODIFIERS = Gdk.ModifierType.NO_MODIFIER_MASK


class View(Enum):
    """The picture a key is held for."""

    SINGLE = "single"  # Single's picture: keys come to it with the focus
    SOURCE = "source"  # Segment's Source: the page hands them on
    RESULT = "result"  # Segment's Result: the page hands them on


class Moment(Enum):
    """Why the key's release can't reach the picture."""

    ANOTHER_TAB = "another tab"  # the picture's page went: released there
    OTHER_WINDOW = "other window"  # the window lost the keyboard: released in another app


class Window(Gtk.Window):
    """A window whose keyboard the test takes away: is-active is otherwise GTK's to set."""

    def __init__(self) -> None:
        super().__init__()
        self.active = True

    def is_active(self) -> bool:
        return self.active

    def lose_keyboard(self) -> None:
        self.active = False
        self.notify("is-active")


def picture() -> GdkPixbuf.Pixbuf:
    pixbuf = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, False, 8, WIDTH, HEIGHT)
    assert pixbuf is not None, "GdkPixbuf returns None only when out of memory"
    pixbuf.fill(0x808080FF)
    return pixbuf


@dataclass
class Tabs:
    """Single's picture and the Segment page, as the window's tabs."""

    window: Window
    stack: Gtk.Stack
    page: SegmentPage
    views: dict[View, ImageView]


@pytest.fixture
def window(tmp_path):
    page = SegmentPage(Host(str(tmp_path)))
    page.restore()
    single = ImageView()
    single.set_pixbuf(picture())
    stack = Gtk.Stack()
    stack.add_named(single, "single")
    stack.add_named(page.widget, "segment")
    win = Window()
    win.set_child(stack)
    win.set_default_size(1200, 700)
    win.present()
    page.show_source(picture())
    page.result.view.set_pixbuf(picture())
    views = {View.SINGLE: single, View.SOURCE: page.canvas, View.RESULT: page.result.view}
    yield Tabs(win, stack, page, views)
    win.destroy()


def show_tab(tabs: Tabs, name: str) -> None:
    tabs.stack.set_visible_child_name(name)
    tabs.page.page_shown(Visibility.SHOWN if name == "segment" else Visibility.HIDDEN)
    child = tabs.stack.get_child_by_name(name)
    assert child is not None, f"the stack has a {name} tab"
    spin(child.get_mapped)


def let_go_elsewhere(tabs: Tabs, view: View, moment: Moment) -> None:
    """The key's release goes where the picture can't hear it."""
    if moment is Moment.OTHER_WINDOW:
        tabs.window.lose_keyboard()
    else:
        show_tab(tabs, "segment" if view is View.SINGLE else "single")
        spin(lambda: not tabs.views[view].get_mapped())


@pytest.mark.parametrize("moment", list(Moment), ids=lambda m: m.value)
@pytest.mark.parametrize("view", list(View), ids=lambda v: v.value)
def test_a_held_space_ends_when_its_release_cant_come(window, view, moment):
    show_tab(window, "single" if view is View.SINGLE else "segment")
    spin(lambda: window.views[view].get_mapped())
    picture_view = window.views[view]
    picture_view.key_pressed(Gdk.KEY_space, NO_MODIFIERS)
    assert picture_view._space_down, "Space over the picture holds its pan"

    let_go_elsewhere(window, view, moment)

    assert not picture_view._space_down, "Space let go elsewhere: a plain drag must not pan"


@pytest.mark.parametrize("moment", list(Moment), ids=lambda m: m.value)
def test_source_lets_go_of_ctrl_shift_and_a_pan_too(window, moment):
    show_tab(window, "segment")
    canvas = window.page.canvas
    for key in (Gdk.KEY_space, Gdk.KEY_Control_L, Gdk.KEY_Shift_L):
        canvas.key_pressed(key, NO_MODIFIERS)
    canvas._begin_pan()  # a press with Space held starts a pan
    binding = window.page.binding
    assert (canvas._keys, binding.brush_edge) == (Keys.CTRL, Edge.EXACT)

    let_go_elsewhere(window, View.SOURCE, moment)

    assert canvas._keys is Keys.PLAIN, "Ctrl let go elsewhere: a click keeps, not removes"
    assert binding.brush_edge is Edge.FOLLOW, "Shift let go elsewhere: the brush follows edges"
    assert canvas._pan_from is None, "the pan ended with the Space that began it"
