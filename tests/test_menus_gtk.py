"""Menus from menus.py open at the full size of their content, on a real display.

These need GTK 4 and a display; without them they skip. Segment's own menus
(a row's, the canvas's) are checked in test_segment_page_gtk.py.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
except ValueError:
    pytest.skip("GTK 4 is missing", allow_module_level=True)
from gi.repository import Gdk, Gio, GLib, Gtk  # noqa: E402

if not Gtk.init_check() or Gdk.Display.get_default() is None:
    pytest.skip("no display to build GTK widgets on", allow_module_level=True)

import menus  # noqa: E402

DEADLINE_S = 10.0
# A title far wider than the rows under it, as "Other shapes SAM found" was.
WIDE_TITLE = "A section title much wider than any of its rows"
# More rows than any screen holds: about 4500 px at 30 px a row.
TALLER_THAN_ANY_SCREEN = 150
# A scrolling menu widens for a classic scrollbar a frame or two after it opens.
WIDEN_S = 2.0


@dataclass(frozen=True)
class View:
    """What an open menu shows of itself: its content's size, the part in view, its bars."""

    content: tuple[float, float]
    shown: tuple[float, float]
    scrollbars: int


def view_of(menu: Gtk.PopoverMenu) -> View:
    scrolled = next(w for w in menus._descendants(menu) if isinstance(w, Gtk.ScrolledWindow))
    across, down = scrolled.get_hadjustment(), scrolled.get_vadjustment()
    bars = [
        w for w in menus._descendants(scrolled) if isinstance(w, Gtk.Scrollbar) and w.get_mapped()
    ]
    return View(
        (across.get_upper(), down.get_upper()),
        (across.get_page_size(), down.get_page_size()),
        len(bars),
    )


def settle(until, deadline: float = DEADLINE_S) -> None:
    """Run the main loop until ``until()`` holds, then until nothing is left to do."""
    end = time.monotonic() + deadline
    context = GLib.MainContext.default()
    while not until():
        assert time.monotonic() < end, "the menu didn't open in time"
        context.iteration(False)
        time.sleep(0.005)  # another frame, from the display
    while context.pending():
        assert time.monotonic() < end, "the main loop never went quiet"
        context.iteration(False)


def assert_shows_all(menu: Gtk.PopoverMenu, what: str) -> None:
    """Once `menu` is laid out, it shows all of its content, with no scrollbar.

    A menu is mapped a frame before its first layout. Until then it has no size and
    both its scrollbars show, and on a slow display the main loop can go quiet between.
    """
    settle(lambda: menu.get_width() > 0)
    view = view_of(menu)
    assert view.content == view.shown, (
        f"{what} has room on screen, so it must show all of itself, not scroll or clip"
    )
    assert view.scrollbars == 0, f"{what} shows all of itself: no scrollbar"


def model_with_a_wide_title() -> Gio.Menu:
    model = Gio.Menu()
    first = Gio.Menu()
    first.append("Edit shape", "win.x")
    model.append_section(None, first)
    titled = Gio.Menu()
    titled.append("Shape 2", "win.x")
    model.append_section(WIDE_TITLE, titled)
    return model


@dataclass(frozen=True)
class Beside:
    """Where a scrolling menu's rows end and its scrollbar starts, in its ScrolledWindow."""

    rows_end: float
    bar_start: float


def beside(menu: Gtk.PopoverMenu) -> Beside:
    scrolled = next(w for w in menus._descendants(menu) if isinstance(w, Gtk.ScrolledWindow))
    labels = [
        w for w in menus._descendants(scrolled) if isinstance(w, Gtk.Label) and w.get_mapped()
    ]
    rows = [w.compute_bounds(scrolled)[1] for w in labels]
    bar = scrolled.get_vscrollbar().compute_bounds(scrolled)[1]
    return Beside(max(r.get_x() + r.get_width() for r in rows), bar.get_x())


def rows_clear_of_the_bar(menu: Gtk.PopoverMenu) -> bool:
    view = view_of(menu)
    rows = beside(menu)
    return view.content[0] == view.shown[0] and rows.rows_end <= rows.bar_start


def run_until(until, seconds: float) -> None:
    """Run the main loop until ``until()`` holds or ``seconds`` pass; the caller asserts."""
    end = time.monotonic() + seconds
    context = GLib.MainContext.default()
    while not until() and time.monotonic() < end:
        context.iteration(False)
        time.sleep(0.005)  # another frame, from the display


@pytest.fixture
def classic_scrollbars():
    """Classic scrollbars, which take room beside the content: gtk-overlay-scrolling off."""
    settings = Gtk.Settings.get_default()
    assert settings is not None, "a display has GTK settings"
    before = settings.get_property("gtk-overlay-scrolling")
    settings.set_property("gtk-overlay-scrolling", False)
    yield
    settings.set_property("gtk-overlay-scrolling", before)


@pytest.fixture
def window():
    window = Gtk.Window()
    window.set_default_size(800, 600)
    actions = Gio.SimpleActionGroup()
    actions.add_action(Gio.SimpleAction.new("x", None))
    window.insert_action_group("win", actions)
    box = Gtk.Box()
    window.set_child(box)
    window.present()
    yield window, box
    window.destroy()


def test_menus_finds_the_insides_of_gtks_popover_menu_it_resizes():
    """menus.fit reaches into GtkPopoverMenu: a GTK that moved them must fail here first."""
    assert menus.fit(Gtk.PopoverMenu()) is menus.Fit.FITTED, (
        "GtkPopoverMenu's ScrolledWindow or Stack is gone: menus.fit no longer sizes menus"
    )


def test_a_context_menu_with_a_wide_section_title_shows_all_of_itself(window):
    _window, box = window
    menu = menus.context_menu(box)
    menus.popup_at(menu, model_with_a_wide_title(), 20, 20)
    settle(menu.get_mapped)

    assert_shows_all(menu, "a menu with a title wider than its rows")


def test_a_menu_buttons_menu_shows_all_of_itself(window):
    _window, box = window
    button = menus.menu_button(model_with_a_wide_title(), icon_name="open-menu-symbolic")
    box.append(button)
    settle(button.get_mapped)
    button.popup()
    menu = button.get_popover()
    assert isinstance(menu, Gtk.PopoverMenu)
    settle(menu.get_mapped)

    assert_shows_all(menu, "a MenuButton's menu")


def test_a_menu_taller_than_the_screen_widens_for_a_classic_scrollbar(window, classic_scrollbars):
    _window, box = window
    model = Gio.Menu()
    for n in range(TALLER_THAN_ANY_SCREEN):
        model.append(f"Row number {n}", "win.x")
    menu = menus.context_menu(box)
    menus.popup_at(menu, model, 20, 20)
    settle(lambda: menu.get_mapped() and menu.get_width() > 0)
    run_until(lambda: rows_clear_of_the_bar(menu), WIDEN_S)

    view = view_of(menu)
    assert menu.get_mapped(), "making room for the scrollbar keeps the menu open"
    assert view.content[1] > view.shown[1], "taller than the screen, so it scrolls"
    assert beside(menu).rows_end <= beside(menu).bar_start, (
        f"the scrollbar sits beside the rows, not over them: {beside(menu)}"
    )
    assert view.content[0] == view.shown[0], f"it never scrolls sideways: {view}"
