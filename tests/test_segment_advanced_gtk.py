"""Segment's sidebar keeps Engine and the page's two pointer rows in a collapsed Advanced.

The Segmentation group ends with an "Advanced" expander, collapsed as Single's
is, holding Engine, "Show overlapping objects after" and "Pointer labels" in
that order. Each row still saves and applies its setting from in there.

app.Window builds the group on a small stand-in, since building the app's
window starts a worker; the page adds its rows as the window does. Without
GTK 4, libadwaita and a display this skips.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    gi.require_version("Adw", "1")
except ValueError:
    pytest.skip("GTK 4 or libadwaita is missing", allow_module_level=True)
from gi.repository import Adw, Gdk, GLib, Gtk  # noqa: E402

if not Gtk.init_check() or Gdk.Display.get_default() is None:
    pytest.skip("no display to build GTK widgets on", allow_module_level=True)
Adw.init()

import app  # noqa: E402
import segment_words as words  # noqa: E402
from engines import selection  # noqa: E402
from modelinfo import TorchStack  # noqa: E402
from segment_page import PEEK_DELAYS, POINTER_LABELS, SegmentPage, Visibility  # noqa: E402
from test_segment_page_gtk import Host  # noqa: E402

DEADLINE_S = 10.0
ADVANCED_ROWS = ["Engine", "Show overlapping objects after", "Pointer labels"]
# Choices other than each row's default, so a pick shows.
TORCH = next(i for i, e in enumerate(app.ENGINES) if e[1] is selection.Engine.TORCH)
RELAXED = next(i for i, d in enumerate(PEEK_DELAYS) if d[1] == "relaxed")
ALWAYS_FULL = next(i for i, p in enumerate(POINTER_LABELS) if p[1] is words.Labels.ALWAYS_FULL)


def spin(until):
    """Run the main loop until ``until()`` holds."""
    end = time.monotonic() + DEADLINE_S
    context = GLib.MainContext.default()
    while not until():
        if time.monotonic() > end:
            raise AssertionError("the sidebar didn't get there in time")
        context.iteration(False)
        time.sleep(0.005)


class Window:
    """Just what Segment's sidebar group reads, around Single's real Engine row."""

    _build_seg_group = app.Window._build_seg_group
    _seg_model_choice = app.Window._seg_model_choice
    _seg_label = app.Window._seg_label
    _describe_seg_model = app.Window._describe_seg_model
    _refresh_seg_subtitles = app.Window._refresh_seg_subtitles
    _on_seg_model_changed = app.Window._on_seg_model_changed
    _on_seg_focus_changed = app.Window._on_seg_focus_changed

    # Built by _build_seg_group.
    seg_advanced: Adw.ExpanderRow
    seg_focus_row: Adw.ComboRow
    seg_detail_row: Adw.ComboRow

    def __init__(self) -> None:
        self._seg_models: list[dict[str, str]] = []
        self._seg_model_gone = None
        self._seg_in_use = None
        self._seg_engine = selection.Engine.ORT
        self._torch_stack = TorchStack.UNKNOWN
        self.seg_loaded_for = None
        # Single's Advanced and its Engine row, which Segment's Engine follows.
        self.model_adv = Adw.ExpanderRow(title="Advanced")
        self.engine_row = Adw.ComboRow(
            title="Engine", model=Gtk.StringList.new([e[0] for e in app.ENGINES]))
        self.model_adv.add_row(self.engine_row)
        self.model_adv.set_visible(False)

    def _update_footer(self) -> None:
        pass


@dataclass
class Sidebar:
    """Segment's sidebar group, with the page's rows added, shown in a window."""

    window: Window
    group: Adw.PreferencesGroup
    page: SegmentPage
    host: Host


@pytest.fixture
def sidebar(tmp_path):
    window = Window()
    group = window._build_seg_group()
    group.set_visible(True)
    host = Host(str(tmp_path))
    page = SegmentPage(host)
    host.page = page
    # In the window's order: the page adds its rows, then puts back what was saved.
    page.settings_rows(window.seg_advanced, window.seg_focus_row, window.seg_detail_row)
    page.restore()
    shown = Gtk.Window(child=group)
    shown.present()
    spin(group.get_mapped)
    yield Sidebar(window, group, page, host)
    shown.destroy()


def setting_rows(root: Gtk.Widget) -> list[Adw.PreferencesRow]:
    """The setting rows under ``root``, in the order they show and take the focus.

    An expander's own header is a plain action row inside it: not a setting.
    """
    found = []
    child = root.get_first_child()
    while child is not None:
        if isinstance(child, (Adw.ComboRow, Adw.SwitchRow, Adw.ExpanderRow)):
            found.append(child)
        found.extend(setting_rows(child))
        child = child.get_next_sibling()
    return found


def expander_of(row: Gtk.Widget) -> Gtk.Widget | None:
    """The expander a row sits in, or None for a row at the group's top level.

    An expander is its own ancestor, so the search starts at the row's parent.
    """
    parent = row.get_parent()
    return parent.get_ancestor(Adw.ExpanderRow) if parent is not None else None


def in_advanced(sidebar: Sidebar) -> list[Adw.PreferencesRow]:
    return [row for row in setting_rows(sidebar.group)
            if expander_of(row) is sidebar.window.seg_advanced]


def chosen(row: Adw.ComboRow) -> str:
    """The text of the choice a combo row shows."""
    item = row.get_selected_item()
    assert isinstance(item, Gtk.StringObject), f"{row.get_title()} lists plain strings"
    return item.get_string()


def row_titled(sidebar: Sidebar, title: str) -> Adw.ComboRow:
    return next(row for row in in_advanced(sidebar)
                if isinstance(row, Adw.ComboRow) and row.get_title() == title)


def test_advanced_is_the_groups_last_row_and_holds_the_three_rows_in_order(sidebar):
    top = [row.get_title() for row in setting_rows(sidebar.group)
           if expander_of(row) is None]
    assert top[-1] == "Advanced", f"Advanced ends the Segmentation group: {top}"
    assert not set(ADVANCED_ROWS) & set(top), f"the three rows moved into Advanced: {top}"
    assert [row.get_title() for row in in_advanced(sidebar)] == ADVANCED_ROWS


def test_advanced_starts_collapsed_and_shows_its_rows_once_expanded(sidebar):
    advanced = sidebar.window.seg_advanced
    assert not advanced.get_expanded(), "collapsed by default, as on Single"
    peek, labels = (row_titled(sidebar, t) for t in ADVANCED_ROWS[1:])
    assert not peek.get_mapped() and not labels.get_mapped(), (
        "a collapsed Advanced shows none of its rows, so they take no focus")

    advanced.set_expanded(True)

    spin(lambda: peek.get_mapped() and labels.get_mapped())


@pytest.mark.parametrize("single", [
    # A worker that can run PyTorch: Single shows its Advanced, Segment its Engine.
    Visibility.SHOWN,
    # One that can't: neither offers Engine.
    Visibility.HIDDEN,
], ids=["torch", "no-torch"])
def test_segments_engine_shows_where_singles_advanced_does(sidebar, single):
    sidebar.window.model_adv.set_visible(single is Visibility.SHOWN)

    engine = row_titled(sidebar, "Engine")
    assert engine.get_visible() == (single is Visibility.SHOWN)


def test_segments_engine_picks_singles_engine(sidebar):
    row_titled(sidebar, "Engine").set_selected(TORCH)

    assert sidebar.window.engine_row.get_selected() == TORCH, "one Engine choice, two rows"


def test_show_overlapping_objects_after_saves_and_applies_from_advanced(sidebar):
    label, saved, ms = PEEK_DELAYS[RELAXED]

    row_titled(sidebar, "Show overlapping objects after").set_selected(RELAXED)

    assert sidebar.host.settings["segment_peek"] == saved, f"{label} is remembered"
    assert sidebar.page.canvas.peek_ms == ms, f"{label} is the delay the canvas waits"


def test_pointer_labels_saves_from_advanced(sidebar):
    label, value = POINTER_LABELS[ALWAYS_FULL]

    row_titled(sidebar, "Pointer labels").set_selected(ALWAYS_FULL)

    assert sidebar.host.settings["segment_labels"] == value.value, f"{label} is remembered"


def test_saved_choices_show_on_the_rows_in_advanced(tmp_path):
    window = Window()
    window._build_seg_group()
    host = Host(str(tmp_path), settings={"segment_peek": "never",
                                         "segment_labels": words.Labels.ALWAYS_FULL.value})
    page = SegmentPage(host)
    page.settings_rows(window.seg_advanced, window.seg_focus_row, window.seg_detail_row)

    page.restore()

    shown = {row.get_title(): chosen(row)
             for row in setting_rows(window.seg_advanced) if isinstance(row, Adw.ComboRow)}
    assert shown["Show overlapping objects after"] == "Never", "the saved delay, put back"
    assert shown["Pointer labels"] == "Always full", "the saved labels, put back"
