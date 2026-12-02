"""Segment's Result header at every width: one row, folded by tiers, never cut off.

Sizes only, never pixels: each case builds the page in a window of the page's
width, the window's real Result panel and Output button in it, and reads what
GTK allocated. These need GTK 4, libadwaita and a display; without them they skip.
"""
from __future__ import annotations

import time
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
from gi.repository import Adw, Gdk, GdkPixbuf, GLib, Graphene, Gtk  # noqa: E402

if not Gtk.init_check() or Gdk.Display.get_default() is None:
    pytest.skip("no display to build GTK widgets on", allow_module_level=True)
Adw.init()

import app  # noqa: E402
from edgequality import STOPS, EdgeQuality  # noqa: E402
from edgesbutton import Offer, Slot, SlotText, Width  # noqa: E402
from segment_page import (  # noqa: E402
    RESULT_MIN_PX,
    TIER_FOLD_BELOW_PX,
    TIER_ICONS_BELOW_PX,
    TIER_NARROW_BELOW_PX,
    Fold,
    OutputLabel,
    SegmentPage,
    Tier,
    Visibility,
)
from test_segment_page_gtk import Host  # noqa: E402

# The window's settings sidebar beside the page, at her 1920, 1460, 1280 and 1100 px
# windows: the page gets the rest.
SIDEBAR_PX = 412
WINDOW_WIDTHS = (1920, 1460, 1280, 1100)
HEIGHT = 800
SUBPIXEL_PX = 0.5
"""Bounds are floats: an edge this close to another counts as on it."""
HANDLE_SLACK_PX = 12
"""Source and Result may differ by the divider's own width, rounded either way."""
TIER_SLACK_PX = 48
"""How far above a tier's measured need its threshold may sit: closer, and it folds
for a few pixels a narrower build would want; further, and it folds too soon."""


class OutputWindow:
    """The window's Output buttons, as Result's header holds one: the real ones."""

    _build_output_rows = app.Window._build_output_rows
    _output_button = app.Window._output_button
    set_output_label = app.Window.set_output_label
    _sync_output_buttons = app.Window._sync_output_buttons
    bg_row: Adw.ComboRow                 # made by _build_output_rows

    def __init__(self) -> None:
        self._build_output_rows()

    def _sync_color(self) -> None:
        self._sync_output_buttons()

    def _on_output_changed(self, *_args: object) -> None:
        pass

    def widest_background(self) -> None:
        """Pick the background whose name is widest, as the header must hold it."""
        widths = {}
        for index in range(len(app.BGS)):
            self.bg_row.set_selected(index)
            name = app.BG_SHORT_NAMES[app.BGS[index][1]]
            widths[index] = Gtk.Label(label=name).measure(Gtk.Orientation.HORIZONTAL, -1)[1]
        self.bg_row.set_selected(max(widths, key=lambda index: widths[index]))


class LayoutHost(Host):
    """The test page's host, with the window's real Result panel and Output button."""

    def __init__(self, tmpdir: str) -> None:
        super().__init__(tmpdir)
        self.outputs = OutputWindow()

    def result_view(self):
        return app.Panel("Result", keys=app.KeyRoute.PAGE)

    def output_button(self):
        return self.outputs._output_button()

    def set_output_label(self, button, shown):
        self.outputs.set_output_label(button, shown)


@dataclass(frozen=True)
class HeaderState:
    """What Result's header says: the level, and the slot's action."""

    name: str
    level: EdgeQuality
    action: Slot
    offer: Offer = Offer.ENABLED


STATES = (
    HeaderState("off", EdgeQuality.OFF, Slot.COMPARE, Offer.DISABLED),
    HeaderState("soft-finishing", EdgeQuality.SOFT, Slot.STOP),
    HeaderState("soft-failed", EdgeQuality.SOFT, Slot.RETRY),
    HeaderState("refined-running", EdgeQuality.REFINED, Slot.STOP),
    HeaderState("refined-done", EdgeQuality.REFINED, Slot.COMPARE),
    HeaderState("finest-out-of-date", EdgeQuality.FINEST, Slot.REFINE_AGAIN),
    HeaderState("finest-stopped", EdgeQuality.FINEST, Slot.REFINE_AGAIN),
)


class Divider(Enum):
    """Where the divider between Source and Result is dragged to."""

    START = "start"  # all the way left: Result as wide as it gets
    END = "end"  # all the way right: Result as narrow as it gets


class Pane(Enum):
    """Whether the Objects panel is open."""

    OPEN = "open"
    CLOSED = "closed"


@pytest.fixture
def build(tmp_path):
    """build(window width): the page in a window of the page's width beside the sidebar.
    A window takes its size when it's first shown, so each width gets its own."""
    windows = []

    def build(width):
        host = LayoutHost(str(tmp_path))
        host.outputs.widest_background()
        page = SegmentPage(host)
        host.page = page
        page.restore()
        window = Gtk.Window(child=page.widget)
        window.set_default_size(width - SIDEBAR_PX, HEIGHT)
        window.present()
        windows.append(window)
        pixbuf = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, False, 8, 640, 480)
        assert pixbuf is not None, "GdkPixbuf returns None only when out of memory"
        pixbuf.fill(0x808080FF)
        page.show_source(pixbuf)
        page.page_shown(Visibility.SHOWN)
        settle()
        assert window.get_width() == width - SIDEBAR_PX
        return page, window
    yield build
    for window in windows:
        window.destroy()


def settle() -> None:
    """Let GTK lay out what changed: a few frames' worth of main loop."""
    context = GLib.MainContext.default()
    for _ in range(3):
        while context.iteration(False):
            pass
        time.sleep(0.02)


def min_width(widget: Gtk.Widget) -> int:
    return widget.measure(Gtk.Orientation.HORIZONTAL, -1)[0]


def fold(page: SegmentPage, tier: Tier) -> None:
    """Fold Result's header as ``tier`` does, whatever its width now."""
    order = list(Tier)
    at = order.index(tier)
    page.result.fold_orientation(Fold.MENU if at >= 1 else Fold.BUTTONS)
    page.slot.set_text(SlotText.HIDDEN if at >= 1 else SlotText.SHOWN)
    page.edges_button.set_width(Width.NARROW if at >= 2 else Width.WIDE)
    page.host.set_output_label(page.output_button,
                               OutputLabel.HIDDEN if at >= 3 else OutputLabel.SHOWN)


def show_state(page: SegmentPage, state: HeaderState) -> None:
    page.edges_button.show_level(state.level)
    page.slot.show_action(state.action, state.offer)


def column_width(page: SegmentPage) -> int:
    """What Result's column takes beyond its header: the panel's own sides."""
    return page.result_bin.get_width() - page.result.header.get_width()


@pytest.mark.parametrize("tier,below", [
    (Tier.FULL, TIER_FOLD_BELOW_PX),
    (Tier.FOLDED, TIER_NARROW_BELOW_PX),
    (Tier.NARROW, TIER_ICONS_BELOW_PX),
    (Tier.ICONS, RESULT_MIN_PX),
], ids=lambda value: value.value if isinstance(value, Tier) else str(value))
def test_each_tier_fits_the_width_it_is_kept_down_to(build, tier, below):
    """Each threshold is the width that holds the tier before it whole, with the
    widest level, action and background name: measured, not guessed."""
    page, _window = build(WINDOW_WIDTHS[0])
    sides = column_width(page)
    fold(page, tier)
    needs = 0
    for state in STATES:
        for level in STOPS:
            show_state(page, HeaderState(state.name, level, state.action, state.offer))
            needs = max(needs, min_width(page.result.header) + sides)
    assert needs <= below, f"{tier.value} needs {needs} px: it doesn't fit down to {below}"
    assert below - needs <= TIER_SLACK_PX, (
        f"{tier.value} needs only {needs} px: it folds {below - needs} px too soon")


def bounds_in(widget: Gtk.Widget, target: Gtk.Widget) -> Graphene.Rect:
    found, rect = widget.compute_bounds(target)
    assert found, "the widget is in the window"
    return rect


def visible_tools(page: SegmentPage) -> list[Gtk.Widget]:
    tools = []
    child = page.result.header.get_end_widget().get_first_child()
    while child is not None:
        if child.get_visible():
            tools.append(child)
        child = child.get_next_sibling()
    return tools


@pytest.mark.parametrize("state", STATES, ids=[state.name for state in STATES])
@pytest.mark.parametrize("divider", list(Divider), ids=[divider.value for divider in Divider])
@pytest.mark.parametrize("pane", list(Pane), ids=[pane.value for pane in Pane])
@pytest.mark.parametrize("width", WINDOW_WIDTHS)
def test_results_header_never_overflows(build, width, pane, divider, state):
    page, window = build(width)
    page.split.set_show_sidebar(pane is Pane.OPEN)
    settle()
    paned = page.paned
    paned.set_position(paned.get_property("min-position") if divider is Divider.START
                       else paned.get_property("max-position"))
    show_state(page, state)
    settle()
    header = page.result.header
    assert header.get_width() >= min_width(header), (
        f"the header got less than it needs, at tier {page.tier.value}")
    column = page.result_bin
    shown = bounds_in(paned, window)
    right = bounds_in(column, window).get_x() + column.get_width()
    assert right <= shown.get_x() + shown.get_width() + SUBPIXEL_PX, (
        f"Result's column runs past the page at tier {page.tier.value}")
    for tool in visible_tools(page):
        edge = bounds_in(tool, window)
        assert edge.get_x() + edge.get_width() <= right + SUBPIXEL_PX, (
            f"a tool runs past Result's column at tier {page.tier.value}")
    source = bounds_in(page.canvas, window).get_y()
    result = bounds_in(page.result.view, window).get_y()
    assert source == result, f"Result's picture starts {result - source:+.0f} px from Source's"


@pytest.mark.parametrize("width", WINDOW_WIDTHS)
def test_source_and_result_start_even(build, width):
    """The divider starts halfway, not halfway to where it stops."""
    page, _window = build(width)
    source = page.paned.get_start_child().get_width()
    result = page.result_bin.get_width()
    assert abs(source - result) <= HANDLE_SLACK_PX, f"Source {source} px, Result {result} px"


def test_the_divider_stops_where_results_header_still_fits(build):
    page, window = build(WINDOW_WIDTHS[-1])
    page.paned.set_position(page.paned.get_width())
    settle()
    column = bounds_in(page.result_bin, window)
    paned = bounds_in(page.paned, window)
    assert column.get_x() + column.get_width() <= paned.get_x() + paned.get_width() + SUBPIXEL_PX, (
        "Result's column runs past the page: its header is cut off at the right")
    assert page.result_bin.get_width() >= RESULT_MIN_PX
    assert page.tier is Tier.ICONS, "dragged all the way, Result folds to its last tier"
