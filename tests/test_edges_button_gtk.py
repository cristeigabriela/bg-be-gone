"""The Edges button: the level in Result's header, its popover, Segment's action
slot beside it, and Esc on Single stepping back.

Picking a level in the popover is the one step that starts a refine. Esc on
Single while a refine is still out puts the level back on the one Result shows
(app.Window._edge_step_back), which drops the run that was out. Segment's Esc
stops the refine and keeps the level (test_segment_page_gtk.py).
"""

from __future__ import annotations

import enum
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
from gi.repository import Adw, Gdk, Gio, GLib, Gtk  # noqa: E402

if not Gtk.init_check() or Gdk.Display.get_default() is None:
    pytest.skip("no display to build GTK widgets on", allow_module_level=True)
Adw.init()

import app  # noqa: E402
from edgequality import STOPS, EdgeQuality  # noqa: E402
from edgesbutton import (  # noqa: E402
    ARMED_NOTE,
    CANCEL,
    GPU_SUPPORT,
    ActionSlot,
    EdgesButton,
    EdgesState,
    GpuLink,
    Offer,
    Slot,
    SlotText,
    Width,
)


def popover_widgets(button: EdgesButton) -> list[Gtk.Widget]:
    """Every widget in the popover, depth first."""
    found: list[Gtk.Widget] = []

    def walk(widget: Gtk.Widget) -> None:
        found.append(widget)
        child = widget.get_first_child()
        while child is not None:
            walk(child)
            child = child.get_next_sibling()

    popover = button.get_popover()
    assert popover is not None
    walk(popover)
    return found


def level_button(button: EdgesButton, quality: EdgeQuality) -> Gtk.Button:
    """The popover's button for ``quality``, by its name ("edges-refined")."""
    for widget in popover_widgets(button):
        if isinstance(widget, Gtk.Button) and widget.get_name() == f"edges-{quality.value}":
            return widget
    raise AssertionError(f"no row for {quality.label}")


@dataclass(frozen=True)
class RowText:
    """What a level's row in the popover says: its name, and what it costs."""

    title: str
    cost: str


def row_text(button: EdgesButton, quality: EdgeQuality) -> RowText:
    """The title and cost lines of ``quality``'s row."""
    row = level_button(button, quality).get_child()
    assert row is not None
    labels = [
        child
        for child in (row.get_first_child(), row.get_last_child())
        if isinstance(child, Gtk.Label)
    ]
    assert len(labels) == 2, f"{quality.label}'s row is a title and a cost line"
    title, cost = labels
    return RowText(title.get_label(), cost.get_label())


def offered(button: EdgesButton) -> set[str]:
    """The labels of the popover's visible actions and notes, beside the levels."""
    labels = set()
    for widget in popover_widgets(button):
        if isinstance(widget, Gtk.Button) and widget.get_label() and widget.get_visible():
            labels.add(widget.get_label())
        elif isinstance(widget, Gtk.Label) and widget.get_label() == ARMED_NOTE:
            if widget.get_visible():
                labels.add(ARMED_NOTE)
    return labels


def test_picking_a_level_chooses_it_once():
    button = EdgesButton()
    seen: list[EdgeQuality] = []
    button.connect("chosen", lambda _b, index: seen.append(STOPS[index]))
    level_button(button, EdgeQuality.FINEST).emit("clicked")
    assert seen == [EdgeQuality.FINEST]


def test_the_button_says_the_level_and_the_chosen_one_has_a_check():
    button = EdgesButton()
    button.show_level(EdgeQuality.REFINED)
    assert button.label_text() == "Edges: Refined"
    assert row_text(button, EdgeQuality.REFINED).title == "✓ Refined", "a glyph, not a color alone"
    button.set_width(Width.NARROW)
    assert button.label_text() == "Refined", "a narrow header keeps the level"


def natural_width(widget: Gtk.Widget) -> int:
    _minimum, natural, _baseline, _ = widget.measure(Gtk.Orientation.HORIZONTAL, -1)
    return natural


def test_the_button_keeps_its_width_whatever_level_it_says():
    """The header never moves when the level changes: it's as wide as its widest."""
    button = EdgesButton()
    widths = set()
    for quality in STOPS:
        button.show_level(quality)
        widths.add(natural_width(button))
    assert len(widths) == 1


def test_the_slot_keeps_its_width_whatever_it_offers():
    slot = ActionSlot()
    widths = set()
    for action in Slot:
        slot.show_action(action, Offer.ENABLED)
        widths.add(natural_width(slot))
    assert len(widths) == 1
    slot.set_text(SlotText.HIDDEN)
    assert natural_width(slot) < widths.pop(), "a narrow header keeps only the icons"


@pytest.mark.parametrize(
    "action",
    [Slot.STOP, Slot.REFINE_AGAIN, Slot.RESUME, Slot.RETRY],
    ids=lambda action: action.value,
)
def test_each_slot_action_sends_its_own_signal(action):
    """A click sends the signal named as the action is (Slot's values are the names)."""
    slot = ActionSlot()
    seen: list[str] = []
    for signal in ("stop", "refine-again", "resume", "retry"):
        slot.connect(signal, lambda _s, signal=signal: seen.append(signal))
    slot.show_action(action, Offer.ENABLED)
    slot.button(action).emit("clicked")
    assert seen == [action.value]


def test_compare_leaving_the_slot_while_held_lets_go():
    """Compare held, then the slot offers Stop (an edit refines): Result shows itself again."""
    slot = ActionSlot()
    seen: list[str] = []
    slot.connect("let-go", lambda _s: seen.append("let-go"))
    slot.show_action(Slot.COMPARE, Offer.ENABLED)
    slot.show_action(Slot.STOP, Offer.ENABLED)
    assert seen == ["let-go"]


def test_a_running_refine_offers_cancel_and_no_result_says_when_it_applies():
    button = EdgesButton()
    button.show_state(EdgesState.RUNNING)
    assert offered(button) == {CANCEL}
    button.show_state(EdgesState.ARMED)
    assert offered(button) == {ARMED_NOTE}, "before any result, a pick waits for Generate"


def test_the_gpu_support_link_closes_the_popover_it_sits_in():
    """It opens GPU support's dialog: the popover mustn't stay over it."""
    window = Gtk.Window()
    opened: list[str] = []
    actions = Gio.SimpleActionGroup()
    gpu_support = Gio.SimpleAction.new("gpu-support", None)
    gpu_support.connect("activate", lambda *_: opened.append("GPU support"))
    actions.add_action(gpu_support)
    window.insert_action_group("win", actions)
    button = EdgesButton()
    button.offer_gpu_support(GpuLink.SHOWN)
    window.set_child(button)
    window.present()
    popover = button.get_popover()
    assert popover is not None
    try:
        button.popup()
        run_until(popover.get_mapped)
        link = next(
            w
            for w in popover_widgets(button)
            if isinstance(w, Gtk.Button) and w.get_label() == GPU_SUPPORT
        )
        link.emit("clicked")
        run_until(lambda: not popover.get_visible())
        assert opened == ["GPU support"]
    finally:
        window.destroy()


def run_until(until, deadline_s: float = 5) -> None:
    end = time.monotonic() + deadline_s
    context = GLib.MainContext.default()
    while not until():
        assert time.monotonic() < end, "not in time"
        context.iteration(False)
        time.sleep(0.005)


def test_without_pytorch_refined_and_finest_show_but_cant_be_picked():
    button = EdgesButton()
    button.set_costs({quality: f"cost of {quality.label}" for quality in STOPS})
    button.set_reachable(EdgeQuality.SOFT)
    assert level_button(button, EdgeQuality.SOFT).get_sensitive()
    assert not level_button(button, EdgeQuality.REFINED).get_sensitive()
    assert not level_button(button, EdgeQuality.FINEST).get_sensitive()
    assert row_text(button, EdgeQuality.FINEST).cost == "cost of Finest"


# ---------- Esc steps back ----------
class Page(enum.Enum):
    SINGLE = "single"
    SEGMENT = "segment"


class Stack:
    def __init__(self, page: Page) -> None:
        self.page = page

    def get_visible_child_name(self) -> str:
        return self.page.value


@dataclass
class Kept:
    edge: EdgeQuality


class Running(enum.Enum):
    """Whether Single's change of edge quality is still out."""

    OUT = "out"
    DONE = "done"


class Window:
    """Just what _edge_step_back reads, around the window's Edge quality."""

    _edge_step_back = app.Window._edge_step_back

    def __init__(
        self,
        page: Page,
        shown: EdgeQuality,
        running: Running,
    ) -> None:
        self.stack = Stack(page)
        self._edge_quality = EdgeQuality.OFF
        self._kept = Kept(shown)
        self._running = running
        self.status = Gtk.Label()

    def set_edge_quality(self, quality: EdgeQuality) -> None:
        self._edge_quality = quality

    def _has_job(self, _job: object) -> bool:
        return self._running is Running.OUT


def test_esc_on_single_steps_back_to_the_level_the_result_shows():
    window = Window(Page.SINGLE, EdgeQuality.SOFT, Running.OUT)
    window.set_edge_quality(EdgeQuality.FINEST)
    assert window._edge_step_back() is True
    assert window._edge_quality is EdgeQuality.SOFT, (
        "the result still shows Soft's edges: the level goes back there"
    )


def test_esc_on_single_with_nothing_running_is_handed_on():
    window = Window(Page.SINGLE, EdgeQuality.SOFT, Running.DONE)
    window.set_edge_quality(EdgeQuality.FINEST)
    assert window._edge_step_back() is False, "Esc goes on to whatever else wants it"
    assert window._edge_quality is EdgeQuality.FINEST


def test_esc_on_segment_never_steps_the_level_back():
    """Segment's Esc stops its refine and keeps the level (SegmentPage.escape)."""
    window = Window(Page.SEGMENT, EdgeQuality.OFF, Running.OUT)
    window.set_edge_quality(EdgeQuality.FINEST)
    assert window._edge_step_back() is False
    assert window._edge_quality is EdgeQuality.FINEST


# ---------- the refine's toast ----------
class ResultView:
    """Single's Result view, as far as a finished refine touches it."""

    def set_scanning(self, *_args: object) -> None:
        pass

    def reveal_from_previous(self) -> None:
        pass


@dataclass
class ResultPanel:
    view: ResultView


class ToastWindow:
    """Just what Single's finished refine and a change of level read."""

    toast = app.Window.toast
    edges_toast = app.Window.edges_toast
    _dismiss_edges_toast = app.Window._dismiss_edges_toast
    _refined_shown = app.Window._refined_shown
    set_edge_quality = app.Window.set_edge_quality
    undo_refine = app.Window.undo_refine

    def __init__(self) -> None:
        self.toasts = Adw.ToastOverlay()
        self.res_panel = ResultPanel(ResultView())
        self._edge_quality = EdgeQuality.OFF
        self._refine_from = EdgeQuality.OFF
        self._edges_toast = None
        self._undone = None
        self.posted: list[Adw.Toast] = []
        self.dismissed: list[Adw.Toast] = []

    def refined(self, level: EdgeQuality, came_from: EdgeQuality) -> Adw.Toast:
        """A refine from ``came_from`` to ``level`` reached the screen: its toast."""
        self._edge_quality = level
        self._refine_from = came_from
        self._refined_shown(level, 0.0)
        toast = self._edges_toast
        assert toast is not None
        toast.connect("dismissed", self.dismissed.append)
        self.posted.append(toast)
        return toast

    def _sync_edges_buttons(self) -> None:
        pass

    def _on_edge_quality_changed(self) -> None:
        pass


def test_a_second_refines_toast_replaces_the_first():
    """Refined then Finest: the toast up offers Finest's Undo (back to Refined), never
    Refined's (back to Off) queued in front of it."""
    window = ToastWindow()
    first = window.refined(EdgeQuality.REFINED, came_from=EdgeQuality.OFF)
    second = window.refined(EdgeQuality.FINEST, came_from=EdgeQuality.REFINED)
    assert window.dismissed == [first], "the first refine's toast goes when the second's comes"
    second.emit("button-clicked")
    assert window._edge_quality is EdgeQuality.REFINED, "Undo steps back over the last refine"


def test_undo_shows_no_toast_for_the_level_it_goes_back_to():
    """Refined then Finest, then Undo: Refined's result shows again with no "Edges
    refined · Undo" of its own, which would make Undo a toggle."""
    window = ToastWindow()
    window.refined(EdgeQuality.REFINED, came_from=EdgeQuality.OFF)
    second = window.refined(EdgeQuality.FINEST, came_from=EdgeQuality.REFINED)
    second.emit("button-clicked")
    window._refined_shown(EdgeQuality.REFINED, 0.0)  # its result, back on screen
    assert window._edges_toast is None, "the button and the footer already say Refined"
    window.refined(EdgeQuality.FINEST, came_from=EdgeQuality.REFINED)
    assert window._edges_toast is not None, "the next refine the user picks has its toast again"


def test_picking_another_level_takes_the_refines_toast_away():
    window = ToastWindow()
    toast = window.refined(EdgeQuality.REFINED, came_from=EdgeQuality.OFF)
    window.set_edge_quality(EdgeQuality.FINEST)
    assert window.dismissed == [toast], "its Undo would undo a change that's no longer the last"
