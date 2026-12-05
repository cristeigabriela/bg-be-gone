"""The Edges button: Edge quality's four levels, on the result they change.

"Edges: Refined ▾" sits in Result's header on Single and Segment. Its
popover lists Off, Soft, Refined and Finest, each with what it costs here;
picking one starts it (a level is a heavy step, chosen by name, never by
dragging past it). On Single, while a refine runs it offers Cancel. Before
any result, a pick only arms the next Generate, and the popover says so.

The button is as wide whatever it says: its label is as wide as the widest
level's, and a refine's progress is a thin bar along its bottom edge, never
words beside it. The footer says how a refine is going.

Segment's ActionSlot sits beside it: one fixed-width place for whichever of
Compare, Stop, Refine again, Resume or Retry makes sense now.

The window owns the level (one setting for every page); each button shows it.
"""

from __future__ import annotations

from enum import Enum

from gi.repository import Gdk, GObject, Gtk

import keycaps
from edgequality import STOPS, EdgeQuality


class EdgesState(Enum):
    """What Single's popover offers besides the levels."""

    IDLE = "idle"
    # A refine runs: the popover offers Cancel.
    RUNNING = "running"
    # No result yet: a pick applies at the next Generate.
    ARMED = "armed"


class Width(Enum):
    """How much room the header gives the button."""

    WIDE = "wide"  # "Edges: Refined"
    NARROW = "narrow"  # "Refined"


class GpuLink(Enum):
    """Whether the popover offers GPU support, where Refined and Finest need PyTorch."""

    SHOWN = "shown"  # this install can add PyTorch from the window (gpupanel.py)
    HIDDEN = "hidden"


ARMED_NOTE = "Applies at the next Generate"
GPU_SUPPORT = "GPU support…"
CANCEL = "Cancel"
COMPARE = "Compare"
COMPARE_TIP = "Hold to see the model's own edges ({\\} key)"
COMPARE_KEY = Gdk.KEY_backslash
"""Held, Compare's key: Lightroom's before and after. Space already pans."""
PREFIX = "Edges: "
EDGES_TIP = "Edge quality"
"""The Edges button's tooltip while nothing runs; a refine's stage replaces it."""


class EdgesButton(Gtk.MenuButton):
    """ "Edges: <level> ▾", and its popover of levels with their costs."""

    __gtype_name__ = "BgbgEdgesButton"
    __gsignals__ = {
        # A level was picked in the popover: its EdgeQuality.index.
        "chosen": (GObject.SignalFlags.RUN_FIRST, None, (int,)),
        "cancel": (GObject.SignalFlags.RUN_FIRST, None, ()),
    }

    def __init__(self) -> None:
        super().__init__(always_show_arrow=True, tooltip_text=EDGES_TIP)
        self.add_css_class("flat")
        self.add_css_class("edges-button")
        self._quality = EdgeQuality.OFF
        self._state = EdgesState.IDLE
        self._width = Width.WIDE
        # One label a level, in a stack as wide as the widest: picking a level, or a
        # refine starting, never moves what sits beside the button.
        self._labels = Gtk.Stack(
            hhomogeneous=True, vhomogeneous=True, transition_type=Gtk.StackTransitionType.NONE
        )
        for quality in STOPS:
            self._labels.add_named(Gtk.Label(), quality.value)
        content = Gtk.Overlay(child=self._labels)
        # A refine's progress, along the button's bottom edge (ProgressMotion drives it).
        self.bar = Gtk.ProgressBar(
            valign=Gtk.Align.END, hexpand=True, visible=False, can_target=False
        )
        self.bar.add_css_class("footer-progress")
        self.bar.add_css_class("edges-button-bar")
        content.add_overlay(self.bar)
        self.set_child(content)
        box = Gtk.Box(
            orientation=Gtk.Orientation.VERTICAL,
            spacing=2,
            margin_top=6,
            margin_bottom=6,
            margin_start=6,
            margin_end=6,
        )
        self._rows: dict[EdgeQuality, tuple[Gtk.Button, Gtk.Label, Gtk.Label]] = {}
        for quality in STOPS:
            row = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
            title = Gtk.Label(xalign=0)
            cost = Gtk.Label(xalign=0, wrap=True, max_width_chars=40)
            cost.add_css_class("dim-label")
            cost.add_css_class("caption")
            row.append(title)
            row.append(cost)
            # Named, so the window's automation can pick a level: "edges-refined".
            button = Gtk.Button(child=row, name=f"edges-{quality.value}")
            button.add_css_class("flat")
            button.connect("clicked", self._picked, quality)
            box.append(button)
            self._rows[quality] = (button, title, cost)
        self._note = Gtk.Label(
            label=ARMED_NOTE, xalign=0, visible=False, margin_start=8, margin_top=4
        )
        self._note.add_css_class("dim-label")
        self._note.add_css_class("caption")
        box.append(self._note)
        self._cancel = Gtk.Button(label=CANCEL, visible=False, margin_top=4)
        self._cancel.connect("clicked", lambda *_: self._act("cancel"))
        box.append(self._cancel)
        # The window's own action, which opens GPU support's dialog: the
        # popover goes, as for a level, so it isn't left over the dialog.
        self._gpu = Gtk.Button(
            label=GPU_SUPPORT, action_name="win.gpu-support", visible=False, margin_top=4
        )
        self._gpu.connect("clicked", lambda *_: self.popdown())
        box.append(self._gpu)
        self.set_popover(Gtk.Popover(child=box))
        self._sync()

    # ---------- what the page sets ----------
    @property
    def quality(self) -> EdgeQuality:
        return self._quality

    @property
    def state(self) -> EdgesState:
        return self._state

    def show_level(self, quality: EdgeQuality) -> None:
        self._quality = quality
        self._sync()

    def show_state(self, state: EdgesState) -> None:
        self._state = state
        self._sync()

    def set_width(self, width: Width) -> None:
        self._width = width
        self._sync()

    def set_costs(self, costs: dict[EdgeQuality, str]) -> None:
        """Each level's cost line: the model, its time here, its download, its terms."""
        for quality, (_button, _title, cost) in self._rows.items():
            cost.set_label(costs.get(quality, ""))

    def set_reachable(self, highest: EdgeQuality) -> None:
        """Levels past ``highest`` can't run here (no PyTorch): shown, not pickable."""
        for quality, (button, _title, _cost) in self._rows.items():
            button.set_sensitive(quality.index <= highest.index)

    def offer_gpu_support(self, link: GpuLink) -> None:
        self._gpu.set_visible(link is GpuLink.SHOWN)

    def label_text(self) -> str:
        label = self._labels.get_visible_child()
        return label.get_label() if isinstance(label, Gtk.Label) else ""

    # ---------- inside ----------
    def _sync(self) -> None:
        prefix = PREFIX if self._width is Width.WIDE else ""
        for quality in STOPS:
            label = self._labels.get_child_by_name(quality.value)
            if isinstance(label, Gtk.Label):
                label.set_label(prefix + quality.label)
        self._labels.set_visible_child_name(self._quality.value)
        self.update_property([Gtk.AccessibleProperty.LABEL], [f"{PREFIX}{self._quality.label}"])
        for quality, (_button, title, _cost) in self._rows.items():
            # The chosen level carries a check glyph, not a color alone.
            mark = "✓ " if quality is self._quality else ""
            title.set_label(f"{mark}{quality.label}")
        self._note.set_visible(self._state is EdgesState.ARMED)
        self._cancel.set_visible(self._state is EdgesState.RUNNING)

    def _picked(self, _button: Gtk.Button, quality: EdgeQuality) -> None:
        self.popdown()
        self.emit("chosen", quality.index)

    def _act(self, signal: str) -> None:
        self.popdown()
        self.emit(signal)


class CompareButton(Gtk.Button):
    """ "Compare": held, the view shows the edges to compare with."""

    __gtype_name__ = "BgbgCompareButton"
    __gsignals__ = {
        # Pressed: show the edges to compare with.
        "held": (GObject.SignalFlags.RUN_FIRST, None, ()),
        # Let go: show the current ones again.
        "let-go": (GObject.SignalFlags.RUN_FIRST, None, ()),
    }

    def __init__(self, tooltip: str = COMPARE_TIP) -> None:
        super().__init__(label=COMPARE, sensitive=False)
        keycaps.set_tooltip(self, tooltip)
        self.add_css_class("flat")
        press = Gtk.GestureClick()
        press.connect("pressed", lambda *_: self.emit("held"))
        press.connect("released", lambda *_: self.emit("let-go"))
        press.connect("stopped", lambda *_: self.emit("let-go"))
        press.connect("cancel", lambda *_args: self.emit("let-go"))
        self.add_controller(press)


# ---------- Segment's action slot ----------
class Slot(Enum):
    """What the action slot beside Segment's Edges button offers."""

    # Done (or Off, grayed): hold to see the model's own edges.
    COMPARE = "compare"
    # A refine runs, or Soft finishes edges.
    STOP = "stop"
    # Refined or Finest out of date, stopped or failed.
    REFINE_AGAIN = "refine-again"
    # Soft's edges paused.
    RESUME = "resume"
    # Soft's edges failed.
    RETRY = "retry"


class Offer(Enum):
    """Whether the slot's action can be pressed now."""

    ENABLED = "enabled"
    DISABLED = "disabled"


class SlotText(Enum):
    """Whether the slot's actions show their names beside their icons."""

    SHOWN = "shown"
    HIDDEN = "hidden"  # a narrow header: the name stays in the tooltip


STOP = "Stop"
REFINE_AGAIN = "Refine again"
RESUME = "Resume"
RETRY = "Retry"

# Each action: its name, icon, and tooltip.
_SLOTS = {
    Slot.COMPARE: (COMPARE, "view-dual-symbolic", COMPARE_TIP),
    Slot.STOP: (STOP, "media-playback-stop-symbolic", "Stop; the level stays ({Esc})"),
    Slot.REFINE_AGAIN: (REFINE_AGAIN, "view-refresh-symbolic", "Refine Result as it is now"),
    Slot.RESUME: (RESUME, "media-playback-start-symbolic", "Finish the edges"),
    Slot.RETRY: (RETRY, "view-refresh-symbolic", "Try finishing the edges again"),
}


class ActionSlot(Gtk.Stack):
    """One fixed-width place beside the Edges button: Compare, Stop, Refine again,
    Resume or Retry, whichever makes sense now (only one ever does).

    As wide as its widest action, so the header never moves when it changes.
    """

    __gtype_name__ = "BgbgActionSlot"
    __gsignals__ = {
        "held": (GObject.SignalFlags.RUN_FIRST, None, ()),
        "let-go": (GObject.SignalFlags.RUN_FIRST, None, ()),
        "stop": (GObject.SignalFlags.RUN_FIRST, None, ()),
        "refine-again": (GObject.SignalFlags.RUN_FIRST, None, ()),
        "resume": (GObject.SignalFlags.RUN_FIRST, None, ()),
        "retry": (GObject.SignalFlags.RUN_FIRST, None, ()),
    }

    def __init__(self) -> None:
        super().__init__(
            hhomogeneous=True,
            vhomogeneous=True,
            valign=Gtk.Align.CENTER,
            transition_type=Gtk.StackTransitionType.NONE,
        )
        self._buttons: dict[Slot, Gtk.Button] = {}
        self._names: list[Gtk.Label] = []
        for slot, (text, icon, tip) in _SLOTS.items():
            if slot is Slot.COMPARE:
                button: Gtk.Button = CompareButton(tip)
                button.connect("held", lambda *_: self.emit("held"))
                button.connect("let-go", lambda *_: self.emit("let-go"))
            else:
                button = Gtk.Button()
                keycaps.set_tooltip(button, tip)
                button.connect("clicked", lambda _b, signal=slot.value: self.emit(signal))
            button.set_name(f"edges-slot-{slot.value}")
            button.add_css_class("suggested-action" if slot is Slot.REFINE_AGAIN else "flat")
            content = Gtk.Box(spacing=6, halign=Gtk.Align.CENTER)
            content.append(Gtk.Image(icon_name=icon))
            name = Gtk.Label(label=text)
            content.append(name)
            self._names.append(name)
            button.set_child(content)
            button.update_property([Gtk.AccessibleProperty.LABEL], [text])
            self._buttons[slot] = button
            self.add_named(button, slot.value)
        self._slot = Slot.COMPARE
        self.show_action(Slot.COMPARE, Offer.DISABLED)

    @property
    def slot(self) -> Slot:
        return self._slot

    def button(self, slot: Slot) -> Gtk.Button:
        return self._buttons[slot]

    def offered(self) -> Offer:
        return Offer.ENABLED if self._buttons[self._slot].get_sensitive() else Offer.DISABLED

    def show_action(self, slot: Slot, offer: Offer) -> None:
        if slot is not self._slot and self._slot is Slot.COMPARE:
            self.emit("let-go")  # Compare leaves while held: Result shows itself again
        self._slot = slot
        self.set_visible_child_name(slot.value)
        self._buttons[slot].set_sensitive(offer is Offer.ENABLED)

    def set_text(self, text: SlotText) -> None:
        for name in self._names:
            name.set_visible(text is SlotText.SHOWN)
