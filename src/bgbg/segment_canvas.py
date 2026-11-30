"""The Segment page's Source canvas: input to SegmentBinding, and what it promises drawn.

It is an ImageView for loading, zoom, pan and the checkerboard, with its own
input handlers. A press, a drag and a release go to the binding as they
happen; the canvas never decides what a click does.

What it draws, never by colour alone:
  kept             a still, solid outline; everything else dims once something is kept
  the click target marching ants for about a second, then a still two-tone dash
  a settled cut    short dots and a "−" glyph
  a cut's effect   a diagonal hatch over exactly the pixels that leave Result
  peek             hairlines around the other objects under the pointer
  suggestions      faint neutral hairlines
  a find draft     its points; its box, blue dashes with handles; its outline, "Draft"

Outlines are drawn from each mask's own pixels, offset by a screen-pixel
width, so they stay exact at every zoom and need no traced contour.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from gi.repository import Gdk, GLib, Graphene, Gsk, Gtk

import segment_paint as paint
from segment_binding import Hover, Mark, Marker, Outline, Peek, SegmentBinding, Tool
from segment_controller import Keys
from segment_document import WHOLE_PHOTO, Eye, PointSign, Shape
from segment_words import COMPACT_REST_MS, DraftPlace, brush_badge
from segment_geometry import HitMask
from viewer import ImageView

# A box find not answered yet keeps its box on screen, saying why it waits.
_BOX_LABELS = {Mark.PENDING: "Finding…", Mark.PAUSED: "Paused"}

ANTS_MS = 1000.0
"""Marching ants move this long on a new target, then hold still."""

ANT_SPEED_PX = 30.0
"""How fast the ants march, in screen pixels a second."""

DOUBLE_CLICK_FALLBACK_MS = 400
DOUBLE_CLICK_FALLBACK_PX = 5

TEXTURE_BUDGET = 512 * 1024 * 1024
"""Bytes of mask textures kept; the least recently drawn go first."""

class Line(Enum):
    """How an outline is drawn: each state has its own shape, never only a colour."""

    # Kept: still and solid, with a dark edge so it reads on any photo.
    KEPT = "kept"
    # Peek and suggestions: a thin line in the colour given.
    HAIRLINE = "hairline"
    # The click target: two-tone dashes that march for a second, then hold.
    ANTS = "ants"
    # A settled cut: short dots.
    DOTS = "dots"


class Handles(Enum):
    SHOWN = "shown"
    HIDDEN = "hidden"


class BoxDecode(Enum):
    """Whether a box's decode is out: its dashes march while it is."""

    IDLE = "idle"
    RUNNING = "running"


class _Button(Enum):
    UP = "up"
    DOWN = "down"


ANT_PERIOD_PX = 14.0
"""One dash and its gap, along the diagonal, in screen pixels."""
DOT_PERIOD_PX = 5.0
HATCH_PERIOD_PX = 7.0
POINT_RADIUS_PX = 7.0
"""An Edit shape point's marker; the one under the pointer is drawn larger."""
POINT_SELECTED_RADIUS_PX = 9.0
HANDLE_PX = 9.0
"""A box handle's side, as the old Click to select drew it."""
PILL_PAD_PX = 5.0
# The old Click to select box: its line, its under-stroke, its dashes and their march.
BOX_LINE_PX = 1.8
BOX_UNDER_PX = 3.4
BOX_DASH_PX = [7.0, 5.0]
BOX_ANT_SPEED_PX = 24.0
"""How fast the box's dashes march, in screen pixels a second."""
DRAFT_LABEL_RISE_PX = 14.0
"""A draft with no box has its label this far above its first point's marker."""
DIAGONAL = math.sqrt(0.5)
"""Each of the outline's 8 offsets is this far along both axes, for the diagonal ones."""

# Screen-pixel widths of each line style.
_LINE_PX = {Line.KEPT: 2.0, Line.ANTS: 2.5, Line.HAIRLINE: 1.0, Line.DOTS: 2.0}


def _rgba(r: float, g: float, b: float, a: float = 1.0) -> Gdk.RGBA:
    colour = Gdk.RGBA()
    colour.red, colour.green, colour.blue, colour.alpha = r, g, b, a
    return colour


_LIGHT = _rgba(1.0, 1.0, 1.0)
_DARK = _rgba(0.08, 0.09, 0.11)
_ACCENT = _rgba(0.11, 0.44, 0.82)     # blue for the target: "good", never green
_DIM = _rgba(0.0, 0.0, 0.0, 0.55)
_HAIR = _rgba(1.0, 1.0, 1.0, 0.55)
_FAINT = _rgba(1.0, 1.0, 1.0, 0.22)
_HATCH = _rgba(1.0, 1.0, 1.0, 0.85)
_EDIT_TINT = _rgba(0.11, 0.44, 0.82, 0.35)
_CLEAR = _rgba(0.0, 0.0, 0.0, 0.0)
_BOX_BLUE = _rgba(0.20, 0.52, 0.90)
_BOX_UNDER = _rgba(0.0, 0.0, 0.0, 0.6)


def _animations_on() -> bool:
    settings = Gtk.Settings.get_default()
    return settings is None or bool(settings.get_property("gtk-enable-animations"))


def _stop(offset: float, colour: Gdk.RGBA) -> Gsk.ColorStop:
    stop = Gsk.ColorStop()
    stop.offset = offset
    stop.color = colour
    return stop


def _stripes(first: Gdk.RGBA, second: Gdk.RGBA, share: float = 0.5) -> list[Gsk.ColorStop]:
    return [_stop(0.0, first), _stop(share, first), _stop(share, second), _stop(1.0, second)]


@dataclass(frozen=True)
class Scene:
    """What the canvas draws besides the pointer's own promise."""

    kept: tuple[HitMask, ...] = ()
    kept_union: HitMask | None = None
    cuts: tuple[HitMask, ...] = ()
    # Each cut's tag, in words: "− Collar cut out".
    cut_tags: tuple[str, ...] = ()
    suggestions: tuple[HitMask, ...] = ()
    choice: HitMask | None = None
    edit: HitMask | None = None


class SegmentCanvas(ImageView):
    """Source, for the redesigned page. ``binding`` is set by the page before input arrives."""

    def __init__(self) -> None:
        super().__init__()
        # Not one of ImageView's old modes: only its loading, zoom and drawing apply.
        self._seg_mode = "pick"
        self.binding: SegmentBinding | None = None
        # The page's hooks: the badge moved or changed; a context menu; a view change.
        self.on_hover: Callable[[Hover | None, float, float], None] = lambda h, x, y: None
        self.on_menu: Callable[[float, float, tuple[float, float]], None] = lambda x, y, s: None
        self.on_view: Callable[[], None] = lambda: None
        self.on_key: Callable[[int, Gdk.ModifierType], bool] = lambda key, state: False
        self.on_released: Callable[[object], None] = lambda result: None
        # The cut's hatch the worker rendered: an A8 texture, and its box (x, y, w, h).
        self.hatch: tuple[Any, tuple[int, int, int, int]] | None = None
        # Said on the find draft in place of "Draft", such as "Waiting for the model".
        self.draft_note = ""
        self.scene = Scene()
        self.hover_state: Hover | None = None
        self.highlight: tuple[HitMask, ...] = ()
        self.markers: tuple[Marker, ...] = ()
        self.peek_ms = 1600.0
        self._textures: dict[HitMask, Any] = {}
        self._texture_bytes = 0
        self._keys = Keys.PLAIN
        self._pointer: tuple[float, float] | None = None
        self._moved_at = 0
        self._rest_timer = 0
        self._peek_timer = 0
        self._peek_state = Peek.WAITING
        self._ants_t0: int | None = None
        self._ant_phase = 0.0
        self._ants_tick = 0
        self._pan_from: tuple[float, float] | None = None
        self._button = _Button.UP
        self._last_release: tuple[int, float, float] | None = None
        self._box_now: tuple[float, float] | None = None
        # The box's dashes march while it's dragged or its decode is out.
        self._box_ant = 0.0
        self._box_tick = 0
        self._box_tick_last: int | None = None
        self._box_decode = BoxDecode.IDLE

        self._install_input()

    @property
    def pointer_position(self) -> tuple[float, float] | None:
        """Where the pointer is over the canvas, in widget pixels; None outside it."""
        return self._pointer

    # ---------- input ----------
    def _install_input(self) -> None:
        primary = Gtk.GestureDrag(button=Gdk.BUTTON_PRIMARY)
        primary.connect("drag-begin", self._on_press)
        primary.connect("drag-update", self._on_drag)
        primary.connect("drag-end", self._on_release)
        self.add_controller(primary)
        middle = Gtk.GestureDrag(button=Gdk.BUTTON_MIDDLE)
        middle.connect("drag-begin", lambda g, x, y: self._begin_pan())
        middle.connect("drag-update", lambda g, dx, dy: self._pan_to(dx, dy))
        middle.connect("drag-end", lambda g, dx, dy: self._end_pan())
        self.add_controller(middle)

    # ImageView connected these on its own controllers; the page's behaviour replaces them.
    def _on_primary_pressed(self, *_: object) -> None:
        return None

    def _on_primary_released(self, *_: object) -> None:
        return None

    def _on_drag_begin(self, *_: object) -> None:
        return None

    def _on_drag_update(self, *_: object) -> None:
        return None

    def _on_drag_end(self, *_: object) -> None:
        return None

    def _on_tick(self, widget: Gtk.Widget, clock: Gdk.FrameClock) -> bool:
        return GLib.SOURCE_REMOVE

    def _start_anim(self) -> None:
        return None

    def _box_mode(self) -> bool:
        return False

    def _on_right_click(self, gesture: Gtk.GestureClick, n_press: int, x: float,
                        y: float) -> None:
        source = self.widget_to_image(x, y)
        if source is not None and self.binding is not None:
            self.on_menu(x, y, source)

    def _keys_of(self, state: Gdk.ModifierType) -> Keys:
        return Keys.CTRL if state & Gdk.ModifierType.CONTROL_MASK else Keys.PLAIN

    def _event_keys(self, gesture: Gtk.EventController) -> Keys:
        return self._keys_of(gesture.get_current_event_state())

    def _brush_edge(self, state: Gdk.ModifierType) -> None:
        """Shift held at a press: the stroke paints the brush's whole disc, not to the edges."""
        if self.binding is not None:
            self.binding.set_brush_edge(paint.Edge.EXACT if state & Gdk.ModifierType.SHIFT_MASK
                                        else paint.Edge.FOLLOW)

    def _count(self, x: float, y: float) -> int:
        """1 for a press, 2 for a double-click's second press (it does nothing)."""
        settings = Gtk.Settings.get_default()
        delay = DOUBLE_CLICK_FALLBACK_MS
        reach = DOUBLE_CLICK_FALLBACK_PX
        if settings is not None:
            delay = settings.get_property("gtk-double-click-time")
            reach = settings.get_property("gtk-double-click-distance")
        last = self._last_release
        now = GLib.get_monotonic_time() // 1000
        if last is not None and now - last[0] <= delay and \
                math.hypot(x - last[1], y - last[2]) <= reach:
            return 2
        return 1

    def _on_press(self, gesture: Gtk.GestureDrag, x: float, y: float) -> None:
        self.grab_focus()
        if self._space_down:
            self._begin_pan()
            return
        source = self.widget_to_image(x, y)
        if source is None or self.binding is None:
            return
        self._button = _Button.DOWN
        self._brush_edge(gesture.get_current_event_state())
        self.binding.press((x, y), source, self._event_keys(gesture), self._count(x, y))
        self._refresh((x, y), source)

    def _on_drag(self, gesture: Gtk.GestureDrag, dx: float, dy: float) -> None:
        if self._pan_from is not None:
            self._pan_to(dx, dy)
            return
        ok, x0, y0 = gesture.get_start_point()
        if not ok or self._button is _Button.UP or self.binding is None:
            return
        x, y = x0 + dx, y0 + dy
        source = self.widget_to_image(x, y)
        if source is None:
            return
        binding = self.binding
        binding.drag((x, y), source)
        if binding.editing is None and binding.dragging_box():
            # A box drag only moves the box: no hit test, no badge, no scene.
            if self._box_now is None:
                self.hover_state = None          # what a click would have done is gone
                self.on_hover(None, 0.0, 0.0)
                self._march_box()
            self._box_now = source
            self.queue_box_redraw()
            return
        self._box_now = source if self._editing_drag() else None
        self._refresh((x, y), source)

    def _editing_drag(self) -> bool:
        binding = self.binding
        return binding is not None and binding.editing is not None

    def _on_release(self, gesture: Gtk.GestureDrag, dx: float, dy: float) -> None:
        if self._pan_from is not None:
            self._end_pan()
            return
        ok, x0, y0 = gesture.get_start_point()
        if not ok or self._button is _Button.UP or self.binding is None:
            return
        self._button = _Button.UP
        self._box_now = None
        x, y = x0 + dx, y0 + dy
        source = self.widget_to_image(x, y) or (0.0, 0.0)
        count = self._count(x0, y0)
        result = self.binding.release((x, y), source, count)
        self._last_release = (GLib.get_monotonic_time() // 1000, x, y)
        self.on_released(result)
        self._refresh((x, y), source)

    def _begin_pan(self) -> None:
        self._pan_from = (self.ox, self.oy)
        self.set_cursor(self._grab_cursor)
        self.on_hover(None, 0.0, 0.0)          # the badge hides while panning
        if self.binding is not None:
            self.binding.panned()

    def _pan_to(self, dx: float, dy: float) -> None:
        if self._pan_from is None:
            return
        self.ox, self.oy = self._pan_from[0] + dx, self._pan_from[1] + dy
        self.queue_draw()
        self.on_view()

    def _end_pan(self) -> None:
        self._pan_from = None
        self.set_cursor(self._grab_cursor if self._space_down else None)

    def _on_motion(self, ctrl: Gtk.EventControllerMotion, x: float, y: float) -> None:
        self._px, self._py = x, y
        self._keys = self._keys_of(ctrl.get_current_event_state())
        if self._pan_from is not None or self._space_down:
            return
        source = self.widget_to_image(x, y)
        if source is None:
            return
        moved = self._pointer is None or math.hypot(x - self._pointer[0], y - self._pointer[1]) > 0
        self._pointer = (x, y)
        if moved:
            self._restart_rest()
        if self._button is _Button.UP:
            self._refresh((x, y), source)

    def _restart_rest(self) -> None:
        self._moved_at = GLib.get_monotonic_time()
        self._peek_state = Peek.WAITING
        for timer in (self._rest_timer, self._peek_timer):
            if timer:
                GLib.source_remove(timer)
        self._rest_timer = GLib.timeout_add(COMPACT_REST_MS, self._rested)
        self._peek_timer = 0
        if self.peek_ms >= 0:
            self._peek_timer = GLib.timeout_add(int(self.peek_ms), self._peek_shown)

    def _rested(self) -> bool:
        self._rest_timer = 0
        self.rehover()
        return GLib.SOURCE_REMOVE

    def _peek_shown(self) -> bool:
        self._peek_timer = 0
        self._peek_state = Peek.SHOWN
        self.rehover()
        return GLib.SOURCE_REMOVE

    def rehover(self) -> None:
        """Ask again what the pointer promises: after a rest, a key, or a change of the scene."""
        if self._pointer is None or self._button is _Button.DOWN:
            return
        source = self.widget_to_image(*self._pointer)
        if source is not None:
            self._refresh(self._pointer, source)

    def _refresh(self, widget: tuple[float, float], source: tuple[float, float]) -> None:
        binding = self.binding
        if binding is None or self.pixbuf is None:
            return
        rested = (GLib.get_monotonic_time() - self._moved_at) / 1000.0
        hover = binding.hover(widget, source, self._keys, rested, self._peek_state)
        if self.hover_state is None or hover.target != self.hover_state.target:
            self._start_ants()
        self.hover_state = hover
        if binding.editing is not None:
            tip = binding.edit_hover(source)
            self.set_tooltip_text(tip or None)
            tool = binding.tool_now(self._keys)
            self.set_cursor_from_name("crosshair" if tool is Tool.POINTS else "none")
        elif binding.find_draft is not None and not self._space_down:
            # Over a draft, as the old Click to select: a handle's resize arrows, a move
            # inside the box, a pointer over a point a click removes, else a crosshair.
            place, handle = binding.draft_place(source)
            cursor = {DraftPlace.HANDLE: f"{handle}-resize", DraftPlace.INSIDE_BOX: "move",
                      DraftPlace.POINT: "pointer"}.get(place, "crosshair")
            self.set_cursor_from_name(cursor)
            self.set_tooltip_text(None)
        elif not self._space_down:
            self.set_cursor(None)
            self.set_tooltip_text(None)
        self.on_hover(hover, *widget)
        self.queue_draw()

    def _on_leave(self, ctrl: Gtk.EventControllerMotion) -> None:
        self._pointer = None
        if self.binding is not None:
            self.binding.leave()
        self.hover_state = None
        self.on_hover(None, 0.0, 0.0)
        self.queue_draw()

    def _on_scroll(self, ctrl: Gtk.EventControllerScroll, dx: float, dy: float) -> bool:
        if self.pixbuf is None or self.binding is None:
            return False
        state = ctrl.get_current_event_state()
        if state & Gdk.ModifierType.SHIFT_MASK:
            source = self.widget_to_image(self._px, self._py)
            if source is not None and dy:
                self.binding.walk((self._px, self._py), source, 1 if dy > 0 else -1)
                self._refresh((self._px, self._py), source)
            return True
        was_fit = self.zoom <= 1.0
        self._zoom_at(1.0 / 1.1 if dy > 0 else 1.1, self._px, self._py)
        if was_fit and self.zoom > 1.0:
            self.binding.zoomed_past_window()
        self.on_view()
        self.rehover()
        return True

    def _on_key_pressed(self, ctrl: Gtk.EventControllerKey, keyval: int, keycode: int,
                        state: Gdk.ModifierType) -> bool:
        if keyval == Gdk.KEY_space:
            if not self._space_down:
                self._space_down = True
                self.set_cursor(self._grab_cursor)
                self.on_hover(None, 0.0, 0.0)
            return True
        if keyval in (Gdk.KEY_Control_L, Gdk.KEY_Control_R):
            self._keys = Keys.CTRL           # Ctrl before the press: the badge switches now
            self.rehover()
            return False
        if keyval in (Gdk.KEY_Shift_L, Gdk.KEY_Shift_R):
            self._brush_edge(state | Gdk.ModifierType.SHIFT_MASK)   # the brush's pill says so
            return False
        if keyval in (Gdk.KEY_Up, Gdk.KEY_Down) and self.binding is not None \
                and self._pointer is not None and self.binding.editing is None:
            source = self.widget_to_image(*self._pointer)
            if source is not None:
                self.binding.walk(self._pointer, source, -1 if keyval == Gdk.KEY_Up else 1)
                self.rehover()
            return True
        return self.on_key(keyval, state)

    def _on_key_released(self, ctrl: Gtk.EventControllerKey, keyval: int, keycode: int,
                         state: Gdk.ModifierType) -> bool:
        if keyval == Gdk.KEY_space:
            self._space_down = False
            self.set_cursor(None)
            self.rehover()
            return True
        if keyval in (Gdk.KEY_Control_L, Gdk.KEY_Control_R):
            self._keys = Keys.PLAIN
            self.rehover()
        if keyval in (Gdk.KEY_Shift_L, Gdk.KEY_Shift_R):
            self._brush_edge(state & ~Gdk.ModifierType.SHIFT_MASK)
        return False

    # ---------- the ants' second of motion ----------
    def _start_ants(self) -> None:
        self._ant_phase = 0.0
        if not _animations_on():
            self._ants_t0 = None
            return
        self._ants_t0 = None
        if not self._ants_tick:
            self._ants_tick = self.add_tick_callback(self._tick_ants)

    def _tick_ants(self, widget: Gtk.Widget, clock: Gdk.FrameClock) -> bool:
        now = clock.get_frame_time()
        if self._ants_t0 is None:
            self._ants_t0 = now
        elapsed = (now - self._ants_t0) / 1000.0
        self._ant_phase = min(elapsed, ANTS_MS) / 1000.0 * ANT_SPEED_PX
        self.queue_draw()
        if elapsed >= ANTS_MS:
            # Settled: the canvas stops redrawing when the pointer does.
            self._ants_tick = 0
            return GLib.SOURCE_REMOVE
        return GLib.SOURCE_CONTINUE

    # ---------- textures ----------
    def texture(self, mask: HitMask) -> Any:
        """A mask's A8 texture, in its own box; made once and kept while it's drawn."""
        texture = self._textures.pop(mask, None)
        if texture is None:
            if not mask.width or not mask.height:
                return None
            data = GLib.Bytes.new(paint.expand(mask))
            texture = Gdk.MemoryTexture.new(mask.width, mask.height, Gdk.MemoryFormat.A8,
                                            data, mask.width)
            self._texture_bytes += mask.width * mask.height
            while self._texture_bytes > TEXTURE_BUDGET and self._textures:
                old = next(iter(self._textures))
                self._textures.pop(old)
                self._texture_bytes -= old.width * old.height
        self._textures[mask] = texture   # newest last: least recently drawn go first
        return texture

    def forget_textures(self) -> None:
        self._textures.clear()
        self._texture_bytes = 0

    # ---------- drawing, in source pixels ----------
    def _snapshot_seg(self, snapshot: Gtk.Snapshot, rect: Graphene.Rect, scale: float) -> None:
        binding = self.binding
        if binding is None:
            return
        binding.scale = scale
        scene = self.scene
        if scene.kept_union is not None and scene.kept_union.area:
            self._dim_outside(snapshot, scene.kept_union, rect)
        elif binding.document.photo is Eye.ON:
            pass                              # Whole photo kept: nothing is outside
        editing = binding.editing
        if editing is None:
            for mask in scene.suggestions:
                self._ring(snapshot, mask, scale, Line.HAIRLINE, _FAINT)
            for mask in scene.kept:
                self._ring(snapshot, mask, scale, Line.KEPT)
            for mask in scene.cuts:
                self._ring(snapshot, mask, scale, Line.DOTS)
            for mask in self.highlight:
                self._ring(snapshot, mask, scale, Line.ANTS)
            hover = self.hover_state
            if hover is not None:
                document = binding.document
                for ident in hover.peek:
                    if ident in document.geometry.masks:
                        self._ring(snapshot, document.hard(ident, Shape.AFTER_CUTS), scale,
                                   Line.HAIRLINE, _HAIR)
                if self.hatch is not None:
                    self._hatch(snapshot, *self.hatch, scale)
                for ident in hover.target:
                    if ident != WHOLE_PHOTO and ident in document.rows:
                        self._ring(snapshot, document.hard(ident, Shape.AFTER_CUTS), scale,
                                   Line.ANTS)
            if scene.choice is not None:
                self._ring(snapshot, scene.choice, scale, Line.ANTS)
        else:
            if scene.edit is not None:
                self._tint_mask(snapshot, scene.edit, _EDIT_TINT)
                self._ring(snapshot, scene.edit, scale, Line.ANTS)
            stroke = binding.stroke_preview()
            if stroke is not None:
                document = binding.document
                painted = paint.stroke_mask(stroke, document.width, document.height)
                colour = _EDIT_TINT if stroke.sign is paint.PaintSign.IN else _DIM
                self._tint_mask(snapshot, painted, colour)

    def _bounds(self, mask: HitMask, grow: float = 0.0) -> Graphene.Rect:
        return Graphene.Rect().init(mask.x - grow, mask.y - grow, mask.width + 2 * grow,
                                    mask.height + 2 * grow)

    def _dim_outside(self, snapshot: Gtk.Snapshot, kept: HitMask, rect: Graphene.Rect) -> None:
        texture = self.texture(kept)
        if texture is None:
            return
        snapshot.push_mask(Gsk.MaskMode.INVERTED_ALPHA)
        snapshot.append_texture(texture, self._bounds(kept))
        snapshot.pop()
        snapshot.append_color(_DIM, rect)
        snapshot.pop()

    def _tint_mask(self, snapshot: Gtk.Snapshot, mask: HitMask, colour: Gdk.RGBA) -> None:
        texture = self.texture(mask)
        if texture is None:
            return
        bounds = self._bounds(mask)
        snapshot.push_mask(Gsk.MaskMode.ALPHA)
        snapshot.append_texture(texture, bounds)
        snapshot.pop()
        snapshot.append_color(colour, bounds)
        snapshot.pop()

    def _hatch(self, snapshot: Gtk.Snapshot, texture: Any, box: tuple[int, int, int, int],
               scale: float) -> None:
        """Diagonal stripes over exactly the pixels a cut takes out; lighter where it thins."""
        x, y, width, height = box
        bounds = Graphene.Rect().init(x, y, width, height)
        period = HATCH_PERIOD_PX / scale
        snapshot.push_mask(Gsk.MaskMode.ALPHA)
        snapshot.append_texture(texture, bounds)
        snapshot.pop()
        start = Graphene.Point().init(x, y)
        end = Graphene.Point().init(x + period, y + period)
        snapshot.append_repeating_linear_gradient(bounds, start, end,
                                                  _stripes(_HATCH, _CLEAR, 0.3))
        snapshot.pop()

    def _ring(self, snapshot: Gtk.Snapshot, mask: HitMask, scale: float, line: Line,
              colour: Gdk.RGBA = _LIGHT) -> None:
        """An outline just outside a mask's pixels, never over them, in ``line``'s style."""
        texture = self.texture(mask)
        if texture is None:
            return
        reach = _LINE_PX[line] / scale
        near = reach * DIAGONAL
        bounds = self._bounds(mask)
        grown = self._bounds(mask, reach + 1.0 / scale)
        snapshot.push_mask(Gsk.MaskMode.INVERTED_ALPHA)
        snapshot.append_texture(texture, bounds)
        snapshot.pop()
        snapshot.push_mask(Gsk.MaskMode.ALPHA)
        # The mask shifted 8 ways, minus the mask itself, is a ring around it.
        for dx, dy in ((reach, 0.0), (-reach, 0.0), (0.0, reach), (0.0, -reach),
                       (near, near), (-near, -near), (near, -near), (-near, near)):
            snapshot.append_texture(texture, Graphene.Rect().init(
                mask.x + dx, mask.y + dy, mask.width, mask.height))
        snapshot.pop()
        if line in (Line.ANTS, Line.DOTS):
            ants = line is Line.ANTS
            period = (ANT_PERIOD_PX if ants else DOT_PERIOD_PX) / scale
            phase = self._ant_phase / scale if ants else 0.0
            start = Graphene.Point().init(mask.x + phase, mask.y)
            end = Graphene.Point().init(mask.x + phase + period, mask.y + period)
            # Ants: blue and white dashes. Dots: white dots with clear gaps between.
            stops = (_stripes(_ACCENT, _LIGHT) if ants else _stripes(_LIGHT, _CLEAR, 0.45))
            snapshot.append_repeating_linear_gradient(grown, start, end, stops)
        else:
            if line is Line.KEPT:
                snapshot.append_color(_DARK, grown)
            snapshot.append_color(colour, grown)
        snapshot.pop()
        snapshot.pop()

    # ---------- drawing, in widget pixels ----------
    def _snapshot_tag(self, snapshot: Gtk.Snapshot, w: int, h: int) -> None:
        binding = self.binding
        if binding is None or self.pixbuf is None:
            return
        if binding.editing is None:
            for mask, tag in zip(self.scene.cuts, self.scene.cut_tags):
                self._glyph(snapshot, tag, *paint.centre(mask))
            for marker in self.markers:
                if marker.number:
                    self._numbered(snapshot, marker)
            for pending, mark in binding.pending_boxes():
                self.draw_box(snapshot, pending, Handles.HIDDEN, label=_BOX_LABELS[mark])
            self._draw_box_draft(snapshot)
            return
        draft = binding.editing.draft
        if draft.box is not None:
            preview = binding.edit_box_preview(self._box_now) if self._box_now else None
            self.draw_box(snapshot, preview or draft.box, Handles.SHOWN)
        elif self._box_now is not None:
            preview = binding.edit_box_preview(self._box_now)
            if preview is not None:
                self.draw_box(snapshot, preview, Handles.HIDDEN)
        for index, prompt in enumerate(draft.prompts):
            radius = (POINT_SELECTED_RADIUS_PX if index == binding.editing.selected
                      else POINT_RADIUS_PX)
            self._point(snapshot, prompt.sign, prompt.x + 0.5, prompt.y + 0.5, radius)
        if self._pointer is not None and binding.tool_now(self._keys) is not Tool.POINTS:
            self._brush_ring(snapshot, binding)

    def _glyph(self, snapshot: Gtk.Snapshot, text: str, ix: float, iy: float) -> None:
        at = self.image_to_widget(ix, iy)
        if at is None:
            return
        self._pill(snapshot, text, at[0], at[1])

    def _pill(self, snapshot: Gtk.Snapshot, text: str, cx: float, cy: float,
              ring: Gdk.RGBA | None = None) -> None:
        layout = self.create_pango_layout(text)
        tw, th = layout.get_pixel_size()
        pad = PILL_PAD_PX
        width, height = max(tw + 2 * pad, th + 2), th + 2
        rect = Graphene.Rect().init(cx - width / 2, cy - height / 2, width, height)
        rounded = Gsk.RoundedRect()
        rounded.init_from_rect(rect, height / 2)
        snapshot.push_rounded_clip(rounded)
        snapshot.append_color(_rgba(0.0, 0.0, 0.0, 0.72), rect)
        snapshot.pop()
        if ring is not None:
            snapshot.append_border(rounded, [1.5] * 4, [ring] * 4)
        snapshot.save()
        snapshot.translate(Graphene.Point().init(cx - tw / 2, cy - th / 2))
        snapshot.append_layout(layout, _LIGHT)
        snapshot.restore()

    def _numbered(self, snapshot: Gtk.Snapshot, marker: Marker) -> None:
        at = self.image_to_widget(marker.point[0] + 0.5, marker.point[1] + 0.5)
        if at is not None:
            self._pill(snapshot, str(marker.number), at[0], at[1], ring=_ACCENT)

    def _point(self, snapshot: Gtk.Snapshot, sign: PointSign, ix: float, iy: float,
               size: float) -> None:
        """＋ points as a filled disc, − points as a diamond: told apart by shape."""
        at = self.image_to_widget(ix, iy)
        if at is None:
            return
        x, y = at
        builder = Gsk.PathBuilder.new()
        if sign is PointSign.PLUS:
            builder.add_circle(Graphene.Point().init(x, y), size)
        else:
            builder.move_to(x, y - size - 1)
            builder.line_to(x + size + 1, y)
            builder.line_to(x, y + size + 1)
            builder.line_to(x - size - 1, y)
            builder.close()
        path = builder.to_path()
        snapshot.append_fill(path, Gsk.FillRule.WINDING,
                             _ACCENT if sign is PointSign.PLUS else _DARK)
        snapshot.append_stroke(path, Gsk.Stroke.new(2.0), _LIGHT)
        layout = self.create_pango_layout("＋" if sign is PointSign.PLUS else "−")
        tw, th = layout.get_pixel_size()
        snapshot.save()
        snapshot.translate(Graphene.Point().init(x - tw / 2, y - th / 2))
        snapshot.append_layout(layout, _LIGHT)
        snapshot.restore()

    def draw_box(self, snapshot: Gtk.Snapshot, box: Iterable[float], handles: Handles,
                 label: str = "") -> None:
        """A box as the old Click to select drew it, in widget pixels; ``box`` in source pixels.

        Blue dashes over a dark under-stroke, so it reads on any photo, and
        with its handles shown, a white square with a dark rim at each corner
        and side. The dashes march while its decode runs or it's dragged.
        """
        x0, y0, x1, y1 = box
        a = self.image_to_widget(x0, y0)
        b = self.image_to_widget(x1, y1)
        if a is None or b is None:
            return
        left, top = min(a[0], b[0]), min(a[1], b[1])
        rect = Graphene.Rect().init(left, top, abs(b[0] - a[0]), abs(b[1] - a[1]))
        builder = Gsk.PathBuilder.new()
        builder.add_rect(rect)
        path = builder.to_path()
        snapshot.append_stroke(path, Gsk.Stroke.new(BOX_UNDER_PX), _BOX_UNDER)
        dashes = Gsk.Stroke.new(BOX_LINE_PX)
        dashes.set_dash(BOX_DASH_PX)
        dashes.set_dash_offset(-self._box_ant)
        snapshot.append_stroke(path, dashes, _BOX_BLUE)
        if handles is Handles.SHOWN:
            half = HANDLE_PX / 2
            for hx in (x0, (x0 + x1) / 2, x1):
                for hy in (y0, (y0 + y1) / 2, y1):
                    at = self.image_to_widget(hx, hy)
                    if at is None or (hx, hy) == ((x0 + x1) / 2, (y0 + y1) / 2):
                        continue
                    snapshot.append_color(_BOX_UNDER, Graphene.Rect().init(
                        at[0] - half - 1, at[1] - half - 1, HANDLE_PX + 2, HANDLE_PX + 2))
                    snapshot.append_color(_LIGHT, Graphene.Rect().init(
                        at[0] - half, at[1] - half, HANDLE_PX, HANDLE_PX))
        if label:
            self._pill(snapshot, label, left + 24, top - 10)

    # ---------- the find draft ----------
    def set_box_decode(self, state: BoxDecode) -> None:
        """Whether the box's decode is out: its dashes march until it lands."""
        self._box_decode = state
        self._march_box()
        self.queue_box_redraw()

    def queue_box_redraw(self) -> None:
        """Redraw what a box drag moves. Until the canvas draws in layers, that's all of it."""
        self.queue_draw()

    def _box_marching(self) -> bool:
        return self._box_decode is BoxDecode.RUNNING or self._box_now is not None

    def _march_box(self) -> None:
        if self._box_tick or not _animations_on() or not self._box_marching():
            return
        self._box_tick_last = None
        self._box_tick = self.add_tick_callback(self._tick_box)

    def _tick_box(self, widget: Gtk.Widget, clock: Gdk.FrameClock) -> bool:
        now = clock.get_frame_time()
        if self._box_tick_last is not None:
            # Its own phase, so the dashes pick up where they stopped.
            self._box_ant += (now - self._box_tick_last) / 1_000_000.0 * BOX_ANT_SPEED_PX
        self._box_tick_last = now
        self.queue_box_redraw()
        if self._box_marching():
            return GLib.SOURCE_CONTINUE
        self._box_tick = 0
        return GLib.SOURCE_REMOVE

    def _draw_box_draft(self, snapshot: Gtk.Snapshot) -> None:
        """The find draft waiting for Keep, or a box being dragged, in widget pixels.

        Its draft decode's outline, labelled Draft (or ``draft_note``, such as
        "Waiting for the model"); its ＋ and − points, as Edit shape draws
        them; and its box with handles, as the old Click to select drew it.
        """
        binding = self.binding
        if binding is None:
            return
        draft = binding.find_draft
        if draft is not None and draft.outline:
            self._draft_outline(snapshot, draft.outline)
        label = ""
        if draft is not None:
            label = self.draft_note or ("Draft" if draft.outline else "")
            for prompt in draft.prompts:
                self._point(snapshot, prompt.sign, prompt.x + 0.5, prompt.y + 0.5,
                            POINT_RADIUS_PX)
        box = binding.live_box(self._box_now)
        if box is not None:
            self.draw_box(snapshot, box, Handles.SHOWN, label=label)
        elif draft is not None and label and draft.prompts:
            first = draft.prompts[0]
            at = self.image_to_widget(first.x + 0.5, first.y + 0.5)
            if at is not None:
                self._pill(snapshot, label, at[0], at[1] - POINT_RADIUS_PX - DRAFT_LABEL_RISE_PX)

    def _draft_outline(self, snapshot: Gtk.Snapshot, outline: Outline) -> None:
        """A draft decode's contour: a light line over a dark one, so it reads anywhere."""
        builder = Gsk.PathBuilder.new()
        for poly in outline:
            points = [self.image_to_widget(x, y) for x, y in poly]
            if len(points) < 3 or any(at is None for at in points):
                continue
            builder.move_to(*points[0])
            for at in points[1:]:
                builder.line_to(*at)
            builder.close()
        path = builder.to_path()
        snapshot.append_stroke(path, Gsk.Stroke.new(3.0), _DARK)
        snapshot.append_stroke(path, Gsk.Stroke.new(1.5), _LIGHT)

    def _brush_ring(self, snapshot: Gtk.Snapshot, binding: SegmentBinding) -> None:
        """A ring at the brush size, with ＋ or −: Ctrl shows Paint out, Shift "whole disc".

        Without Shift, a dot marks the centre: the paint follows the photo's edges from it.
        """
        editing = binding.editing
        if editing is None or self._pointer is None:
            return
        x, y = self._pointer
        radius = max(2.0, editing.radius * binding.scale)
        builder = Gsk.PathBuilder.new()
        builder.add_circle(Graphene.Point().init(x, y), radius)
        path = builder.to_path()
        snapshot.append_stroke(path, Gsk.Stroke.new(3.0), _DARK)
        snapshot.append_stroke(path, Gsk.Stroke.new(1.5), _LIGHT)
        if binding.brush_edge is paint.Edge.FOLLOW:
            # The paint starts from what the centre passes over, so the centre shows.
            dot = Gsk.PathBuilder.new()
            dot.add_circle(Graphene.Point().init(x, y), 1.5)
            snapshot.append_stroke(dot.to_path(), Gsk.Stroke.new(3.0), _DARK)
            snapshot.append_fill(dot.to_path(), Gsk.FillRule.WINDING, _LIGHT)
        sign = (paint.PaintSign.OUT if binding.tool_now(self._keys) is Tool.PAINT_OUT
                else paint.PaintSign.IN)
        self._pill(snapshot, brush_badge(sign, binding.brush_edge),
                   x + radius * 0.71 + 8, y - radius * 0.71 - 8)
