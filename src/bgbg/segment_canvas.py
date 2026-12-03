"""The Segment page's Source canvas: input to SegmentBinding, and what it promises drawn.

It is an ImageView for loading, zoom, pan and the checkerboard, with its own
input handlers. A press, a drag and a release go to the binding as they
happen; the canvas never decides what a click does.

What it draws, never by colour alone:
  kept             a still, solid blue outline and a soft fill; the rest dims
  the click target marching ants, a breathing glow; the ants sweep to the next target
  a settled cut    short dots and a "−" glyph
  a cut's effect   a diagonal hatch over exactly the pixels that leave Result
  peek             hairlines around the other objects under the pointer
  suggestions      faint neutral hairlines
  Find all         a soft diagonal shimmer sweeping Source while it runs
  a find draft     its points; its box, blue marching dashes with handles; its outline,
                   marching as the old Click to select's did, "Draft"
  Split's parts    marching ants around each part, and its number in a pill: "● 1" at a
                   click, "○ 2" at the suggested rest mark, "3" on a separate piece; the
                   shimmer while the worker works them out; each changed outline tweening
                   from the part it was; a drag's line as it's made, and over a part, the
                   repaint brush's ring

Its motion is the old page's, from segment_motion: the same look and timing.

Frames stay cheap however big the photo:
  - The still layers (Cairo's scaled photo, the dim and every still outline)
    are rendered once into textures at the current zoom. They're made again
    when the scene or the zoom changes; a pan within their margin reuses them.
  - Each frame adds only what moves.
  - Masks are drawn from copies pooled down to about a screen pixel. A
    4000 x 6000 mask costs what it covers on screen, and outlines stay within
    a screen pixel of the true edge at every zoom.
"""
from __future__ import annotations

import logging
import math
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

from gi.repository import Gdk, GdkPixbuf, GLib, Graphene, Gsk, Gtk

import segment_motion as motion
import segment_paint as paint
from segment_binding import Hover, Mark, Marker, Outline, Peek, SegmentBinding, Tool
from segment_brush import DragShown
from segment_controller import Keys
from segment_document import WHOLE_PHOTO, Alpha, PointSign, Shape
from segment_geometry import HitMask
from segment_history import Status
from segment_splitting import PartKind
from segment_words import COMPACT_REST_MS, DraftPlace, brush_badge
import offmain
from viewer import ImageView, KeyRoute
from viewer import _ScanBand as ScanBand  # Result's band mask: Source shimmers on the same

_log = logging.getLogger("bgbg")

# A box find not answered yet keeps its box on screen, saying why it waits.
_BOX_LABELS = {Mark.PENDING: "Finding…", Mark.PAUSED: "Paused"}

DOUBLE_CLICK_FALLBACK_MS = 400
DOUBLE_CLICK_FALLBACK_PX = 5

TEXTURE_BUDGET = 512 * 1024 * 1024
"""Bytes of mask textures kept; the least recently drawn go first."""
OUTLINES_KEPT = 64
"""Traced outlines kept, for the targets and their morphs."""
LAYER_MARGIN = 0.5
"""A cached layer covers this much of the view's size again on each side, so a pan reuses it."""
SLOW_LAYER_MS = 16.0
"""A cached layer slower than a frame to make is stretched while a zoom is under way."""
ZOOM_REST_MS = 150
AMBIENT_FRAME_US = 30_000
"""On Cairo, the ants, the glow's breath and the shimmer redraw at most this often (about 33
a second): Cairo draws in software, for as long as the pointer rests on a target."""
"""How long after the last zoom step the stretched layers are made again, sharp."""


class _Mode(Enum):
    """What the page is doing: picking objects, or editing one's shape."""

    PICK = "pick"
    EDIT = "edit"


class _Caching(Enum):
    """Whether the still layers are cached: off for good once the renderer fails to make one."""

    ON = "on"
    BROKEN = "broken"


class _Renderer(Enum):
    GPU = "gpu"
    CAIRO = "cairo"


class Line(Enum):
    """How a still outline is drawn: each state has its own shape, never only a colour."""

    # Kept: still and solid, in the target's blue.
    KEPT = "kept"
    # Peek and suggestions: a thin line in the colour given.
    HAIRLINE = "hairline"
    # A settled cut: short dots.
    DOTS = "dots"


class Handles(Enum):
    SHOWN = "shown"
    HIDDEN = "hidden"


class Movement(Enum):
    """What the canvas's motion is now, for whoever waits for it to settle."""

    # Nothing moves: the tick has stopped.
    STILL = "still"
    # Only loops that never end on their own: the ants, the glow's breath, the shimmer.
    STEADY = "steady"
    # Something that plays out: an outline's sweep, a pop, a reveal, a ripple, a box.
    CHANGING = "changing"


class BoxDecode(Enum):
    """Whether a box's object is being found: its dashes march meanwhile."""

    IDLE = "idle"
    RUNNING = "running"


class _Button(Enum):
    UP = "up"
    DOWN = "down"


class Hand(Enum):
    """Whether a press or a pan is under way on the canvas: a toast waits for it to end."""

    FREE = "free"
    BUSY = "busy"


class _Slot(Enum):
    """The layers rendered once and reused while nothing in them changes."""

    PHOTO = "photo"          # Cairo only: the GPU scales the photo itself for free
    OVERLAY = "overlay"      # the dim, and every still outline
    REVEAL_FROM = "reveal from"   # the overlay before a refine landed, while it fades out
    GLOW = "glow"            # the target's halo, at full strength; its pulse is an opacity


DOT_PERIOD_PX = 5.0
HATCH_PERIOD_PX = 7.0
POINT_RADIUS_PX = 7.0
"""An Edit shape point's marker; the one under the pointer is drawn larger."""
POINT_SELECTED_RADIUS_PX = 9.0
MIN_RING_PX = 2.0
"""A brush's ring is never drawn smaller than this, so a tiny brush still shows."""
HANDLE_PX = 9.0
"""A box handle's side, as the old Click to select drew it."""
PILL_PAD_PX = 5.0
DRAFT_LABEL_RISE_PX = 14.0
"""A draft with no box has its label this far above its first point's marker."""

# Screen-pixel widths of each still line.
_LINE_PX = {Line.KEPT: 1.8, Line.HAIRLINE: 1.0, Line.DOTS: 2.0}

# The old Click to select's look: the target glows and breathes, kept ones are still.
GLOW_RADIUS = 20.0
"""The target's halo, in source pixels, as the old page drew it."""
_GLOW_REACH = 3
"""A blur has faded out this many radii from its edge: the halo's layer covers that far."""
_GLOW_ALPHA = (0.20, 0.18)        # its strength: a base, plus this much at the pulse's peak
_TARGET_FILL = 0.30
_SUGGESTION_FILL = 0.12
_PRESS_GLOW = (0.34, 0.24)        # pressed: a stronger base, and more at the pulse's peak
_PRESS_GLOW_RELEASED = 0.40       # just released, fading with the ripple
_RIPPLE_REACH = 0.6
"""The ripple's waves reach this share of the target's larger side."""
_KEPT_FILL = 0.18
_SOFT_TEXTURES_KEPT = 16
"""Refined edges' fill textures kept: one per kept object, for the few kept at once."""
_DIM_ALPHA = 0.55
# The old Click to select box: its line, its under-stroke, and its dashes.
_BOX_DASH_PX = (7.0, 5.0)
_BOX_LINE_PX = 1.8
_BOX_UNDER_PX = 3.4


def _rgba(r: float, g: float, b: float, a: float = 1.0) -> Gdk.RGBA:
    colour = Gdk.RGBA()
    colour.red, colour.green, colour.blue, colour.alpha = r, g, b, a
    return colour


_LIGHT = _rgba(1.0, 1.0, 1.0)
_DARK = _rgba(0.08, 0.09, 0.11)
_BLUE = _rgba(0.20, 0.52, 0.90)       # the old page's selection blue: "good", never green
_ACCENT = _rgba(0.11, 0.44, 0.82)     # markers' rings
_DIM = _rgba(0.0, 0.0, 0.0, _DIM_ALPHA)
_UNDER = _rgba(0.0, 0.0, 0.0, 0.6)
_HAIR = _rgba(1.0, 1.0, 1.0, 0.55)
_FAINT = _rgba(1.0, 1.0, 1.0, 0.22)
_HATCH = _rgba(1.0, 1.0, 1.0, 0.85)
_EDIT_TINT = _rgba(0.11, 0.44, 0.82, 0.35)
_CLEAR = _rgba(0.0, 0.0, 0.0, 0.0)


def _stop(offset: float, colour: Gdk.RGBA) -> Gsk.ColorStop:
    stop = Gsk.ColorStop()
    stop.offset = offset
    stop.color = colour
    return stop


def _stripes(first: Gdk.RGBA, second: Gdk.RGBA, share: float = 0.5) -> list[Gsk.ColorStop]:
    return [_stop(0.0, first), _stop(share, first), _stop(share, second), _stop(1.0, second)]


def level_for(scale: float, renderer: _Renderer = _Renderer.GPU) -> int:
    """How many times to halve a mask before drawing it at ``scale`` (screen px per source px).

    On the GPU, one of its pixels is at most one screen pixel. Cairo's cost
    grows with every texture pixel it reads, so there the nearest level wins:
    a pixel is within 1.4 screen pixels. 0 at or past 100 %.
    """
    if scale >= 1.0 or scale <= 0.0:
        return 0
    halvings = math.log2(1.0 / scale)
    return max(0, round(halvings) if renderer is _Renderer.CAIRO else math.floor(halvings))


class SplitWork(Enum):
    """Whether Split's worker is working out newer parts: the shimmer plays meanwhile."""

    IDLE = "idle"
    WORKING = "working"


@dataclass(frozen=True)
class PartTag:
    """A Split part's number, at its mark, or at its middle for a separate piece (source
    pixels)."""

    number: int
    point: tuple[float, float]
    kind: PartKind

    def text(self) -> str:
        glyph = {PartKind.CLICK: "● ", PartKind.REST: "○ "}.get(self.kind, "")
        return f"{glyph}{self.number}"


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
    # The soft edge Edit's strokes paint on, which its tint shows: SAM's, or a refine's at
    # Refined and Finest (``edit`` is then its pixels of at least HALF). None: ``edit``'s.
    edit_soft: Alpha | None = None
    # Refined and Finest: each kept object's soft edge, as ``kept`` lists them (None: its
    # hard pixels), which its fill follows. ``kept`` is then its pixels of at least HALF.
    kept_soft: tuple[Alpha | None, ...] = ()
    # The objects whose shape on Source isn't their hard mask, as (id, shape): their ants
    # and glow follow it.
    shapes: tuple[tuple[int, HitMask], ...] = ()
    # Split mode: its parts, in number order, their numbers, and whether the worker is
    # working out a newer set.
    parts: tuple[HitMask, ...] = ()
    part_tags: tuple[PartTag, ...] = ()
    split_work: SplitWork = SplitWork.IDLE


Region = tuple[int, int, int, int]
"""(x, y, width, height) in view space: widget pixels, with the image's centre at 0, 0."""


@dataclass(frozen=True)
class _View:
    """Where the photo is on screen this frame, and how to get there."""

    scale: float                 # widget pixels per source pixel
    origin: tuple[int, int]      # the image's centre, in whole widget pixels
    size: tuple[int, int]        # the widget's
    device: float                # device pixels per widget pixel
    turns: int                   # quarter turns clockwise
    flips: tuple[int, int]       # -1 where an axis is flipped
    image: tuple[int, int]       # the photo's size in source pixels
    renderer: _Renderer = _Renderer.GPU

    @property
    def shape(self) -> tuple[object, ...]:
        """What a cached layer depends on besides its content: everything but the pan."""
        return (self.scale, self.device, self.turns, self.flips, self.image)

    @property
    def turned(self) -> tuple[object, ...]:
        """The shape but the zoom: a layer made at another zoom can stand in, stretched."""
        return (self.device, self.turns, self.flips, self.image)

    @property
    def level(self) -> int:
        return level_for(self.scale * self.device, self.renderer)

    def into_image(self, snapshot: Gtk.Snapshot) -> None:
        """From view space into source pixels."""
        iw, ih = self.image
        snapshot.scale(self.scale, self.scale)
        if self.turns:
            snapshot.rotate(self.turns * 90)
        snapshot.scale(*self.flips)
        snapshot.translate(Graphene.Point().init(-iw / 2, -ih / 2))

    def to_view(self, x: float, y: float) -> tuple[float, float]:
        """A source pixel's place in view space."""
        iw, ih = self.image
        ux, uy = (x - iw / 2) * self.flips[0], (y - ih / 2) * self.flips[1]
        for _ in range(self.turns):
            ux, uy = -uy, ux
        return ux * self.scale, uy * self.scale

    def bounds(self, x: float, y: float, width: float, height: float) -> Region:
        """A source rectangle's box in view space, whole pixels around it."""
        corners = [self.to_view(cx, cy) for cx in (x, x + width) for cy in (y, y + height)]
        left = math.floor(min(c[0] for c in corners))
        top = math.floor(min(c[1] for c in corners))
        return (left, top, math.ceil(max(c[0] for c in corners)) - left,
                math.ceil(max(c[1] for c in corners)) - top)

    def visible(self, margin: float = 0.0) -> Region:
        """The widget in view space, grown by ``margin`` of its size on each side."""
        w, h = self.size
        grow_x, grow_y = int(w * margin), int(h * margin)
        return (-self.origin[0] - grow_x, -self.origin[1] - grow_y, w + 2 * grow_x,
                h + 2 * grow_y)


def _intersect(a: Region, b: Region) -> Region | None:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    if right <= left or bottom <= top:
        return None
    return (left, top, right - left, bottom - top)


def _overlap(a: HitMask, b: HitMask) -> int:
    """How much two masks' boxes overlap, in source pixels: 0 when they don't."""
    width = min(a.x + a.width, b.x + b.width) - max(a.x, b.x)
    height = min(a.y + a.height, b.y + b.height) - max(a.y, b.y)
    return max(0, width) * max(0, height)


def _contains(outer: Region, inner: Region) -> bool:
    return (outer[0] <= inner[0] and outer[1] <= inner[1]
            and inner[0] + inner[2] <= outer[0] + outer[2]
            and inner[1] + inner[3] <= outer[1] + outer[3])


@dataclass(frozen=True)
class _Cached:
    """A layer rendered once: what it was made from, where it covers, and its pixels."""

    key: object
    region: Region
    texture: Gdk.Texture | None
    scale: float                 # the zoom it was rendered at
    turned: tuple[object, ...]   # the view's shape but the zoom
    cost_ms: float               # how long it took to render


@dataclass(frozen=True)
class _Press:
    """A press on the click target: its ripple plays until it has decayed after the release."""

    mask: HitMask
    point: tuple[float, float]       # where it was pressed, source pixels
    t0: int                          # when, µs on the frame clock
    held_ms: float | None = None     # how long it was held; None while it is


@dataclass(frozen=True)
class _Outline:
    """A mask's traced outline at one level: its path for the ants, its ring for the morph."""

    path: Gsk.Path | None
    ring: motion.Ring | None


class SegmentCanvas(ImageView):
    """Source, for the redesigned page. ``binding`` is set by the page before input arrives."""

    def __init__(self) -> None:
        super().__init__(keys=KeyRoute.PAGE)
        # Not one of ImageView's old modes: only its loading, zoom and drawing apply.
        self._seg_mode = "pick"
        self.binding: SegmentBinding | None = None
        # The page's hooks: the badge moved or changed; a context menu; a view change.
        self.on_hover: Callable[[Hover | None, float, float], None] = lambda h, x, y: None
        self.on_menu: Callable[[float, float, tuple[float, float]], None] = lambda x, y, s: None
        self.on_view: Callable[[], None] = lambda: None
        self.on_key: Callable[[int, Gdk.ModifierType], bool] = lambda key, state: False
        self.on_released: Callable[[object], None] = lambda result: None
        # Said on the find draft in place of "Draft", such as "Waiting for the model".
        self.draft_note = ""
        # The cut's hatch the worker rendered: an A8 texture, and its box (x, y, w, h).
        self.hatch: tuple[Any, tuple[int, int, int, int]] | None = None
        self.hover_state: Hover | None = None
        self.highlight: tuple[HitMask, ...] = ()
        self.markers: tuple[Marker, ...] = ()
        self.peek_ms = 1600.0
        # Mask textures by (mask, level, ring width or 0 for the mask itself), and their bytes.
        self._textures: OrderedDict[tuple[HitMask, int, int], motion.MaskLayer] = OrderedDict()
        self._soft_textures: OrderedDict[tuple[str, Alpha], motion.MaskLayer] = OrderedDict()
        # Refined and Finest: the refine's band, where Source's shimmer plays while it runs
        # (set_scan_band), and when its edge landed (reveal_edges).
        self._band: Any = None
        self._band_gen = 0
        self._edge_reveal_t0: int | None = None
        self._reveal_from = Scene()
        # A reveal asked for before its scene came: it starts once the scene leaves this one.
        self._reveal_after: Scene | None = None
        self._texture_bytes = 0
        self._outlines: OrderedDict[tuple[HitMask, int], _Outline] = OrderedDict()
        self._layers: dict[_Slot, _Cached] = {}
        self._caching = _Caching.ON
        self._keys = Keys.PLAIN
        self._pointer: tuple[float, float] | None = None
        self._moved_at = 0
        self._rest_timer = 0
        self._peek_timer = 0
        self._peek_state = Peek.WAITING
        self._pan_from: tuple[float, float] | None = None
        self._button = _Button.UP
        self._last_release: tuple[int, float, float] | None = None
        self._box_now: tuple[float, float] | None = None

        # ---- motion, on the frame clock (see _tick) ----
        self._tick_id = 0
        self._epoch: int | None = None        # when the ants and the pulse started, µs
        self._last_frame: int | None = None
        self._scanning = False
        self._reveal_t0: int | None = None
        self._pops: dict[HitMask, int] = {}   # a kept object swelling in, from when
        self._primary: HitMask | None = None  # the target the ants are on
        self._last_ring: motion.Ring | None = None   # where the next sweep starts from
        self._morph: motion.Morph | None = None
        self._morph_t0 = 0
        self._morph_mask: HitMask | None = None
        # Outlines tweening beside the target's, several at once: Split's parts as they
        # change, and the objects one change leaves (a Split's pieces), each under the mask
        # it ends on, as (its morph, when it started).
        self._tweens: dict[HitMask, tuple[motion.Morph, int]] = {}
        self._box_decode = BoxDecode.IDLE
        self._box_travel = 0.0                # the box's own dash travel, screen px
        self._zoom_timer = 0                  # set while a zoom is under way
        self._last_drawn = 0                  # the tick's last redraw, µs
        self._press: _Press | None = None
        self._scene = Scene()
        # Cairo's photo, halved toward the screen's size: level -> (pixbuf, texture).
        self._photo_source: GdkPixbuf.Pixbuf | None = None
        self._photo_levels: dict[int, tuple[GdkPixbuf.Pixbuf, Gdk.Texture]] = {}

        self._install_input()

    @property
    def scene(self) -> Scene:
        return self._scene

    @scene.setter
    def scene(self, scene: Scene) -> None:
        """A new scene: Find all's masks reveal, a kept suggestion pops, a new find sweeps in."""
        old, self._scene = self._scene, scene
        binding = self.binding
        slot = binding.scanning() if binding is not None else None
        self.set_scanning((slot is not None and slot.status is Status.PENDING)
                          or scene.split_work is SplitWork.WORKING)
        if scene == old or not motion.animations_on():
            return
        if self._reveal_after is not None:
            self._reveal_after = None
            self._edge_reveal_t0 = self._now()
        known = set(old.suggestions) | set(old.kept)
        if any(mask not in known for mask in scene.suggestions):
            self._reveal_t0 = self._now()
        was_suggested = set(old.suggestions)
        was_kept = set(old.kept)
        gone = [mask for mask in old.kept if mask not in set(scene.kept)]
        new = [mask for mask in scene.kept if mask not in was_kept]
        born = [mask for mask in new if mask not in was_suggested]
        for mask in new:
            if mask in was_suggested:
                self._pops[mask] = self._now()
            elif len(born) > 1:
                # Several objects from one change (a Split's pieces): each tweens out of
                # the outline it came from.
                self._tween(mask, gone)
            elif mask is not self._primary and mask != self._primary:
                # A kept object whose shape changed (a cut, an edit) tweens from its old
                # outline; a new find sweeps over from the last one's.
                self._sweep(mask, max(gone, key=lambda was: _overlap(was, mask), default=None))
        if scene.parts and scene.parts != old.parts:
            # Split's parts changed: each new one tweens from the part it was, or, as the
            # mode opens, out of the object's outline.
            sources = old.parts or self._split_object()
            for part in scene.parts:
                if part not in set(old.parts):
                    self._tween(part, sources)
        self._kick()

    def _split_object(self) -> tuple[HitMask, ...]:
        """The object Split mode is open on, as its outline shows: () outside the mode."""
        binding = self.binding
        if binding is None or binding.splitting is None:
            return ()
        parent = binding.splitting.parent
        if parent not in binding.document.rows:
            return ()
        return (binding.document.hard(parent, Shape.AFTER_CUTS),)

    @property
    def hand(self) -> Hand:
        """BUSY while a press or a pan is under way; on_released or on_view follows its end."""
        if self._button is _Button.DOWN or self._pan_from is not None:
            return Hand.BUSY
        return Hand.FREE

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
        targets = self._targets()
        if targets and motion.animations_on():
            # The old page's press and hold: waves from the press, clipped to the target.
            self._press = _Press(targets[0], source, self._now())
            self._kick()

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
        if binding.splitting is not None:
            self.queue_draw()                    # the drag's line follows the pointer
        if binding.editing is None and binding.dragging_box():
            # A box drag only moves the box: no hit test, no badge, no scene.
            if self._box_now is None:
                self.hover_state = None          # what a click would have done is gone
                self.on_hover(None, 0.0, 0.0)
            self._box_now = source
            self._kick()                         # its dashes march while it's dragged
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
        press = self._press
        if press is not None and press.held_ms is None:
            self._press = replace(press, held_ms=(self._now() - press.t0) / 1000.0)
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
        self.on_view()                           # the view has come to rest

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
        self.hover_state = hover
        self._kick()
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

    def key_pressed(self, keyval: int, state: Gdk.ModifierType) -> bool:
        """A key the page hands on (SegmentPage.key_pressed); True when it took it."""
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

    def key_released(self, keyval: int, state: Gdk.ModifierType) -> bool:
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

    def release_held(self) -> None:
        """Let go of Space, a pan it began, Ctrl and Shift: their releases can't come here.

        Released on another tab, Space would stay held, and every plain drag back
        on Segment would pan instead of drawing a box.
        """
        if self._pan_from is not None:
            self._end_pan()
        self._space_down = False
        self._keys = Keys.PLAIN
        self._brush_edge(Gdk.ModifierType.NO_MODIFIER_MASK)
        self.set_cursor(None)
        if self.get_mapped():
            self.rehover()                       # the badge says what a plain click does

    # ---------- motion, on the frame clock ----------
    def _now(self) -> int:
        clock = self.get_frame_clock()
        return clock.get_frame_time() if clock is not None else GLib.get_monotonic_time()

    def set_scanning(self, on: bool) -> None:
        """Find all is running: the scan shimmer sweeps Source, as on Single's Generate."""
        if on == self._scanning:
            return
        self._scanning = on
        self._kick()
        self.queue_draw()

    def set_scan_band(self, path: str, box: tuple[int, int, int, int]) -> None:
        """A refine runs: the shimmer plays on Source along its band, as on Result. The PNG
        at ``path`` (255 where it plays) lies at ``box``; it's read off the GTK thread."""
        self._band_gen += 1
        gen = self._band_gen
        x, y, w, h = box

        def shown(band: object) -> None:
            if gen != self._band_gen or isinstance(band, Exception):
                return
            self._band = band
            self._kick()
            self.queue_draw()
        offmain.run(lambda: ScanBand.read(path, Graphene.Rect().init(x, y, w, h)), shown)

    def stop_band(self) -> None:
        """The refine ended: its shimmer stops (a band still loading never starts it)."""
        self._band_gen += 1
        if self._band is not None:
            self._band = None
            self.queue_draw()

    def reveal_edges(self, before: Scene) -> None:
        """A refine's edge landed: the kept objects' fill and lines fade over from
        ``before``'s, with Result's reveal."""
        if not motion.animations_on():
            return
        self._reveal_from = before
        if before == self._scene:
            # The pointer's geometry is worked out off the thread: it starts with the scene.
            self._reveal_after = before
            return
        self._edge_reveal_t0 = self._now()
        self._kick()
        self.queue_draw()

    def set_box_decode(self, state: BoxDecode) -> None:
        """Whether a box's object is being found: its dashes march meanwhile."""
        if state is self._box_decode:
            return
        self._box_decode = state
        self._kick()
        self.queue_draw()

    def queue_box_redraw(self) -> None:
        """Redraw for a box that moved: only the moving layers are drawn again."""
        self.queue_draw()

    def _box_marching(self) -> bool:
        return self._box_decode is BoxDecode.RUNNING or self._box_now is not None

    def _animating(self) -> bool:
        """Whether anything moves: the tick stops once this is false, so an idle canvas sleeps."""
        if not motion.animations_on() or self.pixbuf is None or not self.get_mapped():
            return False
        binding = self.binding
        draft = binding.find_draft if binding is not None else None
        return bool(self._targets() or self._morph is not None or self._tweens or self._pops
                    or self._reveal_t0 is not None or self._scanning or self._box_marching()
                    or self._band is not None or self._edge_reveal_t0 is not None
                    or self._press is not None or (draft is not None and draft.outline))

    def _kick(self) -> None:
        """Start the tick if something now moves; it stops itself when nothing does."""
        if not self._tick_id and self._animating():
            self._last_frame = None
            self._tick_id = self.add_tick_callback(self._tick)

    def _tick(self, widget: Gtk.Widget, clock: Gdk.FrameClock) -> bool:
        now = clock.get_frame_time()
        if self._epoch is None:
            self._epoch = now
        if self._box_marching() and self._last_frame is not None:
            # Its own travel, so the box's dashes pick up where they stopped.
            self._box_travel += (now - self._last_frame) / 1e6 * motion.ANT_SPEED_PX
        self._last_frame = now
        ended = self._retire(now)
        if ended or not self._capped() or now - self._last_drawn >= AMBIENT_FRAME_US:
            self._last_drawn = now
            self.queue_draw()
        if self._animating():
            return GLib.SOURCE_CONTINUE
        self._tick_id = 0
        return GLib.SOURCE_REMOVE

    def movement(self) -> Movement:
        """What moves now: nothing, only steady loops, or something that plays out."""
        if not self._animating():
            return Movement.STILL
        if self._morph is not None or self._tweens or self._pops \
                or self._reveal_t0 is not None or self._edge_reveal_t0 is not None \
                or self._box_marching() or self._press is not None:
            return Movement.CHANGING
        return Movement.STEADY

    def _capped(self) -> bool:
        """Whether this frame may be skipped: on Cairo, while only slow, steady motion runs.

        Cairo draws in software, so there the ants, the glow's breath and the
        shimmer redraw about 33 times a second. A morph, pop, reveal or box
        moves at the display's rate, as everything does on the GPU.
        """
        if self._renderer()[1] is not _Renderer.CAIRO:
            return False
        return self.movement() is not Movement.CHANGING

    def _retire(self, now: int) -> bool:
        """Drop the animations that have played out; whether any did, so their end is drawn."""
        ended = False
        if self._morph is not None and (now - self._morph_t0) / 1000.0 >= motion.MORPH_MS:
            self._morph = None
            self._morph_mask = None
            ended = True
        for mask in [m for m, (_, t0) in self._tweens.items()
                     if (now - t0) / 1000.0 >= motion.MORPH_MS]:
            del self._tweens[mask]
            ended = True
        if self._reveal_t0 is not None and \
                motion.reveal_level((now - self._reveal_t0) / 1000.0) >= 1.0:
            self._reveal_t0 = None
            ended = True
        if self._edge_reveal_t0 is not None and \
                motion.reveal_level((now - self._edge_reveal_t0) / 1000.0) >= 1.0:
            self._edge_reveal_t0 = None
            ended = True
        for mask in [m for m, t0 in self._pops.items() if (now - t0) / 1000.0 >= motion.POP_MS]:
            del self._pops[mask]
            ended = True
        press = self._press
        if press is not None and motion.ripple_over((now - press.t0) / 1000.0, press.held_ms):
            self._press = None
            ended = True
        return ended

    def _elapsed_s(self) -> float:
        return 0.0 if self._epoch is None else (self._now() - self._epoch) / 1e6

    def _ant_travel(self) -> float:
        return self._elapsed_s() * motion.ANT_SPEED_PX if motion.animations_on() else 0.0

    def _pulse_level(self) -> float:
        return motion.pulse(self._elapsed_s()) if motion.animations_on() else 0.5

    def _follow(self, primary: HitMask | None, level: int) -> None:
        """The target changed: its outline tweens over from the last one's."""
        if primary is self._primary or primary == self._primary:
            return
        old, self._primary = self._primary, primary
        if primary is not None and (primary in self._tweens or (
                self._morph is not None and primary == self._morph_mask)):
            return                            # already sweeping in
        start = self._outline(old, level).ring if old is not None else None
        end = self._outline(primary, level).ring if primary is not None else None
        if primary is not None and end is not None:
            self._last_ring = end
        if not motion.animations_on() or (start is None and end is None):
            self._morph = None
            return
        self._morph = motion.Morph(start, end, _BLUE, _BLUE)
        self._morph_t0 = self._now()
        self._morph_mask = primary
        self._kick()

    def _sweep(self, mask: HitMask, was: HitMask | None = None) -> None:
        """A kept outline sweeps in: from ``was``, its shape before, if it overlaps;
        else from the last outline shown, or out of its centre."""
        view = self._view()
        level = view.level if view is not None else 0
        end = self._outline(mask, level).ring
        if end is None:
            return
        start = self._last_ring
        if was is not None and _overlap(was, mask):
            start = self._outline(was, level).ring
        self._morph = motion.Morph(start, end, _BLUE, _BLUE)
        self._morph_t0 = self._now()
        self._morph_mask = mask
        self._last_ring = end

    def _tween(self, mask: HitMask, sources: Sequence[HitMask]) -> None:
        """An outline tweening in beside the target's: from the source it overlaps most,
        else out of its centre."""
        view = self._view()
        level = view.level if view is not None else 0
        end = self._outline(mask, level).ring
        if end is None:
            return
        was = max(sources, key=lambda source: _overlap(source, mask), default=None)
        start = None
        if was is not None and _overlap(was, mask):
            start = self._outline(was, level).ring
        self._tweens[mask] = (motion.Morph(start, end, _BLUE, _BLUE), self._now())
        self._last_ring = end

    def _tween_frames(self) -> dict[HitMask, tuple[motion.Ring, Gdk.RGBA]]:
        """Each tween's ring and colour now, under the mask it ends on."""
        frames = {}
        for mask, (morph, t0) in self._tweens.items():
            p = (self._now() - t0) / 1000.0 / motion.MORPH_MS
            frame = morph.at(motion.ease_out(min(1.0, max(0.0, p))))
            if p < 1.0 and frame is not None:
                frames[mask] = frame
        return frames

    # ---------- masks, at about a screen pixel ----------
    def _mask_layer(self, mask: HitMask, level: int) -> motion.MaskLayer | None:
        """A mask's A8 texture pooled down ``level`` times, and its rect in source pixels.

        Made once and kept while it's drawn; the least recently drawn go first.
        """
        return self._texture_layer((mask, level, 0), level,
                                   lambda: paint.pooled(mask, level))

    def _ring_layer(self, mask: HitMask, level: int, reach: int) -> motion.MaskLayer | None:
        """The pixels ``reach`` around a mask pooled down ``level`` times: its outline's texture."""
        return self._texture_layer((mask, level, reach), level,
                                   lambda: paint.ring(paint.pooled(mask, level), reach))

    def _texture_layer(self, key: tuple[HitMask, int, int], level: int,
                       make: Callable[[], HitMask]) -> motion.MaskLayer | None:
        layer = self._textures.pop(key, None)
        if layer is None:
            small = make()
            if not small.width or not small.height:
                return None
            data = GLib.Bytes.new(paint.expand(small))
            texture = Gdk.MemoryTexture.new(small.width, small.height, Gdk.MemoryFormat.A8,
                                            data, small.width)
            step = 1 << level
            layer = motion.MaskLayer(texture, Graphene.Rect().init(
                small.x * step, small.y * step, small.width * step, small.height * step))
            self._texture_bytes += small.width * small.height
            while self._texture_bytes > TEXTURE_BUDGET and self._textures:
                _, old = self._textures.popitem(last=False)
                self._texture_bytes -= old.texture.get_width() * old.texture.get_height()
        self._textures[key] = layer   # newest last
        return layer

    def _outline(self, mask: HitMask, level: int) -> _Outline:
        """A mask's outline traced at ``level``: a path for the ants, a ring for the morph."""
        key = (mask, level)
        found = self._outlines.pop(key, None)
        if found is None:
            step = 1 << level
            loops = [[(x * step, y * step) for x, y in loop]
                     for loop in paint.contours(paint.pooled(mask, level))]
            found = _Outline(motion.path_from_contours(loops), motion.ring_of(loops))
            while len(self._outlines) >= OUTLINES_KEPT:
                self._outlines.popitem(last=False)
        self._outlines[key] = found
        return found

    def forget_textures(self) -> None:
        self._textures.clear()
        self._soft_textures.clear()
        self.stop_band()
        self._edge_reveal_t0 = None
        self._reveal_after = None
        self._texture_bytes = 0
        self._outlines.clear()
        self._layers.clear()
        self._primary = None
        self._last_ring = None
        self._morph = None
        self._tweens.clear()
        self._pops.clear()

    # ---------- the view, and the layers cached for it ----------
    def _renderer(self) -> tuple[Gsk.Renderer | None, _Renderer]:
        native = self.get_native()
        renderer = native.get_renderer() if native is not None else None
        kind = _Renderer.CAIRO if isinstance(renderer, Gsk.CairoRenderer) else _Renderer.GPU
        return renderer, kind

    def _device_scale(self) -> float:
        native = self.get_native()
        surface = native.get_surface() if native is not None else None
        if surface is not None and hasattr(surface, "get_scale"):
            return float(surface.get_scale())
        return float(self.get_scale_factor())

    def _view(self) -> _View | None:
        if self.pixbuf is None:
            return None
        w, h = self.get_width(), self.get_height()
        ew, eh = self._effective_size()
        if not ew or not eh or w <= 0 or h <= 0:
            return None                  # unallocated: the scale would be 0
        scale = min(w / ew, h / eh) * self.zoom
        return _View(scale=scale, origin=(round(w / 2 + self.ox), round(h / 2 + self.oy)),
                     size=(w, h), device=self._device_scale(), turns=self.rot % 4,
                     flips=(-1 if self.fh else 1, -1 if self.fv else 1),
                     image=(self.pixbuf.get_width(), self.pixbuf.get_height()),
                     renderer=self._renderer()[1])

    def _zoom_at(self, factor: float, cx: float, cy: float) -> None:
        """Zoom; slow layers stretch meanwhile, and are made again once the zoom rests."""
        super()._zoom_at(factor, cx, cy)
        if self._zoom_timer:
            GLib.source_remove(self._zoom_timer)
        self._zoom_timer = GLib.timeout_add(ZOOM_REST_MS, self._zoom_rested)

    @property
    def _zooming(self) -> bool:
        return bool(self._zoom_timer)

    def _zoom_rested(self) -> bool:
        self._zoom_timer = 0
        self.queue_draw()
        return GLib.SOURCE_REMOVE

    def _layer(self, slot: _Slot, key: object, view: _View, extent: Region,
               build: Callable[[Gtk.Snapshot], None]) -> _Cached | None:
        """``slot``'s texture over ``extent`` (view space), made by ``build`` in source pixels.

        Reused while its key and the view's zoom hold and it still covers what's
        on screen; otherwise rendered again, over the view and a margin around it.
        """
        renderer, _ = self._renderer()
        needed = _intersect(extent, view.visible())
        if renderer is None or needed is None or self._caching is _Caching.BROKEN:
            return None
        full_key = (key, view.shape)
        cached = self._layers.get(slot)
        if cached is not None and cached.key == full_key and _contains(cached.region, needed):
            return cached
        if cached is not None and cached.cost_ms > SLOW_LAYER_MS and self._zooming \
                and cached.turned == view.turned and cached.key[0] == key:
            # Mid-zoom, a slow layer is stretched; it's made again once the zoom rests.
            return cached
        started = GLib.get_monotonic_time()
        region = _intersect(extent, view.visible(LAYER_MARGIN)) or needed
        snapshot = Gtk.Snapshot()
        snapshot.scale(view.device, view.device)
        snapshot.translate(Graphene.Point().init(-region[0], -region[1]))
        view.into_image(snapshot)
        build(snapshot)
        node = snapshot.to_node()
        if node is None:
            return None                       # nothing to draw
        try:
            texture = renderer.render_texture(node, Graphene.Rect().init(
                0, 0, math.ceil(region[2] * view.device), math.ceil(region[3] * view.device)))
        except (GLib.Error, TypeError) as error:
            texture = None
            _log.warning("can't cache the Segment canvas's layers (%s): drawing them every "
                         "frame instead", error)
        if texture is None:
            self._caching = _Caching.BROKEN
            self._layers.clear()
            return None
        cached = _Cached(full_key, region, texture, view.scale, view.turned,
                         (GLib.get_monotonic_time() - started) / 1000.0)
        self._layers[slot] = cached
        return cached

    def _append_layer(self, snapshot: Gtk.Snapshot, view: _View, cached: _Cached | None,
                      build: Callable[[Gtk.Snapshot], None]) -> None:
        """A cached layer, in place; without one (off screen, empty, or caching broken),
        what it would hold, drawn directly."""
        if cached is None or cached.texture is None:
            if self._caching is _Caching.BROKEN:
                self._in_image(snapshot, view, build)
            return
        x, y, _, _ = cached.region
        texture = cached.texture
        stretch = view.scale / cached.scale        # 1 but mid-zoom
        snapshot.append_texture(texture, Graphene.Rect().init(
            view.origin[0] + x * stretch, view.origin[1] + y * stretch,
            texture.get_width() / view.device * stretch,
            texture.get_height() / view.device * stretch))

    def _image_extent(self, view: _View) -> Region:
        iw, ih = view.image
        return view.bounds(0, 0, iw, ih)

    # ---------- drawing ----------
    def do_snapshot(self, snapshot: Gtk.Snapshot) -> None:
        w, h = self.get_width(), self.get_height()
        self._snapshot_checker(snapshot, w, h)
        photo = self._get_texture()
        view = self._view()
        if photo is None or view is None:
            return
        iw, ih = view.image
        rect = Graphene.Rect().init(0, 0, iw, ih)
        _, kind = self._renderer()
        if kind is _Renderer.CAIRO:
            # Cairo scales in software: 0.2-0.4 s for a 24 MP photo, so it's
            # scaled once a zoom, from a copy halved down near the screen's size.
            # Less than 2x from there, a linear filter looks the same as a
            # trilinear one, which Cairo makes far slower.
            small = self._photo_at(view.level)

            def scaled(s: Gtk.Snapshot) -> None:
                s.append_scaled_texture(small, Gsk.ScalingFilter.LINEAR, rect)

            self._append_layer(snapshot, view, self._layer(
                _Slot.PHOTO, self.pixbuf, view, self._image_extent(view), scaled), scaled)
        else:
            self._in_image(snapshot, view, lambda s: s.append_scaled_texture(
                photo, Gsk.ScalingFilter.TRILINEAR, rect))
        binding = self.binding
        if binding is not None:
            binding.scale = view.scale
            targets = self._targets()
            self._follow(targets[0] if targets else None, view.level)
            self._snapshot_overlay(snapshot, view)
            if self._scanning and motion.animations_on():
                self._in_image(snapshot, view, lambda s: motion.append_shimmer(
                    s, rect, motion.scan_phase(self._elapsed_s())))
            elif self._band is not None and motion.animations_on():
                self._in_image(snapshot, view, lambda s: self._band_shimmer(s, view, rect))
            if targets:
                self._glow(snapshot, view, targets[0])
            self._in_image(snapshot, view, lambda s: self._snapshot_live(s, view, targets))
            self._snapshot_tag(snapshot, w, h)
        if self.on_paint:
            self.on_paint(int(round(view.scale * 100)))

    def _band_shimmer(self, snapshot: Gtk.Snapshot, view: _View, rect: Graphene.Rect) -> None:
        """The shimmer, only where the refine's band lies: from its mask at the zoom's own
        level, as Result draws it, so a large band costs no frame rate."""
        band = self._band
        level = ScanBand.level_of(view.scale * view.device)
        texture = band.levels.get(level)
        if texture is None and level not in band.making:
            band.making.add(level)
            gen = self._band_gen

            def made(scaled: object) -> None:
                band.making.discard(level)
                if isinstance(scaled, Exception):
                    return
                band.levels[level] = scaled
                if gen == self._band_gen:
                    self.queue_draw()
            offmain.run(lambda: band.scaled(level), made)
        snapshot.push_mask(Gsk.MaskMode.LUMINANCE)
        snapshot.append_texture(texture or band.nearest(level), band.rect)
        snapshot.pop()
        motion.append_shimmer(snapshot, rect, motion.scan_phase(self._elapsed_s()),
                              bounds=band.rect)
        snapshot.pop()

    def _photo_at(self, level: int) -> Gdk.Texture:
        """The photo halved ``level`` times, each halving made once from the one before."""
        if self._photo_source is not self.pixbuf:
            self._photo_source = self.pixbuf
            self._photo_levels = {}
        if level <= 0 or self.pixbuf is None:
            return self._get_texture()
        found = self._photo_levels.get(level)
        if found is None:
            larger = self._photo_pixbuf(level - 1)
            pixbuf = larger.scale_simple(max(1, larger.get_width() // 2),
                                         max(1, larger.get_height() // 2),
                                         GdkPixbuf.InterpType.BILINEAR)
            found = (pixbuf, Gdk.Texture.new_for_pixbuf(pixbuf))
            self._photo_levels[level] = found
        return found[1]

    def _photo_pixbuf(self, level: int) -> GdkPixbuf.Pixbuf:
        if level <= 0:
            return self.pixbuf
        self._photo_at(level)
        return self._photo_levels[level][0]

    def _in_image(self, snapshot: Gtk.Snapshot, view: _View,
                  draw: Callable[[Gtk.Snapshot], None]) -> None:
        snapshot.save()
        try:
            snapshot.translate(Graphene.Point().init(*view.origin))
            view.into_image(snapshot)
            draw(snapshot)
        finally:
            snapshot.restore()

    def _snapshot_overlay(self, snapshot: Gtk.Snapshot, view: _View) -> None:
        """The still layers: the dim and every still outline, cached at this zoom."""
        binding = self.binding
        if binding is None:
            return
        scene = self.scene
        level = view.level
        mode = _Mode.EDIT if binding.editing is not None else _Mode.PICK
        popping = frozenset(self._pops)

        def build(s: Gtk.Snapshot) -> None:
            self._draw_still(s, scene, view, level, mode, popping)

        if not (scene.kept or scene.cuts or scene.suggestions or scene.kept_union):
            return
        cached = self._layer(_Slot.OVERLAY, (scene, mode, popping), view,
                             self._image_extent(view), build)
        if self._reveal_t0 is None and self._edge_reveal_t0 is not None:
            # A refine's edge landed: the overlay before cross-fades into the new one, as
            # Result's picture does. A cross-fade mixes the two, so their dims never stack
            # into a flash, darker or lighter.
            before = self._reveal_from

            def build_before(s: Gtk.Snapshot) -> None:
                self._draw_still(s, before, view, level, mode, popping)
            reveal = motion.reveal_level((self._now() - self._edge_reveal_t0) / 1000.0)
            snapshot.push_cross_fade(min(1.0, max(0.0, reveal)))
            self._append_layer(snapshot, view, self._layer(
                _Slot.REVEAL_FROM, (before, mode, popping), view, self._image_extent(view),
                build_before), build_before)
            snapshot.pop()
            self._append_layer(snapshot, view, cached, build)
            snapshot.pop()
            return
        if self._reveal_t0 is None:
            self._append_layer(snapshot, view, cached, build)
            return
        # Find all's masks fade and scale in, as the old page's did.
        reveal = motion.reveal_level((self._now() - self._reveal_t0) / 1000.0)
        snapshot.push_opacity(max(0.0, reveal))
        snapshot.save()
        grow = motion.reveal_scale(reveal)
        snapshot.translate(Graphene.Point().init(*view.origin))
        snapshot.scale(grow, grow)
        snapshot.translate(Graphene.Point().init(-view.origin[0], -view.origin[1]))
        self._append_layer(snapshot, view, cached, build)
        snapshot.restore()
        snapshot.pop()

    def _draw_still(self, snapshot: Gtk.Snapshot, scene: Scene, view: _View, level: int,
                    mode: _Mode, popping: frozenset[HitMask]) -> None:
        iw, ih = view.image
        rect = Graphene.Rect().init(0, 0, iw, ih)
        if scene.kept_union is not None and scene.kept_union.area:
            self._dim_outside(snapshot, scene.kept_union, rect, level)
        if mode is _Mode.EDIT:
            return
        for mask in scene.suggestions:
            # The old page's faint tint in each object's own colour, under the neutral
            # hairline that says what it is: the colour only tells objects apart.
            layer = self._mask_layer(mask, level)
            if layer is not None:
                motion.append_tint(snapshot, layer, motion.object_colour(*paint.centre(mask)),
                                   _SUGGESTION_FILL)
            self._ring(snapshot, mask, view.scale, level, Line.HAIRLINE, _FAINT)
        soft = scene.kept_soft or (None,) * len(scene.kept)
        for mask, edge in zip(scene.kept, soft, strict=True):
            if mask not in popping:
                self._draw_kept(snapshot, mask, view.scale, level, edge)
        for mask in scene.cuts:
            self._ring(snapshot, mask, view.scale, level, Line.DOTS)

    def _draw_kept(self, snapshot: Gtk.Snapshot, mask: HitMask, scale: float, level: int,
                   soft: Alpha | None = None) -> None:
        """A kept object, as the old Click to select drew one: a soft fill and a still line.
        With a refined edge, the fill follows it, so faint strands read faint."""
        layer = self._soft_layer(soft) if soft is not None else self._mask_layer(mask, level)
        if layer is not None:
            motion.append_tint(snapshot, layer, _BLUE, _KEPT_FILL)
        if mask.area:
            self._ring(snapshot, mask, scale, level, Line.KEPT, _BLUE)

    def _soft_layer(self, alpha: Alpha) -> motion.MaskLayer | None:
        """A soft edge's A8 texture at full size, and its rect in source pixels: made once
        and kept while it's drawn, as _mask_layer's are."""
        key = ("soft", alpha)
        layer = self._soft_textures.pop(key, None)
        if layer is None:
            if not alpha.width or not alpha.height:
                return None
            texture = Gdk.MemoryTexture.new(alpha.width, alpha.height, Gdk.MemoryFormat.A8,
                                            GLib.Bytes.new(alpha.pixels), alpha.width)
            layer = motion.MaskLayer(texture, Graphene.Rect().init(
                alpha.x, alpha.y, alpha.width, alpha.height))
        self._soft_textures[key] = layer
        while len(self._soft_textures) > _SOFT_TEXTURES_KEPT:
            self._soft_textures.popitem(last=False)
        return layer

    def _targets(self) -> list[HitMask]:
        """What a click acts on, the primary target first: these get the ants."""
        binding = self.binding
        if binding is None:
            return []
        scene = self.scene
        if binding.editing is not None:
            return [scene.edit] if scene.edit is not None and scene.edit.area else []
        if binding.splitting is not None:
            return [part for part in scene.parts if part.area]
        out: list[HitMask] = []
        hover = self.hover_state
        document = binding.document
        # A refined object's ants follow its refined edge (Scene.shapes).
        shapes = dict(scene.shapes)
        if hover is not None:
            for ident in hover.target:
                if ident != WHOLE_PHOTO and ident in document.rows:
                    shape = shapes.get(ident)
                    out.append(shape if shape is not None
                               else document.hard(ident, Shape.AFTER_CUTS))
        out.extend(self.highlight)
        if scene.choice is not None:
            out.append(scene.choice)
        unique: list[HitMask] = []
        for mask in out:
            if mask.area and all(mask is not seen and mask != seen for seen in unique):
                unique.append(mask)
        return unique

    def _snapshot_live(self, snapshot: Gtk.Snapshot, view: _View,
                       targets: list[HitMask]) -> None:
        """Everything that moves or follows the pointer, in source pixels, every frame."""
        binding = self.binding
        if binding is None:
            return
        scale, level = view.scale, view.level
        if binding.editing is not None:
            self._snapshot_editing(snapshot, view, targets)
            return
        now = self._now()
        for mask, t0 in self._pops.items():
            self._popping(snapshot, mask, scale, level, motion.pop_scale((now - t0) / 1000.0))
        hover = self.hover_state
        if hover is not None:
            document = binding.document
            for ident in hover.peek:
                if ident in document.geometry.masks:
                    self._ring(snapshot, document.hard(ident, Shape.AFTER_CUTS), scale, level,
                               Line.HAIRLINE, _HAIR)
            if self.hatch is not None:
                self._hatch(snapshot, *self.hatch, scale)
        self._snapshot_targets(snapshot, view, targets)
        self._snapshot_press(snapshot, view)
        draft = binding.find_draft
        if draft is not None and draft.outline:
            self._draft_outline(snapshot, draft.outline, scale)

    def _snapshot_targets(self, snapshot: Gtk.Snapshot, view: _View,
                          targets: list[HitMask]) -> None:
        """The click target, as the old page's: a breathing glow, a fill and marching ants."""
        scale, level = view.scale, view.level
        travel = self._ant_travel()
        for mask in targets:
            layer = self._mask_layer(mask, level)
            if layer is not None:
                motion.append_tint(snapshot, layer, _BLUE, _TARGET_FILL)
        morphing = self._morph_frame()
        tweening = self._tween_frames()
        for index, mask in enumerate(targets):
            if index == 0 and morphing is not None and mask == self._morph_mask:
                continue                      # the sweep draws its ants
            if mask in tweening:
                continue                      # so does a tween
            motion.append_ants(snapshot, self._outline(mask, level).path, _BLUE, scale, travel)
        if morphing is not None:
            ring, colour = morphing
            motion.append_ants(snapshot, motion.ring_path(ring), colour, scale, travel)
        for ring, colour in tweening.values():
            motion.append_ants(snapshot, motion.ring_path(ring), colour, scale, travel)

    def _snapshot_press(self, snapshot: Gtk.Snapshot, view: _View) -> None:
        """The press "swizzle": the target dips a little, glows harder, and waves spread
        from the press inside it; after the release it springs back and fades."""
        press = self._press
        if press is None:
            return
        level = view.level
        layer = self._mask_layer(press.mask, level)
        if layer is None:
            return
        frame = motion.ripple((self._now() - press.t0) / 1000.0, press.held_ms)
        mask = press.mask
        cx, cy = paint.centre(mask)
        snapshot.save()
        snapshot.translate(Graphene.Point().init(cx, cy))
        snapshot.scale(frame.scale, frame.scale)
        snapshot.translate(Graphene.Point().init(-cx, -cy))
        motion.append_tint(snapshot, layer, _BLUE, _TARGET_FILL * frame.fade)
        motion.append_ants(snapshot, self._outline(mask, level).path,
                           motion.with_alpha(_BLUE, frame.fade), view.scale, self._ant_travel())
        snapshot.push_mask(Gsk.MaskMode.ALPHA)
        snapshot.append_texture(layer.texture, layer.rect)
        snapshot.pop()
        motion.append_waves(snapshot, frame.waves, press.point,
                            _RIPPLE_REACH * max(mask.width, mask.height, 8), view.scale)
        snapshot.pop()
        snapshot.restore()

    def _glow_alpha(self, mask: HitMask) -> float:
        """The halo's strength: breathing, and stronger while the target is pressed."""
        pulse = self._pulse_level()
        alpha = _GLOW_ALPHA[0] + _GLOW_ALPHA[1] * pulse
        press = self._press
        if press is None or not (press.mask is mask or press.mask == mask):
            return alpha
        if press.held_ms is None:
            return _PRESS_GLOW[0] + _PRESS_GLOW[1] * pulse
        fade = motion.ripple((self._now() - press.t0) / 1000.0, press.held_ms).fade
        return max(alpha, _PRESS_GLOW_RELEASED * fade)

    def _morph_frame(self) -> tuple[motion.Ring, Gdk.RGBA] | None:
        morph = self._morph
        if morph is None:
            return None
        p = (self._now() - self._morph_t0) / 1000.0 / motion.MORPH_MS
        if p >= 1.0:
            return None
        return morph.at(motion.ease_out(max(0.0, p)))

    def _glow(self, snapshot: Gtk.Snapshot, view: _View, mask: HitMask) -> None:
        """The target's halo, breathing by its opacity.

        The GPU blurs it every frame for less than reading a cached copy back
        costs on each new target (10-20 ms). Cairo blurs in software, so it
        renders the halo once a target, at full strength.
        """
        level = view.level
        layer = self._mask_layer(mask, level)
        if layer is None:
            return
        if view.renderer is _Renderer.GPU:
            self._in_image(snapshot, view, lambda s: motion.append_glow(
                s, layer, _BLUE, self._glow_alpha(mask), GLOW_RADIUS))
            return
        reach = GLOW_RADIUS * _GLOW_REACH
        extent = view.bounds(mask.x - reach, mask.y - reach, mask.width + 2 * reach,
                             mask.height + 2 * reach)

        def build(s: Gtk.Snapshot) -> None:
            motion.append_glow(s, layer, _BLUE, 1.0, GLOW_RADIUS)

        cached = self._layer(_Slot.GLOW, mask, view, extent, build)
        snapshot.push_opacity(self._glow_alpha(mask))
        self._append_layer(snapshot, view, cached, build)
        snapshot.pop()

    def _popping(self, snapshot: Gtk.Snapshot, mask: HitMask, scale: float, level: int,
             grow: float) -> None:
        """A newly kept object swells a little and settles, as the old page's "pop"."""
        cx, cy = paint.centre(mask)
        snapshot.save()
        snapshot.translate(Graphene.Point().init(cx, cy))
        snapshot.scale(grow, grow)
        snapshot.translate(Graphene.Point().init(-cx, -cy))
        self._draw_kept(snapshot, mask, scale, level)
        snapshot.restore()

    def _snapshot_editing(self, snapshot: Gtk.Snapshot, view: _View,
                          targets: list[HitMask]) -> None:
        binding = self.binding
        if binding is None:
            return
        scene = self.scene
        if scene.edit is not None:
            # The soft edge being painted on, so a faint strand reads faint here too.
            layer = (self._soft_layer(scene.edit_soft) if scene.edit_soft is not None
                     else self._mask_layer(scene.edit, view.level))
            if layer is not None:
                motion.append_tint(snapshot, layer, _EDIT_TINT, 1.0)
        self._snapshot_targets(snapshot, view, targets)
        shown = binding.stroke_shown()
        if shown is not None:
            sign, masks = shown
            self._stroke_tint(snapshot, view, masks,
                              _EDIT_TINT if sign is paint.PaintSign.IN else _DIM)

    def _stroke_tint(self, snapshot: Gtk.Snapshot, view: _View, shown: DragShown,
                     colour: Gdk.RGBA) -> None:
        """The stroke being dragged, tinted once over all its masks together.

        Its masks are hard (fully in or out), so drawn into one mask they
        make their union: the hard mask the release paints. The kept ones
        change only when the worker answers, so their textures are kept, as
        the scene's are; the moving ones are new every frame: drawn, never kept.
        """
        layers = [layer for layer in (self._mask_layer(mask, view.level) for mask in shown.kept)
                  if layer is not None]
        for mask in shown.moving:
            texture = Gdk.MemoryTexture.new(mask.width, mask.height, Gdk.MemoryFormat.A8,
                                            GLib.Bytes.new(paint.expand(mask)), mask.width)
            layers.append(motion.MaskLayer(texture, self._bounds(mask)))
        if not layers:
            return
        bounds = layers[0].rect
        snapshot.push_mask(Gsk.MaskMode.ALPHA)
        for layer in layers:
            snapshot.append_texture(layer.texture, layer.rect)
            bounds = bounds.union(layer.rect)
        snapshot.pop()
        snapshot.append_color(colour, bounds)
        snapshot.pop()

    def _bounds(self, mask: HitMask, grow: float = 0.0) -> Graphene.Rect:
        return Graphene.Rect().init(mask.x - grow, mask.y - grow, mask.width + 2 * grow,
                                    mask.height + 2 * grow)

    def _dim_outside(self, snapshot: Gtk.Snapshot, kept: HitMask, rect: Graphene.Rect,
                     level: int) -> None:
        layer = self._mask_layer(kept, level)
        if layer is None:
            return
        snapshot.push_mask(Gsk.MaskMode.INVERTED_ALPHA)
        snapshot.append_texture(layer.texture, layer.rect)
        snapshot.pop()
        snapshot.append_color(_DIM, rect)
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

    def _ring(self, snapshot: Gtk.Snapshot, mask: HitMask, scale: float, level: int, line: Line,
              colour: Gdk.RGBA = _LIGHT) -> None:
        """A still outline just outside a mask's pixels, never over them, in ``line``'s style."""
        # The line's width in the pooled mask's pixels: at least one.
        texel = scale * (1 << level)
        layer = self._ring_layer(mask, level, max(1, round(_LINE_PX[line] / texel)))
        if layer is None:
            return
        bounds = layer.rect
        snapshot.push_mask(Gsk.MaskMode.ALPHA)
        snapshot.append_texture(layer.texture, bounds)
        snapshot.pop()
        if line is Line.DOTS:
            period = DOT_PERIOD_PX / scale
            start = Graphene.Point().init(mask.x, mask.y)
            end = Graphene.Point().init(mask.x + period, mask.y + period)
            # White dots with clear gaps between.
            snapshot.append_repeating_linear_gradient(bounds, start, end,
                                                      _stripes(_LIGHT, _CLEAR, 0.45))
        else:
            snapshot.append_color(colour, bounds)
        snapshot.pop()

    # ---------- drawing, in widget pixels ----------
    def _snapshot_tag(self, snapshot: Gtk.Snapshot, w: int, h: int) -> None:
        binding = self.binding
        if binding is None or self.pixbuf is None:
            return
        if binding.splitting is not None:
            for tag in self.scene.part_tags:
                at = self.image_to_widget(*tag.point)
                if at is not None:
                    self._pill(snapshot, tag.text(), at[0], at[1],
                               ring=_ACCENT if tag.kind is PartKind.CLICK else None)
            self._split_line(snapshot, binding.split_drag_points())
            pointer = self._pointer
            source = self.widget_to_image(*pointer) if pointer is not None else None
            radius = binding.split_brush(source)
            if pointer is not None and radius is not None:
                # A drag from here repaints: the ring is its brush, as Edit shape's.
                self._ring_at(snapshot, pointer, max(MIN_RING_PX, radius * binding.scale))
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

    @staticmethod
    def _ring_at(snapshot: Gtk.Snapshot, at: tuple[float, float], radius: float) -> None:
        """A brush's ring, light with a dark rim, in widget pixels."""
        builder = Gsk.PathBuilder.new()
        builder.add_circle(Graphene.Point().init(*at), radius)
        path = builder.to_path()
        snapshot.append_stroke(path, Gsk.Stroke.new(3.0), _DARK)
        snapshot.append_stroke(path, Gsk.Stroke.new(1.5), _LIGHT)

    def _split_line(self, snapshot: Gtk.Snapshot, points: tuple[tuple[float, float], ...]) -> None:
        """A Split drag as it's made: a light line with a dark rim, in widget pixels."""
        shown = [at for at in (self.image_to_widget(x, y) for x, y in points) if at is not None]
        if len(shown) < 2:
            return
        builder = Gsk.PathBuilder.new()
        builder.move_to(*shown[0])
        for x, y in shown[1:]:
            builder.line_to(x, y)
        path = builder.to_path()
        for width, colour in ((4.0, _DARK), (2.0, _LIGHT)):
            stroke = Gsk.Stroke.new(width)
            stroke.set_line_cap(Gsk.LineCap.ROUND)
            stroke.set_line_join(Gsk.LineJoin.ROUND)
            snapshot.append_stroke(path, stroke, colour)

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

    def _draw_box_draft(self, snapshot: Gtk.Snapshot) -> None:
        """The find draft waiting for Keep, or a box being dragged, in widget pixels.

        Its label, Draft (or ``draft_note``, such as "Waiting for the model");
        its ＋ and − points, as Edit shape draws them; and its box with handles,
        as the old Click to select drew it. Its outline marches in source
        pixels, with the other moving layers (_draft_outline).
        """
        binding = self.binding
        if binding is None:
            return
        draft = binding.find_draft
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

    def _draft_outline(self, snapshot: Gtk.Snapshot, outline: Outline, scale: float) -> None:
        """A draft decode's outline, in source pixels, as the old Click to select drew its
        found object: a soft blue fill, and blue marching ants."""
        path = motion.path_from_contours(outline)
        if path is None:
            return
        snapshot.append_fill(path, Gsk.FillRule.EVEN_ODD,
                             motion.with_alpha(_BLUE, _TARGET_FILL))
        motion.append_ants(snapshot, path, _BLUE, scale, self._ant_travel())

    def draw_box(self, snapshot: Gtk.Snapshot, box: Iterable[float], handles: Handles,
                 label: str = "") -> None:
        """A box prompt as the old page drew it, ``box`` (x0, y0, x1, y1) in source pixels.

        Blue dashes over a dark under-stroke, so it reads on any photo, and a
        white handle at each corner and side. Its dashes march while its
        object is being found (set_box_decode) or it's dragged.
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
        dashes = Gsk.Stroke.new(_BOX_LINE_PX)
        dashes.set_dash(list(_BOX_DASH_PX))
        dashes.set_dash_offset(-self._box_travel)
        snapshot.append_stroke(path, Gsk.Stroke.new(_BOX_UNDER_PX), _UNDER)
        snapshot.append_stroke(path, dashes, _BLUE)
        if handles is Handles.SHOWN:
            half = HANDLE_PX / 2
            for hx in (x0, (x0 + x1) / 2, x1):
                for hy in (y0, (y0 + y1) / 2, y1):
                    if hx == (x0 + x1) / 2 and hy == (y0 + y1) / 2:
                        continue
                    at = self.image_to_widget(hx, hy)
                    if at is not None:
                        snapshot.append_color(_UNDER, Graphene.Rect().init(
                            at[0] - half - 1, at[1] - half - 1, HANDLE_PX + 2, HANDLE_PX + 2))
                        snapshot.append_color(_LIGHT, Graphene.Rect().init(
                            at[0] - half, at[1] - half, HANDLE_PX, HANDLE_PX))
        if label:
            self._pill(snapshot, label, left + 24, top - 10)

    def _brush_ring(self, snapshot: Gtk.Snapshot, binding: SegmentBinding) -> None:
        """A ring at the brush size, with ＋ or −: Ctrl shows Paint out, Shift "whole disc".

        Without Shift, a dot marks the centre: the paint follows the photo's edges from it.
        """
        editing = binding.editing
        if editing is None or self._pointer is None:
            return
        x, y = self._pointer
        radius = max(MIN_RING_PX, editing.radius * binding.scale)
        self._ring_at(snapshot, self._pointer, radius)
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
