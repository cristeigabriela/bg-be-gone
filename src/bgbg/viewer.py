"""Interactive image view: zoom, pan, rotate, flip, reset.

A Gtk.Widget that renders a GdkPixbuf with GSK (no cairo dependency). It keeps
a view transform (zoom/pan) and an image transform (rotate/flip). The image
transform is exportable via :meth:`export_pixbuf` so it can be baked into what
gets processed or saved. Zoom and pan are view-only and never exported.
"""
import enum
import math
import os
import gi
gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("Gsk", "4.0")
gi.require_version("Graphene", "1.0")
gi.require_version("GdkPixbuf", "2.0")
from gi.repository import Gtk, Gdk, Gsk, Graphene, GdkPixbuf, Gio, GLib  # noqa: E402

import formats  # noqa: E402
import menus  # noqa: E402
import offmain  # noqa: E402
from gesture import Press  # noqa: E402
import segment_motion as motion  # noqa: E402

# The GdkPixbuf option a loader puts a file's color profile in (base64), and
# the PNG saver writes back as an iCCP chunk.
ICC_PROFILE = "icc-profile"


class Transform(enum.Enum):
    """What a new image does to the view's rotate/flip and zoom."""

    RESET = "reset"
    KEEP = "keep"        # a re-render of the same image keeps the user's view


class Compare(enum.Enum):
    """What a result view shows while Compare is held: the picture before the refine."""

    BEFORE = "before"
    NOW = "now"


class Loaded(enum.Enum):
    """How an asynchronous load ended, for its done callback."""

    SHOWN = "shown"
    DROPPED = "dropped"  # failed, or a newer load or clear replaced it


class Orientation(enum.Enum):
    """How a still's pixels relate to the file they were decoded from."""

    AS_STORED = "as_stored"  # no EXIF Orientation to apply: the file's own pixels
    TURNED = "turned"        # turned and flipped upright, as its EXIF Orientation says


# The animated formats GdkPixbuf can play: it has no APNG loader, so an animated
# PNG shows its default image, still.
_PIXBUF_ANIMATES = (formats.GIF, formats.WEBP)


def _decode_upright(path):
    """A still at `path`, upright as its EXIF Orientation says, and whether it was turned.

    The worker (Pillow's exif_transpose) and the Batch gallery show a phone's
    portrait upright, so the view must too, or Single's source sits sideways
    beside an upright result.
    """
    pixbuf = GdkPixbuf.Pixbuf.new_from_file(path)
    # GdkPixbuf reads the tag into this option; "1" is the identity.
    if pixbuf.get_option("orientation") in (None, "1"):
        return pixbuf, Orientation.AS_STORED
    upright = pixbuf.apply_embedded_orientation()
    # The turned copy has none of the file's options; its color profile still
    # describes its pixels, and Segment's input carries it on to a Save.
    profile = pixbuf.get_option(ICC_PROFILE)
    if profile:
        upright.set_option(ICC_PROFILE, profile)
    return upright, Orientation.TURNED


def load_texture_async(path, done):
    """Read the image at `path` into a Gdk.Texture off the GTK thread, then done(texture),
    or done(exception) when it can't be read."""
    offmain.run(lambda: Gdk.Texture.new_from_filename(path), done)


class _ScanBand:
    """A refine's band, as the shimmer's mask: where it plays, at `rect` in image
    pixels, and copies scaled down to each zoom level the view has drawn it at."""

    def __init__(self, pixbuf, rect, full):
        self.pixbuf = pixbuf
        self.rect = rect
        self.levels = {1.0: full}    # level (a power of two, at most 1) -> Gdk.Texture
        self.making = set()          # levels being scaled off the GTK thread

    @classmethod
    def read(cls, path, rect):
        """Read the band's PNG; off the GTK thread."""
        pixbuf = GdkPixbuf.Pixbuf.new_from_file(path)
        return cls(pixbuf, rect, Gdk.Texture.new_for_pixbuf(pixbuf))

    @staticmethod
    def level_of(scale):
        """The level for a view at `scale`: the power of two at or above it, at most 1,
        so the mask is never coarser than the screen and at most twice as fine."""
        if scale >= 1.0 or scale <= 0.0:
            return 1.0
        return 2.0 ** math.ceil(math.log2(scale))

    def scaled(self, level):
        """The band scaled to `level`, as a texture; off the GTK thread."""
        width = max(1, round(self.pixbuf.get_width() * level))
        height = max(1, round(self.pixbuf.get_height() * level))
        small = self.pixbuf.scale_simple(width, height, GdkPixbuf.InterpType.BILINEAR)
        return Gdk.Texture.new_for_pixbuf(small)

    def nearest(self, level):
        """The finest level made so far at or under `level`'s detail, else the full band."""
        made = sorted(made for made in self.levels if made >= level)
        return self.levels[made[0]] if made else self.levels[1.0]


class BoxChange(enum.Enum):
    """Why on_box_changed fires."""

    DRAGGING = "dragging"    # a new box or a handle is being dragged: decode a draft
    DONE = "done"            # the drag ended: decode in full


class BoxDecode(enum.Enum):
    """Whether the box's object is being found."""

    IDLE = "idle"
    RUNNING = "running"      # a decode is out: the box's ants march


class KeyRoute(enum.Enum):
    """How a view gets its keys (Space, to hold the pan)."""

    # Its own: the pointer coming over it takes the keyboard focus, so a key
    # reaches it rather than a focused button. Single's views.
    FOCUS = "focus"
    # Its page hands them on, by where the pointer is: hovering leaves the focus
    # where it was, so Enter still reaches the page. Segment's views.
    PAGE = "page"


class _Drag(enum.Enum):
    """What a drag on the view does."""

    PAN = "pan"
    BOX = "box"              # draws a new box, or moves a box handle


# A box handle -> the box edges it moves: (x edge, y edge), each "x0"/"x1",
# "y0"/"y1" or None. The name is also its resize cursor's ("nw" -> "nw-resize").
_HANDLES = {
    "nw": ("x0", "y0"), "n": (None, "y0"), "ne": ("x1", "y0"), "e": ("x1", None),
    "se": ("x1", "y1"), "s": (None, "y1"), "sw": ("x0", "y1"), "w": ("x0", None),
}
_HANDLE_PX = 9.0        # a handle's side on screen
_HANDLE_GRAB_PX = 10.0  # how near a press must be to take a handle


MIN_ZOOM = 0.05
MAX_ZOOM = 40.0
_SHOW_ROOM = 0.9        # show_region leaves this share of the view to the region it shows
_CELL = 16
_DWELL_MS = 1600.0      # default: hover this long to drill general -> specific


def _rgba(r, g, b):
    c = Gdk.RGBA()
    c.red, c.green, c.blue, c.alpha = r, g, b, 1.0
    return c


def _append_union(snapshot, textures, rect):
    """Draw mask `textures` as one: each pixel at its lightest among them.

    A mask PNG is opaque, black outside its object, so drawn one over another
    the last one's black hid the rest; LIGHTEN blends keep every object.
    """
    for _ in textures[1:]:
        snapshot.push_blend(Gsk.BlendMode.LIGHTEN)
    snapshot.append_texture(textures[0], rect)
    for tex in textures[1:]:
        snapshot.pop()                   # the blend's bottom: everything so far
        snapshot.append_texture(tex, rect)
        snapshot.pop()                   # its top: the next mask


def _file_key(path):
    """What tells a file from a rewrite of it: (mtime, size), or None when it can't be read."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _normalized(box):
    x0, y0, x1, y1 = box
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def transform_pixbuf(pb, transform):
    """`pb` with an ImageView.transform() baked in: flip horizontal, flip
    vertical, then rotate clockwise. Safe off the UI thread."""
    rot, fh, fv = transform
    if fh:
        pb = pb.flip(True)
    if fv:
        pb = pb.flip(False)
    angle = {
        0: GdkPixbuf.PixbufRotation.NONE,
        1: GdkPixbuf.PixbufRotation.CLOCKWISE,
        2: GdkPixbuf.PixbufRotation.UPSIDEDOWN,
        3: GdkPixbuf.PixbufRotation.COUNTERCLOCKWISE,
    }[rot % 4]
    if angle != GdkPixbuf.PixbufRotation.NONE:
        pb = pb.rotate_simple(angle)
    return pb


class ImageView(Gtk.Widget):
    def __init__(self, on_change=None, keys=KeyRoute.FOCUS):
        super().__init__()
        self._key_route = keys
        self.set_hexpand(True)
        self.set_vexpand(True)
        self.set_focusable(True)
        self.set_size_request(160, 160)

        self.pixbuf = None
        self.orientation = Orientation.AS_STORED   # of the still loaded last
        self._texture = None
        # Bumped by every load/clear (and every seg-layer load/clear), so a
        # background decode that finishes after a newer one started is dropped.
        self._load_gen = 0
        self._seg_gen = 0
        self._anim = None        # GdkPixbuf.PixbufAnimation for an animated GIF or WebP
        self._anim_iter = None
        self._anim_timer = 0     # GLib timeout id driving frame advance
        self.zoom = 1.0          # 1.0 == fit to widget
        self.ox = 0.0            # pan offset from centre, in widget px
        self.oy = 0.0
        self.rot = 0             # 0..3, each +90deg clockwise
        self.fh = False
        self.fv = False
        self._px = 0.0
        self._py = 0.0
        self._ox0 = 0.0
        self._oy0 = 0.0
        self._on_change = on_change
        self.on_paint = None     # optional callback(zoom_percent:int)

        self._c_light = _rgba(0.20, 0.20, 0.22)
        self._c_dark = _rgba(0.15, 0.15, 0.17)
        self._checker_node = None        # Gsk.RenderNode of the checkerboard, or None
        self._checker_size = None        # the (w, h) it was built for

        # ---- segmentation overlay state ----
        self._seg_mode = None            # None | "everything" | "point"
        self._seg_masks = {}             # id -> Gdk.Texture (per-object mask)
        self._seg_mask_files = {}        # mask PNG -> (its _file_key, its Gdk.Texture)
        self._seg_colors = {}            # id -> Gdk.RGBA (tint)
        self._seg_selected = set()       # ids kept for output
        self._seg_hover_id = 0           # object under the cursor (glow)
        self._seg_point_tex = None       # Gdk.Texture (point-mode object)
        self._seg_point_color = _rgba(0.20, 0.52, 0.90)
        self._dim = _rgba(0.0, 0.0, 0.0)
        self._lm_pixels = None           # specific id per pixel (smallest on top)
        self._lm_rs = self._lm_nc = 0
        self._lm_w = self._lm_h = 0
        self._lmg_pixels = None          # general id per pixel (largest on top)
        self._lmg_rs = self._lmg_nc = 0
        self._depth_pixels = None        # overlap count per pixel (L)
        self._depth_rs = self._depth_nc = 0
        # composite/clip mode (result panel): show the source clipped to a union
        # of masks over the checkerboard — a live cutout preview.
        self._clip_active = False
        self._clip_masks = []            # list of Gdk.Texture (selected objects)
        self._clip_bg = None             # Gdk.RGBA solid background, or None
        # fired on a click while a seg mode is active:
        #   everything: (ix, iy, object_id, "toggle")
        #   point:      (ix, iy, label 1/0, "point")
        self.on_seg_click = None
        # fired as the hovered object stack changes: (depth:int, drilled:bool)
        self.on_seg_hover = None
        # hover-dwell disambiguation (general object first, drill to specific)
        self._hover_gen = 0
        self._hover_spec = 0
        self._hover_depth = 0
        self._hover_dwell_t0 = None
        self._hover_drilled = False
        self._dwell_ms = _DWELL_MS
        # press-and-hold ripple. The animation is "alive" from press until it has
        # fully decayed after release; _release_t0 is None only while held.
        self._press_obj = 0
        self._press_pt = None            # (ix, iy) image px
        self._press_t0 = None
        self._release_t0 = None
        # scan shimmer shown while segmentation is running
        self._scanning = False
        self._scan_phase = 0.0
        # Where the shimmer plays: a _ScanBand (its mask, and its box in image pixels), or
        # None for all of the image. Edge quality's refine shimmers only along its band.
        self._scan_band = None
        self._band_gen = 0               # each band asked for, and each stop of the shimmer
        # Edge quality's before and after: the picture shown before the refine, kept
        # until the next level change or edit, shown while compare is held; and the
        # one a reveal fades out from. Segment's Compare shows _before instead.
        self._previous = None
        self._before = None
        self._comparing = False
        self._fade_from = None
        self._fade_t0 = None

        # ---- interaction: space-to-pan, click-vs-drag ----
        self._space_down = False
        self._press_xy = None            # press position, to tell click from drag
        self._press = Press()            # this press: a click, or once it moves, a drag
        self._grab_cursor = Gdk.Cursor.new_from_name("grabbing", None)

        # ---- box prompt: Click to select, and refining an object ----
        self._box = None                 # (x0, y0, x1, y1) image px, or None
        self._drag = _Drag.PAN
        self._box_handle = None          # handle being dragged, "new" for a new box, or None
        self._box_from = None            # the box as the drag began, or a new box's start point
        self._press_handle = None        # the handle a press was on (then it is no click)
        self._box_decode = BoxDecode.IDLE
        self._box_ant = 0.0              # the box's dash phase; it holds still when idle
        # fired as the box changes: (box, BoxChange); box is None when it's dropped
        self.on_box_changed = None
        # ---- refining one found object (Everything) ----
        self._refine_id = 0              # the object being refined, or 0
        self._refine_label = ""          # its tag on the canvas, e.g. "Refining object 3"
        self._refine_anchor = (0.0, 0.0)  # where the tag goes: its box's top-left, image px
        # ---- objects kept in Click to select ----
        self._kept = []                  # [(Gdk.Texture, Gsk.Path or None)]
        self._kept_gen = 0
        self._point_gen = 0              # bumped by every point mask shown or cleared
        self._point_ring = None          # the point mask's outline ring, for the swoosh
        self._tick_last = None           # the last tick's frame time (µs)

        # ---- animation state (tick-driven; see _on_tick / _snapshot_seg) ----
        self._seg_paths = {}             # id -> Gsk.Path (marching-ants outline)
        self._seg_centroids = {}         # id -> (cx, cy) image px, for "pop"
        self._seg_radius = {}            # id -> ripple reach (image px)
        self._seg_morph = {}             # id -> [N (x,y)] canonical outline ring
        self._seg_sec_paths = {}         # id -> Gsk.Path of secondary polys, or None
        self._point_path = None          # Gsk.Path for point-mode object
        # outline morph between focused objects (hover switch / dwell drill)
        self._morph_from = None          # ring or None (None = entering)
        self._morph_to = None            # ring or None (None = leaving)
        self._morph_t0 = None            # µs, or None when idle
        self._morph_cf = None            # from colour
        self._morph_ct = None            # to colour
        self._morph_sec_from = None      # secondary polys of the old object
        self._morph_sec_to = None        # secondary polys of the new object
        self._morph_cen_from = None      # (cx, cy) to bloom the old ring toward
        self._morph_cen_to = None
        self._anim_tick = None           # add_tick_callback handle
        self._t0 = None                  # animation epoch (µs)
        self._pulse = 0.0                # 0..1 breathing
        self._ant = 0.0                  # marching-ants dash phase (px)
        self._reveal = 1.0               # 0..1 fade/scale-in of overlays
        self._reveal_t0 = None           # µs
        self._pop = {}                   # id -> select "pop" start time (µs)

        pointer = Gtk.EventControllerMotion()
        pointer.connect("motion", self._on_motion)
        pointer.connect("enter", self._on_enter)
        pointer.connect("leave", self._on_leave)
        self.add_controller(pointer)
        self._pointer_ctrl = pointer

        scroll = Gtk.EventControllerScroll(
            flags=Gtk.EventControllerScrollFlags.BOTH_AXES)
        scroll.connect("scroll", self._on_scroll)
        self.add_controller(scroll)

        if keys is KeyRoute.FOCUS:
            key_ctrl = Gtk.EventControllerKey()
            key_ctrl.set_propagation_phase(Gtk.PropagationPhase.CAPTURE)
            key_ctrl.connect("key-pressed",
                             lambda _c, keyval, _code, state: self.key_pressed(keyval, state))
            key_ctrl.connect("key-released",
                             lambda _c, keyval, _code, state: self.key_released(keyval, state))
            self.add_controller(key_ctrl)

        drag = Gtk.GestureDrag()
        drag.connect("drag-begin", self._on_drag_begin)
        drag.connect("drag-update", self._on_drag_update)
        drag.connect("drag-end", self._on_drag_end)
        self.add_controller(drag)

        rclick = Gtk.GestureClick(button=Gdk.BUTTON_SECONDARY)
        rclick.connect("pressed", self._on_right_click)
        self.add_controller(rclick)

        pclick = Gtk.GestureClick(button=Gdk.BUTTON_PRIMARY)
        pclick.connect("pressed", self._on_primary_pressed)
        pclick.connect("released", self._on_primary_released)
        self.add_controller(pclick)

        # pause GIF playback while this panel is off-screen (page switch / close)
        self.connect("map", self._resume_animation)
        self.connect("unmap", lambda *_: self._pause_animation())
        # A key held for this view ends when the view goes or the window loses the
        # keyboard: its release then goes elsewhere, and never comes here.
        self.connect("unmap", lambda *_: self.release_held())
        # The window, and the handler that watches whether it has the keyboard.
        self._window_active: tuple[Gtk.Window, int] | None = None
        self.connect("realize", self._watch_window)
        self.connect("unrealize", self._unwatch_window)

        self._build_menu()

    # ---------- public API ----------
    def load_file(self, path, transform=Transform.RESET):
        """Show the image at `path`; False when it won't decode.

        It decodes before anything shown is let go: a file that fails leaves
        the view as it was, an animation playing on.
        """
        anim = self._open_animation(path)
        if anim is None:
            try:
                still = _decode_upright(path)
            except GLib.Error:
                return False
            self._load_gen += 1
            self._stop_animation()
            self.pixbuf, self.orientation = still
        else:                              # animated GIF or WebP: play it back
            self._load_gen += 1
            self._stop_animation()
            self._anim = anim
            self._anim_iter = anim.get_iter(None)
            self.pixbuf = self._anim_iter.get_pixbuf()
            self.orientation = Orientation.AS_STORED
        self._show_loaded(transform)
        return True

    def show_still(self, pixbuf):
        """Show `pixbuf` as load_file shows a still: another view's, decoded once
        for both. Decoding a 4K PNG again took 0.17 s of the UI thread."""
        self._load_gen += 1
        self._stop_animation()
        self.pixbuf = pixbuf
        self._show_loaded(Transform.RESET)

    def is_animated(self):
        """Whether the view plays an animated GIF or WebP, not a still."""
        return self._anim is not None

    def load_file_async(self, path, transform=Transform.RESET, done=None):
        """load_file for a still image, decoded on a background thread (a 4K PNG
        took ~240 ms of the UI thread). A newer load or clear() wins.

        done(Loaded) always runs once the decode ends: DROPPED when it failed
        or a newer load or clear() replaced it.
        """
        self._load_gen += 1
        gen = self._load_gen

        def show(decoded):
            shown = gen == self._load_gen and not isinstance(decoded, Exception)
            if shown:
                self._stop_animation()
                self.pixbuf, self.orientation = decoded
                self._show_loaded(transform)
            if done is not None:
                done(Loaded.SHOWN if shown else Loaded.DROPPED)

        offmain.run(lambda: _decode_upright(path), show)

    def _show_loaded(self, transform):
        self._texture = None
        self._clip_active = False
        if transform is Transform.KEEP:    # keep the user's flip/zoom on reload
            self.queue_draw()
        else:
            self.rot = 0
            self.fh = self.fv = False
            self.reset_view()
        self._changed()
        if self._anim is not None:
            self._schedule_frame()

    def _open_animation(self, path):
        """Return a PixbufAnimation if `path` is an animated GIF or WebP we
        should play (not on the Segment view, which needs a stable frame), else
        None. Read by content, as formats.animated_format reads it, so a name
        can't make a still play or an animation sit still. WebP plays only
        where GdkPixbuf has its loader."""
        if self._seg_mode is not None or formats.animated_format(path) not in _PIXBUF_ANIMATES:
            return None
        try:
            anim = GdkPixbuf.PixbufAnimation.new_from_file(path)
        except GLib.Error:
            return None
        return None if anim.is_static_image() else anim

    def _stop_animation(self):
        self._pause_animation()
        self._anim = None
        self._anim_iter = None

    def _pause_animation(self):
        if self._anim_timer:
            GLib.source_remove(self._anim_timer)
            self._anim_timer = 0

    def _resume_animation(self, *_):
        if self._anim is not None and not self._anim_timer:
            self._schedule_frame()

    def _schedule_frame(self):
        # Only run while visible — a hidden page (or a closed window) shouldn't
        # keep waking to swap frames.
        if self._anim_iter is None or self._anim_timer or not self.get_mapped():
            return
        delay = self._anim_iter.get_delay_time()   # ms for the current frame
        self._anim_timer = GLib.timeout_add(max(20, delay if delay > 0 else 100),
                                            self._advance_frame)

    def _advance_frame(self):
        self._anim_timer = 0
        if self._anim_iter is None:
            return False
        self._anim_iter.advance(None)              # advance to the current time
        pb = self._anim_iter.get_pixbuf()
        if pb is not None:
            self.pixbuf = pb
            self._texture = None
            self.queue_draw()
        self._schedule_frame()
        return False                               # one-shot; _schedule re-arms

    def set_pixbuf(self, pixbuf):
        self._stop_animation()
        self.pixbuf = pixbuf
        self._texture = None
        self.rot = 0
        self.fh = self.fv = False
        self.reset_view()
        self._changed()

    def clear(self):
        self._load_gen += 1
        self._stop_animation()
        self.pixbuf = None
        self.orientation = Orientation.AS_STORED
        self._texture = None
        self._clip_active = False
        self._clip_masks = []
        self.reset_view()
        self._changed()

    def has_image(self):
        return self.pixbuf is not None

    def reset_view(self, *_):
        self.zoom = 1.0
        self.ox = 0.0
        self.oy = 0.0
        self.queue_draw()

    def visible_region(self):
        """The image px on screen as (left, top, right, bottom); None before layout or off it."""
        if self.pixbuf is None:
            return None
        w, h = self.get_width(), self.get_height()
        corners = [self.widget_to_image(x, y) for x in (0, w) for y in (0, h)]
        if any(corner is None for corner in corners):
            return None
        iw, ih = self.pixbuf.get_width(), self.pixbuf.get_height()
        left = max(0, math.floor(min(x for x, _ in corners)))
        top = max(0, math.floor(min(y for _, y in corners)))
        right = min(iw, math.ceil(max(x for x, _ in corners)))
        bottom = min(ih, math.ceil(max(y for _, y in corners)))
        if right <= left or bottom <= top:
            return None
        return left, top, right, bottom

    def show_region(self, left, top, right, bottom):
        """Bring an image region into view: centre it, zooming out only when it doesn't fit."""
        shown = self.visible_region()
        if shown is not None and shown[0] <= left and shown[1] <= top \
                and right <= shown[2] and bottom <= shown[3]:
            return
        w, h = self.get_width(), self.get_height()
        near = self.image_to_widget(left, top)
        far = self.image_to_widget(right, bottom)
        if near is None or far is None:
            return
        span_w, span_h = abs(far[0] - near[0]), abs(far[1] - near[1])
        shrink = min(_SHOW_ROOM * w / span_w if span_w else 1.0,
                     _SHOW_ROOM * h / span_h if span_h else 1.0, 1.0)
        if self.zoom * shrink <= 1.0:
            self.reset_view()            # at fit, the whole image shows
            return
        self.zoom *= shrink
        at = self.image_to_widget((left + right) / 2, (top + bottom) / 2)
        self.ox += w / 2 - at[0]
        self.oy += h / 2 - at[1]
        self.queue_draw()

    def export_pixbuf(self):
        """Return the pixbuf with rotate/flip baked in (no zoom/pan)."""
        if self.pixbuf is None:
            return None
        return transform_pixbuf(self.pixbuf, self.transform())

    def transform(self):
        """The view's rotate/flip, as transform_pixbuf takes it."""
        return (self.rot, self.fh, self.fv)

    def is_transformed(self):
        return self.rot != 0 or self.fh or self.fv

    # ---------- segmentation overlays ----------
    def set_seg_mode(self, mode):
        self._seg_mode = mode
        self.set_cursor(None)
        self.queue_draw()

    def set_dwell_ms(self, ms):
        """How long to hover before drilling from the general to the specific
        object (0 drills immediately)."""
        self._dwell_ms = float(ms)

    @staticmethod
    def _load_map(path):
        if not path:
            return (None, 0, 0, 0, 0)
        try:
            pb = GdkPixbuf.Pixbuf.new_from_file(path)
        except GLib.Error:
            return (None, 0, 0, 0, 0)
        return (pb.get_pixels(), pb.get_rowstride(), pb.get_n_channels(),
                pb.get_width(), pb.get_height())

    def set_seg_layers(self, objects, labelmap_path, general_path=None,
                       depth_path=None, done=None):
        """Load per-object mask textures + the lookup maps (specific/general id
        per pixel + overlap depth), build marching-ants paths, play the reveal.

        The decoding runs on a background thread: on a 4K photo it held the UI
        thread for ~650 ms. The old layers stay up until the new ones are ready;
        a newer load or clear_seg() wins. A mask PNG the current layers already
        show, unchanged on disk, keeps its texture: an edit of one object
        decodes only the masks it made.

        done(Loaded) always runs once the decode ends: DROPPED when it failed
        or a newer load or clear_seg() replaced it, so whoever waits on it can
        stop waiting either way.
        """
        self._seg_gen += 1
        gen = self._seg_gen
        shown_files = dict(self._seg_mask_files)

        def build():
            layers = {"masks": {}, "colors": {}, "paths": {}, "centroids": {},
                      "radius": {}, "morph": {}, "sec_paths": {}, "files": {}}
            for o in objects:
                oid = o["id"]
                path = o["mask"]
                key = _file_key(path)
                known = shown_files.get(path)
                if key is not None and known is not None and known[0] == key:
                    tex = known[1]
                else:
                    try:
                        tex = Gdk.Texture.new_from_filename(path)
                    except GLib.Error:
                        continue
                layers["masks"][oid] = tex
                layers["files"][path] = (key, tex)
                c = Gdk.RGBA()
                c.parse(o["color"])
                layers["colors"][oid] = c
                contours = o.get("contour") or []
                layers["paths"][oid] = self._path_from_contours(contours)
                bx, by, bw, bh = o.get("bbox", (0, 0, 0, 0))
                layers["centroids"][oid] = (bx + bw / 2.0, by + bh / 2.0)
                layers["radius"][oid] = 0.6 * max(bw, bh, 8)
                # canonical outline ring (largest polygon) for the focus morph; the
                # remaining polygons (holes / extra parts) crossfade during a switch.
                if contours:
                    layers["morph"][oid] = motion.ring_of(contours)
                    largest = max(contours, key=motion.polygon_area_abs)
                    rest = [poly for poly in contours if poly is not largest]
                    layers["sec_paths"][oid] = (
                        self._path_from_contours(rest) if rest else None)
            layers["labelmap"] = self._load_map(labelmap_path)
            layers["general"] = self._load_map(general_path)
            layers["depth"] = self._load_map(depth_path)
            return layers

        def show(layers):
            if gen != self._seg_gen:
                if done:
                    done(Loaded.DROPPED)
                return
            if isinstance(layers, Exception):
                if done:
                    done(Loaded.DROPPED)
                raise layers
            self.clear_seg(keep_mode=True)
            self._seg_masks = layers["masks"]
            self._seg_mask_files = layers["files"]
            self._seg_colors = layers["colors"]
            self._seg_paths = layers["paths"]
            self._seg_centroids = layers["centroids"]
            self._seg_radius = layers["radius"]
            self._seg_morph = layers["morph"]
            self._seg_sec_paths = layers["sec_paths"]
            (self._lm_pixels, self._lm_rs, self._lm_nc,
             self._lm_w, self._lm_h) = layers["labelmap"]
            self._lmg_pixels, self._lmg_rs, self._lmg_nc, _, _ = layers["general"]
            self._depth_pixels, self._depth_rs, self._depth_nc, _, _ = layers["depth"]
            self._begin_reveal()
            self._start_anim()
            self.queue_draw()
            if done:
                done(Loaded.SHOWN)

        offmain.run(build, show)

    def set_seg_selection(self, ids):
        self._seg_selected = set(ids)
        self.queue_draw()

    def toggle_seg(self, oid):
        if oid in self._seg_selected:
            self._seg_selected.discard(oid)
        else:
            self._seg_selected.add(oid)
            self._pop[oid] = self._now()      # tactile "pop" on select
        self._start_anim()
        self.queue_draw()

    def get_seg_selection(self):
        return sorted(self._seg_selected)

    def set_point_mask(self, mask_path, contour=None):
        """Show the object a click, box or refine step found.

        Its outline sweeps over from the last one's (the hover morph), or out
        of its centre for the first. The mask decodes on a background thread:
        a 4K mask held the UI thread while a box was dragged.
        """
        self._point_gen += 1
        gen = self._point_gen

        def show(tex):
            if gen != self._point_gen:
                return
            if isinstance(tex, GLib.Error):
                tex = None
            elif isinstance(tex, Exception):
                raise tex
            if self._seg_point_tex is None:
                self._begin_reveal()
            self._seg_point_tex = tex
            self._point_path = self._path_from_contours(contour)
            ring = motion.ring_of(contour)
            self._sweep_outline(self._point_ring, ring)
            self._point_ring = ring
            self._start_anim()
            self.queue_draw()

        offmain.run(lambda: Gdk.Texture.new_from_filename(mask_path), show)

    def clear_point_mask(self):
        """Take the click selection off, keeping kept objects and the box."""
        self._point_gen += 1
        self._seg_point_tex = None
        self._point_path = None
        self._point_ring = None
        self._morph_t0 = None
        self.queue_draw()

    def _sweep_outline(self, old, new):
        """The found outline's swoosh: from `old` to `new` ring, or out of
        `new`'s centre when there was none. Still when animations are off."""
        if new is None or not motion.animations_on():
            self._morph_t0 = None
            return
        self._morph_from, self._morph_to = old, new
        self._morph_cf = self._morph_ct = self._seg_point_color
        self._morph_sec_from = self._morph_sec_to = None
        n = float(len(new))
        self._morph_cen_from = None
        self._morph_cen_to = (sum(p[0] for p in new) / n, sum(p[1] for p in new) / n)
        self._morph_t0 = self._now()

    # ---- the box prompt ----
    def set_box(self, box):
        """Show `box` (x0, y0, x1, y1 in image px) with its handles, or none."""
        self._box = box
        self._box_handle = None
        if box is None:
            self._box_decode = BoxDecode.IDLE
        self.queue_draw()

    def get_box(self):
        return self._box

    def set_box_decode(self, state):
        """Whether the box's object is being found (a BoxDecode): its ants
        march meanwhile."""
        if state is self._box_decode:
            return
        self._box_decode = state
        if state is BoxDecode.RUNNING:
            self._start_anim()
        self.queue_draw()

    def _box_mode(self):
        """Whether a drag draws a box and a click adds or removes a part."""
        return self._seg_mode == "point" or bool(self._refine_id)

    def _box_marching(self):
        return (self._box is not None and (self._box_decode is BoxDecode.RUNNING
                                      or self._box_handle is not None)
                and motion.animations_on())

    # ---- refining one found object ----
    def set_refine(self, oid, label="", anchor=(0.0, 0.0)):
        """Refine object `oid` (0 ends it): the others dim, it shows as the
        click selection, and clicks and boxes go to it. `label` is shown at
        `anchor` (image px), its box's top-left."""
        self._refine_id = oid
        self._refine_label = label if oid else ""
        self._refine_anchor = anchor
        self._seg_hover_id = 0
        self._hover_gen = self._hover_spec = 0
        self._hover_dwell_t0 = None
        self._morph_t0 = None
        self._point_gen += 1
        if oid:
            self._seg_point_tex = self._seg_masks.get(oid)
            self._point_path = self._seg_paths.get(oid)
            self._point_ring = self._seg_morph.get(oid)
        else:
            self._seg_point_tex = None
            self._point_path = None
            self._point_ring = None
            self._box = None
            self._box_decode = BoxDecode.IDLE
        self.set_cursor(None)
        self._start_anim()
        self.queue_draw()

    # ---- objects kept in Click to select ----
    def set_kept(self, items):
        """Show the objects Click to select has kept: [(mask PNG, contour)].
        The masks decode on a background thread; a newer call wins."""
        self._kept_gen += 1
        gen = self._kept_gen
        items = list(items)

        def build():
            return [Gdk.Texture.new_from_filename(path) for path, _ in items]

        def show(textures):
            if gen != self._kept_gen:
                return
            if isinstance(textures, Exception):
                raise textures
            self._kept = [(tex, self._path_from_contours(contour))
                          for tex, (_, contour) in zip(textures, items)]
            self.queue_draw()

        if not items:
            self._kept = []
            self.queue_draw()
            return
        offmain.run(build, show)

    def seg_texture(self, oid):
        return self._seg_masks.get(oid)

    def point_texture(self):
        return self._seg_point_tex

    # composite/clip preview (result panel): source clipped to `masks`
    def set_composite(self, pixbuf, masks, bg=None):
        self._stop_animation()
        self.pixbuf = pixbuf
        self._texture = None
        self._clip_active = True
        self._clip_masks = list(masks)
        self._clip_bg = bg
        self._changed()
        self.queue_draw()

    def update_composite(self, masks, bg=None):
        self._clip_masks = list(masks)
        self._clip_bg = bg
        self.queue_draw()

    def clear_seg(self, keep_mode=False):
        self._seg_gen += 1
        self._seg_masks = {}
        self._seg_mask_files = {}
        self._seg_colors = {}
        self._seg_selected = set()
        self._seg_hover_id = 0
        self._seg_point_tex = None
        self._seg_paths = {}
        self._seg_centroids = {}
        self._seg_radius = {}
        self._seg_morph = {}
        self._seg_sec_paths = {}
        self._morph_from = self._morph_to = None
        self._morph_t0 = None
        self._point_path = None
        self._point_ring = None
        self._point_gen += 1
        self._box = None
        self._box_handle = None
        self._box_decode = BoxDecode.IDLE
        self._refine_id = 0
        self._refine_label = ""
        self._kept = []
        self._kept_gen += 1
        self._pop = {}
        self._reveal = 1.0
        self._reveal_t0 = None
        self._lm_pixels = self._lmg_pixels = self._depth_pixels = None
        self._hover_gen = self._hover_spec = 0
        self._hover_dwell_t0 = None
        self._hover_drilled = False
        self._press_obj = 0
        self._press_pt = None
        self._release_t0 = None
        if not keep_mode:
            self._seg_mode = None
        self._stop_anim()
        self.queue_draw()

    def has_seg(self):
        return bool(self._seg_masks) or self._seg_point_tex is not None

    def set_scanning(self, on):
        """Show/hide the animated scan shimmer over the source (while an
        everything-pass is running). Cheaper and calmer than a numeric label."""
        on = bool(on)
        if not on:
            self._scan_band = None
            self._band_gen += 1          # a band still loading never starts it again
        if on == self._scanning:
            return
        self._scanning = on
        if on:
            self._start_anim()
        self.queue_draw()

    def set_scan_band(self, path, box):
        """Shimmer only where the PNG at `path` (255 where it plays) lies, at `box`
        (x, y, w, h) in image pixels: Edge quality's band, while it's refined. The
        shimmer starts once it's read, off the GTK thread: a refine never sweeps the
        whole picture first."""
        self._band_gen += 1
        gen = self._band_gen
        x, y, w, h = box

        def shown(band):
            if gen != self._band_gen or isinstance(band, Exception):
                return
            self._scan_band = band
            self.set_scanning(True)
            self.queue_draw()
        offmain.run(lambda: _ScanBand.read(path, Graphene.Rect().init(x, y, w, h)), shown)

    def _band_texture(self, band, scale):
        """The band's mask for a view at `scale` (screen px per image px): a copy scaled
        to the zoom's level, made once per level off the GTK thread. Until it's made,
        the nearest level already made."""
        level = _ScanBand.level_of(scale)
        texture = band.levels.get(level)
        if texture is not None:
            return texture
        if level not in band.making:
            band.making.add(level)
            gen = self._band_gen

            def made(texture):
                band.making.discard(level)
                if isinstance(texture, Exception):
                    return
                band.levels[level] = texture
                if gen == self._band_gen:
                    self.queue_draw()
            offmain.run(lambda: band.scaled(level), made)
        return band.nearest(level)

    # ---------- Edge quality: compare and reveal ----------
    def keep_previous(self):
        """Keep the picture shown now, for compare: the edges before a refine."""
        self._previous = self._get_texture()

    def forget_previous(self):
        """Let the kept picture go: the level changed again, or the result was edited."""
        self._previous = None
        self.compare(Compare.NOW)

    def has_previous(self):
        return self._previous is not None

    def set_before(self, texture):
        """What Compare shows instead of the kept picture: Segment's Result at Off
        (a Gdk.Texture), or None to go back to the kept one."""
        self._before = texture
        if texture is None and self._previous is None:
            self.compare(Compare.NOW)
        elif self._comparing:
            self.queue_draw()

    def has_before(self):
        return self._before is not None

    def shown_texture(self):
        """The picture shown now, as a Gdk.Texture (None with nothing shown)."""
        return self._get_texture()

    def _compared(self):
        return self._before if self._before is not None else self._previous

    def compare(self, shown):
        """Show the picture to compare with (Compare.BEFORE, while Compare is held), or
        the current one (Compare.NOW)."""
        before = shown is Compare.BEFORE and self._compared() is not None
        if before != self._comparing:
            self._comparing = before
            self.queue_draw()

    def reveal_from_previous(self):
        """Fade the kept picture out over the one just shown: a refine's one reveal."""
        if self._previous is None:
            return
        self._fade_from = self._previous
        self._fade_t0 = self._now()
        self._start_anim()

    # ---------- animation ----------
    def _now(self):
        fc = self.get_frame_clock()
        return fc.get_frame_time() if fc is not None else 0

    def _path_from_contours(self, contours):
        return motion.path_from_contours(contours)

    def _begin_reveal(self):
        self._reveal = 0.0
        self._reveal_t0 = self._now()

    def _start_anim(self):
        if self._anim_tick is None and self.get_frame_clock() is not None:
            self._t0 = None
            self._anim_tick = self.add_tick_callback(self._on_tick)

    def _stop_anim(self):
        if self._anim_tick is not None:
            self.remove_tick_callback(self._anim_tick)
            self._anim_tick = None

    def _on_tick(self, widget, clock):
        t = clock.get_frame_time()
        if self._t0 is None:
            self._t0 = t
            self._tick_last = t
        el = (t - self._t0) / 1_000_000.0
        self._pulse = motion.pulse(el)
        self._ant = el * motion.ANT_SPEED_PX       # dash travel, px/s
        if self._box_marching():
            # Its own phase, so the box's ants pick up where they stopped.
            self._box_ant += (t - self._tick_last) / 1_000_000.0 * motion.ANT_SPEED_PX
        self._tick_last = t
        if self._scanning:
            self._scan_phase = motion.scan_phase(el)
        if self._reveal_t0 is not None:
            self._reveal = motion.reveal_level((t - self._reveal_t0) / 1000.0)
            if self._reveal >= 1.0:
                self._reveal_t0 = None
        if self._fade_t0 is not None and motion.reveal_level((t - self._fade_t0) / 1000.0) >= 1.0:
            self._fade_t0 = None
            self._fade_from = None
        for oid in [k for k, t0 in self._pop.items()
                    if (t - t0) / 1000.0 > motion.POP_MS]:
            del self._pop[oid]
        # hover-dwell: after dwelling on a general object, drill to the specific
        if (self._hover_gen and not self._hover_drilled
                and self._hover_dwell_t0 is not None
                and (t - self._hover_dwell_t0) / 1000.0 > self._dwell_ms):
            self._hover_drilled = True
            if self._hover_spec:
                self._focus(self._hover_spec)     # morph general -> specific
            self.queue_draw()
            if self.on_seg_hover:
                self.on_seg_hover(self._hover_depth, True, self._px, self._py)
        # retire the press animation once it has fully decayed after release
        if (self._press_obj and self._release_t0 is not None
                and (t - self._release_t0) / 1000.0 > motion.PRESS_WAVE_MS):
            self._press_obj = 0
            self._press_pt = None
            self._release_t0 = None
            self.queue_draw()
        # retire a finished outline morph
        if (self._morph_t0 is not None
                and (t - self._morph_t0) / 1000.0 >= motion.MORPH_MS):
            self._morph_t0 = None
            self.queue_draw()
        animating = (self._seg_hover_id or self._seg_selected or self._press_obj
                     or self._seg_point_tex is not None or self._scanning
                     or self._morph_t0 is not None or self._box_marching()
                     or self._reveal_t0 is not None or self._pop
                     or self._fade_t0 is not None)
        if animating:
            self.queue_draw()
            return GLib.SOURCE_CONTINUE
        # nothing left to animate — retire the tick so we don't wake every frame
        # while idle (a hover/press/select/scan re-arms it via _start_anim).
        self._anim_tick = None
        return GLib.SOURCE_REMOVE

    def _pop_scale(self, oid):
        t0 = self._pop.get(oid)
        if t0 is None:
            return 1.0
        return motion.pop_scale((self._now() - t0) / 1000.0)

    def widget_to_image(self, px, py):
        """Invert do_snapshot's transform: widget px -> image px (or None)."""
        if self.pixbuf is None:
            return None
        w, h = self.get_width(), self.get_height()
        iw, ih = self.pixbuf.get_width(), self.pixbuf.get_height()
        ew, eh = self._effective_size()
        if not ew or not eh or not w or not h:
            return None                  # not laid out yet
        scale = min(w / ew, h / eh) * self.zoom
        if scale == 0:
            return None
        ux = (px - (w / 2 + self.ox)) / scale
        uy = (py - (h / 2 + self.oy)) / scale
        for _ in range(self.rot % 4):        # undo each +90deg clockwise step
            ux, uy = uy, -ux
        if self.fh:
            ux = -ux
        if self.fv:
            uy = -uy
        return ux + iw / 2, uy + ih / 2

    def _id_at(self, pixels, rs, nc, ix, iy):
        if pixels is None or not (0 <= ix < self._lm_w and 0 <= iy < self._lm_h):
            return 0
        i = iy * rs + ix * nc
        return pixels[i] + ((pixels[i + 1] << 8) if nc >= 2 else 0)

    def hit_test(self, ix, iy):
        """Most specific object id at (ix, iy) (smallest on top), else 0."""
        return self._id_at(self._lm_pixels, self._lm_rs, self._lm_nc, ix, iy)

    def hit_test_general(self, ix, iy):
        """Most general object id at (ix, iy) (largest on top), else 0."""
        return self._id_at(self._lmg_pixels, self._lmg_rs, self._lmg_nc, ix, iy)

    def depth_at(self, ix, iy):
        """How many objects overlap at (ix, iy)."""
        if (self._depth_pixels is None
                or not (0 <= ix < self._lm_w and 0 <= iy < self._lm_h)):
            return 0
        return self._depth_pixels[iy * self._depth_rs + ix * self._depth_nc]

    # ---------- context menu ----------
    def _build_menu(self):
        group = Gio.SimpleActionGroup()
        for name, cb in (
            ("rotate-cw", lambda *_: self._rotate(1)),
            ("rotate-ccw", lambda *_: self._rotate(-1)),
            ("flip-h", lambda *_: self._flip(True)),
            ("flip-v", lambda *_: self._flip(False)),
            ("reset", self.reset_view),
            ("fit", self.reset_view),
            ("actual", self._actual_size),
        ):
            act = Gio.SimpleAction.new(name, None)
            act.connect("activate", cb)
            group.add_action(act)
        self.insert_action_group("view", group)

        menu = Gio.Menu()
        transform = Gio.Menu()
        transform.append("Rotate right", "view.rotate-cw")
        transform.append("Rotate left", "view.rotate-ccw")
        transform.append("Flip horizontal", "view.flip-h")
        transform.append("Flip vertical", "view.flip-v")
        menu.append_section(None, transform)
        view = Gio.Menu()
        view.append("Fit to window", "view.fit")
        view.append("Actual size", "view.actual")
        view.append("Reset view", "view.reset")
        menu.append_section(None, view)

        self._menu_model = menu
        self.popover = menus.context_menu(self)

    def _on_right_click(self, gesture, n_press, x, y):
        # Selecting by clicks, a right-click removes, and is no view menu.
        if self._box_mode():
            self._emit_seg_click(x, y, 0, "point")
            return
        menus.popup_at(self.popover, self._menu_model, x, y)

    def _on_primary_pressed(self, gesture, n_press, x, y):
        self._press_xy = (x, y)
        self._press = Press()
        self._press_handle = self._handle_at(x, y) if self._box_mode() else None
        # Double-click zoom toggle stays on press (only when not segmenting).
        if not self._seg_mode and n_press == 2:
            self._actual_size() if abs(self.zoom - 1.0) < 1e-3 else self.reset_view()
            return
        # A double-click on a found object refines it.
        if (self._seg_mode == "everything" and not self._refine_id and n_press == 2
                and not self._space_down):
            self._emit_seg_click(x, y, None, "refine")
            return
        # Press-and-hold: ripple + glow on the focused object (the "swizzle").
        if self._seg_mode == "everything" and not self._refine_id and not self._space_down:
            pt = self.widget_to_image(x, y)
            if pt is not None:
                ix, iy = int(pt[0]), int(pt[1])
                oid = self._seg_hover_id or self.hit_test(ix, iy)
                if oid:
                    self._press_obj = oid
                    self._press_pt = (ix, iy)
                    self._press_t0 = self._now()
                    self._release_t0 = None
                    self._start_anim()
                    self.queue_draw()

    def _on_primary_released(self, gesture, n_press, x, y):
        # Don't clear the press object — let the ripple + spring-back play out
        # (the tick retires it once fully decayed). Only stamp the release time.
        if self._press_obj and self._release_t0 is None:
            self._release_t0 = self._now()
            self.queue_draw()
        # Select on release, and only for a real click — never while panning
        # (Space held) or when the press turned into a drag.
        # The second release of a double-click: its press refined, or would
        # undo the first click's toggle.
        if (not self._seg_mode or self._space_down or self._press_handle is not None
                or n_press > 1):
            return
        px, py = self._press_xy or (x, y)
        if not self._press.is_click(x - px, y - py):
            return
        neg = bool(gesture.get_current_event_state()
                   & Gdk.ModifierType.CONTROL_MASK)
        if self._box_mode():
            self._emit_seg_click(x, y, 0 if neg else 1, "point")
        else:
            self._emit_seg_click(x, y, None, "toggle")

    def _on_enter(self, ctrl, x, y):
        # Take keyboard focus so the Space-to-pan key controller receives keys.
        if self._key_route is KeyRoute.FOCUS and self.pixbuf is not None:
            self.grab_focus()

    def has_pointer(self):
        """Whether the pointer is over the view, for a page that routes keys by it."""
        return self._pointer_ctrl.contains_pointer()

    def key_pressed(self, keyval, state):
        """A key for this view: Space holds the pan. True when it took the key."""
        if keyval != Gdk.KEY_space:
            return False
        if not self._space_down:
            self._space_down = True
            self.set_cursor(self._grab_cursor)
            if self._seg_hover_id:
                self._seg_hover_id = 0
                self.queue_draw()
        # Consumed, its repeats too while it's held, so a focused button isn't triggered.
        return True

    def key_released(self, keyval, state):
        if keyval == Gdk.KEY_space:
            self._space_down = False
            self.set_cursor(None)
            return True
        return False

    def release_held(self) -> None:
        """Let go of every key held for this view, as if each was released.

        For when a release can't come here: the view went off screen (another
        tab), or the window lost the keyboard. A Space left held would keep the
        view panning where a drag draws a box.
        """
        if self._space_down:
            self.key_released(Gdk.KEY_space, Gdk.ModifierType.NO_MODIFIER_MASK)

    def _watch_window(self, *_: object) -> None:
        root = self.get_root()
        if isinstance(root, Gtk.Window):
            self._window_active = (root, root.connect("notify::is-active",
                                                      self._on_window_active))

    def _unwatch_window(self, *_: object) -> None:
        if self._window_active is not None:
            window, handler = self._window_active
            window.disconnect(handler)
            self._window_active = None

    def _on_window_active(self, window: Gtk.Window, _pspec: object) -> None:
        if not window.is_active():
            self.release_held()

    def _emit_seg_click(self, x, y, value, kind):
        pt = self.widget_to_image(x, y)
        if pt is None:
            return
        ix, iy = int(pt[0]), int(pt[1])
        iw, ih = self.pixbuf.get_width(), self.pixbuf.get_height()
        if not (0 <= ix < iw and 0 <= iy < ih):
            return
        if kind == "toggle":
            oid = self._seg_hover_id or self.hit_test(ix, iy)   # the focused one
            if oid:
                self.toggle_seg(oid)
            if self.on_seg_click:
                self.on_seg_click(ix, iy, oid, "toggle")
        elif kind == "refine":
            oid = self._seg_hover_id or self.hit_test(ix, iy)
            if oid and self.on_seg_click:
                self.on_seg_click(ix, iy, oid, "refine")
        else:
            if self.on_seg_click:
                self.on_seg_click(ix, iy, value, "point")

    # ---------- transforms ----------
    def _rotate(self, delta):
        if self.pixbuf is None:
            return
        # Overlays are registered to un-rotated image pixels; drop them so they
        # can't desync (the Segment page hides these buttons anyway).
        if self.has_seg():
            self.clear_seg(keep_mode=True)
        self.rot = (self.rot + delta) % 4
        self.reset_view()
        self._changed()

    def _flip(self, horizontal):
        if self.pixbuf is None:
            return
        if self.has_seg():
            self.clear_seg(keep_mode=True)
        if self.rot % 2 == 1:
            horizontal = not horizontal
        if horizontal:
            self.fh = not self.fh
        else:
            self.fv = not self.fv
        self.queue_draw()
        self._changed()

    def _actual_size(self, *_):
        if self.pixbuf is None:
            return
        w, h = self.get_width(), self.get_height()
        iw, ih = self._effective_size()
        if iw and ih:
            fit = min(w / iw, h / ih)
            self.zoom = 1.0 / fit if fit else 1.0
        self.ox = self.oy = 0.0
        self.queue_draw()

    # ---------- pointer / gestures ----------
    def _on_motion(self, ctrl, x, y):
        self._px, self._py = x, y
        held = self._press_obj and self._release_t0 is None
        if self._space_down or held:
            return                       # panning / holding — don't retrack hover
        if self._box_mode():
            if self._box_handle is None:  # mid-drag, the cursor stays as it was
                handle = self._handle_at(x, y)
                name = handle + "-resize" if handle else "crosshair"
                if self.get_cursor() is None or self.get_cursor().get_name() != name:
                    self.set_cursor_from_name(name)
            return
        if not (self._seg_mode == "everything" and self._seg_masks):
            return
        self._start_anim()               # hovering animates; re-arm an idle tick
        pt = self.widget_to_image(x, y)
        gen = spec = depth = 0
        if pt is not None:
            ix, iy = int(pt[0]), int(pt[1])
            gen = self.hit_test_general(ix, iy)
            spec = self.hit_test(ix, iy)
            depth = self.depth_at(ix, iy)
        self._hover_depth = depth
        if gen != self._hover_gen:
            # Entered a new object region: focus the GENERAL object and start the
            # dwell timer (the tick drills to the specific object after a while).
            self._hover_gen = gen
            self._hover_spec = spec
            self._hover_drilled = False
            self._hover_dwell_t0 = self._now() if gen else None
            self._focus(gen)                  # morph the outline into the new object
            self.queue_draw()
            if self.on_seg_hover:
                self.on_seg_hover(depth, False, self._px, self._py)
        else:
            self._hover_spec = spec
            if self._hover_drilled and self._seg_hover_id != spec:
                self._focus(spec)             # track the specific under the cursor
                self.queue_draw()
            # keep the stacked-objects badge glued to the pointer as it moves
            if self.on_seg_hover:
                self.on_seg_hover(depth, self._hover_drilled,
                                  self._px, self._py)

    def _on_leave(self, ctrl):
        self._hover_gen = self._hover_spec = 0
        self._hover_dwell_t0 = None
        self._hover_drilled = False
        if self._seg_hover_id:
            self._focus(0)                    # morph the outline away
            self.queue_draw()
        if self.on_seg_hover:
            self.on_seg_hover(0, False, self._px, self._py)

    def _on_scroll(self, ctrl, dx, dy):
        if self.pixbuf is None:
            return False
        factor = 1.0 / 1.1 if dy > 0 else 1.1
        self._zoom_at(factor, self._px, self._py)
        return True

    def _zoom_at(self, factor, cx, cy):
        w, h = self.get_width(), self.get_height()
        new = max(MIN_ZOOM, min(MAX_ZOOM, self.zoom * factor))
        f = new / self.zoom
        centre_x = w / 2 + self.ox
        centre_y = h / 2 + self.oy
        self.ox = (cx + f * (centre_x - cx)) - w / 2
        self.oy = (cy + f * (centre_y - cy)) - h / 2
        self.zoom = new
        self.queue_draw()

    def _on_drag_begin(self, gesture, x, y):
        self._ox0, self._oy0 = self.ox, self.oy
        self._drag = _Drag.PAN
        # Space+drag still pans when a drag would draw a box.
        if not self._box_mode() or self._space_down or self.pixbuf is None:
            return
        self._drag = _Drag.BOX
        self._drag_xy = (x, y)
        self._box_handle = self._handle_at(x, y)
        # A handle's drag starts from the box as it is; a new box from this point.
        self._box_from = self._box if self._box_handle else self._clamped_point(x, y)

    def _on_drag_update(self, gesture, ox, oy):
        # The same Press the release asks, so a gesture is a box or a click, not both.
        dragged = self._press.moved(ox, oy)
        if self._drag is _Drag.PAN:
            self.ox = self._ox0 + ox
            self.oy = self._oy0 + oy
            self.queue_draw()
            return
        if self._box_from is None:
            return
        if self._box_handle is None:
            if not dragged:
                return                   # still a click
            self._box_handle = "new"
        pt = self._clamped_point(self._drag_xy[0] + ox, self._drag_xy[1] + oy)
        if pt is None:
            return
        if self._box_handle == "new":
            box = (*self._box_from, *pt)
        else:
            x0, y0, x1, y1 = self._box_from
            edges = {"x0": x0, "y0": y0, "x1": x1, "y1": y1}
            ex, ey = _HANDLES[self._box_handle]
            if ex:
                edges[ex] = pt[0]
            if ey:
                edges[ey] = pt[1]
            box = (edges["x0"], edges["y0"], edges["x1"], edges["y1"])
        self._box = _normalized(box)
        self._start_anim()
        self.queue_draw()
        if self.on_box_changed:
            self.on_box_changed(self._box, BoxChange.DRAGGING)

    def _on_drag_end(self, gesture, ox, oy):
        dragged = self._drag is _Drag.BOX and self._box_handle is not None
        self._drag = _Drag.PAN
        self._box_handle = None
        self._box_from = None
        if not dragged:
            return
        x0, y0, x1, y1 = self._box
        if x1 - x0 < 1 or y1 - y0 < 1:   # flattened against the image's edge
            self._box = None
        self.queue_draw()
        if self.on_box_changed:
            self.on_box_changed(self._box, BoxChange.DONE)

    def _clamped_point(self, x, y):
        """Widget (x, y) as image px, held inside the image; None before layout."""
        pt = self.widget_to_image(x, y)
        if pt is None:
            return None
        iw, ih = self.pixbuf.get_width(), self.pixbuf.get_height()
        return (min(max(pt[0], 0.0), float(iw)), min(max(pt[1], 0.0), float(ih)))

    def image_to_widget(self, ix, iy):
        """do_snapshot's transform: image px -> widget px (or None)."""
        if self.pixbuf is None:
            return None
        w, h = self.get_width(), self.get_height()
        iw, ih = self.pixbuf.get_width(), self.pixbuf.get_height()
        ew, eh = self._effective_size()
        if not ew or not eh or not w or not h:
            return None
        scale = min(w / ew, h / eh) * self.zoom
        ux, uy = ix - iw / 2, iy - ih / 2
        if self.fh:
            ux = -ux
        if self.fv:
            uy = -uy
        for _ in range(self.rot % 4):        # each +90deg clockwise step
            ux, uy = -uy, ux
        return ux * scale + w / 2 + self.ox, uy * scale + h / 2 + self.oy

    def _handle_points(self):
        """{handle: (x, y) image px} of the box's handles."""
        x0, y0, x1, y1 = self._box
        xs = {"x0": x0, "x1": x1, None: (x0 + x1) / 2}
        ys = {"y0": y0, "y1": y1, None: (y0 + y1) / 2}
        return {name: (xs[ex], ys[ey]) for name, (ex, ey) in _HANDLES.items()}

    def _handle_at(self, x, y):
        """The box handle under widget (x, y), or None."""
        if self._box is None:
            return None
        for name, (hx, hy) in self._handle_points().items():
            at = self.image_to_widget(hx, hy)
            if at and abs(at[0] - x) <= _HANDLE_GRAB_PX and abs(at[1] - y) <= _HANDLE_GRAB_PX:
                return name
        return None

    # ---------- rendering ----------
    def _effective_size(self):
        if self.pixbuf is None:
            return 0, 0
        iw, ih = self.pixbuf.get_width(), self.pixbuf.get_height()
        return (ih, iw) if self.rot % 2 == 1 else (iw, ih)

    def _get_texture(self):
        if self._texture is None and self.pixbuf is not None:
            self._texture = Gdk.Texture.new_for_pixbuf(self.pixbuf)
        return self._texture

    def _snapshot_checker(self, snapshot, w, h):
        """The checkerboard under the image, built once per widget size.

        Its cells are about a thousand nodes: appending them one by one took
        7 ms of Python per frame at 1900x1000, and Segment animates at 60 fps.
        """
        if self._checker_size != (w, h):
            cells = Gtk.Snapshot()
            cells.append_color(self._c_light, Graphene.Rect().init(0, 0, w, h))
            cols = int(w // _CELL) + 1
            rows = int(h // _CELL) + 1
            for j in range(rows):
                for i in range(cols):
                    if (i + j) & 1:
                        cells.append_color(
                            self._c_dark,
                            Graphene.Rect().init(i * _CELL, j * _CELL, _CELL, _CELL))
            self._checker_node = cells.to_node()    # None when the widget has no area
            self._checker_size = (w, h)
        if self._checker_node is not None:
            snapshot.append_node(self._checker_node)

    def do_snapshot(self, snapshot):
        w, h = self.get_width(), self.get_height()
        self._snapshot_checker(snapshot, w, h)

        tex = self._get_texture()
        if tex is None:
            return
        iw, ih = self.pixbuf.get_width(), self.pixbuf.get_height()
        ew, eh = self._effective_size()
        if ew == 0 or eh == 0 or w <= 0 or h <= 0:
            return                       # unallocated: scale would be 0 (stroke /0)
        fit = min(w / ew, h / eh)
        scale = fit * self.zoom

        snapshot.save()
        snapshot.translate(Graphene.Point().init(w / 2 + self.ox,
                                                 h / 2 + self.oy))
        snapshot.scale(scale, scale)
        if self.rot:
            snapshot.rotate(self.rot * 90)
        snapshot.scale(-1 if self.fh else 1, -1 if self.fv else 1)
        snapshot.translate(Graphene.Point().init(-iw / 2, -ih / 2))
        rect = Graphene.Rect().init(0, 0, iw, ih)
        if self._clip_active:
            self._snapshot_composite(snapshot, tex, rect)
        else:
            compared = self._compared() if self._comparing else None
            shown = compared if compared is not None else tex
            snapshot.append_scaled_texture(shown, Gsk.ScalingFilter.TRILINEAR, rect)
            if self._fade_from is not None and self._fade_t0 is not None and not self._comparing:
                # The reveal: the picture before fades out over the new one.
                level = motion.reveal_level((self._now() - self._fade_t0) / 1000.0)
                snapshot.push_opacity(max(0.0, 1.0 - level))
                snapshot.append_scaled_texture(self._fade_from, Gsk.ScalingFilter.TRILINEAR,
                                               rect)
                snapshot.pop()
            if self._scanning and self._scan_band is not None:
                # Only the band's box is drawn, from a mask at the view's own scale: a
                # full-size band scaled down every frame costs Result its frame rate.
                band = self._scan_band
                snapshot.push_mask(Gsk.MaskMode.LUMINANCE)
                snapshot.append_texture(self._band_texture(band, scale), band.rect)
                snapshot.pop()
                motion.append_shimmer(snapshot, rect, self._scan_phase, bounds=band.rect)
                snapshot.pop()
            elif self._scanning:
                motion.append_shimmer(snapshot, rect, self._scan_phase)
            if self._seg_mode:
                if self._reveal < 1.0:      # fade + gentle scale-in of overlays
                    snapshot.push_opacity(max(0.0, self._reveal))
                    s = motion.reveal_scale(self._reveal)
                    snapshot.translate(Graphene.Point().init(iw / 2, ih / 2))
                    snapshot.scale(s, s)
                    snapshot.translate(Graphene.Point().init(-iw / 2, -ih / 2))
                    self._snapshot_seg(snapshot, rect, scale)
                    snapshot.pop()
                else:
                    self._snapshot_seg(snapshot, rect, scale)
        snapshot.restore()
        self._snapshot_tag(snapshot, w, h)

        if self.on_paint:
            self.on_paint(int(round(scale * 100)))

    def _tint(self, snapshot, tex, col, alpha, rect):
        """Draw `col` at `alpha` wherever `tex`'s luminance is set."""
        motion.append_tint(snapshot, motion.MaskLayer(tex, rect, Gsk.MaskMode.LUMINANCE),
                           col, alpha)

    def _glow(self, snapshot, tex, col, alpha, radius, rect):
        """Soft blurred halo of `col` around the masked shape."""
        motion.append_glow(snapshot, motion.MaskLayer(tex, rect, Gsk.MaskMode.LUMINANCE),
                           col, alpha, radius)

    def _ants(self, snapshot, path, col, scale):
        """Animated marching-ants stroke along `path` (image-px coords)."""
        motion.append_ants(snapshot, path, col, scale, self._ant)

    # ---------- outline morph (focus change) ----------
    def _focus(self, oid):
        """Move the hover focus to `oid`, tweening the outline from the old one."""
        if oid == self._seg_hover_id:
            return
        old = self._seg_hover_id
        self._seg_hover_id = oid
        self._begin_morph(old, oid)

    def _begin_morph(self, old, new):
        fr = self._seg_morph.get(old)
        to = self._seg_morph.get(new)
        if fr is None and to is None:
            self._morph_t0 = None
            return
        self._morph_from, self._morph_to = fr, to
        self._morph_cf = (self._seg_colors.get(old) or self._seg_colors.get(new)
                          or self._seg_point_color)
        self._morph_ct = (self._seg_colors.get(new) or self._seg_colors.get(old)
                          or self._seg_point_color)
        self._morph_sec_from = self._seg_sec_paths.get(old)
        self._morph_sec_to = self._seg_sec_paths.get(new)
        self._morph_cen_from = self._seg_centroids.get(old)
        self._morph_cen_to = self._seg_centroids.get(new)
        self._morph_t0 = self._now()
        self._start_anim()

    def _snapshot_focus_outline(self, snapshot, hover, sel, scale):
        """The hovered object's marching-ants outline. While the focus is
        changing, tween the largest ring old->new and crossfade the rest."""
        now = self._now()
        if (self._morph_t0 is not None
                and (now - self._morph_t0) / 1000.0 < motion.MORPH_MS):
            e = motion.ease_out((now - self._morph_t0) / 1000.0 / motion.MORPH_MS)
            self._draw_morph(snapshot, e, scale)
            return
        if hover and hover in self._seg_masks and hover not in sel:
            col = self._seg_colors.get(hover, self._seg_point_color)
            self._ants(snapshot, self._seg_paths.get(hover), col, scale)

    def _draw_morph(self, snapshot, e, scale):
        a, b = self._morph_from, self._morph_to
        morph = motion.Morph(a, b, self._morph_cf, self._morph_ct,
                             self._morph_cen_from or (a[0] if a else None),
                             self._morph_cen_to or (b[0] if b else None))
        step = morph.at(e)
        if step is None:
            return
        ring, col = step
        self._ants(snapshot, motion.ring_path(ring), col, scale)
        if self._morph_sec_from is not None:
            self._ants(snapshot, self._morph_sec_from,
                       motion.with_alpha(self._morph_cf, 1.0 - e), scale)
        if self._morph_sec_to is not None:
            self._ants(snapshot, self._morph_sec_to,
                       motion.with_alpha(self._morph_ct, e), scale)

    def _snapshot_seg(self, snapshot, rect, scale):
        """Faintly tint clickable objects; glow + march ants on the hovered and
        selected ones; dim everything outside the selection. GPU-side (mask
        textures as luminance masks; a Gsk.Path stroke for the ants)."""
        if self._box_mode():
            self._snapshot_point(snapshot, rect, scale)
            self._snapshot_box(snapshot, scale)
            return
        sel, hover = self._seg_selected, self._seg_hover_id
        gen, spec = self._hover_gen, self._hover_spec
        # over a stack, light up the whole (general) and the part (specific) as
        # distinct colour layers rather than one flat highlight.
        layered = (self._hover_depth >= 2 and gen and spec and gen != spec
                   and gen in self._seg_masks and spec in self._seg_masks
                   and gen not in sel and spec not in sel)
        pulse = 0.35 + 0.65 * self._pulse
        skip = {gen, spec} if layered else {hover}
        # 1. faint tint on every non-selected, non-focused object.
        for oid, tex in self._seg_masks.items():
            if oid in sel or oid in skip:
                continue
            col = self._seg_colors.get(oid)
            if col is not None:
                self._tint(snapshot, tex, col, 0.12, rect)
        # 2. dim everything outside the selection so kept objects stand out.
        if self._seg_masks and sel:
            snapshot.push_mask(Gsk.MaskMode.INVERTED_LUMINANCE)
            _append_union(snapshot, [self._seg_masks[oid] for oid in sel], rect)
            snapshot.pop()
            snapshot.push_opacity(0.55)
            snapshot.append_color(self._dim, rect)
            snapshot.pop()
            snapshot.pop()
        # 3. selected objects — glow + fill + ants, with a "pop" scale.
        for oid in sel:
            tex = self._seg_masks.get(oid)
            col = self._seg_colors.get(oid)
            if tex is None or col is None:
                continue
            pop = self._pop_scale(oid)
            snapshot.save()
            if pop != 1.0:
                cx, cy = self._seg_centroids.get(oid) or (
                    self.pixbuf.get_width() / 2, self.pixbuf.get_height() / 2)
                snapshot.translate(Graphene.Point().init(cx, cy))
                snapshot.scale(pop, pop)
                snapshot.translate(Graphene.Point().init(-cx, -cy))
            self._glow(snapshot, tex, col, 0.22 + 0.20 * self._pulse, 22.0, rect)
            self._tint(snapshot, tex, col, 0.42, rect)
            self._ants(snapshot, self._seg_paths.get(oid), col, scale)
            snapshot.restore()
        # 4. hovered (not selected). Over a stack, dim outside the whole and show
        #    whole + part as distinct layers; otherwise the single hovered object.
        #    The marching-ants outline morphs on top (see _snapshot_focus_outline).
        if layered:
            gtex, gcol = self._seg_masks[gen], self._seg_colors[gen]
            stex, scol = self._seg_masks[spec], self._seg_colors[spec]
            snapshot.push_mask(Gsk.MaskMode.INVERTED_LUMINANCE)
            snapshot.append_texture(gtex, rect)
            snapshot.pop()
            snapshot.push_opacity(0.5)
            snapshot.append_color(self._dim, rect)
            snapshot.pop()
            snapshot.pop()
            self._glow(snapshot, gtex, gcol, 0.14 * pulse, 22.0, rect)
            self._tint(snapshot, gtex, gcol, 0.18, rect)     # whole, beneath
            self._glow(snapshot, stex, scol, 0.26 * pulse, 18.0, rect)
            self._tint(snapshot, stex, scol, 0.40, rect)     # part, on top
        elif hover and hover in self._seg_masks and hover not in sel:
            col = self._seg_colors.get(hover, self._seg_point_color)
            self._glow(snapshot, self._seg_masks[hover], col, 0.28 * pulse, 20.0, rect)
            self._tint(snapshot, self._seg_masks[hover], col, 0.34, rect)
        self._snapshot_focus_outline(snapshot, hover, sel, scale)

        # Press-and-hold "swizzle": ripple inside the object + strong glow outline.
        if self._press_obj in self._seg_masks and self._press_pt:
            self._snapshot_press(snapshot, rect, scale)

    def _snapshot_point(self, snapshot, rect, scale):
        """Click to select, or an object being refined: dim everything but the
        kept objects and the current one. Kept ones get a still, solid outline;
        the current one glows, and its outline marches (or sweeps in)."""
        current = self._seg_point_tex
        shown = [tex for tex, _ in self._kept] + ([current] if current is not None else [])
        if not shown:
            return
        snapshot.push_mask(Gsk.MaskMode.INVERTED_LUMINANCE)
        _append_union(snapshot, shown, rect)
        snapshot.pop()
        snapshot.push_opacity(0.55)
        snapshot.append_color(self._dim, rect)
        snapshot.pop()
        snapshot.pop()
        col = self._seg_point_color
        for tex, path in self._kept:
            self._tint(snapshot, tex, col, 0.18, rect)
            if path is not None:
                snapshot.append_stroke(path, Gsk.Stroke.new(max(0.8, 1.8 / scale)), col)
        if current is None:
            return
        self._glow(snapshot, current, col, 0.20 + 0.18 * self._pulse, 20.0, rect)
        self._tint(snapshot, current, col, 0.30, rect)
        if (self._morph_t0 is not None
                and (self._now() - self._morph_t0) / 1000.0 < motion.MORPH_MS):
            self._draw_morph(snapshot, motion.ease_out(
                (self._now() - self._morph_t0) / 1000.0 / motion.MORPH_MS), scale)
        else:
            self._ants(snapshot, self._point_path, col, scale)

    def _snapshot_box(self, snapshot, scale):
        """The box prompt: a dashed outline over a dark under-stroke, so it
        reads on any picture, and a handle at each corner and side. Its dashes
        march while its object is being found or the box is dragged."""
        if self._box is None:
            return
        x0, y0, x1, y1 = self._box
        pb = Gsk.PathBuilder()
        pb.add_rect(Graphene.Rect().init(x0, y0, x1 - x0, y1 - y0))
        path = pb.to_path()
        under = Gdk.RGBA()
        under.red = under.green = under.blue = 0.0
        under.alpha = 0.6
        snapshot.append_stroke(path, Gsk.Stroke.new(3.4 / scale), under)
        dashes = Gsk.Stroke.new(1.8 / scale)
        dashes.set_dash([7.0 / scale, 5.0 / scale])
        dashes.set_dash_offset(-self._box_ant / scale)
        snapshot.append_stroke(path, dashes, self._seg_point_color)
        side = _HANDLE_PX / scale
        white = _rgba(1.0, 1.0, 1.0)
        for hx, hy in self._handle_points().values():
            snapshot.append_color(under, Graphene.Rect().init(
                hx - side / 2 - 1.0 / scale, hy - side / 2 - 1.0 / scale,
                side + 2.0 / scale, side + 2.0 / scale))
            snapshot.append_color(white, Graphene.Rect().init(
                hx - side / 2, hy - side / 2, side, side))

    def _snapshot_tag(self, snapshot, w, h):
        """The refined object's tag, e.g. "Refining object 3", in screen px at
        the object's top-left: what is being edited is said, not just coloured."""
        if not (self._refine_id and self._refine_label):
            return
        at = self.image_to_widget(*self._refine_anchor)
        if at is None:
            return
        layout = self.create_pango_layout(self._refine_label)
        tw, th = layout.get_pixel_size()
        pad_x, pad_y = 9.0, 3.0
        x = min(max(4.0, at[0]), max(4.0, w - tw - 2 * pad_x - 4.0))
        y = min(max(4.0, at[1] - th - 2 * pad_y - 6.0), max(4.0, h - th - 2 * pad_y - 4.0))
        bg = Graphene.Rect().init(x, y, tw + 2 * pad_x, th + 2 * pad_y)
        rounded = Gsk.RoundedRect()
        rounded.init_from_rect(bg, (th + 2 * pad_y) / 2)
        snapshot.push_rounded_clip(rounded)
        dark = Gdk.RGBA()
        dark.red = dark.green = dark.blue = 0.0
        dark.alpha = 0.72
        snapshot.append_color(dark, bg)
        snapshot.pop()
        snapshot.save()
        snapshot.translate(Graphene.Point().init(x + pad_x, y + pad_y))
        snapshot.append_layout(layout, _rgba(1.0, 1.0, 1.0))
        snapshot.restore()

    def _snapshot_press(self, snapshot, rect, scale):
        """The press "swizzle": a slight press-scale, an intensified glow that
        decays after release, and expanding waves clipped to the object. Waves
        spawn every PRESS_SPAWN_MS while held; each lives PRESS_WAVE_MS — so a
        quick tap still plays one full wave that outlives the click."""
        oid = self._press_obj
        tex = self._seg_masks[oid]
        col = self._seg_colors.get(oid, self._seg_point_color)
        now = self._now()
        held = self._release_t0 is None
        age_ms = (now - self._press_t0) / 1000.0
        frame = motion.ripple(age_ms, None if held else
                              (self._release_t0 - self._press_t0) / 1000.0)
        fade = frame.fade
        # press-scale: dipped while held, springs back to 1.0 (with overshoot).
        sc = frame.scale
        iw, ih = self.pixbuf.get_width(), self.pixbuf.get_height()
        cx, cy = self._seg_centroids.get(oid) or (iw / 2, ih / 2)
        snapshot.save()
        if abs(sc - 1.0) > 1e-4:
            snapshot.translate(Graphene.Point().init(cx, cy))
            snapshot.scale(sc, sc)
            snapshot.translate(Graphene.Point().init(-cx, -cy))
        # intensified glow + bright fill + ants (all decay after release)
        glow_a = (0.34 + 0.24 * self._pulse) if held else 0.40 * fade
        self._glow(snapshot, tex, col, glow_a, 26.0, rect)
        self._tint(snapshot, tex, col, 0.30 * (1.0 if held else fade), rect)
        ant_col = col
        if not held and fade < 1.0:                     # fade the outline out too
            ant_col = Gdk.RGBA()
            ant_col.red, ant_col.green, ant_col.blue = col.red, col.green, col.blue
            ant_col.alpha = col.alpha * fade
        self._ants(snapshot, self._seg_paths.get(oid), ant_col, scale)
        # expanding waves from the press point, clipped to the object
        snapshot.push_mask(Gsk.MaskMode.LUMINANCE)
        snapshot.append_texture(tex, rect)              # clip content to object
        snapshot.pop()
        motion.append_waves(snapshot, frame.waves, self._press_pt,
                            self._seg_radius.get(oid, 160.0), scale)
        snapshot.pop()
        snapshot.restore()

    def _snapshot_composite(self, snapshot, tex, rect):
        """Result-panel preview: the source clipped to the union of selected
        object masks (over the checkerboard), optionally on a solid background."""
        if not self._clip_masks:
            return
        if self._clip_bg is not None:
            snapshot.push_mask(Gsk.MaskMode.LUMINANCE)
            for m in self._clip_masks:
                snapshot.append_texture(m, rect)
            snapshot.pop()
            snapshot.append_color(self._clip_bg, rect)
            snapshot.pop()
        snapshot.push_mask(Gsk.MaskMode.LUMINANCE)
        for m in self._clip_masks:
            snapshot.append_texture(m, rect)            # union mask
        snapshot.pop()
        snapshot.append_scaled_texture(tex, Gsk.ScalingFilter.TRILINEAR, rect)
        snapshot.pop()

    def _changed(self):
        if self._on_change:
            self._on_change()
