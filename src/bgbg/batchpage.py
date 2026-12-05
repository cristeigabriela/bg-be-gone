"""The Batch page: a folder's images in a gallery, how to write them, and Run.

The window (app.py) owns the worker and every request sent to it. This page
builds its batch, thumbnail and preview requests and shows their replies; it
reaches the window only through BatchHost.

Top to bottom: the folders and the rename pattern; the gallery beside the
Output card and its live preview; the run bar. The page's output choices are
its own, remembered apart from the Single page's.
"""

import enum
import logging
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from gi.repository import Adw, Gdk, GLib, Gtk, Pango

import background
import batchformat
import batchnames
import formats
import keycaps
import offmain
from batchformat import BatchFormat
from edgequality import EDGE_KEY, SEE_THROUGH_WARN, STOPS, EdgeQuality, at
from gallery import Conversion, Editing, Gallery, Selection, Thumbnails, TileState, WorkerQueue
from widgets import AspectBin, action_bar, pill_button, primary_button

_log = logging.getLogger("bgbg")

# The preview art (tools/make_preview_art.py): a photo and its exact cut-out,
# named as the worker's recomposite op reads them from a keep_dir.
PREVIEW_ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "preview")

DEFAULT_PATTERN = "{name}_nobg"
_PATTERN_HINT = (
    "<small>Tokens: <tt>{name}</tt> the file's name, <tt>{n}</tt> its number "
    "in the run. A name that's taken gets a number, so nothing is "
    "overwritten.</small>"
)
# Failed files a summary lists by name, so the dialog fits on screen.
_MAX_LISTED = 15
# The rename example's widest, in characters: a typical "photo.jpg → photo_nobg.png
# (JPEG has no transparency)" shows whole, and the pattern keeps room to be typed.
_EXAMPLE_WIDTH_CHARS = 60
# The Output card's width: room for [Original | PNG | WebP | JPEG] beside its row title.
_OUTPUT_CARD_WIDTH = 330
# The gallery's crossfade over the empty state: libadwaita's 200 ms, as a tab change's.
_GALLERY_FADE_MS = 200
# The preview's shape, the art's 720x480, and the narrowest it asks to be: it
# takes the card's width, so it never widens the card itself.
_PREVIEW_RATIO, _PREVIEW_MIN_WIDTH = 1.5, 120


class BatchHost(Protocol):
    """What the page needs from the window; app.Window provides it."""

    tmpdir: str

    def run_batch(self, req: dict) -> int:
        """Send a batch and mark the window busy; the request id, or -1."""

    def cancel_batch(self) -> None: ...

    def send_batch_thumb(self, req: dict) -> int:
        """Send a thumbnail conversion; replies go to on_thumb_reply."""

    def send_batch_preview(self, req: dict) -> int:
        """Send a preview render; replies go to BatchPreview.on_reply."""

    def batch_model(self) -> str:
        """The background-removal model the sidebar picks."""

    def batch_edge_quality(self) -> EdgeQuality:
        """The window's Edge quality, which Single and Segment use too."""

    def set_edge_quality(self, quality: EdgeQuality) -> None:
        """Change the window's Edge quality, as the Output card's Edges row did."""

    def worker_is_up(self) -> bool: ...

    def is_busy(self) -> bool:
        """Whether a Single or Batch job holds the worker."""

    def setting(self, key: str):
        """A remembered value, or None."""

    def remembered_folder(self, key: str):
        """A remembered folder that still exists, as a Gio.File, or None."""

    def remember(self, **values) -> None: ...

    def open_folder(self, path: str) -> None: ...

    def toast(self, text: str, button: str = "", clicked: Callable[[], None] | None = None) -> Any:
        """Show a toast; with ``button``, clicked() runs on it. Returns the Adw.Toast."""


class Background(enum.Enum):
    """What a batch puts behind each cut-out."""

    REMOVE = "remove"  # nothing: transparent
    BLUR = "blur"  # the photo itself, blurred
    COLOUR = "colour"  # one flat colour


class Run(enum.Enum):
    IDLE = "idle"
    RUNNING = "running"


class Cancel(enum.Enum):
    """Whether the window offers to cancel the job it runs."""

    OFFERED = "offered"
    NOT_OFFERED = "not_offered"


class _RowChange(enum.Enum):
    """Who changes the Edges row: the user picking a level, which the window takes,
    or the window showing its own, which mustn't echo back to it."""

    PICKED = "picked"
    SHOWN = "shown"


_ORIGINAL_TOOLTIP = (
    "Each image keeps its own format, or becomes PNG when that can't hold the result"
)

# Colours offered beside the custom colour button: (tooltip, "#rrggbb").
SWATCHES = (("White", "#ffffff"), ("Black", "#000000"), ("Green screen", "#00b140"))


@dataclass(frozen=True)
class _ExampleAsk:
    """What the rename example names: everything its lookup reads, so a
    lookup that finishes after any of it changed is known to be stale."""

    source: str  # the run's first image, or a stand-in name
    stem: str  # its result's name, before a number or suffix
    choice: BatchFormat  # what a run writes stills as; an animation keeps its own
    alpha: formats.Alpha
    outdir: str | None
    sources: tuple  # the run's images: their names are taken too


@dataclass(frozen=True)
class Output:
    """How a batch writes each image: the Output card's choices."""

    background: Background
    colour: str  # "#rrggbb", for Background.COLOUR
    blur: int
    chosen: BatchFormat  # the format picked; `format` is what is written

    @property
    def bg(self):
        """The worker's background setting."""
        if self.background is Background.REMOVE:
            return "transparent"
        if self.background is Background.BLUR:
            return "blur"
        return self.colour

    @property
    def alpha(self):
        if self.background is Background.REMOVE:
            return formats.Alpha.TRANSPARENT
        return formats.Alpha.FLATTENED

    @property
    def format(self):
        """The chosen format, or PNG while it can't keep the transparency
        (JPEG with Remove). The choice comes back with a flat background."""
        return batchformat.written_choice(self.chosen, self.alpha)

    def look(self):
        """What the preview depends on: the format doesn't show on it."""
        return (self.bg, self.blur if self.background is Background.BLUR else 0)


DEFAULT_OUTPUT = Output(
    Background.REMOVE, "#ffffff", background.STRENGTH_DEFAULT, BatchFormat.ORIGINAL
)


def _hex(rgba):
    return "#%02x%02x%02x" % (
        round(rgba.red * 255),
        round(rgba.green * 255),
        round(rgba.blue * 255),
    )


def _restored_output(setting):
    """The remembered Output choices; each bad or missing one keeps its default."""
    d = DEFAULT_OUTPUT
    behind = next((b for b in Background if b.value == setting("batch_background")), d.background)
    colour = d.colour
    rgba = Gdk.RGBA()
    if isinstance(setting("batch_colour"), str) and rgba.parse(setting("batch_colour")):
        colour = _hex(rgba)
    blur = setting("batch_blur_strength")
    if not (isinstance(blur, (int, float)) and not isinstance(blur, bool) and math.isfinite(blur)):
        blur = d.blur
    blur = int(min(max(blur, background.STRENGTH_MIN), background.STRENGTH_MAX))
    return Output(behind, colour, blur, batchformat.restored_choice(setting))


def scan_folder(folder):
    """The images in `folder`, by name: [(path, formats.Animation)].

    Hidden files are left out, as the worker's own folder scan leaves them
    out: a batch's unfinished part files are hidden. Each file is judged by
    its structure, as the worker judges it by content.
    """
    found = []
    with os.scandir(folder) as entries:
        for entry in entries:
            if entry.name.startswith(".") or not entry.is_file():
                continue
            fmt = formats.format_of(entry.name)
            if fmt is None:
                continue
            found.append((entry.path, formats.animation_in(entry.path)))
    found.sort(key=lambda image: os.path.basename(image[0]).casefold())
    return found


def _count_text(images):
    """'26 images · 2 animated'."""
    animated = sum(1 for _, a in images if a is formats.Animation.ANIMATED)
    text = "1 image" if len(images) == 1 else "%d images" % len(images)
    if animated:
        text += " · %d animated" % animated
    return text


class BatchPreview:
    """The Output card's picture: what a batch writes, shown on the preview art.

    A change waits DEBOUNCE_MS to settle, and only the latest choices are
    rendered: one request is out at a time, and when it answers, the newest
    choices go next if they changed meanwhile.
    """

    DEBOUNCE_MS = 150

    def __init__(self, host, picture):
        self._host = host
        self._picture = picture
        self._wanted = None  # the Output to show
        self._sent = None  # (look, png path) of the request out
        self._shown = None  # the look on screen
        self._shown_file = None
        self._rid = None
        self._timer = 0
        self._made = 0

    def show(self, output):
        self._wanted = output
        if self._timer:
            GLib.source_remove(self._timer)
        self._timer = GLib.timeout_add(self.DEBOUNCE_MS, self._settled)

    def _settled(self):
        self._timer = 0
        if self._rid is None:
            self._send()
        return False

    def _send(self):
        """Ask the worker to render the wanted look, unless it is on screen.

        The worker re-composites the preview art as it re-composites a kept
        Generate result, through the compositing a batch writes with.
        """
        if self._wanted is None or self._wanted.look() == self._shown:
            return
        look = self._wanted.look()
        self._made += 1
        path = os.path.join(self._host.tmpdir, "batch-preview-%d.png" % self._made)
        rid = self._host.send_batch_preview(
            {
                "op": "recomposite",
                "keep_dir": PREVIEW_ART,
                "output": path,
                "bg": self._wanted.bg,
                "blur": self._wanted.blur,
            }
        )
        if rid < 0:
            return  # no worker: worker_ready() asks again
        self._rid, self._sent = rid, (look, path)

    def on_reply(self, rid, msg):
        if rid != self._rid:
            return
        self._rid = None
        look, path = self._sent
        # A transparent result also gets a checkered copy to show, as in Single.
        written = (path, path + ".preview.png")
        if msg["type"] != "recomposited":
            _log.warning("the batch preview failed: %s", msg.get("message"))
            for f in written:
                _remove_quietly(f)
            self._send_if_changed(look)
            return
        shown = msg["preview"]

        def decode():
            return Gdk.Texture.new_from_filename(shown)

        def decoded(result):
            for f in written:
                _remove_quietly(f)
            if isinstance(result, Exception):
                _log.warning("can't show the batch preview %s: %s", shown, result)
            else:
                self._picture.set_paintable(result)
                self._shown = look
            self._send_if_changed(look)

        offmain.run(decode, decoded)

    def _send_if_changed(self, look):
        if self._rid is None and self._wanted is not None and self._wanted.look() != look:
            self._send()

    def requests_lost(self):
        self._rid = None

    def worker_ready(self):
        if self._rid is None:
            self._send()


def _remove_quietly(path):
    try:
        os.remove(path)
    except OSError:
        pass


_CSS = """
gridview.batch-gallery { background: none; }
gridview.batch-gallery > child { padding: 5px; background: none; border-radius: 17px; }
.batch-tile {
  border-radius: 14px;
  border: 3px solid transparent;
  background-color: alpha(currentColor, 0.07);
}
.batch-tile.kept { border-color: @accent_bg_color; }
.batch-tile.left-out .tile-picture { opacity: 0.35; }
.tile-name {
  padding: 16px 8px 5px;
  color: white; font-size: 0.85em;
  background-image: linear-gradient(to top, alpha(black, 0.7), alpha(black, 0));
  opacity: 0;
  transition: opacity 200ms cubic-bezier(0.25, 0.46, 0.45, 0.94);   /* libadwaita's hover fade */
}
.batch-tile:hover .tile-name { opacity: 1; }
.tile-check {
  margin: 5px; padding: 2px; border-radius: 999px;
  background-color: alpha(black, 0.35);
}
.tile-flip { margin: 5px; min-width: 28px; min-height: 28px; padding: 0; }
.tile-badge {
  margin: 6px; padding: 2px 8px; border-radius: 999px;
  background-color: alpha(black, 0.65); color: white;
  font-size: 0.78em; font-weight: bold;
}
.tile-state {
  margin: 6px; padding: 6px; border-radius: 999px;
  background-color: alpha(black, 0.6); color: white;
  box-shadow: 0 2px 8px alpha(black, 0.3);
}
.tile-state.done { background-color: @accent_bg_color; color: @accent_fg_color; }
.tile-state.failed { background-color: @error_bg_color; color: @error_fg_color; }
.more-tile {
  border-radius: 14px;
  border: 2px dashed alpha(currentColor, 0.25);
}
.batch-preview {
  border-radius: 12px;
  border: 1px solid alpha(currentColor, 0.15);
  background-color: alpha(currentColor, 0.07);
}
.batch-output { padding: 12px; }
button.swatch {
  min-width: 24px; min-height: 24px; padding: 0; border-radius: 999px;
  border: 1px solid alpha(currentColor, 0.35);
}
button.swatch image { -gtk-icon-size: 14px; }
"""
_css_loaded = False


def _load_css():
    """The page's own look, added once beside the app's."""
    global _css_loaded
    if _css_loaded:
        return
    provider = Gtk.CssProvider()
    css = _CSS + "".join(
        "button.swatch-%d { background: %s; color: %s; }\n"
        % (i, colour, "white" if colour == "#000000" else "black")
        for i, (_, colour) in enumerate(SWATCHES)
    )
    provider.load_from_string(css)
    Gtk.StyleContext.add_provider_for_display(
        Gdk.Display.get_default(), provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
    )
    _css_loaded = True


class BatchPage:
    """The Batch page's widgets and state. `widget` goes into the window's stack."""

    def __init__(self, host: BatchHost):
        self._host = host
        _load_css()
        self._thumbs = Thumbnails(host.tmpdir, self._convert_for_thumbnail)
        self.gallery = Gallery(self._thumbs, self._on_selection_changed)
        self.input: str | None = None
        self.output: str | None = None
        self._images = []  # the scanned folder: [(path, Animation)]
        self._scanned = None  # the folder the gallery shows, once read
        self._chosen = DEFAULT_OUTPUT.chosen  # the format last picked; see _read_output
        self._format_handler = 0
        self._example_wanted = None  # the newest _ExampleAsk, or None
        self._example_resolving = None  # the _ExampleAsk being looked up, if one is
        self._scan_token = None
        self._run = Run.IDLE
        self._runs = 0  # runs so far, to name each one's thumbnail folder
        self._last_outdir = None  # where the last run wrote
        # Each finished file's (source format, batchformat.Reason), this run.
        self._run_reasons = []
        # This run's files a refine made partly see-through, and animations kept at Soft.
        self._run_see_through = []
        self._run_kept_soft = []
        self._edges_change = _RowChange.PICKED  # SHOWN while show_edge_quality sets it
        self._thumb_jobs = {}  # request id -> done(ok)
        self._cancel = Cancel.NOT_OFFERED
        self._out = DEFAULT_OUTPUT
        self._restoring = True
        # Detached: the window's footer shows the page's status.
        self.status = Gtk.Label(xalign=0, label="")
        self.widget = self._build()
        self.preview = BatchPreview(host, self._preview_picture)
        self._sync()

    # ---------- building ----------
    def _build(self):
        page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        for side in ("top", "bottom", "start", "end"):
            getattr(page, "set_margin_" + side)(10)
        page.append(self._build_folders())
        middle = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        middle.set_vexpand(True)
        middle.append(self._build_gallery())
        middle.append(self._build_output())
        page.append(middle)
        page.append(self._build_run_bar())
        return page

    def _build_folders(self):
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        grp = Adw.PreferencesGroup()
        self.in_row = Adw.ActionRow(title="Input folder", subtitle="Not set — or drop one here")
        self.in_row.set_subtitle_lines(1)
        self.count_label = Gtk.Label()
        self.count_label.add_css_class("dim-label")
        self.count_label.set_valign(Gtk.Align.CENTER)
        self.in_row.add_suffix(self.count_label)
        self.in_btn = Gtk.Button(label="Choose…", valign=Gtk.Align.CENTER)
        self.in_btn.connect("clicked", self._on_pick_input)
        self.in_row.add_suffix(self.in_btn)
        grp.add(self.in_row)

        self.out_row = Adw.ActionRow(title="Output folder", subtitle="Not set")
        self.out_row.set_subtitle_lines(1)
        self.out_btn = Gtk.Button(label="Choose…", valign=Gtk.Align.CENTER)
        self.out_btn.connect("clicked", self._on_pick_output)
        self.out_row.add_suffix(self.out_btn)
        grp.add(self.out_row)

        self.pattern_row = Adw.EntryRow(title="Rename pattern")
        self.pattern_row.set_text(DEFAULT_PATTERN)
        # Cut short in the middle, keeping the source's start and the result's
        # end: a long file name would otherwise widen the window past the screen.
        self.example = Gtk.Label(
            ellipsize=Pango.EllipsizeMode.MIDDLE, max_width_chars=_EXAMPLE_WIDTH_CHARS
        )
        self.example.add_css_class("dim-label")
        self.example.add_css_class("monospace")
        self.example.set_valign(Gtk.Align.CENTER)
        self.pattern_row.add_suffix(self.example)
        self.pattern_row.connect("changed", lambda *_: self._on_pattern_changed())
        grp.add(self.pattern_row)
        # A long folder path would otherwise ask the window for its whole
        # width, and the sidebar is what gives way.
        narrow = Gtk.ScrolledWindow(
            hscrollbar_policy=Gtk.PolicyType.NEVER,
            vscrollbar_policy=Gtk.PolicyType.NEVER,
            propagate_natural_height=True,
        )
        narrow.set_child(grp)
        box.append(narrow)

        self.pattern_hint = Gtk.Label(xalign=0, wrap=True)
        self.pattern_hint.add_css_class("dim-label")
        self.pattern_hint.set_markup(_PATTERN_HINT)
        box.append(self.pattern_hint)
        return box

    def _build_gallery(self):
        column = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        column.set_hexpand(True)
        head = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        title = Gtk.Label(label="Images", xalign=0)
        title.add_css_class("heading")
        head.append(title)
        self.selected_label = Gtk.Label(xalign=0)
        self.selected_label.add_css_class("dim-label")
        head.append(self.selected_label)
        spacer = Gtk.Box()
        spacer.set_hexpand(True)
        head.append(spacer)
        self.all_btn = Gtk.Button(label="Select all")
        self.all_btn.add_css_class("flat")
        self.all_btn.connect("clicked", lambda *_: self.gallery.select_all(Selection.KEPT))
        self.none_btn = Gtk.Button(label="Select none")
        self.none_btn.add_css_class("flat")
        self.none_btn.connect("clicked", lambda *_: self.gallery.select_all(Selection.LEFT_OUT))
        head.append(self.all_btn)
        head.append(self.none_btn)
        column.append(head)

        # The folder's images fade in over the empty state, as a tab's page does.
        self.gallery_stack = Gtk.Stack(
            transition_type=Gtk.StackTransitionType.CROSSFADE, transition_duration=_GALLERY_FADE_MS
        )
        self.gallery_stack.set_vexpand(True)
        self.empty = Adw.StatusPage(
            icon_name="folder-pictures-symbolic",
            title="Choose or drop a folder",
            description="Its images show up here. Untick the ones to leave out.",
        )
        self.empty.add_css_class("compact")
        self.gallery_stack.add_named(self.empty, "empty")
        scroller = Gtk.ScrolledWindow(hscrollbar_policy=Gtk.PolicyType.NEVER)
        scroller.set_child(self.gallery.view)
        self.gallery_stack.add_named(scroller, "grid")
        column.append(self.gallery_stack)
        return column

    def _build_output(self):
        card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        card.add_css_class("card")
        card.add_css_class("batch-output")
        title = Gtk.Label(label="Output", xalign=0)
        title.add_css_class("heading")
        card.append(title)

        self._preview_picture = Gtk.Picture(content_fit=Gtk.ContentFit.COVER, can_shrink=True)
        self._preview_picture.set_tooltip_text(
            "What a batch writes, on a sample picture: only the background changes"
        )
        # The art's 3:2 at the card's width, whatever rows sit below it: when
        # the window is short, the card scrolls instead of the picture shrinking.
        frame = AspectBin(
            self._preview_picture,
            ratio=_PREVIEW_RATIO,
            min_width=_PREVIEW_MIN_WIDTH,
            natural_width=_PREVIEW_MIN_WIDTH,
        )
        frame.add_css_class("batch-preview")
        frame.set_overflow(Gtk.Overflow.HIDDEN)
        card.append(frame)

        self.bg_toggle = Adw.ToggleGroup()
        self.bg_toggle.add(
            Adw.Toggle(
                name=Background.REMOVE.value, label="Remove", tooltip="Transparent background"
            )
        )
        self.bg_toggle.add(
            Adw.Toggle(
                name=Background.BLUR.value,
                label="Blur",
                tooltip="Keep the photo, blur its background",
            )
        )
        self.bg_toggle.add(
            Adw.Toggle(
                name=Background.COLOUR.value,
                label="Color",
                tooltip="Put the subject on a flat color",
            )
        )
        self.bg_toggle.set_homogeneous(True)
        card.append(self.bg_toggle)

        rows = Gtk.ListBox(selection_mode=Gtk.SelectionMode.NONE)
        rows.add_css_class("boxed-list")
        self.blur_row = Adw.SpinRow(
            title="Blur strength",
            adjustment=Gtk.Adjustment(
                value=DEFAULT_OUTPUT.blur,
                lower=background.STRENGTH_MIN,
                upper=background.STRENGTH_MAX,
                step_increment=1,
                page_increment=5,
            ),
        )
        rows.append(self.blur_row)

        self.colour_row = Adw.ActionRow(title="Color")
        self._swatches = []
        for i, (name, colour) in enumerate(SWATCHES):
            swatch = Gtk.Button(valign=Gtk.Align.CENTER)
            swatch.add_css_class("swatch")
            swatch.add_css_class("swatch-%d" % i)
            swatch.set_tooltip_text(name)
            mark = Gtk.Image.new_from_icon_name("object-select-symbolic")
            swatch.set_child(mark)
            swatch.connect("clicked", lambda _b, c=colour: self._set_colour(c))
            self.colour_row.add_suffix(swatch)
            self._swatches.append((colour, mark))
        self.colour_btn = Gtk.ColorDialogButton.new(Gtk.ColorDialog(with_alpha=False))
        self.colour_btn.set_valign(Gtk.Align.CENTER)
        self.colour_btn.set_tooltip_text("Any color")
        self.colour_row.add_suffix(self.colour_btn)
        rows.append(self.colour_row)

        self.format_row = Adw.ActionRow(title="Format")
        self.format_toggle = Adw.ToggleGroup(valign=Gtk.Align.CENTER)
        for choice in BatchFormat:
            toggle = Adw.Toggle(name=choice.value, label=batchformat.label(choice))
            if choice is BatchFormat.ORIGINAL:
                toggle.set_tooltip(_ORIGINAL_TOOLTIP)
            self.format_toggle.add(toggle)
        self.format_row.add_suffix(self.format_toggle)
        rows.append(self.format_row)

        # Edge quality, for every still of the run: the window's one setting.
        self.edges_row = Adw.ComboRow(
            title="Edges", model=Gtk.StringList.new([q.label for q in STOPS])
        )
        self.edges_row.connect("notify::selected", lambda *_: self._on_edges_picked())
        rows.append(self.edges_row)
        card.append(rows)

        self.format_hint = Gtk.Label(xalign=0, wrap=True)
        self.format_hint.add_css_class("dim-label")
        self.format_hint.add_css_class("caption")
        card.append(self.format_hint)

        # An animation is written as one again, so the format above is for stills.
        self.animation_hint = Gtk.Label(
            label="Animations keep their own format.", xalign=0, wrap=True, visible=False
        )
        self.animation_hint.add_css_class("dim-label")
        self.animation_hint.add_css_class("caption")
        card.append(self.animation_hint)

        self.output_card = card
        scroller = Gtk.ScrolledWindow(
            hscrollbar_policy=Gtk.PolicyType.NEVER, propagate_natural_height=True
        )
        scroller.set_child(card)
        scroller.set_size_request(_OUTPUT_CARD_WIDTH, -1)
        scroller.set_valign(Gtk.Align.START)
        return scroller

    def _build_run_bar(self):
        self.run_btn = primary_button("Run batch", icon="view-grid-symbolic")
        keycaps.set_tooltip(self.run_btn, "Run the batch ({Ctrl+Enter})")
        self.run_btn.connect("clicked", lambda *_: self.run())
        self.cancel_btn = pill_button("Cancel")
        self.cancel_btn.connect("clicked", lambda *_: self._host.cancel_batch())
        self.open_btn = Gtk.Button()
        self.open_btn.set_child(
            Adw.ButtonContent(icon_name="folder-open-symbolic", label="Open output folder")
        )
        self.open_btn.add_css_class("pill")
        self.open_btn.set_visible(False)
        self.open_btn.connect("clicked", lambda *_: self._host.open_folder(self._last_outdir))
        bar, _status, self.spinner = action_bar(
            primary=self.run_btn, cancel=self.cancel_btn, save=self.open_btn
        )
        return bar

    # ---------- remembered choices ----------
    def restore(self):
        """Put back the last launch's folders and Output choices, then save each
        change. The handlers connect after, so restoring writes nothing."""
        for key in ("batch_input", "batch_output"):
            folder = self._host.remembered_folder(key)
            if folder is not None:
                self._set_folder(key, folder.get_path())
        self._show_output(_restored_output(self._host.setting))
        self.bg_toggle.connect("notify::active-name", lambda *_: self._on_output_changed())
        self._format_handler = self.format_toggle.connect(
            "notify::active-name", lambda *_: self._on_format_picked()
        )
        self.blur_row.connect("notify::value", lambda *_: self._on_output_changed())
        self.colour_btn.connect("notify::rgba", lambda *_: self._on_output_changed())
        self._restoring = False
        self._on_output_changed()

    def _show_output(self, out):
        """Set the Output card's widgets to `out`."""
        self.bg_toggle.set_active_name(out.background.value)
        self.blur_row.set_value(out.blur)
        rgba = Gdk.RGBA()
        rgba.parse(out.colour)
        self.colour_btn.set_rgba(rgba)
        self.format_toggle.set_active_name(out.chosen.value)
        self._chosen = out.chosen
        self._out = out

    def _on_format_picked(self):
        """The person picked a format: the one kept, whatever the background."""
        picked = self.format_toggle.get_active_name()
        self._chosen = next((c for c in BatchFormat if c.value == picked), DEFAULT_OUTPUT.chosen)
        self._on_output_changed()

    def _read_output(self):
        """The Output card's choices: its widgets, and the format last picked.

        The format toggle shows what a run writes, which follows the
        background; the format picked is kept apart, so JPEG comes back
        with a flat background after a turn through Remove.
        """
        behind = Background(self.bg_toggle.get_active_name() or Background.REMOVE.value)
        return Output(
            behind, _hex(self.colour_btn.get_rgba()), int(self.blur_row.get_value()), self._chosen
        )

    def _on_output_changed(self):
        if self._restoring:
            return
        out = self._read_output()
        self._out = out
        self.blur_row.set_visible(out.background is Background.BLUR)
        self.colour_row.set_visible(out.background is Background.COLOUR)
        for colour, mark in self._swatches:
            mark.set_visible(colour == out.colour)
        # JPEG can't hold the transparency: offered only on a flat background.
        # Enabled before it's shown, and disabled only once it isn't: the group
        # won't show a disabled toggle, and picks another itself if the shown
        # one is disabled.
        jpeg = self.format_toggle.get_toggle_by_name(BatchFormat.JPEG.value)
        flat = out.alpha is formats.Alpha.FLATTENED
        if flat:
            jpeg.set_enabled(True)
        shown = out.format.value
        if self.format_toggle.get_active_name() != shown:
            # Showing what a run writes isn't the person picking a format.
            with self.format_toggle.handler_block(self._format_handler):
                self.format_toggle.set_active_name(shown)
        if not flat:
            jpeg.set_enabled(False)
        self._host.remember(
            batch_background=out.background.value,
            batch_colour=out.colour,
            batch_blur_strength=out.blur,
            **batchformat.format_settings(out.chosen),
        )
        self.preview.show(out)
        self._update_format_hint()
        self._update_example()

    def _update_format_hint(self) -> None:
        """Say what the Format row can't do as asked: JPEG while the result
        is transparent, or, with Original, the selected stills that become PNG."""
        out = self._out
        if out.format is not out.chosen:
            hint = (
                "JPEG can't keep a transparent background, so this writes PNG. "
                "Pick Blur or Color to write JPEG."
            )
        elif out.chosen is BatchFormat.ORIGINAL:
            targets = (
                batchformat.still_target(item.path, out.chosen, out.alpha)
                for item in self.gallery.selected()
                if item.animation is formats.Animation.STILL
            )
            hint = batchformat.changes_note((t.source, t.reason) for t in targets)
        else:
            hint = ""
        self.format_hint.set_text(hint)
        self.format_hint.set_visible(bool(hint))

    def _set_colour(self, colour):
        rgba = Gdk.RGBA()
        rgba.parse(colour)
        self.colour_btn.set_rgba(rgba)

    # ---------- folders ----------
    def _on_pick_input(self, *_):
        self._pick_folder("Input folder", ("batch_input",), "batch_input")

    def _on_pick_output(self, *_):
        self._pick_folder("Output folder", ("batch_output", "batch_input"), "batch_output")

    def _pick_folder(self, title, starts, key):
        dlg = Gtk.FileDialog(title=title)
        start = next((f for f in map(self._host.remembered_folder, starts) if f), None)
        if start is not None:
            dlg.set_initial_folder(start)

        def done(d, res):
            try:
                f = d.select_folder_finish(res)
            except GLib.Error:
                return
            self._set_folder(key, f.get_path())

        dlg.select_folder(self.widget.get_root(), None, done)

    def set_input(self, folder):
        """A folder dropped on the page or picked: show its images."""
        if self._run is Run.RUNNING:
            self._host.toast("A batch is running: change the folder once it's done.")
            return
        self._set_folder("batch_input", folder)
        self.status.set_text("Input folder: " + folder)

    def _set_folder(self, key, folder):
        self._host.remember(**{key: folder})
        if key == "batch_output":
            self.output = folder
            self.out_row.set_subtitle(folder)
            self._update_example()
            self._sync()
            return
        self.input = folder
        self.in_row.set_subtitle(folder)
        self.count_label.set_text("Reading…")
        # Until this scan is in, the gallery shows no folder, so Run can't send
        # the last folder's images with this one's name.
        self._scanned = None
        self.gallery.set_images([])
        self.empty.set_title("Reading the folder…")
        self.empty.set_description("")
        self.gallery_stack.set_visible_child_name("empty")
        token = self._scan_token = object()

        def scanned(result):
            if self._scan_token is not token:
                return  # another folder was picked meanwhile
            images = [] if isinstance(result, Exception) else result
            self._images = images
            self._scanned = folder
            self.count_label.set_text(_count_text(images))
            self.animation_hint.set_visible(any(a is formats.Animation.ANIMATED for _, a in images))
            self.gallery.set_images(images)
            if images:
                self.gallery_stack.set_visible_child_name("grid")
                return
            if isinstance(result, Exception):
                _log.warning("can't read the folder %s", folder, exc_info=result)
                reason = getattr(result, "strerror", None) or str(result)
                self.empty.set_title("Can't read this folder")
                self.empty.set_description(reason)
                self.status.set_text("Can't read %s: %s." % (folder, reason))
            else:
                self.empty.set_title("No images here")
                self.empty.set_description(
                    "bg-be-gone reads PNG, JPEG, WebP, AVIF, HEIC, TIFF, BMP and GIF."
                )
            self.gallery_stack.set_visible_child_name("empty")

        offmain.run(lambda: scan_folder(folder), scanned)

    # ---------- the rename pattern ----------
    def _pattern(self):
        return self.pattern_row.get_text().strip() or DEFAULT_PATTERN

    def _pattern_problem(self):
        """Why the rename pattern can't name files, or None."""
        try:
            batchnames.check_pattern(self._pattern())
        except batchnames.BatchPatternError as e:
            return e.user_message
        return None

    def _on_pattern_changed(self):
        problem = self._pattern_problem()
        if problem:
            self.pattern_row.add_css_class("error")
            self.pattern_hint.set_text(problem)
        else:
            self.pattern_row.remove_css_class("error")
            self.pattern_hint.set_markup(_PATTERN_HINT)
        self._update_example()
        self._sync()

    def _update_example(self):
        """'cat.jpg → cat_nobg.png' for the run's first image, with the name the
        run would give it now, taken names and all, and why its format
        changed, if it did: '(JPEG has no transparency)'.

        Finding that name asks the disk about each taken one, which on a
        network share is slow, so it's done off the UI thread: one lookup at
        a time, and the newest ask goes next, if any came meanwhile.
        """
        if self._pattern_problem():
            self._example_wanted = None
            self.example.set_text("")
            return
        selected = self.gallery.selected()
        source = selected[0].path if selected else "photo.jpg"
        self._example_wanted = _ExampleAsk(
            source,
            batchnames.stem_for(self._pattern(), source, 1),
            self._out.format,
            self._out.alpha,
            self.output,
            tuple(item.path for item in selected),
        )
        if self._example_resolving is None:
            self._resolve_example()

    def _resolve_example(self):
        ask = self._example_resolving = self._example_wanted
        if ask is None:
            return

        def resolve():
            # Read from the file, as the run decides: an animation keeps its format.
            target = batchformat.batch_target(ask.source, ask.choice, ask.alpha)
            plain = ask.stem + target.suffix
            if not ask.outdir:
                return target, plain, batchnames.Change.NONE
            taken = batchnames.taken_by(ask.sources)
            name = batchnames.first_free(ask.outdir, ask.stem, target.suffix, taken)
            return target, os.path.basename(name.path), name.change

        def resolved(result):
            if self._example_wanted is not ask:
                self._resolve_example()  # stale: the newest ask goes next
                return
            self._example_resolving = None
            if isinstance(result, Exception):
                _log.warning("can't name the example's result", exc_info=result)
                target = batchformat.still_target(ask.source, ask.choice, ask.alpha)
                name, change = ask.stem + target.suffix, batchnames.Change.NONE
            else:
                target, name, change = result
            plain = ask.stem + target.suffix
            notes = [target.note] if target.note else []
            why = []
            if batchnames.Change.NUMBERED in change:
                why.append("%s is taken, so the result gets a number." % plain)
            if batchnames.Change.SHORTENED in change:
                notes.append("shortened to fit the file system's name limit")
                why.append("%s is longer than the file system allows, so it's shortened." % plain)
            text = "%s → %s" % (os.path.basename(ask.source), name)
            if notes:
                text += " (%s)" % "; ".join(notes)
            self.example.set_text(text)
            # The label may be cut short to fit the row: the whole of it is here.
            self.example.set_tooltip_text("\n\n".join([text, *why]))

        offmain.run(resolve, resolved)

    # ---------- selection ----------
    def _on_selection_changed(self):
        total = len(self.gallery.items)
        selected = len(self.gallery.selected())
        self.selected_label.set_text(
            "%d of %d selected" % (selected, total) if self.gallery.items else ""
        )
        self.run_btn.get_child().set_label(
            "Run batch on %d of %d" % (selected, total) if self.gallery.items else "Run batch"
        )
        self._update_format_hint()
        self._update_example()
        self._sync()

    # ---------- running ----------
    def can_run(self):
        return (
            self._run is Run.IDLE
            and not self._host.is_busy()
            and self._host.worker_is_up()
            and self._scanned
            and self.output
            and self.gallery.selected()
            and self._pattern_problem() is None
        )

    def run(self):
        """Run the batch on the selected images, as the Output card says."""
        if not self.can_run():
            return
        out = self._out
        selected = self.gallery.selected()
        self._runs += 1
        req = {
            "op": "batch",
            "input_dir": self._scanned,
            "output_dir": self.output,
            "files": [item.path for item in selected],
            "model": self._host.batch_model(),
            EDGE_KEY: self._host.batch_edge_quality().value,
            "bg": out.bg,
            "blur": out.blur,
            "format": out.format.value,
            "pattern": self._pattern(),
            "thumbs": os.path.join(self._host.tmpdir, "batch-run-%d" % self._runs),
        }
        self._run_reasons = []
        self._run_see_through = []
        self._run_kept_soft = []
        for item in self.gallery.items:
            item.state = TileState.QUEUED if item.selection is Selection.KEPT else TileState.IDLE
            item.message = item.output = item.result_thumb = None
            item.reset_result()
            item.changed()
        if self._host.run_batch(req) < 0:
            self._end_run()
            return
        self._run = Run.RUNNING
        self._last_outdir = self.output
        self.open_btn.set_visible(False)
        self.status.set_text("Preparing…")
        self._lock()

    def offer_cancel(self, cancel):
        """The window's busy state changed (a Single or Batch job)."""
        self._cancel = cancel
        self._sync()

    def on_file(self, msg):
        """One image's state in the running batch."""
        item = self.gallery.item_for(msg.get("input"))
        if item is None:
            return
        item.state = TileState(msg["state"])
        item.message = msg.get("message")
        item.frame = (msg["frame"], msg["frames"]) if "frame" in msg else None
        if item.state is TileState.DONE:
            item.output = msg.get("output")
            item.result_thumb = msg.get("thumb")
            if msg.get("see_through", 0.0) > SEE_THROUGH_WARN:
                self._run_see_through.append(msg.get("name") or os.path.basename(item.path))
            if msg.get("edge") == EdgeQuality.SOFT.value:
                self._run_kept_soft.append(msg.get("name") or os.path.basename(item.path))
            reason = next((r for r in batchformat.Reason if r.value == msg.get("reason")), None)
            if reason is not None:
                self._run_reasons.append((formats.format_of(item.path), reason))
        item.changed()

    def on_done(self, msg):
        self._end_run()
        self._summarise(msg)

    def on_canceled(self, msg):
        self._end_run()

    def on_failed(self):
        """The batch request failed as a whole (a bad pattern, no images)."""
        self._end_run()

    def _end_run(self):
        """The run is over, however it ended: tiles it never reached go back to idle."""
        was_running = self._run is Run.RUNNING
        self._run = Run.IDLE
        for item in self.gallery.items:
            if item.state in (TileState.QUEUED, TileState.WORKING):
                item.state = TileState.IDLE
                item.changed()
        self.open_btn.set_visible(was_running and self._last_outdir is not None)
        self._lock()
        self._pause_thumbnails()

    def _lock(self):
        """While a run goes, what it was started with can't change."""
        editing = Editing.LOCKED if self._run is Run.RUNNING else Editing.OPEN
        self.gallery.set_editing(editing)
        for widget in (self.output_card, self.in_btn, self.out_btn, self.pattern_row):
            widget.set_sensitive(editing is Editing.OPEN)
        self._pause_thumbnails()
        self._sync()

    def _sync(self):
        choosing = self._run is Run.IDLE and bool(self.gallery.items)
        self.all_btn.set_sensitive(choosing)
        self.none_btn.set_sensitive(choosing)
        self.run_btn.set_sensitive(bool(self.can_run()))
        self.cancel_btn.set_sensitive(self._run is Run.RUNNING and self._cancel is Cancel.OFFERED)

    def _summarise(self, msg):
        """Say how the run went, and which results became PNG; list what failed."""
        failed = msg["failed"]
        parts = ["%d done" % msg["count"]]
        if failed:
            parts.append("%d failed" % len(failed))
        summary = ", ".join(parts)
        renamed = []
        if msg["renamed"]:
            renamed.append("%d numbered, so nothing was overwritten" % msg["renamed"])
        if msg["shortened"]:
            renamed.append("%d shortened to fit the file system's name limit" % msg["shortened"])
        if renamed:
            summary += " (%s)" % "; ".join(renamed)
        status = "%s in %.1fs → %s" % (summary, msg["seconds"], msg["outdir"])
        toast = "Batch finished: " + summary
        changed = batchformat.changes_note(self._run_reasons)
        if changed:
            # After the folder's path, a dot would read as part of it.
            status += " · " + changed
            toast += ". " + changed
        self.status.set_text(status)
        notes = self._edges_notes()
        if not failed and notes:
            dlg = Adw.AlertDialog(
                heading="Batch finished: " + summary,
                body="\n".join(([changed, ""] if changed else []) + notes),
            )
            dlg.add_response("close", "Close")
            dlg.add_response("open", "Open folder")
            dlg.set_default_response("close")
            outdir = msg["outdir"]
            dlg.connect(
                "response", lambda d, r: self._host.open_folder(outdir) if r == "open" else None
            )
            dlg.present(self.widget)
            return
        if not failed:
            outdir = msg["outdir"]
            self._host.toast(toast, "Open folder", lambda: self._host.open_folder(outdir))
            return
        lines = [changed, ""] if changed else []
        lines += self._edges_notes()
        lines.append("Failed:")
        lines += ["%s: %s" % (e["name"], e["message"]) for e in failed[:_MAX_LISTED]]
        if len(failed) > _MAX_LISTED:
            lines.append("…and %d more; the log has them all." % (len(failed) - _MAX_LISTED))
        dlg = Adw.AlertDialog(heading="Batch finished: " + summary, body="\n".join(lines))
        dlg.add_response("close", "Close")
        dlg.add_response("open", "Open folder")
        dlg.set_default_response("close")
        dlg.connect(
            "response", lambda d, r: self._host.open_folder(msg["outdir"]) if r == "open" else None
        )
        dlg.present(self.widget)

    def _edges_notes(self) -> list[str]:
        """What the summary says about edges: files a refine made partly see-through,
        kept refined, and animations kept at Soft. Each list ends with a blank line."""
        lines: list[str] = []
        level = self._host.batch_edge_quality().label
        if self._run_see_through:
            lines.append(
                f"{level} made parts see-through in these (kept {level}; compare them on Single):"
            )
            lines += self._run_see_through[:_MAX_LISTED]
            lines.append("")
        if self._run_kept_soft:
            lines.append(
                f"Animations keep Soft edges at most: {len(self._run_kept_soft)} kept Soft."
            )
            lines.append("")
        return lines

    def show_edge_quality(self, quality: EdgeQuality, costs: dict[EdgeQuality, str]) -> None:
        """The window's Edge quality changed, or what it costs: the Edges row follows."""
        self._edges_change = _RowChange.SHOWN
        self.edges_row.set_selected(quality.index)
        self.edges_row.set_subtitle(costs.get(quality, ""))
        self._edges_change = _RowChange.PICKED

    def _on_edges_picked(self) -> None:
        if self._edges_change is _RowChange.PICKED:
            self._host.set_edge_quality(at(self.edges_row.get_selected()))

    # ---------- the worker ----------
    def _convert_for_thumbnail(self, path, out_png, side, done):
        """Ask the worker for a thumbnail GdkPixbuf can't decode itself."""
        rid = self._host.send_batch_thumb(
            {"op": "convert", "input": path, "output": out_png, "max_size": side}
        )
        if rid < 0:
            # No worker to ask: hold the rest until one is ready again.
            self._thumbs.set_worker_queue(WorkerQueue.PAUSED)
            done(Conversion.LOST)
            return
        self._thumb_jobs[rid] = done

    def on_thumb_reply(self, rid, msg):
        done = self._thumb_jobs.pop(rid, None)
        if done is not None:
            done(Conversion.DONE if msg["type"] == "converted" else Conversion.FAILED)

    def _pause_thumbnails(self):
        # A run, or no worker: conversions would only wait in its queue.
        if self._run is Run.RUNNING or not self._host.worker_is_up():
            self._thumbs.set_worker_queue(WorkerQueue.PAUSED)
        else:
            self._thumbs.set_worker_queue(WorkerQueue.OPEN)

    def worker_ready(self):
        self._pause_thumbnails()
        self.preview.worker_ready()
        self._sync()

    def requests_lost(self):
        """The worker went away: nothing it was asked will answer."""
        self._thumbs.set_worker_queue(WorkerQueue.PAUSED)
        jobs, self._thumb_jobs = self._thumb_jobs, {}
        for done in jobs.values():
            done(Conversion.LOST)
        self.preview.requests_lost()
        if self._run is Run.RUNNING:
            self._end_run()
        self._pause_thumbnails()
        self._sync()

    def shutdown(self):
        self._thumbs.shutdown()
