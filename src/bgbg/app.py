#!/usr/bin/env python3
"""bg-be-gone — GTK/libadwaita frontend.

Runs on the system Python. Image processing happens in a persistent worker
subprocess (worker.py) inside the bundled virtualenv, which keeps the model
resident on the GPU. Frontend and worker talk over line-delimited JSON.
"""
import os
import sys
import enum
import itertools
import math
import logging
import shutil
import tempfile
import threading
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import plat
plat.frontend_starting()   # before GTK initialises: it reads GDK_DEBUG then

import gi  # noqa: E402
gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("GdkPixbuf", "2.0")
gi.require_version("Adw", "1")
from gi.repository import Gtk, Gdk, GdkPixbuf, Gio, GLib, Adw, Pango  # noqa: E402

from viewer import (  # noqa: E402
    ICC_PROFILE,
    BoxChange,
    BoxDecode,
    Compare,
    ImageView,
    KeyRoute,
    Loaded,
    Transform,
    load_texture_async,
    transform_pixbuf,
)
import background  # noqa: E402
import colorscheme  # noqa: E402
import formats  # noqa: E402
from gi.repository import GObject  # noqa: E402
import modelinfo  # noqa: E402
from bytesize import size_text  # noqa: E402
from modelinfo import Device, Pick, TorchStack  # noqa: E402
from engines import selection  # noqa: E402  (standard library only)
from engines import HalfPrecision, Precision, TorchModel  # noqa: E402
from engines.describe import (  # noqa: E402  (standard library only)
    PROVIDER_LABELS,
    ROW_PURPOSE,
    EngineReport,
    TorchStart,
    device_vendor,
    engine_row_detail,
    engine_row_subtitle,
)
import appimageupdate  # noqa: E402
import automation  # noqa: E402
import gpubackend  # noqa: E402
import gpupanel  # noqa: E402
import noticedialogs  # noqa: E402
import notices  # noqa: E402
import gpusetup  # noqa: E402
import menus  # noqa: E402
import offmain  # noqa: E402
import saving  # noqa: E402
import selftest  # noqa: E402
import settings  # noqa: E402
import setupcli  # noqa: E402
import releasenotes  # noqa: E402
import updatepanel  # noqa: E402
import updates  # noqa: E402
import whatsnew  # noqa: E402
import whatsnewdialog  # noqa: E402
from batchpage import BatchPage, Cancel  # noqa: E402
import edgequality  # noqa: E402
from edgequality import EDGE_KEY, STOPS, VITMATTE, EdgeQuality, EdgesDevice  # noqa: E402
from edgesbutton import (  # noqa: E402
    COMPARE_KEY, GPU_SUPPORT, CompareButton, EdgesButton, EdgesState, GpuLink, Width,
)
from segment_page import Fold, OutputLabel, SegmentPage, Visibility  # noqa: E402
from options import (  # noqa: E402
    BGS, BG_SHORT_NAMES, CUSTOM_SUBJECT, ENGINES, SUBJECTS, TOONOUT_NEEDS_PYTORCH, subject_model,
)
from style import CSS, VENDOR_CSS  # noqa: E402
from widgets import (  # noqa: E402
    ProgressMotion, action_bar, model_picker, pill_button, primary_button, save_button,
)
from worker_client import Launch, Requests, Worker, exit_code_text, reason_text  # noqa: E402

APP_ID = "io.github.cristeigabriela.BgBeGone"
# settings.json's key for the GPU ONNX Runtime's automatic install: started
# once, it never starts by itself again. (setupcli.FIRST_RUN_KEY is the
# first-run dialog's.)
ONNX_AUTO_KEY = "gpu_onnx_auto"
APP_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_PY = os.environ.get("BGBG_VENV_PYTHON") or plat.default_worker_python()
WORKER = os.environ.get("BGBG_WORKER", os.path.join(APP_DIR, "worker.py"))
LOG = plat.worker_log_path()
# The version this code carries, which a release sets with pyproject.toml's. A
# source install runs it; a release runs the version it recorded at build time.
CODE_VERSION = "1.4.0"
INSTALL_KIND = updates.install_kind(os.environ)
RUNNING_VERSION = updates.running_version(INSTALL_KIND, os.environ, CODE_VERSION)
APP_VERSION = str(RUNNING_VERSION)
# Every version's notes, as this install ships them: "What's new" and About read them.
METAINFO = whatsnew.metainfo_path(INSTALL_KIND, os.environ, Path(APP_DIR))
_log = logging.getLogger("bgbg")


def _alpha_of(bg):
    """Whether a result made with background setting `bg` is transparent."""
    if bg == "transparent":
        return formats.Alpha.TRANSPARENT
    return formats.Alpha.FLATTENED


def _edge_change_text(edge):
    """The status while the shown result's edge quality changes to `edge`."""
    if edge.runs_vitmatte:
        return "Refining edges with ViTMatte (%s)…" % edge.label
    if edge is EdgeQuality.SOFT:
        return "Refining edges with alpha matting…"
    return "Taking the edge refinement off…"


class Job(enum.Enum):
    """What a request sent to the worker is for.

    Every reply carries its request's id. Window keeps the requests still in
    flight by id, so a reply for one that no longer applies (its image was
    replaced, or the page unloaded its model) is dropped instead of landing
    on new work.
    """

    OPEN = "open"                # decode a new source, or count its frames
    SINGLE = "single"            # Generate, on a still or an animation
    BATCH = "batch"
    THUMB = "thumb"              # a Batch gallery thumbnail GdkPixbuf can't decode
    BATCH_PREVIEW = "batch_preview"  # the Batch page's Output preview
    SAVE = "save"                # re-encode a result as WebP or JPEG for Save
    SEG_LOAD = "seg_load"        # load SAM and encode the image
    SEG_RUN = "seg_run"          # Segment everything
    SEG_REFINE = "seg_refine"    # one decode of clicks and a box: Click to select, or refining
    SEG_EDIT = "seg_edit"        # the found objects after a refine or a merge
    # The live composite in Segment's result panel, and the full-size render
    # behind Save selection: the same request, so the preview is the file saved.
    SEG_PREVIEW = "seg_preview"
    SEG_SAVE = "seg_save"
    RECOMPOSITE = "recomposite"  # the shown result, put onto a changed background
    # Single's Compare picture: the shown result at Off, on its own background.
    COMPARE = "compare"
    # The Segment page's own work: finds, Find all, Edit shape decodes and Result.
    SEGMENT_PAGE = "segment_page"


# Reply types that belong to one request; any other reply is window-wide state.
_JOB_REPLIES = {
    "loading", "done_single", "gif_progress", "gif_done", "canceled", "progress",
    "done_batch", "converted", "frames", "seg_ready", "seg_download", "seg_step",
    "seg_progress", "seg_objects", "seg_mask", "seg_extracted", "seg_canceled", "error",
    "download", "recomposited", "batch_file", "seg_matte", "seg_found", "seg_rendered",
    "seg_effect", "seg_snap", "edge_progress", "edge_waiting", "edge_ask_cpu", "seg_edges",
    "seg_edges_check", "seg_colors", "seg_split",
}
# Reply types that end their request.
_JOB_ENDS = {
    "done_single", "gif_done", "canceled", "done_batch", "converted", "frames",
    "seg_ready", "seg_objects", "seg_mask", "seg_extracted", "seg_canceled", "error",
    "recomposited", "seg_matte", "seg_found", "seg_rendered", "seg_effect", "seg_snap",
    "edge_ask_cpu", "seg_edges", "seg_edges_check", "seg_colors", "seg_split",
}
# Below this window width, Single's Edges button says "Refined", not "Edges: Refined".
_EDGES_NARROW_BELOW_SP = 1600
# How long a background setting rests before the shown result follows it.
_RECOMPOSITE_DELAY_MS = 150
# Replies after which a Generate's kept folder belongs to the shown result.
_KEPT_ADOPTED = {"done_single", "gif_done"}
_SEG_JOBS = {Job.SEG_LOAD, Job.SEG_RUN, Job.SEG_REFINE, Job.SEG_EDIT, Job.SEG_PREVIEW,
             Job.SEG_SAVE}
# While a box is dragged, how long it rests before its draft decode goes out:
# about one decode on the GPU (20-35 ms) plus its reply, so drafts keep up.
_DRAFT_MS = 60
# Shown over the picture until the first box or click.
_BOX_HINT = "Drag a box around what you want to cut out, or click it"
_REFINE_HINT = "Click to add · Ctrl-click to remove · or drag a box  —  Enter: done · Esc: cancel"


class Owed(enum.Enum):
    """Whether the box moved while a draft decode was out."""

    NOTHING = "nothing"
    DRAFT = "draft"          # send another draft when this one answers


class Quality(enum.Enum):
    """How a Segment decode's mask comes back."""

    DRAFT = "draft"          # small and quick, while a box is dragged
    FULL = "full"


@dataclass
class _Refine:
    """A found object being refined in Everything, step by step.

    Every step decodes from the object's mask as found, its box (or one the
    user drew) and every click so far, so a step taken back is the same as
    never having taken it.
    """

    oid: int
    source: str                      # its mask PNG as found
    bbox: tuple                      # its box (x0, y0, x1, y1), the box prompt until one is drawn
    mask: str                        # the mask shown now
    contour: list
    rev: int                         # the prompts' revision (see Window._seg_revs)
    mask_rev: int                    # the revision the shown mask was decoded for
    points: list = field(default_factory=list)    # clicks so far, [x, y, label]
    box: Optional[tuple] = None      # a box the user drew
    quality: Quality = Quality.FULL  # how the shown mask came back
    history: list = field(default_factory=list)   # a _Step before each step


@dataclass(frozen=True)
class _Step:
    """A refine as it was before a step, for Ctrl+Z: its prompts, and the mask shown."""

    points: list
    box: Optional[tuple]
    rev: int
    mask: str
    contour: list
    quality: Quality
    mask_rev: int


class Abandoned(enum.Enum):
    """Whether Window._abandon_jobs found any of the jobs it was given."""

    SOME = "some"
    NONE = "none"


class Prep(enum.Enum):
    """Whose input file is being encoded, before its request can be sent."""

    SINGLE = "single"            # Generate's input
    SEGMENT = "segment"          # Segment's model load, waiting for the image's input


class Quit(enum.Enum):
    """Whether a quit is waiting for something before the window closes."""

    NOT_ASKED = "not_asked"
    AFTER_SAVES = "after_saves"      # once the saves being written are done
    AFTER_BATCH = "after_batch"      # once the cancelled batch has stopped


# How long "Stop and quit" waits for the cancelled batch to stop: the file in
# progress finishes first, and the worker deletes its own unfinished file.
_BATCH_STOP_WAIT_MS = 3000


class SaveOutcome(enum.Enum):
    WRITTEN = "written"
    FAILED = "failed"


class WorkerState(enum.Enum):
    UP = "up"          # started; requests go through
    DOWN = "down"      # failed to start or exited: nothing would answer


SIDEBAR_PX = 412
"""The settings sidebar's width, the same on every tab: rows wrap to it, never widen it.

Room for Single's longest Subject, "General (objects, scenes)", with its cost.
It followed its rows before, so a VRAM figure in a subtitle moved it a few
pixels between tabs; Segment's longer subtitles moved it 50.
"""

PAGE_TRANSITION_MS = 200
"""A tab change's crossfade, the page's and its sidebar rows': libadwaita's own duration."""


class SegSupport(enum.Enum):
    """Whether this install can segment, as the worker's "ready" says."""

    UNKNOWN = "unknown"        # no "ready" yet: its rows show their defaults meanwhile
    AVAILABLE = "available"
    MISSING = "missing"        # a worker without SAM: the Segment tab hides


def seg_settings_visible(page: str, support: SegSupport) -> bool:
    """Whether the sidebar shows the Segmentation group, on the stack page named ``page``.

    It shows at once on Segment, before the worker's "ready": an empty
    sidebar there looked broken. Each row starts at a safe default, and
    "ready" fills in the models the worker has.
    """
    return page == "segment" and support is not SegSupport.MISSING


class PageStep(enum.IntEnum):
    """Which way Ctrl+Page Up/Down moves through the tabs."""

    PREVIOUS = -1
    NEXT = 1


def page_after(pages: list[str], current: str, step: PageStep) -> str | None:
    """The tab a step from ``current`` lands on, among the ``pages`` shown.

    Past either end it wraps around, as libadwaita's own tabs do; None when
    there is no other tab to go to.
    """
    if len(pages) < 2:
        return None
    return pages[(pages.index(current) + step) % len(pages)]


class Holder(enum.Enum):
    """Whose job holds the worker while Window.busy is set: only that page offers Cancel."""

    SINGLE = "single"  # Generate, on a still or an animation
    BATCH = "batch"


class Spinner(enum.Enum):
    """Whether a change of Window.busy starts or stops the header's spinner."""

    SPINS = "spins"
    STILL = "still"    # a batch shows its own progress on its page instead


class _Decode(enum.Enum):
    """Whether a Generate's result is still decoding into Result: a refine after it
    waits until it's on screen."""

    SHOWN = "shown"
    DECODING = "decoding"


class _EdgeFooter(enum.Enum):
    """What the footer's progress shows for Segment: nothing of Edge quality's, or
    ViTMatte's first download, until that refine's job ends."""

    NONE = "none"
    DOWNLOAD = "download"


@dataclass
class _PendingOpen:
    """A source the worker is decoding into a PNG before the app adopts it."""

    path: str


@dataclass
class _PendingSave:
    """A result the worker is writing as WebP or JPEG, or an animation it is turning."""

    target: formats.SaveTarget
    choices: tuple
    staging: str             # our temporary copy of the result, deleted afterwards
    part: str                # the temp file beside the target the worker writes
    retry: Callable[[], None]  # the save's start, for its failure's Try again


# PNG options for render(path, png_options) in Window._save_result: the saved
# file gets GdkPixbuf's defaults; a hand-off to the worker, read once, is fast.
_PNG_FINAL = ([], [])
_PNG_HANDOFF = (["compression"], ["1"])


def _with_profile(png_options, profile):
    """`png_options` for GdkPixbuf's PNG saver, plus color profile `profile`
    (base64, as GdkPixbuf reads it) when there is one. A hand-off PNG carries
    it too: the worker's WebP and JPEG keep the profile they read."""
    keys, values = png_options
    if profile is None:
        return keys, values
    return keys + [ICC_PROFILE], values + [profile]


@dataclass
class _InFlight:
    """A request sent to the worker, kept by its id until its last reply."""

    job: Job
    # SINGLE and SEG_SAVE: whether the result is transparent, which decides
    # if JPEG is offered. Recorded when sent, never read from the settings later.
    alpha: Optional[formats.Alpha] = None
    source: Optional[_PendingOpen] = None    # OPEN: the source being opened
    save: Optional[_PendingSave] = None      # SAVE: where the re-encoded result goes
    input: Optional[str] = None              # SINGLE: its input, deleted if we encoded it
    kept: Optional["_Kept"] = None           # SINGLE: what it keeps, the result's once shown
    loads: Optional[tuple] = None            # SEG_LOAD: the (source, model) it loads
    then: Optional[Callable] = None          # SEG_EDIT: what runs once shown
    sent_at: float = 0.0                     # SEG_REFINE: when it went, for its latency
    rev: int = 0                             # SEG_REFINE: the prompt revision it decodes


@dataclass
class _Kept:
    """What a result was made from, so its background and edge quality can
    change without the model.

    The worker writes it into `folder`, in the window's temp folder; the
    window deletes the folder when the result goes (_forget_kept), and the
    whole temp folder goes when the window closes.
    """

    # The picture, the model's mask and cut-out, or a mask and cut-out per frame.
    folder: str
    bg: str                           # the background the shown result has
    blur: int
    edge: EdgeQuality                 # the shown result's edge quality
    # An animation's source and its baked rotate/flip, which recomposite
    # reads again; None for a still.
    animation: Optional[dict] = None


class PasteWriteError(OSError):
    """The pasted image couldn't be written to the temp folder."""

    def __init__(self, path):
        super().__init__(f"could not write the pasted image to {path}")
        self.path = path


def plain_reason(exc):
    """The OS's own words for an OSError, GLib's message for its own errors,
    else the exception's first line."""
    if isinstance(exc, GLib.Error):
        return exc.message
    return reason_text(exc)


def _remove_quietly(path):
    """Delete a temporary file of ours; one already gone is fine."""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


# The app is single-instance per application id, so a test launch with the
# real id would open its window inside a bg-be-gone the user already runs.
# BGBG_APP_ID gives a test its own instance; the icon keeps APP_ID.
INSTANCE_ID = os.environ.get("BGBG_APP_ID", APP_ID)
# Segment's model row: its Automatic entry, and seg_ready's mode -> how the model was picked.
SEG_AUTO = "auto"
SEG_PICKS = {p.value: p for p in (Pick.AUTO, Pick.MANUAL, Pick.FALLBACK)}


def _seg_reason(seg_ready):
    """What Auto picked by, in a few words: "11.2 GB free", or None.

    ``vram_free`` (MiB) in seg_ready is the free VRAM the worker measured when
    Auto picked; it's null when nothing was probed. It stays true when the
    model then fell back to the CPU, which ``gpu`` says separately.
    """
    free = seg_ready.get("vram_free")
    return modelinfo.free_text(free) if free is not None else None


SEG_MODES = [
    ("Everything — pick layers", "everything"),
    ("Click to select", "point"),
]
# Grid density for "segment everything": label -> points-per-side (0 = auto).
SEG_DETAIL = [
    ("Auto", 0),
    ("Fast", 16),
    ("Balanced", 24),
    ("Fine", 32),
    ("Maximum", 44),
]
# Hover-dwell before drilling general -> specific: label -> milliseconds.
SEG_FOCUS = [
    ("Quick", 800),
    ("Normal", 1600),
    ("Relaxed", 2600),
]




def _to_main_loop(handler, msg):
    """Run handler(msg) on the main loop: how the worker's reader thread hands a reply over."""
    # Above redraw priority: at the default idle priority, a reply could
    # wait for as long as the Segment outlines kept animating, which on
    # Windows starved it until the next input event.
    GLib.idle_add(handler, msg, priority=GLib.PRIORITY_DEFAULT)


class Panel:
    """Titled interactive image view with per-side transform buttons."""

    def __init__(self, title, on_change=None, transforms=True,
                 empty_icon="image-x-generic-symbolic",
                 empty_title="Drop an image here", empty_hint="or click Open",
                 keys=KeyRoute.FOCUS):
        self._ext_change = on_change
        self._last_pct = -1
        self.box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self.box.set_hexpand(True)

        header = Gtk.CenterBox()
        lbl = Gtk.Label(label=title)
        lbl.add_css_class("panel-title")
        header.set_start_widget(lbl)
        tools = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=2)
        # Rotate/flip re-orient the image; the Segment page hides them because
        # its overlays register to un-rotated image pixels.
        orient = []
        if transforms:
            orient = [
                ("rotate-left", "object-rotate-left-symbolic", "Rotate left",
                 lambda *_: self.view._rotate(-1)),
                ("rotate-right", "object-rotate-right-symbolic", "Rotate right",
                 lambda *_: self.view._rotate(1)),
                ("flip-horizontal", "object-flip-horizontal-symbolic", "Flip horizontal",
                 lambda *_: self.view._flip(True)),
                ("flip-vertical", "object-flip-vertical-symbolic", "Flip vertical",
                 lambda *_: self.view._flip(False)),
            ]
        # The same four as one menu, for a header too narrow for them (fold_orientation).
        actions = Gio.SimpleActionGroup()
        menu = Gio.Menu()
        self._orientation = []
        for name, icon, tip, cb in orient:
            action = Gio.SimpleAction.new(name, None)
            action.connect("activate", cb)
            actions.add_action(action)
            menu.append(tip, "panel." + name)
            b = Gtk.Button(icon_name=icon)
            b.set_tooltip_text(tip)
            b.add_css_class("flat")
            b.connect("clicked", cb)
            tools.append(b)
            self._orientation.append(b)
        header.insert_action_group("panel", actions)
        self.orientation_menu = menus.menu_button(
            menu, icon_name="object-rotate-right-symbolic", tooltip_text="Orientation",
            visible=False)
        self.orientation_menu.add_css_class("flat")
        if orient:
            tools.append(self.orientation_menu)
        b = Gtk.Button(icon_name="zoom-fit-best-symbolic")
        b.set_tooltip_text("Reset view")
        b.add_css_class("flat")
        b.connect("clicked", self._reset)
        tools.append(b)
        header.set_end_widget(tools)
        self.header = header
        self._tools = tools
        self.box.append(header)

        self.view = ImageView(on_change=self._changed, keys=keys)
        self.view.on_paint = self._update_zoom

        frame = Gtk.Frame()
        frame.add_css_class("view-frame")
        frame.set_child(self.view)
        frame.set_vexpand(True)

        overlay = Gtk.Overlay()
        overlay.set_child(frame)

        self.zoom_badge = Gtk.Label(label="")
        self.zoom_badge.add_css_class("zoom-badge")
        self.zoom_badge.set_halign(Gtk.Align.END)
        self.zoom_badge.set_valign(Gtk.Align.END)
        self.zoom_badge.set_can_target(False)
        self.zoom_badge.set_visible(False)
        overlay.add_overlay(self.zoom_badge)

        self.placeholder = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self.placeholder.add_css_class("empty-state")
        self.placeholder.set_halign(Gtk.Align.CENTER)
        self.placeholder.set_valign(Gtk.Align.CENTER)
        self.placeholder.set_can_target(False)
        ph_icon = Gtk.Image.new_from_icon_name(empty_icon)
        ph_icon.set_pixel_size(56)
        ph_icon.add_css_class("dim-label")
        ph_title = Gtk.Label(label=empty_title)
        ph_title.add_css_class("empty-title")
        ph_hint = Gtk.Label(label=empty_hint)
        ph_hint.add_css_class("empty-hint")
        self.placeholder.append(ph_icon)
        self.placeholder.append(ph_title)
        self.placeholder.append(ph_hint)
        overlay.add_overlay(self.placeholder)

        # floating badge that trails the cursor over stacked objects (Segment)
        self.cursor_badge = Gtk.Label(label="")
        self.cursor_badge.add_css_class("cursor-badge")
        self.cursor_badge.set_halign(Gtk.Align.START)
        self.cursor_badge.set_valign(Gtk.Align.START)
        self.cursor_badge.set_can_target(False)
        self.cursor_badge.set_visible(False)
        overlay.add_overlay(self.cursor_badge)

        # What to do next, over the picture (Segment): it fades in and out, as
        # GTK's animation setting allows, and lets every click through.
        hint = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        hint.add_css_class("canvas-hint")
        hint.append(Gtk.Image.new_from_icon_name("input-mouse-symbolic"))
        self.hint_label = Gtk.Label(label="", wrap=True)
        hint.append(self.hint_label)
        self._hint = Gtk.Revealer(transition_type=Gtk.RevealerTransitionType.CROSSFADE,
                                  transition_duration=250, child=hint)
        self._hint.set_halign(Gtk.Align.CENTER)
        self._hint.set_valign(Gtk.Align.START)
        self._hint.set_margin_top(14)
        self._hint.set_can_target(False)
        overlay.add_overlay(self._hint)

        self.box.append(overlay)

    def show_hint(self, text):
        self.hint_label.set_text(text)
        self._hint.set_reveal_child(True)

    def hide_hint(self):
        self._hint.set_reveal_child(False)

    def show_cursor_badge(self, text, wx, wy):
        self.cursor_badge.set_text(text)
        self.cursor_badge.set_margin_start(max(4, int(wx) + 14))
        self.cursor_badge.set_margin_top(max(4, int(wy) + 16))
        self.cursor_badge.set_visible(True)

    def hide_cursor_badge(self):
        self.cursor_badge.set_visible(False)

    def add_tool(self, widget):
        """Put `widget` first among the header's tools."""
        self._tools.prepend(widget)

    def fold_orientation(self, fold):
        """Rotate and flip as four buttons (Fold.BUTTONS), or one menu (Fold.MENU)."""
        if not self._orientation:
            return
        for button in self._orientation:
            button.set_visible(fold is Fold.BUTTONS)
        self.orientation_menu.set_visible(fold is Fold.MENU)

    def _reset(self, *_):
        self.view.reset_view()

    def _changed(self):
        has = self.view.has_image()

        def apply():
            self.placeholder.set_visible(not has)
            self.zoom_badge.set_visible(has)
            return False
        # Still deferred past the current snapshot, but not starved by an
        # animation like the worker replies above.
        GLib.idle_add(apply, priority=GLib.PRIORITY_DEFAULT)
        if self._ext_change:
            self._ext_change()

    def _update_zoom(self, percent):
        # Called from the paint callback; defer the label mutation to idle so we
        # never relayout mid-snapshot.
        if percent != self._last_pct:
            self._last_pct = percent
            GLib.idle_add(self.zoom_badge.set_text, "%d%%" % percent,
                          priority=GLib.PRIORITY_DEFAULT)


class Window(Adw.ApplicationWindow):
    def __init__(self, app):
        super().__init__(application=app)
        self.set_title("bg-be-gone")
        self.set_default_size(1300, 820)

        # BGBG_TMPDIR: for development only, to keep a run's temp files where they can be read.
        self.tmpdir = os.environ.get("BGBG_TMPDIR") or tempfile.mkdtemp(
            prefix="bg-be-gone-")
        os.makedirs(self.tmpdir, exist_ok=True)
        self.source_path = None
        self._source_animation = formats.Animation.STILL
        # The source's format when it animates, by its content (_show_source
        # sets both): what Generate writes every frame in.
        self._source_animated: Optional[formats.ImageFormat] = None
        self._pasted = 0               # images pasted so far, to name their files
        self._open_gen = 0             # bumped by every open, drop or paste (_new_open)
        self.result_output = None
        # Whether the shown result's pixels are transparent, which decides if
        # JPEG is offered. Recorded per request (_InFlight.alpha) and adopted
        # with the result, never read from the settings at save time.
        self._result_alpha = formats.Alpha.TRANSPARENT
        # Every request to the worker until its last reply, as an _InFlight.
        # A late reply to one given up on is dropped; its temporary input is
        # still deleted once it ends.
        self._requests = Requests()
        self._preparing = {}           # Prep -> token of the input encode under way
        self._inputs_made = 0          # encoded inputs so far, to name each one's file
        self._animations_made = 0      # animation results so far, to name each one's file
        self._animations = set()       # animation results in the temp folder
        self._kept = None              # what the shown result was made from (_Kept)
        self._kept_made = 0            # kept folders so far, to name each one
        self._live_results = set()     # still results re-composited, deleted when replaced
        self._recomposite_timer = 0    # the debounce before a background change applies
        self._live_made = 0            # re-composited stills so far, to name each one's file
        self._animation_saves = {}     # animation result -> saves still reading it
        self._encoded_inputs = set()   # paths _prepare_input wrote, the only ones it deletes
        self._saves_writing = 0        # saves being rendered off the UI thread
        self._quit = Quit.NOT_ASKED
        self._quit_timer = 0           # the wait for a stopping batch, while one runs
        # Restart's new AppImage, which starts once this window has closed; None when not asked.
        self._restart_into = None
        self._workers_started = 0      # each "ready": a GPU fault's dialog shows once per worker
        self._ort_label = None         # what ONNX Runtime runs on, from "ready"
        # What this launch's "What's new" claim said: whether it follows an update.
        self._whats_new = None
        self.busy = False
        self._holder = Holder.SINGLE   # whose job set busy: the page whose Cancel stops it
        self._gpu_notified = False
        # segmentation state
        self._seg_support = SegSupport.UNKNOWN
        self._seg_models = []          # [{"rung","label"}] from the worker
        # The name of the model picked before a new worker that doesn't offer it:
        # the row went back to Auto, and says so until another pick.
        self._seg_model_gone = None
        self.seg_loaded_for = None     # (source path, model asked for) the worker holds
        self.seg_pending = None        # callback to run once seg_ready arrives
        self._seg_in_use = None        # the seg_ready that loaded Segment's model, or None
        # The engine that runs BiRefNet, from the worker's "ready": the model
        # rows show its download size and VRAM.
        self._bg_engine = selection.Engine.ORT
        self._seg_engine = selection.Engine.ORT   # what runs SAM, as _bg_engine BiRefNet
        # The GPU stack under PyTorch, from "ready" (the build installed), then
        # engine_started (the one that started): which of its figures the rows show.
        self._torch_stack = TorchStack.UNKNOWN
        # What Automatic picked and why, from "ready", and how PyTorch's start-up went.
        self._engine_report = EngineReport(selection.Engine.AUTO, selection.Engine.ORT)
        self._engine_used = {}         # model -> the engine its session was made on
        self._bg_gpu_failed = set()    # models a GPU fault moved to the CPU, this worker
        # Whether the worker's GPU holds up in fp16 (engine_started, or a
        # "precision" reply), and model -> what its PyTorch session runs in.
        self._half = HalfPrecision.USABLE
        self._precision_used = {}
        # Edge quality's ViTMatte, from "ready" and "edge_device": why it can't
        # run here (None when it can), the stops downloaded, where it runs, and
        # the stops whose first-use download was already said.
        self._vitmatte_unavailable = None
        self._vitmatte_downloaded = set()
        self._vitmatte_runs = edgequality.Runs.UNKNOWN
        self._vitmatte_noticed = set()
        # Each level's last refine on Segment, in seconds: its cost line says it.
        self._edge_seconds = {}
        # The window's Edge quality: one setting for Single, Segment and Batch, for
        # this session. Then where Single's and Batch's next refine runs (the CPU
        # once chosen after the GPU couldn't), and the level Single's result had
        # before its refine (the toast's Undo goes back to it).
        self._edge_quality = EdgeQuality.OFF
        self._edges_on = EdgesDevice.AUTO
        self._batch_on = EdgesDevice.AUTO
        self._refine_from = EdgeQuality.OFF
        # The toast about the last refine, on any page, while it's up (edges_toast).
        self._edges_toast = None
        # The level a toast's Undo went back to, until the level changes again: its
        # result showing is no news, so it gets no toast (undo_refine).
        self._undone = None
        self._result_decode = _Decode.SHOWN
        # Single's result at Off as last shown, for Compare: (its _Kept at Off,
        # Gdk.Texture). Compare shows it while the result has its folder, background
        # and blur; Compare's own recomposite makes another (_sync_compare).
        self._off_seen = None
        self._compares_made = 0        # Compare's pictures so far, to name each one's file
        self._edge_footer = _EdgeFooter.NONE
        self.seg_busy = False
        self.seg_objects = []
        self.seg_points = []           # accumulated [x, y, label] in point mode
        self._seg_box = None           # point mode's box prompt (x0, y0, x1, y1), or None
        self.seg_point_mask = None     # last point-mode mask path
        self._seg_point_contour = None  # its outline, to show it again
        self._seg_point_quality = Quality.FULL   # how that mask came back
        # Every change of the prompts takes a new revision, and a mask keeps
        # the one it was decoded for: Keep, Done and Save use a mask only for
        # the prompts as they are.
        self._seg_revs = itertools.count(1)
        self._seg_rev = 0              # Click to select's prompts' revision
        self._seg_mask_rev = -1        # the revision seg_point_mask was decoded for
        self._seg_kept = []            # point mode's kept objects: [{"mask", "contour"}]
        self._refine = None            # the _Refine under way in Everything, or None
        self._seg_draft_timer = 0      # the rest before a dragged box's draft decode
        self._seg_box_change = BoxChange.DONE   # DRAGGING while a box is drawn or dragged
        self._seg_quality = Quality.FULL  # what the newest decode asked for
        self._seg_draft_owed = Owed.NOTHING
        self._seg_maps = None          # (label, general, depth) map paths of seg_objects
        self._seg_shown_mode = "everything"
        self._seg_stash = {}           # mode -> what it found, while the other mode shows
        self._seg_input = None         # Segment's input for the open image, once written
        self._seg_input_pixbuf = None  # the pixels it holds: those of Segment's document
        self._seg_input_token = None   # its encode while one runs; a new image replaces it
        self._seg_input_waiting = []   # (ready, failed) of each caller waiting for it
        self._seg_layers_loading = None  # token of the objects being decoded, if any
        self.seg_result_output = None
        self._seg_rows = {}            # object id -> layer-list row widgets
        self._settings_path = None     # the worker's settings.json, from its "ready"
        # What a new worker waits to say, once no job is in flight: an Engine
        # change, or a GPU runtime just installed. None when nothing waits.
        self._engine_switch = None
        self._gpu_dialog = None        # GPU support's dialog, kept while an install runs
        self._onnx_auto_checked = False  # this session looked for the GPU ONNX Runtime already
        self._gpu_backend = gpubackend.backend(os.environ, VENV_PY)
        gpu_problem = self._start_first_worker()
        self._worker_state = WorkerState.UP if self.worker.ok else WorkerState.DOWN

        self.toasts = Adw.ToastOverlay()
        self.set_content(self.toasts)
        if gpu_problem:
            self._toast(gpu_problem)
        tv = Adw.ToolbarView()
        self.toasts.set_child(tv)

        header = Adw.HeaderBar()
        # A tab change crossfades, as libadwaita's own transition does, so the
        # page doesn't cut; the sidebar's rows fade with it (_build_sidebar).
        self.stack = Adw.ViewStack(enable_transitions=True,
                                   transition_duration=PAGE_TRANSITION_MS)
        switcher = Adw.ViewSwitcher(stack=self.stack,
                                    policy=Adw.ViewSwitcherPolicy.WIDE)
        header.set_title_widget(switcher)
        open_btn = Gtk.Button(icon_name="document-open-symbolic")
        open_btn.set_tooltip_text("Open image")
        open_btn.connect("clicked", self._on_open_image)
        header.pack_start(open_btn)
        help_btn = Gtk.Button(icon_name="help-about-symbolic")
        help_btn.set_tooltip_text("How to use bg-be-gone")
        help_btn.connect("clicked", lambda *_: self._on_help())
        header.pack_end(help_btn)
        menu = Gio.Menu()
        menu.append_section(None, colorscheme.menu_section())
        menu.append("How to use…", "app.help")
        # What an interrupted or waiting upgrade left beside the install: gigabytes too.
        threading.Thread(target=plat.clear_update_leftovers, name="update-leftovers",
                         daemon=True).start()
        if self._gpu_backend is not None:
            # Copies of the worker a closed session left: gigabytes, on a thread.
            threading.Thread(target=self._gpu_backend.clear_leftovers, name="gpu-leftovers",
                             daemon=True).start()
            menu.append("GPU support…", "win.gpu-support")
            gpu_support = Gio.SimpleAction.new("gpu-support", None)
            gpu_support.connect("activate", self._on_gpu_support)
            self.add_action(gpu_support)
        menu.append("Open log", "win.open-log")
        menu.append("About bg-be-gone", "app.about")
        open_log = Gio.SimpleAction.new("open-log", None)
        open_log.connect("activate", self._on_open_log)
        self.add_action(open_log)
        menu_btn = menus.menu_button(menu, icon_name="open-menu-symbolic",
                                     tooltip_text="Main menu")
        menu_btn.get_popover().add_child(colorscheme.switcher(), colorscheme.MENU_ITEM)
        # The update badge goes over the button's corner, once the update panel exists.
        menu_corner = Gtk.Overlay(child=menu_btn)
        header.pack_end(menu_corner)
        tv.add_top_bar(header)
        # Stays up while there is no worker, since nothing would answer a request.
        self.worker_banner = Adw.Banner()
        self.worker_banner.set_button_label("Restart")
        self.worker_banner.connect("button-clicked", lambda *_: self._restart_worker())
        tv.add_top_bar(self.worker_banner)

        body = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        # libadwaita's sidebar surface sets it off from the pages, with no line.
        sidebar = self._build_sidebar()
        sidebar.add_css_class("sidebar-pane")
        # Its own width, not its rows' (SIDEBAR_PX), and never a share of the
        # spare width (659 px of a maximized window), which a page needs.
        sidebar.set_hexpand(False)
        body.append(sidebar)
        self.stack.set_hexpand(True)
        body.append(self.stack)
        tv.set_content(body)
        tv.add_bottom_bar(self._build_statusbar())
        tv.set_bottom_bar_style(Adw.ToolbarStyle.RAISED_BORDER)

        self.single_page = self.stack.add_titled_with_icon(
            self._build_single(), "single", "Single", "image-x-generic-symbolic")
        self.batch = BatchPage(self)
        self.batch_status = self.batch.status
        self.batch_page = self.stack.add_titled_with_icon(
            self.batch.widget, "batch", "Batch", "view-grid-symbolic")
        # NOTE: the old Segment page is built but never shown: its handlers still
        # reach its widgets until its code is removed.
        self._old_segment = self._build_segment()
        self.segment = SegmentPage(self)
        self.segment.settings_rows(self.seg_advanced, self.seg_focus_row, self.seg_detail_row)
        # Loading the model reports on the old page's label: the page shows it while it waits.
        self.seg_status.connect("notify::label", lambda *_: self.segment.model_status(
            self.seg_status.get_text()))
        self.seg_page = self.stack.add_titled_with_icon(
            self.segment.widget, "segment", "Segment", "edit-select-all-symbolic")
        self.stack.connect("notify::visible-child-name", self._on_page_changed)
        # mirror each page's status label into the shared footer
        self._mirror_status(self.status, "single")
        self._mirror_status(self.segment.status, "segment")
        self._mirror_status(self.batch_status, "batch")
        # BGBG_START_PAGE: for development and screenshots only (single, batch or segment).
        if os.environ.get("BGBG_START_PAGE"):
            self.stack.set_visible_child_name(os.environ["BGBG_START_PAGE"])
        self._sync_sidebar_page()
        self._update_footer()
        self._cur_page = self.stack.get_visible_child_name()

        # window-wide drag and drop
        drop = Gtk.DropTarget.new(Gdk.FileList, Gdk.DragAction.COPY)
        drop.connect("drop", self._on_drop)
        self.add_controller(drop)

        # Keyboard shortcuts; the help dialog lists the same ones. A focused text
        # field gets Ctrl+V first, so pasting into the rename pattern still works.
        sc = Gtk.ShortcutController()
        sc.set_scope(Gtk.ShortcutScope.MANAGED)
        for trigger, action in (
                ("<Control>o", lambda: self._on_open_image()),
                ("<Control>v", lambda: self._on_paste()),
                ("<Control>s", self._accel_save),
                ("<Control>Return", self._accel_primary),
                ("Escape", self._accel_cancel),
                ("Return", self._accel_confirm),
                ("KP_Enter", self._accel_confirm),
                ("<Control>z", self._accel_undo),
                ("<Control><Shift>z", self._accel_redo),
                ("<Control>y", self._accel_redo),
                ("<Control><Shift>a", self._accel_keep_none),
                ("<Control>q", lambda: self.close()),
                ("<Control>w", lambda: self.close())):
            # An action that returns False hands the key on to whatever else wants it.
            sc.add_shortcut(Gtk.Shortcut.new(
                Gtk.ShortcutTrigger.parse_string(trigger),
                Gtk.CallbackAction.new(lambda *_, act=action: act() is not False)))
        self.add_controller(sc)
        # Esc on Segment goes to the page's own order first, as its footer says: a
        # toast took it before, so the first Esc only closed "Segment changed".
        esc = Gtk.EventControllerKey(propagation_phase=Gtk.PropagationPhase.CAPTURE)
        esc.connect("key-pressed", lambda _c, key, _code, mods: self._capture_escape(key, mods))
        self.add_controller(esc)
        # Segment's keys go by the pointer, before the focused widget sees them:
        # hovering Source or Result leaves the focus where it was (SegmentPage.key_pressed).
        seg_keys = Gtk.EventControllerKey(propagation_phase=Gtk.PropagationPhase.CAPTURE)
        seg_keys.connect("key-pressed",
                         lambda _c, key, _code, mods: self._capture_segment_key(key, mods))
        seg_keys.connect("key-released",
                         lambda _c, key, _code, mods: self._release_segment_key(key, mods))
        self.add_controller(seg_keys)
        # Tabs, as browsers and file managers switch theirs. Before the focused
        # widget sees the key, as libadwaita's tab view does: a scrolled window
        # that can scroll sideways would take Ctrl+Page Up/Down.
        tabs = Gtk.ShortcutController(propagation_phase=Gtk.PropagationPhase.CAPTURE)
        tabs.set_scope(Gtk.ShortcutScope.MANAGED)
        for trigger, action in (
                ("<Control>Page_Down", lambda: self._accel_page_step(PageStep.NEXT)),
                ("<Control>Page_Up", lambda: self._accel_page_step(PageStep.PREVIOUS)),
                ("<Alt>1", lambda: self._accel_page_at(0)),
                ("<Alt>2", lambda: self._accel_page_at(1)),
                ("<Alt>3", lambda: self._accel_page_at(2))):
            tabs.add_shortcut(Gtk.Shortcut.new(
                Gtk.ShortcutTrigger.parse_string(trigger),
                Gtk.CallbackAction.new(lambda *_, act=action: act() is not False)))
        self.add_controller(tabs)

        self.connect("close-request", self._on_close)
        self._restore_settings()
        # After the restore: the update rules read the saved check and silence.
        self.update_panel = updatepanel.UpdatePanel(
            self, INSTALL_KIND, RUNNING_VERSION, self._settings, self._remember, self._toast)
        # The switch goes just above About.
        menu.insert_item(menu.get_n_items() - 1, self.update_panel.switch_item())
        # An AppImage's update downloads in the footer, as GPU support's own jobs do.
        self.update_panel.attach(menu, menu_btn, self.worker_banner,
                                 footer=self.gpu_task, restart=self.restart_into)
        menu_corner.add_overlay(self.update_panel.badge)
        # Below the worker banner, which keeps the top while it's up.
        tv.add_top_bar(self.update_panel.banner)
        # The few failures that need an answer: dialogs, one at a time, each once.
        self.notice_dialogs = noticedialogs.NoticeDialogs(
            self, self._settings.get(notices.SHOWN_KEY) or [],
            lambda shown: self._remember(**{notices.SHOWN_KEY: shown}))
        if self.update_panel.update_failed is not None:
            self.notice_dialogs.add(self.update_panel.update_failed)
        # After the restore: the one-time "Segment changed" toast reads what was remembered.
        self.segment.page_shown(Visibility.SHOWN if self._cur_page == "segment"
                                else Visibility.HIDDEN)
        if not self.worker.ok:
            self._show_worker_down("Could not start the background process (%s)."
                                   % self.worker.error)

    # ---------- remembered settings ----------
    def _restore_settings(self):
        """Put back last launch's choices, then save each one as it changes.

        The change handlers connect only after the restore, so restoring
        writes nothing.
        """
        self._settings_error = None    # the first failed save, shown once
        # Saves off this thread, once changes settle; _shut_down writes the rest.
        self._settings_writer = settings.Writer(
            on_error=lambda e: GLib.idle_add(self._settings_save_failed, e))
        try:
            self._settings = settings.load()
        except settings.SettingsError as e:
            _log.error("reading the settings failed", exc_info=e)
            self._settings = {}
        # Every value is checked before use: the file is hand-editable, and a bad
        # one falls back to its default instead of keeping the window from opening.
        s = self._settings
        width, height = settings.window_dimension(s.get("window_width")), \
            settings.window_dimension(s.get("window_height"))
        if width and height:
            self.set_default_size(width, height)
        if s.get("window_maximized") is True:
            self.maximize()
        subjects = [v for _, v in SUBJECTS]
        if s.get("subject") in subjects:
            self.subject_row.set_selected(subjects.index(s["subject"]))
        elif s.get("subject") == "custom":
            self.subject_row.set_selected(len(SUBJECTS))
        models = list(modelinfo.PICKER_MODELS)
        if s.get("model") in models:
            self.model_row.set_selected(models.index(s["model"]))
        backgrounds = [v for _, v in BGS]
        if s.get("background") in backgrounds:
            self.bg_row.set_selected(backgrounds.index(s["background"]))
        colour = Gdk.RGBA()
        if isinstance(s.get("custom_colour"), str) and colour.parse(s["custom_colour"]):
            self.color_btn.set_rgba(colour)
        # "blur_strength", not the old "blur": that one was a radius in pixels,
        # which means something else on this scale, so it's left unread.
        blur = s.get("blur_strength")
        if isinstance(blur, (int, float)) and not isinstance(blur, bool) and math.isfinite(blur):
            self.blur_row.set_value(blur)          # the row clamps it to its range
        self.precision_row.set_active(s.get("precision") == Precision.FULL.value)
        self.add_action(colorscheme.action(
            colorscheme.remembered(s.get(colorscheme.SETTING)),
            lambda scheme: self._remember(**{colorscheme.SETTING: scheme.value})))
        self._refresh_bg_costs()                   # in the precision restored
        self.batch.restore()
        self.segment.restore()

        self.subject_row.connect("notify::selected", lambda *_: self._remember(
            subject=("custom" if self.subject_row.get_selected() >= len(SUBJECTS)
                     else SUBJECTS[self.subject_row.get_selected()][1])))
        self.model_row.connect("notify::selected", lambda *_: self._remember(
            model=self.model_row.get_selected_item().get_string()))
        self.bg_row.connect("notify::selected", lambda *_: self._remember(
            background=BGS[self.bg_row.get_selected()][1]))
        self.color_btn.connect("notify::rgba", lambda *_: self._remember(
            custom_colour=self.color_btn.get_rgba().to_string()))
        self.blur_row.connect("notify::value", lambda *_: self._remember(
            blur_strength=int(self.blur_row.get_value())))
        self.precision_row.connect("notify::active", self._on_precision_changed)

    def _remember(self, **values):
        """Save the `values` that changed; a failure is logged once and shown once."""
        changed = {k: v for k, v in values.items() if self._settings.get(k) != v}
        if not changed:
            return
        self._settings.update(changed)
        self._settings_writer.set(**changed)

    def _settings_save_failed(self, e):
        """The writer thread's failure, back on this thread: logged once and shown once."""
        if self._settings_error is None:
            self._settings_error = e
            self._report_failure("saving the settings", e,
                                 "Could not save your settings: %s." % e.reason)
        return False

    def _remembered_folder(self, key):
        """A remembered folder as a Gio.File, if it still exists."""
        folder = settings.existing_folder(self._settings.get(key))
        return Gio.File.new_for_path(folder) if folder else None

    def _source_folder(self):
        """The folder of the opened image, unless it's one of ours (a paste)."""
        if not self.source_path or self._in_tmpdir(self.source_path):
            return None
        return Gio.File.new_for_path(os.path.dirname(os.path.abspath(self.source_path)))

    # ---------- sidebar ----------
    def _build_sidebar(self):
        scroller = Gtk.ScrolledWindow(
            hscrollbar_policy=Gtk.PolicyType.NEVER)
        scroller.set_size_request(SIDEBAR_PX, -1)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16)
        box.set_margin_top(16)
        box.set_margin_bottom(16)
        box.set_margin_start(12)
        box.set_margin_end(12)
        scroller.set_child(box)

        # One coherent picker: friendly Subject presets, plus a "Custom model…"
        # entry that reveals the exact-model list (same pattern as the Background
        # "Custom…" colour reveal). No hidden mode flag.
        model_grp = Adw.PreferencesGroup(title="Model")
        self.subject_row, self._refresh_subject_entries = model_picker(
            "Subject", [(None, [s[1] for s in SUBJECTS] + [CUSTOM_SUBJECT])],
            self._describe_subject)
        self.subject_row.connect("notify::selected", self._on_subject_changed)
        self._add_subject_gpu_link()
        model_grp.add(self.subject_row)
        model_grp.add(self.subject_gpu_row)

        self.model_row, self._refresh_model_entries = model_picker(
            "Model",
            [(family.value, keys)
             for family, keys in modelinfo.by_family(modelinfo.PICKER_MODELS)],
            self._describe_bg_model)
        self.model_row.set_visible(False)
        self.model_row.connect("notify::selected", self._on_bg_model_changed)
        model_grp.add(self.model_row)
        self._refresh_bg_subtitles()

        # Shown only when the worker says it can run PyTorch, so an install
        # without it looks as it always did.
        self.model_adv = Adw.ExpanderRow(title="Advanced")
        self.engine_row = Adw.ComboRow(
            title="Engine", model=Gtk.StringList.new([e[0] for e in ENGINES]))
        self.engine_row.set_subtitle(ROW_PURPOSE)
        self._engine_handler = self.engine_row.connect("notify::selected", self._on_engine_changed)
        self._engine_saved = self.engine_row.get_selected()   # the row's last saved choice
        self.model_adv.add_row(self.engine_row)
        # Off: BiRefNet runs in fp16 on PyTorch. It reaches the worker in each
        # request, so the worker's sessions follow it without a restart.
        self.precision_row = Adw.SwitchRow(title="Full precision")
        self.model_adv.add_row(self.precision_row)
        self.model_adv.set_visible(False)
        model_grp.add(self.model_adv)
        self.model_grp = model_grp
        # Single and Batch share the Model rows, Segment has its own: a stack
        # crossfades them with the tab's page, in step. Segment's page is a box
        # so it can stay empty when this install can't segment.
        # An AdwViewStack too, so its crossfade has the page's own curve.
        self.sidebar_pages = Adw.ViewStack(enable_transitions=True,
                                           transition_duration=PAGE_TRANSITION_MS,
                                           hhomogeneous=False, vhomogeneous=False)
        self.sidebar_pages.add_named(model_grp, "model")
        seg_page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        seg_page.append(self._build_seg_group())
        self.sidebar_pages.add_named(seg_page, "segment")
        box.append(self.sidebar_pages)

        self._build_output_rows()
        return scroller

    def _build_output_rows(self):
        """Background, Custom colour and Blur strength, in the list the Result
        headers' Output popovers show (_output_button)."""
        self.output_list = Gtk.ListBox(selection_mode=Gtk.SelectionMode.NONE)
        self.output_list.add_css_class("boxed-list")
        self.output_list.set_size_request(320, -1)
        self.bg_row = Adw.ComboRow(
            title="Background",
            model=Gtk.StringList.new([b[0] for b in BGS]))
        self.bg_row.connect("notify::selected", lambda *_: self._sync_color())
        self.output_list.append(self.bg_row)

        self.color_row = Adw.ActionRow(title="Custom color")
        self.color_btn = Gtk.ColorDialogButton.new(Gtk.ColorDialog())
        rgba = Gdk.RGBA()
        rgba.parse("#00b140")
        self.color_btn.set_rgba(rgba)
        self.color_btn.connect("notify::rgba", self._on_output_changed)
        self.color_btn.set_valign(Gtk.Align.CENTER)
        self.color_row.add_suffix(self.color_btn)
        self.color_row.set_sensitive(False)
        self.output_list.append(self.color_row)

        # A share of the picture's size (background.py), so it looks the same on any photo.
        self.blur_row = Adw.SpinRow(
            title="Blur strength", subtitle="The same look on any photo size",
            adjustment=Gtk.Adjustment(
                value=background.STRENGTH_DEFAULT, lower=background.STRENGTH_MIN,
                upper=background.STRENGTH_MAX, step_increment=1, page_increment=5))
        self.blur_row.set_visible(False)
        self.blur_row.connect("notify::value", self._on_output_changed)
        self.output_list.append(self.blur_row)
        self._output_buttons = []
        self._output_hidden = set()     # Output buttons showing only their icon
        self._output_owner = None       # the popover holding the rows, if any

    def _output_button(self):
        """The Output button for a Result header: the current background, as
        text, and a popover with its settings, shared by every page."""
        content = Adw.ButtonContent(icon_name="preferences-color-symbolic")
        button = Gtk.MenuButton(child=content)
        button.add_css_class("flat")
        popover = Gtk.Popover()
        button.set_popover(popover)

        def show_rows(*_):
            # One set of rows: they move into whichever popover opens. Their
            # parent is the popover's own contents widget, so the popover
            # that holds them is kept here to hand them over.
            owner = self._output_owner
            if owner is not popover:
                if owner is not None:
                    owner.set_child(None)
                popover.set_child(self.output_list)
                self._output_owner = popover
        popover.connect("show", show_rows)
        self._output_buttons.append((button, content))
        self._sync_output_buttons()
        return button

    def set_output_label(self, button, shown):
        """An Output button with the background's name beside its icon (OutputLabel.SHOWN),
        or only the icon, its name in the tooltip (OutputLabel.HIDDEN): a narrow header."""
        if shown is OutputLabel.HIDDEN:
            self._output_hidden.add(button)
        else:
            self._output_hidden.discard(button)
        self._sync_output_buttons()

    def _sync_output_buttons(self):
        """Name the background on every Output button: in its label, tooltip
        and accessible name, so it reads without the colour swatch."""
        name = BG_SHORT_NAMES[BGS[self.bg_row.get_selected()][1]]
        hidden = getattr(self, "_output_hidden", set())
        for button, content in getattr(self, "_output_buttons", []):
            # Only the icon: Adw.ButtonContent drops an empty label and its spacing.
            content.set_label("" if button in hidden else name)
            button.set_tooltip_text("Background: %s" % name)
            button.update_property([Gtk.AccessibleProperty.LABEL],
                                   ["Output background: %s" % name])

    def _build_statusbar(self):
        """Persistent window footer: device (left), the active page's status/hint
        (centre), and page context (right). Consolidates what used to be a
        sidebar device row plus scattered per-page labels."""
        bar = Gtk.CenterBox()
        bar.add_css_class("statusbar")
        bar.set_margin_start(12)
        bar.set_margin_end(12)
        bar.set_margin_top(4)
        bar.set_margin_bottom(4)

        dev = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        dev.set_valign(Gtk.Align.CENTER)
        self.device_dot = Gtk.Box()
        self.device_dot.add_css_class("dev-dot")
        self.device_dot.set_valign(Gtk.Align.CENTER)
        self.device_lbl = Gtk.Label(xalign=0, label="Detecting device…")
        self.device_lbl.add_css_class("dim-label")
        dev.append(self.device_dot)
        dev.append(self.device_lbl)
        # GPU support installing on its own: the first run's, or the GPU ONNX Runtime's.
        self.gpu_task = gpupanel.FooterTask()
        dev.append(self.gpu_task)
        bar.set_start_widget(dev)

        centre = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        centre.set_valign(Gtk.Align.CENTER)
        self.footer_status = Gtk.Label(label="")
        self.footer_status.add_css_class("status-label")
        self.footer_status.set_ellipsize(3)          # PANGO_ELLIPSIZE_END
        centre.append(self.footer_status)
        # Shared progress bar: long, frame-wise or step-wise work (GIF removal,
        # "segment everything") reports here so it's always visible in the footer.
        self.footer_progress = Gtk.ProgressBar()
        self.footer_progress.add_css_class("footer-progress")
        self.footer_progress.set_valign(Gtk.Align.CENTER)
        self.footer_progress.set_size_request(150, -1)
        self.footer_progress.set_visible(False)
        self._footer_motion = ProgressMotion(self.footer_progress)
        centre.append(self.footer_progress)
        # The bar's count ("12 / 30") sits beside it, not drawn above it, so
        # the bar's middle lines up with the text's at any font size. It
        # shows the bar's own text, and comes and goes (and fades) with it.
        count = Gtk.Label(valign=Gtk.Align.CENTER)
        count.add_css_class("status-label")
        count.add_css_class("numeric")
        for prop in ("text", "visible", "opacity"):
            self.footer_progress.bind_property(
                prop, count, "label" if prop == "text" else prop,
                GObject.BindingFlags.SYNC_CREATE)
        centre.append(count)
        bar.set_center_widget(centre)
        self._footer_centre = centre
        self._footer_extra = None       # a page's own footer widget (set_footer_extra)

        self.footer_context = Gtk.Label(label="")
        self.footer_context.add_css_class("dim-label")
        self.footer_context.add_css_class("status-label")
        bar.set_end_widget(self.footer_context)
        return bar

    def _footer_progress(self, done, total):
        """Show frame/step progress in the shared footer bar (GIF + segmentation)."""
        total = max(int(total), 1)
        self._footer_motion.move_to(min(1.0, done / total))
        self.footer_progress.set_text("%d / %d" % (done, total))

    @staticmethod
    def _download_text(msg):
        """A download reply as text, like "312 of 973 MB (32%)"; only the MB
        when the server gave no size."""
        mb = 1024 * 1024
        if not msg.get("total"):
            return "%d MB" % (msg["done"] // mb)
        return "%d of %d MB (%d%%)" % (msg["done"] // mb, msg["total"] // mb,
                                       100 * msg["done"] // msg["total"])

    def _footer_download(self, msg):
        mb = 1024 * 1024
        if msg.get("total"):
            self._footer_progress(msg["done"] // mb, msg["total"] // mb)
            self.footer_progress.set_text("%d / %d MB" % (msg["done"] // mb, msg["total"] // mb))
        if msg.get("total") and msg["done"] >= msg["total"]:
            self._footer_loading()             # loading the model comes next

    def _footer_loading(self):
        """Pulse the footer bar while a model loads: there's no fraction to show."""
        self.footer_progress.set_text("")
        self._footer_motion.unknown()

    def _hide_footer_progress(self):
        if getattr(self, "footer_progress", None) is not None:
            self._footer_motion.fade_out()

    def _mirror_status(self, label, page):
        """Reflect a per-page status label into the footer while its page is
        active — no call-site changes, just watch the label's text property."""
        def cb(*_):
            if self.stack.get_visible_child_name() == page:
                self.footer_status.set_text(label.get_text())
        label.connect("notify::label", cb)

    def _update_footer(self):
        page = self.stack.get_visible_child_name()
        cur = {"single": getattr(self, "status", None),
               "segment": getattr(getattr(self, "segment", None), "status", None),
               "batch": getattr(self, "batch_status", None)}.get(page)
        if cur is not None:
            self.footer_status.set_text(cur.get_text())
        try:
            self.footer_context.set_text(self._footer_context())
        except AttributeError:
            # A row it reads isn't built yet, or has nothing picked: no context to show.
            self.footer_context.set_text("")

    def _footer_context(self):
        page = self.stack.get_visible_child_name()
        if page == "segment":
            # The model actually loaded, once there is one: Auto, or a step-down
            # after a failure, may differ from the row's choice.
            model = self._seg_model_name()
            return "Segment · %s" % model if model else "Segment"
        if page == "batch":
            return "Batch"
        i = self.subject_row.get_selected()
        name = (modelinfo.BG_MODELS[self._bg_model_key()].short if i >= len(SUBJECTS)
                else SUBJECTS[i][0])
        return "Single · %s" % name

    def _set_device(self, provider, label):
        self.device_lbl.set_text(label)
        cls = VENDOR_CSS[device_vendor(provider, label)]
        for c in VENDOR_CSS.values():
            self.device_dot.remove_css_class(c)
        self.device_dot.add_css_class(cls)
        self.device_dot.set_tooltip_text(label)

    def _start_worker(self, first_id=1):
        """Start this window's worker; replies from one it replaced are dropped.

        A replacement starts its ids at `first_id`, the old worker's next one,
        so no request id is ever used twice.
        """
        def deliver(msg):
            if self.worker is worker:
                self._on_worker_message(msg)

        launch = Launch(VENV_PY, WORKER, LOG, plat.worker_env(), plat.subprocess_flags())
        worker = Worker(launch, _to_main_loop, deliver, first_id=first_id)
        self.worker = worker
        self._forget_seg_model()           # a new worker holds no Segment model

    def _start_first_worker(self):
        """Start the window's first worker, on a GPU runtime the last session left waiting.

        That session's close couldn't put it in place (on Windows, a file the
        worker held open). Before any worker runs, nothing holds the old one.

        Returns None when it went well; else what to say.
        """
        problem = self._put_waiting_gpu_runtime_in_place()
        self._start_worker()
        return problem

    def _offer_engines(self, on_offer, settings_path):
        """Show Model > Advanced > Engine when the worker can run PyTorch,
        set to what the worker's own settings file says."""
        self._settings_path = settings_path
        shown = "torch" in on_offer and bool(settings_path)
        if shown:
            current = selection.read_setting(settings_path)
            index = next(i for i, e in enumerate(ENGINES) if e[1] is current)
            with self.engine_row.handler_block(self._engine_handler):
                self.engine_row.set_selected(index)
        self._engine_saved = self.engine_row.get_selected()
        self.model_adv.set_visible(shown)

    def _on_engine_changed(self, *_):
        if self.engine_row.get_selected() == self._engine_saved:
            return          # nothing new to save: e.g. the row put back below
        label, engine = ENGINES[self.engine_row.get_selected()]
        try:
            selection.save_setting(engine, self._settings_path)
        except settings.SettingsError as err:
            self._toast("Couldn't save the engine setting: %s" % err.reason)
            # Back to what is saved and running: the row mustn't claim a choice
            # that neither the file nor the worker has.
            self.engine_row.set_selected(self._engine_saved)
            return
        self._engine_saved = self.engine_row.get_selected()
        # A new worker reads the setting at start-up, so nothing of the old
        # engine (a PyTorch start-up in flight, its GPU context) carries over.
        self._engine_switch = "Engine: %s." % label
        if self._job_in_flight():
            self._toast("Engine: %s, once the current job is done." % label)
        self._replace_worker_when_idle()
        self._mark_stale()

    def _job_in_flight(self):
        """Whether a request is out to the worker, or an input is being made for one."""
        return self._requests.any_live() or bool(self._preparing)

    def _replace_worker_when_idle(self):
        """Swap in a new worker for an Engine change once no job is in flight.

        Called again whenever a job ends, so the active one finishes first.
        """
        if self._engine_switch is None:
            return
        if self._job_in_flight():
            return
        if self._worker_state is WorkerState.DOWN:
            return          # Restart starts the new worker, and that applies the change
        toast, self._engine_switch = self._engine_switch, None
        old = self.worker
        self.seg_loaded_for = None     # the new worker holds no encoded image
        # The old worker's abandoned requests will never answer now.
        for req in self._requests.drop_abandoned():
            self._remove_temp_input(req.input)
            self._drop_kept(req.kept)
        backend = self._gpu_backend
        if backend is not None and backend.waiting():
            # What waits replaces files this worker runs on. So it goes first.
            old.shutdown()
            toast = self._put_waiting_gpu_runtime_in_place() or toast
            self._rescan_gpu_dialog()
        else:
            threading.Thread(target=old.shutdown, daemon=True).start()
        self._start_worker(first_id=old.next_id)
        if not self.worker.ok:
            # As a failed first start or Restart: every action would wait on nothing.
            self._show_worker_down("Could not start the background process (%s)."
                                   % self.worker.error)
            return
        self._toast(toast)

    def _put_waiting_gpu_runtime_in_place(self):
        """With the worker shut down: swap in a GPU runtime that passed its test while it ran.

        Windows renames the tested worker over this one's folder; beside an
        AppImage, an update takes the old runtime's place. None when it went
        well (or nothing waited); else what to say. What waits then still
        waits, for the next Restart or the window's close.
        """
        backend = self._gpu_backend
        if backend is None or not backend.waiting():
            return None
        try:
            backend.put_in_place()
        except OSError as err:
            return ("Couldn't put GPU support in place (%s). It's tried again when "
                    "bg-be-gone restarts." % err)
        return None

    def _rescan_gpu_dialog(self):
        """GPU support's rows say what's in place now."""
        if self._gpu_dialog is not None:
            self._gpu_dialog.rescan()

    def _on_gpu_installed(self, component):
        """A GPU runtime passed its test: a new worker loads it, once no job is running."""
        self._engine_switch = "%s is in place." % gpusetup.NAMES[component]
        self._replace_worker_when_idle()

    def offer_first_run(self, done):
        """An AppImage's first start: the same choices as --setup, in a dialog, once.

        done() runs once it and the GPU support dialog it may open are closed:
        the launch's next dialog waits for it (whatsnew.LaunchQueue).
        """
        if not isinstance(self._gpu_backend, gpubackend.AppImageRuntimes):
            done()
            return
        if self._settings.get(setupcli.FIRST_RUN_KEY):
            done()
            return
        dialog = gpupanel.FirstRunDialog(
            self._gpu_backend, os.environ, lambda picked: self._on_first_run(picked, done))
        dialog.present(self)

    def _on_first_run(self, picked, done):
        self._remember(**{setupcli.FIRST_RUN_KEY: "offered"})
        if setupcli.Choice.MENU in picked:
            try:
                setupcli.install_menu_entry(setupcli.appimage_path())
            except OSError as err:
                self._toast("Couldn't add the menu entry: %s" % err)
        runtimes = tuple(setupcli.COMPONENT[c] for c in picked if c in setupcli.COMPONENT)
        fetch_model = setupcli.Choice.MODEL in picked
        then = self._fetch_first_model if fetch_model else (lambda: None)
        if not runtimes:
            then()
            done()
            return
        self._gpu_dialog = gpupanel.GpuDialog(
            self._gpu_backend, self._on_gpu_installed, queue=runtimes, on_queue_done=then)
        self._gpu_dialog.connect("closed", lambda *_: done())
        self._gpu_dialog.present(self)

    def offer_whats_new(self, done):
        """The first launch after an update: "What's new", or its toast; done() once it's closed."""
        def claimed_as(whats_new):
            self._whats_new = whats_new

        whatsnewdialog.offer(
            self, whatsnew.install_of(INSTALL_KIND, os.environ), METAINFO, RUNNING_VERSION,
            self.update_panel.open_release_page, self.toast, done, claimed_as)

    def offer_gpu_updates(self, done):
        """The first launch after an update: one toast for the GPU runtimes beside the
        AppImage that its locks outdated, pointing to GPU support's Update."""
        backend = self._gpu_backend
        followed = self._whats_new is not None and self._whats_new.show is not whatsnew.Show.NOTHING
        if followed and isinstance(backend, gpubackend.AppImageRuntimes):
            titles = appimageupdate.outdated_runtimes(backend.root, backend.locks_dir)
            if titles:
                self.toast(appimageupdate.runtimes_toast_text(titles), GPU_SUPPORT,
                           self._on_gpu_support, timeout=whatsnewdialog.TOAST_S)
        done()

    def start_launch_dialogs(self):
        """The launch's dialogs, one at a time: the AppImage's first-run
        setup, then "What's new" and, after an update, GPU support's, then the
        notices known by then (a failed update, then PyTorch's failure), then
        the update banner. The worker banner keeps the top over all of them."""
        self.update_panel.hold_banner()
        self.update_panel.start()       # the check runs while the dialogs show

        def banner(done):
            self.update_panel.release_banner()
            done()

        whatsnew.LaunchQueue([self.offer_first_run, self.offer_whats_new, self.offer_gpu_updates,
                              self.notice_dialogs.launch_step, banner]).start()

    def restart_into(self, appimage):
        """Restart into the AppImage Update put at `appimage`: the window's normal close,
        so a running batch still asks first. The new one starts once this one has
        gone (main), or it would hand its launch to this one.

        Windows' Restart to Update comes here too, with the runtime's folder:
        the close's helper installs the update, then starts bg-be-gone again."""
        self._restart_into = appimage
        self.close()

    def _fetch_first_model(self):
        root = self._gpu_backend.root
        engine = setupcli.model_engine(root)

        def job_for(task):
            def work(report, cancel):
                return setupcli.fetch_model(engine, report, cancel)

            def end(_path, error):
                if error is None:
                    task.succeeded("%s is downloaded" % setupcli.MODEL_NAME)
                else:
                    task.failed(gpupanel.failure_text(error, "The first cutout downloads it."))
            return gpupanel.Job(work, task.progress, end)

        self.gpu_task.start("Downloading %s" % setupcli.MODEL_NAME, job_for)

    def _maybe_add_onnx_gpu(self, msg):
        """An ONNX-only model just ran on the CPU: get the GPU ONNX Runtime, once.

        Only beside an AppImage, only when the GPU could run it and it isn't
        there, and only the first install: after a cancel or a failure, GPU
        support's Add button is the way. A GPU that can't run it yet is
        looked at again next session (ROCm 7 may be installed by then).
        """
        if msg.get("provider") != "CPUExecutionProvider" or "gpu_failed" in msg:
            return  # a GPU fault's move to the CPU: the GPU is there, and failed
        info = modelinfo.BG_MODELS.get(msg.get("model"))
        if info is None or selection.Engine.TORCH in info.download:
            # Segment's, or one PyTorch runs: GPU support's PyTorch row is its way to the GPU.
            return
        backend = self._gpu_backend
        if not isinstance(backend, gpubackend.AppImageRuntimes):
            return
        if self._settings.get(ONNX_AUTO_KEY) or self._onnx_auto_checked:
            return
        if self._gpu_dialog is not None and self._gpu_dialog.running():
            return  # one setup at a time: the next CPU run looks again
        self._onnx_auto_checked = True  # one look a session; a GPU without it may get it later
        name = info.short

        def scanned(scan):
            offer = scan.offers.onnx
            if not offer.available or offer.state is not gpusetup.State.MISSING:
                return GLib.SOURCE_REMOVE
            if self._gpu_dialog is not None and self._gpu_dialog.running():
                self._onnx_auto_checked = False
                return GLib.SOURCE_REMOVE
            self._remember(**{ONNX_AUTO_KEY: "tried"})

            def job_for(task):
                def work(report, cancel):
                    return backend.install(offer, scan.gpu, report, cancel)

                def end(_device, error):
                    if error is None:
                        task.succeeded("GPU support for %s is in place" % name)
                        self._on_gpu_installed(offer.component)
                        self._rescan_gpu_dialog()  # open meanwhile, it offered Add
                    else:
                        task.failed(gpupanel.failure_text(
                            error, "Nothing changed; GPU support… adds it."))
                return gpupanel.Job(work, task.progress, end)

            self.gpu_task.start("Getting GPU support for %s" % name, job_for)
            return GLib.SOURCE_REMOVE

        def look():
            try:
                scan = backend.scan()
            except (OSError, gpusetup.SetupError):
                return  # no GPU to read: nothing to offer, nothing to say
            GLib.idle_add(scanned, scan)

        threading.Thread(target=look, name="gpu-scan", daemon=True).start()

    def _on_gpu_support(self, *_):
        if self._gpu_dialog is None or not self._gpu_dialog.running():
            self._gpu_dialog = gpupanel.GpuDialog(self._gpu_backend, self._on_gpu_installed)
        self._gpu_dialog.present(self)

    def _on_subject_changed(self, *_):
        # The exact-model picker only appears for the "Custom model…" entry.
        custom = self.subject_row.get_selected() >= len(SUBJECTS)
        self.model_row.set_visible(custom)
        self._on_bg_model_changed()

    def _on_bg_model_changed(self, *_):
        self._refresh_bg_subtitles()
        self._mark_stale()
        if getattr(self, "footer_context", None) is not None:
            self._update_footer()

    def _add_subject_gpu_link(self):
        """A row under Subject that says ToonOut needs PyTorch, with "GPU
        support…" (_refresh_bg_subtitles shows it). A row of its own: on the
        Subject row, the button would cut its value to "Anime / il…"."""
        self.subject_gpu_button = Gtk.Button(label=GPU_SUPPORT, action_name="win.gpu-support",
                                             valign=Gtk.Align.CENTER)
        self.subject_gpu_row = Adw.ActionRow(title=TOONOUT_NEEDS_PYTORCH, visible=False)
        self.subject_gpu_row.add_suffix(self.subject_gpu_button)

    def _bg_model_key(self):
        """The background-removal model the Model group picks."""
        i = self.subject_row.get_selected()
        if i >= len(SUBJECTS):                      # "Custom model…"
            return self.model_row.get_selected_item().get_string()
        return self._subject_model(SUBJECTS[i][1]).key

    def _subject_model(self, subject):
        """The model Subject `subject` runs here (options.subject_model), and why."""
        return subject_model(subject, self._bg_engine, self._engine_of(modelinfo.TOONOUT))

    def _describe_subject(self, subject):
        if subject == CUSTOM_SUBJECT:
            return "Custom model…", "Custom model…", "any model, by name"
        label = next(s[0] for s in SUBJECTS if s[1] == subject)
        runs = self._subject_model(subject)
        info = modelinfo.BG_MODELS[runs.key]
        return label, label, modelinfo.row_subtitle(Pick.PRESET, info, self._engine_of(runs.key),
                                                    why=runs.why, stack=self._torch_stack,
                                                    precision=self._precision_of(runs.key))

    def _describe_bg_model(self, key):
        info = modelinfo.BG_MODELS[key]
        return info.short, info.name, modelinfo.entry_subtitle(info, self._engine_of(key),
                                                               self._torch_stack,
                                                               self._precision_of(key))

    def _engine_of(self, key):
        """The engine that runs model `key`: the one its session was made on,
        else the one the worker chose at start-up."""
        return self._engine_used.get(key, self._bg_engine)

    def _asked_precision(self):
        """What Advanced > Full precision asks BiRefNet to run in; requests carry it."""
        row = getattr(self, "precision_row", None)
        return Precision.FULL if row is not None and row.get_active() else Precision.HALF

    def _precision_of(self, key):
        """What model `key` runs in on PyTorch: what its session was made in,
        else what the setting asks, in fp32 once fp16 broke on this GPU."""
        if key in self._precision_used:
            return self._precision_used[key]
        if self._half is HalfPrecision.UNUSABLE:
            return Precision.FULL
        return self._asked_precision()

    def _on_precision_changed(self, *_):
        self._remember(precision=self._asked_precision().value)
        self._precision_used.clear()       # the next request's session is made in the new one
        self._refresh_bg_costs()
        self._mark_stale()

    def _on_half_off(self, msg):
        """The worker's fp16 broke on a result: BiRefNet runs in fp32 until it restarts."""
        self._half = HalfPrecision.UNUSABLE
        self._precision_used.clear()
        self._refresh_bg_costs()

    def _refresh_precision_subtitle(self):
        """Say under Full precision what BiRefNet runs in, and what switching costs."""
        info = modelinfo.BG_MODELS[self._bg_model_key()]
        engine = info.engine_for(self._engine_of(info.key))
        self.precision_row.set_subtitle(modelinfo.precision_row_subtitle(
            self._asked_precision(), self._half, engine,
            modelinfo.precision_switch_cost(info, engine)))

    def _set_bg_engine(self, engine):
        """A worker is ready: BiRefNet runs on `engine`, and no model has a session yet."""
        self._bg_engine = engine
        self._engine_used.clear()
        self._bg_gpu_failed.clear()
        self._precision_used.clear()
        self._refresh_bg_costs()

    def _set_seg_engine(self, engine):
        """SAM runs on `engine`; the Model row's costs follow."""
        self._seg_engine = engine
        if getattr(self, "seg_model_row", None) is not None:
            self._refresh_seg_subtitles()

    def _on_engine_started(self, msg):
        """The worker's PyTorch start-up is over. A model it can't run runs on
        ONNX Runtime, so the costs shown for it are ONNX Runtime's."""
        failed = {TorchModel(k): why for k, why in (msg.get("failed") or {}).items()}
        if msg.get("state") == TorchStart.READY.value:
            start, detail = TorchStart.READY, msg.get("label")
        else:
            start, detail = TorchStart.FAILED, msg.get("reason")
            failed = dict.fromkeys(TorchModel, detail)
        if start is TorchStart.READY:
            self._torch_stack = modelinfo.torch_stack(detail)
            self._half = HalfPrecision(msg.get("half", HalfPrecision.USABLE.value))
            self._refresh_bg_costs()
            if getattr(self, "seg_model_row", None) is not None:
                self._refresh_seg_subtitles()
        if TorchModel.BIREFNET in failed:
            self._set_bg_engine(selection.Engine.ORT)
        if TorchModel.SAM in failed:
            self._set_seg_engine(selection.Engine.ORT)
        self._engine_report = dataclasses.replace(
            self._engine_report, start=start, detail=detail,
            failed=failed if start is TorchStart.READY else {})
        self._sync_engine_subtitle()

    def _sync_engine_subtitle(self):
        """Say under the Engine row what runs where, and on Automatic, why."""
        report = dataclasses.replace(self._engine_report,
                                     setting=ENGINES[self.engine_row.get_selected()][1])
        self.engine_row.set_subtitle(engine_row_subtitle(report))
        # What the one-line subtitle leaves out: where each part runs, and why.
        self.engine_row.set_tooltip_text(engine_row_detail(report))

    def _on_gpu_failed(self, msg):
        """A GPU fault moved a model to the CPU until the worker restarts: its
        rows and the Engine row say so, and no longer name the GPU for it."""
        model = msg.get("model")
        if model in modelinfo.BG_MODELS:
            part = TorchModel.BIREFNET
            self._bg_gpu_failed.add(model)
            self._refresh_bg_subtitles()
        else:
            part = TorchModel.SAM
            if self._seg_in_use is not None:
                self._seg_in_use = {**self._seg_in_use, "provider": msg["provider"],
                                    "label": msg["label"], "gpu": False,
                                    "gpu_failed": msg["gpu_failed"]}
                self._refresh_seg_subtitles()
        self._engine_report = dataclasses.replace(
            self._engine_report, gpu_failed=self._engine_report.gpu_failed | {part})
        self._sync_engine_subtitle()

    def _note_engine_used(self, model, engine, precision):
        """A session for `model` was made on `engine` in `precision`, which can
        differ from the start-up choice: PyTorch failed for it, say, and ONNX
        Runtime took over, or its fp16 broke."""
        if self._engine_used.get(model) is engine and self._precision_used.get(model) is precision:
            return
        self._engine_used[model] = engine
        self._precision_used[model] = precision
        self._refresh_bg_costs()

    def _refresh_bg_costs(self):
        """Show every model's cost on the engine that runs it."""
        self._refresh_subject_entries()
        self._refresh_model_entries()
        self._refresh_bg_subtitles()

    def _refresh_bg_subtitles(self):
        """Name the model in use and what it costs, under the Model group's rows."""
        info = modelinfo.BG_MODELS[self._bg_model_key()]
        # A model a GPU fault moved runs on the CPU until the worker restarts.
        device = (Device.CPU_SINCE_GPU_FAILED if info.key in self._bg_gpu_failed
                  else Device.GPU)
        if self.subject_row.get_selected() >= len(SUBJECTS):
            self.subject_row.set_subtitle("The model chosen below")
            self.subject_row.set_tooltip_text(None)
            self.subject_gpu_row.set_visible(False)
            self.model_row.set_subtitle(
                modelinfo.row_subtitle(Pick.MANUAL, info, self._engine_of(info.key),
                                       device=device, stack=self._torch_stack,
                                       precision=self._precision_of(info.key)))
        else:
            self.subject_row.set_subtitle(
                modelinfo.row_subtitle(Pick.PRESET, info, self._engine_of(info.key),
                                       device=device, stack=self._torch_stack,
                                       precision=self._precision_of(info.key)))
            # Why the anime Subject runs ISNet Anime goes in the tooltip, and in
            # the open list: on the subtitle it wraps beside "Anime / illustration",
            # and the row's value ellipsizes.
            runs = self._subject_model(SUBJECTS[self.subject_row.get_selected()][1])
            self.subject_row.set_tooltip_text(
                "%s, so %s runs" % (runs.why, info.name) if runs.why else None)
            # As Edges' "Needs PyTorch": it leads to where PyTorch is added,
            # where this window can add it.
            self.subject_gpu_row.set_visible(
                runs.why == TOONOUT_NEEDS_PYTORCH and self._gpu_backend is not None)
        if getattr(self, "precision_row", None) is not None:
            self._refresh_precision_subtitle()

    def _sync_color(self):
        bg = BGS[self.bg_row.get_selected()][1]
        self.color_row.set_sensitive(bg == "custom")
        self.blur_row.set_visible(bg == "blur")
        self._sync_output_buttons()
        self._on_output_changed()

    # ---------- Edge quality ----------
    def set_edge_quality(self, quality):
        """Choose the window's Edge quality (an Edges button, the Batch row, a toast's
        Undo, Esc): every Edges button follows, and so does the shown result."""
        if quality is self._edge_quality:
            return
        self._edge_quality = quality
        self._undone = None
        # Its Undo or Back to Soft would act on a level that's no longer the last change.
        self._dismiss_edges_toast()
        self._on_edge_quality_changed()

    def undo_refine(self, level):
        """A refine toast's Undo: back to `level`, with no toast when its result shows.

        The Edges button and the footer already say the level; another "Edges
        refined · Undo" would make Undo a toggle between the two.
        """
        if level is self._edge_quality:
            return              # nothing changed: the next real refine keeps its toast
        self.set_edge_quality(level)
        self._undone = level

    def edges_toast(self, level, text, button, clicked, timeout):
        """The toast about the refine to `level`, on any page, in place of the one before.

        libadwaita queues a new toast behind the one on screen: the first refine's
        Undo would still show after a second, and set the level the second replaced.
        None when the refine is an Undo's (undo_refine).
        """
        if level is self._undone:
            self._undone = None
            return None
        self._dismiss_edges_toast()
        self._edges_toast = self.toast(text, button, clicked, timeout=timeout)
        return self._edges_toast

    def _dismiss_edges_toast(self):
        toast = getattr(self, "_edges_toast", None)  # also before the window is built
        if toast is not None:
            self._edges_toast = None
            toast.dismiss()

    def _on_edge_quality_changed(self):
        """A level was picked, or set back: the result follows."""
        self._sync_edges_buttons()
        stack = getattr(self, "stack", None)            # also before the window is built
        if stack is not None and stack.get_visible_child_name() == "segment":
            # Result follows at once there; Single and Batch say it when they run.
            self._edge_download_notice(self._edge_quality)
        self._on_output_changed()

    def _sync_edges_buttons(self):
        """Every Edges button and the Batch row: the level, what each level costs
        here, how far they reach, and on Single what the button offers now."""
        quality = self._edge_quality
        runs = self._vitmatte_runs_here()
        costs = {}
        for level in STOPS:
            download = (edgequality.Download.DONE if level in self._vitmatte_downloaded
                        else edgequality.Download.NEEDED)
            costs[level] = edgequality.cost(level, runs, download, self._vitmatte_unavailable,
                                            self._edge_seconds.get(level))
        highest = (EdgeQuality.SOFT if self._vitmatte_unavailable is not None
                   else EdgeQuality.FINEST)
        buttons = [getattr(self, "res_edges_button", None)]
        segment = getattr(self, "segment", None)
        if segment is not None:
            buttons.append(segment.edges_button)
            # Refine edge follows what Refined offers.
            segment.sync_refine_edge()
        link = self.gpu_support()
        for button in buttons:
            if button is not None:
                button.set_costs(costs)
                button.set_reachable(highest)
                button.offer_gpu_support(link)
                button.show_level(quality)
        if getattr(self, "res_edges_button", None) is not None:
            self.res_edges_button.show_state(self._single_edges_state())
            self.res_compare_button.set_sensitive(self.res_panel.view.has_before())
        if getattr(self, "batch", None) is not None:
            self.batch.show_edge_quality(quality, costs)

    def _single_edges_state(self):
        """What Single's Edges button offers: Cancel while a refine runs; before
        any result, the note that a pick applies at the next Generate."""
        if self._has_job(Job.RECOMPOSITE) and self._edge_quality.runs_vitmatte:
            return EdgesState.RUNNING
        if self._kept is None:
            return EdgesState.ARMED
        return EdgesState.IDLE

    def _vitmatte_runs_here(self):
        """Where ViTMatte runs: as it last loaded, else as PyTorch's start-up said."""
        if self._vitmatte_runs is not edgequality.Runs.UNKNOWN:
            return self._vitmatte_runs
        if self._engine_report.start is TorchStart.READY:
            return edgequality.Runs.GPU
        return edgequality.Runs.UNKNOWN

    def _edge_download_notice(self, edge):
        """The first use of Refined or Finest says what it downloads, once."""
        if (not edge.runs_vitmatte or edge in self._vitmatte_downloaded
                or edge in self._vitmatte_noticed or self._vitmatte_unavailable is not None):
            return
        self._vitmatte_noticed.add(edge)
        weights = VITMATTE[edge]
        self._toast("%s downloads ViTMatte %s (%s) once, then runs from disk."
                    % (edge.label, weights.size_of.value, size_text(weights.size)))

    def _on_edge_device(self, msg):
        """A ViTMatte loaded: where it runs, and its weights are on disk now."""
        quality = EdgeQuality(msg["quality"])
        self._vitmatte_downloaded.add(quality)
        self._vitmatte_runs = edgequality.Runs.GPU if msg.get("gpu") else edgequality.Runs.CPU
        self._sync_edges_buttons()

    def _edge_step_back(self):
        """Esc on Single while its edges are being refined: back to the level the
        result shows, which drops the run still out. False when nothing runs.

        Segment's Esc keeps the level instead: it stops the refine (SegmentPage.escape).
        """
        page = self.stack.get_visible_child_name()
        if page == "single" and self._kept is not None and self._has_job(Job.RECOMPOSITE) \
                and self._edge_quality is not self._kept.edge:
            self.set_edge_quality(self._kept.edge)
            self.status.set_text("Edge quality back to %s." % self._kept.edge.label)
            return True
        return False

    def refined_in(self, quality, seconds):
        """Segment's refine at `quality` took `seconds`: its cost line says so from now."""
        self._edge_seconds[quality] = seconds
        self._sync_edges_buttons()

    def _edge_back_to_shown(self):
        """The level back to the one Single's result shows, after a change failed or stopped."""
        self.res_panel.view.set_scanning(False)
        if self._kept is not None and self._edge_quality is not self._kept.edge:
            self.set_edge_quality(self._kept.edge)
        self._sync_edges_buttons()

    def _on_output_changed(self, *_):
        """A background setting changed: the shown result follows, live."""
        self._seg_bg_changed()
        # A change still running is for settings that no longer hold, even
        # when this one goes back to what's shown: drop it now, not at the send.
        if self._abandon_jobs({Job.RECOMPOSITE}) is Abandoned.SOME:
            self._recomposite_over()
        if self._kept is None:
            self._mark_stale()           # a result made before it could be kept
            return
        self._schedule_recomposite()

    def _schedule_recomposite(self):
        """Apply the background settings to the shown result, once they rest."""
        if getattr(self, "_kept", None) is None:    # also before the window is built
            return
        if self._recomposite_timer:
            GLib.source_remove(self._recomposite_timer)
        # Debounced: dragging the strength or a colour sends one job, not dozens.
        self._recomposite_timer = GLib.timeout_add(_RECOMPOSITE_DELAY_MS, self._recomposite)

    def _recomposite(self):
        """Put the shown result onto the current background, at the edge
        quality the Edges button says, without the model.

        One job at a time, the latest wins: one still out is abandoned, and
        its reply dropped. Waits while a Generate or a batch runs: _set_busy applies it after.
        """
        self._recomposite_timer = 0
        kept = self._kept
        _model, bg, edge, blur = self.get_settings()
        if kept is None or self.busy or (bg, blur, edge) == (kept.bg, kept.blur, kept.edge):
            return False
        if self._result_decode is _Decode.DECODING:
            return False                 # the result's decode schedules it again
        self._abandon_jobs({Job.RECOMPOSITE})
        req = {"op": "recomposite", "keep_dir": kept.folder, "bg": bg, "blur": blur,
               EDGE_KEY: edge.value}
        if edge is not kept.edge:
            # Solving the edges again takes seconds on a big photo; ViTMatte
            # can be canceled between its tiles (Esc steps back).
            self.status.set_text(_edge_change_text(edge))
            self._edge_download_notice(edge)
            self.gen_cancel_btn.set_sensitive(edge.runs_vitmatte)
            view = self.res_panel.view
            if edge.runs_vitmatte and kept.animation is None:
                # Result keeps what it shows, shimmering along the band once the
                # worker says where it is (set_scan_band); the refined one is
                # revealed over it.
                view.keep_previous()
                self._refine_from = kept.edge
                if self._edges_on is EdgesDevice.CPU:
                    req["device"] = EdgesDevice.CPU.value
            else:
                view.forget_previous()
        if kept.animation is None:
            self._live_made += 1
            req["output"] = os.path.join(self.tmpdir, "live-%d.png" % self._live_made)
            # The result panel draws its own checkerboard behind a still.
            req["preview"] = False
            req["png"] = "fast"              # as for Generate
        else:
            self._animations_made += 1
            req["output"] = os.path.join(
                self.tmpdir, "result-%d%s" % (self._animations_made, kept.animation["suffix"]))
            req.update({k: kept.animation[k] for k in ("input", "rot", "fh", "fv")})
            self.gen_cancel_btn.set_sensitive(True)
            if edge is kept.edge:
                self.status.set_text("Changing the background…")
        self._send_job(Job.RECOMPOSITE, req, alpha=_alpha_of(bg),
                       kept=_Kept(kept.folder, bg, blur, edge, kept.animation))
        self._sync_edges_buttons()
        return False

    def _on_recomposited(self, req, msg):
        """Show a re-composited result; Save and its JPEG offer follow it."""
        self._recomposite_over()
        output = msg["output"]
        if self._kept is None or req.kept.folder != self._kept.folder:
            _remove_quietly(output)       # for a result that's gone since
            return
        # The same result on another background: Result keeps its rotate,
        # flip and zoom, which Save bakes in.
        if msg["frames"] > 1:
            self._animations.add(output)
            if not self.res_panel.view.load_file(output, Transform.KEEP):
                self.res_panel.view.load_file(msg["preview"], Transform.KEEP)
        else:
            self._live_results.add(output)
        self._replace_result(output)
        self._result_alpha = req.alpha
        was = self._kept
        self._kept = req.kept
        changed = []
        edge_changed = req.kept.edge is not was.edge
        if (req.kept.bg, req.kept.blur) != (was.bg, was.blur) or not edge_changed:
            changed.append("Background: %s" % BG_SHORT_NAMES.get(req.kept.bg, "Custom"))
        if edge_changed:
            changed.append("Edge quality: %s" % req.kept.edge.label)
        self.status.set_text(" · ".join(changed) + ".")
        if msg["frames"] > 1:
            self._sync_compare()
            self.save_btn.set_sensitive(True)
            return
        self.save_btn.set_sensitive(False)
        refined = edge_changed and req.kept.edge.runs_vitmatte

        def decoded(loaded):
            if loaded is Loaded.SHOWN and self.result_output == output \
                    and not self._has_job(Job.OPEN):
                self.save_btn.set_sensitive(True)
                self._sync_compare()
                if refined:
                    self._refined_shown(req.kept.edge, msg.get("see_through", 0.0))
        self.res_panel.view.load_file_async(output, Transform.KEEP, done=decoded)

    def _refined_shown(self, level, see_through):
        """Single's refined result is on screen: the reveal, and its toast."""
        view = self.res_panel.view
        view.set_scanning(False)
        view.reveal_from_previous()
        self._sync_edges_buttons()
        if see_through > edgequality.SEE_THROUGH_WARN:
            self.edges_toast(level, edgequality.see_through(level), edgequality.BACK_TO_SOFT,
                             lambda: self.set_edge_quality(EdgeQuality.SOFT),
                             timeout=edgequality.STAYS)
            return
        before = self._refine_from
        self.edges_toast(level, edgequality.EDGES_REFINED, edgequality.UNDO,
                         lambda: self.undo_refine(before),
                         timeout=edgequality.REFINED_TOAST_S)

    def _recomposite_over(self):
        self.gen_cancel_btn.set_sensitive(self.busy and self._has_job(Job.SINGLE))
        self._hide_footer_progress()
        self._sync_edges_buttons()

    # ---------- Compare: the shown result at Off ----------
    def _sync_compare(self):
        """Single's result just showed: Compare's picture follows it.

        Compare shows the model's own edges on the result's own background and
        blur. A result at Off is that picture itself, kept for the refine after
        it; a refined one takes the last one kept when it still matches, and
        else Compare waits, grayed, for one recomposited at Off.
        """
        kept = self._kept
        view = self.res_panel.view
        if kept is None or kept.animation is not None:
            self._drop_compare()          # an animation is never refined
            return
        at_off = dataclasses.replace(kept, edge=EdgeQuality.OFF)
        if kept.edge is EdgeQuality.OFF:
            self._abandon_jobs({Job.COMPARE})
            self._off_seen = (at_off, view.shown_texture())
            view.set_before(None)         # nothing refined to compare with
        elif not kept.edge.runs_vitmatte:
            self._abandon_jobs({Job.COMPARE})
            view.set_before(None)         # Soft: Compare is for a refine
        elif self._off_seen is not None and self._off_seen[0] == at_off:
            self._abandon_jobs({Job.COMPARE})
            view.set_before(self._off_seen[1])
        else:
            view.set_before(None)
            self._ask_compare(at_off)
        self._sync_edges_buttons()

    def _ask_compare(self, at_off):
        """Recomposite the shown result at Off for Compare; one asked before goes.

        Off reads the model's own cut-out, so no ViTMatte runs: it's quick.
        """
        self._abandon_jobs({Job.COMPARE})
        self._compares_made += 1
        output = os.path.join(self.tmpdir, "compare-%d.png" % self._compares_made)
        self._send_job(Job.COMPARE, {
            "op": "recomposite", "keep_dir": at_off.folder, "bg": at_off.bg,
            "blur": at_off.blur, EDGE_KEY: EdgeQuality.OFF.value, "output": output,
            "preview": False, "png": "fast"}, kept=at_off)

    def _on_compare_reply(self, req, msg):
        """Compare's picture, for the result shown when it was asked.

        A failed one leaves Compare grayed, as Segment's does: the result shows,
        and only the comparison is missing.
        """
        if msg.get("type") != "recomposited":
            if msg.get("type") == "error":
                _log.warning("Compare's picture failed: %s", msg.get("message"))
            return
        output = msg["output"]

        def loaded(texture):
            _remove_quietly(output)       # the texture holds its pixels now
            if isinstance(texture, Exception):
                _log.warning("Compare's picture didn't load: %s", texture)
                return
            self._off_seen = (req.kept, texture)
            kept = self._kept
            if kept is not None and dataclasses.replace(kept, edge=EdgeQuality.OFF) == req.kept \
                    and kept.edge.runs_vitmatte:
                self.res_panel.view.set_before(texture)
                self._sync_edges_buttons()
        load_texture_async(output, loaded)

    def _drop_compare(self):
        """The result changed for good: Compare has nothing to show until it's refined."""
        self._abandon_jobs({Job.COMPARE})
        self._off_seen = None
        if getattr(self, "res_panel", None) is not None:
            self.res_panel.view.set_before(None)

    def _stop_recomposite(self):
        """Drop a pending or running background change: a new result replaces it."""
        if self._recomposite_timer:
            GLib.source_remove(self._recomposite_timer)
            self._recomposite_timer = 0
        if self._abandon_jobs({Job.RECOMPOSITE}) is Abandoned.SOME:
            self._recomposite_over()

    def _new_kept(self, bg, blur, edge, animation=None):
        """A new folder for what a Generate keeps; the result owns it once shown."""
        self._kept_made += 1
        folder = os.path.join(self.tmpdir, "kept-%d" % self._kept_made)
        return _Kept(folder, bg, blur, edge, animation)

    def _adopt_kept(self, kept):
        """The shown result was made from `kept`: the one before goes."""
        if kept is None:
            return
        if self._kept is not None and self._kept.folder != kept.folder:
            shutil.rmtree(self._kept.folder, ignore_errors=True)
        self._kept = kept
        self._sync_edges_buttons()
        # A change made while it generated applies now; so does Refined or Finest
        # after a Generate's first pass, which is Off (_on_generate).
        self._schedule_recomposite()

    def _forget_kept(self):
        """The result is gone: so is what it was made from."""
        if self._kept is not None:
            shutil.rmtree(self._kept.folder, ignore_errors=True)
        self._kept = None
        if getattr(self, "res_panel", None) is not None:
            self.res_panel.view.forget_previous()
        self._drop_compare()
        self._sync_edges_buttons()

    def _drop_kept(self, kept):
        """Delete a request's kept folder, unless the shown result owns it."""
        if kept is None or (self._kept is not None and kept.folder == self._kept.folder):
            return
        shutil.rmtree(kept.folder, ignore_errors=True)

    def _seg_bg_changed(self, *_):
        if getattr(self, "segment", None) is not None:
            self.segment.output_changed()
        if getattr(self, "seg_panel", None) is None:
            return
        if self.stack.get_visible_child_name() == "segment":
            self._update_seg_preview()
        elif self.seg_result_output is not None:
            # Changed from another page: redrawn on the way back (_on_page_changed).
            self._seg_preview_stale = True

    def get_settings(self):
        model = self._bg_model_key()
        bg = BGS[self.bg_row.get_selected()][1]
        if bg == "custom":
            c = self.color_btn.get_rgba()
            bg = "#%02x%02x%02x" % (round(c.red * 255), round(c.green * 255),
                                    round(c.blue * 255))
        return model, bg, self._edge_quality, int(self.blur_row.get_value())

    # ---------- segmentation sidebar + page ----------
    def _build_seg_group(self):
        grp = Adw.PreferencesGroup(title="Segmentation")
        self.seg_grp = grp
        # Mode lives on the page as a segmented control (see _build_segment).

        # The model and detail first, as on Single: they decide what a run
        # finds; focus speed only how hovering picks among it. The device
        # shows once, in the sidebar footer.
        self.seg_model_row, _ = model_picker("Model", [(None, [SEG_AUTO])],
                                             self._describe_seg_model)
        self.seg_model_row.connect("notify::selected", self._on_seg_model_changed)
        grp.add(self.seg_model_row)

        self.seg_detail_row = Adw.ComboRow(
            title="Detail", model=Gtk.StringList.new([d[0] for d in SEG_DETAIL]))
        self.seg_detail_row.set_subtitle("Finer finds more, but is slower")
        grp.add(self.seg_detail_row)

        # How long to hover before drilling to the part.
        self.seg_focus_row = Adw.ComboRow(
            title="Focus speed",
            model=Gtk.StringList.new([f[0] for f in SEG_FOCUS]))
        self.seg_focus_row.set_subtitle("Hover this long to focus a sub-object")
        self.seg_focus_row.set_selected(1)     # Normal
        self.seg_focus_row.connect("notify::selected", self._on_seg_focus_changed)
        grp.add(self.seg_focus_row)

        # SAM's masks come with specks around them and pinholes in them. The
        # cleanup goes by size, so it can't tell a speck from a stud, or a
        # pinhole from a buttonhole: this row turns it off (seg.Cleanup).
        self.seg_cleanup_row = Adw.SwitchRow(
            title="Clean up specks and holes",
            subtitle="Drops stray dots and fills pinholes. "
                     "Turn off to keep tiny parts and real openings.")
        self.seg_cleanup_row.set_active(True)
        grp.add(self.seg_cleanup_row)
        # Where SAM is unsure, its logits carry a 2x2 checker; at an object's
        # edge that scales up to a dotted fringe. This row keeps the edge as SAM
        # gave it (seg.Smoothing).
        self.seg_smooth_row = Adw.SwitchRow(
            title="Smooth edges",
            subtitle="Evens out the dotted fringe where the model is unsure, "
                     "on objects you find from now on. "
                     "Turn off to keep the edge exactly as found.")
        self.seg_smooth_row.set_active(True)
        grp.add(self.seg_smooth_row)

        # The engine runs SAM too: Single's Engine choice, shown here as well and
        # kept in step, so it's found where segmenting is set up.
        self.seg_engine_row = Adw.ComboRow(
            title="Engine", model=Gtk.StringList.new([e[0] for e in ENGINES]))
        for prop, flags in (("selected", GObject.BindingFlags.BIDIRECTIONAL),
                            ("subtitle", GObject.BindingFlags.DEFAULT),
                            ("tooltip-text", GObject.BindingFlags.DEFAULT)):
            self.engine_row.bind_property(prop, self.seg_engine_row, prop,
                                          flags | GObject.BindingFlags.SYNC_CREATE)
        # Offered only where Single offers it: when the worker can run PyTorch.
        self.model_adv.bind_property("visible", self.seg_engine_row, "visible",
                                     GObject.BindingFlags.SYNC_CREATE)
        # Collapsed, as on Single: Engine here, and the page adds its own
        # rows after it (SegmentPage.settings_rows).
        self.seg_advanced = Adw.ExpanderRow(title="Advanced")
        self.seg_advanced.add_row(self.seg_engine_row)
        grp.add(self.seg_advanced)
        grp.set_visible(False)
        self._refresh_seg_subtitles()
        return grp

    def _apply_seg_models(self):
        """A worker is ready: its models fill the Model row, keeping the one picked.

        A new worker comes with each change of Engine, so the pick is kept by
        name. It falls back to Auto only when the new worker doesn't offer it.
        """
        keys = [SEG_AUTO] + [m["rung"] for m in self._seg_models]
        wanted = self._seg_model_choice()
        kept = wanted if wanted in keys else SEG_AUTO
        self._seg_model_gone = None if kept == wanted else self._seg_label(wanted)
        self._syncing_seg = True
        self.seg_model_row.set_model(Gtk.StringList.new(keys))
        self.seg_model_row.set_selected(keys.index(kept))
        self._syncing_seg = False
        self._refresh_seg_subtitles()

    def _seg_model_choice(self):
        """The rung the row asks for, or "auto"."""
        item = self.seg_model_row.get_selected_item()
        return item.get_string() if item is not None else SEG_AUTO

    def _seg_label(self, rung):
        """A rung's name: ours, else the worker's, else the rung itself."""
        info = modelinfo.SEG_MODELS.get(rung)
        if info is not None:
            return info.name
        return next((m["label"] for m in self._seg_models if m["rung"] == rung), rung)

    def _describe_seg_model(self, key):
        if key == SEG_AUTO:
            return "Auto", "Automatic", "the best model your free VRAM fits"
        info = modelinfo.SEG_MODELS.get(key)
        if info is None:
            label = self._seg_label(key)
            return label, label, ""
        return info.short, info.name, modelinfo.entry_subtitle(info, self._seg_engine,
                                                               self._torch_stack)

    def _seg_model_name(self):
        """The model Segment uses, for the footer and the Model row."""
        loaded = self._seg_in_use
        if loaded is not None:
            fallback = " (fallback)" if loaded.get("mode") == Pick.FALLBACK.value else ""
            return self._seg_label(loaded["rung"]) + fallback
        choice = self._seg_model_choice()
        return "Auto" if choice == SEG_AUTO else self._seg_label(choice)

    def _forget_seg_model(self):
        """Segment's model was released, or its worker went: name no model as loaded."""
        self._seg_in_use = None
        if getattr(self, "seg_model_row", None) is not None:
            self._refresh_seg_subtitles()
        if getattr(self, "footer_context", None) is not None:
            self._update_footer()

    def _refresh_seg_subtitles(self):
        """Name Segment's model, the one loaded or else the one asked for, and its cost.

        On Auto before the first load, the pick isn't known yet: the worker
        chooses it from the free VRAM at load time, and seg_ready names it.
        """
        loaded = self._seg_in_use
        choice = self._seg_model_choice()
        if loaded is not None:
            pick = SEG_PICKS.get(loaded.get("mode"), Pick.MANUAL)
            if loaded.get("gpu_failed"):
                device = Device.CPU_SINCE_GPU_FAILED
            else:
                device = Device.GPU if loaded.get("gpu") else Device.CPU
            text = modelinfo.row_subtitle(
                pick, modelinfo.SEG_MODELS.get(loaded["rung"]),
                selection.Engine(loaded.get("engine", "ort")),
                why=_seg_reason(loaded), name=loaded.get("model"),
                device=device, stack=self._torch_stack)
        elif choice == SEG_AUTO:
            text = "Auto · picks by free VRAM when you segment"
        else:
            text = modelinfo.row_subtitle(Pick.MANUAL, modelinfo.SEG_MODELS.get(choice),
                                          self._seg_engine, stack=self._torch_stack)
        if self._seg_model_gone is not None and choice == SEG_AUTO:
            text = f"{self._seg_model_gone} isn't available · {text}"
        self.seg_model_row.set_subtitle(text)

    def _seg_detail(self):
        return SEG_DETAIL[self.seg_detail_row.get_selected()][1] or None

    def _seg_cleanup(self):
        """The fields that tell a decode or a scan to keep its specks, or its edge
        as SAM gave it, when the rows say so."""
        fields = {}
        if not self.seg_cleanup_row.get_active():
            fields["cleanup"] = False
        if not self.seg_smooth_row.get_active():
            fields["smooth"] = False
        return fields

    def _seg_mode(self):
        return self.seg_mode_toggle.get_active_name() or "everything"

    @staticmethod
    def _domain(page):
        # Single and Batch share the background-removal model; Segment is its own.
        return "seg" if page == "segment" else "bg"

    def _on_page_changed(self, *_):
        self._sync_sidebar_page()
        self._update_footer()
        new = self.stack.get_visible_child_name()
        old = getattr(self, "_cur_page", None)
        self._cur_page = new
        if old is not None and old != new:
            # Before the model is released: unfinished model work pauses, with Resume.
            # (While the window is built, __init__ says so itself, after the restore.)
            self.segment.page_shown(Visibility.SHOWN if new == "segment"
                                    else Visibility.HIDDEN)
        if new == "segment" and getattr(self, "_seg_preview_stale", False):
            # Save selection waits for the preview of the settings it'll use.
            self._seg_preview_stale = False
            self.seg_save_btn.set_sensitive(False)
            self._update_seg_preview()
        # Free a domain's model when you leave it (keep it resident while you're
        # on its page, so re-runs stay fast).
        if old is not None and self._domain(old) != self._domain(new):
            self._release_domain(self._domain(old))

    def _send_job(self, job, req, **details):
        """Send a request and track it as `job` until its last reply.

        `details` are _InFlight fields kept with it. Returns the request id,
        or -1 when there is no worker to send it to.
        """
        rid = self.worker.send(req)
        if rid >= 0:
            self._requests.add(rid, _InFlight(job, **details))
        return rid

    def _has_job(self, *jobs):
        return self._requests.has(*jobs)

    def _rids(self, *jobs):
        return self._requests.rids(*jobs)

    def _cancel_jobs(self, *jobs):
        """Ask the worker to stop `jobs` by request id: the running one stops,
        a queued one is skipped. Their replies still arrive and end them."""
        for rid in self._rids(*jobs):
            self.worker.cancel(rid)

    def _abandon_jobs(self, jobs):
        """Stop `jobs` and stop waiting for them: their late replies are dropped.

        Returns Abandoned.SOME when there were any, Abandoned.NONE otherwise.
        """
        rids = self._rids(*jobs)
        for rid in rids:
            self.worker.cancel(rid)
        self._requests.abandon(rids)
        if Job.SEG_PREVIEW in jobs and rids:
            # Once the caller is done: it may send the next preview right away.
            GLib.idle_add(self._seg_preview_settled)
        if rids and not self._requests.any_live():
            # The last job went without a reply of its own to end it: an
            # Engine change that waited for it gets its turn here.
            GLib.idle_add(self._replace_worker_when_idle)
        return Abandoned.SOME if rids else Abandoned.NONE

    def _release_domain(self, domain):
        if domain == "bg":
            self._unload("bg")
            return
        # Stop any in-flight pass, then unload unconditionally. We can't rely on a
        # seg_canceled reply — only "segment everything" is cancellable; load /
        # point / extract finish normally — so unload authoritatively here.
        self._abandon_jobs(_SEG_JOBS)
        if self._preparing.pop(Prep.SEGMENT, None) is not None:
            self._seg_set_busy(False)    # a load still being prepared: it is never sent
        if self.seg_busy:
            self._seg_set_busy(False)
        self._unload("seg")

    def _unload(self, scope):
        """Ask the worker to release a model. For segmentation, also drop the
        cached encode and invalidate any in-flight load so a later pass
        re-encodes cleanly.

        Segment's found objects and selection stay: they are files on disk and
        cost no VRAM, and Save works from them without the model.
        """
        if scope == "seg":
            self.seg_loaded_for = None
            self.seg_pending = None
            self._abandon_jobs({Job.SEG_LOAD})  # its reply would re-mark it loaded
            self._forget_seg_model()
        if self.worker.ok:
            self.worker.send({"op": "unload", "scope": scope})

    def _sync_sidebar_page(self):
        page = self.stack.get_visible_child_name()
        self.sidebar_pages.set_visible_child_name("segment" if page == "segment" else "model")
        self.seg_grp.set_visible(seg_settings_visible(page, self._seg_support))

    def _shown_pages(self):
        """The names of the tabs on show, in order (Segment hides without SAM)."""
        pages = self.stack.get_pages()
        return [page.get_name() for page in (pages.get_item(i) for i in range(pages.get_n_items()))
                if page.get_visible()]

    def _accel_page_step(self, step):
        name = page_after(self._shown_pages(), self.stack.get_visible_child_name(), step)
        if name is None:
            return False
        self._show_page_from_keys(name)
        return True

    def _accel_page_at(self, index):
        pages = self._shown_pages()
        if index >= len(pages):
            return False
        self._show_page_from_keys(pages[index])
        return True

    def _show_page_from_keys(self, name):
        self.stack.set_visible_child_name(name)
        # From a page, the stack puts the focus back where it last was on the
        # new one. From elsewhere it goes into the new page, so it isn't left
        # on a sidebar row the change hid.
        page, focus = self.stack.get_visible_child(), self.get_focus()
        if focus is None or not focus.is_ancestor(page):
            if not page.child_focus(Gtk.DirectionType.TAB_FORWARD):
                self.set_focus(None)

    def _accel_save(self):
        p = self.stack.get_visible_child_name()
        if p == "single" and self.save_btn.get_sensitive():
            self._on_save()
        elif p == "segment":
            self.segment.save()
        return True

    def _accel_primary(self):
        p = self.stack.get_visible_child_name()
        if p == "single":
            self._on_generate()
        elif p == "segment":
            self.segment.find_all()
        elif p == "batch":
            self.batch.run()
        return True

    def _capture_escape(self, keyval, mods):
        """Esc, before anything else in the window, for Segment's escape order.

        Only plain Esc on Segment, and not while a dialog is open or a text field
        has focus: those keep theirs. False hands the key on as before.
        """
        if keyval != Gdk.KEY_Escape or mods & Gtk.accelerator_get_default_mod_mask():
            return False
        if not self._segment_takes_keys():
            return False
        # The page's own escape order: Find all and the rest first, then a refine.
        return self.segment.escape()

    def _segment_takes_keys(self, page="segment"):
        """Whether a key may go to `page` before the focused widget: it shows,
        and no dialog is open and no text field has focus (those keep theirs)."""
        if self.stack.get_visible_child_name() != page or self.get_visible_dialog():
            return False
        focus = self.get_focus()
        return focus is None or not (isinstance(focus, Gtk.Editable)
                                     or focus.get_ancestor(Gtk.Editable) is not None)

    def _capture_segment_key(self, keyval, mods):
        """A key for Segment's views, by where the pointer is; on Single, Compare's
        key held. False hands it on."""
        if keyval == COMPARE_KEY and self._segment_takes_keys("single"):
            self.res_panel.view.compare(Compare.BEFORE)
            return True
        if not self._segment_takes_keys():
            return False
        return self.segment.key_pressed(keyval, mods)

    def _release_segment_key(self, keyval, mods):
        # Every release on Segment: a held Space or Ctrl ends even in a text field.
        if self.stack.get_visible_child_name() == "segment":
            self.segment.key_released(keyval, mods)
        if keyval == COMPARE_KEY:
            self.res_panel.view.compare(Compare.NOW)

    def _accel_cancel(self):
        """Esc: cancel what the current page is running. False when nothing
        runs, so the key goes on to whatever else wants it."""
        p = self.stack.get_visible_child_name()
        if p == "segment":
            # The page's own Esc, as its footer says. The old page's cancel
            # failed every find waiting for the model with "Canceled.".
            return self.segment.escape()
        if p == "single" and self._edge_step_back():
            return True
        if p == "single" and self.busy and self.gen_cancel_btn.get_sensitive():
            self._on_bg_cancel()
            return True
        if p == "batch" and self.busy and self.batch.cancel_btn.get_sensitive():
            self.cancel_batch()
            return True
        return False

    def _accel_confirm(self):
        """Enter: apply Edit shape. False otherwise, so the key goes on to a
        focused button or text field."""
        if self.stack.get_visible_child_name() == "segment":
            return self.segment.confirm()
        return False

    def _accel_undo(self):
        """Ctrl+Z: Segment's history, naming the step. False on other pages."""
        if self.stack.get_visible_child_name() != "segment":
            return False
        return self.segment.undo()

    def _accel_redo(self):
        if self.stack.get_visible_child_name() != "segment":
            return False
        return self.segment.redo()

    def _accel_keep_none(self):
        """Ctrl+Shift+A: Segment's Keep none."""
        if self.stack.get_visible_child_name() != "segment":
            return False
        return self.segment.keep_none()

    def _on_paste(self):
        """Ctrl+V: open the clipboard's image, or the image file copied in a file manager."""
        clip = self.get_clipboard()
        offered = clip.get_formats()
        # The clipboard answers later: an image opened, dropped or pasted
        # meanwhile is newer, and this paste must not replace it.
        gen = self._new_open()
        if offered.contain_gtype(Gdk.FileList.__gtype__):
            def got_files(c, res):
                try:
                    files = c.read_value_finish(res).get_files()
                except GLib.Error as e:
                    self._report_failure("reading copied files", e,
                                         "Could not paste: %s." % e.message)
                    return
                if gen == self._open_gen and files and files[0].get_path():
                    self._load_source(files[0].get_path())
            clip.read_value_async(Gdk.FileList.__gtype__, GLib.PRIORITY_DEFAULT, None,
                                  got_files)
        elif offered.contain_gtype(Gdk.Texture.__gtype__):
            clip.read_texture_async(None, lambda c, res: self._on_pasted_texture(c, res, gen))
        else:
            self._toast("The clipboard has no image to paste.")

    def _new_open(self):
        """Start opening an image; return its generation, which a newer one bumps."""
        self._open_gen += 1
        return self._open_gen

    def _on_pasted_texture(self, clip, res, gen):
        try:
            texture = clip.read_texture_finish(res)
        except GLib.Error as e:
            self._report_failure("reading the clipboard image", e,
                                 "Could not paste: %s." % e.message)
            return
        if texture is None:
            self._toast("The clipboard has no image to paste.")
            return
        # A file in the temp folder, so every step that wants a path works; its
        # name is what Save suggests ("Pasted image 1_nobg.png").
        self._pasted += 1
        path = os.path.join(self.tmpdir, "Pasted image %d.png" % self._pasted)

        def encode():
            if not texture.save_to_png(path):
                raise PasteWriteError(path)
            return path

        def done(result):
            if isinstance(result, Exception):
                self._report_failure("saving the pasted image", result,
                                     "Could not paste: %s." % plain_reason(result))
            elif gen != self._open_gen:
                _remove_quietly(result)      # a newer image won; this file is ours
            else:
                self._load_source(result)
        offmain.run(encode, done)

    def _build_segment(self):
        page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        for m in ("top", "bottom", "start", "end"):
            getattr(page, "set_margin_" + m)(10)

        self.seg_everything_btn = primary_button(
            "Segment everything", icon="edit-select-all-symbolic")
        self.seg_everything_btn.set_tooltip_text("Find every object in the image")
        self.seg_everything_btn.connect(
            "clicked", lambda *_: self._on_seg_everything())
        self.seg_selall_btn = pill_button("Select all")
        self.seg_selall_btn.connect("clicked", lambda *_: self._on_seg_select_all())
        # Click to select: keep what's found, and start on the next object.
        self.seg_keep_btn = primary_button("Keep", icon="list-add-symbolic")
        self.seg_keep_btn.set_tooltip_text("Add this object to the selection, then find another")
        self.seg_keep_btn.connect("clicked", lambda *_: self._on_seg_keep())
        # Everything: refine one object, or merge several into one.
        self.seg_refine_btn = pill_button("Refine")
        self.seg_refine_btn.set_tooltip_text(
            "Add or remove parts of the selected object (or double-click it)")
        self.seg_refine_btn.connect("clicked", lambda *_: self._on_seg_refine_selected())
        self.seg_merge_btn = pill_button("Merge")
        self.seg_merge_btn.set_tooltip_text("Join the selected objects into one")
        self.seg_merge_btn.connect("clicked", lambda *_: self._on_seg_merge())
        # While refining: finish (Enter) or put the object back as it was (Esc).
        self.seg_done_btn = primary_button("Done", icon="object-select-symbolic")
        self.seg_done_btn.set_tooltip_text("Replace the object with the refined one (Enter)")
        self.seg_done_btn.connect("clicked", lambda *_: self._on_refine_done())
        self.seg_discard_btn = pill_button("Discard")
        self.seg_discard_btn.set_tooltip_text("Leave the object as it was (Esc)")
        self.seg_discard_btn.connect("clicked", lambda *_: self._end_refine("Refine discarded."))
        self.seg_clear_btn = pill_button("Clear")
        self.seg_clear_btn.connect("clicked", lambda *_: self._seg_clear_overlays())
        self.seg_cancel_btn = pill_button("Cancel")
        self.seg_cancel_btn.set_sensitive(False)
        self.seg_cancel_btn.connect("clicked", lambda *_: self._on_seg_cancel())
        self.seg_save_btn = save_button("Save selection…")
        self.seg_save_btn.set_tooltip_text("Export the picked objects (Ctrl+S)")
        self.seg_save_btn.connect("clicked", lambda *_: self._on_seg_save())
        bar, self.seg_status, self.seg_spinner = action_bar(
            primary=self.seg_everything_btn,
            secondary=(self.seg_keep_btn, self.seg_done_btn, self.seg_selall_btn,
                       self.seg_refine_btn, self.seg_merge_btn, self.seg_discard_btn,
                       self.seg_clear_btn),
            cancel=self.seg_cancel_btn, save=self.seg_save_btn,
            status_text="Open an image, then Segment.")
        self.seg_banner = Adw.Banner(
            title="Tip: hold Space to pan · click to keep objects · in Click to select, "
                  "drag a box around an object, and Ctrl-click removes")
        self.seg_banner.set_button_label("Got it")
        self.seg_banner.connect(
            "button-clicked", lambda *_: self.seg_banner.set_revealed(False))
        self.seg_banner.set_revealed(True)
        page.append(self.seg_banner)
        page.append(bar)

        # Segmented Mode control (Apple-style), centered under the action bar.
        self.seg_mode_toggle = Adw.ToggleGroup()
        self.seg_mode_toggle.add(Adw.Toggle(name="everything", label="Everything"))
        self.seg_mode_toggle.add(Adw.Toggle(name="point", label="Click to select"))
        self.seg_mode_toggle.set_active_name("everything")
        self.seg_mode_toggle.set_halign(Gtk.Align.CENTER)
        self.seg_mode_toggle.connect("notify::active-name", self._on_seg_mode_changed)
        page.append(self.seg_mode_toggle)

        paned = Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL, wide_handle=True)
        paned.add_css_class("card-split")
        paned.set_vexpand(True)
        self.seg_panel = Panel(
            "Source — click objects", transforms=False,
            empty_title="Drop an image here",
            empty_hint="then Segment everything, or click to select")
        self.seg_panel.view.on_seg_click = self._on_seg_click
        self.seg_panel.view.on_seg_hover = self._on_seg_hover
        self.seg_panel.view.on_box_changed = self._on_seg_box_changed
        self.seg_panel.view.set_seg_mode("everything")
        self.seg_res_panel = Panel(
            "Result", empty_icon="emblem-photos-symbolic",
            empty_title="Your selection appears here",
            empty_hint="Pick objects, then Save")
        self.seg_res_panel.add_tool(self._output_button())
        paned.set_start_child(self.seg_panel.box)
        paned.set_end_child(self.seg_res_panel.box)
        paned.set_resize_start_child(True)
        paned.set_resize_end_child(True)
        paned.connect("notify::max-position", self._center_seg_paned)
        page.append(paned)
        self._sync_seg_buttons()
        return page

    def _center_seg_paned(self, paned, *_):
        if not getattr(self, "_seg_paned_centered", False):
            mx = paned.get_property("max-position")
            if mx > 0:
                paned.set_position(mx // 2)
                self._seg_paned_centered = True

    # ---------- segmentation actions ----------
    def _seg_set_busy(self, busy, cancel=False):
        self.seg_busy = busy
        self.seg_everything_btn.set_sensitive(
            not busy and self._worker_state is WorkerState.UP)
        self.seg_selall_btn.set_sensitive(not busy)
        self.seg_cancel_btn.set_sensitive(busy and cancel)
        self._sync_seg_buttons()
        (self.seg_spinner.start if busy else self.seg_spinner.stop)()
        if not busy:                        # any terminal state stops the shimmer
            self.seg_panel.view.set_scanning(False)
            self._hide_footer_progress()
            # An Engine change waits for this job; after this reply is handled.
            GLib.idle_add(self._replace_worker_when_idle)

    def _extract_bg(self):
        bg = BGS[self.bg_row.get_selected()][1]
        if bg == "custom":
            c = self.color_btn.get_rgba()
            bg = "#%02x%02x%02x" % (round(c.red * 255), round(c.green * 255),
                                    round(c.blue * 255))
        return bg, int(self.blur_row.get_value())

    def _ensure_seg_loaded(self, cb):
        if not self.source_path:
            self._toast("Open an image first.")
            return
        if self._worker_state is WorkerState.DOWN:
            return
        # The model loaded for this image, and the model asked for: a load
        # still running for another model doesn't count when it lands.
        wanted = (self.source_path, self._seg_model_choice())
        if self.seg_loaded_for == wanted:
            cb()
            return
        if self.seg_busy:
            # Every caller hears back once: one that's dropped here waits forever.
            if self._has_job(Job.SEG_LOAD):
                # A load is under way (a cancelled one still finishes): ask again after it.
                self.seg_pending = lambda: self._ensure_seg_loaded(cb)
            else:
                self._seg_load_failure("Segment is busy. Try again in a moment.")
            return
        self.seg_pending = cb
        self._seg_set_busy(True, cancel=True)
        self.seg_status.set_text("Preparing segmentation model…")

        token = object()
        self._preparing[Prep.SEGMENT] = token

        def send(inp):
            if self._preparing.get(Prep.SEGMENT) is not token:   # replaced or canceled
                return
            del self._preparing[Prep.SEGMENT]
            self._footer_loading()
            # Tracked as a job, so a reply that lands after we've left or
            # unloaded is dropped instead of re-marking the model as resident.
            # The masks go in our temp folder: the input can be the user's photo.
            self._send_job(Job.SEG_LOAD, {
                "op": "seg_load", "input": inp, "model": wanted[1],
                "maskdir": os.path.join(self.tmpdir, "segmasks")}, loads=wanted)

        def failed(e):
            if self._preparing.get(Prep.SEGMENT) is not token:   # replaced or canceled
                return
            del self._preparing[Prep.SEGMENT]
            self._seg_set_busy(False)
            self._report_failure("preparing the Segment input", e,
                                 "Could not prepare the image: %s." % plain_reason(e))
            self._seg_load_failure("Could not prepare the image: %s." % plain_reason(e))

        # The model encodes the same file Result renders from: one picture for both.
        self._when_seg_input(send, failed)

    def _start_seg_input(self, pixbuf):
        """Make Segment's input for a newly opened image: `pixbuf`, its document's pixels.

        Everything Segment hands the worker reads this one file: the model
        load, Result's renders, edges and brush strokes. So it holds exactly
        the pixels the document's coordinates are in, whatever the source
        was: upright as the view shows a photo with an EXIF Orientation, 8
        bits a channel (Pillow clips a 16-bit gray source to white), and the
        frame the page shows of an animation.

        It is a PNG encoded once, on a background thread, as the image
        opens, and it lives as long as the image: model loads and reloads
        only read it. The source's color profile goes into it, so a Save
        keeps it as Generate's does.
        """
        self._remove_temp_input(self._seg_input)
        self._seg_input = None
        self._seg_input_pixbuf = pixbuf
        self._seg_input_token = None       # an encode for the last image is dropped
        self._seg_input_waiting = []       # its callers went with it (_drop_old_source_jobs)
        if pixbuf is not None:
            self._encode_seg_input()

    def _encode_seg_input(self):
        pixbuf = self._seg_input_pixbuf
        self._inputs_made += 1
        dst = os.path.join(self.tmpdir, "input-%d.png" % self._inputs_made)
        self._encoded_inputs.add(dst)
        token = self._seg_input_token = object()
        keys, values = _PNG_HANDOFF
        profile = pixbuf.get_option(ICC_PROFILE)
        if profile:
            keys, values = [*keys, ICC_PROFILE], [*values, profile]

        def encode():
            pixbuf.savev(dst, "png", keys, values)
            return dst

        def encoded(result):
            if self._seg_input_token is not token:   # another image opened meanwhile
                self._remove_temp_input(dst)
                return
            self._seg_input_token = None
            waiting, self._seg_input_waiting = self._seg_input_waiting, []
            if isinstance(result, Exception):
                self._remove_temp_input(dst)
                if not waiting:
                    # Nobody waits to say so: Result can't render without it.
                    self._report_failure("preparing the Segment input", result,
                                         "Could not prepare the image for Segment: %s."
                                         % plain_reason(result))
                for _ready, failed in waiting:
                    failed(result)
                return
            self._seg_input = result
            for ready, _failed in waiting:
                ready(result)
            self.segment.input_ready()
        offmain.run(encode, encoded)

    def _when_seg_input(self, ready, failed):
        """ready(path) once Segment's input is written; failed(error) if it can't be.

        At once when it is already. One that failed is encoded again.
        """
        if self._seg_input is not None:
            ready(self._seg_input)
            return
        self._seg_input_waiting.append((ready, failed))
        if self._seg_input_token is None:
            self._encode_seg_input()

    def _prepare_input(self, prep, view, send, failed):
        """Hand the worker a file of what `view` shows, then call send(path).

        The source file itself when the worker can read it, it is a still, and
        it isn't rotated or flipped; otherwise a PNG encoded on a background
        thread. Encoding a 4K photo on the UI thread froze the window for ~3 s
        before each run.

        An encode is tracked under `prep` from its start: a new image or a
        cancel drops it, and its file, and send never runs. Each encode writes
        a file of its own, so a late one can't overwrite a newer job's input.
        """
        src = self.source_path
        transformed = view.is_transformed()
        if (src and not transformed and formats.is_readable(src)
                and self._source_animation is formats.Animation.STILL):
            send(src)
            return
        pixbuf = view.export_pixbuf() if transformed else view.pixbuf
        self._inputs_made += 1
        dst = os.path.join(self.tmpdir, "input-%d.png" % self._inputs_made)
        self._encoded_inputs.add(dst)
        token = object()
        self._preparing[prep] = token

        def encode():
            # Fast compression: the file is a temporary hand-off, read once.
            pixbuf.savev(dst, "png", ["compression"], ["1"])
            return dst

        def encoded(result):
            if self._preparing.get(prep) is not token:   # replaced or cancelled
                self._remove_temp_input(dst)
                return
            del self._preparing[prep]
            if isinstance(result, Exception):
                self._remove_temp_input(dst)
                failed(result)
            else:
                send(result)
        offmain.run(encode, encoded)

    def _remove_temp_input(self, path):
        """Delete an input file this window encoded; leave any other file alone.

        Only _prepare_input's own encodings: a pasted image lives in the same
        temp folder, but it is the source, and later runs read it again.
        """
        if path in self._encoded_inputs:
            self._encoded_inputs.discard(path)
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except OSError as e:
                _log.warning("could not remove the temporary input %s: %s", path, e)

    def _in_tmpdir(self, path):
        """Whether `path` is one of this window's own temporary files."""
        tmp = os.path.normcase(os.path.abspath(self.tmpdir))
        return os.path.normcase(os.path.abspath(path)).startswith(tmp + os.sep)

    def _on_seg_everything(self):
        if self.seg_busy or self._has_job(Job.OPEN) or self._refine is not None:
            return
        # A re-run starts clean, as after Clear, so the old objects never
        # look like the new run's. A cancelled re-run leaves the page empty.
        if self.seg_objects:
            self._seg_forget_overlays()
        self._ensure_seg_loaded(self._do_seg_everything)

    def _do_seg_everything(self):
        self._seg_set_busy(True, cancel=True)
        self.seg_panel.view.set_scanning(True)
        self.seg_status.set_text("Finding objects…")
        req = {"op": "seg_everything", **self._seg_cleanup()}
        detail = self._seg_detail()
        if detail:
            req["points_per_side"] = detail
        self._send_job(Job.SEG_RUN, req)

    def _on_seg_click(self, ix, iy, value, kind):
        if kind == "toggle":
            self._update_seg_selection_ui()
        elif kind == "refine":
            self._begin_refine(value)
        else:  # a click that keeps (1) or removes (0): Click to select, or refining
            if self.seg_busy or self._has_job(Job.OPEN):
                return
            self.seg_panel.hide_hint()
            if self._refine is not None:
                self._refine_checkpoint()
                self._refine.points.append([ix, iy, value])
            else:
                self.seg_points.append([ix, iy, value])
            self._seg_prompts_changed()
            self._seg_decode(Quality.FULL)

    def _on_seg_box_changed(self, box, change):
        """The box prompt was drawn, dragged by a handle, or let go.

        Kept even while the model loads: the decode it waits for reads the
        newest box when it goes.
        """
        if self._has_job(Job.OPEN):
            return
        self.seg_panel.hide_hint()
        if self._refine is not None:
            if self._seg_box_change is not BoxChange.DRAGGING:
                self._refine_checkpoint()     # once per drag: the drag is one step
            self._refine.box = box
        else:
            self._seg_box = box
        self._seg_prompts_changed()
        self._seg_box_change = change
        if change is BoxChange.DRAGGING:
            # Drafts while the box moves, at most one per rest, newest first.
            if not self._seg_draft_timer:
                self._seg_draft_timer = GLib.timeout_add(_DRAFT_MS, self._send_seg_draft)
            return
        self._stop_seg_draft_timer()
        self._seg_draft_owed = Owed.NOTHING
        self._seg_decode(Quality.FULL)

    def _send_seg_draft(self):
        self._seg_draft_timer = 0
        if self._has_job(Job.SEG_REFINE):
            # One draft out at a time: on the CPU a decode outlasts the rest,
            # and each draft dropping the last one would show none.
            self._seg_draft_owed = Owed.DRAFT
        else:
            self._seg_decode(Quality.DRAFT)
        return False

    def _stop_seg_draft_timer(self):
        if self._seg_draft_timer:
            GLib.source_remove(self._seg_draft_timer)
            self._seg_draft_timer = 0

    def _seg_prompts_changed(self):
        """The prompts on the page changed: the mask shown no longer answers them."""
        rev = next(self._seg_revs)
        if self._refine is not None:
            self._refine.rev = rev
        else:
            self._seg_rev = rev

    def _seg_mask_answers(self):
        """Whether the mask shown is a full decode of the prompts as they are now."""
        r = self._refine
        if r is not None:
            return r.quality is Quality.FULL and r.mask_rev == r.rev
        return (self.seg_point_mask is not None and self._seg_point_quality is Quality.FULL
                and self._seg_mask_rev == self._seg_rev)

    def _seg_answer_prompts(self):
        """Decode the prompts in full, unless the mask shown already answers
        them or a decode is out: Keep, Done and Save wait for it."""
        if not self._seg_mask_answers() and not self._has_job(Job.SEG_REFINE):
            self._seg_decode(Quality.FULL)

    def _seg_prompt(self):
        """The seg_refine request for the prompts on the page, or None without any."""
        r = self._refine
        if r is not None:
            # Every step starts from the object as found, inside its box; a
            # corrective click from the step shown, which the worker checks.
            req = {"op": "seg_refine", "points": list(r.points), "box": list(r.box or r.bbox),
                   "mask": r.source}
            shown = r.mask if r.quality is Quality.FULL else None
        elif not self.seg_points and self._seg_box is None:
            return None
        else:
            req = {"op": "seg_refine", "points": list(self.seg_points)}
            if self._seg_box is not None:
                req["box"] = list(self._seg_box)
            shown = self.seg_point_mask if self._seg_point_quality is Quality.FULL else None
        if shown is not None:
            req["after"] = shown
        return req

    def _seg_decode(self, quality):
        """Decode the page's prompts; the newest decode wins, older ones are dropped."""
        self._seg_quality = quality
        self._abandon_jobs({Job.SEG_REFINE})
        view = self.seg_panel.view
        if self._seg_prompt() is None:
            # The last prompt went (Esc dropped the box): nothing is selected.
            view.set_box_decode(BoxDecode.IDLE)
            view.clear_point_mask()
            self.seg_point_mask = None
            self._seg_point_contour = None
            self._update_seg_preview()
            self._sync_seg_buttons()
            return
        self._sync_seg_buttons()

        def send():
            # Built now: the prompts, and whether a draft is enough, may have
            # moved on while the model loaded.
            req = self._seg_prompt()
            if req is None:
                return
            if self._seg_quality is Quality.DRAFT:
                req["draft"] = True
            req.update(self._seg_cleanup())
            view.set_box_decode(BoxDecode.RUNNING)
            rev = self._refine.rev if self._refine is not None else self._seg_rev
            self._seg_preview_after_decode()
            self._send_job(Job.SEG_REFINE, req, sent_at=GLib.get_monotonic_time(), rev=rev)
            self._sync_seg_buttons()
        self._ensure_seg_loaded(send)

    def _on_seg_mask(self, req, msg):
        """A decode's mask landed: show it, and say how sure the model is."""
        ms = (GLib.get_monotonic_time() - req.sent_at) / 1000.0
        quality = Quality.DRAFT if msg.get("draft") else Quality.FULL
        _log.info("Segment %s decode answered in %.0f ms", quality.value, ms)
        view = self.seg_panel.view
        if (self._seg_draft_owed is Owed.DRAFT
                and self._seg_box_change is BoxChange.DRAGGING):
            self._seg_draft_owed = Owed.NOTHING
            self._seg_decode(Quality.DRAFT)    # the box moved on while this one ran
        if not self._has_job(Job.SEG_REFINE):
            view.set_box_decode(BoxDecode.IDLE)
        view.set_point_mask(msg["mask"], msg.get("contour"))
        if self._refine is not None:
            r = self._refine
            r.mask, r.contour, r.quality = msg["mask"], msg.get("contour"), quality
            r.mask_rev = req.rev
        else:
            self.seg_point_mask = msg["mask"]
            self._seg_point_contour = msg.get("contour")
            self._seg_point_quality = quality
            self._seg_mask_rev = req.rev
        self._sync_seg_buttons()
        if quality is Quality.DRAFT:
            return
        sure = round(100 * msg["score"])
        if self._refine is not None:
            text = ("Refined (the model is %d%% sure) — Done or Enter keeps it, "
                    "Ctrl+Z steps back, Esc puts it back." % sure)
        else:
            self._update_seg_preview()
            text = ("Object selected (the model is %d%% sure) — Keep it, or click "
                    "or drag the box to refine." % sure)
        if msg.get("ignored"):
            text += " This model can't start from the object's mask, so it used the clicks and box."
        self.seg_status.set_text(text)

    def _seg_current_mask(self):
        """Click to select's mask, if it's a full decode of the prompts as they are.

        A draft is smaller than the image, and a mask for earlier prompts
        would lose the latest click or box.
        """
        return self.seg_point_mask if self._seg_mask_answers() else None

    def _seg_prompts_pending(self):
        """Click to select has prompts whose full mask hasn't come back yet."""
        has_prompts = bool(self.seg_points) or self._seg_box is not None
        return self._refine is None and has_prompts and not self._seg_mask_answers()

    def _seg_save_ready(self):
        """Whether Save selection may run: there's a selection, and none of it
        waits for its mask."""
        return (self._refine is None and self._seg_has_selection()
                and not (self._seg_mode() == "point" and self._seg_prompts_pending()))

    # ---- Click to select: Keep ----
    def _on_seg_keep(self):
        mask = self._seg_current_mask()
        if mask is None or self.seg_busy or self._has_job(Job.SEG_REFINE):
            self._seg_answer_prompts()     # Keep waits for the prompts' full mask
            return
        self._keep({"mask": mask, "contour": self._seg_point_contour})

    def _keep(self, item):
        """Add `item` to the kept objects, and start on the next one.

        It keeps SAM's mask as decoded: alpha matting is applied to the
        result and the saved file (_seg_extract_req), so switching it off
        gets the mask back.
        """
        self._seg_kept.append(item)
        view = self.seg_panel.view
        view.set_kept([(i["mask"], i["contour"]) for i in self._seg_kept])
        self.seg_points = []
        self._seg_box = None
        self.seg_point_mask = None
        self._seg_point_contour = None
        self._seg_prompts_changed()
        self._abandon_jobs({Job.SEG_REFINE})
        view.set_box(None)
        view.clear_point_mask()
        self.seg_panel.show_hint(_BOX_HINT)
        n = len(self._seg_kept)
        self.seg_status.set_text("Kept %d object%s — drag a box around the next one, or "
                                 "Save selection." % (n, "" if n == 1 else "s"))
        self._update_seg_preview()
        self._sync_seg_buttons()

    def _drop_seg_box(self):
        """Esc in Click to select: the box goes, and the clicks decode on their own."""
        self._stop_seg_draft_timer()
        self._seg_box = None
        self.seg_panel.view.set_box(None)
        self._seg_prompts_changed()
        self._seg_decode(Quality.FULL)
        self.seg_status.set_text("Box removed.")

    # ---- Everything: refine one object, merge several ----
    def _on_seg_refine_selected(self):
        sel = self.seg_panel.view.get_seg_selection()
        if len(sel) == 1:
            self._begin_refine(sel[0])

    def _begin_refine(self, oid):
        if self.seg_busy or self._refine is not None or self._has_job(Job.OPEN):
            return
        obj = next((o for o in self.seg_objects if o["id"] == oid), None)
        if obj is None:
            return
        x, y, w, h = obj["bbox"]
        # The object as found answers the prompts a refine starts with.
        rev = next(self._seg_revs)
        self._refine = _Refine(oid, obj["mask"], (x, y, x + w, y + h), obj["mask"],
                               obj.get("contour") or [], rev, rev)
        self.seg_panel.hide_cursor_badge()
        self.seg_panel.view.set_refine(oid, "Refining this object", anchor=(x, y))
        self.seg_panel.show_hint(_REFINE_HINT)
        self.seg_status.set_text("Refining: click to add, Ctrl-click to remove, or drag a box. "
                                 "Enter when done, Esc to leave it as it was.")
        self._sync_seg_buttons()

    def _refine_checkpoint(self):
        """Remember the refine as it is, before a step, for Ctrl+Z."""
        r = self._refine
        r.history.append(_Step(list(r.points), r.box, r.rev, r.mask, r.contour, r.quality,
                               r.mask_rev))

    def _refine_undo(self):
        r = self._refine
        if r is None or not r.history:
            return False
        self._stop_seg_draft_timer()
        self._abandon_jobs({Job.SEG_REFINE})
        step = r.history.pop()
        r.points, r.box, r.rev = step.points, step.box, step.rev
        r.mask, r.contour = step.mask, step.contour
        r.quality, r.mask_rev = step.quality, step.mask_rev
        view = self.seg_panel.view
        view.set_box_decode(BoxDecode.IDLE)
        view.set_box(r.box)
        view.set_point_mask(r.mask, r.contour)
        self.seg_status.set_text("Stepped back." if r.history else "Back to the object as found.")
        # A step taken before its mask came back: decode those prompts again.
        self._seg_answer_prompts()
        self._sync_seg_buttons()
        return True

    def _end_refine(self, status):
        """Leave refining; the object stays as it was unless Done replaced it."""
        if self._refine is None:
            return
        self._stop_seg_draft_timer()
        self._abandon_jobs({Job.SEG_REFINE})
        self._refine = None
        self.seg_panel.view.set_refine(0)
        self.seg_panel.hide_hint()
        self.seg_status.set_text(status)
        self._sync_seg_buttons()

    def _on_refine_done(self):
        r = self._refine
        if r is None or self.seg_busy:
            return
        if not r.history:
            self._end_refine("Nothing changed.")
            return
        if not self._seg_mask_answers():
            self._seg_answer_prompts()     # its full mask is on its way; Done waits
            return
        # SAM's mask, as Keep's: alpha matting is applied to what's shown and saved.
        self._replace_objects({r.oid: [r.mask]}, "Object refined.")

    def _on_seg_merge(self):
        sel = self.seg_panel.view.get_seg_selection()
        if len(sel) < 2 or self.seg_busy:
            return
        masks = {o["id"]: o["mask"] for o in self.seg_objects}
        self._replace_objects({sel[0]: [masks[oid] for oid in sel]},
                              "Merged %d objects into one." % len(sel), gone=sel[1:],
                              select=[sel[0]])

    def _replace_objects(self, changed, status, gone=(), select=None):
        """Send the objects with `changed` ({id: [mask PNGs]}, several merge)
        and without the `gone` ids; they come back with new lookup maps."""
        self._end_refine(status)
        sel = select if select is not None else self.seg_panel.view.get_seg_selection()
        entries = [{"id": o["id"], "masks": changed.get(o["id"], [o["mask"]])}
                   for o in self.seg_objects if o["id"] not in gone]

        def shown():
            self.seg_panel.view.set_seg_selection(sel)
            self._update_seg_selection_ui()
            self.seg_status.set_text(status)
        self._seg_set_busy(True)
        self.seg_status.set_text("Updating the objects…")
        self._send_job(Job.SEG_EDIT, {"op": "seg_set_objects", "objects": entries}, then=shown)

    def _sync_seg_buttons(self):
        """Show the buttons the mode has, sensitive when they can act."""
        mode = self._seg_mode()
        refining = self._refine is not None
        busy = self.seg_busy
        everything = mode == "everything" and not refining
        n = len(self.seg_panel.view.get_seg_selection()) if everything else 0
        decoding = self._has_job(Job.SEG_REFINE)
        self.seg_everything_btn.set_visible(everything)
        self.seg_selall_btn.set_visible(everything)
        self.seg_refine_btn.set_visible(everything)
        self.seg_merge_btn.set_visible(everything)
        self.seg_refine_btn.set_sensitive(n == 1 and not busy)
        self.seg_merge_btn.set_sensitive(n >= 2 and not busy)
        self.seg_keep_btn.set_visible(mode == "point")
        self.seg_keep_btn.set_sensitive(
            self._seg_current_mask() is not None and not decoding and not busy)
        self.seg_done_btn.set_visible(refining)
        self.seg_discard_btn.set_visible(refining)
        self.seg_done_btn.set_sensitive(
            refining and self._seg_mask_answers() and not decoding and not busy)
        self.seg_clear_btn.set_visible(not refining)
        if not self._seg_save_ready():
            self.seg_save_btn.set_sensitive(False)

    def _on_seg_select_all(self):
        self.seg_panel.view.set_seg_selection([o["id"] for o in self.seg_objects])
        self._update_seg_selection_ui()

    def _seg_forget_overlays(self):
        """Take the current mode's objects or click selection off the page."""
        if self._seg_layers_loading is not None:   # objects still decoding: dropped
            self._seg_layers_loading = None
            self._seg_set_busy(False)
        self._stop_seg_draft_timer()
        self._abandon_jobs({Job.SEG_REFINE})
        self._refine = None
        self.seg_panel.view.clear_seg(keep_mode=True)
        self.seg_objects = []
        self._seg_maps = None
        self.seg_points = []
        self._seg_box = None
        self.seg_point_mask = None
        self._seg_point_contour = None
        self._seg_point_quality = Quality.FULL
        self._seg_rev, self._seg_mask_rev = next(self._seg_revs), -1
        self._seg_kept = []
        self.seg_result_output = None
        self.seg_res_panel.view.clear()
        self.seg_save_btn.set_sensitive(False)
        self._sync_seg_buttons()
        if self._seg_mode() == "point" and self.source_path:
            self.seg_panel.show_hint(_BOX_HINT)
        else:
            self.seg_panel.hide_hint()

    def _seg_clear_overlays(self):
        """The Clear button: the one deliberate way to drop what Segment found."""
        self._seg_forget_overlays()
        if not self.seg_busy:
            self.seg_status.set_text("Cleared.")

    def _seg_snapshot(self, mode):
        """What `mode` has on the page, to put back when the user returns to it."""
        if mode == "point":
            if not (self.seg_points or self._seg_box or self._seg_kept):
                return None
            # The mask with the revision it answers: a box moved before its
            # reply is decoded again when the mode comes back.
            return {"points": list(self.seg_points), "box": self._seg_box,
                    "rev": self._seg_rev, "mask": self.seg_point_mask,
                    "contour": self._seg_point_contour, "quality": self._seg_point_quality,
                    "mask_rev": self._seg_mask_rev, "kept": list(self._seg_kept)}
        if not self.seg_objects:
            return None
        return {"objects": self.seg_objects, "maps": self._seg_maps,
                "selection": self.seg_panel.view.get_seg_selection()}

    def _seg_restore(self, mode, state):
        """Put back a _seg_snapshot of `mode`, if there is one."""
        if state is None:
            return
        view = self.seg_panel.view
        if mode == "point":
            self.seg_points = state["points"]
            self._seg_box = state["box"]
            self._seg_rev = state["rev"]
            self.seg_point_mask = state["mask"]
            self._seg_point_contour = state["contour"]
            self._seg_point_quality = state["quality"]
            self._seg_mask_rev = state["mask_rev"]
            self._seg_kept = state["kept"]
            view.set_box(state["box"])
            view.set_kept([(i["mask"], i["contour"]) for i in self._seg_kept])
            if state["mask"] is not None:
                view.set_point_mask(state["mask"], state["contour"])
            self.seg_panel.hide_hint()
            if self.seg_points or self._seg_box is not None:
                self._seg_answer_prompts()
            self._update_seg_preview()
            self._sync_seg_buttons()
            self.seg_status.set_text("Your click selection is back — Save, or click to refine.")
            return
        self.seg_objects = state["objects"]
        self._seg_maps = state["maps"]

        def shown(loaded):
            if loaded is Loaded.SHOWN:     # else the user moved on before it showed
                view.set_seg_selection(state["selection"])
                self._update_seg_selection_ui()
        view.set_seg_layers(state["objects"], *state["maps"], done=shown)

    def _update_seg_selection_ui(self):
        self._update_seg_preview()
        self._sync_seg_buttons()
        n = len(self.seg_panel.view.get_seg_selection())
        if not self.seg_busy:
            if not self.seg_objects:       # a click before there is anything to pick
                self._seg_base_status = ("Press Segment everything first: it finds the "
                                         "objects to pick from.")
            elif n:
                self._seg_base_status = "%d selected — Save selection." % n
            else:
                self._seg_base_status = "Click objects to keep them (they light up on hover)."
            self.seg_status.set_text(self._seg_base_status)

    def _on_seg_hover(self, depth, drilled, wx=0.0, wy=0.0):
        # Hint that overlapping objects are stacked, and how to reach the part.
        if self.seg_busy:
            self.seg_panel.hide_cursor_badge()
            return
        # A floating badge trails the cursor only when objects are stacked here.
        if depth >= 2:
            self.seg_panel.show_cursor_badge(
                "%d objects · focused the part" % depth if drilled
                else "%d objects here · hold to focus the part" % depth, wx, wy)
        else:
            self.seg_panel.hide_cursor_badge()
        # Only rewrite the status (which mirrors to the footer) when the hint
        # actually changes — not on every pointer-motion frame.
        key = (depth, bool(drilled))
        if key == getattr(self, "_last_hover_key", None):
            return
        self._last_hover_key = key
        if depth <= 0:
            self.seg_status.set_text(
                getattr(self, "_seg_base_status", "")
                or "Hover to highlight, click to keep.")
        elif depth >= 2 and drilled:
            self.seg_status.set_text(
                "%d objects here · focused the part — click to keep." % depth)
        elif depth >= 2:
            self.seg_status.set_text(
                "%d objects here · showing the whole — hold still to focus a part."
                % depth)
        else:
            self.seg_status.set_text("Click to keep this object.")

    def _seg_has_selection(self):
        return bool(self._seg_selected_masks())

    def _seg_selected_masks(self):
        """The mask PNGs Save selection exports: Click to select's kept objects
        and the current one, or Everything's selected objects."""
        if self._seg_mode() == "point":
            current = self._seg_current_mask()
            return [i["mask"] for i in self._seg_kept] + ([current] if current else [])
        sel = set(self.seg_panel.view.get_seg_selection())
        return [o["mask"] for o in self.seg_objects if o["id"] in sel]

    def _seg_extract_req(self, outp):
        """The selection over the chosen background, with alpha matting as the
        switch says: the live preview and Save selection both send this."""
        bg, blur = self._extract_bg()
        # Mask files and the image by path, not object ids: the worker may have
        # dropped its objects (a reload, a restart) while the page kept them.
        # The masks are SAM's own; the worker mattes them, and reuses each
        # mask's matte, so switching matting back on or saving costs nothing new.
        # NOTE: the old page knows only alpha matting: any stop but Off is Soft here.
        return {"op": "seg_extract", "bg": bg, "blur": blur, "output": outp,
                "input": self._seg_input, "masks": self._seg_selected_masks(),
                "matte": self._edge_quality is not EdgeQuality.OFF}

    def _update_seg_preview(self):
        """Debounced worker prerender: the right panel shows the real output —
        all selected objects composited over the chosen background — exactly like
        the Single result, and as a normal image you can flip/rotate/zoom."""
        # A preview still out is for the selection before this one: drop it
        # now, not when the debounce fires, or it could still land.
        self._abandon_jobs({Job.SEG_PREVIEW})
        if not self._seg_has_selection():
            if getattr(self, "_seg_preview_timer", None):
                GLib.source_remove(self._seg_preview_timer)
                self._seg_preview_timer = None
            self.seg_res_panel.view.clear()
            self.seg_result_output = None
            self.seg_save_btn.set_sensitive(False)
            return
        if getattr(self, "_seg_preview_timer", None):
            GLib.source_remove(self._seg_preview_timer)
        self._seg_preview_timer = GLib.timeout_add(150, self._do_seg_prerender)

    def _do_seg_prerender(self):
        self._seg_preview_timer = None
        if self._seg_has_selection():
            req = self._seg_extract_req(os.path.join(self.tmpdir, "seg_preview.png"))
            # Only the window reads it. Save selection's own extract, which may
            # be copied to the user's file as it is, keeps the usual compression.
            req["png"] = "fast"
            self._send_job(Job.SEG_PREVIEW, req)
        return False

    def _seg_preview_after_decode(self):
        """A decode goes before the preview's alpha matting, which takes seconds
        on a big photo: the preview is dropped, and sent again after the decode.

        The worker stops a matting only between objects, so the decode can
        still wait for the object being matted.
        """
        if (self._edge_quality is not EdgeQuality.OFF
                and self._abandon_jobs({Job.SEG_PREVIEW}) is Abandoned.SOME):
            self._update_seg_preview()

    def _seg_preview_matting(self, msg):
        """The preview is matting edges: the result panel shimmers, and the
        footer bar counts the objects, unless a job of the page's own has it."""
        self._seg_preview_matting_shown = True
        self.seg_res_panel.view.set_scanning(True)
        if not self.seg_busy and not self.busy:
            self._footer_progress(msg["done"], msg["total"])

    def _seg_preview_settled(self):
        """End the preview's matting progress once no preview is on its way."""
        if self._has_job(Job.SEG_PREVIEW) or getattr(self, "_seg_preview_timer", None):
            return False
        if getattr(self, "_seg_preview_matting_shown", False):
            self._seg_preview_matting_shown = False
            self.seg_res_panel.view.set_scanning(False)
            if not self.seg_busy and not self.busy:
                self._hide_footer_progress()
        return False

    def _on_seg_save(self):
        """Render the final PNG in the worker, then offer a save dialog."""
        if self.seg_busy or self._has_job(Job.OPEN):
            return
        if self._refine is not None:
            self._toast("Finish refining first: Enter keeps it, Esc leaves it as it was.")
            return
        if self._seg_mode() == "point" and self._seg_prompts_pending():
            # Ctrl+S while the latest click or box decodes: it would be left out.
            self._seg_answer_prompts()
            self._toast("Wait for the selection to update, then save.")
            return
        if not self._seg_has_selection():
            self._toast("Pick at least one object first.")
            return
        if self._worker_state is not WorkerState.UP:
            return
        self._seg_export()

    def _seg_export(self):
        """Render the selection over the chosen background, for Save selection's dialog."""
        req = self._seg_extract_req(os.path.join(self.tmpdir, "seg_result.png"))
        # Matting what the preview hasn't yet can take seconds: it can be cancelled.
        self._seg_set_busy(True, cancel=req["matte"])
        self.seg_status.set_text("Refining edges with alpha matting…" if req["matte"]
                                 else "Preparing export…")
        if self._send_job(Job.SEG_SAVE, req, alpha=_alpha_of(req["bg"])) == -1:
            # No reply will come to end the busy state: end it here.
            self._seg_set_busy(False)
            self.seg_status.set_text("Couldn't save: the background process isn't running.")
            self._save_failed("Couldn't save the selection",
                              "the background process isn't running", self._on_seg_save)

    def _seg_save_file(self, src, alpha, view=None, retry=None):
        """Offer the export at `src`, whose background `alpha` describes; `view`'s
        rotate/flip goes into the file. `retry` starts the save again, for its
        failure's Try again: Save selection's, unless the Segment page's."""
        view = view or self.seg_res_panel.view
        retry = retry or self._on_seg_save

        def save(target, choices):
            # The result panel's rotate/flip goes into the file, as on Single.
            transform, transformed = view.transform(), view.is_transformed()

            def render(path, png_options):
                if not transformed:
                    shutil.copyfile(src, path)
                else:
                    pb = transform_pixbuf(GdkPixbuf.Pixbuf.new_from_file(src), transform)
                    pb.savev(path, "png", *png_options)
            self._save_result(target, choices, render, formats.PNG, retry=retry)
        self._ask_save_path("_object", formats.save_formats(alpha), save)

    def _on_seg_cancel(self):
        if self._preparing.pop(Prep.SEGMENT, None) is not None:
            # Still preparing the image: nothing has reached the worker yet.
            self.seg_pending = None
            self._seg_load_failure("Canceled.")
            self._seg_set_busy(False)
            self.seg_status.set_text("Canceled.")
            return
        # A load past its download can't be stopped. It still finishes, and
        # keeps its model for the next run, but runs nothing.
        self.seg_pending = None
        self._seg_load_failure("Canceled.")
        # Its reply (stopped, or skipped if still queued) ends the busy state.
        self._cancel_jobs(Job.SEG_LOAD, Job.SEG_RUN, Job.SEG_SAVE)   # Save: while it mattes
        self.seg_cancel_btn.set_sensitive(False)
        self.seg_status.set_text("Canceling…")

    def _on_seg_mode_changed(self, *_):
        mode = self._seg_mode()
        old = self._seg_shown_mode
        self._seg_shown_mode = mode
        # A run started in the other mode would land in this one: stop it. A
        # load keeps going, for the next run, but runs nothing.
        moving = {Job.SEG_RUN, Job.SEG_REFINE, Job.SEG_EDIT, Job.SEG_PREVIEW, Job.SEG_SAVE}
        if self._has_job(*moving):
            self._abandon_jobs(moving)
            self._seg_set_busy(False)
        self.seg_pending = None
        # A refine under way is left as the object was.
        self._end_refine("")
        # Each mode keeps what it found, for when the user switches back.
        self._seg_stash[old] = self._seg_snapshot(old)
        self.seg_panel.view.set_seg_mode(mode)
        self._seg_forget_overlays()
        if mode == "point":
            self.seg_status.set_text(
                "Drag a box around an object, or click it (Ctrl-click or right-click removes).")
        else:
            self.seg_status.set_text(
                "Click Segment everything, then pick the objects to keep.")
        # After the hint, so a restored selection's own status wins.
        self._seg_restore(mode, self._seg_stash.pop(mode, None))
        self._update_footer()

    def _on_seg_model_changed(self, *_):
        if getattr(self, "_syncing_seg", False):
            return
        self._seg_model_gone = None  # a pick of its own: the row stops saying what went
        self.seg_loaded_for = None  # force re-encode with the new model
        self._seg_in_use = None
        self._refresh_seg_subtitles()
        self.seg_model_row.set_subtitle(
            self.seg_model_row.get_subtitle() + " · loads on next segment")
        self._update_footer()

    def _on_seg_focus_changed(self, *_):
        if getattr(self, "seg_panel", None) is None:
            return
        self.seg_panel.view.set_dwell_ms(SEG_FOCUS[self.seg_focus_row.get_selected()][1])

    # ---------- single page ----------
    def _build_single(self):
        page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        page.set_margin_top(10)
        page.set_margin_bottom(10)
        page.set_margin_start(10)
        page.set_margin_end(10)

        self.gen_btn = primary_button("Generate", icon="image-x-generic-symbolic")
        self.gen_btn.set_sensitive(False)
        self.gen_btn.set_tooltip_text("Remove the background (Ctrl+Return)")
        self.gen_btn.connect("clicked", lambda *_: self._on_generate())
        self.save_btn = save_button("Save result…")
        self.save_btn.set_tooltip_text("Save the cut-out (Ctrl+S)")
        self.save_btn.connect("clicked", lambda *_: self._on_save())
        self.gen_cancel_btn = pill_button("Cancel")
        self.gen_cancel_btn.set_sensitive(False)      # enabled while a pass runs
        self.gen_cancel_btn.connect("clicked", lambda *_: self._on_bg_cancel())
        bar, self.status, self.spinner = action_bar(
            primary=self.gen_btn, cancel=self.gen_cancel_btn, save=self.save_btn,
            status_text="Open or drop an image to begin.")
        page.append(bar)

        paned = Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL,
                          wide_handle=True)
        paned.add_css_class("card-split")
        paned.set_vexpand(True)
        self.src_panel = Panel("Source", on_change=self._on_source_change)
        self.res_panel = Panel(
            "Result", empty_icon="emblem-photos-symbolic",
            empty_title="Your cut-out appears here", empty_hint="Press Generate")
        self.res_panel.add_tool(self._output_button())
        # Compare, then the Edges button first among the tools: add_tool prepends.
        self.res_compare_button = CompareButton()
        self.res_compare_button.connect(
            "held", lambda _b: self.res_panel.view.compare(Compare.BEFORE))
        self.res_compare_button.connect(
            "let-go", lambda _b: self.res_panel.view.compare(Compare.NOW))
        self.res_panel.add_tool(self.res_compare_button)
        self.res_edges_button = EdgesButton()
        self.res_edges_button.connect(
            "chosen", lambda _b, index: self.set_edge_quality(edgequality.at(index)))
        self.res_edges_button.connect("cancel", lambda *_: self._edge_step_back())
        self.res_panel.add_tool(self.res_edges_button)
        # Single's Result has half the window: in a narrow one the button keeps the level.
        narrow = Adw.Breakpoint.new(Adw.BreakpointCondition.parse(
            "max-width: %dsp" % _EDGES_NARROW_BELOW_SP))
        narrow.connect("apply", lambda *_: self.res_edges_button.set_width(Width.NARROW))
        narrow.connect("unapply", lambda *_: self.res_edges_button.set_width(Width.WIDE))
        self.add_breakpoint(narrow)
        paned.set_start_child(self.src_panel.box)
        paned.set_end_child(self.res_panel.box)
        paned.set_resize_start_child(True)
        paned.set_resize_end_child(True)
        # Balance the two panes once the widget knows its width.
        paned.connect("notify::max-position", self._center_paned)
        self.paned = paned
        page.append(paned)
        return page

    def _center_paned(self, paned, *_):
        if not getattr(self, "_paned_centered", False):
            mx = paned.get_property("max-position")
            if mx > 0:
                paned.set_position(mx // 2)
                self._paned_centered = True

    # ---------- the Batch page's link to the window (batchpage.BatchHost) ----------
    def run_batch(self, req):
        self._set_busy(True, spin=Spinner.STILL, cancel=Cancel.OFFERED, holder=Holder.BATCH)
        self._edge_download_notice(self._edge_quality)
        # Full precision is Model > Advanced's, which the Batch page doesn't own.
        req = dict(req, precision=self._asked_precision().value)
        if self._batch_on is EdgesDevice.CPU:
            req["device"] = EdgesDevice.CPU.value  # chosen after the GPU couldn't refine
        rid = self._send_job(Job.BATCH, req)
        if rid < 0:
            self._set_busy(False, spin=Spinner.STILL)
        return rid

    def cancel_batch(self):
        """The Batch page's Cancel: stop the batch, never a Generate."""
        if not self.busy or self._holder is not Holder.BATCH:
            return
        # Its reply (stopped, or skipped if still queued) ends the busy state.
        self._cancel_jobs(Job.BATCH)
        self.batch.offer_cancel(Cancel.NOT_OFFERED)
        self.batch_status.set_text("Canceling…")

    def send_batch_thumb(self, req):
        return self._send_job(Job.THUMB, req)

    def send_batch_preview(self, req):
        return self._send_job(Job.BATCH_PREVIEW, req)

    def batch_model(self):
        return self._bg_model_key()

    def batch_edge_quality(self):
        return self._edge_quality

    def worker_is_up(self):
        return self._worker_state is WorkerState.UP

    def is_busy(self):
        return self.busy

    def setting(self, key):
        return self._settings.get(key)

    def vitmatte_unavailable(self):
        """Why ViTMatte can't run in this worker, as its hello said, or None."""
        return self._vitmatte_unavailable

    def gpu_support(self):
        """Whether "Needs PyTorch" leads to GPU support: where it's missing, and the
        window can add it (gpupanel.py)."""
        if self._vitmatte_unavailable is not None and self._gpu_backend is not None:
            return GpuLink.SHOWN
        return GpuLink.HIDDEN

    def open_gpu_support(self):
        self._on_gpu_support()

    def remembered_folder(self, key):
        return self._remembered_folder(key)

    def remember(self, **values):
        self._remember(**values)

    def open_folder(self, path):
        self._open_folder(path)

    def _show_notice(self, msg):
        """The worker's "notice": a toast that stays, since it explains a slow
        run, or why files were left out. Its "action" makes it a dialog where
        this window can do what it says: GPU support for PyTorch's failed
        install, a new worker for a GPU fault."""
        action = msg.get("action")
        if action == selection.NoticeAction.GPU_SUPPORT.value and self._gpu_backend is not None:
            self.notice_dialogs.add(notices.pytorch_failed(
                msg.get("reason") or msg["message"], self._ort_label, self._on_gpu_support,
                msg.get("once") or msg["message"]))
            return
        if action == selection.NoticeAction.RESTART.value:
            self.notice_dialogs.add(notices.gpu_fault(
                msg.get("what") or "The model", msg.get("reason") or msg["message"],
                self._restart_for_gpu, self._workers_started))
            return
        toast = Adw.Toast(timeout=0)
        # A title label of its own, which wraps: the toast's own title is one
        # line, and cut off the end of a long reason. It asks for the whole
        # line's width, so it wraps only where the window is narrower.
        title = Gtk.Label(label=msg["message"], wrap=True, wrap_mode=Pango.WrapMode.WORD_CHAR,
                          natural_wrap_mode=Gtk.NaturalWrapMode.NONE, xalign=0)
        title.add_css_class("heading")  # as the toast's own title
        toast.set_custom_title(title)
        self.toasts.add_toast(toast)

    def _restart_for_gpu(self):
        """A GPU fault's Restart: a new worker, with a new GPU context, once no job runs.

        The fault lives in the worker process (worker.py's _bg_gpu_faults and
        _sam_fault), and this window forgets its marks when the new worker is
        ready (_set_bg_engine), so the window itself needn't restart.
        """
        self._engine_switch = "The background process restarted: the GPU is tried again."
        self._replace_worker_when_idle()

    def toast(self, text, button="", clicked=None, timeout=3):
        """A toast; with `button`, clicked() runs when it's pressed. Returns the Adw.Toast.
        `timeout` in seconds; 0 keeps it until it's dismissed."""
        toast = Adw.Toast(title=GLib.markup_escape_text(text), timeout=timeout)
        if button and clicked is not None:
            toast.set_button_label(button)
            toast.connect("button-clicked", lambda *_: clicked())
        self.toasts.add_toast(toast)
        return toast

    # ---------- the Segment page's host (segment_page.SegmentHost) ----------
    def send_segment(self, req):
        return self._send_job(Job.SEGMENT_PAGE, req)

    def cancel_segment(self, rid):
        """Ask the worker to stop the page's request `rid`; its last reply still comes."""
        if self._requests.get(rid) is not None:
            self.worker.cancel(rid)

    def abandon_segment(self, rids):
        live = [rid for rid in rids if self._requests.get(rid) is not None]
        for rid in live:
            self.worker.cancel(rid)
        self._requests.abandon(live)
        if not self._requests.any_live():
            GLib.idle_add(self._replace_worker_when_idle)

    def ensure_seg_loaded(self, ready, failed):
        """Load SAM for the open image, then ready(); failed(why) when it can't."""
        if not self.source_path:
            failed("Open an image first.")
            return
        if self._worker_state is WorkerState.DOWN:
            failed("The background process isn't running.")
            return
        self._seg_load_failed = failed
        if self.seg_busy and self.seg_pending is not None:
            # A load is under way: this caller waits for it too.
            earlier = self.seg_pending

            def both():
                earlier()
                ready()
            self.seg_pending = both
            return
        self._ensure_seg_loaded(ready)

    def _seg_load_failure(self, text):
        """The model the Segment page waits for won't load: tell it why."""
        failed, self._seg_load_failed = getattr(self, "_seg_load_failed", None), None
        if failed is not None:
            failed(text)

    def segment_input(self):
        """Segment's input for the open image (_start_seg_input); None until it's written."""
        return self._seg_input

    def output_settings(self):
        bg, blur = self._extract_bg()
        return bg, blur, self._edge_quality

    def output_button(self):
        return self._output_button()

    def result_view(self):
        self.segment_result = Panel(
            "Result", empty_icon="emblem-photos-symbolic",
            empty_title="Your result appears here", empty_hint="Keep objects, then Save",
            keys=KeyRoute.PAGE)
        return self.segment_result

    def save_segment(self, path, background):
        self._seg_save_file(path, _alpha_of(background), self.segment_result.view,
                            retry=self.segment.save)

    def seg_detail(self):
        return self._seg_detail()

    def open_help(self):
        self._on_help()

    def set_footer_extra(self, widget):
        if self._footer_extra is not None:
            self._footer_centre.remove(self._footer_extra)
        self._footer_extra = widget
        if widget is not None:
            self._footer_centre.append(widget)

    def progress_motion(self, bar):
        """Segment's edges bar moves as the footer's does."""
        return ProgressMotion(bar)

    def seg_cleanup(self):
        return self._seg_cleanup()

    def progress(self, done, total):
        self._footer_progress(done, total)

    def progress_done(self):
        self._hide_footer_progress()

    # ---------- file dialogs ----------
    def _image_filters(self):
        store = Gio.ListStore.new(Gtk.FileFilter)
        f = Gtk.FileFilter(name="Images")
        # Suffixes, unlike patterns, match in any case: cameras write .JPG.
        for suffix in formats.READ_SUFFIXES:
            f.add_suffix(suffix[1:])
        store.append(f)
        return store

    def _on_open_image(self, *_):
        dlg = Gtk.FileDialog(title="Open image")
        dlg.set_filters(self._image_filters())
        start = self._remembered_folder("open_folder")
        if start is not None:
            dlg.set_initial_folder(start)

        def done(d, res):
            try:
                f = d.open_finish(res)
            except GLib.Error:
                return
            self._load_source(f.get_path())
            self._remember(open_folder=os.path.dirname(f.get_path()))
        dlg.open(self, None, done)

    def _on_drop(self, target, value, x, y):
        try:
            files = value.get_files()
        except AttributeError:          # not the Gdk.FileList the drop target asks for
            return False
        paths = [f.get_path() for f in files if f.get_path()]
        if not paths:
            return False
        page = self.stack.get_visible_child_name()
        first = paths[0]
        if os.path.isdir(first):
            if page == "batch":
                self.batch.set_input(first)
            else:
                self._toast("That's a folder. Drop it on the Batch page to process "
                            "every image in it.")
            return True
        self._load_source(first)
        # Stay on the page the image was dropped on; only Batch has no image
        # view, so an image dropped there opens on Single.
        if page == "batch":
            self.stack.set_visible_child_name("single")
        if len(paths) > 1:
            rest = ("the other file was" if len(paths) == 2
                    else "the other %d files were" % (len(paths) - 1))
            self._toast("Opened %s; %s left out. Use Batch for several images."
                        % (os.path.basename(first), rest))
        return True

    def _load_source(self, path):
        """Open a source image.

        GdkPixbuf previews it when it has a loader for the format; otherwise
        the worker decodes it into a PNG to show. Whether it animates is read
        from the file (formats.animated_format), as Batch reads it: GdkPixbuf
        can't tell, as it plays no APNG, and a WebP loader may decode stills only.
        """
        if not path:
            return
        self._new_open()                    # a paste still on its way is now stale
        if self._has_job(Job.OPEN):         # this open wins over one in flight
            self._abandon_jobs({Job.OPEN})
            self._release_source_actions()
        name = os.path.basename(path)
        if self.src_panel.view.load_file(path):
            self._show_source(path, path, formats.animated_format(path))
            return
        if not formats.is_readable(path):
            _log.warning("can't open %s: not a format bg-be-gone reads", path)
            self._toast("Can't open %s: not a format bg-be-gone reads." % name)
            return
        # Typically HEIC or AVIF, which few systems have GdkPixbuf loaders for.
        _log.info("no GdkPixbuf loader decoded %s; asking the worker", path)
        self._request_open(path, {"op": "convert", "input": path,
                                  "output": os.path.join(self.tmpdir, "source.png")})

    def _request_open(self, path, req):
        """Send the worker the convert request that opening `path` waits on."""
        rid = self._send_job(Job.OPEN, req, source=_PendingOpen(path))
        if rid == -1:
            _log.warning("can't open %s: the worker isn't running", path)
            self._toast("Can't open %s: the worker isn't running." % os.path.basename(path))
            return
        self._drop_old_source_jobs()
        self._hold_source_actions()
        self.status.set_text("Opening %s…" % os.path.basename(path))

    def _hold_source_actions(self):
        """While an open is pending, nothing may run on the old source."""
        for button in (self.gen_btn, self.save_btn, self.seg_everything_btn,
                       self.seg_save_btn):
            button.set_sensitive(False)

    def _release_source_actions(self):
        up = self._worker_state is WorkerState.UP
        self.gen_btn.set_sensitive(not self.busy and self.src_panel.view.has_image() and up)
        self.save_btn.set_sensitive(self.result_output is not None)
        self.seg_everything_btn.set_sensitive(not self.seg_busy and up)
        # Save selection renders in the worker: without one it can't finish.
        self.seg_save_btn.set_sensitive(
            self.seg_result_output is not None and up and self._seg_save_ready())

    def _drop_old_source_jobs(self):
        """A new image replaces the source: drop what is still on its way for
        the old one, so the old cut-out or objects never land next to the new
        image."""
        # An input still being encoded for the old image: it is never sent.
        if self._preparing.pop(Prep.SINGLE, None) is not None:
            self._set_busy(False)
        if self._preparing.pop(Prep.SEGMENT, None) is not None:
            self.seg_pending = None
            self._seg_set_busy(False)
        # A Generate or Segment pass still running for it: whatever it still
        # sends is dropped.
        if self._abandon_jobs({Job.SINGLE}) is Abandoned.SOME:
            self._set_busy(False)
        if self._abandon_jobs(_SEG_JOBS) is Abandoned.SOME:
            self.seg_pending = None
            self._seg_set_busy(False)

    def _on_open_reply(self, pending, msg):
        """The worker's answer to the open in flight: converted or error."""
        self._release_source_actions()
        name = os.path.basename(pending.path)
        if msg["type"] == "error":
            _log.warning("can't open %s: %s", pending.path, msg["message"])
            self.status.set_text(msg["message"])
            self._toast_error(msg["message"])
            return
        preview = msg["output"]
        if not self.src_panel.view.load_file(preview):
            _log.warning("can't show %s, decoded by the worker to %s", pending.path, preview)
            self._toast("Can't open %s." % name)
            return
        # A multi-page TIFF or multi-image HEIC has frames too, but isn't an
        # animation: animated_format reads only GIF, PNG and WebP.
        self._show_source(pending.path, preview, formats.animated_format(pending.path))

    def _show_source(self, path, preview, animated):
        """Adopt `path` as the source; `preview` is the file the views show.

        `animated` is the source's format when it animates, by its content
        (formats.animated_format), else None.
        """
        self._drop_old_source_jobs()
        self.source_path = path
        self._source_animated = animated
        self._source_animation = (formats.Animation.STILL if animated is None
                                  else formats.Animation.ANIMATED)
        self.res_panel.view.clear()
        self._stop_recomposite()
        self._replace_result(None)
        self._forget_kept()
        self.save_btn.set_sensitive(False)
        self.gen_btn.set_sensitive(not self.busy)   # a batch may still be running
        if self._worker_state is not WorkerState.UP:
            self.gen_btn.set_sensitive(False)       # no worker to run it
        if animated is None:
            tail = " — press Generate."
        elif self.src_panel.view.is_animated():
            tail = " — animated %s, press Generate." % animated.name
        else:
            # GdkPixbuf plays no APNG, nor a WebP without its animation
            # loader: say why the picture sits still.
            tail = (" — animated %s, shown still. Generate cuts out every frame."
                    % animated.name)
        self.status.set_text(os.path.basename(path) + tail)
        # Mirror into the Segment page and reset its state for the new image.
        if getattr(self, "seg_panel", None) is not None:
            source = self.src_panel.view
            if source.is_animated():
                self.seg_panel.view.load_file(preview)    # its own still frame
            else:
                self.seg_panel.view.show_still(source.pixbuf)   # the same decode of `preview`
            self._start_seg_input(self.seg_panel.view.pixbuf)
            self.segment.show_source(self.seg_panel.view.pixbuf)
            self.seg_res_panel.view.clear()
            self._seg_forget_overlays()
            self._seg_stash = {}            # the other mode's finds were for the old image
            self.seg_loaded_for = None
            self.seg_result_output = None
            self.seg_save_btn.set_sensitive(False)
            self.seg_status.set_text(os.path.basename(path) + " — Segment.")

    def _on_save(self):
        if self._has_job(Job.OPEN):
            return
        # An animated result is the worker's file itself (all frames), saved in
        # its own format; a still result is the current pixbuf. Read from the
        # file, as the source was: an animated PNG's view shows one frame.
        result = self.result_output
        view = self.res_panel.view
        animated = formats.animated_format(result) if result else None
        if result and animated is not None:
            # Result's rotate/flip, taken at the press. Without one the
            # worker's file is the result, copied byte for byte.
            turn = view.transform() if view.is_transformed() else None
            release = self._hold_animation(result)
            self._ask_save_path(
                "_nobg", (animated,), lambda target, choices: self._save_result(
                    target, choices, lambda path, _: shutil.copyfile(result, path), animated,
                    turn=turn,
                    finished=release, retry=self._on_save),
                dismissed=release)
            return
        # The shown result and its rotate/flip, taken at the press: the encode
        # runs later, off the UI thread, where a 4K PNG can't freeze the window.
        shown, transform = view.pixbuf, view.transform()
        if shown is None:
            return
        # The result has the source's pixels, so it keeps the source's color profile.
        source = self.src_panel.view.pixbuf
        profile = source.get_option(ICC_PROFILE) if source is not None else None

        def render(path, png_options):
            keys, values = _with_profile(png_options, profile)
            transform_pixbuf(shown, transform).savev(path, "png", keys, values)
        self._ask_save_path("_nobg", formats.save_formats(self._result_alpha),
                            lambda target, choices: self._save_result(
                                target, choices, render, formats.PNG, retry=self._on_save))

    def _replace_result(self, path):
        """Make `path` the result Save offers; an animation it replaces goes
        once no save reads it."""
        old, self.result_output = self.result_output, path
        if old is not None and old != path and old not in self._animation_saves:
            self._remove_animation(old)
        if old in self._live_results and old != path:
            self._live_results.discard(old)
            _remove_quietly(old)
            _remove_quietly(old + ".preview.png")

    def _hold_animation(self, path):
        """Keep animation result `path` for a save until the returned release()."""
        self._animation_saves[path] = self._animation_saves.get(path, 0) + 1

        def release():
            left = self._animation_saves.pop(path) - 1
            if left:
                self._animation_saves[path] = left
            elif path != self.result_output:
                self._remove_animation(path)
        return release

    def _remove_animation(self, path):
        """Delete an animation result, and its first-frame preview, if it is one."""
        if path in self._animations:
            self._animations.discard(path)
            _remove_quietly(path)
            _remove_quietly(path + ".preview.png")

    def _save_result(self, target, choices, render, rendered, finished=None, turn=None,
                     retry=None):
        """Write a result to `target` off the UI thread, whole or not at all.

        `retry` starts the save again from where the user started it, for a
        failure's Try again: Single's Save when not given.

        render(path, png_options) writes the result, in format `rendered`, to
        `path`, on a background thread. A failed or interrupted save leaves the
        old file whole:

        - in the target's format: render writes a temp file beside the target,
          which replaces it once complete.
        - in another format: render stages a copy, and the worker re-encodes it
          into a temp file beside the target (see _save_via_worker). Pillow
          encodes WebP and JPEG on every platform; GdkPixbuf needs a loader for WebP.
        - an animation turned by `turn`, a view's (rot, fh, fv): render stages
          a copy, and the worker turns every frame of it into the temp file.
        """
        direct = rendered is target.format and turn is None
        retry = retry or self._on_save

        def work():
            if direct:
                part = saving.part_beside(target)
                try:
                    render(part, _PNG_FINAL)
                    os.replace(part, target.path)
                finally:
                    _remove_quietly(part)
                return None
            fd, staging = tempfile.mkstemp(suffix=rendered.suffix, dir=self.tmpdir)
            os.close(fd)
            try:
                render(staging, _PNG_HANDOFF)
            except BaseException:
                _remove_quietly(staging)
                raise
            return staging

        def written(result):
            self._saves_writing -= 1
            if finished is not None:
                finished()                   # render is done with what it read
            if isinstance(result, (OSError, GLib.Error)):
                self._report_save_failure(target, result, retry)
            elif isinstance(result, Exception):
                self._after_save(SaveOutcome.FAILED)
                raise result                 # a bug, not a save failure
            elif direct:
                self._report_saved(target, choices)
            else:
                self._save_via_worker(result, target, choices, staging=result, turn=turn,
                                      retry=retry)
        self._saves_writing += 1
        offmain.run(work, written)

    def _ask_save_path(self, stem_suffix, choices, save, dismissed=None):
        """Ask where to save, offering `choices`, then call save(target, choices),
        or dismissed() when no file was chosen.

        The name's suffix picks the format. The default is the source's own
        format when it is one of the choices, so a WebP comes back as a WebP.
        """
        default = formats.default_save_format(self.source_path, choices)
        dlg = Gtk.FileDialog(title="Save result")
        filters = Gio.ListStore.new(Gtk.FileFilter)
        for fmt in choices:
            f = Gtk.FileFilter(name=fmt.name)
            for suffix in fmt.suffixes:
                f.add_suffix(suffix[1:])
            filters.append(f)
            if fmt is default:
                dlg.set_default_filter(f)
        dlg.set_filters(filters)
        base = os.path.splitext(os.path.basename(self.source_path or "image"))[0]
        dlg.set_initial_name(base + stem_suffix + default.suffix)
        # Next to the source image, else where the last save went.
        start = self._source_folder() or self._remembered_folder("save_folder")
        if start is not None:
            dlg.set_initial_folder(start)

        def done(d, res):
            try:
                f = d.save_finish(res)
            except GLib.Error:
                if dismissed is not None:
                    dismissed()
                return
            target = formats.save_target(f.get_path(), choices, default)
            if formats.overwrites_unasked(target):
                self._confirm_overwrite(target, lambda: save(target, choices), dismissed)
            else:
                save(target, choices)
        dlg.save(self, None, done)

    def _confirm_overwrite(self, target, save, dismissed=None):
        """Ask before replacing a file the dialog never asked about.

        The dialog confirmed the typed name; save_target then changed its
        suffix, and the file under the new name already exists.
        """
        name = os.path.basename(target.path)
        dlg = Adw.AlertDialog(
            heading="Replace %s?" % name,
            body="This result saves as %s, and %s already exists." % (target.format.name, name))
        dlg.add_response("cancel", "Cancel")
        dlg.add_response("replace", "Replace")
        dlg.set_response_appearance("replace", Adw.ResponseAppearance.DESTRUCTIVE)
        dlg.set_default_response("cancel")
        dlg.set_close_response("cancel")

        def answered(_dlg, response):
            if response == "replace":
                save()
            elif dismissed is not None:
                dismissed()
        dlg.connect("response", answered)
        dlg.present(self)

    def _report_saved(self, target, choices):
        self.toast(saving.saved_notice(target, choices), "Show in folder",
                   lambda: self._show_in_folder(target.path))
        self._remember(save_folder=os.path.dirname(target.path))
        self._after_save(SaveOutcome.WRITTEN)

    def _report_save_failure(self, target, exc, retry):
        _log.error("saving %s failed", target.path, exc_info=exc)
        self._save_failed("Couldn't save %s" % os.path.basename(target.path),
                          plain_reason(exc), retry)
        self._after_save(SaveOutcome.FAILED)

    def _save_failed(self, heading, reason, retry):
        """A save failed: a dialog with Try again and the log, which waits for any other."""
        self.notice_dialogs.add(notices.save_failed(heading, reason, retry, self._on_open_log))

    def save_failed(self, heading, reason, retry):
        """The Segment page's save failed (segment_page.SegmentHost)."""
        self._save_failed(heading, reason, retry)

    def _saves_running(self):
        """Saves still being written: rendered off the UI thread, or re-encoded
        by the worker."""
        return self._saves_writing + len(self._rids(Job.SAVE))

    def _after_save(self, outcome):
        """A save ended: close now if a quit was waiting for the last one."""
        if self._quit is not Quit.AFTER_SAVES:
            return
        if outcome is SaveOutcome.FAILED:
            # Stay open, so the error is seen, whatever the other saves do.
            self._quit = Quit.NOT_ASKED
            return
        if not self._saves_running():
            self._quit = Quit.NOT_ASKED
            self.close()

    def _save_via_worker(self, src, target, choices, staging, turn=None, retry=None):
        """Have the worker re-encode `src` as `target`; `staging` is ours to delete.

        With `turn`, a view's (rot, fh, fv), `src` is an animation the worker
        turns, every frame, in its own format.

        The worker writes a temp file beside the target, which replaces the
        target once the worker says it's done, so a failed encode leaves the
        old file whole.
        """
        try:
            part = saving.part_beside(target)
        except OSError as e:
            _remove_quietly(staging)
            self._report_save_failure(target, e, retry or self._on_save)
            return
        req = {"op": "convert", "input": src, "output": part}
        if turn is not None:
            rot, fh, fv = turn
            req = {"op": "turn", "input": src, "output": part, "rot": rot, "fh": fh, "fv": fv}
        retry = retry or self._on_save
        rid = self._send_job(Job.SAVE, req,
                             save=_PendingSave(target, choices, staging, part, retry))
        if rid == -1:
            _remove_quietly(staging)
            _remove_quietly(part)
            self._save_failed("Couldn't save %s" % os.path.basename(target.path),
                              "the background process isn't running", retry)
            self._after_save(SaveOutcome.FAILED)

    def _on_save_reply(self, pending, msg):
        _remove_quietly(pending.staging)
        if msg["type"] == "error":
            _remove_quietly(pending.part)
            _log.warning("saving %s failed: %s", pending.target.path, msg["message"])
            self._save_failed("Couldn't save %s" % os.path.basename(pending.target.path),
                              msg["message"], pending.retry)
            self._after_save(SaveOutcome.FAILED)
            return
        try:
            os.replace(pending.part, pending.target.path)
        except OSError as e:
            _remove_quietly(pending.part)
            self._report_save_failure(pending.target, e, pending.retry)
            return
        self._report_saved(pending.target, pending.choices)

    # ---------- actions ----------
    def _set_busy(self, busy, spin=Spinner.SPINS, cancel=Cancel.NOT_OFFERED,
                  holder=Holder.SINGLE):
        self.busy = busy
        self._holder = holder
        self.gen_btn.set_sensitive(not busy and self.src_panel.view.has_image()
                                   and self._worker_state is WorkerState.UP)
        offered = busy and cancel is Cancel.OFFERED
        self.gen_cancel_btn.set_sensitive(offered and holder is Holder.SINGLE)
        self.batch.offer_cancel(Cancel.OFFERED if offered and holder is Holder.BATCH
                                else Cancel.NOT_OFFERED)
        if spin is Spinner.SPINS:
            (self.spinner.start if busy else self.spinner.stop)()
        if not busy:
            self.src_panel.view.set_scanning(False)   # end the scan shimmer
            self._hide_footer_progress()
            self._schedule_recomposite()      # a background change waits for the job
            GLib.idle_add(self._replace_worker_when_idle)   # an Engine change waits for this job

    def _on_source_change(self):
        if self.src_panel.view.has_image() and self.result_output:
            self.status.set_text("Source changed — press Generate to update.")

    def _mark_stale(self, *_):
        if getattr(self, "result_output", None):
            self.status.set_text("Settings changed — press Generate to update.")

    def _on_generate(self):
        if self.busy or self._has_job(Job.OPEN) or not self.src_panel.view.has_image():
            return
        if self._worker_state is WorkerState.DOWN:
            return
        self._stop_recomposite()             # Generate makes a new result anyway
        self._drop_compare()                 # and Compare's picture is of the old one
        model, bg, edge, blur = self.get_settings()
        if self._source_animated is not None:
            self._generate_animation(self._source_animated, model, bg, edge, blur)
            return
        out = os.path.join(self.tmpdir, "result.png")
        self._set_busy(True, cancel=Cancel.OFFERED)
        self.src_panel.view.set_scanning(True)      # scan shimmer over the source
        self.status.set_text("Generating…")
        self._edges_on = EdgesDevice.AUTO           # the GPU first, for a new result
        self.res_panel.view.forget_previous()

        # Refined and Finest come in two steps: the model's own edges show first,
        # then the refine runs over them as a level change does (_adopt_kept).
        first = EdgeQuality.OFF if edge.runs_vitmatte else edge
        kept = self._new_kept(bg, blur, first)
        self._edge_download_notice(edge)

        def send(inp):
            # The input is deleted once the job ends, if we encoded it.
            self._send_job(Job.SINGLE, {
                "op": "single", "input": inp, "output": out,
                "model": model, EDGE_KEY: first.value, "bg": bg, "blur": blur,
                "precision": self._asked_precision().value,
                "keep_dir": kept.folder,
                # The result panel draws its own checkerboard behind a still.
                "preview": False,
                # Only the window reads these PNGs: Save encodes the result again.
                "png": "fast"},
                alpha=_alpha_of(bg), input=inp, kept=kept)

        def failed(e):
            self.src_panel.view.set_scanning(False)
            self._set_busy(False)
            self._report_failure("preparing the Generate input", e,
                                 "Could not prepare the image: %s." % plain_reason(e))

        self._prepare_input(Prep.SINGLE, self.src_panel.view, send, failed)

    def _generate_animation(self, fmt, model, bg, edge, blur):
        # Same options as a still; the worker processes each frame and reports
        # per-frame progress. Pass the current rotate/flip so it bakes in like a
        # still would; process the original file (all frames) not the preview.
        # The result keeps the source's format `fmt`, read from its content: a
        # WebP or APNG keeps soft alpha edges, an APNG its poster.
        # A file of its own: a save of the previous animation may still read
        # that one (see _hold_animation).
        self._animations_made += 1
        out = os.path.join(self.tmpdir, "result-%d%s" % (self._animations_made, fmt.suffix))
        v = self.src_panel.view
        self._set_busy(True, cancel=Cancel.OFFERED)
        self.src_panel.view.set_scanning(True)
        self.status.set_text("Removing background from %s…" % fmt.name)
        source = {"input": self.source_path, "rot": v.rot, "fh": v.fh, "fv": v.fv,
                  "suffix": fmt.suffix}
        if edge.runs_vitmatte:
            # The worker keeps an animation at Soft (worker._animation_edge).
            self._toast(edgequality.ANIMATIONS_SOFT + ".")
            edge = EdgeQuality.SOFT
        kept = self._new_kept(bg, blur, edge, animation=source)
        self._edge_download_notice(edge)
        self._send_job(Job.SINGLE, {
            "op": "gif", "input": self.source_path, "output": out,
            "model": model, EDGE_KEY: edge.value, "bg": bg, "blur": blur,
            "precision": self._asked_precision().value,
            "rot": v.rot, "fh": v.fh, "fv": v.fv, "keep_dir": kept.folder},
            alpha=_alpha_of(bg), kept=kept)

    def _on_bg_cancel(self):
        """Single's Cancel: a background change, or the Generate; never a batch."""
        if self._has_job(Job.RECOMPOSITE):
            self._cancel_jobs(Job.RECOMPOSITE)
            self.gen_cancel_btn.set_sensitive(False)
        if not self.busy or self._holder is not Holder.SINGLE:
            return
        if self._preparing.pop(Prep.SINGLE, None) is not None:
            # Still preparing the image: nothing has reached the worker yet.
            self._set_busy(False)
            self.status.set_text("Canceled.")
            return
        # Its reply (stopped, or skipped if still queued) ends the busy state.
        self._cancel_jobs(Job.SINGLE)
        self.gen_cancel_btn.set_sensitive(False)
        self.status.set_text("Canceling…")

    # ---------- worker replies ----------
    def _on_worker_message(self, msg):
        t = msg.get("type")
        rid = msg.get("id")
        if t in _JOB_REPLIES and self._requests.is_abandoned(rid):
            # Given up on: its replies, success or error, touch nothing. Once
            # it ends, the worker is done with any input of ours it read.
            if t in _JOB_ENDS:
                gone = self._requests.end_abandoned(rid)
                self._remove_temp_input(gone.input)
                self._drop_kept(gone.kept)
            if t == "recomposited":
                # Written for nothing: a newer change replaced it.
                for written in {msg["output"], msg.get("preview") or msg["output"]}:
                    _remove_quietly(written)
            return False
        if t in _JOB_ENDS:
            req = self._requests.end(rid)
            if req is not None:
                self._remove_temp_input(req.input)
                if t not in _KEPT_ADOPTED:
                    self._drop_kept(req.kept)
                # An Engine change waits for every job; after this reply is handled.
                GLib.idle_add(self._replace_worker_when_idle)
        else:
            req = self._requests.get(rid)
        job = req.job if req is not None else None
        if job is Job.BATCH and t in _JOB_ENDS and self._quit is Quit.AFTER_BATCH:
            GLib.idle_add(self._finish_quit)   # once this last reply is handled
        if msg.get("device"):           # a finished job: where it actually ran
            self._set_device(msg["device"]["provider"], msg["device"]["label"])
        if t not in _JOB_REPLIES:
            # Window-wide state (a notice, where a model runs) is the window's,
            # whichever request it came during: a page's own handler drops it.
            job = None
        if job is Job.OPEN:
            self._on_open_reply(req.source, msg)
            return False
        if job is Job.SAVE:
            self._on_save_reply(req.save, msg)
            return False
        if job is Job.COMPARE:
            self._on_compare_reply(req, msg)
            return False
        if job is Job.THUMB:
            self.batch.on_thumb_reply(rid, msg)
            return False
        if job is Job.BATCH_PREVIEW:
            self.batch.preview.on_reply(rid, msg)
            return False
        if job is Job.SEGMENT_PAGE:
            if t == "download":
                # ViTMatte's first download, for a refined Result: the footer counts it.
                self._footer_download(msg)
                self._edge_footer = _EdgeFooter.DOWNLOAD
            elif t in _JOB_ENDS and self._edge_footer is _EdgeFooter.DOWNLOAD:
                self._edge_footer = _EdgeFooter.NONE
                self._hide_footer_progress()
            self.segment.on_reply(rid, msg)
            return False
        if t == "worker_exited":
            self._show_worker_down("The background process stopped (exit code %s)."
                                   % exit_code_text(msg["code"]))
        elif t == "ready":
            self.worker.started()
            if self._worker_state is WorkerState.DOWN:
                self._show_worker_up()      # whatever started it, a worker is up
            self._offer_engines(msg.get("engines") or ["ort"], msg.get("settings"))
            engine = selection.Engine(msg.get("engine", "ort"))
            self._half = HalfPrecision.USABLE          # a new worker tries fp16 again
            # Its torch's build, before the rows below show their VRAM.
            self._torch_stack = TorchStack(msg.get("torch_stack", TorchStack.UNKNOWN.value))
            self._set_bg_engine(engine)
            self._set_seg_engine(engine)
            self._engine_report = EngineReport(selection.Engine.AUTO, engine,
                                               msg.get("engine_why"))
            self._sync_engine_subtitle()
            provs = msg.get("providers") or []
            self._workers_started += 1
            # What ONNX Runtime runs on, for PyTorch's failure dialog.
            self._ort_label = PROVIDER_LABELS.get(provs[0], provs[0]) if provs else None
            if provs:
                # Installed is not proven: the first run says where it really ran.
                self._set_device(provs[0],
                                 PROVIDER_LABELS.get(provs[0], provs[0]) + " · not used yet")
            seg_available = bool(msg.get("seg"))
            self._seg_support = SegSupport.AVAILABLE if seg_available else SegSupport.MISSING
            self._seg_models = msg.get("seg_models") or []
            self._apply_seg_models()
            vitmatte = msg.get("vitmatte") or {}
            self._vitmatte_unavailable = vitmatte.get("unavailable")
            self._vitmatte_downloaded = {EdgeQuality(q) for q in vitmatte.get("downloaded", ())}
            self._vitmatte_runs = edgequality.Runs.UNKNOWN
            self._sync_edges_buttons()
            self.seg_page.set_property("visible", seg_available)
            if not msg.get("bgremove", True):
                # Segmentation-only build: focus the Segment page.
                self.single_page.set_property("visible", False)
                self.batch_page.set_property("visible", False)
                if seg_available:
                    self.stack.set_visible_child_name("segment")
            self._sync_sidebar_page()
            self.batch.worker_ready()
            if selftest.PATH:
                selftest.finish(self, {"ok": True, "ready": msg})
        elif t == "loading":
            self._footer_loading()
            if job is Job.BATCH:
                self.batch_status.set_text("Loading model %s…" % msg["model"])
            else:
                self.status.set_text(
                    "Loading %s… (the first run is slower)" % msg["model"])
        elif t == "engine_started":
            self._on_engine_started(msg)
            self._sync_edges_buttons()
        elif t == "edge_device":
            self._on_edge_device(msg)
        elif t == "precision":
            self._on_half_off(msg)
        elif t == "notice":
            self._show_notice(msg)
        elif t == "device":
            if msg.get("gpu_failed"):
                self._on_gpu_failed(msg)
            self._maybe_add_onnx_gpu(msg)
            if msg.get("model") in modelinfo.BG_MODELS and msg.get("engine"):
                # No precision on ONNX Runtime's: it runs fp32.
                self._note_engine_used(msg["model"], selection.Engine(msg["engine"]),
                                       Precision(msg.get("precision", Precision.FULL.value)))
            self._set_device(msg["provider"], msg["label"])
            if msg.get("gpu") and not self._gpu_notified:
                self._gpu_notified = True
                self._toast("%s ready — the first run optimizes GPU kernels and "
                            "is slower; later runs are fast." % msg["label"])
        elif t == "done_single":
            self._replace_result(msg["output"])
            self._result_alpha = req.alpha
            self._adopt_kept(req.kept)
            # Save waits for the decode: until then the panel shows the old result.
            self.save_btn.set_sensitive(False)
            output = msg["output"]
            # A refine after it (Refined, Finest) waits for it on screen: its
            # Compare and reveal start from this picture.
            self._result_decode = _Decode.DECODING

            def decoded(loaded):
                if self.result_output != output:
                    return            # a newer result replaced it
                self._result_decode = _Decode.SHOWN
                if loaded is Loaded.SHOWN:
                    self._sync_compare()      # at Off: Compare's picture once it's refined
                self._schedule_recomposite()
                if loaded is not Loaded.SHOWN or self._has_job(Job.OPEN):
                    return            # failed, or a new image is on its way
                self.save_btn.set_sensitive(True)

            self.res_panel.view.load_file_async(output, done=decoded)
            self.status.set_text("Done in %.2fs." % msg["seconds"])
            self._set_busy(False)
        elif t == "gif_progress" and job is Job.RECOMPOSITE:
            self._footer_progress(msg["done"], msg["total"])
            self.status.set_text("Changing the background — frame %d / %d"
                                 % (msg["done"], msg["total"]))
        elif t == "gif_progress":
            self._footer_progress(msg["done"], msg["total"])
            if msg["done"] == 0:
                self.status.set_text("Removing background — %d frames…"
                                     % msg["total"])
            else:
                self.status.set_text("Removing background — frame %d / %d"
                                     % (msg["done"], msg["total"]))
        elif t == "gif_done":
            # The animation plays where GdkPixbuf has a loader for it (always
            # for GIF); otherwise the worker's first-frame PNG stands in.
            if not self.res_panel.view.load_file(msg["output"]):
                self.res_panel.view.load_file(msg["preview"])
            self._animations.add(msg["output"])
            self._replace_result(msg["output"])
            self._result_alpha = req.alpha
            self.save_btn.set_sensitive(True)
            self.status.set_text("Done: %d frames in %.1fs — Save the %s."
                                 % (msg["frames"], msg["seconds"],
                                    formats.format_of(msg["output"]).name))
            self._set_busy(False)
            self._adopt_kept(req.kept)
        elif t == "recomposited":
            self._on_recomposited(req, msg)
        elif t == "canceled" and job is Job.RECOMPOSITE:
            self._recomposite_over()
            self._edge_back_to_shown()
            self.status.set_text("Canceled: the result keeps its last background and edges.")
        elif t == "edge_progress" and msg.get("phase") == "band":
            # Where the refine works: Single's Result shimmers only there.
            if job is Job.RECOMPOSITE:
                band = msg["band"]
                self.res_panel.view.set_scan_band(band["path"], band["box"])
        elif t == "edge_progress":
            # ViTMatte's tiles for a still; an animation's frames and a batch's
            # files count their own progress.
            # Only the tiles' phase: another phase the worker reports has no tiles to count.
            still = req is not None and req.kept is not None and req.kept.animation is None
            tiles = msg.get("phase", "refine") == "refine" and msg.get("total")
            if job in (Job.SINGLE, Job.RECOMPOSITE) and still and tiles:
                self._footer_progress(msg["done"], msg["total"])
                level = req.kept.edge
                if msg.get("warming"):
                    # Its first run on the GPU compiles kernels: 10-14 s, once.
                    self.status.set_text(edgequality.preparing_gpu(level))
                else:
                    self.status.set_text(edgequality.refining(level, msg["done"], msg["total"]))
        elif t == "edge_waiting":
            text = edgequality.waiting_for(msg.get("for") or "")
            (self.batch_status if job is Job.BATCH else self.status).set_text(text)
        elif t == "edge_ask_cpu":
            self._on_ask_cpu(job, msg)
        elif t == "canceled":
            batch = msg.get("scope") == "batch"
            self._set_busy(False, spin=Spinner.STILL if batch else Spinner.SPINS)
            if msg.get("scope") == "batch":
                self.batch.on_canceled(msg)
                self.batch_status.set_text(
                    # No count when it stopped before the first file, say in a download.
                    "Canceled after %d / %d." % (msg["done"], msg["total"])
                    if "total" in msg else "Canceled.")
            else:
                self.status.set_text("Canceled.")
        elif t == "progress":
            total = max(msg["total"], 1)
            self._footer_progress(msg["done"], total)
            if msg.get("name"):
                self.batch_status.set_text("Processing " + msg["name"])
        elif t == "batch_file":
            self.batch.on_file(msg)
        elif t == "done_batch":
            self._set_busy(False, spin=Spinner.STILL)
            self._batch_on = EdgesDevice.AUTO   # the GPU first again, next run
            self.batch.on_done(msg)
        elif t == "seg_ready":
            self._seg_set_busy(False)
            self.seg_loaded_for = req.loads
            # The row names what loaded, so Auto's pick is on screen.
            self._seg_in_use = msg
            self._refresh_seg_subtitles()
            self._update_footer()
            self._set_device(msg["provider"], msg["label"])
            cb, self.seg_pending = self.seg_pending, None
            if cb:
                cb()
            else:
                self.seg_status.set_text("Ready: %s on %s." %
                                         (msg["model"], msg["label"]))
        elif t == "seg_download":
            self.seg_status.set_text("Downloading the Segment model: %s. It's needed once."
                                     % self._download_text(msg))
            self._footer_download(msg)
        elif t == "download":
            info = modelinfo.BG_MODELS.get(msg["model"])
            name = info.name if info else msg["model"]
            text = "Downloading %s: %s. It's needed once." % (name, self._download_text(msg))
            (self.batch_status if job is Job.BATCH else self.status).set_text(text)
            self._footer_download(msg)
        elif t == "seg_step":
            label = {m["rung"]: m["label"] for m in self._seg_models}.get(msg["rung"], msg["rung"])
            self.seg_status.set_text("%s couldn't load — trying a lighter model…" % label)
        elif t == "seg_progress" and job is Job.SEG_PREVIEW:
            # The page's status stays the user's: what they selected and how.
            self._seg_preview_matting(msg)
        elif t == "seg_progress":
            # The scan shimmer conveys activity; keep a calm static label, but
            # also drive the shared footer progress bar.
            if msg.get("phase") == "layers":
                self.seg_status.set_text("Building layers…")
            elif msg.get("phase") == "matte":
                self.seg_status.set_text("Refining edges with alpha matting — %d of %d…"
                                         % (min(msg["done"] + 1, msg["total"]), msg["total"]))
            else:
                self.seg_status.set_text("Finding objects…")
            self._footer_progress(msg["done"], msg["total"])
        elif t == "seg_objects":
            self.seg_objects = msg["objects"]
            self._seg_maps = (msg["label_map"], msg.get("general_map"), msg.get("depth_map"))
            status = "%d objects — hover to highlight, click to keep." % msg["count"]

            # A new image, Clear or a mode switch drops this load and ends the
            # wait itself (_seg_forget_overlays); the token says if it still counts.
            token = self._seg_layers_loading = object()

            def shown(loaded):
                if self._seg_layers_loading is not token:
                    return
                self._seg_layers_loading = None
                # Busy until the layers are on screen, so nothing is clicked
                # before there is anything to click.
                self._seg_set_busy(False)
                if loaded is Loaded.SHOWN:
                    self._update_seg_preview()
                    self._seg_base_status = status
                    self.seg_status.set_text(status)
                    if req is not None and req.then is not None:
                        req.then()            # an edit's own selection and status

            self.seg_panel.view.set_seg_layers(
                msg["objects"], msg["label_map"],
                msg.get("general_map"), msg.get("depth_map"), done=shown)
        elif t == "seg_mask" and req is not None:
            self._on_seg_mask(req, msg)
        elif t == "seg_extracted":
            out = msg["output"]
            if job is Job.SEG_PREVIEW:              # live prerender → right panel
                self._seg_preview_settled()
                # The selection can be cleared while the prerender was out.
                if not self._seg_has_selection():
                    return False
                self.seg_res_panel.view.load_file_async(out, transform=Transform.KEEP)
                self.seg_result_output = out
                self.seg_save_btn.set_sensitive(self._seg_save_ready())
            else:                                    # explicit Save → file dialog
                self._seg_set_busy(False)
                self.seg_status.set_text("Ready — choose where to save.")
                self._seg_save_file(out, req.alpha)
        elif t == "seg_canceled" and job is Job.SEG_REFINE:
            self.seg_panel.view.set_box_decode(
                BoxDecode.RUNNING if self._has_job(Job.SEG_REFINE) else BoxDecode.IDLE)
        elif t == "seg_canceled":
            if job is Job.SEG_LOAD:
                self._seg_load_failure("Canceled.")
            # The model stays loaded, so the next run starts at once; leaving
            # the page is what frees it.
            self._seg_set_busy(False)
            self.seg_status.set_text("Canceled.")
        elif t == "error":
            self._on_job_error(job, msg["message"])
        return False

    def _open_folder(self, path):
        launcher = Gtk.FileLauncher.new(Gio.File.new_for_path(path))

        def done(launcher, res):
            try:
                launcher.launch_finish(res)
            except GLib.Error as e:
                self._report_failure("opening " + path, e, "Could not open %s: %s."
                                     % (path, e.message))
        launcher.launch(self, None, done)

    def _show_in_folder(self, path: str) -> None:
        """Open the folder holding `path`, with the file selected.

        GTK selects it through the shell on Windows, and through the portal or
        the file manager's D-Bus service on Linux. Without either, the folder
        opens on its own.
        """
        launcher = Gtk.FileLauncher.new(Gio.File.new_for_path(path))

        def done(launcher: Gtk.FileLauncher, res: Gio.AsyncResult) -> None:
            try:
                launcher.open_containing_folder_finish(res)
            except GLib.Error as e:
                if e.matches(Gtk.dialog_error_quark(), Gtk.DialogError.CANCELLED):
                    return
                _log.info("selecting %s in its folder failed (%s); opening the folder",
                          path, e.message)
                self._open_folder(os.path.dirname(path))
        launcher.open_containing_folder(self, None, done)

    def _on_job_error(self, job, text):
        """Show a failed job's message on its own page, and keep it on screen."""
        if job is Job.SEG_PREVIEW:
            # The live preview only: a Segment run may still be going.
            self._seg_preview_settled()
            self.seg_status.set_text(text)
        elif job in _SEG_JOBS:
            if job is Job.SEG_LOAD:
                self._seg_load_failure(text)
            self.seg_pending = None
            self._seg_set_busy(False)
            self.seg_panel.view.set_box_decode(
                BoxDecode.RUNNING if self._has_job(Job.SEG_REFINE) else BoxDecode.IDLE)
            self.seg_status.set_text(text)
        elif job is Job.BATCH:
            self.batch_status.set_text(text)
            self._set_busy(False, spin=Spinner.STILL)
            self.batch.on_failed()
        elif job is Job.SINGLE:
            self.status.set_text(text)
            self._set_busy(False)
        elif job is Job.RECOMPOSITE:
            # The shown result keeps its last background, e.g. when an
            # animation's source changed on disk since it was generated. Its
            # edge quality too, when ViTMatte's download or run failed: the
            # level goes back to the one it shows.
            self._recomposite_over()
            self._edge_back_to_shown()
            self.status.set_text(text)
        else:                       # a reply to no request we track
            for label in (self.status, self.batch_status, self.seg_status):
                label.set_text(text)
        self._toast_error(text)

    def _on_help(self, *_):
        dlg = Adw.Dialog()
        dlg.set_title("How to use bg-be-gone")
        dlg.set_content_width(560)
        dlg.set_content_height(640)
        tv = Adw.ToolbarView()
        tv.add_top_bar(Adw.HeaderBar())
        page = Adw.PreferencesPage()

        def group(title, description, rows):
            g = Adw.PreferencesGroup(title=title, description=description)
            for icon, t, s in rows:
                r = Adw.ActionRow(title=t, subtitle=s)
                r.add_prefix(Gtk.Image.new_from_icon_name(icon))
                g.add(r)
            page.add(g)

        group("Remove a background", "Single &amp; Batch tabs", [
            ("document-open-symbolic", "Open, drop or paste an image",
             "Drag a file in, click Open in the header, or press Ctrl+V."),
            ("applications-graphics-symbolic", "Pick a subject or model",
             "General, portrait, anime — or an exact model with Subject → Custom model…"),
            ("image-x-generic-symbolic", "Generate, then Save",
             "Output transparent, blurred, or a solid color."),
            ("view-grid-symbolic", "Batch a whole folder",
             "Choose the folders, untick the images to leave out, and Run batch."),
        ])
        page.add(self.segment.help_group())
        group("Keyboard &amp; mouse", None, [
            ("document-open-symbolic", "Ctrl+O", "Open an image."),
            ("edit-paste-symbolic", "Ctrl+V",
             "Paste an image, or an image file copied in a file manager."),
            ("media-playback-start-symbolic", "Ctrl+Return",
             "Generate · Find all objects · Run batch, on the page you're on."),
            ("process-stop-symbolic", "Esc", "Cancel what the page is running."),
            ("view-paged-symbolic", "Ctrl+Page Up · Ctrl+Page Down · Alt+1…3",
             "Switch between Single, Batch and Segment."),
            ("object-select-symbolic", "Enter · Esc",
             "In Segment's Edit shape: apply · discard."),
            ("document-save-symbolic", "Ctrl+S", "Save the result or the selection."),
            ("window-close-symbolic", "Ctrl+Q · Ctrl+W", "Quit."),
            ("input-keyboard-symbolic", "Space", "Hold to pan the canvas."),
            ("input-mouse-symbolic", "Scroll · drag · double-click",
             "Zoom · pan · fit/100%."),
            ("help-about-symbolic", "F1", "Open this help."),
        ])
        tv.set_content(page)
        dlg.set_child(tv)
        dlg.present(self)

    def _toast(self, text):
        self.toasts.add_toast(Adw.Toast(title=text, timeout=3))

    def _on_ask_cpu(self, job, msg):
        """The GPU couldn't refine (out of memory twice, or a fault): the job
        stopped. Nothing runs on the CPU until the user says so, in the toast."""
        quality = EdgeQuality(msg["quality"])
        text = edgequality.ask_cpu(quality, msg.get("reason") or "")
        button = edgequality.run_on_cpu(int(msg.get("seconds") or 0))
        if job is Job.BATCH:
            self._set_busy(False, spin=Spinner.STILL)
            self.batch.on_failed()
            self.batch_status.set_text(text + ".")

            def run_batch_on_cpu():
                self._batch_on = EdgesDevice.CPU
                self.batch.run()
            self.toast(text, button, run_batch_on_cpu, timeout=edgequality.STAYS)
            return
        # Single's refine: the result keeps what it shows.
        self._recomposite_over()
        self._edge_back_to_shown()
        self.status.set_text(text + ".")

        def run_on_cpu():
            self._edges_on = EdgesDevice.CPU
            self.set_edge_quality(quality)
        self.toast(text, button, run_on_cpu, timeout=edgequality.STAYS)

    def _show_worker_down(self, what):
        """No worker: say so until it's restarted, and stop offering actions."""
        self._worker_state = WorkerState.DOWN
        self._end_requests_in_flight()
        self.seg_pending = None
        self.seg_loaded_for = None
        self._forget_seg_model()
        self._set_busy(False)
        self._seg_set_busy(False)
        self._release_source_actions()
        self.worker_banner.set_title("%s Its log: %s" % (what, LOG))
        self.worker_banner.set_revealed(True)
        self.device_lbl.set_text("No background process")
        for label in (self.status, self.batch_status, self.seg_status):
            label.set_text("The background process isn't running. Press Restart.")

    def _end_requests_in_flight(self):
        """Nothing will answer the requests in flight: end each one here."""
        lost = self._requests.drop_all()
        self._preparing.clear()
        self._seg_preview_settled()           # a preview's matting won't finish now
        for req in lost:
            self._remove_temp_input(req.input)
            self._drop_kept(req.kept)
            if req.job is Job.SAVE:
                self._on_save_reply(req.save, {
                    "type": "error", "message": "the background process stopped."})
        self.batch.requests_lost()
        if getattr(self, "segment", None) is not None:
            self.segment.requests_lost()

    def _restart_worker(self):
        self.worker.shutdown()
        problem = self._put_waiting_gpu_runtime_in_place()
        if problem:
            self._toast(problem)
        # Before the new worker exists, so none of the old requests waits on it.
        self._end_requests_in_flight()
        # The new worker reads the saved Engine setting at start-up: a change
        # still waiting for a worker is applied by this start.
        self._engine_switch = None
        self._start_worker(first_id=self.worker.next_id)
        if not self.worker.ok:
            self._show_worker_down("Could not start the background process (%s)."
                                   % self.worker.error)
            return
        self._show_worker_up()

    def _show_worker_up(self):
        """A worker is back: take the banner down and offer the actions again."""
        self._worker_state = WorkerState.UP
        self.worker_banner.set_revealed(False)
        self.device_lbl.set_text("Detecting device…")
        for label in (self.status, self.batch_status, self.seg_status):
            label.set_text("Restarted.")
        self._set_busy(False)
        self._seg_set_busy(False)
        self._release_source_actions()

    def _report_failure(self, what, exc, text):
        """A frontend failure: traceback to the log, `text` on screen."""
        _log.error("%s failed", what, exc_info=exc)
        self._toast_error(text)

    def _toast_error(self, text):
        """A toast that stays until dismissed, with a way to the log."""
        toast = Adw.Toast(title=text, timeout=0)
        toast.set_button_label("Open log")
        toast.set_action_name("win.open-log")
        self.toasts.add_toast(toast)

    def _on_open_log(self, *_):
        launcher = Gtk.FileLauncher.new(Gio.File.new_for_path(LOG))

        def done(launcher, res):
            try:
                launcher.launch_finish(res)
            except GLib.Error as e:
                self._toast("Could not open the log (%s): %s" % (e.message, LOG))
        launcher.launch(self, None, done)

    def _on_close(self, *_):
        if self._quit is Quit.AFTER_BATCH:
            return True                 # already stopping the batch to quit
        if self._saves_running():
            # Quitting now could cut a save short: finish it, then close.
            self._quit = Quit.AFTER_SAVES
            self._toast("Finishing the save, then quitting…")
            return True
        if self._has_job(Job.BATCH):
            # Closing stops the batch; a minutes-long run deserves a question.
            dlg = Adw.AlertDialog(
                heading="A batch is running",
                body="Quitting stops it. The images done so far stay in the output folder.")
            dlg.add_response("keep", "Keep running")
            dlg.add_response("quit", "Stop and quit")
            dlg.set_response_appearance("quit", Adw.ResponseAppearance.DESTRUCTIVE)
            dlg.set_default_response("keep")
            dlg.set_close_response("keep")

            def answered(d, response):
                if response == "quit":
                    self._stop_batch_then_quit()
                else:
                    self._restart_into = None   # kept working: a later close only closes
            dlg.connect("response", answered)
            dlg.present(self)
            return True
        self._shut_down()
        return False

    def _stop_batch_then_quit(self):
        """Cancel the batch, and quit once it has stopped, or after a short wait.

        Stopping it lets the worker delete its own unfinished file; shutting
        the worker down mid-file left that hidden file behind. The wait runs on
        the main loop, so the window stays responsive.
        """
        self._quit = Quit.AFTER_BATCH
        self._cancel_jobs(Job.BATCH)
        self.batch_status.set_text("Stopping the batch, then quitting…")
        self._quit_timer = GLib.timeout_add(_BATCH_STOP_WAIT_MS, self._finish_quit)

    def _finish_quit(self):
        """Quit after a batch stop: its last reply came, or the wait ran out."""
        if self._quit is not Quit.AFTER_BATCH:
            return False
        self._quit = Quit.NOT_ASKED
        if self._quit_timer:
            GLib.source_remove(self._quit_timer)
            self._quit_timer = 0
        self._shut_down()
        self.destroy()                  # no second close-request, no second question
        return False

    def _shut_down(self):
        if self.is_maximized():
            self._remember(window_maximized=True)
        else:
            self._remember(window_maximized=False, window_width=self.get_width(),
                           window_height=self.get_height())
        self.batch.shutdown()
        self.update_panel.stop()
        self._settings_writer.close()      # the changes still waiting, written now
        # A GPU runtime still installing stops, with the pip or GPU test it started.
        jobs = self.gpu_task.stop()
        if self._gpu_dialog is not None:
            jobs += self._gpu_dialog.stop()
        gpupanel.stop_jobs(jobs)
        worker_pid = self.worker.pid
        self.worker.shutdown()
        # A GPU runtime still waiting for a job to end: the next start runs on it.
        # A failure goes unsaid, with no window left to say it in: what waits
        # still waits, and the next start puts it in place (_start_first_worker).
        self._put_waiting_gpu_runtime_in_place()
        shutil.rmtree(self.tmpdir, ignore_errors=True)
        # A Windows update's helper starts here, and restarts bg-be-gone itself
        # after Setup. An AppImage's Restart starts the new file once the
        # application has let go of its id (main).
        restart = self.update_panel.closing(self._restart_into, worker_pid)
        app = self.get_application()
        if restart is not None and isinstance(app, App):
            app.restart_into = restart


class App(Adw.Application):
    def __init__(self):
        flags = Gio.ApplicationFlags.HANDLES_OPEN
        if selftest.PATH:
            # A self-test never registers with, or hands off to, another instance.
            flags |= Gio.ApplicationFlags.NON_UNIQUE
        super().__init__(application_id=INSTANCE_ID, flags=flags)
        automation.add_option(self)    # --automation-port: for tools/uidrive.py only
        self._automation_port = None
        self._pending_open = None
        self.opened = None             # the last file handed in to open; the self-test reports it
        self.restart_into = None       # the AppImage Restart starts once run() returns

    def do_handle_local_options(self, options):
        self._automation_port = automation.port_of(options)
        return -1                      # go on starting as usual

    def do_startup(self):
        Adw.Application.do_startup(self)
        provider = Gtk.CssProvider()
        provider.load_from_string(CSS)
        Gtk.StyleContext.add_provider_for_display(
            Gdk.Display.get_default(), provider,
            Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        plat.frontend_started(APP_ID)
        about = Gio.SimpleAction.new("about", None)
        about.connect("activate", self._on_about)
        self.add_action(about)
        help_act = Gio.SimpleAction.new("help", None)
        help_act.connect("activate", self._on_help)
        self.add_action(help_act)
        self.set_accels_for_action("app.help", ["F1"])

    def _on_help(self, *_):
        win = self.get_active_window()
        if win is not None and hasattr(win, "_on_help"):
            win._on_help()

    def do_activate(self):
        # One window, and one worker, per instance: starting the app again
        # (Open with, the shortcut) brings it forward, with the file it was handed.
        win = next((w for w in self.get_windows() if isinstance(w, Window)), None)
        if win is not None:
            if self._pending_open:
                win._load_source(self._pending_open)   # as dropping it on the window does
                self._pending_open = None
            win.present()
            return
        win = Window(self)
        if self._pending_open:
            win._load_source(self._pending_open)
            self._pending_open = None
        win.present()
        if selftest.PATH:
            # A self-test only asks whether the worker starts: it asks GitHub
            # nothing, and claims no "What's new" from the user's next launch.
            win.offer_first_run(lambda: None)
        else:
            win.start_launch_dialogs()
        plat.frontend_window(win)
        if self._automation_port is not None:
            automation.serve(win, self._automation_port)
        if selftest.PATH:
            if not win.worker.ok:
                selftest.finish(win, {"ok": False, "error": win.worker.error})
            else:
                GLib.timeout_add_seconds(selftest.TIMEOUT_S, selftest.finish, win,
                                         {"ok": False, "error": "no ready from the worker"})
        # Env-gated demo helper: auto-run Generate once, for screenshots/tests.
        if os.environ.get("BGBG_AUTOGEN") and win.src_panel.view.has_image():
            GLib.timeout_add(1400, lambda: (win._on_generate(), False)[1])

    def do_open(self, files, n, hint):
        if files:
            self._pending_open = self.opened = files[0].get_path()
        self.do_activate()

    def _on_about(self, *_):
        # A dialog over the window, animated like Help's. AboutWindow, which
        # libadwaita 1.6 deprecated, is a second window of its own.
        win = self.get_active_window()
        comments = ("Local image background remover (BiRefNet / rembg) and "
                    "object segmentation (Segment Anything / SAM 2.1).")
        if isinstance(win, Window):
            # What the last check found; AboutDialog has no other place for a line of text.
            comments = "%s\n\n%s" % (win.update_panel.about_line(), comments)
        about = Adw.AboutDialog(
            application_name="bg-be-gone",
            application_icon="io.github.cristeigabriela.BgBeGone",
            developer_name="bg-be-gone",
            version=APP_VERSION,
            comments=comments,
            license_type=Gtk.License.MIT_X11,
            website="https://github.com/cristeigabriela/bg-be-gone")
        # About's "What's New": the running version's own entry.
        entry = whatsnew.running_entry(whatsnewdialog.read_releases(METAINFO), RUNNING_VERSION)
        if entry is not None and entry.blocks:
            about.set_release_notes(releasenotes.markup(entry))
            about.set_release_notes_version(APP_VERSION)
        about.present(win)


def main():
    # On Windows the log sits in the app's own data folder, which the first
    # start has to make; GLib's cache folder on Linux already exists.
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    # Shares the worker's log file, so one file tells the whole story.
    logging.basicConfig(filename=LOG, level=logging.INFO,
                        format="%(asctime)s frontend %(levelname)s: %(message)s")
    app = App()
    # Whether a running bg-be-gone takes this start can only be asked while
    # registered, and run() unregisters before it returns: register first.
    try:
        app.register(None)
        handed_off = app.get_is_remote()
    except GLib.Error:
        handed_off = False      # run() tries again, and reports why it can't
    status = app.run(sys.argv)
    if handed_off:
        plat.frontend_handed_off()
    if app.restart_into is not None:
        # After run(): it has let go of the application id the new one registers.
        try:
            appimageupdate.start(app.restart_into, os.environ)
            _log.info("restarting into %s", app.restart_into)
        except OSError as err:
            _log.error("couldn't start %s: %s", app.restart_into, err)
    return status


if __name__ == "__main__":
    sys.exit(main())
