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
import json
import math
import logging
import secrets
import shutil
import tempfile
import threading
import subprocess
import dataclasses
from dataclasses import dataclass, field
from typing import Callable, Optional

import plat
plat.frontend_starting()   # before GTK initialises: it reads GDK_DEBUG then

import gi  # noqa: E402
gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("GdkPixbuf", "2.0")
gi.require_version("Adw", "1")
from gi.repository import Gtk, Gdk, GdkPixbuf, Gio, GLib, Adw  # noqa: E402

from viewer import (  # noqa: E402
    BoxChange,
    BoxDecode,
    ImageView,
    Loaded,
    Transform,
    transform_pixbuf,
)
import background  # noqa: E402
import formats  # noqa: E402
from gi.repository import GObject, Graphene, Gsk, Pango  # noqa: E402
import modelinfo  # noqa: E402
from modelinfo import Device, Pick, TorchStack  # noqa: E402
from engines import selection  # noqa: E402  (standard library only)
from engines import HalfPrecision, Precision, TorchModel  # noqa: E402
from engines.describe import (  # noqa: E402  (standard library only)
    ROW_PURPOSE,
    EngineReport,
    TorchStart,
    Vendor,
    device_vendor,
    engine_row_subtitle,
)
import automation  # noqa: E402
import offmain  # noqa: E402
import settings  # noqa: E402
from batchpage import BatchPage, Cancel, Matting  # noqa: E402
from segment_page import SegmentPage, Visibility  # noqa: E402
from segment_matte import Matting as SegmentMatting  # noqa: E402
from widgets import action_bar, pill_button, primary_button, save_button  # noqa: E402

APP_ID = "io.github.cristeigabriela.BgBeGone"
APP_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_PY = os.environ.get("BGBG_VENV_PYTHON") or plat.default_worker_python()
WORKER = os.environ.get("BGBG_WORKER", os.path.join(APP_DIR, "worker.py"))
LOG = plat.worker_log_path()
APP_VERSION = os.environ.get("BGBG_VERSION", "1.1.0")
_log = logging.getLogger("bgbg")


def _alpha_of(bg):
    """Whether a result made with background setting `bg` is transparent."""
    if bg == "transparent":
        return formats.Alpha.TRANSPARENT
    return formats.Alpha.FLATTENED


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
    # The Segment page's own work: finds, Find all, Edit shape decodes and Result.
    SEGMENT_PAGE = "segment_page"


# Reply types that belong to one request; any other reply is window-wide state.
_JOB_REPLIES = {
    "loading", "done_single", "gif_progress", "gif_done", "canceled", "progress",
    "done_batch", "converted", "frames", "seg_ready", "seg_download", "seg_step",
    "seg_progress", "seg_objects", "seg_mask", "seg_extracted", "seg_canceled", "error",
    "download", "recomposited", "batch_file", "seg_matte", "seg_found", "seg_rendered",
    "seg_effect", "seg_snap",
}
# Reply types that end their request.
_JOB_ENDS = {
    "done_single", "gif_done", "canceled", "done_batch", "converted", "frames",
    "seg_ready", "seg_objects", "seg_mask", "seg_extracted", "seg_canceled", "error",
    "recomposited", "seg_matte", "seg_found", "seg_rendered", "seg_effect", "seg_snap",
}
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
    SEGMENT = "segment"          # Segment's model load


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


SIDEBAR_MIN_PX = 360
"""The settings sidebar's least width: room for the Subject row's value and its cost."""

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


@dataclass
class _PendingOpen:
    """A source the worker is decoding or probing before the app adopts it."""

    path: str
    preview: Optional[str]   # what GdkPixbuf already shows, or None until the worker's PNG


@dataclass
class _PendingSave:
    """A result the worker is writing as WebP or JPEG."""

    target: formats.SaveTarget
    choices: tuple
    staging: str             # our temporary copy of the result, deleted afterwards
    part: str                # the temp file beside the target the worker writes


# PNG options for render(path, png_options) in Window._save_result: the saved
# file gets GdkPixbuf's defaults; a hand-off to the worker, read once, is fast.
_PNG_FINAL = ([], [])
_PNG_HANDOFF = (["compression"], ["1"])


def _part_beside(target):
    """An empty temp file next to `target`, named in its format, to save into.

    Beside it, so os.replace() swaps it in whole; in its format's suffix, so
    the worker, which picks the format from the name, writes the right one.
    Not mkstemp: its files are private (0600), and this one becomes the
    saved image, which gets the usual permissions the umask allows.
    """
    folder, name = os.path.split(target.path)
    while True:
        part = os.path.join(folder, ".%s.%s.part%s" % (
            name, secrets.token_hex(4), target.format.suffix))
        try:
            os.close(os.open(part, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666))
            return part
        except FileExistsError:
            continue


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
    """What a result was made from, so its background and alpha matting can
    change without the model.

    The worker writes it into `folder`, in the window's temp folder; the
    window deletes the folder when the result goes (_forget_kept), and the
    whole temp folder goes when the window closes.
    """

    # The picture, the model's mask and cut-out, or a mask and cut-out per frame.
    folder: str
    bg: str                           # the background the shown result has
    blur: int
    matting: Matting                  # whether the shown result's edges are matted
    # An animation's source and its baked rotate/flip, which recomposite
    # reads again; None for a still.
    animation: Optional[dict] = None


def _matting_of(alpha):
    """The Alpha matting switch's state as a Matting."""
    return Matting.ON if alpha else Matting.OFF


# A remembered window side outside this range is not a size to restore.
_MIN_WINDOW_SIDE, _MAX_WINDOW_SIDE = 200, 16384


def _window_dimension(value):
    """A remembered window width or height, or None when it isn't a sane one."""
    if isinstance(value, int) and not isinstance(value, bool) \
            and _MIN_WINDOW_SIDE <= value <= _MAX_WINDOW_SIDE:
        return value
    return None


def _existing_folder(value):
    """A remembered folder, or None when it isn't a path to one that exists."""
    try:
        return value if isinstance(value, str) and os.path.isdir(value) else None
    except ValueError:              # a path with a NUL in it
        return None


class PasteWriteError(OSError):
    """The pasted image couldn't be written to the temp folder."""

    def __init__(self, path):
        super().__init__(f"could not write the pasted image to {path}")
        self.path = path


def plain_reason(exc):
    """The OS's own words for an OSError, else the exception's first line."""
    if isinstance(exc, OSError) and exc.strerror:
        return exc.strerror
    if isinstance(exc, GLib.Error):
        return exc.message
    return (str(exc).splitlines() or [type(exc).__name__])[0]


def _remove_quietly(path):
    """Delete a temporary file of ours; one already gone is fine."""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def _saved_notice(target, choices):
    """The toast after a save, saying why when the typed format wasn't used."""
    name = os.path.basename(target.path)
    if target.change is not formats.SuffixChange.REPLACED:
        return "Saved " + name
    if target.typed is formats.JPEG and choices == formats.save_formats(formats.Alpha.TRANSPARENT):
        reason = "JPEG can't keep the transparency"
    else:
        reason = "this result can't be saved as %s" % target.typed.name
    return "Saved %s as %s: %s." % (name, target.format.name, reason)


# Start-up check for CI: with BGBG_SELFTEST set to a file path, the app writes
# the worker's "ready" message (or why it never came) there as JSON, then quits.
SELFTEST = os.environ.get("BGBG_SELFTEST")
# The app is single-instance per application id, so a test launch with the
# real id would open its window inside a bg-be-gone the user already runs.
# BGBG_APP_ID gives a test its own instance; the icon keeps APP_ID.
INSTANCE_ID = os.environ.get("BGBG_APP_ID", APP_ID)
_SELFTEST_TIMEOUT_S = 300   # generous: ready took 9 s locally; CI runners are slower


def _finish_selftest(win, result):
    result = dict(result, opened=win.get_application().opened)
    # Written aside and renamed, so a watcher never reads half a file.
    with open(SELFTEST + ".part", "w", encoding="utf-8") as f:
        json.dump(result, f)
    os.replace(SELFTEST + ".part", SELFTEST)
    win.close()        # close-request shuts the worker down, then the app exits
    return False       # one-shot when used as a GLib timeout

SUBJECTS = [
    ("General (objects, scenes)", "birefnet-general"),
    ("Person / portrait", "birefnet-portrait"),
    ("Anime / illustration", "isnet-anime"),
    ("Fast (lower quality)", "u2net"),
]
CUSTOM_SUBJECT = "custom"      # the Subject entry that reveals the Model row
# Model > Advanced > Engine: what runs BiRefNet. Automatic leaves it to the
# install's profile, then ONNX Runtime (engines/selection.py).
ENGINES = [
    ("Automatic", selection.Engine.AUTO),
    ("ONNX Runtime", selection.Engine.ORT),
    ("PyTorch", selection.Engine.TORCH),
]
# The device dot's style for each vendor; the label beside it names the device too.
_VENDOR_CSS = {
    Vendor.NVIDIA: "dev-nvidia",
    Vendor.AMD: "dev-amd",
    Vendor.DIRECTML: "dev-dml",
    Vendor.CPU: "dev-cpu",
}
# The Output button's short name for each background.
BG_SHORT_NAMES = {
    "transparent": "Transparent",
    "blur": "Blur",
    "#ffffff": "White",
    "#000000": "Black",
    "#00b140": "Green screen",
    "custom": "Custom",
}
BGS = [
    ("Transparent", "transparent"),
    ("Blur background", "blur"),
    ("White", "#ffffff"),
    ("Black", "#000000"),
    ("Green screen", "#00b140"),
    ("Custom…", "custom"),
]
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
PROVIDER_LABELS = {
    "CUDAExecutionProvider": "NVIDIA (CUDA)",
    "ROCMExecutionProvider": "AMD (ROCm)",
    "MIGraphXExecutionProvider": "AMD (MIGraphX)",
    "DmlExecutionProvider": "DirectML",
    "CPUExecutionProvider": "CPU",
}

CSS = """
/* bg-be-gone — playful, Apple-ish polish */
.view-frame {
  background: #17171a;
  border-radius: 16px;
  box-shadow: 0 10px 30px alpha(black, 0.35);
}
.zoom-badge {
  background: alpha(black, 0.5); color: white; border-radius: 999px;
  padding: 2px 10px; margin: 10px; font-size: 0.78em;
}
.cursor-badge {
  background: alpha(black, 0.72); color: white; border-radius: 999px;
  padding: 3px 11px; font-size: 0.8em;
  box-shadow: 0 3px 10px alpha(black, 0.35);
}
.canvas-hint {
  background: alpha(black, 0.72); color: white; border-radius: 999px;
  padding: 6px 16px; font-size: 0.92em;
  box-shadow: 0 3px 12px alpha(black, 0.35);
}
.panel-title { font-weight: 700; opacity: 0.85; letter-spacing: 0.2px; }

.statusbar { min-height: 26px; font-size: 0.9em; }
.statusbar .dev-dot { min-width: 10px; min-height: 10px; }

.action-bar {
  padding: 8px;
  border-radius: 18px;
  background: alpha(@window_bg_color, 0.6);
  box-shadow: 0 1px 2px alpha(black, 0.15), inset 0 1px 0 alpha(white, 0.03);
}
.status-label { font-size: 0.92em; }

/* libadwaita's own button transition (focus ring, colour, shadow: 200 ms,
   ease-out), plus the press. A transition list replaces libadwaita's whole,
   so without them a pill's hover colour and focus ring would snap. */
button.pill {
  border-radius: 999px;
  padding: 6px 16px;
  transition: outline-color 200ms cubic-bezier(0.25, 0.46, 0.45, 0.94),
              outline-width 200ms cubic-bezier(0.25, 0.46, 0.45, 0.94),
              outline-offset 200ms cubic-bezier(0.25, 0.46, 0.45, 0.94),
              background 200ms cubic-bezier(0.25, 0.46, 0.45, 0.94),
              box-shadow 200ms cubic-bezier(0.25, 0.46, 0.45, 0.94),
              transform 120ms cubic-bezier(0.25, 0.46, 0.45, 0.94);
}
button.pill:hover { box-shadow: 0 3px 10px alpha(black, 0.22); }
button.pill:active { transform: scale(0.96); }
button.suggested-action.pill { box-shadow: 0 4px 14px alpha(@accent_bg_color, 0.45); }
/* A button that can't be pressed doesn't glow as if it could. */
button.pill:disabled, button.suggested-action.pill:disabled { box-shadow: none; }

.empty-title { font-size: 1.25em; font-weight: 700; }
.empty-hint { opacity: 0.62; }
.tip-banner { font-size: 0.94em; }

/* device indicator dot — vendor coloured */
.dev-dot {
  min-width: 11px; min-height: 11px; border-radius: 999px;
  background: #8a8a8a; box-shadow: 0 0 0 2px alpha(black, 0.15);
}
/* The dot says a GPU is working, the label names it: never red against green,
   which reads as an error to a colourblind eye. */
.dev-nvidia, .dev-amd, .dev-dml { background: #0a84ff; box-shadow: 0 0 8px alpha(#0a84ff, 0.6); }
.dev-cpu    { background: #9aa0a6; }

/* footer progress (ProgressMotion): a sheen sweeps the filled part while work
   runs, when GTK draws on the GPU; with no fraction yet, a pulse sweeps the
   whole bar. Accent only. */
progressbar.footer-progress > trough > progress { background-repeat: no-repeat; }
progressbar.footer-progress.running.sheen > trough > progress {
  background-image: linear-gradient(90deg, alpha(white, 0), alpha(white, 0.45), alpha(white, 0));
  background-size: 48px 100%;
  animation: footer-sheen 1.6s ease-in-out infinite;
}
@keyframes footer-sheen {
  from { background-position: -48px 0; }
  to   { background-position: 200px 0; }
}
progressbar.footer-progress.unknown > trough > progress {
  background-color: alpha(@accent_bg_color, 0.3);
  background-image: linear-gradient(90deg, alpha(@accent_bg_color, 0), @accent_bg_color,
                                    alpha(@accent_bg_color, 0));
  background-size: 64px 100%;
  animation: footer-pulse 1.2s ease-in-out infinite alternate;
}
@keyframes footer-pulse {
  from { background-position: -24px 0; }
  to   { background-position: 110px 0; }
}

/* Source | Result: the handle is the gap between the two cards, with no line.
   It keeps a 12 px grab area and the resize cursor; hovering or dragging it
   shows a short grip, a shape rather than a colour change. */
paned.card-split > separator {
  min-width: 12px;
  background: none;
  box-shadow: none;
  border: none;
}
paned.card-split > separator:hover,
paned.card-split > separator:active {
  background-image: image(alpha(@window_fg_color, 0.35));
  background-size: 4px 40px;
  background-position: center;
  background-repeat: no-repeat;
}
"""


def model_picker(title, sections, describe):
    """An Adw.ComboRow of models, in titled sections, two lines per model.

    The row shows a model's short name. The open list shows its full name and
    a dim line under it, and never ellipsizes, so it grows as wide as its
    longest line instead of cutting names off.

    Args:
        title: the row's title.
        sections: ``[(header or None, [key, ...]), ...]`` in picker order.
        describe: ``key -> (short, name, subtitle)``, read each time a model is shown.

    Returns:
        ``(row, refresh)``: the row, whose selected item is a Gtk.StringObject
        holding the key, and a function that redraws every entry, for when
        what ``describe`` says has changed (the engine, and so the VRAM).
    """
    stores = Gio.ListStore(item_type=Gio.ListModel)
    headers = {}            # first key of a section -> that section's header
    for header, keys in sections:
        stores.append(Gtk.StringList.new(keys))
        if header and keys:
            headers[keys[0]] = header
    # A flattened list of lists is a section model: one section per list.
    model = Gtk.FlattenListModel.new(stores)

    def setup_value(_factory, item):
        # The row may ellipsize; the open list shows the whole name.
        item.set_child(Gtk.Label(xalign=0, ellipsize=Pango.EllipsizeMode.END))

    def bind_value(_factory, item):
        item.get_child().set_label(describe(item.get_item().get_string())[0])

    def setup_entry(_factory, item):
        text = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2, hexpand=True)
        text.append(Gtk.Label(xalign=0))
        sub = Gtk.Label(xalign=0)
        sub.add_css_class("dim-label")
        sub.add_css_class("caption")
        text.append(sub)
        # A custom list factory drops libadwaita's checkmark, so draw our own.
        check = Gtk.Image(icon_name="object-select-symbolic")
        entry = Gtk.Box(spacing=12)
        entry.append(text)
        entry.append(check)
        item.set_child(entry)

    # The check marks the row's choice. Not the list item's own selected
    # state: the open list selects whatever the pointer is over.
    checks = {}             # each bound entry's check -> the key it shows

    def show_check(check):
        chosen = row.get_selected_item()
        mark = chosen is not None and checks.get(check) == chosen.get_string()
        check.set_opacity(1 if mark else 0)

    def bind_entry(_factory, item):
        key = item.get_item().get_string()
        _short, name, subtitle = describe(key)
        text = item.get_child().get_first_child()
        text.get_first_child().set_label(name)
        text.get_last_child().set_label(subtitle)
        check = text.get_next_sibling()
        checks[check] = key
        show_check(check)

    def unbind_entry(_factory, item):
        checks.pop(item.get_child().get_last_child(), None)

    def setup_header(_factory, header):
        # Indented to line up with the entries' text: list headers get no row padding.
        label = Gtk.Label(xalign=0, margin_start=16, margin_top=6, margin_bottom=2)
        label.add_css_class("caption-heading")
        label.add_css_class("dim-label")
        header.set_child(label)

    header_labels = set()   # every header label made, to find a section's on screen

    def bind_header(_factory, header):
        label = header.get_child()
        label.set_label(headers.get(header.get_item().get_string(), ""))
        header_labels.add(label)

    def factory(setup, bind, unbind=None):
        f = Gtk.SignalListItemFactory()
        f.connect("setup", setup)
        f.connect("bind", bind)
        if unbind is not None:
            f.connect("unbind", unbind)
        return f

    row = Adw.ComboRow(title=title, model=model)

    def refresh():
        # New factories rebind every entry, and the row's own value.
        row.set_factory(factory(setup_value, bind_value))
        row.set_list_factory(factory(setup_entry, bind_entry, unbind_entry))
    refresh()
    row.connect("notify::selected", lambda *_: [show_check(c) for c in list(checks)])
    # Section headers need libadwaita 1.6; older ones list the same models unheaded.
    if not headers or not hasattr(row, "set_header_factory"):
        return row, refresh
    row.set_header_factory(factory(setup_header, bind_header))

    # The section each position is in: (its first position, its header).
    section_of, at = [], 0
    for header, keys in sections:
        section_of += [(at, header)] * len(keys)
        at += len(keys)

    # The list opens on the selected model with its section's header above it.
    # libadwaita keeps the list where it was, and GTK, scrolling to a row,
    # stops with the row at the edge and its header out of sight.
    def scroll_to_selected(listview, scrolled):
        selected = max(row.get_selected(), 0)
        listview.scroll_to(selected, Gtk.ListScrollFlags.NONE, None)
        _after_next_frame(scrolled, show_header, listview, scrolled, selected, 1)

    def show_header(listview, scrolled, selected, retries):
        start, header = section_of[selected]
        label = next((w for w in header_labels
                      if w.get_mapped() and w.get_label() == header), None)
        if label is None:
            # Too far up to have a widget: bring the section's first row in, then look again.
            if retries:
                listview.scroll_to(start, Gtk.ListScrollFlags.NONE, None)
                _after_next_frame(scrolled, show_header, listview, scrolled, selected,
                                  retries - 1)
            return
        ok, at = label.get_parent().compute_point(scrolled, Graphene.Point())
        if ok and at.y < 0:
            # Sections are shorter than the list, so the selection stays in view.
            adj = scrolled.get_vadjustment()
            adj.set_value(0.0 if start == 0 else max(0.0, adj.get_value() + at.y))

    popover = next((w for w in _descendants(row) if isinstance(w, Gtk.Popover)), None)
    inside = list(_descendants(popover)) if popover is not None else []
    listview = next((w for w in inside if isinstance(w, Gtk.ListView)), None)
    scrolled = next((w for w in inside if isinstance(w, Gtk.ScrolledWindow)), None)
    if listview is not None and scrolled is not None:
        popover.connect("map", lambda *_: _after_next_frame(
            scrolled, scroll_to_selected, listview, scrolled))
    return row, refresh


def _after_next_frame(widget, callback, *args):
    """Call `callback(*args)` once, after `widget`'s next frame is laid out and drawn.

    An idle callback can run before the frame it waits for: the frame clock
    paces frames to the display, and idles run whenever the loop is free.
    """
    clock = widget.get_frame_clock()
    if clock is None:
        return
    handler = None

    def run(_clock):
        clock.disconnect(handler)
        callback(*args)
    handler = clock.connect("after-paint", run)
    clock.request_phase(Gdk.FrameClockPhase.AFTER_PAINT)


class Motion(enum.Enum):
    """What a progress bar's motion says; each is a CSS class with its own animation."""

    RUNNING = "running"        # a known fraction: a sheen sweeps the filled part, on the GPU
    UNKNOWN = "unknown"        # no fraction yet: a pulse sweeps the whole bar


class ProgressMotion:
    """How a progress bar moves: eased steps, a sheen on the GPU while work runs, a fade-out.

    Every motion runs on the frame clock, as CSS or libadwaita animations,
    never as an idle or timeout per frame: idle callbacks once starved the
    worker's replies. Both kinds follow gtk-enable-animations, so with
    animations off the bar jumps and nothing moves. A hidden bar runs nothing.
    """

    EASE_MS = 250
    FADE_MS = 300
    SHEEN = "sheen"                 # the CSS class that adds the sweep to RUNNING

    def __init__(self, bar):
        self._bar = bar
        self._mode = None               # the Motion shown, or None while hidden
        self._target = 0.0              # the fraction the bar shows or eases to
        self._last_step_us = 0          # when move_to last ran, monotonic microseconds
        self._ease = Adw.TimedAnimation.new(
            bar, 0.0, 0.0, self.EASE_MS,
            Adw.CallbackAnimationTarget.new(lambda value: bar.set_fraction(value)))
        self._ease.set_easing(Adw.Easing.EASE_OUT_CUBIC)
        self._fade = Adw.TimedAnimation.new(
            bar, 1.0, 0.0, self.FADE_MS, Adw.PropertyAnimationTarget.new(bar, "opacity"))
        self._fade.connect("done", self._on_faded)

    def move_to(self, fraction):
        """Show the bar heading to `fraction`; it never eases backwards."""
        # A new run, one after the pulse, or one that started over: jump there.
        restart = self._mode is not Motion.RUNNING or fraction < self._target
        # Steps closer together than an ease already look smooth, and easing
        # each of them would redraw every frame for as long as they keep coming.
        now = GLib.get_monotonic_time()
        frequent = now - self._last_step_us < self.EASE_MS * 1000
        self._last_step_us = now
        self._show(Motion.RUNNING)
        if restart or frequent:
            self._ease.reset()
            self._bar.set_fraction(fraction)
        else:
            self._ease.set_value_from(self._bar.get_fraction())
            self._ease.set_value_to(fraction)
            self._ease.play()
        self._target = fraction

    def unknown(self):
        """Show work with no fraction yet: a soft pulse across the whole bar."""
        self._show(Motion.UNKNOWN)
        self._ease.reset()
        self._bar.set_fraction(1.0)

    def fade_out(self):
        if self._mode is None:
            return
        self._mode = None
        for motion in Motion:
            self._bar.remove_css_class(motion.value)
        self._fade.play()

    def _show(self, mode):
        self._fade.reset()              # a run that starts while the last one fades out
        self._bar.set_opacity(1.0)
        for motion in Motion:
            self._bar.remove_css_class(motion.value)
        self._bar.add_css_class(mode.value)
        # Cairo paints the whole window in software for every frame of the
        # sweep (a quarter of a core on Windows), so it only runs on the GPU.
        if self._drawn_on_gpu():
            self._bar.add_css_class(self.SHEEN)
        else:
            self._bar.remove_css_class(self.SHEEN)
        self._bar.set_visible(True)
        self._mode = mode

    def _drawn_on_gpu(self):
        native = self._bar.get_native()
        renderer = native.get_renderer() if native is not None else None
        return renderer is not None and not isinstance(renderer, Gsk.CairoRenderer)

    def _on_faded(self, *_):
        self._bar.set_visible(False)
        self._bar.set_opacity(1.0)
        self._ease.reset()
        self._target = 0.0


def _descendants(widget):
    """Every widget under `widget`, depth first."""
    child = widget.get_first_child()
    while child is not None:
        yield child
        yield from _descendants(child)
        child = child.get_next_sibling()


def _exit_code_text(code):
    """An exit code as people look it up: a negative one names the signal,
    and a Windows crash code (above 255) reads in hex."""
    if code < 0:
        return "%d (killed by signal %d)" % (code, -code)
    if code > 255:
        return "0x%08X" % code
    return str(code)


# How long shutting the worker down waits for its "exiting" reply: past its
# own wait for a batch result being written (5 s), with room to say so.
_WORKER_EXIT_WAIT_S = 8


class Worker:
    """Owns the venv subprocess and dispatches replies to the main loop.

    When the process ends on its own (a crash, a failed start), the window
    gets a ``{"type": "worker_exited", "code": N}`` message, as if the worker
    had sent it.
    """

    def __init__(self, on_message, first_id=1):
        self._on_message = on_message
        # A restarted worker continues the old one's ids, so a late reply or
        # a request still tracked from before can never match a new request.
        self._next_id = first_id
        self._closing = False
        self._exiting = threading.Event()   # set by the worker's "exiting" reply
        self._exit_reply = None
        self.ok = False
        self.error = None
        # Requests sent before the worker's "ready", in order; None once it came.
        self._queued = []
        try:
            self._logf = open(LOG, "a")
            self.proc = subprocess.Popen(
                [VENV_PY, WORKER], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=self._logf, text=True, bufsize=1,
                creationflags=plat.subprocess_flags(), env=plat.worker_env())
            threading.Thread(target=self._reader, daemon=True).start()
            self.ok = True
        except OSError as e:
            self.error = plain_reason(e)
            _log.error("starting the worker %s %s failed", VENV_PY, WORKER, exc_info=e)

    def _reader(self):
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue             # a stray print from a library, not a reply
            if msg.get("type") == "exiting":
                # Its last reply, which shutdown() waits for, off the main loop.
                self._exit_reply = msg
                self._exiting.set()
                continue
            # Above redraw priority: at the default idle priority, a reply could
            # wait for as long as the Segment outlines kept animating, which on
            # Windows starved it until the next input event.
            GLib.idle_add(self._on_message, msg, priority=GLib.PRIORITY_DEFAULT)
        # stdout closes when the process ends: say so, unless we asked it to.
        # From here on nothing is sent: no reply would ever come.
        code = self.proc.wait()
        self.ok = False
        if not self._closing:
            GLib.idle_add(self._on_message, {"type": "worker_exited", "code": code},
                          priority=GLib.PRIORITY_DEFAULT)

    @property
    def next_id(self):
        return self._next_id

    def send(self, req):
        """Send `req` with an id of its own; return the id, or -1 when the
        worker isn't there to answer (never started, exited, or its pipe broke)."""
        if not self.ok:
            return -1
        rid = self._next_id
        self._next_id += 1
        req["id"] = rid
        self._post(req)
        if not self.ok:
            return -1                   # writing it found the pipe broken
        return rid

    def cancel(self, rid):
        """Ask the worker to stop request `rid`: running, or skipped when it
        comes up. Written as is, since send() would give it an id of its own,
        and here the id names the target."""
        if not self.ok:
            return
        self._post({"op": "cancel", "id": rid})

    def _post(self, message):
        """Write `message` now, or hold it until "ready", in order: a cancel
        sent that early waits behind the request it names."""
        if self._queued is not None:
            self._queued.append(message)
        else:
            self._write(message)

    def _write(self, req):
        try:
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):   # ValueError: the pipe is already closed
            self.ok = False             # the reader reports the exit itself

    def started(self):
        """The worker sent "ready": send what waited for it."""
        queued, self._queued = self._queued or [], None
        for req in queued:
            self._write(req)

    def shutdown(self):
        """Ask the worker to exit, and wait for its "exiting": a batch result
        being written gets its name first, or its part file is deleted."""
        if not self.ok:
            return
        self._closing = True
        try:
            self.proc.stdin.write('{"op":"shutdown"}\n')
            self.proc.stdin.flush()
        except (OSError, ValueError):   # ValueError: the pipe is already closed
            pass
        if not self._exiting.wait(_WORKER_EXIT_WAIT_S):
            _log.warning("the worker didn't say it was exiting in %d s", _WORKER_EXIT_WAIT_S)
        elif self._exit_reply.get("part_left"):
            _log.warning("the worker exited mid-write; its log names the part file left")
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.terminate()


class Panel:
    """Titled interactive image view with per-side transform buttons."""

    def __init__(self, title, on_change=None, transforms=True,
                 empty_icon="image-x-generic-symbolic",
                 empty_title="Drop an image here", empty_hint="or click Open"):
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
        buttons = []
        if transforms:
            buttons += [
                ("object-rotate-left-symbolic", "Rotate left",
                 lambda *_: self.view._rotate(-1)),
                ("object-rotate-right-symbolic", "Rotate right",
                 lambda *_: self.view._rotate(1)),
                ("object-flip-horizontal-symbolic", "Flip horizontal",
                 lambda *_: self.view._flip(True)),
                ("object-flip-vertical-symbolic", "Flip vertical",
                 lambda *_: self.view._flip(False)),
            ]
        buttons.append(("zoom-fit-best-symbolic", "Reset view", self._reset))
        for icon, tip, cb in buttons:
            b = Gtk.Button(icon_name=icon)
            b.set_tooltip_text(tip)
            b.add_css_class("flat")
            b.connect("clicked", cb)
            tools.append(b)
        header.set_end_widget(tools)
        self._tools = tools
        self.box.append(header)

        self.view = ImageView(on_change=self._changed)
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
        self._pasted = 0               # images pasted so far, to name their files
        self._open_gen = 0             # bumped by every open, drop or paste (_new_open)
        self.result_output = None
        # Whether the shown result's pixels are transparent, which decides if
        # JPEG is offered. Recorded per request (_InFlight.alpha) and adopted
        # with the result, never read from the settings at save time.
        self._result_alpha = formats.Alpha.TRANSPARENT
        # Every request to the worker until its last reply: id -> _InFlight.
        # A request given up on moves to _abandoned, where its late replies are
        # dropped; its temporary input is still deleted once it ends.
        self._jobs = {}
        self._abandoned = {}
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
        self.busy = False
        self._gpu_notified = False
        # segmentation state
        self._seg_support = SegSupport.UNKNOWN
        self._sidebar_width = -1       # Single's sidebar width, which Segment's keeps
        self._seg_models = []          # [{"rung","label"}] from the worker
        self.seg_loaded_for = None     # (source path, model asked for) the worker holds
        self.seg_pending = None        # callback to run once seg_ready arrives
        self._seg_in_use = None        # the seg_ready that loaded Segment's model, or None
        # The engine that runs BiRefNet, from the worker's "ready": the model
        # rows show its download size and VRAM.
        self._bg_engine = selection.Engine.ORT
        self._seg_engine = selection.Engine.ORT   # what runs SAM, as _bg_engine BiRefNet
        # The GPU stack under PyTorch, from engine_started: which of its figures the rows show.
        self._torch_stack = TorchStack.UNKNOWN
        # What Automatic picked and why, from "ready", and how PyTorch's start-up went.
        self._engine_report = EngineReport(selection.Engine.AUTO, selection.Engine.ORT)
        self._engine_used = {}         # model -> the engine its session was made on
        # Whether the worker's GPU holds up in fp16 (engine_started, or a
        # "precision" reply), and model -> what its PyTorch session runs in.
        self._half = HalfPrecision.USABLE
        self._precision_used = {}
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
        self._seg_input = None         # the file Segment's masks were made from
        self._seg_layers_loading = None  # token of the objects being decoded, if any
        self.seg_result_output = None
        self._seg_rows = {}            # object id -> layer-list row widgets
        self._settings_path = None     # the worker's settings.json, from its "ready"
        self._engine_switch = None     # an Engine label waiting for a new worker, or None
        self._start_worker()
        self._worker_state = WorkerState.UP if self.worker.ok else WorkerState.DOWN

        self.toasts = Adw.ToastOverlay()
        self.set_content(self.toasts)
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
        menu.append("How to use…", "app.help")
        menu.append("Open log", "win.open-log")
        menu.append("About bg-be-gone", "app.about")
        open_log = Gio.SimpleAction.new("open-log", None)
        open_log.connect("activate", self._on_open_log)
        self.add_action(open_log)
        menu_btn = Gtk.MenuButton(icon_name="open-menu-symbolic",
                                  menu_model=menu)
        header.pack_end(menu_btn)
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
        # As wide as its rows want, and no wider: otherwise it takes a share of
        # any spare width (659 px of a maximized window), which a page needs.
        sidebar.set_propagate_natural_width(True)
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
        self.segment.settings_rows(self.seg_grp, self.seg_focus_row, self.seg_detail_row,
                                   self.seg_alpha_row)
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
        width, height = _window_dimension(s.get("window_width")), \
            _window_dimension(s.get("window_height"))
        if width and height:
            self.set_default_size(width, height)
        if s.get("window_maximized") is True:
            self.maximize()
        subjects = [v for _, v in SUBJECTS]
        if s.get("subject") in subjects:
            self.subject_row.set_selected(subjects.index(s["subject"]))
        elif s.get("subject") == "custom":
            self.subject_row.set_selected(len(SUBJECTS))
        models = list(modelinfo.BG_MODELS)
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
        folder = _existing_folder(self._settings.get(key))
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
        # The Output rows used to widen it; without them, it keeps room for the
        # Subject row's value and its cost.
        scroller.set_size_request(SIDEBAR_MIN_PX, -1)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16)
        box.set_margin_top(16)
        box.set_margin_bottom(16)
        box.set_margin_start(12)
        box.set_margin_end(12)
        scroller.set_child(box)
        self.sidebar, self.sidebar_box = scroller, box

        # One coherent picker: friendly Subject presets, plus a "Custom model…"
        # entry that reveals the exact-model list (same pattern as the Background
        # "Custom…" colour reveal). No hidden mode flag.
        model_grp = Adw.PreferencesGroup(title="Model")
        self.subject_row, self._refresh_subject_entries = model_picker(
            "Subject", [(None, [s[1] for s in SUBJECTS] + [CUSTOM_SUBJECT])],
            self._describe_subject)
        self.subject_row.connect("notify::selected", self._on_subject_changed)
        model_grp.add(self.subject_row)

        self.model_row, self._refresh_model_entries = model_picker(
            "Model",
            [(family.value, keys) for family, keys in modelinfo.by_family(modelinfo.BG_MODELS)],
            self._describe_bg_model)
        self.model_row.set_visible(False)
        self.model_row.connect("notify::selected", self._on_bg_model_changed)
        model_grp.add(self.model_row)
        self._refresh_bg_subtitles()

        # It changes the cut-out itself, so it sits with the model. It applies
        # live all the same: the result keeps the model's mask to matte again.
        self.alpha_row = Adw.SwitchRow(
            title="Alpha matting", subtitle="Cleaner edges, a little slower")
        self.alpha_row.connect("notify::active", self._on_output_changed)
        model_grp.add(self.alpha_row)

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

        self.color_row = Adw.ActionRow(title="Custom colour")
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

    def _sync_output_buttons(self):
        """Name the background on every Output button: in its label, tooltip
        and accessible name, so it reads without the colour swatch."""
        name = BG_SHORT_NAMES[BGS[self.bg_row.get_selected()][1]]
        for button, content in getattr(self, "_output_buttons", []):
            content.set_label(name)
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
        except Exception:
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
        cls = _VENDOR_CSS[device_vendor(provider, label)]
        for c in _VENDOR_CSS.values():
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

        worker = Worker(deliver, first_id=first_id)
        self.worker = worker
        self._forget_seg_model()           # a new worker holds no Segment model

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
        self._engine_switch = label
        if self._job_in_flight():
            self._toast("Engine: %s, once the current job is done." % label)
        self._replace_worker_when_idle()
        self._mark_stale()

    def _job_in_flight(self):
        """Whether a request is out to the worker, or an input is being made for one."""
        return bool(self._jobs or self._preparing)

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
        label, self._engine_switch = self._engine_switch, None
        old = self.worker
        self.seg_loaded_for = None     # the new worker holds no encoded image
        # The old worker's abandoned requests will never answer now.
        for req in self._abandoned.values():
            self._remove_temp_input(req.input)
        self._abandoned.clear()
        self._start_worker(first_id=old.next_id)
        threading.Thread(target=old.shutdown, daemon=True).start()
        self._toast("Engine: %s." % label)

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

    def _bg_model_key(self):
        """The background-removal model the Model group picks."""
        i = self.subject_row.get_selected()
        if i >= len(SUBJECTS):                      # "Custom model…"
            return self.model_row.get_selected_item().get_string()
        return SUBJECTS[i][1]

    def _describe_subject(self, key):
        if key == CUSTOM_SUBJECT:
            return "Custom model…", "Custom model…", "any model, by name"
        label = next(s[0] for s in SUBJECTS if s[1] == key)
        info = modelinfo.BG_MODELS[key]
        return label, label, modelinfo.row_subtitle(Pick.PRESET, info, self._engine_of(key),
                                                    stack=self._torch_stack,
                                                    precision=self._precision_of(key))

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
        if self.subject_row.get_selected() >= len(SUBJECTS):
            self.subject_row.set_subtitle("The model chosen below")
            self.model_row.set_subtitle(
                modelinfo.row_subtitle(Pick.MANUAL, info, self._engine_of(info.key),
                                       stack=self._torch_stack,
                                       precision=self._precision_of(info.key)))
        else:
            self.subject_row.set_subtitle(
                modelinfo.row_subtitle(Pick.PRESET, info, self._engine_of(info.key),
                                       stack=self._torch_stack,
                                       precision=self._precision_of(info.key)))
        if getattr(self, "precision_row", None) is not None:
            self._refresh_precision_subtitle()

    def _sync_color(self):
        bg = BGS[self.bg_row.get_selected()][1]
        self.color_row.set_sensitive(bg == "custom")
        self.blur_row.set_visible(bg == "blur")
        self._sync_output_buttons()
        self._on_output_changed()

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
        """Put the shown result onto the current background, with alpha matting
        as the switch says, without the model.

        One job at a time, the latest wins: one still out is abandoned, and
        its reply dropped. Waits while a Generate or a batch runs: _set_busy applies it after.
        """
        self._recomposite_timer = 0
        kept = self._kept
        _model, bg, alpha, blur = self.get_settings()
        matting = _matting_of(alpha)
        if kept is None or self.busy or (bg, blur, matting) == (kept.bg, kept.blur, kept.matting):
            return False
        self._abandon_jobs({Job.RECOMPOSITE})
        req = {"op": "recomposite", "keep_dir": kept.folder, "bg": bg, "blur": blur,
               "alpha": alpha}
        if matting is not kept.matting:
            # Matting the edges again takes seconds on a big photo.
            self.status.set_text("Refining edges with alpha matting…" if matting is Matting.ON
                                 else "Taking alpha matting off…")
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
            if matting is kept.matting:
                self.status.set_text("Changing the background…")
        self._send_job(Job.RECOMPOSITE, req, alpha=_alpha_of(bg),
                       kept=_Kept(kept.folder, bg, blur, matting, kept.animation))
        return False

    def _on_recomposited(self, req, msg):
        """Show a re-composited result; Save and its JPEG offer follow it."""
        self._recomposite_over()
        output = msg["output"]
        if self._kept is None or req.kept.folder != self._kept.folder:
            _remove_quietly(output)       # for a result that's gone since
            return
        if msg["frames"] > 1:
            self._animations.add(output)
            if not self.res_panel.view.load_file(output):
                self.res_panel.view.load_file(msg["preview"])
        else:
            self._live_results.add(output)
        self._replace_result(output)
        self._result_alpha = req.alpha
        was = self._kept
        self._kept = req.kept
        changed = []
        matting_changed = req.kept.matting is not was.matting
        if (req.kept.bg, req.kept.blur) != (was.bg, was.blur) or not matting_changed:
            changed.append("Background: %s" % BG_SHORT_NAMES.get(req.kept.bg, "Custom"))
        if matting_changed:
            changed.append("Alpha matting %s" % req.kept.matting.value)
        self.status.set_text(" · ".join(changed) + ".")
        if msg["frames"] > 1:
            self.save_btn.set_sensitive(True)
            return
        self.save_btn.set_sensitive(False)

        def decoded(loaded):
            if loaded is Loaded.SHOWN and self.result_output == output \
                    and not self._has_job(Job.OPEN):
                self.save_btn.set_sensitive(True)
        self.res_panel.view.load_file_async(output, done=decoded)

    def _recomposite_over(self):
        self.gen_cancel_btn.set_sensitive(self.busy and self._has_job(Job.SINGLE, Job.BATCH))
        self._hide_footer_progress()

    def _stop_recomposite(self):
        """Drop a pending or running background change: a new result replaces it."""
        if self._recomposite_timer:
            GLib.source_remove(self._recomposite_timer)
            self._recomposite_timer = 0
        if self._abandon_jobs({Job.RECOMPOSITE}) is Abandoned.SOME:
            self._recomposite_over()

    def _new_kept(self, bg, blur, matting, animation=None):
        """A new folder for what a Generate keeps; the result owns it once shown."""
        self._kept_made += 1
        folder = os.path.join(self.tmpdir, "kept-%d" % self._kept_made)
        return _Kept(folder, bg, blur, matting, animation)

    def _adopt_kept(self, kept):
        """The shown result was made from `kept`: the one before goes."""
        if kept is None:
            return
        if self._kept is not None and self._kept.folder != kept.folder:
            shutil.rmtree(self._kept.folder, ignore_errors=True)
        self._kept = kept
        self._schedule_recomposite()     # a change made while it generated applies now

    def _forget_kept(self):
        """The result is gone: so is what it was made from."""
        if self._kept is not None:
            shutil.rmtree(self._kept.folder, ignore_errors=True)
        self._kept = None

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
        return model, bg, self.alpha_row.get_active(), int(self.blur_row.get_value())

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

        # Single's Alpha matting, shown here too: one setting, two rows.
        self.seg_alpha_row = Adw.SwitchRow(
            title="Alpha matting",
            subtitle="Soft edges for hair and fur, in the result and what's saved. Slower")
        self.alpha_row.bind_property(
            "active", self.seg_alpha_row, "active",
            GObject.BindingFlags.BIDIRECTIONAL | GObject.BindingFlags.SYNC_CREATE)
        grp.add(self.seg_alpha_row)

        # SAM's masks come with specks around them and pinholes in them. The
        # cleanup goes by size, so it can't tell a speck from a stud, or a
        # pinhole from a buttonhole: this row turns it off (seg.Cleanup).
        self.seg_cleanup_row = Adw.SwitchRow(
            title="Clean up specks and holes",
            subtitle="Drops stray dots and fills pinholes. "
                     "Turn off to keep tiny parts and real openings.")
        self.seg_cleanup_row.set_active(True)
        grp.add(self.seg_cleanup_row)

        # The engine runs SAM too: Single's Engine choice, shown here as well and
        # kept in step, so it's found where segmenting is set up.
        self.seg_engine_row = Adw.ComboRow(
            title="Engine", model=Gtk.StringList.new([e[0] for e in ENGINES]))
        for prop, flags in (("selected", GObject.BindingFlags.BIDIRECTIONAL),
                            ("subtitle", GObject.BindingFlags.DEFAULT)):
            self.engine_row.bind_property(prop, self.seg_engine_row, prop,
                                          flags | GObject.BindingFlags.SYNC_CREATE)
        # Offered only where Single offers it: when the worker can run PyTorch.
        self.model_adv.bind_property("visible", self.seg_engine_row, "visible",
                                     GObject.BindingFlags.SYNC_CREATE)
        grp.add(self.seg_engine_row)
        grp.set_visible(False)
        self._refresh_seg_subtitles()
        return grp

    def _apply_seg_models(self):
        rungs = [m["rung"] for m in self._seg_models]
        self._syncing_seg = True
        self.seg_model_row.set_model(Gtk.StringList.new([SEG_AUTO] + rungs))
        self.seg_model_row.set_selected(0)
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
            text = modelinfo.row_subtitle(
                pick, modelinfo.SEG_MODELS.get(loaded["rung"]),
                selection.Engine(loaded.get("engine", "ort")),
                why=_seg_reason(loaded), name=loaded.get("model"),
                device=Device.GPU if loaded.get("gpu") else Device.CPU, stack=self._torch_stack)
        elif choice == SEG_AUTO:
            text = "Auto · picks by free VRAM when you segment"
        else:
            text = modelinfo.row_subtitle(Pick.MANUAL, modelinfo.SEG_MODELS.get(choice),
                                          self._seg_engine, stack=self._torch_stack)
        self.seg_model_row.set_subtitle(text)

    def _seg_detail(self):
        return SEG_DETAIL[self.seg_detail_row.get_selected()][1] or None

    def _seg_cleanup(self):
        """The fields that tell a decode or a scan to keep its specks, when the row says so."""
        return {} if self.seg_cleanup_row.get_active() else {"cleanup": False}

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
            self._jobs[rid] = _InFlight(job, **details)
        return rid

    def _has_job(self, *jobs):
        return any(req.job in jobs for req in self._jobs.values())

    def _rids(self, *jobs):
        return [rid for rid, req in self._jobs.items() if req.job in jobs]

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
            self._abandoned[rid] = self._jobs.pop(rid)
        if Job.SEG_PREVIEW in jobs and rids:
            # Once the caller is done: it may send the next preview right away.
            GLib.idle_add(self._seg_preview_settled)
        if rids and not self._jobs:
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
        if self.sidebar_pages.get_visible_child_name() == "model":
            # The width Single's and Batch's rows want, measured while they show.
            box = self.sidebar_box
            _m, natural, _b, _c = self.model_grp.measure(Gtk.Orientation.HORIZONTAL, -1)
            self._sidebar_width = natural + box.get_margin_start() + box.get_margin_end()
        self.sidebar_pages.set_visible_child_name("segment" if page == "segment" else "model")
        self.seg_grp.set_visible(seg_settings_visible(page, self._seg_support))
        # Segment's rows wrap to that width, so the sidebar doesn't jump between tabs.
        # (A max-content-width doesn't cap a natural width the window propagates.)
        fixed = page == "segment" and self._sidebar_width > 0
        self.sidebar.set_propagate_natural_width(not fixed)
        self.sidebar.set_size_request(self._sidebar_width if fixed else SIDEBAR_MIN_PX, -1)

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
        if self.stack.get_visible_child_name() != "segment" or self.get_visible_dialog():
            return False
        focus = self.get_focus()
        if focus is not None and (isinstance(focus, Gtk.Editable)
                                  or focus.get_ancestor(Gtk.Editable) is not None):
            return False
        return self.segment.escape()

    def _accel_cancel(self):
        """Esc: cancel what the current page is running. False when nothing
        runs, so the key goes on to whatever else wants it."""
        p = self.stack.get_visible_child_name()
        if p == "segment":
            # The page's own Esc, as its footer says. The old page's cancel
            # failed every find waiting for the model with "Cancelled.".
            return self.segment.escape()
        if p in ("single", "batch") and self.busy and self.gen_cancel_btn.get_sensitive():
            self._on_bg_cancel()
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

        def send(inp):
            # Segment's extracts read this input again later, so it stays until
            # the next one replaces it.
            if self._seg_input != inp:
                self._remove_temp_input(self._seg_input)
            self._seg_input = inp
            self._footer_loading()
            # Tracked as a job, so a reply that lands after we've left or
            # unloaded is dropped instead of re-marking the model as resident.
            # The masks go in our temp folder: the input can be the user's photo.
            self._send_job(Job.SEG_LOAD, {
                "op": "seg_load", "input": inp, "model": wanted[1],
                "maskdir": os.path.join(self.tmpdir, "segmasks")}, loads=wanted)

        def failed(e):
            self._seg_set_busy(False)
            self._report_failure("preparing the Segment input", e,
                                 "Could not prepare the image: %s." % plain_reason(e))
            self._seg_load_failure("Could not prepare the image: %s." % plain_reason(e))

        self._prepare_input(Prep.SEGMENT, self.seg_panel.view, send, failed)

    def _prepare_input(self, prep, view, send, failed):
        """Hand the worker a file of what `view` shows, then call send(path).

        The source file itself when the worker can read it, it is a still, and
        Generate's isn't rotated or flipped; otherwise a PNG encoded on a background
        thread. Encoding a 4K photo on the UI thread froze the window for ~3 s
        before each run.

        An encode is tracked under `prep` from its start: a new image or a
        cancel drops it, and its file, and send never runs. Each encode writes
        a file of its own, so a late one can't overwrite a newer job's input.
        """
        src = self.source_path
        # Segment's model always sees the source unrotated: its clicks, boxes
        # and masks are in unrotated pixels. An image rotated for it would send
        # clicks to the wrong pixels, or into the padding.
        transformed = prep is Prep.SINGLE and view.is_transformed()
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
        return {"op": "seg_extract", "bg": bg, "blur": blur, "output": outp,
                "input": self._seg_input, "masks": self._seg_selected_masks(),
                "matte": self.alpha_row.get_active()}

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
        if self.alpha_row.get_active() and self._abandon_jobs({Job.SEG_PREVIEW}) is Abandoned.SOME:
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
            self._toast_error("Could not save the selection: the background process "
                              "isn't running.")

    def _seg_save_file(self, src, alpha, view=None):
        """Offer the export at `src`, whose background `alpha` describes; `view`'s
        rotate/flip goes into the file."""
        view = view or self.seg_res_panel.view

        def save(target, choices):
            # The result panel's rotate/flip goes into the file, as on Single.
            transform, transformed = view.transform(), view.is_transformed()

            def render(path, png_options):
                if not transformed:
                    shutil.copyfile(src, path)
                else:
                    pb = transform_pixbuf(GdkPixbuf.Pixbuf.new_from_file(src), transform)
                    pb.savev(path, "png", *png_options)
            self._save_result(target, choices, render, formats.PNG)
        self._ask_save_path("_object", formats.save_formats(alpha), save)

    def _on_seg_cancel(self):
        if self._preparing.pop(Prep.SEGMENT, None) is not None:
            # Still preparing the image: nothing has reached the worker yet.
            self.seg_pending = None
            self._seg_load_failure("Cancelled.")
            self._seg_set_busy(False)
            self.seg_status.set_text("Cancelled.")
            return
        # A load past its download can't be stopped. It still finishes, and
        # keeps its model for the next run, but runs nothing.
        self.seg_pending = None
        self._seg_load_failure("Cancelled.")
        # Its reply (stopped, or skipped if still queued) ends the busy state.
        self._cancel_jobs(Job.SEG_LOAD, Job.SEG_RUN, Job.SEG_SAVE)   # Save: while it mattes
        self.seg_cancel_btn.set_sensitive(False)
        self.seg_status.set_text("Cancelling…")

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
        self._set_busy(True, spin=False, cancel=True)
        # Full precision is Model > Advanced's, which the Batch page doesn't own.
        rid = self._send_job(Job.BATCH, dict(req, precision=self._asked_precision().value))
        if rid < 0:
            self._set_busy(False, spin=False)
        return rid

    def cancel_batch(self):
        self._on_bg_cancel()

    def send_batch_thumb(self, req):
        return self._send_job(Job.THUMB, req)

    def send_batch_preview(self, req):
        return self._send_job(Job.BATCH_PREVIEW, req)

    def batch_model(self):
        return self._bg_model_key()

    def batch_matting(self):
        return _matting_of(self.alpha_row.get_active())

    def worker_is_up(self):
        return self._worker_state is WorkerState.UP

    def is_busy(self):
        return self.busy

    def setting(self, key):
        return self._settings.get(key)

    def remembered_folder(self, key):
        return self._remembered_folder(key)

    def remember(self, **values):
        self._remember(**values)

    def open_folder(self, path):
        self._open_folder(path)

    def toast(self, text, button="", clicked=None):
        """A toast; with `button`, clicked() runs when it's pressed. Returns the Adw.Toast."""
        toast = Adw.Toast(title=GLib.markup_escape_text(text), timeout=3)
        if button and clicked is not None:
            toast.set_button_label(button)
            toast.connect("button-clicked", lambda *_: clicked())
        self.toasts.add_toast(toast)
        return toast

    # ---------- the Segment page's host (segment_page.SegmentHost) ----------
    def send_segment(self, req):
        return self._send_job(Job.SEGMENT_PAGE, req)

    def abandon_segment(self, rids):
        for rid in rids:
            if rid in self._jobs:
                self.worker.cancel(rid)
                self._abandoned[rid] = self._jobs.pop(rid)
        if not self._jobs:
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
        """The file Segment's masks are made from: the one the model loaded, else the source."""
        if self._seg_input:
            return self._seg_input
        src = self.source_path
        if (src and formats.is_readable(src)
                and self._source_animation is formats.Animation.STILL):
            return src
        return None

    def output_settings(self):
        bg, blur = self._extract_bg()
        matting = (SegmentMatting.ON if self.alpha_row.get_active()
                   else SegmentMatting.OFF)
        return bg, blur, matting

    def output_button(self):
        return self._output_button()

    def result_view(self):
        self.segment_result = Panel(
            "Result", empty_icon="emblem-photos-symbolic",
            empty_title="Your result appears here", empty_hint="Keep objects, then Save")
        return self.segment_result

    def save_segment(self, path, background):
        self._seg_save_file(path, _alpha_of(background), self.segment_result.view)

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

    def set_matting(self, matting):
        self.alpha_row.set_active(matting is SegmentMatting.ON)

    def progress_motion(self, bar):
        """Segment's edges bar moves as the footer's does."""
        return ProgressMotion(bar)

    def seg_cleanup(self):
        return self._seg_cleanup()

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
        except Exception:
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
        the worker decodes it into a PNG to show. A WebP is adopted only once
        the worker has counted its frames: a WebP loader may decode stills only.
        """
        if not path:
            return
        self._new_open()                    # a paste still on its way is now stale
        if self._has_job(Job.OPEN):         # this open wins over one in flight
            self._abandon_jobs({Job.OPEN})
            self._release_source_actions()
        name = os.path.basename(path)
        if self.src_panel.view.load_file(path):
            if formats.format_of(path) is formats.WEBP:
                self._request_open(path, {"op": "frames", "input": path}, preview=path)
                return
            # The view decoded it already, as an animation if it is one.
            animated = self.src_panel.view.is_animated()
            self._show_source(path, path, formats.Animation.ANIMATED if animated
                              else formats.Animation.STILL)
            return
        if not formats.is_readable(path):
            _log.warning("can't open %s: not a format bg-be-gone reads", path)
            self._toast("Can't open %s: not a format bg-be-gone reads." % name)
            return
        # Typically HEIC or AVIF, which few systems have GdkPixbuf loaders for.
        _log.info("no GdkPixbuf loader decoded %s; asking the worker", path)
        self._request_open(path, {"op": "convert", "input": path,
                                  "output": os.path.join(self.tmpdir, "source.png")},
                           preview=None)

    def _request_open(self, path, req, preview):
        """Send the worker the convert or frames request that opening `path` waits on."""
        rid = self._send_job(Job.OPEN, req, source=_PendingOpen(path, preview))
        if rid == -1:
            _log.warning("can't open %s: the worker isn't running", path)
            if preview is not None:        # shown already; it just can't animate
                self._show_source(path, preview, formats.Animation.STILL)
                return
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
        """The worker's answer to the open in flight: frames, converted or error."""
        self._release_source_actions()
        name = os.path.basename(pending.path)
        if msg["type"] == "error":
            _log.warning("can't open %s: %s", pending.path, msg["message"])
            if pending.preview is not None:   # GdkPixbuf shows it, so it works as a still
                self._show_source(pending.path, pending.preview, formats.Animation.STILL)
                return
            self.status.set_text(msg["message"])
            self._toast_error(msg["message"])
            return
        preview = pending.preview or msg["output"]
        if pending.preview is None and not self.src_panel.view.load_file(preview):
            _log.warning("can't show %s, decoded by the worker to %s", pending.path, preview)
            self._toast("Can't open %s." % name)
            return
        # A multi-page TIFF or multi-image HEIC has frames too, but isn't an animation.
        if formats.can_animate(pending.path) and msg.get("frames", 1) > 1:
            animation = formats.Animation.ANIMATED
        else:
            animation = formats.Animation.STILL
        self._show_source(pending.path, preview, animation)

    def _show_source(self, path, preview, animation):
        """Adopt `path` as the source; `preview` is the file the views show."""
        self._drop_old_source_jobs()
        self.source_path = path
        self._source_animation = animation
        self.res_panel.view.clear()
        self._stop_recomposite()
        self._replace_result(None)
        self._forget_kept()
        self.save_btn.set_sensitive(False)
        self.gen_btn.set_sensitive(not self.busy)   # a batch may still be running
        if self._worker_state is not WorkerState.UP:
            self.gen_btn.set_sensitive(False)       # no worker to run it
        if animation is formats.Animation.ANIMATED:
            tail = " — animated %s, press Generate." % formats.format_of(path).name
        else:
            tail = " — press Generate."
        self.status.set_text(os.path.basename(path) + tail)
        # Mirror into the Segment page and reset its state for the new image.
        if getattr(self, "seg_panel", None) is not None:
            source = self.src_panel.view
            if source.is_animated():
                self.seg_panel.view.load_file(preview)    # its own still frame
            else:
                self.seg_panel.view.show_still(source.pixbuf)   # the same decode of `preview`
            self.segment.show_source(self.seg_panel.view.pixbuf)
            self.seg_res_panel.view.clear()
            self._seg_forget_overlays()
            self._seg_stash = {}            # the other mode's finds were for the old image
            self._remove_temp_input(self._seg_input)
            self._seg_input = None
            self.seg_loaded_for = None
            self.seg_result_output = None
            self.seg_save_btn.set_sensitive(False)
            self.seg_status.set_text(os.path.basename(path) + " — Segment.")

    def _on_save(self):
        if self._has_job(Job.OPEN):
            return
        # An animated result is the worker's file itself (all frames), saved in
        # its own format; a still result is the current pixbuf.
        result = self.result_output
        if result and formats.can_animate(result):
            fmt = formats.format_of(result)
            release = self._hold_animation(result)
            self._ask_save_path(
                "_nobg", (fmt,), lambda target, choices: self._save_result(
                    target, choices, lambda path, _: shutil.copyfile(result, path), fmt,
                    finished=release),
                dismissed=release)
            return
        # The shown result and its rotate/flip, taken at the press: the encode
        # runs later, off the UI thread, where a 4K PNG can't freeze the window.
        view = self.res_panel.view
        shown, transform = view.pixbuf, view.transform()
        if shown is None:
            return

        def render(path, png_options):
            transform_pixbuf(shown, transform).savev(path, "png", *png_options)
        self._ask_save_path("_nobg", formats.save_formats(self._result_alpha),
                            lambda target, choices: self._save_result(
                                target, choices, render, formats.PNG))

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

    def _save_result(self, target, choices, render, rendered, finished=None):
        """Write a result to `target` off the UI thread, whole or not at all.

        render(path, png_options) writes the result, in format `rendered`, to
        `path`, on a background thread. A failed or interrupted save leaves the
        old file whole:

        - in the target's format: render writes a temp file beside the target,
          which replaces it once complete.
        - in another format: render stages a copy, and the worker re-encodes it
          into a temp file beside the target (see _save_via_worker). Pillow
          encodes WebP and JPEG on every platform; GdkPixbuf needs a loader for WebP.
        """
        direct = rendered is target.format

        def work():
            if direct:
                part = _part_beside(target)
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
                self._report_save_failure(target, result)
            elif isinstance(result, Exception):
                self._after_save(SaveOutcome.FAILED)
                raise result                 # a bug, not a save failure
            elif direct:
                self._report_saved(target, choices)
            else:
                self._save_via_worker(result, target, choices, staging=result)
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
        self._toast(_saved_notice(target, choices))
        self._remember(save_folder=os.path.dirname(target.path))
        self._after_save(SaveOutcome.WRITTEN)

    def _report_save_failure(self, target, exc):
        self._report_failure("saving " + target.path, exc, "Could not save %s: %s." % (
            os.path.basename(target.path), plain_reason(exc)))
        self._after_save(SaveOutcome.FAILED)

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

    def _save_via_worker(self, src, target, choices, staging):
        """Have the worker re-encode `src` as `target`; `staging` is ours to delete.

        The worker writes a temp file beside the target, which replaces the
        target once the worker says it's done, so a failed encode leaves the
        old file whole.
        """
        try:
            part = _part_beside(target)
        except OSError as e:
            _remove_quietly(staging)
            self._report_save_failure(target, e)
            return
        rid = self._send_job(Job.SAVE, {"op": "convert", "input": src, "output": part},
                             save=_PendingSave(target, choices, staging, part))
        if rid == -1:
            _remove_quietly(staging)
            _remove_quietly(part)
            self._toast_error("Could not save %s: the background process isn't running."
                              % os.path.basename(target.path))
            self._after_save(SaveOutcome.FAILED)

    def _on_save_reply(self, pending, msg):
        _remove_quietly(pending.staging)
        if msg["type"] == "error":
            _remove_quietly(pending.part)
            _log.warning("saving %s failed: %s", pending.target.path, msg["message"])
            self._toast_error("Could not save %s: %s" % (
                os.path.basename(pending.target.path), msg["message"]))
            self._after_save(SaveOutcome.FAILED)
            return
        try:
            os.replace(pending.part, pending.target.path)
        except OSError as e:
            _remove_quietly(pending.part)
            self._report_save_failure(pending.target, e)
            return
        self._report_saved(pending.target, pending.choices)

    # ---------- actions ----------
    def _set_busy(self, busy, spin=True, cancel=False):
        self.busy = busy
        self.gen_btn.set_sensitive(not busy and self.src_panel.view.has_image()
                                   and self._worker_state is WorkerState.UP)
        self.gen_cancel_btn.set_sensitive(busy and cancel)
        self.batch.offer_cancel(Cancel.OFFERED if busy and cancel else Cancel.NOT_OFFERED)
        if spin:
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
        model, bg, alpha, blur = self.get_settings()
        if self._source_animation is formats.Animation.ANIMATED:
            self._generate_animation(model, bg, alpha, blur)
            return
        out = os.path.join(self.tmpdir, "result.png")
        self._set_busy(True, cancel=True)
        self.src_panel.view.set_scanning(True)      # scan shimmer over the source
        self.status.set_text("Generating…")

        kept = self._new_kept(bg, blur, _matting_of(alpha))

        def send(inp):
            # The input is deleted once the job ends, if we encoded it.
            self._send_job(Job.SINGLE, {
                "op": "single", "input": inp, "output": out,
                "model": model, "alpha": alpha, "bg": bg, "blur": blur,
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

    def _generate_animation(self, model, bg, alpha, blur):
        # Same options as a still; the worker processes each frame and reports
        # per-frame progress. Pass the current rotate/flip so it bakes in like a
        # still would; process the original file (all frames) not the preview.
        # The result keeps the source's format: a WebP keeps soft alpha edges.
        fmt = formats.format_of(self.source_path)
        # A file of its own: a save of the previous animation may still read
        # that one (see _hold_animation).
        self._animations_made += 1
        out = os.path.join(self.tmpdir, "result-%d%s" % (self._animations_made, fmt.suffix))
        v = self.src_panel.view
        self._set_busy(True, cancel=True)
        self.src_panel.view.set_scanning(True)
        self.status.set_text("Removing background from %s…" % fmt.name)
        source = {"input": self.source_path, "rot": v.rot, "fh": v.fh, "fv": v.fv,
                  "suffix": fmt.suffix}
        kept = self._new_kept(bg, blur, _matting_of(alpha), animation=source)
        self._send_job(Job.SINGLE, {
            "op": "gif", "input": self.source_path, "output": out,
            "model": model, "alpha": alpha, "bg": bg, "blur": blur,
            "precision": self._asked_precision().value,
            "rot": v.rot, "fh": v.fh, "fv": v.fv, "keep_dir": kept.folder},
            alpha=_alpha_of(bg), kept=kept)

    def _on_bg_cancel(self):
        if self._has_job(Job.RECOMPOSITE):
            self._cancel_jobs(Job.RECOMPOSITE)
            self.gen_cancel_btn.set_sensitive(False)
        if not self.busy:
            return
        if self._preparing.pop(Prep.SINGLE, None) is not None:
            # Still preparing the image: nothing has reached the worker yet.
            self._set_busy(False)
            self.status.set_text("Cancelled.")
            return
        # Its reply (stopped, or skipped if still queued) ends the busy state.
        self._cancel_jobs(Job.SINGLE, Job.BATCH)
        self.gen_cancel_btn.set_sensitive(False)
        self.batch.offer_cancel(Cancel.NOT_OFFERED)
        self.status.set_text("Cancelling…")
        if self.stack.get_visible_child_name() == "batch":
            self.batch_status.set_text("Cancelling…")

    # ---------- worker replies ----------
    def _on_worker_message(self, msg):
        t = msg.get("type")
        rid = msg.get("id")
        if t in _JOB_REPLIES and rid in self._abandoned:
            # Given up on: its replies, success or error, touch nothing. Once
            # it ends, the worker is done with any input of ours it read.
            if t in _JOB_ENDS:
                gone = self._abandoned.pop(rid)
                self._remove_temp_input(gone.input)
                self._drop_kept(gone.kept)
            if t == "recomposited":
                # Written for nothing: a newer change replaced it.
                for written in {msg["output"], msg.get("preview") or msg["output"]}:
                    _remove_quietly(written)
            return False
        if t in _JOB_ENDS:
            req = self._jobs.pop(rid, None)
            if req is not None:
                self._remove_temp_input(req.input)
                if t not in _KEPT_ADOPTED:
                    self._drop_kept(req.kept)
                # An Engine change waits for every job; after this reply is handled.
                GLib.idle_add(self._replace_worker_when_idle)
        else:
            req = self._jobs.get(rid)
        job = req.job if req is not None else None
        if job is Job.BATCH and t in _JOB_ENDS and self._quit is Quit.AFTER_BATCH:
            GLib.idle_add(self._finish_quit)   # once this last reply is handled
        if msg.get("device"):           # a finished job: where it actually ran
            self._set_device(msg["device"]["provider"], msg["device"]["label"])
        if job is Job.OPEN:
            self._on_open_reply(req.source, msg)
            return False
        if job is Job.SAVE:
            self._on_save_reply(req.save, msg)
            return False
        if job is Job.THUMB:
            self.batch.on_thumb_reply(rid, msg)
            return False
        if job is Job.BATCH_PREVIEW:
            self.batch.preview.on_reply(rid, msg)
            return False
        if job is Job.SEGMENT_PAGE:
            self.segment.on_reply(rid, msg)
            return False
        if t == "worker_exited":
            self._show_worker_down("The background process stopped (exit code %s)."
                                   % _exit_code_text(msg["code"]))
        elif t == "ready":
            self.worker.started()
            if self._worker_state is WorkerState.DOWN:
                self._show_worker_up()      # whatever started it, a worker is up
            self._offer_engines(msg.get("engines") or ["ort"], msg.get("settings"))
            engine = selection.Engine(msg.get("engine", "ort"))
            self._half = HalfPrecision.USABLE          # a new worker tries fp16 again
            self._set_bg_engine(engine)
            self._set_seg_engine(engine)
            self._engine_report = EngineReport(selection.Engine.AUTO, engine,
                                               msg.get("engine_why"))
            self._sync_engine_subtitle()
            provs = msg.get("providers") or []
            if provs:
                # Installed is not proven: the first run says where it really ran.
                self._set_device(provs[0],
                                 PROVIDER_LABELS.get(provs[0], provs[0]) + " · not used yet")
            seg_available = bool(msg.get("seg"))
            self._seg_support = SegSupport.AVAILABLE if seg_available else SegSupport.MISSING
            self._seg_models = msg.get("seg_models") or []
            self._apply_seg_models()
            self.seg_page.set_property("visible", seg_available)
            if not msg.get("bgremove", True):
                # Segmentation-only build: focus the Segment page.
                self.single_page.set_property("visible", False)
                self.batch_page.set_property("visible", False)
                if seg_available:
                    self.stack.set_visible_child_name("segment")
            self._sync_sidebar_page()
            self.batch.worker_ready()
            if SELFTEST:
                _finish_selftest(self, {"ok": True, "ready": msg})
        elif t == "loading":
            self._footer_loading()
            if job is Job.BATCH:
                self.batch_status.set_text("Loading model %s…" % msg["model"])
            else:
                self.status.set_text(
                    "Loading %s… (the first run is slower)" % msg["model"])
        elif t == "engine_started":
            self._on_engine_started(msg)
        elif t == "precision":
            self._on_half_off(msg)
        elif t == "notice":
            # Stays: it explains a slow run, or why files were left out.
            self.toasts.add_toast(Adw.Toast(title=msg["message"], timeout=0))
        elif t == "device":
            if msg.get("model") in modelinfo.BG_MODELS and msg.get("engine"):
                # No precision on ONNX Runtime's: it runs fp32.
                self._note_engine_used(msg["model"], selection.Engine(msg["engine"]),
                                       Precision(msg.get("precision", Precision.FULL.value)))
            self._set_device(msg["provider"], msg["label"])
            if msg.get("gpu") and not self._gpu_notified:
                self._gpu_notified = True
                self._toast("%s ready — the first run optimises GPU kernels and "
                            "is slower; later runs are fast." % msg["label"])
        elif t == "done_single":
            self._replace_result(msg["output"])
            self._result_alpha = req.alpha
            self._adopt_kept(req.kept)
            # Save waits for the decode: until then the panel shows the old result.
            self.save_btn.set_sensitive(False)
            output = msg["output"]

            def decoded(loaded):
                if loaded is not Loaded.SHOWN or self.result_output != output:
                    return            # failed, or a newer result replaced it
                if self._has_job(Job.OPEN):
                    return            # a new image is on its way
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
            self.status.set_text("Cancelled: the result keeps its last background.")
        elif t == "canceled":
            self._set_busy(False, spin=(msg.get("scope") != "batch"))
            if msg.get("scope") == "batch":
                self.batch.on_canceled(msg)
                self.batch_status.set_text(
                    # No count when it stopped before the first file, say in a download.
                    "Cancelled after %d / %d." % (msg["done"], msg["total"])
                    if "total" in msg else "Cancelled.")
            else:
                self.status.set_text("Cancelled.")
        elif t == "progress":
            total = max(msg["total"], 1)
            self._footer_progress(msg["done"], total)
            if msg.get("name"):
                self.batch_status.set_text("Processing " + msg["name"])
        elif t == "batch_file":
            self.batch.on_file(msg)
        elif t == "done_batch":
            self._set_busy(False, spin=False)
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
                self._seg_load_failure("Cancelled.")
            # The model stays loaded, so the next run starts at once; leaving
            # the page is what frees it.
            self._seg_set_busy(False)
            self.seg_status.set_text("Cancelled.")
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
            self._set_busy(False, spin=False)
            self.batch.on_failed()
        elif job is Job.SINGLE:
            self.status.set_text(text)
            self._set_busy(False)
        elif job is Job.RECOMPOSITE:
            # The shown result keeps its last background, e.g. when an
            # animation's source changed on disk since it was generated.
            self.status.set_text(text)
            self._recomposite_over()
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
             "Output transparent, blurred, or a solid colour."),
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
        lost = list(self._jobs.values()) + list(self._abandoned.values())
        self._jobs.clear()
        self._abandoned.clear()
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
        self._settings_writer.close()      # the changes still waiting, written now
        self.worker.shutdown()
        shutil.rmtree(self.tmpdir, ignore_errors=True)


class App(Adw.Application):
    def __init__(self):
        flags = Gio.ApplicationFlags.HANDLES_OPEN
        if SELFTEST:
            # A self-test never registers with, or hands off to, another instance.
            flags |= Gio.ApplicationFlags.NON_UNIQUE
        super().__init__(application_id=INSTANCE_ID, flags=flags)
        automation.add_option(self)    # --automation-port: for tools/uidrive.py only
        self._automation_port = None
        self._pending_open = None
        self.opened = None             # the last file handed in to open; the self-test reports it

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
        win = Window(self)
        if self._pending_open:
            win._load_source(self._pending_open)
            self._pending_open = None
        win.present()
        plat.frontend_window(win)
        if self._automation_port is not None:
            automation.serve(win, self._automation_port)
        if SELFTEST:
            if not win.worker.ok:
                _finish_selftest(win, {"ok": False, "error": win.worker.error})
            else:
                GLib.timeout_add_seconds(_SELFTEST_TIMEOUT_S, _finish_selftest, win,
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
        about = Adw.AboutDialog(
            application_name="bg-be-gone",
            application_icon="io.github.cristeigabriela.BgBeGone",
            developer_name="bg-be-gone",
            version=APP_VERSION,
            comments="Local image background remover (BiRefNet / rembg) and "
                     "object segmentation (Segment Anything / SAM 2.1).",
            license_type=Gtk.License.MIT_X11,
            website="https://github.com/cristeigabriela/bg-be-gone")
        about.present(self.get_active_window())


def main():
    # On Windows the log sits in the app's own data folder, which the first
    # start has to make; GLib's cache folder on Linux already exists.
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    # Shares the worker's log file, so one file tells the whole story.
    logging.basicConfig(filename=LOG, level=logging.INFO,
                        format="%(asctime)s frontend %(levelname)s: %(message)s")
    app = App()
    status = app.run(sys.argv)
    if app.get_is_remote():
        plat.frontend_handed_off()
    return status


if __name__ == "__main__":
    sys.exit(main())
