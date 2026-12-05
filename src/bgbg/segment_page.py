"""The Segment page: one canvas, one Objects list, and Result.

The window (app.py) owns the worker and every request sent to it; this page
reaches it only through SegmentHost. What each input does is decided in
segment_binding, so the canvas and the list run the very same actions.

Top to bottom: a banner only for "Model work paused · Resume"; the action
bar, which crossfades to Edit shape's tools, Combine's bar or a new
object's Discard and Keep; then the
Objects list beside Source, and Result. In a narrow window the list slides
over Source, and narrower still Source and Result become a switcher.

Model work has one owner per kind:
  - finds and Find all: segment_jobs.SegmentJobs, through the binding
  - Result, Save and a cut's hatch: segment_controller.Renders (seg_render)
  - Edge quality: segment_matte.LiveMatting, one seg_matte at a time on Soft,
    and on Refined and Finest a refined render after the provisional one
  - Edit shape's decodes: segment_work's requests
"""
from __future__ import annotations

import logging
import os
import shutil
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

from gi.repository import Adw, Gdk, GdkPixbuf, Gio, GLib, GObject, Graphene, Gtk, Pango

import keycaps
import menus
import offmain
import segment_paint as paint
import edgequality
import segment_words as words
import tempfiles
from edgequality import EdgeQuality, EdgesDevice, Kernels, Phase, Unrefined, at
from keycaps import KeyLabel
from keys import cap
from edgesbutton import (
    COMPARE_KEY,
    EDGES_TIP,
    GPU_SUPPORT,
    ActionSlot,
    EdgesButton,
    GpuLink,
    Offer,
    Slot,
    SlotText,
    Width,
)
from segment_binding import (
    ApplyAnswer,
    AskApply,
    Escape,
    Held,
    Hover,
    Mark,
    Marker,
    OffScreenNotice,
    Question,
    SegmentBinding,
    Switch,
    Tool,
    Undo,
    replayed_strokes,
    strokes_on,
)
from segment_brush import SnapJob, Snaps
from segment_canvas import BoxDecode, Hand, PartTag, Scene, SegmentCanvas, SplitWork
from segment_controller import (
    CutTarget,
    Output,
    Purpose,
    RenderChange,
    Rendered,
    Renders,
    RenderTicket,
    SegmentSession,
)
from segment_document import (
    OPAQUE,
    WHOLE_PHOTO,
    AcceptedEdge,
    Alpha,
    Bounds,
    Document,
    Eye,
    Loss,
    Row,
    Shape,
    preload,
)
from segment_geometry import HitMask
from segment_partition import through_partition
from segment_hints import (
    CHANGED_BUTTON,
    CHANGED_TOAST,
    SETTINGS_KEY,
    STRIP_TEXT,
    Teaching,
)
from segment_history import EditRequest, Outcome, Status
from segment_jobs import NO_WORKER, draft_request
import segment_edges
from segment_matte import (
    Asked,
    Canceled,
    Edges,
    EdgesArtifact,
    EdgesJob,
    EdgesKey,
    Failed,
    LiveMatting,
    MatteAsset,
    MatteJob,
    MattePlan,
    MatteWorkerError,
    Progress,
    RefinedRow,
    RefineState,
    ResultRevision,
    SaveReady,
    SaveWaiting,
    Stage,
    Wait,
)
from segment_recipe import AssetStore, compile_intent, compile_recipe
from segment_splitting import OnAnswer, SplitAnswer, SplitRequest, read_answer
from segment_rows import (
    CutState,
    EdgeState,
    Kind,
    ListRow,
    Look,
    Origin,
    inside,
    origin,
    path_to,
    project,
)
from segment_work import (
    edit_request,
    record_of,
)
from viewer import Compare, load_texture_async

_log = logging.getLogger("bgbg")

LIST_PX = 280
"""The Objects panel's width, docked or over the canvas: fixed, as a layers panel's is."""

MIN_PANE_PX = 350
"""The least width Source and Result each keep while the panel docks beside them.

Result's title-and-tools row fits in it whole, so her 1460 px window docks the panel
rather than floating it over Result's tools.
"""

# The spec's ~1000 px and ~700 px are window widths. These are the page's own:
# the window's settings sidebar sits beside it.
OVERLAY_BELOW_PX = LIST_PX + 2 * MIN_PANE_PX + 40
"""Narrower than this, the panel slides in over Result from the right instead of docking.

The panel, both panes at their least, and the gaps between. It starts closed there
(_show_list), so it covers Result's tools only when asked for.
"""
SWITCHER_BELOW_PX = 580
"""Narrower than this, Source and Result become a switcher."""

# Result's header is one row at every width: narrower, it folds more (Tier). Each is
# the least width of Result's column that holds the tier before it whole, measured from
# the built header with the widest level, slot action and background name (567, 386,
# 349 and 270 px), with a few pixels to spare, and pinned by
# tests/test_segment_layout_gtk.py.
TIER_FOLD_BELOW_PX = 576
"""Narrower than this, rotate and flip fold into one menu, and the slot shows only icons."""
TIER_NARROW_BELOW_PX = 396
"""Narrower than this, the Edges button drops its "Edges:"."""
TIER_ICONS_BELOW_PX = 356
"""Narrower than this, Background shows only its icon."""
RESULT_MIN_PX = 280
"""The least width of Result's column: its header at the narrowest tier, whole. The
divider stops there, so dragging it never pushes the header out of view."""

RENDER_DELAY_MS = 150
"""Result follows a change once the changes rest this long."""

DRAFT_DELAY_MS = 150
"""A find draft's decode goes out once it rests this long after its last change."""

NOTE_MS = 4000
"""How long "Nothing found here · try a box" stays at its click."""

TEACHING_SAVE_MS = 1500

THUMB_PX = 28

EYE_SLOT_PX = 28
"""The eye button's width: a cut's mark takes the same slot, so cut rows line up."""

ROW_START_PX = 6 + 8
"""Libadwaita's `.navigation-sidebar > row` margin and padding, before the eye."""

ROW_GAP_PX = 2
"""Between the eye and the rest of the row."""

THUMB_GAP_PX = 8
"""Between the thumbnail and the name."""

EXPANDER_PX = 20
"""A tree row's arrow and its margin, as Adwaita draws it (measured with the UI driver)."""


class Branches(Enum):
    """Whether any row in the Objects list has rows inside it."""

    NONE = "none"
    SOME = "some"


def list_text_inset(branches: Branches) -> int:
    """Where a row's name starts. The pane's title and hint line up with it."""
    arrow = EXPANDER_PX if branches is Branches.SOME else 0
    return ROW_START_PX + EYE_SLOT_PX + ROW_GAP_PX + arrow + THUMB_PX + THUMB_GAP_PX


LIST_HINT = "Click an object, or drag a box around it, to add it here"
"""Under Whole photo while it's the only row."""

PAGE_MARGIN_PX = 10
"""Around the page's bars and Source and Result; the Objects panel reaches the page's right
and bottom edges."""

HEADER_INSET_PX = 3
"""The header ⋮'s gap to the panel's right edge: as its gap above and below, in 34 px."""

QUIET_ORIGINS = (Origin.FOUND, Origin.CLICK, Origin.BOX)
"""Where an object came from, when that's all its second line would say: no second line."""

STRIP_SIDE_PX = 12
"""The least gap between the hint pill and the edges of the part of Source in view."""

PAUSED_OPACITY = 0.55
"""A paused cut's row is dimmed, besides its "Paused · Dog hidden" subtitle."""

# The replies that end one of the page's requests.
_ENDS = {"seg_mask", "seg_found", "seg_objects", "seg_rendered", "seg_effect", "seg_matte",
         "seg_snap", "seg_edges", "seg_edges_check", "seg_colors", "edge_ask_cpu",
         "seg_split", "seg_canceled", "error"}

BLUR_BACKGROUND = "blur"
"""seg_render's "bg" for the photo itself, blurred (background.py)."""

# What a brush tool's tooltip adds after its key: the modifiers that change it.
_BRUSH_KEYS = {
    Tool.PAINT_IN: " · {Ctrl} paints out · {Shift} paints the whole disc",
    Tool.PAINT_OUT: " · {Shift} paints the whole disc",
}

THINNED_HATCH = 120
"""A soft edge a cut only thins hatches this opaque; a pixel it removes, fully."""

# A hatch tile's bytes, one segment_document.Loss a pixel, as alpha.
_HATCH_ALPHA = bytes({Loss.THINNED.value: THINNED_HATCH, Loss.REMOVED.value: OPAQUE}.get(byte, 0)
                     for byte in range(256))

ESC_STOPS = "{Esc} stops"
"""What Esc does while a refine runs, or Soft's edges finish, and nothing comes before it."""

REFINE_TIP = "Refine its edge with ViTMatte · {R}"
"""The Edit bar's Refine edge, where ViTMatte can run."""

SAVE_TIP = "Save what Result shows · {Ctrl+S}"
"""Save's tooltip whenever nothing makes it wait; a wait's reason takes its place."""

REFINE_SHARE = 0.7
"""How much of the Edges button's bar a refine's tiles fill; its colors fill the rest.

Measured on hair-woman at Refined (the committee's explorer): tiles 10.8 s,
colors 4.8 s after them."""

# Waits that Result's header shows already, so Save doesn't say them again.
_EDGES_WAITS = (Wait.FINISHING_EDGES, Wait.FINISHING_COLORS, Wait.EDGES_PAUSED,
                Wait.EDGES_FAILED)
# On Refined and Finest, Save asks about these instead of waiting (_ask_save), as each says.
_SAVE_WHY = {Wait.FINISHING_EDGES: Unrefined.RUNNING, Wait.EDGES_PAUSED: Unrefined.STOPPED,
             Wait.EDGES_FAILED: Unrefined.FAILED, Wait.OUT_OF_DATE: Unrefined.OUT_OF_DATE}
_REFINE_WAITS = tuple(_SAVE_WHY)
# A refine on screen whose Save waits only on these: a "Save when refined" keeps waiting.
_SAVE_ON_THE_WAY = (Wait.FINISHING_COLORS, Wait.UPDATING)


class _SaveWhen(Enum):
    """A "Save when refined" that waits on no refine's key."""

    # Before its refine is sent: it binds to the next one.
    NEXT = "next"
    # Its refine is on screen: Save goes through once it's ready, the colors in too.
    SHOWN = "shown"

# Check answers kept: Undo and Redo back onto a state need no new check.
_CHECKS_KEPT = 32

BADGE_GAP_PX = 16
"""The badge's distance from the pointer, so it never covers the pixel aimed at."""

EDGE_PX = 4
"""The least room an overlay on Source keeps from the canvas's edges."""

CHIP_GAP_PX = 14
"""A marker's label sits this far beside its numbered disc."""


def badge_start(x: float, width: float, room: float) -> int:
    """The badge's left edge for a pointer at ``x``: centered under the pointer.

    ``width`` is the badge's own, without the margins that place it, and
    ``room`` the canvas's. Near an edge it stops at the edge instead of
    spilling out, and slides back under the pointer as it moves away.
    """
    start = x - width / 2
    return int(max(EDGE_PX, min(start, room - EDGE_PX - width)))

# Show overlapping objects after: label, setting value, milliseconds (-1 never).
PEEK_DELAYS = (("Quick", "quick", 800), ("Normal", "normal", 1600),
               ("Relaxed", "relaxed", 2600), ("Never", "never", -1))
POINTER_LABELS = (("Auto", words.Labels.AUTO), ("Always full", words.Labels.ALWAYS_FULL))

CSS = """
.seg-row-hot { background: alpha(@accent_bg_color, 0.18); border-radius: 6px; }
.seg-strip { background: alpha(black, 0.72); color: white; border-radius: 999px;
             padding: 4px 6px 4px 14px; }
.seg-chip { background: alpha(black, 0.78); color: white; border-radius: 999px;
            padding: 2px 4px 2px 10px; font-size: 0.86em; }
.seg-badge { background: alpha(black, 0.78); color: white; border-radius: 12px;
             padding: 4px 11px; font-size: 0.86em;
             box-shadow: 0 3px 10px alpha(black, 0.35); }
.seg-badge .hint { opacity: 0.72; font-size: 0.92em; }
/* The panel's top bar: as tall as Source's and Result's title rows. Its ⋮ button is
   28 px, with the same 3 px gap above, below and to the panel's right edge. */
.seg-objects-header { min-height: 34px; padding: 0; }
.seg-objects-header > menubutton > button { min-width: 28px; min-height: 28px; padding: 0; }
/* One height for every row, one line or two, as a layers panel keeps its grid. */
listview.navigation-sidebar.seg-objects > row { min-height: 40px; }
/* The eye: a flat icon button inside the row's start, no wider than its icon needs. */
button.seg-eye { min-width: 28px; min-height: 28px; padding: 0; }
/* Thumbnails: rounded square tiles with a faint frame, so a pale crop keeps its edge. */
image.seg-thumb { border-radius: 5px; background: alpha(currentColor, 0.06);
                  outline: 1px solid alpha(currentColor, 0.14); outline-offset: -1px; }
/* A refine's progress: a thin bar along the Edges button's bottom edge, as wide as the
   button, never wider (Adwaita's trough wants 150 px). */
progressbar.edges-button-bar.horizontal > trough { min-width: 0; min-height: 3px; }
progressbar.edges-button-bar.horizontal > trough > progress { min-height: 3px; }
progressbar.edges-button-bar { margin: 0 2px; }
.seg-glyph { font-weight: 700; min-width: 16px; }
"""


class SegmentHost(Protocol):
    """What the page needs from the window; app.Window provides it."""

    tmpdir: str

    def send_segment(self, request: dict[str, Any]) -> int:
        """Send a request whose replies go to SegmentPage.on_reply; its id, or -1."""

    def abandon_segment(self, rids: Sequence[int]) -> None:
        """Stop these requests; their late replies are dropped."""

    def cancel_segment(self, rid: int) -> None:
        """Ask the worker to stop request ``rid``; its last reply still comes."""

    def ensure_seg_loaded(self, ready: Callable[[], None],
                          failed: Callable[[str], None]) -> None:
        """Load SAM for the open image, then ready(); failed(why) if it can't."""

    def segment_input(self) -> str | None:
        """The open image's one input file: SAM, seg_render, edges and strokes all read it.

        None until the window has written it; then it calls input_ready().
        """

    def output_settings(self) -> tuple[str, int, EdgeQuality]:
        """(background, blur strength, Edge quality) for Result and Save."""

    def output_button(self) -> Gtk.Widget: ...

    def set_output_label(self, button: Gtk.Widget, shown: OutputLabel) -> None:
        """Show an Output button's background name beside its icon, or only the icon."""

    def progress_motion(self, bar: Gtk.ProgressBar) -> Any:
        """The window's motion for a progress bar: eased steps, sheen and fade."""

    def result_view(self) -> Any:
        """A Result panel: .box to show, .view an ImageView, .add_tool(widget), and
        .fold_orientation(Fold) for its rotate and flip."""

    def save_segment(self, path: str, background: str) -> None:
        """Offer the rendered result at ``path`` in the Save dialog."""

    def seg_detail(self) -> int | None:
        """Find all's points per side, or None for the worker's default."""

    def setting(self, key: str) -> Any: ...

    def vitmatte_unavailable(self) -> str | None:
        """Why ViTMatte can't run in this worker (no PyTorch), or None when it can."""

    def gpu_support(self) -> GpuLink:
        """Whether "Needs PyTorch" leads to GPU support, as the Edges popover's does."""

    def open_gpu_support(self) -> None:
        """Show GPU support, where PyTorch is added (win.gpu-support)."""

    def remember(self, **values: Any) -> None: ...

    def save_failed(self, heading: str, reason: str, retry: Callable[[], None]) -> None:
        """Say a save failed, in a dialog with Try again, which runs ``retry``, and the log."""

    def toast(self, text: str, button: str = "",
              clicked: Callable[[], None] | None = None, timeout: int = 3) -> Any:
        """Show a toast; with ``button``, clicked() runs on it. Returns the Adw.Toast.
        ``timeout`` in seconds; 0 keeps it until it's dismissed."""

    def edges_toast(self, level: EdgeQuality, text: str, button: str,
                    clicked: Callable[[], None], timeout: int) -> Any:
        """The toast about the refine to ``level``, in place of the one before (its Undo
        is stale). None when the refine is an Undo's, which gets no toast."""

    def open_help(self) -> None: ...

    def set_footer_extra(self, widget: Gtk.Widget | None) -> None:
        """Put ``widget`` in the window footer beside the status, or take it out."""

    def set_edge_quality(self, quality: EdgeQuality) -> None:
        """Set the window's Edge quality to ``quality``: every Edges button follows."""

    def refined_in(self, quality: EdgeQuality, seconds: float) -> None:
        """A refine at ``quality`` took ``seconds``: its cost line says so from now."""

    def seg_cleanup(self) -> Mapping[str, Any]:
        """The fields every find, scan and decode carries for Clean up specks and holes
        and for Smooth edges."""


class Image(Enum):
    """Whether the page has an image open."""

    NONE = "none"
    OPEN = "open"

    def progress(self, done: int, total: int) -> None:
        """Show Find all's progress in the window footer's bar, which moves as the old page's."""

    def progress_done(self) -> None:
        """Fade the footer's progress bar out."""


class Visibility(Enum):
    """Whether the Segment page is the one shown."""

    SHOWN = "shown"
    HIDDEN = "hidden"


class Said(Enum):
    """Where the page says why Save waits."""

    BESIDE_SAVE = "beside save"
    # Result's header says it already; Save keeps it as its tooltip.
    IN_RESULT = "in result"


class _Load(Enum):
    """Whether the page waits for the model to load."""

    IDLE = "idle"
    LOADING = "loading"


class _Footer(Enum):
    """Whether the window footer's progress bar shows this page's Find all."""

    IDLE = "idle"
    PROGRESS = "progress"


class _Input(Enum):
    """Whether Result waits for the input file, which the window writes as an image opens."""

    READY = "ready"
    WAITING = "waiting"


class _Rebuild(Enum):
    """Whether the list's model is being replaced, when rows going away collapse."""

    IDLE = "idle"
    RUNNING = "running"


class Fold(Enum):
    """How a Result panel shows rotate and flip."""

    BUTTONS = "buttons"  # four buttons
    MENU = "menu"  # one Orientation menu: a narrow header


class OutputLabel(Enum):
    """Whether an Output button names the background beside its icon."""

    SHOWN = "shown"
    HIDDEN = "hidden"  # the icon only, its name in the tooltip: a narrow header


class Tier(Enum):
    """How much Result's one-row header folds, by Result's own width (TIER_*_BELOW_PX).
    Each tier keeps the folds of the ones before it."""

    # Everything at full size.
    FULL = "full"
    # Rotate and flip in one menu; the action slot shows only its icon.
    FOLDED = "folded"
    # And the Edges button says only the level.
    NARROW = "narrow"
    # And Background shows only its icon.
    ICONS = "icons"


class _Width(Enum):
    WIDE = "wide"
    NARROW = "narrow"


class _Branch(Enum):
    EXPANDED = "expanded"
    COLLAPSED = "collapsed"


class _Kind(Enum):
    """What one of the page's worker requests is for."""

    EDIT = "edit"
    DRAFT = "draft"
    RENDER = "render"
    HATCH = "hatch"
    MATTE = "matte"
    SNAP = "snap"
    # Refined and Finest: a refine of some rows (seg_edges), on the worker's edges lane.
    EDGES = "edges"
    # A check of the shown refines' keys (seg_edges "check"): which are out of date.
    CHECK = "check"
    # A refined Result's colors (seg_colors), on the worker's colors lane.
    COLORS = "colors"
    # Compare's picture: Result at Off, when no render shown had it.
    COMPARE = "compare"
    # Split mode's parts (seg_split): one revision of its marks and drags.
    SPLIT = "split"


class _Bar(Enum):
    """What the Edges button's bar shows."""

    HIDDEN = "hidden"
    PULSE = "pulse"  # working, with no count yet
    FRACTION = "fraction"


# Refined's and Finest's states that show the model's edges and offer Refine again,
# and how the footer says each.
_UNREFINED = {Edges.PAUSED: Unrefined.STOPPED, Edges.FAILED: Unrefined.FAILED,
              Edges.OUT_OF_DATE: Unrefined.OUT_OF_DATE}


@dataclass(frozen=True)
class _DraftDecode:
    """A find draft's decode waiting for SAM to load: the draft's revision it was for."""

    revision: int


@dataclass(frozen=True)
class _Job:
    kind: _Kind
    key: object = None


class _Reads(Enum):
    """Which brush strokes a refine's key reads of a row whose refine shows."""

    # A check: the strokes its refine read (its k); later ones paint on top of it.
    AS_SHOWN = "as shown"
    # A refine: the rows it refines read every stroke, folding in those painted on top.
    FOLD_IN = "fold in"


@dataclass(frozen=True)
class _SourceEdge:
    """A refined object as Source shows it: its fill (the refined edge after its cuts), its
    outline and ants (that at HALF), and where a click hits it (its edge at HALF before its
    cuts: a cut's pixels stay the base's to click, as the document's hard masks say)."""

    fill: Alpha
    outline: HitMask
    hit: HitMask


@dataclass(frozen=True)
class _Fresh:
    """A refine a worker reply just gave the document, not shown yet: the level it started
    from (its toast's Undo), and the renders already out then, which don't show it."""

    edges: EdgesArtifact
    level: RefineState | None
    before_it: frozenset[RenderTicket]


class _Item(GObject.Object):
    """One Objects list row, as the list model holds it; ``row`` changes, the item stays."""

    __gtype_name__ = "BgbgSegmentRowItem"
    revision = GObject.Property(type=int, default=0)

    def __init__(self, row: ListRow) -> None:
        super().__init__()
        self.row = row


class _Session(SegmentSession):
    """SegmentSession whose geometry is worked out away from the GTK thread.

    The pointer keeps the last prepared document until the newest is ready.
    """

    def __init__(self, document: Document, ready: Callable[[], None]) -> None:
        self._ready = ready
        self._published = 0
        super().__init__(document)

    def publish(self) -> None:
        document = self.history.document
        self._published += 1
        published = self._published

        def done(result: object) -> None:
            if isinstance(result, Exception):
                _log.error("working out Segment's geometry failed", exc_info=result)
                return
            if published == self._published:
                self.pointer.doc = document
                self._ready()

        offmain.run(document.prepare, done)


def _structure(rows: Sequence[ListRow]) -> tuple[object, ...]:
    return tuple((row.key, _structure(row.children)) for row in rows)


class SegmentPage:
    """The Segment page for whatever image is open; ``widget`` goes in the window's stack."""

    def __init__(self, host: SegmentHost) -> None:
        self.host = host
        self.status = Gtk.Label(label="Open an image, then click what you want to keep.")
        # The remembered values come in restore(), once the window has read them.
        self.teaching = Teaching()
        self._peek_index = 1
        self.binding: SegmentBinding | None = None
        self.session: _Session | None = None
        self._pixbuf: GdkPixbuf.Pixbuf | None = None
        self._jobs: dict[int, _Job] = {}
        # Renders taken back while out (_abandon), by request id -> the file each may
        # still be writing. Each goes at its last reply, kept across images.
        self._withdrawn: dict[int, str] = {}
        self._queue: list[tuple[object, Callable[[], None]]] = []
        self._load = _Load.IDLE
        # A mask the worker found -> its soft PNG and the soft edge that PNG holds.
        self._assets: dict[HitMask, tuple[str, Any]] = {}
        self._written: dict[object, str] = {}
        self._files = 0
        self._render_timer = 0
        self._input = _Input.READY
        # The open image's Result and matting (show_source makes them).
        self._folder: str | None = None
        self._images = 0
        self._store: AssetStore | None = None
        self._renders: Renders | None = None
        self._live: LiveMatting | None = None
        self._plan: MattePlan | None = None
        # Whether the refined render's first tiles are compiling the GPU's kernels.
        self._refine_kernels = Kernels.READY
        # Refined and Finest: where the next refine runs (the CPU for one refine, once
        # the user chose it), the state the last refine asked for started from (its toast's
        # Undo puts it back), the footer's words for how edges are going, what a refine
        # waits for, its phase, and a Save waiting for a refine.
        self._edges_on = EdgesDevice.AUTO
        self._refine_from: RefineState | None = None
        self._edge_stage = ""
        self._edge_wait = ""
        self._phase = Phase.PREPARE
        self._counts = Progress(0, 0)
        self._bar = _Bar.HIDDEN
        self._save_when: EdgesKey | _SaveWhen | None = None
        # The refine a worker reply just gave the document, not shown yet, with the state it
        # started from: only it gets a reveal and a toast (Ctrl+Z or Redo gets none).
        self._fresh: _Fresh | None = None
        # The history step the last refine made: its toast's Undo takes back only it.
        self._accepted: int | None = None
        # The edit revision a Refine edge in Edit shape made, if the last refine was one: its
        # toast's Undo is Edit's own.
        self._accepted_edit: int | None = None
        # Refines that changed the level (Refine edge at Off or Soft), by their history
        # step: the level before and the one they ran at. Ctrl+Z goes back to the first,
        # as the toast's Undo does, and Redo to the second.
        self._step_levels: dict[int, tuple[EdgeQuality, EdgeQuality]] = {}
        # The same for refines made in Edit shape, by the edges their edit step holds.
        self._edit_levels: list[tuple[Mapping[int, AcceptedEdge],
                                      tuple[EdgeQuality, EdgeQuality]]] = []
        # Checks of the shown refines' keys (seg_edges "check"): their answers by what they
        # read, and the one out. A check never holds the edge up: it shows meanwhile.
        self._checks: dict[EdgesKey, dict[int, str]] = {}
        self._check_out: EdgesKey | None = None
        # seg_colors answers so far (Output.colors), and the request out, if one is.
        self._colors_round = 0
        self._colors_out: int | None = None
        # The last _refined_source (shapes and cutter rims), with the document it was for.
        self._source_cache: tuple[Document, dict[int, _SourceEdge],
                                  dict[int, HitMask]] | None = None
        # The last _edit_source: the edit's preview and revision it was for, and its answer.
        self._edit_cache: tuple[object, int, _SourceEdge | None] | None = None
        # The last segment_edges.shown, under the document state it drew.
        self._shown_cache: tuple[object, tuple[Document, Callable[[Row], Alpha | None]]] | None \
            = None
        # The refine Stop asked the worker to stop, until its reply comes.
        self._stopping: EdgesJob | None = None
        # An Undo's level change: it restores state, and never refines.
        self._restoring: RefineState | None = None
        # The see-through warning and the refine toast, while they're up.
        self._warning: Any = None
        self._edges_toast: Any = None
        # Compare's picture: Result at Off. Its own renders, when no render shown had
        # it, and the last Off render seen, as (render key, Gdk.Texture).
        self._compare_renders: Renders | None = None
        self._off_seen: tuple[str, Any] | None = None
        # The Off render key Compare still needs a picture for, sent once nothing
        # else is out (_ask_compare).
        self._compare_for: str | None = None
        self._tier = Tier.FULL
        self._mattes: dict[str, Alpha] = {}
        # A Split piece's decode, clipped (_decoded_alpha), under (its file, its partition).
        self._clipped: dict[tuple[str, str], Alpha | None] = {}
        self._revisions: dict[RenderTicket, ResultRevision] = {}
        # Each Result render's recipe, which its colors pass reads too.
        self._recipes: dict[RenderTicket, object] = {}
        self._link = _Link(self)
        # Finds' last replies, in the order they came, while their crops are read.
        self._replies: deque[_Reply] = deque()
        self._draft_timer = 0
        self._notice = ""
        self._model_text = ""
        self._hover: Hover | None = None
        self._scan_progress = (0, 0)
        self._footer = _Footer.IDLE
        self._teach_timer = 0
        self._collapsed: set[tuple[str, int]] = set()
        self._rebuild = _Rebuild.IDLE
        self._items: dict[tuple[str, int], _Item] = {}
        self._row_widgets: dict[tuple[str, int], Gtk.Widget] = {}
        self._hot: list[Gtk.Widget] = []
        self._row_parts: dict[tuple[str, int], dict[str, Any]] = {}
        self._nearest: list[dict[str, Any]] = []
        self._hot_target: int | None = None
        self._shape: tuple[object, ...] = ()
        self._chips: list[Gtk.Widget] = []
        self._menu_source = (0.0, 0.0)
        # The outcome toast up now ("Kept none · Undo"): a newer one replaces it.
        self._outcome_toast: Any = None
        # The off-screen toast up now: a newer one replaces it, never stacks.
        self._off_screen_toast: Any = None
        # One that came mid-press or mid-pan: said once the hand is free.
        self._held_notice: OffScreenNotice | None = None
        self._thumbs: dict[tuple[int, int, int, int], Gdk.Texture] = {}
        self._shown = Visibility.HIDDEN
        # "Segment changed", while it's up: it's about Segment, so it goes when Segment does.
        self._changed_toast: Any = None
        self._labels = words.Labels.AUTO
        self._peek_row: Adw.ComboRow | None = None
        self._labels_row: Adw.ComboRow | None = None
        provider = Gtk.CssProvider()
        provider.load_from_string(CSS)
        display = Gdk.Display.get_default()
        if display is not None:
            Gtk.StyleContext.add_provider_for_display(
                display, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        self.widget = self._build()
        self._sync()

    # ---------- building ----------
    def _build(self) -> Gtk.Widget:
        page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        # Only a top margin: the docked Objects panel reaches the page's right and bottom
        # edges, as a layers panel does. The bars and the views keep theirs (below).
        page.set_margin_top(PAGE_MARGIN_PX)
        self._actions = self._build_actions()
        page.insert_action_group("seg", self._actions)

        self.banner = Adw.Banner(title="Model work paused", button_label="Resume")
        self.banner.connect("button-clicked", lambda *_: self._resume())
        self.banner.set_margin_start(PAGE_MARGIN_PX)
        self.banner.set_margin_end(PAGE_MARGIN_PX)
        page.append(self.banner)

        self.bars = Gtk.Stack(transition_type=Gtk.StackTransitionType.CROSSFADE,
                              transition_duration=180)
        self.bars.add_named(self._build_pick_bar(), "pick")
        self.bars.add_named(self._build_edit_bar(), "edit")
        self.bars.add_named(self._build_combine_bar(), "combine")
        self.bars.add_named(self._build_split_bar(), "split")
        self.bars.add_named(self._build_draft_bar(), "draft")
        self.bars.set_margin_start(PAGE_MARGIN_PX)
        self.bars.set_margin_end(PAGE_MARGIN_PX)
        page.append(self.bars)

        # The Objects panel after Result, as a layers panel: at the end, one fixed width.
        self.split = Adw.OverlaySplitView(sidebar_width_unit=Adw.LengthUnit.PX,
                                          min_sidebar_width=LIST_PX,
                                          max_sidebar_width=LIST_PX,
                                          sidebar_position=Gtk.PackType.END)
        self.split.set_sidebar(self._build_list())
        views = self._build_views()
        for side in ("start", "end", "bottom"):
            getattr(views, "set_margin_" + side)(PAGE_MARGIN_PX)
        self.split.set_content(views)
        # Closed until an image opens where it docks (_show_list), or it's asked for: one
        # shown before the first layout collapsed the view slid out over Source.
        self.split.set_show_sidebar(False)
        self._list_waits_for_layout = 0     # the tick that decides it after the first layout
        self.list_btn.bind_property("active", self.split, "show-sidebar",
                                    GObject.BindingFlags.BIDIRECTIONAL
                                    | GObject.BindingFlags.SYNC_CREATE)
        bin_ = Adw.BreakpointBin()
        bin_.set_size_request(360, 320)
        bin_.set_vexpand(True)
        bin_.set_child(self.split)
        # The narrower one second, so it wins where both match: only one applies at a time.
        overlay = Adw.Breakpoint.new(
            Adw.BreakpointCondition.parse(f"max-width: {OVERLAY_BELOW_PX}px"))
        overlay.add_setter(self.split, "collapsed", True)
        bin_.add_breakpoint(overlay)
        narrow = Adw.Breakpoint.new(
            Adw.BreakpointCondition.parse(f"max-width: {SWITCHER_BELOW_PX}px"))
        narrow.add_setter(self.split, "collapsed", True)
        narrow.add_setter(self.switcher, "visible", True)
        narrow.add_setter(self.edit_tools, "visible", False)
        narrow.add_setter(self.edit_tools_menu, "visible", True)
        narrow.connect("apply", lambda *_: self._narrow(_Width.NARROW))
        narrow.connect("unapply", lambda *_: self._narrow(_Width.WIDE))
        bin_.add_breakpoint(narrow)
        page.append(bin_)
        return page

    def _build_actions(self) -> Gio.SimpleActionGroup:
        group = Gio.SimpleActionGroup()
        int_type = GLib.VariantType.new("x")
        pair = GLib.VariantType.new("(xx)")

        def add(name: str, callback: Callable[..., None],
                parameter: GLib.VariantType | None = None) -> None:
            action = Gio.SimpleAction.new(name, parameter)
            action.connect("activate", lambda _a, value: callback(
                value.unpack() if value is not None else None))
            group.add_action(action)

        add("keep", lambda ident: self._bound(lambda b: b.set_eye(ident, Eye.ON)), int_type)
        add("unkeep", lambda ident: self._bound(lambda b: b.set_eye(ident, Eye.OFF)), int_type)
        add("edit", lambda ident: self.edit(ident), int_type)
        add("refine-edge", lambda ident: self.refine_edge(ident), int_type)
        add("delete", lambda ident: self._bound(lambda b: b.delete(ident)), int_type)
        add("separate", lambda ident: self._bound(lambda b: b.separate(ident)), int_type)
        add("rename", lambda ident: self._rename(ident), int_type)
        add("show", lambda ident: self._show_in_list(("object", ident)), int_type)
        add("cut-from", lambda value: self._bound(lambda b: b.cut_from(*value)), pair)
        add("cut-from-all", lambda ident: self._bound(lambda b: b.cut_from_all(ident)), int_type)
        add("use-alternate", lambda value: self._use_alternate(*value), pair)
        add("find-here", lambda _: self._bound(lambda b: b.find_here(self._menu_source)))
        add("keep-wholes", lambda _: self._bound(lambda b: b.keep_all_wholes()))
        add("keep-none", lambda _: self._bound(lambda b: b.keep_none()))
        add("combine", lambda _: self._bound(lambda b: b.start_combine()))
        add("split", lambda ident: self._bound(lambda b: b.start_split(ident)), int_type)
        add("edges", lambda _: self._edges_button())
        add("matting-off", lambda _: self._matting_off())
        add("expand-all", lambda _: self._expand_all(_Branch.EXPANDED))
        add("collapse-all", lambda _: self._expand_all(_Branch.COLLAPSED))
        add("remove-box", lambda _: self._bound(lambda b: b.remove_box()))
        add("brush-smaller", lambda _: self._bound(lambda b: b.brush(-1)))
        add("brush-bigger", lambda _: self._bound(lambda b: b.brush(1)))
        tool = Gio.SimpleAction.new_stateful("tool", GLib.VariantType.new("s"),
                                             GLib.Variant("s", Tool.POINTS.value))
        tool.connect("activate", lambda _a, value: self._set_tool(Tool(value.unpack())))
        group.add_action(tool)
        return group

    def _build_pick_bar(self) -> Gtk.Widget:
        bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        bar.add_css_class("action-bar")
        self.list_btn = Gtk.ToggleButton(icon_name="sidebar-show-right-symbolic")
        self.list_btn.set_tooltip_text("Objects list")
        self.list_btn.add_css_class("flat")
        self.find_all_btn = Gtk.Button()
        self.find_all_content = Adw.ButtonContent(icon_name="edit-select-all-symbolic",
                                                  label="Find all objects")
        self.find_all_btn.set_child(self.find_all_content)
        self.find_all_btn.add_css_class("suggested-action")
        self.find_all_btn.add_css_class("pill")
        keycaps.set_tooltip(self.find_all_btn, "Find every object, as unticked suggestions "
                                               "· {Ctrl+Enter}")
        self.find_all_btn.connect("clicked", lambda *_: self.find_all())
        bar.append(self.find_all_btn)
        self.find_cancel_btn = Gtk.Button(label="Cancel")
        self.find_cancel_btn.add_css_class("pill")
        keycaps.set_tooltip(self.find_cancel_btn, "Stop Find all; the list stays as it was · {Esc}")
        self.find_cancel_btn.connect("clicked", lambda *_: self.escape())
        bar.append(self.find_cancel_btn)
        self.undo_btn = Gtk.Button(icon_name="edit-undo-symbolic")
        self.undo_btn.add_css_class("flat")
        self.undo_btn.connect("clicked", lambda *_: self.undo())
        self.redo_btn = Gtk.Button(icon_name="edit-redo-symbolic")
        self.redo_btn.add_css_class("flat")
        self.redo_btn.connect("clicked", lambda *_: self.redo())
        bar.append(self.undo_btn)
        bar.append(self.redo_btn)
        spacer = Gtk.Box(hexpand=True)
        bar.append(spacer)
        self.waiting_lbl = Gtk.Label()
        self.waiting_lbl.add_css_class("dim-label")
        self.waiting_lbl.set_ellipsize(3)
        bar.append(self.waiting_lbl)
        self.save_btn = Gtk.Button()
        self.save_btn.set_child(Adw.ButtonContent(icon_name="document-save-symbolic",
                                                  label="Save…"))
        self.save_btn.add_css_class("pill")
        keycaps.set_tooltip(self.save_btn, SAVE_TIP)
        self.save_btn.connect("clicked", lambda *_: self.save())
        bar.append(self.save_btn)
        # At the right end, over the panel it opens.
        bar.append(self.list_btn)
        return bar

    def _build_edit_bar(self) -> Gtk.Widget:
        bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        bar.add_css_class("action-bar")
        self.editing_lbl = Gtk.Label()
        self.editing_lbl.add_css_class("heading")
        bar.append(self.editing_lbl)
        self.edit_tools = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.tool_group = Adw.ToggleGroup()
        tips = []
        for tool, label, key in ((Tool.POINTS, "Points", "1"), (Tool.PAINT_IN, "Paint in", "2"),
                                 (Tool.PAINT_OUT, "Paint out", "3")):
            self.tool_group.add(Adw.Toggle(name=tool.value, label=label))
            tips.append(f"{label} · {cap(key)}" + _BRUSH_KEYS.get(tool, ""))
        keycaps.set_toggle_tooltips(self.tool_group, tips)
        self.tool_group.set_active_name(Tool.POINTS.value)
        self.tool_group.connect("notify::active-name", lambda *_: self._set_tool(
            Tool(self.tool_group.get_active_name() or Tool.POINTS.value)))
        self.edit_tools.append(self.tool_group)
        smaller = Gtk.Button(icon_name="list-remove-symbolic")
        keycaps.set_tooltip(smaller, "Smaller brush · {[}")
        smaller.add_css_class("flat")
        smaller.connect("clicked", lambda *_: self._bound(lambda b: b.brush(-1)))
        bigger = Gtk.Button(icon_name="list-add-symbolic")
        keycaps.set_tooltip(bigger, "Bigger brush · {]}")
        bigger.add_css_class("flat")
        bigger.connect("clicked", lambda *_: self._bound(lambda b: b.brush(1)))
        self.brush_lbl = Gtk.Label()
        self.brush_lbl.add_css_class("numeric")
        for widget in (smaller, self.brush_lbl, bigger):
            self.edit_tools.append(widget)
        more = Gio.Menu()
        item = Gio.MenuItem.new("Remove box", "seg.remove-box")
        more.append_item(item)
        self.edit_more = menus.menu_button(more, icon_name="view-more-symbolic")
        self.edit_more.add_css_class("flat")
        self.edit_tools.append(self.edit_more)
        bar.append(self.edit_tools)
        tools = Gio.Menu()
        for tool, label in ((Tool.POINTS, "Points"), (Tool.PAINT_IN, "Paint in"),
                            (Tool.PAINT_OUT, "Paint out")):
            entry = Gio.MenuItem.new(label, None)
            entry.set_action_and_target_value("seg.tool", GLib.Variant("s", tool.value))
            tools.append_item(entry)
        sizes = Gio.Menu()
        sizes.append("Smaller brush", "seg.brush-smaller")
        sizes.append("Bigger brush", "seg.brush-bigger")
        sizes.append("Remove box", "seg.remove-box")
        tools.append_section(None, sizes)
        self.edit_tools_menu = menus.menu_button(tools, icon_name="applications-graphics-symbolic",
                                                 visible=False)
        self.edit_tools_menu.set_tooltip_text("Tools")
        bar.append(self.edit_tools_menu)
        # Refine edge inside Edit: an edit step, which Undo and Discard take back.
        self.edit_refine_btn = Gtk.Button(label=words.REFINE_EDGE)
        keycaps.set_tooltip(self.edit_refine_btn, REFINE_TIP)
        self.edit_refine_btn.add_css_class("flat")
        self.edit_refine_btn.connect("clicked", lambda *_: self._bound(
            lambda b: self.refine_edge(b.editing.target) if b.editing is not None else None))
        bar.append(self.edit_refine_btn)
        bar.append(Gtk.Box(hexpand=True))
        discard = Gtk.Button(label="Discard")
        keycaps.set_tooltip(discard, "Leave the object as it was · {Esc}")
        discard.add_css_class("pill")
        discard.connect("clicked", lambda *_: self._bound(lambda b: b.discard_edit()))
        apply = Gtk.Button(label="Apply")
        keycaps.set_tooltip(apply, "Keep the new shape · {Enter}")
        apply.add_css_class("pill")
        apply.add_css_class("suggested-action")
        apply.connect("clicked", lambda *_: self._bound(lambda b: b.apply_edit()))
        bar.append(discard)
        bar.append(apply)
        return bar

    def _build_combine_bar(self) -> Gtk.Widget:
        bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        bar.add_css_class("action-bar")
        self.combine_lbl = Gtk.Label()
        self.combine_lbl.add_css_class("heading")
        bar.append(self.combine_lbl)
        # The hint gives way first, so Cancel and Combine always fit.
        hint_text = "Tick kept objects in the list, or click them"
        hint = Gtk.Label(label=hint_text, tooltip_text=hint_text, xalign=0, hexpand=True,
                         ellipsize=3, width_chars=6)
        hint.add_css_class("dim-label")
        bar.append(hint)
        cancel = Gtk.Button(label="Cancel")
        keycaps.set_tooltip(cancel, "Leave Combine · {Esc}")
        cancel.add_css_class("pill")
        cancel.connect("clicked", lambda *_: self._bound(lambda b: b.cancel_combine()))
        self.combine_btn = Gtk.Button(label="Combine")
        self.combine_btn.add_css_class("pill")
        self.combine_btn.add_css_class("suggested-action")
        self.combine_btn.connect("clicked", lambda *_: self._bound(lambda b: b.finish_combine()))
        bar.append(cancel)
        bar.append(self.combine_btn)
        return bar

    def _build_split_bar(self) -> Gtk.Widget:
        """Split mode: "Split Raccoons into 3", what a click and a drag do, Other shape,
        Cancel and Split."""
        bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        bar.add_css_class("action-bar")
        self.split_lbl = Gtk.Label()
        self.split_lbl.add_css_class("heading")
        bar.append(self.split_lbl)
        # The hint gives way first, so the buttons always fit.
        self.split_hint = Gtk.Label(label=words.SPLIT_HINT, tooltip_text=words.SPLIT_HINT,
                                    xalign=0, hexpand=True, ellipsize=3, width_chars=6)
        self.split_hint.add_css_class("dim-label")
        bar.append(self.split_hint)
        self.split_shape_btn = Gtk.Button(tooltip_text="SAM's next shape for the newest click "
                                                       "· right-click a mark for its own")
        self.split_shape_btn.add_css_class("pill")
        self.split_shape_btn.connect("clicked",
                                     lambda *_: self._bound(lambda b: b.split_other_shape()))
        cancel = Gtk.Button(label="Cancel")
        keycaps.set_tooltip(cancel, "Leave Split · {Esc}")
        cancel.add_css_class("pill")
        cancel.connect("clicked", lambda *_: self._bound(lambda b: b.cancel_split()))
        self.split_btn = Gtk.Button(label="Split")
        keycaps.set_tooltip(self.split_btn, "Split · {Enter}")
        self.split_btn.add_css_class("pill")
        self.split_btn.add_css_class("suggested-action")
        self.split_btn.connect("clicked", lambda *_: self._bound(lambda b: b.finish_split()))
        bar.append(self.split_shape_btn)
        bar.append(cancel)
        bar.append(self.split_btn)
        return bar

    def _build_draft_bar(self) -> Gtk.Widget:
        """A new object waits here: refine it on the canvas, then Keep, as Edit shape's bar."""
        bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        bar.add_css_class("action-bar")
        title = Gtk.Label(label=words.DRAFT_TITLE)
        title.add_css_class("heading")
        bar.append(title)
        hint = KeyLabel(words.DRAFT_HINT)
        hint.add_css_class("dim-label")
        bar.append(hint)
        bar.append(Gtk.Box(hexpand=True))
        discard = Gtk.Button(label="Discard")
        keycaps.set_tooltip(discard, "Drop it; nothing is found · {Esc}")
        discard.add_css_class("pill")
        discard.connect("clicked", lambda *_: self._bound(lambda b: b.discard_draft()))
        self.draft_keep_btn = Gtk.Button(label="Keep")
        keycaps.set_tooltip(self.draft_keep_btn, "Find the object the outline shows · {Enter}")
        self.draft_keep_btn.add_css_class("pill")
        self.draft_keep_btn.add_css_class("suggested-action")
        self.draft_keep_btn.connect("clicked", lambda *_: self._bound(lambda b: b.keep_draft()))
        bar.append(discard)
        bar.append(self.draft_keep_btn)
        return bar

    def _build_list(self) -> Gtk.Widget:
        """The Objects panel, built as libadwaita sidebars are: a toolbar view, a top bar
        for its title and the list-wide menu, and the rows on the panel's own surface."""
        header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=4)
        header.add_css_class("seg-objects-header")
        # Left-aligned with the rows' eyes, as a panel's tab is.
        title = Gtk.Label(label="Objects", xalign=0, hexpand=True, margin_start=ROW_START_PX)
        self._branches = Branches.NONE
        title.add_css_class("panel-title")
        header.append(title)
        menu = Gio.Menu()
        section = Gio.Menu()
        section.append_item(self._menu_item("Keep all wholes", "seg.keep-wholes"))
        section.append_item(self._menu_item("Keep none", "seg.keep-none", "<Control><Shift>a"))
        section.append_item(self._menu_item("Combine…", "seg.combine"))
        menu.append_section(None, section)
        view = Gio.Menu()
        view.append("Expand all", "seg.expand-all")
        view.append("Collapse all", "seg.collapse-all")
        menu.append_section(None, view)
        # Flat, anchored in the header's corner; round only while hovered or pressed.
        more = menus.menu_button(menu, icon_name="view-more-symbolic", valign=Gtk.Align.CENTER,
                                 margin_end=HEADER_INSET_PX)
        more.add_css_class("flat")
        more.add_css_class("circular")
        more.set_tooltip_text("Objects list menu")
        header.append(more)

        self.store = Gio.ListStore(item_type=_Item)
        # Every row is its own item (no passthrough), and every parent starts expanded.
        passthrough, autoexpand = False, True
        self.tree = Gtk.TreeListModel.new(self.store, passthrough, autoexpand, self._children)
        # One row is the current one, highlighted as a layers panel's is.
        selection = Gtk.SingleSelection(model=self.tree, autoselect=False, can_unselect=True)
        self._selection = selection
        factory = Gtk.SignalListItemFactory()
        factory.connect("setup", self._setup_row)
        factory.connect("bind", self._bind_row)
        factory.connect("unbind", self._unbind_row)
        self.listview = Gtk.ListView(model=selection, factory=factory)
        self.listview.add_css_class("navigation-sidebar")
        self.listview.add_css_class("seg-objects")
        self.listview.set_single_click_activate(False)
        self.listview.connect("activate", self._on_row_activate)
        keys = Gtk.EventControllerKey()
        keys.connect("key-pressed", self._on_list_key)
        self.listview.add_controller(keys)
        # A row's actions: right-click, the Menu key or Shift+F10 on it.
        self._row_menu = menus.context_menu(self.listview)
        self._list_scroller = Gtk.ScrolledWindow(hscrollbar_policy=Gtk.PolicyType.NEVER,
                                                 vexpand=True, propagate_natural_height=True)
        self._list_scroller.set_child(self.listview)
        # With only Whole photo listed, a word on how objects get here, not a void.
        self._list_hint = Gtk.Label(label=LIST_HINT, xalign=0, wrap=True, valign=Gtk.Align.START,
                                    vexpand=True, visible=False,
                                    margin_start=list_text_inset(Branches.NONE),
                                    margin_end=12, margin_top=6)
        self._list_hint.add_css_class("dim-label")
        self._list_hint.add_css_class("caption")
        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        content.append(self._list_scroller)
        content.append(self._list_hint)
        pane = Adw.ToolbarView(content=content)
        pane.add_top_bar(header)
        return pane

    def _build_views(self) -> Gtk.Widget:
        content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self.switcher = Adw.ToggleGroup(visible=False, halign=Gtk.Align.CENTER)
        self.switcher.add(Adw.Toggle(name="source", label="Source"))
        self.result_toggle = Adw.Toggle(name="result", label="Result")
        self.switcher.add(self.result_toggle)
        self.switcher.set_active_name("source")
        self.switcher.connect("notify::active-name", lambda *_: self._narrow(
            _Width.NARROW if self.switcher.get_visible() else _Width.WIDE))
        content.append(self.switcher)
        self.paned = Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL, wide_handle=True,
                               vexpand=True)
        self.paned.add_css_class("card-split")
        self.paned.set_start_child(self._build_source())
        self.result = self.host.result_view()
        self.output_button = self.host.output_button()
        self.result.add_tool(self.output_button)
        # How edges are going, in one place and one row: the Edges button (its level,
        # and a refine's progress along its bottom edge) and the action slot beside it.
        # Their words go to the footer. Neither changes width with what it says.
        self.result_state = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6,
                                    margin_start=8)
        self.edges_button = EdgesButton()
        self.edges_button.connect("chosen", lambda _b, index: self.host.set_edge_quality(
            at(index)))
        self.result_state.append(self.edges_button)
        self.edges_bar = self.edges_button.bar
        self._edges_motion = self.host.progress_motion(self.edges_bar)
        self.slot = ActionSlot()
        self.slot.connect("held", lambda _s: self._compare(Compare.BEFORE))
        self.slot.connect("let-go", lambda _s: self._compare(Compare.NOW))
        self.slot.connect("stop", lambda _s: self.stop_edges())
        self.slot.connect("refine-again", lambda _s: self.refine_again())
        self.slot.connect("resume", lambda _s: self._resume_edges())
        self.slot.connect("retry", lambda _s: self._resume_edges())
        self.result_state.append(self.slot)
        self.result.add_tool(self.result_state)
        # Result's header folds by Result's own width, not the page's: the divider and
        # the Objects panel change it too.
        self.result_bin = Adw.BreakpointBin(child=self.result.box)
        self.result_bin.set_size_request(RESULT_MIN_PX, 1)
        self._tiers: dict[Adw.Breakpoint, Tier] = {}
        for below, tier in ((TIER_FOLD_BELOW_PX, Tier.FOLDED),
                            (TIER_NARROW_BELOW_PX, Tier.NARROW),
                            (TIER_ICONS_BELOW_PX, Tier.ICONS)):
            # Narrower ones later: where several match, the last applies.
            breakpoint = Adw.Breakpoint.new(
                Adw.BreakpointCondition.parse(f"max-width: {below - 1}px"))
            self.result_bin.add_breakpoint(breakpoint)
            self._tiers[breakpoint] = tier
        self.result_bin.connect("notify::current-breakpoint", lambda *_: self._sync_tier())
        self.paned.set_end_child(self.result_bin)
        self.paned.set_resize_start_child(True)
        self.paned.set_resize_end_child(True)
        # The divider stops where Result's header still fits at its narrowest tier.
        self.paned.set_shrink_end_child(False)
        self._centring = self.paned.connect("notify::max-position", self._center_paned)
        content.append(self.paned)
        return content

    def _center_paned(self, paned: Gtk.Paned, *_: object) -> None:
        maximum = paned.get_property("max-position")
        if maximum > 0:
            # Once: after that, the divider stays where it's dragged. Halfway across the
            # paned, not to its maximum: that stops short of Result's least width.
            paned.set_position(min(maximum, paned.get_width() // 2))
            paned.disconnect(self._centring)

    def _build_source(self) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6, hexpand=True)
        header = Gtk.CenterBox()
        title = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        label = Gtk.Label(label="Source")
        label.add_css_class("panel-title")
        title.append(label)
        self.new_find_lbl = Gtk.Label(label="New find", visible=False)
        self.new_find_lbl.add_css_class("accent")
        title.append(self.new_find_lbl)
        header.set_start_widget(title)
        reset = Gtk.Button(icon_name="zoom-fit-best-symbolic", tooltip_text="Fit")
        reset.add_css_class("flat")
        reset.connect("clicked", lambda *_: self.canvas.reset_view())
        header.set_end_widget(reset)
        box.append(header)
        self.canvas = SegmentCanvas()
        self.canvas.on_hover = self._on_hover
        self.canvas.on_menu = self._on_menu
        self.canvas.on_view = self._view_moved
        self.canvas.on_key = self._on_canvas_key
        self.canvas.on_released = self._on_released
        frame = Gtk.Frame(vexpand=True)
        frame.add_css_class("view-frame")
        frame.set_child(self.canvas)
        self.source_overlay = Gtk.Overlay()
        self.source_overlay.set_child(frame)
        self.placeholder = Gtk.Label(label="Drop an image here")
        self.placeholder.add_css_class("empty-title")
        self.placeholder.set_can_target(False)
        self.source_overlay.add_overlay(self.placeholder)
        strip = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        strip.add_css_class("seg-strip")
        # Wraps where the overlaid list leaves Source too narrow for one line.
        strip.append(Gtk.Label(label=STRIP_TEXT, wrap=True, justify=Gtk.Justification.CENTER,
                               natural_wrap_mode=Gtk.NaturalWrapMode.NONE))
        close = Gtk.Button(icon_name="window-close-symbolic", tooltip_text="Hide")
        close.add_css_class("flat")
        close.add_css_class("circular")
        close.connect("clicked", lambda *_: self._finish_strip())
        strip.append(close)
        self.strip = Gtk.Revealer(child=strip, halign=Gtk.Align.CENTER, valign=Gtk.Align.START,
                                  transition_type=Gtk.RevealerTransitionType.CROSSFADE)
        self.strip.set_margin_top(10)
        self.source_overlay.add_overlay(self.strip)
        # The pill centres in the part of Source the overlaid list leaves in view.
        self._strip_span = (0, 0)
        self._list_follow: tuple[Gdk.FrameClock, int] | None = None
        self.source_overlay.connect("get-child-position", self._place_strip)
        self.source_overlay.connect("realize", self._strip_follows_list)
        self.source_overlay.connect("unrealize", self._strip_stops_following)
        self.badge = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=1,
                             halign=Gtk.Align.START, valign=Gtk.Align.START, visible=False)
        self.badge.add_css_class("seg-badge")
        self.badge.set_can_target(False)
        self.badge_lbl = KeyLabel()
        self.hint_lbl = KeyLabel(visible=False)
        self.hint_lbl.add_css_class("hint")
        self.badge.append(self.badge_lbl)
        self.badge.append(self.hint_lbl)
        self.source_overlay.add_overlay(self.badge)
        # Where the pointer was when the badge last changed: _place_strip centers it there.
        self._badge_at = (0.0, 0.0)
        self.menu = menus.context_menu(self.canvas)
        self.menu.connect("show", lambda *_: self.badge.set_visible(False))
        box.append(self.source_overlay)
        self.source_box = box
        return box

    def _sync_tier(self) -> None:
        """Fold Result's header as its width's tier says (Tier)."""
        current = self.result_bin.get_current_breakpoint()
        tier = self._tiers.get(current, Tier.FULL) if current is not None else Tier.FULL
        self._tier = tier
        order = list(Tier)
        folded = order.index(tier)
        self.result.fold_orientation(
            Fold.MENU if folded >= order.index(Tier.FOLDED) else Fold.BUTTONS)
        self.slot.set_text(
            SlotText.HIDDEN if folded >= order.index(Tier.FOLDED) else SlotText.SHOWN)
        self.edges_button.set_width(
            Width.NARROW if folded >= order.index(Tier.NARROW) else Width.WIDE)
        self.host.set_output_label(
            self.output_button,
            OutputLabel.HIDDEN if folded >= order.index(Tier.ICONS) else OutputLabel.SHOWN)

    @property
    def tier(self) -> Tier:
        return self._tier

    def _narrow(self, width: _Width) -> None:
        """In a narrow page, Source and Result take turns, by the switcher."""
        result = self.switcher.get_active_name() == "result"
        self.source_box.set_visible(width is _Width.WIDE or not result)
        self.result_bin.set_visible(width is _Width.WIDE or result)

    @staticmethod
    def _menu_item(label: str, action: str, accel: str = "",
                   target: GLib.Variant | None = None) -> Gio.MenuItem:
        """A menu entry with its key printed beside it."""
        item = Gio.MenuItem.new(label, None)
        if target is None:
            item.set_detailed_action(action)
        else:
            item.set_action_and_target_value(action, target)
        if accel:
            item.set_attribute_value("accel", GLib.Variant("s", accel))
        return item

    # ---------- settings ----------
    def restore(self) -> None:
        """Put back what was remembered; then remember each change."""
        self.teaching = Teaching.load(self.host.setting(SETTINGS_KEY))
        self.split.connect("notify::show-sidebar", lambda *_: self._list_shown())
        self.split.connect("notify::collapsed", lambda *_: self._list_collapsed())
        peek = self.host.setting("segment_peek")
        self._peek_index = next((i for i, d in enumerate(PEEK_DELAYS) if d[1] == peek), 1)
        labels = self.host.setting("segment_labels")
        self._labels = next((v for _, v in POINTER_LABELS if v.value == labels),
                            words.Labels.AUTO)
        self.canvas.peek_ms = PEEK_DELAYS[self._peek_index][2]
        for row, index in ((self._peek_row, self._peek_index),
                           (self._labels_row, next(i for i, p in enumerate(POINTER_LABELS)
                                                   if p[1] is self._labels))):
            if row is not None:
                row.set_selected(index)
        self._sync()

    def settings_rows(self, advanced: Adw.ExpanderRow, focus_row: Gtk.Widget,
                      detail_row: Adw.ComboRow) -> None:
        """Segment's sidebar rows, in its Advanced expander: the old focus speed
        becomes "Show overlapping objects after"."""
        focus_row.set_visible(False)
        detail_row.set_subtitle("For Find all objects")
        peek = Adw.ComboRow(title="Show overlapping objects after",
                            model=Gtk.StringList.new([d[0] for d in PEEK_DELAYS]))
        peek.set_selected(self._peek_index)
        self._peek_row = peek
        peek.connect("notify::selected", lambda row, _: self._set_peek(row.get_selected()))
        advanced.add_row(peek)
        labels = Adw.ComboRow(title="Pointer labels",
                              model=Gtk.StringList.new([p[0] for p in POINTER_LABELS]))
        labels.set_selected(next(i for i, p in enumerate(POINTER_LABELS) if p[1] is self._labels))
        self._labels_row = labels
        labels.connect("notify::selected", lambda row, _: self._set_labels(row.get_selected()))
        advanced.add_row(labels)

    def _show_list(self, image: Image) -> None:
        """The Objects list: closed with no image, since it has nothing to list; else as left.

        Where it would slide over Source instead of docking, it waits to be asked.
        """
        self.list_btn.set_sensitive(image is Image.OPEN)
        if image is Image.OPEN and self.split.get_width() == 0:
            # Not laid out yet: it reads "not collapsed" until its breakpoint is weighed,
            # and a list shown now slid out over Source once it was. Decide after layout.
            self.split.set_show_sidebar(False)
            if not self._list_waits_for_layout:
                self._list_waits_for_layout = self.split.add_tick_callback(self._laid_out)
            return
        self.split.set_show_sidebar(image is Image.OPEN and not self.split.get_collapsed()
                                    and self.host.setting("segment_list_shown") is not False)

    def _laid_out(self, split: Gtk.Widget, _clock: Gdk.FrameClock) -> bool:
        """The split view's first frame with a size: now the list can know if it docks."""
        if split.get_width() == 0:
            return GLib.SOURCE_CONTINUE
        self._list_waits_for_layout = 0
        self._show_list(Image.OPEN if self.binding is not None else Image.NONE)
        return GLib.SOURCE_REMOVE

    def _list_collapsed(self) -> None:
        """The window crossed the breakpoint: an overlay list never opens unasked.

        The list can be shown before the window's first layout collapses the
        split view (an image opened at start, the remembered choice), which
        left it covering Source, so a click there only closed it.
        """
        if self.split.get_collapsed():
            self.split.set_show_sidebar(False)
        else:
            self._show_list(Image.OPEN if self.binding is not None else Image.NONE)

    def _list_shown(self) -> None:
        """Remember the list open or closed, but not when a narrow window or no image closes it."""
        if not self.split.get_collapsed() and self.binding is not None:
            self.host.remember(segment_list_shown=self.split.get_show_sidebar())

    def _set_peek(self, index: int) -> None:
        self._peek_index = index
        self.canvas.peek_ms = PEEK_DELAYS[index][2]
        self.host.remember(segment_peek=PEEK_DELAYS[index][1])

    def _set_labels(self, index: int) -> None:
        self._labels = POINTER_LABELS[index][1]
        if self.binding is not None:
            self.binding.labels = self._labels
        self.host.remember(segment_labels=self._labels.value)

    def help_group(self) -> Adw.PreferencesGroup:
        """F1 Help's Segment section: the target order with its glyphs, every gesture, the tips."""
        group = Adw.PreferencesGroup(
            title="Segment objects",
            description="The Segment tab. The badge by the pointer says what a click will do.")
        rows = (
            ("↩", "Put back", "A click on a hole a cut left puts that cut back."),
            ("○", "Un-keep", "A click inside a kept object takes the largest one out, whole."),
            ("＋", "Keep", "A click on a found object keeps it; on nothing, starts a new object."),
            ("−", "Cut · {Ctrl}-click", "Cuts the next object down out of the kept one under it."),
            ("▭", "Drag a box", "Starts a new object in the box; its handles resize it. "
                                "{Ctrl}-drag cuts it from the kept one."),
            ("◌", "New object", "Its outline shows first. Click adds ＋, {Ctrl}-click adds −, "
                                "drag sets the box, {Ctrl+Z} steps back; Keep or {Enter} keeps "
                                "it."),
            ("◆", "{Shift}+scroll · {Up}/{Down}", "Walk through the objects under the pointer."),
            ("✎", "{E} · {Enter} on a row", "Edit shape: points, a box, Paint in and Paint out."),
            ("✦", "{R}", "Refine edge: ViTMatte refines the object under the pointer, or the "
                         "focused row. Strokes after it paint on top."),
            ("⇧", "Paint · {Shift}+paint", "The paint stops at the photo's edges: keep the "
                                           "brush's center on what you paint. {Shift} paints "
                                           "the whole disc."),
            ("N", "{N}", "The next click or box is a fresh find, even over known objects."),
            ("⋯", "Right-click", "Objects here, Find object here, Cut from, Edit shape, "
                                 "Refine edge, Delete, Show in list, Fit, 100%."),
            ("✋", "{Space}+drag · middle-drag", "Pan. Scroll zooms."),
            ("⎋", "{Esc}", "New find, a new object or a choice first, then the edit, then a "
                           "running job."),
            ("⌘", "{Ctrl+Enter} · {Ctrl+Z} · {Ctrl+Shift+Z} or {Ctrl+Y}",
             "Find all objects · undo · redo, naming each step."),
        )
        for glyph, title, subtitle in rows:
            label = Gtk.Label(label=glyph)
            label.add_css_class("seg-glyph")
            group.add(keycaps.action_row(title, subtitle, label))
        tips = Adw.ActionRow(title="Tips", subtitle="Hints on the badge retire once you've used "
                                                    "what they teach.")
        hide = Gtk.Button(label="Hide tips", valign=Gtk.Align.CENTER)
        hide.connect("clicked", lambda *_: self._hide_tips())
        again = Gtk.Button(label="Show hints again", valign=Gtk.Align.CENTER)
        again.connect("clicked", lambda *_: self._show_hints_again())
        tips.add_suffix(hide)
        tips.add_suffix(again)
        group.add(tips)
        return group

    def _hide_tips(self) -> None:
        self.teaching.hide_tips()
        self._save_teaching()
        self._sync()

    def _show_hints_again(self) -> None:
        self.teaching.show_again()
        self._save_teaching()
        self._sync()

    def _save_teaching(self) -> None:
        if self._teach_timer:
            return

        def save() -> bool:
            self._teach_timer = 0
            self.host.remember(**{SETTINGS_KEY: self.teaching.save()})
            return GLib.SOURCE_REMOVE
        self._teach_timer = GLib.timeout_add(TEACHING_SAVE_MS, save)

    # ---------- the window's calls ----------
    def show_source(self, pixbuf: GdkPixbuf.Pixbuf | None) -> None:
        """A new image: a fresh document and history; what was found for the last one goes."""
        self._dismiss_image_toasts()
        if self.binding is not None:
            self.binding.close()
        for renders in (self._renders, self._compare_renders):
            if renders is not None:
                renders.close()
        self._abandon(list(self._jobs))
        self._link = _Link(self)
        self._replies.clear()
        self._queue.clear()
        self._load = _Load.IDLE
        self._assets.clear()
        self._written.clear()
        self._thumbs.clear()
        self._collapsed.clear()
        self._mattes.clear()
        self._clipped.clear()
        self._revisions.clear()
        self._recipes.clear()
        self._renders = self._store = self._live = self._plan = None
        # The last image's refines: none of it carries over.
        self._compare_renders = None
        self._off_seen = self._compare_for = None
        self._fresh = None
        self._refine_from = self._stopping = self._save_when = None
        self._step_levels.clear()
        self._edit_levels.clear()
        self._checks.clear()
        self._check_out = None
        self._colors_round, self._colors_out = 0, None
        self.result.view.set_before(None)
        self.canvas.forget_textures()
        self.canvas.hatch = None
        self.result.view.clear()
        self._pixbuf = pixbuf
        if pixbuf is None:
            self.binding = self.session = None
            self.canvas.binding = None
            self.canvas.clear()
            self._sync()
            return
        document = Document(pixbuf.get_width(), pixbuf.get_height(), _source_alpha(pixbuf))
        self._images += 1
        self._folder = os.path.join(self.host.tmpdir, "segment-page", f"image-{self._images}")
        crops = os.path.join(self._folder, "crops")
        os.makedirs(crops, exist_ok=True)
        self._store = AssetStore(Path(crops))
        _bg, _blur, quality = self.host.output_settings()
        self._live = LiveMatting(object(), quality)
        self.session = _Session(document, self._prepared)
        self.binding = SegmentBinding(
            self.session, self._link, self, self.teaching,
            lambda: GLib.get_monotonic_time() / 1000.0, settings=self.host.seg_cleanup,
            on_change=self._changed, on_toast=self._toast, on_notice=self._set_notice,
            start_png=self._asset_png, on_draft=self._draft_changed,
            on_brush=self.canvas.queue_draw,
            on_off_screen=self._off_screen,
            on_ask_apply=self._ask_apply)
        self.binding.on_screen = self._on_screen
        self.binding.labels = self._labels
        self.canvas.binding = self.binding
        self.canvas.show_still(pixbuf)
        self._notice = ""
        self._show_list(Image.OPEN)
        self._changed()

    def page_shown(self, visibility: Visibility) -> None:
        """Segment came into view, or went out of it: unfinished model work pauses."""
        if visibility is self._shown:
            return
        self._shown = visibility
        if visibility is Visibility.SHOWN:
            if self.teaching.take_toast():
                self._changed_toast = self.host.toast(CHANGED_TOAST, CHANGED_BUTTON,
                                                      self.host.open_help)
                self._save_teaching()
            # Back on Segment, what leaving held goes on by itself: a find left
            # paused looked stuck, with only the banner's Resume to free it.
            # Every return resumes, held or not: leaving also holds the finds
            # made after it, and only resume() lets them go.
            if self.binding is not None:
                self.binding.resume()
            self._sync()
            self._draft_changed()         # a find draft's decode, stopped on leaving, goes again
            return
        self._load = _Load.IDLE
        # Result needs no model: its render goes on; a find draft decodes again on return.
        self._stop_draft_decode()
        if self.binding is not None:
            self.binding.leave_page()
        self.host.set_footer_extra(None)
        # A toast's timeout pauses while the window isn't active: it followed onto Single.
        if self._changed_toast is not None:
            self._changed_toast.dismiss()
            self._changed_toast = None

    def model_status(self, text: str) -> None:
        """The window's word on loading the model, while this page waits for it."""
        if self._load is _Load.LOADING and text:
            self._model_text = text
            self._sync_status()

    def requests_lost(self) -> None:
        """The worker went: nothing will answer what's out."""
        lost = dict(self._jobs)
        self._jobs.clear()
        withdrawn, self._withdrawn = self._withdrawn, {}
        for output in withdrawn.values():
            tempfiles.remove(output)        # no worker holds them now
        self._link.lost()
        self._load_failed("The background process stopped.")
        if self.binding is not None:
            self.binding.worker_lost()
        if self._live is not None:
            self._live.lost()
        for job in lost.values():
            # Mattes and strokes' coverages go out again to the next worker.
            if job.kind not in (_Kind.MATTE, _Kind.SNAP):
                self._fail(job, "The background process stopped.")
        self._schedule_render()

    def output_changed(self) -> None:
        """A background setting or the Edge quality changed: Result follows."""
        live = self._live
        if live is not None:
            _bg, _blur, quality = self.host.output_settings()
            if quality is not live.quality:
                before = live.snapshot()
                job = live.switch(quality)
                if job is not None:
                    self._abandon([rid for rid, sent in self._jobs.items() if sent.key == job])
                    live.lost()
                    live.edges_lost()
                self._stopping = None
                self._edges_on = EdgesDevice.AUTO
                self.result.view.forget_previous()
                if quality.runs_vitmatte and self._restoring is None:
                    # Picking Refined or Finest is the explicit step: it refines now.
                    self._refine_from = before
                    live.refine_now()
        self._schedule_render()
        self._sync()

    # ---------- keys the window hands on ----------
    def find_all(self) -> bool:
        if self.binding is None:
            return False
        detail = self.host.seg_detail()
        self.binding.find_all({"points_per_side": detail} if detail else {})
        return True

    def escape(self) -> bool:
        """Esc, in the page's order: a draft, an edit, Find all and finds first; then
        a refine or Soft's edges finishing, which stop and keep the level."""
        if self.binding is None:
            return False
        if self.binding.escape() is Escape.NOTHING:
            return self.stop_edges()
        self._sync()
        return True

    def confirm(self) -> bool:
        """Enter: apply the edit, or keep the new object."""
        binding = self.binding
        if binding is None:
            return False
        if binding.editing is not None:
            binding.apply_edit()
            return True
        if binding.find_draft is not None:
            binding.keep_draft()
            return True
        if binding.splitting is not None:
            binding.finish_split()
            return True
        return False

    def undo(self) -> bool:
        binding = self.binding
        if binding is None or binding.typing is not None:
            return False                          # the name's own Ctrl+Z, while it's typed
        slots = binding.session.history.slots
        page_step = binding.editing is None and binding.find_draft is None and \
            binding.splitting is None and bool(slots)
        levels = self._step_levels.get(slots[-1].seq) if page_step else None
        edges = self._edit_edges()
        binding.undo()
        if edges is not None and edges is not self._edit_edges():
            levels = self._edit_level(edges)
        if levels is not None:
            # A refine that set its level: Ctrl+Z is its toast's Undo.
            self._dismiss(self._edges_toast)
            self._edges_toast = None
            self._set_level_quietly(levels[0])
        return True

    def redo(self) -> bool:
        binding = self.binding
        if binding is None:
            return False
        step = binding.redo_step()
        levels = self._step_levels.get(step) if step is not None else None
        edges = self._edit_edges()
        binding.redo()
        after = self._edit_edges()
        if after is not None and after is not edges:
            levels = self._edit_level(after)
        if levels is not None:
            self._set_level_quietly(levels[1])
        return True

    def _edit_edges(self) -> Mapping[int, AcceptedEdge] | None:
        """The refine made in Edit shape that the edit's current step shows; None outside."""
        binding = self.binding
        editing = binding.editing if binding is not None else None
        return editing.edit.edges if editing is not None else None

    def _edit_level(self, edges: Mapping[int, AcceptedEdge]
                    ) -> tuple[EdgeQuality, EdgeQuality] | None:
        """The levels a refine made in Edit shape changed between, if it changed one."""
        return next((levels for made, levels in self._edit_levels if made is edges), None)

    def _set_level_quietly(self, level: EdgeQuality) -> None:
        """Edges to ``level`` for a step taken back or brought back: the change itself
        refines nothing (the step holds the refine)."""
        live = self._live
        if live is None:
            return
        self._restoring = live.snapshot()
        try:
            self.host.set_edge_quality(level)
        finally:
            self._restoring = None
        self._schedule_render()
        self._sync()

    def key_pressed(self, keyval: int, state: Gdk.ModifierType) -> bool:
        """A key, before the focused widget sees it. True when the page took it.

        Hovering Source or Result never moves the keyboard focus: if Result took it,
        Enter wouldn't reach Source, and an open draft or edit would stay open.

        So keys go by the pointer: they're the page's while it's over Source or
        Result, or one of them has the focus. Space holds the pan of that view; the
        rest are Source's.
        """
        views = (self.canvas, self.result.view)
        view = next((v for v in views if v.has_pointer()), None) \
            or next((v for v in views if v.has_focus()), None)
        if view is None:
            return False
        if keyval == Gdk.KEY_space:
            return view.key_pressed(keyval, state)
        if keyval == COMPARE_KEY:
            # Held, Result shows the model's own edges (Compare's key).
            self._compare(Compare.BEFORE)
            return True
        return self.canvas.key_pressed(keyval, state)

    def key_released(self, keyval: int, state: Gdk.ModifierType) -> None:
        """Both views see every release: a Space or Ctrl let go after the pointer
        left still ends what its press began."""
        self.canvas.key_released(keyval, state)
        self.result.view.key_released(keyval, state)
        if keyval == COMPARE_KEY:
            self._compare(Compare.NOW)

    def _compare(self, shown: Compare) -> None:
        """Compare held (BEFORE) or let go (NOW): only while the slot offers it."""
        offered = self.slot.slot is Slot.COMPARE and self.slot.offered() is Offer.ENABLED
        self.result.view.compare(shown if offered else Compare.NOW)

    def keep_none(self) -> bool:
        if self.binding is None:
            return False
        self.binding.keep_none()
        return True

    def can_save(self) -> bool:
        waiting, _where = self._waiting()
        return self.binding is not None and not waiting

    def edit(self, ident: int) -> None:
        binding = self.binding
        if binding is None:
            return
        question = binding.begin_edit(ident)
        if question is not None:
            self._ask_switch(question)
        else:
            self.canvas.grab_focus()

    # ---------- the canvas ----------
    def _on_hover(self, hover: Hover | None, x: float, y: float) -> None:
        self._hover = hover
        if hover is not None:
            self._ask_hatch(hover)
        else:
            self._clear_hatch()
        if hover is None or hover.badge is None or self.binding is None:
            self.badge.set_visible(False)
            self._highlight_row(None)
            self._sync_status()
            return
        text = hover.badge.line(hover.size)
        self.badge_lbl.set_hint(text)
        hint = hover.hint.value if hover.hint is not None else ""
        self.hint_lbl.set_hint(hint)
        self.hint_lbl.set_visible(bool(hint))
        # Centered under the pointer, never over the pixel it aims at. _place_strip
        # places it at layout time, once its new text has its real width: measured
        # here, the width was still the last text's, and the badge jumped sideways.
        self._badge_at = (x, y)
        self.badge.set_visible(True)
        self.source_overlay.queue_allocate()
        self._save_teaching()
        target = hover.target[0] if hover.target else None
        self._highlight_row(target)
        self._sync_status()

    def _on_released(self, result: object) -> None:
        if result is not None:
            self.canvas.scene = self._scene()
        self.canvas.queue_draw()
        self._say_held()

    def _view_moved(self) -> None:
        self._place_chips()
        self._say_held()

    def _on_canvas_key(self, keyval: int, state: Gdk.ModifierType) -> bool:
        binding = self.binding
        if binding is None or state & (Gdk.ModifierType.CONTROL_MASK | Gdk.ModifierType.ALT_MASK):
            return False
        pointer = self.canvas.pointer_position
        if keyval in (Gdk.KEY_Return, Gdk.KEY_KP_Enter, Gdk.KEY_ISO_Enter):
            # NOTE: with the canvas focused, Enter never reached the window's Enter shortcut
            # in real-app runs (Esc did), so the draft stayed open; the canvas takes it here.
            return self.confirm()
        if binding.splitting is not None:
            steps = {Gdk.KEY_bracketleft: -1, Gdk.KEY_bracketright: 1}
            if keyval in steps:
                binding.brush(steps[keyval])
                return True
            return False
        if binding.editing is not None:
            tools = {Gdk.KEY_1: Tool.POINTS, Gdk.KEY_2: Tool.PAINT_IN, Gdk.KEY_3: Tool.PAINT_OUT}
            if keyval in tools:
                self._set_tool(tools[keyval])
                return True
            if keyval == Gdk.KEY_bracketleft:
                binding.brush(-1)
                return True
            if keyval == Gdk.KEY_bracketright:
                binding.brush(1)
                return True
            if keyval == Gdk.KEY_Delete:
                return binding.remove_selected_point()
            if keyval in (Gdk.KEY_r, Gdk.KEY_R):
                self.refine_edge(binding.editing.target)
                return True
            return False
        if keyval in (Gdk.KEY_e, Gdk.KEY_E, Gdk.KEY_r, Gdk.KEY_R) and pointer is not None:
            source = self.canvas.widget_to_image(*pointer)
            target = binding.edit_target_at(pointer, source) if source else None
            if target is None:
                return False
            if keyval in (Gdk.KEY_r, Gdk.KEY_R):
                self.refine_edge(target)
            else:
                self.edit(target)
            return True
        if keyval in (Gdk.KEY_n, Gdk.KEY_N):
            binding.arm_new_find()
            self.canvas.rehover()
            return True
        if keyval == Gdk.KEY_Delete and self._hover is not None and self._hover.target:
            target = self._hover.target[0]
            if target != WHOLE_PHOTO:
                binding.delete(target)
                return True
        return False

    def _set_tool(self, tool: Tool) -> None:
        self._bound(lambda b: b.set_tool(tool))
        if self.tool_group.get_active_name() != tool.value:
            self.tool_group.set_active_name(tool.value)
        self._actions.lookup_action("tool").set_state(GLib.Variant("s", tool.value))

    def _on_menu(self, x: float, y: float, source: tuple[float, float]) -> None:
        """Right-click: Objects here, Find object here, the target's actions, then the view."""
        binding = self.binding
        if binding is None:
            return
        self._menu_source = source
        if binding.splitting is not None:
            # In Split, a right-click on a mark is its Other shape; there's no menu.
            binding.split_other_shape(source)
            return
        document = binding.document
        hover = binding.hover((x, y), source)
        menu = Gio.Menu()
        top = Gio.Menu()
        here = Gio.Menu()
        for ident in hover.stack:
            # Each object with a preview of its own pixels.
            entry = Gio.MenuItem.new_submenu(words.name(document, ident),
                                             self._object_menu(ident))
            preview = self._thumb_of(ident)
            if preview is not None:
                entry.set_icon(preview)
            here.append_item(entry)
        if hover.stack:
            top.append_submenu("Objects here", here)
        top.append_item(self._menu_item("Find object here", "seg.find-here", "n"))
        menu.append_section(None, top)
        target = hover.target[0] if hover.target else None
        if target is not None and target in document.rows:
            # The object the badge names: what a click here acts on.
            actions = self._object_menu(target)
            for index in range(actions.get_n_items()):
                section = actions.get_item_link(index, Gio.MENU_LINK_SECTION)
                if section is not None:
                    menu.append_section(None, section)
        view = Gio.Menu()
        view.append("Fit", "view.fit")
        view.append("100%", "view.actual")
        view.append("Reset view", "view.reset")
        menu.append_section(None, view)
        menus.popup_at(self.menu, menu, x, y)

    def _object_menu(self, ident: int) -> Gio.Menu:
        """One object's actions, for the canvas menu and its row's ⋮."""
        binding = self.binding
        menu = Gio.Menu()
        if binding is None:
            return menu
        document = binding.document
        value = GLib.Variant("x", ident)
        first = Gio.Menu()
        if ident == WHOLE_PHOTO or ident in document.rows:
            on = document.eye(ident) is Eye.ON
            first.append_item(self._menu_item("Un-keep" if on else "Keep",
                                              "seg.unkeep" if on else "seg.keep", "", value))
        if ident != WHOLE_PHOTO:
            bases = binding.cut_bases(ident)
            if bases:
                cut = Gio.Menu()
                for base in bases:
                    cut.append_item(self._menu_item(
                        words.name(document, base), "seg.cut-from", "",
                        GLib.Variant("(xx)", (base, ident))))
                if len(bases) > 1:
                    cut.append_item(self._menu_item("All kept objects", "seg.cut-from-all", "",
                                                    value))
                first.append_submenu("Cut from", cut)
            first.append_item(self._menu_item("Edit shape", "seg.edit", "e", value))
            first.append_item(self._menu_item(
                words.refine_edge_item(self.host.vitmatte_unavailable()), "seg.refine-edge",
                "r", value))
            if self.host.gpu_support() is GpuLink.SHOWN:
                # Where PyTorch is added, as the Edges popover's "Needs PyTorch" leads.
                first.append_item(self._menu_item(GPU_SUPPORT, "win.gpu-support"))
            first.append_item(self._menu_item("Rename…", "seg.rename", "", value))
            if binding.splittable(ident):
                first.append_item(self._menu_item("Split…", "seg.split", "", value))
            if ident in document.groups:
                first.append_item(self._menu_item("Separate", "seg.separate", "", value))
        menu.append_section(None, first)
        others = self._alternates_menu(ident)
        if others.get_n_items():
            menu.append_section("Other shapes SAM found", others)
        last = Gio.Menu()
        if ident != WHOLE_PHOTO:
            last.append_item(self._menu_item("Show in list", "seg.show", "", value))
            last.append_item(self._menu_item(words.delete_step(document, ident), "seg.delete",
                                             "Delete", value))
        menu.append_section(None, last)
        return menu

    def _alternates_menu(self, ident: int) -> Gio.Menu:
        """The other masks the find that made a row gave, largest first, by how sure SAM was."""
        menu = Gio.Menu()
        binding = self.binding
        if binding is None or ident not in binding.document.rows:
            return menu
        current = binding.document.rows[ident].asset
        for index, candidate in enumerate(binding.alternates(ident)):
            if current is not None and candidate.record["hit"]["path"] == current.hit:
                continue                        # the shape the row has now
            label = f"Shape {index + 1} · {round(100 * candidate.score)}% sure"
            menu.append_item(self._menu_item(label, "seg.use-alternate", "",
                                             GLib.Variant("(xx)", (ident, index))))
        return menu

    def _use_alternate(self, ident: int, index: int) -> None:
        binding = self.binding
        if binding is None:
            return
        candidates = binding.alternates(ident)
        if 0 <= index < len(candidates):
            self._remember_asset(candidates[index].record)
            binding.use_alternate(ident, candidates[index])

    # ---------- the list ----------
    def _children(self, item: _Item) -> Gio.ListModel | None:
        if not item.row.children:
            return None
        store = Gio.ListStore(item_type=_Item)
        for child in item.row.children:
            store.append(self._item(child))
        return store

    def _item(self, row: ListRow) -> _Item:
        item = self._items.get(row.key)
        if item is None:
            item = self._items[row.key] = _Item(row)
        else:
            item.row = row
        return item

    def _setup_row(self, _factory: Gtk.SignalListItemFactory, cell: Gtk.ListItem) -> None:
        box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=ROW_GAP_PX)
        operand = Gtk.CheckButton(valign=Gtk.Align.CENTER, visible=False)
        eye = Gtk.Button(valign=Gtk.Align.CENTER)
        eye.set_size_request(EYE_SLOT_PX, -1)
        eye.add_css_class("flat")
        eye.add_css_class("circular")
        eye.add_css_class("seg-eye")
        glyph = Gtk.Image(icon_name="list-remove-symbolic", visible=False)
        glyph.add_css_class("dim-label")
        glyph.set_size_request(EYE_SLOT_PX, -1)
        # While any row has an arrow, every row keeps its room, so each level indents by one step.
        expander = Gtk.TreeExpander(hexpand=True, indent_for_icon=True, indent_for_depth=True)
        inner = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=THUMB_GAP_PX)
        # One rounded square tile per row, the object's crop fitted whole inside it. A fixed
        # pixel size: a tall row must not grow it, as it grew a Picture in a frame.
        thumb = Gtk.Image(pixel_size=THUMB_PX, valign=Gtk.Align.CENTER,
                          overflow=Gtk.Overflow.HIDDEN)
        thumb.add_css_class("seg-thumb")
        texts = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, valign=Gtk.Align.CENTER,
                        hexpand=True)
        name = Gtk.EditableLabel()
        name.set_can_target(False)
        # A second line only when it says something: "Cut out of Dog", not "Found".
        subtitle = Gtk.Label(xalign=0, ellipsize=Pango.EllipsizeMode.END, max_width_chars=1)
        subtitle.add_css_class("dim-label")
        subtitle.add_css_class("caption")
        texts.append(name)
        texts.append(subtitle)
        count = Gtk.Label()
        count.add_css_class("dim-label")
        count.add_css_class("caption")
        # A group's emblem, beside its thumbnail: Combine made it, and Separate undoes it.
        emblem = Gtk.Image(icon_name="view-paged-symbolic", visible=False,
                           tooltip_text="Group")
        inner.append(thumb)
        inner.append(emblem)
        inner.append(texts)
        inner.append(count)
        expander.set_child(inner)
        put_back = Gtk.Button(icon_name="edit-undo-symbolic", valign=Gtk.Align.CENTER,
                              visible=False)
        put_back.add_css_class("flat")
        put_back.add_css_class("circular")
        # A cut's one-click undo: its only fast way back, so it stays on the row.
        put_back.set_size_request(EYE_SLOT_PX, -1)
        for widget in (operand, eye, glyph, expander, put_back):
            box.append(widget)
        motion = Gtk.EventControllerMotion()
        box.add_controller(motion)
        press = Gtk.GestureClick(button=Gdk.BUTTON_SECONDARY)
        box.add_controller(press)
        cell.set_child(box)
        cell.parts = {  # type: ignore[attr-defined]
            "operand": operand, "eye": eye, "glyph": glyph, "expander": expander,
            "inner": inner, "thumb": thumb, "name": name, "subtitle": subtitle,
            "count": count, "put_back": put_back, "motion": motion, "press": press,
            "handlers": [], "emblem": emblem, "collapsed_text": "",
        }

    def _bind_row(self, _factory: Gtk.SignalListItemFactory, cell: Gtk.ListItem) -> None:
        tree_row = cell.get_item()
        item = tree_row.get_item()
        parts = cell.parts  # type: ignore[attr-defined]
        parts["expander"].set_list_row(tree_row)
        # The arrow's room only while some row has one: a flat list sits tight.
        parts["expander"].set_indent_for_icon(self._branches is Branches.SOME)
        handlers = parts["handlers"]
        handlers.append((item, item.connect("notify::revision",
                                            lambda *_: self._fill_row(cell, item))))
        handlers.append((tree_row, tree_row.connect(
            "notify::expanded", lambda r, _: self._expanded(item.row.key, r.get_expanded()))))
        handlers.append((parts["eye"], parts["eye"].connect(
            "clicked", lambda *_: self._eye_clicked(item.row))))
        handlers.append((parts["put_back"], parts["put_back"].connect(
            "clicked", lambda *_: self._put_back(item.row))))
        handlers.append((parts["operand"], parts["operand"].connect(
            "toggled", lambda check: self._operand(item.row, check))))
        handlers.append((parts["motion"], parts["motion"].connect(
            "enter", lambda *_: self._row_hover(item.row))))
        handlers.append((parts["motion"], parts["motion"].connect(
            "leave", lambda *_: self._row_hover(None))))
        handlers.append((parts["name"], parts["name"].connect(
            "notify::editing", lambda label, _: self._renamed(item.row, label))))
        handlers.append((parts["name"], parts["name"].connect(
            "changed", lambda label: self._typed(item.row, label))))
        handlers.append((parts["press"], parts["press"].connect(
            "pressed", lambda _g, _n, x, y: self._row_pressed(cell, item.row, x, y))))
        self._row_widgets[item.row.key] = cell.get_child()
        self._row_parts[item.row.key] = parts
        self._fill_row(cell, item)

    def _unbind_row(self, _factory: Gtk.SignalListItemFactory, cell: Gtk.ListItem) -> None:
        parts = cell.parts  # type: ignore[attr-defined]
        for source, handler in parts["handlers"]:
            source.disconnect(handler)
        parts["handlers"].clear()
        for key, widget in list(self._row_widgets.items()):
            if widget is cell.get_child():
                del self._row_widgets[key]
                self._row_parts.pop(key, None)

    def _fill_row(self, cell: Gtk.ListItem, item: _Item) -> None:
        parts = cell.parts  # type: ignore[attr-defined]
        row = item.row
        binding = self.binding
        cut = row.kind is Kind.CUT
        parts["eye"].set_visible(not cut)
        parts["glyph"].set_visible(cut)
        # The "−" in the eye column: a cut, not a broken eye.
        parts["glyph"].set_tooltip_text(
            f"Cut out of {words.name(binding.document, row.base)}"
            if cut and binding is not None and row.base is not None else None)
        eye = parts["eye"]
        icon = {Look.OPEN: "view-reveal-symbolic", Look.STRUCK: "view-conceal-symbolic",
                Look.RETURNS: "insert-link-symbolic"}.get(row.look, "view-conceal-symbolic")
        eye.set_icon_name(icon)
        state = {Look.OPEN: "Kept: in the result", Look.STRUCK: "Not kept",
                 Look.RETURNS: f"Off · {row.tooltip}"}.get(row.look, "")
        eye.set_tooltip_text(state)
        eye.update_property([Gtk.AccessibleProperty.LABEL], [f"{row.name}: {state}"])
        if not parts["name"].get_editing():
            parts["name"].set_text(row.name)     # never under the name being typed
        # A cut sub-row is that object cut out of its parent, not a second one: dimmed.
        (parts["name"].add_css_class if cut else parts["name"].remove_css_class)("dim-label")
        detail = self._row_detail(row)
        parts["subtitle"].set_text(detail)
        parts["subtitle"].set_visible(bool(detail))
        # The whole line on hover, including what the row leaves out: "Found".
        parts["inner"].set_tooltip_text(row.subtitle if row.look is not Look.RETURNS
                                        else f"{row.subtitle} · {row.tooltip}")
        tree_row = cell.get_item()
        collapsed = bool(row.children) and not tree_row.get_expanded()
        parts["collapsed_text"] = words.inside(inside(row)) if collapsed else ""
        parts["count"].set_text(parts["collapsed_text"])
        parts["emblem"].set_visible(row.kind is Kind.GROUP)
        parts["put_back"].set_visible(cut)
        parts["put_back"].set_tooltip_text(row.tooltip if cut else None)
        combining = binding is not None and binding.combine is not None
        operand = parts["operand"]
        can = combining and binding is not None and binding.combinable(row.ident) and not cut
        operand.set_visible(combining and row.kind is not Kind.PHOTO and not cut)
        operand.set_sensitive(can)
        operand.set_active(can and binding is not None
                           and row.ident in (binding.combine or ()))
        cell.get_child().set_opacity(PAUSED_OPACITY if row.cut_state is CutState.PAUSED
                                     else 1.0)
        parts["thumb"].set_from_paintable(self._thumb(row))

    def _row_detail(self, row: ListRow) -> str:
        """A row's second line: a cut, a group, an edit, or what brings it back. Where an
        object came from ("Found") is noise beside its name, and Whole photo's line is
        its tooltip. Its refine ("Refined") shows on every row."""
        binding = self.binding
        if row.kind is Kind.CUT:
            return row.subtitle
        if row.look is Look.RETURNS:
            return f"Off · {row.tooltip}"
        if row.kind is Kind.GROUP:
            return row.subtitle
        if row.kind is Kind.OBJECT and binding is not None \
                and origin(binding.document, row.ident) not in QUIET_ORIGINS:
            return row.subtitle
        return row.edge.value if row.edge is not None else ""

    def _row_pressed(self, cell: Gtk.ListItem, row: ListRow, x: float, y: float) -> None:
        """Right-click on a row: it becomes the current row, and its menu opens there."""
        self._selection.set_selected(cell.get_position())
        self._open_row_menu(row, cell.get_child(), x, y)

    def _open_row_menu(self, row: ListRow, widget: Gtk.Widget, x: float, y: float) -> None:
        """The row's actions, as the canvas offers them, pointing at ``x, y`` in ``widget``.

        A cut sub-row has none of its own: its ↩ puts it back.
        """
        if row.kind is Kind.CUT:
            return
        found, at = widget.compute_point(self.listview, Graphene.Point().init(x, y))
        if not found:
            return
        menus.popup_at(self._row_menu, self._object_menu(row.ident), at.x, at.y)

    def _place_strip(self, overlay: Gtk.Overlay, widget: Gtk.Widget,
                     rect: Gdk.Rectangle) -> bool:
        """Centre the hint pill in the part of Source the overlaid list leaves in view,
        and the pointer's badge under the pointer.

        Returns False for every other overlay child, which keeps its own placement.
        """
        if widget is self.badge:
            x, y = self._badge_at
            _least, width, _, _ = widget.measure(Gtk.Orientation.HORIZONTAL, -1)
            _least, height, _, _ = widget.measure(Gtk.Orientation.VERTICAL, width)
            rect.x = badge_start(x, width, overlay.get_width())
            rect.y = max(EDGE_PX, int(y + BADGE_GAP_PX))
            rect.width, rect.height = width, height
            return True
        if widget is not self.strip:
            return False
        start, end = self._strip_span = self._in_view(overlay)
        room = max(0, end - start - 2 * STRIP_SIDE_PX)
        least, most, _, _ = widget.measure(Gtk.Orientation.HORIZONTAL, -1)
        width = max(least, min(most, room))
        height, _, _, _ = widget.measure(Gtk.Orientation.VERTICAL, width)
        rect.x = start + max(0, (end - start - width) // 2)
        rect.y, rect.width, rect.height = 0, width, height
        return True

    def _in_view(self, overlay: Gtk.Overlay) -> tuple[int, int]:
        """The span of ``overlay`` the overlaid Objects list leaves in view, as last laid
        out: all of it while the list docks, is closed, or lies beside it."""
        width = overlay.get_width()
        pane = self.split.get_sidebar()
        if pane is None or not (self.split.get_collapsed() and pane.get_mapped()):
            return 0, width
        found, bounds = pane.compute_bounds(overlay)
        if not found:
            return 0, width
        left, right = round(bounds.get_x()), round(bounds.get_x() + bounds.get_width())
        if right <= 0 or left >= width:
            return 0, width
        # From the right it covers the overlay's end; from the left, its start.
        return (0, left) if left > 0 else (min(right, width), width)

    def _follow_list(self, _clock: Gdk.FrameClock) -> None:
        """Place the pill again when the list's edge moved since: it slides in and out, and
        it can be laid out after Source in a frame. Only a move costs a layout."""
        if self._in_view(self.source_overlay) != self._strip_span:
            self.source_overlay.queue_allocate()

    def _strip_follows_list(self, _overlay: Gtk.Overlay) -> None:
        """Watch the list's edge from each frame, once Source has a frame clock."""
        clock = self.source_overlay.get_frame_clock()
        if clock is not None:
            self._list_follow = (clock, clock.connect("after-paint", self._follow_list))

    def _strip_stops_following(self, _overlay: Gtk.Overlay) -> None:
        """Stop watching: the frame clock goes with Source's window."""
        if self._list_follow is not None:
            clock, handler = self._list_follow
            clock.disconnect(handler)
            self._list_follow = None

    def _thumb(self, row: ListRow) -> Gdk.Texture | None:
        return self._thumb_of(row.ident)

    def _thumb_of(self, ident: int) -> Gdk.Texture | None:
        """A small preview of an object's box of the photo."""
        pixbuf, binding = self._pixbuf, self.binding
        if pixbuf is None or binding is None:
            return None
        document = binding.document
        if ident == WHOLE_PHOTO:
            box = (0, 0, pixbuf.get_width(), pixbuf.get_height())
        elif ident in document.rows:
            mask = document.hard(ident)
            if not mask.area:
                return None
            box = (mask.x, mask.y, mask.width, mask.height)
        else:
            return None
        texture = self._thumbs.get(box)
        if texture is None:
            x, y, w, h = box
            crop = pixbuf.new_subpixbuf(x, y, max(1, w), max(1, h))
            side = max(w, h)
            tile = 2 * THUMB_PX
            scale = tile / side if side else 1.0
            fit_w, fit_h = max(1, round(w * scale)), max(1, round(h * scale))
            small = crop.add_alpha(False, 0, 0, 0).scale_simple(
                fit_w, fit_h, GdkPixbuf.InterpType.BILINEAR)
            # Centred on a clear square, so the row's tile shows the whole object unstretched.
            square = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, True, 8, tile, tile)
            square.fill(0)
            small.copy_area(0, 0, fit_w, fit_h, square, (tile - fit_w) // 2, (tile - fit_h) // 2)
            texture = self._thumbs[box] = Gdk.Texture.new_for_pixbuf(square)
        return texture

    def _eye_clicked(self, row: ListRow) -> None:
        binding = self.binding
        if binding is None:
            return
        on = binding.document.eye(row.ident) is Eye.ON
        binding.set_eye(row.ident, Eye.OFF if on else Eye.ON)

    def _put_back(self, row: ListRow) -> None:
        base, relation = row.base, row.relation
        if base is not None and relation is not None:
            self._bound(lambda b: b.put_back(base, relation))

    def _operand(self, row: ListRow, check: Gtk.CheckButton) -> None:
        binding = self.binding
        if binding is None or binding.combine is None:
            return
        if (row.ident in binding.combine) != check.get_active():
            binding.toggle_operand(row.ident)

    def _row_hover(self, row: ListRow | None) -> None:
        """A row outlines its object on the canvas."""
        binding = self.binding
        if binding is None:
            return
        if row is None or row.ident == WHOLE_PHOTO or row.ident not in binding.document.rows:
            self.canvas.highlight = ()
        else:
            self.canvas.highlight = (binding.document.hard(row.ident, Shape.AFTER_CUTS),)
        self.canvas.queue_draw()

    def _highlight_row(self, ident: int | None) -> None:
        """The canvas lights the target's row, or its nearest visible ancestor, never scrolling."""
        if ident == self._hot_target and ident is not None:
            return              # the same target as the last motion: nothing to redo
        self._hot_target = ident
        for widget in self._hot:
            widget.remove_css_class("seg-row-hot")
        self._hot = []
        for parts in self._nearest:
            parts["count"].set_text(parts["collapsed_text"])
        self._nearest = []
        if ident is None:
            return
        rows = project(self.binding.document) if self.binding is not None else ()
        path = path_to(rows, ("object", ident))
        for row in reversed(path):
            widget = self._row_widgets.get(row.key)
            if widget is not None and widget.get_mapped():
                widget.add_css_class("seg-row-hot")
                self._hot.append(widget)
                hidden_by = self._row_parts.get(row.key)
                if row.key != ("object", ident) and hidden_by is not None \
                        and self.binding is not None:
                    # Inside a collapsed branch: "› Pocket" on the row that hides it.
                    hidden_by["count"].set_text(words.nearest(self.binding.document, ident))
                    self._nearest.append(hidden_by)
                return

    def _expanded(self, key: tuple[str, int], expanded: bool) -> None:
        if self._rebuild is _Rebuild.RUNNING:
            return              # rows going away collapse; that's no choice of anyone's
        if expanded:
            self._collapsed.discard(key)
        else:
            self._collapsed.add(key)
        item = self._items.get(key)
        if item is not None:
            item.revision += 1

    def _expand_all(self, branch: _Branch) -> None:
        for index in range(self.tree.get_n_items()):
            tree_row = self.tree.get_row(index)
            if tree_row is not None and tree_row.is_expandable():
                tree_row.set_expanded(branch is _Branch.EXPANDED)

    def _on_row_activate(self, _view: Gtk.ListView, position: int) -> None:
        """Enter on a row: Edit shape."""
        tree_row = self.tree.get_row(position)
        if tree_row is None:
            return
        row = tree_row.get_item().row
        if row.kind in (Kind.OBJECT, Kind.GROUP):
            self.edit(row.ident)

    def _on_list_key(self, _ctrl: Gtk.EventControllerKey, keyval: int, _code: int,
                     state: Gdk.ModifierType) -> bool:
        focused = self._focused_row()
        if focused is None:
            return False
        key, widget = focused
        shift_f10 = keyval == Gdk.KEY_F10 and state & Gdk.ModifierType.SHIFT_MASK
        if keyval == Gdk.KEY_Menu or shift_f10:
            item = self._items.get(key)
            if item is not None:
                self._open_row_menu(item.row, widget, widget.get_width() / 2,
                                    widget.get_height() / 2)
            return True
        if keyval in (Gdk.KEY_e, Gdk.KEY_E) and not state & Gdk.ModifierType.CONTROL_MASK:
            if key[0] == "object":
                self.edit(key[1])
                return True
        if keyval in (Gdk.KEY_r, Gdk.KEY_R) and not state & Gdk.ModifierType.CONTROL_MASK:
            if key[0] == "object":
                self.refine_edge(key[1])
                return True
        return False

    def _focused_row(self) -> tuple[tuple[str, int], Gtk.Widget] | None:
        """The row keyboard focus is on, by its key, with its widget; None for none."""
        focus = self.listview.get_focus_child()
        if focus is None:
            return None
        for key, widget in self._row_widgets.items():
            if widget is focus or widget.is_ancestor(focus) or focus.is_ancestor(widget):
                return key, widget
        return None

    def _show_in_list(self, key: tuple[str, int]) -> None:
        """Show in list: open the branch, and scroll to the row."""
        self.split.set_show_sidebar(True)
        binding = self.binding
        if binding is None:
            return
        path = path_to(project(binding.document), key)
        for row in path[:-1]:
            self._collapsed.discard(row.key)
        for index in range(self.tree.get_n_items()):
            tree_row = self.tree.get_row(index)
            if tree_row is None:
                continue
            row = tree_row.get_item().row
            if row in path[:-1] and not tree_row.get_expanded():
                tree_row.set_expanded(True)
            if row.key == key:
                self.listview.scroll_to(index, Gtk.ListScrollFlags.FOCUS, None)
                return

    def _rename(self, ident: int) -> None:
        widget = self._row_widgets.get(("object", ident))
        if widget is None:
            self._show_in_list(("object", ident))
            widget = self._row_widgets.get(("object", ident))
        if widget is None:
            return
        label = next((w for w in _descendants(widget) if isinstance(w, Gtk.EditableLabel)), None)
        if label is not None:
            label.set_can_target(True)
            label.start_editing()

    def _typed(self, row: ListRow, label: Gtk.EditableLabel) -> None:
        """A letter typed in a name: every place the name shows follows it."""
        binding = self.binding
        if binding is None or not label.get_editing() or row.ident not in binding.document.rows:
            return
        binding.type_name(row.ident, label.get_text())
        self._sync()

    def _renamed(self, row: ListRow, label: Gtk.EditableLabel) -> None:
        """Typing ended: Enter or a click away renames, as one step; Esc gave the old name
        back, which records nothing."""
        if label.get_editing():
            return
        label.set_can_target(False)
        binding = self.binding
        if binding is None:
            return
        if binding.finish_typing(row.ident, label.get_text()) is None:
            self._sync()                          # nothing recorded: the old name shows again

    def _edge_states(self) -> dict[int, EdgeState]:
        """Each row's refine as its subtitle says it, at Refined and Finest: the rows of the
        refine out, the ones whose refine shows, and those whose refine is out of date."""
        binding, live = self.binding, self._live
        if binding is None or live is None or not live.quality.runs_vitmatte:
            return {}
        document = binding.document
        states: dict[int, EdgeState] = {}
        for ident in document.rows:
            if segment_edges.shown_edge(document, ident) is not None:
                states[ident] = (EdgeState.OUT_OF_DATE if ident in live.stale
                                 else EdgeState.REFINED)
            elif ident in live.stale:
                states[ident] = EdgeState.OUT_OF_DATE
        scope = live.asked_scope()
        if live.edges_in_flight is not None and scope is not None:
            for ident in scope or document.contributors():
                if ident in document.rows:
                    states[ident] = EdgeState.REFINING
        return states

    def _refresh_list(self) -> None:
        self._hot_target = None             # rows may be new widgets: light them again
        binding = self.binding
        rows = project(binding.document, self._edge_states()) if binding is not None else ()
        only_photo = len(rows) <= 1
        self._list_hint.set_visible(only_photo)
        branches = Branches.SOME if any(top.children for top in rows) else Branches.NONE
        if branches is not self._branches:
            self._branches = branches
            self._list_hint.set_margin_start(list_text_inset(branches))
            self._shape = None                # rebind every row: its arrow room changed
        # Rows fill the pane; with the hint, they take their own height and it sits below.
        self._list_scroller.set_vexpand(not only_photo)
        shape = _structure(rows)
        if shape != self._shape:
            self._shape = shape
            keys = {row.key for top in rows for row in top.walk()}
            self._items = {key: item for key, item in self._items.items() if key in keys}
            self._rebuild = _Rebuild.RUNNING
            try:
                self.store.splice(0, self.store.get_n_items(), [self._item(row) for row in rows])
                # Every nested row shows, but a branch someone collapsed stays collapsed.
                index = 0
                while index < self.tree.get_n_items():
                    tree_row = self.tree.get_row(index)
                    if tree_row is not None and tree_row.get_item().row.key in self._collapsed:
                        tree_row.set_expanded(False)
                    index += 1
            finally:
                self._rebuild = _Rebuild.IDLE
            return
        for top in rows:
            for row in top.walk():
                item = self._item(row)
                item.revision += 1

    # ---------- what changes everywhere ----------
    def _bound(self, act: Callable[[SegmentBinding], object]) -> None:
        if self.binding is not None:
            act(self.binding)

    def _prepared(self) -> None:
        """The pointer's document has its geometry: the canvas draws it and hit-tests it."""
        self._sync()

    def _changed(self) -> None:
        self._sync()
        self._schedule_render()
        self._save_teaching()

    def _sync(self) -> None:
        binding = self.binding
        has_image = binding is not None
        self.placeholder.set_visible(not has_image)
        editing = binding.editing if binding is not None else None
        combining = binding is not None and binding.combine is not None
        self._sync_bar()
        self.sync_refine_edge()
        if binding is None:
            for widget in (self.find_all_btn, self.undo_btn, self.redo_btn, self.save_btn):
                widget.set_sensitive(False)
            # Dimmed blue still reads as "press me": plain until there's an image.
            self.find_all_btn.remove_css_class("suggested-action")
            self.find_cancel_btn.set_visible(False)
            self._show_list(Image.NONE)
            self.waiting_lbl.set_text("")
            self.banner.set_revealed(False)
            self.strip.set_reveal_child(False)
            self._refresh_list()
            self._sync_result_state()
            self._sync_status()
            return
        scanning = binding.scanning() is not None
        self.find_all_btn.add_css_class("suggested-action")
        self._end_footer(binding)
        self.find_all_btn.set_sensitive(not scanning and editing is None
                                        and binding.splitting is None)
        self.find_all_content.set_label(words.finding(*self._scan_progress) if scanning
                                        else "Find all objects")
        self.find_cancel_btn.set_visible(scanning)
        undo, redo = binding.undo_label(), binding.redo_label()
        self.undo_btn.set_sensitive(undo is not None)
        keycaps.set_tooltip(self.undo_btn, words.undo_tooltip(undo))
        self.redo_btn.set_sensitive(redo is not None)
        keycaps.set_tooltip(self.redo_btn, words.redo_tooltip(redo))
        self._sync_save()
        self.banner.set_revealed(binding.held is Held.PAUSED)
        self._sync_strip()
        self.new_find_lbl.set_visible(binding.pointer.armed.value == "new find")
        if editing is not None:
            self.editing_lbl.set_text(words.editing(binding.document, editing.target))
            self.brush_lbl.set_text(f"{round(editing.radius * 2)} px")
            self.edit_tools.set_sensitive(True)
        if combining:
            count = len(binding.combine or ())
            self.combine_lbl.set_text(words.combine_bar(count))
            self.combine_btn.set_sensitive(count >= 2)
        splitting = binding.splitting
        if splitting is not None:
            count = splitting.part_count()
            name = words.name(binding.document, splitting.parent)
            self.split_lbl.set_text(words.split_bar(name, count) if count
                                    else words.SPLIT_WAITING)
            self.split_btn.set_sensitive(count >= 2 or splitting.waiting)
            self.split_btn.set_label("Splitting…" if splitting.on_answer is OnAnswer.SPLIT
                                     else "Split")
            choice = splitting.shape_choice()
            self.split_shape_btn.set_visible(choice is not None)
            if choice is not None:
                self.split_shape_btn.set_label(words.other_shape(*choice))
        self.canvas.scene = self._scene()
        self.canvas.markers = binding.markers()
        self.canvas.queue_draw()
        self._refresh_list()
        self._place_chips()
        self._sync_result_state()
        self._sync_choice()
        self._sync_status()
        self.canvas.rehover()

    def _end_footer(self, binding: SegmentBinding) -> None:
        """Fade the footer's bar out once Find all stops running, however it ended."""
        slot = binding.scanning()
        if self._footer is _Footer.PROGRESS and (slot is None or slot.status is not Status.PENDING):
            self.host.progress_done()
            self._footer = _Footer.IDLE

    def _sync_bar(self) -> None:
        """The action bar: Edit shape's, Combine's, the find draft's, or the page's own."""
        binding = self.binding
        name = "pick"
        if binding is not None and binding.editing is not None:
            name = "edit"
        elif binding is not None and binding.combine is not None:
            name = "combine"
        elif binding is not None and binding.splitting is not None:
            name = "split"
        elif binding is not None and binding.find_draft is not None:
            name = "draft"
            base = binding.find_draft.base
            self.draft_keep_btn.set_label(words.draft_keep(binding.document, base))
        self.bars.set_visible_child_name(name)

    def sync_refine_edge(self) -> None:
        """Refine edge where ViTMatte can't run (no PyTorch): shown, grayed out with the
        reason, as the Edges button shows Refined and Finest then."""
        unavailable = self.host.vitmatte_unavailable()
        action = self._actions.lookup_action("refine-edge")
        if isinstance(action, Gio.SimpleAction):
            action.set_enabled(unavailable is None)
        self.edit_refine_btn.set_sensitive(unavailable is None)
        keycaps.set_tooltip(
            self.edit_refine_btn,
            REFINE_TIP if unavailable is None else words.refine_unavailable(unavailable))

    def _sync_save(self) -> None:
        """Save, and why it waits: beside it, or only in its tooltip when Result says it."""
        waiting, where = self._waiting()
        self.waiting_lbl.set_text(waiting if where is Said.BESIDE_SAVE else "")
        keycaps.set_tooltip(self.save_btn, waiting or SAVE_TIP)
        self.save_btn.set_sensitive(not waiting)

    def _waiting(self) -> tuple[str, Said]:
        """Why Save waits, empty when it can save, and where the page says it."""
        binding = self.binding
        if binding is None:
            return words.Waiting.NOTHING_KEPT.value, Said.BESIDE_SAVE
        waiting = binding.waiting()
        if waiting is not words.Waiting.NOTHING:
            return waiting.value, Said.BESIDE_SAVE
        state = self._save_state()
        if state is None or isinstance(state, SaveReady):
            return "", Said.BESIDE_SAVE
        _bg, _blur, quality = self.host.output_settings()
        if quality.runs_vitmatte and state.reason in _REFINE_WAITS:
            # Save asks: "Save when refined" or "Save as shown" (_ask_save).
            return "", Said.BESIDE_SAVE
        progress = state.progress
        # Result's header shows how edges are going: beside Save it'd be said twice.
        where = Said.IN_RESULT if state.reason in _EDGES_WAITS else Said.BESIDE_SAVE
        if progress is not None and progress.total:
            return f"{state.reason.value} {progress.done} / {progress.total}", where
        return state.reason.value, where

    def _scene(self) -> Scene:
        binding = self.binding
        if binding is None:
            return Scene()
        document = binding.pointer.doc
        refined = self._refined_shapes(document)
        # Clicks on Source hit what it outlines: the canvas's own shapes, never the document's.
        binding.pointer.hit_shapes = document, {ident: shown.hit
                                                for ident, shown in refined.items()}
        kept: list[HitMask] = []
        soft: list[Alpha | None] = []
        for ident in document.contributors():
            if ident != WHOLE_PHOTO and ident in document.rows:
                shown = refined.get(ident)
                kept.append(shown.outline if shown is not None
                            else document.hard(ident, Shape.AFTER_CUTS))
                soft.append(shown.fill if shown is not None else None)
        union = None
        if kept and document.photo is not Eye.ON:
            union = paint.union(kept)
        shown_cuts = [cut for cut in document.cuts.values()
                      if document.eye(cut.base) is Eye.ON and cut.cutter in document.rows]
        rims = self._refined_rims(document)

        def cutter(ident: int) -> HitMask:
            """A cutter as its cut's outline follows it: its refined rim, or its hard mask."""
            rim = rims.get(ident)
            return rim if rim is not None else document.hard(ident, Shape.AFTER_CUTS)
        cuts = tuple(paint.intersect(cutter(cut.cutter),
                                     document.hard(cut.base) if cut.base != WHOLE_PHOTO
                                     else cutter(cut.cutter))
                     for cut in shown_cuts)
        cut_tags = tuple(words.cut_tag(binding.named(document), cut.cutter)
                         for cut in shown_cuts)
        suggestions = tuple(document.hard(ident) for ident in document.geometry.order
                            if document.eye(ident) is Eye.OFF)
        choice = binding.choice()
        editing = binding.editing
        edit, edit_soft = None, None
        if editing is not None and editing.preview is not None:
            refined_edit = self._edit_source(binding)
            edit, edit_soft = ((refined_edit.outline, refined_edit.fill)
                               if refined_edit is not None else editing.preview)
        parts, tags, work = self._split_scene(binding)
        return Scene(kept=tuple(kept), kept_union=union, cuts=cuts, cut_tags=cut_tags,
                     suggestions=suggestions,
                     choice=choice[1].separate.row.mask if choice else None,
                     edit=edit, edit_soft=edit_soft,
                     kept_soft=tuple(soft) if refined else (),
                     shapes=tuple((ident, shown.outline) for ident, shown in refined.items()),
                     parts=parts, part_tags=tags, split_work=work)

    @staticmethod
    def _split_scene(binding: SegmentBinding) -> tuple[tuple[HitMask, ...],
                                                       tuple[PartTag, ...], SplitWork]:
        """Split mode's parts, their numbers, and whether newer ones are being worked out."""
        splitting = binding.splitting
        if splitting is None:
            return (), (), SplitWork.IDLE
        work = (SplitWork.WORKING if splitting.waiting and splitting.failed is None
                else SplitWork.IDLE)
        answer = splitting.answer
        if answer is None:
            return (), (), work
        tags = tuple(PartTag(number, paint.centre(part.hit) if part.mark is None
                             else (part.mark[0] + 0.5, part.mark[1] + 0.5), part.kind)
                     for number, part in enumerate(answer.parts, 1))
        return tuple(part.hit for part in answer.parts), tags, work

    def _edit_source(self, binding: SegmentBinding) -> _SourceEdge | None:
        """Refined and Finest: the edited object's refine as Edit draws it, while one shows
        on the edit (its own, or one made in Edit), with the strokes since on top."""
        editing, live = binding.editing, self._live
        if (editing is None or editing.preview is None or live is None
                or not live.quality.runs_vitmatte or self._store is None):
            return None
        known = self._edit_cache
        if known is not None and known[0] is editing.preview and known[1] == editing.edit.revision:
            return known[2]
        document = binding.previewed()
        target, found = editing.target, None
        row = document.rows.get(target)
        if (row is not None and target not in document.groups
                and segment_edges.shown_edge(document, target) is not None):
            _shown_document, alpha_of = self._as_shown(document, {})
            edge = alpha_of(row)
            if edge is not None:
                hit = paint.over_half(edge)
                found = _SourceEdge(edge, hit, hit)
        self._edit_cache = editing.preview, editing.edit.revision, found
        return found

    def _refined_shapes(self, document: Document) -> dict[int, _SourceEdge]:
        """Refined and Finest: each kept object a refine shows on, as Source draws it: its
        soft edge after cuts, and its pixels of at least HALF there (its outline, ants and
        glow). A group draws as its refined parts make it, and a refined cutter's rim
        takes its soft bite out of the base, as in Result."""
        return self._refined_source(document)[0]

    def _refined_rims(self, document: Document) -> dict[int, HitMask]:
        """Each refined cutter's pixels of at least HALF: the cut outlines Source draws."""
        return self._refined_source(document)[1]

    def _refined_source(self, document: Document
                        ) -> tuple[dict[int, _SourceEdge], dict[int, HitMask]]:
        live = self._live
        if live is None or not live.quality.runs_vitmatte or self._store is None:
            return {}, {}
        known = self._source_cache
        if known is not None and known[0] is document:
            return known[1], known[2]
        shown_document, alpha_of = self._as_shown(document, {})
        refined = {ident for ident in document.rows
                   if segment_edges.shown_edge(document, ident) is not None}
        soft: Document | None = None

        def softened() -> Document:
            """The document with each refined object's edge as its soft edge: built once,
            for the groups and cuts a refine reaches."""
            nonlocal soft
            if soft is None:
                edges = {ident: edge for ident in refined if ident not in document.groups
                         and (edge := alpha_of(document.rows[ident])) is not None}
                soft = shown_document.with_soft_edges(edges)
            return soft

        def reaches(ident: int) -> bool:
            return any(document.depends(ident, other) for other in refined)

        found: dict[int, _SourceEdge] = {}
        for ident in document.contributors():
            row = document.rows.get(ident)
            if row is None or not reaches(ident):
                continue
            own_cuts = [cut.cutter for cut in document.cuts.values() if cut.base == ident]
            if ident in document.groups or any(reaches(cutter) for cutter in own_cuts):
                # A group, or a refined cutter's bite: Result's coverage, after the cuts.
                before = softened().coverage(ident)
                after = softened().coverage(ident, Shape.AFTER_CUTS) if own_cuts else before
                found[ident] = _SourceEdge(after, paint.over_half(after),
                                           paint.over_half(before))
                continue
            edge = alpha_of(row)
            if edge is None:
                continue
            hit = paint.over_half(edge)
            holes = paint.subtract(document.hard(ident), document.hard(ident, Shape.AFTER_CUTS))
            if holes.area:
                edge = _cleared(edge, holes, document.width, document.height)
            found[ident] = _SourceEdge(edge, paint.over_half(edge) if holes.area else hit, hit)
        rims = {cut.cutter: paint.over_half(softened().coverage(cut.cutter, Shape.AFTER_CUTS))
                for cut in document.cuts.values()
                if cut.cutter in document.rows and reaches(cut.cutter)}
        self._source_cache = document, found, rims
        return found, rims

    def _sync_status(self) -> None:
        """The footer: what the pointer would do, or the page's state, then what Esc does."""
        binding = self.binding
        if binding is None:
            self.status.set_text("Open an image, then click what you want to keep.")
            return
        hover = self._hover
        if self._load is _Load.LOADING and self._model_text:
            state = self._model_text
        elif binding.editing is not None:
            edges, _progress, quality = self._edge_status()
            if edges is Edges.FINISHING and quality.runs_vitmatte and self._edge_stage:
                # A Refine edge in Edit says how it goes, as it does outside.
                state = self._edge_stage
            else:
                state = "Click adds ＋, {Ctrl}-click adds −, drag draws a box · {Enter} applies"
        elif binding.find_draft is not None:
            state = words.draft_status(binding.document, binding.find_draft.base)
        elif self._edge_stage and binding.scanning() is None:
            # While Find all runs the footer is its own; the refine shows on the
            # Edges button's bar and in its tooltip.
            state = self._edge_stage
        elif hover is not None and hover.badge is not None:
            state = hover.badge.line()
        elif self._notice:
            state = self._notice
        else:
            state = "Click an object to keep it, or drag a box around it"
        meaning = binding.escape_meaning().value
        if not meaning and self._stoppable():
            meaning = ESC_STOPS
        if binding.choice() is not None and binding.combine is None:
            # The choice's own group fills the footer: only what Esc does stays beside it.
            state = ""
        self.status.set_text(" · ".join(part for part in (state, meaning) if part))

    def _set_notice(self, text: str) -> None:
        self._notice = text
        self._sync_status()

    def _toast(self, text: str, undo: Undo) -> None:
        """A bulk, destructive or off-screen outcome; Undo only while it's still the next undo."""
        binding = self.binding
        if binding is None:
            return
        slots = binding.session.history.slots
        seq = slots[-1].seq if slots else -1

        def undo_it() -> None:
            # Only on the image it was made for: history numbers restart with each
            # image, so the number alone matches a change on the next one too.
            history = binding.session.history.slots
            if self.binding is binding and history and history[-1].seq == seq:
                binding.undo()

        if self._outcome_toast is not None:
            self._outcome_toast.dismiss()
        offered = undo is Undo.OFFERED
        self._outcome_toast = self.host.toast(text, "Undo" if offered else "",
                                              undo_it if offered else None)

    # ---------- changes off screen ----------
    def _shown_views(self) -> tuple[Any, ...]:
        """Source and Result, each while it's on screen with a picture in it."""
        return tuple(view for view in (self.canvas, self.result.view)
                     if view.get_mapped() and view.has_image())

    def _on_screen(self) -> tuple[Bounds, ...]:
        """The source rectangles Source and Result show now; each zooms on its own.

        A pane the narrow switcher hides shows nothing. An empty Result on
        screen shows the whole photo: its first render comes in fitted.
        With no pane laid out there's no telling, and the whole photo counts
        as seen.
        """
        binding = self.binding
        if binding is None:
            return ()
        whole = (0, 0, binding.document.width, binding.document.height)
        result = self.result.view
        if result.get_mapped() and not result.has_image():
            return (whole,)
        shown = tuple(region for view in self._shown_views()
                      if (region := view.visible_region()) is not None)
        return shown or (whole,)

    def _off_screen(self, notice: OffScreenNotice) -> None:
        self._held_notice = notice
        self._say_held()

    def _say_held(self) -> None:
        """Toast the newest off-screen change, once no press or pan is under way."""
        notice = self._held_notice
        if notice is None or self.canvas.hand is Hand.BUSY:
            return
        self._held_notice = None
        if self._off_screen_toast is not None:
            self._off_screen_toast.dismiss()
        box = notice.box
        binding = self.binding

        def show() -> None:
            # Only on the image it was made for: the box is that image's.
            if self.binding is binding:
                self._show_region(box)

        self._off_screen_toast = self.host.toast(notice.text, "Show", show)

    def _dismiss_image_toasts(self) -> None:
        """Take down the toasts about the image that's going: their buttons act on it."""
        for toast in (self._outcome_toast, self._off_screen_toast, self._warning,
                      self._edges_toast):
            self._dismiss(toast)
        self._outcome_toast = self._off_screen_toast = self._warning = self._edges_toast = None
        self._held_notice = None

    @staticmethod
    def _dismiss(toast: Any) -> None:
        if toast is not None:
            toast.dismiss()

    def _show_region(self, box: Bounds) -> None:
        """Show: bring a change into Source and Result, panning and zooming out only as needed."""
        for view in self._shown_views():
            view.show_region(*box)
        self._place_chips()
        self.canvas.rehover()

    def _ask_apply(self, question: AskApply) -> None:
        """Apply's question; it reads as a notice: Enter applies, Esc keeps editing."""
        dialog = keycaps.alert(question.heading, question.body)
        dialog.add_response(ApplyAnswer.STAY.value, "Keep editing")
        dialog.add_response(ApplyAnswer.SHOW.value, "Show")
        dialog.add_response(ApplyAnswer.APPLY.value, "Apply")
        dialog.set_response_appearance(ApplyAnswer.APPLY.value, Adw.ResponseAppearance.SUGGESTED)
        dialog.set_default_response(ApplyAnswer.APPLY.value)
        dialog.set_close_response(ApplyAnswer.STAY.value)

        def answered(_dialog: Adw.AlertDialog, response: str) -> None:
            answer = ApplyAnswer(response)
            if answer is ApplyAnswer.SHOW:
                self._show_region(question.off_screen.box)
            self._bound(lambda binding: binding.answer_apply(answer))

        dialog.connect("response", answered)
        dialog.present(self.widget)

    def _sync_strip(self) -> None:
        """The first-use strip, hidden while a new object waits: the draft's bar says what to do."""
        binding = self.binding
        drafting = binding is not None and binding.find_draft is not None
        self.strip.set_reveal_child(self.teaching.show_strip() and not drafting)

    def _finish_strip(self) -> None:
        self.teaching.finish_strip()
        self._save_teaching()
        self._sync()

    def _sync_choice(self) -> None:
        """Resolve re-find, in the footer while a Replace / Keep separate choice is open."""
        binding = self.binding
        choice = binding.choice() if binding is not None else None
        if binding is None or choice is None:
            self.host.set_footer_extra(None)
            return
        _slot, match = choice
        document = binding.document
        box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        found = words.names(document, match.existing)
        label = Gtk.Label(label=f"Found {found} again")
        label.add_css_class("heading")
        box.append(label)
        # Real buttons, side by side as one choice, so it reads as a question.
        buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        buttons.add_css_class("linked")
        for ident in match.existing:
            replace = Gtk.Button(label=f"Replace {words.name(document, ident)}")
            replace.connect("clicked", lambda *_, i=ident: self._bound(lambda b: b.choose(i)))
            buttons.append(replace)
        separate = Gtk.Button(label="Keep separate")
        new = match.separate.row.id
        separate.connect("clicked", lambda *_: self._bound(lambda b: b.choose(new)))
        buttons.append(separate)
        box.append(buttons)
        # Combine or Split is the mode on screen: the choice waits until it's left.
        box.set_sensitive(binding.combine is None and binding.splitting is None)
        self.host.set_footer_extra(box)

    def _ask_switch(self, question: Question) -> None:
        binding = self.binding
        if binding is None:
            return
        document = binding.document
        dialog = Adw.AlertDialog(
            heading=f"Apply the changes to {words.name(document, question.current)}?",
            body=f"You're editing {words.name(document, question.current)}. Apply or discard "
                 f"its changes before editing {words.name(document, question.wanted)}.")
        dialog.add_response("stay", "Stay")
        dialog.add_response("discard", "Discard")
        dialog.add_response("apply", "Apply")
        dialog.set_response_appearance("discard", Adw.ResponseAppearance.DESTRUCTIVE)
        dialog.set_response_appearance("apply", Adw.ResponseAppearance.SUGGESTED)
        dialog.set_default_response("stay")
        dialog.set_close_response("stay")
        dialog.connect("response", lambda _d, response: self._bound(
            lambda b: b.resolve_switch(question, Switch(response))))
        dialog.present(self.widget)

    # ---------- chips: failed and noted finds ----------
    def _place_chips(self) -> None:
        for chip in self._chips:
            self.source_overlay.remove_overlay(chip)
        self._chips = []
        binding = self.binding
        if binding is None:
            return
        for marker in binding.markers():
            if marker.mark in (Mark.PENDING,):
                continue
            at = self.canvas.image_to_widget(marker.point[0] + 0.5, marker.point[1] + 0.5)
            if at is None:
                continue
            chip = self._chip(marker)
            # Right of its disc; left of it when that would run past the canvas's edge.
            _minimum, width, _b, _c = chip.measure(Gtk.Orientation.HORIZONTAL, -1)
            right = at[0] + CHIP_GAP_PX
            fits = right + width <= self.canvas.get_width() - EDGE_PX
            start = right if fits else at[0] - CHIP_GAP_PX - width
            chip.set_margin_start(max(EDGE_PX, int(start)))
            chip.set_margin_top(max(EDGE_PX, int(at[1] - 12)))
            self.source_overlay.add_overlay(chip)
            self._chips.append(chip)

    def _chip(self, marker: Marker) -> Gtk.Widget:
        chip = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=4,
                       halign=Gtk.Align.START, valign=Gtk.Align.START)
        chip.add_css_class("seg-chip")
        text = marker.text or {Mark.PAUSED: "Paused", Mark.WAITING: "Waiting"}.get(
            marker.mark, "")
        chip.append(KeyLabel(f"{marker.number} · {text}" if marker.number else text))
        if marker.mark is Mark.FAILED:
            retry = Gtk.Button(label="Retry")
            retry.add_css_class("flat")
            retry.connect("clicked", lambda *_: self._bound(lambda b: b.retry(marker.seq)))
            chip.append(retry)
        else:
            chip.set_can_target(False)
        if marker.mark is Mark.NOTE:
            def dismiss() -> bool:
                self._bound(lambda b: b.dismiss(marker.seq))
                return GLib.SOURCE_REMOVE
            GLib.timeout_add(NOTE_MS, dismiss)
        return chip

    # ---------- the worker ----------
    def request_edit(self, request: EditRequest, start: str | None, after: str | None) -> None:
        """segment_work.Work: one revision of Edit shape, from the starting mask PNG."""
        def send(path: str | None) -> None:
            def go() -> None:
                fields = {**self.host.seg_cleanup(), **edit_request(request, path, after)}
                self._send(fields, _Job(_Kind.EDIT, request))
            self._when_loaded(request, go)
        if start is not None:
            send(start)
            return
        mask, alpha = request.start.mask, request.start.alpha
        self._write_png(("start", mask, alpha), lambda: paint.full_alpha(
            mask, alpha, *self._size()), send)

    def request_snap(self, job: SnapJob) -> None:
        """segment_work.Work: one stretch's coverage, on the worker's brush lane.

        Sent from the main loop's next turn: after a worker restart, the
        binding asks again before the new worker is up. That turn comes at
        the worker replies' priority, not when the loop is idle: a drag keeps
        it busy drawing, and its stretches must go out while it's drawn.
        """
        binding = self.binding

        def send() -> bool:
            if self.binding is not binding or binding is None:
                return GLib.SOURCE_REMOVE        # another image opened meanwhile
            source = self.host.segment_input()
            if source is None:
                binding.snap_failed(job, "the photo isn't prepared yet")
            else:
                self._send(job.request(source), _Job(_Kind.SNAP, job))
            return GLib.SOURCE_REMOVE
        GLib.idle_add(send, priority=GLib.PRIORITY_DEFAULT)

    def cancel(self, job: object) -> None:
        """segment_work.Work: stop an edit's decode."""
        self._queue = [(key, run) for key, run in self._queue if key != job]
        self._abandon([rid for rid, sent in self._jobs.items() if sent.key == job])

    def request_split(self, request: SplitRequest) -> None:
        """segment_work.Work: Split mode's parts for one revision, once SAM is loaded, in place
        of an earlier revision's still out."""
        binding = self.binding
        self.cancel_split()
        if binding is None or self._store is None or request.parent not in binding.document.rows:
            return
        row = binding.document.row(request.parent)
        hit = self._store.asset(row.mask)
        fields = {**self.host.seg_cleanup(), **request.fields(),
                  "hit": {**hit.to_json(), "stride": row.mask.stride}}
        if row.alpha is not None:
            fields["alpha"] = self._store.asset(row.alpha).to_json()

        def go() -> None:
            current = self.binding.splitting if self.binding is not None else None
            if current is not None and current.revision == request.revision:
                self._send(fields, _Job(_Kind.SPLIT, request))
        self._when_loaded(request, go)

    def cancel_split(self) -> None:
        """segment_work.Work: drop Split's request still out, if one is."""
        self._queue = [(key, run) for key, run in self._queue
                       if not isinstance(key, SplitRequest)]
        self._abandon([rid for rid, sent in self._jobs.items() if sent.kind is _Kind.SPLIT])

    def _split_reply(self, request: SplitRequest, reply: Mapping[str, Any]) -> None:
        """seg_split's parts: their crops are read off the GTK thread."""
        binding = self.binding

        def read() -> SplitAnswer:
            return read_answer(request.revision, reply)

        def done(answer: object) -> None:
            if self.binding is not binding or binding is None:
                return                       # another image opened meanwhile
            if isinstance(answer, SplitAnswer):
                binding.split_answered(request, answer)
            else:
                binding.split_failed(request, str(answer))
        offmain.run(read, done)

    def _size(self) -> tuple[int, int]:
        binding = self.binding
        return (binding.document.width, binding.document.height) if binding else (0, 0)

    def _when_loaded(self, key: object, run: Callable[[], None]) -> None:
        """Run `run` once SAM is loaded for this image: at once when it is."""
        self._queue.append((key, run))
        if self._load is _Load.LOADING:
            return
        self._load = _Load.LOADING
        self._model_text = ""
        self.host.ensure_seg_loaded(self._loaded, self._load_failed)
        self._sync_draft_note()

    def _loaded(self) -> None:
        self._load = _Load.IDLE
        self._model_text = ""
        queue, self._queue = self._queue, []
        for _key, run in queue:
            run()
        self._sync_draft_note()
        self._sync_status()

    def _load_failed(self, text: str) -> None:
        self._load = _Load.IDLE
        self._model_text = ""
        queue, self._queue = self._queue, []
        self._link.failed(text)
        for key, _run in queue:
            if isinstance(key, EditRequest) and self.binding is not None:
                self.binding.edit_failed(key, text)
            elif isinstance(key, _DraftDecode):
                self._draft_decoded(key.revision, {"type": "error", "message": text})
            elif isinstance(key, SplitRequest) and self.binding is not None:
                self.binding.split_failed(key, text)
        self._sync_draft_note()

    def _send(self, request: dict[str, Any], job: _Job) -> int:
        if job.kind is not _Kind.COMPARE:
            self._yield_compare()
        rid = self.host.send_segment(request)
        if rid < 0:
            self._fail(job, "The background process isn't running.")
            return rid
        self._jobs[rid] = job
        return rid

    def _abandon(self, rids: Sequence[int]) -> None:
        """Stop these requests: their replies no longer count.

        A render is canceled rather than abandoned: the worker may be writing its
        file, which Windows can't delete until it's closed. Its last reply still
        comes, and deletes the file then (_withdrawn_ended).
        """
        given_up = []
        for rid in [rid for rid in rids if rid in self._jobs]:
            job = self._jobs.pop(rid)
            if isinstance(job.key, RenderTicket):
                self._withdrawn[rid] = job.key.output
                self.host.cancel_segment(rid)
            else:
                given_up.append(rid)
        if given_up:
            self.host.abandon_segment(given_up)

    def _withdrawn_ended(self, rid: int, reply: Mapping[str, Any]) -> None:
        """A taken-back render's reply: at its last, the worker is done with its file."""
        if reply.get("type") in _ENDS:
            tempfiles.remove(self._withdrawn.pop(rid))

    def _fail(self, job: _Job, text: str) -> None:
        binding = self.binding
        if binding is None:
            return
        if job.kind is _Kind.EDIT and isinstance(job.key, EditRequest):
            binding.edit_failed(job.key, text)
        elif job.kind is _Kind.DRAFT and isinstance(job.key, int):
            self._draft_decoded(job.key, {"type": "error", "message": text})
        elif job.kind is _Kind.MATTE and isinstance(job.key, MatteJob) and self._live is not None:
            self._live.answer(job.key, Failed(MatteWorkerError(text)))
            self._schedule_render()
        elif job.kind is _Kind.SNAP and isinstance(job.key, SnapJob):
            binding.snap_failed(job.key, text)
        elif job.kind is _Kind.SPLIT and isinstance(job.key, SplitRequest):
            binding.split_failed(job.key, text)
        elif job.kind is _Kind.COMPARE and self._compare_renders is not None \
                and isinstance(job.key, RenderTicket):
            self._compare_renders.finish(job.key, {"type": "error", "message": text})
            self._compare_for = None
        elif job.kind in (_Kind.RENDER, _Kind.HATCH) and self._renders is not None \
                and isinstance(job.key, RenderTicket):
            self._renders.finish(job.key, {"type": "error", "message": text})
            revision = self._revisions.pop(job.key, None)
            if revision is not None and self._live is not None:
                self._live.failed(revision)
            self._set_notice(text)

    def on_reply(self, rid: int, reply: Mapping[str, Any]) -> None:
        """A reply to one of the page's requests; the window passes every one on."""
        kind = reply.get("type")
        finding = self._link.owned(rid)
        if finding is not None:
            self._found_reply(finding, rid, reply)
            return
        if rid in self._withdrawn:
            self._withdrawn_ended(rid, reply)
            return
        job = self._jobs.get(rid)
        if job is None:
            return
        if kind in _ENDS:
            del self._jobs[rid]
        binding = self.binding
        if binding is None:
            return
        if job.kind is _Kind.EDIT and isinstance(job.key, EditRequest):
            if kind == "error":
                binding.edit_failed(job.key, str(reply.get("message", "")))
            elif kind == "seg_mask":
                record = record_of(reply)
                if record is not None:
                    self._remember_asset(record)
                    binding.edited(job.key, record)
        elif job.kind is _Kind.DRAFT and isinstance(job.key, int) and kind in ("seg_mask",
                                                                                "error"):
            self._draft_decoded(job.key, reply)
        elif job.kind is _Kind.MATTE and isinstance(job.key, MatteJob) and kind in _ENDS:
            self._matted(job.key, reply)
        elif job.kind is _Kind.SNAP and isinstance(job.key, SnapJob) and kind in _ENDS:
            binding.snapped(job.key, job.key.answer(reply))
        elif job.kind is _Kind.SPLIT and isinstance(job.key, SplitRequest):
            if kind == "seg_split":
                self._split_reply(job.key, reply)
            elif kind == "error":
                binding.split_failed(job.key, str(reply.get("message", "")))
        elif job.kind is _Kind.EDGES and isinstance(job.key, EdgesJob):
            self._edges_reply(job.key, rid, reply)
        elif job.kind is _Kind.CHECK and isinstance(job.key, EdgesKey) and kind in _ENDS:
            self._checked(job.key, reply)
        elif job.kind is _Kind.COLORS and kind in _ENDS:
            self._colored(reply)
        elif job.kind is _Kind.RENDER and isinstance(job.key, RenderTicket) and kind in _ENDS:
            self._rendered(job.key, reply)
        elif job.kind is _Kind.COMPARE and isinstance(job.key, RenderTicket) and kind in _ENDS:
            self._compare_rendered(job.key, reply)
        elif job.kind is _Kind.HATCH and isinstance(job.key, RenderTicket) and kind in _ENDS:
            self._hatched(job.key, reply)
        if kind in _ENDS:
            self._ask_compare()              # the last of the page's work may have ended

    def _found_reply(self, finding: int, rid: int, reply: Mapping[str, Any]) -> None:
        """A find's or Find all's reply: progress, or its last reply for SegmentJobs."""
        kind = reply.get("type")
        if kind == "seg_progress":
            if reply.get("phase") == "points":
                self._scan_progress = (int(reply.get("done", 0)), int(reply.get("total", 0)))
                self.find_all_content.set_label(words.finding(*self._scan_progress))
                self.host.progress(*self._scan_progress)
                self._footer = _Footer.PROGRESS
            return
        if kind not in _ENDS:
            return
        self._link.ended(rid)
        # Its crops are read off the GTK thread; replies still apply in the order they came.
        entry = _Reply(self.binding, finding, reply)
        self._replies.append(entry)
        key = "candidates" if reply.get("candidates") else "objects"
        records = tuple(reply.get(key) or ())

        def loaded(result: object) -> None:
            if isinstance(result, Exception):
                _log.warning("can't read a Segment mask: %s", result)
                result = records             # its row then reads them, and says why it can't
            entry.reply = {**reply, key: list(result)} if records else reply
            entry.ready = _Ready.LOADED
            self._apply_replies()

        offmain.run(lambda: [preload(record) for record in records], loaded)

    def _apply_replies(self) -> None:
        """Apply each loaded reply in the order the worker sent them."""
        while self._replies and self._replies[0].ready is _Ready.LOADED:
            entry = self._replies.popleft()
            if entry.binding is not self.binding or self.binding is None:
                continue                     # for an image that has been closed since
            reply = entry.reply
            for record in reply.get("candidates") or reply.get("objects") or ():
                self._remember_asset(record)
            self.binding.reply({**reply, "id": entry.finding})

    def _remember_asset(self, record: Mapping[str, Any]) -> None:
        """A decode the worker published: its crops are files Result's recipe names as they are."""
        try:
            row = Row.from_record(0, "", record)
        except (KeyError, OSError, ValueError) as error:
            _log.warning("can't read a Segment mask: %s", error)
            return
        if record.get("mask"):
            self._assets[row.mask] = (record["mask"], row.alpha)
        asset = row.asset
        if self._store is not None and asset is not None:
            self._store.adopt(row.mask, asset.hit)
            if row.alpha is not None and asset.alpha:
                self._store.adopt(row.alpha, asset.alpha)

    def _asset_png(self, mask: HitMask, alpha: Any) -> str | None:
        asset = self._assets.get(mask)
        return asset[0] if asset is not None and asset[1] == alpha else None

    # ---------- the find draft ----------
    def _draft_changed(self) -> None:
        """Only the find draft changed: its bar, its words and its decode, never the scene.

        The document is the same, so neither the list nor Result is rebuilt.
        """
        binding = self.binding
        if binding is None:
            return
        self._sync_bar()
        self._sync_save()
        self._sync_status()
        self._sync_strip()
        draft = binding.find_draft
        if draft is None or not draft.decoding:
            self._stop_draft_decode()
        elif not binding.dragging_box() and self._shown is Visibility.SHOWN:
            # Each change restarts the wait: clicks or a box adjusted in a row ask only once.
            if self._draft_timer:
                GLib.source_remove(self._draft_timer)
            self._draft_timer = GLib.timeout_add(DRAFT_DELAY_MS, self._send_draft_decode)
        self.canvas.set_box_decode(BoxDecode.RUNNING if draft is not None and draft.decoding
                                   else BoxDecode.IDLE)
        self._sync_draft_note()
        self.canvas.rehover()

    def _send_draft_decode(self) -> bool:
        """The draft rested: decode it, in place of any decode of an older revision."""
        self._draft_timer = 0
        binding = self.binding
        draft = binding.find_draft if binding is not None else None
        if draft is None or not draft.decoding:
            return GLib.SOURCE_REMOVE
        self._drop_draft_decodes()
        revision, request = draft.revision, draft_request(draft.find())

        def go() -> None:
            current = self.binding.find_draft if self.binding is not None else None
            if current is not None and current.revision == revision:
                self._send({**self.host.seg_cleanup(), **request}, _Job(_Kind.DRAFT, revision))
        # While SAM loads, it waits; it goes the moment the model is ready.
        self._when_loaded(_DraftDecode(revision), go)
        return GLib.SOURCE_REMOVE

    def _sync_draft_note(self) -> None:
        """While SAM loads, the draft says it waits for the model, so it never looks lost."""
        binding = self.binding
        draft = binding.find_draft if binding is not None else None
        waiting = draft is not None and draft.decoding and self._load is _Load.LOADING
        note = words.DRAFT_WAITING if waiting else ""
        if note != self.canvas.draft_note:
            self.canvas.draft_note = note
            self.canvas.queue_box_redraw()

    def _stop_draft_decode(self) -> None:
        if self._draft_timer:
            GLib.source_remove(self._draft_timer)
            self._draft_timer = 0
        self._drop_draft_decodes()

    def _drop_draft_decodes(self) -> None:
        """Stop every draft decode out, or waiting for SAM: the draft moved on, or went."""
        self._queue = [(key, run) for key, run in self._queue
                       if not isinstance(key, _DraftDecode)]
        self._abandon([rid for rid, job in self._jobs.items() if job.kind is _Kind.DRAFT])

    def _draft_decoded(self, revision: int, reply: Mapping[str, Any]) -> None:
        """A draft decode's answer: its outline, if the draft is still the one it decoded."""
        binding = self.binding
        if binding is None:
            return
        if reply.get("type") == "error":
            self._set_notice(words.find_failed(str(reply.get("message", ""))))
            binding.draft_decoded(revision, ())
            return
        outline = tuple(tuple((float(x), float(y)) for x, y in poly)
                        for poly in reply.get("contour") or ())
        binding.draft_decoded(revision, outline)

    # ---------- the cut's hatch ----------
    def _clear_hatch(self) -> None:
        if self.canvas.hatch is not None:
            self.canvas.hatch = None
            self.canvas.queue_draw()

    def _ask_hatch(self, hover: Hover) -> None:
        """The hatch of the cut the badge names: rendered by the worker, exact and soft."""
        # Made here too: a Ctrl hover before Result's first render would get no hatch.
        binding, renders = self.binding, self._ensure_renders()
        after, action = hover.proposed, hover.action
        if binding is None or renders is None or after is None \
                or not isinstance(action, CutTarget):
            self._clear_hatch()
            return
        cutter = binding.pointer.doc.hard(action.cutter, Shape.AFTER_CUTS)
        box = (cutter.x, cutter.y, cutter.width, cutter.height)
        self._apply(renders.hatch(binding.pointer.doc, after, box), _Kind.HATCH)

    def _hatched(self, ticket: RenderTicket, reply: Mapping[str, Any]) -> None:
        renders = self._renders
        if renders is None or renders.finish(ticket, reply) is not Rendered.SHOWN:
            return
        x, y, width, height = (int(value) for value in reply["box"])
        try:
            with open(ticket.output, "rb") as stream:
                losses = stream.read()
        except OSError as error:
            _log.warning("can't read a Segment hatch: %s", error)
            return
        if not width or not height or len(losses) != width * height:
            self.canvas.hatch = None
        else:
            texture = Gdk.MemoryTexture.new(width, height, Gdk.MemoryFormat.A8,
                                            GLib.Bytes.new(losses.translate(_HATCH_ALPHA)),
                                            width)
            self.canvas.hatch = (texture, (x, y, width, height))
        self.canvas.queue_draw()

    # ---------- Result ----------
    def _schedule_render(self) -> None:
        if self._render_timer:
            GLib.source_remove(self._render_timer)
        self._render_timer = GLib.timeout_add(RENDER_DELAY_MS, self._render)

    def _render_document(self) -> Document | None:
        """The document Result shows: the one in history, with the edit's preview in place."""
        binding = self.binding
        return binding.previewed() if binding is not None else None

    def _ensure_renders(self) -> Renders | None:
        """The image's Renders, once there is an input file for the worker to read."""
        if self._renders is None and self._store is not None and self._folder is not None:
            source = self.host.segment_input()
            if source is None:
                return None
            renders_folder = os.path.join(self._folder, "renders")
            os.makedirs(renders_folder, exist_ok=True)
            self._renders = Renders(Path(renders_folder), source, self._store)
        return self._renders

    def _render(self) -> bool:
        """Result, through seg_render, with every matte solved so far: a revision per change."""
        self._render_timer = 0
        binding, live = self.binding, self._live
        document = self._render_document()
        if binding is None or live is None or document is None:
            return GLib.SOURCE_REMOVE
        renders = self._ensure_renders()
        if renders is None:
            self._input = _Input.WAITING      # until the window says it's written
            return GLib.SOURCE_REMOVE
        self._plan = plan = live.plan(document, binding.editing_shape())
        self._next_matte(plan)
        if live.quality.runs_vitmatte:
            # Before the empty case: Keep none cancels a refine still out.
            self._refine_edges(document)
            self._check_edges(document)
        if not document.contributors():
            # Renders and live matting forget what Result showed: keeping the same
            # again renders it again, and a render still out never fills the empty view.
            self._apply(renders.clear(Purpose.RESULT), _Kind.RENDER)
            live.clear()
            self.result.view.clear()
            self._sync()
            return GLib.SOURCE_REMOVE
        scene = self._scene_key(document, plan)
        wanted = live.want(live.revision(plan, scene))
        if wanted is None:
            self._sync()
            return GLib.SOURCE_REMOVE
        # While edges finish, Result keeps SAM's edges for every object, as the spec
        # says: some matted and some not looked half done. The final one has them all.
        mattes: dict[int, MatteAsset] = {}
        if wanted.stage is Stage.FINAL:
            mattes = {row: plan.solved[key] for row, key in wanted.mattes if key is not None}
        shown, alpha_of = self._as_shown(document, mattes)
        change = renders.result(shown, self._result_output(), alpha_of)
        self._apply(change, _Kind.RENDER, wanted)
        if change.send is None:
            # The same Result is on screen already: it is this revision's.
            shown = renders.shown(Purpose.RESULT)
            if shown is not None and renders.current(shown):
                live.rendered(wanted, shown.output)
        self._ask_compare()                  # waits on whatever this sent
        self._sync()
        return GLib.SOURCE_REMOVE

    def _edges_key(self, document: Document, scope: tuple[int, ...],
                   read_as: Mapping[int, int] | None = None, reads: _Reads = _Reads.AS_SHOWN
                   ) -> tuple[EdgesKey, Mapping[str, Any]] | None:
        """A refine's inputs (segment_matte.EdgesKey), and its recipes as seg_edges takes
        them: what it reads (segment_edges.basis), that without brush strokes when it has
        any, and each row's brush intent.

        A row whose refine shows reads its first k strokes; so does a row of the
        refine out, with the k it read, so strokes since paint on top (PLAN D5).
        ``reads`` FOLD_IN has the rows in ``scope`` (every row for ()) read all of
        theirs: Refine edge and Refine again fold in the strokes painted on top.
        ``read_as`` gives every row's k instead: a refine's own, for its answer.
        """
        if self._store is None or not document.contributors():
            return None
        binding, live = self.binding, self._live
        coverage = binding.snaps.coverage if binding is not None else Snaps().coverage
        held = {ident: edge.strokes for ident in document.rows
                if (edge := segment_edges.shown_edge(document, ident)) is not None
                and not (reads is _Reads.FOLD_IN and (not scope or ident in scope))}
        if live is not None:
            held.update(live.asked_held())
        if read_as is not None:
            held = dict(read_as)
        read = segment_edges.basis(document, held, self._decoded_alpha, coverage)
        recipe = compile_recipe(read, self._store)
        fields: dict[str, Any] = {"recipe": recipe.to_json()}
        intent = compile_intent(recipe, read, self._store, replayed_strokes, coverage)
        if intent:
            fields["intent"] = [row.to_json() for row in intent]
        base = None
        if any(replayed_strokes(row) for row in read.rows.values()):
            unstroked = compile_recipe(read, self._store, self._decoded_alpha)
            if unstroked.digest != recipe.digest:
                base = unstroked.digest
                fields["base"] = unstroked.to_json()
        if scope:
            fields["scope"] = list(scope)
        # Every row's k as the refine reads it, for its answer (D5).
        ks = tuple(sorted((ident, held.get(ident, segment_edges.strokes(document, ident)))
                          for ident in document.rows))
        _bg, _blur, quality = self.host.output_settings()
        return EdgesKey(recipe.digest, base, self.host.segment_input(), quality, scope,
                        ks), fields

    def _decoded_alpha(self, row: Row) -> Alpha | None:
        """A row's soft edge as its decode gave it, before its brush strokes: what a
        refine compares against to find the pixels the strokes raised. A piece of a
        Split's is its parent's decode, clipped (segment_partition)."""
        if not replayed_strokes(row) or row.asset is None or row.asset.alpha is None:
            return row.alpha
        alpha = self._mattes.get(row.asset.alpha)
        if alpha is None:
            with open(row.asset.alpha, "rb") as stream:
                alpha = Alpha(*row.asset.alpha_box, stream.read())
            self._mattes[row.asset.alpha] = alpha
            if self._store is not None:
                self._store.adopt(alpha, row.asset.alpha)
        if row.partition is None:
            return alpha
        key = row.asset.alpha, row.partition.digest
        clipped = self._clipped.get(key)
        if clipped is None:
            width, height = self._size()
            coverage = self.binding.snaps.coverage if self.binding is not None else \
                Snaps().coverage
            clipped = through_partition(row, row.mask, alpha, width, height, coverage)[1]
            self._clipped[key] = clipped
        return clipped

    def _refine_edges(self, document: Document) -> None:
        """Refined and Finest: cancel a refine its rows changed under, and send the one asked
        for."""
        live, source = self._live, self.host.segment_input()
        if live is None or source is None:
            return
        scope = live.asked_scope()
        found = (self._edges_key(document, scope, reads=_Reads.FOLD_IN)
                 if scope is not None else None)
        key, fields = found if found is not None else (None, {})
        stale = live.at(key)
        if stale is not None:
            # An edit never waits for, nor reruns, ViTMatte: "Refine again" does.
            self._abandon([rid for rid, sent in self._jobs.items() if sent.key == stale])
            live.edges_lost()
            if self._stopping == stale:
                self._stopping = None
        job = live.next_edges()
        if job is None:
            return
        self._files += 1
        stem = os.path.join(self._folder or self.host.tmpdir, "renders", f"edges-{self._files}")
        request = {"op": "seg_edges", **fields, "input": source,
                   "edge": job.key.quality.value, "rows": stem, "band": stem + ".band.png"}
        if self._edges_on is EdgesDevice.CPU:
            request["device"] = EdgesDevice.CPU.value
        # "Run on the CPU" covers this one refine: the next tries the GPU first again.
        self._edges_on = EdgesDevice.AUTO
        if self._send(request, _Job(_Kind.EDGES, job)) < 0:
            live.edges_lost()
            return
        if self._save_when is _SaveWhen.NEXT:
            self._save_when = job.key
        # A newer refine supersedes the last one's warning.
        self._dismiss(self._warning)
        self._warning = None
        self._phase = Phase.PREPARE
        self._edge_wait = ""
        # Result keeps what it shows; the shimmer plays along the band once it's known.
        self.result.view.keep_previous()

    def _check_edges(self, document: Document) -> None:
        """Refined and Finest: ask whether the refines objects show still read the same
        (seg_edges "check"), once per state of what they read. Each shows meanwhile."""
        live, source = self._live, self.host.segment_input()
        if live is None or source is None:
            return
        shown = [ident for ident in document.rows
                 if segment_edges.shown_edge(document, ident) is not None]
        if live.edges_in_flight is not None:
            # A refine out answers for its rows; its answer is checked after.
            return
        if not shown:
            # Nothing to ask the worker; a refine an edit took away is out of date still.
            self._stale_from(document, {})
            return
        found = self._edges_key(document, tuple(shown))
        if found is None:
            return
        key, fields = found
        keys = self._checks.get(key)
        if keys is not None:
            self._stale_from(document, keys)
            return
        if self._check_out is not None:
            if self._check_out == key:
                return
            self._abandon([rid for rid, sent in self._jobs.items()
                           if sent.kind is _Kind.CHECK])
        self._files += 1
        stem = os.path.join(self._folder or self.host.tmpdir, "renders", f"check-{self._files}")
        request = {"op": "seg_edges", **fields, "input": source, "check": True,
                   "edge": key.quality.value, "band": stem + ".band.png"}
        if self._send(request, _Job(_Kind.CHECK, key)) >= 0:
            self._check_out = key

    def _checked(self, key: EdgesKey, reply: Mapping[str, Any]) -> None:
        """A check's answer: the shown refines whose keys changed are out of date."""
        if self._check_out == key:
            self._check_out = None
        if reply.get("type") != "seg_edges_check":
            return
        self._checks[key] = {int(row["id"]): str(row["key"]) for row in reply.get("rows", ())}
        while len(self._checks) > _CHECKS_KEPT:
            del self._checks[next(iter(self._checks))]
        document = self._render_document()
        live = self._live
        if document is not None and live is not None and live.quality.runs_vitmatte:
            # Only the rows' words and the slot change: nothing renders again.
            self._check_edges(document)

    def _stale_from(self, document: Document, keys: Mapping[int, str]) -> None:
        live = self._live
        if live is None:
            return
        changed = frozenset(ident for ident in document.rows
                            if (edge := segment_edges.shown_edge(document, ident)) is not None
                            and keys.get(ident, edge.key) != edge.key)
        # And the refines an edit took away: they show SAM's edge now.
        stale = changed | segment_edges.dropped(document)
        if stale != live.stale:
            live.stale = stale
            self._sync()

    def _colored(self, reply: Mapping[str, Any]) -> None:
        """seg_colors answered: the next render reads the colors it brought."""
        self._colors_out = None
        if reply.get("type") == "seg_colors":
            self._colors_round += 1
            self._schedule_render()

    def _ask_colors(self, recipe: object, reply: Mapping[str, Any]) -> None:
        """A refined render showed colors from before on some tiles: estimate them now, on
        the colors lane, and render again once they land. Save waits meanwhile."""
        live, renders = self._live, self._renders
        if live is None or renders is None or reply.get("colors_pending") is None:
            return
        live.colors_pending = int(reply.get("colors_pending") or 0)
        if not live.colors_pending or self._colors_out is not None:
            return
        request = {"op": "seg_colors", "recipe": recipe, "input": renders.source}
        rid = self._send(request, _Job(_Kind.COLORS))
        if rid >= 0:
            self._colors_out = rid

    def _output(self) -> Output:
        bg, blur, _quality = self.host.output_settings()
        # The strength matters only for a blurred background; elsewhere it'd re-render for nothing.
        return Output(bg, blur if bg == BLUR_BACKGROUND else None)

    def _scene_key(self, document: Document, plan: MattePlan) -> object:
        """What a Result revision shows besides its mattes: its recipe, with SAM's edges,
        and the strokes _alpha_of replays onto each matte. On Refined and Finest, the
        recipe as the objects show, each refined edge in it, and the colors' round.

        A stroke can change a matte and leave SAM's edge as it was, such as
        paint in where SAM's edge is already opaque: it renders all the same.
        """
        assert self._store is not None
        replayed = tuple((row, replayed_strokes(document.row(row))) for row, _key in plan.leaves)
        live = self._live
        if live is not None and live.quality.runs_vitmatte:
            shown, alpha_of = self._as_shown(document, {})
            return (compile_recipe(shown, self._store, alpha_of).digest, self._result_output(),
                    replayed)
        return compile_recipe(document, self._store).digest, self._output(), replayed

    def _result_output(self) -> Output:
        """Result's Output: on Refined and Finest, with its colors (as many rounds in)."""
        live = self._live
        if live is not None and live.quality.runs_vitmatte:
            return replace(self._output(), colors=self._colors_round)
        return self._output()

    def _as_shown(self, document: Document, mattes: Mapping[int, MatteAsset]
               ) -> tuple[Document, Callable[[Row], Alpha | None]]:
        """The document as Result draws it, and each row's soft edge in it: on Refined and
        Finest, each object's refined edge where it has one (segment_edges.shown)."""
        alpha_of = self._alpha_of(document, mattes)
        live = self._live
        if live is None or not live.quality.runs_vitmatte:
            return document, alpha_of
        assert self._store is not None
        key = (compile_recipe(document, self._store).digest,
               tuple(sorted((ident, edge.key, edge.strokes)
                            for ident, edge in segment_edges.edged(document).items())))
        known = self._shown_cache
        if known is not None and known[0] == key and not mattes:
            return known[1]
        binding = self.binding
        coverage = binding.snaps.coverage if binding is not None else Snaps().coverage
        found = segment_edges.shown(document, alpha_of, coverage)
        if not mattes:
            # Painting the strokes on top runs in Python: once per document state.
            self._shown_cache = key, found
        return found

    def _alpha_of(self, document: Document,
                  mattes: Mapping[int, MatteAsset]) -> Callable[[Row], Alpha | None]:
        """Each row's soft edge for Result: its matte with its strokes replayed, else its own."""
        width, height = document.width, document.height
        binding = self.binding
        coverage = binding.snaps.coverage if binding is not None else Snaps().coverage

        def alpha_of(row: Row) -> Alpha | None:
            matte = mattes.get(row.id)
            if matte is None:
                return row.alpha             # SAM's edge, with Edit shape's strokes in it
            solved = self._matte_alpha(matte)
            return strokes_on(row, solved, width, height, coverage)
        return alpha_of

    def _matte_alpha(self, matte: MatteAsset) -> Alpha | None:
        """A solved matte's soft edge, read once; the recipe names its file as it is."""
        if matte.path is None:
            return Alpha(0, 0, 0, 0, b"")       # a matte with no pixels: nothing of the edge
        alpha = self._mattes.get(matte.path)
        if alpha is None:
            with open(matte.path, "rb") as stream:
                alpha = Alpha(*matte.box, stream.read())
            self._mattes[matte.path] = alpha
            if self._store is not None:
                self._store.adopt(alpha, matte.path)
        return alpha

    def _apply(self, change: RenderChange, kind: _Kind,
               revision: ResultRevision | None = None) -> None:
        """Send a render a change asks for, and stop the one it supersedes."""
        if change.cancel is not None:
            self._abandon([rid for rid, job in self._jobs.items() if job.key == change.cancel])
        if change.send is not None:
            ticket = change.send.ticket
            if revision is not None:
                self._revisions[ticket] = revision
                self._recipes[ticket] = change.send.request.get("recipe")
            self._send(dict(change.send.request), _Job(kind, ticket))

    def _rendered(self, ticket: RenderTicket, reply: Mapping[str, Any]) -> None:
        renders, live = self._renders, self._live
        revision = self._revisions.pop(ticket, None)
        recipe = self._recipes.pop(ticket, None)
        if renders is None or live is None:
            return
        outcome = renders.finish(ticket, reply)
        if outcome is Rendered.SHOWN and revision is not None and revision.level.runs_vitmatte:
            # Shown at once with the colors it has; the rest follow on their own lane.
            self._ask_colors(recipe, reply)
        if outcome is Rendered.FAILED:
            message = str(reply.get("message") or "Couldn't update the result")
            if revision is not None:
                # A canceled render isn't a failure to tell: only an error stops refining.
                cause = MatteWorkerError(message) if reply.get("type") == "error" else None
                live.failed(revision, cause)
            self._set_notice(message)
        if outcome is not Rendered.SHOWN:
            self._sync()
            return

        def shown(loaded: object) -> None:
            if not renders.current(ticket):
                return                       # a newer render took its place meanwhile
            if revision is not None and _shown(loaded):
                # Only now is it Result's: Save writes what's on screen, never sooner.
                live.rendered(revision, ticket.output)
                self._sync_compare(ticket)
                fresh = self._fresh
                if fresh is not None and revision.level.runs_vitmatte \
                        and ticket not in fresh.before_it:
                    # A refine's first showing (a render asked before it landed isn't
                    # it); not an undo back onto it, nor a new background.
                    self._fresh = None
                    self._refined_shown(revision, fresh.edges, fresh.level)
                    if fresh.edges.key == self._save_when:
                        # "Save when refined": its refine is on screen now. Save goes
                        # once it's ready: the colors may still be on their way.
                        self._save_when = _SaveWhen.SHOWN
            self._sync()
        self.result.view.load_file_async(ticket.output, transform=_keep_transform(),
                                         done=shown)
        self._sync()

    # ---------- Compare: Result at Off ----------
    def _off_key(self) -> str | None:
        """The render key of Result as it is, at Off: the model's own edges, no refine."""
        renders, document = self._renders, self._render_document()
        if renders is None or document is None:
            return None
        return renders.result_key(document, self._output(), self._alpha_of(document, {}))

    def _sync_compare(self, ticket: RenderTicket) -> None:
        """Result just showed ``ticket``: find Compare's picture for it.

        A render at Off is its own; the last one seen serves while Result is the
        same, and else Compare gets one rendered on its own lane (a refine
        restored from the cache, a background changed since)."""
        off_key = self._off_key()
        self._compare_for = None
        if off_key is None:
            return
        if ticket.key == off_key:
            self._off_seen = (off_key, self.result.view.shown_texture())
            self.result.view.set_before(None)
            return
        if self._off_seen is not None and self._off_seen[0] == off_key:
            self.result.view.set_before(self._off_seen[1])
            return
        self.result.view.set_before(None)
        self._compare_for = off_key
        self._ask_compare()

    def _ask_compare(self) -> None:
        """Send Compare's render, once nothing else of the page's is out or about to go.

        The worker takes requests in order: sent any sooner, Compare's picture
        would hold up the edit, find or render Result waits for. Anything the
        page sends after it takes it back out of the queue (_yield_compare)."""
        off_key = self._compare_for
        if (off_key is None or self._render_timer or self._jobs or self._link.busy()
                or self._replies):
            return
        document = self._render_document()
        compare = self._ensure_compare_renders()
        if document is None or compare is None or self._off_key() != off_key:
            self._compare_for = None         # Result changed since: its own render asks
            return
        change = compare.result(document, self._output(), self._alpha_of(document, {}))
        self._apply(change, _Kind.COMPARE)
        shown = compare.shown(Purpose.RESULT)
        if change.send is None and shown is not None and compare.current(shown):
            # Rendered already, for a Result shown before this one.
            self._load_compare(shown)

    def _yield_compare(self) -> None:
        """The page sends something else: Compare's render out goes back to waiting."""
        compare = self._compare_renders
        rids = [rid for rid, job in self._jobs.items() if job.kind is _Kind.COMPARE]
        for rid in rids:
            ticket = self._jobs[rid].key
            if compare is not None and isinstance(ticket, RenderTicket):
                # Unsent as far as its lane knows: the next ask sends it again. Its
                # file goes with its last reply, not now: the worker may be writing it.
                compare.withdraw(ticket)
        self._abandon(rids)

    def _ensure_compare_renders(self) -> Renders | None:
        if self._compare_renders is None and self._renders is not None:
            self._compare_renders = Renders(self._renders.folder, self._renders.source,
                                            self._renders.assets)
        return self._compare_renders

    def _compare_rendered(self, ticket: RenderTicket, reply: Mapping[str, Any]) -> None:
        compare = self._compare_renders
        if compare is None or compare.finish(ticket, reply) is Rendered.STALE:
            return
        if self._compare_for == ticket.key:
            # Asked once: a failed one leaves Compare off rather than ask again.
            self._compare_for = None
        if compare.current(ticket):
            self._load_compare(ticket)

    def _load_compare(self, ticket: RenderTicket) -> None:
        compare = self._compare_renders

        def loaded(texture: Any) -> None:
            if (compare is None or compare is not self._compare_renders
                    or isinstance(texture, Exception)):
                return
            if not compare.current(ticket):
                return                       # a newer one took its place meanwhile
            self._off_seen = (ticket.key, texture)
            if self._off_key() == ticket.key:
                self.result.view.set_before(texture)
                self._sync()
        load_texture_async(ticket.output, loaded)

    def _next_matte(self, plan: MattePlan) -> None:
        """Send the next edge to solve: one at a time, so a decode can go between them."""
        live = self._live
        source = self.host.segment_input()
        if live is None or source is None:
            return
        job = live.next_job(plan)
        if job is not None:
            if self._send(job.request(source), _Job(_Kind.MATTE, job)) < 0:
                live.lost()

    def _matted(self, job: MatteJob, reply: Mapping[str, Any]) -> None:
        live = self._live
        if live is None:
            return
        live.answer(job, job.answer(reply))
        self._schedule_render()

    def _edge_status(self) -> tuple[Edges, Progress, EdgeQuality]:
        """How Result's edges are going (segment_matte.Edges), its count, and the level."""
        live, plan = self._live, self._plan
        _bg, _blur, quality = self.host.output_settings()
        if live is None or plan is None or quality is EdgeQuality.OFF:
            # With the edges Off there are none to finish, whatever a plan still says.
            return Edges.OFF, Progress(0, 0), quality
        status = live.status(plan)
        return status.edges, status.progress, quality

    def _sync_result_state(self) -> None:
        binding = self.binding
        edges, progress, quality = self._edge_status()
        refines = quality.runs_vitmatte
        if binding is not None and binding.editing is not None \
                and not (edges is Edges.FINISHING and refines):
            # A refine out in Edit shape (Refine edge there) says how it goes instead.
            text = binding.edit_preview_text()
        elif self._stopping is not None:
            text = edgequality.STOPPING
        elif self._edge_wait and edges is Edges.FINISHING:
            text = self._edge_wait
        elif edges is Edges.FINISHING and refines:
            scope = self._live.asked_scope() if self._live is not None else None
            named = [ident for ident in scope or () if binding is not None
                     and ident in binding.document.rows]
            if named and binding is not None:
                # A refine of some objects names them, in every phase.
                text = words.refining(binding.document, named, self._phase,
                                      self._refine_kernels, *self._phase_count())
            elif self._phase is Phase.REFINE and self._refine_kernels is Kernels.COMPILING:
                text = edgequality.preparing_gpu(quality)
            else:
                text = edgequality.refine_stage(quality, self._phase, *self._phase_count())
        elif refines and edges is Edges.FINISHED and self._live is not None \
                and self._live.colors_pending:
            text = Wait.FINISHING_COLORS.value
        elif edges is Edges.FINISHING:
            text = words.finishing_edges(progress.done, progress.total)
        elif refines and edges in _UNREFINED:
            text = edgequality.unrefined(quality, _UNREFINED[edges])
        else:
            text = {Edges.PAUSED: "Edges unfinished",
                    Edges.FAILED: "Couldn't finish edges"}.get(edges, "")
        # Every stage goes to the footer; Result's header keeps the Edges button and slot.
        self._edge_stage = text
        self.edges_button.set_tooltip_text(
            text if edges is Edges.FINISHING else EDGES_TIP)
        self._sync_edges_bar(edges, progress, quality)
        self.edges_button.show_level(quality)
        self._sync_slot(edges, quality)
        # As the old page did: Result shimmers while its edges are matted. On Refined and
        # Finest, along the band only: it starts once the worker says where (set_scan_band).
        if not refines or edges is not Edges.FINISHING:
            self.result.view.set_scanning(edges is Edges.FINISHING)
            self.canvas.stop_band()
        live = self._live
        if self._save_when is _SaveWhen.SHOWN:
            self._save_once_ready()
        landed = self._fresh is not None and self._fresh.edges.key == self._save_when
        waiting = self._save_when is _SaveWhen.NEXT and live is not None \
            and isinstance(live.asked, Asked)
        shown = self._save_when is _SaveWhen.SHOWN
        if self._save_when is not None and not landed and not waiting and not shown and (
                live is None or live.asked != self._save_when
                or edges not in (Edges.FINISHING, Edges.FINISHED)):
            # Stopped, failed, edited, another level or image: the pending Save is off.
            if edges is Edges.FAILED:
                # Only the failure is news: the user did the rest themselves. Try
                # again asks Save's question anew, beside the slot's Refine again.
                self.host.save_failed(words.SAVE_DROPPED, words.SAVE_DROPPED_WHY,
                                      lambda: self.save() and None)
            self._save_when = None
        self.result_toggle.set_label("Result • Preview edit" if binding is not None
                                     and binding.editing is not None else "Result")

    def _save_once_ready(self) -> None:
        """"Save when refined" with its refine on screen: Save goes through once it's
        ready, the refined colors in and the last render shown. Anything else (an edit,
        another level) drops it."""
        state = self._save_state()
        if isinstance(state, SaveReady) and self.can_save():
            self._save_when = None
            GLib.idle_add(lambda: self.save() and False)
        elif not isinstance(state, SaveReady) and not (
                isinstance(state, SaveWaiting) and state.reason in _SAVE_ON_THE_WAY):
            self._save_when = None

    def _phase_count(self) -> tuple[int, int]:
        """The refine's count in its phase: tiles while refining, else the phase's own."""
        live = self._live
        if self._phase is Phase.REFINE and live is not None:
            return live.refining.done, live.refining.total
        return self._counts.done, self._counts.total

    def _sync_edges_bar(self, edges: Edges, progress: Progress, quality: EdgeQuality) -> None:
        """The Edges button's bar: a pulse from the click, then the tiles and the colors;
        a pulse again while it stops."""
        if edges is not Edges.FINISHING and self._stopping is None:
            if self._bar is not _Bar.HIDDEN:
                self._edges_motion.fade_out()
                self._bar = _Bar.HIDDEN
            return
        fraction: float | None = None
        if not quality.runs_vitmatte:
            if progress.total:
                fraction = progress.done / progress.total
        elif self._phase in (Phase.REFINE, Phase.COLORS) and self._stopping is None:
            done, total = self._phase_count()
            if total:
                share = done / total
                fraction = (REFINE_SHARE * share if self._phase is Phase.REFINE
                            else REFINE_SHARE + (1 - REFINE_SHARE) * share)
        if fraction is not None:
            self._edges_motion.move_to(fraction)
            self._bar = _Bar.FRACTION
        elif self._bar is not _Bar.PULSE:
            self._edges_motion.unknown()
            self._bar = _Bar.PULSE

    def _sync_slot(self, edges: Edges, quality: EdgeQuality) -> None:
        """The action slot: whichever of its actions makes sense now (edgesbutton.Slot)."""
        if quality is EdgeQuality.OFF:
            self.slot.show_action(Slot.COMPARE, Offer.DISABLED)
        elif self._stopping is not None:
            # "Stopping…": nothing to do until the worker answers.
            self.slot.show_action(Slot.STOP, Offer.DISABLED)
        elif edges is Edges.FINISHING:
            self.slot.show_action(Slot.STOP, Offer.ENABLED)
        elif quality.runs_vitmatte and edges in _UNREFINED:
            self.slot.show_action(Slot.REFINE_AGAIN, Offer.ENABLED)
        elif edges is Edges.PAUSED:
            self.slot.show_action(Slot.RESUME, Offer.ENABLED)
        elif edges is Edges.FAILED:
            self.slot.show_action(Slot.RETRY, Offer.ENABLED)
        else:
            self.slot.show_action(
                Slot.COMPARE,
                Offer.ENABLED if self.result.view.has_before() else Offer.DISABLED)

    def _stoppable(self) -> bool:
        """Whether Stop (or Esc) has something to stop: a refine, or Soft's edges finishing."""
        edges, _progress, _quality = self._edge_status()
        return edges is Edges.FINISHING and self._stopping is None

    def stop_edges(self) -> bool:
        """Stop, or Esc: the refine out, or Soft's edges finishing, stop; the level stays.

        A refine says "Stopping…" until the worker answers. False when nothing runs.
        """
        live = self._live
        if live is None or not self._stoppable():
            return False
        job = live.cancel()
        if isinstance(job, EdgesJob):
            rid = next((rid for rid, sent in self._jobs.items() if sent.key == job), None)
            if rid is not None:
                self._stopping = job
                self.host.cancel_segment(rid)
        elif job is not None:
            # Soft's matte out: what's solved stays; Resume goes on from there.
            self._abandon([rid for rid, sent in self._jobs.items() if sent.key == job])
            live.lost()
        self._schedule_render()
        self._sync()
        return True

    def _resume_edges(self) -> None:
        """Soft's Resume, or Retry after a failure."""
        live = self._live
        if live is None:
            return
        live.resume()
        self._schedule_render()
        self._sync()

    def _edges_button(self) -> None:
        """The seg.edges action: Stop, or Resume or Retry, as the slot offers."""
        if not self.stop_edges():
            self._resume_edges()

    def refine_again(self, scope: tuple[int, ...] = ()) -> None:
        """Refine again: refine ``scope`` as it is now (every row Result reads by default).
        Finished tiles come from the cache."""
        live = self._live
        if live is None:
            return
        self._refine_from = live.snapshot()
        live.refine_now(scope)
        self._schedule_render()
        self._sync()

    def refine_edge(self, ident: int) -> None:
        """Refine edge (menu, R): refine this object alone. At Off or Soft it sets Edges to
        Refined first; the other objects keep SAM's edges until "Refine again"."""
        live, binding = self._live, self.binding
        if live is None or binding is None or ident not in binding.document.rows:
            return
        unavailable = self.host.vitmatte_unavailable()
        if unavailable is not None:
            # R, as the grayed-out menu item and button say: a refine here can't run.
            if self.host.gpu_support() is GpuLink.SHOWN:
                self.host.toast(words.refine_unavailable(unavailable), GPU_SUPPORT,
                                self.host.open_gpu_support)
            else:
                self.host.toast(words.refine_unavailable(unavailable))
            return
        editing = binding.editing
        if editing is not None:
            # Inside Edit shape, R and the bar's button refine the edited object as the edit
            # shows it (previewed): an edit step, once it lands.
            if editing.preview is None:
                return
            ident = editing.target
        document = binding.previewed() if editing is not None else binding.document
        if not any(document.depends(kept, ident) for kept in document.contributors()):
            # Nothing of it in Result: no level changes, nothing runs, and the toast says why.
            self.host.toast(words.refine_hidden(document, ident))
            return
        if not live.quality.runs_vitmatte:
            before = live.snapshot()
            self._restoring = before          # the level change itself refines nothing
            try:
                self.host.set_edge_quality(EdgeQuality.REFINED)
            finally:
                self._restoring = None
            self._refine_from = before
            live.refine_now((ident,))
        else:
            self.refine_again((ident,))
            return
        self._schedule_render()
        self._sync()

    def _refined_shown(self, revision: ResultRevision, edges: EdgesArtifact,
                       before: RefineState | None) -> None:
        """A refine a reply made just reached the screen: the reveal, and the toast."""
        self.result.view.reveal_from_previous()
        if edges.see_through > edgequality.SEE_THROUGH_WARN:
            # It stays until the user answers or dismisses it, or a newer refine or image
            # supersedes it: a broken drawing is easy to miss.
            self._warning = self.host.edges_toast(
                revision.level, edgequality.see_through(revision.level),
                edgequality.BACK_TO_SOFT, lambda: self.host.set_edge_quality(EdgeQuality.SOFT),
                timeout=edgequality.STAYS)
            return
        live, binding = self._live, self.binding
        if before is None or live is None or binding is None:
            return
        step, edit_step = self._accepted, self._accepted_edit
        asked = edges.key.scope or tuple(row.ident for row in edges.rows
                                          if row.ident in binding.document.rows
                                          and binding.document.eye(row.ident) is Eye.ON)
        text = words.edge_refined(binding.document, asked or [row.ident for row in edges.rows])

        def undo() -> None:
            self._undo_refine(live, before, step, edit_step)
        self._edges_toast = self.host.edges_toast(
            revision.level, text, edgequality.UNDO, undo, timeout=edgequality.REFINED_TOAST_S)

    def _undo_refine(self, live: LiveMatting, before: RefineState, step: int | None,
                     edit_step: int | None) -> None:
        """The refine toast's Undo: the refine's step taken back (Ctrl+Z's, or Edit's Undo
        for one made in Edit shape), and the level it started from, refining nothing."""
        binding = self.binding
        if live is not self._live or binding is None:
            return                          # another image is open now
        self._edges_toast = None
        slots = binding.session.history.slots
        editing = binding.editing
        if (edit_step is not None and editing is not None
                and editing.edit.revision == edit_step):
            binding.undo()
        elif step is not None and editing is None and slots and slots[-1].seq == step:
            binding.undo()
        self._restoring = before
        try:
            self.host.set_edge_quality(before.level)
        finally:
            self._restoring = None
        self._schedule_render()
        self._sync()

    def _edges_reply(self, job: EdgesJob, rid: int, reply: Mapping[str, Any]) -> None:
        """A refine's replies: its phases (the band among them), a wait, a question, its end."""
        live = self._live
        if live is None:
            return
        kind = reply.get("type")
        if kind == "seg_progress":
            phase = Phase.of(reply.get("phase"))
            band = reply.get("band")
            if phase is Phase.BAND and isinstance(band, Mapping):
                self.result.view.set_scan_band(band["path"], band["box"])
                self.canvas.set_scan_band(band["path"], tuple(band["box"]))
            done, total = int(reply.get("done") or 0), int(reply.get("total") or 0)
            if phase is Phase.REFINE:
                live.refining = Progress(done, total)
                self._refine_kernels = Kernels.of_progress(reply)
            self._phase = phase
            self._counts = Progress(done, total)
            self._edge_wait = ""
            self._sync()
            return
        if kind == "edge_waiting":
            self._edge_wait = edgequality.waiting_for(str(reply.get("for") or ""))
            self._sync()
            return
        if kind == "edge_ask_cpu":
            self._jobs.pop(rid, None)
            live.edges_answer(job, Canceled.CANCELED)
            live.cancel()
            if self._stopping == job:
                self._stopping = None
            seconds = int(reply.get("seconds") or 0)
            before = self._refine_from

            def run_on_cpu() -> None:
                self._edges_on = EdgesDevice.CPU
                self.refine_again(job.key.scope)
                # Its Undo still goes back to before the refine the user first asked for.
                self._refine_from = before
            self.host.toast(edgequality.ask_cpu(job.key.quality, str(reply.get("reason") or "")),
                            edgequality.run_on_cpu(seconds), run_on_cpu, timeout=edgequality.STAYS)
            self._sync()
            return
        if kind not in _ENDS:
            return
        self._edge_wait = ""
        stopped = self._stopping == job
        if stopped:
            self._stopping = None
        answer: EdgesArtifact | Canceled | Failed
        if kind == "seg_edges":
            rows = tuple(
                RefinedRow(int(row["id"]), str(row["key"]), row.get("alpha"),
                           tuple(row["box"]) if row.get("box") else None)
                for row in reply.get("rows", ()))
            answer = EdgesArtifact(job.key, rows, float(reply.get("see_through") or 0.0))
        elif kind == "seg_canceled" or stopped:
            # After Stop, a worker that errors on its way out stopped all the same.
            answer = Canceled.CANCELED
        else:
            answer = Failed(MatteWorkerError(str(reply.get("message", kind))))
        if (live.edges_answer(job, answer) is Outcome.APPLIED
                and isinstance(answer, EdgesArtifact)):
            # Only a refine a reply made gets the reveal and the toast, once. Set first:
            # the step it records syncs the page, and a "Save when refined" waits for it.
            self._fresh = _Fresh(answer, self._refine_from, frozenset(self._revisions))
            before = self.canvas.scene
            if self._accept(answer):
                # Source shows the new edge now: its overlay fades over from the one before.
                self.canvas.reveal_edges(before)
                seconds = reply.get("seconds")
                if isinstance(seconds, (int, float)) and seconds > 0:
                    self.host.refined_in(job.key.quality, float(seconds))
            else:
                # Its rows changed under it: shown out of date, never on a changed shape.
                live.asked = job.key
                self._fresh = None
        self._schedule_render()
        self._sync()

    def _accept(self, answer: EdgesArtifact) -> bool:
        """A refine's edges go to their rows, one Undo step; False when the rows it read
        changed since (PLAN D5: strokes added meanwhile only paint on top)."""
        binding, live = self.binding, self._live
        if binding is None or live is None:
            return False
        editing = binding.editing
        # Inside Edit shape, a refine read the edit as it shows (previewed).
        document = binding.previewed() if editing is not None else binding.document
        ks = dict(answer.key.held)
        found = self._edges_key(document, answer.key.scope, ks)
        if found is None or found[0].recipe != answer.key.recipe:
            return False
        edges: dict[int, AcceptedEdge] = {}
        for row in answer.rows:
            if row.ident not in document.rows:
                continue
            k = ks.get(row.ident, segment_edges.strokes(document, row.ident))
            if row.path is not None and row.box is not None:
                with open(row.path, "rb") as stream:
                    alpha = Alpha(*row.box, stream.read())
                if self._store is not None:
                    # Recipes name the worker's own file; it's never written again.
                    self._store.adopt(alpha, row.path)
            elif row.ident in document.groups and not k:
                # A group without edits: its parts carry its edge; the row says it's refined.
                alpha = Alpha(0, 0, 0, 0, b"")
            else:
                continue                    # nothing of it to keep: SAM's stays
            edges[row.ident] = AcceptedEdge(alpha, k, segment_edges.own_basis(document,
                                                                              row.ident, k),
                                            row.key, answer.key.quality.value)
        live.stale = live.stale - set(edges)
        self._accepted = self._accepted_edit = None
        if editing is not None:
            # A refine in Edit is an edit step, every row it touched with it (a group's
            # parts, the edited object's cutters): Edit's Undo and Discard take it back.
            self._accepted_edit = binding.edit_refined(edges) if edges else None
            before = self._refine_from
            if (self._accepted_edit is not None and before is not None
                    and before.level is not answer.key.quality):
                self._edit_levels.append((edges, (before.level, answer.key.quality)))
            return self._accepted_edit is not None
        slot = binding.accept_edges(edges, answer.key.scope)
        self._accepted = slot.seq if slot is not None else None
        before = self._refine_from
        if slot is not None and before is not None and before.level is not answer.key.quality:
            self._step_levels[slot.seq] = (before.level, answer.key.quality)
        return slot is not None

    def _matting_off(self) -> None:
        """Edges unfinished's Edge quality Off: the window's own level, set to Off."""
        self.host.set_edge_quality(EdgeQuality.OFF)

    def _save_state(self) -> SaveReady | SaveWaiting | None:
        """What Save would write now, or why it waits (segment_matte)."""
        binding, live = self.binding, self._live
        document = self._render_document()
        if binding is None or live is None or document is None or self._store is None:
            return None
        plan = self._plan or live.plan(document, binding.editing_shape())
        return live.save(document, plan, self._scene_key(document, plan),
                         binding.editing_shape())

    def save(self) -> bool:
        """Save writes exactly what Result shows: the final render on screen.

        On Refined or Finest while Result shows the model's edges (a refine
        running, stopped, failed or out of date), it asks first: "Save when
        refined" saves once the refine is on screen, refining first when none
        runs; "Save as shown" saves the model's edges on screen. Never old
        edges, and never a silent wait.
        """
        state = self._save_state()
        _bg, _blur, quality = self.host.output_settings()
        if (quality.runs_vitmatte and isinstance(state, SaveWaiting)
                and state.reason in _REFINE_WAITS):
            self._ask_save(quality, _SAVE_WHY[state.reason])
            return True
        if not isinstance(state, SaveReady) or not self.can_save():
            return False
        return self._save_artifact(state.artifact)

    def _shown_is_current(self) -> bool:
        """Whether Result on screen is Result as it is now (with the model's edges)."""
        binding, live = self.binding, self._live
        document = self._render_document()
        if binding is None or live is None or document is None or live.shown is None:
            return False
        plan = self._plan or live.plan(document, binding.editing_shape())
        return live.shown.revision == live.revision(plan, self._scene_key(document, plan))

    def _ask_save(self, quality: EdgeQuality, why: Unrefined) -> None:
        heading, body = edgequality.save_question(quality, why)
        dialog = Adw.AlertDialog(heading=heading, body=body)
        dialog.add_response("cancel", "Cancel")
        dialog.add_response("shown", edgequality.SAVE_AS_SHOWN)
        dialog.add_response("refined", edgequality.SAVE_WHEN_REFINED)
        dialog.set_response_appearance("refined", Adw.ResponseAppearance.SUGGESTED)
        # Only Result as it is: while a render is still on its way, there's nothing to save.
        dialog.set_response_enabled("shown", self._shown_is_current())
        dialog.set_default_response("refined")
        dialog.set_close_response("cancel")
        live = self._live

        def answered(_dialog: Adw.AlertDialog, response: str) -> None:
            if live is None or live is not self._live:
                return                      # another image is open now
            if response == "refined" and self._landed_meanwhile():
                return
            if response == "refined":
                # Bound to this refine: an edit, a stop, another level drops it.
                if why is Unrefined.RUNNING:
                    asked = live.asked
                    self._save_when = asked if isinstance(asked, EdgesKey) else None
                else:
                    # Only the refines out of date: objects never refined save as they are.
                    asked = live.asked
                    dropped = asked.scope if isinstance(asked, EdgesKey) else ()
                    stale = tuple(sorted(live.stale | set(dropped)))
                    # () after a whole refine dropped: every row again.
                    self.refine_again(stale if not isinstance(asked, EdgesKey) or dropped
                                      else ())
                    self._save_when = _SaveWhen.NEXT
                self._sync()
            elif response == "shown" and live.shown is not None and self._shown_is_current():
                self._save_artifact(live.shown.artifact)
        dialog.connect("response", answered)
        dialog.present(self.widget)

    def _landed_meanwhile(self) -> bool:
        """"Save when refined" answered once its refine landed (while the question was
        open): Save goes through now, or once the colors are in. False while no refine
        has landed, and the question's answer waits for one as asked."""
        state = self._save_state()
        if isinstance(state, SaveReady) and self.can_save():
            self._save_artifact(state.artifact)
            return True
        live = self._live
        if (live is not None and live.asked is None and isinstance(state, SaveWaiting)
                and state.reason in _SAVE_ON_THE_WAY):
            self._save_when = _SaveWhen.SHOWN
            self._sync()
            return True
        return False

    def _save_artifact(self, artifact: str) -> bool:
        """Offer the render at ``artifact`` in the Save dialog."""
        bg, _blur, _matting = self.host.output_settings()
        # A copy: a newer render may delete the shown file while the Save dialog is open.
        self._files += 1
        copy = os.path.join(self.host.tmpdir, f"segment-save-{self._files}.png")
        shutil.copyfile(artifact, copy)
        self.host.save_segment(copy, bg)
        return True

    def input_ready(self) -> None:
        """The window wrote the image's input file: a Result waiting for it renders now."""
        if self._input is _Input.WAITING:
            self._input = _Input.READY
            self._schedule_render()

    def _resume(self) -> None:
        self._bound(lambda b: b.resume())

    def _write_png(self, key: object, pixels: Callable[[], bytes],
                   then: Callable[[str | None], None]) -> None:
        """Write a full-size mask PNG off the GTK thread, once per shape, then then(path)."""
        path = self._written.get(key)
        if path is not None and os.path.exists(path):
            then(path)
            return
        width, height = self._size()
        folder = os.path.join(self.host.tmpdir, "segment-page")
        self._files += 1
        path = os.path.join(folder, f"start-{self._files}.png")

        def work() -> str:
            os.makedirs(folder, exist_ok=True)
            with open(path, "wb") as stream:
                stream.write(paint.gray_png(pixels(), width, height))
            return path

        def done(result: object) -> None:
            if isinstance(result, Exception):
                _log.error("writing a Segment mask failed", exc_info=result)
                then(None)
                return
            self._written[key] = path
            then(path)

        offmain.run(work, done)


class _Ready(Enum):
    """Whether a find's reply has its crops read yet."""

    LOADING = "loading"
    LOADED = "loaded"


@dataclass
class _Reply:
    """A find's last reply, waiting for its crops to be read off the GTK thread."""

    binding: SegmentBinding | None
    finding: int
    reply: Mapping[str, Any]
    ready: _Ready = _Ready.LOADING


class _Link:
    """SegmentJobs' Link to the worker, which waits for SAM to load first.

    A find or Find all needs the model, which may still be loading: its
    request gets an id of this link's own at once, and goes to the worker
    once the model is there. Replies carry the worker's id, translated back.
    """

    def __init__(self, page: SegmentPage) -> None:
        self._page = page
        self._next = 1
        self._waiting: dict[int, dict[str, Any]] = {}
        self._sent: dict[int, int] = {}          # the worker's id -> this link's
        self._refused: set[int] = set()

    def send(self, req: Mapping[str, Any]) -> int:
        ident, self._next = self._next, self._next + 1
        self._waiting[ident] = dict(req)
        self._page._when_loaded(_Link, self.flush)
        if ident in self._refused:
            self._refused.discard(ident)
            return NO_WORKER
        return ident

    def busy(self) -> bool:
        """Whether a find or Find all is out, or waits for SAM to go."""
        return bool(self._waiting or self._sent)

    def cancel(self, ident: int) -> None:
        if self._waiting.pop(ident, None) is not None:
            return
        for rid, mine in list(self._sent.items()):
            if mine == ident:
                del self._sent[rid]
                self._page.host.abandon_segment([rid])

    def flush(self) -> None:
        """The model is loaded: send what waited for it."""
        waiting, self._waiting = self._waiting, {}
        if waiting:
            self._page._yield_compare()
        for ident, req in waiting.items():
            rid = self._page.host.send_segment(req)
            if rid < 0:
                self._refused.add(ident)
                self._fail(ident, "The background process isn't running.")
            else:
                self._sent[rid] = ident

    def failed(self, text: str) -> None:
        """The model won't load: every find waiting for it fails, with why."""
        waiting, self._waiting = self._waiting, {}
        for ident in waiting:
            self._fail(ident, text)

    def _fail(self, ident: int, text: str) -> None:
        binding = self._page.binding
        if binding is not None and binding.owns(ident):
            binding.reply({"type": "error", "message": text, "id": ident})

    def owned(self, rid: int) -> int | None:
        """This link's id for a worker request it sent, while its reply is wanted."""
        return self._sent.get(rid)

    def ended(self, rid: int) -> None:
        self._sent.pop(rid, None)

    def lost(self) -> None:
        """The worker went: nothing it was sent will answer."""
        self._sent.clear()


def _source_alpha(pixbuf: GdkPixbuf.Pixbuf) -> Alpha | None:
    """The photo's own transparency, which Result never exceeds; None for an opaque photo."""
    if not pixbuf.get_has_alpha():
        return None
    width, height = pixbuf.get_width(), pixbuf.get_height()
    stride, channels = pixbuf.get_rowstride(), pixbuf.get_n_channels()
    data = pixbuf.get_pixels()
    alpha = b"".join(data[row * stride + channels - 1:row * stride + width * channels:channels]
                     for row in range(height))
    if alpha.count(255) == len(alpha):
        return None
    return Alpha(0, 0, width, height, alpha)


def _cleared(edge: Alpha, holes: HitMask, width: int, height: int) -> Alpha:
    """``edge`` with every pixel of ``holes`` at 0: a cut, hard-edged, as Result draws it."""
    whole = paint.clear(paint.full_alpha(holes, edge, width, height), width, holes)
    rows = (whole[(edge.y + row) * width + edge.x:(edge.y + row) * width + edge.x + edge.width]
            for row in range(edge.height))
    return Alpha(edge.x, edge.y, edge.width, edge.height, b"".join(rows))


def _shown(loaded: object) -> bool:
    """Whether a load ended on screen (viewer.Loaded.SHOWN)."""
    from viewer import Loaded

    return loaded is Loaded.SHOWN


def _keep_transform() -> Any:
    from viewer import Transform
    return Transform.KEEP


def _descendants(widget: Gtk.Widget) -> list[Gtk.Widget]:
    out = []
    child = widget.get_first_child()
    while child is not None:
        out.append(child)
        out.extend(_descendants(child))
        child = child.get_next_sibling()
    return out
