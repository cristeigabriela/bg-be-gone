"""The Segment page's behaviour, without GTK: what each press, key and row action does.

The canvas and the Objects list both call SegmentBinding, which resolves
every input through segment_controller and records it in the image's
history. So a row's eye and a click on the canvas dispatch the very same
action, and the badge names the action the release will take.

A click or a box that would ask SAM for a new object opens a FindDraft
instead: its outline previews it, more clicks and the box's handles refine
it, and Keep sends the find as one Undo step. Clicks on known objects act
at once, as their outline and hatch already show what they'll do.

The page draws what this module answers (hover, scene, markers) and sends
finds and Find alls through segment_jobs.SegmentJobs, and Edit shape's
decodes through a segment_work.Work. Widget positions
are in widget pixels, source positions in image pixels, as in the
controller.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import (
    dataclass,
    field,
    replace,
)
from enum import Enum
from math import (
    dist,
    floor,
)
from typing import Any, Union

import segment_paint as paint
import segment_words as words
from segment_brush import Answer, Canceled, DragShown, Failed, SnapJob, Snaps, SnapWorkerError
from segment_controller import (
    BOX_LATCH_PX,
    AcceptEdges,
    Action,
    Armed,
    Blocked,
    ChooseMatch,
    Controller,
    CutTarget,
    Drag,
    Find,
    Keys,
    Restore,
    SegmentSession,
    SetEye,
    Widget,
    proposed,
)
from segment_document import (
    WHOLE_PHOTO,
    AcceptedEdge,
    Alpha,
    Bounds,
    Chosen,
    Document,
    Draft,
    Eye,
    PointSign,
    Prompt,
    Refusal,
    MaskAsset,
    Row,
    SegmentDocumentError,
)
from segment_geometry import HitMask
from segment_hints import Hint, Teaching
from segment_history import (
    Command,
    Edit,
    EditRequest,
    Empty,
    Failure,
    FindAll,
    Outcome,
    PendingFind,
    Rejected,
    Slot,
    Status,
)
from segment_jobs import Candidate, Link, SegmentJobs
from segment_matte import EditingShape
from segment_paint import Coverage, Edge, PaintSign, Stroke
from segment_partition import through_partition
from segment_pieces import pieces
from segment_splitting import OnAnswer, PartKind, SplitAnswer, SplitPart, SplitRequest, Splitting
from segment_unseen import OffScreen, off_screen, result_changes
from segment_work import Work

Source = tuple[float, float]

MARKER_GRAB_PX = 9.0
"""A press this near an Edit shape point, in widget pixels, is on the point."""

HANDLE_GRAB_PX = 10.0
"""A press this near a box handle, in widget pixels, takes the handle."""

DRAFT_LATCH_PX = 3.0
"""A press on a draft's handle or inside its box moves the box past this many widget px.

Far below the 12 px that makes a new box, so a handle follows the hand at
once; but a still press is a click, adding a point, and nudges nothing.
"""

EDIT_HINT_MS = 4000.0
""""E to edit shape" shows for this long after a keep."""

PAN_HINT_MS = 5000.0
""""Space+drag pans" shows for this long after zooming past the window."""

BRUSH_STEP = 1.25
"""[ and ] shrink and grow the brush by this factor."""

MIN_BRUSH_PX, MAX_BRUSH_PX = 1.0, 512.0
"""The brush's radius, in source pixels."""

FIRST_BRUSH_SHARE = 1 / 60
"""A new brush's radius, as a share of the photo's shorter side: Edit shape's and Split's."""


class Tool(Enum):
    """Edit shape's tools: keys 1, 2 and 3."""

    POINTS = "points"
    PAINT_IN = "paint in"
    PAINT_OUT = "paint out"


class Peek(Enum):
    """Whether the rest delay has passed, so the peek's hairlines show."""

    WAITING = "waiting"
    SHOWN = "shown"


class Held(Enum):
    """Whether model work runs, or waits while Segment is left."""

    RUNNING = "running"
    PAUSED = "paused"


class AfterDecode(Enum):
    """What happens when an edit's full decode lands: Enter may have come first."""

    WAIT = "wait"
    APPLY = "apply"


class Resend(Enum):
    """Whether an edit revision already out is asked for again."""

    IF_CHANGED = "if changed"
    ALWAYS = "always"


class Undo(Enum):
    """Whether a toast offers Undo."""

    OFFERED = "offered"
    NONE = "none"


class Escape(Enum):
    """What Esc does now, in its order: a choice first, then the edit, then jobs."""

    NOTHING = ""
    NEW_FIND = "{Esc} disarms New find"
    DRAFT = "{Esc} discards the new object"
    COMBINE = "{Esc} cancels Combine"
    SPLIT = "{Esc} cancels Split"
    CHOICE = "{Esc} drops the new find"
    EDIT = "{Esc} discards the edit"
    SCAN = "{Esc} cancels Find all"
    SCAN_WITH_CLICK = "{Esc} cancels the scan, then your click runs"
    FINDS = "{Esc} cancels the find"


class DraftStep(Enum):
    """Whether a draft change is a step its Ctrl+Z takes back, or Ctrl+Z itself restoring one."""

    RECORDED = "recorded"
    RESTORED = "restored"


class Switch(Enum):
    """The answer to "Apply your edit first?" when another row's edit is asked for."""

    APPLY = "apply"
    DISCARD = "discard"
    STAY = "stay"


class Notice(Enum):
    """Whether a recorded step still says so when its change lands off screen."""

    # A toast with Show, when no view shows any of an object's change.
    OFF_SCREEN = "off screen"
    # The step's own toast says it already: bulk and destructive steps, and an Apply asked first.
    SAID = "said"


class ApplyAnswer(Enum):
    """The answer to Apply's question about changes off screen."""

    APPLY = "apply"
    SHOW = "show"
    STAY = "stay"


@dataclass(frozen=True)
class AskApply:
    """Apply asks first: the edit on ``target`` changes these objects where no view shows."""

    target: int
    off_screen: OffScreen
    heading: str
    body: str


@dataclass(frozen=True)
class OffScreenNotice:
    """A step changed objects where no view shows: the toast's text, and where Show goes."""

    text: str
    box: Bounds


class Mark(Enum):
    """A find's marker on the canvas."""

    PENDING = "pending"
    WAITING = "waiting"
    PAUSED = "paused"
    FAILED = "failed"
    NOTE = "note"


@dataclass(frozen=True)
class Marker:
    """A numbered ring where a find was asked, or why it found nothing."""

    seq: int
    number: int
    point: tuple[int, int]
    mark: Mark
    text: str = ""


@dataclass(frozen=True)
class Hover:
    """What the pointer promises now: the badge, and what the canvas draws for it."""

    action: Action | None
    badge: words.Badge | None
    size: words.Size = words.Size.FULL
    hint: Hint | None = None
    # Rows outlined with marching ants: a click acts on these.
    target: tuple[int, ...] = ()
    # The document as a cut would leave it: Result's hatch renders the difference.
    proposed: Document | None = None
    stack: tuple[int, ...] = ()
    # Shown by the peek's hairlines, after the rest delay.
    peek: tuple[int, ...] = ()


Box = tuple[int, int, int, int]
"""A box in source pixels: its corners (x0, y0) and (x1, y1), as seg_refine takes it."""

# A draft decode's outline: closed polylines of (x, y) source pixels.
Outline = tuple[tuple[tuple[float, float], ...], ...]


@dataclass(frozen=True)
class FindDraft:
    """A find not kept yet: a click's points or a dragged box, adjusted, then kept by Keep.

    ``prompts`` are its ＋ and − points and ``box`` its box; either may be
    empty, never both. ``base`` is the kept object a Ctrl click or drag
    began over, which Keep cuts the found object from.

    ``revision`` counts its changes. ``outline`` is the newest draft decode
    shown, which answers the draft as it was at ``outline_revision``.
    """

    prompts: tuple[Prompt, ...]
    box: Box | None
    base: int | None
    revision: int = 0
    outline: Outline = ()
    outline_revision: int = -1

    @property
    def decoding(self) -> bool:
        """Whether the outline shown is for an older draft: a decode is owed or out."""
        return self.outline_revision != self.revision

    def find(self) -> Find:
        """The find Keep sends; its marker goes at the first ＋ point, else the box's centre."""
        plus = next((prompt for prompt in self.prompts if prompt.sign is PointSign.PLUS), None)
        if plus is not None:
            point = (plus.x, plus.y)
        elif self.box is not None:
            x0, y0, x1, y1 = self.box
            point = ((x0 + x1) // 2, (y0 + y1) // 2)
        else:
            point = (self.prompts[0].x, self.prompts[0].y)
        return Find(point, self.base, self.box, self.prompts)


@dataclass(frozen=True)
class Question:
    """Ask before switching rows: the open edit on ``current`` has changes."""

    current: int
    wanted: int


@dataclass(frozen=True)
class Decoded:
    """One decode of an edit's prompts: its mask, soft edge, mask PNG and asset.

    ``baked`` is how many of the draft's strokes the shape already holds: the
    row as applied holds its own. Only the strokes after them are painted on it.
    """

    mask: HitMask
    alpha: Alpha | None
    png: str | None
    asset: MaskAsset | None
    baked: int = 0


@dataclass
class Editing:
    """An Edit shape session as the page shows it."""

    edit: Edit
    target: int
    radius: float
    tool: Tool = Tool.POINTS
    # (prompts, box) -> the decode answering them: its mask, soft edge and PNG.
    decoded: dict[tuple[object, object], Decoded] = field(default_factory=dict)
    # The decode the preview's shape came from, before its strokes: alpha matting solves it.
    asset: MaskAsset | None = None
    # That decode's mask PNG: a corrective click starts from it ("after").
    shown_png: str | None = None
    # The decode out now, if any.
    pending: EditRequest | None = None
    after_decode: AfterDecode = AfterDecode.WAIT
    # The shape Result previews: the current draft's decode with its strokes.
    preview: tuple[HitMask, Alpha | None] | None = None
    # The point under the pointer: Delete removes it.
    selected: int | None = None
    held: Held = Held.RUNNING
    # The revision whose full decode Apply can record now; -1 before any.
    full_revision: int = -1
    # The revision Apply was told to record despite changes off screen; -1 for none.
    confirmed_revision: int = -1

    @property
    def draft(self) -> Draft:
        return self.edit.request().draft


class _Gesture(Enum):
    """What an Edit shape press is doing."""

    POINT = "point"
    REMOVE_POINT = "remove point"
    NEW_BOX = "new box"
    MOVE_BOX = "move box"
    HANDLE = "handle"
    STROKE = "stroke"


@dataclass
class _EditPress:
    gesture: _Gesture
    widget: Widget
    source: Source
    keys: Keys
    handle: str = ""
    box: tuple[int, int, int, int] | None = None
    marker: int | None = None
    stroke: list[tuple[float, float]] = field(default_factory=list)
    sign: PaintSign = PaintSign.IN
    edge: Edge = Edge.FOLLOW
    drag: Drag = Drag.CLICK
    # 2 for a double-click's second press.
    count: int = 1


# A box's handles: which edges each moves, as (x edge, y edge).
HANDLES = {
    "nw": ("x0", "y0"), "n": ("", "y0"), "ne": ("x1", "y0"), "e": ("x1", ""),
    "se": ("x1", "y1"), "s": ("", "y1"), "sw": ("x0", "y1"), "w": ("x0", ""),
}


Result = Union[Slot, Rejected, None]

# A find Esc or Cancel can stop: one still out, or one held while Segment was left.
_STOPPABLE = (Status.PENDING, Status.PAUSED)


class SegmentBinding:
    """One open image's Segment page, as behaviour.

    ``on_change`` runs after anything the page shows changed; ``on_toast``
    for a bulk, destructive or off-screen outcome, with or without Undo;
    ``on_notice`` for a short refusal or note in the footer. ``on_draft``
    runs when only the find draft changed: the document didn't, so the page
    redraws the draft and asks for its decode, and rebuilds nothing else.
    ``on_brush`` runs when only the stroke being dragged shows more of the
    photo's edges (stroke_shown): the canvas redraws, nothing else.

    ``on_off_screen`` toasts a step whose change no view shows, and
    ``on_ask_apply`` asks before an edit's Apply changes objects off screen;
    ``on_screen`` says which source rectangles the views show now.
    """

    def __init__(self, session: SegmentSession, link: Link, work: Work, teaching: Teaching,
                 clock: Callable[[], float],
                 settings: Callable[[], Mapping[str, Any]] = dict,
                 on_change: Callable[[], None] = lambda: None,
                 on_toast: Callable[[str, Undo], None] = lambda text, undo: None,
                 on_notice: Callable[[str], None] = lambda text: None,
                 start_png: Callable[[HitMask, Alpha | None], str | None] = lambda m, a: None,
                 on_draft: Callable[[], None] = lambda: None,
                 on_brush: Callable[[], None] = lambda: None,
                 on_off_screen: Callable[[OffScreenNotice], None] = lambda notice: None,
                 on_ask_apply: Callable[[AskApply], None] = lambda question: None,
                 ) -> None:
        self.session = session
        # Finds and Find alls: one worker request per pending attempt, sent and stopped here.
        self.jobs = SegmentJobs(session, link, settings)
        self.work = work
        self.teaching = teaching
        self._clock = clock
        self._on_change = on_change
        self._on_toast = on_toast
        self._on_notice = on_notice
        self._start_png = start_png
        self._on_draft = on_draft
        self._on_brush = on_brush
        self._on_off_screen = on_off_screen
        self._on_ask_apply = on_ask_apply
        # The source rectangles, (left, top, right, bottom), that the views show now.
        self.on_screen: Callable[[], tuple[Bounds, ...]] = self._whole_photo
        # Apply's open question about changes off screen.
        self.asking: AskApply | None = None
        self.labels = words.Labels.AUTO
        self.scale = 1.0                  # widget pixels per source pixel
        self._steps: dict[int, str] = {}  # slot seq -> its undo step's name
        self._undone: list[int] = []      # undone slots' seqs, newest last
        # A row a find made -> that find's slot seq, for its alternates in Objects here.
        self._found_by: dict[int, int] = {}
        # A find that changed nothing leaves history; its note stays at its click:
        # its slot's seq -> (that pixel, why).
        self._notes: dict[int, tuple[tuple[int, int], str]] = {}
        self.combine: list[int] | None = None
        # A name being typed in the list, as (row, text): every place the name shows
        # follows it, outside history, until Enter or Esc (type_name).
        self.typing: tuple[int, str] | None = None
        self._named_view: tuple[Document, tuple[int, str], Document] | None = None
        # Split mode, while it's open: one object's marks, drags and parts.
        self.splitting: Splitting | None = None
        self._split_press: tuple[Source, Source] | None = None    # (widget, source) at press
        self._split_points: list[Source] = []
        self.editing: Editing | None = None
        self._edit_press: _EditPress | None = None
        # A find waiting for Keep, and the press refining it.
        self.find_draft: FindDraft | None = None
        self._draft_press: _EditPress | None = None
        self._draft_revision = 0
        # The draft's own Ctrl+Z: its earlier states, newest last, and the ones undone.
        self._draft_back: list[FindDraft] = []
        self._draft_forward: list[FindDraft] = []
        self._last_target: Action | None = None
        self._kept_at = -1e18
        self._zoomed_at = -1e18
        self._armed_at_press = Armed.NOTHING
        self.held = Held.RUNNING
        # Edit shape strokes' coverages, worked out by the worker: every replay paints these.
        self.snaps = Snaps()
        # Shift held: the next stroke paints its disc exactly. The canvas sets it.
        self.brush_edge = Edge.FOLLOW

    # ---------- what the page reads ----------
    @property
    def document(self) -> Document:
        """History's document, with the name being typed in place (named)."""
        return self.named(self.session.history.document)

    def named(self, document: Document) -> Document:
        """``document`` with the name being typed in place, or itself when none is.

        An empty name shows the old one: there's nothing yet to call it.
        """
        typing = self.typing
        if typing is None or typing[0] not in document.rows or not typing[1].strip():
            return document
        known = self._named_view
        if known is not None and known[0] is document and known[1] == typing:
            return known[2]
        ident, text = typing
        view = document.clone()
        view.rows[ident] = replace(view.rows[ident], name=text.strip())
        self._named_view = (document, typing, view)
        return view

    def type_name(self, row: int, text: str) -> None:
        """A name typed in the list, letter by letter: shown everywhere, recorded nowhere."""
        self.typing = (row, text)

    def finish_typing(self, row: int, text: str) -> Slot | None:
        """Enter or a click away: one Rename step, if the name changed. Esc gives back the old
        name as ``text``, which records nothing."""
        self.typing = None
        self._named_view = None
        return self.rename(row, text)

    @property
    def pointer(self) -> Controller:
        return self.session.pointer

    def undo_label(self) -> str | None:
        if self.typing is not None:
            return None                   # Ctrl+Z is the name's own while it's typed
        if self.splitting is not None:
            return words.SPLIT_STEP if self.splitting.can_undo else None
        if self.editing is not None and self.editing.edit.dirty:
            return "edit step"
        if self.find_draft is not None:
            return words.DRAFT_STEP
        slots = self.session.history.slots
        return self._steps.get(slots[-1].seq, "last step") if slots else None

    def redo_step(self) -> int | None:
        """The page history step Redo brings back (its slot's seq), or None: none, or Redo
        acts inside an edit or a draft."""
        if self.editing is not None or self.find_draft is not None or \
                self.splitting is not None or not self._undone:
            return None
        return self._undone[-1]

    def redo_label(self) -> str | None:
        if self.editing is not None or self.splitting is not None or self.typing is not None:
            return None
        if self.find_draft is not None:
            return words.DRAFT_STEP if self._draft_forward else None
        return self._steps.get(self._undone[-1], "step") if self._undone else None

    def scanning(self) -> Slot | None:
        """The Find all running, or held while Segment is left."""
        return next((slot for slot in self.session.history.slots
                     if isinstance(slot.intent, FindAll)
                     and slot.status in (Status.PENDING, Status.PAUSED)), None)

    def choice(self) -> tuple[Slot, ChooseMatch] | None:
        """A re-find's open Replace / Keep separate choice."""
        for slot in self.session.history.slots:
            if slot.status is Status.CHOOSING and isinstance(slot.answer, ChooseMatch):
                return slot, slot.answer
        return None

    def escape_meaning(self) -> Escape:
        if self.pointer.armed is Armed.NEW_FIND:
            return Escape.NEW_FIND
        if self.find_draft is not None:
            return Escape.DRAFT
        if self.combine is not None:
            return Escape.COMBINE
        if self.splitting is not None:
            return Escape.SPLIT
        if self.choice() is not None:
            return Escape.CHOICE
        if self.editing is not None:
            return Escape.EDIT
        if self.scanning() is not None:
            waiting = any(slot.status is Status.WAITING for slot in self.session.history.slots)
            return Escape.SCAN_WITH_CLICK if waiting else Escape.SCAN
        if any(isinstance(slot.intent, PendingFind) and slot.status in _STOPPABLE
               for slot in self.session.history.slots):
            return Escape.FINDS
        return Escape.NOTHING

    def waiting(self) -> words.Waiting:
        """Why Save can't run yet, said beside it."""
        if self.editing is not None:
            return words.Waiting.EDIT_OPEN
        if self.find_draft is not None:
            return words.Waiting.DRAFT_OPEN
        if any(slot.status in (Status.PENDING, Status.WAITING) and isinstance(
                slot.intent, PendingFind) for slot in self.session.history.slots):
            return words.Waiting.FINDING
        if not self.document.contributors():
            return words.Waiting.NOTHING_KEPT
        return words.Waiting.NOTHING

    def markers(self) -> tuple[Marker, ...]:
        """Every find still out, waiting, held or failed, numbered in input order."""
        out = []
        number = 0
        for slot in self.session.history.slots:
            intent = slot.intent
            if not isinstance(intent, PendingFind) or not isinstance(intent.request, Find):
                point = getattr(intent, "point", None)
                if slot.status is Status.WAITING and point is not None:
                    number += 1
                    pixel = (floor(point[0]), floor(point[1]))
                    out.append(Marker(slot.seq, number, pixel, Mark.WAITING,
                                      "Waiting for Find all"))
                continue
            request = intent.request
            mark = {Status.PENDING: Mark.PENDING, Status.PAUSED: Mark.PAUSED,
                    Status.FAILED: Mark.FAILED}.get(slot.status)
            if mark is None:
                continue
            number += 1
            text = ""
            if isinstance(slot.answer, Failure):
                text = words.find_failed(str(slot.answer.cause))
            # A box find's number sits in its box, not at the corner the drag began.
            box = request.box
            at = request.point if box is None else ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
            out.append(Marker(slot.seq, number, at, mark, text))
        out.extend(Marker(seq, 0, point, Mark.NOTE, text)
                   for seq, (point, text) in self._notes.items())
        return tuple(out)

    def pending_boxes(self) -> tuple[tuple[tuple[int, int, int, int], Mark], ...]:
        """Box finds not answered yet, and their state: drawn until their object lands."""
        out = []
        for slot in self.session.history.slots:
            intent = slot.intent
            mark = {Status.PENDING: Mark.PENDING, Status.PAUSED: Mark.PAUSED}.get(slot.status)
            if mark is not None and isinstance(intent, PendingFind) and \
                    isinstance(intent.request, Find) and intent.request.box is not None:
                out.append((intent.request.box, mark))
        return tuple(out)

    def dismiss(self, seq: int) -> None:
        """A find's "found nothing" note has been read."""
        if self._notes.pop(seq, None) is not None:
            self._on_change()

    # ---------- the pointer, in Pick ----------
    def hover(self, widget: Widget, source: Source, keys: Keys = Keys.PLAIN,
              rested_ms: float = 0.0, peek: Peek = Peek.WAITING) -> Hover:
        """What a press here would do, and what to draw for it.

        It reads the document the pointer holds: its geometry is worked out
        already, away from the GTK thread.
        """
        document = self.named(self.pointer.doc)
        if self.editing is not None:
            return Hover(None, None)
        draft = self.find_draft
        if draft is not None:
            sign = PointSign.MINUS if keys is Keys.CTRL else PointSign.PLUS
            return Hover(None, words.draft_badge(self.draft_place(source)[0], sign))
        x, y = source
        inside = 0 <= x < document.width and 0 <= y < document.height
        point = (floor(x), floor(y))
        stack = self.pointer.stack_at(point) if inside else ()
        if self.splitting is not None:
            return Hover(None, self._split_badge(source), stack=stack)
        if self.combine is not None:
            row = self._combine_row(stack)
            if row is None:
                return Hover(None, None, stack=stack)
            chosen = (words.Membership.CHOSEN if row in self.combine
                      else words.Membership.NOT_CHOSEN)
            return Hover(None, words.combine_badge(document, row, chosen),
                         target=(row,), stack=stack)
        if self.pointer.press is None and self.scanning() is not None and inside:
            return Hover(None, words.waiting_badge(), stack=stack)
        action = self.pointer.target(widget, source, keys)
        target = words.Target.SAME if action == self._last_target else words.Target.NEW
        self._last_target = action
        links: tuple[int, ...] = ()
        if isinstance(action, SetEye):
            links = document.eye_links(action.row, action.eye)
        after = None
        kept_by = None
        if isinstance(action, CutTarget) and inside:
            after, kept_by = self._cut_effect(document, action, point)
        badge = words.badge(document, action, links, kept_by)
        walked = self.pointer.walked
        if walked is not None and walked.row in stack and badge is not None:
            walk = words.walk_badge(document, stack, walked.row)
            badge = replace(walk, detail=f"{walk.detail} · {badge.line()}")
        elif self.pointer.armed is Armed.NEW_FIND and isinstance(action, Find) and \
                action.base is None:
            badge = words.armed_badge()
        shown = tuple(ident for ident in stack if ident not in self._targets(action)) \
            if peek is Peek.SHOWN else ()
        if shown and badge is not None and len(stack) > 1:
            badge = replace(badge, detail=" · ".join(
                part for part in (badge.detail, words.peek_detail(len(stack))) if part))
        size = words.Size.FULL
        if badge is not None:
            size = words.size(badge, self.labels, self.teaching.keeps, self.teaching.unkeeps,
                              target, rested_ms)
        hint = self.teaching.offer(*self._hints(action, stack, shown)) if badge else None
        return Hover(action, badge, size, hint, self._targets(action), after, stack, shown)

    def _hints(self, action: Action, stack: tuple[int, ...],
               peek: tuple[int, ...]) -> tuple[Hint, ...]:
        now = self._clock()
        wanted = []
        if now - self._zoomed_at < PAN_HINT_MS:
            wanted.append(Hint.SPACE_PANS)
        if isinstance(action, SetEye) and action.eye is Eye.OFF and \
                now - self._kept_at < EDIT_HINT_MS:
            wanted.append(Hint.EDIT_SHAPE)
        if isinstance(action, SetEye) and action.eye is Eye.OFF and action.row in stack \
                and stack.index(action.row) + 1 < len(stack):
            wanted.append(Hint.CTRL_CUTS)
        if peek and len(stack) > 1:
            wanted.append(Hint.SHIFT_SCROLL)
        if len(stack) == 1 and isinstance(action, SetEye):
            wanted.append(Hint.NEW_FIND)
        return tuple(wanted)

    def _targets(self, action: Action | None) -> tuple[int, ...]:
        if isinstance(action, SetEye):
            return (action.row,)
        if isinstance(action, CutTarget):
            return (action.cutter,)
        if isinstance(action, Restore):
            return words.cutters(self.document, action)
        return ()

    def _cut_effect(self, document: Document, action: CutTarget,
                     point: tuple[int, int]) -> tuple[Document | None, int | None]:
        """The document a cut would leave, and who still keeps the pointer's pixel after it.

        Only pixels that really leave Result hatch; where another kept
        object still covers one, the badge names it: "still kept by Shirt".
        """
        try:
            after = proposed(document, action)
        except SegmentDocumentError:
            return None, None
        if after is None:
            return None, None
        kept_by = document.effect_at(after, *point).kept_by
        return after, (kept_by[0] if kept_by else None)

    def leave(self) -> None:
        """The pointer left Source."""
        self.pointer.leave()
        self._last_target = None

    def walk(self, widget: Widget, source: Source, step: int) -> None:
        """Shift+scroll, or Up/Down with the canvas focused: step through the stack."""
        before = self.pointer.walked
        self.pointer.walk(widget, source, step)
        if self.pointer.walked is not None and self.pointer.walked != before:
            self.teaching.used(Hint.SHIFT_SCROLL)

    def zoomed_past_window(self) -> None:
        """Zoomed beyond the view: teach that Space pans."""
        self._zoomed_at = self._clock()

    def panned(self) -> None:
        self.teaching.used(Hint.SPACE_PANS)
        self._zoomed_at = -1e18

    def arm_new_find(self) -> None:
        """N: the next click or box is a fresh find, even over known objects."""
        if self.editing is not None or self.find_draft is not None:
            return
        if self.combine is None:
            self.pointer.armed = Armed.NEW_FIND
            self.teaching.used(Hint.NEW_FIND)
            self._on_change()

    def press(self, widget: Widget, source: Source, keys: Keys = Keys.PLAIN,
              count: int = 1) -> None:
        """A primary press. The second press of a double-click does nothing."""
        if self.editing is not None:
            self._edit_begin(widget, source, keys, count)
            return
        if self.combine is not None:
            return
        if self.splitting is not None:
            self._split_press = (widget, source)
            self._split_points = [source]
            return
        self._draft_press = None
        draft = self.find_draft
        if draft is not None:
            # Every press refines the open draft, as in Edit shape; none acts on the scene.
            # A double-click's second press still drags (a handle grabbed again right after
            # a release), but its click adds or removes no point.
            place, handle = self.draft_place(source)
            gesture = {words.DraftPlace.HANDLE: _Gesture.HANDLE,
                       words.DraftPlace.POINT: _Gesture.REMOVE_POINT,
                       words.DraftPlace.INSIDE_BOX: _Gesture.MOVE_BOX}.get(place, _Gesture.POINT)
            self._draft_press = _EditPress(gesture, widget, source, keys, handle=handle,
                                           box=draft.box,
                                           marker=self._marker_at(draft.prompts, source),
                                           count=count)
            return
        self._armed_at_press = self.pointer.armed
        self.pointer.begin(widget, source, keys, count)

    def drag(self, widget: Widget, source: Source) -> Action | None:
        """The press moved: what its release would do, a box once it latched.

        Cheap on purpose, as it runs for every motion: no hit test, no badge.
        """
        if self.editing is not None:
            self._edit_motion(widget, source)
            return None
        if self._split_press is not None:
            self._split_points.append(source)
            return None
        press = self._draft_press
        if press is not None:
            # A handle or the box moves as soon as the hand does; a new box needs the latch.
            adjusts = press.gesture in (_Gesture.HANDLE, _Gesture.MOVE_BOX)
            moved = max(abs(now - then) for now, then in zip(widget, press.widget))
            if moved >= (DRAFT_LATCH_PX if adjusts else BOX_LATCH_PX):
                press.drag = Drag.BOX
                if not adjusts:
                    press.gesture = _Gesture.NEW_BOX
            return None
        return self.pointer.motion(widget, source)

    def dragging_box(self) -> bool:
        """A box being dragged: a new one, or the draft's by a handle or its inside."""
        press, draft = self.pointer.press, self._draft_press
        return (press is not None and press.drag is Drag.BOX) or \
            (draft is not None and draft.drag is Drag.BOX)

    def live_box(self, source: Source | None) -> Box | None:
        """The box to draw with the pointer at ``source``: one being dragged, else the draft's.

        ``source`` is None when no drag is going on.
        """
        draft = self._draft_press
        if source is not None and draft is not None and draft.drag is Drag.BOX:
            return self._dragged_box(draft, source)
        press = self.pointer.press
        if source is not None and press is not None and press.drag is Drag.BOX:
            x0, y0 = press.point
            x = max(0, min(self.document.width, floor(source[0])))
            y = max(0, min(self.document.height, floor(source[1])))
            return min(x, x0), min(y, y0), max(x, x0), max(y, y0)
        return self.find_draft.box if self.find_draft is not None else None

    def draft_place(self, source: Source) -> tuple[words.DraftPlace, str]:
        """What ``source`` is on the find draft, and the box handle there ("" off the handles)."""
        draft = self.find_draft
        box = draft.box if draft is not None else None
        handle = self._handle_at(box, source)
        if handle:
            return words.DraftPlace.HANDLE, handle
        if draft is not None and self._marker_at(draft.prompts, source) is not None:
            return words.DraftPlace.POINT, ""
        if self._in_box(box, source):
            return words.DraftPlace.INSIDE_BOX, ""
        return words.DraftPlace.ELSEWHERE, ""

    def release(self, widget: Widget, source: Source, count: int = 1) -> Result:
        """The release acts on what the press promised, or on nothing; never on another target."""
        if self.editing is not None:
            self._edit_release(widget, source)
            return None
        if self.combine is not None:
            if count == 1:
                self._combine_click(source)
            return None
        if self.splitting is not None:
            self._split_release(widget, source)
            return None
        if self.find_draft is not None:
            self._draft_release(source)
            return None
        press = self.pointer.press
        scan = self.scanning()
        if press is not None and scan is not None and press.drag is Drag.CLICK:
            # The scene will change when the scan lands: the click resolves against it.
            keys, armed = press.keys, self._armed_at_press
            self.pointer.press = None
            self.pointer.leave()
            slot = self.jobs.wait_for_scan(scan, press.widget, source, keys, armed)
            self._steps[slot.seq] = "Click"
            self._undone.clear()
            self._changed()
            return slot
        action = self.pointer.release(widget, source)
        if isinstance(action, Find):
            # A find is a draft first: its outline previews it, more clicks refine it, Keep keeps.
            prompts = () if action.box is not None else (Prompt(PointSign.PLUS, *action.point),)
            if action.box is None or _has_area(action.box):
                self._draft_change(FindDraft(prompts, action.box, action.base))
            return None
        if action is None:
            return None
        if isinstance(action, Blocked):
            self._on_notice(words.refusal(action.reason))
            return Rejected(action.reason)
        return self.dispatch(action)

    # ---------- the find draft ----------
    def _draft_release(self, source: Source) -> None:
        """A press on the open draft: a click adds or removes a point, a drag sets its box."""
        press, self._draft_press = self._draft_press, None
        draft = self.find_draft
        if press is None or draft is None:
            return
        if press.drag is Drag.BOX:
            box = self._dragged_box(press, source)
            if _has_area(box) and box != draft.box:
                self._draft_change(replace(draft, box=box))
            return
        if press.count != 1:
            return
        if press.gesture is _Gesture.REMOVE_POINT and press.marker is not None:
            prompts = draft.prompts[:press.marker] + draft.prompts[press.marker + 1:]
            if prompts or draft.box is not None:
                self._draft_change(replace(draft, prompts=prompts))
            else:
                self.discard_draft()            # its last point gone: nothing is left to find
            return
        x, y = source
        if press.gesture is _Gesture.HANDLE or \
                not (0 <= x < self.document.width and 0 <= y < self.document.height):
            return
        sign = PointSign.MINUS if press.keys is Keys.CTRL else PointSign.PLUS
        point = Prompt(sign, floor(x), floor(y))
        self._draft_change(replace(draft, prompts=(*draft.prompts, point)))

    def _draft_change(self, draft: FindDraft, step: DraftStep = DraftStep.RECORDED) -> None:
        """The draft is new or changed: a new revision, so no older decode answers it.

        A recorded change of an open draft is a step its own Ctrl+Z takes back.
        """
        current = self.find_draft
        if current is None:
            self._draft_back.clear()
            self._draft_forward.clear()
        elif step is DraftStep.RECORDED:
            self._draft_back.append(current)
            self._draft_forward.clear()
        self._draft_revision += 1
        self.find_draft = replace(draft, revision=self._draft_revision)
        self._on_draft()

    def _draft_undo(self) -> None:
        """Ctrl+Z in a draft: its last point or box goes; with nothing earlier, the draft goes."""
        draft = self.find_draft
        if draft is None:
            return
        if not self._draft_back:
            self.discard_draft()
            return
        self._draft_forward.append(draft)
        self._draft_change(_shown_over(self._draft_back.pop(), draft), DraftStep.RESTORED)

    def _draft_redo(self) -> None:
        """Ctrl+Shift+Z in a draft: the step its Ctrl+Z took back comes again."""
        draft = self.find_draft
        if draft is None or not self._draft_forward:
            return
        self._draft_back.append(draft)
        self._draft_change(_shown_over(self._draft_forward.pop(), draft), DraftStep.RESTORED)

    def keep_draft(self) -> Result:
        """Keep, or Enter: find the draft's object and keep it (or cut it), as one Undo step."""
        draft = self.find_draft
        if draft is None:
            return None
        self.discard_draft()
        base = draft.base
        if base is not None and not self._kept(base):
            # The object a Ctrl draft began over was un-kept meanwhile: nothing to cut from.
            self._on_notice(words.refusal(Refusal.BASE_HIDDEN))
            return Rejected(Refusal.BASE_HIDDEN)
        return self.dispatch(draft.find())

    def discard_draft(self) -> None:
        """Discard, or Esc: the draft goes, and nothing is found."""
        self._draft_press = None
        self._draft_back.clear()
        self._draft_forward.clear()
        if self.find_draft is not None:
            self.find_draft = None
            self._on_draft()

    def draft_decoded(self, revision: int, outline: Outline) -> Outcome:
        """A draft decode's outline, for the draft as it was at ``revision``.

        An answer for an older revision is dropped: the draft moved on since.
        """
        draft = self.find_draft
        if draft is None or revision != draft.revision:
            return Outcome.IGNORED
        self.find_draft = replace(draft, outline=outline, outline_revision=revision)
        self._on_draft()
        return Outcome.APPLIED

    def _kept(self, ident: int) -> bool:
        if ident == WHOLE_PHOTO:
            return self.document.photo is Eye.ON
        return ident in self.document.rows and self.document.eye(ident) is Eye.ON

    # ---------- every action, from the canvas or a row ----------
    def dispatch(self, action: Action | None, label: str | None = None) -> Result:
        """Record what a click or a row resolved to; a find also asks the worker."""
        if action is None:
            return None
        document = self.document
        label = label or words.step(document, action)
        try:
            result = self.jobs.dispatch(action)
        except SegmentDocumentError as error:
            reason = getattr(error, "refusal", Refusal.TARGET_CHANGED)
            self._on_notice(words.refusal(reason))
            self._changed()
            return Rejected(reason)
        if isinstance(result, Rejected):
            self._on_notice(words.refusal(result.reason))
            return result
        if isinstance(result, Slot):
            self._recorded(result, label)
            self._taught(action)
        return result

    def _taught(self, action: Action) -> None:
        if isinstance(action, SetEye):
            if action.eye is Eye.ON:
                self.teaching.kept()
                self.teaching.finish_strip()
                self._kept_at = self._clock()
            else:
                self.teaching.unkept()
        elif isinstance(action, CutTarget):
            self.teaching.used(Hint.CTRL_CUTS)

    def _recorded(self, slot: Slot, label: str, notice: Notice = Notice.OFF_SCREEN) -> None:
        self._steps[slot.seq] = label
        self._undone.clear()
        self._changed()
        history = self.session.history
        if notice is Notice.OFF_SCREEN and slot.status is Status.DONE and \
                history.slots and history.slots[-1] is slot:
            self._tell_off_screen(history.before(slot), self.document)

    def _record(self, command: Command, label: str,
                notice: Notice = Notice.OFF_SCREEN) -> Slot | None:
        try:
            slot = self.session.record(command)
        except SegmentDocumentError as error:
            self._on_notice(words.refusal(getattr(error, "refusal", Refusal.TARGET_CHANGED)))
            return None
        self._recorded(slot, label, notice)
        return slot

    # ---------- changes off screen ----------
    def _whole_photo(self) -> tuple[Bounds, ...]:
        """Until the page says otherwise, every pixel is on screen: nothing is said."""
        return ((0, 0, self.document.width, self.document.height),)

    def _tell_off_screen(self, before: Document, after: Document) -> None:
        """Toast, with Show, when a step changed objects none of whose change is on screen."""
        hidden = off_screen(result_changes(before, after), self.on_screen())
        if hidden is None:
            return
        parts = [words.name(after if ident in after.rows else before, ident)
                 for ident in hidden.rows]
        self._on_off_screen(OffScreenNotice(words.off_screen(parts), hidden.box))

    def previewed(self) -> Document:
        """The document Result shows: the one in history, with the open edit's preview in place."""
        editing = self.editing
        if editing is None or editing.preview is None:
            return self.document
        preview = self.document.clone()
        mask, alpha = editing.preview
        preview.replace(editing.target, mask, alpha, editing.asset)
        # As Apply records it: Result replays the draft's strokes onto a matte (strokes_on).
        preview.remember_draft(editing.target, editing.draft)
        edges = editing.edit.edges
        if edges:
            # A Refine edge made in this edit shows, with the strokes since on top.
            preview.accept_edges(edges)
        return preview

    def _edit_off_screen(self, editing: Editing) -> OffScreen | None:
        """The objects besides the edited one that Apply changes where no view shows.

        The edited object, and a group it is part of, change where the edit
        was made: only what it cuts can change elsewhere.
        """
        before = self.document
        target = editing.target
        own = {target, *(group for group in before.groups if target in before.parts(group))}
        changes = {ident: pixels for ident, pixels in
                   result_changes(before, self.previewed()).items() if ident not in own}
        return off_screen(changes, self.on_screen())

    def _changed(self) -> None:
        self.jobs.changed()
        self._on_change()

    def set_eye(self, row: int, eye: Eye) -> Result:
        """A row's eye: the same SetEye a click makes."""
        return self.dispatch(SetEye(row, eye))

    def put_back(self, base: int, relation: int) -> Result:
        """A cut sub-row's ↩."""
        return self.dispatch(Restore(base, (relation,)))

    def find_here(self, source: Source) -> Result:
        """The menu's Find object here: a fresh find at that pixel."""
        x, y = source
        return self.dispatch(Find((floor(x), floor(y))))

    def cut_from(self, base: int, cutter: int) -> Result:
        """The menu's Cut from ▸ base."""
        refusal = self.document.cut_refusal(base, cutter, Chosen.BY_HAND)
        if refusal is None and self.document.eye(base) is Eye.OFF:
            refusal = Refusal.BASE_HIDDEN
        if refusal is not None:
            self._on_notice(words.refusal(refusal))
            return Rejected(refusal)
        return self.dispatch(CutTarget(base, cutter, Chosen.BY_HAND))

    def cut_bases(self, cutter: int) -> tuple[int, ...]:
        """The kept objects ``cutter`` can be cut from now, for Cut from ▸."""
        document = self.document
        return tuple(base for base in document.contributors()
                     if base != cutter and document.cut_refusal(base, cutter, Chosen.BY_HAND)
                     is None)

    def cut_from_all(self, cutter: int) -> Slot | None:
        """Cut from all kept objects: one cut per base kept now, each restorable alone."""
        bases = self.cut_bases(cutter)
        if not bases:
            self._on_notice(words.refusal(Refusal.NOTHING_TO_CUT))
            return None
        history = self.session.history
        pairs = tuple((history.allocate_id(), base) for base in bases)
        label = f"Cut {words.name(self.document, cutter)} from all kept objects"
        slot = self._record(Command(lambda d: d.cut_all(pairs, cutter), (cutter, *bases)), label,
                            Notice.SAID)
        if slot is not None:
            self._on_toast(label, Undo.OFFERED)
        return slot

    def delete(self, row: int) -> Slot | None:
        label = words.delete_step(self.document, row)
        slot = self._record(Command(lambda d: d.delete(row), (row,)), label, Notice.SAID)
        if slot is not None:
            self._on_toast(label.replace("Delete", "Deleted", 1), Undo.OFFERED)
        return slot

    def rename(self, row: int, name: str) -> Slot | None:
        name = name.strip()
        if not name or name == words.name(self.document, row):
            return None
        label = f"Rename {words.name(self.document, row)}"
        return self._record(Command(lambda d: d.rename(row, name), (row,)), label)

    def accept_edges(self, edges: Mapping[int, AcceptedEdge],
                     asked: tuple[int, ...]) -> Slot | None:
        """A refine's edges go to their rows as one Undo step, named for the rows asked."""
        if not edges:
            return None
        named = [row for row in asked if row in self.document.rows] or list(edges)
        label = words.refine_step(self.document, named)
        command = AcceptEdges(tuple(edges.items()))
        # The refine's own toast says it.
        return self._record(Command(command.apply, tuple(edges)), label, Notice.SAID)

    def edit_refined(self, edges: Mapping[int, AcceptedEdge]) -> int | None:
        """A Refine edge made in Edit shape: an edit step with the edges of every row it
        touched, which Edit's Undo and Discard take back. Returns the edit's revision that
        shows it, or None with no edit open."""
        editing = self.editing
        if editing is None:
            return None
        request = editing.edit.refined(edges)
        if request is None:
            return None
        self._edit_send(request)
        self._on_change()
        return request.revision

    def keep_all_wholes(self) -> Slot | None:
        """The list menu's Keep all wholes, through the document's own rule."""
        before = set(self.document.contributors())
        slot = self._record(Command(Document.keep_wholes), "Keep all wholes", Notice.SAID)
        if slot is not None:
            count = len(set(self.document.contributors()) - before)
            self._on_toast(words.kept_wholes(count), Undo.OFFERED)
        return slot

    def keep_none(self) -> Slot | None:
        """Keep none, Ctrl+Shift+A: clears ticks only; shapes, cuts and strokes stay."""
        count = sum(1 for ident in (WHOLE_PHOTO, *self.document.rows)
                    if self.document.eye(ident) is Eye.ON)
        if not count:
            return None
        slot = self._record(Command(Document.keep_none), "Keep none", Notice.SAID)
        if slot is not None:
            self._on_toast(words.kept_none(count), Undo.OFFERED)
        return slot

    def separate(self, row: int) -> Slot | None:
        label = f"Separate {words.name(self.document, row)}"
        return self._record(Command(lambda d: d.separate(row), (row,)), label)

    def find_all(self, fields: Mapping[str, Any] | None = None) -> Slot | None:
        """Find all objects, Ctrl+Return: explicit, cancellable, never automatic.

        ``fields`` go with its seg_everything request, such as its points per side.
        """
        if self.editing is not None:
            return None
        if self.scanning() is not None:
            return None
        slot = self.jobs.scan(dict(fields or {}))
        self._recorded(slot, "Find all objects")
        return slot

    # ---------- Combine ----------
    def start_combine(self) -> None:
        """Combine…: start picking; chosen again while picking, it leaves Combine."""
        if self.editing is not None or self.splitting is not None:
            return
        self.discard_draft()
        self.combine = [] if self.combine is None else None
        self._on_change()

    def toggle_operand(self, row: int) -> None:
        """A Combine checkbox, on a row or by a click on the canvas."""
        if self.combine is None or not self.combinable(row):
            return
        if row in self.combine:
            self.combine.remove(row)
        else:
            self.combine.append(row)
        self._on_change()

    def combinable(self, row: int) -> bool:
        return row in self.document.geometry.masks and self.document.eye(row) is Eye.ON

    def _combine_row(self, stack: tuple[int, ...]) -> int | None:
        walked = self.pointer.walked
        if walked is not None and walked.row in stack and self.combinable(walked.row):
            return walked.row
        return next((ident for ident in stack if self.combinable(ident)), None)

    def _combine_click(self, source: Source) -> None:
        x, y = source
        document = self.document
        if not (0 <= x < document.width and 0 <= y < document.height):
            return
        point = floor(x), floor(y)
        row = self._combine_row(self.pointer.stack_at(point) if document is self.pointer.doc
                                else _stack(document, *point))
        if row is not None:
            self.toggle_operand(row)

    def finish_combine(self) -> Slot | None:
        members = tuple(ident for ident in self.document.order if ident in (self.combine or ()))
        self.combine = None
        if len(members) < 2:
            self._on_change()
            return None
        ident = self.session.history.allocate_id()
        name = f"Group {ident}"
        label = words.combine_bar(len(members))
        return self._record(Command(lambda d: d.combine(ident, name, members), members), label)

    def cancel_combine(self) -> None:
        self.combine = None
        self._on_change()

    # ---------- Split ----------
    def splittable(self, row: int) -> bool:
        """Whether Split… is offered for a row: a leaf in no group (not Whole photo)."""
        return row != WHOLE_PHOTO and self.document.splittable(row)

    def start_split(self, row: int) -> None:
        """Split…: open Split mode on a row, its separate pieces parts already."""
        if self.editing is not None or not self.splittable(row):
            return
        self.discard_draft()
        self.combine = None
        self.pointer.escape()
        document = self.document
        radius = max(MIN_BRUSH_PX, min(document.width, document.height) * FIRST_BRUSH_SHARE)
        self.splitting = Splitting(row, radius)
        self._split_send(self.splitting.request())

    def _split_send(self, request: SplitRequest | None) -> None:
        if request is not None:
            self.work.request_split(request)
        self._on_change()

    def split_answered(self, request: SplitRequest, answer: SplitAnswer) -> Outcome:
        """The worker's parts for one revision of the gestures (segment_splitting.read_answer);
        an older revision's are dropped."""
        splitting = self.splitting
        if splitting is None or splitting.parent != request.parent:
            return Outcome.IGNORED
        if not splitting.answered(request.revision, answer):
            return Outcome.IGNORED
        if splitting.on_answer is OnAnswer.SPLIT:
            self.finish_split()
        else:
            self._on_change()
        return Outcome.APPLIED

    def split_failed(self, request: SplitRequest, cause: str) -> None:
        splitting = self.splitting
        if splitting is None or splitting.parent != request.parent:
            return
        if request.revision != splitting.revision:
            return
        splitting.failed = cause
        splitting.on_answer = OnAnswer.SHOW
        self._on_notice(words.split_failed(cause))
        self._on_change()

    def _split_badge(self, source: Source) -> words.Badge | None:
        splitting = self.splitting
        assert splitting is not None
        marked = splitting.mark_at(source, self.scale)
        if marked is not None:
            return words.split_badge(words.SplitPlace.REST_MARK if marked.kind is PartKind.REST
                                     else words.SplitPlace.MARK, shapes=marked.shapes)
        x, y = floor(source[0]), floor(source[1])
        if splitting.on_speck(x, y):
            return words.split_badge(words.SplitPlace.SPECK)
        part = splitting.part_at(x, y)
        if part is not None and splitting.answer is not None:
            return words.split_badge(words.SplitPlace.PART,
                                     splitting.answer.parts.index(part) + 1)
        return words.split_badge(words.SplitPlace.OUTSIDE)

    def _split_release(self, widget: Widget, source: Source) -> None:
        splitting, press = self.splitting, self._split_press
        self._split_press = None
        points, self._split_points = (*self._split_points, source), []
        if splitting is None or press is None:
            return
        moved = max(abs(now - then) for now, then in zip(widget, press[0]))
        if moved >= BOX_LATCH_PX:
            self._split_send(splitting.dragged(tuple(points)))
        else:
            self._split_send(splitting.click(press[1], self.scale))

    def split_brush(self, source: Source | None) -> float | None:
        """The repaint brush's radius (source pixels) while a drag from ``source``, or the
        drag being made, repaints a part. None where a drag would cut or do nothing, and on
        a mark, where a click takes the mark away or accepts the suggested one."""
        splitting = self.splitting
        if splitting is None:
            return None
        if self._split_press is not None:
            source = self._split_press[1]
        elif source is None or splitting.mark_at(source, self.scale) is not None:
            return None
        if splitting.part_at(floor(source[0]), floor(source[1])) is None:
            return None
        return splitting.radius

    def split_drag_points(self) -> tuple[Source, ...]:
        """The drag being made in Split mode, in source pixels, for the canvas to draw."""
        return tuple(self._split_points) if self._split_press is not None else ()

    def split_other_shape(self, source: Source | None = None) -> None:
        """"Other shape", or a right-click on a mark: SAM's next shape for that click."""
        splitting = self.splitting
        if splitting is None:
            return
        part: SplitPart | None = None
        if source is not None:
            part = splitting.mark_at(source, self.scale)
            if part is None:
                return
        self._split_send(splitting.other_shape(part))

    def finish_split(self) -> Slot | None:
        """Split, or Enter: the parts become objects, as one Undo step. Pressed while a
        revision is out, it splits once that lands."""
        splitting = self.splitting
        if splitting is None:
            return None
        if splitting.waiting:
            splitting.on_answer = OnAnswer.SPLIT if splitting.failed is None else OnAnswer.SHOW
            self._on_change()
            return None
        answer = splitting.answer
        assert answer is not None
        if len(answer.parts) < 2:
            splitting.on_answer = OnAnswer.SHOW
            self._on_change()
            return None
        parent = splitting.parent
        self.splitting = None
        document = self.document
        history = self.session.history
        idents = tuple(history.allocate_id() for _ in answer.parts)
        involved = sum(parent in (cut.base, cut.cutter) for cut in document.cuts.values())
        cut_ids = tuple(history.allocate_id() for _ in range(involved * len(idents)))
        built = pieces(document, parent, answer.territories(), idents, self.snaps.coverage)
        label = words.split_bar(words.name(document, parent), len(idents))
        return self._record(Command(lambda d: d.split(parent, built, cut_ids),
                                    (parent, *idents)), label)

    def cancel_split(self) -> None:
        """Cancel, or Esc: leave Split mode with nothing changed."""
        splitting = self.splitting
        self.splitting = None
        self._split_press = None
        if splitting is not None:
            self.work.cancel_split()
        self._on_change()

    # ---------- the worker's answers ----------
    def owns(self, rid: int) -> bool:
        """Whether a worker request is one of this image's finds or Find alls, still wanted."""
        return self.jobs.owns(rid) is not None

    def reply(self, msg: Mapping[str, Any]) -> Outcome:
        """A find's or a Find all's last reply: seg_found, seg_objects, seg_canceled or error."""
        rid = msg.get("id")
        ticket = self.jobs.owns(rid) if isinstance(rid, int) else None
        history = self.session.history
        slot = history.active(ticket) if ticket is not None else None
        before = self.document
        rows, kept = set(before.rows), set(before.contributors())
        outcome = self.jobs.reply(msg)
        if outcome is Outcome.APPLIED and slot is not None and isinstance(slot.intent, PendingFind):
            self._found(slot, rows, kept)
        self._on_change()
        if outcome is Outcome.APPLIED:
            # A find lands later than its click: the view may have moved on since.
            self._tell_off_screen(before, self.document)
        return outcome

    def _found(self, slot: Slot, rows: set[int], kept: set[int]) -> None:
        """After a find's answer: a note where it changed nothing, or its new row."""
        answer, intent = slot.answer, slot.intent
        reason = (answer.reason if isinstance(answer, Rejected)
                  else Refusal.NOTHING_FOUND if answer is Empty.NOTHING_FOUND else None)
        if reason is not None and isinstance(intent, PendingFind) \
                and isinstance(intent.request, Find):
            # It changed nothing: Undo never names it. Its note stays at the click.
            self._notes[slot.seq] = (intent.request.point, words.refusal(reason))
            self.session.history.forget(slot)
            self._steps.pop(slot.seq, None)
            self.session.publish()
            return
        for row in set(self.document.rows) - rows:
            self._found_by[row] = slot.seq
        if set(self.document.contributors()) - kept:
            self.teaching.kept()
            self.teaching.finish_strip()
            self._kept_at = self._clock()

    def retry(self, seq: int) -> None:
        slot = next((s for s in self.session.history.slots if s.seq == seq), None)
        if slot is not None:
            self.jobs.retry(slot)
            self._on_change()

    def alternates(self, row: int) -> tuple[Candidate, ...]:
        """The other masks SAM gave the find that made a row, for Objects here."""
        seq = self._found_by.get(row)
        slot = next((s for s in self.session.history.slots if s.seq == seq), None)
        return self.jobs.alternates(slot) if slot is not None else ()

    def use_alternate(self, row: int, candidate: Candidate) -> Slot | None:
        """Objects here's other shape for a row: its pixels and its decode, as one step."""
        shape = Row.from_record(row, "", candidate.record)
        label = f"Use another shape for {words.name(self.document, row)}"
        return self._record(Command(lambda d: d.replace(row, shape.mask, shape.alpha,
                                                        shape.asset), (row,)), label)

    def worker_lost(self) -> None:
        """The worker exited: finds out fail, for Retry; an edit's decode goes again later."""
        self.jobs.worker_lost()
        editing = self.editing
        if editing is not None and editing.pending is not None:
            editing.pending = None
            editing.after_decode = AfterDecode.WAIT
        # Strokes waiting for their coverage ask the next worker: the page sends once it's up.
        # So does a stroke being dragged.
        self._ask_snaps(self.snaps.lost())
        self._drag_snaps()
        self._on_change()

    def close(self) -> None:
        """The image is closing: stop every request; no answer reaches this history."""
        self.jobs.close()
        editing = self.editing
        if editing is not None and editing.pending is not None:
            self.work.cancel(editing.pending)

    def choose(self, use: int | None) -> Outcome:
        """Replace (a known row's id), Keep separate (the new row's id), or drop (None)."""
        choice = self.choice()
        if choice is None:
            return Outcome.IGNORED
        before = self.document
        outcome = self.session.choose(choice[0], use)
        self._changed()
        self._tell_off_screen(before, self.document)
        return outcome

    # ---------- Esc, undo, leaving ----------
    def escape(self) -> Escape:
        """Esc, in its order; returns what it did."""
        meaning = self.escape_meaning()
        history = self.session.history
        if meaning is Escape.NEW_FIND:
            self.pointer.armed = Armed.NOTHING
        elif meaning is Escape.DRAFT:
            self.discard_draft()
            return meaning            # only the draft changed: nothing else to redo
        elif meaning is Escape.CHOICE:
            self.choose(None)
        elif meaning is Escape.COMBINE:
            self.cancel_combine()
        elif meaning is Escape.SPLIT:
            self.cancel_split()
        elif meaning is Escape.EDIT:
            self.discard_edit()
        elif meaning in (Escape.SCAN, Escape.SCAN_WITH_CLICK):
            scan = self.scanning()
            if scan is not None:
                self.jobs.cancel(scan)
        elif meaning is Escape.FINDS:
            for slot in list(history.slots):
                if isinstance(slot.intent, PendingFind) and slot.status in _STOPPABLE:
                    self.jobs.cancel(slot)
        if not any(slot.status is Status.PAUSED for slot in history.slots):
            self.held = Held.RUNNING
        self._changed()
        return meaning

    def undo(self) -> None:
        if self.splitting is not None:
            self._split_send(self.splitting.undo())
            return
        if self.editing is not None:
            self._edit_send(self.editing.edit.undo())
            self._on_change()
            return
        if self.find_draft is not None:
            self._draft_undo()
            return
        slots = self.session.history.slots
        if not slots:
            return
        seq = slots[-1].seq
        if self.jobs.undo() is not None:
            self._undone.append(seq)
        self._changed()

    def redo(self) -> None:
        if self.splitting is not None:
            return
        if self.editing is not None:
            self._edit_send(self.editing.edit.redo())
            self._on_change()
            return
        if self.find_draft is not None:
            self._draft_redo()
            return
        slot = self.jobs.redo()
        if slot is not None and self._undone:
            self._undone.pop()
        self._changed()

    def leave_page(self) -> Held:
        """Leaving Segment: unfinished model work pauses; PAUSED when there's some to Resume."""
        self.jobs.pause()
        held = any(slot.status is Status.PAUSED for slot in self.session.history.slots)
        editing = self.editing
        if editing is not None and editing.pending is not None:
            self.work.cancel(editing.pending)
            editing.pending = None
            editing.held = Held.PAUSED
        edit_held = editing is not None and editing.held is Held.PAUSED
        self.held = Held.PAUSED if held or edit_held else Held.RUNNING
        self._on_change()
        return self.held

    def resume(self) -> None:
        """Resume, and coming back to Segment: send the held work again, as fresh
        attempts, and send new finds at once. Nothing held is fine."""
        self.jobs.resume()
        self.held = Held.RUNNING
        editing = self.editing
        if editing is not None and editing.held is Held.PAUSED:
            editing.held = Held.RUNNING
            self._edit_send(editing.edit.request(), Resend.ALWAYS)
        self._changed()

    # ---------- Edit shape ----------
    def begin_edit(self, row: int) -> Question | None:
        """E, Enter on a row, or the menu's Edit shape. Asks first if another edit has changes."""
        if row not in self.document.rows:
            return None
        editing = self.editing
        if editing is not None:
            if editing.target == row:
                return None
            if editing.edit.dirty:
                return Question(editing.target, row)
            self.discard_edit()
        self.discard_draft()
        self.combine = None
        if self.splitting is not None:
            self.cancel_split()
        self.pointer.escape()
        edit = Edit(self.session.history, row)
        document = self.document
        radius = max(MIN_BRUSH_PX, min(document.width, document.height) * FIRST_BRUSH_SHARE)
        start = edit.start
        start_png = self._start_png(start.mask, start.alpha)
        self.editing = Editing(edit, row, radius, asset=start.asset, shown_png=start_png)
        self.editing.decoded[(start.draft.prompts, start.draft.box)] = _start_decoded(
            start, start_png)
        self.editing.preview = (start.mask, start.alpha)
        self._on_change()
        return None

    def edit_target_at(self, widget: Widget, source: Source, keys: Keys = Keys.PLAIN) -> int | None:
        """The row E would edit here: the object the badge names."""
        action = self.pointer.target(widget, source, keys)
        if isinstance(action, SetEye) and action.row != WHOLE_PHOTO:
            return action.row
        if isinstance(action, CutTarget):
            return action.cutter
        return None

    def resolve_switch(self, question: Question, answer: Switch) -> None:
        if answer is Switch.STAY or self.editing is None:
            return
        if answer is Switch.APPLY:
            self.apply_edit()
            if self.editing is not None:   # still waiting for its decode: stay
                return
        else:
            self.discard_edit()
        self.begin_edit(question.wanted)

    def set_tool(self, tool: Tool) -> None:
        if self.editing is not None:
            self.editing.tool = tool
            self._on_change()

    def tool_now(self, keys: Keys) -> Tool:
        """The tool a press uses: Ctrl turns either brush into Paint out while it's held."""
        editing = self.editing
        if editing is None:
            return Tool.POINTS
        if keys is Keys.CTRL and editing.tool is not Tool.POINTS:
            return Tool.PAINT_OUT
        return editing.tool

    def brush(self, step: int) -> None:
        """[ and ]: the brush's size, Edit shape's or Split's repaint drag's."""
        splitting = self.splitting
        if splitting is not None:
            radius = splitting.radius * (BRUSH_STEP ** step)
            splitting.radius = max(MIN_BRUSH_PX, min(MAX_BRUSH_PX, radius))
            self._on_change()
            return
        editing = self.editing
        if editing is not None:
            radius = editing.radius * (BRUSH_STEP ** step)
            editing.radius = max(MIN_BRUSH_PX, min(MAX_BRUSH_PX, radius))
            self._on_change()

    def set_brush_edge(self, edge: Edge) -> None:
        """Shift down or up: whether the next stroke follows the photo's edges or paints exactly."""
        if edge is not self.brush_edge:
            self.brush_edge = edge
            if self.editing is not None:
                self._on_change()

    def remove_box(self) -> None:
        editing = self.editing
        if editing is not None and editing.draft.box is not None:
            self._edit_change(replace(editing.draft, box=None))

    def remove_selected_point(self) -> bool:
        """Delete in Edit shape: the point under the pointer goes."""
        editing = self.editing
        if editing is None or editing.selected is None:
            return False
        self._remove_point(editing.selected)
        return True

    def edit_hover(self, source: Source) -> str:
        """In Edit shape: what's under the pointer says what a click does to it."""
        editing = self.editing
        if editing is None:
            return ""
        editing.selected = self._marker_at(editing.draft.prompts, source)
        return "Remove point" if editing.selected is not None else ""

    def _marker_at(self, prompts: tuple[Prompt, ...], source: Source) -> int | None:
        """The index of the point within grab reach of ``source``, nearest first; None for none."""
        reach = MARKER_GRAB_PX / max(self.scale, 1e-6)
        best = None
        for index, prompt in enumerate(prompts):
            gap = dist(source, (prompt.x + 0.5, prompt.y + 0.5))
            if gap <= reach and (best is None or gap < best[0]):
                best = (gap, index)
        return best[1] if best else None

    def _handle_at(self, box: Box | None, source: Source) -> str:
        """The handle of ``box`` within grab reach of ``source``; "" for none."""
        if box is None:
            return ""
        x0, y0, x1, y1 = box
        xs = {"x0": x0, "x1": x1, "": (x0 + x1) / 2}
        ys = {"y0": y0, "y1": y1, "": (y0 + y1) / 2}
        reach = HANDLE_GRAB_PX / max(self.scale, 1e-6)
        for name, (ex, ey) in HANDLES.items():
            if abs(xs[ex] - source[0]) <= reach and abs(ys[ey] - source[1]) <= reach:
                return name
        return ""

    def _in_box(self, box: Box | None, source: Source) -> bool:
        return box is not None and box[0] <= source[0] <= box[2] and box[1] <= source[1] <= box[3]

    def _edit_begin(self, widget: Widget, source: Source, keys: Keys, count: int) -> None:
        self._edit_press = None
        self._end_drag(None)
        editing = self.editing
        if editing is None or count != 1:
            return
        tool = self.tool_now(keys)
        if tool is not Tool.POINTS:
            sign = PaintSign.IN if tool is Tool.PAINT_IN else PaintSign.OUT
            self._edit_press = _EditPress(_Gesture.STROKE, widget, source, keys, sign=sign,
                                          stroke=[source], edge=self.brush_edge)
            return
        marker = self._marker_at(editing.draft.prompts, source)
        handle = self._handle_at(editing.draft.box, source)
        if handle:
            gesture = _Gesture.HANDLE
        elif marker is not None:
            gesture = _Gesture.REMOVE_POINT
        elif self._in_box(editing.draft.box, source):
            gesture = _Gesture.MOVE_BOX
        else:
            gesture = _Gesture.POINT
        self._edit_press = _EditPress(gesture, widget, source, keys, handle=handle,
                                      box=editing.draft.box, marker=marker)

    def _edit_motion(self, widget: Widget, source: Source) -> None:
        press = self._edit_press
        if press is None:
            return
        if press.gesture is _Gesture.STROKE:
            press.stroke.append(source)
            self._drag_snaps()
            return
        moved = max(abs(now - then) for now, then in zip(widget, press.widget))
        if moved >= BOX_LATCH_PX:
            press.drag = Drag.BOX
            if press.gesture in (_Gesture.POINT, _Gesture.REMOVE_POINT):
                press.gesture = _Gesture.NEW_BOX

    def edit_box_preview(self, source: Source) -> tuple[int, int, int, int] | None:
        """The box an Edit shape drag would leave, while it's dragged."""
        press = self._edit_press
        if press is None or press.drag is Drag.CLICK:
            return None
        return self._dragged_box(press, source)

    def _dragged_box(self, press: _EditPress, source: Source) -> tuple[int, int, int, int]:
        document = self.document

        def clamp(x: float, y: float) -> tuple[int, int]:
            return (max(0, min(document.width, floor(x))),
                    max(0, min(document.height, floor(y))))

        x, y = clamp(*source)
        if press.gesture is _Gesture.NEW_BOX or press.box is None:
            x0, y0 = clamp(*press.source)
            return min(x, x0), min(y, y0), max(x, x0), max(y, y0)
        bx0, by0, bx1, by1 = press.box
        if press.gesture is _Gesture.MOVE_BOX:
            dx = floor(source[0] - press.source[0])
            dy = floor(source[1] - press.source[1])
            dx = max(-bx0, min(document.width - bx1, dx))
            dy = max(-by0, min(document.height - by1, dy))
            return bx0 + dx, by0 + dy, bx1 + dx, by1 + dy
        edges = {"x0": bx0, "y0": by0, "x1": bx1, "y1": by1}
        ex, ey = HANDLES[press.handle]
        if ex:
            edges[ex] = x
        if ey:
            edges[ey] = y
        x0, x1 = sorted((edges["x0"], edges["x1"]))
        y0, y1 = sorted((edges["y0"], edges["y1"]))
        return x0, y0, x1, y1

    def stroke_preview(self) -> Stroke | None:
        """The stroke being painted, before its release adds it."""
        press = self._edit_press
        editing = self.editing
        if press is None or editing is None or press.gesture is not _Gesture.STROKE:
            return None
        return Stroke(press.sign, editing.radius, tuple(press.stroke), press.edge)

    def stroke_shown(self) -> tuple[PaintSign, DragShown] | None:
        """The stroke being painted as the canvas shows it: its sign, and masks drawn together.

        A stroke that follows edges shows what the worker worked out of it so
        far, and its disc where nothing has landed yet (Snaps.drag_shown).
        """
        stroke = self.stroke_preview()
        if stroke is None:
            return None
        document = self.document
        return stroke.sign, self.snaps.drag_shown(stroke, document.width, document.height)

    def _drag_snaps(self) -> None:
        """Ask the worker for the dragged stroke's new stretches, and cancel what's moot."""
        stroke = self.stroke_preview()
        if stroke is None:
            return
        asks = self.snaps.drag(stroke, self._clock())
        for job in asks.cancel:
            self.work.cancel(job)
        for job in asks.send:
            self.work.request_snap(job)

    def _end_drag(self, released: Stroke | None) -> None:
        for job in self.snaps.end_drag(released):
            self.work.cancel(job)

    def _edit_release(self, widget: Widget, source: Source) -> None:
        press, self._edit_press = self._edit_press, None
        editing = self.editing
        if press is None or editing is None:
            self._end_drag(None)
            return
        draft = editing.draft
        if press.gesture is _Gesture.STROKE:
            press.stroke.append(source)
            stroke = Stroke(press.sign, editing.radius, tuple(press.stroke), press.edge)
            self._end_drag(stroke)
            self._edit_change(replace(draft, strokes=(*draft.strokes, stroke)))
            return
        if press.drag is Drag.BOX:
            box = self._dragged_box(press, source)
            if box[2] - box[0] >= 1 and box[3] - box[1] >= 1:
                self._edit_change(replace(draft, box=box))
            return
        if press.gesture is _Gesture.REMOVE_POINT and press.marker is not None:
            self._remove_point(press.marker)
            return
        x, y = source
        if not (0 <= x < self.document.width and 0 <= y < self.document.height):
            return
        sign = PointSign.MINUS if press.keys is Keys.CTRL else PointSign.PLUS
        prompt = Prompt(sign, floor(x), floor(y))
        self._edit_change(replace(draft, prompts=(*draft.prompts, prompt)))

    def _remove_point(self, index: int) -> None:
        editing = self.editing
        if editing is None:
            return
        prompts = editing.draft.prompts
        if 0 <= index < len(prompts):
            editing.selected = None
            self._edit_change(replace(editing.draft,
                                      prompts=prompts[:index] + prompts[index + 1:]))

    def _edit_change(self, draft: Draft) -> None:
        editing = self.editing
        if editing is not None:
            self._edit_send(editing.edit.change(draft))
            self._on_change()

    def _edit_send(self, request: EditRequest | None,
                   resend: Resend = Resend.IF_CHANGED) -> None:
        """Decode a revision, unless its prompts were decoded already and only strokes changed."""
        editing = self.editing
        if editing is None or request is None:
            return
        self._ask_snaps(_strokes(request.draft))
        key = (request.draft.prompts, request.draft.box)
        if editing.pending is not None and (editing.pending != request
                                            or resend is Resend.ALWAYS):
            self.work.cancel(editing.pending)
            editing.pending = None
        known = editing.decoded.get(key)
        if known is not None:
            self._edit_full(request, known)
            return
        if not request.draft.prompts and request.draft.box is None:
            # Nothing left to decode: back to the starting mask, with the strokes.
            self._edit_full(request, _start_decoded(editing.edit.start))
            return
        if self.held is Held.PAUSED:
            editing.held = Held.PAUSED
            return
        editing.pending = request
        start = editing.edit.start
        self.work.request_edit(request, self._start_png(start.mask, start.alpha),
                               editing.shown_png)

    def edited(self, request: EditRequest, record: Mapping[str, Any]) -> Outcome:
        """An edit revision's full decode, as a publish_mask record."""
        editing = self.editing
        if editing is None or request != editing.edit.request():
            return Outcome.IGNORED
        editing.pending = None
        row = Row.from_record(editing.target, "", record)
        key = (request.draft.prompts, request.draft.box)
        decoded = Decoded(row.mask, row.alpha, record.get("mask"), row.asset)
        editing.decoded[key] = decoded
        self._edit_full(request, decoded)
        self._on_change()
        return Outcome.APPLIED

    def edit_failed(self, request: EditRequest, cause: str) -> None:
        editing = self.editing
        if editing is not None and request == editing.pending:
            editing.pending = None
            editing.after_decode = AfterDecode.WAIT
            self._on_notice(words.find_failed(cause))
            self._on_change()

    def _edit_full(self, request: EditRequest, decoded: Decoded) -> None:
        editing = self.editing
        if editing is None:
            return
        document = self.document
        # The strokes go into the shape, for picking and for SAM's own edge. The asset
        # stays the decode's: matting solves that, and strokes_on replays them onto it.
        strokes = _strokes(request.draft)
        # While a stroke waits, it paints what has landed and its disc elsewhere, as it showed
        # while it was dragged; Apply waits for the rest below.
        shaped, soft = paint.paint(decoded.mask, decoded.alpha, list(strokes[decoded.baked:]),
                                   document.width, document.height,
                                   lambda stroke: self.snaps.coverage_so_far(
                                       stroke, document.width, document.height))
        target, asset = editing.target, decoded.asset
        editing.preview = (shaped, soft)
        editing.asset = asset
        editing.shown_png = decoded.png
        if self.snaps.waiting(strokes):
            # A stroke still paints its disc until its coverage lands: Apply waits for it,
            # and snapped paints this revision again then.
            return
        if editing.edit.full(request, Command(lambda d: d.replace(target, shaped, soft, asset),
                                              (target,))) is Outcome.APPLIED:
            editing.full_revision = request.revision
        if editing.after_decode is AfterDecode.APPLY:
            self.apply_edit()

    def _ask_snaps(self, strokes: Iterable[Stroke]) -> None:
        """Ask the worker for the coverage of every stroke here still waiting for one."""
        for job in self.snaps.wanted(strokes):
            self.work.request_snap(job)

    def snapped(self, job: SnapJob, answer: Answer) -> Outcome:
        """The worker's answer to a stretch's seg_snap: the edit, or the drag, paints with it."""
        owners = self.snaps.owners(job)
        outcome = self.snaps.answer(job, answer)
        if outcome is Outcome.IGNORED:
            return outcome
        if not owners:
            # The dragged stroke's: only the canvas shows it. What grew meanwhile goes out.
            self._drag_snaps()
            self._on_brush()
            return outcome
        if isinstance(answer, Failed):
            self._on_notice(words.snap_failed(str(answer.cause)))
        elif isinstance(answer, Canceled):
            self._ask_snaps(owners)
        # A stroke still waiting for another stretch keeps what it shows: painting a big shape
        # again for each stretch would hold the window up once for each.
        settled = [stroke for stroke in owners if not self.snaps.waiting((stroke,))]
        if settled:
            self._repaint(settled)
        return outcome

    def snap_failed(self, job: SnapJob, cause: str) -> None:
        """A stretch's seg_snap couldn't be sent or answered: its strokes paint their discs."""
        owners = self.snaps.owners(job)
        if self.snaps.give_up(job, SnapWorkerError(cause)) is Outcome.IGNORED:
            return
        if not owners:
            self._on_brush()
            return
        self._on_notice(words.snap_failed(cause))
        self._repaint(owners)

    def _repaint(self, strokes: Iterable[Stroke]) -> None:
        """Paint the edit's revision again when it holds one of ``strokes``, whose coverage
        changed."""
        editing = self.editing
        if editing is not None and any(stroke in editing.draft.strokes for stroke in strokes):
            request = editing.edit.request()
            draft = request.draft
            known = editing.decoded.get((draft.prompts, draft.box))
            if known is None and not draft.prompts and draft.box is None:
                known = _start_decoded(editing.edit.start)
            if known is not None:
                self._edit_full(request, known)
        self._on_change()

    def apply_edit(self) -> Outcome:
        """Enter, or Apply: the whole edit becomes one page step."""
        editing = self.editing
        if editing is None:
            return Outcome.IGNORED
        if not editing.edit.dirty:
            self.discard_edit()
            return Outcome.IGNORED
        revision = editing.edit.revision
        if editing.full_revision == revision and editing.confirmed_revision != revision:
            # Enter applies at once, unless what it cuts changes where no view shows.
            hidden = self._edit_off_screen(editing)
            if hidden is not None:
                return self._ask_apply(editing, hidden)
        label = f"Edit shape of {words.name(self.document, editing.target)}"
        outcome = editing.edit.apply()
        if outcome is Outcome.IGNORED:
            # Its full decode is on its way: apply when it lands.
            editing.after_decode = AfterDecode.APPLY
            self._on_change()
            return outcome
        slots = self.session.history.slots
        self.editing = None
        self.asking = None
        self.session.publish()
        if slots:
            # Seen, or asked about: nothing more to say.
            self._recorded(slots[-1], label, Notice.SAID)
        self.teaching.used(Hint.EDIT_SHAPE)
        return outcome

    def _ask_apply(self, editing: Editing, hidden: OffScreen) -> Outcome:
        """Apply's question: it names the objects changing off screen, and Enter still applies."""
        document = self.document
        parts = [words.name(document, ident) for ident in hidden.rows]
        heading, body = words.apply_off_screen(words.name(document, editing.target), parts)
        # A waiting Enter is answered by the question now, not by the decode landing.
        editing.after_decode = AfterDecode.WAIT
        self.asking = AskApply(editing.target, hidden, heading, body)
        self._on_change()
        self._on_ask_apply(self.asking)
        return Outcome.IGNORED

    def answer_apply(self, answer: ApplyAnswer) -> Outcome:
        """Apply records the edit as it is; Show and Stay go back to editing."""
        asked, self.asking = self.asking, None
        editing = self.editing
        if asked is None or editing is None or editing.target != asked.target:
            return Outcome.IGNORED
        if answer is ApplyAnswer.APPLY:
            editing.confirmed_revision = editing.edit.revision
            return self.apply_edit()
        self._on_change()
        return Outcome.IGNORED

    def discard_edit(self) -> None:
        """Esc, or Discard: the object stays as it was."""
        editing, self.editing = self.editing, None
        self._edit_press = None
        self._end_drag(None)
        self.asking = None
        if editing is None:
            return
        if editing.pending is not None:
            self.work.cancel(editing.pending)
        editing.edit.discard()
        self._on_change()

    def editing_shape(self) -> EditingShape | None:
        """The open edit, as live matting plans it: its row and its newest decode's asset."""
        editing = self.editing
        return EditingShape(editing.target, editing.asset) if editing is not None else None

    def edit_preview_text(self) -> str:
        editing = self.editing
        return words.edit_preview(self.document, editing.target) if editing else ""


def _shown_over(earlier: FindDraft, shown: FindDraft) -> FindDraft:
    """An earlier state of a draft, coming back: the outline shown stays until its own decode."""
    return replace(earlier, outline=shown.outline, outline_revision=shown.outline_revision)


def _has_area(box: Box) -> bool:
    """A box flattened against the photo's edge has nothing inside it to find."""
    return box[2] > box[0] and box[3] > box[1]


def _stack(document: Document, x: int, y: int) -> tuple[int, ...]:
    """The canvas objects at a pixel, largest first."""
    stack: tuple[int, ...] = document.geometry.stack(x, y)  # type: ignore[no-untyped-call]
    return stack


def strokes_on(row: Row, alpha: Alpha | None, width: int, height: int,
               coverage: Coverage) -> Alpha | None:
    """A soft edge with the row's brush strokes replayed onto it, in a width x height photo.

    A matte is solved from the decode, before the strokes, so they replay on
    it, each with its coverage (SegmentBinding.snaps): Result and Save both
    read this, and a stroke never solves again. A piece of a Split takes its
    parent's matte, clipped (segment_partition), and its own strokes on top.
    """
    if alpha is None:
        return None
    alpha = through_partition(row, row.mask, alpha, width, height, coverage)[1]
    strokes = replayed_strokes(row)
    if not strokes or alpha is None:
        return alpha
    return paint.paint(row.mask, alpha, list(strokes), width, height, coverage)[1]


def replayed_strokes(row: Row) -> tuple[Stroke, ...]:
    """The brush strokes strokes_on replays onto a row's matte."""
    return _strokes(row.draft)


def _strokes(draft: Draft) -> tuple[Stroke, ...]:
    return tuple(stroke for stroke in draft.strokes if isinstance(stroke, Stroke))


def _start_decoded(start: Row, png: str | None = None) -> Decoded:
    """An Edit's starting shape as a decode: the row as applied, its strokes already in."""
    return Decoded(start.mask, start.alpha, png, start.asset, baked=len(_strokes(start.draft)))

