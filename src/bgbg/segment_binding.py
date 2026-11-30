"""The Segment page's behaviour, without GTK: what each press, key and row action does.

The canvas and the Objects list both call SegmentBinding, which resolves
every input through segment_controller and records it in the image's
history. So a row's eye and a click on the canvas dispatch the very same
action, and the badge names the action the release will take.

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
from segment_brush import Answer, Canceled, Failed, SnapJob, Snaps, SnapWorkerError
from segment_controller import (
    BOX_LATCH_PX,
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
    Alpha,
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
from segment_work import Work

Source = tuple[float, float]

MARKER_GRAB_PX = 9.0
"""A press this near an Edit shape point, in widget pixels, is on the point."""

HANDLE_GRAB_PX = 10.0
"""A press this near a box handle, in widget pixels, takes the handle."""

EDIT_HINT_MS = 4000.0
""""E to edit shape" shows for this long after a keep."""

PAN_HINT_MS = 5000.0
""""Space+drag pans" shows for this long after zooming past the window."""

BRUSH_STEP = 1.25
"""[ and ] shrink and grow the brush by this factor."""

MIN_BRUSH_PX, MAX_BRUSH_PX = 1.0, 512.0
"""The brush's radius, in source pixels."""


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
    NEW_FIND = "Esc disarms New find"
    COMBINE = "Esc cancels Combine"
    CHOICE = "Esc drops the new find"
    EDIT = "Esc discards the edit"
    SCAN = "Esc cancels Find all"
    SCAN_WITH_CLICK = "Esc cancels the scan, then your click runs"
    FINDS = "Esc cancels the find"


class Switch(Enum):
    """The answer to "Apply your edit first?" when another row's edit is asked for."""

    APPLY = "apply"
    DISCARD = "discard"
    STAY = "stay"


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


@dataclass(frozen=True)
class Question:
    """Ask before switching rows: the open edit on ``current`` has changes."""

    current: int
    wanted: int


@dataclass(frozen=True)
class Decoded:
    """One decode of an edit's prompts: its mask, soft edge, mask PNG and asset."""

    mask: HitMask
    alpha: Alpha | None
    png: str | None
    asset: MaskAsset | None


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
    ``on_notice`` for a short refusal or note in the footer.
    """

    def __init__(self, session: SegmentSession, link: Link, work: Work, teaching: Teaching,
                 clock: Callable[[], float],
                 settings: Callable[[], Mapping[str, Any]] = dict,
                 on_change: Callable[[], None] = lambda: None,
                 on_toast: Callable[[str, Undo], None] = lambda text, undo: None,
                 on_notice: Callable[[str], None] = lambda text: None,
                 start_png: Callable[[HitMask, Alpha | None], str | None] = lambda m, a: None,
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
        self.editing: Editing | None = None
        self._edit_press: _EditPress | None = None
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
        return self.session.history.document

    @property
    def pointer(self) -> Controller:
        return self.session.pointer

    def undo_label(self) -> str | None:
        if self.editing is not None and self.editing.edit.dirty:
            return "edit step"
        slots = self.session.history.slots
        return self._steps.get(slots[-1].seq, "last step") if slots else None

    def redo_label(self) -> str | None:
        if self.editing is not None:
            return None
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
        if self.combine is not None:
            return Escape.COMBINE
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
        document = self.pointer.doc
        if self.editing is not None:
            return Hover(None, None)
        x, y = source
        inside = 0 <= x < document.width and 0 <= y < document.height
        point = (floor(x), floor(y))
        stack = _stack(document, *point) if inside else ()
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
        if self.editing is not None:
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
        self._armed_at_press = self.pointer.armed
        self.pointer.begin(widget, source, keys, count)

    def drag(self, widget: Widget, source: Source) -> Action | None:
        """The press moved: what its release would do, a box once it latched."""
        if self.editing is not None:
            self._edit_motion(widget, source)
            return None
        return self.pointer.motion(widget, source)

    def dragging_box(self) -> bool:
        press = self.pointer.press
        return press is not None and press.drag is Drag.BOX

    def release(self, widget: Widget, source: Source, count: int = 1) -> Result:
        """The release acts on what the press promised, or on nothing; never on another target."""
        if self.editing is not None:
            self._edit_release(widget, source)
            return None
        if self.combine is not None:
            if count == 1:
                self._combine_click(source)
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
        if action is None:
            return None
        if isinstance(action, Blocked):
            self._on_notice(words.refusal(action.reason))
            return Rejected(action.reason)
        return self.dispatch(action)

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

    def _recorded(self, slot: Slot, label: str) -> None:
        self._steps[slot.seq] = label
        self._undone.clear()
        self._changed()

    def _record(self, command: Command, label: str) -> Slot | None:
        try:
            slot = self.session.record(command)
        except SegmentDocumentError as error:
            self._on_notice(words.refusal(getattr(error, "refusal", Refusal.TARGET_CHANGED)))
            return None
        self._recorded(slot, label)
        return slot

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
        slot = self._record(Command(lambda d: d.cut_all(pairs, cutter), (cutter, *bases)), label)
        if slot is not None:
            self._on_toast(label, Undo.OFFERED)
        return slot

    def delete(self, row: int) -> Slot | None:
        label = words.delete_step(self.document, row)
        slot = self._record(Command(lambda d: d.delete(row), (row,)), label)
        if slot is not None:
            self._on_toast(label.replace("Delete", "Deleted", 1), Undo.OFFERED)
        return slot

    def rename(self, row: int, name: str) -> Slot | None:
        name = name.strip()
        if not name or name == words.name(self.document, row):
            return None
        label = f"Rename {words.name(self.document, row)}"
        return self._record(Command(lambda d: d.rename(row, name), (row,)), label)

    def keep_all_wholes(self) -> Slot | None:
        """The list menu's Keep all wholes, through the document's own rule."""
        before = set(self.document.contributors())
        slot = self._record(Command(Document.keep_wholes), "Keep all wholes")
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
        slot = self._record(Command(Document.keep_none), "Keep none")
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
        if self.editing is not None:
            return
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
        row = self._combine_row(_stack(document, floor(x), floor(y)))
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
        rows, kept = set(self.document.rows), set(self.document.contributors())
        outcome = self.jobs.reply(msg)
        if outcome is Outcome.APPLIED and slot is not None and isinstance(slot.intent, PendingFind):
            self._found(slot, rows, kept)
        self._on_change()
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
        self._ask_snaps(self.snaps.lost())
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
        outcome = self.session.choose(choice[0], use)
        self._changed()
        return outcome

    # ---------- Esc, undo, leaving ----------
    def escape(self) -> Escape:
        """Esc, in its order; returns what it did."""
        meaning = self.escape_meaning()
        history = self.session.history
        if meaning is Escape.NEW_FIND:
            self.pointer.armed = Armed.NOTHING
        elif meaning is Escape.CHOICE:
            self.choose(None)
        elif meaning is Escape.COMBINE:
            self.cancel_combine()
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
        if self.editing is not None:
            self._edit_send(self.editing.edit.undo())
            self._on_change()
            return
        slots = self.session.history.slots
        if not slots:
            return
        seq = slots[-1].seq
        if self.jobs.undo() is not None:
            self._undone.append(seq)
        self._changed()

    def redo(self) -> None:
        if self.editing is not None:
            self._edit_send(self.editing.edit.redo())
            self._on_change()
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
        """Resume: send the held work again, as fresh attempts."""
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
        self.combine = None
        self.pointer.escape()
        edit = Edit(self.session.history, row)
        document = self.document
        radius = max(MIN_BRUSH_PX, min(document.width, document.height) / 60)
        start = edit.start
        start_png = self._start_png(start.mask, start.alpha)
        self.editing = Editing(edit, row, radius, asset=start.asset, shown_png=start_png)
        self.editing.decoded[(start.draft.prompts, start.draft.box)] = \
            Decoded(start.mask, start.alpha, start_png, start.asset)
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
        """[ and ]: the brush's size."""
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
        editing.selected = self._marker_at(source)
        return "Remove point" if editing.selected is not None else ""

    def _marker_at(self, source: Source) -> int | None:
        editing = self.editing
        if editing is None:
            return None
        reach = MARKER_GRAB_PX / max(self.scale, 1e-6)
        best = None
        for index, prompt in enumerate(editing.draft.prompts):
            gap = dist(source, (prompt.x + 0.5, prompt.y + 0.5))
            if gap <= reach and (best is None or gap < best[0]):
                best = (gap, index)
        return best[1] if best else None

    def _handle_at(self, source: Source) -> str:
        editing = self.editing
        box = editing.draft.box if editing is not None else None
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

    def _in_box(self, source: Source) -> bool:
        editing = self.editing
        box = editing.draft.box if editing is not None else None
        return box is not None and box[0] <= source[0] <= box[2] and box[1] <= source[1] <= box[3]

    def _edit_begin(self, widget: Widget, source: Source, keys: Keys, count: int) -> None:
        self._edit_press = None
        editing = self.editing
        if editing is None or count != 1:
            return
        tool = self.tool_now(keys)
        if tool is not Tool.POINTS:
            sign = PaintSign.IN if tool is Tool.PAINT_IN else PaintSign.OUT
            self._edit_press = _EditPress(_Gesture.STROKE, widget, source, keys, sign=sign,
                                          stroke=[source], edge=self.brush_edge)
            return
        marker = self._marker_at(source)
        handle = self._handle_at(source)
        if handle:
            gesture = _Gesture.HANDLE
        elif marker is not None:
            gesture = _Gesture.REMOVE_POINT
        elif self._in_box(source):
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

    def _edit_release(self, widget: Widget, source: Source) -> None:
        press, self._edit_press = self._edit_press, None
        editing = self.editing
        if press is None or editing is None:
            return
        draft = editing.draft
        if press.gesture is _Gesture.STROKE:
            press.stroke.append(source)
            stroke = Stroke(press.sign, editing.radius, tuple(press.stroke), press.edge)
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
            start = editing.edit.start
            self._edit_full(request, Decoded(start.mask, start.alpha, None, start.asset))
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
        shaped, soft = paint.paint(decoded.mask, decoded.alpha, list(strokes),
                                   document.width, document.height, self.snaps.coverage)
        target, asset = editing.target, decoded.asset
        editing.preview = (shaped, soft)
        editing.asset = asset
        editing.shown_png = decoded.png
        if self.snaps.waiting(strokes):
            # A stroke still paints its disc until its coverage lands: Apply waits for it,
            # and snapped paints this revision again then.
            return
        editing.edit.full(request, Command(lambda d: d.replace(target, shaped, soft, asset),
                                           (target,)))
        if editing.after_decode is AfterDecode.APPLY:
            self.apply_edit()

    def _ask_snaps(self, strokes: Iterable[Stroke]) -> None:
        """Ask the worker for the coverage of every stroke here still waiting for one."""
        for job in self.snaps.wanted(strokes):
            self.work.request_snap(job)

    def snapped(self, job: SnapJob, answer: Answer) -> Outcome:
        """The worker's answer to a stroke's seg_snap: the edit paints with it."""
        outcome = self.snaps.answer(job, answer)
        if outcome is Outcome.IGNORED:
            return outcome
        if isinstance(answer, Failed):
            self._on_notice(words.snap_failed(str(answer.cause)))
        elif isinstance(answer, Canceled):
            self._ask_snaps((job.stroke,))
        self._repaint(job.stroke)
        return outcome

    def snap_failed(self, job: SnapJob, cause: str) -> None:
        """A stroke's seg_snap couldn't be sent or answered: the stroke paints its disc."""
        if self.snaps.give_up(job, SnapWorkerError(cause)) is Outcome.IGNORED:
            return
        self._on_notice(words.snap_failed(cause))
        self._repaint(job.stroke)

    def _repaint(self, stroke: Stroke) -> None:
        """Paint the edit's revision again when it holds ``stroke``, whose coverage changed."""
        editing = self.editing
        if editing is not None and stroke in editing.draft.strokes:
            request = editing.edit.request()
            draft = request.draft
            known = editing.decoded.get((draft.prompts, draft.box))
            if known is None and not draft.prompts and draft.box is None:
                start = editing.edit.start
                known = Decoded(start.mask, start.alpha, None, start.asset)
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
        label = f"Edit shape of {words.name(self.document, editing.target)}"
        outcome = editing.edit.apply()
        if outcome is Outcome.IGNORED:
            # Its full decode is on its way: apply when it lands.
            editing.after_decode = AfterDecode.APPLY
            self._on_change()
            return outcome
        slots = self.session.history.slots
        self.editing = None
        self.session.publish()
        if slots:
            self._recorded(slots[-1], label)
        self.teaching.used(Hint.EDIT_SHAPE)
        return outcome

    def discard_edit(self) -> None:
        """Esc, or Discard: the object stays as it was."""
        editing, self.editing = self.editing, None
        self._edit_press = None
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


def _stack(document: Document, x: int, y: int) -> tuple[int, ...]:
    """The canvas objects at a pixel, largest first."""
    stack: tuple[int, ...] = document.geometry.stack(x, y)  # type: ignore[no-untyped-call]
    return stack


def strokes_on(row: Row, alpha: Alpha | None, width: int, height: int,
               coverage: Coverage) -> Alpha | None:
    """A soft edge with the row's brush strokes replayed onto it, in a width x height photo.

    A matte is solved from the decode, before the strokes, so they replay on
    it, each with its coverage (SegmentBinding.snaps): Result and Save both
    read this, and a stroke never solves again.
    """
    strokes = _strokes(row.draft)
    if not strokes or alpha is None:
        return alpha
    return paint.paint(row.mask, alpha, list(strokes), width, height, coverage)[1]


def _strokes(draft: Draft) -> tuple[Stroke, ...]:
    return tuple(stroke for stroke in draft.strokes if isinstance(stroke, Stroke))

