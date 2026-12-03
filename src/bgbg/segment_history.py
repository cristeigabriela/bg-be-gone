"""Segment's undo history: one slot per gesture, in the order it was made.

Every gesture takes its place at input time. A find reserves its slot and
fills it when the worker answers, so Undo always reverses the latest
gesture, pending or done, and a late answer for an undone one is ignored.

The document after each slot comes from replaying every slot in order,
into copies of the one before.

A Find all is a transaction of its own, and Edit shape is a nested one,
with its own undo steps.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import (
    dataclass,
    field,
    replace,
)
from enum import Enum
from typing import Union

from segment_document import (
    AcceptedEdge,
    Document,
    Draft,
    Refusal,
    Row,
    SegmentDocumentError,
)
from segment_geometry import HitMask


@dataclass(frozen=True)
class Command:
    """A gesture's change to the document, written as an intention so it replays the same way.

    ``targets`` are the rows it acts on, cut ends and Combine's parts included.
    A Find all running meanwhile keeps them.
    """

    apply: Callable[[Document], None]
    targets: tuple[int, ...] = ()


@dataclass(frozen=True)
class PendingFind:
    """A click or box find, waiting for the worker's answer.

    ``request`` is what it asked: prompts and model context, captured at
    input. ``targets`` are rows it depends on, such as a Ctrl find's base.
    """

    request: object
    targets: tuple[int, ...] = ()


@dataclass(frozen=True)
class FindAll:
    """A Find all objects scan, waiting for its objects."""

    request: object


@dataclass(frozen=True)
class Scan:
    """A Find all's answer: its objects, as rows with fresh ids."""

    rows: tuple[Row, ...]


class Empty(Enum):
    """A find that worked and found nothing: not a failure."""

    NOTHING_FOUND = "nothing found"


@dataclass(frozen=True)
class Failure:
    """A find that failed, with why, for its Retry."""

    cause: Exception


@dataclass(frozen=True)
class Rejected:
    """A gesture that can't happen, and why."""

    reason: Refusal


@dataclass(frozen=True)
class AfterScan:
    """A click made while a Find all runs: resolved against the scene the scan leaves.

    ``scan`` is the scan's slot number; ``resolve`` turns the click at
    ``point`` into what it does, given the document before its own slot.
    """

    scan: int
    point: tuple[float, float]
    resolve: Callable[[Document, tuple[float, float]], Command | PendingFind | Rejected]


# What a slot holds, and the work in it that the worker answers.
Intent = Union[
    Command,
    PendingFind,
    FindAll,
    AfterScan,
]
WorkerJob = Union[
    PendingFind,
    FindAll,
]
_WORKER_JOBS = (
    PendingFind,
    FindAll,
)


class Status(Enum):
    """Where a slot's work is."""

    # Sent to the worker.
    PENDING = "pending"
    # A click behind a running Find all, not yet resolved.
    WAITING = "waiting"
    # A re-find whose answer needs Replace or Keep separate.
    CHOOSING = "choosing"
    # Held while Segment is left; Resume sends it again.
    PAUSED = "paused"
    FAILED = "failed"
    DONE = "done"


class Outcome(Enum):
    """Whether a reply or a choice took effect."""

    APPLIED = "applied"
    # Stale: an undone gesture, an earlier attempt, or the wrong kind of answer.
    IGNORED = "ignored"


@dataclass(frozen=True)
class Ticket:
    """Names one attempt at one slot's work; a worker reply must carry it back."""

    image: object
    seq: int
    attempt: int


@dataclass
class Slot:
    """One gesture's place in history.

    ``answer`` is what fills it: the worker's answer or a recorded Command,
    or a re-find's choice while it is CHOOSING.
    """

    seq: int
    intent: Intent
    status: Status
    attempt: int = 1
    answer: object = None
    # A Find all's: rows acted on while it ran, which its answer must keep.
    protected: set[int] = field(default_factory=set)
    # A Find all's: pixels of rows deleted while it ran, which it must not bring back.
    removed: list[HitMask] = field(default_factory=list)


def _answers(intent: Intent, answer: object) -> bool:
    """Whether ``answer`` is a kind of reply ``intent`` can get."""
    if isinstance(answer, Failure):
        return True
    if isinstance(intent, FindAll):
        return isinstance(answer, Scan)
    return isinstance(intent, PendingFind) and isinstance(answer, (Command, Empty, Rejected))


class History:
    """One open image's gestures, and the document each leaves."""

    def __init__(self, initial: Document) -> None:
        # Tickets from another image's history never match this one's.
        self.image = object()
        self.slots: list[Slot] = []
        self._redo: list[Slot] = []
        # The document before slot k is _states[k]; the last one is the current document.
        self._states = [initial.clone()]
        self._next = 1
        self._next_id = max([0, *initial.rows, *initial.groups, *initial.cuts]) + 1
        # The status work gets when it's sent: PAUSED while Segment is left.
        self._start_as = Status.PENDING
        # Open Edit shape sessions -> the row each edits.
        self._edits: dict[object, int] = {}

    @property
    def document(self) -> Document:
        return self._states[-1]

    def allocate_id(self) -> int:
        """A new row or cut id. Undo and a dropped redo never give one back."""
        ident = self._next_id
        self._next_id += 1
        return ident

    def before(self, slot: Slot) -> Document:
        """The document as it was when ``slot``'s gesture was made."""
        pos = next(i for i, active in enumerate(self.slots) if active is slot)
        return self._states[pos]

    def ticket(self, slot: Slot) -> Ticket:
        return Ticket(self.image, slot.seq, slot.attempt)

    def _append(self, intent: Intent, status: Status, answer: object = None) -> Slot:
        slot = Slot(self._next, intent, status, answer=answer)
        self._next += 1
        self.slots.append(slot)
        self._redo.clear()
        self._states.append(self.document)
        return slot

    def record(self, command: Command) -> Slot:
        """Apply a gesture that needs no worker, as the newest slot."""
        before = self.document
        after = before.clone()
        command.apply(after)
        self._observe(self.slots, command, before, after)
        slot = self._append(command, Status.DONE, command)
        self._states[-1] = after
        return slot

    def reserve(self, intent: WorkerJob) -> Slot:
        """Take the newest slot for work the worker will answer."""
        slot = self._append(intent, self._start_as)
        if isinstance(intent, PendingFind):
            for target in intent.targets:
                self.protect(target)
        if isinstance(intent, FindAll):
            slot.protected.update(self._edits.values())
        return slot

    def pick_after(self, scan: Slot, point: tuple[float, float],
                   resolve: Callable[[Document, tuple[float, float]],
                                     Command | PendingFind | Rejected]) -> Slot:
        """Take the newest slot for a click made while ``scan`` runs."""
        slot = self._append(AfterScan(scan.seq, point, resolve), Status.WAITING)
        self._replay(len(self.slots) - 1)
        return slot

    def _observe(self, earlier: list[Slot], command: Command,
                 before: Document, after: Document) -> None:
        """Tell the Find alls still running before ``command`` what it touched."""
        changed = {ident for ident, row in before.rows.items() if row != after.rows.get(ident)}
        removed = [before.hard(ident) for ident in before.rows if ident not in after.rows]
        for scan in earlier:
            if isinstance(scan.intent, FindAll) and scan.status is not Status.DONE:
                scan.protected.update(command.targets)
                scan.protected.update(changed)
                for mask in removed:
                    if mask not in scan.removed:
                        scan.removed.append(mask)

    def protect(self, ident: int) -> None:
        """Keep a row through every Find all still running."""
        for slot in self.slots:
            if isinstance(slot.intent, FindAll) and slot.status is not Status.DONE:
                slot.protected.add(ident)

    def _resolve_waiting(self, pos: int, before: Document) -> None:
        """Resolve a click behind a Find all, once that scan is done or gone."""
        slot = self.slots[pos]
        intent = slot.intent
        if not isinstance(intent, AfterScan):
            return
        earlier_slots = self.slots[:pos]
        scan = next((s for s in earlier_slots if s.seq == intent.scan), None)
        if scan is not None and scan.status is not Status.DONE:
            return
        action = intent.resolve(before, intent.point)
        if isinstance(action, (Command, Rejected)):
            slot.answer, slot.status = action, Status.DONE
            return
        slot.intent = action
        for earlier in earlier_slots:
            if earlier.status is not Status.DONE and isinstance(earlier.intent, FindAll):
                earlier.protected.update(action.targets)
        slot.status = self._start_as

    def _replay(self, index: int) -> None:
        """Rebuild the documents from slot ``index`` on, replaying each slot's answer."""
        del self._states[index + 1:]
        for pos in range(index, len(self.slots)):
            slot = self.slots[pos]
            before = self.document
            if slot.status is Status.WAITING:
                self._resolve_waiting(pos, before)
            after = before
            if isinstance(slot.answer, Command):
                after = before.clone()
                try:
                    slot.answer.apply(after)
                except SegmentDocumentError as error:
                    # An earlier late answer changed what this gesture acted on. Keep why.
                    slot.status, slot.answer = Status.FAILED, Failure(error)
                    self._states.append(before)
                    continue
                self._observe(self.slots[:pos], slot.answer, before, after)
            elif isinstance(slot.answer, Scan):
                after = before.clone()
                after.scan(slot.answer.rows, slot.protected, slot.removed)
            self._states.append(after)

    def active(self, ticket: Ticket) -> Slot | None:
        """The slot a reply's ticket names, if its work is still wanted."""
        return next((slot for slot in self.slots if self.ticket(slot) == ticket
                     and slot.status is Status.PENDING), None)

    def offer(self, ticket: Ticket, choice: object) -> Outcome:
        """Hold a find's answer until someone picks Replace or Keep separate."""
        slot = self.active(ticket)
        if slot is None or not isinstance(slot.intent, PendingFind):
            return Outcome.IGNORED
        slot.status, slot.answer = Status.CHOOSING, choice
        return Outcome.APPLIED

    def choose(self, slot: Slot, answer: object) -> Outcome:
        """Fill a CHOOSING slot with the answer its choice made."""
        if not any(s is slot for s in self.slots) or slot.status is not Status.CHOOSING:
            return Outcome.IGNORED
        slot.status = Status.PENDING
        return self.finish(self.ticket(slot), answer)

    def finish(self, ticket: Ticket, answer: object) -> Outcome:
        """Fill a slot with the worker's answer, and replay what came after it."""
        for pos, slot in enumerate(self.slots):
            if self.ticket(slot) != ticket or slot.status is not Status.PENDING:
                continue
            if not _answers(slot.intent, answer):
                return Outcome.IGNORED
            slot.answer = answer
            slot.status = Status.FAILED if isinstance(answer, Failure) else Status.DONE
            self._replay(pos)
            return Outcome.APPLIED
        return Outcome.IGNORED

    def retry(self, slot: Slot) -> Ticket | None:
        """Send a failed find again, as a new attempt in the same slot."""
        if (not any(s is slot for s in self.slots) or slot.status is not Status.FAILED
                or not isinstance(slot.intent, _WORKER_JOBS)):
            return None
        slot.attempt += 1
        slot.answer = None
        slot.status = self._start_as
        return self.ticket(slot) if slot.status is Status.PENDING else None

    def cancel(self, slot: Slot) -> Outcome:
        """Drop unfinished work from history, as if it was never asked."""
        for pos, active in enumerate(self.slots):
            if active is slot and slot.status is not Status.DONE:
                del self.slots[pos]
                self._replay(pos)
                return Outcome.APPLIED
        return Outcome.IGNORED

    def forget(self, slot: Slot) -> Outcome:
        """Drop a find that changed nothing: answered with a refusal, or nothing found.

        Undo only ever names a step that did something.
        """
        for pos, active in enumerate(self.slots):
            if active is slot and slot.status is Status.DONE and (
                    isinstance(slot.answer, Rejected) or slot.answer is Empty.NOTHING_FOUND):
                del self.slots[pos]
                self._replay(pos)
                return Outcome.APPLIED
        return Outcome.IGNORED

    def undo(self) -> Ticket | None:
        """Take back the newest gesture, done or pending; returns the ticket it retires."""
        if not self.slots:
            return None
        slot = self.slots.pop()
        self._states.pop()
        old = self.ticket(slot)
        slot.attempt += 1
        self._redo.append(slot)
        return old

    def redo(self) -> Slot | None:
        """Bring back the newest undone gesture. Unfinished work needs a fresh attempt."""
        if not self._redo:
            return None
        slot = self._redo.pop()
        if slot.status in (Status.PENDING, Status.PAUSED):
            slot.status = self._start_as
        self.slots.append(slot)
        self._replay(len(self.slots) - 1)
        return slot

    def pause(self) -> tuple[Ticket, ...]:
        """Hold every pending job, as on leaving Segment; returns the tickets to cancel."""
        self._start_as = Status.PAUSED
        interrupted = []
        for slot in self.slots:
            if slot.status is Status.PENDING:
                interrupted.append(self.ticket(slot))
                slot.attempt += 1
                slot.status = Status.PAUSED
        return tuple(interrupted)

    def resume(self) -> tuple[Ticket, ...]:
        """Send every held job again; returns the tickets to send."""
        self._start_as = Status.PENDING
        resumed = []
        for slot in self.slots:
            if slot.status is Status.PAUSED:
                slot.status = Status.PENDING
                resumed.append(self.ticket(slot))
        return tuple(resumed)

    def open_edit(self, token: object, target: int) -> None:
        """Note an Edit shape session, so Find alls keep its row."""
        self._edits[token] = target
        self.protect(target)

    def close_edit(self, token: object) -> None:
        self._edits.pop(token, None)


@dataclass(frozen=True)
class EditRequest:
    """One revision of an edit, as sent to the worker and named in its reply."""

    edit: object
    revision: int
    target: int
    start: Row
    draft: Draft


class EditState(Enum):
    OPEN = "open"
    # Applied or discarded: late replies are ignored.
    CLOSED = "closed"


class Edit:
    """An Edit shape session on one row: its own undo steps, one page step when applied.

    Each change is a new revision, decoded from the row's starting mask
    with the complete draft. Only the current revision's full answer can be
    applied, and only while the row's shape is still the one it started from.

    A Refine edge in Edit is a step too (``refined``): the same draft, with the
    edges it made, the edited row's and those of every row it touched (a
    group's parts, its cutters). The steps after it carry them, as strokes
    paint on top; Undo and Discard take them back, and Apply gives them to
    their rows.
    """

    def __init__(self, history: History, target: int) -> None:
        self.history = history
        document = history.document
        self.start = replace(document.row(target), mask=document.hard(target))
        if target in document.groups:
            # A compound has no soft edge of its own: it starts from its parts', as
            # Document.replace compares, or Apply would harden its whole outline.
            self.start = replace(self.start, alpha=document.coverage(target))
        self._token = object()
        self._drafts = [self.start.draft]
        # Each step's refine made in Edit, as _drafts lists them: the edges it gave each
        # row it touched; empty for the rows' own.
        self._edges: list[Mapping[int, AcceptedEdge]] = [{}]
        self._at = 0
        self.revision = 0
        self.preview: object = None
        self._full: Command | None = None
        self.state = EditState.OPEN
        self.shape_key = document.shape_key(target)
        history.open_edit(self._token, target)

    @property
    def dirty(self) -> bool:
        """Whether applying would change anything, so switching rows must ask first."""
        return self.state is EditState.OPEN and self._at != 0

    @property
    def edges(self) -> Mapping[int, AcceptedEdge]:
        """The refine made in this edit that its current step shows, by row; empty for the
        rows' own."""
        return self._edges[self._at]

    def request(self) -> EditRequest:
        return EditRequest(edit=self._token, revision=self.revision, target=self.start.id,
                           start=self.start, draft=self._drafts[self._at])

    def _changed(self) -> EditRequest:
        self.revision += 1
        self.preview = self._full = None
        return self.request()

    def change(self, draft: Draft) -> EditRequest | None:
        """One edit step: a point, a box drag or a stroke. Returns what to decode."""
        if self.state is EditState.CLOSED or self._drafts[self._at] == draft:
            return None
        return self._step(draft, self.edges)

    def refined(self, edges: Mapping[int, AcceptedEdge]) -> EditRequest | None:
        """A Refine edge made in this edit: one step, the same draft with its refine's edges."""
        if self.state is EditState.CLOSED:
            return None
        return self._step(self._drafts[self._at], edges)

    def _step(self, draft: Draft, edges: Mapping[int, AcceptedEdge]) -> EditRequest:
        del self._drafts[self._at + 1:]
        del self._edges[self._at + 1:]
        self._drafts.append(draft)
        self._edges.append(edges)
        self._at += 1
        return self._changed()

    def undo(self) -> EditRequest | None:
        if self.state is EditState.CLOSED or self._at == 0:
            return None
        self._at -= 1
        return self._changed()

    def redo(self) -> EditRequest | None:
        if self.state is EditState.CLOSED or self._at + 1 >= len(self._drafts):
            return None
        self._at += 1
        return self._changed()

    def _current(self, request: EditRequest) -> bool:
        """Whether a reply is for this revision, and the row hasn't changed under it."""
        document = self.history.document
        return (self.state is EditState.OPEN and request == self.request()
                and self.start.id in document.rows
                and document.shape_key(self.start.id) == self.shape_key)

    def show_preview(self, request: EditRequest, preview: object) -> Outcome:
        """Take a draft decode for Result's "Preview edit"."""
        if self._full is not None or not self._current(request):
            return Outcome.IGNORED
        self.preview = preview
        return Outcome.APPLIED

    def full(self, request: EditRequest, command: Command) -> Outcome:
        """Take the full decode that Apply would record."""
        if self._full is not None or not self._current(request):
            return Outcome.IGNORED
        self._full = command
        return Outcome.APPLIED

    def apply(self) -> Outcome:
        """Record the edit as one page history step, and close it."""
        if not self.dirty or self._full is None or not self._current(self.request()):
            return Outcome.IGNORED
        command = self._full
        draft = self._drafts[self._at]
        edges = dict(self.edges)
        row = self.start.id

        def commit(document: Document) -> None:
            command.apply(document)
            document.remember_draft(row, draft)
            if edges:
                document.accept_edges(edges)

        touched = tuple(ident for ident in edges if ident != row)
        self.history.record(Command(commit, (row, *command.targets, *touched)))
        self.discard()
        return Outcome.APPLIED

    def discard(self) -> None:
        self.state = EditState.CLOSED
        self.history.close_edit(self._token)
        self.preview = self._full = None
