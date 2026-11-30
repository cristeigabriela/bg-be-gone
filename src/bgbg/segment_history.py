"""Segment's undo history: one slot per gesture, in the order it was made.

Every gesture takes its place at input time. A find reserves its slot and
fills it when the worker answers, so Undo always reverses the latest
gesture, pending or done, and a late answer for an undone one is ignored.

The document after each slot comes from replaying every slot in order,
into copies of the one before.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import (
    dataclass,
)
from enum import Enum
from typing import Union

from segment_document import (
    Document,
    Refusal,
    SegmentDocumentError,
)


@dataclass(frozen=True)
class Command:
    """A gesture's change to the document, written as an intention so it replays the same way.

    ``targets`` are the rows it acts on, cut ends and Combine's parts included.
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


# What a slot holds, and the work in it that the worker answers.
Intent = Union[
    Command,
    PendingFind,
]
WorkerJob = Union[
    PendingFind,
]
_WORKER_JOBS = (
    PendingFind,
)


class Status(Enum):
    """Where a slot's work is."""

    # Sent to the worker.
    PENDING = "pending"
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


def _answers(intent: Intent, answer: object) -> bool:
    """Whether ``answer`` is a kind of reply ``intent`` can get."""
    if isinstance(answer, Failure):
        return True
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
        slot = self._append(command, Status.DONE, command)
        self._states[-1] = after
        return slot

    def reserve(self, intent: WorkerJob) -> Slot:
        """Take the newest slot for work the worker will answer."""
        slot = self._append(intent, self._start_as)
        return slot

    def _replay(self, index: int) -> None:
        """Rebuild the documents from slot ``index`` on, replaying each slot's answer."""
        del self._states[index + 1:]
        for pos in range(index, len(self.slots)):
            slot = self.slots[pos]
            before = self.document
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
