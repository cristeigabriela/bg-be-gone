"""Segment's worker requests, routed by history slot and attempt.

Every find and Find all is a slot in the image's history (segment_history),
and every time one is sent is an attempt, with a worker request of its own.
SegmentJobs keeps which request is which attempt, and keeps the worker's
requests matching the history after each change:

- Undo, Cancel and leaving Segment stop the request of the attempt they retire.
- Redo of unfinished work, Retry and Resume send a fresh attempt.
- A reply reaches the history only through its own attempt's ticket, so a
  late answer for a retired attempt, or for another image, never publishes.

Plain Python, like the history it routes: the window owns it, on the system
Python. The worker protocol is worker.py's; `Link` is the part of the
window's worker client this module uses.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol

from segment_controller import (
    Action,
    AddCut,
    Find,
    SegmentSession,
)
from segment_history import (
    Failure,
    FindAll,
    History,
    Outcome,
    PendingFind,
    Rejected,
    Slot,
    Status,
    Ticket,
)
from segment_work import prompt_points

NO_WORKER = -1
"""What Link.send returns when no worker is there to answer."""

# A request or reply, as the worker's JSON reads.
Message = dict[str, Any]


class Link(Protocol):
    """The window's worker client, as this module uses it."""

    def send(self, req: Message) -> int:
        """Send `req` with an id of its own; the id, or NO_WORKER."""
        ...

    def cancel(self, rid: int) -> None:
        """Ask the worker to stop request `rid`; its last reply still comes."""


class Reply(Enum):
    """The worker replies that end a find's or a Find all's request."""

    FOUND = "seg_found"
    OBJECTS = "seg_objects"
    CANCELED = "seg_canceled"
    ERROR = "error"


class SegmentJobError(Exception):
    """Why an attempt failed, kept in its slot for the mark's Retry."""


class WorkerFailedError(SegmentJobError):
    """The worker answered the attempt with an error."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class WorkerStoppedError(SegmentJobError):
    """The worker stopped the attempt, though this window didn't ask it to."""

    def __init__(self) -> None:
        super().__init__("the background process stopped the request")


class NoWorkerError(SegmentJobError):
    """No worker was there to send the attempt to, or it exited before answering."""

    def __init__(self) -> None:
        super().__init__("the background process isn't running")


@dataclass(frozen=True)
class Candidate:
    """One of a find's masks: the model's place for it, its score, and its record.

    ``record`` is the worker's, with the publish_mask crops that make a row.
    """

    output: int
    score: float
    record: Mapping[str, Any]


def find_request(find: Find) -> Message:
    """A find's seg_refine request: its draft's points and box, or else its click."""
    req: Message = {"op": "seg_refine", "purpose": "find"}
    if find.prompts:
        req["points"] = prompt_points(find.prompts)
    elif find.box is None:
        req["points"] = [[*find.point, 1]]
    if find.box is not None:
        req["box"] = list(find.box)
    return req


def draft_request(find: Find) -> Message:
    """A quick decode of what Keep would find, for its outline labelled Draft.

    The very request the find will send, so the preview is the find's own.
    """
    return {**find_request(find), "draft": True}


def scan_request(scan: FindAll) -> Message:
    """A Find all's seg_everything request, with the fields it was asked with."""
    fields = scan.request if isinstance(scan.request, Mapping) else {}
    return {**fields, "op": "seg_everything"}


class UnknownJobError(SegmentJobError):
    def __init__(self, job: object) -> None:
        super().__init__(f"no worker request for {job!r}")
        self.job = job


class SegmentJobs:
    """One image's finds and Find alls on the worker, one request per pending attempt.

    `settings` gives the fields every request carries, read as it is sent.
    Change the history through these methods, or call `changed` after
    changing it another way.
    """

    def __init__(self, session: SegmentSession, link: Link,
                 settings: Callable[[], Mapping[str, Any]] = dict) -> None:
        self.session = session
        self.link = link
        self.settings = settings
        # Request id -> the attempt it is.
        self._attempts: dict[int, Ticket] = {}
        # A find's slot number -> every mask it found, for Objects here.
        self._alternates: dict[int, tuple[Candidate, ...]] = {}

    @property
    def history(self) -> History:
        return self.session.history

    # ---- what changes the history ----
    def dispatch(self, action: Action | AddCut | None) -> Slot | Rejected | None:
        result = self.session.dispatch(action)
        self.changed()
        return result

    def scan(self, request: Mapping[str, Any]) -> Slot:
        slot = self.session.scan(request)
        self.changed()
        return slot

    def wait_for_scan(self, scan: Slot, *args: Any, **kwargs: Any) -> Slot:
        slot = self.session.wait_for_scan(scan, *args, **kwargs)
        self.changed()
        return slot

    def undo(self) -> Ticket | None:
        ticket = self.session.undo()
        self.changed()
        return ticket

    def redo(self) -> Slot | None:
        slot = self.session.redo()
        self.changed()
        return slot

    def cancel(self, slot: Slot) -> Outcome:
        outcome = self.session.cancel(slot)
        self.changed()
        return outcome

    def retry(self, slot: Slot) -> Ticket | None:
        ticket = self.history.retry(slot)
        self.changed()
        return ticket

    def pause(self) -> None:
        """Leaving Segment: hold every pending job, and stop its request."""
        self.history.pause()
        self.changed()

    def resume(self) -> None:
        self.history.resume()
        self.changed()

    def close(self) -> None:
        """The image is closing: stop every request, and answer none of them."""
        for rid in self._attempts:
            self.link.cancel(rid)
        self._attempts.clear()

    def worker_lost(self) -> None:
        """The worker exited: every attempt out fails, for Retry on the next one."""
        lost, self._attempts = self._attempts, {}
        for ticket in lost.values():
            self._fail(ticket, NoWorkerError())
        self.changed()

    # ---- the worker's side ----
    def changed(self) -> None:
        """Match the worker's requests to the history: one per pending attempt.

        A request whose attempt is no longer pending is stopped, and its
        reply dropped when it comes. A pending attempt with no request is sent.
        """
        wanted = {self.history.ticket(slot): slot for slot in self.history.slots
                  if slot.status is Status.PENDING
                  and isinstance(slot.intent, (PendingFind, FindAll))}
        for rid, ticket in list(self._attempts.items()):
            if ticket not in wanted:
                self.link.cancel(rid)
                del self._attempts[rid]
        sent = set(self._attempts.values())
        for ticket, slot in wanted.items():
            if ticket not in sent:
                self._send(ticket, slot.intent)

    def _send(self, ticket: Ticket, job: object) -> None:
        req = scan_request(job) if isinstance(job, FindAll) else self._find(job)
        rid = self.link.send({**self.settings(), **req})
        if rid == NO_WORKER:
            self._fail(ticket, NoWorkerError())
            return
        self._attempts[rid] = ticket

    @staticmethod
    def _find(job: object) -> Message:
        request = job.request if isinstance(job, PendingFind) else None
        if not isinstance(request, Find):
            raise UnknownJobError(job)
        return find_request(request)

    def owns(self, rid: int) -> Ticket | None:
        """The attempt request `rid` is, while its reply is still wanted."""
        return self._attempts.get(rid)

    def reply(self, msg: Mapping[str, Any]) -> Outcome:
        """Take a request's last reply: fill its attempt's slot, if that attempt is still wanted."""
        try:
            kind = Reply(msg.get("type"))
        except ValueError:
            return Outcome.IGNORED
        rid = msg.get("id")
        ticket = self._attempts.pop(rid, None) if isinstance(rid, int) else None
        if ticket is None:
            return Outcome.IGNORED
        outcome = self._answer(ticket, kind, msg)
        self.changed()
        return outcome

    def _answer(self, ticket: Ticket, kind: Reply, msg: Mapping[str, Any]) -> Outcome:
        if kind is Reply.ERROR:
            return self._fail(ticket, WorkerFailedError(str(msg.get("message", ""))))
        if kind is Reply.CANCELED:
            return self._fail(ticket, WorkerStoppedError())
        if kind is Reply.OBJECTS:
            return self.session.finish_scan(ticket, msg.get("objects") or ())
        candidates = tuple(Candidate(int(c["output"]), float(c["score"]), c)
                           for c in msg.get("candidates") or ())
        best = msg.get("best_index")
        if not candidates or best is None:
            return self.session.finish_find(ticket, None)
        outcome = self.session.finish_find(ticket, candidates[best].record)
        if outcome is Outcome.APPLIED:
            self._alternates[ticket.seq] = candidates
        return outcome

    def _fail(self, ticket: Ticket, error: SegmentJobError) -> Outcome:
        outcome = self.history.finish(ticket, Failure(error))
        self.session.publish()
        return outcome

    def alternates(self, slot: Slot) -> tuple[Candidate, ...]:
        """Every mask a find found, largest first, for Objects here; none for other slots."""
        return self._alternates.get(slot.seq, ())
