"""Edit shape's edge-following strokes, window side: asking for their coverage and keeping it.

A stroke that follows edges (segment_paint.Edge.FOLLOW) paints the coverage
the worker works out for it (segment_snap, through seg_snap). The window
owns this, on the system Python, like segment_matte. It keeps each answer
under the exact stroke it was worked out for, so every replay of that
stroke (after a decode, under a matte, after an undo, at Save) paints the
same bytes, and none asks the worker again.

A stroke is asked for one stretch at a time (segment_paint.stretches), and
its coverage is its stretches' merged (segment_paint.merge): the same bytes
as the worker's snap of the whole stroke.

A stretch, once closed, never changes as the stroke grows. So the stroke
being dragged asks for each one as it closes, and for its open last one
every frame or two. The canvas shows those answers while the stroke is
drawn, and at its release only the last stretch is left to work out.

Until a stroke's coverage arrives, it shows what has arrived, and its disc
exactly where nothing has. Apply waits for the whole coverage (Editing's
``after_decode``), so no applied shape keeps a stroke the photo's edges
didn't shape. A stroke whose coverage can't be worked out stays exact, and
the page says so.

This module also owns seg_snap's wire format, for the worker as much as the
window: ``SnapJob.request``, ``coverage_reply`` and ``SnapJob.answer``.
"""
from __future__ import annotations

import base64
import zlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Union

import segment_paint as paint
from segment_document import Alpha, SegmentDocumentError
from segment_geometry import HitMask
from segment_history import Outcome
from segment_paint import Edge, Stroke

SNAP_VERSION = 1
"""The coverage's version, in every key: bump it when segment_snap's output changes."""

COVERAGE_ZLIB_LEVEL = 1
"""Coverage is mostly runs of 0 and 255: the fastest compression shrinks it plenty."""

TAIL_INTERVAL_MS = 40.0
"""While a stroke is dragged, its open last stretch is asked for at most this often: a frame
or two. One is out at a time, so a slow answer only spaces them further."""


class SnapError(SegmentDocumentError):
    """Base for every failure of a seg_snap request."""


class SnapWorkerError(SnapError):
    def __init__(self, message: str) -> None:
        super().__init__(f"the worker couldn't follow the stroke's edges: {message}")
        self.message = message


class SnapVersionError(SnapError):
    def __init__(self, asked: int, answered: object) -> None:
        super().__init__(f"coverage version {asked} was asked for, the worker made {answered}")
        self.asked = asked
        self.answered = answered


class SnapReplyError(SnapError):
    def __init__(self, reason: str) -> None:
        super().__init__(f"malformed seg_snap reply: {reason}")
        self.reason = reason


def coverage_reply(coverage: Alpha) -> dict[str, Any]:
    """A coverage as seg_snap's reply carries it: its box, and its bytes compressed."""
    data = zlib.compress(coverage.pixels, COVERAGE_ZLIB_LEVEL)
    return {"box": [coverage.x, coverage.y, coverage.width, coverage.height],
            "zlib": base64.b64encode(data).decode("ascii")}


def _coverage_of(data: Mapping[str, Any]) -> Alpha:
    try:
        x, y, width, height = (int(value) for value in data["box"])
        pixels = zlib.decompress(base64.b64decode(data["zlib"]))
        return Alpha(x, y, width, height, pixels)
    except (KeyError, TypeError, ValueError, zlib.error, SegmentDocumentError) as err:
        raise SnapReplyError(str(err)) from err


@dataclass(frozen=True)
class Snapped:
    coverage: Alpha


@dataclass(frozen=True)
class Canceled:
    """The worker stopped the request before working it out."""


@dataclass(frozen=True)
class Failed:
    cause: Exception


# What a seg_snap reply comes to.
Answer = Union[
    Snapped,
    Canceled,
    Failed,
]


@dataclass(frozen=True)
class SnapJob:
    """One stretch's coverage, asked of the worker on its own (a stroke of one stretch)."""

    serial: int
    stroke: Stroke
    version: int = SNAP_VERSION

    def request(self, image_path: str) -> dict[str, Any]:
        """The seg_snap request, without its id: the page's job layer adds that."""
        return {"op": "seg_snap", "input": image_path, "stroke": self.stroke.to_json(),
                "version": self.version}

    def answer(self, reply: Mapping[str, Any]) -> Answer:
        """What the worker's reply to ``request`` comes to."""
        kind = reply.get("type")
        if kind == "seg_canceled":
            return Canceled()
        if kind != "seg_snap":
            return Failed(SnapWorkerError(str(reply.get("message", kind))))
        if reply.get("version") != self.version:
            return Failed(SnapVersionError(self.version, reply.get("version")))
        try:
            return Snapped(_coverage_of(reply.get("coverage") or {}))
        except SnapReplyError as err:
            return Failed(err)


@dataclass(frozen=True)
class DragShown:
    """A dragged stroke as the canvas draws it: hard masks whose union is what it paints.

    ``kept`` change only when an answer lands, so the canvas keeps their
    textures; ``moving`` follow the pointer, new on most frames.
    """

    kept: tuple[HitMask, ...]
    moving: tuple[HitMask, ...]


def _live(masks: Iterable[HitMask]) -> tuple[HitMask, ...]:
    return tuple(mask for mask in masks if mask.area)


@dataclass(frozen=True)
class Asks:
    """What a dragged stroke asks of the worker: requests to send, and ones to cancel."""

    send: tuple[SnapJob, ...] = ()
    cancel: tuple[SnapJob, ...] = ()


class TailAsking(Enum):
    """Whether the dragged stroke still asks for its open last stretch as it grows."""

    ON = "on"
    # The worker failed one: the rest of the drag shows the disc there, and its release
    # asks once more, to say why.
    STOPPED = "stopped"


@dataclass(frozen=True)
class _Partial:
    """An answer for the open stretch as it was then: a start of the stretch it grew into."""

    piece: Stroke
    coverage: Alpha
    hard: HitMask      # the coverage's pixels of HALF and up, as the canvas tints them


@dataclass
class _Drag:
    """The stroke being dragged: its open last stretch's request, and its latest answer.

    The open stretch is told apart by how many closed ones come before it:
    once that number changes, it closed, and its answers so far are dropped.
    """

    closed: int = 0
    asking: TailAsking = TailAsking.ON
    job: SnapJob | None = None
    asked: Stroke | None = None
    asked_at: float = float("-inf")
    # The latest answer for the open stretch.
    tail: _Partial | None = None
    # Discs of closed stretches still waiting, made once each.
    discs: dict[Stroke, HitMask] = field(default_factory=dict)
    # Closed stretches the worker failed: not asked again until the release.
    failed: set[Stroke] = field(default_factory=set)


@dataclass
class _Hard:
    """The hard pixels of a run of landed stretches, all as one mask, and which ones they are."""

    pieces: frozenset[Stroke] = frozenset()
    mask: HitMask = paint.EMPTY


class Snaps:
    """One open image's stroke coverages: worked out, asked for, or given up on.

    The image is fixed for its life: the page makes a new one with each
    image, so a coverage never paints another photo. Requests go out a
    stretch at a time (a SnapJob's stroke is one stretch); answers are
    kept under their stretch until every stretch of a stroke is in, then
    merged under the stroke.
    """

    def __init__(self) -> None:
        self._done: dict[Stroke, Alpha] = {}
        # Strokes the worker couldn't work out: they paint exactly from then on.
        self._failed: dict[Stroke, Exception] = {}
        # Strokes asked for, waiting for some of their stretches; and each stretch answered.
        self._waiting: dict[Stroke, tuple[Stroke, ...]] = {}
        self._pieces: dict[Stroke, Alpha] = {}
        self._out: dict[Stroke, SnapJob] = {}
        # A released stroke's last drag answer for its open stretch: shown until that lands.
        self._provisional: dict[Stroke, _Partial] = {}
        self._drag: _Drag | None = None
        self._hard = _Hard()
        self._serial = 0

    def coverage(self, stroke: Stroke) -> Alpha | None:
        """segment_paint.Coverage: the stroke's coverage, or None to paint its disc exactly."""
        return self._done.get(stroke)

    def coverage_so_far(self, stroke: Stroke, width: int, height: int) -> Alpha | None:
        """What a stroke shows before Apply: its coverage, or while it waits, what has landed
        with its disc where nothing has.

        Once the stroke's coverage is in, the same as ``coverage``. None while
        nothing has landed: the stroke paints its disc exactly.
        """
        pieces = self._waiting.get(stroke)
        if pieces is None:
            return self._done.get(stroke)
        shown = self._provisional.get(stroke)
        parts: list[Alpha] = []
        landed = False
        for piece in pieces:
            if piece in self._pieces:
                parts.append(self._pieces[piece])
                landed = True
            elif shown is not None and _starts(piece, shown.piece):
                parts.append(shown.coverage)
                for rest in _rest(piece, shown.piece):
                    parts.extend(_disc_alpha(rest, width, height))
                landed = True
            else:
                parts.extend(_disc_alpha(piece, width, height))
        return paint.merge(parts) if landed else None

    def waiting(self, strokes: Iterable[Stroke]) -> bool:
        """Whether a stroke here still waits for its coverage: Apply waits with it."""
        return any(self._waits(stroke) for stroke in strokes)

    def _waits(self, stroke: Stroke) -> bool:
        return (stroke.edge is Edge.FOLLOW and stroke not in self._done
                and stroke not in self._failed)

    def wanted(self, strokes: Iterable[Stroke]) -> list[SnapJob]:
        """The requests to send for ``strokes``: each stretch still missing that isn't out yet."""
        jobs = []
        for stroke in strokes:
            if not self._waits(stroke):
                continue
            if stroke not in self._waiting:
                self._waiting[stroke] = tuple(paint.stretches(stroke))
            if self._settle(stroke):
                continue
            jobs.extend(self._ask(piece) for piece in self._waiting[stroke]
                        if piece not in self._pieces and piece not in self._out)
        return jobs

    def _ask(self, piece: Stroke) -> SnapJob:
        self._serial += 1
        job = self._out[piece] = SnapJob(self._serial, piece)
        return job

    def owners(self, job: SnapJob) -> tuple[Stroke, ...]:
        """The strokes waiting for ``job``'s stretch: they paint again when it lands."""
        return tuple(stroke for stroke, pieces in self._waiting.items() if job.stroke in pieces)

    def answer(self, job: SnapJob, answer: Answer) -> Outcome:
        """Take the worker's answer to a job out; an answer to a job given up on is ignored.

        So is one for the dragged stroke's open stretch that has since closed,
        or one from before a worker restart.
        """
        drag = self._drag
        if drag is not None and job == drag.job:
            drag.job = None
            if isinstance(answer, Snapped):
                drag.tail = _Partial(job.stroke, answer.coverage,
                                     paint.over_half(answer.coverage))
            elif isinstance(answer, Failed):
                drag.asking = TailAsking.STOPPED
            return Outcome.APPLIED
        if self._out.get(job.stroke) != job:
            return Outcome.IGNORED
        del self._out[job.stroke]
        owners = self.owners(job)
        if isinstance(answer, Snapped):
            self._pieces[job.stroke] = answer.coverage
        elif isinstance(answer, Failed):
            for stroke in owners:
                self._fail(stroke, answer.cause)
            if drag is not None and not owners:
                # Only the drag wanted it: its disc shows, and the release asks once more,
                # which says why.
                drag.failed.add(job.stroke)
        # Canceled: neither; it goes out again the next time it's wanted.
        for stroke in owners:
            if stroke in self._waiting:
                self._settle(stroke)
        return Outcome.APPLIED

    def _settle(self, stroke: Stroke) -> bool:
        """Merge a waiting stroke's stretches once all are in: whether it's done waiting."""
        pieces = self._waiting[stroke]
        if not all(piece in self._pieces for piece in pieces):
            return False
        self._done[stroke] = paint.merge(self._pieces[piece] for piece in pieces)
        self._forget(stroke)
        return True

    def _fail(self, stroke: Stroke, cause: Exception) -> None:
        self._failed[stroke] = cause
        self._forget(stroke)

    def _forget(self, stroke: Stroke) -> None:
        """A stroke that waits no more: its stretches go, unless another stroke waits for them."""
        pieces = self._waiting.pop(stroke)
        self._provisional.pop(stroke, None)
        kept = {piece for others in self._waiting.values() for piece in others}
        for piece in pieces:
            if piece not in kept:
                self._pieces.pop(piece, None)

    def lost(self) -> list[Stroke]:
        """Every job out will get no answer, as after a worker restart: they go out again.

        Returns the strokes waiting, for the caller to ask for again; the
        dragged stroke asks again with its next ``drag``.
        """
        self._out.clear()
        if self._drag is not None:
            self._drag.job = None
        return list(self._waiting)

    def give_up(self, job: SnapJob, cause: Exception) -> Outcome:
        """A job that couldn't be sent: its strokes paint exactly."""
        drag = self._drag
        if drag is not None and job == drag.job:
            drag.job = None
            drag.asking = TailAsking.STOPPED
            return Outcome.APPLIED
        if self._out.get(job.stroke) != job:
            return Outcome.IGNORED
        del self._out[job.stroke]
        for stroke in self.owners(job):
            self._fail(stroke, cause)
        return Outcome.APPLIED

    # ---------- the stroke being dragged ----------
    def drag(self, stroke: Stroke, now: float) -> Asks:
        """The dragged stroke grew to ``stroke``: what to ask for, and what to cancel.

        Each closed stretch is asked for once, at once: its answer is final.
        The open one is asked for again once its last answer is in and
        TAIL_INTERVAL_MS has passed, only when it grew since. ``now`` is in
        milliseconds, on the binding's clock.
        """
        if stroke.edge is not Edge.FOLLOW:
            return Asks()
        drag = self._drag
        if drag is None:
            drag = self._drag = _Drag()
        closed, tail = paint.split_stretches(stroke)
        send = [self._ask(piece) for piece in closed if piece not in self._pieces
                and piece not in self._out and piece not in drag.failed]
        cancel = []
        if len(closed) != drag.closed:
            # The open stretch closed: it's asked for whole above, so its partial answers go.
            if drag.job is not None:
                cancel.append(drag.job)
            drag.closed, drag.job, drag.asked, drag.tail = len(closed), None, None, None
        if (tail is not None and drag.asking is TailAsking.ON and drag.job is None
                and tail != drag.asked and now - drag.asked_at >= TAIL_INTERVAL_MS):
            self._serial += 1
            drag.job = SnapJob(self._serial, tail)
            drag.asked, drag.asked_at = tail, now
            send.append(drag.job)
        return Asks(tuple(send), tuple(cancel))

    def drag_shown(self, stroke: Stroke, width: int, height: int) -> DragShown:
        """The dragged stroke's pixels as the canvas shows them, as masks to draw together.

        Each stretch shows the hard pixels (segment_paint.HALF and up) of its
        coverage once that has landed, and its disc until then. The open one
        shows its latest answer, and the disc of the path drawn since.

        That is the hard mask the release paints, once the rest lands.
        """
        drag = self._drag
        if drag is None or stroke.edge is not Edge.FOLLOW:
            return DragShown((), _live((paint.stroke_mask(stroke, width, height),)))
        closed, tail = paint.split_stretches(stroke)
        landed = frozenset(piece for piece in closed if piece in self._pieces)
        kept = [self._landed_hard(landed)]
        moving = []
        for piece in closed:
            if piece not in landed:
                if piece not in drag.discs:
                    drag.discs[piece] = paint.stroke_mask(piece, width, height)
                kept.append(drag.discs[piece])
        if tail is not None:
            answered = drag.tail if drag.closed == len(closed) else None
            if answered is None:
                moving.append(paint.stroke_mask(tail, width, height))
            else:
                kept.append(answered.hard)
                moving.extend(paint.stroke_mask(rest, width, height)
                              for rest in _rest(tail, answered.piece))
        return DragShown(_live(kept), _live(moving))

    def _landed_hard(self, landed: frozenset[Stroke]) -> HitMask:
        """The hard pixels of the landed stretches, as one mask: grown as more land."""
        hard = self._hard
        if not hard.pieces <= landed:
            hard = _Hard()
        new = [paint.over_half(self._pieces[piece]) for piece in landed - hard.pieces]
        if new:
            hard = _Hard(landed, paint.union((hard.mask, *new)))
        self._hard = hard
        return hard.mask

    def end_drag(self, released: Stroke | None) -> list[SnapJob]:
        """The drag ended, at the release of ``released``, or abandoned with None.

        Returns the jobs to cancel: the open stretch's, unless it's exactly
        one of the released stroke's stretches, and an abandoned drag's.
        Its last answer for the open stretch shows on, until the released
        stroke's own lands.
        """
        drag, self._drag = self._drag, None
        self._hard = _Hard()
        if drag is None:
            return []
        final = (set(paint.stretches(released))
                 if released is not None and released.edge is Edge.FOLLOW else set())
        cancel = []
        if drag.job is not None:
            if drag.job.stroke in final and drag.job.stroke not in self._out:
                self._out[drag.job.stroke] = drag.job
            else:
                cancel.append(drag.job)
        if drag.tail is not None and released is not None and final:
            if drag.tail.piece in final:
                self._pieces[drag.tail.piece] = drag.tail.coverage
            else:
                self._provisional[released] = drag.tail
        if released is None:
            # Nothing waits for the abandoned stroke's stretches: stop them, drop what landed.
            waited = {piece for pieces in self._waiting.values() for piece in pieces}
            for piece in list(self._out):
                if piece not in waited:
                    cancel.append(self._out.pop(piece))
            for piece in list(self._pieces):
                if piece not in waited:
                    del self._pieces[piece]
        return cancel


def _starts(piece: Stroke, start: Stroke) -> bool:
    """Whether ``start`` is ``piece`` as it was earlier in the drag: the same, fewer points."""
    count = len(start.points)
    return (count <= len(piece.points) and piece.points[:count] == start.points
            and replace(piece, points=start.points) == start)


def _rest(piece: Stroke, start: Stroke) -> list[Stroke]:
    """The path of ``piece`` drawn after ``start``, from start's last point: none if none."""
    rest = piece.points[len(start.points) - 1:]
    return [replace(piece, points=rest)] if len(rest) > 1 else []


def _disc_alpha(stroke: Stroke, width: int, height: int) -> list[Alpha]:
    """A stroke's disc as coverage: every pixel of it full. None for a disc off the photo."""
    disc = paint.stroke_mask(stroke, width, height)
    if not disc.area:
        return []
    return [Alpha(disc.x, disc.y, disc.width, disc.height, paint.expand(disc))]
