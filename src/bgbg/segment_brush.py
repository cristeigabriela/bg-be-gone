"""Edit shape's edge-following strokes, window side: asking for their coverage and keeping it.

A stroke that follows edges (segment_paint.Edge.FOLLOW) paints the coverage
the worker works out for it (segment_snap, through seg_snap). The window
owns this, on the system Python, like segment_matte. It keeps each answer
under the exact stroke it was worked out for, so every replay of that
stroke (after a decode, under a matte, after an undo, at Save) paints the
same bytes, and none asks the worker again.

Until a stroke's coverage arrives, the stroke paints its disc exactly, and
Apply waits for it (Editing's ``after_decode``), so no applied shape keeps a
stroke the photo's edges didn't shape. A stroke whose coverage can't be
worked out stays exact, and the page says so.

This module also owns seg_snap's wire format, for the worker as much as the
window: ``SnapJob.request``, ``coverage_reply`` and ``SnapJob.answer``.
"""
from __future__ import annotations

import base64
import zlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Union

from segment_document import Alpha, SegmentDocumentError
from segment_history import Outcome
from segment_paint import Edge, Stroke

SNAP_VERSION = 1
"""The coverage's version, in every key: bump it when segment_snap's output changes."""

COVERAGE_ZLIB_LEVEL = 1
"""Coverage is mostly runs of 0 and 255: the fastest compression shrinks it plenty."""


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
    """One stroke's coverage, asked of the worker on its own."""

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


class Snaps:
    """One open image's stroke coverages: worked out, asked for, or given up on.

    The image is fixed for its life: the page makes a new one with each
    image, so a coverage never paints another photo.
    """

    def __init__(self) -> None:
        self._done: dict[Stroke, Alpha] = {}
        # Strokes the worker couldn't work out: they paint exactly from then on.
        self._failed: dict[Stroke, Exception] = {}
        self._out: dict[Stroke, SnapJob] = {}
        self._serial = 0

    def coverage(self, stroke: Stroke) -> Alpha | None:
        """segment_paint.Coverage: the stroke's coverage, or None to paint its disc exactly."""
        return self._done.get(stroke)

    def waiting(self, strokes: Iterable[Stroke]) -> bool:
        """Whether a stroke here still waits for its coverage: Apply waits with it."""
        return any(self._waits(stroke) for stroke in strokes)

    def _waits(self, stroke: Stroke) -> bool:
        return (stroke.edge is Edge.FOLLOW and stroke not in self._done
                and stroke not in self._failed)

    def wanted(self, strokes: Iterable[Stroke]) -> list[SnapJob]:
        """The requests to send for ``strokes``: one for each that waits and isn't out yet."""
        jobs = []
        for stroke in strokes:
            if self._waits(stroke) and stroke not in self._out:
                self._serial += 1
                job = self._out[stroke] = SnapJob(self._serial, stroke)
                jobs.append(job)
        return jobs

    def answer(self, job: SnapJob, answer: Answer) -> Outcome:
        """Take the worker's answer to a job out; an answer to a job given up on is ignored."""
        if self._out.get(job.stroke) != job:
            return Outcome.IGNORED
        del self._out[job.stroke]
        if isinstance(answer, Snapped):
            self._done[job.stroke] = answer.coverage
        elif isinstance(answer, Failed):
            self._failed[job.stroke] = answer.cause
        # Canceled: neither; it goes out again the next time it's wanted.
        return Outcome.APPLIED

    def lost(self) -> list[Stroke]:
        """Every job out will get no answer, as after a worker restart: they go out again.

        Returns their strokes, for the caller to ask for again.
        """
        strokes = list(self._out)
        self._out.clear()
        return strokes

    def drop(self, strokes: Iterable[Stroke]) -> list[SnapJob]:
        """Stop waiting for ``strokes`` (an edit discarded): returns their jobs to cancel."""
        return [self._out.pop(stroke) for stroke in list(strokes) if stroke in self._out]

    def give_up(self, job: SnapJob, cause: Exception) -> Outcome:
        """A job that couldn't be sent: its stroke paints exactly."""
        if self._out.get(job.stroke) != job:
            return Outcome.IGNORED
        del self._out[job.stroke]
        self._failed[job.stroke] = cause
        return Outcome.APPLIED
