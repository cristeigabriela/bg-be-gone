"""Split mode, without GTK: the marks and drags made in it, and the parts the worker answers.

Split takes one object apart. Its separate pieces are parts at once; a click
is a mark, which SAM cuts the shape under; a drag from inside part N
repaints what it covers to N; a drag from outside the object across it cuts
along its line. Every gesture asks the worker again (seg_split, in
segment_split), with every mark and drag so far: the answer is the parts.

Ctrl+Z takes back the newest gesture, Enter splits, Esc leaves with nothing
changed. SegmentBinding owns one of these while the mode is open.

Plain Python, as the binding is.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from math import dist
from typing import Any

from segment_document import Bounds, Territory
from segment_geometry import HitMask

SPLIT_LINE_RADIUS = 1.0
"""A cut line's half-width, in source pixels (segment_split.LINE_RADIUS)."""
MARK_GRAB_PX = 9.0
"""A click this near a mark, in widget pixels, is on the mark."""


class RestMark(Enum):
    """Whether a mark alone on its island may bring a rest mark (segment_split)."""

    SUGGESTED = "suggested"
    # The rest mark was accepted, then that mark removed: the mark takes its whole island.
    DECLINED = "declined"


class PartKind(Enum):
    """What made a part: its own island, a click, or the suggested rest mark."""

    PIECE = "piece"          # a separate piece of the object, with no click
    CLICK = "click"
    REST = "rest"


class OnAnswer(Enum):
    """What the next answer does: show its parts, or split with them (Enter pressed
    while it was being worked out)."""

    SHOW = "show"
    SPLIT = "split"


@dataclass(frozen=True)
class SplitMark:
    """A click, in source pixels. ``ident`` names its part; ``shape`` is "Other shape"'s.

    ``suggested_by`` is the mark whose suggested rest mark this one accepted: removing
    it declines the suggestion, so that mark takes its whole island again.
    """

    ident: str
    x: int
    y: int
    shape: int | None = None
    rest: RestMark = RestMark.SUGGESTED
    suggested_by: str | None = None

    def to_json(self) -> dict[str, Any]:
        found: dict[str, Any] = {"id": self.ident, "x": self.x, "y": self.y,
                                 "rest": self.rest.value}
        if self.shape is not None:
            found["shape"] = self.shape
        return found


@dataclass(frozen=True)
class SplitDrag:
    """A repaint drag to ``part``, or a cut line (``part`` None), in source pixels."""

    points: tuple[tuple[float, float], ...]
    radius: float
    part: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {"points": [list(point) for point in self.points], "radius": self.radius,
                "part": self.part}


@dataclass(frozen=True)
class SplitGestures:
    """Everything done in the mode so far: what each request sends."""

    marks: tuple[SplitMark, ...] = ()
    drags: tuple[SplitDrag, ...] = ()


@dataclass(frozen=True)
class SplitPart:
    """One part of an answer: its hard pixels and its territory (segment_document.Territory)."""

    ident: str
    mark: tuple[int, int] | None
    shapes: int
    shape: int
    kind: PartKind
    hit: HitMask
    territory: HitMask


@dataclass(frozen=True)
class SplitAnswer:
    """The worker's parts for one revision of the gestures."""

    revision: int
    box: Bounds
    parts: tuple[SplitPart, ...]
    specks: HitMask | None

    def territories(self) -> tuple[Territory, ...]:
        return tuple(Territory(self.box, part.territory) for part in self.parts)


@dataclass(frozen=True)
class SplitRequest:
    """One seg_split to send: the object, and the gestures as of ``revision``."""

    parent: int
    revision: int
    gestures: SplitGestures

    def fields(self) -> dict[str, Any]:
        return {"op": "seg_split", "marks": [mark.to_json() for mark in self.gestures.marks],
                "drags": [drag.to_json() for drag in self.gestures.drags]}


class SplitReplyError(ValueError):
    """A seg_split reply the window can't read."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"bad seg_split reply: {reason}")
        self.reason = reason


def read_answer(revision: int, reply: Mapping[str, Any]) -> SplitAnswer:
    """A seg_split reply as parts, its crops read from their files."""
    try:
        left, top, right, bottom = (int(value) for value in reply["box"])
        parts = tuple(SplitPart(
            str(part["id"]), tuple(part["mark"]) if part.get("mark") else None,
            int(part.get("shapes", 0)), int(part.get("shape", 0)), PartKind(part["kind"]),
            HitMask.read(part["hit"]), HitMask.read(part["territory"]))
            for part in reply["parts"])
        specks = HitMask.read(reply["specks"]) if reply.get("specks") else None
    except (KeyError, TypeError, ValueError, OSError) as error:
        raise SplitReplyError(str(error)) from error
    return SplitAnswer(revision, (left, top, right, bottom), parts, specks)


class Splitting:
    """One object's Split mode: its gestures, their undo, and the newest answer."""

    def __init__(self, parent: int, radius: float) -> None:
        self.parent = parent
        self.radius = radius            # a repaint drag's brush, in source pixels
        self.gestures = SplitGestures()
        self._back: list[SplitGestures] = []
        self.revision = 0
        self.answer: SplitAnswer | None = None
        self.failed: str | None = None
        self._marks = 0
        # SPLIT: Enter or Split was pressed while a revision was out, so it splits once
        # that lands.
        self.on_answer = OnAnswer.SHOW

    @property
    def can_undo(self) -> bool:
        return bool(self._back)

    @property
    def waiting(self) -> bool:
        """A revision is out: the parts shown are an earlier one's."""
        return self.answer is None or self.answer.revision != self.revision

    def request(self) -> SplitRequest:
        return SplitRequest(self.parent, self.revision, self.gestures)

    def _change(self, gestures: SplitGestures) -> SplitRequest:
        self._back.append(self.gestures)
        self.gestures = gestures
        self.revision += 1
        self.failed = None
        return self.request()

    def undo(self) -> SplitRequest | None:
        """Ctrl+Z: take back the newest click or drag."""
        if not self._back:
            return None
        self.gestures = self._back.pop()
        self.revision += 1
        return self.request()

    def answered(self, revision: int, answer: SplitAnswer) -> bool:
        """The worker's parts for ``revision``; False for one that's no longer current."""
        if revision != self.revision:
            return False
        self.answer = answer
        return True

    def part_at(self, x: int, y: int) -> SplitPart | None:
        answer = self.answer
        if answer is None:
            return None
        return next((part for part in answer.parts if part.hit.covers(x, y)), None)

    def on_speck(self, x: int, y: int) -> bool:
        answer = self.answer
        return answer is not None and answer.specks is not None and answer.specks.covers(x, y)

    def mark_at(self, source: tuple[float, float], scale: float) -> SplitPart | None:
        """The part whose mark (a click's, or the rest mark) is under ``source``."""
        answer = self.answer
        if answer is None:
            return None
        grab = MARK_GRAB_PX / max(scale, 1e-6)
        near = [(dist((part.mark[0] + 0.5, part.mark[1] + 0.5), source), part)
                for part in answer.parts if part.mark is not None]
        near = [(distance, part) for distance, part in near if distance <= grab]
        return min(near, key=lambda entry: entry[0])[1] if near else None

    def click(self, source: tuple[float, float], scale: float) -> SplitRequest | None:
        """A click: on the suggested rest mark it accepts it; on a mark it takes the mark
        away; elsewhere on the object it makes a mark.

        The rest mark sits at the deepest point of what's left, where "Click each one"
        sends the next click: accepting it there keeps the part that click asked for.
        """
        marked = self.mark_at(source, scale)
        if marked is not None and marked.kind is PartKind.REST:
            return self._accept(marked)
        if marked is not None:
            return self._remove(marked)
        x, y = int(source[0]), int(source[1])
        if self.part_at(x, y) is None and not self.on_speck(x, y):
            return None
        self._marks += 1
        mark = SplitMark(f"m{self._marks}", x, y)
        # A second mark on an island replaces its rest mark (segment_split).
        return self._change(replace(self.gestures, marks=(*self.gestures.marks, mark)))

    def _accept(self, part: SplitPart) -> SplitRequest:
        """The suggested rest mark becomes a real mark on its spot. It decodes as the rest
        mark did, so the part stays the same and draws solid; its repaint drags follow it."""
        assert part.mark is not None
        gestures = self.gestures
        self._marks += 1
        mark = SplitMark(f"m{self._marks}", part.mark[0], part.mark[1],
                         suggested_by=part.ident.partition(":")[2])
        drags = tuple(replace(drag, part=mark.ident) if drag.part == part.ident else drag
                      for drag in gestures.drags)
        return self._change(SplitGestures((*gestures.marks, mark), drags))

    def _remove(self, part: SplitPart) -> SplitRequest:
        gestures = self.gestures
        removed = next((mark for mark in gestures.marks if mark.ident == part.ident), None)
        # An accepted suggestion goes as declined: its click takes the whole island again.
        declined = removed.suggested_by if removed is not None else None
        marks = tuple(replace(mark, rest=RestMark.DECLINED) if mark.ident == declined else mark
                      for mark in gestures.marks if mark.ident != part.ident)
        drags = tuple(drag for drag in gestures.drags if drag.part != part.ident)
        return self._change(SplitGestures(marks, drags))

    def other_shape(self, part: SplitPart | None = None) -> SplitRequest | None:
        """"Other shape": the next of SAM's shapes for a mark (the newest, by default)."""
        answer = self.answer
        if answer is None:
            return None
        by_ident = {p.ident: p for p in answer.parts}
        if part is None:
            part = next((by_ident[mark.ident] for mark in reversed(self.gestures.marks)
                         if mark.ident in by_ident and by_ident[mark.ident].shapes > 1), None)
        if part is None or part.shapes < 2:
            return None
        marks = tuple(replace(mark, shape=(part.shape + 1) % part.shapes)
                      if mark.ident == part.ident else mark for mark in self.gestures.marks)
        return self._change(replace(self.gestures, marks=marks))

    def shape_choice(self) -> tuple[int, int] | None:
        """"Other shape · 2 of 3" for the newest mark with a choice: (its shape, of how many)."""
        answer = self.answer
        if answer is None:
            return None
        by_ident = {p.ident: p for p in answer.parts}
        for mark in reversed(self.gestures.marks):
            part = by_ident.get(mark.ident)
            if part is not None and part.shapes > 1:
                return part.shape + 1, part.shapes
        return None

    def dragged(self, points: tuple[tuple[float, float], ...]) -> SplitRequest | None:
        """A drag: from inside a part it repaints to that part; from outside the object
        across it, it cuts along its line. One that starts outside and never crosses the
        object does nothing."""
        if not points:
            return None
        x, y = int(points[0][0]), int(points[0][1])
        part = self.part_at(x, y)
        if part is not None:
            drag = SplitDrag(points, self.radius, part.ident)
        elif any(self.part_at(int(px), int(py)) is not None for px, py in points):
            drag = SplitDrag(points, SPLIT_LINE_RADIUS)
        else:
            return None
        return self._change(replace(self.gestures, drags=(*self.gestures.drags, drag)))

    def part_count(self) -> int:
        return len(self.answer.parts) if self.answer is not None else 0
