"""Split mode in SegmentBinding: its gestures, their own Undo, and the one step it records.

The worker is FakeWork: each test answers seg_split itself, with parts as
segment_splitting reads them.
"""
from __future__ import annotations

from enum import Enum

import pytest

from segbinding import bind
from segment_binding import BRUSH_STEP, Escape
from segment_document import WHOLE_PHOTO, Document, Eye, Row
from segment_geometry import HitMask
from segment_history import Outcome
from segment_splitting import OnAnswer, PartKind, RestMark, SplitAnswer, SplitPart, SplitRequest

WIDTH, HEIGHT = 40, 20
BOX = (0, 0, WIDTH, HEIGHT)
PARENT, OTHER = 1, 2


def block(left: int, right: int) -> HitMask:
    """Columns left..right - 1 of every row."""
    stride = (WIDTH + 7) // 8
    line = 0
    for x in range(left, right):
        line |= 1 << x
    return HitMask(0, 0, WIDTH, HEIGHT, line.to_bytes(stride, "little") * HEIGHT)


def document() -> Document:
    found = Document(WIDTH, HEIGHT)
    found.add(Row(PARENT, "Raccoons", block(0, WIDTH), Eye.ON))
    return found


class Rest(Enum):
    NONE = "no rest mark: the right half is a separate piece"
    SUGGESTED = "the right half is the rest mark's"


def halves(revision: int, marks: tuple[tuple[int, int] | None, ...] = (None, None),
           rest: Rest = Rest.NONE) -> SplitAnswer:
    """Two parts, left and right, as seg_split answers them."""
    left, right = block(0, WIDTH // 2), block(WIDTH // 2, WIDTH)
    first = PartKind.CLICK if marks[0] else PartKind.PIECE
    second = PartKind.REST if rest is Rest.SUGGESTED else PartKind.PIECE
    parts = (SplitPart("m1" if marks[0] else "island:0,0", marks[0], 2, 0, first, left, left),
             SplitPart("rest:m1" if rest is Rest.SUGGESTED else "island:20,0", marks[1], 0, 0,
                       second, right, right))
    return SplitAnswer(revision, BOX, parts, None)


def splitting(found: Document | None = None):
    binding, work = bind(found or document())
    binding.start_split(PARENT)
    return binding, work


def answer(binding, work, answered: SplitAnswer) -> Outcome:
    return binding.split_answered(work.splits[-1], answered)


def press(binding, start, end=None):
    """A click at ``start``, or a drag from it to ``end``."""
    binding.press(start, start)
    if end is not None:
        binding.drag(end, end)
    binding.release(end or start, end or start)


def test_split_records_one_step_that_undo_takes_back():
    binding, work = splitting()
    assert [request.revision for request in work.splits] == [0], "its pieces, at once"
    assert answer(binding, work, halves(0)) is Outcome.APPLIED
    binding.finish_split()
    found = binding.document
    assert binding.splitting is None and PARENT not in found.rows
    assert sorted(row.name for row in found.rows.values()) == ["Raccoons 1", "Raccoons 2"]
    assert binding.undo_label() == "Split Raccoons into 2"
    binding.undo()
    assert list(binding.document.rows) == [PARENT]


def test_an_answer_for_an_older_revision_is_dropped():
    binding, work = splitting()
    first = work.splits[-1]
    press(binding, (5.5, 5.5))                         # no parts yet: the click does nothing
    assert len(work.splits) == 1
    answer(binding, work, halves(0))
    press(binding, (5.5, 5.5))
    assert binding.split_answered(first, halves(0)) is Outcome.IGNORED
    assert binding.splitting is not None and binding.splitting.waiting


def test_enter_while_the_parts_are_worked_out_splits_once_they_land():
    binding, work = splitting()
    binding.finish_split()
    assert binding.splitting is not None and binding.splitting.on_answer is OnAnswer.SPLIT
    answer(binding, work, halves(0))
    assert binding.splitting is None and PARENT not in binding.document.rows


def test_ctrl_z_in_split_takes_back_a_gesture_not_a_page_step():
    binding, work = splitting()
    answer(binding, work, halves(0))
    press(binding, (5.5, 5.5))
    assert [mark.ident for mark in work.splits[-1].gestures.marks] == ["m1"]
    assert binding.undo_label() == "split step"
    binding.undo()
    assert work.splits[-1].gestures.marks == () and work.splits[-1].revision == 2
    assert binding.splitting is not None and binding.undo_label() is None


def test_esc_leaves_split_with_nothing_changed():
    binding, work = splitting()
    answer(binding, work, halves(0))
    before = binding.document
    assert binding.escape() is Escape.SPLIT
    assert binding.splitting is None and work.split_cancels == 1
    assert binding.document is before and binding.session.history.slots == []


def test_a_click_on_a_mark_takes_it_away():
    binding, work = splitting()
    answer(binding, work, halves(0))
    press(binding, (5.5, 5.5))
    answer(binding, work, halves(1, ((5, 5), None)))
    press(binding, (5.5, 5.5))
    assert work.splits[-1].gestures.marks == ()


class Then(Enum):
    NOTHING = "nothing more: the suggestion is a real mark"
    REMOVE = "a click on the accepted mark: the suggestion is declined"
    UNDO = "Ctrl+Z: the suggestion is back"


@pytest.mark.parametrize("then", list(Then), ids=[t.name.lower() for t in Then])
def test_a_click_on_the_suggested_mark_accepts_it(then: Then):
    binding, work = splitting()
    answer(binding, work, halves(0))
    press(binding, (5.5, 5.5))
    answer(binding, work, halves(1, ((5, 5), (30, 5)), Rest.SUGGESTED))
    press(binding, (30.5, 5.5))
    sent = work.splits[-1].gestures.marks
    assert [(mark.ident, mark.x, mark.y, mark.rest) for mark in sent] == [
        ("m1", 5, 5, RestMark.SUGGESTED), ("m2", 30, 5, RestMark.SUGGESTED)], (
        "a real mark on the suggestion's spot, which decodes as the rest mark did")
    if then is Then.REMOVE:
        left, right = block(0, WIDTH // 2), block(WIDTH // 2, WIDTH)
        parts = (SplitPart("m1", (5, 5), 2, 0, PartKind.CLICK, left, left),
                 SplitPart("m2", (30, 5), 2, 0, PartKind.CLICK, right, right))
        answer(binding, work, SplitAnswer(2, BOX, parts, None))
        press(binding, (30.5, 5.5))
        sent = work.splits[-1].gestures.marks
        assert [(mark.ident, mark.rest) for mark in sent] == [("m1", RestMark.DECLINED)], (
            "accept, then remove: the first click takes its whole island")
    elif then is Then.UNDO:
        binding.undo()
        assert [mark.ident for mark in work.splits[-1].gestures.marks] == ["m1"]


class DragFrom(Enum):
    INSIDE = "inside part 1: it repaints to part 1"
    ACROSS = "outside, across the object: a cut line"
    OUTSIDE = "outside, and never on the object: nothing"


@pytest.mark.parametrize("start", list(DragFrom), ids=[d.name.lower() for d in DragFrom])
def test_a_drag_repaints_or_cuts_by_where_it_starts(start: DragFrom):
    found = Document(WIDTH, HEIGHT)
    found.add(Row(PARENT, "Raccoons", block(4, 36), Eye.ON))
    binding, work = splitting(found)
    left, right = block(4, 20), block(20, 36)
    parts = (SplitPart("island:4,0", None, 0, 0, PartKind.PIECE, left, block(0, 20)),
             SplitPart("island:20,0", None, 0, 0, PartKind.PIECE, right, block(20, WIDTH)))
    answer(binding, work, SplitAnswer(0, BOX, parts, None))
    begin, end = {DragFrom.INSIDE: ((10.5, 5.5), (25.5, 5.5)),
                  DragFrom.ACROSS: ((1.5, 5.5), (30.5, 5.5)),
                  DragFrom.OUTSIDE: ((1.5, 2.5), (2.5, 18.5))}[start]
    press(binding, begin, end)
    drags = work.splits[-1].gestures.drags
    if start is DragFrom.OUTSIDE:
        assert len(work.splits) == 1
    elif start is DragFrom.INSIDE:
        assert [drag.part for drag in drags] == ["island:4,0"]
    else:
        assert [(drag.part, drag.radius) for drag in drags] == [(None, 1.0)]


class Pointer(Enum):
    ON_PART = "over a part: a drag from here repaints"
    OUTSIDE = "outside the object: a drag from here cuts, or does nothing"
    ON_MARK = "on a mark: a click takes it away, or accepts the suggested one"
    REPAINTING = "outside, in a drag that started on a part"
    CUTTING = "on a part, in a drag that started outside"


@pytest.mark.parametrize("pointer", list(Pointer), ids=[p.name.lower() for p in Pointer])
def test_the_brush_shows_where_a_drag_repaints(pointer: Pointer):
    found = Document(WIDTH, HEIGHT)
    found.add(Row(PARENT, "Raccoons", block(4, 36), Eye.ON))
    binding, work = splitting(found)
    left, right = block(4, 20), block(20, 36)
    parts = (SplitPart("m1", (10, 10), 2, 0, PartKind.CLICK, left, block(0, 20)),
             SplitPart("island:20,0", None, 0, 0, PartKind.PIECE, right, block(20, WIDTH)))
    answer(binding, work, SplitAnswer(0, BOX, parts, None))
    binding.scale = 1.0
    at = {Pointer.ON_PART: (25.5, 5.5), Pointer.OUTSIDE: (1.5, 5.5),
          Pointer.ON_MARK: (10.5, 10.5), Pointer.REPAINTING: (1.5, 5.5),
          Pointer.CUTTING: (25.5, 5.5)}[pointer]
    press_at = {Pointer.REPAINTING: (25.5, 5.5), Pointer.CUTTING: (1.5, 5.5)}.get(pointer)
    if press_at is not None:
        binding.press(press_at, press_at)
        binding.drag(at, at)
    assert binding.splitting is not None
    radius = binding.splitting.radius
    shown = binding.split_brush(at)
    if pointer in (Pointer.ON_PART, Pointer.REPAINTING):
        assert shown == radius, "the ring is the repaint drag's brush"
        binding.brush(1)
        assert binding.split_brush(at) == radius * BRUSH_STEP, "] grows it, as Edit shape's"
    else:
        assert shown is None, "no ring where a drag wouldn't repaint"


class Kind(Enum):
    LEAF = "a leaf"
    GROUPED = "a group's member"
    GROUP = "a group"
    PHOTO = "Whole photo"


@pytest.mark.parametrize("kind", list(Kind), ids=[k.name.lower() for k in Kind])
def test_split_is_offered_for_a_leaf_in_no_group(kind: Kind):
    found = document()
    found.add(Row(OTHER, "Hat", block(0, 4), Eye.ON))
    if kind in (Kind.GROUPED, Kind.GROUP):
        found.combine(9, "Group 9", (PARENT, OTHER))
    binding, _ = bind(found)
    row = {Kind.LEAF: PARENT, Kind.GROUPED: PARENT, Kind.GROUP: 9, Kind.PHOTO: WHOLE_PHOTO}[kind]
    assert binding.splittable(row) is (kind is Kind.LEAF)
    binding.start_split(row)
    assert (binding.splitting is not None) is (kind is Kind.LEAF)


def test_a_request_sends_every_gesture_with_its_revision():
    binding, work = splitting()
    answer(binding, work, halves(0))
    press(binding, (5.5, 5.5))
    request = work.splits[-1]
    assert isinstance(request, SplitRequest) and request.parent == PARENT
    assert request.fields() == {"op": "seg_split", "drags": [],
                                "marks": [{"id": "m1", "x": 5, "y": 5, "rest": "suggested"}]}


def test_a_failed_answer_says_why_and_leaves_split_open():
    notices: list[str] = []
    binding, work = bind(document(), on_notice=notices.append)
    binding.start_split(PARENT)
    binding.finish_split()
    binding.split_failed(work.splits[-1], "out of memory")
    assert notices == ["⚠ Couldn't work out the parts: out of memory"]
    assert binding.splitting is not None and binding.splitting.on_answer is OnAnswer.SHOW
    assert PARENT in binding.document.rows, "Split didn't apply on a failure"
