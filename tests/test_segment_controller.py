"""What a Segment press does: decided at the pointer, and kept through release."""

from dataclasses import replace
from enum import Enum

import pytest

from segment_controller import (
    Armed,
    Blocked,
    ChooseMatch,
    Controller,
    CutTarget,
    Find,
    Keys,
    Restore,
    SegmentSession,
    SetEye,
    found,
    proposed,
)
from segment_document import (
    OPAQUE,
    WHOLE_PHOTO,
    Chosen,
    Document,
    Effect,
    Eye,
    Loss,
    MaskAsset,
    PointSign,
    Prompt,
    Refusal,
)
from segment_history import (
    Command,
    History,
    Outcome,
    Rejected,
)
from segscene import (
    HAT,
    HAT_CUT,
    KEPT_SHIRT,
    LOGO,
    LOGO_CUT,
    PERSON,
    POCKET,
    SHIRT,
    SHIRT_ONLY,
    eyes,
    hat_and_logo_scene,
    person_scene,
    piece,
    samples,
    strip,
)

# The Dog scene: a kept Dog, a near-duplicate of it, and its Collar.
DOG, LOOKALIKE, COLLAR = 1, 2, 3


@pytest.fixture
def scene():
    """Dog over x 0-19, kept; Lookalike over 0-18 (IoU 0.95); Collar over 0-4."""
    document = Document(200, 20)
    document.add(piece(DOG, 0, 20, Eye.ON))
    document.add(piece(LOOKALIKE, 0, 19))
    document.add(piece(COLLAR, 0, 5))
    return Controller(document)


@pytest.fixture
def person():
    return person_scene()


def test_keeping_shirt_under_a_hidden_person_shows_it_at_once(person):
    person.set_eye(POCKET, Eye.ON)
    assert samples(person) == (0, 0, OPAQUE), "an untouched Person hides nothing"
    person.set_eye(PERSON, Eye.ON)
    person.set_eye(PERSON, Eye.OFF)
    assert samples(person) == (0, 0, 0) and person.returns == {POCKET: PERSON}
    shirt = (SHIRT_ONLY, 0)
    pointer = Controller(person)
    pointer.walk(shirt, shirt, 1)
    action = pointer.target(shirt, shirt)
    assert action == SetEye(SHIRT, Eye.ON), "walking from the top reaches Shirt"
    action.apply(person)
    assert samples(person) == (0, OPAQUE, OPAQUE), (
        "Shirt shows at once, and covers Pocket's pixel too")
    assert person.returns == {POCKET: PERSON}, "Pocket keeps its own eye and its mark"
    person.set_eye(PERSON, Eye.ON)
    assert samples(person) == (OPAQUE, OPAQUE, OPAQUE)
    assert eyes(person) == (PERSON, SHIRT, POCKET)


def test_ctrl_skips_a_near_duplicate_but_cuts_one_walked_to(scene):
    p = (2, 0)
    assert scene.target(p, p) == SetEye(DOG, Eye.OFF)
    assert scene.target(p, p, Keys.CTRL) == CutTarget(DOG, COLLAR, Chosen.AUTOMATICALLY), (
        "Lookalike is Dog again, so Ctrl skips to Collar")
    scene.walk(p, p, 1)
    assert scene.target(p, p, Keys.CTRL) == CutTarget(DOG, LOOKALIKE, Chosen.BY_HAND)
    scene.walk(p, p, -1)
    assert scene.target(p, p, Keys.CTRL) == Blocked(Refusal.DEPEND_ON_EACH_OTHER), (
        "walked back to Dog itself: the base is never its own cut")


def test_walking_expires_in_widget_pixels_or_when_the_part_ends(scene):
    p = (0, 0)
    scene.walk(p, p, 1)
    assert scene.target((6, 0), p) == SetEye(LOOKALIKE, Eye.ON, DOG), "6 px still holds the walk"
    assert scene.target((6.1, 0), p) == SetEye(DOG, Eye.OFF), "past 6 px the walk is gone"
    scene.walk(p, p, 1)
    assert scene.target(p, (19, 0)) == SetEye(DOG, Eye.OFF), "Lookalike ends before x 19"


def test_whole_photo_is_only_a_fallback_cut_base(scene):
    p = (0, 0)
    scene.doc.set_eye(WHOLE_PHOTO, Eye.ON)
    assert scene.target(p, p, Keys.CTRL).base == DOG
    scene.doc.set_eye(DOG, Eye.OFF)
    assert scene.target(p, p, Keys.CTRL) == CutTarget(WHOLE_PHOTO, DOG, Chosen.AUTOMATICALLY)
    assert scene.target(p, p) == SetEye(DOG, Eye.ON), "a plain click never targets Whole photo"
    scene.doc.set_eye(WHOLE_PHOTO, Eye.OFF)
    assert scene.target(p, p, Keys.CTRL) == Blocked(Refusal.NOTHING_TO_CUT)
    assert scene.target(p, (-0.25, 0)) == Blocked(Refusal.OUTSIDE_PHOTO), (
        "a fractional pixel left of the image is outside it, not pixel 0")


def test_put_back_restores_every_cut_needed_on_one_base(scene):
    p = (2, 0)
    scene.doc.add_cut(41, DOG, LOOKALIKE)
    scene.doc.add_cut(42, DOG, COLLAR)
    scene.doc.add(piece(4, 10, 2))
    scene.doc.add_cut(43, DOG, 4)
    restore = scene.target(p, p)
    assert restore == Restore(DOG, (41, 42)), "both cuts cover x 2; the cut at x 10 doesn't"
    scene.walk(p, p, 1)
    assert scene.target(p, p) == SetEye(LOOKALIKE, Eye.ON, DOG), "a walk wins over put back"
    restore.apply(scene.doc)
    assert set(scene.doc.cuts) == {43}


def test_a_press_freezes_its_row_and_a_double_clicks_second_press_does_nothing(scene):
    p = (1, 0)
    scene.begin(p, p)
    scene.doc.add(piece(4, 0, 40, Eye.ON))
    assert scene.target(p, p, Keys.CTRL) == SetEye(DOG, Eye.OFF), (
        "during a press, the target is the frozen one")
    action = scene.release(p, p)
    assert action == SetEye(DOG, Eye.OFF)
    action.apply(scene.doc)
    assert scene.target(p, p) == SetEye(4, Eye.OFF)
    scene.begin(p, p, count=2)
    assert scene.release(p, p) is None


def test_a_cut_press_losing_its_base_cannot_cut_from_whole_photo(scene):
    p = (1, 0)
    scene.doc.set_eye(WHOLE_PHOTO, Eye.ON)
    scene.begin(p, p, Keys.CTRL)
    scene.doc.set_eye(DOG, Eye.OFF)
    assert scene.release(p, p) == Blocked(Refusal.TARGET_CHANGED)
    assert not scene.doc.cuts


@pytest.mark.parametrize(("widget", "expected"), [
    # 11 px on both axes is still a click: Ctrl cuts Collar.
    pytest.param((11, 11), CutTarget(DOG, COLLAR, Chosen.AUTOMATICALLY),
                 id="eleven-on-both-axes-is-a-click"),
    # 12 px on one axis is a box, cut from the base under the press.
    pytest.param((0, 12), Find((0, 0), DOG, (0, 0, 0, 12)), id="twelve-on-one-axis-is-a-box"),
    # A 160 x 8 box round a fishing rod is a box.
    pytest.param((160, 8), Find((0, 0), DOG, (0, 0, 160, 8)), id="thin-rod"),
])
def test_a_ctrl_box_keeps_the_base_under_the_press(scene, widget, expected):
    p = (0, 0)
    scene.begin(p, p, Keys.CTRL)
    assert scene.release(widget, widget) == expected


def test_an_armed_find_runs_once_and_a_box_stays_a_box_on_return(scene):
    p = (1, 0)
    scene.armed = Armed.NEW_FIND
    assert scene.target(p, p) == Find(p)
    scene.begin(p, p)
    assert scene.motion((20, 0), (20, 0)) == Find(p, box=(1, 0, 20, 0))
    assert scene.release(p, p) == Find(p, box=(1, 0, 1, 0)), (
        "once a box, back at the press it is still a box")
    assert scene.target(p, p) == SetEye(DOG, Eye.OFF), "the press used the armed find up"
    scene.armed = Armed.NEW_FIND
    scene.escape()
    assert scene.target(p, p) == SetEye(DOG, Eye.OFF), "Esc disarms it"


def test_a_late_child_changes_the_frozen_hide_promise(person):
    person.set_eye(PERSON, Eye.ON)
    pointer = Controller(person)
    pointer.begin((1, 0), (1, 0))
    person.set_eye(SHIRT, Eye.ON)
    assert pointer.release((1, 0), (1, 0)) == Blocked(Refusal.TARGET_CHANGED), (
        "hiding Person would now hide Shirt too, which the press never promised")


def test_an_exact_refind_reuses_its_row(person):
    same = found(person, Find((5, 0)), piece(8, 3, 15))
    same.apply(person)
    assert eyes(person) == (SHIRT,) and 8 not in person.rows, "Shirt found again is kept, not added"


def test_a_near_refind_asks_and_replace_keeps_the_row(person):
    choice = found(person, Find((5, 0)), piece(9, 3, 14))
    assert isinstance(choice, ChooseMatch) and choice.existing == (SHIRT,), (
        "14 of Shirt's 15 px is a near match both ways")
    choice.replace(SHIRT).apply(person)
    assert person.hard(SHIRT).area == 14 and 9 not in person.rows


def test_replace_takes_the_new_finds_decode_with_its_shape(person):
    """Alpha matting solves a row's decode: Replace must not leave the old one behind."""
    decode = MaskAsset("refind.bits", (3, 0, 14, 1), 2, 14, "refind.alpha8", (2, 0, 16, 1))
    choice = found(person, Find((5, 0)), replace(piece(9, 3, 14), asset=decode))
    assert isinstance(choice, ChooseMatch)
    choice.replace(SHIRT).apply(person)
    assert person.rows[SHIRT].asset == decode


def test_a_find_that_misses_its_click_found_nothing(person):
    assert found(person, Find((0, 0)), piece(7, 3, 14)) == Blocked(Refusal.NOTHING_FOUND)


def test_boxing_a_person_round_kept_pieces_then_hiding_it_is_one_undo_step():
    hand, bag, straddler, boxed = 1, 2, 3, 4
    document = Document(32, 1)
    document.add(piece(hand, 2, 4, Eye.ON))
    document.add(piece(bag, 8, 6, Eye.ON))
    # Over 18-25: only 2 of its 8 px fall inside the box.
    document.add(piece(straddler, 18, 8, Eye.ON))
    pointer = Controller(document)
    pointer.armed = Armed.NEW_FIND
    pointer.begin((2, 0), (2, 0))
    request = pointer.release((20, 0), (20, 0))
    assert request == Find((2, 0), box=(2, 0, 20, 0))
    history = History(document)
    history.record(Command(found(document, request, piece(boxed, 0, 20)).apply))
    assert history.document.parents() == {hand: boxed, bag: boxed, straddler: None, boxed: None}
    history.record(Command(lambda d: d.set_eye(boxed, Eye.OFF), (boxed,)))
    assert eyes(history.document) == (straddler,)
    assert history.document.returns == {hand: boxed, bag: boxed}
    assert [history.document.result(x, 0) for x in (4, 10, 24)] == [0, 0, OPAQUE]
    history.undo()
    assert eyes(history.document) == (hand, bag, straddler, boxed), "one Undo brings all four back"


def test_a_delayed_find_keeps_its_input_order_and_old_attempts_are_ignored(person):
    session = SegmentSession(person)
    point = (25, 0)
    session.pointer.begin(point, point)
    pending = session.dispatch(session.pointer.release(point, point))
    old = session.history.ticket(pending)
    session.undo()
    assert session.finish_find(old, None) is Outcome.IGNORED, "the undone find's reply is late"
    session.redo()
    current = session.history.ticket(pending)
    session.record(Command(Document.keep_none))
    new = piece(session.history.allocate_id(), 25, 2)
    assert session.finish_find(current, new) is Outcome.APPLIED
    assert session.pointer.doc.eye(new.id) is Eye.OFF, "Keep none came after the click"
    session.undo()
    assert session.pointer.doc.rows[new.id].draft.prompts == (Prompt(PointSign.PLUS, 25, 0),)
    assert session.pointer.doc.result(*point) == OPAQUE


def test_a_changed_refinds_choice_stays_in_its_original_slot(person):
    session = SegmentSession(person)
    slot = session.dispatch(Find((5, 0)))
    new = piece(session.history.allocate_id(), 3, 14)
    assert session.finish_find(session.history.ticket(slot), new) is Outcome.APPLIED
    session.record(Command(Document.keep_none))
    assert session.choose(slot, SHIRT) is Outcome.APPLIED
    assert session.pointer.doc.hard(SHIRT).area == 14
    assert session.pointer.doc.eye(SHIRT) is Eye.OFF, "the choice replays before Keep none"
    session.undo()
    assert session.pointer.doc.eye(SHIRT) is Eye.ON


def test_cancelling_a_scan_releases_a_waiting_ctrl_pick_with_no_base(person):
    session = SegmentSession(person)
    scan = session.scan("rescan")
    wait = session.wait_for_scan(scan, (0, 0), (0, 0), Keys.CTRL)
    assert session.cancel(scan) is Outcome.APPLIED
    assert wait.answer == Rejected(Refusal.NOTHING_TO_CUT)
    assert session.pointer.doc.order == [1, 2, 3, 4], "the cancelled scan left the list alone"


@pytest.fixture
def uncut_hat():
    """The Hat and Logo scene before its cuts: Person and, at x = 1, Shirt kept."""
    document = hat_and_logo_scene()
    document.restore(PERSON, (HAT_CUT, LOGO_CUT))
    return document


@pytest.mark.parametrize(("x", "effect"), [
    # Hat covers Person there, and nothing else is kept: the pixel goes.
    pytest.param(0, Effect(OPAQUE, 0), id="removed"),
    # Shirt is kept there too: no hatch, and the badge says who keeps it.
    pytest.param(1, Effect(OPAQUE, OPAQUE, (KEPT_SHIRT,)), id="still-kept-by-shirt"),
    # Hat's half-soft edge halves Person's: hatched as thinned, not removed.
    pytest.param(2, Effect(192, 96), id="thinned"),
])
def test_a_cuts_hatch_covers_only_what_really_leaves_result(uncut_hat, x, effect):
    after = proposed(uncut_hat, CutTarget(PERSON, HAT, Chosen.BY_HAND))
    assert uncut_hat.effect_at(after, x, 0) == effect


def test_a_second_cut_over_pixels_already_gone_hatches_nothing_new(uncut_hat):
    """Hat already took x = 3 out, so cutting Logo there too takes nothing more."""
    uncut_hat.add_cut(HAT_CUT, PERSON, HAT)
    after = proposed(uncut_hat, CutTarget(PERSON, LOGO, Chosen.BY_HAND))
    assert [uncut_hat.effect_at(after, x, 0).loss for x in range(4)] == [Loss.NONE] * 4


def test_a_ctrl_find_that_finds_its_base_again_is_no_separate_shape(person):
    person.set_eye(PERSON, Eye.ON)
    again = found(person, Find((1, 0), PERSON), piece(8, 0, 24), relation=9)
    assert again == Blocked(Refusal.NO_SEPARATE_SHAPE), "the base is never its own cut"


class Shapes(Enum):
    """Which pixels a click hits Shirt on."""

    # The document's hard mask: x 3-17.
    HARD = "hard"
    # Its refined edge at HALF (Controller.hit_shapes): x 5-20, a fringe past the mask.
    REFINED = "refined"


@pytest.mark.parametrize(("x", "shapes", "expected"), [
    # A strand past Shirt's hard mask: only its refined edge reaches it.
    (19, Shapes.HARD, SetEye(PERSON, Eye.ON)),
    (19, Shapes.REFINED, SetEye(SHIRT, Eye.OFF)),
    # A pixel of the hard mask the refine left under HALF: Shirt isn't there any more.
    (3, Shapes.HARD, SetEye(SHIRT, Eye.OFF)),
    (3, Shapes.REFINED, SetEye(PERSON, Eye.ON)),
    # Inside both, the same either way.
    (10, Shapes.REFINED, SetEye(SHIRT, Eye.OFF)),
], ids=["fringe-hard", "fringe-refined", "under-half-hard", "under-half-refined", "inside"])
def test_a_click_hits_a_refined_object_where_its_edge_is_at_least_half(person, x, shapes,
                                                                       expected):
    person.set_eye(SHIRT, Eye.ON)
    pointer = Controller(person)
    if shapes is Shapes.REFINED:
        pointer.hit_shapes = person, {SHIRT: strip(5, 16)}
    at = (x, 0)
    assert pointer.target(at, at) == expected
    pointer.begin(at, at)
    assert pointer.release(at, at) == expected, "the release keeps what the press promised"


def test_hit_shapes_for_another_document_are_ignored(person):
    person.set_eye(SHIRT, Eye.ON)
    pointer = Controller(person)
    pointer.hit_shapes = person_scene(), {SHIRT: strip(5, 16)}
    assert pointer.target((19, 0), (19, 0)) == SetEye(PERSON, Eye.ON)
