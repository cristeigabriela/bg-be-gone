"""What a Segment press does: decided at the pointer, and kept through release."""

import pytest

from segment_controller import (
    Armed,
    Blocked,
    Controller,
    CutTarget,
    Find,
    Keys,
    Restore,
    SetEye,
)
from segment_document import (
    OPAQUE,
    WHOLE_PHOTO,
    Chosen,
    Document,
    Eye,
    Refusal,
)
from segscene import (
    PERSON,
    POCKET,
    SHIRT,
    SHIRT_ONLY,
    eyes,
    person_scene,
    piece,
    samples,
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
