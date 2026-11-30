"""Segment's history in input order, without GTK or a model."""

from segment_controller import AddCut
from segment_document import (
    Chosen,
    CutRefusedError,
    Document,
    Eye,
    Refusal,
)
from segment_history import (
    Command,
    Empty,
    Failure,
    History,
    Outcome,
    PendingFind,
    Status,
)
from segscene import (
    PERSON,
    POCKET,
    SHIRT,
    person_scene,
    piece,
    strip,
)

CAT, DOG, BIRD = 1, 2, 3


def scene(*rows):
    document = Document(12, 1)
    for row in rows:
        document.add(row)
    return History(document)


def add(row):
    return Command(lambda document: document.add(row))


def names(history):
    return [row.name for row in history.document.rows.values()]


def test_independent_finds_keep_input_order_and_undo_takes_back_only_the_newest():
    history = scene(piece(BIRD, 2, 1, Eye.ON, "Bird"))
    cat = history.reserve(PendingFind("cat"))
    dog = history.reserve(PendingFind("dog"))
    dog_first_try = history.ticket(dog)
    history.record(Command(lambda d: d.set_eye(BIRD, Eye.OFF), (BIRD,)))
    assert history.finish(history.ticket(cat), add(piece(CAT, 0, 1, Eye.ON, "Cat"))) is (
        Outcome.APPLIED)
    history.undo()
    assert history.document.rows[BIRD].eye is Eye.ON, "the newest gesture was hiding Bird"
    history.undo()
    assert history.finish(dog_first_try, add(piece(DOG, 1, 1, name="Dog"))) is Outcome.IGNORED, (
        "Dog's find was undone, so its reply is late")
    assert history.redo() is dog
    assert history.finish(dog_first_try, Empty.NOTHING_FOUND) is Outcome.IGNORED, (
        "redo sent a fresh attempt; the first one's reply is still late")
    assert history.finish(history.ticket(dog), add(piece(DOG, 1, 1, Eye.ON, "Dog"))) is (
        Outcome.APPLIED)
    assert names(history) == ["Bird", "Cat", "Dog"]
    history.undo()
    assert history.redo().status is Status.DONE, "a finished find redoes from its answer"
    assert names(history) == ["Bird", "Cat", "Dog"]


def test_keep_none_replays_after_a_find_answered_late():
    history = scene()
    cat = history.reserve(PendingFind("cat"))
    history.record(Command(Document.keep_none))
    assert history.finish(history.ticket(cat), add(piece(CAT, 0, 1, Eye.ON))) is Outcome.APPLIED
    assert history.document.rows[CAT].eye is Eye.OFF, "Keep none came after the click"
    history.undo()
    assert history.document.rows[CAT].eye is Eye.ON


def test_failed_and_empty_finds_differ_and_stale_attempts_cannot_publish():
    history = scene()
    error = OSError("encoder missing")
    cat = history.reserve(PendingFind("cat"))
    first = history.ticket(cat)
    assert history.finish(first, Failure(error)) is Outcome.APPLIED
    assert cat.status is Status.FAILED and cat.answer.cause is error, "the failure keeps its cause"
    second = history.retry(cat)
    assert history.pause() == (second,)
    assert history.finish(second, Empty.NOTHING_FOUND) is Outcome.IGNORED, (
        "pausing interrupted the second attempt")
    third, = history.resume()
    other = scene()
    other.reserve(PendingFind("cat"))
    assert other.finish(third, Empty.NOTHING_FOUND) is Outcome.IGNORED, (
        "another image's history never takes this one's ticket")
    assert history.finish(third, Empty.NOTHING_FOUND) is Outcome.APPLIED
    assert cat.answer is Empty.NOTHING_FOUND and cat.status is Status.DONE


def test_deleting_a_shared_cutter_and_undo_bring_back_both_cuts():
    document = person_scene()
    document.add_cut(10, PERSON, POCKET)
    document.add_cut(11, SHIRT, POCKET)
    history = History(document)
    history.record(Command(lambda d: d.delete(POCKET), (POCKET,)))
    assert POCKET not in history.document.rows and history.document.cuts == {}
    history.undo()
    assert set(history.document.cuts) == {10, 11}


def test_deleting_a_compound_and_its_parts_is_one_undo_step():
    bottle, cap, group = 1, 2, 3
    history = scene(piece(bottle, 0, 3, Eye.ON), piece(cap, 4, 2, Eye.ON))
    history.record(Command(lambda d: d.combine(group, "Group", (bottle, cap))))
    history.record(Command(lambda d: d.delete(group), (group,)))
    assert history.document.rows == {}
    history.undo()
    assert history.document.order == [group, bottle, cap], "one Undo brings back all three"
    assert history.document.parts(group) == (bottle, cap)


def test_a_gesture_a_late_answer_made_impossible_fails_with_why():
    history = scene(piece(DOG, 0, 10, Eye.ON), piece(BIRD, 0, 3))
    refind = history.reserve(PendingFind("dog again"))
    cut = history.record(Command(AddCut(20, DOG, BIRD, Chosen.AUTOMATICALLY).apply, (DOG, BIRD)))
    moved = Command(lambda d: d.replace(DOG, strip(5, 5)), (DOG,))
    assert history.finish(history.ticket(refind), moved) is Outcome.APPLIED
    assert cut.status is Status.FAILED, "Dog no longer overlaps Bird, so the cut can't replay"
    assert isinstance(cut.answer.cause, CutRefusedError)
    assert cut.answer.cause.refusal is Refusal.NO_OVERLAP
    assert history.document.cuts == {}
