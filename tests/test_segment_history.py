"""Segment's history in input order, without GTK or a model."""

from segment_controller import AddCut
from segment_document import (
    AcceptedEdge,
    Alpha,
    Chosen,
    CutRefusedError,
    Document,
    Draft,
    Eye,
    PointSign,
    Prompt,
    Refusal,
)
from segment_history import (
    Command,
    Edit,
    Empty,
    Failure,
    FindAll,
    History,
    Outcome,
    PendingFind,
    Scan,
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


def test_a_scan_keeps_rows_edited_or_deleted_while_it_ran():
    old = piece(CAT, 0, 1, name="Cat")
    deleted = piece(DOG, 1, 1, name="Dog")
    history = scene()
    initial = history.reserve(FindAll("initial"))
    history.finish(history.ticket(initial), Scan((old, deleted, piece(BIRD, 2, 1, name="Bird"))))
    rescan = history.reserve(FindAll("next"))
    history.record(Command(lambda d: d.rename(CAT, "My cat"), (CAT,)))
    history.record(Command(lambda d: d.delete(DOG), (DOG,)))
    # Same pixels as Cat and as the deleted Dog, and a new Fox.
    answer = Scan((piece(4, 0, 1, name="Alias"), piece(5, 1, 1, name="Copy"),
                   piece(6, 3, 1, name="Fox")))
    assert history.finish(history.ticket(rescan), answer) is Outcome.APPLIED
    assert set(history.document.rows) == {CAT, 6}, (
        "renamed Cat stays, deleted Dog isn't brought back, untouched Bird is replaced")
    assert history.document.rows[CAT].name == "My cat"
    history.undo()
    assert history.document.rows[DOG].name == "Dog"
    history.redo()
    assert DOG not in history.document.rows


def test_a_rerun_keeps_the_rows_a_return_mark_links():
    person, pocket, cup = 1, 2, 3
    history = scene()
    first = history.reserve(FindAll("first"))
    history.finish(history.ticket(first), Scan((piece(person, 0, 6), piece(pocket, 1, 2),
                                                piece(cup, 8, 2))))
    history.record(Command(lambda d: d.set_eye(person, Eye.ON), (person,)))
    history.record(Command(lambda d: d.set_eye(pocket, Eye.ON), (pocket,)))
    history.record(Command(lambda d: d.set_eye(person, Eye.OFF), (person,)))
    rerun = history.reserve(FindAll("again"))
    history.finish(history.ticket(rerun), Scan((piece(7, 8, 2), piece(8, 10, 1))))
    document = history.document
    assert document.returns == {pocket: person}, "the link survives the rerun"
    assert set(document.rows) == {person, pocket, 7, 8}, "only the untouched Cup was replaced"


def test_cancelling_a_scan_resolves_the_queued_pick_against_the_retained_scene():
    history = scene(piece(CAT, 0, 1, name="Cat"))
    rescan = history.reserve(FindAll("scan"))
    history.record(Command(lambda d: d.rename(CAT, "My cat"), (CAT,)))
    picked = history.pick_after(rescan, (0, 0), lambda d, point: Command(
        lambda document: document.set_eye(CAT, Eye.ON), (CAT,)))
    assert picked.status is Status.WAITING
    assert history.cancel(rescan) is Outcome.APPLIED
    assert history.finish(history.ticket(rescan), Scan(())) is Outcome.IGNORED
    cat = history.document.rows[CAT]
    assert (cat.name, cat.eye) == ("My cat", Eye.ON)


def test_a_queued_pick_resolves_from_its_own_prefix_after_the_scan_lands():
    history = scene()
    rescan = history.reserve(FindAll("scan"))

    def pick(document, point):
        target, = [row.id for row in document.rows.values() if row.mask.covers(*point)]
        return Command(lambda d: d.set_eye(target, Eye.ON), (target,))

    picked = history.pick_after(rescan, (3, 0), pick)
    history.record(Command(Document.keep_none))
    history.finish(history.ticket(rescan), Scan((piece(1, 3, 1, name="Fox"),)))
    assert picked.status is Status.DONE
    assert history.document.rows[1].eye is Eye.OFF, "the pick resolved before Keep none's slot"
    history.undo()
    assert history.document.rows[1].eye is Eye.ON


def test_edit_undo_is_local_and_only_the_current_full_revision_applies():
    history = scene(piece(CAT, 0, 1))
    edit = Edit(history, CAT)
    point = (Prompt(PointSign.PLUS, 0, 0),)
    first = edit.change(Draft(point))
    second = edit.change(Draft(point, ("stroke",)))
    reverted = edit.undo()
    assert reverted.draft == first.draft and reverted.revision != first.revision
    assert edit.show_preview(first, "late") is Outcome.IGNORED, "an older revision's preview"
    assert edit.show_preview(reverted, "current") is Outcome.APPLIED
    assert edit.apply() is Outcome.IGNORED, "no full decode for this revision yet"
    current = edit.redo()
    changed = piece(CAT, 5, 1).mask
    reshape = Command(lambda d: d.replace(CAT, changed), (CAT,))
    assert current.draft == second.draft
    assert edit.full(second, reshape) is Outcome.IGNORED, "same draft, older revision"
    assert edit.full(current, reshape) is Outcome.APPLIED
    assert edit.apply() is Outcome.APPLIED
    assert history.document.rows[CAT].mask == changed
    history.undo()
    assert history.document.rows[CAT].mask == first.start.mask, "applying was one page step"


def test_a_refine_in_edit_is_an_edit_step_that_undo_and_discard_take_back():
    """Refine edge inside Edit shape: an edit step of its own, carried through the strokes
    after it, and the row's edge once applied, as one page step with the shape."""
    history = scene(piece(CAT, 0, 4))
    edit = Edit(history, CAT)
    stroke = Draft((), ("stroke",))
    stroked = edit.change(stroke)
    assert edit.edges == {}, "the row's own edge, until a refine in Edit"
    refined = AcceptedEdge(Alpha(0, 0, 4, 1, bytes([200, 200, 60, 0])), 1, "basis", "key",
                           "refined")
    step = edit.refined({CAT: refined})
    assert step.draft == stroked.draft and step.revision > stroked.revision, (
        "the same shape, as a step of its own")
    assert edit.edges == {CAT: refined} and edit.dirty
    later = edit.change(Draft((), ("stroke", "another")))
    assert later is not None and edit.edges == {CAT: refined}, "strokes after it paint on top"
    edit.undo()
    edit.undo()
    assert edit.edges == {}, "Edit's Undo takes the refine back"
    edit.redo()
    assert edit.edges == {CAT: refined}, "and Redo brings it"
    full = edit.request()
    assert edit.full(full, Command(lambda d: None, (CAT,))) is Outcome.APPLIED
    assert edit.apply() is Outcome.APPLIED
    assert history.document.rows[CAT].edge == refined, "Apply keeps it as the row's edge"
    history.undo()
    assert history.document.rows[CAT].edge is None, "one page step with the shape"

    discarded = Edit(history, CAT)
    discarded.refined({CAT: refined})
    discarded.discard()
    assert history.document.rows[CAT].edge is None, "Discard takes it back with the edit"


def test_discard_rejects_late_edit_results_and_leaves_page_undo_alone():
    history = scene(piece(CAT, 0, 1))
    edit = Edit(history, CAT)
    first = edit.change(Draft((Prompt(PointSign.PLUS, 0, 0),)))
    edit.discard()
    assert edit.show_preview(first, "late") is Outcome.IGNORED
    assert edit.full(first, Command(Document.keep_none)) is Outcome.IGNORED
    assert history.undo() is None, "the edit never reached page history"


def test_a_find_that_changed_nothing_can_leave_history_but_a_done_one_cannot():
    history = scene(piece(CAT, 0, 1))
    empty = history.reserve(PendingFind("nothing here"))
    history.finish(history.ticket(empty), Empty.NOTHING_FOUND)
    kept = history.record(Command(lambda d: d.set_eye(CAT, Eye.ON), (CAT,)))
    assert history.forget(kept) is Outcome.IGNORED, "a step that did something stays"
    assert history.forget(empty) is Outcome.APPLIED
    assert history.slots == [kept], "Undo never names the find that found nothing"
    assert history.document.eye(CAT) is Eye.ON
