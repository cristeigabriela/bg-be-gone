"""The Segment page's behaviour, driven as the canvas and the list drive it, without GTK.

These are the binding's deciding cases: a press keeps what it promised, a
rest never changes it, and the rows and the canvas run the same actions.
"""
from __future__ import annotations

import pytest

from segbinding import Clock, FakeWork, at, bind, click, failed, found, kept_person, record
from segment_binding import (
    Escape,
    Mark,
    Peek,
    SegmentBinding,
)
from segment_controller import (
    CutTarget,
    Find,
    Keys,
    SegmentSession,
    SetEye,
)
from segment_document import (
    Document,
    Eye,
    Loss,
)
from segment_hints import Hint, Teaching
from segment_history import Slot
from segment_rows import Look, project
from segscene import (
    ON_POCKET,
    PERSON,
    PERSON_ONLY,
    POCKET,
    SHIRT,
    SHIRT_ONLY,
    eyes,
    person_scene,
    piece,
)


def test_resting_over_a_kept_whole_only_peeks_and_the_click_unkeeps_it_whole():
    binding, _ = bind(kept_person())
    pointer = at(ON_POCKET)
    first = binding.hover(pointer, pointer)
    rested = binding.hover(pointer, pointer, rested_ms=5000, peek=Peek.SHOWN)
    assert first.action == rested.action == SetEye(PERSON, Eye.OFF), "a rest never drills"
    assert rested.peek == (SHIRT, POCKET), "the peek only shows the others here"
    assert rested.badge.line() == "○ Un-keep Person · 3 objects here"
    click(binding, ON_POCKET)
    assert eyes(binding.document) == ()
    assert binding.document.cuts == {}, "a plain click is never a cut"


def test_ctrl_held_before_the_press_cuts_and_the_badge_says_so_first():
    binding, _ = bind(kept_person())
    pointer = at(ON_POCKET)
    hover = binding.hover(pointer, pointer, Keys.CTRL)
    assert hover.action == CutTarget(PERSON, SHIRT, hover.action.chosen)
    assert hover.badge.line() == "− Cut Shirt from Person"
    losses = [binding.document.effect_at(hover.proposed, x, 0).loss
              for x in (SHIRT_ONLY, ON_POCKET, PERSON_ONLY)]
    assert losses == [Loss.REMOVED, Loss.REMOVED, Loss.NONE], "the hatch is the shirt's pixels"
    click(binding, ON_POCKET, Keys.CTRL)
    (cut,) = binding.document.cuts.values()
    assert (cut.base, cut.cutter) == (PERSON, SHIRT)
    assert binding.undo_label() == "Cut Shirt from Person"
    assert binding.teaching.counts[Hint.CTRL_CUTS].uses == 1


def test_a_cut_still_kept_by_another_object_names_it_and_hatches_only_what_leaves():
    document = kept_person()
    document.set_eye(POCKET, Eye.ON)
    binding, _ = bind(document)
    hover = binding.hover(at(ON_POCKET), at(ON_POCKET), Keys.CTRL)
    assert hover.badge.line() == "− Cut Shirt from Person · still kept by Pocket"
    losses = [document.effect_at(hover.proposed, x, 0).loss for x in (SHIRT_ONLY, ON_POCKET)]
    assert losses == [Loss.REMOVED, Loss.NONE], "the pocket's pixels stay in the result"


def test_a_press_is_frozen_and_the_release_never_picks_another_target():
    binding, _ = bind(kept_person())
    binding.press(at(PERSON_ONLY), at(PERSON_ONLY))
    # Within the 12 px latch the press is a click, wherever the source pixel lands.
    result = binding.release((PERSON_ONLY + 11.5, 0.5), at(ON_POCKET))
    assert isinstance(result, Slot)
    assert binding.undo_label() == "Un-keep Person"
    assert eyes(binding.document) == ()


def test_a_160_by_8_drag_is_a_box_and_11_by_11_stays_a_click():
    document = Document(400, 40)
    binding, work = bind(document)
    binding.press((10.0, 10.0), (10.0, 10.0))
    assert binding.drag((170.0, 18.0), (170.0, 18.0)) == Find((10, 10), None, (10, 10, 170, 18))
    binding.release((170.0, 18.0), (170.0, 18.0))
    (_, find), = work.finds
    assert find["box"] == [10, 10, 170, 18]
    binding.press((10.0, 10.0), (10.0, 10.0))
    binding.drag((21.0, 21.0), (21.0, 21.0))
    binding.release((21.0, 21.0), (21.0, 21.0))
    assert work.finds[-1][1]["points"] == [[10, 10, 1]], "11 x 11 is a click: a find at the press"


def test_a_double_click_is_one_click():
    binding, _ = bind(person_scene())
    pointer = at(PERSON_ONLY)
    binding.press(pointer, pointer, count=1)
    binding.release(pointer, pointer)
    binding.press(pointer, pointer, count=2)
    assert binding.release(pointer, pointer) is None, "the second press does nothing"
    assert eyes(binding.document) == (PERSON,)
    assert len(binding.session.history.slots) == 1


def test_a_parent_eye_off_marks_its_children_and_the_row_and_canvas_agree():
    document = kept_person()
    document.set_eye(POCKET, Eye.ON)
    binding, _ = bind(document)
    hover = binding.hover(at(ON_POCKET), at(ON_POCKET))
    assert hover.badge.line() == "○ Un-keep Person · and 1 inside"
    binding.set_eye(PERSON, Eye.OFF)            # the row's eye: the same SetEye
    rows = {row.ident: row for top in project(binding.document) for row in top.walk()}
    assert rows[POCKET].look is Look.RETURNS
    assert rows[POCKET].tooltip == "returns with Person"
    click(binding, PERSON_ONLY)                 # the canvas brings both back
    assert eyes(binding.document) == (PERSON, POCKET)
    assert rows[SHIRT].look is Look.STRUCK


def test_a_click_during_find_all_waits_and_esc_cancels_the_scan_first():
    binding, work = bind(kept_person())
    scan = binding.find_all()
    assert [binding.jobs.owns(rid) for rid, _ in work.scans] == [
        binding.session.history.ticket(scan)]
    assert binding.hover(at(PERSON_ONLY), at(PERSON_ONLY)).badge.text == "Waiting for Find all"
    click(binding, PERSON_ONLY)
    assert binding.escape_meaning() is Escape.SCAN_WITH_CLICK
    assert binding.escape() is Escape.SCAN_WITH_CLICK
    assert eyes(binding.document) == (), "the waiting click ran against the kept scene"


def test_combine_picks_kept_objects_from_the_canvas_and_makes_one_step():
    document = Document(32, 1)
    document.add(piece(1, 0, 4, Eye.ON, "Bottle"))
    document.add(piece(2, 10, 2, Eye.ON, "Cap"))
    binding, _ = bind(document)
    binding.start_combine()
    assert binding.hover(at(1), at(1)).badge.line() == "☐ Add Bottle to group"
    binding.press(at(1), at(1))
    binding.release(at(1), at(1))
    binding.toggle_operand(2)                   # the row's checkbox
    assert binding.hover(at(1), at(1)).badge.line() == "☑ Remove Bottle from group"
    binding.finish_combine()
    (group,) = binding.document.groups
    assert binding.document.parts(group) == (1, 2)
    assert binding.undo_label() == "Combine 2 objects"


def test_keep_all_wholes_is_the_documents_rule_and_toasts_the_count():
    toasts = []
    work = FakeWork()
    binding = SegmentBinding(SegmentSession(person_scene()), work, work, Teaching(), Clock(),
                             on_toast=lambda text, undo: toasts.append(text))
    binding.keep_all_wholes()
    assert eyes(binding.document) == (PERSON,), "Whole photo and parts are never wholes"
    assert toasts == ["Kept 1 whole"]


def test_a_failed_find_shows_why_and_retry_is_a_new_attempt():
    binding, work = bind(Document(32, 1))
    click(binding, 5)
    (rid, _), = work.finds
    failed(binding, rid, "Couldn't download SAM 2.1 Large")
    (marker,) = binding.markers()
    assert marker.mark is Mark.FAILED and "Couldn't download SAM 2.1 Large" in marker.text
    binding.retry(marker.seq)
    assert len(work.finds) == 2 and binding.owns(work.finds[-1][0]), "a fresh attempt went out"


def test_a_find_that_finds_nothing_says_so_and_leaves_no_undo_step(tmp_path):
    binding, work = bind(Document(32, 1))
    click(binding, 5)
    (rid, _), = work.finds
    found(binding, rid, None)
    (marker,) = binding.markers()
    assert marker.mark is Mark.NOTE and marker.text == "Nothing found here · try a box"
    assert binding.undo_label() is None, "Undo never names a step that did nothing"


def test_a_ctrl_find_that_finds_its_base_again_leaves_no_undo_step(tmp_path):
    binding, work = bind(kept_person())
    click(binding, PERSON_ONLY, Keys.CTRL)       # no part below: SAM is asked for one
    (rid, _), = work.finds
    assert binding.session.history.slots[-1].intent.request.base == PERSON
    found(binding, rid, record(tmp_path, "person-again", 0, 24))
    (marker,) = binding.markers()
    assert marker.text == "No separate shape found · E to edit shape"
    assert binding.document.cuts == {} and binding.undo_label() is None


def test_undo_and_redo_name_their_steps():
    binding, _ = bind(person_scene())
    click(binding, PERSON_ONLY)
    assert binding.undo_label() == "Keep Person"
    binding.undo()
    assert binding.undo_label() is None and binding.redo_label() == "Keep Person"
    binding.redo()
    assert binding.redo_label() is None


@pytest.mark.parametrize("keeps", [
    0,          # too few keeps: the words stay
    5,          # enough keeps, with 3 un-keeps: the glyph alone
], ids=["four-keeps-short", "enough-keeps"])
def test_the_badge_shrinks_only_after_enough_keeps_and_unkeeps(keeps):
    binding, _ = bind(person_scene())
    binding.teaching.keeps, binding.teaching.unkeeps = keeps, 3
    binding.hover(at(PERSON_ONLY), at(PERSON_ONLY))
    again = binding.hover(at(PERSON_ONLY + 1), at(PERSON_ONLY + 1))
    shrunk = keeps >= 5
    assert (again.size.value == "glyph") is shrunk


def test_sams_other_shapes_stay_for_objects_here_and_one_can_replace_the_row(tmp_path):
    binding, work = bind(Document(32, 1))
    click(binding, 5)
    (rid, _), = work.finds
    small, large = record(tmp_path, "cup", 4, 3), record(tmp_path, "cup-and-saucer", 2, 9)
    binding.reply({"type": "seg_found", "best_index": 0, "id": rid, "candidates": [
        {**small, "output": 1, "score": 0.9}, {**large, "output": 0, "score": 0.7}]})
    (row,) = binding.document.rows
    assert binding.document.hard(row).area == 3, "the click keeps SAM's best-scored mask"
    others = binding.alternates(row)
    assert [candidate.score for candidate in others] == [0.9, 0.7]
    binding.use_alternate(row, others[1])
    assert binding.document.hard(row).area == 9
    name = binding.document.rows[row].name
    assert binding.undo_label() == f"Use another shape for {name}"
    binding.undo()
    assert binding.document.hard(row).area == 3, "the other shape was one undo step"


def test_a_box_find_still_out_keeps_its_box_on_screen_with_its_number_inside():
    binding, _ = bind(Document(400, 40))
    binding.press((10.0, 10.0), (10.0, 10.0))
    binding.drag((170.0, 30.0), (170.0, 30.0))
    binding.release((170.0, 30.0), (170.0, 30.0))
    assert binding.pending_boxes() == (((10, 10, 170, 30), Mark.PENDING),), \
        "the box stays drawn while its object is found"
    (marker,) = binding.markers()
    assert marker.point == (90, 20), "its number sits in the box, not at the drag's first corner"
