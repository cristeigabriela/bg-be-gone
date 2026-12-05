"""The Segment page's behaviour, driven as the canvas and the list drive it, without GTK.

These are the binding's deciding cases: a press keeps what it promised, a
rest never changes it, and the rows and the canvas run the same actions.
"""
from __future__ import annotations

import pytest

import segment_words as words
from segbinding import (
    Clock,
    FakeWork,
    at,
    bind,
    click,
    drag,
    failed,
    find_at,
    found,
    kept_person,
    record,
)
from segment_binding import (
    Escape,
    Mark,
    Peek,
    SegmentBinding,
)
from segment_controller import (
    CutTarget,
    Keys,
    SegmentSession,
    SetEye,
)
from segment_document import (
    Document,
    Eye,
    Loss,
    PointSign,
    Prompt,
)
from segment_hints import Hint, Teaching
from segment_history import Outcome, Rejected, Slot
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


def test_a_160_by_8_drag_makes_a_draft_that_finds_nothing_yet():
    binding, work = bind(Document(400, 40))
    drag(binding, (10, 10), (170, 18))
    assert binding.find_draft.box == (10, 10, 170, 18)
    assert work.finds == [], "a dragged box waits for Keep: no find goes out on release"
    assert binding.session.history.slots == [], "and nothing is in history to undo"


def test_an_11_by_11_drag_stays_a_click_whose_draft_has_one_point():
    binding, _ = bind(Document(400, 40))
    drag(binding, (10, 10), (21, 21))
    assert binding.find_draft.box is None, "11 x 11 is a click"
    assert binding.find_draft.prompts == (Prompt(PointSign.PLUS, 10, 10),), "a ＋ at the press"


def test_a_click_on_nothing_opens_a_draft_and_keep_finds_it_as_one_undo_step(tmp_path):
    binding, work = bind(Document(32, 1))
    click(binding, 5)
    assert work.finds == [] and binding.session.history.slots == [], "the click only previews"
    assert binding.escape_meaning() is Escape.DRAFT
    binding.keep_draft()
    (rid, find), = work.finds
    assert find["points"] == [[5.5, 0.5, 1]] and "box" not in find
    found(binding, rid, record(tmp_path, "cup", 4, 3))
    assert len(binding.document.rows) == 1
    assert binding.undo_label() == "Find object"
    binding.undo()
    assert binding.document.rows == {}, "one Undo takes the kept object back out"


def test_a_click_on_a_found_object_still_keeps_it_at_once():
    binding, _ = bind(person_scene())
    click(binding, PERSON_ONLY)
    assert binding.find_draft is None, "a known object needs no preview: the click keeps it"
    assert eyes(binding.document) == (PERSON,)


@pytest.mark.parametrize(("keys", "sign", "label"), [
    # A plain click adds to the new object: seg_refine's label 1.
    pytest.param(Keys.PLAIN, PointSign.PLUS, 1, id="click-adds-plus"),
    # Ctrl-click takes a part away, as in Edit shape: label 0.
    pytest.param(Keys.CTRL, PointSign.MINUS, 0, id="ctrl-click-adds-minus"),
])
def test_more_clicks_refine_the_draft_and_keep_sends_every_point(keys, sign, label):
    binding, work = bind(person_scene())
    binding.arm_new_find()                      # N: a fresh find, even over Person
    click(binding, PERSON_ONLY)
    click(binding, 20, keys)                    # on Person: refines the draft, keeps nothing
    assert eyes(binding.document) == ()
    assert binding.find_draft.prompts == (Prompt(PointSign.PLUS, PERSON_ONLY, 0),
                                          Prompt(sign, 20, 0))
    binding.keep_draft()
    (_, find), = work.finds
    assert [point[2] for point in find["points"]] == [1, label]


def test_a_click_on_a_drafts_point_removes_it_and_the_last_one_drops_the_draft():
    binding, _ = bind(Document(32, 1))
    click(binding, 5)
    click(binding, 25)
    click(binding, 25)                          # on its own ＋: the point goes
    assert binding.find_draft.prompts == (Prompt(PointSign.PLUS, 5, 0),)
    click(binding, 5)
    assert binding.find_draft is None, "with no point and no box, nothing is left to find"


def test_a_box_dragged_on_a_click_draft_joins_its_points():
    binding, work = bind(Document(400, 40))
    click(binding, 50)
    drag(binding, (10, 5), (170, 38))
    assert binding.find_draft.prompts == (Prompt(PointSign.PLUS, 50, 0),)
    assert binding.find_draft.box == (10, 5, 170, 38)
    binding.keep_draft()
    (_, find), = work.finds
    assert find["points"] == [[50.5, 0.5, 1]] and find["box"] == [10, 5, 170, 38]


def test_keep_finds_the_box_as_one_undo_step(tmp_path):
    binding, work = bind(Document(400, 40))
    drag(binding, (10, 10), (170, 18))
    binding.keep_draft()
    (rid, find), = work.finds
    assert find["box"] == [10, 10, 170, 18] and "points" not in find
    assert binding.find_draft is None
    found(binding, rid, record(tmp_path, "boxed", 10, 160))
    assert len(binding.document.rows) == 1
    assert binding.undo_label() == "Find in box"
    binding.undo()
    assert binding.document.rows == {}, "one Undo takes the kept box's object back out"


# A draft tall enough to have an inside away from its handles: they sit at
# x 10, 90, 170 and y 5, 21.5, 38, and reach 10 px.
TALL_FROM, TALL_TO = (10, 5), (170, 38)


@pytest.mark.parametrize(("grab", "to", "box"), [
    # The bottom-right corner handle moves both of its edges.
    pytest.param((170, 38), (200, 39), (10, 5, 200, 39), id="corner-resizes"),
    # The right edge's handle moves only that edge, wherever the pointer goes up or down.
    pytest.param((170, 21), (120, 39), (10, 5, 120, 38), id="edge-resizes-one-side"),
    # Inside, away from the handles, the whole box moves, held inside the photo (40 high).
    pytest.param((50, 21), (70, 30), (30, 7, 190, 40), id="inside-moves"),
    # Outside the box, a drag draws a new box in its place.
    pytest.param((200, 20), (300, 39), (200, 20, 300, 39), id="outside-draws-a-new-box"),
])
def test_a_drafts_handles_resize_it_and_its_inside_moves_it(grab, to, box):
    binding, work = bind(Document(400, 40))
    drag(binding, TALL_FROM, TALL_TO)
    drag(binding, grab, to)
    assert binding.find_draft.box == box
    assert work.finds == [], "adjusting the box finds nothing until Keep"


def test_a_still_press_inside_the_box_adds_a_point_and_moves_nothing():
    binding, _ = bind(Document(400, 40))
    drag(binding, TALL_FROM, TALL_TO)
    drag(binding, (50, 21), (52, 22))           # a hand's tremor, not a move
    assert binding.find_draft.box == (10, 5, 170, 38), "the box stays where it was"
    assert binding.find_draft.prompts == (Prompt(PointSign.PLUS, 52, 22),), (
        "the press was a click: it adds a point where it let go")


def test_a_double_click_on_a_draft_adds_one_point_not_two():
    binding, _ = bind(Document(32, 1))
    click(binding, 5)
    binding.press(at(20), at(20), count=1)
    binding.release(at(20), at(20))
    binding.press(at(20), at(20), count=2)
    binding.release(at(20), at(20))
    assert binding.find_draft.prompts == (Prompt(PointSign.PLUS, 5, 0),
                                          Prompt(PointSign.PLUS, 20, 0)), (
        "the second press would otherwise take back the point the first one added")


def test_a_handle_grabbed_again_right_after_a_release_still_resizes():
    binding, _ = bind(Document(400, 40))
    drag(binding, TALL_FROM, TALL_TO)
    binding.press(TALL_TO, TALL_TO, count=2)    # within the double-click time of the release
    binding.drag((200, 39), (200, 39))
    binding.release((200, 39), (200, 39))
    assert binding.find_draft.box == (10, 5, 200, 39)


@pytest.mark.parametrize("drop", [
    pytest.param(lambda binding: binding.escape(), id="esc"),
    pytest.param(lambda binding: binding.discard_draft(), id="discard-button"),
])
def test_esc_and_discard_drop_the_draft_and_find_nothing(drop):
    binding, work = bind(Document(400, 40))
    drag(binding, (10, 10), (170, 18))
    assert binding.escape_meaning() is Escape.DRAFT
    drop(binding)
    assert binding.find_draft is None
    assert work.finds == [] and binding.session.history.slots == []


def test_a_ctrl_drag_makes_a_cut_draft_and_keep_cuts_from_its_base():
    binding, work = bind(kept_person())
    drag(binding, (PERSON_ONLY, 0), (20, 5), Keys.CTRL)
    assert binding.find_draft.base == PERSON
    assert words.draft_keep(binding.document, binding.find_draft.base) == "Cut from Person"
    binding.keep_draft()
    (_, find), = work.finds
    assert find["box"] == [PERSON_ONLY, 0, 20, 1]
    assert binding.session.history.slots[-1].intent.request.base == PERSON
    assert binding.undo_label() == "Cut a found object from Person"


def test_keep_after_the_cut_base_was_unkept_cuts_nothing():
    binding, work = bind(kept_person())
    drag(binding, (PERSON_ONLY, 0), (20, 5), Keys.CTRL)
    binding.set_eye(PERSON, Eye.OFF)            # its row's eye, while the draft waits
    assert isinstance(binding.keep_draft(), Rejected)
    assert work.finds == [], "nothing is left to cut from"


def test_a_decode_for_an_older_draft_is_dropped():
    binding, _ = bind(Document(400, 40))
    drag(binding, TALL_FROM, TALL_TO)
    first = binding.find_draft.revision
    drag(binding, TALL_TO, (200, 39))
    outline = (((10.0, 5.0), (200.0, 5.0), (200.0, 39.0)),)
    assert binding.draft_decoded(first, outline) is Outcome.IGNORED
    assert binding.find_draft.outline == () and binding.find_draft.decoding
    assert binding.draft_decoded(binding.find_draft.revision, outline) is Outcome.APPLIED
    assert binding.find_draft.outline == outline and not binding.find_draft.decoding


def test_ctrl_z_in_a_draft_takes_back_its_last_point_and_redo_brings_it_back():
    binding, _ = bind(Document(32, 1))
    click(binding, 5)
    click(binding, 20)
    assert binding.undo_label() == "new object step"
    binding.undo()
    assert binding.find_draft.prompts == (Prompt(PointSign.PLUS, 5, 0),)
    assert binding.redo_label() == "new object step"
    binding.redo()
    assert binding.find_draft.prompts == (Prompt(PointSign.PLUS, 5, 0),
                                          Prompt(PointSign.PLUS, 20, 0))
    assert binding.redo_label() is None, "nothing left to redo in the draft"


def test_ctrl_z_in_a_draft_takes_back_a_resized_box():
    binding, _ = bind(Document(400, 40))
    drag(binding, TALL_FROM, TALL_TO)
    drag(binding, TALL_TO, (200, 39))
    binding.undo()
    assert binding.find_draft.box == (10, 5, 170, 38)
    assert binding.find_draft.decoding, "the box it came back to is decoded again"


def test_a_new_draft_step_after_ctrl_z_leaves_nothing_to_redo():
    binding, _ = bind(Document(32, 1))
    click(binding, 5)
    click(binding, 20)
    binding.undo()
    click(binding, 25)
    binding.redo()
    assert binding.find_draft.prompts == (Prompt(PointSign.PLUS, 5, 0),
                                          Prompt(PointSign.PLUS, 25, 0)), (
        "the point taken back can't come over the new one")


def test_ctrl_z_on_a_drafts_only_point_drops_it_and_leaves_page_history_alone():
    binding, work = bind(person_scene())
    click(binding, PERSON_ONLY)                 # keeps Person: a page step
    binding.arm_new_find()
    click(binding, 20)                          # a fresh find on Person: a draft
    binding.undo()
    assert binding.find_draft is None, "its only point went, so nothing is left to find"
    assert eyes(binding.document) == (PERSON,), "the page's own step stays"
    assert work.finds == []
    binding.undo()
    assert eyes(binding.document) == (), "with no draft open, Ctrl+Z undoes page history"


def test_drafting_rebuilds_nothing_but_the_draft():
    changes, drafts = [], []
    work = FakeWork()
    binding = SegmentBinding(SegmentSession(Document(400, 40)), work, work, Teaching(), Clock(),
                             on_change=lambda: changes.append(1),
                             on_draft=lambda: drafts.append(1))
    drag(binding, TALL_FROM, TALL_TO)
    drag(binding, TALL_TO, (200, 39))
    click(binding, 300)
    binding.discard_draft()
    assert changes == [], "a draft changes no document: the scene, list and Result stay"
    assert len(drafts) == 4, "made, resized, a point, discarded: the draft redraws for each"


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
    find_at(binding, 5)
    (rid, _), = work.finds
    failed(binding, rid, "Couldn't download SAM 2.1 Large")
    (marker,) = binding.markers()
    assert marker.mark is Mark.FAILED and "Couldn't download SAM 2.1 Large" in marker.text
    binding.retry(marker.seq)
    assert len(work.finds) == 2 and binding.owns(work.finds[-1][0]), "a fresh attempt went out"


def test_a_find_that_finds_nothing_says_so_and_leaves_no_undo_step(tmp_path):
    binding, work = bind(Document(32, 1))
    find_at(binding, 5)
    (rid, _), = work.finds
    found(binding, rid, None)
    (marker,) = binding.markers()
    assert marker.mark is Mark.NOTE and marker.text == "Nothing found here · try a box"
    assert binding.undo_label() is None, "Undo never names a step that did nothing"


def test_a_ctrl_find_that_finds_its_base_again_leaves_no_undo_step(tmp_path):
    binding, work = bind(kept_person())
    find_at(binding, PERSON_ONLY, Keys.CTRL)     # no part below: SAM is asked for one
    (rid, _), = work.finds
    assert binding.session.history.slots[-1].intent.request.base == PERSON
    found(binding, rid, record(tmp_path, "person-again", 0, 24))
    (marker,) = binding.markers()
    assert marker.text == "No separate shape found · {E} to edit shape"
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
    find_at(binding, 5)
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
    binding.keep_draft()
    assert binding.pending_boxes() == (((10, 10, 170, 30), Mark.PENDING),), \
        "the box stays drawn while its object is found"
    (marker,) = binding.markers()
    assert marker.point == (90, 20), "its number sits in the box, not at the drag's first corner"
