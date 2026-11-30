"""Edit shape and leaving Segment, driven as the canvas drives them, without GTK.

An edit is a transaction with its own undo steps, applied as one page step;
switching rows with changes asks first; leaving pauses unfinished work.
"""
from __future__ import annotations

from segbinding import at, bind, find_at, found, kept_person, record
from segment_binding import (
    Escape,
    Held,
    Mark,
    Question,
    Switch,
    Tool,
    strokes_on,
)
from segment_controller import Keys
from segment_document import (
    Alpha,
    Document,
    Draft,
    PointSign,
    Prompt,
)
from segment_history import Outcome
from segment_paint import Edge
from segscene import (
    POCKET,
    SHIRT,
    person_scene,
)


def test_a_dirty_edit_asks_before_another_row_and_stay_keeps_it():
    binding, work = bind(person_scene())
    binding.begin_edit(SHIRT)
    binding.press(at(5), at(5))
    binding.release(at(5), at(5))
    (request, _, _), = work.edits
    assert request.draft.prompts == (Prompt(PointSign.PLUS, 5, 0),)
    question = binding.begin_edit(POCKET)
    assert question == Question(SHIRT, POCKET)
    binding.resolve_switch(question, Switch.STAY)
    assert binding.editing.target == SHIRT
    binding.resolve_switch(question, Switch.DISCARD)
    assert binding.editing.target == POCKET
    assert work.canceled[-1] == request, "the discarded edit's decode is stopped"
    assert binding.session.history.slots == [], "discarding left page history alone"


def test_apply_waits_for_the_full_decode_then_is_one_page_step(tmp_path):
    binding, work = bind(person_scene())
    binding.begin_edit(SHIRT)
    binding.press(at(5), at(5))
    binding.release(at(5), at(5))
    assert binding.apply_edit() is Outcome.IGNORED
    assert binding.editing is not None and binding.waiting().value == "Apply or discard the edit"
    (request, _, _), = work.edits
    assert binding.edited(request, record(tmp_path, "shirt", 3, 10)) is Outcome.APPLIED
    assert binding.editing is None, "the waiting Enter applied it"
    assert binding.document.hard(SHIRT).area == 10
    assert binding.undo_label() == "Edit shape of Shirt"
    binding.undo()
    assert binding.document.hard(SHIRT).area == 15


def test_brush_strokes_need_no_decode_and_ctrl_paints_out():
    binding, work = bind(person_scene())
    binding.begin_edit(SHIRT)
    binding.set_tool(Tool.PAINT_IN)
    binding.set_brush_edge(Edge.EXACT)
    binding.editing.radius = 0.5
    assert binding.tool_now(Keys.CTRL) is Tool.PAINT_OUT
    binding.press(at(10), at(10), Keys.CTRL)
    binding.release(at(10), at(10))
    assert work.edits == [], "only the strokes changed: the start mask answers the prompts"
    assert binding.editing.preview[0].area == 14
    assert binding.apply_edit() is Outcome.APPLIED
    assert not binding.document.hard(SHIRT).covers(10, 0)


def test_leaving_during_a_pending_find_pauses_it_and_resume_sends_a_new_attempt(tmp_path):
    binding, work = bind(Document(32, 1))
    find_at(binding, 5)
    (first, _), = work.finds
    assert binding.leave_page() is Held.PAUSED
    assert work.stopped == [first], "the find's request is stopped"
    assert binding.markers()[0].mark is Mark.PAUSED
    assert found(binding, first, record(tmp_path, "late", 4, 3)) is Outcome.IGNORED
    binding.resume()
    second = work.finds[-1][0]
    assert second != first, "Resume sends a fresh attempt"
    assert found(binding, second, record(tmp_path, "cat", 4, 3)) is Outcome.APPLIED
    assert binding.document.contributors() == (binding.document.order[0],)


def test_esc_goes_new_find_then_combine_then_edit():
    binding, _ = bind(kept_person())
    binding.arm_new_find()
    assert binding.escape() is Escape.NEW_FIND
    binding.start_combine()
    assert binding.escape_meaning() is Escape.COMBINE
    binding.escape()
    binding.begin_edit(SHIRT)
    assert binding.escape() is Escape.EDIT and binding.editing is None
    assert binding.escape_meaning() is Escape.NOTHING


def test_edit_points_toggle_by_clicking_a_marker():
    binding, work = bind(person_scene())
    binding.begin_edit(SHIRT)
    binding.press(at(5), at(5))
    binding.release(at(5), at(5))
    assert binding.edit_hover(at(5)) == "Remove point"
    binding.press(at(5), at(5))
    binding.release(at(5), at(5))
    assert binding.editing.draft == Draft()


def found_row(binding, work, tmp_path, name, x, width):
    """A row found by a click and Keep, answered with a strip: it has its decode's asset."""
    find_at(binding, x)
    rid, _ = work.finds[-1]
    found(binding, rid, record(tmp_path, name, x, width))
    return binding.document.order[-1]


def test_a_stroke_keeps_the_decodes_asset_and_replays_onto_its_matte(tmp_path):
    binding, work = bind(Document(32, 1))
    row = found_row(binding, work, tmp_path, "cat", 2, 10)
    asset = binding.document.rows[row].asset
    binding.begin_edit(row)
    binding.set_tool(Tool.PAINT_OUT)
    binding.set_brush_edge(Edge.EXACT)
    binding.editing.radius = 0.5
    binding.press(at(5), at(5))
    binding.release(at(5), at(5))
    binding.apply_edit()
    painted = binding.document.rows[row]
    assert painted.asset == asset, "a stroke never makes a new decode to matte"
    matte = Alpha(2, 0, 10, 1, bytes([200] * 10))
    replayed = strokes_on(painted, matte, 32, 1, binding.snaps.coverage)
    assert (replayed.at(5, 0), replayed.at(4, 0)) == (0, 200), "the stroke replays onto the matte"


def test_a_decode_gives_the_row_its_new_asset(tmp_path):
    shown = str(tmp_path / "cat.png")
    binding, work = bind(Document(32, 1), start_png=lambda mask, alpha: shown)
    row = found_row(binding, work, tmp_path, "cat", 2, 10)
    binding.begin_edit(row)
    binding.scale = 10.0                         # zoomed in: the click isn't on the first point
    binding.press(at(8), at(8))
    binding.release(at(8), at(8))
    (request, _, after), = work.edits
    assert after == shown, "a corrective click starts from the decode shown"
    answer = record(tmp_path, "cat-edited", 2, 7)
    binding.edited(request, answer)
    new = answer["hit"]["path"]
    assert binding.editing_shape().asset.hit == new, "matting plans the new decode"
    binding.apply_edit()
    assert binding.document.rows[row].asset.hit == new


def test_cancel_stops_a_find_left_paused_so_nothing_stays_stuck(tmp_path):
    binding, work = bind(Document(32, 1))
    find_at(binding, 5)
    binding.leave_page()
    assert binding.escape_meaning() is Escape.FINDS, "Cancel reaches a paused find too"
    binding.escape()
    assert binding.markers() == (), "no marker is left paused"
    assert binding.held is Held.RUNNING, "nothing is held, so no Resume banner"


def test_esc_leaves_combine_first_even_with_a_found_again_choice_open(tmp_path):
    binding, work = bind(person_scene())
    binding.arm_new_find()
    find_at(binding, 5)
    (rid, _), = work.finds
    found(binding, rid, record(tmp_path, "shirt-again", 3, 14))    # 14 of Shirt's 15 px
    assert binding.choice() is not None, "a near re-find asks Replace or Keep separate"
    binding.start_combine()
    assert binding.escape() is Escape.COMBINE, "Combine is the mode on screen: Esc leaves it"
    assert binding.combine is None and binding.choice() is not None, "the choice is still open"


def test_choosing_combine_again_leaves_it():
    binding, _ = bind(kept_person())
    binding.start_combine()
    binding.start_combine()
    assert binding.combine is None
