"""Edit shape's worker requests: every prompt from the starting mask, and the decode before."""
from segment_document import Draft, PointSign, Prompt
from segment_history import EditRequest
from segment_controller import Find
from segment_jobs import draft_request, find_request
from segment_work import edit_request, record_of
from segscene import piece


def test_an_edit_replays_every_prompt_from_the_starting_mask():
    draft = Draft(prompts=(Prompt(PointSign.PLUS, 1, 1), Prompt(PointSign.MINUS, 2, 2)),
                  box=(0, 0, 9, 9))
    request = EditRequest(edit=object(), revision=3, target=1, start=piece(1, 0, 4), draft=draft)
    assert edit_request(request, "start.png", None) == {
        "op": "seg_refine", "points": [[1.5, 1.5, 1], [2.5, 2.5, 0]], "box": [0, 0, 9, 9],
        "mask": "start.png"}


def test_a_corrective_click_names_the_decode_it_follows():
    draft = Draft(prompts=(Prompt(PointSign.PLUS, 1, 1),))
    request = EditRequest(edit=object(), revision=1, target=1, start=piece(1, 0, 4), draft=draft)
    assert edit_request(request, "start.png", "shown.png")["after"] == "shown.png"


def test_a_drafts_points_and_box_go_with_its_find_and_its_preview_alike():
    prompts = (Prompt(PointSign.PLUS, 4, 5), Prompt(PointSign.MINUS, 20, 21))
    find = Find((4, 5), None, (1, 2, 30, 40), prompts)
    assert find_request(find) == {"op": "seg_refine", "purpose": "find",
                                  "points": [[4.5, 5.5, 1], [20.5, 21.5, 0]],
                                  "box": [1, 2, 30, 40]}
    assert draft_request(find) == {**find_request(find), "draft": True}, (
        "the outline previews exactly what Keep will find")


def test_a_draft_reply_is_no_record():
    reply = {"type": "seg_mask", "mask": "m.png", "hit": {"path": "h"}, "alpha": {"path": None}}
    record = record_of(reply)
    assert record is not None, "a mask reply that isn't a draft is a record"
    assert record["mask"] == "m.png"
    assert record_of({**reply, "draft": True}) is None
