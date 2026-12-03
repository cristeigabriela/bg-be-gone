"""The Objects list: Whole photo first, rows nested by shape, cuts as sub-rows, nothing moving."""
from __future__ import annotations

from dataclasses import replace

import pytest

from segment_document import WHOLE_PHOTO, Document, Draft, Eye, PointSign, Prompt
from segment_rows import CutState, EdgeState, Kind, Look, Origin, inside, path_to, project
from segscene import PERSON, POCKET, SHIRT, person_scene, piece, strip


def test_whole_photo_is_pinned_first_and_nesting_follows_the_shapes():
    document = person_scene()
    rows = project(document)
    assert [row.kind for row in rows] == [Kind.PHOTO, Kind.OBJECT]
    photo, person = rows
    assert photo.subtitle == Origin.PHOTO.value
    assert [row.ident for row in person.walk()] == [PERSON, SHIRT, POCKET, 4]
    assert inside(person) == 3
    assert path_to(rows, ("object", POCKET))[-1].ident == POCKET


def test_cuts_are_sub_rows_and_pause_while_their_base_is_hidden():
    document = person_scene()
    document.set_eye(PERSON, Eye.ON)
    document.add_cut(10, PERSON, POCKET)
    cut = next(row for row in project(document)[1].walk() if row.kind is Kind.CUT)
    assert (cut.base, cut.relation, cut.name, cut.look) == (PERSON, 10, "Pocket", Look.NONE)
    assert cut.tooltip == "Put Pocket back in Person" and cut.cut_state is CutState.ACTIVE
    document.set_eye(PERSON, Eye.OFF)
    cut = next(row for row in project(document)[1].walk() if row.kind is Kind.CUT)
    assert cut.cut_state is CutState.PAUSED and cut.subtitle == "Paused · Person hidden"


def test_ticking_never_moves_a_row():
    document = person_scene()
    before = [row.key for top in project(document) for row in top.walk()]
    document.set_eye(SHIRT, Eye.ON)
    document.set_eye(WHOLE_PHOTO, Eye.ON)
    assert [row.key for top in project(document) for row in top.walk()] == before


def test_origin_subtitles():
    document = Document(32, 1)
    document.add(piece(1, 0, 4))
    document.add(replace(piece(2, 10, 4), draft=Draft(prompts=(Prompt(PointSign.PLUS, 11, 0),))))
    document.add(replace(piece(3, 20, 4), draft=Draft(box=(20, 0, 24, 1))))
    document.replace(1, strip(0, 3))
    assert [row.subtitle for row in project(document)[1:]] == [
        "Edited", "From a click", "From a box"]


def test_a_cut_row_says_what_it_was_cut_from():
    document = person_scene()
    document.set_eye(PERSON, Eye.ON)
    document.add_cut(10, PERSON, POCKET)
    cut = next(row for row in project(document)[1].walk() if row.kind is Kind.CUT)
    assert cut.subtitle == "Cut out of Person", "a cut, not a second Pocket"


@pytest.mark.parametrize(
    ("edge", "subtitle"),
    [
        # No refine said: the row's origin alone, as at Off and Soft.
        (None, "Found"),
        # The row's refine runs now.
        (EdgeState.REFINING, "Found · Refining…"),
        # Its refine shows.
        (EdgeState.REFINED, "Found · Refined"),
        # A check found its refine reads differently now: words, never a color alone.
        (EdgeState.OUT_OF_DATE, "Found · Edges out of date"),
    ],
    ids=["none", "refining", "refined", "out-of-date"],
)
def test_a_rows_subtitle_says_its_refine(edge, subtitle):
    document = Document(32, 1)
    document.add(piece(1, 0, 4))
    edges = {} if edge is None else {1: edge}
    assert project(document, edges)[1].subtitle == subtitle
