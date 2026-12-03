"""A Segment document's eyes, cuts and compounds, in source pixels, without GTK or a model."""

from enum import Enum

import pytest

from segment_document import (
    OPAQUE,
    WHOLE_PHOTO,
    Alpha,
    Chosen,
    CutRefusedError,
    Document,
    Eye,
    Override,
    Refusal,
    Row,
    Shape,
    _value,
)
from segment_geometry import HitMask
from segscene import (
    HAT_CUT,
    LEFT,
    LEFT_EDGE,
    LOGO_CUT,
    PERSON,
    POCKET,
    RIGHT,
    SHIRT,
    TOUCHING_SIZE,
    block,
    eyes,
    hat_and_logo_scene,
    person_scene,
    piece,
    result_rows,
    samples,
    soft,
    soft_block,
    strip,
    touching_scene,
)


@pytest.fixture
def person():
    return person_scene()


def test_hiding_a_parent_turns_its_kept_branch_off_and_back_on(person):
    person.set_eye(PERSON, Eye.ON)
    person.set_eye(POCKET, Eye.ON)
    person.set_eye(PERSON, Eye.OFF)
    assert (eyes(person), person.returns) == ((), {POCKET: PERSON}), (
        "hiding Person turns kept Pocket off, marked to return with it")
    assert samples(person) == (0, 0, 0)
    person.set_eye(PERSON, Eye.ON)
    assert eyes(person) == (PERSON, POCKET) and person.returns == {}, (
        "Person back on brings Pocket back and clears its mark")


def test_hiding_an_outer_branch_keeps_an_inner_branchs_return_mark(person):
    for ident in (PERSON, SHIRT, POCKET):
        person.set_eye(ident, Eye.ON)
    person.set_eye(SHIRT, Eye.OFF)
    person.set_eye(PERSON, Eye.OFF)
    assert person.returns == {POCKET: SHIRT}, (
        "Pocket was already off when Person hid, so it still returns with Shirt")
    person.set_eye(PERSON, Eye.ON)
    assert eyes(person) == (PERSON,)
    person.set_eye(SHIRT, Eye.ON)
    assert eyes(person) == (PERSON, SHIRT, POCKET)


def test_keeping_a_marked_child_by_hand_detaches_it_from_its_parent(person):
    for ident in (PERSON, SHIRT, POCKET):
        person.set_eye(ident, Eye.ON)
    person.set_eye(PERSON, Eye.OFF)
    person.set_eye(POCKET, Eye.ON)
    assert person.returns == {SHIRT: PERSON}, "Pocket's own click took it out of Person's mark"
    assert person.result(6, 0) == OPAQUE
    person.set_eye(POCKET, Eye.OFF)
    person.set_eye(PERSON, Eye.ON)
    assert eyes(person) == (PERSON, SHIRT), "Person brings back only the rows still marked"


def test_keep_none_clears_return_marks(person):
    person.set_eye(PERSON, Eye.ON)
    person.set_eye(POCKET, Eye.ON)
    person.set_eye(PERSON, Eye.OFF)
    person.keep_none()
    assert person.returns == {}, "Keep none clears every mark"
    person.set_eye(PERSON, Eye.ON)
    assert eyes(person) == (PERSON,), "with its mark cleared, Pocket stays off"


def test_keep_all_wholes_brings_back_a_hidden_parents_marked_children(person):
    person.set_eye(PERSON, Eye.ON)
    person.set_eye(POCKET, Eye.ON)
    person.set_eye(PERSON, Eye.OFF)
    person.keep_wholes()
    assert eyes(person) == (PERSON, POCKET), (
        "keeping Person as a whole turns its eye on, which brings back what returns with it")
    assert person.returns == {}


BOTTLE, CAP, LABEL, GROUP = 1, 2, 3, 4


@pytest.fixture
def bottle():
    """A 10 x 1 photo: Bottle over 0-2, Cap over 4-5 and Label at 7, combined into Group."""
    document = Document(10, 1)
    document.add(piece(BOTTLE, 0, 3, Eye.ON))
    document.add(piece(CAP, 4, 2, Eye.ON))
    document.add(piece(LABEL, 7, 1, Eye.ON))
    document.combine(GROUP, "Group", (BOTTLE, CAP, LABEL))
    return document


def test_turning_a_compound_on_after_keep_none_brings_its_parts_back(bottle):
    before = [bottle.result(x, 0) for x in range(8)]
    bottle.keep_none()
    assert bottle.eye_links(GROUP, Eye.ON) == (BOTTLE, CAP, LABEL), (
        "the press promise names the parts that come back with Group")
    bottle.set_eye(GROUP, Eye.ON)
    assert eyes(bottle) == (GROUP, BOTTLE, CAP, LABEL), "the parts' eyes agree with what shows"
    assert [bottle.result(x, 0) for x in range(8)] == before


def test_a_part_taken_out_of_its_compound_stays_out_after_keep_none(bottle):
    bottle.set_eye(LABEL, Eye.OFF)
    bottle.keep_none()
    bottle.set_eye(GROUP, Eye.ON)
    assert eyes(bottle) == (GROUP, BOTTLE, CAP), (
        "Group comes back as it was before Keep none, without the Label taken out of it")
    assert bottle.result(7, 0) == 0


def test_deleting_a_compound_deletes_its_parts_and_their_cuts():
    document = Document(12, 1)
    inner, outer = 4, 5
    for ident in (1, 2, 3):
        document.add(piece(ident, ident, 1, Eye.ON))
    document.combine(inner, "inner", (1, 2))
    document.combine(outer, "outer", (inner, 3))
    document.add_cut(10, WHOLE_PHOTO, 2)
    assert document.parts(outer) == (inner, 1, 2, 3), "parts reach into a compound inside it"
    document.delete(outer)
    assert document.rows == {} and document.order == [], "every part went with its compound"
    assert document.cuts == {} and document.groups == {}, "and so did the cut by a part"


# The Ctrl guards scene: a kept 100 px base, and cutters inside or over it.
BASE, INSIDE_85, INSIDE_86, COVER, TAIL = 1, 2, 3, 4, 5


@pytest.fixture
def guards():
    document = Document(200, 1)
    document.add(piece(BASE, 0, 100, Eye.ON))
    document.add(piece(INSIDE_85, 0, 85))
    document.add(piece(INSIDE_86, 0, 86))
    document.add(piece(COVER, 0, 200))
    # The 15 px of the base INSIDE_85 leaves.
    document.add(piece(TAIL, 85, 15))
    return document


@pytest.mark.parametrize(("cutter", "refusal"), [
    # IoU 85 / 100 is not above the near-match line: a separate shape.
    pytest.param(INSIDE_85, None, id="85-percent-is-separate"),
    # IoU 86 / 100 is above it: the base again.
    pytest.param(INSIDE_86, Refusal.NO_SEPARATE_SHAPE, id="86-percent-is-the-base"),
    # The odd one out: IoU 0.5, but it holds all of the base and would erase it.
    pytest.param(COVER, Refusal.NO_SEPARATE_SHAPE, id="holds-the-whole-base"),
])
def test_an_automatic_cutter_that_is_the_base_again_is_skipped(guards, cutter, refusal):
    assert guards.cut_refusal(BASE, cutter, Chosen.AUTOMATICALLY) is refusal


def test_an_automatic_cutter_may_not_erase_what_earlier_cuts_left(guards):
    guards.add_cut(10, BASE, INSIDE_85)
    assert guards.cut_refusal(BASE, TAIL, Chosen.AUTOMATICALLY) is Refusal.WOULD_ERASE_REMAINDER
    assert guards.cut_refusal(BASE, TAIL, Chosen.BY_HAND) is None, (
        "a cutter chosen by hand may take the rest")


def test_a_cut_never_runs_both_ways_or_twice(guards):
    guards.add_cut(10, BASE, INSIDE_85)
    assert guards.cut_refusal(INSIDE_85, BASE, Chosen.BY_HAND) is Refusal.DEPEND_ON_EACH_OTHER
    assert guards.cut_refusal(BASE, INSIDE_85, Chosen.BY_HAND) is Refusal.ALREADY_CUT


def test_an_automatic_guard_uses_the_cutters_own_cuts():
    document = Document(8, 1)
    document.add(piece(1, 0, 6, Eye.ON))
    document.add(piece(2, 0, 4))
    document.add(piece(3, 0, 4))
    document.add_cut(9, 2, 3)
    assert document.cut_refusal(1, 2, Chosen.AUTOMATICALLY) is Refusal.NO_OVERLAP, (
        "3 takes every pixel of 2, so what's left of 2 cuts nothing")


def test_cut_from_all_kept_objects_records_one_cut_per_base():
    document = Document(8, 1)
    document.add(piece(1, 0, 6, Eye.ON))
    document.add(piece(2, 2, 6, Eye.ON))
    document.add(piece(3, 3, 2))
    document.cut_all(((10, 1), (11, 2)), 3)
    assert {relation: (cut.base, cut.cutter) for relation, cut in document.cuts.items()} == {
        10: (1, 3), 11: (2, 3)}
    document.restore(2, (11,))
    assert set(document.cuts) == {10}, "each base's cut puts back on its own"


def test_cut_from_all_kept_objects_records_none_if_one_base_refuses():
    document = Document(8, 1)
    document.add(piece(1, 0, 4, Eye.ON))
    document.add(piece(2, 6, 2, Eye.ON))
    document.add(piece(3, 1, 2))
    with pytest.raises(CutRefusedError) as refused:
        document.cut_all(((10, 1), (11, 2)), 3)
    assert refused.value.refusal is Refusal.NO_OVERLAP
    assert document.cuts == {}, "the cut from 1 is not left behind by 2's refusal"


@pytest.fixture
def hat_and_logo():
    return hat_and_logo_scene()


@pytest.mark.parametrize(("x", "result", "put_back"), [
    # Only Hat removes it: putting Hat back restores it.
    pytest.param(0, 0, (PERSON, (HAT_CUT,)), id="hat-only"),
    # Shirt still keeps it, so nothing is missing.
    pytest.param(1, 255, None, id="still-kept-by-shirt"),
    # Hat's soft edge thins it to 96 but doesn't remove it: not missing.
    pytest.param(2, 96, None, id="thinned-soft-edge"),
    # Hat and Logo both remove it: either alone leaves the other's hole.
    pytest.param(3, 0, (PERSON, (HAT_CUT, LOGO_CUT)), id="hat-and-logo"),
])
def test_put_back_names_every_cut_that_removes_the_pixel(hat_and_logo, x, result, put_back):
    assert hat_and_logo.result(x, 0) == result
    assert hat_and_logo.restore_at(x, 0) == put_back


# Three cutters over one pixel of a kept base, each cut from it by cut 10 + its id.
STRONG, ALSO_STRONG, FAINT = 2, 3, 4


def _cutter(document, ident, alpha):
    """A one-pixel cutter at x = 0 of the given alpha, cut from BASE."""
    document.add(Row(ident, str(ident), strip(0, 1), alpha=soft(0, (alpha,))))
    document.add_cut(10 + ident, BASE, ident)


@pytest.fixture
def thinned():
    document = Document(2, 1)
    document.add(piece(BASE, 0, 2, Eye.ON))
    # Almost opaque: either alone leaves 5 / 255 of the pixel.
    _cutter(document, STRONG, 250)
    _cutter(document, ALSO_STRONG, 250)
    # 1 / 255: kept on its own, it shows the pixel at 1.
    _cutter(document, FAINT, 1)
    return document


def test_put_back_restores_the_fewest_cuts_that_make_a_pixel_visible(thinned):
    assert thinned.result(0, 0) == 0
    assert thinned.restore_at(0, 0) == (BASE, (10 + STRONG,)), (
        "one strong cut back already shows the pixel")
    thinned.restore(BASE, (10 + STRONG,))
    assert thinned.result(0, 0) == 5 and thinned.restore_at(0, 0) is None


def test_a_pixel_another_kept_object_shows_offers_no_put_back(thinned):
    thinned.set_eye(FAINT, Eye.ON)
    assert thinned.result(0, 0) == 1, "the faint cutter, kept, shows at 1 / 255"
    assert thinned.restore_at(0, 0) is None, "a pixel Result shows at all is not missing"


def test_native_transparency_cannot_offer_a_put_back_for_an_invisible_pixel():
    # Transparent at 0, half at 1.
    document = Document(2, 1, source_alpha=soft(0, (0, 128)))
    document.set_eye(WHOLE_PHOTO, Eye.ON)
    document.add(piece(1, 0, 2))
    document.add_cut(9, WHOLE_PHOTO, 1)
    assert document.restore_at(0, 0) is None, "the photo itself is transparent there"
    assert document.restore_at(1, 0) == (WHOLE_PHOTO, (9,))
    document.restore(WHOLE_PHOTO, (9,))
    assert [document.result(x, 0) for x in range(2)] == [0, 128]


def test_a_separated_soft_cutter_keeps_one_cut_that_follows_its_parts():
    document = Document(10, 1)
    document.set_eye(WHOLE_PHOTO, Eye.ON)
    half = soft(0, (128, 128, 128))
    document.add(Row(1, "1", strip(0, 3), Eye.ON, alpha=half))
    document.add(Row(2, "2", strip(0, 3), Eye.ON, alpha=half))
    document.combine(3, "Group", (1, 2))
    document.add_cut(12, WHOLE_PHOTO, 3)
    document.set_eye(3, Eye.OFF)
    assert document.result(1, 0) == 127, "two half parts make one half cutter"
    document.separate(3)
    assert eyes(document) == (1, 2) and set(document.cuts) == {12} and 3 not in document.rows
    document.keep_none()
    document.set_eye(WHOLE_PHOTO, Eye.ON)
    assert document.result(1, 0) == 127, "still one cut: not cut twice, to a quarter"
    document.replace(1, strip(4, 2))
    assert document.result(4, 0) == 0, "the cut follows a part's new pixels"
    document.restore(WHOLE_PHOTO, (12,))
    assert not document.groups and document.result(4, 0) == OPAQUE, (
        "with its cut put back, the separated definition goes")


def test_a_compound_edit_follows_new_part_pixels_and_keeps_painted_holes():
    document = Document(8, 1)
    document.add(piece(1, 0, 3, Eye.ON))
    document.add(piece(2, 4, 1, Eye.ON))
    document.combine(3, "group", (1, 2))
    painted = HitMask.from_rows(0, 0, [[1, 0, 1, 0, 1]])
    edit = Override.between(document.hard(3), None, painted, None)
    assert edit.region.area == 1, "only the painted-out pixel 1 changed"
    document.override(3, edit)
    document.replace(2, strip(4, 2))
    assert [document.result(x, 0) for x in range(6)] == [255, 0, 255, 0, 255, 255]
    with pytest.raises(CutRefusedError) as refused:
        document.add_cut(10, 1, 3)
    assert refused.value.refusal is Refusal.DEPEND_ON_EACH_OTHER


def test_separating_an_inner_compound_returns_its_parts_to_the_outer_one():
    document = Document(12, 1)
    for ident in (1, 2, 3):
        document.add(piece(ident, ident, 1, Eye.ON))
    document.combine(4, "inner", (1, 2))
    document.combine(5, "outer", (4, 3))
    document.add_cut(10, WHOLE_PHOTO, 4)
    document.separate(4)
    assert document.groups[5].members == (1, 2, 3)
    assert set(document.geometry.order) == {5} and document.cuts[10].cutter == 4, (
        "the inner compound stays as its cut's shape")
    document.separate(5)
    assert document.order == [1, 2, 3] and eyes(document) == (1, 2, 3)


def test_a_row_from_a_seg_mask_record_keeps_that_decode_to_matte(tmp_path):
    """The asset a row sends back to the worker for its matte is the record seg_mask gave."""
    (tmp_path / "wire.bits").write_bytes(bytes((0b111,)))
    (tmp_path / "wire.alpha8").write_bytes(bytes((60, 255, 255, 255, 60)))
    record = {"hit": {"path": str(tmp_path / "wire.bits"), "box": [5, 0, 3, 1], "stride": 1,
                      "area": 3},
              "alpha": {"path": str(tmp_path / "wire.alpha8"), "box": [4, 0, 5, 1]}}
    row = Row.from_record(1, "Wire", record)
    assert row.asset is not None and row.asset.record() == record


def test_two_kept_objects_that_touch_leave_no_see_through_seam():
    """Each edge was feathered alone, so their max dipped to 196 where they meet."""
    width, height = TOUCHING_SIZE
    assert result_rows(touching_scene()) == [[OPAQUE] * width] * height, (
        "two edges that fade into each other add up to an opaque pixel, up to the frame")


def test_a_compound_of_touching_parts_has_no_seam_either():
    document = touching_scene()
    document.combine(3, "Pair", (LEFT, RIGHT))
    width, height = TOUCHING_SIZE
    assert result_rows(document) == [[OPAQUE] * width] * height, (
        "a compound is the union of its parts, as seamless as Result's own union")


def test_an_object_with_nothing_touching_it_keeps_its_own_edge():
    _, height = TOUCHING_SIZE
    assert result_rows(touching_scene(right=Eye.OFF)) == [list(LEFT_EDGE)] * height, (
        "the seam fill only joins kept objects; an edge alone fades as it was feathered")


class Coverage(Enum):
    """A compound whose coverage Edit starts from."""

    # Two parts that touch, each feathered alone: the seam fill closes them.
    SEAM = "seam"
    # A part cut by a soft cutter, the compound cut by another (skipped: its own).
    CUTS = "cuts"
    # A painted edit over part of the compound, hard and soft.
    EDITS = "edits"
    # A compound inside a compound, with a part of the outer one touching it.
    NESTED = "nested"
    # Two parts that meet in the photo's corner: the seam window runs past the frame.
    EDGES = "edges"


def compound_of(case: Coverage) -> tuple[Document, int]:
    """The case's document and its compound."""
    if case is Coverage.SEAM:
        document = touching_scene()
        document.combine(3, "Pair", (LEFT, RIGHT))
        return document, 3
    if case is Coverage.CUTS:
        document = touching_scene()
        document.add(Row(5, "Hole", strip(2, 3), alpha=soft(1, (40, 200, 255, 128, 30))))
        document.add(piece(6, 6, 2))
        document.add_cut(10, LEFT, 5)
        document.combine(3, "Pair", (LEFT, RIGHT))
        document.add_cut(11, 3, 6)
        return document, 3
    if case is Coverage.EDITS:
        document = touching_scene()
        document.combine(3, "Pair", (LEFT, RIGHT))
        width, height = TOUCHING_SIZE
        painted = HitMask.from_rows(0, 0, [[x not in (1, 5) for x in range(width)]] * height)
        document.override(3, Override.between(document.hard(3), None, painted, None))
        brushed = Alpha(2, 1, 4, 2, bytes((90, 180, 250, 10)) * 2)
        document.override(3, Override.between(document.hard(3), document.coverage(3),
                                               block(2, 1, 3, 2), brushed))
        return document, 3
    if case is Coverage.NESTED:
        document = touching_scene()
        document.add(Row(5, "Below", block(0, 3, 8, 2), Eye.ON,
                         alpha=soft_block(0, 2, (120, 250, 250, 250, 250, 250, 250, 90), 3)))
        document.combine(3, "Pair", (LEFT, RIGHT))
        document.combine(4, "All", (3, 5))
        return document, 4
    document = Document(*TOUCHING_SIZE)
    document.add(Row(LEFT, "Left", block(0, 0, 7, 3), Eye.ON,
                     alpha=soft_block(0, 0, (255, 255, 255, 255, 255, 248, 196, 59), 4)))
    document.add(Row(RIGHT, "Right", block(6, 2, 2, 3), Eye.ON,
                     alpha=soft_block(5, 1, (59, 196, 255), 4)))
    document.combine(3, "Pair", (LEFT, RIGHT))
    return document, 3


@pytest.mark.parametrize("shape", list(Shape), ids=[shape.value for shape in Shape])
@pytest.mark.parametrize("case", list(Coverage), ids=[case.value for case in Coverage])
def test_a_compounds_coverage_row_by_row_is_the_per_pixel_rule(case, shape):
    """Document.coverage goes a row at a time (a group's bounds run to a million pixels,
    on the UI thread); every byte is _pixel_values's, before the compound's own cuts
    (Edit's start) or after them (Source's fill)."""
    document, ident = compound_of(case)
    left, top, right, bottom = document._bounds(ident)
    own_cuts = tuple(relation for relation, cut in document.cuts.items()
                     if cut.base == ident and shape is Shape.AS_DRAWN)
    expected = bytes(round(OPAQUE * document._pixel_values(x, y, own_cuts)(ident))
                     for y in range(top, bottom) for x in range(left, right))
    coverage = document.coverage(ident, shape)
    assert (coverage.x, coverage.y, coverage.width, coverage.height) == (
        left, top, right - left, bottom - top)
    assert coverage.pixels == expected


def test_an_overrides_region_row_by_row_is_every_pixel_whose_value_changes():
    """Override.between reads the soft values a row at a time; its region is still each
    pixel whose _value differs, soft edges and hard masks alike."""
    document, ident = compound_of(Coverage.SEAM)
    before, before_alpha = document.hard(ident), document.coverage(ident)
    after = block(1, 1, 6, 3)
    after_alpha = Alpha(1, 1, 6, 3, bytes((255, 196, 0, 90, 255, 7)) * 3)
    edit = Override.between(before, before_alpha, after, after_alpha)
    width, height = TOUCHING_SIZE
    expected = {(x, y) for y in range(height) for x in range(width)
                if _value(before, before_alpha, x, y) != _value(after, after_alpha, x, y)
                or before.covers(x, y) != after.covers(x, y)}
    assert {(x, y) for y in range(height) for x in range(width)
            if edit.region.covers(x, y)} == expected


def test_a_compounds_coverage_is_kept_until_a_shape_changes():
    """coverage is kept with the hard masks: Edit's previews each start from it. A clone
    starts with it, and a changed part's clone works it out again."""
    document, ident = compound_of(Coverage.SEAM)
    before = document.coverage(ident)
    assert document.coverage(ident) is before, "kept"
    changed = document.clone()
    changed.replace(LEFT, block(0, 0, 2, 5))
    assert document.coverage(ident) is before, "the original keeps its own"
    left, top, right, bottom = changed._bounds(ident)
    assert changed.coverage(ident).pixels == bytes(
        round(OPAQUE * changed._pixel_values(x, y)(ident))
        for y in range(top, bottom) for x in range(left, right)), "Left's new shape"


class Seam(Enum):
    """How a group's two 60 x 40 parts, soft all over, lie."""

    # Side by side at x = 60: only the pixels whose seam window reaches both (2 columns
    # each side, 160 in all) take the per-pixel rule, not all 4,800.
    SIDE_BY_SIDE = "side by side"
    # Right inside Left (as a sweater in the person wearing it): Left covers every pixel
    # Right does, so the fill is 0 everywhere and nothing goes pixel by pixel.
    NESTED = "nested"


@pytest.mark.parametrize("seam", list(Seam), ids=[seam.value for seam in Seam])
def test_a_compounds_coverage_goes_pixel_by_pixel_only_along_its_seam(monkeypatch, seam):
    document = Document(120, 40)
    soft = (200,) * 60
    document.add(Row(LEFT, "Left", block(0, 0, 60, 40), Eye.ON,
                     alpha=soft_block(0, 0, soft, 40)))
    inner = 60 if seam is Seam.SIDE_BY_SIDE else 0
    document.add(Row(RIGHT, "Right", block(inner, 0, 60, 40), Eye.ON,
                     alpha=soft_block(inner, 0, soft, 40)))
    document.combine(3, "Pair", (LEFT, RIGHT))
    calls = []
    per_pixel = Document._pixel_values

    def counted(self, x, y, skip=()):
        calls.append((x, y))
        return per_pixel(self, x, y, skip)

    monkeypatch.setattr(Document, "_pixel_values", counted)
    document.coverage(3)
    assert len(calls) == (160 if seam is Seam.SIDE_BY_SIDE else 0)
