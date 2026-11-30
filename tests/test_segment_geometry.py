import pytest

from segment_geometry import Geometry, HitMask, MaskLayoutError


def strip(x, width, height=1):
    return HitMask.from_rows(x, 0, ([True] * width for _ in range(height)))


# A 13 px wide box at (3, 5), so each row takes two bytes and 3 bits of
# padding: row 0 has only its last pixel set, row 1 only its first.
WIRE = HitMask.from_rows(3, 5, ([i == k for i in range(13)] for k in (12, 0)))


def test_a_one_pixel_wire_survives_packing_at_a_non_byte_aligned_width():
    assert WIRE.bits == bytes((0, 16, 1, 0)), "bit 4 of row 0's second byte is its 13th pixel"
    assert WIRE.area == 2


@pytest.mark.parametrize(("x", "y"), [
    # Row 0's last pixel, in its second byte.
    pytest.param(15, 5, id="last pixel"),
    # Row 1's first pixel.
    pytest.param(3, 6, id="first pixel"),
])
def test_a_wire_covers_its_pixels(x, y):
    assert WIRE.covers(x, y)


@pytest.mark.parametrize(("x", "y"), [
    # An unset pixel inside the box.
    pytest.param(3, 5, id="unset pixel"),
    # One past the box's right edge, where the row's padding bits are.
    pytest.param(16, 5, id="past the box"),
    # One before the box's left edge, beside a set pixel.
    pytest.param(2, 6, id="before the box"),
])
def test_a_wire_covers_nothing_else(x, y):
    assert not WIRE.covers(x, y)


@pytest.mark.parametrize("bits", [
    # Bit 5 of the second byte is past the 13th pixel: an overlap would count it.
    pytest.param(bytes((0, 32)), id="a set padding bit"),
    # One row of 13 px takes two bytes, not three.
    pytest.param(bytes((0, 0, 0)), id="a byte too many"),
])
def test_packed_bits_that_disagree_with_their_box_are_refused(bits):
    with pytest.raises(MaskLayoutError):
        HitMask(0, 0, 13, 1, bits)


def test_exactly_ninety_percent_sets_a_parent_and_the_tip_still_wins():
    child = strip(0, 100)
    almost = Geometry({1: strip(11, 101), 4: child})
    threshold = Geometry({1: strip(10, 101), 4: child})
    assert (almost.overlap(4, 1), almost.parents[4]) == (89, None), "89% holds too little"
    assert (threshold.overlap(1, 4), threshold.parents[4]) == (90, 1), "90% is enough"
    assert threshold.winners == (1, 4), "the protruding tip belongs to the child alone"
    assert threshold.stack(10, 0) == (1, 4)
    assert threshold.stack(9, 0) == (4,)


def test_equal_support_uses_the_lower_id_without_parenting_either_copy():
    same = strip(9, 17)
    geo = Geometry({8: same, 2: same, 6: strip(13, 4)})
    assert geo.order == (2, 8, 6)
    assert geo.winners == (2,), "the copy never comes first at any pixel"
    assert dict(geo.parents) == {2: None, 8: None, 6: 2}


def test_two_wholes_can_cover_a_straddler_without_parenting_it():
    geo = Geometry({1: strip(0, 10, 2), 2: strip(10, 10, 2), 3: strip(5, 10)})
    assert geo.overlap(1, 2) == 0, "the touching edges share no pixel"
    assert geo.overlap(1, 3) == geo.overlap(3, 2) == 5
    assert geo.parents[3] is None, "neither whole holds 90% of it"
    assert geo.winners == (1, 2), "every straddler pixel has a larger object"


def test_a_changed_mask_adopts_an_unchanged_child():
    child = strip(8, 2)
    before = Geometry({1: strip(0, 8), 2: child})
    after = Geometry({1: strip(0, 10), 2: child})
    assert before.parents[2] is None
    assert after.parents[2] == 1, "the grown mask holds all of the child now"
