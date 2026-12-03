"""Mask pixels without NumPy: textures, cut arithmetic, the brush, and PNGs for the worker."""
import struct
import zlib

import pytest

import segment_paint as paint
from segment_document import Alpha
from segment_geometry import HitMask
from segscene import soft, strip


def test_expand_reads_a_non_byte_aligned_crop():
    mask = HitMask.from_rows(3, 0, [[True, False] * 5 + [True], [False] * 11])
    assert paint.expand(mask) == bytes([255, 0] * 5 + [255] + [0] * 11)


def test_cut_pixels_by_row_operations():
    base, cutter = strip(0, 10), strip(6, 8)
    assert paint.intersect(base, cutter) == strip(6, 4)
    assert paint.subtract(base, cutter) == strip(0, 6)
    assert paint.union([strip(0, 2), strip(5, 1)]).area == 3


def test_paint_out_clears_hard_and_soft_pixels():
    mask = strip(0, 10)
    alpha = Alpha(0, 0, 10, 1, bytes([200] * 10))
    stroke = paint.Stroke(paint.PaintSign.OUT, 0.5, ((4.5, 0.5),))
    hard, soft = paint.paint(mask, alpha, [stroke], 32, 1)
    assert hard.area == 9 and not hard.covers(4, 0)
    assert soft.at(4, 0) == 0 and soft.at(3, 0) == 200


def test_a_dragged_stroke_leaves_no_gaps():
    stroke = paint.Stroke(paint.PaintSign.IN, 1.0, ((0.5, 0.5), (30.5, 0.5)))
    assert paint.stroke_mask(stroke, 32, 1).area == 32


def test_gray_png_is_a_valid_8_bit_grayscale_png():
    data = paint.gray_png(bytes([0, 255, 128, 7]), 2, 2)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height, depth, colour = struct.unpack(">IIBB", data[16:26])
    assert (width, height, depth, colour) == (2, 2, 8, 0)
    idat = data.index(b"IDAT")
    length = struct.unpack(">I", data[idat - 4:idat])[0]
    assert zlib.decompress(data[idat + 4:idat + 4 + length]) == b"\0\0\xff\0\x80\x07"


def test_full_alpha_places_a_crop_in_the_frame():
    assert paint.full_alpha(strip(2, 2), None, 6, 1) == bytes([0, 0, 255, 255, 0, 0])


def test_a_hard_cut_clears_only_its_pixels():
    pixels = bytes([10, 20, 30, 40, 50, 60])
    assert paint.clear(pixels, 3, HitMask.from_rows(1, 0, [[True], [True]])) == \
        bytes([10, 0, 30, 40, 0, 60])
    assert paint.frame(3, 2).area == 6

@pytest.mark.parametrize("level, expected", [
    # Halved: source pixels 4 and 5 are pooled pixel 2, 9 is 4.
    pytest.param(1, {(2, 0), (4, 0)}, id="halved"),
    # Quartered: 4 and 5 are pixel 1, 9 is 2; rows 0-3 are one row.
    pytest.param(2, {(1, 0), (2, 0)}, id="quartered"),
])
def test_a_pooled_pixel_is_set_where_any_source_pixel_under_it_is(level, expected):
    mask = HitMask.from_rows(4, 1, [[True, True, False, False, False, True]])
    small = paint.pooled(mask, level)
    covered = {(x, y) for y in range(small.y, small.y + small.height)
               for x in range(small.x, small.x + small.width) if small.covers(x, y)}
    assert covered == expected, "pooling must keep every pixel, at its place on the coarse grid"


def _signed_area(loop):
    return sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(loop, loop[1:] + loop[:1])) / 2


def test_contours_trace_the_outer_edge_and_the_hole_through_corners_only():
    ring = HitMask.from_rows(2, 3, [[True] * 3, [True, False, True], [True] * 3])
    outer, hole = sorted(paint.contours(ring), key=_signed_area, reverse=True)
    assert outer == [(2, 3), (5, 3), (5, 6), (2, 6)], "a square's outline is its four corners"
    assert sorted(hole) == [(3, 4), (3, 5), (4, 4), (4, 5)], "the hole is the middle pixel"
    assert _signed_area(outer) + _signed_area(hole) == ring.area, \
        "outlines run with the mask on one side, so the hole's area counts against the outer"


def test_contours_enclose_exactly_the_mask_area_of_a_ragged_blob():
    rows = [[(x - 9) ** 2 + (y - 7) ** 2 < 40 and (x + y) % 7 != 0 for x in range(19)]
            for y in range(15)]
    blob = HitMask.from_rows(5, 2, rows)
    assert sum(_signed_area(loop) for loop in paint.contours(blob)) == blob.area, \
        "every set pixel is inside exactly one outline, holes subtracted"

def coverage_of(stroke_coverage):
    """segment_paint.Coverage that answers one stroke's coverage, as the binding's Snaps does."""
    def coverage(stroke):
        return stroke_coverage.get(stroke)
    return coverage


# A stroke over x = 2 to 7 of a 10 pixel strip, its coverage worked out as: painted fully,
# then the side of a strand (partial), then the strand itself (left alone).
FOLLOWING = paint.Stroke(paint.PaintSign.IN, 3.0, ((4.5, 0.5),))
FOLLOWING_COVERAGE = soft(2, [255, 255, 255, 128, 64, 0])


def test_paint_in_with_coverage_takes_the_max_of_the_edge_and_the_coverage():
    mask, alpha = strip(0, 3), soft(0, [255, 255, 200])
    hard, painted = paint.paint(mask, alpha, [FOLLOWING], 10, 1,
                                coverage_of({FOLLOWING: FOLLOWING_COVERAGE}))
    assert [painted.at(x, 0) for x in range(9)] == [255, 255, 255, 255, 255, 128, 64, 0, 0], (
        "a pixel takes the larger of its own alpha and the stroke's")
    assert [hard.covers(x, 0) for x in range(8)] == [True] * 6 + [False] * 2, (
        "the hard mask gains the pixels the stroke covers by half or more")


def test_paint_out_with_coverage_multiplies_and_keeps_what_it_left_out():
    sign_out = paint.Stroke(paint.PaintSign.OUT, 3.0, ((4.5, 0.5),))
    mask, alpha = strip(0, 10), soft(0, [200] * 10)
    hard, painted = paint.paint(mask, alpha, [sign_out], 10, 1,
                                coverage_of({sign_out: FOLLOWING_COVERAGE}))
    assert [painted.at(x, 0) for x in range(10)] == [200, 200, 0, 0, 0, 100, 150, 200, 200, 200], (
        "a cut's arithmetic: alpha x (255 - coverage) / 255, rounded; a strand left at 0 stays")
    assert not hard.covers(5, 0) and hard.covers(6, 0), (
        "the hard mask loses only the pixels the stroke covers by half or more")


def test_a_stroke_with_coverage_changes_nothing_outside_its_coverage():
    mask, alpha = strip(0, 10), soft(0, [10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    hard, painted = paint.paint(mask, alpha, [FOLLOWING], 10, 1,
                                coverage_of({FOLLOWING: FOLLOWING_COVERAGE}))
    untouched = [0, 1, 7, 8, 9]
    assert [painted.at(x, 0) for x in untouched] == [alpha.at(x, 0) for x in untouched]
    assert all(hard.covers(x, 0) for x in untouched)


def test_an_exact_stroke_paints_its_disc_whatever_coverage_there_is():
    exact = paint.Stroke(paint.PaintSign.IN, 3.0, ((4.5, 0.5),), paint.Edge.EXACT)
    hard, painted = paint.paint(paint.EMPTY, None, [exact], 10, 1,
                                coverage_of({exact: FOLLOWING_COVERAGE}))
    assert painted is None and hard == paint.stroke_mask(exact, 10, 1), (
        "the disc's every pixel, fully: the coverage isn't read")


def test_a_stroke_waiting_for_its_coverage_paints_its_disc():
    hard, _ = paint.paint(paint.EMPTY, None, [FOLLOWING], 10, 1)
    assert hard == paint.stroke_mask(FOLLOWING, 10, 1)


def pixels(mask: HitMask) -> list[int]:
    return [x for x in range(10) if mask.covers(x, 0)]


def test_a_following_stroke_decides_only_what_its_coverage_takes_whole():
    decided = paint.intent([FOLLOWING], 10, 1, coverage_of({FOLLOWING: FOLLOWING_COVERAGE}))
    assert pixels(decided.inside) == [2, 3, 4], "only the coverage's 255s: the rest blends"
    assert pixels(decided.footprint) == pixels(paint.stroke_mask(FOLLOWING, 10, 1)), (
        "the footprint is the whole disc")
    assert decided.outside == paint.EMPTY


def test_a_later_stroke_decides_over_an_earlier_one():
    first_in = paint.Stroke(paint.PaintSign.IN, 2.0, ((3.5, 0.5),), paint.Edge.EXACT)
    then_out = paint.Stroke(paint.PaintSign.OUT, 0.5, ((3.5, 0.5),), paint.Edge.EXACT)
    decided = paint.intent([first_in, then_out], 10, 1)
    assert pixels(decided.outside) == [3], "the paint-out came last there"
    assert pixels(decided.inside) == [1, 2, 4, 5], "the paint-in keeps the rest of its disc"
