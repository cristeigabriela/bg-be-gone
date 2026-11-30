"""Mask pixels without NumPy: textures, cut arithmetic, the brush, and PNGs for the worker."""
import struct
import zlib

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
