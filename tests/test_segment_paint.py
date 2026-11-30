"""Mask pixels without NumPy: textures, cut arithmetic, the brush, and PNGs for the worker."""
import struct
import zlib

import segment_paint as paint
from segment_document import Alpha
from segment_geometry import HitMask
from segscene import strip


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
