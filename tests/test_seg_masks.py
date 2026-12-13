"""Segment's mask helpers give what they gave before they were made fast.

Each is checked against the plain way of doing the same, which each test
names. The masks are the shapes that trip such helpers up: parts touching
only diagonally, holes, parts at the edges.
"""
import sys

import numpy as np
import pytest
from PIL import Image, ImageFilter

import segmentation as seg
from workerpipe import TESTDATA

sys.path.insert(0, str(TESTDATA))
from flood_fill_label import flood_fill_label  # noqa: E402


def two_islands_and_a_hole():
    """Two separate squares, the right one with a hole: two outlines and a hole's."""
    mask = np.zeros((60, 90), bool)
    mask[10:30, 5:25] = True
    mask[15:50, 40:80] = True
    mask[25:35, 50:65] = False
    return mask


def diagonal_touch():
    """Two squares that meet at one corner: one part with 8 neighbours, two with 4."""
    mask = np.zeros((20, 20), bool)
    mask[2:8, 2:8] = True
    mask[8:14, 8:14] = True
    return mask


def at_the_edges():
    """Parts in two corners and a full-height column: runs that start and end the rows."""
    mask = np.zeros((40, 50), bool)
    mask[0:6, 0:9] = True
    mask[34:, 41:] = True
    mask[:, 25] = True
    return mask


def speckled():
    """A seeded random mask: hundreds of parts and holes, every kind of run."""
    return np.random.default_rng(11).random((83, 59)) < 0.45


MASKS = pytest.mark.parametrize("make", [
    two_islands_and_a_hole,
    diagonal_touch,
    at_the_edges,
    speckled,
    # Part order follows the view's rows, not the backing array's storage.
    lambda: speckled().T,
    lambda: speckled()[::-1, ::-1],
    # The odd ones out: nothing set, and everything set.
    lambda: np.zeros((9, 9), bool),
    lambda: np.ones((9, 9), bool),
], ids=["two islands and a hole", "diagonal touch", "at the edges", "speckled",
        "transposed", "reversed", "empty", "full"])


@MASKS
@pytest.mark.parametrize("connectivity", [8, 4], ids=["8-connected", "4-connected"])
def test_labels_match_the_flood_fill(make, connectivity):
    mask = make()
    labels, count = seg._label(mask, connectivity)
    expected, expected_count = flood_fill_label(mask, connectivity)
    assert count == expected_count, "as many parts as the flood fill finds"
    assert np.array_equal(labels, expected), \
        "each part is numbered by its first pixel in row-major order, as the flood fill does"


@MASKS
def test_the_background_labels_match_the_flood_fill(make):
    """contour labels the background too, 4-connected, to find the holes."""
    mask = ~make()
    labels, count = seg._label(mask, 4)
    expected, expected_count = flood_fill_label(mask, 4)
    assert (count, labels.tolist()) == (expected_count, expected.tolist()), \
        "the background's parts are numbered as the flood fill numbers them"


@pytest.mark.parametrize("make", [two_islands_and_a_hole, speckled],
                         ids=["two islands and a hole", "speckled"])
def test_outlines_come_out_as_with_the_flood_fill(make, monkeypatch):
    """The window draws them in this order: the same polygons, in the same order."""
    mask = make()
    fast = seg.contour(mask)
    monkeypatch.setattr(seg, "_label", flood_fill_label)
    assert fast == seg.contour(mask), "every outline and hole, point for point, in order"


def test_resizing_a_transposed_mask_keeps_the_part_and_hole_outlines_in_order():
    mask = two_islands_and_a_hole()
    enlarged = np.repeat(np.repeat(mask, 2, axis=0), 2, axis=1).T
    expected = seg.contour(mask.T, epsilon=1, min_area=10)
    scaled = [[[x * 2, y * 2] for x, y in polygon] for polygon in expected]
    actual = seg.contour(enlarged, epsilon=2, min_area=40, max_dim=max(mask.shape))
    assert actual == scaled, "scaling up preserves every outline"


def test_an_island_and_a_hole_each_get_an_outline():
    polys = seg.contour(two_islands_and_a_hole(), min_area=10)
    assert len(polys) == 3, "the two islands' outlines and the hole's"


@pytest.mark.parametrize("feather", [0.8, 2, 5],
                         ids=["the feather every caller uses", "wider", "widest"])
@MASKS
def test_a_soft_mask_is_the_whole_image_blurred(make, feather, tmp_path):
    """Only the object's box is blurred; the PNG must be the same file."""
    mask = make()
    fast, full = tmp_path / "fast.png", tmp_path / "full.png"
    seg._save_soft(mask, str(fast), feather)
    Image.fromarray(np.where(mask, 255, 0).astype(np.uint8), "L").filter(
        ImageFilter.GaussianBlur(feather)).save(full)
    assert fast.read_bytes() == full.read_bytes(), \
        "the blur reaches no further than the pad around the box"


@MASKS
def test_a_box_is_where_the_set_pixels_are(make):
    mask = make()
    ys, xs = np.where(mask)
    expected = ((0, 0, 0, 0) if xs.size == 0 else
                (xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))
    assert seg._bbox(mask) == tuple(int(v) for v in expected), \
        "x, y, width and height of the set pixels; zeros when none are"


@pytest.mark.parametrize("make", [
    two_islands_and_a_hole,
    diagonal_touch,
    at_the_edges,
    speckled,
    # The odd one out: every pixel set, so the box is the whole mask.
    lambda: np.ones((9, 9), bool),
], ids=["two islands and a hole", "diagonal touch", "at the edges", "speckled", "full"])
def test_an_objects_centre_is_the_mean_of_its_pixels(make):
    """An object's colour comes from its centre: off by one ulp, it could change colour."""
    layer = seg.Layer.of(make())
    ys, xs = np.nonzero(layer.crop)
    expected = (layer.x + float(xs.mean()), layer.y + float(ys.mean()))
    assert seg._centre(layer) == expected, "the same floats as np.nonzero's mean, exactly"
