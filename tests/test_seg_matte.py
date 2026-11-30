"""Alpha matting of a SAM mask's edge, held to a band around it.

A stand-in solver says what the matting would, so the tests can check what
survives of it; one test runs pymatting itself on a soft edge.
"""
import numpy as np
import pytest
from PIL import Image, ImageFilter

import segmentation as seg

SIZE = (200, 160)


def square(top, left, side):
    mask = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    mask[top:top + side, left:left + side] = 255
    return mask


def says(value):
    """A solver that answers `value` everywhere, and counts its calls."""
    def solve(image, trimap):
        solve.calls += 1
        return np.full(trimap.shape, value)
    solve.calls = 0
    return solve


def test_only_the_band_around_sams_edge_changes():
    # An 80 px object: the band is 2 px (1.5%, at least 2) each side of its edge.
    out = seg.refine_matte(Image.new("RGB", SIZE), square(40, 60, 80), says(0.3))
    assert out[80, 100] == 255, "deep inside stays kept, though the matting said 0.3"
    assert out[40 - 10, 100] == 0, "outside the band stays cut, though it said 0.3"
    assert abs(int(out[40, 100]) - 0.3 * 255) <= 1, "SAM's own edge takes the matting's answer"


def test_matting_that_wants_more_cant_add_far_away_pixels():
    out = seg.refine_matte(Image.new("RGB", SIZE), square(40, 60, 80), says(1.0))
    assert not out[:30].any(), "nothing past the band is added"


def test_an_object_on_the_images_edge_lands_in_place():
    """The crop stops at the image's edges, and its matte goes back where it was."""
    out = seg.refine_matte(Image.new("RGB", SIZE), square(0, 150, 50), says(0.5))
    assert out[20, 175] == 255, "the object's middle is in place"
    assert abs(int(out[20, 150]) - 0.5 * 255) <= 1, "its left edge took the matting's answer"
    assert out[0, 175] == 255, "its top, cut by the image's edge, isn't eaten into"


def test_an_empty_mask_runs_no_matting():
    solve = says(1.0)
    out = seg.refine_matte(Image.new("RGB", SIZE), np.zeros((SIZE[1], SIZE[0]), np.uint8), solve)
    assert not out.any() and solve.calls == 0, "nothing to matte, nothing solved"


@pytest.mark.parametrize("mask", [
    # A 3 px stripe: the 2 px band leaves no part sure to be kept.
    pytest.param(np.pad(np.full((80, 3), 255, np.uint8), ((40, 40), (100, 97))), id="thin-stripe"),
    # The whole frame: nothing sure to be cut.
    pytest.param(np.full((SIZE[1], SIZE[0]), 255, np.uint8), id="full-frame"),
])
def test_a_mask_with_nothing_sure_on_one_side_stays_as_it_was(mask):
    solve = says(0.5)
    out = seg.refine_matte(Image.new("RGB", SIZE), mask, solve)
    assert solve.calls == 0, "the solver can't run without both kept and cut samples"
    assert np.array_equal(out, mask), "the mask comes back as SAM had it"


@pytest.fixture
def wire(tmp_path):
    """A one-pixel diagonal 40 px long, as SAM might find a cable: (hard mask, its feather)."""
    hard = np.zeros((SIZE[1], SIZE[0]), bool)
    for i in range(40):
        hard[60 + i, 80 + i] = True
    path = str(tmp_path / "wire.png")
    seg.save_mask(hard, path)
    feathered = np.asarray(Image.open(path).convert("L"))
    assert feathered.max() < 128, "the case: the feather leaves the whole wire under half"
    return hard, feathered


def test_a_wire_the_feather_leaves_under_half_mattes_to_its_feather(wire):
    """SAM quality #9: the thresholded feather was empty, and so was its matte."""
    _, feathered = wire
    out = seg.refine_matte(Image.new("RGB", SIZE), feathered, says(0.5))
    assert np.array_equal(out, feathered), "nothing to learn from: it stays as SAM had it"


def test_matting_sams_hard_wire_keeps_its_feather(wire):
    """The redesigned page mattes SAM's hard mask, which a one-pixel wire is still in."""
    hard, feathered = wire
    solve = says(0.5)
    out = seg.matte_edge(Image.new("RGB", SIZE), hard, feathered, solve)
    assert solve.calls == 0 and np.array_equal(out, feathered), (
        "a wire thinner than the band has no sure inside, so its feather is its matte")


def test_a_soft_edge_comes_out_soft():
    """A white square on black, its edge blurred over 8 px; SAM cut it hard."""
    pytest.importorskip("pymatting")
    picture = Image.fromarray(square(40, 60, 80)).filter(ImageFilter.BoxBlur(4)).convert("RGB")
    out = seg.refine_matte(picture, square(40, 60, 80))
    edge = out[40 - 2:40 + 2, 100]
    assert ((edge > 20) & (edge < 235)).any(), "the blurred edge's alpha is in between"
    assert out[80, 100] == 255 and out[5, 5] == 0, "inside and far outside stay as SAM had them"
