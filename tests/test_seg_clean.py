"""Specks and pinholes taken out of SAM's low-res logits before they're scaled up."""
import enum

import numpy as np
import pytest
from PIL import Image

import samstandin
import segmentation as seg

ON, OFF = 8.0, -8.0
# 256x192: the logits of a 4:3 image, where 0.05% of the image is 24.6 px.
SHAPE = (192, 256)


def object_with_flaws():
    """A 110x140 object with a 4x4 pinhole and a 40x40 hole, and 2x2 specks around it."""
    low = np.full(SHAPE, OFF, np.float32)
    low[40:150, 60:200] = ON
    low[90:94, 120:124] = OFF              # pinhole: 16 px, under 0.05% of the image
    low[60:100, 70:110] = OFF              # a real hole: 1,600 px
    for y, x in [(5, 5), (10, 230), (170, 30), (180, 240), (30, 120)]:
        low[y:y + 2, x:x + 2] = ON         # specks: 4 px each
    return low


def test_specks_around_the_object_are_dropped():
    out = seg.clean_logits(object_with_flaws())
    assert not (out[0:30] > 0).any(), "no speck above the object survives"
    assert not (out[160:] > 0).any(), "nor below it"
    assert (out[45, 65] > 0), "the object itself stays"


def test_pinholes_are_filled_and_real_holes_kept():
    out = seg.clean_logits(object_with_flaws())
    assert out[92, 122] > 0, "a 16 px pinhole is filled"
    assert out[80, 90] < 0, "a 1,600 px hole is part of the shape"
    assert out[0, 0] < 0, "the outside, which reaches the edge, is no hole"


def test_a_click_keeps_its_small_part():
    out = seg.clean_logits(object_with_flaws(), keep=[(31, 171)])    # on the speck at x 30, y 170
    assert (out[170:172, 30:32] > 0).all(), "the part a click keeps stays, though it's 4 px"
    assert not (out[180:182, 240:242] > 0).any(), "the specks nobody clicked still go"


def test_a_hole_a_click_cut_stays():
    low = object_with_flaws()
    out = seg.clean_logits(low, cut=[(122, 92)])        # in the 16 px pinhole
    assert out[92, 122] < 0, "the hole the user cut out isn't filled back"


def test_a_wrong_mask_doesnt_swallow_what_it_left_out():
    """A click on grass came back as everything but scattered patches of a dog.

    Each 6x6 patch (36 px) is under 2% of that mask, but over 0.05% of the
    image: the patches stay holes.
    """
    low = np.full(SHAPE, ON, np.float32)
    for y in range(60, 140, 12):
        for x in range(80, 180, 12):
            low[y:y + 6, x:x + 6] = OFF
    out = seg.clean_logits(low)
    assert out[63, 83] < 0, "a patch of the subject stays out of the grass's mask"


def test_a_part_wholly_outside_the_box_goes():
    low = object_with_flaws()
    low[160:190, 210:250] = ON                          # 1,200 px, all outside the box
    out = seg.clean_logits(low, box=(55, 35, 205, 155))
    assert not (out[160:190, 210:250] > 0).any(), "a big part outside the box goes"
    assert out[100, 150] > 0, "the boxed object stays"


def test_a_part_crossing_the_box_edge_stays():
    low = object_with_flaws()
    low[150:180, 100:140] = ON                          # joins the object below its box
    low[150:152, 100:140] = OFF                         # cut off from it, crossing the edge
    out = seg.clean_logits(low, box=(55, 35, 205, 160))
    assert out[170, 120] > 0, "a part that reaches into the box stays"


def test_a_clicked_part_outside_the_box_stays():
    low = object_with_flaws()
    low[160:190, 210:250] = ON
    out = seg.clean_logits(low, keep=[(230, 175)], box=(55, 35, 205, 155))
    assert out[175, 230] > 0, "a click keeps a part the box left out"


def test_a_decode_keeps_a_clicked_part_apart_from_the_box():
    """The box finds the object; a click far from it adds a small part of its own."""
    session, _ = samstandin.session()
    session.encode(Image.new("RGB", (400, 300)))
    with_click = session.full_mask(session.decode([(380, 280)], [1], box=(100, 50, 300, 250)))
    assert with_click[150, 200], "the box's object is there"
    assert with_click[280, 380], \
        "and so is the clicked part: 64 low-res px, under 2% of the object, kept for the click"


def flawed_prior(session):
    """A starting mask: a 200x150 object and an 8 px speck, which the stand-in decodes as is."""
    alpha = np.zeros((300, 400), np.uint8)
    alpha[50:200, 100:300] = 255
    alpha[10:18, 370:378] = 255
    return session.prior_from_mask(alpha)


class Speck(enum.Enum):
    DROPPED = "dropped"
    KEPT = "kept"


@pytest.mark.parametrize("clean, speck", [
    # The default: the speck goes.
    pytest.param(seg.Cleanup.ON, Speck.DROPPED, id="on"),
    # The setting off: what SAM found stays, speck and all.
    pytest.param(seg.Cleanup.OFF, Speck.KEPT, id="off"),
])
def test_a_decodes_cleanup_follows_the_setting(clean, speck):
    session, _ = samstandin.session()
    session.encode(Image.new("RGB", (400, 300)))
    mask = session.full_mask(session.decode(prior=flawed_prior(session), clean=clean))
    assert (Speck.KEPT if mask[14, 374] else Speck.DROPPED) is speck
    assert mask[120, 200], "the object stays either way"


def test_a_scan_with_cleanup_off_keeps_each_objects_specks():
    session, _ = samstandin.session()
    session.encode(Image.new("RGB", (400, 300)))
    prior = flawed_prior(session)
    session.backend.decode = lambda coords, labels, _prior=None: (
        np.repeat(prior, len(coords), axis=0), np.full((len(coords), 1), 0.95, np.float32))
    masks = session.everything(points_per_side=1, clean=seg.Cleanup.OFF)
    assert masks and masks[0][14, 374], "the scan's object keeps its speck"


def diagonal(low, x, y, length, value):
    """A strand one cell wide from (x, y), down and to the right, touching corner to corner."""
    for i in range(length):
        low[y + i, x + i] = value


def test_a_diagonal_strand_stays_with_the_object_it_leaves():
    """A cable or a strap one cell wide: 4-connected, each cell was a speck of its own."""
    low = np.full(SHAPE, OFF, np.float32)
    low[40:110, 60:160] = ON
    diagonal(low, 160, 110, 29, ON)        # from the body's bottom-right corner, diagonally
    out = seg.clean_logits(low)
    assert all(out[110 + i, 160 + i] > 0 for i in range(29)), "all 29 cells of the strand stay"


class Crack(enum.Enum):
    """How a crack one cell wide runs from an opening to the outside."""

    STRAIGHT = "straight"      # cell after cell side by side
    DIAGONAL = "diagonal"      # cell after cell corner to corner


class Opening(enum.Enum):
    """What the cleanup leaves of the opening."""

    OPEN = "open"
    FILLED = "filled"


@pytest.mark.parametrize("crack, opening", [
    # Joined side by side, the opening reaches the outside: it stays open.
    pytest.param(Crack.STRAIGHT, Opening.OPEN, id="straight"),
    # Joined only at corners, scaling up closes each corner the object
    # outweighs: the opening is a pinhole. SAM's unsure checker is this,
    # and kept open it was dots of see-through all over the object.
    pytest.param(Crack.DIAGONAL, Opening.FILLED, id="diagonal"),
])
def test_an_opening_is_open_only_when_joined_to_the_outside_side_by_side(crack, opening):
    low = np.full(SHAPE, OFF, np.float32)
    low[40:110, 60:160] = ON
    low[60:64, 100:104] = OFF              # a 16-cell opening, under the pinhole floor
    if crack is Crack.STRAIGHT:
        low[64:110, 101] = OFF             # down from its bottom edge to the body's
    else:
        diagonal(low, 104, 64, 46, OFF)    # from its corner to the body's edge
    out = seg.clean_logits(low)
    assert (Opening.OPEN if out[62, 102] < 0 else Opening.FILLED) is opening, \
        "an opening is the outside only where the scaled-up mask keeps it joined to it"
