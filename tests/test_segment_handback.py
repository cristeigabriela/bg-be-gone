"""A refined Result handed back to its rows, then recomposed: it must give the refine back.

Each case is a document Segment can make, with SAM-like feathered edges. A
stand-in for ViTMatte's answer moves every undecided pixel of Result by a
smooth, made-up amount. The rows' shares (segment_handback), recomposed
through the recipe, must match it within one level, as the committee's
runs on the sweater did.
"""
from __future__ import annotations

from enum import Enum
from pathlib import Path

import numpy as np
import pytest

from edge_refine import window_count
from segment_document import WHOLE_PHOTO, Alpha, Document, Eye, Override, Row
from segment_geometry import HitMask
from segment_handback import hand_back, recomposed
from segment_recipe import AssetStore, compile_recipe
from segment_render import Crops, render_alpha

SIZE = 96
REACH = 4
"""The band's reach (px) in these cases: Result's undecided pixels lie this near an edge."""
WHOLE = (0, 0, SIZE, SIZE)


def mask_of(pixels: np.ndarray) -> HitMask:
    """A bool array as a hard mask over the photo."""
    return HitMask.from_rows(0, 0, pixels.tolist())


def feathered(pixels: np.ndarray) -> Alpha:
    """A hard shape with a SAM-like soft edge: a 3 x 3 box blur of it, twice."""
    values = pixels.astype(np.float64)
    for _ in range(2):
        padded = np.pad(values, 1)
        values = sum(padded[dy:dy + SIZE, dx:dx + SIZE] for dy in range(3) for dx in range(3)) / 9
    return Alpha(0, 0, SIZE, SIZE, np.rint(values * 255).astype(np.uint8).tobytes())


def rect(left: int, top: int, right: int, bottom: int) -> np.ndarray:
    out = np.zeros((SIZE, SIZE), bool)
    out[top:bottom, left:right] = True
    return out


def row(ident: int, pixels: np.ndarray, eye: Eye = Eye.OFF) -> Row:
    return Row(ident, str(ident), mask_of(pixels), eye, alpha=feathered(pixels))


SQUARE, HOLE, SLOT, LEFT, RIGHT, GROUP, INNER, THIRD = 1, 2, 3, 4, 5, 6, 7, 8
HOLE_CUT, SLOT_CUT = 20, 21


class Case(Enum):
    ONE_CUTTER = "one cutter"
    TWO_CUTTERS = "two overlapping cutters"
    GROUP_OVERRIDE = "group with an edit"
    NESTED = "nested"
    TOUCHING = "touching"
    CUTTERS_AND_OVERRIDE = "cutters and an edit"
    THREE_AT_ONE_PIXEL = "three at one seam pixel"
    CUT_FROM_WHOLE_PHOTO = "cut from Whole photo"


def group_of_halves(document: Document, eye: Eye = Eye.ON) -> None:
    """Two halves of a square, kept as one group, with an edit along its left edge."""
    document.add(row(LEFT, rect(20, 20, 48, 76), Eye.ON))
    document.add(row(RIGHT, rect(48, 20, 76, 76), Eye.ON))
    document.combine(GROUP, "Group", (LEFT, RIGHT))
    before = document.coverage(GROUP)
    painted = rect(20, 20, 76, 76) & ~rect(18, 40, 24, 56)    # a notch in its left edge
    document.override(GROUP, Override.between(document.hard(GROUP), before,
                                              mask_of(painted), feathered(painted)))


def scene(case: Case) -> Document:
    document = Document(SIZE, SIZE)
    if case in (Case.ONE_CUTTER, Case.TWO_CUTTERS):
        document.add(row(SQUARE, rect(16, 16, 80, 80), Eye.ON))
        document.add(row(HOLE, rect(36, 36, 60, 60)))
        document.add_cut(HOLE_CUT, SQUARE, HOLE)
        if case is Case.TWO_CUTTERS:
            document.add(row(SLOT, rect(50, 30, 70, 50)))
            document.add_cut(SLOT_CUT, SQUARE, SLOT)
    elif case is Case.GROUP_OVERRIDE:
        group_of_halves(document)
    elif case is Case.CUTTERS_AND_OVERRIDE:
        group_of_halves(document)
        document.add(row(HOLE, rect(36, 36, 56, 60)))
        document.add(row(SLOT, rect(50, 30, 66, 50)))
        document.add_cut(HOLE_CUT, GROUP, HOLE)
        document.add_cut(SLOT_CUT, GROUP, SLOT)
    elif case is Case.NESTED:
        document.add(row(SQUARE, rect(16, 16, 80, 80), Eye.ON))
        document.add(row(INNER, rect(30, 30, 60, 60), Eye.ON))
    elif case is Case.TOUCHING:
        document.add(row(LEFT, rect(16, 20, 48, 76), Eye.ON))
        document.add(row(RIGHT, rect(48, 30, 80, 66), Eye.ON))
    elif case is Case.THREE_AT_ONE_PIXEL:
        ys, xs = np.mgrid[0:SIZE, 0:SIZE]
        angle = np.degrees(np.arctan2(ys - 48, xs - 48)) % 360
        disc = (ys - 48) ** 2 + (xs - 48) ** 2 < 30 ** 2
        for ident, sector in ((LEFT, angle < 120), (RIGHT, (angle >= 120) & (angle < 240)),
                              (THIRD, angle >= 240)):
            document.add(row(ident, disc & sector, Eye.ON))
    elif case is Case.CUT_FROM_WHOLE_PHOTO:
        document.set_eye(WHOLE_PHOTO, Eye.ON)
        document.add(row(HOLE, rect(30, 30, 66, 66)))
        document.add_cut(HOLE_CUT, WHOLE_PHOTO, HOLE)
    return document


def solved_from(result: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A stand-in refine of ``result``: its band, and a coverage that moves every band
    pixel by a smooth amount, definite elsewhere."""
    hard = result >= 128
    unknown = (window_count(hard, REACH - 1) > 0) & (window_count(~hard, REACH - 1) > 0)
    ys, xs = np.mgrid[0:SIZE, 0:SIZE]
    wave = 50 * np.sin(xs / 7.0) * np.cos(ys / 5.0)
    solved = np.where(hard, 255, 0).astype(np.float64)
    solved[unknown] = np.clip(result[unknown] + wave[unknown], 0, 255)
    return np.rint(solved).astype(np.uint8), unknown


@pytest.mark.parametrize("case", list(Case), ids=[case.name.lower() for case in Case])
def test_the_shares_recompose_to_the_refined_result(tmp_path: Path, case: Case):
    """The bar the committee set: recomposed matches solved within 1, everywhere."""
    recipe = compile_recipe(scene(case), AssetStore(tmp_path))
    crops = Crops()
    solved, unknown = solved_from(render_alpha(recipe, crops))
    shares = hand_back(recipe, crops, WHOLE, solved, unknown, REACH)
    composed = recomposed(recipe, crops, WHOLE, shares)
    miss = np.abs(composed.astype(int) - solved.astype(int))
    assert miss.max() <= 1, (
        f"{int((miss > 1).sum())} px recompose more than 1 from the refine, at most "
        f"{int(miss.max())}, first at {np.argwhere(miss > 1)[:3].tolist()}")
