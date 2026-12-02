"""Edge quality's band and its haze fallback, without the model.

The opening rule keeps the band beside a narrow opening (a crack between
two objects, a cut) as narrow as the opening, and leaves it whole
elsewhere. Single's band is narrow where the model was sure. After the
tiles, the haze fallback takes the model's own edge back where ViTMatte
answered a smooth haze, and the colors keep the photo's own where the
edge is fully kept.
"""

from __future__ import annotations

import threading
from enum import Enum

import numpy as np
import pytest

import edge_refine
from edge_refine import KEPT, UNKNOWN, BandShape, Constraints, RefineCanceled
from test_edge_refine import STRANDS_LOW, Strands, Tiles, squares

# ---------- the opening rule ----------
BAND = 40
ROW = 150  # a row through both objects' middles


class Crack(Enum):
    """A 6 px opening between two kept objects, over cols 347-352."""

    CLEAR = "clear"
    SAM_SOFT = "sam soft"
    CUT_CREASE = "cut crease"


def cracked(crack: Crack) -> tuple[np.ndarray, Constraints, np.ndarray]:
    """Two objects side by side with ``crack`` between them; the constraints; and the same
    mask as one object, the crack filled, for the outer edges to compare with."""
    whole = np.zeros((300, 700), np.uint8)
    whole[50:250, 100:600] = 255
    soft = whole.copy()
    constraints = Constraints()
    if crack is Crack.CLEAR:
        soft[50:250, 347:353] = 0
    elif crack is Crack.SAM_SOFT:
        soft[50:250, 347:353] = [120, 60, 30, 30, 60, 120]
    else:
        soft[50:250, 347:353] = 200
        cut = np.zeros(soft.shape, bool)
        cut[50:250, 347:353] = True
        constraints = Constraints(cut=cut)
    return soft, constraints, whole


def undecided_depth(tri: np.ndarray, soft: np.ndarray, columns: slice) -> int:
    """How many solid pixels (soft at least UNSURE_HIGH) of ``ROW`` in ``columns`` are left
    to ViTMatte."""
    row = tri[ROW, columns] == UNKNOWN
    return int((row & (soft[ROW, columns] >= edge_refine.UNSURE_HIGH)).sum())


@pytest.mark.parametrize(
    "crack",
    list(Crack),
    ids=[
        # The trial's #1: a crack the mask left clear (0).
        "clear-crack",
        # The odd one out: SAM's own crack, soft at its sides, whose middle stays at 30
        # and never drops to 5. Its unsure sides are part of the opening.
        "sam-crack-whose-middle-stays-at-30",
        # A crease the mask kept at 200, cut by a stroke: the cut is the opening.
        "cut-over-a-crease",
    ],
)
def test_a_narrow_opening_keeps_the_band_beside_it_as_narrow_as_itself(crack):
    soft, constraints, whole = cracked(crack)
    tri = edge_refine.trimap(soft, band=BAND, constraints=constraints)
    # Each object's inner half: its outer edge's own band is past it.
    left = undecided_depth(tri, soft, slice(250, 347))
    right = undecided_depth(tri, soft, slice(353, 450))
    assert left <= 6 and right <= 6, (
        f"{crack.value}: ViTMatte decides {left} px left of the 6 px crack and {right} right "
        f"of it, of a {BAND} px band: it would eat into both objects"
    )
    alone = edge_refine.trimap(whole, band=BAND)
    assert np.array_equal(tri[:, :250], alone[:, :250]), "the left object's outer edge stays"
    assert np.array_equal(tri[:, 450:], alone[:, 450:]), "the right object's outer edge stays"


class Gap(Enum):
    """A gap beside a kept body that isn't a narrow opening."""

    HAIR = "hair"
    WIDE = "wide"
    CREASE = "crease"


def gapped(gap: Gap) -> np.ndarray:
    """A 500 px body over rows 100-299, with ``gap`` above it or across it at col 350."""
    soft = np.zeros((400, 700), np.uint8)
    soft[100:300, 100:600] = 255
    if gap is Gap.HAIR:
        # Strands 2 px wide at 160, 3 px of clear between them, over the body's top.
        for left in range(100, 600, 5):
            soft[60:100, left : left + 2] = 160
    elif gap is Gap.WIDE:
        soft[100:300, 320:380] = 0
    else:
        soft[100:300, 347:353] = 200
    return soft


@pytest.mark.parametrize(
    "gap, row, column",
    [(Gap.HAIR, None, 350), (Gap.WIDE, 200, None), (Gap.CREASE, 200, None)],
    ids=[
        # The clear gaps between strands of hair are part of the hair, with the strands
        # the model was unsure of: one wide region, not a crack.
        "clear-gaps-between-hair-strands",
        # 60 px apart, wider than the band: the trial's unchanged case.
        "a-gap-wider-than-the-band",
        # A crease the mask kept at 200: no gap in the mask, nothing cut.
        "a-crease-the-mask-kept",
    ],
)
def test_the_band_stays_whole_where_there_is_no_narrow_opening(gap, row, column):
    soft = gapped(gap)
    tri = edge_refine.trimap(soft, band=BAND)
    solid = (tri == UNKNOWN) & (soft >= edge_refine.UNSURE_HIGH)
    if column is not None:
        depth = int(solid[100:300, column].sum())
        where = f"below the strands at col {column}"
    else:
        depth = min(int(solid[row, 100:320].sum()), int(solid[row, 380:600].sum()))
        where = f"beside it on row {row}"
    assert depth >= BAND, (
        f"{gap.value}: the band reaches {depth} px into the body {where}, under its {BAND}: "
        "the opening rule took a gap that isn't a crack for one"
    )


# ---------- Single's band ----------
def test_single_s_band_is_narrow_where_the_model_was_sure_and_whole_where_unsure():
    # One object 1600 px wide: its own band is 24 px, the narrow one 6.
    soft = np.zeros((400, 2000), np.uint8)
    soft[100:300, 200:1800] = 255
    soft[100:300, 1805:1825] = 120  # haze the model was unsure of, 6-25 px out
    own = edge_refine.band_px(soft >= edge_refine.HARD, edge_refine.SINGLE_BAND)
    narrow = edge_refine.narrow_px(own)
    tri = edge_refine.trimap(soft, shape=BandShape.NARROW_SOFT)
    sure = int((tri[200, :1000] == UNKNOWN).sum())
    assert sure <= 2 * narrow + 2, (
        f"the sure left edge has {sure} px undecided: the narrow band is {narrow} each side"
    )
    # 9 px in from each edge: past the narrow band, within the whole one.
    assert tri[200, 209] == KEPT, "past the sure edge's narrow band, the mask's kept stands"
    assert tri[200, 1790] == UNKNOWN, f"the unsure haze keeps the whole {own} px band around it"


def test_single_s_band_leaves_a_nearly_sure_speck_deep_inside_a_solid_part_alone():
    # A drawing's white hair: solid, but for a 10 px square the model held at 240, 100 px
    # from any edge. A band island there let ViTMatte take the white fill for paper.
    soft = np.zeros((400, 2000), np.uint8)
    soft[100:300, 200:1800] = 255
    soft[195:205, 995:1005] = 240
    own = edge_refine.band_px(soft >= edge_refine.HARD, edge_refine.SINGLE_BAND)
    tri = edge_refine.trimap(soft, shape=BandShape.NARROW_SOFT)
    around = tri[195 - own : 205 + own, 995 - own : 1005 + own]
    undecided = int((around == UNKNOWN).sum())
    assert undecided == 0, (
        f"{undecided} px around the speck are left to ViTMatte: the model left nothing out "
        f"within the {own} px band of it, so it stays kept"
    )


def test_single_s_band_keeps_the_middle_of_a_thin_strand_beside_a_thick_part():
    # A strand of solid hair 10 px thick, 6 px below a mass 200 px thick: the mass lies
    # within the band of the strand's middle, but the strand is thin by itself.
    soft = np.zeros((400, 2000), np.uint8)
    soft[100:300, 200:1800] = 255
    soft[306:316, 400:1400] = 255
    tri = edge_refine.trimap(soft, shape=BandShape.NARROW_SOFT)
    middle = tri[310:312, 600:1200]
    kept = int((middle == KEPT).sum())
    assert kept == middle.size, (
        f"{middle.size - kept} of the strand's {middle.size} middle px are left to ViTMatte: "
        "a part that thin keeps its middle, whatever lies beside it"
    )
    # Its sides and the mass's own edge stay ViTMatte's, as before.
    assert tri[306, 900] == UNKNOWN, "the strand's edge stays in the band"
    assert tri[298, 900] == UNKNOWN, "the thick mass's edge beside it stays in the band"


def test_single_s_band_leaves_a_thin_tongue_of_coverage_inside_a_thick_hard_part_to_vitmatte():
    # The model's coverage ramps down past a mass, staying hard (240) for 40 px, and only a
    # tongue 10 px wide crosses UNSURE_HIGH (251) for 14 px: the solid side is thin there,
    # but no part is. The hard part around it is thick, so the tongue is measured by the
    # mass within the band's reach (24 px), as before.
    soft = np.zeros((400, 2000), np.uint8)
    soft[100:300, 200:1800] = 255
    soft[300:340, 200:1800] = 240
    soft[300:314, 900:910] = 251
    tri = edge_refine.trimap(soft, shape=BandShape.NARROW_SOFT)
    tongue = tri[304:314, 904:906]
    kept = int((tongue == KEPT).sum())
    assert kept == 0, (
        f"{kept} of the tongue's {tongue.size} middle px are kept: a sliver of coverage "
        "inside a thick hard part is not a thin part of its own"
    )


class Ring(Enum):
    """An unsure ring along the right edge, 20 px deep: past the narrow band."""

    LEFT_OUT = "left out"
    KEPT = "kept"


@pytest.mark.parametrize(
    "ring, value",
    [(Ring.LEFT_OUT, 120), (Ring.KEPT, 200)],
    ids=[
        # The ring is itself left out (under HARD): the hard edge moves in to it.
        "ring-the-model-left-out",
        # The odd one out: the ring is kept (200), with the background just past it.
        # Its unsure pixels lie within the band of what the model left out, so they count.
        "kept-ring-beside-the-background",
    ],
)
def test_single_s_band_stays_whole_around_an_unsure_edge_beside_the_background(ring, value):
    soft = np.zeros((400, 2000), np.uint8)
    soft[100:300, 200:1800] = 255
    soft[100:300, 1780:1800] = value
    own = edge_refine.band_px(soft >= edge_refine.HARD, edge_refine.SINGLE_BAND)
    tri = edge_refine.trimap(soft, shape=BandShape.NARROW_SOFT)
    # Half a band in from the ring: only the whole band around the ring reaches it.
    inside = 1780 - own // 2
    assert tri[200, inside] == UNKNOWN, (
        f"{ring.value} ring: its unsure pixels lie beside the background, so they keep "
        f"the whole {own} px band around them, to col {inside} and past"
    )


# ---------- the haze fallback ----------
class Matte(Enum):
    """What the stand-in ViTMatte answers over the band."""

    HAZE = "haze"
    STRANDS = "strands"


@pytest.mark.parametrize(
    "matte, expected",
    [(Matte.HAZE, KEPT), (Matte.STRANDS, STRANDS_LOW)],
    ids=[
        # A flat 0.5 over the whole band: a smooth ramp wider than the model's own edge.
        # The fallback takes the model's edge back (h = 1): kept, as the mask has it.
        "haze-goes-back-to-the-model-s-edge",
        # Detail like hair's: incoherent, so it stands as ViTMatte answered it (h = 0):
        # Strands' 0.25 there.
        "strands-stand",
    ],
)
def test_the_fallback_takes_the_model_s_edge_back_only_where_vitmatte_hazed_it(matte, expected):
    infer = Tiles() if matte is Matte.HAZE else Strands()
    coverage = edge_refine.refine(
        np.zeros((768, 1536, 3), np.uint8),
        squares(100),
        infer,
        "photo",
        "small",
        tile=256,
        overlap=32,
    ).coverage
    assert coverage[384, 100] == expected, (
        f"{matte.value}: the edge's first kept pixel is {coverage[384, 100]}, not {expected}"
    )


# The fallback's filters split their lines among threads. Its weights must stay the band
# trial's to the last bit, so each must be SciPy's (or NumPy's) own call, exactly.
SHAPES = pytest.mark.parametrize(
    "shape",
    [(2, 2), (3, 9), (9, 3), (5, 13), (301, 257)],
    ids=[
        # The least np.gradient takes: one line per strip, each an edge.
        "two-by-two",
        # Fewer rows, then fewer columns, than threads: some strips are empty.
        "three-rows",
        "three-columns",
        # Strips of uneven length.
        "uneven",
        # A region of a few hundred px, as a small object's.
        "region",
    ],
)


# Wider than the smaller shapes, so their windows reach past both edges.
BOX_RADIUS = 3


def bytes_of(shape: tuple[int, int]) -> np.ndarray:
    return np.random.default_rng(11).integers(0, 256, shape).astype(np.uint8)


@SHAPES
def test_the_fallback_s_box_mean_is_uniform_filter_s_to_the_bit(shape):
    from scipy import ndimage

    values = bytes_of(shape)
    size = 2 * BOX_RADIUS + 1
    expected = ndimage.uniform_filter(values.astype(np.float64), size, mode="nearest")
    got = edge_refine._box(values, BOX_RADIUS)
    assert np.array_equal(got, expected), (
        f"{int((got != expected).sum())} px differ from uniform_filter's: a line's running "
        "sum no longer runs the same way"
    )


@SHAPES
def test_the_fallback_s_smoothing_is_gaussian_filter_s_to_the_bit(shape):
    from scipy import ndimage

    values = bytes_of(shape)
    expected = ndimage.gaussian_filter(values.astype(np.float64), edge_refine.COHERENCE_SIGMA)
    got = edge_refine._smoothed(values, edge_refine.COHERENCE_SIGMA)
    assert np.array_equal(got, expected), (
        f"{int((got != expected).sum())} px differ from gaussian_filter's"
    )


@SHAPES
def test_the_fallback_s_gradient_is_numpy_s_to_the_bit(shape):
    values = edge_refine._smoothed(bytes_of(shape), edge_refine.COHERENCE_SIGMA)
    expected_rows, expected_columns = np.gradient(values)
    rows, columns = edge_refine._gradient(values)
    assert np.array_equal(rows, expected_rows), "down the rows, it differs from np.gradient's"
    assert np.array_equal(columns, expected_columns), (
        "along the columns, it differs from np.gradient's"
    )


def test_a_solid_edge_pixel_the_fallback_restores_keeps_the_photo_s_own_rgb():
    from pymatting import estimate_foreground_ml

    soft = np.zeros((300, 300), np.uint8)
    soft[50:250, 50:250] = 255
    # Texture, so the estimate's smoothing shows: it moves a pixel toward its neighbors.
    image = np.random.default_rng(7).integers(0, 256, (300, 300, 3), np.uint8)
    result = edge_refine.refine(
        image, soft, Tiles(), "photo", "small", estimate=estimate_foreground_ml
    )
    restored = result.band & (result.coverage == KEPT)
    assert restored[150, 50], "the fallback took the haze at the edge back to kept"
    colors = result.colors
    assert colors is not None, "an estimate was given, so the refine estimates the colors"
    assert np.array_equal(colors[restored], image[restored]), (
        f"{int((colors[restored] != image[restored]).any(axis=1).sum())} fully kept "
        "band px carry an estimated color: a solid pixel shows the photo's own"
    )


# ---------- the colors' steps ----------
def test_the_colors_say_their_progress_per_tile():
    said = []
    result = edge_refine.refine(
        np.zeros((768, 1536, 3), np.uint8),
        squares(100, 1200),
        Strands(),
        "photo",
        "small",
        tile=256,
        overlap=32,
        estimate=lambda rgb, alpha: rgb,
        colors_progress=lambda done, total: said.append((done, total)),
    )
    tiles = result.solved + result.cached
    assert said == [(done, tiles) for done in range(tiles + 1)], (
        f"the colors said {said}: none done first, then one more per tile"
    )


def test_a_cancel_between_two_tiles_colors_stops_the_refine():
    cancel = threading.Event()

    def estimate(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        cancel.set()  # the click lands while the first tile's colors run
        return rgb

    with pytest.raises(RefineCanceled):
        edge_refine.refine(
            np.zeros((768, 1536, 3), np.uint8),
            squares(100, 1200),
            Strands(),
            "photo",
            "small",
            tile=256,
            overlap=32,
            estimate=estimate,
            cancel=cancel,
        )
