"""Edge quality's Refined and Finest, without the model: what ViTMatte is asked to solve.

ViTMatte runs on a trimap's undecided band (edge_refine). On Segment the
trimap comes from Result itself, so the rule "only edges between kept
pixels and transparency" is the band's: the cases below render real
documents with segment_render and read the band off Result.

A stand-in infer counts the tiles it's given and answers a flat alpha.
"""

from __future__ import annotations

import threading
from enum import Enum
from pathlib import Path

import numpy as np
import pytest

import edge_refine
from edge_refine import CUT, KEPT, UNKNOWN, RefineCanceled
from edgequality import EdgeQuality, UnknownEdgeQualityError, of_request
from segment_document import Document, Eye, Row
from segment_recipe import AssetStore, compile_recipe
from segment_render import Crops, render_alpha
from segscene import block

SIZE = 64
PERSON, SHIRT, POCKET = 1, 2, 3
POCKET_CUT = 10
# Person over 4-59, Shirt nested in it over 16-47, Pocket in Person beside the shirt.
PERSON_BOX, SHIRT_BOX, POCKET_BOX = (4, 4, 56, 56), (16, 16, 32, 32), (6, 50, 6, 6)


class Scene(Enum):
    """What's kept, in a photo with Shirt nested in Person."""

    NESTED = "nested"  # Person and Shirt both kept
    CUT = "cut"  # Person kept, Pocket cut out of it
    PARENT_OFF = "parent off"  # Shirt kept, Person not


def scene(kind: Scene) -> Document:
    document = Document(SIZE, SIZE)
    for ident, box in ((PERSON, PERSON_BOX), (SHIRT, SHIRT_BOX), (POCKET, POCKET_BOX)):
        document.add(Row(ident, str(ident), block(*box)))
    if kind is Scene.NESTED:
        document.set_eye(PERSON, Eye.ON)
        document.set_eye(SHIRT, Eye.ON)
    elif kind is Scene.CUT:
        document.set_eye(PERSON, Eye.ON)
        document.add_cut(POCKET_CUT, PERSON, POCKET)
    else:
        document.set_eye(SHIRT, Eye.ON)
    return document


def result_trimap(kind: Scene, folder: Path) -> np.ndarray:
    """The trimap the worker's refined render makes from Result's own alpha."""
    recipe = compile_recipe(scene(kind), AssetStore(folder))
    return edge_refine.trimap(render_alpha(recipe, Crops()))


def left_edge(box: tuple[int, int, int, int]) -> tuple[int, int]:
    """A pixel on a box's left edge, halfway down it, as (row, column)."""
    x, y, _width, height = box
    return y + height // 2, x


# ---------- Segment's rule ----------
@pytest.mark.parametrize(
    "kind, box, expected",
    [
        (Scene.NESTED, PERSON_BOX, UNKNOWN),
        (Scene.NESTED, SHIRT_BOX, KEPT),
        (Scene.CUT, POCKET_BOX, UNKNOWN),
        (Scene.PARENT_OFF, SHIRT_BOX, UNKNOWN),
        (Scene.PARENT_OFF, PERSON_BOX, CUT),
    ],
    ids=[
        # The kept parent's outline meets transparency: refined.
        "nested-outer-edge",
        # The odd one out: the kept child's edge is inside its kept parent, a
        # seam with kept pixels on both sides. Never refined.
        "nested-inner-seam",
        # The hole a cut leaves in a kept object is an outline too.
        "cut-hole-edge",
        # A child kept while its parent is off shows its own outline.
        "parent-off-child-edge",
        # ...and the parent's edge, not in Result, isn't refined.
        "parent-off-parent-edge",
    ],
)
def test_refining_reads_only_edges_between_kept_pixels_and_transparency(
    tmp_path, kind, box, expected
):
    row, column = left_edge(box)
    tri = result_trimap(kind, tmp_path)
    assert tri[row, column] == expected, (
        f"{kind.value}: the edge at {(column, row)} is {tri[row, column]}, not {expected}: "
        "ViTMatte must refine Result's outlines and holes, never a seam inside it"
    )


# ---------- the band ----------
def test_the_band_widens_where_the_mask_is_unsure():
    soft = np.zeros((40, 200), np.uint8)
    soft[:, :100] = 255
    # A faint strand far out: under the hard threshold, so no hard edge is near it.
    soft[20, 150] = 60
    tri = edge_refine.trimap(soft, band=4)
    assert tri[20, 150] == UNKNOWN, "an unsure pixel is ViTMatte's to decide, however far out"
    assert tri[20, 170] == CUT, "past the unsure pixel's own band the mask's 0 stands"
    assert tri[20, 98] == UNKNOWN and tri[20, 102] == UNKNOWN, "the band runs both sides"


# ---------- tiles, the cache and colors ----------
class Tiles:
    """A stand-in ViTMatte: a flat alpha for every tile, and how many it was given."""

    def __init__(self, alpha: float = 0.5) -> None:
        self.alpha = alpha
        self.seen = 0

    def __call__(self, rgb: np.ndarray, tri: np.ndarray) -> np.ndarray:
        assert rgb.shape[:2] == tri.shape, "a tile's picture and trimap cover the same pixels"
        self.seen += 1
        return np.full(tri.shape, self.alpha, np.float32)


# Strands' two alphas, as coverage: 0.75 and 0.25.
STRANDS_HIGH, STRANDS_LOW = 191, 64


class Strands(Tiles):
    """A stand-in ViTMatte answering detail like hair's: 4 px blocks of 0.75 and 0.25, a
    checkerboard from the tile's corner. The haze fallback leaves it as it is; a flat
    alpha over the whole band is haze, which it undoes.

    The tiles start on multiples of 4 px here, so the blocks line up across tiles.
    """

    def __call__(self, rgb: np.ndarray, tri: np.ndarray) -> np.ndarray:
        super().__call__(rgb, tri)
        return strands(tri.shape)


def strands(shape: tuple[int, ...]) -> np.ndarray:
    """Strands' alpha over ``shape``, from its corner."""
    ys, xs = np.indices(shape)
    return np.where((ys // 4 + xs // 4) % 2 == 0, 0.75, 0.25).astype(np.float32)


# A picture of 768 x 1536, in tiles of 256 overlapping by 32: a grid of 4 x 7.
TILE, OVERLAP = 256, 32
BUDGET = 64 * 1024 * 1024


def refined(soft, cache, infer=None, **fields):
    image = np.zeros((*soft.shape, 3), np.uint8)
    return edge_refine.refine(
        image, soft, infer or Tiles(), "photo", "small", cache, tile=TILE, overlap=OVERLAP, **fields
    )


def squares(*lefts: int) -> np.ndarray:
    """A 768 x 1536 mask with a 200 px square at each of ``lefts``, its top at 284."""
    soft = np.zeros((768, 1536), np.uint8)
    for left in lefts:
        soft[284:484, left : left + 200] = 255
    return soft


def wide() -> np.ndarray:
    """A 768 x 1536 mask with one object 800 px wide, over 100-899."""
    soft = np.zeros((768, 1536), np.uint8)
    soft[284:484, 100:900] = 255
    return soft


def test_the_grid_depends_only_on_the_picture_s_size():
    tiles = edge_refine.grid(768, 1536, TILE, OVERLAP)
    assert tiles[0] == (0, 0, 256, 256), "anchored at the corner"
    assert tiles[-1] == (1280, 512, 1536, 768), "flush at the far edges"


def test_keeping_an_object_elsewhere_solves_only_its_tiles():
    cache = edge_refine.TileCache(BUDGET)
    first = refined(squares(100), cache)
    again = refined(squares(100, 1200), cache)
    assert first.cached == 0
    assert again.cached == first.solved, "every tile of the first object comes from the cache"
    assert again.solved > 0, "the new object's tiles are solved"


def test_keeping_a_touching_object_keeps_the_far_side_s_tiles_and_edge():
    cache = edge_refine.TileCache(BUDGET)
    # The new object touches the wide one's right end: its left end reads nothing new.
    touching = wide()
    touching[400:440, 900:960] = 255
    pieces = [
        edge_refine.Piece((100, 284, 900, 484), np.ones((200, 800), bool)),
        edge_refine.Piece((900, 400, 960, 440), np.ones((40, 60), bool)),
    ]
    first = refined(wide(), cache, pieces=pieces[:1])
    again = refined(touching, cache, pieces=pieces)
    assert again.cached > 0, "the tiles far from the new object are cache hits"
    assert again.solved < first.solved, "only the tiles around the new object run again"
    assert np.array_equal(first.coverage[:, :600], again.coverage[:, :600]), (
        "the far side's edge doesn't change by a single byte"
    )


def test_a_one_pixel_nick_solves_only_the_tiles_it_touches():
    cache = edge_refine.TileCache(BUDGET)
    first = refined(wide(), cache)
    nicked = wide()
    nicked[284, 500] = 0
    again = refined(nicked, cache)
    assert 1 <= again.solved <= 4, (
        f"a nick re-solved {again.solved} tiles of {first.solved}: only the ones it's in"
    )


def test_another_model_solves_again():
    cache = edge_refine.TileCache(BUDGET)
    soft = squares(100)
    image = np.zeros((*soft.shape, 3), np.uint8)
    small = edge_refine.refine(
        image, soft, Tiles(), "photo", "small", cache, tile=TILE, overlap=OVERLAP
    )
    base = edge_refine.refine(
        image, soft, Tiles(), "photo", "base", cache, tile=TILE, overlap=OVERLAP
    )
    assert base.solved == small.solved, "Finest's tiles are never Refined's"


def test_a_cancel_between_tiles_keeps_the_tiles_already_solved():
    cache = edge_refine.TileCache(BUDGET)
    soft = squares(100, 1200)
    cancel = threading.Event()
    infer = Tiles()

    def stop_after_one(rgb: np.ndarray, tri: np.ndarray) -> np.ndarray:
        alpha = infer(rgb, tri)
        cancel.set()
        return alpha

    with pytest.raises(RefineCanceled):
        refined(soft, cache, stop_after_one, cancel=cancel)
    assert len(cache) == 1, "the tile solved before the cancel stays solved"
    again = refined(soft, cache)
    assert again.cached == 1, "a resume solves only what's left"


def test_the_cache_keeps_to_its_budget_and_skips_what_can_t_fit():
    one = edge_refine.Solved(np.zeros((256, 256), np.float16))
    cache = edge_refine.TileCache(3 * one.nbytes)
    for key in "abcd":
        cache.put(key, one)
    assert cache.nbytes <= cache.budget, "the oldest go first, at the put"
    assert "a" not in cache and "d" in cache
    cache.put("huge", edge_refine.Solved(np.zeros((1024, 1024), np.float16)))
    assert "huge" not in cache, "one bigger than the whole budget isn't kept"


def test_only_the_band_takes_vitmatte_s_alpha():
    result = refined(squares(100), None, Strands())
    assert result.coverage[384, 200] == KEPT, "deep inside, the mask's own kept value stands"
    assert result.coverage[20, 20] == CUT, "far outside, the mask's own cut value stands"
    assert result.coverage[384, 100] == STRANDS_LOW, (
        f"on the edge, ViTMatte's alpha (Strands' 0.25 there), not {result.coverage[384, 100]}"
    )
    assert result.band[384, 100] and not result.band[384, 200], "the band is what it decided"


class Colors:
    """A stand-in foreground estimate: black everywhere, and a count of its runs."""

    def __init__(self) -> None:
        self.runs = 0

    def __call__(self, rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        assert rgb.shape[:2] == alpha.shape, "the estimate reads the tile's picture and alpha"
        self.runs += 1
        return np.zeros(rgb.shape, np.float64)


def test_the_colors_under_the_band_are_estimated_once_per_tile_and_only_there():
    cache = edge_refine.TileCache(BUDGET)
    estimate = Colors()
    image = np.full((768, 1536, 3), 200, np.uint8)
    first = edge_refine.refine(
        image,
        squares(100),
        Strands(),
        "photo",
        "small",
        cache,
        tile=TILE,
        overlap=OVERLAP,
        estimate=estimate,
    )
    runs = estimate.runs
    again = edge_refine.refine(
        image,
        squares(100, 1200),
        Strands(),
        "photo",
        "small",
        cache,
        tile=TILE,
        overlap=OVERLAP,
        estimate=estimate,
    )
    assert runs == first.solved, "each tile's colors are estimated once"
    assert estimate.runs - runs == again.solved, "only the new tiles' colors run again"
    assert again.colors is not None
    assert tuple(again.colors[384, 100]) == (0, 0, 0), "on the band, the estimate's colors"
    assert tuple(again.colors[384, 200]) == (200, 200, 200), "off it, the picture's own"


# ---------- what the app knows beats the model ----------
class Part(Enum):
    """A thin kept part, narrower than two bands: the trial's legs and fern leaflets."""

    LEG = "leg"  # an 8 px bar hanging off a kept body
    LEAFLET = "leaflet"  # an 8 px bar on its own


@pytest.mark.parametrize("part", list(Part), ids=[p.value for p in Part])
def test_a_thin_kept_part_survives_a_refine(part):
    soft = np.zeros((600, 600), np.uint8)
    if part is Part.LEG:
        soft[60:360, 100:500] = 255
    soft[360:580, 296:304] = 255
    image = np.zeros((600, 600, 3), np.uint8)
    # A ViTMatte that erases whatever it's given: only what the trimap keeps survives.
    out = edge_refine.refine(
        image, soft, Tiles(0.0), "photo", "small", share=edge_refine.SEGMENT_BAND
    ).coverage
    middle = out[560, 300]
    assert middle == KEPT, (
        f"the {part.value}'s middle came back at {middle}: a part narrower than two bands "
        "keeps its middle, as a hole does"
    )


class Hole(Enum):
    """A clear hole through a kept square."""

    THIN = "thin"  # 2 px across: ViTMatte would fill it
    TINY = "tiny"  # 3 x 3 px
    WIDE = "wide"  # 20 px across


HOLES = {Hole.THIN: (2, 40), Hole.TINY: (3, 3), Hole.WIDE: (20, 40)}


@pytest.mark.parametrize("hole", list(Hole), ids=[h.value for h in Hole])
def test_a_hole_stays_a_hole(hole):
    width, height = HOLES[hole]
    soft = np.zeros((300, 300), np.uint8)
    soft[50:250, 50:250] = 255
    top = 150 - height // 2
    soft[top : top + height, 150 : 150 + width] = 0
    image = np.zeros((300, 300, 3), np.uint8)
    out = edge_refine.refine(image, soft, Tiles(0.75), "photo", "small").coverage
    middle = out[150, 150 + width // 2]
    assert middle == CUT, (
        f"the {hole.value} hole's middle came back at {middle}: a hole stays clear, "
        "ViTMatte only softens its edge"
    )


def test_a_stroke_that_fully_covers_a_pixel_beats_the_model():
    before = np.zeros((300, 300), np.uint8)
    before[50:250, 50:250] = 255
    after = before.copy()
    after[100:200, 247:250] = 0  # painted out at the square's edge, exactly
    constraints = edge_refine.stroke_constraints(before, after)
    image = np.zeros((300, 300, 3), np.uint8)
    out = edge_refine.refine(
        image, before, Tiles(0.75), "photo", "small", constraints=constraints
    ).coverage
    assert out[150, 248] == CUT, "a painted-out pixel stays out, whatever ViTMatte says"


class Gap(Enum):
    """A clear gap a paint-in left inside its disc, on a 40 x 40 kept patch."""

    SPECK = "speck"  # 2 x 3 px: the brush's leftover
    HOLE = "hole"  # 16 x 16 px: a real hole, its core 8 px from any raised pixel
    OFF_THE_DISC = "off the disc"  # a speck no paint-in's disc covers
    PAINTED_OUT = "painted out"  # a speck a later paint-out cleared on purpose


class Released(Enum):
    """How much of a gap goes back to ViTMatte."""

    ALL = "all of it"
    NONE = "none of it"


GAPS = {
    Gap.SPECK: (slice(20, 22), slice(20, 23)),
    Gap.HOLE: (slice(12, 28), slice(12, 28)),
    Gap.OFF_THE_DISC: (slice(20, 22), slice(20, 23)),
    Gap.PAINTED_OUT: (slice(20, 22), slice(20, 23)),
}


@pytest.mark.parametrize(
    "gap, released",
    [
        (Gap.SPECK, Released.ALL),
        (Gap.HOLE, Released.NONE),
        (Gap.OFF_THE_DISC, Released.NONE),
        (Gap.PAINTED_OUT, Released.NONE),
    ],
    ids=[
        # Every pixel lies within 5 px of what the stroke raised: ViTMatte decides it.
        "speck-goes-to-vitmatte",
        # The hole keeps its core, so it stays a hole: none of it is released.
        "real-hole-stays",
        # Only a paint-in's leftovers: a gap elsewhere is the trimap's.
        "off-the-disc-stays",
        # A pixel a stroke cleared on purpose is never handed back.
        "painted-out-stays",
    ],
)
def test_the_specks_rule_hands_back_only_a_paint_ins_leftovers(gap, released):
    soft = np.full((40, 40), KEPT, np.uint8)
    soft[GAPS[gap]] = CUT
    tri = np.where(soft >= edge_refine.HARD, np.uint8(KEPT), np.uint8(CUT))
    footprint = np.zeros((40, 40), bool)
    if gap is not Gap.OFF_THE_DISC:
        footprint[4:36, 4:36] = True
    raised = footprint & (soft == KEPT)
    cut = None
    if gap is Gap.PAINTED_OUT:
        cut = soft == CUT
    out = edge_refine.released_specks(tri, soft, edge_refine.Specks(footprint, raised), cut)
    gap_pixels = soft == CUT
    if released is Released.ALL:
        assert (out == gap_pixels).all(), "the whole speck, and nothing else, goes back"
    else:
        assert not out.any(), f"{int(out.sum())} px of the {gap.value} went back to ViTMatte"


@pytest.mark.parametrize(
    "refined_byte, before, after, expected",
    [
        (191, 255, 255, 191),
        (191, 128, 255, 255),
        (40, 0, 64, 64),
        (200, 255, 155, 122),
        (200, 255, 0, 0),
    ],
    ids=[
        # No stroke here: the refined edge stands.
        "untouched",
        # An exact paint-in: fully kept.
        "painted-in-fully",
        # An edge-following paint-in at 64: the refined edge rises to it (max).
        "painted-in-softly",
        # An edge-following paint-out keeping 155 of 255: the refined edge keeps that share.
        "painted-out-softly",
        # An exact paint-out: fully out.
        "painted-out-fully",
    ],
)
def test_strokes_apply_again_after_refining(refined_byte, before, after, expected):
    out = edge_refine.restroke(
        np.array([[refined_byte]], np.uint8),
        np.array([[before]], np.uint8),
        np.array([[after]], np.uint8),
    )
    assert out[0, 0] == expected


@pytest.mark.parametrize(
    "coverage, source, expected",
    [(255, 128, 128), (191, 0, 0), (191, 32, 24), (128, 255, 128)],
    ids=[
        # Multiplied once: capping first, then multiplying, would give 64.
        "solid-on-half-transparent-photo",
        # The photo's own clear pixel stays clear, whatever ViTMatte says.
        "clear-photo-pixel",
        # A faint photo pixel never rises: 191 x 32 / 255.
        "faint-photo-pixel",
        "opaque-photo",
    ],
)
def test_the_photo_s_own_alpha_is_multiplied_in_once(coverage, source, expected):
    out = edge_refine.with_source(np.array([[coverage]], np.uint8), np.array([[source]], np.uint8))
    assert out[0, 0] == expected


# ---------- the see-through check ----------
def test_see_through_counts_the_solid_pixels_refining_made_clear():
    before = np.full((10, 10), 255, np.uint8)
    after = before.copy()
    after[:, :3] = 60
    after[:, 3:5] = 100  # softened, as Finest softens a fur rim: not see-through
    band = np.ones((10, 10), bool)
    assert edge_refine.see_through(before, after, band) == pytest.approx(0.3)


def test_see_through_ignores_what_was_already_soft_and_what_s_off_the_band():
    before = np.full((10, 10), 255, np.uint8)
    before[:, :5] = 120
    after = np.zeros((10, 10), np.uint8)
    band = np.zeros((10, 10), bool)
    band[:, :5] = True
    assert edge_refine.see_through(before, after, band) == 0.0


# ---------- the level in requests ----------
@pytest.mark.parametrize(
    "request_, expected",
    [
        ({"edge": "finest"}, EdgeQuality.FINEST),
        ({"alpha": True}, EdgeQuality.SOFT),
        ({"alpha": False}, EdgeQuality.OFF),
        ({}, EdgeQuality.OFF),
        ({"edge": "off", "alpha": True}, EdgeQuality.OFF),
    ],
    ids=[
        "edge-names-the-stop",
        # An older window's Alpha matting switch, on: Soft is what it was.
        "old-alpha-on-is-smooth",
        "old-alpha-off-is-off",
        "nothing-is-off",
        # The odd one out: a window sending both is new, and "edge" wins.
        "edge-wins-over-alpha",
    ],
)
def test_a_request_s_edge_quality(request_, expected):
    assert of_request(request_) is expected


def test_an_unknown_edge_quality_is_refused():
    with pytest.raises(UnknownEdgeQualityError):
        of_request({"edge": "sharpest"})
