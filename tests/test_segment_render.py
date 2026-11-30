"""Segment's tiled render agrees with the document's scalar Result at every pixel.

The window answers clicks from the document (Document.result), and the worker
draws preview and export from its recipe (segment_render). If they ever
disagree, a click promises what Result doesn't show.
"""
from __future__ import annotations

import random
from collections.abc import Callable
from enum import Enum
from pathlib import Path

import pytest
from PIL import Image, ImageFilter

from segment_controller import Action, CutTarget, Restore, SetEye, proposed
from segment_document import (
    OPAQUE,
    WHOLE_PHOTO,
    Alpha,
    Chosen,
    CombineError,
    CutRefusedError,
    Document,
    Eye,
    Override,
    Row,
)
from segment_geometry import HitMask
from segment_recipe import AssetStore, compile_recipe
from segment_render import (
    BAND_ROWS,
    Crops,
    render_alpha,
    render_effect,
)
from segscene import (
    HAT,
    HAT_CUT,
    LOGO_CUT,
    PERSON,
    POCKET,
    SHIRT,
    hat_and_logo_scene,
    person_scene,
    piece,
    result_rows,
    soft,
    strip,
    touching_scene,
)


def rendered(document: Document, folder: Path, rows: int = BAND_ROWS) -> list[list[int]]:
    """The worker's Result for a document, row by row, from its recipe."""
    recipe = compile_recipe(document, AssetStore(folder))
    alpha: list[list[int]] = render_alpha(recipe, Crops(), rows=rows).tolist()
    return alpha


def shirt_under_hidden_person() -> Document:
    """Person kept then hidden with Pocket returning with it; then Shirt kept by hand."""
    document = person_scene()
    for ident, eye in ((PERSON, Eye.ON), (POCKET, Eye.ON), (PERSON, Eye.OFF), (SHIRT, Eye.ON)):
        document.set_eye(ident, eye)
    return document


def touching_compound() -> Document:
    document = touching_scene()
    document.combine(3, "Pair", (1, 2))
    return document


def separated_soft_cutter() -> Document:
    """Two overlapping half-alpha parts, combined, cut from Whole photo, then separated."""
    document = Document(10, 1)
    document.set_eye(WHOLE_PHOTO, Eye.ON)
    half = soft(0, (128, 128, 128))
    document.add(Row(1, "1", strip(0, 3), Eye.ON, alpha=half))
    document.add(Row(2, "2", strip(1, 3), Eye.ON, alpha=soft(1, (128, 128, 128))))
    document.combine(3, "Group", (1, 2))
    document.add_cut(12, WHOLE_PHOTO, 3)
    document.set_eye(3, Eye.OFF)
    document.separate(3)
    document.keep_none()
    document.set_eye(WHOLE_PHOTO, Eye.ON)
    return document


def compound_with_a_painted_hole() -> Document:
    document = Document(8, 1)
    document.add(piece(1, 0, 3, Eye.ON))
    document.add(piece(2, 4, 1, Eye.ON))
    document.combine(3, "group", (1, 2))
    painted = HitMask.from_rows(0, 0, [[1, 0, 1, 0, 1]])
    document.override(3, Override.between(document.hard(3), None, painted, None))
    document.replace(2, strip(4, 2))
    return document


def transparent_photo_minus_a_cut() -> Document:
    """Whole photo kept on a photo transparent at 0 and half at 1, with a soft cut at 2."""
    document = Document(4, 1, source_alpha=soft(0, (0, 128, 255, 255)))
    document.set_eye(WHOLE_PHOTO, Eye.ON)
    document.add(Row(1, "1", strip(2, 1), alpha=soft(1, (40, 200, 40))))
    document.add_cut(9, WHOLE_PHOTO, 1)
    return document


SCENES: dict[str, Callable[[], Document]] = {
    # The eye rule: hidden Person hides nothing of Shirt, kept on its own.
    "shirt-under-hidden-person": shirt_under_hidden_person,
    # Two cuts in one base, a soft one, and another kept object over a cut pixel.
    "hat-and-logo": hat_and_logo_scene,
    # The seam fill between touching kept objects...
    "touching": touching_scene,
    # ...and between a compound's touching parts.
    "touching-compound": touching_compound,
    # A soft compound cutter after Separate: one half-alpha cut, not two.
    "separated-soft-cutter": separated_soft_cutter,
    # A compound edit's region overrides its parts, holes included.
    "compound-with-a-painted-hole": compound_with_a_painted_hole,
    # Whole photo as a base, times the photo's own alpha.
    "transparent-photo-minus-a-cut": transparent_photo_minus_a_cut,
}


@pytest.mark.parametrize("scene", SCENES.values(), ids=SCENES.keys())
def test_the_tiled_render_is_the_scalar_result_at_every_pixel(scene, tmp_path):
    document = scene()
    assert rendered(document, tmp_path) == result_rows(document), (
        "preview and export must show what every click was promised")


class Feather(Enum):
    """How a random object's soft edge is made."""

    NONE = "none"          # no soft edge: its hard mask is its alpha
    BLURRED = "blurred"    # publish_mask's feather of its hard mask
    NOISE = "noise"        # any bytes over its box, as a matte or a brush might leave


def _random_mask(rng: random.Random, width: int, height: int) -> HitMask:
    """A rectangle with holes: most of its pixels, some diagonal strands among them."""
    x0, y0 = rng.randrange(width - 1), rng.randrange(height - 1)
    x1, y1 = rng.randrange(x0 + 1, width + 1), rng.randrange(y0 + 1, height + 1)
    return HitMask.from_rows(x0, y0, [[rng.random() < 0.85 for _ in range(x0, x1)]
                                      for _ in range(y0, y1)])


def _alpha(rng: random.Random, mask: HitMask, feather: Feather,
           width: int, height: int) -> Alpha | None:
    if feather is Feather.NONE:
        return None
    if feather is Feather.NOISE:
        return Alpha(mask.x, mask.y, mask.width, mask.height,
                     bytes(rng.randrange(256) for _ in range(mask.width * mask.height)))
    frame = Image.new("L", (width, height), 0)
    frame.putdata([255 if mask.covers(x, y) else 0 for y in range(height) for x in range(width)])
    blurred = frame.filter(ImageFilter.GaussianBlur(0.8))
    box = blurred.getbbox()
    assert box is not None, "the mask covers at least one pixel"
    left, top, right, bottom = box
    return Alpha(left, top, right - left, bottom - top,
                 blurred.crop((left, top, right, bottom)).tobytes())


def random_scene(seed: int) -> Document:
    """Six random objects on a 23 x 17 photo: random eyes, cuts, a compound and an edit."""
    rng = random.Random(seed)
    width, height = 23, 17
    source = None
    if rng.random() < 0.5:
        pixels = bytes(rng.randrange(256) for _ in range(width * height))
        source = Alpha(0, 0, width, height, pixels)
    document = Document(width, height, source)
    for ident in range(1, 7):
        mask = _random_mask(rng, width, height)
        alpha = _alpha(rng, mask, rng.choice(list(Feather)), width, height)
        document.add(Row(ident, str(ident), mask, rng.choice(list(Eye)), alpha=alpha))
    # Kept Whole photo covers everything else, so it's kept in a third of the scenes.
    document.set_eye(WHOLE_PHOTO, Eye.ON if rng.random() < 1 / 3 else Eye.OFF)
    relation = 100
    for _ in range(6):
        base = rng.choice([WHOLE_PHOTO, *document.rows])
        try:
            document.add_cut(relation, base, rng.choice(list(document.rows)))
        except CutRefusedError:
            continue
        relation += 1
    kept = [ident for ident in document.geometry.order if document.eye(ident) is Eye.ON]
    if len(kept) >= 2:
        try:
            document.combine(50, "group", rng.sample(kept, 2))
        except (CombineError, CutRefusedError):
            return document
        edit = Override.between(document.hard(50), None,
                                _random_mask(rng, width, height), None)
        document.override(50, edit)
    return document


@pytest.mark.parametrize("seed", range(1, 13), ids=lambda seed: f"seed-{seed}")
def test_a_random_scene_renders_its_scalar_result_at_every_pixel(seed, tmp_path):
    document = random_scene(seed)
    assert rendered(document, tmp_path) == result_rows(document)


class Bands(Enum):
    """How many rows a render evaluates at a time."""

    ONE_ROW = 1
    FOUR_ROWS = 4


@pytest.mark.parametrize("rows", list(Bands), ids=lambda rows: rows.name.lower())
def test_bands_read_their_neighbours_so_band_edges_never_show(rows, tmp_path):
    """A seam fill near a band's edge reads pixels from the band next to it."""
    document = random_scene(3)
    assert rendered(document, tmp_path, rows.value) == rendered(document, tmp_path), (
        "a render cut into bands is the same render")


def test_whole_photo_renders_with_no_mask_file(tmp_path):
    document = Document(5, 3)
    document.set_eye(WHOLE_PHOTO, Eye.ON)
    assert rendered(document, tmp_path) == [[OPAQUE] * 5] * 3
    assert list(tmp_path.iterdir()) == [], "Whole photo is every pixel, not a stored mask"


def scalar_effect(document: Document, after: Document) -> tuple[list[list[int]], tuple[int, ...]]:
    """Document.effect_at at every pixel: the loss bytes, and every row named as still keeping."""
    effects = [[document.effect_at(after, x, y) for x in range(document.width)]
               for y in range(document.height)]
    kept = {ident for row in effects for effect in row for ident in effect.kept_by}
    return ([[effect.loss.value for effect in row] for row in effects],
            tuple(ident for ident in after.contributors() if ident in kept))


def tiled_effect(document: Document, after: Document, folder: Path,
                 rows: int = BAND_ROWS) -> tuple[list[list[int]], tuple[int, ...]]:
    assets = AssetStore(folder)
    tile = render_effect(compile_recipe(document, assets), compile_recipe(after, assets),
                         Crops(), (0, 0, document.width, document.height), rows=rows)
    loss: list[list[int]] = tile.loss.tolist()
    return loss, tile.kept_by


def cut_hat_from_person() -> tuple[Document, Document]:
    document = hat_and_logo_scene()
    document.restore(PERSON, (HAT_CUT, LOGO_CUT))
    after = proposed(document, CutTarget(PERSON, HAT, Chosen.BY_HAND))
    assert after is not None, "a cut by hand is shaped here, not by the worker"
    return document, after


def random_action(seed: int) -> tuple[Document, Document]:
    """A random scene, and what a random keep, un-keep, cut or put-back would leave."""
    document = random_scene(seed)
    rng = random.Random(-seed)
    rows = list(document.rows)
    kept = [WHOLE_PHOTO, *rows] if document.photo is Eye.ON else rows
    bases = [ident for ident in kept if document.eye(ident) is Eye.ON]
    actions: list[Action] = [SetEye(ident, Eye.OFF if document.eye(ident) is Eye.ON else Eye.ON)
                             for ident in rows]
    actions += [CutTarget(base, cutter, Chosen.BY_HAND) for base in bases for cutter in rows
                if document.cut_refusal(base, cutter, Chosen.BY_HAND) is None]
    actions += [Restore(cut.base, (relation,)) for relation, cut in document.cuts.items()]
    after = proposed(document, rng.choice(actions))
    assert after is not None
    return document, after


EFFECTS: dict[str, Callable[[], tuple[Document, Document]]] = {
    # Removed, thinned, and still kept by Shirt, in four pixels.
    "cut-hat-from-person": cut_hat_from_person,
    **{f"random-{seed}": (lambda seed=seed: random_action(seed)) for seed in range(1, 13)},
}


@pytest.mark.parametrize("change", EFFECTS.values(), ids=EFFECTS.keys())
def test_the_tiled_hatch_is_the_scalar_effect_at_every_pixel(change, tmp_path):
    document, after = change()
    assert tiled_effect(document, after, tmp_path, rows=4) == scalar_effect(document, after), (
        "the hatch drawn must be the one the badge describes")


PUT_BACKS: dict[str, Callable[[], Document]] = {
    # Put Hat back at x = 0; Hat and Logo both at x = 3.
    "hat-and-logo": hat_and_logo_scene,
    **{f"random-{seed}": (lambda seed=seed: random_scene(seed)) for seed in range(1, 13)},
}


@pytest.mark.parametrize("scene", PUT_BACKS.values(), ids=PUT_BACKS.keys())
def test_a_put_back_shows_its_pixel_in_the_tiled_render(scene, tmp_path):
    """A click that promises to put a pixel back must make the render show it."""
    document = scene()
    now = rendered(document, tmp_path)
    for y in range(document.height):
        for x in range(document.width):
            restore = document.restore_at(x, y)
            if restore is None:
                continue
            after = proposed(document, Restore(*restore))
            assert after is not None, "a put-back is shaped here, not by the worker"
            assert now[y][x] == 0 and rendered(after, tmp_path)[y][x] > 0, (
                f"putting {restore} back shows ({x}, {y})")
