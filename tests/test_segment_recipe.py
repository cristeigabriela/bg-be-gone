"""A recipe names exactly what Result reads, so its digest can key a render."""
from __future__ import annotations

from dataclasses import replace

import pytest

from segment_document import Eye, Override
from segment_geometry import HitMask
from segment_recipe import (
    AssetStore,
    Compound,
    Leaf,
    Recipe,
    ShapeCycleError,
    UnknownShapeError,
    compile_recipe,
)
from segscene import BUTTON, PERSON, POCKET, SHIRT, person_scene, soft, strip


@pytest.fixture
def kept_person():
    document = person_scene()
    document.set_eye(PERSON, Eye.ON)
    document.add_cut(20, PERSON, POCKET)
    return document


def test_a_recipe_reads_back_as_itself(kept_person, tmp_path):
    recipe = compile_recipe(kept_person, AssetStore(tmp_path))
    assert Recipe.from_json(recipe.to_json()) == recipe


def test_only_what_result_reads_changes_the_digest(kept_person, tmp_path):
    assets = AssetStore(tmp_path)
    before = compile_recipe(kept_person, assets).digest
    kept_person.rename(PERSON, "Someone")
    kept_person.replace(BUTTON, strip(11, 1))
    assert compile_recipe(kept_person, assets).digest == before, (
        "a rename, or a hidden row that cuts nothing kept, changes nothing Result shows")
    kept_person.set_eye(SHIRT, Eye.ON)
    assert compile_recipe(kept_person, assets).digest != before, "a kept row is in Result"


def test_a_matte_named_for_a_row_changes_the_digest(kept_person, tmp_path):
    """Live matting names its solved edge through alpha_of; a new matte is a new render."""
    assets = AssetStore(tmp_path)
    raw = compile_recipe(kept_person, assets)
    matte = soft(0, (128,) * 24)
    matted = compile_recipe(kept_person, assets,
                            alpha_of=lambda row: matte if row.id == PERSON else row.alpha)
    person = matted.shape(PERSON)
    assert isinstance(person, Leaf) and person.alpha == assets.asset(matte)
    assert matted.digest != raw.digest


def test_a_published_crop_is_adopted_and_an_edits_crop_is_written_once(tmp_path):
    published = tmp_path / "published.bits"
    document = person_scene()
    for ident in (PERSON, SHIRT):
        document.set_eye(ident, Eye.ON)
    document.combine(9, "group", (PERSON, SHIRT))
    painted = HitMask.from_rows(0, 0, [[True] * 30])
    document.override(9, Override.between(document.hard(9), None, painted, None))
    first, second = AssetStore(tmp_path), AssetStore(tmp_path)
    for assets in (first, second):
        assets.adopt(document.row(PERSON).mask, str(published))
    first_recipe = compile_recipe(document, first)
    files = sorted(tmp_path.iterdir())
    second_recipe = compile_recipe(document, second)
    assert sorted(tmp_path.iterdir()) == files, "the same crops are the same files, once each"
    person = first_recipe.shape(PERSON)
    assert isinstance(person, Leaf) and person.hit.path == str(published), (
        "a crop the worker published is named by its own file")
    assert not published.exists(), "and never written again"
    group = second_recipe.shape(9)
    assert isinstance(group, Compound) and group.edits == first_recipe.shape(9).edits


@pytest.mark.parametrize(("change", "error"), [
    # A cut by a shape the recipe never defines.
    pytest.param(lambda leaf: replace(leaf, cuts=(99,)), UnknownShapeError, id="undefined"),
    # A shape cut by itself has no order to evaluate in.
    pytest.param(lambda leaf: replace(leaf, cuts=(PERSON,)), ShapeCycleError, id="cycle"),
])
def test_a_recipe_that_cant_be_evaluated_is_refused(kept_person, tmp_path, change, error):
    recipe = compile_recipe(kept_person, AssetStore(tmp_path))
    shapes = tuple((ident, change(shape) if ident == PERSON else shape)
                   for ident, shape in recipe.shapes)
    with pytest.raises(error):
        Recipe(recipe.width, recipe.height, shapes, recipe.result)
