"""Split keeps Result's every pixel: in the document, the renderer and refine's hand-back.

The scene is the committee's (consensus.md, "How it stays pixel-exact"): one
object made of two overlapping discs, with a SAM-like feather and a soft dip
along the line where they meet, split along that line. Its pieces share the
parent's soft edge by territory, and fill seams as one family.
"""
from __future__ import annotations

from dataclasses import replace
from enum import Enum
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

import segment_edges
from edge_refine import window_count
from segment_document import AcceptedEdge, Alpha, Document, Eye, MaskAsset, Row, Territory
from segment_geometry import HitMask
from segment_handback import edges_of, hand_back, recomposed
from segment_pieces import pieces
from segment_recipe import AssetStore, compile_recipe, own_alpha
from segment_render import Crops, render_alpha

SIZE = 96
REACH = 4
WHOLE = (0, 0, SIZE, SIZE)
PARENT, OTHER, CUTTER, CUT_BASE = 1, 3, 4, 5
FIRST, SECOND, THIRD_PIECE = 11, 12, 13
CUT, CUT_IDS = 20, tuple(range(30, 40))


def no_coverage(_stroke):
    return None


def mask_of(pixels: np.ndarray) -> HitMask:
    packed = np.packbits(pixels, axis=1, bitorder="little")
    return HitMask(0, 0, SIZE, SIZE, packed.tobytes())


def alpha_of(values: np.ndarray) -> Alpha:
    return Alpha(0, 0, SIZE, SIZE, np.asarray(values, np.uint8).tobytes())


def feathered(pixels: np.ndarray) -> np.ndarray:
    """A hard shape's SAM-like soft edge: a 3 x 3 box blur of it, twice (0..255)."""
    values = pixels.astype(np.float64)
    for _ in range(2):
        padded = np.pad(values, 1)
        values = sum(padded[dy:dy + SIZE, dx:dx + SIZE] for dy in range(3) for dx in range(3)) / 9
    return np.rint(values * 255).astype(np.uint8)


def rect(left: int, top: int, right: int, bottom: int) -> np.ndarray:
    out = np.zeros((SIZE, SIZE), bool)
    out[top:bottom, left:right] = True
    return out


ys, xs = np.mgrid[0:SIZE, 0:SIZE]
HARD = ((xs - 34) ** 2 + (ys - 48) ** 2 < 20 ** 2) | ((xs - 62) ** 2 + (ys - 48) ** 2 < 18 ** 2)
SIDE = np.hypot(xs - 34, ys - 48) / 20 <= np.hypot(xs - 62, ys - 48) / 18


def parent_soft() -> np.ndarray:
    """The parent's soft edge, with a matte's dip (128) along the discs' meeting line."""
    soft = feathered(HARD)
    line = ndimage.binary_dilation(SIDE, iterations=1) & ~SIDE & HARD
    dip = ndimage.binary_dilation(line, iterations=1) & HARD
    soft[dip] = np.minimum(soft[dip], 128)
    return soft


def territories(labels: np.ndarray) -> list[Territory]:
    """Each label's territory over the whole photo: each pixel goes to its nearest label, as
    seg_split's do. Any partition keeps Result's pixels; this one is Split's."""
    _, (iy, ix) = ndimage.distance_transform_edt(labels == 0, return_indices=True)
    nearest = labels[iy, ix]
    return [Territory(WHOLE, mask_of(nearest == label)) for label in range(1, labels.max() + 1)]


def split(document: Document, parent: int, labels: np.ndarray, idents: tuple[int, ...]) -> None:
    built = pieces(document, parent, territories(labels), idents, no_coverage)
    document.split(parent, built, CUT_IDS)


def halves() -> np.ndarray:
    return np.where(HARD, np.where(SIDE, 1, 2), 0)


class Case(Enum):
    ALONE = "the pieces alone"
    THIRD_OBJECT = "a third soft object over the split line"
    CUT_BY_ANOTHER = "a cutter of the parent"
    CUTS_ANOTHER = "the parent cutting another"
    SPLIT_AGAIN = "a piece split again, with the third object"


def scene(case: Case) -> Document:
    document = Document(SIZE, SIZE)
    document.add(Row(PARENT, "Raccoons", mask_of(HARD), Eye.ON, alpha=alpha_of(parent_soft())))
    if case in (Case.THIRD_OBJECT, Case.SPLIT_AGAIN):
        # A veil, or a matted hand, across the bottom end of the split line.
        veil = rect(40, 56, 60, 80)
        document.add(Row(OTHER, "Veil", mask_of(veil), Eye.ON,
                         alpha=alpha_of(np.minimum(feathered(veil), 140))))
    elif case is Case.CUT_BY_ANOTHER:
        hole = rect(40, 40, 56, 56)
        document.add(Row(CUTTER, "Hole", mask_of(hole), alpha=alpha_of(feathered(hole))))
        document.add_cut(CUT, PARENT, CUTTER)
    elif case is Case.CUTS_ANOTHER:
        under = rect(10, 10, 86, 86)
        document.add(Row(CUT_BASE, "Under", mask_of(under), Eye.ON,
                         alpha=alpha_of(feathered(under))))
        document.add_cut(CUT, CUT_BASE, PARENT)
    return document


def split_scene(case: Case) -> Document:
    document = scene(case)
    split(document, PARENT, halves(), (FIRST, SECOND))
    if case is Case.SPLIT_AGAIN:
        # The first piece again, along a horizontal line through the veil.
        again = np.where(HARD & SIDE, np.where(ys < 64, 1, 2), 0)
        split(document, FIRST, again, (FIRST + 10, FIRST + 11))
    return document


def rendered(document: Document, folder: Path, alpha=own_alpha) -> np.ndarray:
    recipe = compile_recipe(document, AssetStore(folder), alpha)
    return render_alpha(recipe, Crops())


def results(document: Document) -> np.ndarray:
    return np.array([[document.result(x, y) for x in range(SIZE)] for y in range(SIZE)])


def changed(before: np.ndarray, after: np.ndarray) -> str:
    miss = np.abs(before.astype(int) - after.astype(int))
    return f"{int((miss > 0).sum())} px changed, by up to {int(miss.max())}"


@pytest.mark.parametrize("case", list(Case), ids=[case.name.lower() for case in Case])
def test_split_changes_no_pixel_of_result_in_the_document(case: Case):
    before, after = results(scene(case)), results(split_scene(case))
    assert (before == after).all(), changed(before, after)


@pytest.mark.parametrize("case", list(Case), ids=[case.name.lower() for case in Case])
def test_split_changes_no_pixel_of_result_in_the_render(case: Case, tmp_path: Path):
    before = rendered(scene(case), tmp_path)
    after = rendered(split_scene(case), tmp_path)
    assert (before == after).all(), changed(before, after)


# ---------- refined edges: a piece counts alone only where its own refine shows ----------

def solved_from(result: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A stand-in refine of ``result``: a matte that fades evenly across every edge in its
    band, as ViTMatte does at a hard cut: what a piece refined alone gets along the line."""
    hard = result >= 128
    unknown = (window_count(hard, REACH - 1) > 0) & (window_count(~hard, REACH - 1) > 0)
    solved = np.where(unknown, feathered(hard), np.where(hard, 255, 0))
    return solved.astype(np.uint8), unknown


def refine(document: Document, scope: tuple[int, ...], folder: Path) -> dict[int, AcceptedEdge]:
    """Refine ``scope`` as the page reads it (SAM's edges), and hand each its edge back."""
    recipe = compile_recipe(document, AssetStore(folder))
    crops = Crops()
    solved, unknown = solved_from(render_alpha(recipe, crops))
    shares = hand_back(recipe.alone(scope), crops, WHOLE, solved, unknown, REACH)
    edges = edges_of(recipe, crops, shares, scope, np.ones((SIZE, SIZE), bool))
    found = {}
    for ident, edge in edges.items():
        x, y, width, height = edge.box
        found[ident] = AcceptedEdge(Alpha(x, y, width, height, edge.pixels), 0,
                                    segment_edges.own_basis(document, ident, 0), "key",
                                    "refined")
    return found


def each_refined_alone(document: Document, folder: Path) -> Document:
    """Fable's case: hide B and refine A, hide A and refine B, show both."""
    edges = {}
    for alone, hidden in ((FIRST, SECOND), (SECOND, FIRST)):
        trial = document.clone()
        trial.set_eye(hidden, Eye.OFF)
        trial.set_eye(alone, Eye.ON)
        edges.update(refine(trial, (alone,), folder))
    document = document.clone()
    document.accept_edges(edges)
    return document


def at_refined(document: Document, folder: Path) -> np.ndarray:
    shown, alpha = segment_edges.shown(document, own_alpha, no_coverage)
    return rendered(shown, folder, alpha)


def test_pieces_refined_each_alone_leave_no_see_through_line(tmp_path: Path):
    """Fable's flaw 1: a family filled as one would leave the line at 142-170."""
    document = each_refined_alone(split_scene(Case.ALONE), tmp_path)
    shown = at_refined(document, tmp_path)
    line = HARD & (ndimage.binary_dilation(SIDE, iterations=2) & ~ndimage.binary_erosion(
        SIDE, iterations=2)) & ~ndimage.binary_dilation(~HARD, iterations=4)
    worst = int(shown[line].min())
    assert worst >= 250, f"the split line shows through at {worst} of 255"


def test_off_keeps_the_family_after_one_piece_is_refined(tmp_path: Path):
    """At Off the pieces show their parent's edge, clipped: still one family there."""
    case = Case.THIRD_OBJECT
    before = rendered(scene(case), tmp_path)
    document = split_scene(case)
    document.accept_edges(refine(document, (FIRST,), tmp_path))
    after = rendered(document, tmp_path)
    assert (before == after).all(), changed(before, after)


def test_a_parents_clipped_refine_keeps_its_pieces_in_the_family(tmp_path: Path):
    """At Refined, a piece showing its parent's refine, clipped, fills seams as that parent
    did: Split changes no pixel there either."""
    document = scene(Case.THIRD_OBJECT)
    document.accept_edges(refine(document, (PARENT,), tmp_path))
    before = at_refined(document, tmp_path)
    split(document, PARENT, halves(), (FIRST, SECOND))
    edges = [document.rows[i].edge for i in (FIRST, SECOND)]
    assert {edge.clipped_from for edge in edges if edge is not None} == {PARENT}
    assert None not in edges
    after = at_refined(document, tmp_path)
    assert (before == after).all(), changed(before, after)


class Scope(Enum):
    BOTH_PIECES = "both pieces"
    THIRD_ONLY = "the third object only"


@pytest.mark.parametrize("scope", list(Scope), ids=[scope.name.lower() for scope in Scope])
def test_the_shares_recompose_to_the_refine_as_the_pieces_then_fill(scope: Scope,
                                                                    tmp_path: Path):
    """The refined rows count alone once their edges show; the rest keep their family. Handed
    back that way, the shares give the refine back within one level."""
    document = split_scene(Case.THIRD_OBJECT)
    refined = (FIRST, SECOND) if scope is Scope.BOTH_PIECES else (OTHER,)
    recipe = compile_recipe(document, AssetStore(tmp_path))
    crops = Crops()
    solved, unknown = solved_from(render_alpha(recipe, crops))
    after = recipe.alone(refined)
    shares = hand_back(after, crops, WHOLE, solved, unknown, REACH)
    miss = np.abs(recomposed(after, crops, WHOLE, shares).astype(int) - solved.astype(int))
    assert miss.max() <= 1, f"{int((miss > 1).sum())} px off, by up to {int(miss.max())}"


# ---------- what the pieces keep ----------

def test_each_piece_cut_from_another_has_its_own_put_back():
    document = split_scene(Case.CUTS_ANOTHER)
    cuts = {relation: (cut.base, cut.cutter) for relation, cut in document.cuts.items()}
    assert cuts == {30: (CUT_BASE, FIRST), 31: (CUT_BASE, SECOND)}
    document.restore(CUT_BASE, (30,))
    assert [cut.cutter for cut in document.cuts.values()] == [SECOND]


def test_a_cutter_of_the_parent_cuts_only_the_pieces_it_reaches():
    document = scene(Case.CUT_BY_ANOTHER)
    # The hole sits on the first disc, away from the line: only the first piece meets it.
    document.add(Row(CUTTER + 10, "Dot", mask_of(rect(18, 44, 22, 52))))
    document.add_cut(CUT + 1, PARENT, CUTTER + 10)
    split(document, PARENT, halves(), (FIRST, SECOND))
    cuts = sorted((cut.base, cut.cutter) for cut in document.cuts.values())
    assert cuts == [(FIRST, CUTTER), (FIRST, CUTTER + 10), (SECOND, CUTTER)]


def test_pieces_take_the_parents_place_eye_and_links():
    document = scene(Case.THIRD_OBJECT)
    document.add(Row(CUTTER, "Eye", mask_of(rect(58, 44, 62, 50)), Eye.ON))
    document.set_eye(PARENT, Eye.OFF)            # Eye returns with Raccoons now
    assert document.returns == {CUTTER: PARENT}
    document.order.remove(OTHER)
    document.order.append(OTHER)
    split(document, PARENT, halves(), (FIRST, SECOND))
    assert document.order == [FIRST, SECOND, CUTTER, OTHER]
    assert [document.rows[i].name for i in (FIRST, SECOND)] == ["Raccoons 1", "Raccoons 2"]
    assert all(document.eye(i) is Eye.OFF for i in (FIRST, SECOND))
    assert document.returns == {CUTTER: SECOND}, "it returns with the piece it lies in"


class Name(Enum):
    DEFAULT = "Object 1"
    CUSTOM = "Raccoons"


@pytest.mark.parametrize("name", list(Name), ids=[name.name.lower() for name in Name])
def test_names_number_on_from_the_highest_when_split_again(name: Name):
    document = Document(SIZE, SIZE)
    document.add(Row(PARENT, name.value, mask_of(HARD), alpha=alpha_of(parent_soft())))
    split(document, PARENT, halves(), (FIRST, SECOND))
    again = np.where(HARD & SIDE, np.where(ys < 48, 1, 2), 0)
    split(document, FIRST, again, (FIRST + 10, FIRST + 11))
    names = [document.rows[ident].name for ident in document.order]
    if name is Name.DEFAULT:
        assert names == ["Object 21", "Object 22", "Object 12"]
    else:
        assert names == ["Raccoons 3", "Raccoons 4", "Raccoons 2"]


def test_a_new_decode_makes_a_piece_whole_again():
    document = scene(Case.ALONE)
    decode = MaskAsset("parent.bits", (0, 0, SIZE, SIZE), 12, int(HARD.sum()), "parent.alpha8",
                       (0, 0, SIZE, SIZE))
    document.rows[PARENT] = replace(document.rows[PARENT], asset=decode)
    split(document, PARENT, halves(), (FIRST, SECOND))
    row = document.rows[FIRST]
    document.replace(FIRST, row.mask, row.alpha, row.asset)        # a stroke: the same decode
    assert document.family(FIRST) == PARENT
    document.replace(FIRST, row.mask, row.alpha, replace(decode, hit="clicked.bits"))
    assert document.rows[FIRST].partition is None and document.family(FIRST) is None


def test_a_third_objects_refine_hands_it_the_same_edge_after_a_split(tmp_path: Path):
    """The hand-back's seam test reads a family as one input, as Result fills it. Read as two
    rows, the split line became a seam there, and the veil lost 13 px of its edge to it."""
    before = refine(scene(Case.THIRD_OBJECT), (OTHER,), tmp_path)[OTHER]
    after = refine(split_scene(Case.THIRD_OBJECT), (OTHER,), tmp_path)[OTHER]
    assert after.alpha.width == before.alpha.width
    old, new = (np.frombuffer(edge.alpha.pixels, np.uint8) for edge in (before, after))
    assert (old == new).all(), changed(old, new)
