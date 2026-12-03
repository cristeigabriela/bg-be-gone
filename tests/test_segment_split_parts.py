"""Split mode's parts (segment_split): islands, specks, marks, the rest mark, drags and cut
lines, with a stand-in for SAM's shapes."""
from __future__ import annotations

from enum import Enum

import numpy as np
import pytest

from segment_split import REST, Drag, Mark, split
from segment_splitting import PartKind, RestMark

SIZE = 64
PHOTO = 1000 * 1000          # the photo is large: specks are under 64 px


def disc(cx: float, cy: float, r: float) -> np.ndarray:
    ys, xs = np.mgrid[0:SIZE, 0:SIZE]
    return (xs - cx) ** 2 + (ys - cy) ** 2 < r ** 2


# Two touching shapes, as SAM tells them apart: each alone, or both at once.
TOP, BOTTOM = disc(32, 20, 13), disc(32, 44, 13)
PAIR = TOP | BOTTOM


class Shapes:
    """A stand-in decoder: a click in TOP or BOTTOM answers both together (the largest)
    and that one alone; a click anywhere else answers nothing that holds it."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[int, int], tuple[tuple[int, int], ...]]] = []

    def __call__(self, point, others):
        self.calls.append((point, tuple(others)))
        x, y = point
        alone = TOP if TOP[y, x] else BOTTOM if BOTTOM[y, x] else np.zeros_like(TOP)
        return [(0.9, np.where(PAIR, 8.0, -8.0)), (0.8, np.where(alone, 8.0, -8.0))]


def first(mask: np.ndarray) -> str:
    y, x = np.argwhere(mask)[0]
    return f"island:{x},{y}"


def parts_of(answer):
    return {part.ident: answer.labels == part.label for part in answer.parts}


def test_separate_pieces_are_parts_with_no_click():
    left, right = disc(16, 32, 8), disc(48, 32, 8)
    decoder = Shapes()
    answer = split(left | right, [], [], decoder, PHOTO)
    assert [part.ident for part in answer.parts] == [first(left), first(right)], (
        "each named by its first pixel, in raster order")
    assert decoder.calls == []


def test_a_speck_joins_the_nearest_part_until_a_click_promotes_it():
    body, speck = disc(20, 32, 10), disc(40, 32, 2)
    answer = split(body | speck, [], [], Shapes(), PHOTO)
    assert len(answer.parts) == 1 and (answer.labels[speck] == 1).all()
    answer = split(body | speck, [Mark("m", 40, 32)], [], Shapes(), PHOTO)
    assert [part.ident for part in answer.parts] == [first(body), "m"]


class Clicks(Enum):
    ONE = "one click: the rest mark takes what's left"
    EACH = "a click on each: no rest mark"


@pytest.mark.parametrize("clicks", list(Clicks), ids=[c.name.lower() for c in Clicks])
def test_touching_shapes_split_by_their_marks(clicks: Clicks):
    marks = [Mark("a", 32, 20)] + ([Mark("b", 32, 44)] if clicks is Clicks.EACH else [])
    answer = split(PAIR, marks, [], Shapes(), PHOTO)
    found = parts_of(answer)
    second = f"{REST}:a" if clicks is Clicks.ONE else "b"
    assert list(found) == ["a", second]
    assert (found["a"] == TOP).all() and (found[second] == (BOTTOM & ~TOP)).all(), (
        "the largest shape holds both: the 10% rule skips it")
    rest = PartKind.REST if clicks is Clicks.ONE else PartKind.CLICK
    assert [part.kind for part in answer.parts] == [PartKind.CLICK, rest]


def test_other_shape_switches_a_marks_shape():
    answer = split(PAIR, [Mark("a", 32, 20, shape=0)], [], Shapes(), PHOTO)
    part = answer.parts[0]
    assert (len(answer.parts), part.shapes, part.shape) == (1, 2, 0), "both, and no rest"


def test_a_repaint_drag_gives_its_pixels_to_its_part_after_every_decode():
    paint = Drag(((32, 28), (32, 36)), 3.0, "a")
    answer = split(PAIR, [Mark("a", 32, 20), Mark("b", 32, 44)], [paint], Shapes(), PHOTO)
    found = parts_of(answer)
    assert found["a"][34, 32] and not found["b"][34, 32]


class Neck(Enum):
    WIDE = 9
    ONE_PIXEL = 1


@pytest.mark.parametrize("neck", list(Neck), ids=[n.name.lower() for n in Neck])
def test_a_cut_line_across_the_object_makes_each_side_a_part(neck: Neck):
    shape = disc(16, 32, 10) | disc(48, 32, 10)
    shape[32 - neck.value // 2:32 + neck.value // 2 + 1, 16:48] = True
    line = Drag(((32.5, 0.0), (32.5, 63.0)), 1.0)
    decoder = Shapes()
    answer = split(shape, [], [line], decoder, PHOTO)
    assert len(answer.parts) == 2 and decoder.calls == [], "no SAM"
    left, right = (answer.labels == part.label for part in answer.parts)
    assert (left | right == shape).all() and not (left & right).any()
    assert left[:, :32].sum() == (shape[:, :32]).sum(), "the line's pixels go to their side"


def test_territories_share_every_pixel_once():
    answer = split(PAIR, [Mark("a", 32, 20)], [], Shapes(), PHOTO)
    labels = {part.label for part in answer.parts}
    assert set(np.unique(answer.territory)) == labels
    assert ((answer.territory == answer.labels) | (answer.labels == 0)).all()


def test_an_accepted_rest_mark_keeps_its_part():
    suggested = split(PAIR, [Mark("a", 32, 20)], [], Shapes(), PHOTO)
    rest = suggested.parts[1]
    assert rest.kind is PartKind.REST and rest.mark is not None
    accepted = split(PAIR, [Mark("a", 32, 20), Mark("b", *rest.mark)], [], Shapes(), PHOTO)
    assert [part.kind for part in accepted.parts] == [PartKind.CLICK, PartKind.CLICK]
    assert (parts_of(accepted)["b"] == parts_of(suggested)[rest.ident]).all(), (
        "a real mark on the rest mark's spot takes the same part")


def test_a_declined_rest_mark_leaves_the_click_its_whole_island():
    answer = split(PAIR, [Mark("a", 32, 20, rest=RestMark.DECLINED)], [], Shapes(), PHOTO)
    assert [part.ident for part in answer.parts] == ["a"]
    assert (answer.labels == 1).sum() == PAIR.sum()
