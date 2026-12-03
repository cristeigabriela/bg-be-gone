"""Segment's wording: the same glyph and verb on every surface, and when a badge may shrink."""
from __future__ import annotations

from dataclasses import dataclass

import pytest

import segment_words as words
from edgequality import Kernels, Phase
from segment_controller import Find, Restore, SetEye
from segment_document import Eye
from segment_paint import Edge, PaintSign
from segscene import PERSON, POCKET, SHIRT, person_scene


@dataclass(frozen=True)
class SizeCase:
    name: str
    labels: words.Labels
    shrink: words.Shrink
    target: words.Target
    rested_ms: float
    expected: words.Size


ALLOWED, NEVER = words.Shrink.ALLOWED, words.Shrink.NEVER


SAME, NEW = words.Target.SAME, words.Target.NEW


SIZE_CASES = [
    # The only case that shrinks: a plain keep, moving within its target.
    SizeCase("moving within one plain keep", words.Labels.AUTO, ALLOWED, SAME, 0,
             words.Size.GLYPH),
    # Every target change says the words.
    SizeCase("a new target shows in full", words.Labels.AUTO, ALLOWED, NEW, 0, words.Size.FULL),
    # Words never vanish while someone reads them.
    SizeCase("a rest brings the words back", words.Labels.AUTO, ALLOWED, SAME, 350,
             words.Size.FULL),
    SizeCase("a click that changes other eyes", words.Labels.AUTO, NEVER, SAME, 0,
             words.Size.FULL),
    SizeCase("Always full", words.Labels.ALWAYS_FULL, ALLOWED, SAME, 0, words.Size.FULL),
]


@pytest.mark.parametrize("case", SIZE_CASES, ids=lambda case: case.name)
def test_only_a_plain_keep_or_unkeep_shrinks(case):
    badge = words.Badge(words.KEEP, "Keep Dog", shrink=case.shrink)
    assert words.size(badge, case.labels, 5, 3, case.target, case.rested_ms) is case.expected


def test_put_back_names_every_cut_it_needs():
    document = person_scene()
    document.set_eye(PERSON, Eye.ON)
    document.add_cut(10, PERSON, SHIRT)
    document.add_cut(11, PERSON, POCKET)
    badge = words.badge(document, Restore(PERSON, (10, 11)))
    assert badge.line() == "↩ Put Shirt and Pocket back in Person"


def test_delete_names_the_cuts_it_takes_too():
    document = person_scene()
    document.set_eye(PERSON, Eye.ON)
    document.add_cut(10, PERSON, POCKET)
    assert words.delete_step(document, POCKET) == "Delete Pocket (also cut from Person)"


def test_the_edit_preview_says_what_changes():
    document = person_scene()
    assert words.edit_preview(document, SHIRT) == "Preview edit · doesn't change the result"
    document.set_eye(PERSON, Eye.ON)
    document.add_cut(10, PERSON, SHIRT)
    assert words.edit_preview(document, SHIRT) == "Preview edit · Shirt cuts Person"


def test_walk_badge_marks_its_level():
    document = person_scene()
    badge = words.walk_badge(document, (PERSON, SHIRT, POCKET), SHIRT)
    assert badge.line() == "◇◆◇ 2 of 3 · Shirt"


def test_find_badges():
    document = person_scene()
    assert words.badge(document, Find((1, 0))).line() == "＋ Find object here"
    assert words.badge(document, Find((1, 0), PERSON, (0, 0, 4, 1))).line() == "− Cut from Person"
    assert words.badge(document, SetEye(SHIRT, Eye.ON, inside=PERSON)).line() == \
        "＋ Keep too · inside Person"


def test_the_brush_pill_says_whole_disc_only_while_shift_is_held():
    assert words.brush_badge(PaintSign.IN, Edge.FOLLOW) == "＋"
    assert words.brush_badge(PaintSign.OUT, Edge.EXACT) == "− whole disc"


def test_a_cut_on_source_is_tagged_in_words():
    assert words.cut_tag(person_scene(), POCKET) == "− Pocket cut out"


@dataclass(frozen=True)
class RefiningCase:
    name: str
    phase: Phase
    kernels: Kernels
    done: int
    total: int
    expected: str


REFINING_CASES = [
    # The trimap and the band: before any tile.
    RefiningCase("preparing", Phase.PREPARE, Kernels.READY, 0, 0, "Refining Shirt · preparing"),
    RefiningCase("the band is out", Phase.BAND, Kernels.READY, 0, 0,
                 "Refining Shirt · preparing"),
    # The first GPU tiles compile the kernels: it says why it's slow.
    RefiningCase("the GPU's first run", Phase.REFINE, Kernels.COMPILING, 0, 8,
                 "Refining Shirt · preparing the GPU, first time only"),
    RefiningCase("tiles", Phase.REFINE, Kernels.READY, 3, 8, "Refining Shirt · 3 / 8 tiles"),
    RefiningCase("tiles not counted yet", Phase.REFINE, Kernels.READY, 0, 0, "Refining Shirt"),
    RefiningCase("loading ViTMatte", Phase.LOAD, Kernels.READY, 0, 0,
                 "Refining Shirt · loading ViTMatte"),
    # Bytes, the first time only.
    RefiningCase("downloading ViTMatte", Phase.DOWNLOAD, Kernels.READY, 2 << 20, 105 << 20,
                 "Refining Shirt · downloading ViTMatte · 2.0 MB of 105 MB"),
    RefiningCase("matching colors", Phase.COLORS, Kernels.READY, 4, 12,
                 "Refining Shirt · matching colors · 4 of 12"),
    # A phase this window doesn't know is working all the same.
    RefiningCase("a phase it doesn't know", Phase.WORKING, Kernels.READY, 0, 0,
                 "Refining Shirt"),
]


@pytest.mark.parametrize("case", REFINING_CASES, ids=lambda case: case.name)
def test_the_refine_footer_names_the_object_in_every_phase(case):
    document = person_scene()
    text = words.refining(document, (SHIRT,), case.phase, case.kernels, case.done, case.total)
    assert text == case.expected


def test_the_refine_footer_counts_objects_when_it_refines_several():
    text = words.refining(person_scene(), (PERSON, SHIRT), Phase.REFINE, Kernels.READY, 1, 4)
    assert text == "Refining 2 objects · 1 / 4 tiles"
