"""Which refine each object shows, and what a refine reads (segment_edges).

An object keeps its accepted refine with k, the strokes it read. Strokes
after k paint on top of it; a refine of a neighbor reads it with its first k
strokes only; a change to its own shape takes it off.
"""
from __future__ import annotations

from enum import Enum
from pathlib import Path

import pytest

import segment_edges as edges
import segment_paint as paint
from segment_controller import AcceptEdges
from segment_document import AcceptedEdge, Alpha, Document, Draft, Eye, MaskAsset, Override, Row
from segment_geometry import HitMask
from segment_history import Command, History
from segment_paint import Edge, PaintSign, Stroke
from segscene import block, soft_block

WIDTH, HEIGHT = 16, 4
SHAPE, LEFT, RIGHT, GROUP = 1, 2, 3, 9
SOLID = (255,) * WIDTH
REFINED = (200,) * WIDTH
"""The refine's edge in these cases: 200 everywhere, unlike anything a stroke leaves."""
# Exact strokes, one pixel across (radius 0.5), down columns 3 and 10.
OUT_AT_3 = Stroke(PaintSign.OUT, 0.5, ((3.0, 0.0), (3.0, 3.0)), Edge.EXACT)
OUT_AT_10 = Stroke(PaintSign.OUT, 0.5, ((10.0, 0.0), (10.0, 3.0)), Edge.EXACT)


def no_coverage(stroke: Stroke) -> Alpha | None:
    return None


def decoded(folder: Path) -> tuple[HitMask, Alpha, MaskAsset]:
    """A decode of the whole strip: its hard mask, its soft edge and its files."""
    mask = block(0, 0, WIDTH, HEIGHT)
    alpha = soft_block(0, 0, SOLID, HEIGHT)
    (folder / "hit.bin").write_bytes(mask.bits)
    (folder / "alpha.bin").write_bytes(alpha.pixels)
    asset = MaskAsset(str(folder / "hit.bin"), (0, 0, WIDTH, HEIGHT), mask.stride, mask.area,
                      str(folder / "alpha.bin"), (0, 0, WIDTH, HEIGHT))
    return mask, alpha, asset


def stroked(document: Document, ident: int, strokes: tuple[Stroke, ...]) -> None:
    """``strokes`` painted on a row's decode, as Edit shape's Apply leaves it."""
    row = document.row(ident)
    mask, alpha = paint.paint(row.original or row.mask, soft_block(0, 0, SOLID, HEIGHT),
                              list(strokes), WIDTH, HEIGHT)
    document.replace(ident, mask, alpha, row.asset)
    document.remember_draft(ident, Draft(strokes=strokes))


def refined(document: Document, ident: int, k: int) -> AcceptedEdge:
    return AcceptedEdge(soft_block(0, 0, REFINED, HEIGHT), k,
                        edges.own_basis(document, ident, k), "key", "refined")


def one_shape(folder: Path, strokes: tuple[Stroke, ...] = ()) -> Document:
    document = Document(WIDTH, HEIGHT)
    mask, alpha, asset = decoded(folder)
    document.add(Row(SHAPE, "Shape", mask, Eye.ON, alpha=alpha, asset=asset))
    if strokes:
        stroked(document, SHAPE, strokes)
    return document


def first_row(alpha: Alpha | None) -> list[int]:
    assert alpha is not None
    return list(alpha.pixels[:alpha.width])


def test_a_stroke_after_k_paints_on_top_of_the_refined_edge(tmp_path):
    document = one_shape(tmp_path, (OUT_AT_3,))
    document.accept_edges({SHAPE: refined(document, SHAPE, 1)})
    stroked(document, SHAPE, (OUT_AT_3, OUT_AT_10))
    shown, alpha_of = edges.shown(document, lambda row: row.alpha, no_coverage)
    pixels = first_row(alpha_of(shown.row(SHAPE)))
    assert pixels[10] == 0, "the stroke on top took its pixel out"
    assert pixels[3] == 200, "the stroke the refine read stays as the refine left it"
    assert pixels[0] == 200


class Since(Enum):
    """What happened to the shape since its refine."""

    NOTHING = "nothing"
    A_STROKE_ON_TOP = "a stroke on top"
    ITS_STROKE_UNDONE = "the stroke it read is gone"
    A_NEW_DECODE = "a new decode"


class Shows(Enum):
    """Which edge the shape shows."""

    ITS_REFINE = "its refined edge"
    SAMS = "SAM's edge"


@pytest.mark.parametrize(
    "since, shows",
    [(Since.NOTHING, Shows.ITS_REFINE), (Since.A_STROKE_ON_TOP, Shows.ITS_REFINE),
     (Since.ITS_STROKE_UNDONE, Shows.SAMS), (Since.A_NEW_DECODE, Shows.SAMS)],
    ids=[
        # The refine shows as it was accepted.
        "unchanged",
        # Painted on top: still its refine.
        "stroke-on-top-keeps-it",
        # Fewer strokes than it read: its shape isn't the one refined.
        "stroke-undone-hides-it",
        # New points or another SAM shape: its own shape changed.
        "new-decode-hides-it",
    ],
)
def test_an_edge_shows_until_its_own_shape_changes(tmp_path, since, shows):
    document = one_shape(tmp_path, (OUT_AT_3,))
    document.accept_edges({SHAPE: refined(document, SHAPE, 1)})
    if since is Since.A_STROKE_ON_TOP:
        stroked(document, SHAPE, (OUT_AT_3, OUT_AT_10))
    elif since is Since.ITS_STROKE_UNDONE:
        stroked(document, SHAPE, ())
    elif since is Since.A_NEW_DECODE:
        other = tmp_path / "other"
        other.mkdir()
        mask, alpha, asset = decoded(other)
        document.replace(SHAPE, mask, alpha, asset)
    edge = edges.shown_edge(document, SHAPE)
    assert (Shows.SAMS if edge is None else Shows.ITS_REFINE) is shows


def test_a_refine_reads_an_edged_shape_with_its_first_k_strokes_only(tmp_path):
    """A stroke on top changes nothing a neighbor's refine reads (PLAN D2)."""
    document = one_shape(tmp_path, (OUT_AT_3, OUT_AT_10))
    read = edges.basis(document, {SHAPE: 1}, lambda row: soft_block(0, 0, SOLID, HEIGHT),
                       no_coverage)
    row = read.row(SHAPE)
    pixels = first_row(row.alpha)
    assert (pixels[3], pixels[10]) == (0, 255), "the first stroke in, the one on top not"
    assert len(edges.replayed_strokes(row)) == 1
    assert document.row(SHAPE).alpha != row.alpha, "the document itself is untouched"


def test_a_groups_refined_layer_lies_over_the_edits_it_read_and_under_later_ones(tmp_path):
    document = Document(WIDTH, HEIGHT)
    document.add(Row(LEFT, "Left", block(0, 0, 8, HEIGHT), Eye.ON))
    document.add(Row(RIGHT, "Right", block(8, 0, 8, HEIGHT), Eye.ON))
    document.combine(GROUP, "Group", (LEFT, RIGHT))
    whole = block(0, 0, WIDTH, HEIGHT)
    document.override(GROUP, Override(whole, whole, soft_block(0, 0, SOLID, HEIGHT)))
    document.accept_edges({GROUP: refined(document, GROUP, 1)})
    later = block(10, 0, 1, HEIGHT)
    document.override(GROUP, Override(later, HitMask.from_rows(10, 0, [[False]] * HEIGHT)))
    shown, _alpha_of = edges.shown(document, lambda row: row.alpha, no_coverage)
    pixels = first_row(shown.coverage(GROUP))
    assert pixels[0] == 200, "the refined layer over the edit it read"
    assert pixels[10] == 0, "the edit after it stays on top"


def test_accepting_edges_is_one_undo_step(tmp_path):
    document = one_shape(tmp_path)
    history = History(document)
    edge = refined(document, SHAPE, 0)
    history.record(Command(AcceptEdges(((SHAPE, edge),)).apply, (SHAPE,)))
    assert history.document.row(SHAPE).edge == edge
    history.undo()
    assert history.document.row(SHAPE).edge is None
