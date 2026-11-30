"""SAM's 2x2 checker taken out of its low-res logits near 0, before they're scaled up."""
import enum

import numpy as np
import pytest

import segmentation as seg

ON, OFF = 8.0, -8.0
SHAPE = (192, 256)


def checker(shape, amplitude):
    """SAM's checker: -amplitude and +amplitude by turns, cell by cell."""
    rows, cols = np.indices(shape)
    return np.where((rows + cols) % 2 == 0, -amplitude, amplitude).astype(np.float32)


def lone_cells(low):
    """Cells whose sign differs from all four side neighbours': the checker's dots."""
    inside = np.pad(low > 0, 1, mode="edge")
    cell = inside[1:-1, 1:-1]
    return int(np.count_nonzero((cell != inside[:-2, 1:-1]) & (cell != inside[2:, 1:-1])
                                & (cell != inside[1:-1, :-2]) & (cell != inside[1:-1, 2:])))


def unsure_edge():
    """An object whose right edge SAM is unsure of: a gentle fall across it, checkered.

    The fall is 1 a cell, from +4 down to -4, and crosses 0 between
    columns 127 and 128.
    """
    fall = np.clip(127.5 - np.arange(SHAPE[1], dtype=np.float32), -4.0, 4.0)
    return np.broadcast_to(fall, SHAPE) + checker(SHAPE, 1.5)


def test_an_unsure_edge_loses_its_dots():
    low = unsure_edge()
    assert lone_cells(low) > 0, "the fixture has a dotted fringe to take out"
    assert lone_cells(seg.smooth_logits(low)) == 0, "no checker dot is left at the edge"


def test_an_unsure_edge_stays_where_its_fall_crosses_0():
    out = seg.smooth_logits(unsure_edge())
    assert (out[:, :128] > 0).all() and (out[:, 128:] < 0).all(), \
        "the edge is straight, between columns 127 and 128 as the fall puts it"


def test_a_sure_edge_is_left_exactly_as_it_was():
    """A sure edge's cells are all far from 0, checker and all: none of them changes."""
    low = np.full(SHAPE, OFF, np.float32)
    low[40:150, 60:200] = ON
    low += checker(SHAPE, 1.0)
    assert np.array_equal(seg.smooth_logits(low), low)


class Strand(enum.Enum):
    """Which way a strand one cell wide runs."""

    ROW = "row"
    COLUMN = "column"
    DIAGONAL = "diagonal"      # corner to corner, as #34's cable

    def draw(self):
        """The strand, as sure as an object, through a sure background."""
        low = np.full(SHAPE, OFF, np.float32)
        for i in range(30, 90):
            y, x = {Strand.ROW: (60, i), Strand.COLUMN: (i, 60), Strand.DIAGONAL: (i, i)}[self]
            low[y, x] = ON
        return low


@pytest.mark.parametrize("strand", [
    pytest.param(Strand.ROW, id="row"),
    pytest.param(Strand.COLUMN, id="column"),
    # #34's cable. A mean over every cell would take it out; this one is sure.
    pytest.param(Strand.DIAGONAL, id="diagonal"),
])
def test_a_strand_sam_is_sure_of_stays_whole(strand):
    low = strand.draw()
    assert np.array_equal(seg.smooth_logits(low), low), "no cell of it is near 0, so none changes"
