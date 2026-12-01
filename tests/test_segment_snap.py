"""Edge-following brush strokes in the worker (segment_snap, seg_snap).

A stroke that follows edges paints what its centre passed over, up to the
photo's next edge, and never past its brush radius. The fixtures are drawn
by testdata/make_brush_fixtures.py.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
from PIL import Image

import segment_paint as paint
import segment_snap
from segbinding import Clock, bind
from segment_binding import Tool
from segment_brush import SNAP_VERSION, SnapJob, Snapped
from segment_document import Alpha, Document, Eye, Row
from segment_geometry import HitMask
from segment_history import Outcome
from segment_paint import Edge, PaintSign, Stroke, stroke_mask
from segment_recipe import AssetStore, compile_recipe
from segment_render import Crops, render_alpha
from segscene import result_rows
from workerpipe import TESTDATA, WORKER

EDGE = TESTDATA / "brush-edge.png"        # brown stripes for x < 48, light grey past it
EDGE_X = 48
STRAND = TESTDATA / "brush-strand.png"    # a dark strand at x = 60 and 61, on light grey
STRAND_X = (60, 61)


def picture(path) -> np.ndarray:
    return segment_snap.picture_of(Image.open(path))


def covered(coverage: Alpha, width: int, height: int) -> np.ndarray:
    """A coverage over the whole photo: zero outside its box."""
    out = np.zeros((height, width), np.uint8)
    crop = np.frombuffer(coverage.pixels, np.uint8).reshape(coverage.height, coverage.width)
    out[coverage.y:coverage.y + coverage.height, coverage.x:coverage.x + coverage.width] = crop
    return out


def disc(stroke: Stroke, width: int, height: int) -> np.ndarray:
    """The stroke's exact disc over the whole photo, as the hard brush paints it."""
    mask = stroke_mask(stroke, width, height)
    out = np.zeros((height, width), bool)
    for y in range(mask.y, mask.y + mask.height):
        for x in range(mask.x, mask.x + mask.width):
            out[y, x] = mask.covers(x, y)
    return out


def test_paint_in_fills_up_to_an_edge_and_not_past_it():
    image = picture(EDGE)
    stroke = Stroke(PaintSign.IN, 18.0, ((38.5, 20.5), (38.5, 44.5)))
    painted = covered(segment_snap.snap(image, stroke), 96, 64)
    brush = disc(stroke, 96, 64)
    assert brush[:, EDGE_X + 2:].any(), "the brush's disc reaches past the outline"
    assert painted[:, :EDGE_X - 2][brush[:, :EDGE_X - 2]].min() == 255, (
        "every striped pixel of the object under the brush is painted, stripes and all")
    assert painted[:, EDGE_X + 2:].max() == 0, "nothing past the outline is painted"


def test_paint_out_leaves_a_strand_its_centre_never_crossed():
    image = picture(STRAND)
    stroke = Stroke(PaintSign.OUT, 20.0, ((50.5, 16.5), (50.5, 48.5)))
    painted = covered(segment_snap.snap(image, stroke), 96, 64)
    strand = painted[16:49, STRAND_X[0]:STRAND_X[1] + 1]
    assert strand.max() < 128, "the strand stays: its pixels keep more than half their alpha"
    assert painted[16:49, 44:57].min() == 255, "the background before the strand is cleared"


def test_on_a_flat_photo_the_stroke_is_the_hard_brush_exactly():
    image = np.full((64, 96, 3), 128, np.uint8)
    stroke = Stroke(PaintSign.IN, 12.5, ((20.0, 30.0), (70.0, 34.0)))
    painted = covered(segment_snap.snap(image, stroke), 96, 64)
    brush = disc(stroke, 96, 64)
    assert (painted == np.where(brush, 255, 0)).all(), (
        "with no edge to follow, every pixel of the disc is painted and nothing else")


@pytest.mark.parametrize("stroke", [
    # A curve over the outline: the fill follows the photo inside the disc.
    Stroke(PaintSign.IN, 15.0, ((30.0, 5.0), (52.0, 30.0), (40.0, 60.0))),
    # A stroke dragged past the photo's border: the disc is cut by the border too.
    Stroke(PaintSign.OUT, 22.0, ((-10.0, 30.0), (20.0, 70.0))),
    # A single click: one disc.
    Stroke(PaintSign.IN, 6.0, ((47.5, 31.5),)),
], ids=["curve-over-the-outline", "past-the-border", "one-click"])
def test_a_stroke_never_paints_past_its_brush_radius(stroke):
    image = picture(EDGE)
    painted = covered(segment_snap.snap(image, stroke), 96, 64)
    outside = painted[~disc(stroke, 96, 64)]
    assert outside.max(initial=0) == 0, "every painted pixel lies inside the brush's disc"


def test_a_long_stroke_worked_out_in_stretches_matches_one_piece():
    """Stretches are a speed-up only: a stroke split into them paints as one piece would."""
    image = picture(EDGE)
    points = tuple((10.0 + 7.0 * k, 20.0 + (k % 3) * 9.0) for k in range(12))
    stroke = Stroke(PaintSign.IN, 4.0, points)
    assert len(paint.stretches(stroke)) > 1, "the stroke is long enough to split"
    painted = covered(segment_snap.snap(image, stroke), 96, 64)
    brush = disc(stroke, 96, 64)
    assert (painted[~brush] == 0).all() and painted[brush].any()


# A drag down and across the edge fixture's outline at x = 48, a point every 2 pixels or so:
# at radius 5 it closes several stretches before its release.
DRAG = tuple((30.5 + 0.8 * k + 6.0 * np.sin(k / 4.0), 6.5 + 1.6 * k) for k in range(34))
DRAG_RADIUS = 5.0
FRAME_MS = 16.0     # the drag's motions come a frame apart, on the binding's clock


@pytest.mark.parametrize(("path", "stroke"), [
    # A long curve over the outline, in many stretches.
    (EDGE, Stroke(PaintSign.IN, DRAG_RADIUS, DRAG)),
    # A stroke dragged past the photo's border: some stretches are cut by it.
    (EDGE, Stroke(PaintSign.OUT, 6.0, tuple((-10.0 + 2.5 * k, 30.0 + 2.0 * k)
                                            for k in range(24)))),
    # Paint out beside a strand: soft pixels where stretches overlap.
    (STRAND, Stroke(PaintSign.OUT, 7.0, tuple((52.5 + (k % 2), 4.5 + 2.5 * k)
                                              for k in range(24)))),
], ids=["curve-over-the-outline", "past-the-border", "beside-a-strand"])
def test_a_strokes_stretches_snapped_one_by_one_merge_to_its_whole_snap(path, stroke):
    """The window asks for one stretch at a time and merges them: the worker's bytes exactly."""
    image = picture(path)
    pieces = paint.stretches(stroke)
    assert len(pieces) > 2, "the stroke is long enough to split"
    merged = paint.merge(segment_snap.snap(image, piece) for piece in pieces)
    assert merged == segment_snap.snap(image, stroke), "every byte as the whole stroke's snap"


def answer_snaps(binding, work, image, answered: set) -> None:
    """Answer every SnapJob sent and not canceled, once each, worked out in this process."""
    for job in list(work.snaps):
        if job.serial not in answered and job not in work.canceled:
            answered.add(job.serial)
            binding.snapped(job, Snapped(segment_snap.snap(image, job.stroke)))


@pytest.mark.parametrize("sign", [PaintSign.IN, PaintSign.OUT], ids=["paint-in", "paint-out"])
def test_a_stroke_snapped_while_dragged_applies_the_bytes_of_its_whole_snap(sign):
    """Preview and Save paint the same bytes: those the worker's snap of the whole stroke gives.

    The drag's answers come a frame late, as a worker's would; the release
    leaves only the last stretch to work out.
    """
    image = picture(EDGE)
    # An object over x = 20 to 39 of every row, with a soft column at its right side.
    hard = HitMask.from_rows(20, 0, [[True] * 20] * 64)
    edge = Alpha(20, 0, 20, 64, (bytes([255] * 19) + bytes([140])) * 64)
    document = Document(96, 64)
    document.add(Row(1, "Object", hard, Eye.ON, alpha=edge))
    clock = Clock()
    binding, work = bind(document, clock=clock)
    binding.begin_edit(1)
    binding.set_tool(Tool.PAINT_IN if sign is PaintSign.IN else Tool.PAINT_OUT)
    assert binding.editing is not None, "begin_edit opened Edit shape on the object"
    binding.editing.radius = DRAG_RADIUS
    binding.press(DRAG[0], DRAG[0])
    answered: set = set()
    for point in DRAG[1:]:
        answer_snaps(binding, work, image, answered)
        clock.now += FRAME_MS
        binding.drag(point, point)
    asked_while_dragging = len(work.snaps)
    assert asked_while_dragging > len(paint.stretches(Stroke(sign, DRAG_RADIUS, DRAG))) - 1, (
        "every closed stretch, and the open one, went out while the stroke was drawn")
    answer_snaps(binding, work, image, answered)
    binding.release(DRAG[-1], DRAG[-1])
    assert len(work.snaps) - asked_while_dragging == 1, "only the last stretch is left at release"
    answer_snaps(binding, work, image, answered)
    assert binding.apply_edit() is Outcome.APPLIED
    stroke = Stroke(sign, DRAG_RADIUS, (*DRAG, DRAG[-1]))
    whole = segment_snap.snap(image, stroke)
    expected = paint.paint(hard, edge, [stroke], 96, 64, lambda s: whole)
    painted = binding.document.rows[1]
    assert (painted.mask, painted.alpha) == expected, "every pixel the same as the whole snap's"


def test_a_stroke_answers_over_the_pipe_with_the_same_bytes_as_in_process(worker):
    """The worker's seg_snap, from another process, is snap's own answer, byte for byte."""
    stroke = Stroke(PaintSign.IN, 18.0, ((38.5, 20.5), (38.5, 44.5)))
    job = SnapJob(1, stroke)
    worker.send({**job.request(str(EDGE)), "id": 7})
    reply = worker.next_reply()
    assert reply["type"] == "seg_snap" and reply["version"] == SNAP_VERSION, reply
    answer = job.answer(reply)
    assert isinstance(answer, Snapped)
    assert answer.coverage == segment_snap.snap(picture(EDGE), stroke), (
        "the same photo and stroke give the same coverage in any process")


def test_an_exact_strokes_json_comes_back_the_same():
    stroke = Stroke(PaintSign.OUT, 3.25, ((1.5, 2.5), (4.0, 8.0)), Edge.EXACT)
    assert Stroke.from_json(stroke.to_json()) == stroke


def test_a_stroke_answers_while_a_find_all_holds_sam(start_worker, tmp_path):
    """The brush lane runs beside the worker thread: a stroke never waits for a Find all."""
    w = start_worker({**os.environ, "BGBG_TEST_HOLD": "decode"}, command=[
        sys.executable, str(TESTDATA / "standin_seg_worker.py"), str(WORKER.parent)])
    reply, _ = w.ask({"op": "seg_load", "input": str(TESTDATA / "subject.png"),
                      "maskdir": str(tmp_path)}, until={"seg_ready", "error"})
    assert reply["type"] == "seg_ready", reply.get("message")
    scan = w.send({"op": "seg_everything"})
    while True:
        held = w.next_reply()
        if held["type"] == "probe_hold" and held.get("what") == "decode":
            break
    job = SnapJob(1, Stroke(PaintSign.IN, 8.0, ((128.5, 128.5),)))
    snap = w.send(job.request(str(TESTDATA / "subject.png")))
    while True:
        answered = w.next_reply()
        assert answered.get("id") != scan, "the scan was held all along"
        if answered.get("id") == snap:
            break
    assert answered["type"] == "seg_snap", answered.get("message")
    w.write({"op": "cancel", "id": scan})


@pytest.mark.parametrize("sign", [PaintSign.IN, PaintSign.OUT], ids=["paint-in", "paint-out"])
def test_a_snapped_stroke_renders_the_same_bytes_in_the_window_and_the_worker(sign, tmp_path):
    """Result on screen (the window's scalar result) and Save (the worker's tiled render) agree.

    The window paints the worker's coverage into the row; the worker renders the row's crops.
    """
    stroke = Stroke(sign, 18.0, ((38.5, 20.5), (38.5, 44.5)))
    coverage = segment_snap.snap(picture(EDGE), stroke)
    # An object over x = 20 to 39 of every row, with a soft column at its right side.
    hard = HitMask.from_rows(20, 0, [[True] * 20] * 64)
    edge = Alpha(20, 0, 20, 64, (bytes([255] * 19) + bytes([140])) * 64)
    shaped, soft = paint.paint(hard, edge, [stroke], 96, 64, lambda s: coverage)
    document = Document(96, 64)
    document.add(Row(1, "Object", shaped, Eye.ON, alpha=soft))
    worker = render_alpha(compile_recipe(document, AssetStore(tmp_path)), Crops()).tolist()
    assert worker == result_rows(document), "every pixel the same byte in both"
    assert soft != edge, "the stroke changed the object"
