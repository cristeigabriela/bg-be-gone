"""Edit shape's edge-following strokes in the binding: asking for coverage, waiting, painting it.

The worker's coverage arrives as seg_snap answers (segment_brush). Here the
fake worker records each SnapJob and the test answers it, as the page would.
"""
from __future__ import annotations

from segbinding import at, bind
from segment_binding import Tool
from segment_brush import Failed, Snapped, SnapWorkerError
from segment_document import Alpha
from segment_history import Outcome
from segment_paint import Edge, PaintSign
from segscene import SHIRT, person_scene

# Shirt covers x = 3 to 17 of the 32 x 1 person scene. A stroke at x = 20, radius 3,
# covers 17 to 23 as a whole disc.
STROKE_AT = 20
RADIUS = 3.0
DISC = range(17, 24)
# What the worker answers for it: the shirt's colour runs on to x = 19, x = 20 is mixed,
# and past it is another colour.
COVERAGE = Alpha(17, 0, 7, 1, bytes([255, 255, 255, 128, 0, 0, 0]))
FOLLOWED = range(17, 21)        # the pixels COVERAGE gives half or more


def painted_in(edge: Edge = Edge.FOLLOW, on_notice=lambda text: None):
    """Shirt in Edit shape, one Paint in stroke at STROKE_AT released."""
    binding, work = bind(person_scene(), on_notice=on_notice)
    binding.begin_edit(SHIRT)
    binding.set_tool(Tool.PAINT_IN)
    binding.editing.radius = RADIUS
    binding.set_brush_edge(edge)
    binding.press(at(STROKE_AT), at(STROKE_AT))
    binding.release(at(STROKE_AT), at(STROKE_AT))
    return binding, work


def covered(binding) -> list[int]:
    return [x for x in range(32) if binding.document.hard(SHIRT).covers(x, 0)]


def test_apply_waits_for_a_strokes_coverage_then_keeps_the_pixels_it_follows():
    binding, work = painted_in()
    (job,) = work.snaps
    assert job.stroke.edge is Edge.FOLLOW and job.stroke.sign is PaintSign.IN
    assert binding.apply_edit() is Outcome.IGNORED and binding.editing is not None, (
        "Apply waits: the stroke still paints its whole disc")
    binding.snapped(job, Snapped(COVERAGE))
    assert binding.editing is None, "the coverage came, so the waiting Apply went through"
    assert covered(binding) == list(range(3, FOLLOWED.stop)), (
        "the shirt grew to where the photo's colour changes, not to the disc's rim")


def test_a_shift_stroke_paints_the_whole_disc_and_asks_the_worker_nothing():
    binding, work = painted_in(Edge.EXACT)
    assert work.snaps == [], "a whole-disc stroke needs no coverage"
    assert binding.apply_edit() is Outcome.APPLIED
    assert covered(binding) == list(range(3, DISC.stop)), "every pixel of the disc"


def test_a_stroke_out_at_a_worker_restart_asks_the_next_worker_and_drops_the_old_answer():
    binding, work = painted_in()
    (lost,) = work.snaps
    binding.worker_lost()
    (_, again) = work.snaps
    assert again.stroke == lost.stroke and again != lost, "the stroke asks the next worker"
    assert binding.snapped(lost, Snapped(Alpha(17, 0, 7, 1, bytes([255] * 7)))) is \
        Outcome.IGNORED, "an answer to the lost request never paints"
    binding.apply_edit()
    assert binding.editing is not None, "Apply still waits for the new answer"
    binding.snapped(again, Snapped(COVERAGE))
    assert covered(binding) == list(range(3, FOLLOWED.stop))


def test_a_stroke_the_worker_couldnt_follow_paints_the_whole_disc_and_says_so():
    notices = []
    binding, work = painted_in(on_notice=notices.append)
    (job,) = work.snaps
    binding.apply_edit()
    binding.snapped(job, Failed(SnapWorkerError("out of memory")))
    assert binding.editing is None, "a failed stroke doesn't hold Apply"
    assert covered(binding) == list(range(3, DISC.stop)), "it paints its whole disc"
    assert notices and "couldn't follow the edges" in notices[0]


def test_an_undone_and_redone_stroke_paints_its_coverage_without_asking_again():
    binding, work = painted_in()
    (job,) = work.snaps
    binding.snapped(job, Snapped(COVERAGE))
    binding.undo()
    binding.redo()
    assert work.snaps == [job], "the coverage is kept under the stroke"
    assert binding.apply_edit() is Outcome.APPLIED
    assert covered(binding) == list(range(3, FOLLOWED.stop))
