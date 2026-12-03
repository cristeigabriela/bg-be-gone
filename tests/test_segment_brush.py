"""Edit shape's edge-following strokes in the binding: asking for coverage, waiting, painting it.

The worker's coverage arrives as seg_snap answers (segment_brush). Here the
fake worker records each SnapJob and the test answers it, as the page would.
"""
from __future__ import annotations

import segment_paint as paint
from segbinding import Clock, at, bind
from segment_binding import Tool
from segment_brush import Failed, Snapped, SnapWorkerError
from segment_document import Alpha, Document, Eye, Row
from segment_history import Outcome
from segment_paint import Edge, PaintSign, Stroke, stroke_mask
from segscene import SHIRT, block, person_scene, soft_block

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


HALF_OUT_AT = 10
"""A shirt pixel a Paint out stroke's coverage takes half of: 255 becomes 127."""
HALF_OUT = Alpha(HALF_OUT_AT, 0, 1, 1, bytes([128]))


def stroke_at(binding, tool: Tool, x: int, edge: Edge) -> None:
    binding.set_tool(tool)
    binding.editing.radius = 0.5
    binding.set_brush_edge(edge)
    binding.press(at(x), at(x))
    binding.release(at(x), at(x))


def test_a_reedit_paints_only_its_new_strokes_onto_a_shape_that_holds_the_old_ones():
    """An Edit starts from the row as applied, its strokes already in: they paint once."""
    binding, work = bind(person_scene())
    binding.begin_edit(SHIRT)
    stroke_at(binding, Tool.PAINT_OUT, HALF_OUT_AT, Edge.FOLLOW)
    (job,) = work.snaps
    binding.snapped(job, Snapped(HALF_OUT))
    binding.apply_edit()
    once = binding.document.rows[SHIRT].alpha.at(HALF_OUT_AT, 0)

    binding.begin_edit(SHIRT)
    stroke_at(binding, Tool.PAINT_IN, 28, Edge.EXACT)   # far from the first stroke
    assert binding.apply_edit() is Outcome.APPLIED
    again = binding.document.rows[SHIRT].alpha.at(HALF_OUT_AT, 0)

    assert once == 127, "the first Apply took half the pixel"
    assert again == once, "the second Edit painted the first stroke again: 127 -> 63"


LEFT, RIGHT, BOTH = 1, 2, 9
# Left's hard mask is x 3-8 and Right's 9-14, each with SAM's feather outside it.
LEFT_FEATHER = (0, 7, 59, 255, 255, 255, 255, 255, 255, 196, 59, 7)
RIGHT_FEATHER = (7, 59, 196, 255, 255, 255, 255, 255, 255, 59, 7, 0)


def test_a_stroke_inside_a_group_keeps_its_soft_outline():
    """Edit starts a group from its soft coverage, so Apply changes only what it painted."""
    document = Document(20, 1)
    document.add(Row(LEFT, "Left", block(3, 0, 6, 1), Eye.ON,
                     alpha=soft_block(0, 0, LEFT_FEATHER, 1)))
    document.add(Row(RIGHT, "Right", block(9, 0, 6, 1), Eye.ON,
                     alpha=soft_block(6, 0, RIGHT_FEATHER, 1)))
    document.combine(BOTH, "Both", (LEFT, RIGHT))
    binding, _ = bind(document)
    before = [binding.document.result(x, 0) for x in range(20)]

    binding.begin_edit(BOTH)
    stroke_at(binding, Tool.PAINT_OUT, 11, Edge.EXACT)
    assert binding.apply_edit() is Outcome.APPLIED
    after = [binding.document.result(x, 0) for x in range(20)]

    assert after[:3] == before[:3] == [0, 7, 59], "the feather far from the stroke stays"
    assert after[11] == 0, "the stroke took its pixel"
    assert [x for x in range(20) if after[x] != before[x]] == [11], "and only that one"


# ---------- a stroke snapped while it's dragged ----------

# A drag from x = 2 to x = 28, a point every 2 pixels. At radius 3 a stretch is 12 pixels of
# path, so stretches close at x = 14 (PATH[6]) and x = 26 (PATH[12]).
PATH = tuple(at(x) for x in range(2, 29, 2))
FIRST_CLOSES, SECOND_CLOSES = 6, 12
# The fake photo's edge: the worker's coverage stops here.
EDGE_AT = 20
FRAME_MS = 16.0


def followed(piece: Stroke) -> Alpha:
    """What the worker answers for a stretch: its disc, up to EDGE_AT."""
    disc = stroke_mask(piece, 32, 1)
    return Alpha(disc.x, 0, disc.width, 1,
                 bytes(255 if disc.x + k < EDGE_AT else 0 for k in range(disc.width)))


def dragging(edge: Edge = Edge.FOLLOW, upto: int = len(PATH)):
    """Shirt in Edit shape, a Paint in press at PATH[0] dragged through PATH[1:upto], a frame
    apart."""
    clock = Clock()
    binding, work = bind(person_scene(), clock=clock)
    binding.begin_edit(SHIRT)
    binding.set_tool(Tool.PAINT_IN)
    binding.editing.radius = RADIUS
    binding.set_brush_edge(edge)
    binding.press(PATH[0], PATH[0])
    move(binding, clock, PATH[1:upto])
    return binding, work, clock


def move(binding, clock: Clock, points) -> None:
    for point in points:
        clock.now += FRAME_MS
        binding.drag(point, point)


def answer_all(binding, work, answered: set) -> None:
    """Answer every job sent and not canceled, once each, as the worker would."""
    for job in list(work.snaps):
        if job.serial not in answered and job not in work.canceled:
            answered.add(job.serial)
            binding.snapped(job, Snapped(followed(job.stroke)))


def shown_pixels(binding) -> list[int]:
    """The pixels the canvas tints for the stroke being dragged."""
    _sign, shown = binding.stroke_shown()
    together = paint.union((*shown.kept, *shown.moving))
    return [x for x in range(32) if together.covers(x, 0)]


def test_a_dragged_stroke_asks_for_each_stretch_as_it_closes_before_its_release():
    binding, work, _clock = dragging(upto=FIRST_CLOSES + 1)
    first = Stroke(PaintSign.IN, RADIUS, PATH[:FIRST_CLOSES + 1])
    assert first in [job.stroke for job in work.snaps], (
        "the first stretch closed, so it goes to the worker while the stroke is still drawn")


def test_a_dragged_stroke_shows_what_landed_and_its_disc_only_where_nothing_has():
    binding, work, _clock = dragging(upto=FIRST_CLOSES + 1)
    assert shown_pixels(binding) == list(range(0, 18)), "nothing landed yet: the disc"
    answer_all(binding, work, set())
    move(binding, _clock, PATH[FIRST_CLOSES + 1:FIRST_CLOSES + 2])
    # The landed stretch stops at the edge; only the path drawn since shows its disc.
    assert shown_pixels(binding) == list(range(0, 20)), (
        "the first stretch landed: the photo's edge, not the disc, ends it")


def test_the_open_stretch_has_one_request_out_and_a_closed_ones_answer_drops_it():
    binding, work, clock = dragging(upto=4)
    (tail,) = work.snaps
    assert tail.stroke == Stroke(PaintSign.IN, RADIUS, PATH[:2]), (
        "the first motion asks for the open stretch; the next wait for its answer")
    move(binding, clock, PATH[4:FIRST_CLOSES + 1])
    assert tail in work.canceled, "the stretch it was asked for closed: the old ask is moot"
    assert binding.snapped(tail, Snapped(followed(tail.stroke))) is Outcome.IGNORED, (
        "a stale answer for a stretch that closed since never shows")
    assert shown_pixels(binding) == list(range(0, 18)), "the closed stretch shows its disc"


def test_a_shift_drag_asks_nothing_and_shows_and_paints_its_whole_disc():
    binding, work, _clock = dragging(Edge.EXACT)
    assert work.snaps == [], "a whole-disc stroke needs no coverage"
    assert shown_pixels(binding) == list(range(0, 32)), "every pixel of the disc, as it's drawn"
    binding.release(PATH[-1], PATH[-1])
    assert binding.apply_edit() is Outcome.APPLIED
    assert covered(binding) == list(range(0, 32))


def test_a_worker_restart_mid_drag_asks_the_next_worker_and_drops_the_old_answers():
    binding, work, clock = dragging(upto=FIRST_CLOSES + 1)
    first = Stroke(PaintSign.IN, RADIUS, PATH[:FIRST_CLOSES + 1])
    (lost,) = [job for job in work.snaps if job.stroke == first]
    binding.worker_lost()
    again = [job for job in work.snaps if job.stroke == first and job != lost]
    assert again, "the closed stretch goes to the next worker at once, before any motion"
    assert binding.snapped(lost, Snapped(followed(first))) is Outcome.IGNORED, (
        "an answer from the lost worker never shows")
    move(binding, clock, PATH[FIRST_CLOSES + 1:])
    binding.release(PATH[-1], PATH[-1])
    answer_all(binding, work, {lost.serial})
    assert binding.apply_edit() is Outcome.APPLIED
    assert covered(binding) == list(range(0, EDGE_AT)), "the shirt grew up to the photo's edge"


def test_after_the_release_the_stroke_shows_what_landed_until_the_rest_lands():
    binding, work, _clock = dragging()
    answered = set()
    answer_all(binding, work, answered)
    binding.release(PATH[-1], PATH[-1])
    preview, _soft = binding.editing.preview
    assert not preview.covers(EDGE_AT + 1, 0), (
        "the landed stretches stop at the edge: no flash back to the whole disc there")
    assert binding.apply_edit() is Outcome.IGNORED, "Apply waits for the last stretch"
    answer_all(binding, work, answered)
    assert binding.editing is None, "the last stretch came, so the waiting Apply went through"
    assert covered(binding) == list(range(0, EDGE_AT))


def test_a_released_strokes_coverage_is_its_stretches_merged():
    binding, work, _clock = dragging()
    answered = set()
    answer_all(binding, work, answered)
    binding.release(PATH[-1], PATH[-1])
    answer_all(binding, work, answered)
    stroke = Stroke(PaintSign.IN, RADIUS, (*PATH, PATH[-1]))
    assert binding.snaps.coverage(stroke) == paint.merge(
        followed(piece) for piece in paint.stretches(stroke)), (
        "the stroke paints each stretch's answer, each pixel the most any gives it")
