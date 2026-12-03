"""Segment's live matting: what gets solved, in what order, and when Result and Save are final.

No worker: a stand-in answers each matte request and counts the solves.
"""

from dataclasses import replace

import pytest

from edgequality import EdgeQuality
from segment_document import (
    WHOLE_PHOTO,
    Document,
    Draft,
    Eye,
    MaskAsset,
    PointSign,
    Prompt,
)
from segment_history import Command, History, Outcome
from segment_matte import (
    Canceled,
    EditingShape,
    Edges,
    EdgesArtifact,
    EdgesKey,
    EdgeStatus,
    Failed,
    LiveMatting,
    MatteAsset,
    MatteReplyError,
    MatteVersionError,
    MatteWorkerError,
    Need,
    Progress,
    RefinedRow,
    SaveReady,
    SaveWaiting,
    Solved,
    Stage,
    Wait,
)
from segscene import BUTTON, PERSON, POCKET, SHIRT, piece, strip

# A Find all suggestion is a row with no prompts; a click's find has its click.
CLICKED = Draft(prompts=(Prompt(PointSign.PLUS, 10, 0),))


def asset(name):
    """A decode's asset; nothing here reads its files."""
    return MaskAsset(f"{name}.bits", (0, 0, 1, 1), 1, 1, f"{name}.alpha8", (0, 0, 1, 1))


def scene(*kept):
    """The person scene (segscene), each row with an asset, and ``kept`` eyes on."""
    document = Document(32, 1)
    for ident, x, width, name in (
        (PERSON, 0, 24, "Person"),
        (SHIRT, 3, 15, "Shirt"),
        (POCKET, 5, 3, "Pocket"),
        (BUTTON, 10, 1, "Button"),
    ):
        eye = Eye.ON if ident in kept else Eye.OFF
        document.add(replace(piece(ident, x, width, eye, name), asset=asset(name)))
    return document


class Solver:
    """The worker's side: answers every job it's handed, and remembers what it solved."""

    def __init__(self, matting):
        self.matting = matting
        self.solved = []

    def solve(self, job):
        self.solved.append(job.row)
        matte = MatteAsset(job.key, job.key.asset.hit + ".matte", (0, 0, 1, 1))
        return self.matting.answer(job, Solved(matte))

    def drain(self, document, editing=None):
        """Solve until nothing more is wanted; returns the rows solved, in order."""
        before = len(self.solved)
        while (job := self.matting.next_job(self.matting.plan(document, editing))) is not None:
            self.solve(job)
        return self.solved[before:]


@pytest.fixture
def matting():
    return LiveMatting(image=object())


def test_switching_matting_off_and_on_again_solves_nothing_new(matting):
    document = scene(PERSON, SHIRT)
    solver = Solver(matting)
    assert solver.drain(document) == [PERSON, SHIRT]
    matting.switch(EdgeQuality.OFF)
    off = matting.plan(document)
    assert matting.revision(off, "v1").stage is Stage.FINAL, "off, SAM's edges are final"
    matting.switch(EdgeQuality.SOFT)
    assert solver.drain(document) == [], "both edges were solved for these very decodes"
    assert matting.plan(document).stage() is Stage.FINAL


def test_a_changed_cutter_solves_only_the_cutter_again(matting):
    document = scene(PERSON)
    document.add_cut(10, PERSON, SHIRT)
    solver = Solver(matting)
    assert solver.drain(document) == [PERSON, SHIRT], "Result reads the cutter's edge too"
    document.replace(SHIRT, strip(3, 14), None, asset("Shirt, edited"))
    assert solver.drain(document) == [SHIRT], "Person's decode didn't change"


def test_a_brush_stroke_after_matting_solves_nothing_and_renders_once(matting):
    document = scene(PERSON)
    solver = Solver(matting)
    solver.drain(document)
    before = matting.revision(matting.plan(document), "before the stroke")
    person = document.rows[PERSON]
    # A stroke changes the shape and its draft, never the decode it was matted from.
    document.replace(PERSON, strip(0, 20), None, person.asset)
    document.remember_draft(PERSON, Draft(strokes=("paint out 20-23",)))
    assert solver.drain(document) == [], "the stroke replays on the matte already solved"
    after = matting.revision(matting.plan(document), "after the stroke")
    assert after.stage is Stage.FINAL and after.mattes == before.mattes, (
        "only the scene changed, so the final render can go out at once"
    )


def test_a_recorded_object_with_its_eye_off_is_solved_after_what_result_needs(matting):
    document = scene(SHIRT)
    document.remember_draft(BUTTON, CLICKED)
    first = matting.next_job(matting.plan(document))
    assert (first.row, first.need) == (SHIRT, Need.RESULT)
    Solver(matting).solve(first)
    assert matting.plan(document).stage() is Stage.FINAL, (
        "Button isn't in Result, so Result is final without its edge"
    )
    assert matting.plan(document).progress() == Progress(1, 1), "Button isn't counted"
    second = matting.next_job(matting.plan(document))
    assert (second.row, second.need) == (BUTTON, Need.RECORDED), (
        "a clicked object is matted in the background, eye off and all"
    )


def test_an_untouched_suggestion_is_solved_only_once_kept(matting):
    document = scene()
    assert matting.next_job(matting.plan(document)) is None, "200 suggestions would be minutes"
    document.set_eye(POCKET, Eye.ON)
    assert matting.next_job(matting.plan(document)).row == POCKET


def test_cancel_keeps_a_solve_that_finished_and_resume_carries_on_from_it(matting):
    document = scene(PERSON, SHIRT)
    solver = Solver(matting)
    out = matting.next_job(matting.plan(document))
    assert matting.cancel() == out, "the worker is told to stop the one out"
    solver.solve(out)
    assert matting.next_job(matting.plan(document)) is None, "nothing goes out after a cancel"
    plan = matting.plan(document)
    assert matting.status(plan).edges is Edges.PAUSED
    assert matting.save(document, plan, "v1") == SaveWaiting(Wait.EDGES_PAUSED, Progress(1, 2))
    matting.resume()
    assert solver.drain(document) == [SHIRT], "Person's edge, solved before the cancel, stays"


def test_a_cancel_the_worker_honoured_solves_that_edge_on_resume(matting):
    document = scene(PERSON)
    out = matting.next_job(matting.plan(document))
    matting.cancel()
    assert matting.answer(out, Canceled.CANCELED) is Outcome.APPLIED
    matting.resume()
    assert Solver(matting).drain(document) == [PERSON]


def test_turning_matting_off_after_a_cancel_makes_sams_edges_final(matting):
    document = scene(PERSON)
    matting.next_job(matting.plan(document))
    matting.cancel()
    assert matting.switch(EdgeQuality.OFF) is not None, "the solve still out is canceled too"
    revision = matting.revision(matting.plan(document), "v1")
    assert revision.stage is Stage.FINAL and revision.mattes == ()


def test_an_old_solve_finishing_after_an_edit_is_kept_but_not_final(matting):
    document = scene(PERSON)
    solver = Solver(matting)
    old = matting.next_job(matting.plan(document))
    person = document.rows[PERSON].asset
    document.replace(PERSON, strip(0, 22), None, asset("Person, edited"))
    shown = matting.want(matting.revision(matting.plan(document), "edited"))
    solver.solve(old)
    plan = matting.plan(document)
    assert plan.stage() is Stage.PROVISIONAL, "the solve was for the shape before the edit"
    assert matting.want(matting.revision(plan, "edited")) is None, (
        "the provisional render of the edit already went out"
    )
    assert matting.rendered(shown, "edited.png") is Outcome.APPLIED
    assert solver.drain(document) == [PERSON], "the edited decode is solved next"
    document.replace(PERSON, strip(0, 24), None, person)
    assert solver.drain(document) == [], "undoing the edit finds its old solve"


def test_an_older_render_finishing_late_never_reaches_result(matting):
    document = scene(PERSON)
    first = matting.want(matting.revision(matting.plan(document), "v1"))
    document.set_eye(SHIRT, Eye.ON)
    second = matting.want(matting.revision(matting.plan(document), "v2"))
    assert matting.rendered(first, "v1.png") is Outcome.IGNORED
    assert matting.rendered(second, "v2.png") is Outcome.APPLIED


def test_save_takes_the_final_render_on_screen_and_waits_until_then(matting):
    document = scene(PERSON, SHIRT)
    solver = Solver(matting)
    provisional = matting.want(matting.revision(matting.plan(document), "v1"))
    matting.rendered(provisional, "provisional.png")
    assert matting.save(document, matting.plan(document), "v1") == (
        SaveWaiting(Wait.FINISHING_EDGES, Progress(0, 2))
    )
    solver.drain(document)
    final = matting.want(matting.revision(matting.plan(document), "v1"))
    assert final.stage is Stage.FINAL
    assert matting.save(document, matting.plan(document), "v1") == SaveWaiting(Wait.UPDATING), (
        "the final render isn't on screen yet"
    )
    matting.rendered(final, "final.png")
    assert matting.save(document, matting.plan(document), "v1") == SaveReady(final, "final.png")


def test_save_after_keep_and_done_solves_no_edge_again(matting):
    """SAM quality #10: an edge Keep or Edit's Done already matted is never matted for Save."""
    document = Document(32, 1)
    history = History(document)
    found = replace(piece(SHIRT, 3, 15, Eye.ON, "Shirt"), asset=asset("Shirt"), draft=CLICKED)
    history.record(Command(lambda d: d.add(found), (SHIRT,)))
    solver = Solver(matting)
    assert solver.drain(history.document) == [SHIRT], "the kept find is matted"
    decoded = asset("Shirt, plus a point")
    editing = EditingShape(SHIRT, decoded)
    assert solver.drain(history.document, editing) == [SHIRT], "Edit's decode is matted live"
    history.record(Command(lambda d: d.replace(SHIRT, strip(3, 16), None, decoded), (SHIRT,)))
    assert solver.drain(history.document) == [], "Done keeps the decode Edit matted"
    plan = matting.plan(history.document)
    final = matting.want(matting.revision(plan, "done"))
    matting.rendered(final, "done.png")
    saved = matting.save(history.document, plan, "done")
    assert saved == SaveReady(final, "done.png"), "Save writes the render on screen"
    assert solver.drain(history.document) == [] and len(solver.solved) == 2, (
        "two decodes, two solves: Save adds none"
    )


def test_save_waits_while_an_edit_is_open(matting):
    document = scene(PERSON)
    editing = EditingShape(PERSON, document.rows[PERSON].asset)
    plan = matting.plan(document, editing)
    assert matting.save(document, plan, "v1", editing) == SaveWaiting(Wait.EDIT_OPEN)


def test_save_waits_for_something_kept(matting):
    document = scene()
    assert matting.save(document, matting.plan(document), "v1") == SaveWaiting(Wait.NOTHING_KEPT)


def test_the_object_in_edit_is_solved_first_even_unkept(matting):
    document = scene(PERSON)
    editing = EditingShape(POCKET, asset("Pocket, plus a point"))
    job = matting.next_job(matting.plan(document, editing))
    assert (job.row, job.need, job.key.asset) == (POCKET, Need.EDIT, editing.asset)


def test_a_kept_compound_solves_its_parts_and_never_its_union(matting):
    document = scene(SHIRT, POCKET)
    document.combine(9, "Group", (SHIRT, POCKET))
    assert Solver(matting).drain(document) == [SHIRT, POCKET], (
        "a second matte over the union would change the parts' edges"
    )


def test_whole_photo_needs_no_solve_but_what_it_is_cut_by_does(matting):
    document = scene()
    document.set_eye(WHOLE_PHOTO, Eye.ON)
    document.add_cut(10, WHOLE_PHOTO, POCKET)
    assert Solver(matting).drain(document) == [POCKET]


def test_a_failed_solve_stops_matting_until_retry(matting):
    document = scene(PERSON)
    job = matting.next_job(matting.plan(document))
    cause = MatteWorkerError("Alpha matting needs pymatting")
    matting.answer(job, Failed(cause))
    plan = matting.plan(document)
    assert matting.next_job(plan) is None, "the same failure would come back for each edge"
    assert matting.save(document, plan, "v1") == (
        SaveWaiting(Wait.EDGES_FAILED, Progress(0, 1), cause)
    )
    matting.resume()
    assert matting.next_job(matting.plan(document)).key == job.key, "Retry solves it again"


@pytest.mark.parametrize(
    "reply, error",
    [
        # A reply for another decode's edge: never kept under this one's key.
        pytest.param(
            {
                "type": "seg_matte",
                "source": "other.bits",
                "version": 1,
                "alpha": {"path": None, "box": [0, 0, 0, 0]},
            },
            MatteReplyError,
            id="another-source",
        ),
        # A worker solving another version of the matting.
        pytest.param(
            {
                "type": "seg_matte",
                "source": "Person.bits",
                "version": 0,
                "alpha": {"path": None, "box": [0, 0, 0, 0]},
            },
            MatteVersionError,
            id="another-version",
        ),
        # The worker's own error, such as pymatting missing.
        pytest.param({"type": "error", "message": "no pymatting"}, MatteWorkerError, id="error"),
    ],
)
def test_a_reply_that_isnt_this_jobs_solve_fails_it(matting, reply, error):
    job = matting.next_job(matting.plan(scene(PERSON)))
    answer = job.answer(reply)
    assert isinstance(answer, Failed) and isinstance(answer.cause, error)


def test_a_reply_names_the_solved_crop_under_the_jobs_key(matting):
    job = matting.next_job(matting.plan(scene(PERSON)))
    reply = {
        "type": "seg_matte",
        "source": "Person.bits",
        "version": 1,
        "alpha": {"path": "m.matte8", "box": [1, 0, 3, 1]},
    }
    assert job.answer(reply) == Solved(MatteAsset(job.key, "m.matte8", (1, 0, 3, 1)))
    assert job.answer({"type": "seg_canceled"}) is Canceled.CANCELED


# ---------- Refined and Finest: a refine of some rows, asked for, never automatic ----------
def refined(quality=EdgeQuality.REFINED):
    return LiveMatting(image=object(), quality=quality)


def key(recipe="r1", quality=EdgeQuality.REFINED, scope=()):
    """A refine's inputs, as the page makes them: what it reads, the photo, the level, and
    the rows asked for (() for every row Result reads)."""
    return EdgesKey(recipe, None, "photo.png", quality, scope)


def artifact(of):
    return EdgesArtifact(of, (RefinedRow(PERSON, "k1", "person.alpha", (0, 0, 2, 2)),))


def sent(matting):
    """The refine that goes out now; one must."""
    job = matting.next_edges()
    assert job is not None, "a refine goes out"
    return job


def refine(matting, of):
    """Refine ``of.scope`` with its rows at ``of``; the worker answers."""
    matting.refine_now(of.scope)
    assert matting.at(of) is None
    job = sent(matting)
    assert job.key == of, "the refine is of its rows as they are"
    matting.edges_answer(job, artifact(of))
    return job


def test_a_refine_of_one_object_shows_result_at_once_and_finishes_when_it_lands():
    matting = refined()
    document = scene(PERSON)
    plan = matting.plan(document)
    assert matting.next_job(plan) is None, "ViTMatte solves no object's edge on its own"
    matting.refine_now((PERSON,))
    assert matting.asked_scope() == (PERSON,)
    matting.at(key(scope=(PERSON,)))
    job = sent(matting)
    assert job.key.scope == (PERSON,), "only the row asked for is refined"
    assert matting.status(plan).edges is Edges.FINISHING
    first = matting.revision(plan, "v1")
    assert (first.stage, first.level) == (Stage.FINAL, EdgeQuality.REFINED), (
        "Result shows at once, as the objects show: no render waits on ViTMatte")
    matting.edges_answer(job, artifact(job.key))
    assert matting.asked_scope() is None, "the refine asked for is done"
    assert matting.status(plan).edges is Edges.FINISHED


def test_save_waits_until_the_refined_render_is_on_screen():
    matting = refined()
    document = scene(PERSON)
    plan = matting.plan(document)
    refine(matting, key())
    final = matting.revision(plan, "v1")
    matting.want(final)
    assert matting.save(document, plan, "v1") == SaveWaiting(Wait.UPDATING), (
        "the render is written but not shown yet: Save waits for the screen")
    matting.rendered(final, "render.png")
    assert matting.save(document, plan, "v1") == SaveReady(final, "render.png")


def test_an_edit_never_refines_again_by_itself():
    matting = refined()
    document = scene(PERSON)
    plan = matting.plan(document)
    refine(matting, key("r1", scope=(PERSON,)))
    assert matting.at(None) is None, "nothing was out to cancel"
    assert matting.next_edges() is None, "an edit never reruns ViTMatte"
    assert matting.status(plan).edges is Edges.FINISHED, (
        "the edit is only out of date once a check says its refine reads differently")
    matting.stale = frozenset({PERSON})
    assert matting.status(plan).edges is Edges.OUT_OF_DATE
    edited = matting.revision(plan, "v2")
    matting.want(edited)
    assert matting.save(document, plan, "v2") == SaveWaiting(Wait.UPDATING), (
        "until the edit is on screen, Result there is old: never saved")
    matting.rendered(edited, "edited.png")
    assert matting.save(document, plan, "v2") == SaveWaiting(Wait.OUT_OF_DATE), (
        "Save asks: refine first, or save as shown")
    matting.refine_now((PERSON,))
    assert matting.at(key("r2", scope=(PERSON,))) is None
    assert sent(matting).key == key("r2", scope=(PERSON,)), "Refine again refines it as it is"


def test_a_dropped_answer_reads_out_of_date_until_refined_again():
    # The page drops an answer whose rows changed under it (PLAN D5), marking it asked.
    matting = refined()
    plan = matting.plan(scene(PERSON))
    job = refine(matting, key("r1", scope=(PERSON,)))
    matting.asked = job.key
    matting.at(key("r2", scope=(PERSON,)))
    assert matting.status(plan).edges is Edges.OUT_OF_DATE
    assert matting.next_edges() is None, "it waits for Refine again"


def test_colors_hold_up_save_and_never_the_render():
    matting = refined()
    document = scene(PERSON)
    plan = matting.plan(document)
    refine(matting, key(scope=(PERSON,)))
    matting.colors_pending = 2
    shown = matting.revision(plan, "v1")
    assert shown.stage is Stage.FINAL, "the render goes out with the colors it has"
    matting.want(shown)
    matting.rendered(shown, "render.png")
    assert matting.save(document, plan, "v1") == SaveWaiting(Wait.FINISHING_COLORS)
    matting.colors_pending = 0
    assert matting.save(document, plan, "v1") == SaveReady(shown, "render.png")


def test_an_edit_cancels_the_refine_out_and_its_late_answer_is_dropped():
    matting = refined()
    plan = matting.plan(scene(PERSON))
    matting.refine_now((PERSON,))
    matting.at(key("r1", scope=(PERSON,)))
    job = sent(matting)
    assert matting.at(key("r2", scope=(PERSON,))) == job, "the refine out is of before the edit"
    matting.edges_lost()
    assert matting.status(plan).edges is Edges.OUT_OF_DATE
    assert matting.edges_answer(job, artifact(key("r1"))) is Outcome.IGNORED


def test_switching_level_drops_the_refine_asked_for():
    matting = refined()
    plan = matting.plan(scene(PERSON))
    matting.refine_now((PERSON,))
    matting.at(key(scope=(PERSON,)))
    job = sent(matting)
    assert matting.switch(EdgeQuality.FINEST) == job, "the refine out of Refined is stopped"
    matting.edges_lost()
    assert matting.asked_scope() is None
    assert matting.status(plan).edges is Edges.FINISHED


def test_cancel_pauses_and_refine_again_resumes():
    matting = refined()
    document = scene(PERSON)
    plan = matting.plan(document)
    matting.refine_now()
    matting.at(key())
    job = sent(matting)
    assert matting.cancel() == job, "Cancel stops the refine out in the worker"
    assert matting.status(plan).edges is Edges.PAUSED
    assert matting.save(document, plan, "v1") == SaveWaiting(Wait.EDGES_PAUSED, Progress(0, 0))
    matting.edges_answer(job, Canceled.CANCELED)
    assert matting.next_edges() is None, "a canceled refine waits for Refine again"
    matting.refine_now()
    matting.at(key())
    assert sent(matting).key == key()


def test_a_failed_refine_stops_until_refine_again():
    matting = refined()
    plan = matting.plan(scene(PERSON))
    matting.refine_now()
    matting.at(key())
    job = sent(matting)
    cause = MatteWorkerError("ViTMatte couldn't load")
    matting.edges_answer(job, Failed(cause))
    assert matting.status(plan) == EdgeStatus(Edges.FAILED, Progress(0, 0), cause)
    assert matting.next_edges() is None, "no refine goes out again by itself"
    matting.refine_now()
    matting.at(key())
    assert sent(matting).key == key()


def test_leaving_soft_cancels_the_matte_out_and_soft_again_keeps_its_solves(matting):
    document = scene(PERSON, SHIRT)
    solver = Solver(matting)
    solver.solve(matting.next_job(matting.plan(document)))
    out = matting.next_job(matting.plan(document))
    assert matting.switch(EdgeQuality.REFINED) == out, "Soft's solve still out is canceled"
    assert matting.plan(document).wanted == (), "Refined wants no per-object mattes"
    matting.lost()
    matting.switch(EdgeQuality.SOFT)
    assert solver.drain(document) == [SHIRT], "Person's matte, solved before, stays"
