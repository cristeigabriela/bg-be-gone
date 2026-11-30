"""The Segment page's binding against the worker: finds, Result, a matte and an edit decode.

Runs testdata/standin_seg_worker.py, the worker with a stand-in SAM whose
masks are its box and clicks. Finds go through SegmentJobs, Result through
Renders (seg_render), and alpha matting through LiveMatting (seg_matte), as
the page sends them; every reply goes back through the binding.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import pytest
from PIL import Image

from segment_binding import (
    SegmentBinding,
    Tool,
    strokes_on,
)
from segment_controller import (
    Find,
    Keys,
    Output,
    Renders,
    SegmentSession,
)
from segment_document import (
    Alpha,
    Document,
    Eye,
)
from segment_hints import Teaching
from segment_matte import LiveMatting, Solved
from segment_recipe import AssetStore
from segment_work import edit_request, record_of
from workerpipe import TESTDATA, WORKER

LAUNCHER = TESTDATA / "standin_seg_worker.py"
IMAGE = TESTDATA / "subject.png"         # 256x256
SIZE = 256
# Person's box, and Hat's inside its top-left corner.
PERSON_BOX = (64, 64, 192, 192)
HAT_BOX = (64, 64, 96, 96)
# The replies that end each kind of request.
ENDS = {"seg_found", "seg_objects", "seg_mask", "seg_rendered", "seg_matte", "seg_snap",
        "seg_canceled", "error"}


@dataclass
class WorkerLink:
    """The stand-in worker as SegmentJobs' Link and the binding's Work, answering each request.

    A request is answered as it is sent; its reply waits in `replies` until
    the test hands it back, as the window's reader thread would.
    """

    worker: object
    binding: SegmentBinding | None = None
    replies: list = field(default_factory=list)
    snapped: list = field(default_factory=list)     # (SnapJob, its seg_snap reply)

    def send(self, req):
        reply, _ = self.worker.ask(dict(req), until=ENDS)
        self.replies.append(reply)
        return reply["id"]

    def cancel(self, job):
        pass

    def request_edit(self, request, start, after):
        reply, _ = self.worker.ask(edit_request(request, start, after), until=ENDS)
        assert reply["type"] == "seg_mask", reply.get("message")
        self.binding.edited(request, record_of(reply))

    def request_snap(self, job):
        reply, _ = self.worker.ask(job.request(str(IMAGE)), until=ENDS)
        self.snapped.append((job, reply))

    def deliver(self):
        """Hand every waiting find's reply, and every stroke's coverage, to the binding."""
        while self.replies:
            self.binding.reply(self.replies.pop(0))
        while self.snapped:
            job, reply = self.snapped.pop(0)
            self.binding.snapped(job, job.answer(reply))


@pytest.fixture
def page(start_worker, tmp_path):
    """A binding whose model work goes to the stand-in worker, with subject.png loaded."""
    w = start_worker(dict(os.environ),
                     command=[sys.executable, str(LAUNCHER), str(WORKER.parent)])
    reply, _ = w.ask({"op": "seg_load", "input": str(IMAGE), "maskdir": str(tmp_path)},
                     until={"seg_ready", "error"})
    assert reply["type"] == "seg_ready", reply.get("message")
    link = WorkerLink(w)
    binding = SegmentBinding(SegmentSession(Document(SIZE, SIZE)), link, link, Teaching(),
                             lambda: 0.0)
    link.binding = binding
    return binding, link, w


def boxed(binding, link, box):
    """A box find, kept on its answer; returns the new row's id."""
    before = set(binding.document.rows)
    binding.dispatch(Find(box[:2], None, box))
    link.deliver()
    (ident,) = set(binding.document.rows) - before
    return ident


def render(w, tmp_path, document, alpha_of=None):
    """Result through Renders and seg_render, as the page asks for it; the PNG it wrote."""
    folder = tmp_path / "renders"
    folder.mkdir(exist_ok=True)
    renders = Renders(folder, str(IMAGE), AssetStore(folder))
    kwargs = {"alpha_of": alpha_of} if alpha_of is not None else {}
    change = renders.result(document, Output("transparent"), **kwargs)
    reply, _ = w.ask(dict(change.send.request), until=ENDS)
    assert reply["type"] == "seg_rendered", reply.get("message")
    renders.finish(change.send.ticket, reply)
    return Image.open(change.send.ticket.output)


def alpha_at(image, *pixels):
    return tuple(image.getpixel(pixel)[3] for pixel in pixels)


def test_a_box_find_comes_back_kept_with_its_exact_pixels_and_its_alternates(page):
    binding, link, _ = page
    person = boxed(binding, link, PERSON_BOX)
    assert binding.document.eye(person) is Eye.ON, "a box's object is kept at once"
    mask = binding.document.hard(person)
    assert (mask.x, mask.y, mask.width, mask.height) == (64, 64, 128, 128)
    assert binding.alternates(person), "SAM's other masks stay for Objects here"


def test_a_cut_renders_through_seg_render(page, tmp_path):
    binding, link, w = page
    person = boxed(binding, link, PERSON_BOX)
    hat = boxed(binding, link, HAT_BOX)
    binding.set_eye(hat, Eye.OFF)
    binding.cut_from(person, hat)
    result = render(w, tmp_path, binding.document)
    in_hat, person_only, outside = (80, 80), (150, 150), (10, 10)
    assert alpha_at(result, in_hat, person_only, outside) == (0, 255, 0), (
        "the hat's pixels leave Person; the rest of Person stays")


def test_a_stroke_replays_onto_the_matte_result_renders(page, tmp_path):
    binding, link, w = page
    person = boxed(binding, link, PERSON_BOX)
    binding.begin_edit(person)
    binding.set_tool(Tool.PAINT_OUT)
    binding.editing.radius = 8.0
    binding.press((150.5, 150.5), (150.5, 150.5))
    binding.release((150.5, 150.5), (150.5, 150.5))
    binding.apply_edit()
    assert binding.editing is not None, "Apply waits for the stroke's coverage"
    link.deliver()
    assert binding.editing is None, "the coverage came, so the waiting Apply went through"
    document = binding.document
    live = LiveMatting(object())
    plan = live.plan(document)
    job = live.next_job(plan)
    assert job is not None and job.row == person, "the kept object's edge is solved"
    reply, _ = w.ask(job.request(str(IMAGE)), until=ENDS)
    answer = job.answer(reply)
    assert isinstance(answer, Solved), reply.get("message")
    live.answer(job, answer)
    matte = live.plan(document).mattes()[person]
    x, y, width, height = matte.box
    solved = Alpha(x, y, width, height, open(matte.path, "rb").read())

    def alpha_of(row):
        return (strokes_on(row, solved, SIZE, SIZE, binding.snaps.coverage)
                if row.id == person else row.alpha)

    result = render(w, tmp_path, document, alpha_of)
    painted, kept = (150, 150), (100, 100)
    assert alpha_at(result, painted, kept) == (0, 255), "the stroke shows on the matted edge"


def test_an_edit_decodes_from_the_starting_mask_and_applies_as_one_step(page):
    binding, link, _ = page
    person = boxed(binding, link, PERSON_BOX)
    binding.begin_edit(person)
    corner = (70.5, 70.5)
    binding.press(corner, corner, Keys.CTRL)      # a − point in the corner
    binding.release(corner, corner)
    shaped = binding.editing.preview[0]
    assert not shaped.covers(70, 70) and shaped.covers(150, 150), (
        "the − point took its part; the rest of Person stays")
    binding.apply_edit()
    assert binding.editing is None and not binding.document.hard(person).covers(70, 70)
    binding.undo()
    assert binding.document.hard(person).covers(70, 70), "applying was one page step"
