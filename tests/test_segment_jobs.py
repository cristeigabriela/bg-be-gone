"""SegmentJobs: one worker request per pending attempt, and replies only for their own.

The worker is a recording stand-in: requests get ids, cancels are noted,
and a test answers a request by its id, as the worker would, late or not.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import pytest
from segscene import PERSON, person_scene, strip

from segment_controller import Find, SegmentSession
from segment_document import OPAQUE, Eye
from segment_history import Empty, Failure, Outcome, Status
from segment_jobs import (
    NO_WORKER,
    NoWorkerError,
    SegmentJobs,
    WorkerFailedError,
    WorkerStoppedError,
    find_request,
)

# Free pixels in the person scene (Person covers 0-23 of 32).
FREE = (28, 0)


class Process(Enum):
    RUNNING = "running"
    EXITED = "exited"


@dataclass
class Worker:
    """Takes requests and cancels; never answers on its own."""

    sent: dict[int, dict[str, Any]] = field(default_factory=dict)
    canceled: list[int] = field(default_factory=list)
    process: Process = Process.RUNNING

    def send(self, req: dict[str, Any]) -> int:
        if self.process is Process.EXITED:
            return NO_WORKER
        rid = len(self.sent) + 1
        self.sent[rid] = req
        return rid

    def cancel(self, rid: int) -> None:
        self.canceled.append(rid)

    @property
    def last(self) -> int:
        return max(self.sent)


def record(folder: Path, x: int, width: int, score: float, output: int) -> dict[str, Any]:
    """A seg_found candidate one pixel high over x to x + width - 1, as publish_mask writes one."""
    hard = strip(x, width)
    bits, alpha = folder / f"{x}-{width}.bits", folder / f"{x}-{width}.alpha8"
    bits.write_bytes(hard.bits)
    alpha.write_bytes(bytes([OPAQUE] * width))
    return {"output": output, "score": score, "area": width,
            "hit": {"path": str(bits), "box": [x, 0, width, 1], "stride": hard.stride,
                    "area": width},
            "alpha": {"path": str(alpha), "box": [x, 0, width, 1]}}


def found(rid: int, *candidates: dict[str, Any], best: int | None) -> dict[str, Any]:
    return {"type": "seg_found", "candidates": list(candidates), "best_index": best, "id": rid}


@pytest.fixture
def jobs() -> SegmentJobs:
    return SegmentJobs(SegmentSession(person_scene()), Worker())


def click(jobs: SegmentJobs, point: tuple[int, int] = FREE):
    return jobs.dispatch(Find(point))


def test_a_find_sends_one_request_for_its_attempt(jobs):
    slot = click(jobs)
    assert jobs.link.sent == {1: find_request(Find(FREE))}, "one seg_refine find, for the click"
    assert jobs.owns(1) == jobs.history.ticket(slot), "the request is the slot's first attempt"


def test_a_find_keeps_the_best_scored_candidate_and_holds_the_rest(jobs, tmp_path):
    slot = click(jobs)
    wide = record(tmp_path, 25, 7, 0.80, output=0)
    best = record(tmp_path, 27, 3, 0.95, output=1)
    reply = found(1, wide, best, best=1)
    assert jobs.reply(reply) is Outcome.APPLIED
    document = jobs.session.pointer.doc
    kept = [ident for ident in document.order if document.eye(ident) is Eye.ON]
    assert [document.hard(ident).area for ident in kept] == [3], \
        "the best-scored mask is kept, not the larger alternate"
    assert [c.output for c in jobs.alternates(slot)] == [0, 1], \
        "both stay with the find, for Objects here, without becoming rows"


def test_an_undone_finds_request_is_stopped_and_its_late_answer_ignored(jobs, tmp_path):
    click(jobs)
    jobs.undo()
    assert jobs.link.canceled == [1], "Undo stops the request of the attempt it retires"
    late = found(1, record(tmp_path, 27, 3, 0.95, 0), best=0)
    assert jobs.reply(late) is Outcome.IGNORED, "a cancelled answer never publishes"
    assert jobs.session.pointer.doc.order == person_scene().order, "nothing was added"


def test_redoing_an_unfinished_find_sends_a_fresh_attempt(jobs, tmp_path):
    slot = click(jobs)
    jobs.undo()
    jobs.redo()
    assert jobs.link.last == 2, "a new request for the new attempt"
    assert jobs.reply(found(1, record(tmp_path, 27, 3, 0.95, 0), best=0)) is Outcome.IGNORED, \
        "the first attempt's answer is for an attempt no longer wanted"
    assert jobs.reply(found(2, record(tmp_path, 27, 3, 0.95, 0), best=0)) is Outcome.APPLIED
    assert slot.status is Status.DONE


def test_a_find_that_found_nothing_is_done_not_failed(jobs):
    slot = click(jobs)
    jobs.reply(found(1, best=None))
    assert (slot.status, slot.answer) == (Status.DONE, Empty.NOTHING_FOUND), \
        "'Nothing found here' is only for a decode that worked"


def test_a_failed_find_keeps_the_workers_reason_for_retry(jobs):
    slot = click(jobs)
    jobs.reply({"type": "error", "message": "Couldn't download SAM 2.1 Large", "id": 1})
    assert slot.status is Status.FAILED
    assert isinstance(slot.answer, Failure) and isinstance(slot.answer.cause, WorkerFailedError)
    assert slot.answer.cause.message == "Couldn't download SAM 2.1 Large", "the mark shows why"


def test_retry_sends_the_failed_slot_again_and_only_its_new_attempt_answers(jobs, tmp_path):
    slot = click(jobs)
    jobs.reply({"type": "error", "message": "out of memory", "id": 1})
    jobs.retry(slot)
    assert jobs.link.last == 2 and jobs.owns(2) == jobs.history.ticket(slot), \
        "the same slot, a new attempt"
    assert jobs.reply(found(2, record(tmp_path, 27, 3, 0.95, 0), best=0)) is Outcome.APPLIED
    assert slot.status is Status.DONE


def test_cancelling_a_find_stops_its_request(jobs, tmp_path):
    slot = click(jobs)
    jobs.cancel(slot)
    assert jobs.link.canceled == [1]
    assert jobs.reply(found(1, record(tmp_path, 27, 3, 0.95, 0), best=0)) is Outcome.IGNORED


def test_leaving_segment_stops_a_find_and_coming_back_sends_it_again(jobs, tmp_path):
    slot = click(jobs)
    jobs.pause()
    assert jobs.link.canceled == [1] and slot.status is Status.PAUSED
    jobs.resume()
    assert jobs.link.last == 2, "Resume sends a fresh attempt"
    assert jobs.reply(found(1, record(tmp_path, 27, 3, 0.95, 0), best=0)) is Outcome.IGNORED
    assert jobs.reply(found(2, record(tmp_path, 27, 3, 0.95, 0), best=0)) is Outcome.APPLIED


def test_a_stop_the_window_didnt_ask_for_fails_the_find_for_retry(jobs):
    """A worker shutting down stops what runs; the find must not wait for good."""
    slot = click(jobs)
    jobs.reply({"type": "seg_canceled", "id": 1})
    assert slot.status is Status.FAILED and isinstance(slot.answer.cause, WorkerStoppedError)


def test_a_find_with_no_worker_fails_at_once():
    jobs = SegmentJobs(SegmentSession(person_scene()), Worker(process=Process.EXITED))
    slot = click(jobs)
    assert slot.status is Status.FAILED and isinstance(slot.answer.cause, NoWorkerError)


def test_a_worker_that_exits_fails_every_attempt_out(jobs):
    slot = click(jobs)
    jobs.worker_lost()
    assert slot.status is Status.FAILED and isinstance(slot.answer.cause, NoWorkerError)
    assert jobs.owns(1) is None, "its reply, if one still came, isn't wanted"


def test_another_images_answer_never_lands(tmp_path):
    """The window opened a new image; the old image's request was already out."""
    link = Worker()
    old = SegmentJobs(SegmentSession(person_scene()), link)
    click(old)
    old.close()
    new = SegmentJobs(SegmentSession(person_scene()), link)
    assert link.canceled == [1], "closing the image stops its requests"
    assert new.reply(found(1, record(tmp_path, 27, 3, 0.95, 0), best=0)) is Outcome.IGNORED


def test_a_click_behind_a_find_all_is_sent_once_the_scan_answers(jobs):
    scan = jobs.scan({"points_per_side": 16})
    assert jobs.link.sent[1] == {"op": "seg_everything", "points_per_side": 16}
    jobs.wait_for_scan(scan, FREE, FREE)
    assert list(jobs.link.sent) == [1], "the click waits for the scan's scene"
    jobs.reply({"type": "seg_objects", "objects": [], "id": 1})
    assert jobs.link.sent[2] == find_request(Find(FREE)), "then it finds against that scene"


def test_every_request_carries_the_pages_settings_as_they_are_when_it_goes():
    settings = {"cleanup": True}
    jobs = SegmentJobs(SegmentSession(person_scene()), Worker(), lambda: settings)
    click(jobs)
    settings = {"cleanup": False}
    click(jobs, (30, 0))
    assert [req["cleanup"] for req in jobs.link.sent.values()] == [True, False]


def test_a_box_find_asks_for_the_box_alone():
    assert find_request(Find((2, 0), PERSON, (2, 0, 20, 0))) == {
        "op": "seg_refine", "purpose": "find", "box": [2, 0, 20, 0]}
