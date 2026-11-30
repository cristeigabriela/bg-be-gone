"""The window's worker client, over a real pipe to a stand-in worker.

worker_client imports no GTK: the window hands it the function that posts a
reply to its main loop, here a queue the test reads with a deadline.
"""

import queue
import sys
from dataclasses import dataclass

import pytest

from worker_client import Launch, Requests, Worker
from workerpipe import TESTDATA

REPLY_TIMEOUT_S = 30


class Replies:
    """What the client dispatched to the "main loop", in order."""

    def __init__(self):
        self._queue = queue.Queue()

    def dispatch(self, handler, message):
        self._queue.put((handler, message))

    def next(self):
        try:
            handler, message = self._queue.get(timeout=REPLY_TIMEOUT_S)
        except queue.Empty:
            raise AssertionError(f"no reply dispatched in {REPLY_TIMEOUT_S} s") from None
        handler(message)
        return message


@pytest.fixture
def start(tmp_path):
    """Start client Workers on the echo stand-in; every one is shut down after the test."""
    started = []

    def start(first_id=1, python=sys.executable):
        replies = Replies()
        launch = Launch(
            python,
            str(TESTDATA / "echo_worker.py"),
            str(tmp_path / "worker.log"),
            env=None,
            creationflags=0,
        )
        worker = Worker(launch, replies.dispatch, lambda message: None, first_id=first_id)
        started.append(worker)
        return worker, replies

    yield start
    for worker in started:
        worker.shutdown()


def test_requests_sent_before_ready_go_out_in_order_once_it_comes(start):
    """A cancel sent that early must reach the worker after the request it names."""
    worker, replies = start()
    first = worker.send({"op": "single"})
    worker.cancel(first)
    second = worker.send({"op": "frames"})
    worker.started()
    got = [replies.next()["message"] for _ in range(3)]
    assert got == [
        {"op": "single", "id": first},
        {"op": "cancel", "id": first},
        {"op": "frames", "id": second},
    ], "held until ready, then written in order"


def test_a_replacement_worker_continues_the_old_ones_ids(start):
    """A late reply for an old request must never match a new one."""
    old, _ = start()
    old.started()
    for _ in range(3):
        old.send({"op": "frames"})
    new, replies = start(first_id=old.next_id)
    new.started()
    rid = new.send({"op": "frames"})
    assert rid == 4, "the new worker's first id follows the old one's last"
    assert replies.next()["message"]["id"] == 4, "and that id is what it was sent"


def test_a_worker_that_cant_start_refuses_every_request(start, tmp_path):
    worker, _ = start(python=str(tmp_path / "no-such-python.exe"))
    assert not worker.ok, "there is no process to talk to"
    assert worker.error, "the window shows why, in the OS's words"
    assert worker.send({"op": "frames"}) == -1, "nothing would answer it"


def test_a_worker_that_exits_on_its_own_is_reported_with_its_code(start):
    worker, replies = start()
    worker.started()
    worker.send({"op": "exit", "code": 3})
    assert replies.next() == {"type": "worker_exited", "code": 3}, (
        "the window learns it's gone, as if the worker had said so"
    )
    assert worker.send({"op": "frames"}) == -1, "and nothing is sent to it after"


def test_a_line_that_isnt_a_reply_is_skipped_and_the_replies_go_on(start):
    """A bare 42 on the pipe ended the reader thread, and every reply after it."""
    worker, replies = start()
    worker.started()
    rid = worker.send({"op": "noise"})
    assert replies.next()["message"] == {"op": "noise", "id": rid}, "the reply after it arrives"


@dataclass
class InFlight:
    job: str


def test_a_request_ends_at_its_last_reply():
    requests = Requests()
    request = InFlight("single")
    requests.add(7, request)
    assert requests.end(7) is request, "its last reply hands it back"
    assert requests.get(7) is None and requests.drop_all() == [], "then nothing keeps it"


def test_an_abandoned_request_is_kept_aside_until_its_last_reply():
    """Its late replies are dropped, but its temporary input is deleted when it ends."""
    requests = Requests()
    request = InFlight("single")
    requests.add(7, request)
    requests.abandon([7])
    assert requests.is_abandoned(7) and not requests.has("single"), "no longer awaited"
    assert requests.end_abandoned(7) is request, "its last reply hands it back for cleanup"
    assert not requests.is_abandoned(7) and requests.drop_all() == [], "then nothing keeps it"


def test_dropping_every_request_hands_back_the_abandoned_ones_too():
    """A worker that stops answers nothing: each request's temporary files go."""
    requests = Requests()
    live, given_up = InFlight("single"), InFlight("recomposite")
    requests.add(1, live)
    requests.add(2, given_up)
    requests.abandon([2])
    assert requests.drop_all() == [live, given_up], "live and abandoned alike"
    assert not requests.any_live() and not requests.is_abandoned(2), "and none is kept"
