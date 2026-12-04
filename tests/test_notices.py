"""The dialogs that replace a few error toasts (notices.py): what each says; one at a time, once."""

from __future__ import annotations

import pytest

import notices
from notices import Activity, Added, Gate, Kind, Look, NoticeQueue, Screen


def nothing() -> None:
    pass


def pytorch(key: str = "pytorch-install:aaaa") -> notices.Notice:
    return notices.pytorch_failed("Installing the lock failed", "DirectML", nothing, key)


def gpu(worker: int = 1, what: str = "Segment") -> notices.Notice:
    return notices.gpu_fault(what, "device kernel image is invalid", nothing, worker)


def save(name: str = "cat.png") -> notices.Notice:
    return notices.save_failed(f"Couldn't save {name}", "disk full", nothing, nothing)


def update() -> notices.Notice:
    return notices.update_failed("1.6.0", "1.5.0", "Setup stopped", None, nothing, nothing)


def opened(*shown_before: str) -> NoticeQueue:
    queue = NoticeQueue(shown_before)
    queue.open()
    return queue


def shown_in_turn(queue: NoticeQueue) -> list[Kind]:
    """Every notice the queue hands out, each closed before the next."""
    kinds = []
    while (notice := queue.next(Screen.FREE)) is not None:
        kinds.append(notice.kind)
        queue.closed()
    return kinds


# ---------------------------------------------------------------------------
# One at a time, in order
# ---------------------------------------------------------------------------


def test_notices_show_in_the_stated_order_whatever_order_they_came_in():
    """The launch's news (a failed update, then PyTorch) before the session's."""
    queue = opened()
    for notice in (save(), gpu(), pytorch(), update()):
        queue.add(notice)
    assert shown_in_turn(queue) == [
        Kind.UPDATE_FAILED,
        Kind.PYTORCH_FAILED,
        Kind.GPU_FAULT,
        Kind.SAVE_FAILED,
    ]


def test_nothing_shows_before_the_launchs_own_dialogs_are_over():
    """The gate opens after "What's new": a notice never takes its place."""
    queue = NoticeQueue()
    queue.add(pytorch())
    assert queue.gate is Gate.CLOSED and queue.next(Screen.FREE) is None
    queue.open()
    assert queue.next(Screen.FREE) is not None


def test_nothing_shows_over_another_dialog():
    queue = opened()
    queue.add(save())
    assert queue.next(Screen.BUSY) is None, "the update dialog or GPU support is up"
    assert queue.next(Screen.FREE) is not None, "it shows once that dialog closes"


def test_one_notice_shows_at_a_time():
    queue = opened()
    queue.add(save("a.png"))
    queue.add(save("b.png"))
    first = queue.next(Screen.FREE)
    assert queue.next(Screen.FREE) is None, "the second waits for the first to close"
    queue.closed()
    second = queue.next(Screen.FREE)
    assert first is not None and second is not None and first.heading != second.heading


def test_the_queue_is_idle_only_once_nothing_shows_or_waits():
    """The launch's step ends then, and the update banner may rise."""
    queue = opened()
    queue.add(pytorch())
    assert queue.activity is Activity.ACTIVE
    queue.next(Screen.FREE)
    assert queue.activity is Activity.ACTIVE, "it still shows"
    queue.closed()
    assert queue.activity is Activity.IDLE


# ---------------------------------------------------------------------------
# Each failure once
# ---------------------------------------------------------------------------


def test_a_failed_pytorch_install_shows_once_not_at_every_launch():
    """The worker sends it at every start; the saved key stops it after the first."""
    first = opened()
    first.add(pytorch())
    assert shown_in_turn(first) == [Kind.PYTORCH_FAILED]
    later = opened(*first.saved())
    assert later.add(pytorch()) is Added.SEEN
    assert shown_in_turn(later) == []


def test_a_new_pytorch_failure_shows_again():
    """Another try failed: the worker names it anew."""
    first = opened()
    first.add(pytorch("pytorch-install:aaaa"))
    shown_in_turn(first)
    later = opened(*first.saved())
    assert later.add(pytorch("pytorch-install:bbbb")) is Added.QUEUED


def test_a_notice_sent_again_while_it_waits_or_shows_queues_once():
    """A worker restarted meanwhile sends PyTorch's notice again."""
    queue = opened()
    queue.add(pytorch())
    assert queue.add(pytorch()) is Added.SEEN, "while it waits"
    queue.next(Screen.FREE)
    assert queue.add(pytorch()) is Added.SEEN, "while it shows"


def test_a_gpu_fault_shows_once_for_its_worker_and_isnt_saved():
    """The next worker starts on the GPU afresh, so its own fault is news."""
    queue = opened()
    queue.add(gpu(worker=1))
    shown_in_turn(queue)
    assert queue.add(gpu(worker=1)) is Added.SEEN
    assert queue.add(gpu(worker=2)) is Added.QUEUED
    assert queue.saved() == [], "a fault is this session's, never a later launch's"


def test_every_failed_save_shows():
    """Each is its own failure: none is "seen" because another was."""
    queue = opened()
    queue.add(save())
    shown_in_turn(queue)
    assert queue.add(save()) is Added.QUEUED


def test_only_the_last_saved_keys_are_kept():
    queue = opened(*(f"pytorch-install:{n:04d}" for n in range(notices.SHOWN_KEPT)))
    queue.add(pytorch("pytorch-install:new"))
    shown_in_turn(queue)
    saved = queue.saved()
    assert len(saved) == notices.SHOWN_KEPT and saved[-1] == "pytorch-install:new"
    assert "pytorch-install:0000" not in saved, "the oldest goes"


# ---------------------------------------------------------------------------
# What each says, and its buttons
# ---------------------------------------------------------------------------


def labels(notice: notices.Notice) -> list[str]:
    return [response.label for response in notice.responses]


@pytest.mark.parametrize(
    ("notice", "suggested"),
    [
        # GPU support tries adding PyTorch again.
        (pytorch(), "GPU support…"),
        # A new worker tries the GPU again.
        (gpu(), "Restart bg-be-gone"),
        # The same save, from where it started.
        (save(), "Try again"),
        # The update, with the Setup already downloaded.
        (update(), "Try again"),
    ],
    ids=["pytorch", "gpu-fault", "save", "update"],
)
def test_each_dialogs_way_forward_is_its_one_suggested_labeled_button(notice, suggested):
    """Blue and labeled, never color alone (her colorblind rule)."""
    marked = [r.label for r in notice.responses if r.look is Look.SUGGESTED]
    assert marked == [suggested]


def test_pytorchs_dialog_says_why_and_what_keeps_birefnet_running():
    notice = notices.pytorch_failed("installing the lock failed.", "DirectML", nothing, "k")
    assert notice.heading == "PyTorch couldn't be added"
    assert "Installing the lock failed." in notice.body, "why, as a sentence"
    assert "ONNX Runtime on DirectML" in notice.body, "what runs BiRefNet meanwhile"
    assert labels(notice) == ["Close", "GPU support…"]


def test_a_gpu_faults_dialog_offers_to_keep_going_on_the_cpu():
    notice = gpu(what="BiRefNet General")
    assert notice.heading == "BiRefNet General moved to the CPU"
    assert "device kernel image is invalid" in notice.body
    assert labels(notice) == ["Keep going on the CPU", "Restart bg-be-gone"]


def test_a_failed_updates_dialog_says_the_old_version_still_runs_and_where_the_log_is():
    notice = notices.update_failed(
        "1.6.0", "1.5.0", "the probe failed", r"C:\logs\setup-1.6.0.log", nothing, nothing
    )
    assert notice.heading == "bg-be-gone 1.6.0 couldn't be installed"
    assert "The probe failed." in notice.body
    assert "bg-be-gone 1.5.0 still runs" in notice.body
    assert r"C:\logs\setup-1.6.0.log" in notice.body, "for a bug report"
    assert labels(notice) == ["Close", "Open log", "Try again"]


def test_a_failed_update_with_no_log_offers_none():
    assert labels(update()) == ["Close", "Try again"]


def test_a_failed_saves_dialog_offers_the_log():
    assert labels(save()) == ["Close", "Open log", "Try again"]


def test_a_response_runs_what_it_does_and_escape_only_closes():
    ran: list[str] = []
    notice = notices.save_failed(
        "Couldn't save cat.png", "disk full", lambda: ran.append("again"), lambda: ran.append("log")
    )
    notice.answer(notices.TRY_AGAIN)
    notice.answer(notices.OPEN_LOG)
    notice.answer(notices.CLOSE)
    assert ran == ["again", "log"]


@pytest.mark.parametrize(
    ("exit_code", "reason", "log_reason", "why"),
    [
        # The helper's own: Setup never ran.
        (-1, "the downloaded Setup is gone", "", "the downloaded Setup is gone"),
        # Setup's log says why.
        (1, "", "The worker exited before it sent ready", "The worker exited before it sent ready"),
        # Nothing says why: the exit code, and the log the dialog names.
        (5, "", "", "Setup stopped with exit code 5"),
    ],
    ids=["helper", "setup-log", "exit-code"],
)
def test_why_an_update_failed_comes_from_the_best_source_there_is(
    exit_code, reason, log_reason, why
):
    assert notices.update_failed_why(exit_code, reason, log_reason) == why
