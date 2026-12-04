"""A GPU fault in the worker: one retry on a fresh GPU model, then the CPU until restart.

Runs testdata/gpu_fault_worker.py: the worker with a stand-in GPU whose
first BGBG_TEST_FAULTS runs raise a GPU fault, under Segment's stand-in SAM
and rembg's u2netp. The fault is the one that made every find fail on an
RX 6750 XT: torch.AcceleratorError, "device kernel image is invalid".
"""

import enum
import os
import sys

import pytest

from workerpipe import TESTDATA, WORKER

LAUNCHER = TESTDATA / "gpu_fault_worker.py"
IMAGE = TESTDATA / "subject.png"  # 256x256
BOX = [64, 64, 192, 192]
SEGMENT_ON_CPU = (
    "The GPU failed (device kernel image is invalid), so Segment runs on the CPU "
    "until bg-be-gone restarts."
)
# Every GPU run faults: more than any retry takes.
ALWAYS = "99"


class Fault(enum.Enum):
    """What the stand-in GPU raises (gpu_fault_worker.py's BGBG_TEST_FAULT)."""

    ACCELERATOR = "accelerator"  # torch.AcceleratorError
    WORDS = "words"  # a plain RuntimeError in ONNX Runtime's CUDA words
    OUT_OF_MEMORY = "oom"  # torch.OutOfMemoryError


@pytest.fixture
def start(start_worker):
    def started(faults, fault=Fault.ACCELERATOR, **env):
        return start_worker(
            {
                **os.environ,
                "BGBG_TEST_FAULTS": str(faults),
                "BGBG_TEST_FAULT": fault.value,
                **env,
            },
            command=[sys.executable, str(LAUNCHER), str(WORKER.parent)],
        )

    return started


def probe(w):
    return w.ask({"op": "probe"}, until={"probe"})[0]


def load(w, tmp_path):
    reply, _ = w.ask(
        {"op": "seg_load", "input": str(IMAGE), "maskdir": str(tmp_path)},
        until={"seg_ready", "error"},
    )
    assert reply["type"] == "seg_ready", reply.get("message")
    return reply


def find(w):
    """A find for the Objects list; (its last reply, every reply on the way)."""
    return w.ask({"op": "seg_refine", "box": BOX, "purpose": "find"}, until={"seg_found", "error"})


def notices(seen):
    return [r["message"] for r in seen if r.get("type") == "notice"]


def test_a_passing_gpu_fault_is_retried_once_on_a_fresh_gpu_model(start, tmp_path):
    w = start(faults=1)
    load(w, tmp_path)
    reply, seen = find(w)
    assert reply["type"] == "seg_found", reply.get("message")
    assert reply["candidates"], "the find found the box's object"
    seen_probe = probe(w)
    assert seen_probe["sessions"] == {"cuda": 2, "cpu": 0}, "a fresh model on the GPU, no CPU"
    assert seen_probe["runs"] == {"cuda": 2, "cpu": 0}, "the faulted run, then its retry"
    assert notices(seen) == [], "the user had nothing to act on"


@pytest.mark.parametrize(
    "fault",
    [
        # PyTorch's own type says it.
        pytest.param(Fault.ACCELERATOR, id="accelerator-error"),
        # Only the words say it, as ONNX Runtime's CUDA provider raises it.
        pytest.param(Fault.WORDS, id="cuda-words"),
    ],
)
def test_a_lasting_gpu_fault_moves_segment_to_the_cpu_and_the_find_succeeds(start, tmp_path, fault):
    w = start(faults=2, fault=fault)
    load(w, tmp_path)
    reply, seen = find(w)
    assert reply["type"] == "seg_found", reply.get("message")
    assert reply["candidates"], "the find was redone on the CPU"
    devices = [r for r in seen if r.get("type") == "device"]
    assert [(d["label"], d["gpu"]) for d in devices] == [("CPU", False)], (
        "the window's device label moves to the CPU"
    )
    assert probe(w)["runs"] == {"cuda": 2, "cpu": 1}, "the fault, its retry, then the CPU"


def test_the_window_hears_why_segment_runs_on_the_cpu_with_its_device(start, tmp_path):
    """So its rows say "on the CPU, since the GPU failed", now and for the next image."""
    w = start(faults=2)
    load(w, tmp_path)
    _, seen = find(w)
    devices = [r for r in seen if r.get("type") == "device"]
    assert [d.get("gpu_failed") for d in devices] == ["device kernel image is invalid"]
    assert load(w, tmp_path)["gpu_failed"] == "device kernel image is invalid", (
        "the next image's seg_ready says it too"
    )


def test_the_user_hears_once_why_segment_moved_to_the_cpu(start, tmp_path):
    w = start(faults=2)
    load(w, tmp_path)
    _, first = find(w)
    assert notices(first) == [SEGMENT_ON_CPU]
    _, second = find(w)
    assert notices(second) == [], "said once, not on every find"


def test_the_notice_offers_the_restart_that_brings_the_gpu_back(start, tmp_path):
    """The window makes it a dialog: what moved, why, and Restart, which starts a new worker."""
    w = start(faults=2)
    load(w, tmp_path)
    _, seen = find(w)
    [notice] = [r for r in seen if r.get("type") == "notice"]
    assert notice.get("action") == "restart", "a new worker gets a new GPU context"
    assert (notice.get("what"), notice.get("reason")) == (
        "Segment",
        "device kernel image is invalid",
    ), "the dialog says what moved to the CPU, and why, on their own"


def test_after_the_move_segment_never_tries_the_gpu_again(start, tmp_path):
    """Until bg-be-gone restarts: the next find and the next image stay on the CPU."""
    w = start(faults=2)
    load(w, tmp_path)
    find(w)
    reply, _ = find(w)
    assert reply["type"] == "seg_found", reply.get("message")
    ready = load(w, tmp_path)
    assert (ready["label"], ready["gpu"]) == ("CPU", False), "the next image loads on the CPU"
    find(w)
    assert probe(w)["runs"] == {"cuda": 2, "cpu": 3}, "no GPU run after the move"


def test_find_all_after_a_lasting_gpu_fault_runs_on_the_cpu(start, tmp_path):
    w = start(faults=2)
    load(w, tmp_path)
    reply, seen = w.ask(
        {"op": "seg_everything", "points_per_side": 2}, until={"seg_objects", "error"}
    )
    assert reply["type"] == "seg_objects", reply.get("message")
    assert notices(seen) == [SEGMENT_ON_CPU]
    assert probe(w)["runs"]["cpu"] > 0, "the grid was decoded on the CPU"


def test_a_fault_that_persists_on_the_cpu_ends_in_one_clear_error(start, tmp_path):
    w = start(faults=ALWAYS, BGBG_TEST_CPU_FAILS="1")
    load(w, tmp_path)
    reply, _ = find(w)
    assert reply["type"] == "error"
    assert reply["message"] == (
        "The GPU failed (device kernel image is invalid), and Segment failed on the CPU too: "
        "stand-in CPU failure"
    )
    assert probe(w)["runs"] == {"cuda": 2, "cpu": 1}, "one try each: no loop"
    again, _ = find(w)
    assert again["type"] == "error", "the next find fails on the CPU too"
    assert probe(w)["runs"] == {"cuda": 2, "cpu": 2}, "and doesn't go back to the GPU"


def test_out_of_vram_on_a_find_is_no_gpu_fault(start, tmp_path):
    """Out of memory keeps its own handling: no fresh model, no move to the CPU."""
    w = start(faults=1, fault=Fault.OUT_OF_MEMORY)
    load(w, tmp_path)
    reply, seen = find(w)
    assert reply["type"] == "error", "a find out of VRAM fails; only a load steps down"
    assert probe(w)["sessions"] == {"cuda": 1, "cpu": 0}
    assert notices(seen) == []


def generate(w, tmp_path):
    reply, seen = w.ask(
        {
            "op": "single",
            "model": "u2netp",
            "input": str(IMAGE),
            "output": str(tmp_path / "cutout.png"),
        },
        until={"done_single", "error"},
    )
    assert reply["type"] == "done_single", reply.get("message")
    return reply, seen


def test_background_removal_retries_a_passing_gpu_fault_on_the_gpu(start, tmp_path):
    w = start(faults=1)
    reply, seen = generate(w, tmp_path)
    assert reply["device"]["gpu"] is True, "the fresh GPU session made the cut-out"
    assert probe(w)["sessions"] == {"cuda": 2, "cpu": 0}
    assert notices(seen) == []


class Job(enum.Enum):
    """Which part of the worker the fault hits, by the name its log line gives it."""

    SEGMENT = "Segment"  # a find
    BACKGROUND_REMOVAL = "u2netp"  # a Generate, under its model's name


@pytest.mark.parametrize(
    "job",
    [
        # Segment's find.
        pytest.param(Job.SEGMENT, id="segment"),
        # A Generate's cut-out.
        pytest.param(Job.BACKGROUND_REMOVAL, id="background-removal"),
    ],
)
def test_a_passing_gpu_fault_logs_that_the_fresh_gpu_session_ran_it(start, tmp_path, job):
    """uidrive reads this line as the worker having recovered, so its session goes on."""
    w = start(faults=1)
    if job is Job.SEGMENT:
        load(w, tmp_path)
        find(w)
    else:
        generate(w, tmp_path)
    assert f"{job.value} ran on a fresh GPU session after the fault" in w.log_text()


def test_background_removal_moves_to_the_cpu_after_a_lasting_gpu_fault(start, tmp_path):
    w = start(faults=2)
    first, seen = generate(w, tmp_path)
    assert (first["device"]["label"], first["device"]["gpu"]) == ("CPU", False)
    assert notices(seen) == [
        "The GPU failed (device kernel image is invalid), so u2netp runs on the CPU "
        "until bg-be-gone restarts."
    ]
    second, seen = generate(w, tmp_path)
    assert second["device"]["gpu"] is False, "it stays on the CPU"
    assert notices(seen) == [], "said once"
    assert probe(w)["runs"] == {"cuda": 2, "cpu": 2}, "no GPU run after the move"


def test_the_window_hears_why_a_background_model_runs_on_the_cpu(start, tmp_path):
    """Every Generate after the move says why, so Single's rows keep saying it."""
    w = start(faults=2)
    for _ in range(2):
        _, seen = generate(w, tmp_path)
        devices = [r for r in seen if r.get("type") == "device" and not r["gpu"]]
        assert [d.get("gpu_failed") for d in devices] == ["device kernel image is invalid"]
