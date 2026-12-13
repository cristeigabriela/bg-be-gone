"""BiRefNet in fp16 on PyTorch: the setting, the fp16 check, and the redo in fp32.

Runs testdata/half_precision_worker.py: the worker with BiRefNet's PyTorch
sessions standing in at the engine's edge, on a stand-in "AMD" GPU, and a
stand-in SAM resident beside it.
"""

import os
import sys

import pytest

from workerpipe import TESTDATA, WORKER

LAUNCHER = TESTDATA / "half_precision_worker.py"
IMAGE = TESTDATA / "subject.png"


@pytest.fixture
def start(start_worker, tmp_path):
    """Start the stand-in worker with `env` added, PyTorch the engine."""

    def started(**env):
        base = {
            k: v
            for k, v in os.environ.items()
            if k not in {"BGBG_ENGINE", "BGBG_NO_TORCH", "BGBG_NO_ROCM", "BGBG_TEST_HALF"}
        }
        base.update(
            BGBG_ENGINE="torch",
            BGBG_TEST_TORCH_GPU="1",
            BGBG_TEST_FREE_MIB="10000",
            BGBG_PROFILE=str(tmp_path / "no-profile.json"),
            BGBG_GPU_ENV=str(TESTDATA / "gpu-env" / "empty.env"),
            PYTHONPATH=os.pathsep.join(
                [str(TESTDATA / "fake_torch"), os.environ.get("PYTHONPATH", "")]
            ),
        )
        base.update(env)
        return start_worker(base, command=[sys.executable, str(LAUNCHER), str(WORKER.parent)])

    return started


def probe(w):
    return w.ask({"op": "probe"}, until={"probe"})[0]


def generate(w, tmp_path, **fields):
    """A Generate with u2netp standing in for BiRefNet; its last reply and all on the way."""
    reply, seen = w.ask(
        {
            "op": "single",
            "model": "u2netp",
            "input": str(IMAGE),
            "output": str(tmp_path / "cutout.png"),
            **fields,
        },
        until={"done_single", "error"},
    )
    assert reply["type"] == "done_single", reply.get("message")
    return reply, seen


def load_sam(w, tmp_path):
    reply, _ = w.ask(
        {"op": "seg_load", "input": str(IMAGE), "maskdir": str(tmp_path)},
        until={"seg_ready", "error"},
    )
    assert reply["type"] == "seg_ready", reply.get("message")
    assert probe(w)["encoder_loaded"] is True, "SAM's encoder is on the GPU to begin with"


def test_onnx_fallback_makes_room_even_when_pytorch_would_fit(start, tmp_path):
    """3,000 MiB fits the PyTorch model in fp16 but not its ONNX export."""
    w = start(BGBG_TEST_FREE_MIB="3000", BGBG_TEST_HALF="load-fails")
    load_sam(w, tmp_path)
    reply, _ = generate(w, tmp_path)
    assert reply["device"]["provider"] == "CPUExecutionProvider", "ONNX ran the cut-out"
    assert probe(w)["encoder_loaded"] is False, "SAM made room for the larger ONNX model"


def test_a_broken_fp16_result_is_redone_in_fp32_which_alone_needs_sams_room(start, tmp_path):
    """3,000 MiB free, SAM resident: fp16 (2,225 MiB) fits beside its encoder,
    fp32 (4,102) doesn't. The broken fp16 cut-out is redone in fp32 from the
    checkpoint, and fp16 stays off for the worker's life."""
    w = start(BGBG_TEST_FREE_MIB="3000", BGBG_TEST_HALF="nonfinite")
    load_sam(w, tmp_path)
    reply, seen = generate(w, tmp_path)
    assert (tmp_path / "cutout.png").exists(), "the same image still gets its cut-out"
    assert reply["device"]["provider"] == "PyTorch", "on PyTorch, not the CPU"
    seen_probe = probe(w)
    assert seen_probe["built"] == ["fp16", "fp32"], "fp16 first, then fp32 from the checkpoint"
    assert seen_probe["encoder_loaded"] is False, "fp32's own figure made SAM's encoder go"
    log = w.log_text()
    assert "needs 2225 MiB" not in log, "fp16's load fitted beside SAM's encoder"
    assert log.index("Half precision gave a broken result") < log.index("needs 4102 MiB"), (
        "the encoder went for the fp32 reload, after fp16 broke, not before"
    )
    assert any(r.get("type") == "precision" and r["half"] == "unusable" for r in seen), (
        "the window hears fp16 is off, for every model's figures"
    )

    w.ask({"op": "unload", "scope": "bg"}, until={"unloaded"})
    generate(w, tmp_path)
    assert probe(w)["built"] == ["fp16", "fp32", "fp32"], (
        "after the page change's unload, the reload goes straight to fp32"
    )


@pytest.mark.parametrize(
    "fields, built",
    [
        # Full precision on: the window asks for fp32.
        pytest.param({"precision": "fp32"}, "fp32", id="full"),
        # Off: fp16.
        pytest.param({"precision": "fp16"}, "fp16", id="half"),
        # A request from before the field: fp16, the default.
        pytest.param({}, "fp16", id="unsaid"),
    ],
)
def test_the_requests_precision_is_what_the_session_is_made_in(start, tmp_path, fields, built):
    w = start()
    _, seen = generate(w, tmp_path, **fields)
    assert probe(w)["built"] == [built]
    devices = [r for r in seen if r.get("type") == "device"]
    assert [d.get("precision") for d in devices] == [built], (
        "the device reply says what runs, so the Model row shows its figure"
    )


def test_switching_the_setting_makes_a_session_in_the_new_precision(start, tmp_path):
    """The session cache keys on the precision: no restart, no stale fp16."""
    w = start()
    generate(w, tmp_path, precision="fp16")
    generate(w, tmp_path, precision="fp32")
    generate(w, tmp_path, precision="fp32")
    assert probe(w)["built"] == ["fp16", "fp32"], "one load per switch, reused after"


def test_a_gpu_that_fails_the_fp16_check_runs_birefnet_in_fp32_on_pytorch(start, tmp_path):
    """Never on ONNX Runtime for it: PyTorch's fp32 is still faster and lighter."""
    w = start(BGBG_TEST_HALF="check-fails")
    status, _ = w.ask({"op": "engine_status"}, until={"engine_status"})
    assert (status["state"], status["half"]) == ("ready", "unusable"), (
        "PyTorch started; only fp16 is off"
    )
    assert "non-finite fp16" in status["half_reason"], "and it says why"
    reply, _ = generate(w, tmp_path, precision="fp16")
    assert probe(w)["built"] == ["fp32"], "fp16 asked for, fp32 made"
    assert reply["device"]["provider"] == "PyTorch", "still on PyTorch"
