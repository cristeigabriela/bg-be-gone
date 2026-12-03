"""GPU support's dialog, driven in the real window, on a stand-in RX 9070.

The app runs as an AppImage would (BGBG_RUNTIMES), with a stand-in GPU
(BGBG_GPU_STANDIN): its PyTorch lock is served from a local index, slowly
enough to watch, and installed by real pip. Only the GPU test is a stand-in.
"""

from __future__ import annotations

import enum
import json
import shutil
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TESTS))
from drive import SUBJECT, Page  # noqa: E402
from indexserver import Body, IndexServer, make_wheel, write_lock  # noqa: E402

GPU_SETUP = TESTS / "testdata" / "gpu-setup"
REPO_LOCKS = TESTS.parent / "packaging" / "locks"
FOUND = "Found: AMD Radeon RX 9070/9070 XT/9070 GRE (gfx1201)"
# Big enough that Body.SLOW takes several seconds: the bar has time to show bytes.
WHEEL_PADDING = 3 << 20


class Rocm(enum.Enum):
    """Whether the stand-in PC has ROCm 7, which ONNX Runtime's ROCm build needs."""

    MISSING = "missing"  # the real lock: its row says why it can't run
    INSTALLED = "installed"  # a stand-in lock that needs no system library


def standin_env(tmp_path, rocm: Rocm):
    """The app's environment for a stand-in RX 9070, its locks served locally."""
    torch = make_wheel(GPU_SETUP / "packages" / "torch", "torch", "2.15.0", WHEEL_PADDING)
    # Named onnxruntime: make_wheel names the package folder after it, and the GPU test
    # imports onnxruntime, as onnxruntime-rocm's real wheel provides.
    ort = make_wheel(GPU_SETUP / "packages" / "onnxruntime", "onnxruntime", "1.22.2", WHEEL_PADDING)
    server = IndexServer({torch[0]: torch[1], ort[0]: ort[1]}, Body.SLOW)
    locks = tmp_path / "locks"
    locks.mkdir()
    write_lock(locks / "linux-torch-rocm-gfx1201.txt", server.url, {"torch==2.15.0": torch})
    if rocm is Rocm.MISSING:
        shutil.copy(REPO_LOCKS / "linux-ort-rocm.txt", locks)
    else:
        write_lock(
            locks / "linux-ort-rocm.txt",
            server.url,
            {"onnxruntime==1.22.2": ort},
            ("Gfx-Targets: gfx1201",),
        )
    standin = tmp_path / "standin.json"
    standin.write_text(
        json.dumps(
            {
                "vendor": "amd",
                "name": "AMD Radeon RX 9070/9070 XT/9070 GRE",
                "gfx": "gfx1201",
                "locks_dir": str(locks),
                "probe_script": str(GPU_SETUP / "standin_probe.py"),
            }
        ),
        encoding="utf-8",
    )
    env = {
        "BGBG_RUNTIMES": str(tmp_path / "runtimes"),
        "BGBG_GPU_STANDIN": str(standin),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "STANDIN_PROBE": "pass",
    }
    return env, server


@pytest.fixture
def rx9070(tmp_path):
    env, server = standin_env(tmp_path, Rocm.MISSING)
    yield env
    server.close()


@pytest.fixture
def rx9070_with_rocm(tmp_path):
    env, server = standin_env(tmp_path, Rocm.INSTALLED)
    yield env
    server.close()


def test_gpu_support_adds_pytorch_with_its_progress_and_says_it_is_in_place(app, rx9070):
    window = app(env=rx9070, settings={"first_run_setup": "offered"})
    window.settle()
    window.session.action("win.gpu-support")
    window.wait_for(lambda: window.session.find({"text": FOUND}), what="the GPU it found")
    window.wait_for(lambda: window.session.find({"type": "GtkButton", "label": "Add"}))
    assert window.session.find({"contains": "needs ROCm 7 installed"}), (
        "the GPU ONNX Runtime row says why it can't run"
    )
    window.session.screenshot("gpu-support-before")

    window.session.record_start("gpu-support-add", shrink=1.0)
    window.session.activate({"type": "GtkButton", "label": "Add"})
    window.wait_for(
        lambda: window.session.find({"type": "GtkProgressBar", "contains": "MB /"}),
        what="the bar counting bytes",
    )
    window.session.screenshot("gpu-support-downloading")
    window.wait_for(
        lambda: window.session.find({"text": "✓ Installed"}), timeout_s=120, what="Installed"
    )
    window.session.record_stop()
    window.session.screenshot("gpu-support-after")
    assert window.session.find({"contains": "Runs on Stand-in GPU"}), "it says what it ran on"


def test_the_first_run_offers_the_same_choices_and_sets_up_what_stays_ticked(app, rx9070):
    window = app(env=rx9070)
    window.wait_for(
        lambda: window.session.find({"type": "AdwSwitchRow", "title": "PyTorch (gfx1201)"}),
        what="the first run's choices",
    )
    assert window.session.find(
        {"type": "AdwSwitchRow", "title": "PyTorch (gfx1201)", "active": True}
    ), "PyTorch is ticked by default"
    assert window.session.find({"contains": "isn't running from an AppImage"}), (
        "the menu entry says why it can't be set up here"
    )
    # Not the real 900 MB model, in a test.
    window.session.activate({"type": "AdwSwitchRow", "title": "First model"})
    window.settle()  # the switch's slide ends before the picture
    window.session.screenshot("first-run")
    window.session.activate({"type": "GtkButton", "label": "Set up"})
    window.wait_for(
        lambda: window.session.find({"text": "✓ Installed"}),
        timeout_s=120,
        what="PyTorch installed from the first run",
    )
    window.session.screenshot("first-run-done")


@pytest.fixture
def rtx3060(tmp_path):
    """A stand-in RTX 3060 with nothing installed; its locks are the tests' own, never served."""
    standin = tmp_path / "standin.json"
    standin.write_text(
        json.dumps(
            {
                "vendor": "nvidia",
                "name": "NVIDIA GeForce RTX 3060",
                "cap": "8.6",
                "driver": "580.65",
                "locks_dir": str(GPU_SETUP / "locks"),
                "probe_script": str(GPU_SETUP / "standin_probe.py"),
            }
        ),
        encoding="utf-8",
    )
    return {"BGBG_RUNTIMES": str(tmp_path / "runtimes"), "BGBG_GPU_STANDIN": str(standin)}


def test_the_first_runs_gpu_onnx_runtime_follows_the_pytorch_switch(app, rtx3060):
    """NVIDIA's CUDA 13 build runs on PyTorch's CUDA libraries; without PyTorch, CUDA 12's."""
    window = app(env=rtx3060)
    torch = {"type": "AdwSwitchRow", "title": "PyTorch (CUDA 13)"}
    window.wait_for(lambda: window.session.find(torch), what="the first run's choices")
    assert window.session.find({"type": "AdwSwitchRow", "title": "GPU ONNX Runtime (CUDA 13)"})
    window.settle()
    window.session.screenshot("first-run-nvidia-with-pytorch")
    window.session.record_start("first-run-nvidia-pytorch-switch", shrink=1.0)
    window.session.activate(torch)
    window.wait_for(
        lambda: window.session.find(
            {"type": "AdwSwitchRow", "title": "GPU ONNX Runtime (CUDA 12)"}
        ),
        what="the ONNX Runtime build that brings its own CUDA libraries",
    )
    window.settle()
    window.session.record_stop()
    window.session.screenshot("first-run-nvidia-without-pytorch")


def test_an_onnx_only_model_on_the_cpu_gets_the_gpu_onnx_runtime_by_itself(app, rx9070_with_rocm):
    # Silueta (43 MB) has no PyTorch build: it runs on ONNX Runtime, here on the CPU.
    single = app(
        env=rx9070_with_rocm,
        settings={"subject": "custom", "model": "silueta", "first_run_setup": "offered"},
    )
    single.open_on(Page.SINGLE, SUBJECT)
    single.session.click({"widget": {"type": "AdwButtonContent", "text": "Generate"}})
    single.wait_for(
        lambda: single.session.find({"contains": "Getting GPU support for"}),
        timeout_s=300,
        what="the footer getting the GPU ONNX Runtime",
    )
    single.session.screenshot("auto-onnx-running")
    single.wait_for(
        lambda: single.session.find({"contains": "is in place"}),
        timeout_s=120,
        what="the footer saying it's in place",
    )
    single.session.screenshot("auto-onnx-done")


@pytest.fixture
def directml_install(tmp_path):
    """The directml build's GPU support: stand-in scripts, and a worker folder of its own.

    The scripts (testdata/gpu-setup/windows/tools) stand in for Setup's GPU
    check and Enable-PyTorch.ps1; the window's own download, hash check and
    folder swap are real. The swap renames the stand-in worker, never the
    worker the test window runs.
    """
    torch = make_wheel(GPU_SETUP / "packages" / "torch", "torch", "2.15.0", WHEEL_PADDING)
    server = IndexServer({torch[0]: torch[1]}, Body.SLOW)
    tools = tmp_path / "tools"
    shutil.copytree(GPU_SETUP / "windows" / "tools", tools)
    (tools / "locks").mkdir()
    write_lock(
        tools / "locks" / "windows-torch-rocm-gfx1201.txt", server.url, {"torch==2.15.0": torch}
    )
    worker = tmp_path / "worker"
    worker.mkdir()
    (worker / "which.txt").write_text("the directml worker", encoding="utf-8")
    standin = tmp_path / "standin.json"
    standin.write_text(
        json.dumps({"tools": str(tools), "worker_dir": str(worker)}), encoding="utf-8"
    )
    yield {"BGBG_GPU_STANDIN": str(standin)}, worker
    server.close()


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows directml build's GPU support")
def test_windows_gpu_support_adds_pytorch_and_swaps_the_worker_in(app, directml_install):
    env, worker = directml_install
    window = app(env=env, settings={"first_run_setup": "offered"})
    window.settle()
    window.session.action("win.gpu-support")
    window.wait_for(
        lambda: window.session.find({"text": "Found: AMD Radeon RX 9070 XT (gfx1201)"}),
        what="the GPU Setup's check found",
    )
    assert window.session.find({"contains": "DirectML, part of this build"}), (
        "the ONNX row says DirectML runs those models already"
    )
    window.session.screenshot("windows-gpu-support-before")
    window.session.activate({"type": "GtkButton", "label": "Add"})
    window.wait_for(
        lambda: window.session.find({"type": "GtkProgressBar", "contains": "MB /"}),
        what="the bar counting bytes",
    )
    window.session.screenshot("windows-gpu-support-downloading")
    window.wait_for(
        lambda: (worker / "installed.txt").exists(),
        timeout_s=120,
        what="the tested worker swapped in once the window's own was closed",
    )
    window.wait_for(lambda: window.session.find({"text": "✓ Installed"}), what="Installed")
    window.wait_for(
        lambda: window.session.find({"text": "Found: AMD Radeon RX 9070 XT (gfx1201)"}),
        what="the check after the install",
    )
    window.session.screenshot("windows-gpu-support-after")
