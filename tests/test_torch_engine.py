"""The PyTorch engine's checks that need no PyTorch: checkpoint integrity, and
how the worker falls back and reports when PyTorch can't run.

The worker tests put a stand-in torch package on PYTHONPATH
(testdata/fake_torch), which looks installed but has no GPU.
"""

import enum
import hashlib
import json
import os
import shutil
import sys
import threading
from dataclasses import replace
from pathlib import Path

import pytest

import download
from engines import torch_birefnet
from resumeserver import Connection, Pace, Ranges, Request, ResumeServer, Route
from workerpipe import TESTDATA, WORKER, Worker

FAKE_TORCH = TESTDATA / "fake_torch"
GOOD = b"checkpoint bytes"


@pytest.fixture
def release(tmp_path, monkeypatch):
    """A one-model "release" served from a folder, with its checkpoint's digest."""
    served = tmp_path / "release"
    served.mkdir()
    (served / "model.pth").write_bytes(GOOD)
    checkpoint = torch_birefnet.Checkpoint(
        served.as_uri() + "/", "model.pth", "swin_v1_t", hashlib.sha256(GOOD).hexdigest()
    )
    monkeypatch.setattr(torch_birefnet, "MODELS", {"birefnet-test": checkpoint})
    return served


def test_a_corrupt_cached_checkpoint_is_downloaded_again(release, tmp_path):
    cache = tmp_path / "models"
    cache.mkdir()
    (cache / "model.pth").write_bytes(b"cut short")
    path = torch_birefnet.ensure_checkpoint("birefnet-test", str(cache))
    with open(path, "rb") as f:
        assert f.read() == GOOD, "a cached file that fails its SHA-256 must be replaced"


def test_a_download_with_the_wrong_digest_is_refused(release, tmp_path):
    (release / "model.pth").write_bytes(b"tampered")
    with pytest.raises(torch_birefnet.ChecksumMismatchError):
        torch_birefnet.ensure_checkpoint("birefnet-test", str(tmp_path / "models"))
    assert not os.listdir(tmp_path / "models"), "nothing half-downloaded is left behind"


@pytest.fixture
def torch_env(tmp_path):
    """No engine named anywhere, and the stand-in torch importable."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"BGBG_ENGINE", "BGBG_NO_TORCH", "BGBG_NO_ROCM"}
    }
    env["XDG_CONFIG_HOME"] = str(tmp_path / "config")
    env["LOCALAPPDATA"] = str(tmp_path / "local")
    env["BGBG_PROFILE"] = str(tmp_path / "no-profile.json")
    env["BGBG_GPU_ENV"] = str(TESTDATA / "gpu-env" / "empty.env")
    env["PYTHONPATH"] = os.pathsep.join([str(FAKE_TORCH), env.get("PYTHONPATH", "")])
    env["BGBG_TEST_TORCH_IMPORTS"] = str(tmp_path / "torch-imports.txt")
    env["BGBG_TEST_TORCH_CALLS"] = str(tmp_path / "torch-calls.txt")
    return env


def torch_imported(env):
    """Whether the worker imported torch: the stand-in records each import."""
    return os.path.exists(env["BGBG_TEST_TORCH_IMPORTS"])


@pytest.fixture
def start_worker(tmp_path):
    started = []

    def start(env, command=None):
        w = Worker(tmp_path / f"worker-{len(started)}.log", env=env, command=command)
        started.append(w)
        return w

    yield start
    for w in started:
        w.close()


def test_pytorch_is_on_offer_when_installed(start_worker, torch_env):
    w = start_worker(torch_env)
    assert w.ready["engines"] == ["ort", "torch"], "the frontend shows the Engine setting"


@pytest.mark.parametrize(
    "asked, expected",
    [
        # Nothing asks for an engine, and PyTorch is installed: Automatic prefers it.
        ({}, "torch"),
        # Asked for and installed: PyTorch, before its start-up has even run.
        ({"BGBG_ENGINE": "torch"}, "torch"),
        # Asked for but switched off: ONNX Runtime, the engine that will run.
        ({"BGBG_ENGINE": "torch", "BGBG_NO_TORCH": "1"}, "ort"),
        # Switched off, and nothing asks: ONNX Runtime, with nothing to tell.
        ({"BGBG_NO_TORCH": "1"}, "ort"),
    ],
    ids=["nothing asked", "pytorch asked", "pytorch switched off", "automatic switched off"],
)
def test_ready_names_the_engine_that_runs_birefnet(start_worker, torch_env, asked, expected):
    w = start_worker(dict(torch_env, **asked))
    assert w.ready["engine"] == expected, "the frontend shows this engine's VRAM from the start"


class Build(enum.Enum):
    """Which torch the stand-in claims to be, through a dist-info in testdata/torch-builds."""

    ROCM = "rocm"
    CUDA = "cuda"
    UNSAID = None  # the stand-in alone: no metadata says


def as_build(env, build):
    """`env` with the stand-in torch's metadata saying `build`."""
    if build.value is None:
        return env
    folder = TESTDATA / "torch-builds" / build.value
    return dict(env, PYTHONPATH=os.pathsep.join([str(folder), env["PYTHONPATH"]]))


@pytest.mark.parametrize(
    "switch, build",
    [
        # Any PyTorch, whatever it was built for.
        pytest.param("BGBG_NO_TORCH", Build.CUDA, id="no-torch-on-cuda"),
        pytest.param("BGBG_NO_TORCH", Build.ROCM, id="no-torch-on-rocm"),
        # The AMD GPU's switch stops AMD's build.
        pytest.param("BGBG_NO_ROCM", Build.ROCM, id="no-rocm-on-rocm"),
    ],
)
def test_a_kill_switch_takes_pytorch_off_the_table(start_worker, torch_env, switch, build):
    env = as_build(dict(torch_env, BGBG_ENGINE="torch", **{switch: "1"}), build)
    w = start_worker(env)
    assert w.ready["engines"] == ["ort"], f"{switch} hides the PyTorch engine"
    reply, seen = w.ask({"op": "engine_status", "id": 1}, until={"engine_status"})
    notices = [r["message"] for r in seen if r.get("type") == "notice"]
    assert any(switch in m for m in notices), "the user learns which switch is set"
    assert reply["engine"] == "ort", "BiRefNet runs on ONNX Runtime"
    assert not torch_imported(env), f"{switch} stops PyTorch before it is imported"


@pytest.mark.parametrize(
    "build",
    [
        # An NVIDIA card's PyTorch, as PyTorch's index names it.
        pytest.param(Build.CUDA, id="cuda"),
        # A build whose version doesn't say (a plain 2.5.1 from PyPI is CUDA's).
        pytest.param(Build.UNSAID, id="unsaid"),
    ],
)
def test_the_amd_switch_leaves_a_pytorch_that_isnt_rocms_running(start_worker, torch_env, build):
    """BGBG_NO_ROCM takes the AMD GPU out; only a build that says it's ROCm's runs on it."""
    env = as_build(dict(torch_env, BGBG_ENGINE="torch", BGBG_NO_ROCM="1"), build)
    w = start_worker(env)
    assert w.ready["engines"] == ["ort", "torch"], "PyTorch stays on offer"
    assert w.ready["engine"] == "torch", "and runs BiRefNet"


@pytest.mark.parametrize(
    "build, stack",
    [
        # AMD's build: the rows show ROCm's measured figures before any model loads.
        pytest.param(Build.ROCM, "rocm", id="rocm"),
        # NVIDIA's build.
        pytest.param(Build.CUDA, "cuda", id="cuda"),
        # A version that doesn't say: the higher figures, to be safe.
        pytest.param(Build.UNSAID, "unknown", id="unsaid"),
    ],
)
def test_ready_names_the_installed_pytorchs_stack_before_it_starts(
    start_worker, torch_env, build, stack
):
    """PyTorch's start-up takes seconds; the model rows' VRAM can't wait for it."""
    env = as_build(torch_env, build)
    w = start_worker(env)
    assert w.ready["torch_stack"] == stack, "the window shows this stack's VRAM from the start"


def test_ready_names_no_stack_without_pytorch(start_worker, torch_env):
    env = {k: v for k, v in torch_env.items() if k != "PYTHONPATH"}
    w = start_worker(env)
    assert w.ready["torch_stack"] == "unknown", "no torch installed, no build to read"


@pytest.mark.parametrize(
    "users, seen",
    [
        # Nothing of the user's: expandable segments, under the name every build reads first.
        pytest.param({}, {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}, id="none"),
        # Each of the user's names alone is left in charge, and nothing is added beside it.
        pytest.param(
            {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128"},
            {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128"},
            id="cuda",
        ),
        # A default under the CUDA name would mask this one on ROCm, which reads CUDA first.
        pytest.param(
            {"PYTORCH_HIP_ALLOC_CONF": "max_split_size_mb:128"},
            {"PYTORCH_HIP_ALLOC_CONF": "max_split_size_mb:128"},
            id="hip",
        ),
        # The generic name, read last: a CUDA default would mask it on every build.
        pytest.param(
            {"PYTORCH_ALLOC_CONF": "max_split_size_mb:128"},
            {"PYTORCH_ALLOC_CONF": "max_split_size_mb:128"},
            id="generic",
        ),
    ],
)
def test_pytorch_gets_expandable_segments_unless_the_user_set_its_allocator(
    start_worker, torch_env, tmp_path, users, seen
):
    env = {k: v for k, v in torch_env.items() if k not in torch_birefnet.ALLOCATOR_VARS}
    env.update(users, BGBG_TEST_TORCH_ALLOC=str(tmp_path / "alloc.json"))
    w = start_worker(env)
    w.ask({"op": "engine_status", "id": 1}, until={"engine_status"})
    got = json.loads((tmp_path / "alloc.json").read_text(encoding="utf-8"))
    assert got == seen, "torch reads the user's allocator setting, or else expandable segments"


def test_an_allocator_variable_set_to_nothing_is_still_the_users():
    """It asks for PyTorch's own default; one beside it under another name would win."""
    environ = {"PYTORCH_HIP_ALLOC_CONF": ""}
    assert torch_birefnet.default_allocator(environ) == "PYTORCH_HIP_ALLOC_CONF"
    assert environ == {"PYTORCH_HIP_ALLOC_CONF": ""}, "nothing is added to mask it"


def test_automatic_without_pytorch_is_onnx_runtime_and_says_why(start_worker, torch_env):
    env = {k: v for k, v in torch_env.items() if k != "PYTHONPATH"}
    w = start_worker(env)
    assert (w.ready["engine"], w.ready["engine_why"]) == ("ort", "PyTorch isn't installed"), (
        "the Engine row says what Automatic picked, and why"
    )


def test_automatic_reports_how_the_pytorch_start_up_went_unasked(start_worker, torch_env):
    """The Engine row's subtitle follows it: no job has to ask first."""
    w = start_worker(torch_env)
    assert (w.ready["engine"], w.ready["engine_why"]) == ("torch", "it's installed")
    started = w.next_reply()
    assert started["type"] == "engine_started", "the start-up's outcome comes after ready"
    assert (started["engine"], started["state"]) == ("torch", "failed"), (
        "the stand-in has no GPU, so PyTorch didn't start"
    )
    assert "sees no ROCm or CUDA GPU" in started["reason"], "and it says why"


def test_pytorch_without_a_gpu_reports_that_it_failed_and_why(start_worker, torch_env):
    """What Enable-AmdRocm.ps1 checks before it keeps a ROCm worker."""
    env = dict(torch_env, BGBG_ENGINE="torch")
    w = start_worker(env)
    reply, _ = w.ask({"op": "engine_status", "id": 1}, until={"engine_status"})
    assert reply["engine"] == "torch", "PyTorch was asked for"
    assert reply["state"] == "failed", "a PyTorch that can't reach a GPU can't run BiRefNet"
    assert "sees no ROCm or CUDA GPU" in reply["reason"], "it failed for having no GPU"
    assert torch_imported(env), "the start-up really ran"


@pytest.fixture
def settings_pin_ort(torch_env):
    """settings.json choosing ONNX Runtime, where the worker reads it on Windows and on Linux."""
    for folder in (
        os.path.join(torch_env["LOCALAPPDATA"], "bg-be-gone", "config"),
        os.path.join(torch_env["XDG_CONFIG_HOME"], "bg-be-gone"),
    ):
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "settings.json"), "w", encoding="utf-8") as f:
            f.write((TESTDATA / "engine" / "settings-ort.json").read_text(encoding="utf-8"))
    return torch_env


def test_the_installers_probe_asks_pytorch_even_when_settings_pin_onnx_runtime(
    start_worker, settings_pin_ort
):
    """What Enable-PyTorch.ps1 and install.sh ask before they keep PyTorch.

    A plain engine_status answers for the settled engine, here ONNX Runtime,
    which is "ready" whether PyTorch works or not. Asking for torch by name
    runs PyTorch's start-up, which fails on the stand-in with no GPU.
    """
    env = dict(settings_pin_ort, BGBG_ENGINE="torch")
    w = start_worker(env)
    plain, _ = w.ask({"op": "engine_status", "id": 1}, until={"engine_status"})
    assert (plain["engine"], plain["state"]) == ("ort", "ready"), (
        "the saved setting wins over BGBG_ENGINE, so a plain probe would see ONNX Runtime"
    )
    probe, _ = w.ask({"op": "engine_status", "engine": "torch", "id": 2}, until={"engine_status"})
    assert probe["engine"] == "torch", "the probe's answer is PyTorch's"
    assert probe["state"] == "failed", "a PyTorch that can't reach a GPU isn't reported ready"
    assert "sees no ROCm or CUDA GPU" in probe["reason"], "and it says why"


def test_the_probe_reports_a_pytorch_that_isnt_there(start_worker, settings_pin_ort):
    env = {k: v for k, v in settings_pin_ort.items() if k != "PYTHONPATH"}
    w = start_worker(env)
    probe, _ = w.ask({"op": "engine_status", "engine": "torch", "id": 1}, until={"engine_status"})
    assert (probe["engine"], probe["state"]) == ("torch", "failed"), "no PyTorch, no ready"
    assert "doesn't have PyTorch" in probe["reason"]


class Install(enum.Enum):
    """Where the worker whose profile says adding PyTorch failed lives."""

    # Setup's release: tools\Enable-PyTorch.ps1 beside the worker, and a Start menu entry.
    SETUP = TESTDATA / "torch-failed-release" / "worker" / "profile.json"
    # A source install (install.ps1): no tools\ beside the worker.
    SOURCE = TESTDATA / "engine" / "profile-torch-failed.json"


# How each kind of install's notice says to retry: a release's GPU support
# button retries, so its text has none; a source install re-runs install.ps1.
RETRY = {
    Install.SETUP: None,
    Install.SOURCE: "Retry: run install.ps1 again.",
}


def failed_install(env, install):
    """`env` with no PyTorch, and the profile of a worker where adding it failed."""
    env = {k: v for k, v in env.items() if k != "PYTHONPATH"}
    return dict(env, BGBG_PROFILE=str(install.value))


def startup_notices(w):
    """The notices the worker sent by the time it answers a plain engine_status."""
    _, seen = w.ask({"op": "engine_status", "id": 1}, until={"engine_status"})
    return [r["message"] for r in seen if r.get("type") == "notice"]


@pytest.mark.parametrize("install", list(Install), ids=lambda i: i.name.lower())
def test_pytorch_asked_for_after_its_install_failed_says_why_and_how_to_retry(
    start_worker, torch_env, install
):
    """Not "this install doesn't have PyTorch": the user ticked it in Setup."""
    env = dict(failed_install(torch_env, install), BGBG_ENGINE="torch")
    reason = json.loads(install.value.read_text(encoding="utf-8"))["torch_failed"]
    w = start_worker(env)
    assert w.ready["engine"] == "ort", "BiRefNet runs on ONNX Runtime meanwhile"
    notices = [m for m in startup_notices(w) if "PyTorch setup failed during install" in m]
    assert notices, "the user learns that adding PyTorch failed"
    if RETRY[install] is None:
        assert "Retry:" not in notices[0], f"the button retries; the text needn't: {notices[0]}"
    else:
        assert RETRY[install] in notices[0], f"and how to retry it: {notices[0]}"
    assert notices[0].endswith(f"Why: {reason}"), (
        f"and why, last, since a long reason is cut off in the toast: {notices[0]}"
    )


# The button each kind of install's notice asks for: GPU support retries in a
# release; a source install has none to open.
BUTTON = {Install.SETUP: "gpu-support", Install.SOURCE: None}


@pytest.mark.parametrize("install", list(Install), ids=lambda i: i.name.lower())
def test_a_failed_pytorch_install_offers_gpu_support_where_the_window_has_it(
    start_worker, torch_env, install
):
    """An upgrade whose PyTorch failed goes ahead on DirectML; the next start
    says so, with a way to retry that doesn't need closing the window."""
    w = start_worker(failed_install(torch_env, install))
    _, seen = w.ask({"op": "engine_status", "id": 1}, until={"engine_status"})
    notices = [
        r for r in seen if r.get("type") == "notice" and "PyTorch setup failed" in r["message"]
    ]
    assert notices, "the user learns that adding PyTorch failed"
    assert notices[0].get("action") == BUTTON[install], f"the notice's button: {notices[0]}"


def install_failed_notice(w):
    """The start-up's notice that adding PyTorch failed."""
    _, seen = w.ask({"op": "engine_status", "id": 1}, until={"engine_status"})
    found = [
        r for r in seen if r.get("type") == "notice" and "PyTorch setup failed" in r["message"]
    ]
    assert found, "the user learns that adding PyTorch failed"
    return found[0]


@pytest.fixture
def release_copy(tmp_path):
    """A copy of the release whose PyTorch failed, whose profile a test can write anew."""
    copy = tmp_path / "release"
    shutil.copytree(Install.SETUP.value.parent.parent, copy)
    return copy / "worker" / "profile.json"


def test_a_failed_pytorch_install_names_its_reason_for_the_dialog(start_worker, torch_env):
    notice = install_failed_notice(start_worker(failed_install(torch_env, Install.SETUP)))
    reason = json.loads(Install.SETUP.value.read_text(encoding="utf-8"))["torch_failed"]
    assert notice.get("reason") == reason, "the dialog says why in its own words"


def test_the_same_failure_is_named_alike_at_every_start(start_worker, torch_env, release_copy):
    """So the window shows it once, not at every launch."""
    env = dict(failed_install(torch_env, Install.SETUP), BGBG_PROFILE=str(release_copy))
    first = install_failed_notice(start_worker(env)).get("once")
    second = install_failed_notice(start_worker(env)).get("once")
    assert first and first == second


def test_a_later_failure_is_named_anew(start_worker, torch_env, release_copy):
    """Another try of Enable-PyTorch.ps1 writes the profile again: the window shows that one too."""
    env = dict(failed_install(torch_env, Install.SETUP), BGBG_PROFILE=str(release_copy))
    first = install_failed_notice(start_worker(env)).get("once")
    written = release_copy.stat().st_mtime_ns
    os.utime(release_copy, ns=(written + 10**9, written + 10**9))  # written a second later
    second = install_failed_notice(start_worker(env)).get("once")
    assert first and second and first != second, "a new failure, even in the same words"


def test_a_source_installs_failed_pytorch_stays_a_plain_notice(start_worker, torch_env):
    """No GPU support to open there: it stays a toast, with no key to remember."""
    notice = install_failed_notice(start_worker(failed_install(torch_env, Install.SOURCE)))
    assert "once" not in notice and "action" not in notice


def test_automatic_after_pytorchs_install_failed_says_so(start_worker, torch_env):
    """The profile alone picks ONNX Runtime; the user still meant to have PyTorch."""
    w = start_worker(failed_install(torch_env, Install.SETUP))
    assert (w.ready["engine"], w.ready["engine_why"]) == ("ort", "PyTorch's install failed"), (
        "the Engine row says why Automatic runs ONNX Runtime"
    )
    assert any("PyTorch setup failed during install" in m for m in startup_notices(w)), (
        "and a notice says why, and how to retry"
    )


def test_onnx_runtime_chosen_in_the_setting_hides_a_failed_pytorch_install(
    start_worker, settings_pin_ort
):
    """Whoever picked ONNX Runtime themselves doesn't need telling at every start."""
    w = start_worker(failed_install(settings_pin_ort, Install.SETUP))
    assert w.ready["engine"] == "ort"
    assert not any("PyTorch" in m for m in startup_notices(w)), "nothing to tell"


def test_the_probe_reports_why_adding_pytorch_failed(start_worker, settings_pin_ort):
    w = start_worker(failed_install(settings_pin_ort, Install.SETUP))
    probe, _ = w.ask({"op": "engine_status", "engine": "torch", "id": 1}, until={"engine_status"})
    assert (probe["engine"], probe["state"]) == ("torch", "failed"), "no PyTorch, no ready"
    assert probe["reason"].startswith("PyTorch setup failed during install: Installing"), (
        "the reason is the install's own"
    )


def test_a_birefnet_job_without_a_gpu_runs_on_onnx_runtime_and_says_why(
    start_worker, torch_env, tmp_path
):
    """u2netp stands in for BiRefNet (testdata/torch_fallback_worker.py)."""
    command = [sys.executable, str(TESTDATA / "torch_fallback_worker.py"), str(WORKER.parent)]
    w = start_worker(dict(torch_env, BGBG_ENGINE="torch"), command=command)
    out = tmp_path / "cutout.png"
    reply, seen = w.ask(
        {
            "op": "single",
            "model": "u2netp",
            "id": 3,
            "input": str(TESTDATA / "subject.png"),
            "output": str(out),
        },
        until={"done_single", "error"},
    )
    assert reply["type"] == "done_single" and out.exists(), "the job still completes"
    notices = [r["message"] for r in seen if r.get("type") == "notice"]
    assert any("sees no ROCm or CUDA GPU" in m and "ONNX Runtime" in m for m in notices), (
        "the user hears why PyTorch wasn't used"
    )


def test_a_session_that_falls_back_says_which_engine_really_runs_it(
    start_worker, torch_env, tmp_path
):
    """ready names PyTorch, the start-up choice; this model then fell back.

    The device reply names the model and its engine, so the pickers show the
    cost of what runs (u2netp stands in for BiRefNet, as above).
    """
    command = [sys.executable, str(TESTDATA / "torch_fallback_worker.py"), str(WORKER.parent)]
    w = start_worker(dict(torch_env, BGBG_ENGINE="torch"), command=command)
    assert w.ready["engine"] == "torch", "PyTorch is the start-up choice"
    _, seen = w.ask(
        {
            "op": "single",
            "model": "u2netp",
            "id": 3,
            "input": str(TESTDATA / "subject.png"),
            "output": str(tmp_path / "cutout.png"),
        },
        until={"done_single", "error"},
    )
    devices = [(r.get("model"), r.get("engine")) for r in seen if r.get("type") == "device"]
    assert devices == [("u2netp", "ort")], (
        "the session that was made runs on ONNX Runtime, and the reply says so"
    )


def test_a_loader_thread_that_cannot_start_leaves_onnx_runtime_in_charge(monkeypatch):
    """Thread.start() can raise (out of threads); requests waiting on the
    engine must still get an answer, so they fall back to ONNX Runtime."""

    def refuse(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(torch_birefnet.threading.Thread, "start", refuse)
    engine = torch_birefnet.TorchEngine()
    engine.start()
    assert engine.wait(timeout=5) is torch_birefnet.EngineState.FAILED, "nothing waits forever"
    assert engine.reason is not None, "a failed engine says why"
    assert "can't start new thread" in engine.reason, "the reason reaches the user's notice"


class Fails(enum.Enum):
    """The model whose device check the stand-in GPU fails."""

    BIREFNET = "birefnet"
    SAM = "sam"


@pytest.fixture
def checks_worker(start_worker, torch_env, tmp_path):
    """The worker on the stand-in torch with an AMD GPU, `fails` failing its check."""

    def start(fails):
        env = dict(torch_env, BGBG_TEST_TORCH_GPU="1", BGBG_TEST_TORCH_FAILS=fails.value)
        command = [sys.executable, str(TESTDATA / "torch_checks_worker.py"), str(WORKER.parent)]
        w = start_worker(env, command=command)
        status, _ = w.ask({"op": "engine_status", "id": 1}, until={"engine_status"})
        return w, status

    return start


def birefnet_job(w, tmp_path):
    """A u2netp job, which asks PyTorch first as a BiRefNet one does; its notices."""
    reply, seen = w.ask(
        {
            "op": "single",
            "model": "u2netp",
            "input": str(TESTDATA / "subject.png"),
            "output": str(tmp_path / "cutout.png"),
        },
        until={"done_single", "error"},
    )
    assert reply["type"] == "done_single", reply.get("message")
    return [r["message"] for r in seen if r.get("type") == "notice"]


def sam_offered_pytorch(w):
    reply, _ = w.ask(
        {"op": "seg_load", "input": str(TESTDATA / "subject.png")}, until={"seg_ready", "error"}
    )
    assert reply["type"] == "seg_ready", reply.get("message")
    return w.ask({"op": "probe"}, until={"probe"})[0]["offered"] == [True]


def test_birefnet_without_its_kernels_leaves_sam_on_pytorch(checks_worker, tmp_path):
    """A torchvision without deform_conv2d's GPU kernels: SAM needs none of it."""
    w, status = checks_worker(Fails.BIREFNET)
    assert status["state"] == "ready", "PyTorch started: SAM can run on it"
    assert list(status["failed"]) == ["birefnet"], "BiRefNet alone failed its check"
    assert sam_offered_pytorch(w), "SAM loads on PyTorch"
    notices = birefnet_job(w, tmp_path)
    assert any("no birefnet kernels" in m and "ONNX Runtime" in m for m in notices), (
        "BiRefNet runs on ONNX Runtime, and the user hears why"
    )


def test_sam_without_its_kernels_leaves_birefnet_on_pytorch(checks_worker):
    w, status = checks_worker(Fails.SAM)
    assert status["state"] == "ready", "PyTorch started: BiRefNet can run on it"
    assert list(status["failed"]) == ["sam"], "SAM alone failed its check"
    assert not sam_offered_pytorch(w), "SAM loads on ONNX Runtime"
    assert "no sam kernels" in w.log_text(), "and the user hears why"


def strict_checks_worker(start_worker, torch_env, fails):
    """checks_worker's stand-in, with BGBG_STRICT_ENGINE=1: no fallback to ONNX Runtime."""
    env = dict(
        torch_env,
        BGBG_TEST_TORCH_GPU="1",
        BGBG_TEST_TORCH_FAILS=fails.value,
        BGBG_STRICT_ENGINE="1",
    )
    command = [sys.executable, str(TESTDATA / "torch_checks_worker.py"), str(WORKER.parent)]
    return start_worker(env, command=command)


def test_a_strict_engine_fails_a_birefnet_job_pytorch_cant_run(start_worker, torch_env, tmp_path):
    """A benchmark of PyTorch must never time ONNX Runtime: the job fails instead."""
    w = strict_checks_worker(start_worker, torch_env, Fails.BIREFNET)
    out = tmp_path / "cutout.png"
    reply, seen = w.ask(
        {
            "op": "single",
            "model": "u2netp",
            "id": 3,
            "input": str(TESTDATA / "subject.png"),
            "output": str(out),
        },
        until={"done_single", "error"},
    )
    assert reply["type"] == "error" and "BGBG_STRICT_ENGINE" in reply["message"], (
        "the job fails, and says the switch is why"
    )
    assert not out.exists(), "nothing ran the model"
    assert not [r for r in seen if r.get("type") == "device"], "no ONNX Runtime session was made"


def test_a_strict_engine_fails_a_segment_load_pytorch_cant_run(start_worker, torch_env):
    w = strict_checks_worker(start_worker, torch_env, Fails.SAM)
    reply, _ = w.ask(
        {"op": "seg_load", "input": str(TESTDATA / "subject.png")}, until={"seg_ready", "error"}
    )
    assert reply["type"] == "error" and "BGBG_STRICT_ENGINE" in reply["message"], (
        "Segment's load fails rather than run SAM on ONNX Runtime"
    )
    assert w.ask({"op": "probe"}, until={"probe"})[0]["offered"] == [], (
        "no SAM session was picked at all"
    )


def test_automatic_names_the_switch_that_stopped_pytorch(start_worker, torch_env):
    """PyTorch is installed: the Engine row must not say it isn't."""
    w = start_worker(dict(torch_env, BGBG_NO_TORCH="1"))
    assert (w.ready["engine"], w.ready["engine_why"]) == ("ort", "BGBG_NO_TORCH is set")


def test_unloading_segment_hands_pytorchs_cache_back(checks_worker, torch_env):
    """Another app can't use the blocks PyTorch keeps cached after the model goes."""
    w, _ = checks_worker(Fails.BIREFNET)
    reply, _ = w.ask(
        {"op": "seg_load", "input": str(TESTDATA / "subject.png")}, until={"seg_ready", "error"}
    )
    assert reply["type"] == "seg_ready", reply.get("message")
    calls = Path(torch_env["BGBG_TEST_TORCH_CALLS"])
    before = calls.read_text(encoding="utf-8").count("empty_cache") if calls.exists() else 0
    w.ask({"op": "unload", "scope": "seg"}, until={"unloaded"})
    assert calls.read_text(encoding="utf-8").count("empty_cache") > before, (
        "PyTorch's cache is emptied once Segment's model is gone"
    )


class Asked(Exception):
    """What the stand-in urlopen raises once it has noted the URL: no network."""


@pytest.mark.parametrize(
    "model, url",
    [
        # rembg's BiRefNet models: BiRefNet's own v1 release.
        pytest.param(
            "birefnet-general",
            "https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/"
            "BiRefNet-general-epoch_244.pth",
            id="birefnet",
        ),
        # ToonOut: its Hugging Face repository, at the revision its digest was checked at.
        pytest.param(
            "toonout",
            "https://huggingface.co/joelseytre/toonout/resolve/"
            "cbf720eca394edcde66b861a8a8c20fbabe9c748/birefnet_finetuned_toonout.pth",
            id="toonout",
        ),
    ],
)
def test_each_checkpoint_downloads_from_its_own_source(tmp_path, monkeypatch, model, url):
    asked = []

    def urlopen(requested, timeout=None):
        asked.append(requested)
        raise Asked()

    monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
    with pytest.raises(Asked):
        torch_birefnet.ensure_checkpoint(model, str(tmp_path))
    assert asked == [url], "the download asks the model's own source, once"


# The checkpoint the stand-in server sends for ToonOut: any bytes, with their
# digest. 1.5 MiB: the download reads 1 MiB at a time, so a slow one reports
# progress (and sees a cancel) before its end.
TOONOUT_BYTES = bytes(range(256)) * 6 * 1024


@pytest.fixture
def toonout_served(tmp_path):
    """Stand-in servers of ToonOut's checkpoint; every one is closed after the test."""
    from modelserver import ModelServer

    served = tmp_path / "served"
    served.mkdir()
    checkpoint = served / torch_birefnet.MODELS["toonout"].fname
    checkpoint.write_bytes(TOONOUT_BYTES)
    servers = []

    def serve(body):
        server = ModelServer(checkpoint, body)
        servers.append(server)
        return server

    yield serve
    for server in servers:
        server.close()


@pytest.fixture
def toonout_worker(start_worker, torch_env, tmp_path):
    """The worker on the stand-in GPU, downloading ToonOut from `server` (toonout_worker.py)."""

    def start(server):
        env = dict(torch_env, BGBG_TEST_TORCH_GPU="1", XDG_CACHE_HOME=str(tmp_path / "cache"))
        command = [
            sys.executable,
            str(TESTDATA / "toonout_worker.py"),
            str(WORKER.parent),
            server.url,
            hashlib.sha256(TOONOUT_BYTES).hexdigest(),
        ]
        return start_worker(env, command=command)

    return start


def toonout_job(tmp_path):
    return {
        "op": "single",
        "model": "toonout",
        "input": str(TESTDATA / "subject.png"),
        "output": str(tmp_path / "cutout.png"),
    }


def checkpoint_files(tmp_path):
    """Every file in the worker's models folders, on Windows and on Linux."""
    return [p for root in ("local", "cache") for p in (tmp_path / root).rglob("*.pth*")]


def test_toonout_that_fails_to_load_runs_its_stand_in_and_says_so(
    toonout_served, toonout_worker, tmp_path
):
    """No ONNX export to fall back to: ISNet Anime (u2netp here) runs in its place."""
    from modelserver import Body

    server = toonout_served(Body.WHOLE)
    w = toonout_worker(server)
    reply, seen = w.ask(toonout_job(tmp_path), until={"done_single", "error"})
    assert reply["type"] == "done_single", reply.get("message")
    assert server.requests == ["/birefnet_finetuned_toonout.pth"], "downloaded once, from its URL"
    devices = [(r.get("model"), r.get("engine")) for r in seen if r.get("type") == "device"]
    assert devices == [("u2netp", "ort"), ("toonout", "ort")], (
        "the stand-in's session, which the window then asks for by name, and ToonOut's on it"
    )
    notices = [r["message"] for r in seen if r.get("type") == "notice"]
    assert any("toonout didn't load" in m and "ONNX Runtime" in m for m in notices), notices


def test_a_toonout_download_cut_short_fails_the_job_and_runs_no_stand_in(
    toonout_served, toonout_worker, tmp_path
):
    """A dropped connection mustn't swap the model for the rest of the session."""
    from modelserver import Body

    w = toonout_worker(toonout_served(Body.CUT_SHORT_SIZED))
    reply, seen = w.ask(toonout_job(tmp_path), until={"done_single", "error"})
    assert reply["type"] == "error", reply
    assert reply["message"] == (
        "The ToonOut model's download was cut off or damaged, so none of it was kept. Try again."
    ), "the window names the model and the damage, and says what to do"
    assert not [r for r in seen if r.get("type") == "device"], "no model ran in its place"
    assert checkpoint_files(tmp_path) == [], "neither the checkpoint nor a partial one is left"


def test_a_cancel_stops_a_toonout_download_and_leaves_nothing(
    toonout_served, toonout_worker, tmp_path
):
    from modelserver import Body

    w = toonout_worker(toonout_served(Body.SLOW))
    rid = w.send(toonout_job(tmp_path))
    downloads = []
    while True:
        reply = w.next_reply()
        if reply.get("type") == "download":
            downloads.append(reply)
            w.write({"op": "cancel", "id": rid})
        if reply.get("type") in ("done_single", "canceled", "error"):
            break
    assert downloads and downloads[0]["model"] == "toonout", "the download is reported, by model"
    assert reply["type"] == "canceled", reply
    assert checkpoint_files(tmp_path) == [], "neither the checkpoint nor a partial one is left"


def test_a_toonout_download_that_stalls_on_every_connection_fails_the_job(toonout_worker, tmp_path):
    """A stalled connection hung the job forever; after its reconnects, it fails and says so."""
    name = torch_birefnet.MODELS["toonout"].fname
    server = ResumeServer(name, TOONOUT_BYTES, [Connection(Pace.STALL, fast=64 << 10)])
    try:
        w = toonout_worker(server)
        reply, seen = w.ask(toonout_job(tmp_path), until={"done_single", "error"})
    finally:
        server.close()
    assert reply["type"] == "error", reply
    assert reply["message"] == (
        "The ToonOut model's download was cut off or damaged, so none of it was kept. Try again."
    ), "bytes came, then stopped: the download was cut off, not the internet"
    assert not [r for r in seen if r.get("type") == "device"], "no model ran in its place"
    assert checkpoint_files(tmp_path) == [], "neither the checkpoint nor a partial one is left"


def test_a_toonout_server_that_answers_404_is_not_called_offline(toonout_worker, tmp_path):
    """It said "No internet connection", which sent the user to check a network that was fine."""
    # It serves another name, so ToonOut's path answers 404.
    server = ResumeServer("other.pth", b"", [Connection(Pace.WHOLE)])
    try:
        w = toonout_worker(server)
        reply, _seen = w.ask(toonout_job(tmp_path), until={"done_single", "error"})
    finally:
        server.close()
    assert reply["type"] == "error", reply
    assert reply["message"] == "Something went wrong: HTTP Error 404: Not Found", (
        "the server answered, so the error says what it answered"
    )


# A checkpoint whose connections go bad: 1 MiB, so a crawl after its first
# quarter takes over 30 s, far past any test's patience.
RESUMED_BYTES = bytes(range(256)) * 4 * 1024
# The first connection's bytes before it stalls or crawls.
FAST_PART = 256 << 10
# How long a download in these tests may take, with reconnects. Without them,
# a stalled one never ends and a crawling one takes over 30 s.
DOWNLOAD_DEADLINE_S = 10.0


@pytest.fixture
def fast_pace(monkeypatch):
    """PACE in fractions of a second, so a stall or a crawl shows in about one."""
    pace = torch_birefnet.DownloadPace(
        stall_s=1.0, window_s=0.25, crawl_factor=10.0, crawl_windows=3, reconnects=2
    )
    monkeypatch.setattr(torch_birefnet, "PACE", pace)
    return pace


@pytest.fixture
def resume_served(monkeypatch, fast_pace):
    """Stand-in servers of "birefnet-test" (resumeserver.py); every one is closed after the test."""
    servers = []

    def serve(connections, **how):
        server = ResumeServer("model.pth", RESUMED_BYTES, connections, **how)
        servers.append(server)
        checkpoint = torch_birefnet.Checkpoint(
            server.url + "/", "model.pth", "swin_v1_t", hashlib.sha256(RESUMED_BYTES).hexdigest()
        )
        monkeypatch.setattr(torch_birefnet, "MODELS", {"birefnet-test": checkpoint})
        return server

    yield serve
    for server in servers:
        server.close()


def download_within_deadline(models: Path, progress=None) -> Path:
    """Download "birefnet-test" into `models`; fails the test if it hasn't ended by the deadline.

    On a thread, so a download that hangs fails the test instead of hanging it.
    """
    ended: list[Path | BaseException] = []

    def download():
        try:
            path = torch_birefnet.ensure_checkpoint("birefnet-test", str(models), progress)
            ended.append(Path(path))
        except BaseException as err:  # noqa: BLE001  (re-raised on the test's thread)
            ended.append(err)

    thread = threading.Thread(target=download, name="test-download", daemon=True)
    thread.start()
    thread.join(DOWNLOAD_DEADLINE_S)
    assert ended, f"the download must end within {DOWNLOAD_DEADLINE_S} s"
    if isinstance(ended[0], BaseException):
        raise ended[0]
    return ended[0]


def test_a_stalled_download_resumes_from_its_last_byte(resume_served, tmp_path):
    """One silent connection hung the download forever."""
    server = resume_served([Connection(Pace.STALL, fast=FAST_PART), Connection(Pace.WHOLE)])
    seen = []
    path = download_within_deadline(tmp_path / "models", lambda done, total: seen.append(done))
    assert path.read_bytes() == RESUMED_BYTES, "the resumed file is the checkpoint, and verifies"
    assert server.requests == [
        Request("/model.pth", None),
        Request("/model.pth", f"bytes={FAST_PART}-"),
    ], "the second connection asks for the rest, from the first byte it lacks"
    assert seen == sorted(seen), "progress carries on from where it was, never back to 0"
    assert seen[-1] == len(RESUMED_BYTES), "the last report is the finished download"


def test_a_crawling_download_reconnects_and_resumes(resume_served, tmp_path):
    """A connection that fell to 0.4 MB/s, on a line that does 10 MB/s, stayed at 0.4 MB/s."""
    server = resume_served([Connection(Pace.CRAWL, fast=FAST_PART), Connection(Pace.WHOLE)])
    path = download_within_deadline(tmp_path / "models")
    assert path.read_bytes() == RESUMED_BYTES, "the resumed file is the checkpoint, and verifies"
    ranges = [r.range for r in server.requests]
    assert len(ranges) == 2 and ranges[0] is None, ranges
    resumed_at = int(ranges[1].removeprefix("bytes=").removesuffix("-"))
    assert resumed_at > FAST_PART, "the bytes the crawl brought are kept"


def test_a_steady_slow_download_keeps_its_connection(
    resume_served, fast_pace, monkeypatch, tmp_path
):
    """A line that is slow from the start isn't a connection gone bad."""
    # Only the crawl is judged: a busy CI runner can pause the server for a second.
    monkeypatch.setattr(torch_birefnet, "PACE", replace(fast_pace, stall_s=DOWNLOAD_DEADLINE_S))
    server = resume_served([Connection(Pace.STEADY)])
    path = download_within_deadline(tmp_path / "models")
    assert path.read_bytes() == RESUMED_BYTES
    assert len(server.requests) == 1, "one connection, never dropped"


def test_a_line_that_turned_slow_keeps_the_fresh_connection(resume_served, tmp_path):
    """When a fresh connection crawls too, the line is slow: more reconnects won't help."""
    # Most of the file fast, so the rest takes seconds at a crawl, not half a minute.
    almost_all = len(RESUMED_BYTES) - (64 << 10)
    connections = [Connection(Pace.CRAWL, fast=almost_all), Connection(Pace.CRAWL)]
    server = resume_served(connections)
    path = download_within_deadline(tmp_path / "models")
    assert path.read_bytes() == RESUMED_BYTES, "slow, but finished"
    assert len(server.requests) == 2, "one reconnect, then the slow line is what there is"


@pytest.mark.parametrize(
    "ranges, asked",
    [
        # A 200 with the whole file: it's written from byte 0 again.
        pytest.param(Ranges.IGNORED, [None, f"bytes={FAST_PART}-"], id="range-ignored"),
        # A 206 whose size isn't the file's: it changed upstream, so a plain
        # request starts over rather than splice two files together.
        pytest.param(Ranges.OTHER_SIZE, [None, f"bytes={FAST_PART}-", None], id="file-changed"),
    ],
)
def test_a_resume_the_server_cant_continue_starts_over(resume_served, tmp_path, ranges, asked):
    connections = [Connection(Pace.STALL, fast=FAST_PART), Connection(Pace.WHOLE)]
    server = resume_served(connections, ranges=ranges)
    path = download_within_deadline(tmp_path / "models")
    assert path.read_bytes() == RESUMED_BYTES, "the file is whole, not two files spliced"
    assert [r.range for r in server.requests] == asked, "one resume, then the whole file"


def test_a_resume_asks_the_original_url_not_the_expired_redirect(resume_served, tmp_path):
    """Hugging Face redirects to a signed CDN link that expires; a resume must not reuse it."""
    connections = [Connection(Pace.STALL, fast=FAST_PART), Connection(Pace.WHOLE)]
    server = resume_served(connections, route=Route.SIGNED_REDIRECT)
    path = download_within_deadline(tmp_path / "models")
    assert path.read_bytes() == RESUMED_BYTES
    assert [r.path for r in server.requests] == [
        "/model.pth",
        "/cdn/model.pth?token=1",
        "/model.pth",
        "/cdn/model.pth?token=2",
    ], "the resume goes through the redirect again, to a fresh link"
    assert server.requests[-1].range == f"bytes={FAST_PART}-", "the Range survives the redirect"


def test_a_download_that_always_stalls_fails_after_its_reconnects(
    resume_served, fast_pace, tmp_path
):
    server = resume_served([Connection(Pace.STALL, fast=FAST_PART)])
    models = tmp_path / "models"
    with pytest.raises(torch_birefnet.DownloadStalledError) as stalled:
        download_within_deadline(models)
    connections = fast_pace.reconnects + 1
    assert len(server.requests) == connections, "the first connection and each reconnect"
    assert stalled.value.done == connections * FAST_PART, (
        "each connection's bytes were kept, and the error says how far it got"
    )
    assert os.listdir(models) == [], "nothing half-downloaded is left behind"


class Stop(Exception):
    """What the test's progress raises, as the worker's does on a cancel."""


def test_a_cancel_on_a_resumed_connection_stops_it_and_leaves_nothing(resume_served, tmp_path):
    resume_served([Connection(Pace.STALL, fast=FAST_PART), Connection(Pace.STEADY)])

    def cancel_once_resumed(done, total):
        if done > FAST_PART:
            raise Stop()

    models = tmp_path / "models"
    with pytest.raises(Stop):
        download_within_deadline(models, cancel_once_resumed)
    assert os.listdir(models) == [], "nothing half-downloaded is left behind"
