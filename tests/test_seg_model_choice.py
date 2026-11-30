"""Auto's SAM model: picked from the VRAM free right now, every time.

A failure on the device steps down for that load only; nothing is
remembered, and a download failure is an error, never a step down.
Imports segmentation in-process: it needs only onnxruntime, numpy and Pillow.
"""
import enum
import json
import shutil
import subprocess
import sys
import urllib.error

import pytest

import segmentation as seg
from workerpipe import REPLY_TIMEOUT_S, TESTDATA, WORKER

PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]


class LoadedModel:
    """What SamSession.load returns, for a model that loads and encodes."""

    family = "sam2"

    def __init__(self, rung):
        self.rung = rung

    def encode(self, image):
        return self


@pytest.fixture
def sam(tmp_path, monkeypatch):
    """segmentation with its own folders and a 12 GB GPU with 10 GB free.

    The model loader is the boundary replaced here: `sam.fails` maps a rung to
    the exception its load raises; any other rung loads.
    """
    monkeypatch.setattr(seg, "MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(seg, "CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(seg, "CONFIG_PATH", str(tmp_path / "config" / "seg.json"))
    monkeypatch.setattr(seg, "probe_vram",
                        lambda: {"total": 12288, "free": 10000, "gpu": True})

    class Sam:
        fails = {}
        tried = []
        config = tmp_path / "config" / "seg.json"

    def load(rung, providers, progress=None):
        Sam.tried.append(rung)
        if rung in Sam.fails:
            raise Sam.fails[rung]
        return LoadedModel(rung)
    monkeypatch.setattr(seg.SamSession, "load", staticmethod(load))
    return Sam


def test_auto_ignores_a_remembered_rung_and_drops_it(sam):
    """A seg.json holding "small" on a 12 GB card made Auto use it on every launch."""
    sam.config.parent.mkdir()
    shutil.copyfile(TESTDATA / "seg-legacy-small.json", sam.config)
    pick = seg.auto_select_session(PROVIDERS, gpu=True)
    assert pick.rung == "large", "Auto picks from the VRAM free now"
    assert pick.mode == "auto", "the first pick worked"
    assert "rung" not in json.loads(sam.config.read_text()), "the stale rung is dropped"


def test_running_out_of_vram_steps_down_for_this_load_only(sam):
    sam.fails = {"large": RuntimeError("Failed to allocate memory: out of memory")}
    pick = seg.auto_select_session(PROVIDERS, gpu=True)
    assert (pick.rung, pick.mode) == ("base_plus", "fallback"), \
        "the next smaller model runs this time"
    assert not sam.config.exists(), "nothing is remembered for the next load"


class Device(enum.Enum):
    """Where a SamSession.load ran."""

    GPU = "gpu"
    CPU = "cpu"


@pytest.mark.parametrize("message, gpu_fails, loads", [
    # CUDA has no kernel for this GPU, nor for any smaller model: the same one goes to the CPU.
    pytest.param("CUDA error: no kernel image is available for execution on the device",
                 seg.LADDER, [("large", Device.GPU), ("large", Device.CPU)], id="cuda-no-kernel"),
    # MIOpen fails, but not for memory: its name alone isn't out of VRAM.
    pytest.param("MIOpen Error: miopenStatusUnknownError",
                 seg.LADDER, [("large", Device.GPU), ("large", Device.CPU)], id="miopen-not-alloc"),
    # ONNX Runtime's own arena runs out: a smaller model may fit on the GPU.
    pytest.param("Failed to allocate memory for requested buffer of size 268435456",
                 ["large"], [("large", Device.GPU), ("base_plus", Device.GPU)], id="ort-arena"),
    # cuBLAS can't allocate its workspace: out of VRAM too, in its own words.
    pytest.param("CUBLAS failure 3: CUBLAS_STATUS_ALLOC_FAILED",
                 ["large"], [("large", Device.GPU), ("base_plus", Device.GPU)], id="cublas-alloc"),
])
def test_only_running_out_of_vram_steps_down_on_onnx_runtime(sam, monkeypatch, message,
                                                             gpu_fails, loads):
    """A GPU without the kernels stepped down five models on it, downloading each."""
    tried = []

    def load(rung, providers, progress=None):
        device = Device.CPU if providers == ["CPUExecutionProvider"] else Device.GPU
        tried.append((rung, device))
        if device is Device.GPU and rung in gpu_fails:
            raise RuntimeError(message)
        return LoadedModel(rung)
    monkeypatch.setattr(seg.SamSession, "load", staticmethod(load))
    seg.auto_select_session(PROVIDERS, gpu=True)
    assert tried == loads, "only an allocation failure is a reason for a smaller model"


def test_a_failed_download_is_an_error_not_a_step_down(sam):
    """Offline, a smaller model that happened to be cached ran instead, with no
    word about why."""
    sam.fails = {"large": urllib.error.URLError("no route to host")}
    with pytest.raises(seg.SegDownloadError) as raised:
        seg.auto_select_session(PROVIDERS, gpu=True)
    assert isinstance(raised.value.__cause__, urllib.error.URLError), "the cause is kept"
    assert sam.tried == ["large"], "no smaller model is tried for a download failure"


def test_a_damaged_cached_archive_is_removed_and_reported(tmp_path, monkeypatch):
    """A truncated zip stayed in the models folder, and every later load failed
    on it the same way."""
    models = tmp_path / "models"
    monkeypatch.setattr(seg, "MODELS_DIR", str(models))
    models.mkdir()
    archive = models / seg.MODELS["base_plus"]["zip"]
    shutil.copyfile(TESTDATA / "not_an_image.webp", archive)
    with pytest.raises(seg.SegModelArchiveError):
        seg.ensure_model("base_plus")
    assert not archive.exists(), "the damaged archive is removed, so the next try downloads"


def test_a_damaged_model_is_not_a_reason_to_step_down(sam):
    """Getting the model failed, not running it: a smaller one must not stand in."""
    sam.fails = {"large": seg.SegModelArchiveError("/models/x.zip", "not a zip file")}
    with pytest.raises(seg.SegModelArchiveError):
        seg.auto_select_session(PROVIDERS, gpu=True)
    assert sam.tried == ["large"], "no smaller model is tried"


@pytest.mark.parametrize("free_mib, rung", [
    # Large's measured peak (3041 MiB) plus its headroom: about 4.3 GB.
    (4313, "large"),
    # One MiB short of Large's gate: the next model down.
    (4312, "base_plus"),
    # Below Tiny's gate (3446 MiB): MobileSAM, which Auto falls back to.
    (3445, "mobile"),
], ids=["large-fits", "just-short-of-large", "below-tiny"])
def test_auto_picks_the_best_model_whose_measured_need_fits(free_mib, rung):
    """The old gates (8 GB for Large) kept Auto off models that fit in half that."""
    assert seg.rung_for_vram(free_mib, True) == rung, "the gate is the measured peak plus headroom"


def test_the_pick_says_how_much_vram_it_was_based_on(sam):
    """The picker shows it, so the user can see why Auto chose a model."""
    assert seg.auto_select_session(PROVIDERS, gpu=True).vram_free == 10000, \
        "Auto reports the free VRAM it probed"
    assert seg.auto_select_session(PROVIDERS, gpu=True, want="tiny").vram_free is None, \
        "a model the user chose probes nothing"


def test_a_good_archive_is_unpacked_and_removed(tmp_path, monkeypatch):
    """sam-archive-ok.zip holds a stand-in encoder and decoder for Base+."""
    models = tmp_path / "models"
    monkeypatch.setattr(seg, "MODELS_DIR", str(models))
    models.mkdir()
    shutil.copyfile(TESTDATA / "sam-archive-ok.zip", models / seg.MODELS["base_plus"]["zip"])
    encoder, decoder = seg.ensure_model("base_plus")
    with open(encoder, "rb") as f:
        assert f.read() == b"encoder stand-in", "the encoder is unpacked whole"
    with open(decoder, "rb") as f:
        assert f.read() == b"decoder stand-in", "the decoder is unpacked whole"
    assert seg.is_cached("base_plus"), "the next load finds it"
    assert sorted(p.name for p in models.iterdir()) == ["sam2.1_hiera_base_plus"], \
        "the archive is removed, and no part file is left"


def test_a_new_image_lets_go_of_the_old_model_before_the_pick():
    """The old session held its VRAM while free VRAM was probed for the next
    image, so the pick could come out smaller, or need room for two models.

    Runs the worker in its own interpreter: importing it can re-exec Python.
    """
    done = subprocess.run(
        [sys.executable, str(TESTDATA / "seg_reload_probe.py"), str(WORKER.parent),
         str(TESTDATA / "subject.png")],
        capture_output=True, text=True, timeout=REPLY_TIMEOUT_S)
    assert done.returncode == 0, done.stderr
    seen = json.loads(done.stdout.strip().splitlines()[-1])
    assert seen["old_session_held"] is False, "the old model is released before the pick"
    assert seen["replies"] == ["seg_ready"], "the new model still loads"


class TorchLadder:
    """PyTorch's side of a load: which rungs fail and how, and what was asked of it."""

    def __init__(self, fails=None):
        self.fails = fails or {}
        self.tried = []
        self.released = 0
        self.failed = []

    def backend(self, rung, progress):
        self.tried.append(rung)
        if rung in self.fails:
            raise self.fails[rung]
        return TorchBackend()

    def kwargs(self):
        return {"torch_backend": self.backend, "release": self.release,
                "on_torch_failed": lambda rung, exc: self.failed.append((rung, str(exc)))}

    def release(self):
        self.released += 1


class TorchBackend:
    """A backend that loads and encodes, as engines/torch_sam.py's does on a GPU."""

    def provider(self):
        return "PyTorch"

    def encode(self, image, size):
        pass


class Step(enum.Enum):
    """Where a PyTorch failure sends the load."""

    DOWN = "down"       # a smaller model, still on PyTorch
    ACROSS = "across"   # ONNX Runtime


OOM = RuntimeError("HIP out of memory. Tried to allocate 2.00 GiB")


def test_pytorch_runs_sam_when_it_loads(sam):
    torch = TorchLadder()
    pick = seg.auto_select_session(PROVIDERS, gpu=True, probe_image=None, **torch.kwargs())
    assert (pick.engine, pick.rung, pick.mode) == (seg.Engine.TORCH, "large", "auto"), \
        "10 GB free clears Large's PyTorch gate (6992 MiB)"
    assert sam.tried == [], "ONNX Runtime loads nothing"


def test_out_of_vram_on_pytorch_steps_down_on_pytorch(sam):
    torch = TorchLadder({"large": OOM})
    pick = seg.auto_select_session(PROVIDERS, gpu=True, **torch.kwargs())
    assert (pick.engine, pick.rung, pick.mode) == (seg.Engine.TORCH, "base_plus", "fallback"), \
        "a smaller model, still on PyTorch"
    assert torch.released == 1, "Large's memory is handed back before Base+ loads"
    assert torch.failed == [], "running out of VRAM isn't PyTorch failing"


def test_any_other_pytorch_failure_hands_sam_to_onnx_runtime(sam):
    torch = TorchLadder({"large": RuntimeError("HIP error: invalid device function")})
    pick = seg.auto_select_session(PROVIDERS, gpu=True, **torch.kwargs())
    assert (pick.engine, pick.rung) == (seg.Engine.ORT, "large"), \
        "ONNX Runtime runs the model Auto picked by its own figures"
    assert torch.tried == ["large"], "no smaller model is tried on a PyTorch that is broken"
    assert [rung for rung, _ in torch.failed] == ["large"], "and the user is told why"


def test_out_of_vram_all_the_way_down_hands_sam_to_onnx_runtime(sam):
    torch = TorchLadder({r: OOM for r in seg.LADDER})
    pick = seg.auto_select_session(PROVIDERS, gpu=True, **torch.kwargs())
    assert pick.engine is seg.Engine.ORT, "ONNX Runtime gets its turn"
    assert torch.tried == seg.LADDER, "every model was tried on PyTorch first"
    assert [rung for rung, _ in torch.failed] == ["mobile"], "the last failure is the one told"


class Acquire(enum.Enum):
    """How getting a PyTorch checkpoint failed."""

    OFFLINE = "offline"       # the download didn't happen
    DAMAGED = "damaged"       # it arrived, and failed its SHA-256


@pytest.mark.parametrize("failure", [
    pytest.param(Acquire.OFFLINE, id="offline"),
    pytest.param(Acquire.DAMAGED, id="damaged"),
])
def test_a_pytorch_checkpoint_that_cant_be_had_hands_sam_to_onnx_runtime(sam, failure):
    """The ONNX model may well be cached: offline, it still runs."""
    exc = (urllib.error.URLError("no route to host") if failure is Acquire.OFFLINE
           else seg.SegModelArchiveError("sam2.1_hiera_large.pt", "checksum mismatch"))
    torch = TorchLadder({"large": exc})
    pick = seg.auto_select_session(PROVIDERS, gpu=True, **torch.kwargs())
    assert (pick.engine, pick.rung) == (seg.Engine.ORT, "large"), "ONNX Runtime runs Large"
    assert torch.tried == ["large"], "no smaller checkpoint is fetched for it"
    assert [rung for rung, _ in torch.failed] == ["large"], "and the user is told why"


def test_a_cancel_during_a_pytorch_download_still_cancels(sam):
    class _Canceled(Exception):
        """The worker's cancel, which segmentation knows by name."""

    torch = TorchLadder({"large": _Canceled()})
    with pytest.raises(_Canceled):
        seg.auto_select_session(PROVIDERS, gpu=True, **torch.kwargs())
    assert sam.tried == [], "a cancel loads nothing else"


class OutOfMemoryError(RuntimeError):
    """Named as torch.cuda.OutOfMemoryError (torch.OutOfMemoryError) is."""


@pytest.mark.parametrize("exc, steps_down", [
    # PyTorch's own out-of-memory error: a smaller model may fit.
    pytest.param(OutOfMemoryError("HIP out of memory. Tried to allocate 2.00 GiB"),
                 Step.DOWN, id="typed-oom"),
    # An allocation failure some other layer words its own way.
    pytest.param(RuntimeError("miopenStatusAllocFailed"), Step.DOWN, id="miopen-alloc"),
    # A kernel the GPU doesn't have: no smaller model will have it either.
    pytest.param(RuntimeError("CUDA error: invalid device function"), Step.ACROSS,
                 id="cuda-kernel"),
    pytest.param(RuntimeError("HIP error: hipErrorNoBinaryForGpu"), Step.ACROSS,
                 id="rocm-kernel"),
])
def test_only_running_out_of_vram_steps_down_on_pytorch(sam, exc, steps_down):
    torch = TorchLadder({"large": exc})
    pick = seg.auto_select_session(PROVIDERS, gpu=True, **torch.kwargs())
    if steps_down is Step.DOWN:
        assert (pick.engine, pick.rung) == (seg.Engine.TORCH, "base_plus"), \
            "out of VRAM: the next smaller model, on PyTorch"
    else:
        assert pick.engine is seg.Engine.ORT, "a kernel failure goes straight to ONNX Runtime"
        assert torch.tried == ["large"], "without fetching smaller checkpoints first"


@pytest.mark.parametrize("free_mib, engine, rung", [
    # 6 GB free: Large on ONNX Runtime (gate about 4.3 GB)...
    pytest.param(6000, seg.Engine.ORT, "large", id="6gb-onnx"),
    # ...but on PyTorch on CUDA, or not started yet, whose figures predate
    # batch 16 and expandable segments: Tiny (gate 5954 MiB).
    pytest.param(6000, seg.Engine.TORCH, "tiny", id="6gb-pytorch"),
    # Below Tiny's PyTorch gate: MobileSAM.
    pytest.param(5953, seg.Engine.TORCH, "mobile", id="below-tiny-pytorch"),
    # Large's PyTorch peak (5184 MiB) plus headroom: 6992 MiB.
    pytest.param(6992, seg.Engine.TORCH, "large", id="large-fits-pytorch"),
    pytest.param(6991, seg.Engine.TORCH, "base_plus", id="just-short-pytorch"),
])
def test_auto_picks_by_the_engines_own_vram_figures(free_mib, engine, rung):
    assert seg.rung_for_vram(free_mib, True, engine) == rung


@pytest.mark.parametrize("free_mib, stack, rung", [
    # Large's ROCm peak (2571 MiB) plus headroom: 3726 MiB.
    pytest.param(3726, seg.TorchStack.ROCM, "large", id="large-fits-rocm"),
    pytest.param(3725, seg.TorchStack.ROCM, "base_plus", id="just-short-rocm"),
    # The same room on CUDA, never measured since: below even Tiny's 5954 MiB.
    pytest.param(3726, seg.TorchStack.CUDA, "mobile", id="same-room-cuda"),
    # Below Tiny's ROCm gate (1263 MiB plus headroom: 2091 MiB): MobileSAM.
    pytest.param(2090, seg.TorchStack.ROCM, "mobile", id="below-tiny-rocm"),
])
def test_auto_on_pytorch_picks_by_the_figures_of_its_gpu_stack(free_mib, stack, rung):
    assert seg.rung_for_vram(free_mib, True, seg.Engine.TORCH, stack) == rung, \
        "ROCm's figures were measured again; CUDA keeps the higher ones"


def test_auto_on_pytorch_on_rocm_picks_large_in_4_gb(sam, monkeypatch):
    """The stack reaches the pick: on its old figures, 4 GB was only MobileSAM."""
    monkeypatch.setattr(seg, "probe_vram", lambda: {"total": 12288, "free": 4000, "gpu": True})
    pick = seg.auto_select_session(PROVIDERS, gpu=True, torch_stack=seg.TorchStack.ROCM,
                                   **TorchLadder().kwargs())
    assert (pick.engine, pick.rung, pick.mode) == (seg.Engine.TORCH, "large", "auto")
