"""Run the worker with a stand-in GPU that faults, under Segment and background removal.

Usage: python gpu_fault_worker.py <src/bgbg>

The GPU is DirectML in name only: each model's "GPU" session runs on the
CPU, reports DmlExecutionProvider, and raises a GPU fault on its first
BGBG_TEST_FAULTS runs, counted across every GPU session the worker makes.
A CPU session reports the CPU and runs, unless BGBG_TEST_CPU_FAILS=1.

- SAM: every model is a SamSession on samstandin's fakes, the first one
  picked by a stand-in Auto (tiny), later ones made by the worker's own
  _sam_model on the device it asks for.
- Background removal: rembg's 4 MB u2netp, built by ort_engine.new_session.

BGBG_TEST_FAULT says what a fault raises:
- "accelerator" (the default): torch.AcceleratorError, as PyTorch 2.15 on
  ROCm raised it for SAM 2.1's first kernel: "device kernel image is invalid".
- "words": a plain RuntimeError in ONNX Runtime's CUDA provider's words.
- "oom": torch.OutOfMemoryError, which is no fault.

A {"op":"probe"} request answers {"type":"probe"} with the runs on each device.
"""

import enum
import os
import sys

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import worker  # noqa: E402  (prepares the process first, as the worker does)
import onnxruntime  # noqa: E402
import samstandin  # noqa: E402
from engines import ort as ort_engine  # noqa: E402

GPU_PROVIDER = "DmlExecutionProvider"
CPU_PROVIDER = "CPUExecutionProvider"


class Device(enum.Enum):
    """engines.Device's values, defined here so the stand-in also runs on code without it."""

    GPU = "cuda"
    CPU = "cpu"


faults_left = int(os.environ.get("BGBG_TEST_FAULTS", "0"))
CPU_FAILS = os.environ.get("BGBG_TEST_CPU_FAILS") == "1"
FAULT = os.environ.get("BGBG_TEST_FAULT", "accelerator")
runs = {Device.GPU.value: 0, Device.CPU.value: 0}
sessions = {Device.GPU.value: 0, Device.CPU.value: 0}


class AcceleratorError(RuntimeError):
    """torch.AcceleratorError, as PyTorch raises it: judged by its name."""

    def __init__(self):
        super().__init__(
            "CUDA error: device kernel image is invalid\n"
            "Search for `hipErrorInvalidImage' in "
            "https://rocm.docs.amd.com/projects/HIP/en/latest/index.html for more information."
        )
        self.error_code = 200


class OutOfMemoryError(RuntimeError):
    """torch.OutOfMemoryError, as PyTorch raises it: judged by its name."""


def fault():
    if FAULT == "words":
        return RuntimeError(
            "[ONNXRuntimeError] : 1 : FAIL : Non-zero status code returned while running "
            "Conv node. Status Message: CUDA failure 700: an illegal memory access was "
            "encountered ; GPU=0"
        )
    if FAULT == "oom":
        return OutOfMemoryError("HIP out of memory. Tried to allocate 2.00 GiB")
    return AcceleratorError()


def run_on(device):
    """Count a run on `device`, raising what the stand-in says this one does."""
    global faults_left
    runs[device.value] += 1
    if device is Device.GPU and faults_left > 0:
        faults_left -= 1
        raise fault()
    if device is Device.CPU and CPU_FAILS:
        raise RuntimeError("stand-in CPU failure")


class Backend:
    """A samstandin SAM backend on `device`: its provider, and its faults."""

    def __init__(self, inner, device):
        self._inner, self._device = inner, device
        sessions[device.value] += 1

    def provider(self):
        return GPU_PROVIDER if self._device is Device.GPU else CPU_PROVIDER

    def decode(self, coords, labels, prior=None):
        run_on(self._device)
        return self._inner.decode(coords, labels, prior)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def sam_session(device):
    session, _ = samstandin.session("sam2")
    return worker.seg.SamSession("tiny", "sam2", Backend(session.backend, device))


def pick(providers, gpu, want="auto", probe_image=None, on_step=None, on_progress=None, **on_torch):
    session = sam_session(Device.GPU)
    if probe_image is not None:
        session.encode(probe_image)
    return worker.seg.SamPick(session, "tiny", "auto", 10000)


def sam_model(rung, engine, device, progress=None):
    return sam_session(Device(device.value))


class Providers:
    """What a session's inner_session says it runs on."""

    def __init__(self, provider):
        self._provider = provider

    def get_providers(self):
        return [self._provider]


class BgSession:
    """A u2netp session on `device`: rembg's own, with the device's provider and faults."""

    def __init__(self, inner, device):
        self._inner, self._device = inner, device
        self.inner_session = Providers(GPU_PROVIDER if device is Device.GPU else CPU_PROVIDER)
        sessions[device.value] += 1

    def predict(self, img, *args, **kwargs):
        run_on(self._device)
        return self._inner.predict(img, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


real_new_session = ort_engine.new_session


def new_session(model, providers):
    device = Device.GPU if GPU_PROVIDER in providers else Device.CPU
    return BgSession(real_new_session(model, [CPU_PROVIDER]), device)


def handle_probe(req):
    worker.out({"type": "probe", "runs": runs, "sessions": sessions, "id": req.get("id")})


onnxruntime.get_available_providers = lambda: [CPU_PROVIDER]
ort_engine.preferred_providers = lambda: [GPU_PROVIDER, CPU_PROVIDER]
ort_engine.new_session = new_session
worker.plat.probe_vram = lambda: {"total": 12288, "free": 10000, "gpu": True}
worker.seg.auto_select_session = pick
worker._sam_model = sam_model
worker._HANDLERS["probe"] = handle_probe
worker.main()
