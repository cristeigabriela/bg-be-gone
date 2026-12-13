"""Run the worker with BiRefNet on a stand-in PyTorch GPU, SAM resident beside it.

Usage: python half_precision_worker.py <src/bgbg>

Put testdata/fake_torch on PYTHONPATH and set BGBG_TEST_TORCH_GPU=1: torch
then starts on an "AMD" GPU, so the ROCm figures apply. What is replaced, so
the worker's own precision and VRAM rules run on something small:
- BiRefNet: rembg's u2netp is listed among PyTorch's models, with
  BiRefNet General's ROCm figures (2225 MiB in fp16, 4102 in fp32). Each
  PyTorch session is a stand-in that answers subject-mask.png.
- SAM: every pick is a SamSession on samstandin's fakes, on a CPU that plays
  the GPU, so its encoder can make room.
- The GPU's free VRAM: plat.probe_vram reports BGBG_TEST_FREE_MIB.

BGBG_TEST_HALF says how fp16 goes:
- unset: it works.
- "nonfinite": every fp16 result is non-finite, as an overflow would be.
- "check-fails": the start-up's fp16 check fails.
- "load-fails": the model fails to load, so ONNX Runtime runs it.

A {"op":"probe"} request answers what was built, and where SAM's encoder is.
"""

import dataclasses
import os
import sys

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import worker  # noqa: E402  (prepares the process first, as the worker does)
import onnxruntime  # noqa: E402
import modelinfo  # noqa: E402
import samstandin  # noqa: E402
from PIL import Image  # noqa: E402
from engines import Precision, ort as ort_engine, torch_birefnet  # noqa: E402

MASK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "subject-mask.png")
HALF = os.environ.get("BGBG_TEST_HALF")

onnxruntime.get_available_providers = lambda: ["CPUExecutionProvider"]
ort_engine.GPU_PROVIDERS.add("CPUExecutionProvider")
free = int(os.environ["BGBG_TEST_FREE_MIB"])
worker.plat.probe_vram = lambda: {"total": 12288, "free": free, "gpu": True}

torch_birefnet.MODELS["u2netp"] = torch_birefnet.MODELS["birefnet-general"]
modelinfo.BG_MODELS["u2netp"] = dataclasses.replace(
    modelinfo.BG_MODELS["birefnet-general"],
    key="u2netp",
    vram_rocm={Precision.HALF: 2225, Precision.FULL: 4102},
)

built = []  # the precision of every PyTorch session made, in order


class StandInCheckError(RuntimeError):
    def __init__(self):
        super().__init__("non-finite fp16 on this stand-in GPU")


class StandInSession:
    """A PyTorch BiRefNet session that answers a known mask, or none in fp16."""

    def __init__(self, model, precision):
        self.model, self.precision = model, precision

    def predict(self, img, *_args, **_kwargs):
        if HALF == "nonfinite" and self.precision is Precision.HALF:
            raise torch_birefnet.NonFiniteMaskError(self.model, "cuda", self.precision)
        with Image.open(MASK) as mask:
            return [mask.convert("L").resize(img.size)]


def new_session(model, precision, progress=None):
    if HALF == "load-fails":
        raise torch_birefnet.TorchEngineError("the stand-in failed to load")
    built.append(precision.value)
    return StandInSession(model, precision)


def check_half():
    if HALF == "check-fails":
        raise StandInCheckError()


def pick(providers, gpu, want="auto", probe_image=None, on_step=None, on_progress=None, **on_torch):
    session, _ = samstandin.session()
    if probe_image is not None:
        session.encode(probe_image)
    return worker.seg.SamPick(session, "tiny", "auto", free)


def handle_probe(req):
    session = worker._seg["session"] if worker._seg else None
    worker.out(
        {
            "type": "probe",
            "built": built,
            "half": worker._torch.half.value,
            "encoder_loaded": session.encoder_loaded if session else None,
            "id": req.get("id"),
        }
    )


torch_birefnet.TorchEngine._check = staticmethod(lambda model: None)
torch_birefnet.TorchEngine._check_half = staticmethod(check_half)
worker._torch.new_session = new_session
worker.seg.auto_select_session = pick
worker._HANDLERS["probe"] = handle_probe
worker.main()
