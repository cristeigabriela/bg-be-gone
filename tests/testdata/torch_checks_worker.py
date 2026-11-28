"""Run the worker with PyTorch on a stand-in GPU, one model failing its device check.

Usage: python torch_checks_worker.py <src/bgbg>

Put testdata/fake_torch on PYTHONPATH and set BGBG_TEST_TORCH_GPU=1: torch
then starts on an "AMD" GPU. Each model's device check is the boundary
replaced here: BGBG_TEST_TORCH_FAILS names the one that fails ("birefnet"
or "sam"), the other passes.

- BiRefNet: rembg's 4 MB u2netp is listed among PyTorch's models, so a u2netp
  job asks PyTorch first, as a BiRefNet one does. onnxruntime sees only the CPU.
- SAM: every load is a stand-in on ONNX Runtime (tests/samstandin.py). A
  {"op":"probe"} request answers whether each load was offered PyTorch.
"""
import os
import sys

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import worker  # noqa: E402  (prepares the process first, as the worker does)
import onnxruntime  # noqa: E402
import samstandin  # noqa: E402
from engines import TorchModel, torch_birefnet  # noqa: E402

FAILS = TorchModel(os.environ["BGBG_TEST_TORCH_FAILS"])


class StandInCheckError(RuntimeError):
    def __init__(self, model):
        super().__init__(f"no {model.value} kernels on this stand-in GPU")


def check(model):
    if model is FAILS:
        raise StandInCheckError(model)


torch_birefnet.TorchEngine._check = staticmethod(check)
torch_birefnet.MODELS["u2netp"] = torch_birefnet.MODELS["birefnet-general-lite"]
onnxruntime.get_available_providers = lambda: ["CPUExecutionProvider"]

offered = []   # per SAM load: whether it was offered PyTorch


def pick(providers, gpu, want="auto", probe_image=None, on_step=None, on_progress=None,
         **on_torch):
    offered.append("torch_backend" in on_torch)
    session, _ = samstandin.session()
    if probe_image is not None:
        session.encode(probe_image)
    return worker.seg.SamPick(session, "tiny", "auto", None)


def handle_probe(req):
    worker.out({"type": "probe", "offered": offered, "id": req.get("id")})


worker.seg.auto_select_session = pick
worker._HANDLERS["probe"] = handle_probe
worker.main()
