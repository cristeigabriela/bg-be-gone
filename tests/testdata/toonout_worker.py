"""Run the worker with PyTorch on a stand-in GPU, and ToonOut downloaded from a stand-in server.

Usage: python toonout_worker.py <src/bgbg> <server URL> <sha256 of the served checkpoint>

Put testdata/fake_torch on PYTHONPATH and set BGBG_TEST_TORCH_GPU=1: torch
then starts on an "AMD" GPU, and BiRefNet passes its device check. Three
boundaries are replaced:

- ToonOut's checkpoint comes from <server URL>/<its file name>
  (tests/modelserver.py or tests/resumeserver.py), not Hugging Face.
- Its stand-in on ONNX Runtime is rembg's 4 MB u2netp, not ISNet Anime's
  168 MB. onnxruntime sees only the CPU.
- The stand-in torch can't build a net, so ToonOut always fails to load
  once its checkpoint is here, as a real one that runs out of VRAM does.

Its download also gives up on a connection in about a second (PACE), not 15 s.
"""

import sys

sys.path.insert(0, sys.argv[1])
import worker  # noqa: E402  (prepares the process first, as the worker does)
import modelinfo  # noqa: E402
import onnxruntime  # noqa: E402
from engines import torch_birefnet  # noqa: E402

SERVER, DIGEST = sys.argv[2], sys.argv[3]

real = torch_birefnet.MODELS[modelinfo.TOONOUT]
torch_birefnet.MODELS[modelinfo.TOONOUT] = torch_birefnet.Checkpoint(
    SERVER + "/", real.fname, real.backbone, DIGEST
)
torch_birefnet.PACE = torch_birefnet.DownloadPace(
    stall_s=1.0, window_s=0.25, crawl_factor=10.0, crawl_windows=3, reconnects=2
)
torch_birefnet.TorchEngine._check = staticmethod(lambda model: None)
modelinfo.ONNX_STAND_INS[modelinfo.TOONOUT] = "u2netp"
onnxruntime.get_available_providers = lambda: ["CPUExecutionProvider"]
worker.main()
