"""A stand-in for PyTorch with no GPU, for the worker tests.

Put on PYTHONPATH, it makes torch look installed to the worker
(importlib.util.find_spec finds it) without the 4 GB of a real build. It
reports no CUDA or ROCm device, so the PyTorch engine fails its start-up and
the worker has to fall back to ONNX Runtime. With BGBG_TEST_TORCH_GPU=1 it
reports an AMD one instead, for a test that stands in for each model's
device check (testdata/torch_checks_worker.py).

Each import appends a line to the file BGBG_TEST_TORCH_IMPORTS names, so a
test can prove torch was never imported. BGBG_TEST_TORCH_ALLOC names a file
for the allocator variables a real torch would read, as they are at import.
"""

import json
import os

__version__ = "0.0+stand-in"

if os.environ.get("BGBG_TEST_TORCH_IMPORTS"):
    with open(os.environ["BGBG_TEST_TORCH_IMPORTS"], "a", encoding="utf-8") as _f:
        _f.write("imported\n")

if os.environ.get("BGBG_TEST_TORCH_ALLOC"):
    with open(os.environ["BGBG_TEST_TORCH_ALLOC"], "w", encoding="utf-8") as _f:
        json.dump(
            {
                name: os.environ[name]
                for name in (
                    "PYTORCH_CUDA_ALLOC_CONF",
                    "PYTORCH_HIP_ALLOC_CONF",
                    "PYTORCH_ALLOC_CONF",
                )
                if name in os.environ
            },
            _f,
        )

_GPU = bool(os.environ.get("BGBG_TEST_TORCH_GPU"))


class version:  # noqa: N801  (torch.version is a module in the real package)
    hip = "10.2.0-stand-in" if _GPU else None
    cuda = None


class cuda:  # noqa: N801
    @staticmethod
    def is_available():
        return _GPU

    @staticmethod
    def empty_cache():
        # A test counts these: BGBG_TEST_TORCH_CALLS names the file.
        if os.environ.get("BGBG_TEST_TORCH_CALLS"):
            with open(os.environ["BGBG_TEST_TORCH_CALLS"], "a", encoding="utf-8") as f:
                f.write("empty_cache\n")


class backends:  # noqa: N801
    class cudnn:  # noqa: N801
        benchmark = True
