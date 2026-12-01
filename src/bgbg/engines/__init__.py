"""The engines that run the background-removal models.

``engines.ort`` runs them on ONNX Runtime through rembg, on every platform.
``engines.selection`` says which engine the settings ask for.

Each engine is a module of its own, so one the worker doesn't use is never
imported. This package itself imports nothing heavy, so the frontend can
use it too.
"""

import enum


class EngineError(Exception):
    """Base for every failure the engines package raises."""


class TorchModel(enum.Enum):
    """The models PyTorch runs, each behind a start-up check of its own."""

    BIREFNET = "birefnet"  # background removal
    SAM = "sam"  # Segment


class Device(enum.Enum):
    """Where PyTorch runs a model, by torch.device's name for it."""

    GPU = "cuda"  # ROCm's and CUDA's GPUs alike
    CPU = "cpu"  # after a GPU fault (engines/gpufault.py), until the worker restarts


class Precision(enum.Enum):
    """The float format BiRefNet runs in on PyTorch; what a request asks for, and what runs.

    Half takes about half the VRAM. The window's Advanced "Full precision"
    setting asks for FULL; a GPU whose half-precision results break runs
    FULL whatever is asked (HalfPrecision).
    """

    HALF = "fp16"
    FULL = "fp32"


class HalfPrecision(enum.Enum):
    """Whether this worker's GPU computes BiRefNet in half precision correctly."""

    USABLE = "usable"
    UNUSABLE = "unusable"  # its check or a result came out non-finite: full until restart
