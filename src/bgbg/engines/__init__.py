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

    BIREFNET = "birefnet"    # background removal
    SAM = "sam"              # Segment
