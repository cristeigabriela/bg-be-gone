"""ViTMatte on PyTorch: Edge quality's Refined (Small) and Finest (Base).

Only PyTorch runs it: there's no ONNX export. On a GPU when PyTorch has
one, else on the CPU, slower. An install without PyTorch can't run it, and
the window disables those stops with that reason (``unavailable``).

The weights are downloaded once, as BiRefNet's and SAM's are (sizes in
edgequality.VITMATTE), into the models folder's vitmatte/.

This module imports torch only in ``Matter``, so the worker can ask
``unavailable`` without loading it.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import numpy as np

import plat
from edgequality import VITMATTE, EdgeQuality, Size, Weights
from engines import Device, EngineError, Precision
from engines import torch_birefnet

PAD = 32
"""ViTMatte's input sides are padded to a multiple of this (its processor's size_divisor)."""


class VitMatteError(EngineError):
    """Base for every failure of the ViTMatte engine."""


class MatterReleasedError(VitMatteError):
    """A ViTMatte released (an unload) was asked to run."""

    def __init__(self) -> None:
        super().__init__("this ViTMatte was released; load it again")


class NonFiniteAlphaError(VitMatteError, RuntimeError):
    """ViTMatte's alpha came out NaN or infinite: fp16 overflow, or a broken kernel."""

    def __init__(self, device: Device, precision: Precision) -> None:
        super().__init__(f"ViTMatte's alpha is non-finite on {device.value} in {precision.value}")
        self.device = device
        self.precision = precision


def unavailable() -> str | None:
    """Why ViTMatte can't run in this worker, in a few words, or None when it can."""
    if not torch_birefnet.installed():
        return "this install has no PyTorch"
    switch = torch_birefnet.switched_off()
    if switch is not None:
        return f"PyTorch is switched off ({switch})"
    return None


def weights_dir() -> str:
    return os.path.join(plat.models_dir(), "vitmatte")


def weights_path(quality: EdgeQuality, models_dir: str | None = None) -> str:
    return os.path.join(models_dir or weights_dir(), VITMATTE[quality].name)


def downloaded(quality: EdgeQuality, models_dir: str | None = None) -> bool:
    """Whether the stop's weights are already in the models folder (verified when loaded)."""
    return os.path.exists(weights_path(quality, models_dir))


def ensure_weights(
    quality: EdgeQuality,
    models_dir: str | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> str:
    """Path to the stop's verified weights, downloading them if needed.

    As BiRefNet's: a cut-off download is a .part file that's removed, and a
    cached file that no longer matches its SHA-256 is downloaded again.
    """
    weights: Weights = VITMATTE[quality]
    return torch_birefnet._ensure_verified(
        weights.url, weights.name, weights.sha256, models_dir or weights_dir(), progress
    )


class Matter:
    """One ViTMatte, loaded on ``device`` in ``precision``; ``infer`` runs it on a tile."""

    def __init__(
        self, quality: EdgeQuality, path: str, device: Device, precision: Precision
    ) -> None:
        import torch

        import vitmatte

        self.quality = quality
        self.device = device
        self.precision = precision
        self._torch = torch
        self._dtype = torch.float16 if precision is Precision.HALF else torch.float32
        config = vitmatte.SMALL if VITMATTE[quality].size_of is Size.SMALL else vitmatte.BASE
        self._net: vitmatte.VitMatte | None = vitmatte.load(path, config).to(
            device=device.value, dtype=self._dtype
        )

    def infer(self, rgb: np.ndarray, tri: np.ndarray) -> np.ndarray:
        """ViTMatte's alpha for one tile: RGB uint8 (h, w, 3), trimap uint8 (h, w) -> float (h, w).

        The picture goes in normalized to -1..1, the trimap to 0..1, both
        padded with zeros to a multiple of PAD, as transformers' processor does.

        Raises:
            NonFiniteAlphaError: the alpha came out NaN or infinite.
            MatterReleasedError: ``release`` ran already.
        """
        torch = self._torch
        height, width = tri.shape
        net = self._net
        if net is None:
            raise MatterReleasedError()
        x = np.zeros((4, height + (-height) % PAD, width + (-width) % PAD), np.float32)
        x[:3, :height, :width] = (rgb.transpose(2, 0, 1).astype(np.float32) / 255.0 - 0.5) / 0.5
        x[3, :height, :width] = tri.astype(np.float32) / 255.0
        pixels = torch.from_numpy(x)[None].to(device=self.device.value, dtype=self._dtype)
        with torch.inference_mode():
            alpha = net(pixels)[0, 0, :height, :width].float()
        if not bool(torch.isfinite(alpha).all()):
            raise NonFiniteAlphaError(self.device, self.precision)
        return alpha.cpu().numpy()

    def release(self) -> None:
        """Drop the network and hand its cached VRAM back."""
        self._net = None
        if self.device is Device.GPU:
            self._torch.cuda.empty_cache()


def gpu_available() -> bool:
    """Whether PyTorch sees a ROCm or CUDA GPU; imports torch."""
    import torch

    return bool(torch.cuda.is_available())


def empty_cache() -> None:
    """Hand PyTorch's cached VRAM back, as after running out of it; imports torch."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
