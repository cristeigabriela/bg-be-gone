"""How the window names engines and devices.

Standard library only: the frontend imports it, and the worker's PyTorch
engine names its device with the labels here, so the two always agree.
"""
from __future__ import annotations

import enum

# The provider name a PyTorch session reports, BiRefNet's and SAM's alike.
TORCH_PROVIDER = "PyTorch"
# PyTorch's device, by the build that runs it, as the window shows it.
TORCH_AMD = "AMD (ROCm)"
TORCH_NVIDIA = "NVIDIA (CUDA)"


class Vendor(enum.Enum):
    """The GPU vendor the device dot is coloured for; its label always says it too."""

    NVIDIA = "nvidia"
    AMD = "amd"
    DIRECTML = "directml"   # DirectML, whichever GPU is under it
    CPU = "cpu"


# ONNX Runtime's providers, by the vendor whose GPU they run on.
_PROVIDER_VENDORS = {
    "CUDAExecutionProvider": Vendor.NVIDIA,
    "ROCMExecutionProvider": Vendor.AMD,
    "MIGraphXExecutionProvider": Vendor.AMD,
    "DmlExecutionProvider": Vendor.DIRECTML,
}
# PyTorch's devices, by vendor: ROCm is AMD's, CUDA NVIDIA's.
_TORCH_VENDORS = {TORCH_AMD: Vendor.AMD, TORCH_NVIDIA: Vendor.NVIDIA}


def device_vendor(provider: str, label: str | None) -> Vendor:
    """The vendor of the device a run used, from the worker's provider and label.

    PyTorch reports one provider for every GPU, so its label says which.
    """
    if provider == TORCH_PROVIDER:
        return _TORCH_VENDORS.get(label, Vendor.CPU)
    return _PROVIDER_VENDORS.get(provider, Vendor.CPU)

