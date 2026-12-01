"""How the window names engines and devices.

Standard library only: the frontend imports it, and the worker's PyTorch
engine names its device with the labels here, so the two always agree.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

from engines import TorchModel
from engines.selection import Engine

# The provider name a PyTorch session reports, BiRefNet's and SAM's alike.
TORCH_PROVIDER = "PyTorch"
# ONNX Runtime's provider for the CPU. A PyTorch model moved to the CPU
# after a GPU fault reports it too, so the window labels both "CPU".
CPU_PROVIDER = "CPUExecutionProvider"
# PyTorch's device, by the build that runs it, as the window shows it.
TORCH_AMD = "AMD (ROCm)"
TORCH_NVIDIA = "NVIDIA (CUDA)"


class Vendor(enum.Enum):
    """The GPU vendor the device dot is coloured for; its label always says it too."""

    NVIDIA = "nvidia"
    AMD = "amd"
    DIRECTML = "directml"  # DirectML, whichever GPU is under it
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
        return Vendor.CPU if label is None else _TORCH_VENDORS.get(label, Vendor.CPU)
    return _PROVIDER_VENDORS.get(provider, Vendor.CPU)


# ---------------------------------------------------------------------------
# The Engine row's subtitle
# ---------------------------------------------------------------------------
# What the row says when it names an engine itself.
ROW_PURPOSE = "What runs BiRefNet and Segment"
ENGINE_NAMES = {Engine.ORT: "ONNX Runtime", Engine.TORCH: "PyTorch"}
# Each PyTorch model's name, and the part of the app it runs, in the row's words.
_MODEL_NAMES = {TorchModel.BIREFNET: "BiRefNet", TorchModel.SAM: "SAM"}
_MODEL_USES = {TorchModel.BIREFNET: "background removal", TorchModel.SAM: "Segment"}


class TorchStart(enum.Enum):
    """How the worker's PyTorch start-up went, from its engine_started reply."""

    PENDING = "pending"  # not over yet, or PyTorch isn't the engine
    READY = "ready"
    FAILED = "failed"


@dataclass(frozen=True)
class EngineReport:
    """What the window knows about the engine that runs, for the Engine row."""

    setting: Engine  # the row's own choice: AUTO, ORT or TORCH
    picked: Engine  # what the worker settled on at start-up
    why: str | None = None  # Automatic's reason, from "ready"
    start: TorchStart = TorchStart.PENDING
    detail: str | None = None  # PyTorch's device when READY; why, when FAILED
    failed: dict = field(default_factory=dict)  # TorchModel -> why PyTorch can't run it


def engine_row_subtitle(report: EngineReport) -> str:
    """The Engine row's second line: what runs, and on Automatic, why that one.

    e.g. "Automatic: PyTorch on AMD (ROCm), because it's installed", or, when
    one model failed PyTorch's check, "Automatic: PyTorch on AMD (ROCm) for
    Segment, ONNX Runtime for background removal (BiRefNet failed PyTorch's
    check: ...)".
    """
    lead = "Automatic: " if report.setting is Engine.AUTO else ""
    if report.start is TorchStart.FAILED:
        if lead:
            return f"{lead}ONNX Runtime, because PyTorch didn't start ({report.detail})"
        return f"PyTorch didn't start ({report.detail}), so ONNX Runtime runs instead"
    if report.start is TorchStart.READY and report.failed:
        on_torch = [_MODEL_USES[m] for m in TorchModel if m not in report.failed]
        on_ort = [_MODEL_USES[m] for m in TorchModel if m in report.failed]
        reasons = "; ".join(
            f"{_MODEL_NAMES[m]} failed PyTorch's check: {why}" for m, why in report.failed.items()
        )
        return (
            f"{lead}PyTorch on {report.detail} for {', '.join(on_torch)}, "
            f"ONNX Runtime for {', '.join(on_ort)} ({reasons})"
        )
    if not lead:
        return ROW_PURPOSE
    name = ENGINE_NAMES[report.picked]
    if report.picked is Engine.TORCH:
        name += f" on {report.detail}" if report.start is TorchStart.READY else ", starting"
    return f"{lead}{name}, because {report.why}" if report.why else lead + name


# ONNX Runtime's providers, as the window names them.
PROVIDER_LABELS = {
    "CUDAExecutionProvider": "NVIDIA (CUDA)",
    "ROCMExecutionProvider": "AMD (ROCm)",
    "MIGraphXExecutionProvider": "AMD (MIGraphX)",
    "DmlExecutionProvider": "DirectML",
    "CPUExecutionProvider": "CPU",
}
