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
    # The models a GPU fault moved to the CPU, until the worker restarts.
    gpu_failed: frozenset = frozenset()


# Each model's part of the app in a word, for the subtitle's one line.
_SHORT_NAMES = {TorchModel.BIREFNET: "BiRefNet", TorchModel.SAM: "Segment"}
# Why a model runs on the CPU, once a GPU fault moved it there.
_SINCE_GPU_FAILED = "since the GPU failed"


def _short(models) -> str:
    return " and ".join(_SHORT_NAMES[m] for m in TorchModel if m in models)


def engine_row_subtitle(report: EngineReport) -> str:
    """The Engine row's second line: what runs, and on Automatic, why that one.

    e.g. "Automatic: PyTorch on AMD (ROCm), because it's installed". It must
    keep to one line: a longer one wraps, and the row's value ellipsizes to
    "Autom…". So when a model runs elsewhere (ONNX Runtime after PyTorch's
    check, or the CPU after a GPU fault), it says only where, as in
    "Automatic: PyTorch, Segment on the CPU (GPU failed)";
    engine_row_detail tells the rest, for the row's tooltip.
    """
    lead = "Automatic: " if report.setting is Engine.AUTO else ""
    if report.start is TorchStart.FAILED:
        if lead:
            return f"{lead}ONNX Runtime, because PyTorch didn't start ({report.detail})"
        return f"PyTorch didn't start ({report.detail}), so ONNX Runtime runs instead"
    moved = report.gpu_failed
    on_ort = report.failed if report.start is TorchStart.READY else {}
    name = ENGINE_NAMES[report.picked]
    if on_ort and moved:
        # Neither part is on PyTorch's GPU: the row's value says "Automatic" already.
        return f"{_short(on_ort)} on ONNX Runtime, {_short(moved)} on the CPU"
    if on_ort:
        return f"{lead}PyTorch, {_short(on_ort)} on ONNX Runtime"
    if moved and set(moved) >= set(TorchModel):
        return f"{lead}{name} on the CPU, {_SINCE_GPU_FAILED}"
    if moved:
        return f"{lead}{name}, {_short(moved)} on the CPU (GPU failed)"
    if not lead:
        return ROW_PURPOSE
    if report.picked is Engine.TORCH:
        name += f" on {report.detail}" if report.start is TorchStart.READY else ", starting"
    return f"{lead}{name}, because {report.why}" if report.why else lead + name


def engine_row_detail(report: EngineReport) -> str | None:
    """Where each part runs and why, for the Engine row's tooltip, when its
    subtitle had to leave that out; None when the subtitle says it all.

    e.g. "Segment: PyTorch on the CPU, since the GPU failed
    Background removal: PyTorch on AMD (ROCm)"
    """
    on_ort = report.failed if report.start is TorchStart.READY else {}
    if not (on_ort or report.gpu_failed):
        return None
    engine = ENGINE_NAMES[report.picked]
    on_gpu = f"{engine} on {report.detail}" if report.start is TorchStart.READY else engine
    lines = []
    for model in TorchModel:
        if model in on_ort:
            where = f"ONNX Runtime ({_MODEL_NAMES[model]} failed PyTorch's check: {on_ort[model]})"
        elif model in report.gpu_failed:
            where = f"{engine} on the CPU, {_SINCE_GPU_FAILED}"
        else:
            where = on_gpu
        lines.append(f"{_MODEL_USES[model].capitalize()}: {where}")
    return "\n".join(lines)


# ONNX Runtime's providers, as the window names them.
PROVIDER_LABELS = {
    "CUDAExecutionProvider": "NVIDIA (CUDA)",
    "ROCMExecutionProvider": "AMD (ROCm)",
    "MIGraphXExecutionProvider": "AMD (MIGraphX)",
    "DmlExecutionProvider": "DirectML",
    "CPUExecutionProvider": "CPU",
}
