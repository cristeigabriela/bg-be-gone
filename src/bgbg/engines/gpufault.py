"""What a model run's failure was: out of VRAM, a GPU fault, or something else.

The worker answers each differently:
- out of VRAM: a smaller model (segmentation.py's ladder), or a one-off CPU retry.
- a GPU fault (a kernel the GPU stack couldn't load or run, or a lost
  device): one retry on a fresh model, then the CPU until the worker restarts.
- anything else: an error, which the CPU wouldn't fix.

Judged by the runtime's own exception types first, by name, so this module
imports neither torch nor onnxruntime. Words are the last resort, for the
runtimes that raise a plain RuntimeError, and they live in one table each.
"""

from __future__ import annotations

import enum


class Failure(enum.Enum):
    """What a model run's exception says went wrong."""

    OUT_OF_MEMORY = "out of memory"  # VRAM ran out: a smaller model, or the CPU, may fit
    GPU_FAULT = "gpu fault"  # the GPU stack couldn't run a kernel: the CPU can
    OTHER = "other"  # a cancel, a bad input, a bug: neither would help


# Words PyTorch and the GPU stacks under it use for a failed allocation, as
# opposed to a kernel the GPU lacks, which a smaller model would lack too.
ALLOCATION_FAILURES = (
    # PyTorch's "HIP out of memory", and ONNX Runtime's CUDA provider's "CUDA failure 2".
    "out of memory",
    # ONNX Runtime's arena: "Failed to allocate memory for requested buffer".
    "failed to allocate",
    # MIOpen, ROCm's convolutions: no room for a kernel's workspace.
    "miopenstatusallocfailed",
    # HIP's own name for it, as ONNX Runtime's ROCm provider prints it.
    "hiperroroutofmemory",
    # CUDA's driver API name for it.
    "cuda_error_out_of_memory",
)

# torch.OutOfMemoryError, which torch.cuda.OutOfMemoryError is.
_TORCH_OUT_OF_MEMORY = "OutOfMemoryError"
# torch.AcceleratorError (PyTorch 2.8 on): every other CUDA or HIP runtime
# error, its code in error_code. A failed hipModuleLoadData left behind made
# the next kernel launch raise it with code 200, hipErrorInvalidImage.
_TORCH_ACCELERATOR_ERROR = "AcceleratorError"
# onnxruntime's exception for a failed execution provider (status EP_FAIL).
_ORT_PROVIDER_FAILED = "EPFail"
_FAULT_TYPES = (_TORCH_ACCELERATOR_ERROR, _ORT_PROVIDER_FAILED)

# A GPU fault in words, lowercase, for a runtime that raises a plain
# RuntimeError: PyTorch before 2.8, its torch.cuda._utils helpers, and
# ONNX Runtime's GPU providers. Each is also the short reason the user sees.
GPU_FAULT_WORDS = (
    # hipErrorInvalidImage, cudaErrorInvalidKernelImage: a kernel's code won't load.
    "device kernel image is invalid",
    # hipErrorNoBinaryForGpu, cudaErrorNoKernelImageForDevice: no code for this GPU.
    "no kernel image is available",
    # hipErrorInvalidDeviceFunction, cudaErrorInvalidDeviceFunction: the same, at launch.
    "invalid device function",
    # hipErrorIllegalAddress, cudaErrorIllegalAddress: a kernel read or wrote out of bounds.
    "illegal memory access",
    # hipErrorLaunchFailure, cudaErrorLaunchFailure: a kernel died midway.
    "unspecified launch failure",
    # DirectML, DXGI_ERROR_DEVICE_REMOVED: the driver reset or lost the GPU.
    "device instance has been suspended",
    # DirectML, DXGI_ERROR_DEVICE_HUNG: the GPU stopped answering.
    "will not respond to more commands",
    # cuDNN's CUDNN_STATUS_EXECUTION_FAILED: a convolution's kernel failed.
    "cudnn_status_execution_failed",
    # ONNX Runtime's CUDA provider, for any CUDA runtime error: "CUDA failure 700: ...".
    "cuda failure",
    # ONNX Runtime's ROCm and MIGraphX providers, for any HIP runtime error.
    "hip failure",
)

# How PyTorch starts the message of a CUDA or HIP error; the rest is the runtime's own words.
_RUNTIME_PREFIXES = ("CUDA error: ", "HIP error: ")
# The longest reason the window shows, in characters; the log has the rest.
REASON_MAX = 80


def _chain(exc: BaseException) -> list[BaseException]:
    """`exc` and every exception it was raised from, outermost first."""
    seen: list[BaseException] = []
    current: BaseException | None = exc
    while current is not None and current not in seen:
        seen.append(current)
        current = current.__cause__ or current.__context__
    return seen


def _type_names(exc: BaseException) -> set[str]:
    return {cls.__name__ for cls in type(exc).__mro__}


def classify(exc: BaseException) -> Failure:
    """What `exc`, from a model run, says went wrong.

    Out of memory is checked first: ONNX Runtime words it as a CUDA failure too.
    """
    chain = _chain(exc)
    names = set().union(*(_type_names(e) for e in chain))
    text = " ".join(str(e).lower() for e in chain)
    if _TORCH_OUT_OF_MEMORY in names or any(words in text for words in ALLOCATION_FAILURES):
        return Failure.OUT_OF_MEMORY
    if names & set(_FAULT_TYPES) or any(words in text for words in GPU_FAULT_WORDS):
        return Failure.GPU_FAULT
    return Failure.OTHER


def reason(exc: BaseException) -> str:
    """A GPU fault's cause in a few words, for the window: "device kernel image is invalid"."""
    for e in _chain(exc):
        if _TORCH_ACCELERATOR_ERROR in _type_names(e):
            first = (str(e).splitlines() or [""])[0]
            for prefix in _RUNTIME_PREFIXES:
                first = first.removeprefix(prefix)
            if first:
                return first[:REASON_MAX]
    text = " ".join(str(e).lower() for e in _chain(exc))
    for words in GPU_FAULT_WORDS:
        if words in text:
            return words
    first = (str(exc).splitlines() or [""])[0] or type(exc).__name__
    return first[:REASON_MAX]
