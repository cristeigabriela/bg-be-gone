"""engines/gpufault.py: out of VRAM, a GPU fault, or neither, from a model run's exception.

The messages are in testdata/gpu-errors. torch-invalid-image.txt is PyTorch
2.15 on ROCm's own, from a real run on an RX 6750 XT; the others follow
each runtime's format. Each exception is raised under the class name its
runtime uses, since the module judges types by name and imports neither.
"""

import enum

import pytest

from engines import gpufault
from engines.gpufault import Failure
from workerpipe import TESTDATA

ERRORS = TESTDATA / "gpu-errors"


class Raised(enum.Enum):
    """The exception class a runtime raises, by the name gpufault judges it by."""

    ACCELERATOR_ERROR = "AcceleratorError"  # torch.AcceleratorError
    OUT_OF_MEMORY_ERROR = "OutOfMemoryError"  # torch.OutOfMemoryError
    ORT_FAIL = "Fail"  # onnxruntime's FAIL status
    ORT_RUNTIME_EXCEPTION = "RuntimeException"  # onnxruntime's RUNTIME_EXCEPTION status
    RUNTIME_ERROR = "RuntimeError"  # a plain one: older PyTorch, and bugs


def exception(raised, fixture):
    cls = (
        RuntimeError if raised is Raised.RUNTIME_ERROR else type(raised.value, (RuntimeError,), {})
    )
    return cls((ERRORS / fixture).read_text(encoding="utf-8").rstrip("\n"))


@pytest.mark.parametrize(
    "raised, fixture, failure",
    [
        # The fault that made every find fail: a GPU fault by its type alone.
        pytest.param(
            Raised.ACCELERATOR_ERROR, "torch-invalid-image.txt", Failure.GPU_FAULT, id="torch-fault"
        ),
        # PyTorch out of VRAM: the ladder's case, never a fault.
        pytest.param(
            Raised.OUT_OF_MEMORY_ERROR,
            "torch-out-of-memory.txt",
            Failure.OUT_OF_MEMORY,
            id="torch-oom",
        ),
        # ONNX Runtime's CUDA provider says every CUDA error the same way.
        pytest.param(
            Raised.ORT_FAIL, "ort-cuda-illegal-address.txt", Failure.GPU_FAULT, id="ort-cuda-fault"
        ),
        # The odd one: a "CUDA failure" that is out of memory stays out of memory.
        pytest.param(
            Raised.ORT_FAIL, "ort-cuda-out-of-memory.txt", Failure.OUT_OF_MEMORY, id="ort-cuda-oom"
        ),
        # DirectML's lost device.
        pytest.param(
            Raised.ORT_RUNTIME_EXCEPTION,
            "dml-device-removed.txt",
            Failure.GPU_FAULT,
            id="dml-removed",
        ),
        # PyTorch before 2.8 raised a plain RuntimeError: its words decide.
        pytest.param(
            Raised.RUNTIME_ERROR, "torch-old-no-kernel-image.txt", Failure.GPU_FAULT, id="old-torch"
        ),
        # A bug fails the same on the CPU: no fault.
        pytest.param(Raised.RUNTIME_ERROR, "shape-mismatch.txt", Failure.OTHER, id="bug"),
    ],
)
def test_a_runs_failure_is_judged_by_its_type_then_its_words(raised, fixture, failure):
    assert gpufault.classify(exception(raised, fixture)) is failure


def test_a_fault_raised_from_inside_another_error_is_still_a_fault():
    """A wrapper (SamSession's ComputeError, say) keeps its cause."""
    try:
        try:
            raise exception(Raised.ACCELERATOR_ERROR, "torch-invalid-image.txt")
        except RuntimeError as cause:
            raise ValueError("tiny: encode failed") from cause
    except ValueError as wrapped:
        assert gpufault.classify(wrapped) is Failure.GPU_FAULT


@pytest.mark.parametrize(
    "raised, fixture, reason",
    [
        # PyTorch's first line, without its "CUDA error: ".
        pytest.param(
            Raised.ACCELERATOR_ERROR,
            "torch-invalid-image.txt",
            "device kernel image is invalid",
            id="torch",
        ),
        # ONNX Runtime's long status: the fault's own words, not the node's name.
        pytest.param(
            Raised.ORT_FAIL, "ort-cuda-illegal-address.txt", "illegal memory access", id="ort"
        ),
        # DirectML's: its words, not the address and thread id before them.
        pytest.param(
            Raised.ORT_RUNTIME_EXCEPTION,
            "dml-device-removed.txt",
            "device instance has been suspended",
            id="dml",
        ),
    ],
)
def test_the_reason_the_window_shows_is_the_faults_own_few_words(raised, fixture, reason):
    assert gpufault.reason(exception(raised, fixture)) == reason
