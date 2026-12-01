"""How the window names engines and devices."""

import dataclasses

import pytest

from engines import TorchModel
from engines.describe import (
    TORCH_AMD,
    TORCH_NVIDIA,
    TORCH_PROVIDER,
    EngineReport,
    TorchStart,
    Vendor,
    device_vendor,
    engine_row_detail,
    engine_row_subtitle,
)
from engines.selection import Engine


@pytest.mark.parametrize(
    "provider, label, vendor",
    [
        # ONNX Runtime's providers, by whose GPU they run on.
        pytest.param("CUDAExecutionProvider", "NVIDIA (CUDA)", Vendor.NVIDIA, id="onnx-cuda"),
        pytest.param("ROCMExecutionProvider", "AMD (ROCm)", Vendor.AMD, id="onnx-rocm"),
        pytest.param("MIGraphXExecutionProvider", "AMD (MIGraphX)", Vendor.AMD, id="onnx-migraphx"),
        pytest.param("DmlExecutionProvider", "DirectML", Vendor.DIRECTML, id="onnx-directml"),
        pytest.param("CPUExecutionProvider", "CPU", Vendor.CPU, id="onnx-cpu"),
        # PyTorch: one provider for every GPU, so its device label says whose.
        pytest.param(TORCH_PROVIDER, TORCH_AMD, Vendor.AMD, id="pytorch-rocm"),
        pytest.param(TORCH_PROVIDER, TORCH_NVIDIA, Vendor.NVIDIA, id="pytorch-cuda"),
        # A device the window doesn't know: the plain dot, never a vendor's.
        pytest.param(TORCH_PROVIDER, None, Vendor.CPU, id="pytorch-unknown"),
    ],
)
def test_the_device_dot_is_the_gpus_vendors(provider, label, vendor):
    assert device_vendor(provider, label) is vendor


AUTO_TORCH = EngineReport(Engine.AUTO, Engine.TORCH, "it's installed")


@pytest.mark.parametrize(
    "report, text",
    [
        # Both models on PyTorch.
        pytest.param(
            EngineReport(Engine.AUTO, Engine.TORCH, "it's installed", TorchStart.READY, TORCH_AMD),
            "Automatic: PyTorch on AMD (ROCm), because it's installed",
            id="all-pytorch",
        ),
        # BiRefNet failed its check: Segment stays on PyTorch.
        pytest.param(
            EngineReport(
                Engine.AUTO,
                Engine.TORCH,
                "it's installed",
                TorchStart.READY,
                TORCH_AMD,
                {TorchModel.BIREFNET: "no deform_conv2d kernels"},
            ),
            "Automatic: PyTorch, BiRefNet on ONNX Runtime",
            id="birefnet-on-onnx",
        ),
        # SAM failed its check: background removal stays on PyTorch.
        pytest.param(
            EngineReport(
                Engine.AUTO,
                Engine.TORCH,
                "it's installed",
                TorchStart.READY,
                TORCH_NVIDIA,
                {TorchModel.SAM: "NaN"},
            ),
            "Automatic: PyTorch, Segment on ONNX Runtime",
            id="sam-on-onnx",
        ),
        # Picked by hand, one model failing: said the same way, without "Automatic".
        pytest.param(
            EngineReport(
                Engine.TORCH,
                Engine.TORCH,
                None,
                TorchStart.READY,
                TORCH_AMD,
                {TorchModel.SAM: "NaN"},
            ),
            "PyTorch, Segment on ONNX Runtime",
            id="by-hand-sam-on-onnx",
        ),
        # Picked by hand, everything fine: the row names its choice already.
        pytest.param(
            EngineReport(Engine.TORCH, Engine.TORCH, None, TorchStart.READY, TORCH_AMD),
            "What runs BiRefNet and Segment",
            id="by-hand-all-pytorch",
        ),
        # PyTorch didn't start at all.
        pytest.param(
            EngineReport(
                Engine.AUTO,
                Engine.TORCH,
                "it's installed",
                TorchStart.FAILED,
                "sees no ROCm or CUDA GPU",
            ),
            "Automatic: ONNX Runtime, because PyTorch didn't start (sees no ROCm or CUDA GPU)",
            id="no-start",
        ),
        # Still starting.
        pytest.param(
            AUTO_TORCH, "Automatic: PyTorch, starting, because it's installed", id="starting"
        ),
        # Not installed.
        pytest.param(
            EngineReport(Engine.AUTO, Engine.ORT, "PyTorch isn't installed"),
            "Automatic: ONNX Runtime, because PyTorch isn't installed",
            id="no-pytorch",
        ),
    ],
)
def test_the_engine_row_says_what_runs_where(report, text):
    assert engine_row_subtitle(report) == text


READY_TORCH = EngineReport(Engine.AUTO, Engine.TORCH, "it's installed", TorchStart.READY, TORCH_AMD)


@pytest.mark.parametrize(
    "report, text",
    [
        # Both moved: the GPU isn't named at all.
        pytest.param(
            dataclasses.replace(READY_TORCH, gpu_failed=frozenset(TorchModel)),
            "Automatic: PyTorch on the CPU, since the GPU failed",
            id="both-moved",
        ),
        # Segment moved: only where it went; the tooltip says background removal stayed.
        pytest.param(
            dataclasses.replace(READY_TORCH, gpu_failed=frozenset({TorchModel.SAM})),
            "Automatic: PyTorch, Segment on the CPU (GPU failed)",
            id="segment-moved",
        ),
        # BiRefNet moved.
        pytest.param(
            dataclasses.replace(READY_TORCH, gpu_failed=frozenset({TorchModel.BIREFNET})),
            "Automatic: PyTorch, BiRefNet on the CPU (GPU failed)",
            id="birefnet-moved",
        ),
        # The odd one out: neither part on PyTorch's GPU, so no "Automatic:" to fit the line.
        pytest.param(
            dataclasses.replace(
                READY_TORCH,
                failed={TorchModel.BIREFNET: "no deform_conv2d kernels"},
                gpu_failed=frozenset({TorchModel.SAM}),
            ),
            "BiRefNet on ONNX Runtime, Segment on the CPU",
            id="segment-moved-birefnet-on-onnx",
        ),
        # Picked by hand: the row names the move, not only its purpose.
        pytest.param(
            dataclasses.replace(
                READY_TORCH, setting=Engine.TORCH, gpu_failed=frozenset(TorchModel)
            ),
            "PyTorch on the CPU, since the GPU failed",
            id="by-hand-both-moved",
        ),
    ],
)
def test_the_engine_row_says_which_models_a_gpu_fault_moved_to_the_cpu(report, text):
    assert engine_row_subtitle(report) == text, "nothing on the row may still claim the GPU"


@pytest.mark.parametrize(
    "report, detail",
    [
        # Segment moved: each part, where it runs.
        pytest.param(
            dataclasses.replace(READY_TORCH, gpu_failed=frozenset({TorchModel.SAM})),
            "Background removal: PyTorch on AMD (ROCm)\n"
            "Segment: PyTorch on the CPU, since the GPU failed",
            id="segment-moved",
        ),
        # BiRefNet failed its check: the reason the subtitle leaves out.
        pytest.param(
            dataclasses.replace(READY_TORCH, failed={TorchModel.BIREFNET: "no deform_conv2d"}),
            "Background removal: ONNX Runtime (BiRefNet failed PyTorch's check: no deform_conv2d)\n"
            "Segment: PyTorch on AMD (ROCm)",
            id="birefnet-on-onnx",
        ),
        # Everything on PyTorch's GPU: the subtitle says it all.
        pytest.param(READY_TORCH, None, id="all-on-the-gpu"),
    ],
)
def test_the_engine_rows_tooltip_tells_what_its_one_line_leaves_out(report, detail):
    assert engine_row_detail(report) == detail
