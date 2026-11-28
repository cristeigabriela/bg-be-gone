"""How the window names engines and devices."""
import pytest

from engines.describe import (
    TORCH_AMD,
    TORCH_NVIDIA,
    TORCH_PROVIDER,
    Vendor,
    device_vendor,
)


@pytest.mark.parametrize("provider, label, vendor", [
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
])
def test_the_device_dot_is_the_gpus_vendors(provider, label, vendor):
    assert device_vendor(provider, label) is vendor

