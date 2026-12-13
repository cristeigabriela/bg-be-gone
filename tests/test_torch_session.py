"""BiRefNet's PyTorch session refuses a non-finite result, even one the sigmoid hides.

Needs PyTorch, not a GPU: the net is the boundary replaced here, on the CPU.
Skipped where PyTorch isn't installed, as on the CI's ONNX Runtime worker.
"""

import math

import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from engines import Precision  # noqa: E402
from engines import torch_session  # noqa: E402
from engines.torch_birefnet import NonFiniteMaskError  # noqa: E402


class FixedNet(torch.nn.Module):
    """A net whose last output, the logits, is one value everywhere."""

    def __init__(self, logit):
        super().__init__()
        self.logit = logit

    def forward(self, x):
        return [torch.full((1, 1, 8, 8), self.logit, dtype=x.dtype)]


def session(logit):
    """A TorchSession on the CPU around FixedNet, in fp16, with no checkpoint to load."""
    s = torch_session.TorchSession.__new__(torch_session.TorchSession)
    s.model_name, s.device, s.precision, s.dtype = (
        "birefnet-test",
        torch.device("cpu"),
        Precision.HALF,
        torch.float16,
    )
    s.net = FixedNet(logit)
    s._mean = torch.tensor(torch_session._MEAN).view(1, 3, 1, 1)
    s._std = torch.tensor(torch_session._STD).view(1, 3, 1, 1)
    return s


def test_an_overflowed_logit_is_refused_though_its_sigmoid_looks_fine():
    """fp16 overflows to +inf; sigmoid(+inf) is a plausible 1.0, a garbage mask."""
    with pytest.raises(NonFiniteMaskError) as caught:
        session(math.inf).predict(Image.new("RGB", (16, 16), "grey"))
    assert caught.value.precision is Precision.HALF, "the worker redoes it in fp32"


def test_a_finite_result_is_a_mask_the_size_of_the_picture():
    masks = session(4.0).predict(Image.new("RGB", (16, 12), "grey"))
    assert masks[0].size == (16, 12)


class TinyNet(torch.nn.Module):
    """Stands in for BiRefNet, whose real net takes seconds to build: one layer."""

    def __init__(self, bb="swin_v1_t"):
        super().__init__()
        self.bb = torch.nn.Linear(2, 2)


@pytest.mark.parametrize(
    "prefix",
    [
        # A plain checkpoint, as BiRefNet's release has.
        pytest.param("", id="plain"),
        # Saved from torch.compile.
        pytest.param("_orig_mod.", id="compiled"),
        # Saved from torch.compile under DataParallel: ToonOut's.
        pytest.param("module._orig_mod.", id="compiled-in-data-parallel"),
    ],
)
def test_a_checkpoint_saved_from_a_wrapped_net_loads_strictly(tmp_path, monkeypatch, prefix):
    monkeypatch.setattr(torch_session, "BiRefNet", TinyNet)
    saved = TinyNet()
    path = tmp_path / "checkpoint.pth"
    torch.save({prefix + k: v for k, v in saved.state_dict().items()}, path)
    loaded = torch_session.TorchSession("birefnet-test", str(path), "swin_v1_t", device="cpu")
    assert torch.equal(loaded.net.bb.weight, saved.bb.weight), "every weight is the saved one"


def test_a_layer_that_needs_real_values_during_setup_still_loads(tmp_path, monkeypatch):
    class ReadsValue(TinyNet):
        def __init__(self, bb):
            super().__init__(bb)
            # A tensor on the meta device has a shape but no value to read.
            self.scale = torch.ones(1).item()

    monkeypatch.setattr(torch_session, "BiRefNet", ReadsValue)
    saved = TinyNet()
    path = tmp_path / "checkpoint.pth"
    torch.save({"module." + k: v for k, v in saved.state_dict().items()}, path)
    loaded = torch_session.TorchSession("birefnet-test", str(path), "swin_v1_t", device="cpu")
    assert torch.equal(loaded.net.bb.weight, saved.bb.weight), "PyTorch kept the saved weights"


def test_a_buffer_not_saved_in_the_checkpoint_keeps_its_initial_value(tmp_path, monkeypatch):
    class HasBuffer(TinyNet):
        def __init__(self, bb):
            super().__init__(bb)
            self.register_buffer("scale", torch.ones(1), persistent=False)

    monkeypatch.setattr(torch_session, "BiRefNet", HasBuffer)
    path = tmp_path / "checkpoint.pth"
    torch.save(TinyNet().state_dict(), path)
    loaded = torch_session.TorchSession("birefnet-test", str(path), "swin_v1_t", device="cpu")
    assert loaded.net.scale.item() == 1, "the buffer has storage and its original value"


def test_a_checkpoint_too_old_to_memory_map_still_loads(tmp_path, monkeypatch):
    monkeypatch.setattr(torch_session, "BiRefNet", TinyNet)
    saved = TinyNet()
    path = tmp_path / "legacy.pth"
    torch.save(saved.state_dict(), path, _use_new_zipfile_serialization=False)
    # The GPU load maps the checkpoint on the CPU, before the device transfer.
    loaded = torch_session._load_net(path, "swin_v1_t", torch.device("cuda"))
    assert torch.equal(loaded.bb.weight, saved.bb.weight), "the original loader reads this format"


def test_an_incomplete_checkpoint_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(torch_session, "BiRefNet", TinyNet)
    path = tmp_path / "incomplete.pth"
    torch.save({"bb.weight": TinyNet().bb.weight}, path)
    with pytest.raises(RuntimeError, match="bb.bias"):
        torch_session.TorchSession("birefnet-test", str(path), "swin_v1_t", device="cpu")
