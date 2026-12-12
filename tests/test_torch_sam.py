"""The PyTorch SAM backend fits Segment everything's batch to the free VRAM.

Needs PyTorch, not a GPU: the free VRAM is the boundary replaced here.
Skipped where PyTorch isn't installed, as on the CI's ONNX Runtime worker.
"""

import pytest

torch = pytest.importorskip("torch")

from engines import torch_sam  # noqa: E402
from sam2_image import Sam2Image  # noqa: E402
from sam2_image.position_encoding import PositionEmbeddingSine  # noqa: E402

GIB = 1 << 30


class Encoderless(torch.nn.Module):
    """A model with the one part the backend moves around."""

    def __init__(self):
        super().__init__()
        self.image_encoder = torch.nn.Linear(1, 1)


@pytest.mark.parametrize(
    "free_bytes, batch",
    [
        # A 12 GB card with room to spare: the full batch.
        pytest.param(8 * GIB, torch_sam.GRID_BATCH, id="plenty"),
        # 1 GiB free: 80% of it, at 56 MiB a point, is 14 points.
        pytest.param(1 * GIB, 14, id="one-gib"),
        # Nearly nothing free: still one point at a time, never zero.
        pytest.param(10 << 20, 1, id="nearly-full"),
    ],
)
def test_the_grid_batch_fits_the_free_vram(monkeypatch, free_bytes, batch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (free_bytes, 12 * GIB))
    backend = torch_sam.TorchSam2(Encoderless(), device="cpu")
    # The device whose VRAM it asks about; the model itself stays on the CPU.
    backend.device = torch.device("cuda")
    assert backend.batch == batch, "fewer points at a time are slower, not out of memory"


def test_on_the_cpu_the_grid_batch_is_full_and_reads_no_vram(monkeypatch):
    """After a GPU fault moved SAM to the CPU, there is no VRAM to ask about."""

    def no_gpu(device=None):
        raise AssertionError("the CPU's batch never asks the GPU")

    monkeypatch.setattr(torch.cuda, "mem_get_info", no_gpu)
    backend = torch_sam.TorchSam2(Encoderless(), device="cpu")
    assert backend.batch == torch_sam.GRID_BATCH
    assert backend.provider() == "CPUExecutionProvider", "the window labels it CPU"


def test_photos_keep_the_same_features_without_video_positions():
    """The mask decoder reads all three outputs, including the two fine-detail maps."""
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.random.default_generator.manual_seed(0)
        model = Sam2Image("tiny").eval()
        image = torch.randn(1, 3, 64, 64)
        features = model.encode(image)
        model.image_encoder.neck.position_encoding = PositionEmbeddingSine(
            num_pos_feats=features[0].shape[1], normalize=True, warmup_cache=False
        )
        reference = model.encode(image)
    for actual, expected in zip(features, reference, strict=True):
        assert torch.equal(actual, expected), "the decoder must see exactly the same features"
