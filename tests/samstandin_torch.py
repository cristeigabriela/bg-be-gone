"""samstandin's SAM 2.1, behind the PyTorch engine: real TorchSam2 and SamSession code.

engines/torch_sam.py's TorchSam2 runs a model with sam2_image.Sam2Image's
encode and decode. The fake here has both, and decodes with samstandin's
FakeDecoder, so its masks are the ONNX stand-in's. What reaches SamSession
goes through TorchSam2's own conversions, from tensors laid out as
Sam2Image's decoder lays them out.

Needs PyTorch: import it after pytest.importorskip("torch").
"""

import numpy as np
import torch

import samstandin
import segmentation as seg
from engines import torch_sam


class FakeSam2(torch.nn.Module):
    """Sam2Image's encode and decode, answering with samstandin.FakeDecoder's masks."""

    def __init__(self, decoder, counts):
        super().__init__()
        self.image_encoder = torch.nn.Identity()  # what release_encoder moves
        self.decoder = decoder
        self.counts = counts

    def encode(self, image):
        self.counts.encoder_runs += 1
        return (
            torch.zeros(1, 256, 64, 64),
            torch.zeros(1, 32, 256, 256),
            torch.zeros(1, 64, 128, 128),
        )

    def decode(self, features, coords, labels, mask_input=None):
        prompts = coords.shape[0]
        has_mask = mask_input is not None
        feeds = {
            "point_coords": coords.numpy(),
            "point_labels": labels.numpy().astype(np.float32),
            "mask_input": (
                mask_input.numpy() if has_mask else np.zeros((prompts, 1, 256, 256), np.float32)
            ),
            "has_mask_input": np.full((prompts,), 1.0 if has_mask else 0.0, np.float32),
        }
        logits, scores = self.decoder.run(None, feeds)
        # Sam2Image's decoder answers 4 masks, the single-mask one first, and
        # hands back a view past it: not a contiguous [B, 3, 256, 256].
        outputs = torch.cat([torch.zeros(prompts, 1, 256, 256), torch.from_numpy(logits)], dim=1)
        return outputs[:, 1:], torch.from_numpy(scores)


def session(unsure=None, counts=None, fringe=None):
    """A SamSession for SAM 2.1 on the PyTorch engine, on the CPU; returns (session, Counts).

    `unsure` and `fringe` are samstandin.session's. Encode before decoding.
    """
    counts = counts or samstandin.Counts()
    decoder = samstandin.FakeDecoder(counts, "sam2", unsure=unsure, fringe=fringe)
    backend = torch_sam.TorchSam2(FakeSam2(decoder, counts), device="cpu")
    return seg.SamSession("tiny", "sam2", backend), counts
