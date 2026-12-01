"""The parts of the PyTorch engine's SAM that need torch (see engines/torch_birefnet.py).

Each class is a SamSession backend (segmentation.py), as OnnxSam is: it
takes SamSession's prepared image and its unpadded prompts, and answers with
the logits and scores ONNX Runtime's would. fp32 throughout: in fp16,
Segment everything on SAM 2.1 Tiny found 11 of the 12 objects fp32 found.
"""

import enum

import numpy as np
import torch

import torch.nn.functional as F

import mobilesam
import sam2_image
from engines import Device
from engines.describe import CPU_PROVIDER, TORCH_PROVIDER
from sam2_image.position_encoding import PositionEmbeddingSine
from segmentation import LABEL_BOX_BOTTOM_RIGHT, LABEL_BOX_TOP_LEFT, ComputeError, Prompt

# Grid points one decode takes in Segment everything, at most. 64 at a time
# halved the grid's time against one point a call on SAM 2.1 Large; 16 kept
# every rung's objects (IoU >= 0.9 on 64 images) and cut SAM 2.1 Large's peak
# from 5,184 to 3,883 MiB. The 2.1 models are as fast; MobileSAM is 7-21 % slower.
GRID_BATCH = 16
# The decoder's scratch VRAM per grid point of a batch. Measured on an RX
# 6750 XT, the grid's peak over the prompts' alone, over 64 points: 28 MiB a
# point on SAM 2.1 Large, 37 to 41 on Small and Tiny, 54 on MobileSAM.
GRID_POINT_MIB = 56
# The share of the free VRAM a batch may take, leaving the rest for the
# driver and other apps.
GRID_FREE_SHARE = 0.8
MIB = 1 << 20


class DeviceCheckError(ComputeError):
    """The GPU ran SAM's kinds of op but answered NaN or infinity."""

    def __init__(self):
        super().__init__("SAM's ops computed non-finite values on the GPU")


def check_device():
    """Run each kind of op SAM's encoders and decoders use, once, on the GPU.

    Tiny inputs, as BiRefNet's check runs its deformable convolution: a
    convolution and its transpose, layer norm, attention, GELU, and the
    bicubic and nearest resizes. A device without their kernels raises here,
    not halfway through an image.
    """
    x = torch.randn(1, 8, 8, 8, device="cuda")
    out = [
        F.conv2d(x, torch.randn(8, 8, 3, 3, device="cuda"), padding=1),
        F.conv_transpose2d(x, torch.randn(8, 4, 2, 2, device="cuda"), stride=2),
        F.layer_norm(x.permute(0, 2, 3, 1), (8,)),
        F.gelu(x),
        F.interpolate(x, size=(16, 16), mode="bicubic", align_corners=False),
        F.interpolate(x, scale_factor=2.0, mode="nearest"),
    ]
    q = torch.randn(1, 2, 16, 8, device="cuda")
    out.append(F.scaled_dot_product_attention(q, q, q))
    torch.cuda.synchronize()
    if not all(bool(torch.isfinite(t).all()) for t in out):
        raise DeviceCheckError()


class EncoderAt(enum.Enum):
    """Where a backend's image encoder is."""

    DEVICE = "device"  # on the GPU, ready to encode
    SYSTEM_MEMORY = "system memory"  # moved off it to make room


class _TorchSam:
    """What both models share: the device, the encoder's release, the grid's cleanup."""

    prompts = frozenset({Prompt.POINTS, Prompt.BOX, Prompt.MASK})

    def __init__(self, model, device):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self._encoder_at = EncoderAt.DEVICE

    @property
    def _on_cpu(self):
        return self.device.type == Device.CPU.value

    def provider(self):
        """PyTorch's, on the GPU; the CPU's after a GPU fault moved the model there."""
        return CPU_PROVIDER if self._on_cpu else TORCH_PROVIDER

    @property
    def batch(self):
        """Grid points per decode: GRID_BATCH, or fewer when less VRAM is free.

        A model picked by hand, or MobileSAM as the last fallback, can be
        on a GPU with too little room for a full batch; fewer at a time are slower,
        not out of memory. The CPU has no VRAM to share.
        """
        if self._on_cpu:
            return GRID_BATCH
        free, _ = torch.cuda.mem_get_info(self.device)
        fits = int(free * GRID_FREE_SHARE / MIB) // GRID_POINT_MIB
        return max(1, min(GRID_BATCH, fits))

    @property
    def encoder_loaded(self):
        return self._encoder_at is EncoderAt.DEVICE

    def release_encoder(self):
        """Move the encoder to system memory; the next encode brings it back.

        Kept in memory rather than dropped: moving it back is a copy, where
        ONNX Runtime's has to be loaded from disk again.
        """
        self.model.image_encoder.to("cpu")
        # SAM 2's position encodings cache their tensors in a dict, which
        # .to() doesn't move: 85 MiB that would stay on the GPU.
        for module in self.model.image_encoder.modules():
            if isinstance(module, PositionEmbeddingSine):
                module.cache.clear()
        self._encoder_at = EncoderAt.SYSTEM_MEMORY
        torch.cuda.empty_cache()

    def _encoder_back(self):
        if self._encoder_at is EncoderAt.SYSTEM_MEMORY:
            self.model.image_encoder.to(self.device)
            self._encoder_at = EncoderAt.DEVICE

    def after_grid(self):
        """Hand the batched grid's scratch memory back to the GPU's other users."""
        torch.cuda.empty_cache()

    @staticmethod
    def _finite(*tensors):
        if not all(bool(torch.isfinite(t).all()) for t in tensors):
            # A broken GPU kernel shows up as NaN, not an error.
            raise ComputeError(f"encoder produced NaN on {TORCH_PROVIDER}")

    def _tensor(self, array, dtype=torch.float32):
        return torch.from_numpy(np.ascontiguousarray(array)).to(self.device, dtype)


class TorchSam2(_TorchSam):
    """SAM 2.1 on PyTorch: sam2_image.Sam2Image."""

    def __init__(self, model, device="cuda"):
        super().__init__(model, device)
        self._features = None

    @torch.inference_mode()
    def encode(self, image, size):
        self._encoder_back()
        features = self.model.encode(self._tensor(image))
        self._finite(*features)
        self._features = features

    @torch.inference_mode()
    def decode(self, coords, labels, prior=None):
        mask_input = None if prior is None else self._tensor(prior)
        logits, scores = self.model.decode(
            self._features, self._tensor(coords), self._tensor(labels, torch.int32), mask_input
        )
        return logits.float().cpu().numpy(), scores.float().cpu().numpy()


class TorchMobileSam(_TorchSam):
    """MobileSAM on PyTorch: mobilesam.MobileSam."""

    def __init__(self, model, device="cuda"):
        super().__init__(model, device)
        self._embedding = None

    @torch.inference_mode()
    def encode(self, image, size):
        self._encoder_back()
        hwc = self._tensor(image)
        embedding = self.model.encode(hwc.permute(2, 0, 1)[None])
        self._finite(embedding)
        self._embedding = embedding

    @torch.inference_mode()
    def decode(self, coords, labels, prior=None):
        # SamSession sends a box as two corner points (labels 2 and 3), as SAM
        # 2's prompt encoder takes it; SAM's takes it apart, through boxes=,
        # which also tells it not to pad. Every prompt of a batch has the
        # same layout, so the first one's labels split them all.
        layout = labels[0]
        corners = (layout == LABEL_BOX_TOP_LEFT) | (layout == LABEL_BOX_BOTTOM_RIGHT)
        box = None
        if corners.any():
            top_left = coords[:, layout == LABEL_BOX_TOP_LEFT][:, 0]
            bottom_right = coords[:, layout == LABEL_BOX_BOTTOM_RIGHT][:, 0]
            box = self._tensor(np.concatenate([top_left, bottom_right], axis=1))
        clicks = ~corners
        mask_input = None if prior is None else self._tensor(prior)
        logits, scores = self.model.decode(
            self._embedding,
            self._tensor(coords[:, clicks]),
            self._tensor(labels[:, clicks]),
            box=box,
            mask_input=mask_input,
        )
        return logits.float().cpu().numpy(), scores.float().cpu().numpy()


def load(rung, checkpoint, device=Device.GPU.value):
    """The backend for SAM's `rung`, its weights from `checkpoint`, on `device` (torch's name)."""
    if rung == "mobile":
        return TorchMobileSam(mobilesam.load(checkpoint), device)
    return TorchSam2(sam2_image.load(rung, checkpoint), device)
