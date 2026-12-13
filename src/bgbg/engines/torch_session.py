"""The parts of the PyTorch engine that need torch (see engines/torch_birefnet.py).

``TorchSession`` mimics a rembg session: ``rembg.remove(img, session=...)``
calls ``predict(img)`` and gets a list with one 'L' mask.
"""

import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.overrides import TorchFunctionMode
from torchvision.ops import deform_conv2d

from birefnet import BiRefNet
from engines import Precision
from engines.torch_birefnet import NonFiniteMaskError, TorchEngineError

# rembg's BiRefNet preprocessing: ImageNet mean/std at 1024x1024.
_SIZE = (1024, 1024)
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)
_DTYPES = {Precision.HALF: torch.float16, Precision.FULL: torch.float32}


class HalfCheckError(TorchEngineError, RuntimeError):
    """BiRefNet's kinds of op came out NaN or infinite in fp16 on the GPU."""

    def __init__(self):
        super().__init__("BiRefNet's ops computed non-finite values in fp16")


def check_device():
    """Run torchvision's deformable convolution once on the GPU.

    BiRefNet's decoder depends on it, and a torchvision built without the
    device's kernels only fails when the op runs, not when it is imported.
    """
    x = torch.zeros(1, 1, 3, 3, device="cuda")
    weight = torch.zeros(1, 1, 3, 3, device="cuda")
    offset = torch.zeros(1, 18, 1, 1, device="cuda")
    deform_conv2d(x, offset, weight)
    torch.cuda.synchronize()


def check_half():
    """Run BiRefNet's kinds of op once in fp16 on the GPU, on random inputs.

    After check_device, whose zeros can't overflow or go NaN. Here noise goes
    through the deformable convolution, a convolution, layer and batch norm,
    attention, GELU and the bilinear resize.
    """
    half = {"device": "cuda", "dtype": torch.float16}
    x = torch.randn(1, 8, 16, 16, **half)
    offset = torch.randn(1, 18, 16, 16, **half)
    out = [
        deform_conv2d(x, offset, torch.randn(8, 8, 3, 3, **half), padding=1),
        F.conv2d(x, torch.randn(8, 8, 3, 3, **half), padding=1),
        F.layer_norm(x.permute(0, 2, 3, 1), (8,)),
        F.batch_norm(x, torch.zeros(8, **half), torch.ones(8, **half)),
        F.gelu(x),
        F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=True),
    ]
    q = torch.randn(1, 2, 64, 16, **half)
    out.append(F.scaled_dot_product_attention(q, q, q))
    torch.cuda.synchronize()
    if not all(bool(torch.isfinite(t).all()) for t in out):
        raise HalfCheckError()


# What a training wrapper puts before each key of the net it wraps:
# torch.compile's, and DataParallel's or DistributedDataParallel's.
# BiRefNet's utils.check_state_dict strips the first; ToonOut's checkpoint
# carries both, as "module._orig_mod.".
_WRAPPER_PREFIXES = ("_orig_mod.", "module.")


def unwrapped_key(key: str) -> str:
    """A checkpoint's key as the bare net names it, with every wrapper's prefix stripped."""
    while True:
        prefix = next((p for p in _WRAPPER_PREFIXES if key.startswith(p)), None)
        if prefix is None:
            return key
        key = key[len(prefix) :]


class _SwinSchedule(TorchFunctionMode):
    """Swin reads its drop rates as Python numbers while building the layers.

    Only that short schedule needs storage before the checkpoint is assigned.
    Keep the override local to this thread and leave upstream Swin untouched.
    """

    def __torch_function__(self, func, types, args=(), kwargs=None):
        options = kwargs or {}
        if func is torch.linspace:
            options = {**options, "device": "cpu"}
        return func(*args, **options)


def _weights(checkpoint, **options):
    sd = torch.load(checkpoint, map_location="cpu", weights_only=True, **options)
    return {unwrapped_key(k): v for k, v in sd.items()}


def _fast_net(checkpoint, backbone, device):
    # Build just the shapes. The checkpoint supplies the tensors without a
    # second copy or a round of random initialization.
    with torch.device("meta"), _SwinSchedule():
        net = BiRefNet(bb=backbone)
    # A CPU session keeps the tensors. Don't keep the file mapped on Windows.
    weights = _weights(checkpoint, mmap=device.type == "cuda")
    net.load_state_dict(weights, strict=True, assign=True)
    return net


def _load_net(checkpoint, backbone, device):
    """Stay on PyTorch if this build or checkpoint can't use the fast loader."""
    try:
        net = _fast_net(checkpoint, backbone, device)
    except torch.OutOfMemoryError:
        raise
    except (RuntimeError, TypeError) as err:
        # PyTorch has no separate exception for these features. Don't retry
        # invalid weights or the transfer to the GPU that follows this load.
        reason = str(err)
        message = reason.lower()
        features = ("meta tensor", "meta device", "device meta", "mmap", "create a map", "'assign'")
        if not any(feature in message for feature in features):
            raise
    else:
        # A buffer built by the layer but not saved in the checkpoint still
        # needs real storage before the model can move to the GPU.
        if not any(buffer.is_meta for buffer in net.buffers()):
            return net
        del net
        reason = "a buffer needs initialization outside the checkpoint"

    # Leave the exception handler first so its traceback doesn't hold the tensors.
    print(f"BiRefNet: using the original PyTorch loader: {reason}", file=sys.stderr)
    net = BiRefNet(bb=backbone)
    net.load_state_dict(_weights(checkpoint), strict=True)
    return net


class TorchSession:
    """A rembg-compatible session running one BiRefNet model in PyTorch."""

    def __init__(self, model, checkpoint, backbone, device="cuda", precision=Precision.FULL):
        self.model_name = model
        self.device = torch.device(device)
        self.precision = precision
        self.dtype = _DTYPES[precision]
        net = _load_net(checkpoint, backbone, self.device)
        self.net = net.eval().to(self.device, self.dtype)
        self._mean = torch.tensor(_MEAN, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(_STD, device=self.device).view(1, 3, 1, 1)

    def providers(self):
        return ["TorchROCm" if torch.version.hip else "TorchCUDA"]

    @torch.inference_mode()
    def predict(self, img, *args, **kwargs):
        # Same steps as rembg's BaseSession.normalize + BiRefNetSessionGeneral
        # .predict, in float32 on the device instead of float64 on the CPU.
        small = img.convert("RGB").resize(_SIZE, Image.Resampling.LANCZOS)
        x = torch.from_numpy(np.asarray(small)).to(self.device)
        x = x.permute(2, 0, 1).unsqueeze(0).float()
        x = x / torch.clamp(x.max(), min=1e-6)
        x = ((x - self._mean) / self._std).to(self.dtype)
        logits = self.net(x)[-1].float()
        # On the logits, not the mask: the sigmoid turns an fp16 overflow's
        # +-inf into a plausible 0 or 1. The worker redoes a non-finite one.
        if not torch.isfinite(logits).all():
            raise NonFiniteMaskError(self.model_name, self.device, self.precision)
        pred = torch.sigmoid(logits)[0, 0]
        lo, hi = pred.min(), pred.max()
        # A perfectly flat prediction has no range to stretch; keep its level.
        pred = (pred - lo) / (hi - lo) if hi > lo else torch.clamp(pred, 0, 1)
        mask = Image.fromarray((pred.cpu().numpy() * 255).astype("uint8"), mode="L")
        return [mask.resize(img.size, Image.Resampling.LANCZOS)]
