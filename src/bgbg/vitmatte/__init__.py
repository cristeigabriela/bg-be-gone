"""ViTMatte's model code, vendored from Hugging Face transformers 5.24.1
(Apache-2.0, see LICENSE), cut to inference. engines/torch_vitmatte.py runs it.

The weights are hustvl's on the Hugging Face Hub, in transformers' layout, so
they load into ``VitMatte`` as they are: a model.safetensors, read here
without the safetensors package, or a pytorch_model.bin.
"""

from __future__ import annotations

import json
import struct

import torch

from .model import BASE, SMALL, Config, VitMatte

__all__ = ["BASE", "SMALL", "Config", "VitMatte", "load", "read_safetensors"]

# safetensors' dtype names -> torch's, for the dtypes these checkpoints use.
_DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "I64": torch.int64}


class WeightsFormatError(ValueError):
    def __init__(self, path: str, reason: str) -> None:
        super().__init__(f"{path} isn't a ViTMatte checkpoint: {reason}")
        self.path = path
        self.reason = reason


def read_safetensors(path: str) -> dict[str, torch.Tensor]:
    """Every tensor in a .safetensors file: an 8-byte header length, a JSON header, the data.

    Raises:
        WeightsFormatError: the header can't be read, or names a dtype not handled here.
    """
    with open(path, "rb") as f:
        raw = f.read()
    try:
        (length,) = struct.unpack_from("<Q", raw)
        header = json.loads(raw[8 : 8 + length])
    except (struct.error, ValueError) as err:
        raise WeightsFormatError(path, str(err)) from err
    data = memoryview(raw)[8 + length :]
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype = _DTYPES.get(info["dtype"])
        if dtype is None:
            raise WeightsFormatError(path, f"{name} is {info['dtype']}")
        start, end = info["data_offsets"]
        flat = (
            torch.frombuffer(bytearray(data[start:end]), dtype=dtype)
            if end > start
            else torch.empty(0, dtype=dtype)
        )
        tensors[name] = flat.reshape(info["shape"])
    return tensors


def load(path: str, config: Config) -> VitMatte:
    """A ViTMatte with ``config``'s shape and the weights in ``path``, on the CPU, in eval mode.

    Raises:
        WeightsFormatError: the file isn't a checkpoint for this shape.
    """
    if path.endswith(".safetensors"):
        state = read_safetensors(path)
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    net = VitMatte(config)
    try:
        net.load_state_dict(state, strict=True)
    except RuntimeError as err:
        raise WeightsFormatError(path, str(err)) from err
    return net.eval()
