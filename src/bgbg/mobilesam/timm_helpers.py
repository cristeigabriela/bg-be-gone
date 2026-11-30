# The three helpers MobileSAM's TinyViT takes from timm (pytorch-image-models,
# github.com/huggingface/pytorch-image-models, Apache-2.0, Copyright 2019 Ross
# Wightman), so the PyTorch engine needs no timm and the packages it pulls in.
#
# - DropPath and drop_path: timm 1.0.31's timm/layers/drop.py. Stochastic
#   depth, which only acts while training: at inference it returns its input.
# - to_2tuple: timm/layers/helpers.py, for the one int TinyViT passes it.
# - trunc_normal_: PyTorch's own torch.nn.init.trunc_normal_, which timm's
#   came from. It only sets initial weights, which the checkpoint replaces.
from torch import nn

trunc_normal_ = nn.init.trunc_normal_


def to_2tuple(x):
    """An int as an (x, x) pair; a pair as it is."""
    return tuple(x) if isinstance(x, (tuple, list)) else (x, x)


def drop_path(x, drop_prob: float = 0.0, training: bool = False, scale_by_keep: bool = True):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""

    def __init__(self, drop_prob: float = 0.0, scale_by_keep: bool = True):
        super().__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)

    def extra_repr(self):
        return f"drop_prob={round(self.drop_prob, 3):0.3f}"


__all__ = ["DropPath", "drop_path", "to_2tuple", "trunc_normal_"]
