# Copyright 2023 HUST-VL and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified for bg-be-gone: transformers' modeling_vitmatte.py and
# modeling_vitdet.py (transformers 5.24.1), cut to inference. The
# PreTrainedModel machinery, outputs, attentions, dropout and drop path are
# gone; the module names stay, so Hugging Face's checkpoints load as they are.
"""ViTMatte: a plain ViT (ViTDet) backbone and its detail capture decoder."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    """The parts of a checkpoint's config.json that shape the network.

    Every hustvl ViTMatte checkpoint shares the rest: 12 layers of patch 16,
    pretrained at 224 and fine-tuned at 512, windows of 14 in layers 0, 1, 3,
    4, 6, 7, 9 and 10, and a residual block after layers 2, 5, 8 and 11.
    """

    hidden_size: int
    num_attention_heads: int
    num_hidden_layers: int = 12
    mlp_ratio: int = 4
    patch_size: int = 16
    pretrain_image_size: int = 224
    image_size: int = 512
    num_channels: int = 4
    window_size: int = 14
    window_block_indices: tuple[int, ...] = (0, 1, 3, 4, 6, 7, 9, 10)
    residual_block_indices: tuple[int, ...] = (2, 5, 8, 11)
    layer_norm_eps: float = 1e-6
    batch_norm_eps: float = 1e-5
    convstream_hidden_sizes: tuple[int, ...] = (48, 96, 192)
    fusion_hidden_sizes: tuple[int, ...] = (256, 128, 64, 32)


SMALL = Config(hidden_size=384, num_attention_heads=6)
BASE = Config(hidden_size=768, num_attention_heads=12)


class VitDetEmbeddings(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        patches = (config.pretrain_image_size // config.patch_size) ** 2
        # One more for the class token pretraining had, which is dropped.
        self.position_embeddings = nn.Parameter(torch.zeros(1, patches + 1, config.hidden_size))
        self.projection = nn.Conv2d(
            config.num_channels,
            config.hidden_size,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )

    def _positions(self, height: int, width: int) -> torch.Tensor:
        """The pretraining's square grid of absolute positions, resized to (height, width)."""
        grid = self.position_embeddings[:, 1:]
        size = int(math.sqrt(grid.shape[1]))
        if (size, size) == (height, width):
            return grid.reshape(1, height, width, -1)
        resized = F.interpolate(
            grid.reshape(1, size, size, -1).permute(0, 3, 1, 2),
            size=(height, width),
            mode="bicubic",
            align_corners=False,
        )
        return resized.permute(0, 2, 3, 1)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        embeddings = self.projection(pixel_values).permute(0, 2, 3, 1)
        embeddings = embeddings + self._positions(embeddings.shape[1], embeddings.shape[2])
        return embeddings.permute(0, 3, 1, 2)


def _relative(q_size: int, k_size: int, rel_pos: torch.Tensor) -> torch.Tensor:
    """The relative position embeddings for every (query, key) pair along one axis."""
    max_rel_dist = int(2 * max(q_size, k_size) - 1)
    if rel_pos.shape[0] != max_rel_dist:
        resized = F.interpolate(
            rel_pos.reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1),
            size=max_rel_dist,
            mode="linear",
        )
        rel_pos = resized.reshape(-1, max_rel_dist).permute(1, 0)
    q_coords = torch.arange(q_size)[:, None] * max(k_size / q_size, 1.0)
    k_coords = torch.arange(k_size)[None, :] * max(q_size / k_size, 1.0)
    relative_coords = (q_coords - k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)
    return rel_pos[relative_coords.long()]


class VitDetAttention(nn.Module):
    """Multi-head attention with decomposed relative positions (MViTv2's)."""

    def __init__(self, config: Config, input_size: tuple[int, int]) -> None:
        super().__init__()
        dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        head_dim = dim // self.num_heads
        self.scale = head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.rel_pos_h = nn.Parameter(torch.zeros(2 * input_size[0] - 1, head_dim))
        self.rel_pos_w = nn.Parameter(torch.zeros(2 * input_size[1] - 1, head_dim))

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        batch, height, width, _ = hidden_state.shape
        qkv = self.qkv(hidden_state).reshape(batch, height * width, 3, self.num_heads, -1)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        queries, keys, values = qkv.reshape(3, batch * self.num_heads, height * width, -1).unbind(0)
        scores = (queries * self.scale) @ keys.transpose(-2, -1)
        along_h = _relative(height, height, self.rel_pos_h)
        along_w = _relative(width, width, self.rel_pos_w)
        r_q = queries.reshape(queries.shape[0], height, width, queries.shape[-1])
        rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, along_h)
        rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, along_w)
        scores = (
            scores.view(-1, height, width, height, width)
            + rel_h[:, :, :, :, None]
            + rel_w[:, :, :, None, :]
        ).view(-1, height * width, height * width)
        out = scores.softmax(dim=-1) @ values
        out = out.view(batch, self.num_heads, height, width, -1).permute(0, 2, 3, 1, 4)
        return self.proj(out.reshape(batch, height, width, -1))


class VitDetLayerNorm(nn.Module):
    """LayerNorm over the channels of a (batch, channels, height, width) tensor."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class VitDetResBottleneckBlock(nn.Module):
    """1x1, 3x3, 1x1 convolutions, with the input added back."""

    def __init__(self, channels: int, bottleneck: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, bottleneck, 1, bias=False)
        self.norm1 = VitDetLayerNorm(bottleneck)
        self.act1 = nn.GELU()
        self.conv2 = nn.Conv2d(bottleneck, bottleneck, 3, padding=1, bias=False)
        self.norm2 = VitDetLayerNorm(bottleneck)
        self.act2 = nn.GELU()
        self.conv3 = nn.Conv2d(bottleneck, channels, 1, bias=False)
        self.norm3 = VitDetLayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for layer in self.children():
            out = layer(out)
        return x + out


class VitDetMlp(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def _windows(x: torch.Tensor, size: int) -> tuple[torch.Tensor, tuple[int, int]]:
    """``x`` padded to whole windows of ``size``, one window a batch item."""
    batch, height, width, channels = x.shape
    pad_h, pad_w = (-height) % size, (-width) % size
    x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    padded = height + pad_h, width + pad_w
    x = x.view(batch, padded[0] // size, size, padded[1] // size, size, channels)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, size, size, channels), padded


def _unwindows(
    windows: torch.Tensor, size: int, padded: tuple[int, int], height: int, width: int
) -> torch.Tensor:
    """_windows undone, its padding cut off."""
    n_h, n_w = padded[0] // size, padded[1] // size
    batch = windows.shape[0] // (n_h * n_w)
    x = windows.view(batch, n_h, n_w, size, size, -1).permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.view(batch, padded[0], padded[1], -1)[:, :height, :width, :].contiguous()


class VitDetLayer(nn.Module):
    def __init__(
        self, config: Config, window_size: int, residual: VitDetResBottleneckBlock | None
    ) -> None:
        super().__init__()
        dim = config.hidden_size
        grid = config.image_size // config.patch_size
        self.norm1 = nn.LayerNorm(dim, eps=config.layer_norm_eps)
        side = window_size or grid
        self.attention = VitDetAttention(config, (side, side))
        self.norm2 = nn.LayerNorm(dim, eps=config.layer_norm_eps)
        self.mlp = VitDetMlp(dim, dim * config.mlp_ratio)
        self.window_size = window_size
        self.residual = residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        shortcut = x
        x = self.norm1(x)
        if self.window_size:
            height, width = x.shape[1], x.shape[2]
            x, padded = _windows(x, self.window_size)
            x = _unwindows(self.attention(x), self.window_size, padded, height, width)
        else:
            x = self.attention(x)
        x = shortcut + x
        x = (x + self.mlp(self.norm2(x))).permute(0, 3, 1, 2)
        return self.residual(x) if self.residual is not None else x


def _residual(config: Config) -> VitDetResBottleneckBlock:
    """The bottleneck block some layers end with: half the channels inside."""
    return VitDetResBottleneckBlock(config.hidden_size, config.hidden_size // 2)


class VitDetEncoder(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.layer = nn.ModuleList(
            VitDetLayer(
                config,
                config.window_size if i in config.window_block_indices else 0,
                _residual(config) if i in config.residual_block_indices else None,
            )
            for i in range(config.num_hidden_layers)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layer:
            x = layer(x)
        return x


class VitDetBackbone(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.embeddings = VitDetEmbeddings(config)
        self.encoder = VitDetEncoder(config)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """The last layer's features: ViTMatte's only out_feature (stage12)."""
        return self.encoder(self.embeddings(pixel_values))


class VitMatteBasicConv3x3(nn.Module):
    def __init__(
        self, config: Config, in_channels: int, out_channels: int, stride: int = 2
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.batch_norm = nn.BatchNorm2d(out_channels, eps=config.batch_norm_eps)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.batch_norm(self.conv(x)))


class VitMatteConvStream(nn.Module):
    """Detail features at 1/2, 1/4 and 1/8 scale, with the input itself at full scale."""

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.conv_chans = [config.num_channels, *config.convstream_hidden_sizes]
        self.convs = nn.ModuleList(
            VitMatteBasicConv3x3(config, self.conv_chans[i], self.conv_chans[i + 1])
            for i in range(len(self.conv_chans) - 1)
        )

    def forward(self, pixel_values: torch.Tensor) -> list[torch.Tensor]:
        maps = [pixel_values]
        for conv in self.convs:
            maps.append(conv(maps[-1]))
        return maps


class VitMatteFusionBlock(nn.Module):
    def __init__(self, config: Config, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = VitMatteBasicConv3x3(config, in_channels, out_channels, stride=1)

    def forward(self, features: torch.Tensor, detail: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(features, scale_factor=2, mode="bilinear", align_corners=False)
        return self.conv(torch.cat([detail, up], dim=1))


class VitMatteHead(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        mid = 16
        self.matting_convs = nn.Sequential(
            nn.Conv2d(config.fusion_hidden_sizes[-1], mid, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(mid),
            nn.ReLU(True),
            nn.Conv2d(mid, 1, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.matting_convs(x)


class VitMatteDetailCaptureModule(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.convstream = VitMatteConvStream(config)
        chans = self.convstream.conv_chans
        fusion = [config.hidden_size, *config.fusion_hidden_sizes]
        self.fusion_blocks = nn.ModuleList(
            VitMatteFusionBlock(config, fusion[i] + chans[-(i + 1)], fusion[i + 1])
            for i in range(len(fusion) - 1)
        )
        self.matting_head = VitMatteHead(config)

    def forward(self, features: torch.Tensor, pixel_values: torch.Tensor) -> torch.Tensor:
        detail = self.convstream(pixel_values)
        for i, block in enumerate(self.fusion_blocks):
            features = block(features, detail[len(self.fusion_blocks) - i - 1])
        return torch.sigmoid(self.matting_head(features))


class VitMatte(nn.Module):
    """ViTMatte for image matting: (batch, 4, H, W) in, alpha (batch, 1, H, W) out.

    The input is the picture normalized to -1..1 (mean and std 0.5) and the
    trimap in 0..1, padded to a multiple of 32 (see engines/torch_vitmatte.py).
    """

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.backbone = VitDetBackbone(config)
        self.decoder = VitMatteDetailCaptureModule(config)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.backbone(pixel_values), pixel_values)
