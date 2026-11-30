"""MobileSAM's image path: the TinyViT encoder, SAM's prompt encoder and mask
decoder, built from the vendored modules (github.com/ChaoningZhang/MobileSAM at
f706ad9, Apache-2.0, see LICENSE).

This module is bg-be-gone's own. It stands in for MobileSAM's build_sam
(build_sam_vit_t) and Sam, whose batching and post-processing the app does
itself, and engines/torch_sam.py runs it.

The masks are the ONNX decoder's (sam_mask_decoder_single.onnx, exported by
MobileSAM's utils/onnx.py), so both engines answer a prompt alike: four masks
come out of the decoder and the export's rule picks one (see decode).
"""

import torch
from torch import nn
from torch.nn import functional as F

from .mask_decoder import MaskDecoder
from .prompt_encoder import PromptEncoder
from .tiny_vit_sam import TinyViT
from .transformer import TwoWayTransformer

_IMAGE_SIZE = 1024
_EMBED = 256
# Sam's pixel_mean and pixel_std (build_sam_vit_t), in 0-255.
_MEAN = (123.675, 116.28, 103.53)
_STD = (58.395, 57.12, 57.375)

# Every key of mobile_sam.pt belongs to the image path.
IMAGE_PATH = ("image_encoder.", "prompt_encoder.", "mask_decoder.")


class MobileSam(nn.Module):
    """MobileSAM for one photo at a time: encode it once, then decode prompts."""

    def __init__(self):
        super().__init__()
        side = _IMAGE_SIZE // 16
        # build_sam_vit_t's arguments.
        self.image_encoder = TinyViT(
            img_size=_IMAGE_SIZE,
            in_chans=3,
            num_classes=1000,
            embed_dims=[64, 128, 160, 320],
            depths=[2, 2, 6, 2],
            num_heads=[2, 4, 5, 10],
            window_sizes=[7, 7, 14, 7],
            mlp_ratio=4.0,
            drop_rate=0.0,
            drop_path_rate=0.0,
            use_checkpoint=False,
            mbconv_expand_ratio=4.0,
            local_conv_size=3,
            layer_lr_decay=0.8,
        )
        self.prompt_encoder = PromptEncoder(
            embed_dim=_EMBED,
            image_embedding_size=(side, side),
            input_image_size=(_IMAGE_SIZE, _IMAGE_SIZE),
            mask_in_chans=16,
        )
        self.mask_decoder = MaskDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(depth=2, embedding_dim=_EMBED, mlp_dim=2048, num_heads=8),
            transformer_dim=_EMBED,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
        )
        self.register_buffer("pixel_mean", torch.tensor(_MEAN).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(_STD).view(-1, 1, 1), False)

    def encode(self, image):
        """A [1, 3, h, w] 0-255 image, its longest side 1024 -> embedding [1, 256, 64, 64].

        Sam.preprocess's steps: normalise, then pad to 1024 at the bottom and
        right, as the ONNX encoder does inside.
        """
        x = (image - self.pixel_mean) / self.pixel_std
        h, w = x.shape[-2:]
        x = F.pad(x, (0, _IMAGE_SIZE - w, 0, _IMAGE_SIZE - h))
        return self.image_encoder(x)

    def decode(self, embedding, coords, labels, box=None, mask_input=None):
        """Prompts -> (logits [B, 1, 256, 256], scores [B, 1]).

        Args:
            embedding: encode()'s tensor.
            coords: [B, P, 2] clicks in the 1024 input's pixels, P may be 0;
                labels [B, P], 1 or 0. No padding: the prompt encoder pads
                clicks that come without a box, as Meta's SamPredictor has it.
            box: [B, 4] (x0, y0, x1, y1) in the same pixels, or None.
            mask_input: [B, 1, 256, 256] starting-mask logits, or None.
        """
        sparse, dense = self.prompt_encoder(points=(coords, labels), boxes=box, masks=mask_input)
        logits, scores = self.mask_decoder.predict_masks(
            image_embeddings=embedding,
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
        )
        # The ONNX export's single-mask rule (utils/onnx.py, select_masks): with
        # more than two prompt tokens, the one mask token made for many
        # prompts; with one or two, the likeliest of the three for one click.
        tokens = sparse.shape[1]
        reweight = torch.zeros_like(scores)
        reweight[:, 0] = 1000.0
        best = torch.argmax(scores + (tokens - 2.5) * reweight, dim=1)
        rows = torch.arange(logits.shape[0], device=logits.device)
        return logits[rows, best].unsqueeze(1), scores[rows, best].unsqueeze(1)


def load(checkpoint):
    """MobileSam with MobileSAM's weights from `checkpoint` (mobile_sam.pt), strictly."""
    model = MobileSam()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v for k, v in state.items() if k.startswith(IMAGE_PATH)}, strict=True)
    return model.eval()
