"""SAM 2.1's image path: the encoder, prompt encoder and mask decoder, built from
Meta's vendored modules (github.com/facebookresearch/sam2 at 2b90b9f,
Apache-2.0, see LICENSE).

This module is bg-be-gone's own. It stands in for Meta's hydra configs and
SAM2Base, whose video parts (memory attention, the memory encoder, object
pointers) a photo never uses. engines/torch_sam.py runs it.

What it keeps from upstream, so the masks match Meta's and the ONNX exports':

- The four configs' encoder settings (sam2/configs/sam2.1/sam2.1_hiera_*.yaml),
  as plain arguments.
- SAM2Base._build_sam_heads' prompt encoder and mask decoder, with the
  decoder arguments build_sam2 adds by default.
- SAM2Base.forward_image and _prepare_backbone_features' steps for one image,
  and SAM2ImagePredictor._predict's call into the heads, its logits clamped
  to +-32 as it returns them.
"""

import torch
from torch import nn

from .hieradet import Hiera
from .image_encoder import FpnNeck, ImageEncoder
from .mask_decoder import MaskDecoder
from .position_encoding import PositionEmbeddingSine
from .prompt_encoder import PromptEncoder
from .transformer import TwoWayTransformer

# Each rung's Hiera trunk, as its sam2.1_hiera_<x>.yaml sets it; what a config
# leaves out stays Hiera's default. The neck's channels are the trunk's, last
# stage first.
_TRUNKS = {
    "tiny": dict(
        embed_dim=96,
        num_heads=1,
        stages=(1, 2, 7, 2),
        global_att_blocks=(5, 7, 9),
        window_pos_embed_bkg_spatial_size=(7, 7),
    ),
    "small": dict(
        embed_dim=96,
        num_heads=1,
        stages=(1, 2, 11, 2),
        global_att_blocks=(7, 10, 13),
        window_pos_embed_bkg_spatial_size=(7, 7),
    ),
    "base_plus": dict(embed_dim=112, num_heads=2),
    "large": dict(
        embed_dim=144,
        num_heads=2,
        stages=(2, 6, 36, 4),
        global_att_blocks=(23, 33, 43),
        window_pos_embed_bkg_spatial_size=(7, 7),
        window_spec=(8, 4, 16, 8),
    ),
}
_CHANNELS = {
    "tiny": [768, 384, 192, 96],
    "small": [768, 384, 192, 96],
    "base_plus": [896, 448, 224, 112],
    "large": [1152, 576, 288, 144],
}
RUNGS = tuple(_TRUNKS)

_IMAGE_SIZE = 1024
_HIDDEN = 256  # the neck's d_model, SAM2Base's hidden_dim
_EMBED_SIDE = _IMAGE_SIZE // 16  # backbone stride 16: a 64x64 embedding

# The checkpoint's parts this model has; every other key belongs to the video
# path (memory_attention., memory_encoder., maskmem_*, obj_ptr_*, ...).
IMAGE_PATH = ("image_encoder.", "sam_prompt_encoder.", "sam_mask_decoder.", "no_mem_embed")


class Sam2Image(nn.Module):
    """SAM 2.1 for one photo at a time: encode it once, then decode prompts."""

    def __init__(self, rung):
        super().__init__()
        neck = FpnNeck(
            position_encoding=PositionEmbeddingSine(
                num_pos_feats=_HIDDEN, normalize=True, scale=None, temperature=10000
            ),
            d_model=_HIDDEN,
            backbone_channel_list=_CHANNELS[rung],
            fpn_top_down_levels=[2, 3],
            fpn_interp_model="nearest",
        )
        self.image_encoder = ImageEncoder(trunk=Hiera(**_TRUNKS[rung]), neck=neck, scalp=1)
        self.sam_prompt_encoder = PromptEncoder(
            embed_dim=_HIDDEN,
            image_embedding_size=(_EMBED_SIDE, _EMBED_SIDE),
            input_image_size=(_IMAGE_SIZE, _IMAGE_SIZE),
            mask_in_chans=16,
        )
        self.sam_mask_decoder = MaskDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(
                depth=2, embedding_dim=_HIDDEN, mlp_dim=2048, num_heads=8
            ),
            transformer_dim=_HIDDEN,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
            use_high_res_features=True,
            iou_prediction_use_sigmoid=True,
            pred_obj_scores=True,
            pred_obj_scores_mlp=True,
            use_multimask_token_for_obj_ptr=True,
            # What build_sam2(apply_postprocessing=True) adds. It acts only on
            # single-mask output, which this model never asks for.
            dynamic_multimask_via_stability=True,
            dynamic_multimask_stability_delta=0.05,
            dynamic_multimask_stability_thresh=0.98,
        )
        # What a frame with no memory adds to its embedding (SAM 2.1's configs
        # set directly_add_no_mem_embed).
        self.no_mem_embed = nn.Parameter(torch.zeros(1, 1, _HIDDEN))

    def encode(self, image):
        """A [1, 3, 1024, 1024] normalised image -> (embedding, high-res 0, high-res 1).

        Shapes: [1, 256, 64, 64], [1, 32, 256, 256] and [1, 64, 128, 128],
        the ONNX encoders' outputs.
        """
        fpn = self.image_encoder(image)["backbone_fpn"]
        high_0 = self.sam_mask_decoder.conv_s0(fpn[0])
        high_1 = self.sam_mask_decoder.conv_s1(fpn[1])
        # The flattened embedding plus no_mem_embed, back in [1, C, H, W]:
        # the same sum per channel.
        embed = fpn[2] + self.no_mem_embed.view(1, -1, 1, 1)
        return embed, high_0, high_1

    def decode(self, features, coords, labels, mask_input=None):
        """Prompts -> (logits [B, 3, 256, 256], scores [B, 3]).

        Args:
            features: encode()'s three tensors.
            coords: [B, P, 2] in the 1024 input's pixels; labels [B, P]. No
                padding: the prompt encoder appends its one, as for Meta's
                SAM2ImagePredictor, which passes a box as two of the points.
            mask_input: [B, 1, 256, 256] starting-mask logits, or None.
        """
        embed, high_0, high_1 = features
        sparse, dense = self.sam_prompt_encoder(
            points=(coords, labels), boxes=None, masks=mask_input
        )
        logits, scores, _, _ = self.sam_mask_decoder(
            image_embeddings=embed,
            image_pe=self.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=True,
            repeat_image=coords.shape[0] > 1,
            high_res_features=[high_0, high_1],
        )
        # As SAM2ImagePredictor returns them, and the ONNX exports' graphs do:
        # it matters when they come back as a starting mask, where -114 and
        # -32 are not the same prompt.
        return torch.clamp(logits, -32.0, 32.0), scores


def image_path_state(state):
    """A checkpoint's state dict cut to Sam2Image's parts: (kept, dropped key names)."""
    kept = {k: v for k, v in state.items() if k.startswith(IMAGE_PATH)}
    return kept, sorted(set(state) - set(kept))


def load(rung, checkpoint):
    """Sam2Image for `rung`, with Meta's weights from `checkpoint` (a .pt).

    Strict over the image path: a key it needs and doesn't find, or one it
    finds and doesn't have, is an error.
    """
    model = Sam2Image(rung)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    kept, _ = image_path_state(state)
    model.load_state_dict(kept, strict=True)
    return model.eval()
