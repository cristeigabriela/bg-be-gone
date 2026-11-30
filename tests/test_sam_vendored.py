"""The vendored SAM models load every weight the image path needs from Meta's checkpoints.

Each checkpoint's keys and shapes are in testdata/sam-checkpoint-keys, so the
test needs PyTorch but no 1.5 GB of checkpoints. Skipped where PyTorch isn't
installed, as on the CI's ONNX Runtime worker.
"""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import mobilesam  # noqa: E402
import sam2_image  # noqa: E402

KEYS = Path(__file__).parent / "testdata" / "sam-checkpoint-keys"

# What SAM 2.1's checkpoints hold for video only: memory, object pointers,
# and the masks that feed the memory.
VIDEO_ONLY = {
    "memory_attention",
    "memory_encoder",
    "maskmem_tpos_enc",
    "no_mem_pos_enc",
    "no_obj_embed_spatial",
    "no_obj_ptr",
    "obj_ptr_proj",
    "obj_ptr_tpos_proj",
    "mask_downsample",
}


def checkpoint_shapes(rung):
    """{key: shape} of a checkpoint, from its testdata listing."""
    shapes = {}
    for line in (KEYS / f"{rung}.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        key, shape = line.split()
        shapes[key] = () if shape == "scalar" else tuple(int(n) for n in shape.split("x"))
    return shapes


def model_shapes(model):
    return {k: tuple(v.shape) for k, v in model.state_dict().items()}


@pytest.mark.parametrize("rung", ["tiny", "small", "base_plus", "large"])
def test_sam2_keeps_exactly_the_image_paths_weights(rung):
    kept, dropped = sam2_image.image_path_state(checkpoint_shapes(rung))
    assert kept == model_shapes(sam2_image.Sam2Image(rung)), (
        "every weight the image path builds is in the checkpoint, with its shape, and no other"
    )
    assert {k.split(".")[0] for k in dropped} <= VIDEO_ONLY, (
        "what the filter drops is the video path's alone"
    )


def test_mobilesam_keeps_every_weight_of_its_checkpoint():
    shapes = checkpoint_shapes("mobile")
    kept = {k: v for k, v in shapes.items() if k.startswith(mobilesam.IMAGE_PATH)}
    assert kept == shapes, "MobileSAM's checkpoint is all image path"
    assert kept == model_shapes(mobilesam.MobileSam()), "and the model builds every one of them"
