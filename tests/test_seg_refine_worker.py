"""seg_refine, seg_matte and SAM's encoder making room on the GPU, in the worker.

Runs testdata/standin_seg_worker.py: the worker with a stand-in SAM whose
masks are its box and clicks, and u2netp standing in for a big model, on a
CPU that plays the GPU.
"""
import enum
import os
import sys

import pytest

from workerpipe import TESTDATA, WORKER

LAUNCHER = TESTDATA / "standin_seg_worker.py"
IMAGE = TESTDATA / "subject.png"         # 256x256
BOX = [64, 64, 192, 192]


@pytest.fixture
def start(start_worker, tmp_path):
    """Start the stand-in worker with `env` added, and load subject.png into it."""
    def started(**env):
        w = start_worker({**os.environ, **env},
                         command=[sys.executable, str(LAUNCHER), str(WORKER.parent)])
        reply, _ = w.ask({"op": "seg_load", "input": str(IMAGE), "maskdir": str(tmp_path)},
                         until={"seg_ready", "error"})
        assert reply["type"] == "seg_ready", reply.get("message")
        w.loaded = reply
        return w
    return started


def probe(w):
    return w.ask({"op": "probe"}, until={"probe"})[0]


def test_the_next_image_loads_a_released_encoder_again(start, tmp_path):
    """Short of VRAM, Single's model took the encoder's place; the next image needs it."""
    w = start(BGBG_TEST_FREE_MIB="1000")
    w.ask({"op": "single", "model": "u2netp", "input": str(IMAGE),
           "output": str(tmp_path / "single.png")}, until={"done_single", "error"})
    assert probe(w)["encoder_loaded"] is False, "the encoder made room"
    reply, _ = w.ask({"op": "seg_load", "input": str(IMAGE), "maskdir": str(tmp_path)},
                     until={"seg_ready", "error"})
    assert reply["type"] == "seg_ready", reply.get("message")
    seen = probe(w)
    assert seen["picks"] == 1, "the same model is kept for the next image"
    assert (seen["encoder_loads"], seen["encoder_runs"]) == (2, 2), \
        "its encoder loaded once more, and encoded the new image"


class Encoder(enum.Enum):
    """What SAM's encoder should do when another model loads."""

    KEPT = "kept"
    RELEASED = "released"


@pytest.mark.parametrize("free, encoder", [
    # 1 GB free, the model needs 5 GB: the encoder makes room.
    pytest.param("1000", Encoder.RELEASED, id="short"),
    # 10 GB free: both fit, and the encoder stays for the next image.
    pytest.param("10000", Encoder.KEPT, id="room"),
])
def test_a_smaller_model_lets_go_of_sams_encoder_only_when_vram_is_short(
        start, tmp_path, free, encoder):
    w = start(BGBG_TEST_U2NETP_FAMILY="u2net", BGBG_TEST_FREE_MIB=free)
    w.ask({"op": "single", "model": "u2netp", "input": str(IMAGE),
           "output": str(tmp_path / "single.png")}, until={"done_single", "error"})
    loaded = probe(w)["encoder_loaded"]
    assert (Encoder.KEPT if loaded else Encoder.RELEASED) is encoder
