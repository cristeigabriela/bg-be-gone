"""Which AMD GPU's target the Linux worker checks ROCm's device code against."""

from pathlib import Path

import pytest

from plat import linux

KFD = Path(__file__).parent.parent / "packaging" / "testdata" / "kfd"


@pytest.mark.parametrize(
    "fixture, visible, gfx",
    [
        # One Radeon: that one.
        pytest.param("rx6750", None, "gfx1031", id="one-radeon"),
        # An APU and a Radeon, nothing named: the Radeon, with 20 times the SIMDs.
        pytest.param("apu-and-rx6750", None, "gfx1031", id="apu-and-radeon"),
        # install.sh's gpu.env names GPU 1 of the two: the Radeon.
        pytest.param("apu-and-rx6750", "1", "gfx1031", id="named-radeon"),
        # Someone names the APU on purpose: the APU, though it's the smaller one.
        pytest.param("apu-and-rx6750", "0", "gfx1036", id="named-apu"),
        # The APU alone.
        pytest.param("apu-only", None, "gfx1036", id="apu-only"),
        # Node 10 sorts before node 2 by name; ROCm's GPU 0 is still node 2's.
        pytest.param("numbered-past-nine", "0", "gfx1036", id="node-ten-after-two"),
        # ROCm's UUID form names a GPU by its unique_id.
        pytest.param("numbered-past-nine", "GPU-88850ebe7d6f02ff", "gfx1031", id="named-by-uuid"),
        # A list: its first GPU is the one that runs.
        pytest.param("apu-and-rx6750", "0,1", "gfx1036", id="list-first"),
        # An index past the GPUs there are: no target, so nothing is assumed.
        pytest.param("apu-and-rx6750", "5", None, id="index-past-the-end"),
    ],
)
def test_the_gpu_rocm_runs_on_is_the_one_checked(fixture, visible, gfx):
    environ = {} if visible is None else {"ROCR_VISIBLE_DEVICES": visible}
    assert linux._gfx_arch(str(KFD / fixture / "nodes"), environ) == gfx


def test_no_amdkfd_means_no_target(tmp_path):
    assert linux._gfx_arch(str(tmp_path / "no-nodes"), {}) is None
