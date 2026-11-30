"""Which DXGI adapters count as a GPU: a software renderer never does."""

from types import SimpleNamespace

import pytest

winvram = pytest.importorskip("plat.winvram")


@pytest.mark.parametrize(
    "flags, vendor, device, expected",
    [
        # WARP as a desktop lists it: flagged DXGI_ADAPTER_FLAG_SOFTWARE.
        (winvram._DXGI_ADAPTER_FLAG_SOFTWARE, 0x1414, 0x008C, True),
        # WARP as a hosted CI runner's VM lists it: no flag, known by its ids.
        (0, 0x1414, 0x008C, True),
        # A real GPU: an RX 6750 XT.
        (0, 0x1002, 0x73DF, False),
    ],
    ids=["flagged warp", "unflagged warp", "a real gpu"],
)
def test_a_software_renderer_is_no_gpu(flags, vendor, device, expected):
    desc = SimpleNamespace(Flags=flags, VendorId=vendor, DeviceId=device)
    assert winvram._is_software(desc) is expected, (
        "the main adapter, and so DirectML and the VRAM probe, is never WARP"
    )
