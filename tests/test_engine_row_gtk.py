"""The Engine row's subtitle keeps to one line, so its value never ellipsizes.

A subtitle wider than the row has room for wraps, and the row's value next to
it shrinks to "Autom…". Driven at 1460x845 and 1920x1032, the row fits "Automatic:
PyTorch on AMD (ROCm), because it's installed" on one line beside a whole
"Automatic": no subtitle may be wider than that one.

app.py's GTK stack measures them; without GTK 4 and libadwaita this skips.
"""

from __future__ import annotations

import dataclasses

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Adw", "1")
except ValueError:
    pytest.skip("GTK 4 or libadwaita is missing", allow_module_level=True)

from gi.repository import Adw, Gtk  # noqa: E402

from engines import TorchModel  # noqa: E402
from engines.describe import TORCH_AMD, EngineReport, TorchStart, engine_row_subtitle  # noqa: E402
from engines.selection import Engine  # noqa: E402

# Everything on PyTorch's GPU: the subtitle the driven window showed on one line.
FITS = EngineReport(Engine.AUTO, Engine.TORCH, "it's installed", TorchStart.READY, TORCH_AMD)
CHECK_FAILED = "no deform_conv2d kernels"


def width(text):
    """`text`'s width in pixels, in an action row's subtitle font."""
    Adw.init()
    label = Gtk.Label()
    label.add_css_class("subtitle")
    return label.create_pango_layout(text).get_pixel_size()[0]


@pytest.mark.parametrize(
    "report",
    [
        # A GPU fault moved Segment to the CPU.
        pytest.param(
            dataclasses.replace(FITS, gpu_failed=frozenset({TorchModel.SAM})), id="segment"
        ),
        # ...or BiRefNet.
        pytest.param(
            dataclasses.replace(FITS, gpu_failed=frozenset({TorchModel.BIREFNET})), id="birefnet"
        ),
        # ...or both.
        pytest.param(dataclasses.replace(FITS, gpu_failed=frozenset(TorchModel)), id="both"),
        # BiRefNet failed PyTorch's check, with its reason.
        pytest.param(
            dataclasses.replace(FITS, failed={TorchModel.BIREFNET: CHECK_FAILED}),
            id="birefnet-check",
        ),
        # Both at once: one on ONNX Runtime, the other on the CPU.
        pytest.param(
            dataclasses.replace(
                FITS,
                failed={TorchModel.BIREFNET: CHECK_FAILED},
                gpu_failed=frozenset({TorchModel.SAM}),
            ),
            id="check-and-fault",
        ),
    ],
)
def test_an_engine_subtitle_is_no_wider_than_the_one_that_fits(report):
    text = engine_row_subtitle(report)
    assert width(text) <= width(engine_row_subtitle(FITS)), (
        f"{text!r} would wrap, and the row's value ellipsize"
    )
