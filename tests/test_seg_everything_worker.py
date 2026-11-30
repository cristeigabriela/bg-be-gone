"""Find all's grid in the worker: how many points Auto asks of each device.

The stand-in SAM can't decode a full-size grid, so each test reads the grid's
size from the scan's first progress report and cancels the scan there.
"""
from __future__ import annotations

import enum
import os
import sys

import pytest

from workerpipe import TESTDATA, WORKER

LAUNCHER = TESTDATA / "standin_seg_worker.py"
SUBJECT = TESTDATA / "subject.png"


class Device(enum.Enum):
    CPU = "cpu"
    GPU = "gpu"


def scanned_points(start_worker, tmp_path, device: Device, request: dict) -> int:
    """Start a scan on `device`; return the point count of its first progress report."""
    w = start_worker({**os.environ, "BGBG_TEST_DEVICE": device.value},
                     command=[sys.executable, str(LAUNCHER), str(WORKER.parent)])
    reply, _ = w.ask({"op": "seg_load", "input": str(SUBJECT), "maskdir": str(tmp_path / "masks")},
                     until={"seg_ready", "error"})
    assert reply["type"] == "seg_ready", reply.get("message")
    scan = w.send({"op": "seg_everything", **request})
    while True:
        reply = w.next_reply()
        assert reply["type"] != "error", reply.get("message")
        if reply["type"] == "seg_progress" and reply.get("phase") == "points":
            w.write({"op": "cancel", "id": scan})
            return reply["total"]


@pytest.mark.parametrize("device, points", [
    # The GPU takes Meta's 32 per side.
    pytest.param(Device.GPU, 32 * 32, id="gpu-32-per-side"),
    # The CPU takes 16: 32 decodes four times the points, about 80-90 s a photo.
    pytest.param(Device.CPU, 16 * 16, id="cpu-16-per-side"),
])
def test_auto_scans_a_grid_sized_for_the_device(start_worker, tmp_path, device, points):
    assert scanned_points(start_worker, tmp_path, device, {}) == points, (
        "Auto's grid has the device's density")


def test_a_detail_setting_overrides_the_cpus_auto(start_worker, tmp_path):
    assert scanned_points(start_worker, tmp_path, Device.CPU, {"points_per_side": 24}) == 24 * 24, (
        "a Detail the user picked is kept on the CPU too")
