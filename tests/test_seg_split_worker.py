"""seg_split in the worker: Split mode's parts as crops the window reads without NumPy.

Runs testdata/standin_seg_worker.py, the worker with a stand-in SAM whose
masks are squares around its clicks.
"""
import os
import sys

import numpy as np
import pytest

from segment_document import Territory
from segment_geometry import HitMask
from segment_splitting import read_answer
from workerpipe import TESTDATA, WORKER

LAUNCHER = TESTDATA / "standin_seg_worker.py"
IMAGE = TESTDATA / "subject.png"         # 256x256


@pytest.fixture
def worker(start_worker, tmp_path):
    w = start_worker({**os.environ}, command=[sys.executable, str(LAUNCHER), str(WORKER.parent)])
    reply, _ = w.ask({"op": "seg_load", "input": str(IMAGE), "maskdir": str(tmp_path)},
                     until={"seg_ready", "error"})
    assert reply["type"] == "seg_ready", reply.get("message")
    return w


def hit_record(mask: np.ndarray, path) -> dict:
    packed = np.packbits(mask, axis=1, bitorder="little")
    path.write_bytes(packed.tobytes())
    return {"path": str(path), "box": [0, 0, mask.shape[1], mask.shape[0]],
            "stride": packed.shape[1], "area": int(mask.sum())}


def pixels(record: dict) -> set[tuple[int, int]]:
    mask = HitMask.read(record)
    return {(x, y) for y in range(mask.y, mask.y + mask.height)
            for x in range(mask.x, mask.x + mask.width) if mask.covers(x, y)}


def test_separate_pieces_come_back_as_parts_and_territories(worker, tmp_path):
    mask = np.zeros((256, 256), bool)
    mask[40:100, 40:100] = True
    mask[140:200, 150:210] = True
    reply, _ = worker.ask({"op": "seg_split", "hit": hit_record(mask, tmp_path / "p.bits")},
                          until={"seg_split", "error"})
    assert reply["type"] == "seg_split", reply.get("message")
    parts = reply["parts"]
    assert [part["id"] for part in parts] == ["island:40,40", "island:150,140"]
    ys, xs = np.nonzero(mask)
    assert pixels(parts[0]["hit"]) | pixels(parts[1]["hit"]) == set(zip(xs.tolist(),
                                                                         ys.tolist()))
    box = tuple(reply["box"])
    lands = [Territory(box, HitMask.read(part["territory"])) for part in parts]
    assert read_answer(0, reply).territories() == tuple(lands), "as the window reads it"
    for y in (0, 120, 255):
        first, second = (land.line(y, 256) for land in lands)
        assert first & second == 0 and first | second == (1 << 256) - 1, (
            f"row {y}: every pixel in one territory, past the map's box too")
