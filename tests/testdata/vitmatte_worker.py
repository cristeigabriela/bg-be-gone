"""Run the worker with a stand-in ViTMatte, for Edge quality's Refined and Finest.

Usage: python vitmatte_worker.py <src/bgbg>

Nothing downloads and no torch loads: each ViTMatte answers 0.5 on every
tile, on a "GPU" that is the CPU in all but name.

- BGBG_TEST_VITMATTE=missing: this install has no PyTorch (torch_vitmatte.unavailable).
- BGBG_TEST_FAULTS=N: the first N GPU tiles raise torch.AcceleratorError,
  as PyTorch 2.15 on ROCm raised it: "device kernel image is invalid".
- BGBG_TEST_FAULT=oom: they raise torch.OutOfMemoryError instead.
- BGBG_TEST_SLOW=S: each tile takes S seconds, so a request can land mid-run.
- BGBG_TEST_GPU=none: PyTorch sees no GPU.
- BGBG_TEST_COLORS_BYTES=N: budget for cached foreground colors, in bytes.
- BGBG_TEST_HALF=broken: every fp16 alpha comes out non-finite.
- BGBG_TEST_MATTE=darkness: the alpha is how dark the picture is, from the
  ring's light gray (0) to its dark (1): the true matte of a dark subject on
  light gray, as ViTMatte would answer, in place of 0.5.
- BGBG_TEST_MATTE=strands: 4 px blocks of 0.75 and 0.25, a checkerboard
  from the tile's corner: detail like hair's, which the haze fallback
  leaves as ViTMatte answered it. The flat 0.5 is haze, which it undoes.
- BGBG_TEST_SLOW_STEP=step:S: the step (plan, layers or colors) says so
  with a {"type":"stand_in","step":step} reply, then takes S seconds more,
  so a cancel can land in it.
- BGBG_TEST_SLOW_STEP=ground:S: the haze fallback's ground, on its thread
  beside the tiles, says so, then takes S seconds more, or until its
  refine halts it.

A {"op":"probe"} request answers {"type":"probe"} with the tiles run on
each device, the ViTMatte models loaded, in order, how many were released,
and the names of the worker's threads still running.
A tile run on a released model raises torch_vitmatte.MatterReleasedError, as
the real one does.
"""

import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, sys.argv[1])
import worker  # noqa: E402  (prepares the process first, as the worker does)
import edge_refine  # noqa: E402
import segment_render  # noqa: E402
from engines import Device, Precision, torch_vitmatte  # noqa: E402

if "BGBG_TEST_COLORS_BYTES" in os.environ:
    worker._colors_cache = edge_refine.TileCache(int(os.environ["BGBG_TEST_COLORS_BYTES"]))

faults_left = int(os.environ.get("BGBG_TEST_FAULTS", "0"))
# ring.png's grays (make_ring_fixture.py), for BGBG_TEST_MATTE=darkness.
LIGHT, DARK = 230.0, 20.0
runs = {Device.GPU.value: 0, Device.CPU.value: 0}
loaded = []
released = []


class AcceleratorError(RuntimeError):
    """torch.AcceleratorError, as PyTorch raises it: judged by its name."""

    def __init__(self):
        super().__init__("CUDA error: device kernel image is invalid")
        self.error_code = 200


class OutOfMemoryError(RuntimeError):
    """torch.OutOfMemoryError, as PyTorch raises it: judged by its name."""


class Matter:
    """torch_vitmatte.Matter's interface, answering 0.5 everywhere."""

    def __init__(self, quality, path, device, precision):
        self.quality, self.device, self.precision = quality, device, precision
        self.gone = False
        loaded.append([quality.value, device.value, precision.value])

    def infer(self, rgb, tri):
        global faults_left
        if self.gone:
            raise torch_vitmatte.MatterReleasedError()
        time.sleep(float(os.environ.get("BGBG_TEST_SLOW", "0")))
        runs[self.device.value] += 1
        if self.device is Device.GPU and faults_left > 0:
            faults_left -= 1
            if os.environ.get("BGBG_TEST_FAULT") == "oom":
                raise OutOfMemoryError("HIP out of memory. Tried to allocate 2.00 GiB")
            raise AcceleratorError()
        if self.precision is Precision.HALF and os.environ.get("BGBG_TEST_HALF") == "broken":
            raise torch_vitmatte.NonFiniteAlphaError(self.device, self.precision)
        matte = os.environ.get("BGBG_TEST_MATTE")
        if matte == "darkness":
            gray = rgb.astype(np.float32).mean(axis=2)
            return np.clip((LIGHT - gray) / (LIGHT - DARK), 0.0, 1.0)
        if matte == "strands":
            return strands(tri.shape)
        return np.full(tri.shape, 0.5, np.float32)

    def release(self):
        self.gone = True
        released.append(self.quality.value)


def strands(shape):
    """BGBG_TEST_MATTE=strands' alpha: 4 px blocks of 0.75 (the corner's) and 0.25."""
    ys, xs = np.indices(shape)
    return np.where((ys // 4 + xs // 4) % 2 == 0, 0.75, 0.25).astype(np.float32)


def slowed(step, original):
    """`original`, saying it started and then taking BGBG_TEST_SLOW_STEP's seconds more."""
    name, _, seconds = os.environ.get("BGBG_TEST_SLOW_STEP", "").partition(":")
    if name != step:
        return original

    def run(*args, **kwargs):
        worker.out({"type": "stand_in", "step": step})
        time.sleep(float(seconds))
        return original(*args, **kwargs)

    return run


def slowed_ground(original):
    """haze_ground, saying it started and then taking BGBG_TEST_SLOW_STEP's seconds more,
    or less once its refine halts it: as the real one checks between its steps."""
    name, _, seconds = os.environ.get("BGBG_TEST_SLOW_STEP", "").partition(":")
    if name != "ground":
        return original

    def run(soft, own, cancel=None):
        worker.out({"type": "stand_in", "step": "ground"})
        until = time.monotonic() + float(seconds)
        while time.monotonic() < until and not (cancel is not None and cancel.is_set()):
            time.sleep(0.02)
        return original(soft, own, cancel)

    return run


def handle_probe(req):
    worker.out(
        {
            "type": "probe",
            "runs": runs,
            "loaded": loaded,
            "released": released,
            "threads": sorted(thread.name for thread in threading.enumerate()),
            "id": req.get("id"),
        }
    )


if os.environ.get("BGBG_TEST_VITMATTE") == "missing":
    torch_vitmatte.unavailable = lambda: "this install has no PyTorch"
else:
    torch_vitmatte.unavailable = lambda: None
torch_vitmatte.ensure_weights = lambda quality, models_dir=None, progress=None: "stand-in"
torch_vitmatte.gpu_available = lambda: os.environ.get("BGBG_TEST_GPU") != "none"
torch_vitmatte.downloaded = lambda quality, models_dir=None: True
torch_vitmatte.empty_cache = lambda: None
torch_vitmatte.Matter = Matter
# The trimap's hole rule, Result's layers, and the colors' estimate per tile.
edge_refine._hole_rule = slowed("plan", edge_refine._hole_rule)
segment_render.render_layers = slowed("layers", segment_render.render_layers)
worker._estimate_foreground = slowed("colors", worker._estimate_foreground)
edge_refine.haze_ground = slowed_ground(edge_refine.haze_ground)
worker._HANDLERS["probe"] = handle_probe
worker.main()
