"""Run the worker with a stand-in SAM model, on a CPU that plays the GPU.

Usage: python standin_seg_worker.py <src/bgbg>

What is replaced, so the worker's own code runs on something small:
- SAM: every pick is a SamSession on samstandin's fakes (tiny, Auto).
- The GPU: onnxruntime sees only the CPU, and the CPU counts as a GPU, so
  the worker's VRAM rules apply. plat.probe_vram reports
  BGBG_TEST_FREE_MIB free (10000 by default) of 12288.
- A background-removal model: rembg's 4 MB u2netp, listed as needing
  BGBG_TEST_NEED_MIB of VRAM (5326 by default, BiRefNet's on PyTorch).

Switches:
- BGBG_TEST_FAMILY=sam1: the stand-in is MobileSAM's, one mask a decode;
  SAM 2.1's (three) otherwise.
- BGBG_TEST_NO_MASK_INPUT=1: the decoder has no starting-mask input.
- BGBG_TEST_HOLD=decode|matte|render, or several joined by commas: the
  first decode, the matting after its first object, or the first
  seg_render, sends {"type":"probe_hold","what":...} and waits for its cancel.
- BGBG_TEST_FAIL_REENCODE=1: a model's second encode (the next image's)
  raises, as running out of VRAM would.
- BGBG_TEST_DEVICE=cpu: the CPU stays a CPU, so SAM runs as on a machine
  without a GPU.
- BGBG_TEST_FRINGE=x0,y0,x1,y1: SAM is unsure of the mask's edge in that
  box, in 256-space (samstandin's fringe).

A {"op":"probe"} request answers {"type":"probe"} with what was loaded and run.
"""
import dataclasses
import gc
import os
import sys
import time
import weakref

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import worker  # noqa: E402  (prepares the process first, as the worker does)
import onnxruntime  # noqa: E402
import modelinfo  # noqa: E402
import samstandin  # noqa: E402
from engines import ort as ort_engine  # noqa: E402
from engines.selection import Engine  # noqa: E402

# How long a hold waits for its cancel before giving up.
HOLD_S = 10.0

onnxruntime.get_available_providers = lambda: ["CPUExecutionProvider"]
if os.environ.get("BGBG_TEST_DEVICE") != "cpu":
    ort_engine.GPU_PROVIDERS.add("CPUExecutionProvider")
free = int(os.environ.get("BGBG_TEST_FREE_MIB", "10000"))
worker.plat.probe_vram = lambda: {"total": 12288, "free": free, "gpu": True}

modelinfo.BG_MODELS["u2netp"] = dataclasses.replace(
    modelinfo.BG_MODELS["birefnet-general"], key="u2netp",
    vram={Engine.ORT: int(os.environ.get("BGBG_TEST_NEED_MIB", "5326"))})

holds = set((os.environ.get("BGBG_TEST_HOLD") or "").split(","))
held = set()
counts = samstandin.Counts()
picks = []
models = []          # weak references to every model picked
alive_at_pick = []   # how many earlier models were still alive at each pick
torch_offered = []   # whether each pick was offered the PyTorch engine


def hold_once(what, cancel=None):
    """Hold the request running now until its cancel arrives, the first time only.

    ``cancel`` is the request's own event: the worker thread's _cancel unless given.
    """
    if what not in holds or what in held:
        return
    held.add(what)
    worker.out({"type": "probe_hold", "what": what, "id": None})
    deadline = time.monotonic() + HOLD_S
    while time.monotonic() < deadline:
        event = cancel or worker._cancel
        if event.wait(0.05):
            return


def pick(providers, gpu, want="auto", probe_image=None, on_step=None, on_progress=None,
         **on_torch):
    """Every load: the stand-in on ONNX Runtime. `on_torch` (the PyTorch engine's
    arguments) is recorded, never used: this worker's SAM has no PyTorch model."""
    torch_offered.append(bool(on_torch))
    inputs = None
    if os.environ.get("BGBG_TEST_NO_MASK_INPUT"):
        inputs = tuple(n for n in samstandin.SAM2_INPUTS
                       if n not in ("mask_input", "has_mask_input"))
    gc.collect()
    alive_at_pick.append(sum(1 for ref in models if ref() is not None))
    family = os.environ.get("BGBG_TEST_FAMILY", "sam2")
    fringe = os.environ.get("BGBG_TEST_FRINGE")
    session, _ = samstandin.session(family, decoder_inputs=inputs, counts=counts,
                                    on_decode=lambda: hold_once("decode"),
                                    fringe=tuple(int(v) for v in fringe.split(","))
                                    if fringe else None)
    models.append(weakref.ref(session))
    if os.environ.get("BGBG_TEST_FAIL_REENCODE"):
        session.encode = failing_second_encode(session.encode)
    if probe_image is not None:
        session.encode(probe_image)
    picks.append(want)
    return worker.seg.SamPick(session, "tiny", "auto", free)


def failing_second_encode(encode):
    calls = []

    def encode_or_fail(image):
        calls.append(image)
        if len(calls) == 2:
            raise RuntimeError("Failed to allocate memory: out of memory (stand-in)")
        return encode(image)
    return encode_or_fail


real_refine_matte = worker.seg.refine_matte


def refine_matte(*args, **kwargs):
    alpha = real_refine_matte(*args, **kwargs)
    hold_once("matte")
    return alpha


def handle_probe(req):
    session = worker._seg["session"] if worker._seg else None
    last = counts.decoder_calls[-1] if counts.decoder_calls else {}
    worker.out({"type": "probe", "picks": len(picks), "encoder_loads": counts.encoder_loads,
                "encoder_runs": counts.encoder_runs, "decodes": len(counts.decoder_calls),
                "last_has_mask_input": float(last["has_mask_input"][0])
                if "has_mask_input" in last else None,
                # samstandin.ON for a decode's own logits, 10 for one rebuilt from a PNG.
                "last_mask_input_peak": float(last["mask_input"].max())
                if "mask_input" in last else None,
                "encoder_loaded": session.encoder_loaded if session else None,
                "alive_at_pick": alive_at_pick, "torch_offered": torch_offered,
                "id": req.get("id")})


real_render = worker._RENDER_HANDLERS["seg_render"]


def render(req, cancel):
    hold_once("render", cancel)
    real_render(req, cancel)


worker.seg.auto_select_session = pick
worker.seg.refine_matte = refine_matte
worker._RENDER_HANDLERS["seg_render"] = render
worker._HANDLERS["probe"] = handle_probe
worker.main()
