"""Edge quality in the worker: the level each request asks for, and where ViTMatte runs.

Runs testdata/vitmatte_worker.py: the worker with a stand-in ViTMatte that
answers 0.5 on every tile, on a stand-in GPU that can fault. A recompose of
a kept result runs no other model, so nothing downloads.
"""

from __future__ import annotations

import enum
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from segment_document import Alpha, Document, Eye, Row
from segment_geometry import HitMask
from segment_recipe import AssetStore, compile_recipe
from segscene import block
from workerpipe import TESTDATA, WORKER

LAUNCHER = TESTDATA / "vitmatte_worker.py"
SUBJECT = TESTDATA / "subject.png"  # 256x256
# 128x128: a dark square over 16-111 on light gray, a light hole through it over 48-79,
# its edge at 47 and 80 one pixel of half and half (make_ring_fixture.py).
RING = TESTDATA / "ring.png"
SQUARE, HOLE, HOLE_CUT = 1, 2, 10
# BGBG_TEST_MATTE=strands' two alphas, 0.75 and 0.25, as coverage.
STRANDS_HIGH, STRANDS_LOW = 191, 64


class Stand(enum.Enum):
    """What the stand-in worker can run ViTMatte on."""

    GPU = "gpu"  # PyTorch with a GPU
    NO_GPU = "no gpu"  # PyTorch, no GPU: the CPU, slower
    NO_PYTORCH = "no pytorch"  # an install without PyTorch


@pytest.fixture
def start(start_worker):
    def started(stand=Stand.GPU, faults=0, **variables):
        env = {**os.environ, "BGBG_TEST_FAULTS": str(faults), **variables}
        if stand is Stand.NO_PYTORCH:
            env["BGBG_TEST_VITMATTE"] = "missing"
        if stand is Stand.NO_GPU:
            env["BGBG_TEST_GPU"] = "none"
        return start_worker(env, command=[sys.executable, str(LAUNCHER), str(WORKER.parent)])

    return started


def kept(folder: Path, picture: Image.Image | None = None) -> Path:
    """A keep_dir as Generate leaves one: the picture (subject.png, or `picture`), and a
    square mask of it."""
    folder.mkdir()
    (picture or Image.open(SUBJECT).convert("RGB")).save(folder / "picture.png")
    mask = np.zeros((256, 256), np.uint8)
    mask[64:192, 64:192] = 255
    Image.fromarray(mask, "L").save(folder / "mask.png")
    return folder


def recompose(w, keep: Path, edge: str, out: Path, rid: int = 1):
    """Recompose the kept result at `edge`; every reply, the last one first."""
    return w.ask(
        {
            "op": "recomposite",
            "keep_dir": str(keep),
            "output": str(out),
            "bg": "transparent",
            "edge": edge,
            "preview": False,
            "id": rid,
        },
        until={"recomposited", "error", "edge_ask_cpu"},
    )


def probe(w):
    return w.ask({"op": "probe"}, until={"probe"})[0]


@pytest.mark.parametrize(
    "edge, cutout",
    [
        # The model's own edge: the cut-out Generate always kept.
        ("off", "cutout.png"),
        # The odd one out: Soft keeps Alpha matting's old name, so it's the same file.
        ("soft", "cutout-matted.png"),
        # ViTMatte Small's, then Base's: never the other's, nor Soft's.
        ("refined", "cutout-refined.png"),
        ("finest", "cutout-finest.png"),
    ],
    ids=["off", "soft-keeps-alpha-matting-s-file", "refined", "finest"],
)
def test_each_level_keeps_a_cut_out_of_its_own(start, tmp_path, edge, cutout):
    w = start()
    keep = kept(tmp_path / "keep")
    reply, _ = recompose(w, keep, edge, tmp_path / "out.png")
    assert reply["type"] == "recomposited", reply.get("message")
    assert (keep / cutout).exists(), f"{edge}'s cut-out is kept under its own name, never another's"


def test_refined_solves_the_edge_with_vitmatte_and_keeps_the_mask_elsewhere(start, tmp_path):
    w = start(BGBG_TEST_MATTE="strands")
    keep = kept(tmp_path / "keep")
    reply, replies = recompose(w, keep, "refined", tmp_path / "out.png")
    assert reply["type"] == "recomposited", reply.get("message")
    alpha = np.asarray(Image.open(tmp_path / "out.png"))[..., 3]
    assert alpha[128, 128] == 255 and alpha[8, 8] == 0, "inside and far out, the mask stands"
    assert alpha[128, 64] == STRANDS_HIGH, (
        f"on the edge, ViTMatte's alpha (the stand-in's strands, {STRANDS_HIGH} there), "
        f"not {alpha[128, 64]}"
    )
    tiles = [r for r in replies if r["type"] == "edge_progress"]
    assert tiles and tiles[-1]["done"] == tiles[-1]["total"], "its tiles are counted to the last"


def test_without_pytorch_refined_says_so_and_leaves_nothing(start, tmp_path):
    w = start(Stand.NO_PYTORCH)
    keep = kept(tmp_path / "keep")
    reply, _ = recompose(w, keep, "finest", tmp_path / "out.png")
    assert reply == {
        "type": "error",
        "id": 1,
        "message": "Finest edges need PyTorch, and this install has no PyTorch. Pick Off or Soft.",
    }
    assert not (keep / "cutout-finest.png").exists(), "no cut-out is kept for a level that failed"


def test_without_a_gpu_vitmatte_runs_on_the_cpu(start, tmp_path):
    w = start(Stand.NO_GPU)
    reply, replies = recompose(w, kept(tmp_path / "keep"), "refined", tmp_path / "out.png")
    assert reply["type"] == "recomposited", reply.get("message")
    device = next(r for r in replies if r["type"] == "edge_device")
    assert (device["quality"], device["gpu"]) == ("refined", False), "the window says: on the CPU"
    assert probe(w)["runs"]["cuda"] == 0


def test_a_gpu_fault_stops_and_asks_before_any_cpu_work(start, tmp_path):
    w = start(faults=1)
    keep = kept(tmp_path / "keep")
    reply, _ = recompose(w, keep, "refined", tmp_path / "refined.png")
    assert reply["type"] == "edge_ask_cpu", "the pass stops: minutes on the CPU are hers to pick"
    assert reply["seconds"] > 0, "the question says about how long the CPU takes"
    assert probe(w)["runs"]["cpu"] == 0, "no CPU work starts without that click"
    reply, _ = w.ask(
        {
            "op": "recomposite",
            "keep_dir": str(keep),
            "output": str(tmp_path / "cpu.png"),
            "bg": "transparent",
            "edge": "refined",
            "preview": False,
            "device": "cpu",
            "id": 2,
        },
        until={"recomposited", "error", "edge_ask_cpu"},
    )
    assert reply["type"] == "recomposited", "after Run on the CPU, the CPU finishes it"


@pytest.mark.parametrize(
    "faults, last",
    [(1, "recomposited"), (2, "edge_ask_cpu")],
    ids=[
        # Out of memory once: it waits for the other GPU job and tries the GPU again.
        "once-retries-on-the-gpu",
        # Twice: it stops and asks, as a game holding the GPU would make it.
        "twice-asks",
    ],
)
def test_running_out_of_vram_retries_once_then_asks(start, tmp_path, faults, last):
    w = start(faults=faults, BGBG_TEST_FAULT="oom")
    reply, _ = recompose(w, kept(tmp_path / "keep"), "refined", tmp_path / "out.png")
    assert reply["type"] == last
    assert probe(w)["runs"]["cpu"] == 0, "never the CPU on its own"


def test_a_non_finite_fp16_alpha_runs_vitmatte_in_fp32_on_the_gpu(start, tmp_path):
    w = start(BGBG_TEST_HALF="broken")
    keep = kept(tmp_path / "keep")
    reply, _ = recompose(w, keep, "refined", tmp_path / "refined.png")
    assert reply["type"] == "recomposited", "fp32 finishes the run fp16 couldn't"
    recompose(w, keep, "finest", tmp_path / "finest.png", rid=2)
    assert probe(w)["loaded"] == [
        ["refined", "cuda", "fp16"],
        ["refined", "cuda", "fp32"],
        ["finest", "cuda", "fp32"],
    ], "the GPU stays; only fp16 is given up, for this worker's life"


@pytest.mark.parametrize(
    "photo_alpha, at_most",
    [(0, 0), (32, 24)],
    ids=[
        # The photo is clear there: ViTMatte's 0.75 must not make it 191.
        "clear-photo-pixel",
        # The photo is faint there (32): the result is 0.75 x 32 at most, not 191.
        "faint-photo-pixel",
    ],
)
def test_single_keeps_the_photo_s_own_transparency(start, tmp_path, photo_alpha, at_most):
    picture = Image.open(SUBJECT).convert("RGBA")
    alpha = np.full((256, 256), 255, np.uint8)
    alpha[:, :70] = photo_alpha  # over the mask's left edge, at 64
    picture.putalpha(Image.fromarray(alpha, "L"))
    w = start(BGBG_TEST_MATTE="strands")
    reply, _ = recompose(w, kept(tmp_path / "keep", picture), "refined", tmp_path / "out.png")
    assert reply["type"] == "recomposited", reply.get("message")
    out = np.asarray(Image.open(tmp_path / "out.png"))[..., 3]
    assert out[128, 66] <= at_most, (
        f"the photo's own alpha is {photo_alpha} there, the result {out[128, 66]}: "
        "the photo's transparency always caps the result"
    )


# ---------- Segment: seg_edges, then seg_render from its artifact ----------
def edges(w, document, tmp_path, name, base=None, rid=1, **fields):
    """seg_edges on `document` (and its stroke-less `base`), then its Result rendered
    from the artifact; (the seg_edges reply, every reply, the render as RGBA)."""
    store = AssetStore(tmp_path)
    request = {
        "op": "seg_edges",
        "recipe": compile_recipe(document, store).to_json(),
        "input": str(fields.pop("input", RING)),
        "edge": "refined",
        "coverage": str(tmp_path / f"{name}.coverage.png"),
        "colors": str(tmp_path / f"{name}.colors.png"),
        "band": str(tmp_path / f"{name}.band.png"),
        "id": rid,
        **fields,
    }
    if base is not None:
        request["base"] = compile_recipe(base, store).to_json()
    reply, replies = w.ask(request, until={"seg_edges", "error", "edge_ask_cpu"})
    assert reply["type"] == "seg_edges", reply.get("message")
    out = tmp_path / f"{name}.png"
    rendered, _ = w.ask(
        {
            "op": "seg_render",
            "recipe": request["recipe"],
            "input": request["input"],
            "output": str(out),
            "bg": "transparent",
            "edges": {"coverage": reply["coverage"], "colors": reply["colors"]},
            "id": rid + 1000,
        },
        until={"seg_rendered", "error"},
    )
    assert rendered["type"] == "seg_rendered", rendered.get("message")
    return reply, replies, np.asarray(Image.open(out))


def ring_with_its_hole_cut() -> Document:
    """The dark square kept, the hole cut out of it, as Segment's Ctrl-click leaves them."""
    document = Document(128, 128)
    document.add(Row(SQUARE, "Square", block(16, 16, 96, 96), Eye.ON))
    document.add(Row(HOLE, "Hole", block(48, 48, 32, 32)))
    document.add_cut(HOLE_CUT, SQUARE, HOLE)
    return document


def test_a_refined_hole_edge_carries_the_subject_s_color_not_the_background_s(start, tmp_path):
    w = start(BGBG_TEST_MATTE="darkness")
    _reply, _replies, rgba = edges(w, ring_with_its_hole_cut(), tmp_path, "ring")
    # The hole's left edge, halfway down: half dark subject, half light background.
    row, column = 64, 47
    assert rgba[row, column, 3] == 128, "the hole's edge is half kept, as ViTMatte solved it"
    assert rgba[row, column, :3].max() < 80, (
        f"the soft hole edge is {rgba[row, column, :3]}: it must carry the dark subject's "
        "color, not the light background's, or a gray fringe shows around the hole"
    )


def test_a_tiny_cut_hole_stays_a_hole(start, tmp_path):
    document = Document(128, 128)
    document.add(Row(SQUARE, "Square", block(16, 16, 96, 96), Eye.ON))
    document.add(Row(HOLE, "Hole", block(60, 40, 2, 40)))  # a 2 px slit
    document.add_cut(HOLE_CUT, SQUARE, HOLE)
    w = start()
    _reply, _replies, rgba = edges(w, document, tmp_path, "slit")
    assert rgba[60, 60, 3] == 0 and rgba[60, 61, 3] == 0, (
        f"the slit came back at {rgba[60, 60:62, 3]}: ViTMatte's 0.5 must not fill a cut"
    )


def test_a_painted_out_strand_stays_out(start, tmp_path):
    base = Document(128, 128)
    base.add(Row(SQUARE, "Square", block(16, 16, 96, 96), Eye.ON))
    painted = Document(128, 128)
    # An exact paint-out of a strand along the square's left edge, 3 px wide.
    painted.add(
        Row(
            SQUARE,
            "Square",
            HitMask.from_rows(16, 16, [[col >= 3 for col in range(96)] for _ in range(96)]),
            Eye.ON,
        )
    )
    w = start()
    _reply, _replies, rgba = edges(w, painted, tmp_path, "strand", base=base)
    assert rgba[60, 17, 3] == 0, (
        f"the painted-out strand came back at {rgba[60, 17, 3]}: a stroke that fully "
        "covers a pixel beats ViTMatte"
    )


def test_segment_keeps_the_photo_s_own_transparency(start, tmp_path):
    picture = Image.open(RING).convert("RGBA")
    alpha = np.full((128, 128), 255, np.uint8)
    alpha[:, :20] = 0  # clear over the square's left edge, at 16
    picture.putalpha(Image.fromarray(alpha, "L"))
    path = tmp_path / "ring-alpha.png"
    picture.save(path)
    document = Document(128, 128, source_alpha=Alpha(0, 0, 128, 128, alpha.tobytes()))
    document.add(Row(SQUARE, "Square", block(16, 16, 96, 96), Eye.ON))
    w = start()
    _reply, _replies, rgba = edges(w, document, tmp_path, "clear", input=path)
    assert rgba[60, 16, 3] == 0, "the photo is clear there, so Result is too"


def test_leaving_the_page_mid_refine_releases_vitmatte_after_the_run(start, tmp_path):
    w = start(BGBG_TEST_SLOW="0.3")
    store = AssetStore(tmp_path)
    w.send(
        {
            "op": "seg_edges",
            "recipe": compile_recipe(ring_with_its_hole_cut(), store).to_json(),
            "input": str(RING),
            "edge": "refined",
            "coverage": str(tmp_path / "c.png"),
            "colors": str(tmp_path / "rgb.png"),
            "band": str(tmp_path / "b.png"),
            "id": 1,
        }
    )
    while w.next_reply().get("phase") != "refine":
        pass  # the run holds its model now
    unloaded, _ = w.ask({"op": "unload", "scope": "seg", "id": 2}, until={"unloaded"})
    assert "vitmatte" not in unloaded["scope"], "the run holds it: it isn't unloaded yet"
    assert unloaded["deferred"] == ["vitmatte"], "the unload answers at once, never blocking"
    assert "stays loaded until its refine ends" in w.log_text(), "the log says it waits"
    last = w.next_reply()
    while last["type"] not in ("seg_edges", "error"):
        last = w.next_reply()
    assert last["type"] == "seg_edges", f"the run ended with {last.get('message')}"
    assert probe(w)["released"] == ["refined"], "released once the run ended"


# ---------- Segment: the refine's steps, and a cancel in each ----------
def send_edges(w, document, tmp_path, name, picture=RING):
    """Send seg_edges on `document` over `picture`, without waiting; its id."""
    return w.send(
        {
            "op": "seg_edges",
            "recipe": compile_recipe(document, AssetStore(tmp_path)).to_json(),
            "input": str(picture),
            "edge": "refined",
            "coverage": str(tmp_path / f"{name}.coverage.png"),
            "colors": str(tmp_path / f"{name}.colors.png"),
            "band": str(tmp_path / f"{name}.band.png"),
        }
    )


def wait_for(w, wanted):
    """Read replies until one `wanted(reply)` accepts; every reply up to it, in order."""
    seen = [w.next_reply()]
    while not wanted(seen[-1]):
        seen.append(w.next_reply())
    return seen


def ended(w, rid):
    """The reply that ends request `rid`."""
    return wait_for(
        w, lambda r: r.get("id") == rid and r["type"] in {"seg_edges", "seg_canceled", "error"}
    )[-1]


def wide_strip(tmp_path) -> tuple[Document, Path]:
    """A 1200 x 128 photo (the ring repeated) with one 1168 px block kept across it: its
    band spans two refine tiles of 1024, so its colors take two steps."""
    ring = np.asarray(Image.open(RING).convert("RGB"))
    picture = tmp_path / "strip.png"
    Image.fromarray(np.ascontiguousarray(np.tile(ring, (1, 10, 1))[:, :1200])).save(picture)
    document = Document(1200, 128)
    document.add(Row(SQUARE, "Strip", block(16, 16, 1168, 96), Eye.ON))
    return document, picture


def test_segment_s_refine_says_each_phase_in_order_with_its_time(start, tmp_path):
    w = start()
    _reply, replies, _rgba = edges(w, ring_with_its_hole_cut(), tmp_path, "ring")
    progress = [r for r in replies if r["type"] == "seg_progress"]
    phases = [r["phase"] for r in progress]
    in_order = [p for i, p in enumerate(phases) if i == 0 or phases[i - 1] != p]
    assert in_order == ["prepare", "band", "load", "refine", "colors"], (
        f"the phases came as {in_order}: the band shows before the model loads, and "
        "the colors after its tiles"
    )
    seconds = [r["seconds"] for r in progress]
    assert seconds == sorted(seconds), f"each phase says the time since the click: {seconds}"


def test_segment_s_band_plays_only_on_the_side_result_keeps(start, tmp_path):
    w = start()
    _reply, replies, _rgba = edges(w, ring_with_its_hole_cut(), tmp_path, "ring")
    said = next(r for r in replies if r.get("phase") == "band")["band"]
    left, top, width, height = said["box"]
    band = np.zeros((128, 128), bool)
    band[top : top + height, left : left + width] = np.asarray(Image.open(said["path"])) > 0
    kept_side = np.zeros((128, 128), bool)
    kept_side[16:112, 16:112] = True
    kept_side[48:80, 48:80] = False  # the cut hole
    assert band.any() and band[64, 16], "the band runs along the square's outline"
    assert not (band & ~kept_side).any(), (
        f"{int((band & ~kept_side).sum())} band px lie outside what Result keeps: the "
        "shimmer reads as a gray fringe there"
    )


def test_a_paint_out_stroke_beside_a_hazy_edge_stays_fully_clear(start, tmp_path):
    base = Document(128, 128)
    base.add(Row(SQUARE, "Square", block(16, 16, 96, 96), Eye.ON))
    painted = Document(128, 128)
    # An exact paint-out of one pixel on the square's left edge, at (16, 59). Wider ones
    # break the haze's coherence around them, and the fallback leaves them be (h = 0).
    painted.add(
        Row(
            SQUARE,
            "Square",
            HitMask.from_rows(
                16, 16, [[(row, col) != (43, 0) for col in range(96)] for row in range(96)]
            ),
            Eye.ON,
        )
    )
    # The stand-in's flat 0.5 is haze: h = 1 along the edge, on the stroke too, so the
    # fallback alone would take the model's 255 back there.
    w = start()
    _reply, _replies, rgba = edges(w, painted, tmp_path, "pixel", base=base)
    assert rgba[50, 16, 3] == 255, (
        f"along the edge it's {rgba[50, 16, 3]}: the fallback gives the model's own 255 back"
    )
    assert rgba[59, 16, 3] == 0, (
        f"the painted-out pixel came back at {rgba[59, 16, 3]}: the fallback reads the "
        "edge from before the stroke, and a stroke that fully covers a pixel beats it"
    )


@pytest.mark.parametrize(
    "step",
    ["layers", "plan", "colors"],
    ids=[
        # Result's layers, drawn before anything else: segment_render's own cancel.
        "drawing-result-s-layers",
        # The trimap's rules, before the model loads: none must load.
        "planning-the-band",
        # The colors' estimate, after the last tile: two tiles, so a check between them.
        "estimating-the-colors",
    ],
)
def test_a_cancel_in_any_step_answers_seg_canceled(start, tmp_path, step):
    w = start(BGBG_TEST_SLOW_STEP=f"{step}:2")
    document, picture = wide_strip(tmp_path)
    rid = send_edges(w, document, tmp_path, "strip", picture)
    wait_for(w, lambda r: r == {"type": "stand_in", "step": step})
    w.write({"op": "cancel", "id": rid})
    last = ended(w, rid)
    assert last["type"] == "seg_canceled", (
        f"a cancel while {step} ran ended it with {last['type']} {last.get('message', '')}: "
        "the window treats anything else as a failure"
    )
    if step != "colors":
        assert probe(w)["loaded"] == [], "stopped before the model loads, it never loads"


# The haze fallback's ground takes 60 s here, on its thread beside the tiles (1 s each).
GROUND_SECONDS = 60
# Far less than the ground's 60 s: a tile's second, and a margin for a slow machine.
PROMPT_SECONDS = 10


def test_a_cancel_mid_tiles_ends_the_refine_and_its_thread_beside_them(start, tmp_path):
    w = start(BGBG_TEST_SLOW="1", BGBG_TEST_SLOW_STEP=f"ground:{GROUND_SECONDS}")
    document, picture = wide_strip(tmp_path)
    rid = send_edges(w, document, tmp_path, "strip", picture)
    wait_for(w, lambda r: r == {"type": "stand_in", "step": "ground"})
    canceled_at = time.monotonic()
    w.write({"op": "cancel", "id": rid})
    last = ended(w, rid)
    took = time.monotonic() - canceled_at
    assert last["type"] == "seg_canceled", f"it ended with {last['type']}"
    assert took < PROMPT_SECONDS, (
        f"seg_canceled came {took:.1f} s after the cancel: the refine waited for the "
        f"{GROUND_SECONDS} s thread beside its tiles"
    )
    deadline = time.monotonic() + PROMPT_SECONDS
    while "haze-ground" in probe(w)["threads"] and time.monotonic() < deadline:
        time.sleep(0.1)
    assert "haze-ground" not in probe(w)["threads"], (
        "the thread beside the tiles outlived its canceled request"
    )
