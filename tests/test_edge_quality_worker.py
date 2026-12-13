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

from edge_refine import TILE
from segment_binding import replayed_strokes
from segment_document import Alpha, Document, Draft, Eye, Row
from segment_geometry import HitMask
from segment_paint import Edge, PaintSign, Stroke, paint
from segment_recipe import AssetStore, compile_intent, compile_recipe
from segscene import block, soft_block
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


def test_a_stroke_on_another_object_can_paint_inside_a_cut(start, tmp_path):
    def scene():
        document = ring_with_its_hole_cut()
        document.add(Row(RIGHT_HALF, "Neighbour", block(80, 50, 20, 28), Eye.ON))
        return document

    painted = scene()
    stroke = Stroke(PaintSign.IN, 4.0, ((85.0, 64.0), (61.0, 64.0)), Edge.EXACT)
    hard, alpha = paint(painted.hard(RIGHT_HALF), painted.coverage(RIGHT_HALF), [stroke], 128, 128)
    painted.replace(RIGHT_HALF, hard, alpha)
    painted.remember_draft(RIGHT_HALF, Draft(strokes=(stroke,)))
    store = AssetStore(tmp_path)
    recipe = compile_recipe(painted, store)
    intent = compile_intent(recipe, painted, store, replayed_strokes, lambda stroke: None)
    w = start(BGBG_TEST_MATTE="darkness")
    _, _, rgba = edges(
        w, painted, tmp_path, "paint-in", base=scene(), intent=[i.to_json() for i in intent]
    )
    assert rgba[64, 64, 3] == 255, "the neighbour's paint covers part of the hole"
    assert rgba[55, 64, 3] == 0, "the untouched part of the cut stays clear"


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


LEFT_HALF, RIGHT_HALF, BOTH_HALVES = 3, 4, 9
# An exact paint-out of a 3 px strand along the square's left edge, made on the group.
STRAND_OUT = Stroke(PaintSign.OUT, 1.5, ((17.0, 20.0), (17.0, 108.0)), Edge.EXACT)


def group_painted_out() -> Document:
    """The square as a kept group of its two halves, a strand painted out on the group."""
    document = Document(128, 128)
    document.add(Row(LEFT_HALF, "Left", block(16, 16, 48, 96), Eye.ON))
    document.add(Row(RIGHT_HALF, "Right", block(64, 16, 48, 96), Eye.ON))
    document.combine(BOTH_HALVES, "Square", (LEFT_HALF, RIGHT_HALF))
    shaped, soft = paint(
        document.hard(BOTH_HALVES), document.coverage(BOTH_HALVES), [STRAND_OUT], 128, 128
    )
    document.replace(BOTH_HALVES, shaped, soft)
    document.remember_draft(BOTH_HALVES, Draft(strokes=(STRAND_OUT,)))
    return document


def test_a_strand_painted_out_on_a_group_stays_out(start, tmp_path):
    """A group's stroke lives in its edits, in Result with and without strokes alike:
    only its intent tells the refine what it did."""
    document = group_painted_out()
    store = AssetStore(tmp_path)
    recipe = compile_recipe(document, store)
    intent = compile_intent(recipe, document, store, replayed_strokes, lambda stroke: None)
    # The strand is the square's dark: the true matte keeps it, the stroke says no.
    w = start(BGBG_TEST_MATTE="darkness")
    _reply, _replies, rgba = edges(
        w, document, tmp_path, "group", intent=[entry.to_json() for entry in intent]
    )
    assert rgba[60, 17, 3] == 0, (
        f"the strand painted out on the group came back at {rgba[60, 17, 3]}"
    )


# ---------- Segment: a refine of some rows, handed back per row ----------
# A 2200 x 400 photo is three tiles across: x 0-1024, 896-1920 and 1176-2200. NEAR sits in
# the first alone, FAR in the last alone, so a refine of NEAR runs one tile.
WIDE, TALL = 2200, 400
NEAR, FAR, BESIDE = 1, 2, 3


def wide_photo(folder: Path) -> Path:
    """A dark-on-light photo the size of three tiles: its pixels don't matter here."""
    path = folder / "wide.png"
    if not path.exists():
        Image.new("RGB", (WIDE, TALL), (200, 200, 200)).save(path)
    return path


class Change(enum.Enum):
    """What changed between two checks of NEAR's edge."""

    NONE = "nothing"
    FAR_AWAY = "FAR moved, three tiles away"
    NEXT_TO_IT = "a new object in NEAR's tile"
    ITS_SHAPE = "NEAR grew by 2 px"


class Key(enum.Enum):
    """How the check's key for NEAR compares with its refine's."""

    SAME = "the same: the edge holds"
    CHANGED = "changed: out of date"


def two_apart(change: Change = Change.NONE) -> Document:
    """NEAR at the photo's left end, FAR at its right end, both kept."""
    document = Document(WIDE, TALL)
    grow = 2 if change is Change.ITS_SHAPE else 0
    document.add(Row(NEAR, "Near", block(40, 100, 200 + grow, 200), Eye.ON))
    far_at = 1940 if change is Change.FAR_AWAY else 1960
    document.add(Row(FAR, "Far", block(far_at, 100, 200, 200), Eye.ON))
    if change is Change.NEXT_TO_IT:
        document.add(Row(BESIDE, "Beside", block(500, 100, 100, 100), Eye.ON))
    return document


def refine_rows(w, document, folder, name, rid, **fields):
    """seg_edges on `document`, its rows' edges written under `folder`; the reply."""
    request = {
        "op": "seg_edges",
        "recipe": compile_recipe(document, AssetStore(folder)).to_json(),
        "input": str(wide_photo(folder)),
        "edge": "refined",
        "rows": str(folder / name),
        "coverage": str(folder / f"{name}.coverage.png"),
        "colors": str(folder / f"{name}.colors.png"),
        "band": str(folder / f"{name}.band.png"),
        "id": rid,
        **fields,
    }
    reply, _ = w.ask(request, until={"seg_edges", "seg_edges_check", "error"})
    assert reply["type"] != "error", reply.get("message")
    return reply


def by_id(reply) -> dict[int, dict]:
    return {row["id"]: row for row in reply["rows"]}


def test_a_scoped_refine_runs_only_its_rows_tiles_and_gives_their_whole_refine_edge(
    start, tmp_path
):
    w = start(BGBG_TEST_MATTE="strands")
    scoped = refine_rows(w, two_apart(), tmp_path, "scoped", 1, scope=[NEAR])
    assert scoped["solved"] == 1, "NEAR's one tile, and no other"
    assert set(by_id(scoped)) == {NEAR}, "FAR wasn't asked: it gets nothing"
    whole = refine_rows(w, two_apart(), tmp_path, "whole", 2)
    assert (whole["solved"], whole["cached"]) == (1, 1), "FAR's tile now; NEAR's was solved"
    mine, theirs = by_id(scoped)[NEAR], by_id(whole)[NEAR]
    assert mine["key"] == theirs["key"]
    assert mine["box"] == theirs["box"]
    assert Path(mine["alpha"]).read_bytes() == Path(theirs["alpha"]).read_bytes(), (
        "the scoped refine's edge is the whole refine's"
    )
    pixels = np.frombuffer(Path(mine["alpha"]).read_bytes(), np.uint8)
    assert {STRANDS_HIGH, STRANDS_LOW} <= set(pixels.tolist()), "ViTMatte's answer reached it"


@pytest.mark.parametrize(
    "change, key",
    [
        (Change.NONE, Key.SAME),
        (Change.FAR_AWAY, Key.SAME),
        (Change.NEXT_TO_IT, Key.CHANGED),
        (Change.ITS_SHAPE, Key.CHANGED),
    ],
    ids=[
        # Planned again from scratch: the same inputs give the same key.
        "unchanged",
        # Its tiles read nothing of FAR: the edge holds.
        "far-change-keeps-it",
        # A new object in its tile changes the trimap there: out of date.
        "near-change-dates-it",
        # Its own shape changed: out of date.
        "own-change-dates-it",
    ],
)
def test_a_check_answers_the_key_a_refine_would(start, tmp_path, change, key):
    w = start(BGBG_TEST_MATTE="strands")
    refined = refine_rows(w, two_apart(), tmp_path, "refined", 1, scope=[NEAR])
    checked = refine_rows(w, two_apart(change), tmp_path, "checked", 2, scope=[NEAR], check=True)
    assert checked["type"] == "seg_edges_check"
    assert probe(w)["runs"]["cuda"] == 1, "a check runs no tile"
    same = by_id(checked)[NEAR]["key"] == by_id(refined)[NEAR]["key"]
    assert (Key.SAME if same else Key.CHANGED) is key


def soft_two_apart(change: Change = Change.NONE) -> Document:
    """two_apart's objects with a soft right edge each: a refined Result's colors go there."""
    document = Document(WIDE, TALL)
    feather = (255,) * 196 + (200, 128, 60, 10)
    grown = (255,) * 198 + (200, 128, 60, 10)
    near = grown if change is Change.ITS_SHAPE else feather
    document.add(
        Row(
            NEAR,
            "Near",
            block(40, 100, len(near) - 2, 200),
            Eye.ON,
            alpha=soft_block(40, 100, near, 200),
        )
    )
    document.add(
        Row(
            FAR,
            "Far",
            block(1960, 100, 198, 200),
            Eye.ON,
            alpha=soft_block(1960, 100, feather, 200),
        )
    )
    return document


def render_colors(w, document, folder, name, rid):
    """seg_render of `document` with a refined Result's colors; the reply."""
    reply, _ = w.ask(
        {
            "op": "seg_render",
            "recipe": compile_recipe(document, AssetStore(folder)).to_json(),
            "input": str(wide_photo(folder)),
            "output": str(folder / f"{name}.png"),
            "bg": "transparent",
            "colors": True,
            "id": rid,
        },
        until={"seg_rendered", "error"},
    )
    assert reply["type"] == "seg_rendered", reply.get("message")
    return reply


def estimate_colors(w, document, folder, rid):
    """seg_colors for `document`; the reply."""
    reply, _ = w.ask(
        {
            "op": "seg_colors",
            "recipe": compile_recipe(document, AssetStore(folder)).to_json(),
            "input": str(wide_photo(folder)),
            "id": rid,
        },
        until={"seg_colors", "error"},
    )
    assert reply["type"] == "seg_colors", reply.get("message")
    return reply


def test_colors_run_on_their_own_and_only_where_the_coverage_changed(start, tmp_path):
    """A render shows only colors already estimated, and says what's pending; seg_colors
    estimates those, and after an edit, only the tiles it reached."""
    w = start()
    first = render_colors(w, soft_two_apart(), tmp_path, "first", 1)
    assert first["colors_pending"] == 2, "two tiles hold soft pixels; the render estimated none"
    assert estimate_colors(w, soft_two_apart(), tmp_path, 2)["solved"] == 2
    assert render_colors(w, soft_two_apart(), tmp_path, "then", 3)["colors_pending"] == 0
    grown = soft_two_apart(Change.ITS_SHAPE)
    edited = render_colors(w, grown, tmp_path, "edited", 4)
    assert edited["colors_pending"] == 1, "NEAR's tile changed; FAR's kept its colors"
    assert estimate_colors(w, grown, tmp_path, 5)["solved"] == 1


def test_finished_colors_stay_current_when_the_cache_holds_only_one_tile(start, tmp_path):
    # One full-width tile with three bytes of color per pixel.
    w = start(BGBG_TEST_COLORS_BYTES=str(TILE * TALL * 3))
    original = soft_two_apart()
    assert estimate_colors(w, original, tmp_path, 1)["solved"] == 2
    shown = render_colors(w, original, tmp_path, "done", 2)
    assert shown["colors_pending"] == 0, "eviction must not keep Save waiting"
    assert estimate_colors(w, original, tmp_path, 3)["solved"] == 0, "both tiles are current"

    grown = soft_two_apart(Change.ITS_SHAPE)
    edited = render_colors(w, grown, tmp_path, "changed", 4)
    assert edited["colors_pending"] == 1, "only the edited tile needs new colors"
    assert estimate_colors(w, grown, tmp_path, 5)["solved"] == 1
    assert render_colors(w, grown, tmp_path, "ready", 6)["colors_pending"] == 0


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
