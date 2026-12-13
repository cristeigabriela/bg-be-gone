"""seg_refine, seg_matte and SAM's encoder making room on the GPU, in the worker.

Runs testdata/standin_seg_worker.py: the worker with a stand-in SAM whose
masks are its box and clicks, and u2netp standing in for a big model, on a
CPU that plays the GPU.
"""
import enum
import os
import sys

import numpy as np
import pytest
from PIL import Image

import samstandin
from segment_geometry import HitMask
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


def refine(w, **req):
    return w.ask({"op": "seg_refine", **req}, until={"seg_mask", "seg_canceled", "error"})[0]


def ended(w, ids):
    """Read replies until each of `ids` has its last one; return {id: reply}."""
    last = {}
    while set(last) != set(ids):
        reply = w.next_reply()
        if reply.get("id") in ids and reply["type"] in ("seg_mask", "seg_canceled", "error"):
            last[reply["id"]] = reply
    return last


def test_a_box_answers_with_the_object_inside_it(start):
    w = start()
    reply = refine(w, box=BOX)
    assert reply["type"] == "seg_mask", reply.get("message")
    mask = Image.open(reply["mask"])
    assert mask.getpixel((128, 128)) == 255, "inside the box is the object"
    assert mask.getpixel((10, 10)) == 0, "outside it is not"
    assert probe(w)["decodes"] == 1, "one request, one decoder run"


def test_a_refine_step_starts_from_the_objects_own_mask(start):
    w = start()
    found = refine(w, box=BOX)
    reply = refine(w, points=[[70, 70, 0]], box=BOX, mask=found["mask"])
    assert probe(w)["last_has_mask_input"] == 1.0, "the object's mask starts the decode"
    assert Image.open(reply["mask"]).getpixel((70, 70)) == 0, "the removing click took its part"


def test_a_model_without_a_mask_input_says_it_left_the_mask_out(start):
    w = start(BGBG_TEST_NO_MASK_INPUT="1")
    assert w.loaded["prompts"] == ["box", "points"], "the window hears it can't, up front"
    first = refine(w, box=BOX)
    reply = refine(w, box=BOX, mask=first["mask"])
    assert reply["type"] == "seg_mask", "the box still decodes"
    assert reply["ignored"] == ["mask"], "and the reply says what was left out"


def test_while_a_box_is_dragged_only_the_newest_decode_answers(start, tmp_path):
    """Each drag step cancels the one before: the running one writes no mask,
    a queued one is skipped, the last one answers."""
    w = start(BGBG_TEST_HOLD="decode")
    running = w.send({"op": "seg_refine", "box": BOX})
    assert w.next_reply()["type"] == "probe_hold", "the first decode is running"
    queued = w.send({"op": "seg_refine", "box": [60, 60, 190, 190]})
    w.write({"op": "cancel", "id": queued})
    newest = w.send({"op": "seg_refine", "box": [50, 50, 180, 180]})
    w.write({"op": "cancel", "id": running})
    last = ended(w, [running, queued, newest])
    assert last[running]["type"] == "seg_canceled", "the running decode is dropped"
    assert last[queued]["type"] == "seg_canceled", "the queued one is skipped"
    assert last[newest]["type"] == "seg_mask", "the newest answers"
    assert not (tmp_path / f"r{running}.png").exists(), "a cancelled decode writes no mask"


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


def test_clicks_still_work_after_the_encoder_made_room(start, tmp_path):
    w = start(BGBG_TEST_FREE_MIB="1000")
    w.ask({"op": "single", "model": "u2netp", "input": str(IMAGE),
           "output": str(tmp_path / "single.png")}, until={"done_single", "error"})
    assert refine(w, box=BOX)["type"] == "seg_mask", "clicks need only the decoder"


def test_matting_answers_with_each_objects_mask(start):
    """It needs no model: the picture and the masks."""
    w = start()
    mask = str(TESTDATA / "subject-mask.png")
    reply, _ = w.ask({"op": "seg_matte", "masks": [mask]}, until={"seg_matte", "error"})
    assert reply["type"] == "seg_matte", reply.get("message")
    matted = reply["masks"][0]
    assert matted["source"] == mask, "each result names the mask it came from"
    alpha = Image.open(matted["mask"])
    assert alpha.getpixel((128, 128)) == 255, "the middle stays kept"
    assert alpha.getpixel((8, 8)) == 0, "far outside stays cut"


def test_a_cancel_stops_the_matting_between_objects(start, tmp_path):
    w = start(BGBG_TEST_HOLD="matte")
    mask = str(TESTDATA / "subject-mask.png")
    rid = w.send({"op": "seg_matte", "masks": [mask, mask]})
    while w.next_reply()["type"] != "probe_hold":
        pass
    w.write({"op": "cancel", "id": rid})
    reply = w.next_reply()
    assert (reply["type"], reply["id"]) == ("seg_canceled", rid), "it ends at the cancel"
    assert not (tmp_path / f"matte{rid}_1.png").exists(), "the second object isn't matted"


def test_a_cancel_stops_a_matted_save_between_objects(start, tmp_path):
    """Save selection with matting on mattes first; Esc stops it, and nothing is written."""
    w = start(BGBG_TEST_HOLD="matte")
    first, second = str(TESTDATA / "subject-mask.png"), str(tmp_path / "second-mask.png")
    Image.open(first).transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(second)
    out = tmp_path / "selection.png"
    rid = w.send({"op": "seg_extract", "masks": [first, second], "bg": "transparent",
                  "output": str(out), "matte": True})
    while w.next_reply()["type"] != "probe_hold":
        pass
    w.write({"op": "cancel", "id": rid})
    reply = w.next_reply()
    assert (reply["type"], reply["id"]) == ("seg_canceled", rid), "it ends at the cancel"
    assert not (tmp_path / f"matte{rid}_1.png").exists(), "the second object isn't matted"
    assert not out.exists(), "nothing is saved"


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


def test_a_draft_says_so(start):
    """The window scales a draft's smaller mask over the image, and asks again in full."""
    w = start()
    reply = refine(w, box=BOX, draft=True)
    assert reply["type"] == "seg_mask", reply.get("message")
    assert reply.get("draft") is True, "the reply marks the draft"


def test_a_model_that_fails_on_the_next_image_is_let_go_before_the_next_pick(start, tmp_path):
    """Its VRAM must be free when the fresh pick probes it and loads another."""
    w = start(BGBG_TEST_FAIL_REENCODE="1")
    reply, _ = w.ask({"op": "seg_load", "input": str(IMAGE), "maskdir": str(tmp_path)},
                     until={"seg_ready", "error"})
    assert reply["type"] == "seg_ready", reply.get("message")
    assert probe(w)["alive_at_pick"] == [0, 0], \
        "the model that failed was gone when the next one was picked"


def test_a_pytorch_that_cant_start_leaves_sam_on_onnx_runtime_and_says_why(start, tmp_path):
    """Automatic picks PyTorch when it's installed; the stand-in torch has no GPU."""
    fake_torch = TESTDATA / "fake_torch"
    env = {"PYTHONPATH": os.pathsep.join([str(fake_torch), os.environ.get("PYTHONPATH", "")]),
           "BGBG_PROFILE": str(tmp_path / "no-profile.json")}
    w = start(**env)
    assert w.ready["engine"] == "torch", "Automatic prefers the PyTorch it finds"
    assert w.loaded["engine"] == "ort", "SAM still loaded, on ONNX Runtime"
    assert probe(w)["torch_offered"] == [False], "PyTorch wasn't offered a model it can't run"
    log = w.log_text()
    assert "sees no ROCm or CUDA GPU" in log and "Using ONNX Runtime" in log, \
        "the user is told why, once"


def test_a_full_box_reply_publishes_exact_hit_data_next_to_its_feathered_alpha(start):
    reply = refine(start(), box=BOX)
    mask = HitMask.read(reply["hit"])
    assert mask.covers(128, 128), "the box's centre is inside the object"
    assert not mask.covers(10, 10), "a corner outside the box is not"
    assert mask.area == reply["hit"]["area"]
    width, height = reply["alpha"]["box"][2:]
    with open(reply["alpha"]["path"], "rb") as stream:
        assert len(stream.read()) == width * height, "the soft crop is one byte a pixel"


class Speck(enum.Enum):
    DROPPED = "dropped"
    KEPT = "kept"


@pytest.mark.parametrize("fields, speck", [
    # Left out: cleanup is on, as it always was.
    pytest.param({}, Speck.DROPPED, id="default"),
    # The settings row off.
    pytest.param({"cleanup": False}, Speck.KEPT, id="off"),
])
def test_a_decode_keeps_its_specks_only_when_cleanup_is_off(start, tmp_path, fields, speck):
    start_mask = Image.new("L", (256, 256))
    start_mask.paste(255, (64, 64, 192, 192))
    start_mask.paste(255, (8, 8, 16, 16))         # a speck, which the stand-in decodes as is
    start_mask.save(tmp_path / "flawed.png")
    reply = refine(start(), mask=str(tmp_path / "flawed.png"), **fields)
    mask = Image.open(reply["mask"])
    assert (Speck.KEPT if mask.getpixel((12, 12)) else Speck.DROPPED) is speck
    assert mask.getpixel((128, 128)) == 255, "the object stays either way"


class Edge(enum.Enum):
    """What an unsure edge looks like in the mask the worker wrote."""

    STRAIGHT = "straight"    # every row goes from in to out once
    DOTTED = "dotted"        # some row goes in and out again: the checker's dots


# BOX's object ends at x 192, in image px and in 256-space alike (the image
# is 256 px). SAM is unsure of that edge over FRINGE, and the test looks at
# FRINGE_BAND, the part of it clear of its sides.
FRINGE = "180,80,204,180"
FRINGE_BAND = (slice(90, 170), slice(182, 202))


@pytest.mark.parametrize("fields, edge", [
    # Left out: smoothing is on.
    pytest.param({}, Edge.STRAIGHT, id="default"),
    # The settings row off.
    pytest.param({"smooth": False}, Edge.DOTTED, id="off"),
])
def test_a_decode_keeps_its_dotted_edge_only_when_smoothing_is_off(start, fields, edge):
    reply = refine(start(BGBG_TEST_FRINGE=FRINGE), box=BOX, **fields)
    mask = np.asarray(Image.open(reply["mask"])) >= 128
    band = mask[FRINGE_BAND]
    crossings = np.count_nonzero(band[:, 1:] != band[:, :-1], axis=1)
    assert (Edge.STRAIGHT if (crossings == 1).all() else Edge.DOTTED) is edge


def find(w, **req):
    return w.ask({"op": "seg_refine", "purpose": "find", **req},
                 until={"seg_found", "seg_canceled", "error"})[0]


def test_a_find_answers_every_candidate_largest_first_from_one_decode(start):
    w = start()
    reply = find(w, box=BOX)
    assert reply["type"] == "seg_found", reply.get("message")
    areas = [c["area"] for c in reply["candidates"]]
    assert areas == sorted(areas, reverse=True) and len(set(areas)) == 3, \
        "SAM 2.1's three masks, largest first, as Objects here lists them"
    assert probe(w)["decodes"] == 1, "the alternates come from the same decoder run"
    for candidate in reply["candidates"]:
        assert HitMask.read(candidate["hit"]).area == candidate["area"], \
            "each candidate is a mask the window can pick and nest with"


def test_a_finds_best_is_the_best_scored_not_the_largest(start):
    reply = find(start(), box=BOX)
    candidates = reply["candidates"]
    best = candidates[reply["best_index"]]
    assert best["score"] == max(c["score"] for c in candidates), "the model's own pick"
    assert best["output"] == 1, "the stand-in scores its second mask highest"
    assert reply["best_index"] != 0, "a larger alternate doesn't win on size"


def test_a_finds_best_is_the_mask_click_to_select_gets(start):
    w = start()
    selected = Image.open(refine(w, box=BOX)["mask"])
    found = find(w, box=BOX)
    best = Image.open(found["candidates"][found["best_index"]]["mask"])
    assert best.tobytes() == selected.tobytes(), \
        "the find keeps what a click keeps today"


def test_a_mobilesam_find_answers_its_one_mask(start):
    reply = find(start(BGBG_TEST_FAMILY="sam1"), box=BOX)
    assert [c["output"] for c in reply["candidates"]] == [0], "none is made up"
    assert reply["best_index"] == 0


def test_a_find_that_finds_nothing_says_so_without_an_error(start):
    """'Nothing found here · try a box' is only for a decode that worked."""
    reply = find(start(), box=[300, 300, 400, 400])     # wholly past the 256 px image
    assert reply["type"] == "seg_found", "the decode worked"
    assert (reply["candidates"], reply["best_index"]) == ([], None), "and found nothing"


def test_a_find_that_cant_decode_is_an_error_with_its_cause(start):
    reply = find(start())
    assert reply["type"] == "error", "no prompt is a failure, not an empty find"
    assert reply["message"], "its cause, for the mark's Retry"


def test_a_cancelled_find_writes_no_candidate(start, tmp_path):
    w = start(BGBG_TEST_HOLD="decode")
    rid = w.send({"op": "seg_refine", "purpose": "find", "box": BOX})
    while w.next_reply()["type"] != "probe_hold":
        pass
    w.write({"op": "cancel", "id": rid})
    reply = w.next_reply()
    assert (reply["type"], reply["id"]) == ("seg_canceled", rid), "it ends at the cancel"
    assert not list(tmp_path.glob(f"r{rid}_*.png")), "no candidate is published"


def test_a_draft_find_answers_one_quick_mask(start):
    """While a box is dragged, a find's drafts are previews, as Click to select's are."""
    reply = refine(start(), purpose="find", box=BOX, draft=True)
    assert (reply.get("type"), reply.get("draft")) == ("seg_mask", True)


KEEP, REMOVE = [100, 100, 1], [150, 150, 0]


class Prior(enum.Enum):
    """What a decode started from."""

    NONE = "none"
    LOGITS = "the decode before's own logits"
    PNG = "the object's PNG, rebuilt as logits"


def started_from(w):
    seen = probe(w)
    if not seen["last_has_mask_input"]:
        return Prior.NONE
    return Prior.LOGITS if seen["last_mask_input_peak"] == samstandin.ON else Prior.PNG


def test_a_corrective_click_starts_from_the_logits_of_the_decode_it_corrects(start):
    """Meta's interactive recipe: a removing click then takes its part out of the mask shown."""
    w = start()
    first = refine(w, points=[KEEP])
    refine(w, points=[KEEP, REMOVE], after=first["mask"])
    assert started_from(w) is Prior.LOGITS


@pytest.mark.parametrize("first, then", [
    # A click taken back: the decode before answered more clicks than this one.
    pytest.param({"points": [KEEP, REMOVE]}, {"points": [KEEP]}, id="click-taken-back"),
    # Another first click: the same count, other clicks.
    pytest.param({"points": [KEEP]}, {"points": [REMOVE, KEEP]}, id="other-clicks"),
    # A new box: the decode before was for another one.
    pytest.param({"box": BOX}, {"box": [60, 60, 190, 190], "points": [KEEP]}, id="new-box"),
])
def test_a_decode_that_isnt_a_corrective_click_starts_afresh(start, first, then):
    w = start()
    shown = refine(w, **first)
    refine(w, after=shown["mask"], **then)
    assert started_from(w) is Prior.NONE


def test_a_refine_step_after_the_first_starts_from_the_last_steps_logits(start):
    """Refine rebuilt its start from the object's feathered PNG every step."""
    w = start()
    found = refine(w, box=BOX)["mask"]
    step = refine(w, points=[KEEP], box=BOX, mask=found)
    assert started_from(w) is Prior.PNG, "the first step has only the object's PNG"
    refine(w, points=[KEEP, REMOVE], box=BOX, mask=found, after=step["mask"])
    assert started_from(w) is Prior.LOGITS, "the next starts from the step it corrects"


def test_a_correction_does_not_need_the_original_png_once_the_step_is_known(start):
    w = start()
    found = refine(w, box=BOX)["mask"]
    step = refine(w, points=[KEEP], box=BOX, mask=found)
    os.remove(found)
    reply = refine(w, points=[KEEP, REMOVE], box=BOX, mask=found, after=step["mask"])
    assert reply["type"] == "seg_mask", "the previous step is enough to correct the object"
    assert started_from(w) is Prior.LOGITS, "the correction starts from the mask shown"


def test_a_changed_box_still_uses_the_original_png(start):
    w = start()
    found = refine(w, box=BOX)["mask"]
    step = refine(w, points=[KEEP], box=BOX, mask=found)
    refine(w, points=[KEEP, REMOVE], box=[60, 60, 190, 190], mask=found, after=step["mask"])
    assert started_from(w) is Prior.PNG, "a different box invalidates the previous step"


def test_a_missing_original_is_still_an_error_without_a_matching_step(start):
    w = start()
    found = refine(w, box=BOX)["mask"]
    step = refine(w, points=[KEEP], box=BOX, mask=found)
    os.remove(found)
    reply = refine(w, points=[REMOVE], box=BOX, mask=found, after=step["mask"])
    assert reply["type"] == "error", "a different first click needs the original mask"


def test_a_draft_leaves_no_logits_to_start_from(start):
    """A draft's mask is smaller than the image: it's no step to correct."""
    w = start()
    draft = refine(w, box=BOX, draft=True)
    refine(w, box=BOX, points=[KEEP], after=draft["mask"])
    assert started_from(w) is Prior.NONE


def test_the_next_image_forgets_the_last_ones_decodes(start, tmp_path):
    w = start()
    first = refine(w, points=[KEEP])
    w.ask({"op": "seg_load", "input": str(IMAGE), "maskdir": str(tmp_path)},
          until={"seg_ready", "error"})
    refine(w, points=[KEEP, REMOVE], after=first["mask"])
    assert started_from(w) is Prior.NONE, "its logits are another image's"
