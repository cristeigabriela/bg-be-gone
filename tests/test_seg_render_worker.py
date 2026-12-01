"""seg_render in the worker: Segment's Result and hatch, on a lane of their own.

The window compiles its document into a recipe (segment_recipe); the worker
renders it (segment_render) beside SAM's requests, so an eye toggle redraws
Result while a Find all holds the model.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageCms

from segment_controller import CutTarget, proposed
from segment_document import WHOLE_PHOTO, Alpha, Chosen, Document, Eye, Loss, Row
from segment_geometry import HitMask
from segment_recipe import AssetStore, compile_recipe
from segment_render import Crops, render_alpha
from segscene import HAT, HAT_CUT, KEPT_SHIRT, LOGO_CUT, PERSON, hat_and_logo_scene
from workerpipe import TESTDATA, WORKER

LAUNCHER = TESTDATA / "standin_seg_worker.py"
SUBJECT = TESTDATA / "subject.png"         # 256 x 256, a dark disc on light grey
DISC = 1


def subject_disc(document: Document, eye: Eye = Eye.ON) -> Document:
    """Add subject-mask.png's disc as a row: its hard pixels, and its feathered edge."""
    mask = np.asarray(Image.open(TESTDATA / "subject-mask.png"))
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    top, bottom, left, right = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    crop = mask[top:bottom, left:right]
    hard = HitMask.from_rows(int(left), int(top), (crop >= 128).tolist())
    alpha = Alpha(int(left), int(top), int(right - left), int(bottom - top), crop.tobytes())
    document.add(Row(DISC, "Disc", hard, eye, alpha=alpha))
    return document


def render_request(document: Document, folder: Path, output: Path, **fields) -> dict:
    recipe = compile_recipe(document, AssetStore(folder))
    return {"op": "seg_render", "recipe": recipe.to_json(), "input": str(SUBJECT),
            "output": str(output), **fields}


LAST_REPLIES = {"seg_rendered", "seg_effect", "seg_objects", "seg_canceled", "error"}


def ended(w, ids):
    """Read replies until each of `ids` has its last one.

    Returns {id: last reply} for every request that ended meanwhile, `ids` or not.
    """
    last = {}
    while not set(ids) <= set(last):
        reply = w.next_reply()
        if reply["type"] in LAST_REPLIES and reply.get("id") is not None:
            last[reply["id"]] = reply
    return last


def test_a_render_is_the_recipes_result_on_the_photo(worker, tmp_path):
    document = subject_disc(Document(256, 256))
    out = tmp_path / "result.png"
    reply, _ = worker.ask(render_request(document, tmp_path, out),
                          until={"seg_rendered", "error"})
    assert reply["type"] == "seg_rendered", reply.get("message")
    recipe = compile_recipe(document, AssetStore(tmp_path))
    assert reply["digest"] == recipe.digest, "the reply names the Result it shows"
    picture = Image.open(out)
    assert picture.mode == "RGBA"
    assert np.array_equal(np.asarray(picture.getchannel("A")), render_alpha(recipe, Crops())), (
        "the file's alpha is the tiled Result, which is the document's")
    source = np.asarray(Image.open(SUBJECT).convert("RGB"))
    shown = np.asarray(picture)[..., :3]
    assert np.array_equal(shown[128, 128], source[128, 128]), "the photo shows through"


def test_a_render_keeps_the_photos_own_transparency(worker, tmp_path):
    """Finding #12: the photo's alpha 0, 128, 255 was saved as 255, 255, 255."""
    source = tmp_path / "transparent.png"
    picture = Image.open(SUBJECT).convert("RGBA")
    ramp = np.tile(np.array([0, 128, 255], np.uint8).repeat(86)[:256], (256, 1))
    picture.putalpha(Image.fromarray(ramp, "L"))
    picture.save(source)
    document = Document(256, 256, source_alpha=Alpha(0, 0, 256, 256, ramp.tobytes()))
    document.set_eye(WHOLE_PHOTO, Eye.ON)
    out = tmp_path / "result.png"
    request = {**render_request(document, tmp_path, out), "input": str(source)}
    reply, _ = worker.ask(request, until={"seg_rendered", "error"})
    assert reply["type"] == "seg_rendered", reply.get("message")
    alpha = np.asarray(Image.open(out).getchannel("A"))
    assert np.array_equal(alpha, ramp), "Result is never more opaque than the photo itself"


def test_a_render_of_a_16_bit_gray_photo_shows_its_grays(worker, tmp_path):
    """Pillow's own conversion clips 16-bit gray: the whole Result came out white."""
    document = Document(256, 256)
    document.set_eye(WHOLE_PHOTO, Eye.ON)
    out = tmp_path / "result.png"
    request = {**render_request(document, tmp_path, out),
               "input": str(TESTDATA / "subject16.tif")}
    reply, _ = worker.ask(request, until={"seg_rendered", "error"})
    assert reply["type"] == "seg_rendered", reply.get("message")
    shown = np.asarray(Image.open(out).convert("RGB")).astype(int)
    # subject16.tif is subject.png's gray, scaled to 16 bits (make_format_fixtures.py).
    gray = np.asarray(Image.open(SUBJECT).convert("L")).astype(int)
    assert np.abs(shown - gray[..., None]).max() <= 1, "each pixel is the photo's own gray"


def test_a_render_keeps_the_inputs_color_profile(worker, tmp_path):
    """The window's input carries the source's profile, and Save keeps it from here."""
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    source = tmp_path / "tagged.png"
    Image.open(SUBJECT).convert("RGB").save(source, icc_profile=profile)
    document = subject_disc(Document(256, 256))
    out = tmp_path / "result.png"
    request = {**render_request(document, tmp_path, out), "input": str(source)}
    reply, _ = worker.ask(request, until={"seg_rendered", "error"})
    assert reply["type"] == "seg_rendered", reply.get("message")
    assert Image.open(out).info.get("icc_profile") == profile


def test_a_render_never_writes_over_an_earlier_attempts_file(worker, tmp_path):
    """A window still reading an older render must never see its file change."""
    out = tmp_path / "taken.png"
    out.write_bytes(b"an older attempt")
    document = subject_disc(Document(256, 256))
    reply, _ = worker.ask(render_request(document, tmp_path, out),
                          until={"seg_rendered", "error"})
    assert reply["type"] == "error", "each attempt writes a path of its own"
    assert out.read_bytes() == b"an older attempt"


def test_the_hatch_reply_names_the_rows_that_still_keep_a_pixel(worker, tmp_path):
    document = hat_and_logo_scene()
    document.restore(PERSON, (HAT_CUT, LOGO_CUT))
    after = proposed(document, CutTarget(PERSON, HAT, Chosen.BY_HAND))
    assert after is not None, "a cut by hand is shaped here, not by the worker"
    assets = AssetStore(tmp_path)
    out = tmp_path / "hatch.effect8"
    reply, _ = worker.ask(
        {"op": "seg_render", "recipe": compile_recipe(document, assets).to_json(),
         "proposed": compile_recipe(after, assets).to_json(), "output": str(out)},
        until={"seg_effect", "error"})
    assert reply["type"] == "seg_effect", reply.get("message")
    assert (reply["box"], reply["removed"], reply["thinned"], reply["kept_by"]) == (
        [0, 0, 4, 1], 2, 1, [KEPT_SHIRT])
    assert list(out.read_bytes()) == [Loss.REMOVED.value, Loss.NONE.value,
                                      Loss.THINNED.value, Loss.REMOVED.value]


@pytest.fixture
def standin(start_worker, tmp_path):
    """The stand-in SAM worker with BGBG_TEST_HOLD set, subject.png loaded."""
    def started(hold):
        w = start_worker({**os.environ, "BGBG_TEST_HOLD": hold},
                         command=[sys.executable, str(LAUNCHER), str(WORKER.parent)])
        reply, _ = w.ask({"op": "seg_load", "input": str(SUBJECT),
                          "maskdir": str(tmp_path / "masks")},
                         until={"seg_ready", "error"})
        assert reply["type"] == "seg_ready", reply.get("message")
        return w
    return started


def wait_for_hold(w, what):
    while True:
        reply = w.next_reply()
        if reply["type"] == "probe_hold" and reply.get("what") == what:
            return


def test_an_eye_toggle_redraws_result_while_a_find_all_holds_sam(standin, tmp_path):
    w = standin("decode")
    scan = w.send({"op": "seg_everything"})
    wait_for_hold(w, "decode")
    document = subject_disc(Document(256, 256), Eye.OFF)
    document.set_eye(DISC, Eye.ON)
    render = w.send(render_request(document, tmp_path, tmp_path / "after-toggle.png"))
    first = ended(w, [render])
    assert first[render]["type"] == "seg_rendered", first[render].get("message")
    assert scan not in first, "Result redrew while the scan still held SAM"
    w.write({"op": "cancel", "id": scan})
    assert ended(w, [scan])[scan]["type"] == "seg_canceled", (
        "the scan was held all along, and stops at its own cancel")


def test_cancelling_a_render_leaves_a_held_find_all_running(standin, tmp_path):
    """Both lanes running: one lane's cancel must never reach the other's request."""
    w = standin("decode,render")
    scan = w.send({"op": "seg_everything"})
    wait_for_hold(w, "decode")
    document = subject_disc(Document(256, 256))
    held = tmp_path / "held.png"
    render = w.send(render_request(document, tmp_path, held))
    wait_for_hold(w, "render")
    w.write({"op": "cancel", "id": render})
    replies = ended(w, [render])
    assert replies[render]["type"] == "seg_canceled" and not held.exists(), (
        "a canceled render stops and leaves no file")
    again = w.send(render_request(document, tmp_path, tmp_path / "again.png"))
    replies.update(ended(w, [again]))
    assert replies[again]["type"] == "seg_rendered", "the render lane takes the next one"
    assert scan not in replies, "the render's cancel didn't stop the scan"
    w.write({"op": "cancel", "id": scan})
    assert ended(w, [scan])[scan]["type"] == "seg_canceled"
