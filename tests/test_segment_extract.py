"""Segment's Save works from the window's masks, with no SAM model loaded.

Its live preview is the same request, so what it shows is the file saved,
alpha matting included.
"""
import io
import shutil

import pytest
from PIL import Image, ImageChops

from workerpipe import BACKGROUND_PIXEL, SUBJECT_PIXEL, TESTDATA, Matting

SUBJECT = TESTDATA / "subject.png"


def test_save_selection_works_with_no_model_loaded(worker, tmp_path):
    """Leaving the Segment page frees the model; the objects found must still save.

    A fresh worker has never loaded SAM, like one after an unload or a restart.
    subject-mask.png covers a disc of radius 48 around subject.png's centre.
    """
    out = tmp_path / "selection.png"
    reply, _ = worker.ask(
        {"op": "seg_extract", "input": str(TESTDATA / "subject.png"),
         "masks": [str(TESTDATA / "subject-mask.png")], "bg": "transparent",
         "output": str(out)},
        until={"seg_extracted", "error"})
    assert reply["type"] == "seg_extracted", "extracting needs only the image and the masks: %s" \
        % reply.get("message")
    alpha = Image.open(out).getchannel("A")
    assert alpha.getpixel(SUBJECT_PIXEL) == 255, "the masked object is kept"
    assert alpha.getpixel(BACKGROUND_PIXEL) == 0, "everything outside the mask is cut away"


@pytest.fixture
def mask(tmp_path):
    """SAM's mask of the subject, in a folder of its own: the mattes go beside it."""
    path = tmp_path / "masks" / "subject-mask.png"
    path.parent.mkdir()
    shutil.copyfile(TESTDATA / "subject-mask.png", path)
    return path


def extract(worker, out, mask, matting):
    """Extract `mask` of subject.png into `out`, as the preview and Save do;
    returns every reply."""
    reply, seen = worker.ask(
        {"op": "seg_extract", "input": str(SUBJECT), "masks": [str(mask)],
         "bg": "transparent", "output": str(out), "matte": matting is Matting.ON},
        until={"seg_extracted", "error"})
    assert reply["type"] == "seg_extracted", reply.get("message")
    return seen


def test_a_matted_extract_is_the_matted_mask_extracted(worker, tmp_path, mask):
    """With matting on, Save writes what matting each mask, then saving, wrote before."""
    reply, _ = worker.ask({"op": "seg_matte", "input": str(SUBJECT), "masks": [str(mask)]},
                          until={"seg_matte", "error"})
    assert reply["type"] == "seg_matte", reply.get("message")
    two_steps, one_step = tmp_path / "two-steps.png", tmp_path / "one-step.png"
    extract(worker, two_steps, reply["masks"][0]["mask"], Matting.OFF)
    extract(worker, one_step, mask, Matting.ON)
    assert one_step.read_bytes() == two_steps.read_bytes(), \
        "the matting is the same, whichever request asks for it"


def test_switching_matting_off_gives_back_sams_edge(worker, tmp_path, mask):
    sam, matted, back = (tmp_path / f"{n}.png" for n in ("sam", "matted", "back"))
    extract(worker, sam, mask, Matting.OFF)
    extract(worker, matted, mask, Matting.ON)
    extract(worker, back, mask, Matting.OFF)
    assert matted.read_bytes() != sam.read_bytes(), "matting changes the edge"
    assert back.read_bytes() == sam.read_bytes(), "the mask itself was never changed"


def test_a_mask_is_matted_once_for_its_picture(worker, tmp_path, mask):
    """The preview mattes it; Save, or switching matting off and on, reuses that."""
    preview, saved = tmp_path / "preview.png", tmp_path / "saved.png"
    first = extract(worker, preview, mask, Matting.ON)
    again = extract(worker, saved, mask, Matting.ON)
    matting = [(r["done"], r["total"]) for r in first if r["type"] == "seg_progress"]
    assert matting == [(0, 1), (1, 1)], \
        "the first one says it's matting the one object, then that it's done"
    assert not [r for r in again if r["type"] == "seg_progress"], \
        "the second one has nothing to matte, so it reports nothing"
    assert saved.read_bytes() == preview.read_bytes(), "and it writes what the first did"


def test_a_mask_written_again_is_matted_again(worker, tmp_path, mask):
    """A changed file is another mask, though its name is the same."""
    extract(worker, tmp_path / "before.png", mask, Matting.ON)
    ImageChops.offset(Image.open(TESTDATA / "subject-mask.png"), 16, 0).save(mask)
    seen = extract(worker, tmp_path / "after.png", mask, Matting.ON)
    assert [r for r in seen if r["type"] == "seg_progress"], "the new mask is matted"


def extract_to(worker, out, png_field):
    """Extract subject.png's mask into `out`, the request with `png_field` added."""
    reply, _ = worker.ask(
        {"op": "seg_extract", "input": str(SUBJECT), "masks": [str(TESTDATA / "subject-mask.png")],
         "bg": "transparent", "output": str(out), **png_field},
        until={"seg_extracted", "error"})
    assert reply["type"] == "seg_extracted", reply.get("message")
    with Image.open(out) as im:
        return im.mode, im.tobytes()


def test_save_selection_keeps_the_default_compression_the_preview_doesnt(worker, tmp_path):
    """Save selection's file may be copied to the user's as it is; the preview only shows."""
    saved, preview = tmp_path / "saved.png", tmp_path / "preview.png"
    pixels = extract_to(worker, saved, {})
    assert extract_to(worker, preview, {"png": "fast"}) == pixels, \
        "the preview shows the same pixels"
    with Image.open(saved) as im:
        again = io.BytesIO()
        im.save(again, "PNG")
    assert saved.read_bytes() == again.getvalue(), "Save's file has Pillow's default compression"
    assert preview.read_bytes() != saved.read_bytes(), "the preview is compressed less"
