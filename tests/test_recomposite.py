"""Re-compositing a kept result onto another background, over the worker's pipe.

The result must be the file Generate writes with the same settings, so a
live change of background, or of alpha matting, is indistinguishable from
generating again. u2netp on the CPU is deterministic, so two Generates of
one input agree.
"""
import enum
import io
import shutil

import pytest
from PIL import Image

from workerpipe import TESTDATA, Matting

SUBJECT = TESTDATA / "subject.png"
ANIMATION = TESTDATA / "animated.webp"
GREEN = "#00b140"


class Preview(enum.Enum):
    """Whether a request asks for the checkered preview of a transparent result."""

    DEFAULT = "default"      # the field left out: Batch's Output card, older frontends
    SKIPPED = "skipped"      # "preview": false, as Single sends for a still


class Png(enum.Enum):
    """How hard a request asks its PNGs to be compressed."""

    SAVED = "saved"          # the field left out: as a file the user keeps
    FAST = "fast"            # "png": "fast", as Single sends: only the window reads them


def _with(req, preview, png=Png.SAVED):
    if preview is Preview.SKIPPED:
        req = {**req, "preview": False}
    return {**req, "png": "fast"} if png is Png.FAST else req


def generate_reply(worker, out, bg, keep=None, preview=Preview.DEFAULT, blur=20,
                   matting=Matting.OFF, png=Png.SAVED):
    """Generate `SUBJECT` onto `bg` at `out`; the done_single reply."""
    req = {"op": "single", "model": "u2netp", "id": 1, "input": str(SUBJECT),
           "output": str(out), "bg": bg, "blur": blur, "alpha": matting is Matting.ON}
    if keep is not None:
        req["keep_dir"] = str(keep)
    reply, _ = worker.ask(_with(req, preview, png), until={"done_single", "error"})
    assert reply["type"] == "done_single", reply.get("message")
    return reply


def generate(worker, tmp_path, name, bg, blur=20, preview=Preview.DEFAULT,
             matting=Matting.OFF, png=Png.SAVED):
    """Generate with `bg`, keeping what recomposite needs; returns (output, keep folder)."""
    out, keep = tmp_path / f"{name}.png", tmp_path / f"{name}-kept"
    generate_reply(worker, out, bg, keep, preview, blur, matting, png)
    return out, keep


def recomposite_reply(worker, out, keep, bg, preview=Preview.DEFAULT, blur=20,
                      matting=Matting.OFF, png=Png.SAVED):
    reply, _ = worker.ask(
        _with({"op": "recomposite", "id": 2, "keep_dir": str(keep), "output": str(out),
               "bg": bg, "blur": blur, "alpha": matting is Matting.ON}, preview, png),
        until={"recomposited", "error"})
    assert reply["type"] == "recomposited", reply.get("message")
    return reply


def recomposite(worker, tmp_path, name, keep, bg, blur=20, preview=Preview.DEFAULT,
                matting=Matting.OFF, png=Png.SAVED):
    out = tmp_path / f"{name}.png"
    recomposite_reply(worker, out, keep, bg, preview, blur, matting, png)
    return out


PNGS = pytest.mark.parametrize("png", [
    Png.SAVED,
    # As Single asks: compressed less, and still the same file both ways.
    Png.FAST,
], ids=["saved", "fast"])


@pytest.mark.parametrize(
    "bg, blur",
    [
        # A colour, flattened.
        (GREEN, 20),
        # The blurred picture, at the default strength and at a strong one.
        ("blur", 20),
        ("blur", 80),
    ],
    ids=["colour", "blur", "strong blur"],
)
@PNGS
def test_a_recomposite_is_the_file_generate_writes(worker, tmp_path, bg, blur, png):
    """What's kept comes from a transparent Generate; the background comes later."""
    fresh, _ = generate(worker, tmp_path, "fresh", bg, blur, png=png)
    _, keep = generate(worker, tmp_path, "transparent", "transparent", png=png)
    live = recomposite(worker, tmp_path, "live", keep, bg, blur, png=png)
    assert live.read_bytes() == fresh.read_bytes(), \
        "the same cut-out and settings give the same file, byte for byte"


PREVIEWS = pytest.mark.parametrize("preview", [
    Preview.DEFAULT,
    # As Single asks: back to transparent is then a copy of the kept cut-out.
    Preview.SKIPPED,
], ids=["with a preview", "without one"])


@PREVIEWS
@PNGS
def test_transparent_to_colour_to_blur_and_back_is_the_original(worker, tmp_path, preview, png):
    original, keep = generate(worker, tmp_path, "original", "transparent", preview=preview,
                              png=png)
    recomposite(worker, tmp_path, "green", keep, GREEN, preview=preview, png=png)
    recomposite(worker, tmp_path, "blurred", keep, "blur", preview=preview, png=png)
    back = recomposite(worker, tmp_path, "back", keep, "transparent", preview=preview, png=png)
    assert back.read_bytes() == original.read_bytes(), \
        "going round the backgrounds leaves the transparent result as it was"


@pytest.mark.parametrize(
    "generated, switched",
    [
        # Generated without matting, then switched on: the kept mask is matted.
        (Matting.OFF, Matting.ON),
        # Generated with matting, then switched off: the kept mask, as is.
        (Matting.ON, Matting.OFF),
    ],
    ids=["on", "off"],
)
def test_switching_alpha_matting_is_the_file_generate_writes(
        worker, tmp_path, generated, switched):
    fresh, _ = generate(worker, tmp_path, "fresh", GREEN, matting=switched)
    _, keep = generate(worker, tmp_path, "kept", "transparent", matting=generated)
    live = recomposite(worker, tmp_path, "live", keep, GREEN, matting=switched)
    assert live.read_bytes() == fresh.read_bytes(), \
        "the kept mask, matted or not, gives the file a Generate with that setting writes"


def test_alpha_matting_on_and_off_again_is_the_original(worker, tmp_path):
    original, keep = generate(worker, tmp_path, "original", "transparent")
    matted = recomposite(worker, tmp_path, "matted", keep, "transparent", matting=Matting.ON)
    assert matted.read_bytes() != original.read_bytes(), "matting changes the edges"
    back = recomposite(worker, tmp_path, "back", keep, "transparent")
    assert back.read_bytes() == original.read_bytes(), \
        "switching matting off gives back the model's own edges"


@PNGS
def test_a_kept_transparent_result_is_the_file_a_plain_generate_writes(worker, tmp_path, png):
    """With a keep folder, the result is a copy of the kept cut-out's PNG."""
    plain = tmp_path / "plain.png"
    generate_reply(worker, plain, "transparent", png=png)
    kept, _ = generate(worker, tmp_path, "kept", "transparent", preview=Preview.SKIPPED, png=png)
    assert kept.read_bytes() == plain.read_bytes(), "the same bytes as encoding it again"


def reencoded(path):
    """`path`'s pixels, encoded again with Pillow's defaults, as a saved file always was."""
    with Image.open(path) as im:
        im.load()
        out = io.BytesIO()
        im.save(out, "PNG")
    return out.getvalue()


@pytest.mark.parametrize("bg", ["transparent", GREEN], ids=["transparent", "colour"])
def test_a_request_that_doesnt_ask_for_fast_pngs_writes_them_as_before(worker, tmp_path, bg):
    """Batch's art, older frontends: the field left out keeps Pillow's default compression."""
    out, keep = generate(worker, tmp_path, "result", bg)
    for path in (out, keep / "picture.png", keep / "cutout.png"):
        assert path.read_bytes() == reencoded(path), f"{path.name} has the default compression"


@pytest.mark.parametrize("bg", ["transparent", GREEN], ids=["transparent", "colour"])
def test_fast_pngs_are_the_same_pixels_compressed_less(worker, tmp_path, bg):
    saved, saved_keep = generate(worker, tmp_path, "saved", bg)
    fast, fast_keep = generate(worker, tmp_path, "fast", bg, png=Png.FAST)
    for a, b in ((saved, fast), (saved_keep / "picture.png", fast_keep / "picture.png"),
                 (saved_keep / "cutout.png", fast_keep / "cutout.png")):
        with Image.open(a) as x, Image.open(b) as y:
            assert (x.mode, x.tobytes()) == (y.mode, y.tobytes()), f"{b.name}: the same pixels"
        assert a.read_bytes() != b.read_bytes(), f"{b.name} is encoded another way"


def test_back_to_transparent_without_fast_pngs_is_not_a_copy_of_a_fast_cutout(worker, tmp_path):
    """A cut-out kept fast is the wrong bytes for a request that wants a saved file's."""
    plain = tmp_path / "plain.png"
    generate_reply(worker, plain, "transparent")
    _, keep = generate(worker, tmp_path, "kept", "transparent", preview=Preview.SKIPPED,
                       png=Png.FAST)
    back = recomposite(worker, tmp_path, "back", keep, "transparent", preview=Preview.SKIPPED)
    assert back.read_bytes() == plain.read_bytes(), "encoded as a saved file, not copied"


def test_a_kept_transparent_result_named_webp_is_a_webp(worker, tmp_path):
    """A copy of the kept PNG would be a PNG under a WebP name."""
    out = tmp_path / "result.webp"
    generate_reply(worker, out, "transparent", keep=tmp_path / "kept")
    with Image.open(out) as im:
        assert im.format == "WEBP", "the output's name still picks its format"


@pytest.mark.parametrize("bg", ["transparent", GREEN], ids=["transparent", "colour"])
def test_without_a_preview_a_generate_names_its_output_and_writes_no_checkered_copy(
        worker, tmp_path, bg):
    out = tmp_path / "result.png"
    reply = generate_reply(worker, out, bg, keep=tmp_path / "kept", preview=Preview.SKIPPED)
    assert reply["preview"] == str(out), "the output stands in for the preview"
    assert not (tmp_path / "result.png.preview.png").exists(), "no checkered copy is made"


def test_by_default_a_transparent_generate_still_writes_its_checkered_preview(worker, tmp_path):
    """Older frontends show it; the field left out keeps it."""
    out = tmp_path / "result.png"
    reply = generate_reply(worker, out, "transparent", keep=tmp_path / "kept")
    assert reply["preview"] == str(out) + ".preview.png", "the preview is a file of its own"
    with Image.open(reply["preview"]) as im:
        assert im.mode == "RGB", "a checkered copy, flattened"


@pytest.mark.parametrize("bg", ["transparent", GREEN], ids=["transparent", "colour"])
def test_without_a_preview_a_still_recomposite_names_its_output(worker, tmp_path, bg):
    _, keep = generate(worker, tmp_path, "original", "transparent", preview=Preview.SKIPPED)
    out = tmp_path / "live.png"
    reply = recomposite_reply(worker, out, keep, bg, preview=Preview.SKIPPED)
    assert reply["preview"] == str(out), "the output stands in for the preview, never null"
    assert not (tmp_path / "live.png.preview.png").exists(), "no checkered copy is made"


def test_a_kept_cutout_written_over_is_composed_again_not_copied(worker, tmp_path):
    """A Generate onto a colour whose output is the kept cut-out's own name
    leaves an RGB picture there; back to transparent must be what the decode
    and encode make of it, as before, not a copy of that RGB file."""
    keep = tmp_path / "kept"
    generate_reply(worker, keep / "cutout.png", GREEN, keep=keep, preview=Preview.SKIPPED)
    copied = recomposite(worker, tmp_path, "skipped", keep, "transparent",
                         preview=Preview.SKIPPED)
    composed = recomposite(worker, tmp_path, "default", keep, "transparent")
    assert copied.read_bytes() == composed.read_bytes(), "the file the old path writes"
    with Image.open(copied) as im:
        assert im.mode == "RGBA", "a transparent result, as the decode makes it"


def gif(worker, tmp_path, name, bg, keep=None, matting=Matting.OFF):
    out = tmp_path / f"{name}.webp"
    req = {"op": "gif", "model": "u2netp", "id": 3, "input": str(ANIMATION),
           "output": str(out), "bg": bg, "alpha": matting is Matting.ON}
    if keep:
        req["keep_dir"] = str(keep)
    reply, _ = worker.ask(req, until={"gif_done", "error"})
    assert reply["type"] == "gif_done", reply.get("message")
    return out


def assert_same_frames(live, fresh, why):
    with Image.open(live) as a, Image.open(fresh) as b:
        assert a.n_frames == b.n_frames == 3, "every frame is recomposed"
        for i in range(a.n_frames):
            a.seek(i)
            b.seek(i)
            assert a.convert("RGBA").tobytes() == b.convert("RGBA").tobytes(), \
                f"frame {i} is the frame Generate writes {why}"


def test_an_animation_recomposite_is_the_animation_generate_writes(worker, tmp_path):
    fresh = gif(worker, tmp_path, "fresh", GREEN)
    keep = tmp_path / "kept"
    gif(worker, tmp_path, "transparent", "transparent", keep)
    live = tmp_path / "live.webp"
    reply, seen = worker.ask(
        {"op": "recomposite", "id": 4, "keep_dir": str(keep), "input": str(ANIMATION),
         "output": str(live), "bg": GREEN},
        until={"recomposited", "error"})
    assert reply["type"] == "recomposited", reply.get("message")
    progress = [r["done"] for r in seen if r.get("type") == "gif_progress"]
    assert progress == [0, 1, 2, 3], "every frame is reported, so the footer bar moves"
    assert_same_frames(live, fresh, "on that background")


def test_an_animation_switched_to_alpha_matting_is_the_animation_generate_writes(
        worker, tmp_path):
    """Each frame's kept mask is matted, as a Generate with matting on mattes it."""
    fresh = gif(worker, tmp_path, "fresh", GREEN, matting=Matting.ON)
    keep = tmp_path / "kept"
    gif(worker, tmp_path, "transparent", "transparent", keep)
    live = tmp_path / "live.webp"
    reply, _ = worker.ask(
        {"op": "recomposite", "id": 4, "keep_dir": str(keep), "input": str(ANIMATION),
         "output": str(live), "bg": GREEN, "alpha": True},
        until={"recomposited", "error"})
    assert reply["type"] == "recomposited", reply.get("message")
    assert_same_frames(live, fresh, "with alpha matting")



def test_an_animation_recomposite_keeps_its_preview_without_one_asked(worker, tmp_path):
    """Single sends "preview": false only for a still, but the worker mustn't
    trust that: a frontend whose GdkPixbuf can't play WebP shows the first
    frame's PNG instead."""
    keep = tmp_path / "kept"
    gif(worker, tmp_path, "transparent", "transparent", keep)
    live = tmp_path / "live.webp"
    reply, _ = worker.ask(
        {"op": "recomposite", "id": 4, "keep_dir": str(keep), "input": str(ANIMATION),
         "output": str(live), "bg": GREEN, "preview": False},
        until={"recomposited", "error"})
    assert reply["type"] == "recomposited", reply.get("message")
    with Image.open(reply["preview"]) as im:
        assert im.format == "PNG", "the first frame, as a PNG every GdkPixbuf reads"


def test_an_animation_whose_source_changed_is_not_recomposited(worker, tmp_path):
    """The kept cut-outs belong to the frames as they were; another file's
    frames would get them wrong."""
    source = tmp_path / "moving.webp"
    shutil.copyfile(ANIMATION, source)
    keep = tmp_path / "kept"
    out = tmp_path / "transparent.webp"
    reply, _ = worker.ask(
        {"op": "gif", "model": "u2netp", "id": 3, "input": str(source), "output": str(out),
         "bg": "transparent", "keep_dir": str(keep)},
        until={"gif_done", "error"})
    assert reply["type"] == "gif_done", reply.get("message")
    shutil.copyfile(SUBJECT, source)                 # the file changes on disk
    live = tmp_path / "live.webp"
    reply, _ = worker.ask(
        {"op": "recomposite", "id": 4, "keep_dir": str(keep), "input": str(source),
         "output": str(live), "bg": GREEN},
        until={"recomposited", "error"})
    assert reply["type"] == "error", "a changed source isn't recomposited"
    assert reply["message"] == "The original file changed; press Generate again.", \
        "the user learns why, and what to do"
    assert not live.exists(), "nothing is written"
