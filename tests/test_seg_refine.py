"""SamSession.decode: clicks, a box and a starting mask, on a stand-in decoder.

samstandin.py's decoder records what it is fed; its masks are the box,
squares around clicks, and the starting mask, so results can be predicted.
The candidate tests run it on both engines: ONNX Runtime's, and PyTorch's
through samstandin_torch.py.
"""
import enum

import numpy as np
import pytest
from PIL import Image

import samstandin
import segmentation as seg

# 400x300: 1024-space is 1024x768, so the decoder's 256x256 mask has the
# image in its top-left 256x192 and padding below.
SIZE = (400, 300)
SCALE = 1024 / 400


class Engine(enum.Enum):
    """Which engine runs the stand-in decoder."""

    ORT = "ort"
    TORCH = "torch"


# Every SAM 2.1 candidate test runs on both; PyTorch's is skipped where it isn't installed.
ENGINES = pytest.mark.parametrize("engine", [
    pytest.param(Engine.ORT, id="ort"),
    pytest.param(Engine.TORCH, id="torch"),
])


def encoded(family="sam2", **kw):
    session, counts = samstandin.session(family, **kw)
    session.encode(Image.new("RGB", SIZE))
    return session, counts


def encoded_on(engine, **kw):
    """A SAM 2.1 stand-in session on `engine`, encoded; returns (session, Counts)."""
    if engine is Engine.ORT:
        return encoded(**kw)
    pytest.importorskip("torch")
    import samstandin_torch
    session, counts = samstandin_torch.session(**kw)
    session.encode(Image.new("RGB", SIZE))
    return session, counts


def test_a_box_goes_to_the_decoder_as_its_two_corners():
    session, counts = encoded()
    decoded = session.decode(box=(100, 50, 300, 250))
    assert len(counts.decoder_calls) == 1, "one decode answers one request"
    fed = counts.decoder_calls[0]
    # No padding point: SAM 2's graph adds its one, as Meta's predictor does.
    assert fed["point_labels"][0].tolist() == [2.0, 3.0], \
        "SAM's labels for a box: 2 for the top-left corner, 3 for the bottom-right"
    assert np.allclose(fed["point_coords"][0, :2], [[100 * SCALE, 50 * SCALE],
                                                    [300 * SCALE, 250 * SCALE]]), \
        "the corners are scaled into the decoder's 1024-space"
    mask = session.full_mask(decoded)
    assert mask[150, 200] and not mask[20, 20], "the mask is the box's object"


def test_clicks_keep_their_labels_next_to_the_box():
    session, counts = encoded()
    decoded = session.decode([(200, 150), (120, 70)], [1, 0], box=(100, 50, 300, 250))
    fed = counts.decoder_calls[0]
    assert fed["point_labels"][0].tolist() == [1.0, 0.0, 2.0, 3.0], \
        "a removing click stays 0, so SAM cuts that part out"
    mask = session.full_mask(decoded)
    assert not mask[70, 120], "the removed part is out of the mask"
    assert mask[150, 200], "the rest of the box stays in"


def test_a_starting_mask_becomes_logits_over_the_images_part_of_the_decoders_mask():
    session, counts = encoded()
    alpha = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    alpha[200:300, 40:120] = 255         # on the image's bottom edge
    session.decode(prior=session.prior_from_mask(alpha))
    fed = counts.decoder_calls[0]
    logits = fed["mask_input"][0, 0]
    assert fed["has_mask_input"].tolist() == [1.0], "the decoder is told to use it"
    assert logits.shape == (256, 256), "the decoder takes a 256x256 mask"
    # 1024-space px / 4: the object at x 40-120, y 200-300 -> 256-space x 25-77, y 128-192.
    assert logits[150, 50] == pytest.approx(10.0), "inside the object is +10"
    assert logits[150, 150] == pytest.approx(-10.0), "the image outside it is -10"
    assert logits[210, 50] == pytest.approx(-10.0), \
        "the padding below the image (rows 192 on) counts as outside, not stretched over"


def test_a_decode_can_start_from_the_last_one():
    session, counts = encoded()
    first = session.decode(box=(100, 50, 300, 250))
    session.decode([(120, 70)], [0], prior=first.low)
    fed = counts.decoder_calls[1]
    assert fed["has_mask_input"].tolist() == [1.0], "the last decode's logits start this one"
    assert np.array_equal(fed["mask_input"], first.low), "fed as they came out"


def test_a_decoder_without_a_mask_input_decodes_from_the_other_prompts():
    """A starting mask is dropped, not sent to an input the model doesn't have."""
    inputs = tuple(n for n in samstandin.SAM2_INPUTS
                   if n not in ("mask_input", "has_mask_input"))
    session, counts = encoded(decoder_inputs=inputs)
    assert seg.Prompt.MASK not in session.prompts, "the window is told it can't"
    prior = session.prior_from_mask(np.ones((SIZE[1], SIZE[0]), np.uint8) * 255)
    decoded = session.decode(box=(100, 50, 300, 250), prior=prior)
    assert "mask_input" not in counts.decoder_calls[0], "no starting mask is fed"
    assert session.full_mask(decoded)[150, 200], "the box still finds the object"


def test_mobilesam_pads_clicks_that_come_without_a_box():
    """SAM's own prompt encoder adds the padding point; its ONNX export doesn't."""
    session, counts = encoded("sam1")
    session.decode([(200, 150)], [1])
    assert counts.decoder_calls[0]["point_labels"][0].tolist() == [1.0, -1.0], \
        "a padding point follows the clicks"


def test_mobilesam_sends_a_box_without_padding():
    session, counts = encoded("sam1")
    session.decode([(200, 150)], [1], box=(100, 50, 300, 250))
    assert counts.decoder_calls[0]["point_labels"][0].tolist() == [1.0, 2.0, 3.0], \
        "the box's corners take the padding's place, as in SAM's own export notebook"


def test_a_decode_with_nothing_to_go_on_is_an_error():
    session, counts = encoded()
    with pytest.raises(seg.NoPromptError):
        session.decode()
    assert counts.decoder_calls == [], "the decoder isn't run"


def test_a_released_encoder_leaves_decoding_working():
    session, counts = encoded()
    session.release_encoder()
    decoded = session.decode(box=(100, 50, 300, 250))
    assert not session.encoder_loaded, "decoding needs only the decoder and the embedding"
    assert session.full_mask(decoded)[150, 200], "the image's embedding is still there"
    assert counts.encoder_loads == 1, "nothing loaded the encoder again"


def test_the_next_image_loads_a_released_encoder_again():
    session, counts = encoded()
    session.release_encoder()
    session.encode(Image.new("RGB", SIZE))
    assert session.encoder_loaded, "a new image needs the encoder"
    assert (counts.encoder_loads, counts.encoder_runs) == (2, 2), \
        "loaded once more, and run once per image"


def test_a_draft_mask_is_small_but_its_box_and_outline_are_in_image_pixels(tmp_path):
    """While a box is dragged, the reply must come fast even on a big photo."""
    session, _ = samstandin.session()
    session.encode(Image.new("RGB", (4000, 3000)))
    decoded = session.decode(box=(1000, 500, 3000, 2500))
    preview = session.preview_mask(decoded, 1024)
    assert preview.shape == (768, 1024), "the draft fits 1024 px, keeping the image's shape"
    bbox, outline = seg.save_preview(preview, (4000, 3000), str(tmp_path / "draft.png"))
    x, y, w, h = bbox
    assert abs(x - 1000) <= 8 and abs(y - 500) <= 8, "the box's corner, in image px"
    assert abs(w - 2000) <= 16 and abs(h - 2000) <= 16, "and its size"
    xs = [px for poly in outline for px, _ in poly]
    assert min(xs) >= 990 and max(xs) <= 3010, "the outline is scaled back to image px"


@pytest.mark.parametrize(
    "family, labels",
    [
        # SAM 2.1: the point alone; the graph adds Meta's one padding point.
        pytest.param("sam2", [1.0], id="sam2"),
        # MobileSAM: the point and the padding point Meta's generator gives it.
        pytest.param("sam1", [1.0, -1.0], id="mobilesam"),
    ],
)
def test_a_grid_point_is_padded_as_metas_generator_pads_it(family, labels):
    session, counts = encoded(family)
    session.everything(points_per_side=1)
    assert counts.decoder_calls[0]["point_labels"][0].tolist() == labels


def test_a_head_click_with_a_removing_body_click_reaches_sam2_unpadded():
    """The dog photo's case: on SAM 2.1 Large an extra padding point turned
    this into the whole dog (IoU 0.13 against Meta's mask of the head)."""
    session, counts = encoded()
    session.decode([(190, 110), (400, 230)], [1, 0])
    fed = counts.decoder_calls[0]
    assert fed["point_labels"][0].tolist() == [1.0, 0.0], \
        "the two clicks and nothing else; the graph adds the one padding point"
    assert fed["point_coords"].shape == (1, 2, 2), "no padding coordinate either"


def areas(session, candidates):
    return [int(session.full_mask(c).sum()) for c in candidates]


@ENGINES
def test_a_find_keeps_every_candidate_from_one_decoder_run(engine):
    """Objects here lists SAM's alternates: they come from the run that found the best one."""
    session, counts = encoded_on(engine)
    candidates = session.decode_candidates(box=(100, 50, 300, 250))
    assert len(counts.decoder_calls) == 1, "the alternates cost no second decoder run"
    assert [c.output for c in candidates] == [0, 1, 2], "SAM 2.1's three, in its order"
    assert [c.score for c in candidates] == pytest.approx(list(samstandin.SAM2_SCORES)), \
        "each keeps the decoder's own score, unrounded"
    assert len(set(areas(session, candidates))) == 3, "and its own mask"


@ENGINES
def test_the_best_candidate_is_the_best_scored_not_the_largest(engine):
    session, _ = encoded_on(engine)
    candidates = session.decode_candidates(box=(100, 50, 300, 250))
    best = max(candidates, key=lambda c: c.score)
    assert best.output == 1, "the stand-in scores its second mask highest"
    assert areas(session, [best])[0] < max(areas(session, candidates)), \
        "a larger alternate doesn't win on size"
    assert np.array_equal(best.low, session.decode(box=(100, 50, 300, 250)).low), \
        "it is exactly what decode answers, so a click keeps the same mask as before"


def test_mobilesam_answers_one_candidate():
    """Its decoder answers one mask; none is made up to fill a menu."""
    session, counts = encoded("sam1")
    candidates = session.decode_candidates([(200, 150)], [1])
    assert [c.output for c in candidates] == [0], "MobileSAM's one mask"
    assert len(counts.decoder_calls) == 1, "one run, as for decode"


@ENGINES
def test_each_candidate_loses_its_specks_as_decode_cleans_its_best(engine):
    session, _ = encoded_on(engine)
    alpha = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    alpha[50:200, 100:300] = 255           # the object
    alpha[10:18, 370:378] = 255            # an 8 px speck, which the stand-in keeps
    candidates = session.decode_candidates(prior=session.prior_from_mask(alpha))
    assert all(not session.full_mask(c)[14, 374] for c in candidates), \
        "the speck is cleaned out of every candidate, grown or not"
    assert all(session.full_mask(c)[120, 200] for c in candidates), "the object stays"


@ENGINES
def test_a_box_over_an_unsure_patch_finds_candidates_without_holes(engine):
    """A box over a drawing once found an object full of see-through dots.

    The box is (64, 32)-(192, 160) in 256-space. SAM is unsure over
    (100, 60)-(140, 100) inside it: x 156-219 and y 94-156 in image px,
    and the test checks just inside that.
    """
    session, _ = encoded_on(engine, unsure=(100, 60, 140, 100))
    candidates = session.decode_candidates(box=(100, 50, 300, 250))
    for candidate in candidates:
        assert session.full_mask(candidate)[94:156, 157:218].all(), \
            f"candidate {candidate.output}: an unsure patch inside the object leaves no hole"


# The box's object ends at x 192 in 256-space (x 300 in image px), and its
# three candidates at 192, 194 and 196. SAM is unsure of that edge over
# FRINGE, in 256-space: x 281-318 and y 94-202 in image px.
FRINGE = (180, 60, 204, 130)
# The part of it the tests look at, in image px: clear of its sides.
FRINGE_ROWS = slice(100, 196)
FRINGE_COLS = slice(283, 318)


class Edge(enum.Enum):
    """What an unsure edge looks like once scaled up."""

    STRAIGHT = "straight"    # every row goes from in to out once
    DOTTED = "dotted"        # some row goes in and out again: the checker's dots


def edge_of(mask):
    """Whether the fringe's rows cross the mask's edge once each, or more."""
    band = mask[FRINGE_ROWS, FRINGE_COLS]
    crossings = np.count_nonzero(band[:, 1:] != band[:, :-1], axis=1)
    return Edge.STRAIGHT if (crossings == 1).all() else Edge.DOTTED


@ENGINES
@pytest.mark.parametrize("smooth, edge", [
    # The default: the dotted fringe is evened out.
    pytest.param(seg.Smoothing.ON, Edge.STRAIGHT, id="on"),
    # The setting off: the edge as SAM gave it, dots and all.
    pytest.param(seg.Smoothing.OFF, Edge.DOTTED, id="off"),
])
def test_an_unsure_edge_comes_out_straight_only_with_smoothing_on(engine, smooth, edge):
    session, _ = encoded_on(engine, fringe=FRINGE)
    for candidate in session.decode_candidates(box=(100, 50, 300, 250), smooth=smooth):
        assert edge_of(session.full_mask(candidate)) is edge, f"candidate {candidate.output}"


def test_a_draft_is_smoothed_too():
    """While a box is dragged, its outline has no dotted fringe either."""
    session, _ = encoded(fringe=FRINGE)
    decoded = session.decode(box=(100, 50, 300, 250))
    preview = session.preview_mask(decoded, 1024)
    assert preview.shape == (SIZE[1], SIZE[0]), "a 400 px image's draft is full size"
    assert edge_of(preview) is Edge.STRAIGHT


def test_a_scans_masks_are_smoothed():
    session, _ = encoded(fringe=FRINGE)
    first = session.decode(box=(100, 50, 300, 250), smooth=seg.Smoothing.OFF)
    # Every grid point answers the box's raw logits, fringe and all.
    session.backend.decode = lambda coords, labels, _prior=None: (
        np.repeat(first.low, len(coords), axis=0), np.full((len(coords), 1), 0.95, np.float32))
    masks = session.everything(points_per_side=1, pred_iou_thresh=0.0, stability_thresh=0.0)
    assert masks and edge_of(masks[0]) is Edge.STRAIGHT, "Find all's object has no dots"


@ENGINES
def test_a_sure_edge_is_the_same_with_smoothing_on_or_off(engine):
    session, _ = encoded_on(engine)
    on, off = (session.full_mask(session.decode(box=(100, 50, 300, 250), smooth=smooth))
               for smooth in (seg.Smoothing.ON, seg.Smoothing.OFF))
    assert np.array_equal(on, off), "smoothing leaves an edge SAM is sure of where it was"
