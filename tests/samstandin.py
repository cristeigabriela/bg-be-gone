"""A SAM model small enough for tests: real SamSession code around fake ONNX sessions.

The real models are hundreds of MB. The fakes take the same inputs and
answer with masks a test can predict:

- the encoder returns zero embeddings, and counts its loads and runs.
- the decoder records every call's inputs. Its mask starts from the
  starting mask when one is given (has_mask_input 1), fills a box (labels
  2 and 3), adds a square around each click that keeps (1) and clears one
  around each click that removes (0).
- SAM 2.1's decoder answers three candidates, as the real one does: that
  mask (the best-scored, and the smallest) and two grown versions of it.
  MobileSAM's answers one.
- Given an `unsure` box, every candidate's logits there alternate cell by
  cell around 0, as SAM's do where it can't tell object from background.
- Given a `fringe` box over an object's edge, the logits there fall
  gently across the edge with a 2x2 checker on top: the dotted fringe SAM
  leaves at an edge it is unsure of.

Shared by the in-process tests and testdata/standin_seg_worker.py.
samstandin_torch.py puts the same decoder behind the PyTorch engine.
"""
from dataclasses import dataclass, field

import numpy as np

import segmentation as seg

# Half the side of the square a click fills or clears, in the decoder's 256-space.
CLICK_HALF = 4
# The logits the fake decoder gives inside and outside its mask.
ON, OFF = 8.0, -8.0
# SAM 2.1's three candidates: how far each grows the mask, in the decoder's
# 256-space, and its score. The best-scored is neither the largest nor the
# first, so a test can tell ranking by score, by area and by place apart.
SAM2_GROWTH = (2, 0, 4)
SAM2_SCORES = (0.80, 0.95, 0.90)
# Where SAM is unsure, its logits alternate in a checker, about 2 either side
# of 0: SAM 2.1 Large's did, on a box over a cat's head.
UNSURE = 2.0
# At an unsure edge, the logits fall from +FRINGE_FALL to -FRINGE_FALL over
# FRINGE_REACH cells either side of it, with FRINGE_TILE repeated on top: a
# 2x2 checker whose mean is 0. SAM 2.1 Large's, at a box find's edge on a
# cat, was about this one, and the cleanup leaves it as a dotted fringe.
FRINGE_FALL = 1.0
FRINGE_REACH = 3
FRINGE_TILE = np.array([[2.0, -1.5], [0.5, -1.0]], np.float32)
SAM2_INPUTS = ("image_embed", "high_res_feats_0", "high_res_feats_1", "point_coords",
               "point_labels", "mask_input", "has_mask_input")
SAM1_INPUTS = ("image_embeddings", "point_coords", "point_labels", "mask_input",
               "has_mask_input", "orig_im_size")


@dataclass(frozen=True)
class Named:
    """What get_inputs() lists: something with a name."""

    name: str


@dataclass
class Counts:
    """What the fakes saw, for assertions."""

    encoder_loads: int = 0
    encoder_runs: int = 0
    decoder_calls: list = field(default_factory=list)   # each call's feeds


class FakeEncoder:
    def __init__(self, counts):
        self.counts = counts

    def get_inputs(self):
        return [Named("image")]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, _outputs, _feeds):
        self.counts.encoder_runs += 1
        return (np.zeros((1, 32, 256, 256), np.float32),
                np.zeros((1, 64, 128, 128), np.float32),
                np.zeros((1, 256, 64, 64), np.float32))


class FakeDecoder:
    def __init__(self, counts, family="sam2", inputs=None, on_run=None, unsure=None,
                 fringe=None):
        self.counts = counts
        self.family = family
        self.inputs = inputs or (SAM2_INPUTS if family == "sam2" else SAM1_INPUTS)
        self.on_run = on_run          # called before each answer (a test's hold)
        self.unsure = unsure          # (x0, y0, x1, y1) in 256-space, or None
        self.fringe = fringe          # the same, over the mask's edge

    def get_inputs(self):
        return [Named(n) for n in self.inputs]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, _outputs, feeds):
        unknown = set(feeds) - set(self.inputs)
        assert not unknown, f"the decoder has no input {sorted(unknown)}"
        self.counts.decoder_calls.append({k: np.array(v) for k, v in feeds.items()})
        if self.on_run is not None:
            self.on_run()
        low = self._mask(feeds)
        if self.family == "sam2":
            logits = np.stack([with_fringe(with_unsure(grown(low, by), self.unsure), self.fringe)
                               for by in SAM2_GROWTH])[None]
            return logits, np.array([SAM2_SCORES], np.float32)
        H, W = (int(v) for v in feeds["orig_im_size"])
        return (np.zeros((1, 1, H, W), np.float32), np.array([[0.95]], np.float32),
                low[None, None])

    @staticmethod
    def _mask(feeds):
        low = np.full((256, 256), OFF, np.float32)
        if feeds.get("has_mask_input", np.zeros(1))[0] == 1.0:
            low[feeds["mask_input"][0, 0] > 0] = ON
        pts = feeds["point_coords"][0] / 4.0          # 1024-space -> 256-space
        labels = feeds["point_labels"][0]
        corners = {int(v): p for p, v in zip(pts, labels) if v in (2.0, 3.0)}
        if len(corners) == 2:
            (x0, y0), (x1, y1) = corners[2], corners[3]
            low[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))] = ON
        for (x, y), v in zip(pts, labels):
            if v in (0.0, 1.0):
                xi, yi = int(x), int(y)
                low[max(0, yi - CLICK_HALF):yi + CLICK_HALF,
                    max(0, xi - CLICK_HALF):xi + CLICK_HALF] = ON if v == 1.0 else OFF
        return low


def grown(low, by):
    """`low`'s mask grown by `by` cells each way, squarely, as ON and OFF logits."""
    inside = low > 0
    h, w = inside.shape
    padded = np.pad(inside, by)
    out = np.zeros_like(inside)
    for dy in range(2 * by + 1):
        for dx in range(2 * by + 1):
            out |= padded[dy:dy + h, dx:dx + w]
    return np.where(out, ON, OFF).astype(np.float32)


def with_unsure(low, box):
    """`low` with SAM's unsure checker over `box` (x0, y0, x1, y1): +UNSURE and
    -UNSURE by turns, so its negative cells touch only corner to corner."""
    if box is None:
        return low
    x0, y0, x1, y1 = box
    rows, cols = np.indices((y1 - y0, x1 - x0))
    low = low.copy()
    low[y0:y1, x0:x1] = np.where((rows + cols) % 2 == 0, -UNSURE, UNSURE)
    return low


def with_fringe(low, box):
    """`low` with an unsure edge over `box` (x0, y0, x1, y1): a gentle fall
    across the mask's edge there, and SAM's 2x2 checker on top of it."""
    if box is None:
        return low
    x0, y0, x1, y1 = box
    # The mask's mean over a square reaching FRINGE_REACH cells: a straight
    # fall across its edge, crossing 0 where the edge was.
    k = 2 * FRINGE_REACH + 1
    padded = np.pad(low, FRINGE_REACH, mode="edge")
    mean = sum(padded[dy:dy + low.shape[0], dx:dx + low.shape[1]]
               for dy in range(k) for dx in range(k)) / (k * k)
    rows, cols = np.indices((y1 - y0, x1 - x0))
    low = low.copy()
    low[y0:y1, x0:x1] = (FRINGE_FALL / ON * mean[y0:y1, x0:x1]
                         + FRINGE_TILE[rows % 2, cols % 2])
    return low


def session(family="sam2", decoder_inputs=None, on_decode=None, counts=None, unsure=None,
            fringe=None):
    """A SamSession on the fakes; returns (session, Counts). Encode before decoding.

    `unsure` and `fringe` are the FakeDecoder's: boxes in 256-space where SAM
    is unsure, inside an object or at its edge, or None.
    """
    counts = counts or Counts()

    def load_encoder():
        counts.encoder_loads += 1
        return FakeEncoder(counts)

    decoder = FakeDecoder(counts, family, decoder_inputs, on_decode, unsure, fringe)
    backend = seg.OnnxSam(family, load_encoder(), decoder, load_encoder)
    return seg.SamSession("tiny", family, backend), counts
