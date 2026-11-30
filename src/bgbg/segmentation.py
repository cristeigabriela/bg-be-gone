"""Segment Anything backend for bg-be-gone.

ONNX Runtime segmentation, in the same stack as the background-removal worker
(onnxruntime + numpy + pillow). With the PyTorch engine, the same sessions run
on PyTorch instead (engines/torch_sam.py); this module imports no torch.
Provides:

- A VRAM-aware model ladder (SAM 2.1 large/base_plus/small/tiny + MobileSAM) with
  auto-selection and step-down on OOM/failure.
- ``SamSession`` — encode-once, then interactive decoding from points, a box
  and a starting mask, or a numpy "segment everything" automatic mask
  generator (grid sampling + NMS). Its encoder can be let go between images.
- Alpha matting of a mask's edge, in a band SAM's mask holds it to.
- Weight download-on-demand into ``~/.cache/bg-be-gone/models``. The model is
  picked anew on every load; nothing about it is remembered.

Runs inside the worker's venv. The GTK frontend never imports this (it has no
numpy); masks are exchanged as PNG files on disk.
"""
import os
import enum
import math
import zlib
import json
import colorsys
import functools
import zipfile
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Optional
from uuid import uuid4

import numpy as np
from PIL import Image, ImageFilter
import onnxruntime as ort

import background
import modelinfo
from engines.selection import Engine
from modelinfo import TorchStack
from plat import config_dir, models_dir, probe_vram

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MODELS_DIR = models_dir()
CONFIG_DIR = config_dir()
CONFIG_PATH = os.path.join(CONFIG_DIR, "seg.json")

_HF = "https://huggingface.co"

# ImageNet normalisation (SAM 2.1 preprocessing).
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)

# ---------------------------------------------------------------------------
# Model registry / ladder
# ---------------------------------------------------------------------------
# Headroom over a model's measured peak VRAM: a bigger photo, another provider,
# the driver.
_GATE_FACTOR = 1.25
_GATE_SLACK_MIB = 512


def _gate(rung, engine=Engine.ORT, stack=TorchStack.UNKNOWN):
    """The free VRAM (MiB) Auto wants before it picks `rung` on `engine`.

    The peak is modelinfo's: what the model used to segment everything on a
    photo, measured on that engine (on PyTorch, on that GPU stack). The
    pickers show the same number.
    """
    peak = modelinfo.SEG_MODELS[rung].vram_mib(engine, stack)
    return round(peak * _GATE_FACTOR) + _GATE_SLACK_MIB


# ``vram_gate`` is the minimum *free* VRAM (MiB) for auto-selection to pick this
# rung: about 4.3 GB for Large, down to about 3.4 GB for Tiny.
MODELS = {
    "large": dict(
        family="sam2", label="SAM 2.1 Large", vram_gate=_gate("large"),
        repo="vietanhdev/segment-anything-2.1-onnx-models",
        zip="sam2.1_hiera_large_20260221.zip", stem="sam2.1_hiera_large"),
    "base_plus": dict(
        family="sam2", label="SAM 2.1 Base+", vram_gate=_gate("base_plus"),
        repo="vietanhdev/segment-anything-2.1-onnx-models",
        zip="sam2.1_hiera_base_plus_20260221.zip", stem="sam2.1_hiera_base_plus"),
    "small": dict(
        family="sam2", label="SAM 2.1 Small", vram_gate=_gate("small"),
        repo="vietanhdev/segment-anything-2.1-onnx-models",
        zip="sam2.1_hiera_small_20260221.zip", stem="sam2.1_hiera_small"),
    "tiny": dict(
        family="sam2", label="SAM 2.1 Tiny", vram_gate=_gate("tiny"),
        repo="vietanhdev/segment-anything-2.1-onnx-models",
        zip="sam2.1_hiera_tiny_20260221.zip", stem="sam2.1_hiera_tiny"),
    "mobile": dict(
        family="sam1", label="MobileSAM", vram_gate=0,
        repo="Acly/MobileSAM",
        files=["mobile_sam_image_encoder.onnx", "sam_mask_decoder_single.onnx"]),
}

# Order used when stepping DOWN after a failure (best → cheapest).
LADDER = ["large", "base_plus", "small", "tiny", "mobile"]
# Rungs auto-selection may choose, best first; MobileSAM is the fallback.
_AUTO_ORDER = ["large", "base_plus", "small", "tiny"]


class SegError(Exception):
    pass


class ComputeError(SegError):
    """A model ran but produced garbage (e.g. NaN from a broken GPU kernel).
    Retry the same model on CPU rather than dropping to a smaller one."""


class SegCanceled(SegError):
    """The caller's cancel event was set while the work was running."""

    def __init__(self, stage):
        super().__init__(f"canceled while {stage}")
        self.stage = stage


class SegAcquireError(SegError):
    """Getting a model's files failed, as opposed to loading or running them.

    It says nothing about whether the model fits, so it is never a reason to
    step down to a smaller one. `user_message` is the text the window shows.
    """


class SegDownloadError(SegAcquireError):
    """No SAM model could be loaded because its download failed (usually offline)."""

    def __init__(self, rung):
        super().__init__(f"could not download the {rung} model")
        self.rung = rung
        self.user_message = ("No internet connection. The Segment model is downloaded "
                             "once, on its first use: connect and try again.")


class SegDownloadIncompleteError(SegAcquireError):
    """A download ended before the size the server announced."""

    def __init__(self, url, done, total):
        super().__init__(f"download of {url} ended at {done} of {total} bytes")
        self.url = url
        self.done = done
        self.total = total
        self.user_message = ("The Segment model's download stopped early (%d of %d MB). "
                             "Try again." % (done >> 20, total >> 20))


class SegModelArchiveError(SegAcquireError):
    """A downloaded model archive can't be read; it has been removed."""

    def __init__(self, path, reason):
        super().__init__(f"bad model archive {path}: {reason}")
        self.path = path
        self.reason = reason
        self.user_message = ("The downloaded Segment model was damaged, so it was removed. "
                             "Try again to download it afresh.")


class NoPromptError(SegError, ValueError):
    """A decode was asked for with no point, box or starting mask to go on."""

    def __init__(self):
        super().__init__("nothing to decode from: no points, box or starting mask")
        self.user_message = "Click or drag a box on the picture first."


class Prompt(enum.Enum):
    """A kind of prompt a SAM decoder can be given."""

    POINTS = "points"       # clicks: 1 keeps, 0 removes
    BOX = "box"             # two corners, SAM's labels 2 and 3
    MASK = "mask"           # a starting mask, as low-res logits


def _is_download_error(exc):
    """True when `exc` is a download that couldn't reach the server."""
    return isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError))


def _provider_name(p):
    return p[0] if isinstance(p, tuple) else p


# ---------------------------------------------------------------------------
# Config persistence
# ---------------------------------------------------------------------------
def load_config():
    try:
        with open(CONFIG_PATH) as f:
            return json.load(f)
    # No file yet, or one that isn't JSON (ValueError), or nested past the parser.
    except (OSError, ValueError, RecursionError):
        return {}


def save_config(**kw):
    """Merge `kw` into the config; a value of None removes that key."""
    cfg = load_config()
    cfg.update(kw)
    cfg = {k: v for k, v in cfg.items() if v is not None}
    try:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        tmp = CONFIG_PATH + ".tmp"
        with open(tmp, "w") as f:
            json.dump(cfg, f)
        os.replace(tmp, CONFIG_PATH)
    except OSError:
        pass  # it keeps the stale keys it was to drop, which nothing reads


def rung_for_vram(free_mb, gpu, engine=Engine.ORT, stack=TorchStack.UNKNOWN):
    """Auto-select rung from free VRAM: the best one whose gate on `engine` it clears.

    On PyTorch, `stack` is the GPU stack under it, whose figures set the gates.
    """
    if not gpu:
        return "mobile"
    for name in _AUTO_ORDER:
        gate = (MODELS[name]["vram_gate"] if engine is Engine.ORT
                else _gate(name, engine, stack))
        if free_mb >= gate:
            return name
    return "mobile"


# ---------------------------------------------------------------------------
# Weight download
# ---------------------------------------------------------------------------
def _download(url, dst, progress=None):
    """Fetch `url` into `dst`, through a partial file of its own.

    ``progress(done, total)`` runs after every chunk, with total 0 when the
    server sends no size; it may raise to stop the download (the worker's
    cancel does). Whatever stops it, the partial file is removed.
    """
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(dst),
                               prefix=os.path.basename(dst) + ".", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f, urllib.request.urlopen(url, timeout=60) as r:
            total = int(r.headers.get("Content-Length", 0))
            done = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
        # A connection that drops can still end the read cleanly.
        if total and done != total:
            raise SegDownloadIncompleteError(url, done, total)
        os.replace(tmp, dst)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def ensure_model(rung, progress=None):
    """Return ``(encoder_path, decoder_path)``, downloading on first use."""
    spec = MODELS[rung]
    if spec["family"] == "sam1":
        enc, dec = spec["files"]
        enc_p = os.path.join(MODELS_DIR, enc)
        dec_p = os.path.join(MODELS_DIR, dec)
        for name, path in ((enc, enc_p), (dec, dec_p)):
            if not os.path.exists(path):
                _download(f"{_HF}/{spec['repo']}/resolve/main/{name}", path, progress)
        return enc_p, dec_p
    # sam2: a zip holding <stem>.encoder.onnx and <stem>.decoder.onnx
    stem = spec["stem"]
    out_dir = os.path.join(MODELS_DIR, stem)
    enc_p = os.path.join(out_dir, f"{stem}.encoder.onnx")
    dec_p = os.path.join(out_dir, f"{stem}.decoder.onnx")
    if os.path.exists(enc_p) and os.path.exists(dec_p):
        return enc_p, dec_p
    zip_p = os.path.join(MODELS_DIR, spec["zip"])
    if not os.path.exists(zip_p):
        _download(f"{_HF}/{spec['repo']}/resolve/main/{spec['zip']}", zip_p, progress)
    os.makedirs(out_dir, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_p) as z:
            bad = z.testzip()          # every member's CRC, before anything is kept
            if bad is not None:
                raise zipfile.BadZipFile(f"{bad} fails its CRC check")
            for member in z.namelist():
                if member.endswith(".onnx"):
                    target = enc_p if "encoder" in member else dec_p
                    # Through a part file: is_cached trusts any file at target.
                    with open(target + ".part", "wb") as f:
                        f.write(z.read(member))
                    os.replace(target + ".part", target)
    except zipfile.BadZipFile as e:
        # Kept, it would fail every later load the same way.
        os.remove(zip_p)
        raise SegModelArchiveError(zip_p, str(e)) from e
    try:
        os.remove(zip_p)
    except OSError:
        pass
    if not (os.path.exists(enc_p) and os.path.exists(dec_p)):
        raise SegError(f"{rung}: expected encoder/decoder onnx not found in zip")
    return enc_p, dec_p


def is_cached(rung):
    try:
        spec = MODELS[rung]
    except KeyError:
        return False
    if spec["family"] == "sam1":
        return all(os.path.exists(os.path.join(MODELS_DIR, f)) for f in spec["files"])
    d = os.path.join(MODELS_DIR, spec["stem"])
    return (os.path.exists(os.path.join(d, f"{spec['stem']}.encoder.onnx"))
            and os.path.exists(os.path.join(d, f"{spec['stem']}.decoder.onnx")))


# ---------------------------------------------------------------------------
# Mask helpers (numpy)
# ---------------------------------------------------------------------------
def _stability(logit, offset=1.0):
    """SAM stability score: area(>+t) / area(>-t)."""
    high = np.count_nonzero(logit > offset)
    low = np.count_nonzero(logit > -offset)
    return (high / low) if low else 0.0


def _bbox(mask):
    """The (x, y, w, h) box around a mask's set pixels; (0, 0, 0, 0) for none.

    From which rows and columns have any: np.where's coordinate lists take
    0.1 s on a 4K mask, and up to 225 MB on a dense one.
    """
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return (0, 0, 0, 0)
    cols = np.flatnonzero(mask.any(axis=0))
    return (int(cols[0]), int(rows[0]), int(cols[-1] - cols[0] + 1),
            int(rows[-1] - rows[0] + 1))


def _iou(a, b):
    inter = np.count_nonzero(a & b)
    if inter == 0:
        return 0.0
    union = np.count_nonzero(a) + np.count_nonzero(b) - inter
    return inter / union if union else 0.0


def _bbox_overlap(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay)


def _nms(records, iou_thresh=0.7, max_objects=256, cancel=None):
    """Greedy IoU-NMS. ``records`` = list of ``(score, mask_bool, ...)``; any
    further items ride along. Bbox pre-filter then mask IoU; returns the
    surviving records sorted by score desc, or nothing once ``cancel`` is set."""
    records = sorted(records, key=lambda r: r[0], reverse=True)
    kept, kept_bb = [], []
    for rec in records:
        if cancel is not None and cancel.is_set():
            return []
        mask = rec[1]
        bb = _bbox(mask)
        if bb[2] == 0:
            continue
        drop = False
        for km, kbb in zip(kept, kept_bb):
            if _bbox_overlap(bb, kbb) and _iou(mask, km[1]) > iou_thresh:
                drop = True
                break
        if not drop:
            kept.append(rec)
            kept_bb.append(bb)
            if len(kept) >= max_objects:
                break
    return kept


# ---------------------------------------------------------------------------
# Specks and pinholes
# ---------------------------------------------------------------------------
# SAM's masks can come with specks scattered around the object and pinholes
# in it. Meta's SAM 2 cleans them the same way, on the low-res logits before
# they're scaled up: SAM2ImagePredictor's max_sprinkle_area and max_hole_area,
# and SAM2AutomaticMaskGenerator's min_mask_region_area.
#
# All three are 0 (off) by default there, and count pixels; SAM 2's video
# predictor fills holes up to 8 low-res px. Here the cleanup is on, and sized
# to the image and the object instead. Parts are 8-connected, as Meta's, and
# holes 4-connected (see _components).
#
# A part is a speck below the larger of these two shares:
SPECK_SHARE_OF_OBJECT = 0.02     # of the object's largest part
SPECK_SHARE_OF_IMAGE = 0.0005    # of the image
# A hole is a pinhole below this share of the image, never of the object. A
# click on grass once came back as "everything but scattered patches of the
# dog": each patch was under 2% of that mask, so filling them swallowed the dog.
PINHOLE_SHARE_OF_IMAGE = 0.0005
# What a dropped speck and a filled pinhole become: Meta's -10 and +10.
_CLEAN_LOGIT = 10.0


class Cleanup(enum.Enum):
    """Whether a decode's specks and pinholes are cleaned out (clean_logits).

    On by default. Off keeps tiny parts and real openings that the floors
    below can't tell from specks and pinholes: on a 4K photo a pinhole is
    up to about 64 px square.
    """

    ON = "on"
    OFF = "off"


def _components(mask, connectivity):
    """The parts of a bool array, 4- or 8-connected: (labels, sizes), label 0 outside.

    clean_logits labels the object's parts 8-connected, as Meta's
    remove_small_regions does (utils/amg.py). 4-connected, a strand one cell
    wide running diagonally (a cable, a strap, a whisker) falls apart at
    every step, and its pieces go as specks: all 29 cells of one such strand
    on a 256x144 frame.

    It labels holes 4-connected. Two hole cells that touch only at a corner
    are two holes once the logits are scaled up, unless they outweigh the
    two object cells at that corner.

    Where SAM is unsure, its logits alternate in a 2x2 checker. 8-connected,
    the checker's holes made one gap that reached the outside, so none was
    filled: on a box over a cat's head, SAM 2.1 Large's best mask kept 69 holes.
    """
    labels, count = _label(mask, connectivity=connectivity)
    sizes = np.bincount(labels.reshape(-1), minlength=count + 1).astype(np.int64)
    sizes[0] = 0                                 # the outside is no part
    return labels, sizes


def clean_logits(low, keep=(), cut=(), box=None):
    """SAM's low-res logits without specks around the object or pinholes in it.

    A part a click keeps stays whatever its size, and so does a hole a click
    cut. With a box, a part entirely outside it goes unless a click keeps it;
    a part crossing its edge stays. Of the rest, the largest part stays.
    Holes that reach the edge are the outside, not holes.

    Args:
        low: 2-D logits over the image (the part _crop keeps).
        keep: (x, y) points in `low`'s pixels: clicks that keep.
        cut: the same, for clicks that remove.
        box: (x0, y0, x1, y1) in `low`'s pixels, or None.

    Returns:
        The cleaned logits, a new array.
    """
    low = np.array(low, np.float32)
    h, w = low.shape

    def under(labels, points):
        return {int(labels[min(int(y), h - 1), min(int(x), w - 1)]) for x, y in points}

    parts, sizes = _components(low > 0, connectivity=8)
    clicked = under(parts, keep)
    candidates = set(range(1, len(sizes)))
    if box is not None:
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        in_box = set(np.unique(parts[max(0, y0):max(0, y1) + 1, max(0, x0):max(0, x1) + 1]))
        candidates &= in_box | clicked
    if candidates:
        largest = max(candidates, key=lambda k: sizes[k])
        floor = max(SPECK_SHARE_OF_OBJECT * sizes[largest], SPECK_SHARE_OF_IMAGE * low.size)
        candidates = {k for k in candidates if sizes[k] >= floor or k == largest or k in clicked}
    low[np.isin(parts, sorted(set(range(1, len(sizes))) - candidates))] = -_CLEAN_LOGIT
    gaps, sizes = _components(~(low > 0), connectivity=4)
    outside = set(np.unique(np.concatenate([gaps[0], gaps[-1], gaps[:, 0], gaps[:, -1]])))
    meant = outside | under(gaps, cut)
    floor = PINHOLE_SHARE_OF_IMAGE * low.size
    pinholes = [k for k in range(1, len(sizes)) if sizes[k] < floor and k not in meant]
    low[np.isin(gaps, pinholes)] = _CLEAN_LOGIT
    return low


# ---------------------------------------------------------------------------
# SAM's checker at an object's edge
# ---------------------------------------------------------------------------
# SAM 2.1's logits carry a 2x2 checker: a pattern that repeats every 2
# cells, across and down. It most likely comes from its decoder's last two
# upscalings (transposed convolutions of kernel 2, stride 2). Where SAM is
# sure, the checker rides far from 0 and changes nothing.
#
# Where it isn't, the checker flips cells' sign. Inside an object that makes
# pinholes, which clean_logits fills. At its edge, it makes a dotted fringe
# once the logits are scaled up; Meta's SAM2ImagePredictor gives the same.
#
# smooth_logits replaces each cell nearer 0 than SMOOTH_NEAR with its
# neighbourhood's mean. Every other cell keeps its logit, so a sure edge,
# or a strand one cell wide that SAM is sure of, stays as it was.
SMOOTH_NEAR = 2.0
# The mean: outer([1, 2, 1], [1, 2, 1]) / 16. It takes out all of a 2x2
# checker but its average, and keeps a flat or evenly sloping run of logits
# as it is, so an edge that falls across the checker stays where it crosses 0.
_MEAN_KERNEL = np.array([1.0, 2.0, 1.0], np.float32) / 4.0


class Smoothing(enum.Enum):
    """Whether a decode's logits near 0 lose SAM's 2x2 checker (smooth_logits).

    On by default. Off keeps the edge as SAM gave it, dotted fringe and all.
    """

    ON = "on"
    OFF = "off"


def _local_mean(low):
    """Each cell's mean over its 3x3 neighbourhood, weighted by _MEAN_KERNEL.

    Past the edges the logits are mirrored, which keeps the checker going.
    """
    k = _MEAN_KERNEL
    padded = np.pad(low, 1, mode="reflect")
    rows = k[0] * padded[:, :-2] + k[1] * padded[:, 1:-1] + k[2] * padded[:, 2:]
    return k[0] * rows[:-2] + k[1] * rows[1:-1] + k[2] * rows[2:]


def smooth_logits(low):
    """SAM's low-res logits without the 2x2 checker it leaves where it is unsure.

    Args:
        low: 2-D logits over the image (the part _crop keeps).

    Returns:
        The smoothed logits, a new array: the same as `low` except in cells
        nearer 0 than SMOOTH_NEAR, which take their neighbourhood's mean.
    """
    low = np.array(low, np.float32)
    if min(low.shape) < 2:
        return low                    # too small to mirror, and to hold a checker
    near = np.abs(low) < SMOOTH_NEAR
    low[near] = _local_mean(low)[near]
    return low


# ---------------------------------------------------------------------------
# Alpha matting near SAM's edge
# ---------------------------------------------------------------------------
# SAM's masks are hard, so hair, fur and soft edges come out cut flat. Closed-
# form matting (pymatting's, after Levin et al.) solves the alpha again in a
# thin band around SAM's edge, from the picture's own colours. It works for
# any object, not just the photo's subject.
#
# The crop it solves: the object's box grown by this share of its longer
# side, and by at least _MATTE_MARGIN_MIN px.
MATTE_MARGIN = 0.05
_MATTE_MARGIN_MIN = 16
# The band left for the matting to decide, inward and outward of SAM's edge:
# this share of the object's longer side, at least _MATTE_BAND_MIN px. Deeper
# in stays kept and further out stays cut, so it can't add far-away pixels.
MATTE_BAND = 0.015
_MATTE_BAND_MIN = 2
# The crop is solved at most this many px across, then scaled back. A 4K
# photo's cat, solved at 854x1024, took 1.3 s on the CPU; at 768 px, 0.5 s.
MATTE_SIDE = 1024


class MattingMissingError(SegError, ImportError):
    """pymatting isn't installed, so the alpha matting can't run."""

    def __init__(self):
        super().__init__("alpha matting needs pymatting, which isn't installed")
        self.user_message = ("Alpha matting needs pymatting, which this install doesn't "
                             "have. Run the installer again to add it.")


def matte_crop(bbox, size):
    """The crop around an object's (x, y, w, h) box, inside the image: (x0, y0, x1, y1)."""
    x, y, w, h = bbox
    W, H = size
    pad = max(_MATTE_MARGIN_MIN, round(MATTE_MARGIN * max(w, h)))
    return max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)


def _window_count(mask, r):
    """How many pixels of each (2r+1)-square window around a pixel are set.

    Past the edges the mask is taken to go on as it is, so an object cut by
    the crop's (the image's) edge isn't eaten into there.
    """
    # An integral image: one more leading row and column, zeroed, so each
    # window's sum is four lookups.
    padded = np.pad(mask.astype(np.int32), ((r + 1, r), (r + 1, r)), mode="edge")
    padded[0, :] = 0
    padded[:, 0] = 0
    s = padded.cumsum(0).cumsum(1)
    k = 2 * r + 1
    return s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]


def trimap_of(mask, band):
    """A matting trimap from a hard mask: 1 kept, 0 cut, 0.5 for the matting to decide.

    The undecided band runs `band` px inward and outward of the mask's edge.
    """
    count = _window_count(mask, band)
    trimap = np.full(mask.shape, 0.5)
    trimap[count == (2 * band + 1) ** 2] = 1.0     # the mask, shrunk by the band
    trimap[count == 0] = 0.0                       # outside the mask, grown by the band
    return trimap


def _closed_form(image, trimap):
    try:
        from pymatting import estimate_alpha_cf
    except ImportError as e:
        raise MattingMissingError() from e
    return estimate_alpha_cf(image, trimap)


def refine_matte(image, alpha, solve=_closed_form):
    """An object's mask with its edge solved again by alpha matting.

    Args:
        image: the PIL picture.
        alpha: uint8 HxW, the object's mask as SAM found it (soft is fine).
        solve: (image float HxWx3 in 0-1, trimap) -> alpha; closed-form
            matting by default.

    Returns:
        uint8 HxW alpha; only the band around SAM's edge differs from SAM's.
    """
    return matte_edge(image, np.asarray(alpha) >= 128, alpha, solve)


def matte_edge(image, sam, alpha, solve=_closed_form):
    """refine_matte, given SAM's hard mask ``sam`` (bool HxW) and its soft ``alpha``.

    Where the matting has nothing to learn from, the soft mask comes back as
    it is. That includes a one-pixel wire the feather left under 128 when
    ``sam`` was thresholded from it: its matte is its feather, never empty.
    """
    layer = Layer.of(sam)
    if layer.area == 0:
        return np.array(alpha, np.uint8)
    out = np.zeros(sam.shape, np.uint8)
    x0, y0, x1, y1 = matte_crop(layer.bbox, image.size)
    crop, sam_crop = image.crop((x0, y0, x1, y1)), sam[y0:y1, x0:x1]
    band = max(_MATTE_BAND_MIN, round(MATTE_BAND * max(layer.bbox[2:])))
    sc = min(1.0, MATTE_SIDE / max(crop.size))
    size = (max(1, round(crop.size[0] * sc)), max(1, round(crop.size[1] * sc)))
    small = np.asarray(crop.convert("RGB").resize(size, Image.BILINEAR), np.float64) / 255.0
    small_sam = np.asarray(Image.fromarray(sam_crop.astype(np.uint8) * 255, "L")
                           .resize(size, Image.BILINEAR)) >= 128
    trimap = trimap_of(small_sam, max(_MATTE_BAND_MIN, round(band * sc)))
    if not ((trimap == 1.0).any() and (trimap == 0.0).any()):
        # Nothing sure to learn colours from: a stripe thinner than the band
        # has no kept part, a full-frame mask no cut one. The solver refuses
        # both, so the mask stays as SAM had it.
        return np.array(alpha, np.uint8)
    solved = np.where(trimap == 0.5, np.clip(solve(small, trimap), 0.0, 1.0), trimap)
    # Back to the crop's size, and held to the band there too, so scaling up
    # can't spread the matting past it.
    solved = np.asarray(Image.fromarray(solved.astype(np.float32), "F")
                        .resize(crop.size, Image.BILINEAR))
    full = trimap_of(sam_crop, band)
    solved = np.where(full == 0.5, solved, full)
    out[y0:y1, x0:x1] = np.round(np.clip(solved, 0.0, 1.0) * 255).astype(np.uint8)
    return out


def save_alpha(alpha, path):
    """Write a uint8 mask as is; return what the window gets for it."""
    Image.fromarray(np.ascontiguousarray(alpha, np.uint8), "L").save(path)
    hard = alpha >= 128
    return {"mask": path, "bbox": Layer.of(hard).bbox, "contour": contour(hard)}


# ---------------------------------------------------------------------------
# SAM session
# ---------------------------------------------------------------------------
# SAM's point labels: a click that keeps (1) or removes (0), a box's top-left
# (2) and bottom-right (3) corner, and padding (-1). Every decoder the app
# ships embeds all five: its graph tests point_labels against each.
#
# Padding is as Meta's own predictors send it: one padding point after the
# prompts, except SAM's (MobileSAM's) when a box comes with them. SAM 2.1's
# ONNX graphs append theirs themselves, so nothing is added for them here;
# MobileSAM's export leaves it to the caller.
#
# A second padding point is not harmless: on the dog photo, SAM 2.1 Large
# took a click on the head with a removing click on the body for the whole
# dog (IoU 0.13 against Meta's mask of the head).
LABEL_PAD = -1.0
LABEL_BOX_TOP_LEFT = 2.0
LABEL_BOX_BOTTOM_RIGHT = 3.0

# A starting mask goes in as logits: +10 inside, -10 outside, SAM 2's own
# scale for a mask turned into logits (out_scale 20, out_bias -10). On the
# dog photo it kept the object and let a removing click on the head take the
# head out, on Tiny and MobileSAM; +-20 kept the head on Tiny, 0/1 on MobileSAM.
_PRIOR_LOGIT = 10.0


@dataclass(frozen=True)
class Decoded:
    """One decoder run's answer; SamSession.full_mask or preview_mask turn it into a mask."""

    score: float              # the decoder's own IoU estimate
    low: np.ndarray           # [1, 1, 256, 256] logits, also to start the next decode from


@dataclass(frozen=True)
class Candidate(Decoded):
    """One of the masks a decoder run answers, with its place among them."""

    output: int               # its index in the decoder's outputs


class OnnxSam:
    """SAM's ONNX pair (encoder + decoder) on ONNX Runtime, for SamSession to run.

    The engine half of a SamSession: SamSession prepares the image and the
    prompts, and this runs them through the two models. engines/torch_sam.py
    has the PyTorch engine's, with the same methods.

    The encoder is the heavy half (SAM 2.1 Large: 852 MB of weights against
    the decoder's 17 MB), and only a new image needs it. :meth:`release_encoder`
    lets it go to make room on the GPU; the decoder and the image's embedding
    stay, so prompts keep working, and the next :meth:`encode` loads it again.
    """

    # Grid points per decode: these exports don't take a num_labels>1 batch
    # (the mask-gate Mul can't broadcast), and their decoder is light enough
    # for one call per point.
    batch = 1

    def __init__(self, family, encoder, decoder, load_encoder=None):
        self.family = family
        self.encoder = encoder
        self.decoder = decoder
        self._load_encoder = load_encoder   # builds the encoder again after a release
        self._enc_input = encoder.get_inputs()[0].name
        self._emb = None            # tuple of embedding tensors
        self._emb_dev = None        # the same tensors resident on the GPU (DirectML)
        self._dml_device = 0        # the DirectML adapter, as the session options name it
        self._size = None           # the image's (W, H): MobileSAM's decoder takes it

    @classmethod
    def load(cls, rung, providers, progress=None):
        spec = MODELS[rung]
        enc_p, dec_p = ensure_model(rung, progress)
        dml = _provider_name(providers[0]) == "DmlExecutionProvider"

        def options(level):
            so = ort.SessionOptions()
            so.log_severity_level = 3
            so.graph_optimization_level = level
            if dml:
                # Required by the DirectML provider (onnxruntime docs).
                so.enable_mem_pattern = False
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            return so

        # onnxruntime 1.27's graph optimiser miscompiles a fused op in these
        # SAM ONNX graphs and emits NaN (nondeterministically, on both CPU and
        # CUDA). Disabling optimisation avoids the buggy pass and is measurably
        # faster here too. See the NaN guard in encode() as a backstop.
        off = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        # DirectML is the exception for the encoder: with optimisation off it
        # dispatches every one of the encoder's small ops on its own, which
        # made SAM 2.1 Large encode in 2.41 s on an RX 6750 XT. The basic level
        # only folds constants and drops redundant nodes (no fusion), gave
        # bit-identical embeddings and no NaN over 16 runs, and encodes in
        # 0.58 s (Tiny: 1.82 s -> 0.21 s).
        enc_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC if dml else off
        load_encoder = functools.partial(
            ort.InferenceSession, enc_p, options(enc_level), providers=providers)
        enc = load_encoder()
        dec = ort.InferenceSession(dec_p, options(off), providers=providers)
        backend = cls(spec["family"], enc, dec, load_encoder)
        if dml and isinstance(providers[0], tuple):
            backend._dml_device = int(providers[0][1].get("device_id", 0))
        return backend

    def provider(self):
        act = self.decoder.get_providers()
        return act[0] if act else "CPUExecutionProvider"

    @property
    def encoder_loaded(self):
        return self.encoder is not None

    def release_encoder(self):
        """Let the encoder go. The memory comes back once nothing else holds
        it (the caller's gc.collect() makes sure)."""
        self.encoder = None

    @functools.cached_property
    def prompts(self):
        """The kinds of prompt this decoder takes.

        A box is two more points to SAM, so every decoder takes one; a starting
        mask needs the decoder's mask_input.
        """
        names = {i.name for i in self.decoder.get_inputs()}
        kinds = {Prompt.POINTS, Prompt.BOX}
        if {"mask_input", "has_mask_input"} <= names:
            kinds.add(Prompt.MASK)
        return kinds

    def encode(self, image, size):
        """Run the encoder on SamSession's prepared input; `size` is the photo's (W, H).

        Raises:
            ComputeError: the embedding came out NaN.
        """
        if self.encoder is None:
            self.encoder = self._load_encoder()
        self._size = size
        if self.family == "sam2":
            he0, he1, emb = self.encoder.run(None, {"image": image})
            self._emb = (emb, he0, he1)
            # Every decode feeds the same ~16 MB of embeddings. On DirectML,
            # upload them once per image instead of once per click: 35.8 ->
            # 21.3 ms per decode on SAM 2.1 Large, identical logits.
            self._emb_dev = None
            if self.decoder.get_providers()[0] == "DmlExecutionProvider":
                self._emb_dev = tuple(
                    ort.OrtValue.ortvalue_from_numpy(t, "dml", self._dml_device)
                    for t in self._emb)
        else:
            self._emb = (self.encoder.run(None, {self._enc_input: image})[0],)
        # A broken/unsupported GPU kernel (e.g. very new arch) silently emits
        # NaN instead of erroring. Treat that as a compute failure so the ladder
        # can step down / fall back to CPU.
        if any(np.isnan(t).any() for t in self._emb):
            raise ComputeError(f"encoder produced NaN on {self.provider()}")

    def decode(self, coords, labels, prior=None):
        """Prompts in the 1024 input's pixels -> (logits [G, K, 256, 256], scores [G, K]).

        `coords` [G, P, 2] and `labels` [G, P] carry no padding (see
        LABEL_PAD); `prior` is [G, 1, 256, 256] starting-mask logits or None.
        SAM 2.1 answers K=3 masks, MobileSAM's single-mask decoder K=1.
        """
        if self.family == "sam2":
            return self._decode_sam2(coords, labels, prior)
        if not np.isin(labels, (LABEL_BOX_TOP_LEFT, LABEL_BOX_BOTTOM_RIGHT)).any():
            # SAM's own prompt encoder pads clicks that come without a box;
            # its ONNX export leaves that to the caller.
            G = coords.shape[0]
            coords = np.concatenate([coords, np.zeros((G, 1, 2), np.float32)], axis=1)
            labels = np.concatenate([labels, np.full((G, 1), LABEL_PAD, np.float32)], axis=1)
        W, H = self._size
        feeds = {"image_embeddings": self._emb[0], "point_coords": coords,
                 "point_labels": labels, "orig_im_size": np.array([H, W], np.float32)}
        if Prompt.MASK in self.prompts:
            has_prior = prior is not None
            feeds["mask_input"] = prior if has_prior else np.zeros((1, 1, 256, 256), np.float32)
            feeds["has_mask_input"] = np.array([1.0 if has_prior else 0.0], np.float32)
        out = self.decoder.run(None, feeds)
        return out[2], out[1]

    def _decode_sam2(self, coords, labels, mask_input=None):
        """SAM 2.1's decoder; its graph appends the one padding point itself."""
        emb, he0, he1 = self._emb
        G = coords.shape[0]
        if mask_input is None:
            mi = np.zeros((G, 1, 256, 256), np.float32)
            hmi = np.zeros((G,), np.float32)
        else:
            mi = mask_input
            hmi = np.ones((G,), np.float32)
        prompts = {"point_coords": coords, "point_labels": labels}
        if Prompt.MASK in self.prompts:
            prompts.update(mask_input=mi, has_mask_input=hmi)
        if self._emb_dev is not None:
            b = self.decoder.io_binding()
            for name, v in zip(("image_embed", "high_res_feats_0", "high_res_feats_1"),
                               self._emb_dev):
                b.bind_ortvalue_input(name, v)
            for name, v in prompts.items():
                b.bind_cpu_input(name, v)
            for o in self.decoder.get_outputs():
                b.bind_output(o.name, "cpu")
            self.decoder.run_with_iobinding(b)
            out = b.copy_outputs_to_cpu()
            return out[0], out[1]
        out = self.decoder.run(None, {
            "image_embed": emb, "high_res_feats_0": he0, "high_res_feats_1": he1,
            **prompts})
        return out[0], out[1]


# Find all's grid when Detail is Auto: 32 points per side on the GPU, as
# Meta's generator has. The CPU takes 16: 32 decodes 4 times the points,
# about 80-90 s a photo with SAM 2.1 Tiny instead of 16-18 s. Detail's
# finer settings still ask the CPU for more.
POINTS_PER_SIDE = 32
POINTS_PER_SIDE_CPU = 16
# Find all's smallest object, in grid cells: half of one. Below that, a
# grid point lands on it by chance, so it's more likely a scrap.
MIN_AREA_CELLS = 0.5


class SamSession:
    """A SAM model for one rung, on either engine: one image at a time.

    Call :meth:`encode` once per image, then :meth:`decode` (interactive) or
    :meth:`everything` (automatic). Masks returned as ``bool`` HxW arrays in
    original-image pixels.

    The engine-neutral half: the image's preparation, the prompts, the
    clean-up and the automatic generator. The `backend` runs the models: an
    OnnxSam, or engines/torch_sam.py's on PyTorch. Both get the same input
    and the same prompts, so they answer with the same masks.
    """

    def __init__(self, rung, family, backend):
        self.rung = rung
        self.family = family
        self.backend = backend
        self._size = None           # (W, H) original
        self._scale = None          # 1024 / max(W, H)
        self._nw = self._nh = None  # resized-to-1024 content dims

    @classmethod
    def load(cls, rung, providers, progress=None):
        """A session for `rung` on ONNX Runtime, with `providers`."""
        return cls(rung, MODELS[rung]["family"], OnnxSam.load(rung, providers, progress))

    def provider(self):
        return self.backend.provider()

    @property
    def encoder_loaded(self):
        return self.backend.encoder_loaded

    def release_encoder(self):
        """Let the encoder go; prompts on the current image keep working."""
        self.backend.release_encoder()

    @property
    def prompts(self):
        return self.backend.prompts

    # ---- encode ----
    def encode(self, pil):
        pil = pil.convert("RGB")
        W, H = pil.size
        self._size = (W, H)
        self._scale = 1024.0 / max(W, H)
        self._nw = round(W * self._scale)
        self._nh = round(H * self._scale)
        small = pil.resize((self._nw, self._nh), Image.BILINEAR)
        if self.family == "sam2":
            arr = (np.asarray(small, np.float32) / 255.0 - _MEAN) / _STD
            buf = np.zeros((1024, 1024, 3), np.float32)
            buf[:self._nh, :self._nw] = arr
            image = np.ascontiguousarray(buf.transpose(2, 0, 1)[None])
        else:  # sam1 / mobile — the encoder takes an HWC 0-255 image and does its own
            # normalise + pad-to-1024, but it does NOT resize: the longest side
            # must already be 1024 or the content lands in the corner of the
            # padded canvas at the wrong scale (and >1024 images get cropped,
            # since the pad amount goes negative).
            image = np.asarray(small, np.float32)
        try:
            self.backend.encode(image, self._size)
        except ComputeError as err:
            raise ComputeError(f"{self.rung}: {err}") from err
        return self

    def _best(self, logits, scores):
        """The likeliest of a prompt's masks: (its logits [256, 256], its score)."""
        best = int(np.argmax(scores))
        return logits[best], float(scores[best])

    def _crop(self, low):
        """The part of 256x256 logits over the padded 1024 input that covers the image."""
        vh = max(1, round(self._nh / 4.0))
        vw = max(1, round(self._nw / 4.0))
        return np.ascontiguousarray(low[:vh, :vw])

    def _upscale(self, crop):
        """Cropped low-res logits (see _crop) -> original-size bool mask."""
        im = Image.fromarray(crop, mode="F").resize(self._size, Image.BILINEAR)
        return np.asarray(im) > 0.0

    def _crop_upscale(self, low):
        """256x256 logits over the padded 1024 input -> original-size bool mask."""
        return self._upscale(self._crop(low))

    # ---- interactive prompts: points, a box, a starting mask ----
    def prior_from_mask(self, alpha):
        """A mask over the original image, as the decoder's starting-mask logits.

        `alpha` is HxW, bool or 0-255. The decoder's 256x256 mask covers the
        padded 1024 input, so the image's part is its top-left, as in _crop;
        the padding counts as outside.
        """
        vh = max(1, round(self._nh / 4.0))
        vw = max(1, round(self._nw / 4.0))
        a = np.asarray(alpha, np.float32)
        if a.max(initial=0.0) > 1.0:
            a = a / 255.0
        small = np.asarray(Image.fromarray(a, mode="F").resize((vw, vh), Image.BILINEAR))
        logits = np.full((256, 256), -_PRIOR_LOGIT, np.float32)
        logits[:vh, :vw] = small * (2 * _PRIOR_LOGIT) - _PRIOR_LOGIT
        return logits[None, None]

    def decode(self, points=(), labels=(), box=None, prior=None, clean=Cleanup.ON,
               smooth=Smoothing.ON):
        """Decode one object from any mix of clicks, a box and a starting mask.

        Args:
            points: (x, y) clicks in original pixels.
            labels: one per point, 1 keeps and 0 removes.
            box: (x0, y0, x1, y1) in original pixels, or None.
            prior: [1, 1, 256, 256] starting-mask logits (a previous Decoded's
                `low`, or prior_from_mask), or None. Dropped on a decoder
                without Prompt.MASK.
            clean: whether clean_logits takes out specks and pinholes.
            smooth: whether smooth_logits takes out SAM's checker first.

        Returns:
            A Decoded.

        Raises:
            NoPromptError: no point, box or usable starting mask was given.
        """
        logits, scores, cleanup = self._run(points, labels, box, prior, clean)
        low, score = self._best(logits[0], scores[0])
        return Decoded(score, self._cleaned(low, cleanup, smooth))

    def decode_candidates(self, points=(), labels=(), box=None, prior=None,
                          clean=Cleanup.ON, smooth=Smoothing.ON):
        """Every mask one decoder run answers for a prompt, as decode would clean its best.

        SAM 2.1 answers 3 masks and MobileSAM 1, from the same single run.
        The arguments and errors are decode's.

        Returns:
            A list of Candidate, in the decoder's order. The one with the
            highest score (the first of equals) is the mask decode returns.
        """
        logits, scores, cleanup = self._run(points, labels, box, prior, clean)
        return [Candidate(float(scores[0, k]), self._cleaned(logits[0, k], cleanup, smooth), k)
                for k in range(scores.shape[1])]

    def _run(self, points, labels, box, prior, clean):
        """One decoder run for decode's prompts: (logits [1, K, 256, 256],
        scores [1, K], clean_logits' arguments for them or None)."""
        if prior is not None and Prompt.MASK not in self.prompts:
            prior = None
        if not points and box is None and prior is None:
            raise NoPromptError()
        coords = [tuple(p) for p in points]
        labs = [float(v) for v in labels]
        if box is not None:
            x0, y0, x1, y1 = box
            coords += [(x0, y0), (x1, y1)]
            labs += [LABEL_BOX_TOP_LEFT, LABEL_BOX_BOTTOM_RIGHT]
        s = self._scale
        c = np.array([[[x * s, y * s] for x, y in coords]], np.float32).reshape(1, -1, 2)
        lab = np.array([labs], np.float32).reshape(1, -1)
        # The prompts in the logits' px, for clean_logits: a click keeps or
        # cuts its part however small, and parts outside the box go.
        low_px = s / 4.0
        clicks = [((x * low_px, y * low_px), v) for (x, y), v in zip(points, labels)]
        cleanup = {"keep": [p for p, v in clicks if v == 1],
                   "cut": [p for p, v in clicks if v == 0],
                   "box": None if box is None else tuple(v * low_px for v in box)}
        if clean is Cleanup.OFF:
            cleanup = None
        logits, scores = self.backend.decode(c, lab, prior)
        return logits, scores, cleanup

    def _cleaned(self, low, cleanup, smooth):
        """256x256 logits with smooth_logits, then clean_logits(**cleanup), on
        the image's part; [1, 1, 256, 256].

        With cleanup None and smooth OFF, the logits as the decoder gave them.
        """
        low = np.array(low, np.float32)
        part = self._crop(low)
        if smooth is Smoothing.ON:
            part = smooth_logits(part)
        if cleanup is not None:
            part = clean_logits(part, **cleanup)
        vh, vw = part.shape
        low[:vh, :vw] = part
        return low[None, None]

    @staticmethod
    def _finished(crop, clean, smooth):
        """A scan's cropped logits, smoothed and cleaned as `smooth` and `clean` say."""
        if smooth is Smoothing.ON:
            crop = smooth_logits(crop)
        return clean_logits(crop) if clean is Cleanup.ON else crop

    def full_mask(self, decoded):
        """A Decoded's mask over the original image: bool HxW."""
        return self._crop_upscale(decoded.low[0, 0])

    def preview_mask(self, decoded, longest):
        """A Decoded's mask scaled to fit `longest` px: bool, the image's shape.

        While a box is dragged, scaling up to a 4K image and outlining it took
        ~1 s a step on the CPU; at 1024 px it's ~0.1 s, and the view scales it.
        """
        W, H = self._size
        sc = min(1.0, longest / max(W, H))
        size = (max(1, round(W * sc)), max(1, round(H * sc)))
        crop = self._crop(decoded.low[0, 0])
        return np.asarray(Image.fromarray(crop, mode="F").resize(size, Image.BILINEAR)) > 0.0

    # ---- automatic "everything" ----
    def everything(self, *args, **kwargs):
        """scan_masks' survivors as a list of bool masks (HxW), largest first;
        none once canceled. Holds every one at full size: save_objects takes
        scan_masks' own iterator instead."""
        _, survivors = self.scan_masks(*args, **kwargs)
        try:
            return sorted(survivors, key=np.count_nonzero, reverse=True)
        except SegCanceled:
            return []

    def scan_masks(self, points_per_side=POINTS_PER_SIDE, pred_iou_thresh=0.86,
                   stability_thresh=0.90, min_area_frac=0.0008,
                   cancel=None, progress=None, clean=Cleanup.ON, smooth=Smoothing.ON):
        """Grid-sampled automatic mask generation. Returns ``(count,
        masks)``: how many objects survived, and an iterator that scales each
        up to a bool mask (HxW) only when asked for it, best-scored first.

        Cooperative-cancellable via ``cancel`` (a threading.Event): a cancel
        during the grid leaves no survivors, and one while they're being
        scaled up makes the iterator raise SegCanceled. ``progress(done,
        total)`` is called after every
        batch of grid points (the backend's ``batch``), whether or not one
        found an object. ``clean`` and ``smooth`` are decode's.

        Candidates are filtered and de-duplicated on their low-resolution masks
        (at most 256x256), and only the survivors are scaled to full size: at
        4K a full-size candidate took 8.3 MB and one overlap test 11 ms.
        """
        W, H = self._size
        n = points_per_side
        # Each point in the middle of its cell, as Meta's build_point_grid
        # puts it: half a cell from the edge. Spread over n + 2 points with
        # the ends dropped, 16 per side would leave 60 px of a 1024 input
        # unseeded at each edge.
        xs = (np.arange(n) + 0.5) * (self._nw / n)
        ys = (np.arange(n) + 0.5) * (self._nh / n)
        grid = np.array([(float(x), float(y)) for y in ys for x in xs], np.float32)
        total = len(grid)
        # A finer grid seeds smaller objects, so the floor goes down with its
        # cells, to half of one. A fixed 0.08% would hold on Maximum too:
        # about 81 px square at 4K, where 44 per side seeds a third of that area.
        min_area = max(64, int(min(min_area_frac, MIN_AREA_CELLS / n**2) * W * H))
        records = []          # (score, low-res bool mask, low-res logits)
        step = max(1, self.backend.batch)
        try:
            for i in range(0, total, step):
                if cancel is not None and cancel.is_set():
                    break
                points = grid[i:i + step, None, :]
                logits, scores = self.backend.decode(points, np.ones((len(points), 1), np.float32))
                # Every candidate of every point faces the gates on its own, as
                # in Meta's generator: where the best-scored fails, another
                # can pass (413 of 1,024 points on the coffee photo, Tiny).
                for lg, score in zip(logits.reshape(-1, *logits.shape[2:]),
                                     scores.reshape(-1).tolist()):
                    if score >= pred_iou_thresh and _stability(lg) >= stability_thresh:
                        crop = self._crop(lg)
                        low = crop > 0.0
                        # The low-res area, in full-size pixels.
                        if np.count_nonzero(low) * (W * H) / low.size >= min_area:
                            # A copy: a view would keep the batch's whole output
                            # (48 MiB of SAM 2.1's 64) alive until the end.
                            records.append((score, low, crop.copy()))
                if progress:
                    progress(min(i + step, total), total)
        finally:
            # A batched grid leaves the engine scratch memory to hand back.
            getattr(self.backend, "after_grid", lambda: None)()

        def canceled():
            return cancel is not None and cancel.is_set()

        # A cancel after the grid still stops here: de-duplicating and scaling
        # up hundreds of candidates takes seconds of its own.
        kept = [] if canceled() else _nms(records, iou_thresh=0.7, cancel=cancel)

        def survivors():
            for _, _, crop in kept:
                if canceled():
                    raise SegCanceled("upscaling masks")
                yield self._upscale(self._finished(crop, clean, smooth))

        return len(kept), survivors()


# ---------------------------------------------------------------------------
# Auto-selection with step-down
# ---------------------------------------------------------------------------
# Keys older versions kept in seg.json to remember a step-down. Nothing reads
# them: a bad moment (another app holding VRAM, a driver hiccup) must not
# lower the quality of later loads.
_STALE_KEYS = ("rung", "stepped_down_at")


def _looks_like_oom(exc):
    """Whether ONNX Runtime failed for want of VRAM, so a smaller model may fit.

    Only an allocation failure in so many words counts. A GPU stack's name
    alone doesn't: "CUDA error: no kernel image is available" is a kernel the
    GPU lacks, which every smaller model lacks too, so the ladder tries the
    same model on the CPU instead of downloading each smaller one.
    """
    message = str(exc).lower()
    # PyTorch's words, and ONNX Runtime's: a failed hipMalloc, cuBLAS's and cuDNN's ALLOC_FAILED.
    words = _ALLOCATION_FAILURES + ("hipmalloc", "alloc_failed")
    return any(w in message for w in words)


# Words PyTorch and the GPU stacks under it use for a failed allocation, as
# opposed to a kernel the GPU lacks, which a smaller model would lack too.
_ALLOCATION_FAILURES = ("out of memory", "failed to allocate", "miopenstatusallocfailed",
                        "hiperroroutofmemory", "cuda_error_out_of_memory")


def _torch_out_of_memory(exc):
    """Whether PyTorch failed for want of VRAM: torch.OutOfMemoryError (which
    torch.cuda.OutOfMemoryError is), or an allocation failure in so many words.

    Judged by name, so this module imports no torch.
    """
    if any(cls.__name__ == "OutOfMemoryError" for cls in type(exc).__mro__):
        return True
    message = str(exc).lower()
    return any(words in message for words in _ALLOCATION_FAILURES)


@dataclass(frozen=True)
class SamPick:
    """The SAM session auto_select_session loaded, and how it was picked."""

    session: "SamSession"
    rung: str
    mode: str                     # auto, manual or fallback
    vram_free: Optional[int]      # MiB free when Auto picked; None when not probed
    engine: Engine = Engine.ORT   # what runs it


def _torch_pick(torch_backend, want, probe_image, on_step, on_progress, on_torch_failed,
                release, torch_stack):
    """SAM on PyTorch, stepping down a rung when one runs out of VRAM.

    Returns a SamPick, or None once PyTorch has failed in some other way, or
    run out of VRAM down to MobileSAM: then on_torch_failed(rung, exc) has
    been told, and ONNX Runtime's ladder takes over. A checkpoint that can't
    be had (offline, or damaged) is such a failure: ONNX Runtime's model may
    well be cached.
    """
    if want == "auto":
        vram = probe_vram()
        vram_free = vram["free"] if vram else None
        start = rung_for_vram(vram_free or 0, bool(vram), Engine.TORCH, torch_stack)
        base_mode = "auto"
    else:
        start = want if want in LADDER else "base_plus"
        vram_free = None
        base_mode = "manual"
    for name in LADDER[LADDER.index(start):]:
        try:
            sess = SamSession(name, MODELS[name]["family"], torch_backend(name, on_progress))
            if probe_image is not None:
                sess.encode(probe_image)
            return SamPick(sess, name, base_mode if name == start else "fallback", vram_free,
                           Engine.TORCH)
        except Exception as e:  # noqa: BLE001
            if type(e).__name__ == "_Canceled":
                raise
            if on_step:
                on_step(name, e)
            oom = _torch_out_of_memory(e)
            # TRICK: a traceback keeps every frame it passes through alive,
            # the half-built model's included. Dropped, the model's memory can
            # go back to the GPU before the next one loads.
            failure = e.with_traceback(None)
        sess = None
        release()
        if not oom or name == LADDER[-1]:
            on_torch_failed(name, failure)
            return None
    return None


def auto_select_session(providers, gpu, want="auto", probe_image=None,
                        on_step=None, on_progress=None, torch_backend=None,
                        on_torch_failed=None, release=lambda: None,
                        torch_stack=TorchStack.UNKNOWN):
    """Pick and load a SAM session, stepping down the ladder on failure.

    ``providers``    onnxruntime provider list (from the worker).
    ``gpu``          whether a GPU execution provider is actually active.
    ``want``         "auto" or an explicit rung name.
    ``probe_image``  a PIL image used to force the first encode (where the GPU
                     actually reserves workspace and OOM/NaN surface).
    ``on_step``      called ``(rung, exc)`` each time an attempt is abandoned.
    ``torch_backend`` ``(rung, progress)`` -> a backend on PyTorch, when the
                     PyTorch engine runs SAM. Tried first, Auto picking by
                     PyTorch's VRAM figures. Out of memory steps down a rung on
                     PyTorch; any other failure goes to ``on_torch_failed(rung,
                     exc)``, and ONNX Runtime's ladder runs as below.
    ``release``      hands a failed PyTorch model's VRAM back (empty its cache).
    ``torch_stack``  the GPU stack under PyTorch, whose VRAM figures Auto picks by.

    Auto picks from the VRAM free right now, on every load. Failure handling
    differs by cause, and lasts for this load only; nothing is remembered:

    - out of memory: step down to a smaller model, keeping the GPU.
    - a compute failure (NaN from a broken GPU kernel, or any other error):
      retry the *same* model on CPU before stepping down, so a too-new GPU
      degrades to CPU without needless downloads.
    - a failed download, or a model file that arrived damaged: raise a
      SegAcquireError. It says nothing about the model, so a smaller one that
      happens to be cached must not stand in.

    Returns a SamPick.
    """
    if any(k in load_config() for k in _STALE_KEYS):
        save_config(**{k: None for k in _STALE_KEYS})
    if torch_backend is not None:
        pick = _torch_pick(torch_backend, want, probe_image, on_step, on_progress,
                           on_torch_failed or (lambda rung, exc: None), release, torch_stack)
        if pick is not None:
            return pick
    cpu_only = ["CPUExecutionProvider"]
    have_gpu = gpu and any(_provider_name(p) != "CPUExecutionProvider"
                           for p in providers)

    if want == "auto":
        vram = probe_vram()
        vram_free = vram["free"] if vram else None
        start = rung_for_vram(vram_free or 0, have_gpu and bool(vram))
        base_mode = "auto"
    else:
        start = want if want in LADDER else "base_plus"
        base_mode = "manual"
        vram_free = None               # nothing was probed for a model the user chose

    def load(name, prov):
        try:
            sess = SamSession.load(name, prov, progress=on_progress)
        except SegAcquireError:
            raise
        except Exception as e:
            if _is_download_error(e):
                raise SegDownloadError(name) from e
            raise
        if probe_image is not None:
            sess.encode(probe_image)
        return sess

    for name in LADDER[LADDER.index(start):]:
        attempts = ([providers, cpu_only] if have_gpu else [cpu_only])
        for prov in attempts:
            try:
                sess = load(name, prov)
                first = name == start and prov is attempts[0]
                return SamPick(sess, name, base_mode if first else "fallback", vram_free)
            except SegAcquireError:
                raise
            except Exception as e:  # noqa: BLE001
                if type(e).__name__ == "_Canceled":
                    raise      # a cancel isn't a load failure — don't step down
                if on_step:
                    on_step(name, e)
                if _looks_like_oom(e):
                    break  # a smaller model helps -> next rung on the GPU
                # compute/NaN error: try the next provider (CPU) for this model
                continue

    # Ultimate fallback: MobileSAM forced onto CPU.
    return SamPick(load("mobile", cpu_only), "mobile", "fallback", vram_free)


# ---------------------------------------------------------------------------
# Object packaging: colors, label map, per-object PNGs, extract compositing
# ---------------------------------------------------------------------------
def _obj_color(cx, cy):
    """Deterministic, position-hashed colour so an object keeps the same colour
    across selections and re-runs (not tied to detection order)."""
    key = f"{int(cx) // 8}:{int(cy) // 8}".encode()
    h = (zlib.crc32(key) % 3600) / 3600.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.68, 1.0)
    return (int(r * 255), int(g * 255), int(b * 255))


def _as_l(mask):
    """A bool mask as 0 and 255 bytes, for an "L" image.

    Straight to uint8: np.where(mask, 255, 0) makes an int64 array first,
    118 MB for a 4K photo.
    """
    return np.where(mask, np.uint8(255), np.uint8(0))


def _blur_reach(feather):
    """How far, in px, GaussianBlur(feather) carries a pixel: its three box
    blurs reach about one radius each, plus their rounding; at least 16."""
    return max(16, math.ceil(3 * feather) + 4)


def _save_soft(mask, path, feather, asset=None):
    """Write a mask as a soft-edged (anti-aliased) L PNG.

    Only the object's box, grown by the blur's reach, is blurred: the rest
    is 0 and blurs to 0, so the PNG is the same as the whole image blurred,
    at a fraction of the cost (12 objects at 4K: 0.7 s, against 4.5 s).

    With ``asset``, the blurred part's nonzero box is also written there, one
    byte a pixel, row by row. Returns ``{"box": [x, y, w, h], "path": asset}``
    for it; the box is all 0 and the path None without one, or with no pixels.
    """
    h, w = mask.shape
    x, y, bw, bh = _bbox(mask)
    im = Image.new("L", (w, h), 0)
    alpha = {"box": [0, 0, 0, 0], "path": None}
    if bw:
        pad = _blur_reach(feather) if feather > 0 else 0
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
        crop = Image.fromarray(_as_l(mask[y0:y1, x0:x1]), "L")
        if feather > 0:
            crop = crop.filter(ImageFilter.GaussianBlur(feather))
        im.paste(crop, (x0, y0))
        if asset is not None:
            bounds = crop.getbbox()
            if bounds:
                left, top, right, bottom = bounds
                with open(asset, "xb") as stream:
                    stream.write(crop.crop(bounds).tobytes())
                alpha = {"box": [x0 + left, y0 + top, right - left, bottom - top],
                         "path": asset}
    im.save(path)
    return alpha


# Clockwise 8-neighbour offsets (row, col) starting at West — for Moore tracing.
_CW = [(0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1)]


def _trace_boundary(mask):
    """Moore-neighbour boundary tracing. Returns the ordered outer contour
    (list of (x, y)) of the component containing the topmost-leftmost pixel."""
    H, W = mask.shape
    m = np.zeros((H + 2, W + 2), bool)
    m[1:-1, 1:-1] = mask
    ys, xs = np.nonzero(m)
    if xs.size == 0:
        return []
    k = np.lexsort((xs, ys))[0]              # topmost, then leftmost
    start = (int(ys[k]), int(xs[k]))
    cur = start
    back = (start[0], start[1] - 1)          # approached from the West (bg)
    out = [cur]
    limit = 8 * int(m.sum()) + 16
    for _ in range(limit):
        bi = _CW.index((back[0] - cur[0], back[1] - cur[1]))
        nxt = None
        for j in range(1, 9):
            dy, dx = _CW[(bi + j) % 8]
            p = (cur[0] + dy, cur[1] + dx)
            if m[p[0], p[1]]:
                pdy, pdx = _CW[(bi + j - 1) % 8]
                back = (cur[0] + pdy, cur[1] + pdx)
                nxt = p
                break
        if nxt is None or nxt == start:
            break
        cur = nxt
        out.append(cur)
    return [(c[1] - 1, c[0] - 1) for c in out]   # -> (x, y), unpad


def _rdp(pts, eps):
    """Ramer-Douglas-Peucker polyline simplification (keeps endpoints)."""
    n = len(pts)
    if n < 3:
        return list(pts)
    P = np.asarray(pts, float)
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        seg = P[b] - P[a]
        L2 = float(seg.dot(seg))
        rel = P[a + 1:b] - P[a]
        if L2 == 0.0:
            d = np.hypot(rel[:, 0], rel[:, 1])
        else:
            t = np.clip((rel @ seg) / L2, 0.0, 1.0)
            proj = P[a] + t[:, None] * seg
            d = np.hypot(*(P[a + 1:b] - proj).T)
        if d.size == 0:
            continue
        mi = int(np.argmax(d))
        if d[mi] > eps:
            idx = a + 1 + mi
            keep[idx] = True
            stack.append((a, idx))
            stack.append((idx, b))
    return [pts[i] for i in range(n) if keep[i]]


def _label(mask, connectivity=8):
    """Label the connected parts of a bool array: (labels, count), label 0 outside.

    `connectivity` is 8 (diagonal neighbours touch) or 4. Parts are numbered
    from 1 in the order their first pixel comes in row-major order, as a
    flood fill from each unlabelled pixel in turn would number them.

    Union-find over row runs: a run joins every run it
    touches in the row below. A 480 px outline mask has a few thousand runs,
    so this takes about 3 ms where a flood fill per pixel takes 0.16 s.
    """
    h, w = mask.shape
    edges = np.diff(np.pad(mask, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    run_y, run_x0 = np.nonzero(edges == 1)       # each run's row and first column
    run_x1 = np.nonzero(edges == -1)[1]          # and its end column, exclusive
    labels = np.zeros((h, w), np.int32)
    n = len(run_x0)
    if n == 0:
        return labels, 0
    # The runs below a run that it touches, for every run at once. Each run's
    # columns as one sorted key, row * stride + column, so a search over all
    # runs finds them in the next row only. With 8-connectivity a run also
    # touches the runs that start or end one column past it, diagonally.
    reach = 1 if connectivity == 8 else 0
    stride = w + 2
    starts = run_y * stride + run_x0
    ends = run_y * stride + run_x1
    below = (run_y + 1) * stride
    first = np.searchsorted(ends, below + run_x0 - reach, side="right")
    past = np.searchsorted(starts, below + run_x1 + reach, side="left")
    counts = np.maximum(past - first, 0)
    upper = np.repeat(np.arange(n), counts)
    lower = np.repeat(first - (np.cumsum(counts) - counts), counts) + np.arange(counts.sum())
    parent = list(range(n))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in zip(upper.tolist(), lower.tolist()):
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([root(i) for i in range(n)], np.int64)
    # Runs come in row-major order, so a part's first run holds its first pixel.
    _, first_run, part_of = np.unique(roots, return_index=True, return_inverse=True)
    number = np.empty(len(first_run), np.int32)
    number[np.argsort(first_run)] = np.arange(1, len(first_run) + 1, dtype=np.int32)
    lengths = run_x1 - run_x0
    # Each pixel of each run, as a flat index: the run's first pixel, plus 0..length-1.
    firsts = np.repeat(run_y * w + run_x0 - (np.cumsum(lengths) - lengths), lengths)
    labels.reshape(-1)[np.arange(lengths.sum()) + firsts] = np.repeat(
        number[part_of.reshape(-1)], lengths)
    return labels, len(first_run)


# An object smaller than this many px gets no outline.
_OUTLINE_MIN_AREA = 80


def contour(mask, epsilon=1.8, min_area=_OUTLINE_MIN_AREA, max_pts=500, max_dim=480):
    """All boundary polylines of ``mask`` (each a list of [x, y] in original-image
    px): the outer contour of every connected component PLUS its holes, so
    complex or disjoint objects (branchy trees, rings) outline correctly. The
    mask is traced at reduced resolution for speed on large images, then scaled
    back. Empty for tiny masks."""
    if np.count_nonzero(mask) < min_area:
        return []
    H, W = mask.shape
    if max(H, W) > max_dim:
        sc = max_dim / max(H, W)
        sw, sh = max(1, round(W * sc)), max(1, round(H * sc))
        small = np.asarray(Image.fromarray(_as_l(mask)).resize(
            (sw, sh), Image.NEAREST)) > 127
    else:
        small, sw, sh = mask, W, H
    up = W / sw                                  # small px -> original px
    small_min = max(8, int(min_area * (sw * sh) / (W * H)))

    # Each part's size counted once, and a mask made only for the parts kept:
    # a speckled mask has thousands of parts, and a mask and a count for each
    # take 3 s on a fragmented 480 px one.
    regions = []
    lab, n = _label(small, 8)
    sizes = np.bincount(lab.reshape(-1), minlength=n + 1)
    for k in range(1, n + 1):
        if sizes[k] >= small_min:
            regions.append(lab == k)
    # holes = background components that don't touch the border
    blab, bn = _label(~small, 4)
    sizes = np.bincount(blab.reshape(-1), minlength=bn + 1)
    border = (set(blab[0, :].tolist()) | set(blab[-1, :].tolist())
              | set(blab[:, 0].tolist()) | set(blab[:, -1].tolist()))
    for k in range(1, bn + 1):
        if k in border:
            continue
        if sizes[k] >= max(6, small_min // 4):
            regions.append(blab == k)

    polys = []
    for reg in regions:
        poly = _trace_boundary(reg)
        if len(poly) < 3:
            continue
        poly = [(x * up, y * up) for x, y in poly]
        poly = _rdp(poly, epsilon)
        if len(poly) > max_pts:
            step = int(np.ceil(len(poly) / max_pts))
            poly = poly[::step]
        polys.append([[int(round(x)), int(round(y))] for x, y in poly])
    return polys


def _save_idmap(arr, path):
    """Encode a uint16 id-per-pixel array as ``R + G*256`` in an RGB PNG."""
    H, W = arr.shape
    rgb = np.zeros((H, W, 3), np.uint8)
    rgb[..., 0] = (arr & 0xFF).astype(np.uint8)
    rgb[..., 1] = (arr >> 8).astype(np.uint8)
    Image.fromarray(rgb, "RGB").save(path)
    return path


@dataclass(frozen=True)
class Layer:
    """One object's hard mask, kept as the part inside its box.

    A 4K photo's full-size mask is 8 MB; most objects' boxes are far smaller,
    so the worker can keep every object's to rebuild the lookup maps after an
    edit without reading the PNGs back.
    """

    x: int
    y: int
    crop: np.ndarray          # bool, the object's box

    @classmethod
    def of(cls, mask):
        rows = np.flatnonzero(mask.any(axis=1))
        cols = np.flatnonzero(mask.any(axis=0))
        if rows.size == 0:
            return cls(0, 0, np.zeros((0, 0), bool))
        y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        return cls(int(x0), int(y0), mask[y0:y1, x0:x1].copy(order="C"))

    @property
    def bbox(self):
        h, w = self.crop.shape
        return [self.x, self.y, w, h]

    @property
    def area(self):
        return int(np.count_nonzero(self.crop))

    def paint(self, canvas, value):
        """Set `canvas` to `value` wherever the object is."""
        h, w = self.crop.shape
        canvas[self.y:self.y + h, self.x:self.x + w][self.crop] = value


def publish_mask(mask, layer, path, feather=0.8):
    """Write a mask's soft PNG at ``path``, plus two crops beside it that the
    window can read without NumPy (segment_geometry.HitMask reads the first).

    Returns ``{"hit": ..., "alpha": ...}``:
      - ``hit``: the hard mask in ``layer``'s box, one bit a pixel, least
        significant bit first, each row ``stride`` bytes; and its area in px.
        Picking and nesting use these exact pixels, never the soft edge.
      - ``alpha``: the soft edge, as _save_soft writes it. Its box is its own:
        the blur reaches past the hard box.

    Each crop gets a new name and is opened to be created, never rewritten,
    so a reader holding a path never sees it change.
    """
    asset = os.path.join(os.path.dirname(path), uuid4().hex)
    packed = np.packbits(layer.crop, axis=1, bitorder="little")
    hard_path = asset + ".bits"
    with open(hard_path, "xb") as stream:
        stream.write(packed.tobytes())
    return {
        "hit": {"path": hard_path, "box": layer.bbox, "stride": packed.shape[1],
                "area": layer.area},
        "alpha": _save_soft(mask, path, feather, asset + ".alpha8"),
    }


def read_hit(hit, size):
    """A publish_mask ``hit`` crop as the bool mask of the whole (W, H) image."""
    W, H = size
    x, y, w, h = hit["box"]
    mask = np.zeros((H, W), bool)
    if w and h:
        packed = np.fromfile(hit["path"], np.uint8).reshape(h, hit["stride"])
        mask[y:y + h, x:x + w] = np.unpackbits(packed, axis=1, count=w,
                                               bitorder="little").astype(bool)
    return mask


def read_alpha(alpha, size):
    """A publish_mask ``alpha`` crop as the uint8 alpha of the whole (W, H) image."""
    W, H = size
    x, y, w, h = alpha["box"]
    out = np.zeros((H, W), np.uint8)
    if alpha["path"]:
        out[y:y + h, x:x + w] = np.fromfile(alpha["path"], np.uint8).reshape(h, w)
    return out


def save_alpha_crop(alpha, path):
    """Write a uint8 HxW alpha's nonzero box, one byte a pixel, as publish_mask's ``alpha``.

    The file is opened to be created, never rewritten. Returns ``{"path",
    "box"}``; the path is None and the box all 0 when no pixel is set.
    """
    rows = np.flatnonzero(alpha.any(axis=1))
    if rows.size == 0:
        return {"path": None, "box": [0, 0, 0, 0]}
    cols = np.flatnonzero(alpha.any(axis=0))
    y0, y1, x0, x1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    with open(path, "xb") as stream:
        stream.write(np.ascontiguousarray(alpha[y0:y1, x0:x1], np.uint8).tobytes())
    return {"path": path, "box": [x0, y0, x1 - x0, y1 - y0]}


def _centre(layer):
    """The mean (x, y) of a Layer's pixels, in image px; it has at least one.

    From per-column and per-row counts: np.nonzero's coordinate lists took
    9 ms for a 1 MP object. Each sum is an exact integer, so the mean is the
    same float as theirs, and the colour it picks stays the same.
    """
    crop = layer.crop
    h, w = crop.shape
    area = np.count_nonzero(crop)
    sum_x = int(np.count_nonzero(crop, axis=0) @ np.arange(w))
    sum_y = int(np.count_nonzero(crop, axis=1) @ np.arange(h))
    return layer.x + sum_x / area, layer.y + sum_y / area


def _object_record(oid, mask, layer, path):
    """What the window gets for one object: its colour, box, area, outline and PNG."""
    return {"id": oid, "color": "#%02x%02x%02x" % _obj_color(*_centre(layer)),
            "bbox": layer.bbox, "area": layer.area, "mask": path,
            "contour": contour(mask)}


def write_maps(layers, size, out_dir, prefix):
    """Write the three lookup maps for hit-testing objects.

    `layers` is [(id, Layer)]. The maps:
      - ``label``   : the most *specific* object per pixel (smallest on top)
      - ``general`` : the most *general* object per pixel (largest on top)
      - ``depth``   : how many objects overlap each pixel (an ``L`` PNG)
    ids are encoded ``R + G*256`` (0 = background). Returns their paths.
    """
    W, H = size
    label = np.zeros((H, W), np.uint16)
    general = np.zeros((H, W), np.uint16)
    depth = np.zeros((H, W), np.uint16)
    by_area = sorted(layers, key=lambda entry: entry[1].area, reverse=True)
    for oid, layer in by_area:                # smallest painted last -> on top
        layer.paint(label, oid)
        h, w = layer.crop.shape
        depth[layer.y:layer.y + h, layer.x:layer.x + w] += layer.crop
    for oid, layer in reversed(by_area):      # largest painted last -> on top
        layer.paint(general, oid)
    maps = {
        "label": _save_idmap(label, os.path.join(out_dir, f"{prefix}_labelmap.png")),
        "general": _save_idmap(general, os.path.join(out_dir, f"{prefix}_general.png")),
        "depth": os.path.join(out_dir, f"{prefix}_depth.png"),
    }
    Image.fromarray(np.minimum(depth, 255).astype(np.uint8), "L").save(maps["depth"])
    return maps


def save_objects(masks, size, out_dir, prefix, feather=0.8, cancel=None, progress=None,
                 total=None):
    """Write soft per-object mask PNGs + the lookup maps (write_maps) for
    hit-testing. Returns ``(maps, objects, layers)``; layers is [(id,
    Layer)], for later edits.

    Besides its PNG, each object gets publish_mask's two crops, and its
    record their ``hit`` and ``alpha``.

    ``masks`` can come in any order, and as an iterator (scan_masks'
    survivors) when ``total`` says how many: each full-size mask is let go
    once its object is written, so at 4K a scan holds one 8 MB mask, not
    one per object. Ids go by area, largest first, and name each PNG.

    Each object takes ~0.4 s at 4K (its PNG and outline), so ``progress(done,
    total)`` is called after each one and ``cancel`` (a threading.Event) is
    checked before each; a set cancel raises SegCanceled."""
    os.makedirs(out_dir, exist_ok=True)
    if total is None:
        total = len(masks)
    masks = iter(masks)
    records = []
    for idx in range(total):
        if cancel is not None and cancel.is_set():
            raise SegCanceled("building layers")
        if progress and idx:
            progress(idx, total)
        mask = next(masks)
        layer = Layer.of(mask)
        if layer.area == 0:
            del mask
            continue
        # Named by its place in the scan: its id waits until every area is known.
        mp = os.path.join(out_dir, f"{prefix}_scan{idx + 1}.png")
        assets = publish_mask(mask, layer, mp, feather)
        records.append(({**_object_record(0, mask, layer, mp), **assets}, layer))
        # Before the next mask is made, or both are held at once.
        del mask
    # The lookup maps take a while too: check once more, and count the run as
    # done only once they are written.
    if cancel is not None and cancel.is_set():
        raise SegCanceled("building layers")
    records.sort(key=lambda record: -record[0]["area"])
    objs, layers = [], []
    for oid, (record, layer) in enumerate(records, 1):
        path = os.path.join(out_dir, f"{prefix}_obj{oid}.png")
        os.replace(record["mask"], path)
        record.update(id=oid, mask=path)
        objs.append(record)
        layers.append((oid, layer))
    maps = write_maps(layers, size, out_dir, prefix)
    if progress and total:
        progress(total, total)
    return maps, objs, layers


@dataclass(frozen=True)
class KnownObject:
    """An object mask PNG already read: what the window got for it, and its Layer."""

    record: dict
    layer: Layer


def rebuild_objects(entries, size, out_dir, prefix, known):
    """Objects after an edit (a refined, merged or removed object), with new maps.

    Args:
        entries: [(id, [mask PNG, ...])] in the window's order. One PNG is
            the object as it is; several are merged into one new PNG.
        size: the image's (W, H).
        out_dir, prefix: where merged PNGs and the maps go, and their names.
        known: {PNG path: KnownObject}, read and brought up to date: an
            object already seen costs no PNG read or outline, and one no
            longer among the objects is let go, so 100 refines keep one.

    Returns:
        (maps, objects), as save_objects gives them; an object whose mask is empty is left out.
    """
    objs, layers = [], []
    for oid, paths in entries:
        if len(paths) == 1 and paths[0] in known:
            seen = known[paths[0]]
            objs.append({**seen.record, "id": oid})
            layers.append((oid, seen.layer))
            continue
        alpha = load_union(paths)
        if len(paths) == 1:
            path = paths[0]
        else:
            path = os.path.join(out_dir, f"{prefix}_obj{oid}.png")
            Image.fromarray(alpha, "L").save(path)
        mask = alpha >= 128
        layer = Layer.of(mask)
        if layer.area == 0:
            continue
        record = _object_record(oid, mask, layer, path)
        known[path] = KnownObject(record, layer)
        objs.append(record)
        layers.append((oid, layer))
    current = {o["mask"] for o in objs}
    for path in [p for p in known if p not in current]:
        del known[path]
    return write_maps(layers, size, out_dir, prefix), objs


def save_mask(mask, path, feather=0.8):
    """Write a single soft-edged mask PNG; return its (x, y, w, h) bbox."""
    _save_soft(mask, path, feather)
    return list(_bbox(mask))


# A preview mask's longest side, and the size its outline is traced at: the
# outline of a full-size mask took 0.3-0.7 s at 4K, this one ~0.08 s.
PREVIEW_SIDE = 1024
_PREVIEW_OUTLINE_SIDE = 240


def save_preview(mask, size, path):
    """Write a preview mask (SamSession.preview_mask) quickly, as is.

    Args:
        mask: the bool preview mask.
        size: the original image's (W, H).
        path: where the PNG goes.

    Returns:
        (bbox, contour), both in original-image px like save_mask's.
    """
    Image.fromarray(np.where(mask, 255, 0).astype(np.uint8), "L").save(path, compress_level=1)
    W, H = size
    sx, sy = W / mask.shape[1], H / mask.shape[0]
    x, y, w, h = _bbox(mask)
    bbox = [round(x * sx), round(y * sy), round(w * sx), round(h * sy)]
    min_area = max(1, int(_OUTLINE_MIN_AREA / (sx * sy)))     # in the preview's px
    polys = contour(mask, min_area=min_area, max_dim=_PREVIEW_OUTLINE_SIDE)
    return bbox, [[[round(px * sx), round(py * sy)] for px, py in poly] for poly in polys]


def load_union(paths):
    """Combine soft mask PNGs into one uint8 alpha (max), keeping soft edges."""
    out = None
    for p in paths:
        a = np.asarray(Image.open(p).convert("L"))
        out = a if out is None else np.maximum(out, a)
    return out


def _hex_to_rgb(s):
    s = s.lstrip("#")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def composite_extract(src_pil, alpha, bg, dst, blur=background.STRENGTH_DEFAULT,
                      png_options=None):
    """Composite the ``alpha`` (uint8 HxW) cutout of ``src_pil`` over ``bg`` and
    save to ``dst``. ``bg`` is "transparent" / "blur" / "#rrggbb"; ``blur`` is
    the blur strength (background.py). ``png_options`` go to Pillow's PNG
    encoder; none gives its defaults."""
    src = src_pil.convert("RGB")
    cutout = src.convert("RGBA")
    cutout.putalpha(Image.fromarray(alpha.astype(np.uint8), "L"))
    options = png_options or {}
    if bg == "transparent":
        cutout.save(dst, **options)
    elif bg == "blur":
        base = background.blur_behind(src, cutout.getchannel("A"), blur).convert("RGBA")
        base.alpha_composite(cutout)
        base.convert("RGB").save(dst, **options)
    else:
        flat = Image.new("RGBA", cutout.size, _hex_to_rgb(bg) + (255,))
        flat.alpha_composite(cutout)
        flat.convert("RGB").save(dst, **options)
    return dst
