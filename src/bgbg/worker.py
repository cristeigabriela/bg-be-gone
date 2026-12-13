#!/usr/bin/env python3
"""Background-removal + segmentation worker for bg-be-gone.

Runs inside the bundled virtualenv. Speaks line-delimited JSON on stdin/stdout
so the GTK frontend can keep a model resident on the GPU across requests. Heavy
work runs on a background thread so a ``seg_cancel`` message can interrupt a slow
"segment everything" pass while it is still running.

Background removal needs ``rembg`` (imported lazily); segmentation needs only
``onnxruntime`` + ``numpy`` + ``pillow`` (via :mod:`segmentation`). Either half
can be absent — a segmentation-only install ships without rembg.

Requests (one JSON object per line on stdin):
  {"op":"single","input":P,"output":P,"model":M,"edge":E,"bg":BG,"blur":S,
   "keep_dir":D?,"preview":bool?,"png":"fast"?,"id":N}
      # edge, on "batch", "gif" and "recomposite" too: the Edge quality
      #   (edgequality.EdgeQuality), "off" when left out. An older window's
      #   "alpha":true means "soft". "refined" and "finest" run ViTMatte,
      #   with "edge_progress" replies per tile, and need PyTorch
      # keep_dir: keep what recomposite needs
      # preview: false skips the checkered preview of a transparent result;
      #   the reply's "preview" is then the output itself
      # png "fast": the output and the kept picture and cut-out are only for
      #   the window to read, so they're compressed less (Png.FAST); left
      #   out, they're written as a saved file is
      # optional "precision":"fp16"|"fp32", on "batch" and "gif" too: what
      #   BiRefNet runs in on PyTorch; fp16 when left out. The window sends
      #   fp32 when its "Full precision" setting is on. fp16 gives way to
      #   fp32 for this worker's life once it breaks (a "precision" reply).
  {"op":"batch","input_dir":D,"output_dir":D,"model":M,"edge":E,"bg":BG,
   "pattern":"{name}_nobg","id":N}
      # optional "format":"original|png|webp|jpeg": what each still is
      #   written as, png by default; jpeg only with a background to flatten
      #   onto. "original" keeps each still's own format, or writes PNG when
      #   that can't hold the result (batchformat.py). Each file's "done"
      #   reply says why it's in its format, in "reason": "own", "picked",
      #   "no_transparency" or "not_writable"
      # optional "files":[P,...]: exactly these, in order, not input_dir's images
      # optional "thumbs":D: a folder for each result's small preview, named
      #   in its batch_file reply
      # an animated GIF, WebP or PNG is written as one again, in its own
      #   format, every frame cut out as "gif" cuts them
  {"op":"gif","input":P,"output":P,"model":M,"edge":E,"bg":BG,"blur":S,
   "rot":0..3,"fh":bool,"fv":bool,"keep_dir":D?,"id":N}   # per-frame removal;
                                     # an animated GIF, WebP or PNG by output
  {"op":"convert","input":P,"output":P,"max_size":int,"id":N}
      # re-encode as output's format; max_size (optional) shrinks it to fit a
      # square that size, upright, for a thumbnail. A color profile is kept.
  {"op":"turn","input":P,"output":P,"rot":0..3,"fh":bool,"fv":bool,"id":N}
      # an animation, every frame turned as "gif" turns them, in its own
      # format; answers "converted"
  {"op":"frames","input":P,"id":N}           # count an image's frames
  {"op":"cancel","id":N}     # stop request N: running, or skipped once it's due
  {"op":"models"}
  {"op":"seg_load","input":P,"model":"auto|large|base_plus|small|tiny|mobile",
   "maskdir":D,"id":N}
  {"op":"seg_everything","points_per_side":int?,"cleanup":false?,"smooth":false?,"id":N}
      # cleanup false: each mask keeps its specks and pinholes (seg.Cleanup);
      #   smooth false: its edge keeps SAM's checker (seg.Smoothing);
      #   seg_refine takes both too
  {"op":"seg_refine","points":[[x,y,label],...]?,"box":[x0,y0,x1,y1]?,
   "mask":P?,"draft":bool?,"id":N}
      # one decode from any mix: clicks (label 1 keeps, 0 removes), a box, and
      # a starting mask (an object's PNG). Answers seg_mask. "draft": a quick
      # mask at most 1024 px across, while a box is dragged; send one without
      # it after.
      # optional "after":P: the mask PNG a full decode before this one
      #   answered with. When this one is a corrective click (its box and
      #   clicks, and more clicks), it starts from that decode's logits,
      #   in place of "mask"
      # optional "purpose":"find": a find for the Objects list. Answers
      #   seg_found with every mask the model gave, not seg_mask with its
      #   best; a draft still answers seg_mask.
  {"op":"seg_split","hit":{...},"alpha":{...}?,"marks":[{"id":s,"x":x,"y":y,
   "shape":k?,"rest":"suggested|declined"?},...],"drags":[{"points":[[x,y],...],"radius":r,"part":s?},...],"id":N}
      # Split mode's parts of one object (segment_split), from its hard mask and
      # soft edge as seg_mask's hit and alpha name them. Marks decode with SAM;
      # a drag with "part" repaints to it, one without cuts along its line.
      # Answers seg_split: the map "box" [l,t,r,b], and each part's "id",
      # "label", "mark", "shapes", "shape", "kind" (piece|click|rest), and its "hit" and
      # "territory" as hit crops (the territory over the whole box), and the
      # "specks" joined to them as one hit crop, or null.
  {"op":"seg_set_objects","objects":[{"id":k,"masks":[P,...]},...],"id":N}
      # the objects after an edit, in order: one PNG each, or several to
      # merge into one. Answers seg_objects with new lookup maps.
  {"op":"seg_matte","masks":[P,...],"input":P?,"id":N}
      # alpha matting solves each object's edge again, in a band around it.
      # Answers seg_matte; needs no SAM model loaded.
  {"op":"seg_matte","asset":{"hit":{...},"alpha":{...}},"input":P?,"id":N}
      # the redesigned page's form: one object, its decode's asset as
      # seg_mask's hit and alpha name it. SAM's hard mask is matted, into a
      # new crop file; nothing is kept here (the window keys it).
  {"op":"seg_extract","masks":[P,...]|"mask":P|"ids":[...],"input":P,"bg":BG,
   "blur":int,"output":P,"matte":bool?,"png":"fast"?,"id":N}   # needs no model
      # png: as for "single", for the live preview; Save selection leaves it out
      # matte: each mask's edge is solved again by alpha matting first, as
      # seg_matte does, with seg_progress "matte" for each one it solves; a
      # mask already solved for this image is reused. A cancel stops it
      # between objects.
  {"op":"seg_render","recipe":R,"input":P,"output":P,"bg":BG,"blur":S,"png":"fast"?,
   "edges":{"coverage":P,"colors":P}?,"colors":true?,"id":N}      # needs no model
      # Segment's Result from a segment_recipe recipe R (its to_json), as a
      # PNG. Runs on a render lane of its own, so it answers while a Find all
      # or a model load holds every other request; its cancel stops only it,
      # between bands. output must not exist yet: each attempt has its own.
      # edges: a refined Result, seg_edges's artifact for this recipe. Its
      # coverage is drawn with the photo's own alpha multiplied in once, and its
      # colors stand in for the photo's.
      # colors: a refined Result whose rows hold their refined edges: the
      # subject's colors under its soft pixels, from seg_colors's cache only.
      # A tile not estimated yet shows its last colors, or the photo's own,
      # and seg_rendered says how many with "colors_pending".
  {"op":"seg_colors","recipe":R,"input":P,"id":N}      # needs no model
      # the colors "colors" renders read, estimated for every tile of R's
      # soft pixels not cached yet (pymatting, CPU), on a colors lane of its
      # own: renders never wait for it. Answers seg_colors.
  {"op":"seg_edges","recipe":R,"base":R?,"intent":[I]?,"input":P,"edge":E,
   "scope":[id]?,"rows":P?,"check":true?,"coverage":P?,"colors":P?,"band":P,
   "device":"cpu"?,"id":N}
      # Edge quality's Refined or Finest on Segment's Result (edge_refine), on
      # an edges lane of its own. ViTMatte refines only edges between kept
      # pixels and transparency, never a seam between kept objects.
      # - scope: the rows to refine (every row Result reads by default). It
      #   plans Result's whole trimap, then runs only the tiles along them;
      #   their parts and cutters are refined with them (scope_of).
      # - rows: a path stem: each refined row's edge is written at
      #   "<rows>.<id>.alpha", one byte a pixel over its box
      #   (segment_handback.Edge).
      # - check: answer seg_edges_check with each row's key, and stop.
      # - recipe: Result with the brush strokes; the refine's trimap is its.
      # - base: the recipe without brush strokes, when the edit has any: the
      #   pixels the strokes raised, for the specks rule.
      # - intent: each stroked row's segment_recipe.RowIntent, a compound's
      #   too: what its strokes decided, as hard-mask crops.
      # - Kept as they are: what a stroke decided, the photo's clear pixels,
      #   the inside of a cut, and a thin hole. A paint-in's leftover specks
      #   go back to ViTMatte (edge_refine.released_specks).
      # - Writes the artifact: coverage (L PNG, before the photo's own alpha)
      #   and colors (the photo, with the subject's colors under the band).
      # - Replies seg_progress per phase, in order (RefinePhase), each with
      #   "seconds" since the request began: "prepare" (layers, constraints,
      #   the trimap); "band", the band on the side Result keeps at Off (for
      #   the shimmer), before ViTMatte loads; "download" (bytes) or "load";
      #   "refine" per tile ("warming" as on edge_progress); "colors" per
      #   tile. edge_waiting while another GPU job runs.
      # - A cancel stops it at any step, its wait for the GPU too, and it
      #   answers seg_canceled.
  {"op":"seg_render","recipe":R,"proposed":R,"box":[x,y,w,h]?,"output":P,"id":N}
      # the hatch of turning recipe into proposed, over box (the whole photo
      # by default): one segment_document.Loss byte a pixel, row by row
  {"op":"seg_snap","input":P,"stroke":S,"version":n,"id":N}   # needs no model
      # one Edit shape brush stroke's coverage, following the photo's edges
      # (segment_snap): S is segment_paint.Stroke's to_json. Runs on a brush
      # lane of its own, beside the worker thread and the render lane.
  {"op":"seg_cancel","id":N}                 # the same as cancel
  {"op":"engine_status","id":N}              # waits for PyTorch's start-up, if any
  {"op":"engine_status","engine":"torch","id":N}   # PyTorch's own state, whatever settings say
  {"op":"shutdown"}       # stops what runs; a batch result being written gets its
                          # name first (up to 5 s), then "exiting" goes out

BG is "transparent", "blur" or "#rrggbb" to flatten onto. S is the blur
strength, 1-100, relative to the picture's size (background.py).

Re-compositing a kept result onto another background, with no model, from
the keep_dir its "single" or "gif" wrote:
  {"op":"recomposite","keep_dir":D,"output":P,"bg":BG,"blur":S,"edge":E?,
   "preview":bool?,"png":"fast"?,"id":N}    # a still; preview and png as for "single"
  {"op":"recomposite","keep_dir":D,"input":P,"output":P,"bg":BG,"blur":S,
   "edge":E?,"rot":0..3,"fh":bool,"fv":bool,"id":N}
      # an animation: its source, as for "gif"
      # edge: as for "single", whatever the Generate had:
      # the keep_dir holds the model's own mask, so no model runs for it

Responses (one JSON object per line on stdout):
  {"type":"ready","models":[...],"providers":[...],"seg":bool,"bgremove":bool,
   "seg_models":[{"rung":R,"label":L}],"engines":["ort"]|["ort","torch"],
   "engine":"ort"|"torch",                   # what runs BiRefNet and SAM
   "engine_why":str,                         # why, in a few words: "it's installed"
   "torch_stack":"rocm"|"cuda"|"unknown",    # what the installed torch was built for
   "settings":P,                             # the settings.json this worker reads
   "vitmatte":{"unavailable":str|null,"downloaded":[E,...]}}
      # vitmatte: why Edge quality's Refined and Finest can't run here (no
      # PyTorch), and the stops whose weights are already in the models folder
  {"type":"engine_status","engine":"ort"|"torch","state":"ready"|"failed"|...,
   "reason":str|null,"device":str|null,"failed":{"birefnet"|"sam":why},"id":N}
  {"type":"engine_started","engine":"torch","state":"ready"|"failed",
   "reason":str|null,"label":str|null,      # PyTorch's start-up is over (no id)
   "failed":{"birefnet"|"sam":why},         # models that failed their own check
   "half":"usable"|"unusable","half_reason":str|null}   # BiRefNet's fp16 check
  {"type":"loading","model":M,"id":N}
  {"type":"download","model":M,"done":bytes,"total":bytes,"id":N}   # first use
  {"type":"device","provider":P,"label":L,"gpu":bool,"model":M,"engine":"ort"|"torch",
   "precision":"fp16"|"fp32"?,"id":N}       # a session made: what runs it, for that model
      # precision: on PyTorch only, what it runs in
      # A GPU fault that a fresh session didn't fix moves the model, or
      # Segment, to the CPU until the worker restarts: a "notice" says why,
      # once, and a "device" names the CPU (model: Segment's rung, for SAM)
      # with "gpu_failed": the fault in a few words, as each later one does
  {"type":"precision","half":"unusable","reason":str,"id":N}
      # an fp16 result came out non-finite: BiRefNet runs in fp32 from now
      # on, whatever is asked, until the worker restarts
  {"type":"progress","done":i,"total":n,"name":str,"id":N}
  {"type":"edge_progress","done":i,"total":n,"warming":true?,"id":N}
      # ViTMatte's tiles, for a cut-out. warming: on the first report of its
      # first run on the GPU in this worker, which compiles kernels (10-14 s)
  {"type":"edge_progress","phase":"band","band":{"path":P,"box":[x,y,w,h]},"id":N}
      # the band a cut-out's refine solves (255 in it), before any tile runs
  {"type":"edge_waiting","for":str,"id":N}   # a refine waits for another GPU job
  {"type":"edge_device","quality":E,"gpu":bool,"id":N}   # a ViTMatte loaded
  {"type":"edge_ask_cpu","quality":E,"reason":str,"seconds":n,"message":str,"id":N}
      # the GPU couldn't run a refine (out of memory twice, or a fault): it
      # stopped. Sent again with "device":"cpu", it runs on the CPU (about
      # seconds); nothing runs on the CPU without that
  {"type":"seg_edges","coverage":P?,"colors":P?,"rows":[W],"see_through":f,
   "solved":n,"cached":n,"seconds":f,"id":N}
      # W: {"id","key","alpha":P?,"box":[x,y,w,h]?} per refined row; "alpha"
      #   only for a row that keeps an edge (a leaf, a group's edit layer).
      #   The key names what its edge read (segment_handback.row_keys).
      # see_through: the share of solid pixels the refine made see-through
      # (edge_refine.see_through); recomposited and a batch's batch_file carry
      # it too, after a refine. An animation's batch_file says "edge":"soft"
      # when it kept Soft for a heavier level
  {"type":"seg_edges_check","rows":[{"id","key"}],"seconds":f,"id":N}
      # a check's answer: the same keys a refine would reply
  {"type":"done_single","output":P,"preview":P,"seconds":f,"device":D,"id":N}
      # D: {"provider","label","gpu"} it last ran on; done_batch and gif_done
      # carry it too, so every finished job says where it ran
  {"type":"batch_file","input":P,"name":str,"state":S,"output":P,"thumb":P,
   "message":str,"frame":i,"frames":n,"id":N}
      # one image of a batch: S is "working" (an animation's again for each
      # frame, with the frame it's on), "done" (with output, and thumb when
      # asked for) or "failed" (with message)
  {"type":"done_batch","count":n,"total":n,"failed":[{"name","message"}],
   "renamed":n,"shortened":n,"seconds":f,"outdir":P,"id":N}
      # renamed: results that got a number; shortened: ones cut to fit the
      # file system's longest name
  {"type":"gif_progress","done":i,"total":n,"id":N}
  {"type":"gif_done","output":P,"preview":P,"frames":n,"seconds":f,"device":D,"id":N}
  {"type":"converted","output":P,"frames":n,"id":N}
  {"type":"frames","frames":n,"id":N}
  {"type":"canceled","scope":"single|batch|gif","id":N}
  {"type":"seg_download","done":i,"total":n,"id":N}
  {"type":"seg_step","rung":R,"message":str,"id":N}
  {"type":"seg_ready","rung":R,"model":L,"provider":P,"label":L,"gpu":bool,
   "mode":auto|manual|fallback,"family":str,"vram_free":MiB|null,
   "engine":"ort"|"torch","prompts":["box","mask","points"],"id":N}
      # vram_free: what Auto's pick was based on; null when nothing was probed
      # prompts: what seg_refine can use with this model
      # gpu_failed: why Segment runs on the CPU, once a GPU fault moved it there
  {"type":"seg_progress","phase":"points|layers|matte|refine","done":i,"total":n,"id":N}
      # seg_edges's phases: prepare|band|download|load|refine|colors, with "seconds"
  {"type":"seg_objects","label_map":P,"count":n,"objects":[...],"id":N}
      # an object: id, color, bbox, area, mask, contour; and hit and alpha,
      # as on seg_mask, for one seg_everything found
  {"type":"seg_mask","mask":P,"score":f,"bbox":[x,y,w,h],"contour":[...],
   "hit":{"path":P,"box":[x,y,w,h],"stride":n,"area":n}?,
   "alpha":{"path":P|null,"box":[x,y,w,h]}?,"ignored":["mask"]?,"draft":true?,"id":N}
      # hit: the exact hard mask in its box, one bit a pixel, rows of stride
      # bytes; alpha: the soft edge in its own box, one byte a pixel
      # (seg.publish_mask); neither on a draft
      # ignored (seg_refine): prompts this model can't use, left out
      # draft: the mask PNG is smaller than the image; scale it to fit
  {"type":"seg_found","candidates":[{"output":k,"score":f,"mask":P,"bbox":[x,y,w,h],
   "area":n,"hit":{...},"alpha":{...},"contour":[...]}],"best_index":i|null,
   "ignored":["mask"]?,"id":N}
      # a find's masks, largest first: SAM 2.1 gives 3, MobileSAM 1. output:
      # its place among the model's own; score: the model's, unrounded; hit
      # and alpha as on seg_mask. best_index: the best-scored, in this list,
      # which a click keeps. An empty mask is left out, so no candidates
      # (best_index null) means the decode worked and found nothing.
  {"type":"seg_matte","masks":[{"source":P,"mask":P,"bbox":[x,y,w,h],
   "contour":[...]}],"seconds":f,"id":N}
  {"type":"seg_matte","source":P,"version":n,"alpha":{"path":P|null,"box":[x,y,w,h]},
   "seconds":f,"id":N}
      # to an "asset" request: source, its hit's path; version, the matting's
      # (segment_matte.MATTE_VERSION); alpha, the matte as seg_mask's alpha
  {"type":"seg_snap","version":n,"coverage":{"box":[x,y,w,h],"zlib":str},"seconds":f,"id":N}
      # version: segment_brush.SNAP_VERSION; coverage: one alpha byte a pixel
      # over the stroke's box, zlib-compressed, then base64 (segment_brush)
  {"type":"seg_extracted","output":P,"seconds":f,"id":N}
  {"type":"seg_rendered","output":P,"digest":str,"colors_pending":n?,"seconds":f,"id":N}
      # digest: the recipe's (Recipe.digest), the Result this file shows
      # colors_pending: with "colors", the tiles whose colors seg_colors owes
  {"type":"seg_colors","solved":n,"seconds":f,"id":N}
      # solved: the tiles it estimated; the rest were cached
  {"type":"seg_effect","output":P,"box":[x,y,w,h],"removed":n,"thinned":n,
   "kept_by":[k,...],"seconds":f,"id":N}
      # kept_by: rows still keeping pixels the action takes from another
  {"type":"seg_canceled","id":N}
  {"type":"notice","message":str,"id":N|null,"action":str?,"reason":str?,"what":str?,"once":str?}
      # shown to the user; id null at start-up
      # action: a button to add (selection.NoticeAction), e.g. "gpu-support"
      # reason, what: why, and the model it's about, for the dialog an action makes
      # once: names this failure; the window shows each once (a failed PyTorch install)
  {"type":"error","message":str,"id":N}
  {"type":"exiting","part_left":bool}   # the last reply; part_left: a batch's
                                        # part file couldn't be deleted
"""
import os
import sys
import glob

# The stream replies go out on, once _claim_stdout has run; until then, stdout.
_replies = None


def _claim_stdout():
    """Keep stdout's pipe for replies alone; anything else written to stdout goes to the log.

    Otherwise a library's print, or a C library's printf, shares the replies'
    pipe. Text without a newline then glues onto the next reply, which the
    window can't parse and drops, so that job never ends.
    """
    global _replies
    if _replies is not None:
        return
    sys.stdout.flush()
    replies_fd = os.dup(1)
    os.dup2(2, 1)          # fd 1, which sys.stdout and C both write to, is stderr's file now
    # The same encoding and newlines as sys.stdout, so each reply's bytes are as before.
    _replies = open(replies_fd, "w", encoding=sys.stdout.encoding, errors=sys.stdout.errors)


if __name__ == "__main__":
    _claim_stdout()        # before any import below can write to stdout

import plat  # noqa: E402

# Before onnxruntime is imported anywhere: the GPU stack reads its settings
# only at start-up, and a provider with no code for this card can reset the GPU.
plat.prepare_process()

import gc  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import contextlib  # noqa: E402
import enum  # noqa: E402
import functools  # noqa: E402
import errno  # noqa: E402
import time  # noqa: E402
import queue  # noqa: E402
import hashlib  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import uuid  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
import http.client  # noqa: E402
import urllib.error  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Optional  # noqa: E402

import numpy as np  # noqa: E402
from PIL import Image, ImageOps, PngImagePlugin, UnidentifiedImageError, features  # noqa: E402
# Imports onnxruntime, then rembg when it is installed.
from engines import Device, HalfPrecision, Precision, TorchModel  # noqa: E402
from engines import gpufault  # noqa: E402
from engines import ort as ort_engine  # noqa: E402
from engines import selection  # noqa: E402
from engines import torch_birefnet  # noqa: E402  (imports no torch itself)
from engines import torch_vitmatte  # noqa: E402  (nor does this)
from engines.describe import CPU_PROVIDER, TORCH_PROVIDER  # noqa: E402
from engines.gpufault import Failure  # noqa: E402
import background  # noqa: E402
import batchformat  # noqa: E402
import batchnames  # noqa: E402
import download  # noqa: E402
import formats  # noqa: E402
import modelinfo  # noqa: E402
import edge_refine  # noqa: E402
import edgequality  # noqa: E402
from edgequality import VITMATTE, EdgeQuality, Kernels  # noqa: E402
from segment_matte import MATTE_VERSION  # noqa: E402

# HEIC/HEIF (phone photos) needs libheif; pi-heif is its decode-only build.
try:
    from pi_heif import register_heif_opener
    register_heif_opener()
    _HAVE_HEIF = True
except ImportError:
    _HAVE_HEIF = False

# Segmentation is optional too (needs the extra numpy dependency + weights).
try:
    import segmentation as seg
    import segment_handback
    import segment_recipe
    import segment_render
    import segment_snap
    import segment_split
    from segment_brush import SNAP_VERSION, coverage_reply
    from segment_document import Loss
    from segment_paint import Stroke
    from segment_splitting import RestMark
    _HAVE_SEG = True
except Exception:  # noqa: BLE001
    _HAVE_SEG = False

# (model, Precision) -> its session. The precision is the one it runs in:
# fp16 or fp32 for BiRefNet on PyTorch, always fp32 for anything else.
_sessions = {}
_cpu_sessions = {}          # model -> CPU-only fallback session (low-VRAM path)
_fallback_notified = set()  # models we've already warned about this session
_torch_models = set()       # keys of _sessions whose session is PyTorch's
# Background-removal models the GPU faulted on twice, each with why in a few
# words: they run on the CPU until the worker restarts (_after_gpu_fault).
_bg_gpu_faults = {}
_torch_cpu_sessions = {}    # model -> its PyTorch session on the CPU, after such a fault

# The engine BiRefNet runs on, from engines/selection.py; see _settle_engine.
_engine = selection.Engine.ORT
_torch = torch_birefnet.TorchEngine()
_torch_notified = False     # the user heard why PyTorch doesn't run BiRefNet, this choice
_sam_torch_notified = False  # ...and why it doesn't run SAM
_engine_why = None          # why _engine was picked, in a few words (see _settle_engine)


class Fallback(enum.Enum):
    """What happens to a model that PyTorch, the engine chosen, can't run."""

    ONNX_RUNTIME = "onnx-runtime"   # it runs on ONNX Runtime instead, with a notice
    REFUSED = "refused"             # its job fails: BGBG_STRICT_ENGINE=1


# For benchmarks only, with no setting in the window: a run that times
# PyTorch must never time ONNX Runtime by mistake. On DirectML, BiRefNet's
# fallback session alone peaks at about 10 GB of VRAM.
STRICT_ENGINE_ENV = "BGBG_STRICT_ENGINE"
_fallback = Fallback.REFUSED if os.environ.get(STRICT_ENGINE_ENV) == "1" else Fallback.ONNX_RUNTIME


def _fall_back(model, reason):
    """PyTorch can't run `model`: raise FallbackRefusedError under BGBG_STRICT_ENGINE."""
    if _fallback is Fallback.REFUSED:
        raise FallbackRefusedError(model, reason)


# One reply at a time on stdout: the PyTorch start-up's watcher writes from a
# thread of its own (see _apply_engine_choice).
_out_lock = threading.Lock()


def out(obj):
    line = json.dumps(obj) + "\n"
    stream = _replies or sys.stdout     # stdout itself when imported, as the tests do
    with _out_lock:
        stream.write(line)
        stream.flush()


def _notice(message, req_id=None, action=None, reason=None, what=None, once=None):
    """Tell the user `message`; `action` (a selection.NoticeAction) asks for a button.

    A notice with an action becomes a dialog, which draws `reason` (why, in
    a few words) and `what` (the model it's about) on their own. `once`
    names this failure, so the window shows it once however often it's sent.
    """
    sys.stderr.write(message + "\n")
    reply = {"type": "notice", "message": message, "id": req_id}
    if action is not None:
        reply["action"] = action.value
    for key, value in (("reason", reason), ("what", what), ("once", once)):
        if value is not None:
            reply[key] = value
    out(reply)


def _asked_precision(req):
    """The precision a background-removal request asks for: fp16 unless it says fp32.

    The window sends fp32 when its Advanced "Full precision" setting is on.
    """
    return Precision(req.get("precision", Precision.HALF.value))


def _on_torch(model):
    """Whether PyTorch is the engine for `model`: BiRefNet, once its start-up passed."""
    if _engine is not selection.Engine.TORCH or model not in torch_birefnet.MODELS:
        return False
    _torch.wait()
    return _torch.runs(TorchModel.BIREFNET)


def _session_key(model, asked):
    """The _sessions key for `model` when `asked` precision is asked for.

    Only BiRefNet on PyTorch runs in half; it runs in full once fp16 broke here.
    """
    return (model, _torch.precision_for(asked) if _on_torch(model) else Precision.FULL)


def _torch_session(model, precision, req_id):
    """A PyTorch session for `model` in `precision`, or None to run it on ONNX Runtime.

    None when the engine isn't asked for or the model isn't BiRefNet, and
    when PyTorch failed to start or this model failed to load: the user
    hears why once, and the job carries on on ONNX Runtime.
    """
    global _torch_notified
    if _engine is not selection.Engine.TORCH or model not in torch_birefnet.MODELS:
        return None
    _torch.wait()
    if _torch.runs(TorchModel.BIREFNET):
        out({"type": "loading", "model": model, "id": req_id})
        if model in modelinfo.ONNX_STAND_INS:
            _fetch_checkpoint(model, req_id)
        try:
            session = _torch.new_session(model, precision,
                                         progress=_download_reporter(model, req_id))
        except _Canceled:
            raise                       # a cancel during its download: the job ends
        except Exception as err:  # noqa: BLE001  (out of VRAM, a bad download, ...)
            _torch.release_memory()
            reason = f"{model} didn't load ({type(err).__name__}: {err})"
        else:
            out({"type": "device", "provider": TORCH_PROVIDER, "label": _torch.device,
                 "gpu": True, "model": model, "engine": "torch",
                 "precision": precision.value, "id": req_id})
            return session
    else:
        reason = _torch.why_not(TorchModel.BIREFNET)
    _fall_back(model, reason)
    if not _torch_notified:
        _torch_notified = True
        _notice(f"The PyTorch engine can't run this: {reason}. Using ONNX Runtime.", req_id)
    return None


def _fetch_checkpoint(model, req_id):
    """Download the checkpoint of `model`, a model only PyTorch runs, unless it's here.

    Before the load, apart from it: a download that fails fails the job and
    says why, so trying again fetches it. Falling back instead would run the
    model's stand-in (modelinfo.ONNX_STAND_INS) for the rest of this worker's
    life, over a dropped connection.
    """
    try:
        torch_birefnet.ensure_checkpoint(model, progress=_download_reporter(model, req_id))
    except (torch_birefnet.ChecksumMismatchError, http.client.IncompleteRead) as err:
        raise ModelDownloadError(_model_name(model), str(err)) from err
    except torch_birefnet.DownloadStalledError as err:
        if not err.done:
            raise  # no byte ever came: a TimeoutError, which says "no internet"
        raise ModelDownloadError(_model_name(model), str(err)) from err


# How often download progress goes out, at most: often enough for a smooth
# bar, rare enough not to flood the window (a download reports every read,
# often a few KB).
_DOWNLOAD_REPORT_S = 0.25


def _download_reporter(model, req_id, cancel=None, phases=None):
    """progress(done, total) in bytes for a model's first download.

    Sends ``download`` replies (or, given Segment's refine's `phases`, its
    "download" phase), at most every _DOWNLOAD_REPORT_S and always the last
    one, and raises _Canceled once a cancel arrives, which stops the
    download: `cancel`, the worker thread's _cancel by default.
    """
    last = [0.0]

    def progress(done, total):
        if (cancel or _cancel).is_set():
            raise _Canceled()
        now = time.monotonic()
        if done < total and now - last[0] < _DOWNLOAD_REPORT_S:
            return
        last[0] = now
        if phases is not None:
            phases(RefinePhase.DOWNLOAD, done=done, total=total)
            return
        out({"type": "download", "model": model, "done": done, "total": total,
             "id": req_id})
    return progress


# What pooch's hash check says when a download's bytes aren't the model's
# (pooch.utils.hash_matches; it raises a plain ValueError).
_POOCH_HASH_MISMATCH = "does not match the known hash"


@contextlib.contextmanager
def _rembg_download(model, progress):
    """Download rembg's models of `model` through download.fetch while the block runs.

    Progress goes to `progress`, and a connection that stalls or crawls is
    resumed (download.rembg_downloads). A download that arrives cut off or
    damaged fails pooch's hash check and raises ModelDownloadError, so the
    window says what happened and that trying again fixes it.
    """
    try:
        with download.rembg_downloads(progress):
            yield
    except ValueError as err:
        # A body cut off, with or without a length to check against, or the wrong bytes.
        if _POOCH_HASH_MISMATCH not in str(err):
            raise
        raise ModelDownloadError(model, str(err)) from err


def get_session(key, req_id):
    """The session for `key` (see _session_key), loaded on first use.

    A model holds one session at a time: one in the other precision goes
    first, so fp16 and fp32 never share the GPU.
    """
    if key not in _sessions:
        model, precision = key
        _drop_sessions_of(model)
        _make_room_for(model, precision)
        session = _torch_session(model, precision, req_id)
        if session is not None:
            _sessions[key] = session
            _torch_models.add(key)
            return session
        stand_in = modelinfo.ONNX_STAND_INS.get(model)
        if stand_in is not None:
            # No ONNX export: its stand-in's session, shared, so the window's
            # next request, for the stand-in by name, loads nothing more.
            sess = get_session((stand_in, Precision.FULL), req_id)
        else:
            out({"type": "loading", "model": model, "id": req_id})
            with _rembg_download(model, _download_reporter(model, req_id)):
                sess = ort_engine.new_session(model, ort_engine.preferred_providers())
        _sessions[key] = sess
        out({"type": "device", **_device(key, sess), "model": model, "engine": "ort",
             "id": req_id})
    return _sessions[key]


def _drop_sessions_of(model):
    """Let go of every GPU session of `model`, so its VRAM is free for another."""
    keys = [key for key in _sessions if key[0] == model]
    for key in keys:
        del _sessions[key]
        _torch_models.discard(key)
    if keys:
        gc.collect()
        _torch.release_memory()


def _device(key, session):
    """Where `session`, for `key`, runs, as the frontend's device label wants it."""
    if key in _torch_models and session is _sessions.get(key):
        return {"provider": TORCH_PROVIDER, "label": _torch.device, "gpu": True}
    active = session.inner_session.get_providers()
    prov = active[0] if active else "CPUExecutionProvider"
    return {"provider": prov, "label": ort_engine.PROVIDER_LABELS.get(prov, prov),
            "gpu": prov in ort_engine.GPU_PROVIDERS}


# Where the last background removal actually ran. Finished jobs report it, so
# the label goes back to the GPU after a one-off CPU fallback.
_last_device = None


def get_cpu_session(model, req_id, gpu_failed=None):
    """A CPU-only session for `model`, built once and cached. Used to complete a
    job when the GPU can't (e.g. not enough VRAM). `gpu_failed`: why a GPU
    fault moved it here for good, for its device reply."""
    if model not in _cpu_sessions:
        # A PyTorch-only model gets here only where its stand-in ran on the GPU.
        onnx_model = modelinfo.ONNX_STAND_INS.get(model, model)
        out({"type": "loading", "model": onnx_model, "id": req_id})
        with _rembg_download(onnx_model, _download_reporter(onnx_model, req_id)):
            _cpu_sessions[model] = ort_engine.new_session(onnx_model, ["CPUExecutionProvider"])
    # Tell the UI the run moved to the CPU. Without this the status bar keeps
    # claiming the GPU through every fallback, so a wrong-but-fast result and a
    # correct-but-slow one look identical from the outside.
    reply = {"type": "device", "provider": "CPUExecutionProvider",
             "label": ort_engine.PROVIDER_LABELS["CPUExecutionProvider"],
             "gpu": False, "model": model, "engine": "ort", "id": req_id}
    if gpu_failed is not None:
        reply["gpu_failed"] = gpu_failed
    out(reply)
    return _cpu_sessions[model]


def _mask_resilient(model, asked, req_id, img):
    """The model's mask of `img`, from the preferred (GPU) session, in `asked` precision.

    A non-finite fp16 result is redone in fp32, from the checkpoint, and fp16
    stays off for this worker's life. A GPU fault gets _after_gpu_fault's
    retry, then the CPU for the rest of the run. Any other runtime error,
    typically low VRAM, is retried on the CPU so the user still gets a
    result. The GPU session is kept, so a later run recovers once VRAM frees
    up. _cutout_of cuts the mask out.
    """
    if model in _bg_gpu_faults:
        return _fault_cpu_mask(model, req_id, img)
    key = _session_key(model, asked)
    session = get_session(key, req_id)
    try:
        return _gpu_mask(key, session, img)
    except torch_birefnet.NonFiniteMaskError as err:
        if err.precision is not Precision.HALF:
            return _after_gpu_failure(key, req_id, img, err)
        key = _give_up_half(key, err, req_id)
        session = get_session(key, req_id)
        try:
            return _gpu_mask(key, session, img)
        except Exception as again:  # noqa: BLE001  (_cpu_mask raises what isn't a run failure)
            return _after_gpu_failure(key, req_id, img, again)
    except Exception as err:  # noqa: BLE001  (_cpu_mask raises what isn't a run failure)
        return _after_gpu_failure(key, req_id, img, err)


def _after_gpu_failure(key, req_id, img, err):
    """`img`'s mask after the GPU's run failed with `err`: a GPU fault's
    retry, or else a one-off CPU retry (_cpu_mask)."""
    if gpufault.classify(err) is Failure.GPU_FAULT:
        return _after_gpu_fault(key, req_id, img, err)
    return _cpu_mask(key, req_id, img, err)


def _after_gpu_fault(key, req_id, img, err):
    """`img`'s mask after a GPU fault, `err`: once more on a fresh GPU session,
    as some faults pass; then on the CPU, for this model until the worker
    restarts, which the user hears once.

    A retry that fails another way (say, a broken fp32 result) takes
    _cpu_mask's one-off CPU retry instead.
    """
    model = key[0]
    _log_gpu_fault(model, err)
    _drop_sessions_of(model)
    try:
        mask = _gpu_mask(key, get_session(key, req_id), img)
    except _Canceled:
        raise
    except Exception as again:  # noqa: BLE001  (sorted just below)
        if gpufault.classify(again) is Failure.OTHER:
            return _cpu_mask(key, req_id, img, again)
        err = again.with_traceback(None)
    else:
        _log_gpu_retried(model)
        return mask
    _log_gpu_fault(model, err)
    _drop_sessions_of(model)
    reason = gpufault.reason(err)
    _bg_gpu_faults[model] = reason
    _tell_gpu_fault(_model_name(model), reason, req_id)
    try:
        return _fault_cpu_mask(model, req_id, img)
    except _Canceled:
        raise
    except Exception as cpu_err:
        raise CpuFallbackFailedError(_model_name(model), reason, cpu_err) from cpu_err


def _model_name(model):
    """A background-removal model's name, as the window shows it."""
    info = modelinfo.BG_MODELS.get(model)
    return info.name if info else model


def _gpu_fault_notice(what, reason):
    """What the window tells the user, once, when a GPU fault moved `what` to the CPU."""
    return (f"The GPU failed ({reason}), so {what} runs on the CPU until bg-be-gone "
            "restarts.")


def _tell_gpu_fault(what, reason, req_id):
    """The notice that a GPU fault moved `what` to the CPU, with the window's restart.

    A new worker gets a new GPU context, and none of this one's faults
    (_bg_gpu_faults, _sam_fault), so restarting the worker tries the GPU again.
    """
    _notice(_gpu_fault_notice(what, reason), req_id, action=selection.NoticeAction.RESTART,
            reason=reason, what=what)


def _log_gpu_fault(what, err):
    sys.stderr.write(f"GPU fault in {what}:\n")
    traceback.print_exception(err, file=sys.stderr)
    sys.stderr.flush()


def _log_gpu_retried(what):
    """Log that a GPU fault passed: a fresh GPU session ran `what` again. uidrive
    reads this line, as it reads the CPU notice, as the worker having recovered."""
    sys.stderr.write(f"{what} ran on a fresh GPU session after the fault\n")
    sys.stderr.flush()


# Where a model runs once a GPU fault moved it to the CPU, as replies name it.
_CPU_DEVICE = {"provider": CPU_PROVIDER, "label": ort_engine.PROVIDER_LABELS[CPU_PROVIDER],
               "gpu": False}


def _fault_cpu_mask(model, req_id, img):
    """`img`'s mask on the CPU, where a GPU fault moved `model` (_bg_gpu_faults)."""
    global _last_device
    session = _fault_cpu_session(model, req_id)
    res = ort_engine.remove(img, session=session, only_mask=True)
    _last_device = dict(_CPU_DEVICE)
    return res


def _fault_cpu_session(model, req_id):
    """`model`'s CPU session after a GPU fault: on the engine it ran on, so
    PyTorch's checkpoint serves and no ONNX model has to download."""
    if not _on_torch(model):
        return get_cpu_session(model, req_id, gpu_failed=_bg_gpu_faults[model])
    return _torch_cpu_session(model, req_id, gpu_failed=_bg_gpu_faults[model])


def _torch_cpu_session(model, req_id, gpu_failed=None):
    """`model`'s PyTorch session on the CPU, built once and cached. `gpu_failed`:
    why a GPU fault moved it here for good, for its device reply."""
    if model not in _torch_cpu_sessions:
        out({"type": "loading", "model": model, "id": req_id})
        _torch_cpu_sessions[model] = _torch.new_session(
            model, Precision.FULL, progress=_download_reporter(model, req_id), device=Device.CPU)
    reply = {"type": "device", **_CPU_DEVICE, "model": model,
             "engine": selection.Engine.TORCH.value, "precision": Precision.FULL.value,
             "id": req_id}
    if gpu_failed is not None:
        reply["gpu_failed"] = gpu_failed
    out(reply)
    return _torch_cpu_sessions[model]


def _gpu_mask(key, session, img):
    """`img`'s mask from `session`, the GPU's; raises when the run fails."""
    global _last_device
    with warnings.catch_warnings():
        # A NaN mask does not raise: rembg scales the prediction to uint8,
        # numpy warns "invalid value encountered in cast", and the user gets
        # a silently garbage cutout that still reports success. Promote that
        # one warning to an error so it lands in the CPU-retry path.
        warnings.filterwarnings("error", category=RuntimeWarning,
                                message="invalid value encountered")
        res = ort_engine.remove(img, session=session, only_mask=True)
    _fallback_notified.discard(key[0])      # GPU healthy again
    _last_device = _device(key, session)
    return res


def _give_up_half(key, err, req_id):
    """`key`'s fp16 result came out non-finite: turn fp16 off, and its key in fp32.

    Its session goes first, so the fp32 one's load makes room for its own,
    higher figure; that can let SAM's encoder go.
    """
    model = key[0]
    _torch.give_up_half(str(err))
    _drop_sessions_of(model)
    _notice("Half precision gave a broken result on this GPU, so BiRefNet runs in full "
            "precision until bg-be-gone restarts.", req_id)
    out({"type": "precision", "half": HalfPrecision.UNUSABLE.value, "reason": str(err),
         "id": req_id})
    return (model, Precision.FULL)


def _cpu_mask(key, req_id, img, err):
    """`img`'s mask on the CPU after the GPU's run failed with `err`.

    Raises `err` when it isn't a run failure (a bad image, say).
    """
    global _last_device
    model = key[0]
    # On PyTorch any RuntimeError is a run failure: out of VRAM, a HIP/CUDA
    # error, or the non-finite mask TorchSession refuses to return.
    on_torch = key in _torch_models
    if not (ort_engine.is_runtime_error(err) or (on_torch and isinstance(err, RuntimeError))):
        raise err
    if on_torch:
        _torch.release_memory()
    if model not in _fallback_notified:
        _fallback_notified.add(model)
        out({"type": "notice",
             "message": "The GPU couldn't run this (usually low VRAM) — "
                        "running on the CPU (slower). Close other GPU apps "
                        "to free memory, then try again.",
             "id": req_id})
    if on_torch and model in modelinfo.ONNX_STAND_INS:
        # No ONNX export to run: PyTorch's on the CPU, never the stand-in in its place.
        session = _torch_cpu_session(model, req_id)
        res = ort_engine.remove(img, session=session, only_mask=True)
        _last_device = dict(_CPU_DEVICE)
        return res
    session = get_cpu_session(model, req_id)
    res = ort_engine.remove(img, session=session, only_mask=True)
    _last_device = _device(key, session)
    return res


class _KnownMask:
    """A session for rembg's remove() whose one mask is already made.

    So a kept mask is cut out by the same rembg code as one the model just
    made, and turning alpha matting on or off later gives the file a
    Generate with that setting writes.
    """

    def __init__(self, mask):
        self._mask = mask

    def predict(self, _img, *_args, **_kwargs):
        return [self._mask]


def _cutout_of(img, mask, edge, req_id=None, report=None, band=None, device=None):
    """The cut-out of the model's `mask` of `img` at EdgeQuality `edge`: what
    Generate, a batch and a recomposite all compose.

    Off and Soft are rembg's own cut-out, without alpha matting and with
    it. Refined and Finest solve the mask's edge with ViTMatte, in a band
    narrow where the model was sure (edge_refine.BandShape.NARROW_SOFT),
    then estimate the foreground's colors under it as Soft does. The photo's own
    transparency caps every level's alpha, multiplied in once.

    `report`, when given, is filled with what a refine found: "see_through", the
    share of the model's solid pixels it made see-through (edge_refine.see_through).
    `band`, when given, is where a refine writes its band, for the window's
    shimmer, before any tile runs: an edge_progress "band" reply names it.
    `device` Device.CPU runs a refine on the CPU, as the user chose after
    edge_ask_cpu; None picks the GPU when there is one.
    """
    if edge.runs_vitmatte:
        source = np.asarray(img.getchannel("A")) if img.mode == "RGBA" else None
        model = np.asarray(mask.convert("L"))
        constraints = edge_refine.Constraints(cut=source == 0) if source is not None else \
            edge_refine.Constraints()
        refined = _refine(img, model, edge, req_id, _cancel, _edge_reporter(req_id),
                          cache=_tiles, constraints=constraints, device=device,
                          band_ready=_band_writer(band, _cutout_band(req_id)) if band else None,
                          shape=edge_refine.BandShape.NARROW_SOFT)
        if report is not None:
            report["see_through"] = edge_refine.see_through(model, refined.coverage,
                                                            refined.band)
        return _foreground_cutout(img, edge_refine.with_source(refined.coverage, source))
    soft = edge is EdgeQuality.SOFT
    cut = ort_engine.remove(img, session=_KnownMask(mask), alpha_matting=soft)
    return _straight_cutout(img, cut, soft)


def _estimate_foreground(image, alpha):
    """The foreground's colors (RGB float, 0 to 1) under `alpha`, as rembg's alpha
    matting estimates them (pymatting's multilevel estimate)."""
    from pymatting import estimate_foreground_ml

    return estimate_foreground_ml(image, alpha)


def _foreground_cutout(img, alpha):
    """`img` cut out by `alpha` (uint8), its colors under a soft edge estimated
    without the background's, as rembg's alpha matting does (pymatting's
    multilevel estimate)."""
    image = np.asarray(img.convert("RGB"), np.float64) / 255.0
    foreground = _estimate_foreground(image, alpha.astype(np.float64) / 255.0)
    rgba = np.dstack([np.clip(foreground * 255.0, 0, 255).astype(np.uint8), alpha])
    return Image.fromarray(np.ascontiguousarray(rgba), "RGBA")


# ---------------------------------------------------------------------------
# Edge quality: ViTMatte (Refined and Finest)
# ---------------------------------------------------------------------------
# The ViTMatte models loaded, by EdgeQuality, and how many runs hold each: the
# worker thread (Single, Batch) and the edges lane (Segment) share them. An
# unload while a run holds one releases it when the run ends, never midway.
_matters = {}
_leases = {}
_release_after = set()
_matter_lock = threading.Lock()
# Whether ViTMatte's fp16 holds up on this GPU: unusable once an alpha came out non-finite.
_vitmatte_half = HalfPrecision.USABLE
# Whether ViTMatte ran on the GPU in this worker yet: its first run compiles kernels.
_vitmatte_kernels = Kernels.COMPILING
# Solved tiles and their colors, for every picture refined, under exactly what each
# read (edge_refine.TileCache): a small edit, a touching keep or a background change
# solves only what changed.
TILE_CACHE_BYTES = 256 * 1024 * 1024
_tiles = edge_refine.TileCache(TILE_CACHE_BYTES)
# ViTMatte's seconds per 1024 px tile on the CPU, for "Run on the CPU (about N min)":
# the trial's Small took 86 s for a 1600 px photo's 4 tiles; Base is about 3 times that.
CPU_TILE_SECONDS = {edgequality.Size.SMALL: 22, edgequality.Size.BASE: 66}


class GpuQueue:
    """One GPU job at a time across the worker's lanes: SAM and BiRefNet on the
    worker thread, ViTMatte's tiles on the edges lane.

    Reentrant: a refine on the worker thread (Single's) holds it already.
    ``holder`` names what holds it, for "Waiting for Find all".
    """

    # How often a wait for the GPU looks at its cancel.
    CANCEL_POLL_S = 0.1

    def __init__(self):
        self._lock = threading.RLock()
        self.holder = None

    @contextlib.contextmanager
    def held(self, what, waiting=None, cancel=None):
        """Hold the GPU for `what`; `waiting(holder)` first if another job has it.

        Raises:
            _Canceled: `cancel` was set while it waited.
        """
        if not self._lock.acquire(blocking=False):
            if waiting is not None:
                waiting(self.holder)
            while not self._lock.acquire(timeout=self.CANCEL_POLL_S):
                if cancel is not None and cancel.is_set():
                    raise _Canceled()
        before, self.holder = self.holder, what
        try:
            yield
        finally:
            self.holder = before
            self._lock.release()


_gpu = GpuQueue()
# The worker thread's requests that run a model on the GPU, and what the footer
# calls each while a refine waits for it.
_GPU_OPS = {
    "single": "Generate",
    "gif": "Generate",
    "batch": "the batch",
    "seg_load": "Segment's model",
    "seg_everything": "Find all",
    "seg_refine": "a find",
    "seg_split": "Split",
}


def _vitmatte_name(quality):
    """What the window calls a stop's ViTMatte, in its download and loading lines."""
    return f"ViTMatte {VITMATTE[quality].size_of.value}"


def _edge_reporter(req_id):
    """progress(done, total, **extra) in tiles for a refine: an "edge_progress" reply each."""
    def progress(done, total, **extra):
        out({"type": "edge_progress", "done": done, "total": total, **extra, "id": req_id})
    return progress


class RefinePhase(enum.Enum):
    """Where Segment's refine is, in its seg_progress replies, in the order they come."""

    PREPARE = "prepare"      # Result's layers, the constraints, the plan and its trimap
    BAND = "band"            # the band is written, for the shimmer: before the model loads
    DOWNLOAD = "download"    # ViTMatte's first download, in bytes
    LOAD = "load"            # ViTMatte loads
    REFINE = "refine"        # its tiles
    COLORS = "colors"        # the subject's colors under the band, in tiles


class _Phases:
    """Segment's refine's seg_progress replies: its phase, and the seconds since it began."""

    def __init__(self, req_id, began):
        self._req_id = req_id
        self._began = began

    def __call__(self, phase, **fields):
        out({"type": "seg_progress", "phase": phase.value, **fields,
             "seconds": round(time.time() - self._began, 2), "id": self._req_id})


def _stop_if(cancel):
    """Raise _Canceled once `cancel` is set: between two steps of a refine."""
    if cancel is not None and cancel.is_set():
        raise _Canceled()


def _band_writer(path, say, kept=None):
    """band_ready for a refine: the band, cropped to its box, as a PNG at `path`, and
    `say(band)` naming it (the window's shimmer); nothing when it's empty.

    `kept`, when given, is the side of the edge the shimmer plays on (Segment's: Result's
    coverage at Off kept), so it never reads as a gray fringe outside the subject.
    """
    def band_ready(band):
        if kept is not None:
            band = band & kept
        ys, xs = np.nonzero(band)
        if not len(xs):
            return
        left, top = int(xs.min()), int(ys.min())
        right, bottom = int(xs.max()) + 1, int(ys.max()) + 1
        part = path + ".part"
        Image.fromarray(band[top:bottom, left:right].astype(np.uint8) * 255, "L").save(
            part, format="PNG", **_PNG_OPTIONS[Png.FAST])
        os.replace(part, path)
        say({"path": path, "box": [left, top, right - left, bottom - top]})
    return band_ready


def _cutout_band(req_id):
    """A cut-out's band reply: edge_progress with phase "band"."""
    def say(band):
        out({"type": "edge_progress", "phase": "band", "band": band, "id": req_id})
    return say


def _lease(quality, req_id, cancel, device, precision, phases=None):
    """The stop's ViTMatte on `device` in `precision`, held until _unlease; its weights
    downloaded on first use, outside the lock, so an unload never waits for a download.

    `phases` (Segment's) says "download" and "load" as seg_progress; without, a
    cut-out's "download" and "loading" replies.

    Raises:
        EdgeUnavailableError: this install has no PyTorch to run it.
        ModelDownloadError: its first download came cut off or damaged.
        _Canceled: a cancel stopped its download.
    """
    why = torch_vitmatte.unavailable()
    if why is not None:
        raise EdgeUnavailableError(quality, why)
    name = _vitmatte_name(quality)

    def loading():
        if phases is not None:
            phases(RefinePhase.LOAD)
        else:
            out({"type": "loading", "model": name, "id": req_id})
    if phases is None and not torch_vitmatte.downloaded(quality):
        # A cut-out's window says "loading" before the download; Segment's says "download".
        loading()
    try:
        path = torch_vitmatte.ensure_weights(
            quality, progress=_download_reporter(name, req_id, cancel, phases))
    except (http.client.IncompleteRead, torch_birefnet.ChecksumMismatchError) as err:
        raise ModelDownloadError(name, str(err)) from err
    with _matter_lock:
        matter = _matters.get(quality)
        if matter is None or (matter.device, matter.precision) != (device, precision):
            if matter is not None and not _leases.get(quality):
                matter.release()
            loading()
            matter = _matters[quality] = torch_vitmatte.Matter(quality, path, device, precision)
            out({"type": "edge_device", "quality": quality.value,
                 "gpu": device is Device.GPU, "id": req_id})
        _leases[quality] = _leases.get(quality, 0) + 1
        _release_after.discard(quality)
        return matter


def _unlease(quality, matter):
    """A run is done with `matter`: an unload asked for meanwhile releases it now."""
    with _matter_lock:
        _leases[quality] = max(0, _leases.get(quality, 0) - 1)
        if _leases[quality] == 0 and quality in _release_after:
            _release_after.discard(quality)
            if _matters.get(quality) is matter:
                del _matters[quality]
            matter.release()


def _drop_matters():
    """Release every ViTMatte no run holds; one a run holds goes when that run ends.

    Returns:
        (released, deferred): the qualities released now, and those left to their run.
    """
    released, deferred = [], []
    with _matter_lock:
        for quality, matter in list(_matters.items()):
            if _leases.get(quality):
                _release_after.add(quality)
                deferred.append(quality)
                continue
            del _matters[quality]
            matter.release()
            released.append(quality)
    return released, deferred


def _vitmatte_precision(device):
    """fp16 on the GPU (within 0.1/255 of fp32 in the band, at half the VRAM), unless it
    broke here; fp32 on the CPU."""
    if device is Device.GPU and _vitmatte_half is HalfPrecision.USABLE:
        return Precision.HALF
    return Precision.FULL


class _GpuTiles:
    """matter.infer, one tile at a time through the GPU queue, saying when it waits; a
    cancel stops the wait."""

    def __init__(self, matter, req_id, cancel):
        self._matter = matter
        self._req_id = req_id
        self._cancel = cancel
        self._said = False

    def _waiting(self, holder):
        if not self._said:
            self._said = True
            out({"type": "edge_waiting", "for": holder, "id": self._req_id})

    def __call__(self, rgb, tri):
        if self._matter.device is not Device.GPU:
            return self._matter.infer(rgb, tri)
        with _gpu.held("Refine", self._waiting, self._cancel):
            return self._matter.infer(rgb, tri)


def _refine(picture, soft, quality, req_id, cancel, progress, image_key=None, cache=None,
            share=edge_refine.SINGLE_BAND, estimate=None, pieces=None,
            constraints=edge_refine.Constraints(), device=None, band_ready=None,
            shape=edge_refine.BandShape.WHOLE, phases=None, coverage_ready=None,
            specks=None, planned=None):
    """`soft` (uint8 HxW), a coverage of PIL `picture`, with its band solved by the
    stop's ViTMatte (edge_refine.refine), tile by tile through the GPU queue.

    The plan (the trimap and its tiles) comes first and `band_ready` gets the
    band, before ViTMatte loads: the shimmer starts while it does.

    On the GPU when PyTorch has one, in fp16; `device` Device.CPU runs it on
    the CPU, as the user chose after edge_ask_cpu. An fp16 alpha that came
    out non-finite runs it in fp32 from then on. Running out of VRAM waits
    for the other GPU job and tries once more; then, or after a GPU fault,
    the run stops and asks before any CPU work (EdgeAskCpuError).

    The first tiles on the GPU compile its kernels (10-14 s, once: MIOpen
    keeps them): progress's first report says so, with warming=True.

    `phases` (Segment's) says the model's download and load, and the colors'
    tiles, as seg_progress; without it, a cut-out's own replies.
    `coverage_ready` gets the refined coverage before the colors run
    (edge_refine.refine's). `specks` hands a paint-in's leftovers back to
    ViTMatte (edge_refine.released_specks). `planned`, when given, is the
    plan to run (Segment's, scoped): no plan is made, and `band_ready` gets
    its band.

    Raises:
        _Canceled: `cancel` was set: it's checked while the trimap is made, around the
            model's load, while it waits for the GPU, between tiles and between colors.
        EdgeAskCpuError: the GPU can't run it; the user decides about the CPU.
    """
    global _vitmatte_half, _vitmatte_kernels
    image = np.asarray(picture.convert("RGB"))
    key = image_key or hashlib.sha256(image.tobytes()).hexdigest()
    model = VITMATTE[quality].name
    if planned is None:
        try:
            planned = edge_refine.plan(image, soft, key, model, cache, share, pieces,
                                       constraints, shape=shape, cancel=cancel, specks=specks)
        except edge_refine.RefineCanceled:
            raise _Canceled() from None
    if band_ready is not None:
        band_ready(planned.trimap == edge_refine.UNKNOWN)

    def colors(done, total):
        if phases is not None:
            phases(RefinePhase.COLORS, done=done, total=total)
    if device is None:
        device = Device.GPU if torch_vitmatte.gpu_available() else Device.CPU
    out_of_memory = 0
    while True:
        _stop_if(cancel)
        matter = _lease(quality, req_id, cancel, device, _vitmatte_precision(device), phases)
        kernels = _vitmatte_kernels if device is Device.GPU else Kernels.READY

        def report(done, total, kernels=kernels):
            if kernels is Kernels.COMPILING and done == 0:
                progress(done, total, warming=True)
            else:
                progress(done, total)
        try:
            # Loading the model can take seconds, and can't be stopped midway.
            _stop_if(cancel)
            refined = edge_refine.refine(image, soft, _GpuTiles(matter, req_id, cancel), key,
                                         model, cache, cancel, report, share=share,
                                         estimate=estimate, pieces=pieces,
                                         constraints=constraints, shape=shape, planned=planned,
                                         colors_progress=colors, coverage_ready=coverage_ready)
        except edge_refine.RefineCanceled:
            raise _Canceled() from None
        except _Canceled:
            raise
        except torch_vitmatte.NonFiniteAlphaError as err:
            if err.precision is not Precision.HALF:
                raise
            print(f"ViTMatte runs in fp32 from now on: {err}", file=sys.stderr, flush=True)
            _vitmatte_half = HalfPrecision.UNUSABLE
            continue
        except Exception as err:  # noqa: BLE001  (judged below; anything else re-raised)
            failure = gpufault.classify(err)
            if device is Device.CPU or failure is Failure.OTHER:
                raise
            torch_vitmatte.empty_cache()
            if failure is Failure.OUT_OF_MEMORY and out_of_memory == 0:
                out_of_memory += 1
                # The other GPU job's memory comes back when it ends: wait for it, once.
                with _gpu.held("Refine", cancel=cancel):
                    pass
                continue
            # The tiles left: those solved before the fault stay cached.
            todo = sum(1 for tile in planned.keys if cache is None or tile not in cache)
            seconds = todo * CPU_TILE_SECONDS[VITMATTE[quality].size_of]
            raise EdgeAskCpuError(quality, failure, gpufault.reason(err), seconds) from err
        finally:
            _unlease(quality, matter)
        if device is Device.GPU:
            _vitmatte_kernels = Kernels.READY
        return refined


def _straight_cutout(img, cut, alpha_matting):
    """The cut-out with the picture's own colours under its alpha.

    Without alpha matting, rembg blends the picture with transparent black
    by the mask, so a soft edge's colours are darkened by its own alpha:
    a dark rim on whatever background it's put onto. Alpha matting's
    cut-out already holds the estimated foreground colours, so it's kept.
    """
    cut = cut.convert("RGBA")
    if alpha_matting:
        return cut
    straight = img.convert("RGB").convert("RGBA")
    straight.putalpha(cut.getchannel("A"))
    return straight


def _hex_to_rgb(s):
    s = s.lstrip("#")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def _checkerboard(size, cell=24):
    w, h = size
    board = Image.new("RGB", (w, h), (245, 245, 245))
    dark = (200, 200, 200)
    px = board.load()
    for y in range(h):
        yodd = (y // cell) & 1
        for x in range(w):
            if ((x // cell) & 1) ^ yodd:
                px[x, y] = dark
    return board


class WorkerError(Exception):
    """Base for failures the worker can explain to the user itself.

    Each carries `user_message`, the text the window shows, next to the usual
    lowercase message that goes to the log.
    """

    user_message = "Something went wrong."


class UnreadableImageError(WorkerError, OSError):
    def __init__(self, path, reason, user_message):
        super().__init__(f"can't read {os.path.basename(path)}: {reason}")
        self.path = path
        self.reason = reason
        self.user_message = user_message


class UnsupportedOutputError(WorkerError, ValueError):
    def __init__(self, path):
        super().__init__(f"can't save as {os.path.basename(path)}: "
                         "bg-be-gone writes PNG, WebP or JPEG")
        self.path = path
        self.user_message = ("bg-be-gone can't save %s: it writes PNG, WebP or JPEG."
                             % os.path.basename(path))


class NoImagesError(WorkerError):
    def __init__(self, folder, user_message):
        super().__init__(f"no images to process in {folder}")
        self.folder = folder
        self.user_message = user_message


class UnknownBatchFormatError(WorkerError, ValueError):
    def __init__(self, key):
        super().__init__(f"unknown batch output format {key!r}")
        self.key = key
        self.user_message = ("bg-be-gone can't write a batch as %r: it writes each image's "
                             "original format, PNG, WebP or JPEG." % key)


class FallbackRefusedError(WorkerError):
    """BGBG_STRICT_ENGINE is set, and PyTorch can't run a model it was chosen for."""

    def __init__(self, model, reason):
        super().__init__(f"{model} won't move to onnx runtime, as {STRICT_ENGINE_ENV} "
                         f"is set: {reason}")
        self.model = model
        self.reason = reason
        self.user_message = (f"The PyTorch engine can't run {model}: {reason}. "
                             f"{STRICT_ENGINE_ENV} is set, so it doesn't use ONNX Runtime.")


class CpuFallbackFailedError(WorkerError):
    """The GPU faulted on a model twice, and the CPU it moved to failed too."""

    def __init__(self, what, gpu_reason, cpu_err):
        cpu_reason = (str(cpu_err).splitlines() or [""])[0] or type(cpu_err).__name__
        super().__init__(f"{what} failed on the gpu ({gpu_reason}), then on the cpu: "
                         f"{cpu_reason}")
        self.what = what
        self.gpu_reason = gpu_reason
        self.user_message = (f"The GPU failed ({gpu_reason}), and {what} failed on the CPU "
                             f"too: {cpu_reason}")


class TransparentJpegError(WorkerError, ValueError):
    def __init__(self):
        super().__init__("a transparent batch can't be written as JPEG")
        self.user_message = ("JPEG can't keep a transparent background. Choose PNG or WebP, "
                             "or a background to flatten onto.")


class ModelDownloadError(WorkerError):
    """A model's first download arrived cut off or damaged, and none of it was kept.

    The server answered, so this isn't the "no internet" case: the connection
    dropped mid-body, or the bytes failed the model's hash check.
    """

    def __init__(self, model: str, reason: str):
        super().__init__(f"download of {model} was cut off or damaged: {reason}")
        self.model = model
        self.reason = reason
        self.user_message = (f"The {model} model's download was cut off or damaged, "
                             "so none of it was kept. Try again.")


class EdgeUnavailableError(WorkerError):
    """Refined or Finest was asked for where ViTMatte can't run: no PyTorch."""

    def __init__(self, quality, why):
        super().__init__(f"{quality.label} edges can't run: {why}")
        self.quality = quality
        self.why = why
        self.user_message = (f"{quality.label} edges need PyTorch, and {why}. "
                             "Pick Off or Soft.")


class EdgeAskCpuError(WorkerError):
    """The GPU can't run this refine (out of memory twice, or a fault): it stopped, and the
    user decides whether it runs on the CPU, which takes minutes. Answered as edge_ask_cpu."""

    def __init__(self, quality, failure, reason, seconds):
        super().__init__(f"{quality.label} edges stopped on the GPU ({failure.value}: {reason})")
        self.quality = quality
        self.failure = failure
        self.reason = reason
        self.seconds = seconds
        self.user_message = (f"{quality.label} edges couldn't run on the GPU ({reason}). "
                             "Run them on the CPU, or Cancel.")


def _causes(exc):
    """`exc` and every exception it was raised from, outermost first."""
    seen = []
    while exc is not None and exc not in seen:
        seen.append(exc)
        exc = exc.__cause__ or exc.__context__
    return seen


def _is_network_error(exc):
    """True when `exc` comes from a download that couldn't reach the server."""
    causes = _causes(exc)
    # An HTTP error is an answer: the server was reached. HTTPError is also a URLError.
    if any(isinstance(e, urllib.error.HTTPError) for e in causes):
        return False
    network = (urllib.error.URLError, ConnectionError, TimeoutError)
    return any(isinstance(e, network) for e in causes)


def describe_error(exc, req):
    """The text the window shows for `exc`, in words the user can act on.

    The traceback goes to the log; this names the common failures plainly and
    falls back to the exception's first line for the rest.
    """
    name = os.path.basename(req.get("input") or "") or "The file"
    for e in _causes(exc):
        if isinstance(e, WorkerError):
            return e.user_message
        if isinstance(e, batchnames.BatchPatternError):
            return e.user_message
        if _HAVE_SEG and isinstance(e, (seg.SegAcquireError, seg.MattingMissingError)):
            return e.user_message
        if isinstance(e, UnidentifiedImageError):
            return f"{name} isn't an image bg-be-gone can read."
        if isinstance(e, FileNotFoundError):
            return f"{os.path.basename(e.filename or '') or name} was not found."
        if isinstance(e, PermissionError):
            return f"No permission to use {e.filename or name}."
        if isinstance(e, OSError) and e.errno == errno.ENOSPC:
            return "Not enough disk space to write the result."
        if isinstance(e, MemoryError):
            return ("Not enough memory for this image. Close other apps, "
                    "or try a smaller image.")
    if _is_network_error(exc):
        return ("No internet connection. The model is downloaded once, on its "
                "first use: connect and try again.")
    text = str(exc).lower()
    if "out of memory" in text or "failed to allocate" in text:
        return ("Not enough graphics memory (VRAM). Close other GPU apps, "
                "or pick a smaller model.")
    first = (str(exc).splitlines() or [""])[0] or type(exc).__name__
    return "Something went wrong: " + first


def open_image(path):
    """Open and decode an image, or raise UnreadableImageError naming the file.

    Decoding here (Image.open alone only reads the header) makes a truncated
    file fail with its name, not later in the middle of a cut-out. Failures go
    to the worker log too, with the full path.
    """
    name = os.path.basename(path)
    try:
        im = Image.open(path)
        im.load()
        return im
    except UnidentifiedImageError as e:
        if formats.format_of(path) is formats.HEIF and not _HAVE_HEIF:
            err = UnreadableImageError(
                path, "HEIC/HEIF support (pi-heif) isn't installed; re-run the installer",
                f"{name} is a HEIC/HEIF image, and HEIC support (pi-heif) isn't "
                "installed. Run the installer again to add it.")
        else:
            err = UnreadableImageError(path, "not an image format bg-be-gone reads",
                                       f"{name} isn't an image bg-be-gone can read.")
        cause = e
    except FileNotFoundError as e:
        err = UnreadableImageError(path, str(e), f"{name} was not found.")
        cause = e
    except PermissionError as e:
        err = UnreadableImageError(path, str(e), f"No permission to read {name}.")
        cause = e
    except OSError as e:
        # Typically a truncated or damaged file: Pillow's words say which.
        err = UnreadableImageError(path, str(e), f"Can't read {name}: {e}.")
        cause = e
    print(f"decode failed: {path}: {cause}", file=sys.stderr, flush=True)
    raise err from cause


# Encoder settings per format we write. WebP keeps its alpha lossless by default
# (alpha_quality=100), so only the colour is lossy. A batch re-encodes a JPEG,
# WebP or AVIF source at these fixed qualities, not the source's own: Pillow
# doesn't report those.
_SAVE_OPTIONS = {
    formats.PNG: {},
    formats.WEBP: {"quality": 90},
    formats.JPEG: {"quality": 92},
    formats.AVIF: {"quality": 90},
    # Deflate: lossless, and read by every common TIFF reader. Pillow writes
    # TIFF uncompressed otherwise.
    formats.TIFF: {"compression": "tiff_adobe_deflate"},
    formats.BMP: {},
    formats.GIF: {},
}
# The Pillow feature each format's encoder needs, for those that are optional
# in a Pillow build; the rest are in Pillow's core.
_ENCODER_FEATURES = {formats.JPEG: "jpg", formats.PNG: "zlib", formats.WEBP: "webp",
                     formats.AVIF: "avif", formats.TIFF: "libtiff"}


class Png(enum.Enum):
    """How hard a PNG written for a request is compressed: its "png" field."""

    SAVED = "saved"   # Pillow's default, level 6: what any file the user keeps gets
    FAST = "fast"     # a file only the window reads (Single's, Segment's live preview)


# Level 2 against the default 6, on a 4K cut-out: 0.66 s against 1.52 s to
# write, 12.2 MB against 10.4 MB. Level 1 is no faster (0.65 s) and 19 MB.
_PNG_OPTIONS = {Png.SAVED: {}, Png.FAST: {"compress_level": 2}}


def _png_of(req):
    """The Png a request asks for; one that doesn't say gets what a saved file gets."""
    return Png.FAST if req.get("png") == Png.FAST.value else Png.SAVED


def _save(im, dst, png):
    """Save `im` at `dst` in the format its name says; a PNG compressed as `png` says."""
    if formats.format_of(dst) is formats.PNG:
        im.save(dst, **_PNG_OPTIONS[png])
    else:
        im.save(dst)


def _plain(im):
    """The image as 8-bit RGB, or RGBA when it has transparency.

    Sources come in many modes (CMYK TIFF, palette GIF and BMP, greyscale);
    the cut-out and every encoder take these two.

    16-bit greyscale is scaled to 8 bits first. Pillow's own conversion clips
    it, so mid grey (32768) and white (65535) would both come out white.
    """
    if im.mode == "I" or im.mode.startswith("I;16"):
        im = im.convert("I").point(lambda v: v * (1 / 256)).convert("L")
    has_alpha = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
    mode = "RGBA" if has_alpha else "RGB"
    return im if im.mode == mode else im.convert(mode)


def _seg_rgb(path):
    """A Segment input as the 8-bit RGB picture SAM, renders, edges and strokes all use.

    The window hands over an 8-bit PNG of the page's own pixels; through
    _plain any other file reads right too, a 16-bit gray one included. The
    color profile stays in `info`, for the PNGs written from it.
    """
    return _plain(open_image(path)).convert("RGB")


def save_image(im, dst):
    """Save the current frame of `im` as PNG, WebP or JPEG, as `dst`'s suffix
    names: what Single's Save and the convert request write."""
    fmt = formats.format_of(dst)
    if fmt not in formats.save_formats(formats.Alpha.FLATTENED):
        raise UnsupportedOutputError(dst)
    _encode_still(im, dst, fmt)


def _encode_still(im: Image.Image, dst: str, fmt: formats.ImageFormat) -> None:
    """Write the current frame of `im` at `dst`, in `fmt`, which its suffix names."""
    im = _plain(im)
    if fmt.transparency is not formats.Transparency.ALPHA:
        im = im.convert("RGB")
    # The picture's color profile, read with it. Pillow's PNG writer keeps it
    # on its own; its WebP and JPEG writers only when asked.
    profile = im.info.get("icc_profile")
    im.save(dst, **_SAVE_OPTIONS[fmt], **({"icc_profile": profile} if profile else {}))


@functools.lru_cache(maxsize=1)
def _still_writes() -> tuple[formats.ImageFormat, ...]:
    """The formats this worker's Pillow can write a batch still in: the
    ones bg-be-gone writes, less any whose encoder this build left out."""
    return tuple(fmt for fmt in formats.STILL_WRITE_FORMATS
                 if fmt not in _ENCODER_FEATURES or features.check(_ENCODER_FEATURES[fmt]))


def handle_convert(req):
    """Re-encode an image into the format its output path names.

    The frontend uses it to preview a source GdkPixbuf can't decode (no loader
    for HEIC or AVIF, say) and to save a result as WebP or JPEG. Only the first
    frame is written; "frames" tells the frontend whether the source animates.

    With "max_size", the Batch page's gallery gets a thumbnail: shrunk to fit,
    and turned upright as GdkPixbuf turns the thumbnails it decodes itself.
    """
    im = open_image(req["input"])
    frames = getattr(im, "n_frames", 1)
    if req.get("max_size"):
        side = int(req["max_size"])
        im = ImageOps.exif_transpose(_plain(im))
        im.thumbnail((side, side))
    save_image(im, req["output"])
    out({"type": "converted", "output": req["output"], "frames": frames,
         "id": req.get("id")})


def handle_frames(req):
    """Count a source's frames, as Pillow decodes them. The window reads
    whether a file animates from its header instead (formats.animated_format)."""
    im = open_image(req["input"])
    out({"type": "frames", "frames": getattr(im, "n_frames", 1), "id": req.get("id")})


def process_one(model, asked, req_id, src, dst, edge, bg, blur=background.STRENGTH_DEFAULT,
                want_preview=False, keep_dir=None, png=Png.SAVED):
    """Cut `src` out with `model`, `asked` precision, at EdgeQuality `edge`,
    and write it onto `bg` at `dst`.

    `keep_dir`, when given, keeps the picture, the model's mask and the cut-out
    there, so recomposite can put the result onto another background, or
    change its edge quality, without the model. `png` is how hard the result,
    the kept picture and the kept cut-out are compressed.
    """
    img, mask, res = _cut_out(model, asked, req_id, src, edge)
    kept = None
    if keep_dir:
        os.makedirs(keep_dir, exist_ok=True)
        _save(img, os.path.join(keep_dir, _KEPT_PICTURE), png)
        mask.save(os.path.join(keep_dir, _KEPT_MASK))
        kept = _kept_cutout(keep_dir, edge)
        _save(res, kept, png)
        _remember_own_cutout(kept, png)
    return _write_result(img, res, dst, bg, blur, want_preview, png, encoded=kept)


def _cut_out(model, asked, req_id, src, edge, report=None, device=None):
    """The upright picture at `src`, the model's mask of it, and its cut-out
    with the picture's own colours: what Generate and a batch both composite.
    `report` and `device` as _cutout_of's."""
    # Upright first: rembg would turn its mask by the EXIF orientation, and
    # the cut-out, kept picture and composite must all match that mask.
    img = _plain(ImageOps.exif_transpose(open_image(src)))
    mask = _mask_resilient(model, asked, req_id, img)
    return img, mask, _cutout_of(img, mask, edge, req_id, report, device=device)


# A still's kept files, in its keep_dir; an animation keeps a mask and a
# cut-out per frame. The mask is the model's, before any alpha matting.
_KEPT_PICTURE = "picture.png"
_KEPT_MASK = "mask.png"
# The kept cut-outs this worker wrote itself, {absolute path: (SHA-256 of the
# file as written, its Png)}: a background change back to transparent may copy
# one of these, whose bytes are what a fresh save with that Png would write.
# Kept cut-outs from elsewhere, such as the Batch page's preview art, are
# encoded again.
_own_cutouts = {}


def _remember_own_cutout(path, png):
    """Note kept cut-out `path`, just written by this worker as `png`, as copyable."""
    with open(path, "rb") as f:
        _own_cutouts[os.path.abspath(path)] = (hashlib.sha256(f.read()).digest(), png)


# What tells a kept cut-out of each EdgeQuality from the others. Soft's
# keeps alpha matting's old name.
_EDGE_SUFFIXES = {
    EdgeQuality.OFF: "",
    EdgeQuality.SOFT: "-matted",
    EdgeQuality.REFINED: "-refined",
    EdgeQuality.FINEST: "-finest",
}


def _kept_cutout(folder, edge):
    """Where a still's cut-out at EdgeQuality `edge` is kept."""
    return os.path.join(folder, "cutout%s.png" % _EDGE_SUFFIXES[edge])


def _kept_cut(path, mask_path, picture, edge, png=Png.SAVED, req_id=None, report=None,
              band=None, device=None):
    """The kept cut-out at `path`; the first time this edge quality is asked
    for, the one cut from the kept mask at `mask_path`, kept there for next
    time, compressed as `png` says. `report` and `band` as _cutout_of's."""
    if os.path.exists(path):
        return Image.open(path).convert("RGBA")
    with Image.open(mask_path) as mask:
        cut = _cutout_of(picture, mask, edge, req_id, report, band, device)
    # Whole or not at all: a cut-out half written by a killed worker would be read back.
    part = path + ".part"
    cut.save(part, format="PNG", **_PNG_OPTIONS[png])
    os.replace(part, path)
    _remember_own_cutout(path, png)
    return cut


def _copies_to(src, dst):
    """Whether `dst` may get a copy of PNG file `src` in place of a fresh save:
    it's a PNG by name, as a save would make it, and not `src` itself."""
    if formats.format_of(dst) is not formats.PNG:
        return False
    if os.path.normcase(os.path.abspath(src)) == os.path.normcase(os.path.abspath(dst)):
        return False
    return not (os.path.exists(dst) and os.path.samefile(src, dst))


def _write_result(img, res, dst, bg, blur, want_preview, png, encoded=None):
    """Write cut-out `res` of picture `img` onto background `bg` at `dst`,
    a PNG compressed as `png` says.

    Generate and a re-composite both write through here, so the same cut-out
    and settings give the same file. Returns the preview's path (a checkered
    copy of a transparent result), `dst` itself, or None without a preview.

    `encoded`, when given, is a PNG file of `res` just written with the same
    `png`: a transparent PNG result is then a copy of it, the same bytes
    without a second encode (1.4 s for a 4K photo).
    """
    if bg == "transparent" and encoded is not None and _copies_to(encoded, dst):
        shutil.copyfile(encoded, dst)
    else:
        _save(_composite(img, res, bg, blur), dst, png)
    if bg != "transparent":
        return dst if want_preview else None
    if not want_preview:
        return None
    board = _checkerboard(res.size).convert("RGBA")
    board.alpha_composite(res)
    preview_path = dst + ".preview.png"
    board.convert("RGB").save(preview_path)
    return preview_path


def _composite(img, res, bg, blur):
    """Cut-out `res` of picture `img` on background `bg`: the cut-out itself
    when transparent, else the flattened RGB picture. Generate, a batch and
    a re-composite all write this."""
    if bg == "transparent":
        return res
    return _compose_frame(img, res, bg, blur).convert("RGB")


def handle_single(req):
    rid = req.get("id")
    asked = _asked_precision(req)
    get_session(_session_key(req["model"], asked), rid)   # load + emit the device message
    t = time.time()
    # "preview": false skips the checkered copy of a transparent result: a
    # frontend that draws its own checkerboard doesn't read it (2 s at 4K).
    preview = process_one(req["model"], asked, rid, req["input"], req["output"],
                          edgequality.of_request(req), req.get("bg", "transparent"),
                          req.get("blur", background.STRENGTH_DEFAULT),
                          want_preview=req.get("preview", True),
                          keep_dir=req.get("keep_dir"), png=_png_of(req))
    if _cancel.is_set():                    # a single inference can't be stopped
        out({"type": "canceled", "scope": "single", "id": rid})   # mid-run; drop it
        return
    out({"type": "done_single", "output": req["output"],
         "preview": preview or req["output"], "device": _last_device,
         "seconds": round(time.time() - t, 2), "id": rid})


# Containers whose extra frames are an animation, by Pillow's format name, and
# the format a batch writes each one's result in: its own. A multi-page TIFF or
# multi-image HEIC is a set of stills: a batch keeps the first.
_ANIMATED_CONTAINERS = {"GIF": formats.GIF, "PNG": formats.PNG, "WEBP": formats.WEBP}


def _animation_format(path):
    """The format an animated file is, whatever its name says; None for a still.

    A file that won't open counts as a still, so the batch reports it with its
    name like any other unreadable image.
    """
    try:
        with Image.open(path) as im:
            if getattr(im, "is_animated", False):
                return _ANIMATED_CONTAINERS.get(im.format)
    except (UnidentifiedImageError, OSError):
        pass
    return None


def _batch_sources(req):
    """The images a batch runs on, in order: the request's own list of files,
    or every image in its input folder."""
    if req.get("files") is not None:
        return list(req["files"])
    indir = req["input_dir"]
    return sorted(f for f in glob.glob(os.path.join(indir, "*"))
                  if f.lower().endswith(formats.READ_SUFFIXES) and os.path.isfile(f))


def _batch_alpha(bg: str) -> formats.Alpha:
    return formats.Alpha.TRANSPARENT if bg == "transparent" else formats.Alpha.FLATTENED


def _batch_format(req, bg):
    """The BatchFormat a batch writes its stills in, checked against its
    background before any work.

    Raises:
        UnknownBatchFormatError: the request names no format a batch writes.
        TransparentJpegError: JPEG was asked for with a transparent background.
    """
    key = req.get("format") or batchformat.BatchFormat.PNG.value
    try:
        choice = batchformat.BatchFormat(key)
    except ValueError:
        raise UnknownBatchFormatError(key) from None
    if batchformat.written_choice(choice, _batch_alpha(bg)) is not choice:
        raise TransparentJpegError()
    return choice


def _batch_render(model, asked, req_id, src, edge, bg, blur, report=None, device=None):
    """One batch result, in memory, made as Generate makes it. Nothing is on
    disk yet, so a quit or a crash during the slow part, the model, leaves no
    file behind. `report` and `device` as _cutout_of's."""
    img, _mask, res = _cut_out(model, asked, req_id, src, edge, report, device)
    return _composite(img, res, bg, blur)


def _batch_animation(req, src, framedir, on_frame):
    """One animated batch file's frames, cut out and composed into `framedir`
    as Single's Generate makes them: the _Frames, or None once a cancel
    arrived between frames. Only the frames are on disk, outside the output
    folder, so a quit or a crash leaves no file there."""
    model, rid = req["model"], req.get("id")
    edge = _animation_edge(edgequality.of_request(req))
    asked = _asked_precision(req)
    with open_image(src) as im:
        on_frame(0, _frame_count(im))      # before the first, slowest frame
        return _render_frames(im, src, framedir,
                              lambda _i, frame: _cutout_of(
                                  frame, _mask_resilient(model, asked, rid, frame), edge, rid),
                              req, on_frame)


def _first_frame(path):
    """The first frame of a written animation, as it shows: for a thumbnail."""
    with Image.open(path) as im:
        return _plain(im).convert("RGBA")


def _batch_animation_file(req, src, animated, stem, outdir, taken, on_frame):
    """Cut out one animated batch file, format `animated`, and publish it.

    It is written in its own format, every frame kept, with
    `on_frame(done, total)` before its first frame and after each. A still
    goes through _batch_still and _StillWrites instead.

    Returns (the published batchnames.Name, a function giving the picture
    its thumbnail shows), or None when a cancel came between frames.
    """
    bg = req.get("bg", "transparent")
    suffix = formats.result_suffix(src, animated)
    framedir = tempfile.mkdtemp(prefix="bgbg-batch-frames-")
    try:
        rendered = _batch_animation(req, src, framedir, on_frame)
        if rendered is None:
            return None
        published = _publish_result(lambda part: _write_animation(rendered, part, animated,
                                                                  _batch_alpha(bg)),
                                    outdir, stem, suffix, taken)
    finally:
        shutil.rmtree(framedir, ignore_errors=True)
    return published, lambda: _first_frame(published.path)


def _batch_still(req, src, report=None):
    """A still batch file's result, in memory: the slow part, the model. `report`
    as _cutout_of's."""
    return _batch_render(req["model"], _asked_precision(req), req.get("id"), src,
                         edgequality.of_request(req),
                         req.get("bg", "transparent"),
                         req.get("blur", background.STRENGTH_DEFAULT), report,
                         Device.CPU if req.get("device") == Device.CPU.value else None)


def _publish_still(result, outdir, stem, target, taken):
    """Write a still batch result as batchformat.Target `target` says; its published Name."""
    return _publish_result(lambda part: _encode_still(result, part, target.format), outdir,
                           stem, target.suffix, taken)


class _StillWrites:
    """A batch's still results, written on a thread while the next file's model runs.

    Writing took 1.8 s of a 4K file's 2.7 s on the CPU (u2netp), most of it
    the PNG. One write is out at a time, so at most two results are in
    memory: the one being written and the one just made.

    Each write sends its file's "done" (or "failed") reply itself, so the
    next file's "working" can come first. The worker thread waits for the
    last write before any reply that ends the run.
    """

    def __init__(self):
        self._thread = None
        self.renamed = 0               # results written under a numbered name
        self.shortened = 0             # ... under one cut to fit the file system
        self.failed = []               # [(file number, {"name", "message"})]

    def start(self, write):
        """Run `write()` on a thread of its own, once the write before it is done."""
        self.wait()
        # A daemon: one waiting on _writing, which an exit holds, must not hold up the exit.
        self._thread = threading.Thread(target=write, name="batch-write", daemon=True)
        self._thread.start()

    def wait(self):
        """Wait until the write that's out, if any, is done."""
        if self._thread is not None:
            self._thread.join()
            self._thread = None


# Held from a result's part file being made until the part has its real name
# or is deleted. At exit _exit_cleanly takes it, so an exit doesn't cut a
# write short, and no new one starts.
_writing = threading.Lock()
# How long an exit waits for a write in progress; the frontend waits longer.
_EXIT_WRITE_WAIT_S = 5.0
# The part file being written, while one is: an exit past the wait deletes it.
_part_in_progress = None


class Part(enum.Enum):
    """Whether a part file of the batch's own is still on disk."""

    GONE = "gone"
    LEFT = "left"


def _remove_part(part):
    """Delete one of the batch's own part files; one already gone is fine."""
    try:
        os.remove(part)
    except FileNotFoundError:
        pass                    # Pillow deletes a file whose save failed itself
    except OSError as err:
        print(f"batch: could not remove {part}: {err}", file=sys.stderr, flush=True)
        return Part.LEFT
    return Part.GONE


def _publish_result(write, outdir, stem, suffix, taken):
    """Write a finished result into a part file of the batch's own, with
    `write(part)`, then give it its name, ending in `suffix`; returns the
    published batchnames.Name.

    It gets its name from a call that never replaces a file, so one that
    appears under that name meanwhile is kept. On any failure, the part goes.
    """
    global _part_in_progress
    with _writing:
        part = _part_in_progress = batchnames.new_part(outdir, suffix)
        published = None
        try:
            write(part)
            published = batchnames.publish(part, outdir, stem, suffix, taken)
        finally:
            if published is None:
                _remove_part(part)
            _part_in_progress = None
        return published


# The longest side of a result's thumbnail: a gallery tile, at 2x scale.
_BATCH_THUMB_SIDE = 320
# The checkerboard's squares behind a transparent thumbnail, in pixels:
# about the size of Single's on screen, once the tile scales it down.
_THUMB_CHECKER = 10


def _write_batch_thumb(image, folder, n, bg):
    """A small PNG of result `n` for the gallery, over a checkerboard when
    transparent, like Single's preview; its path, or None if it couldn't be
    written (the result itself is fine)."""
    small = image.copy()
    small.thumbnail((_BATCH_THUMB_SIDE, _BATCH_THUMB_SIDE))
    if bg == "transparent":
        board = _board(small.size, _THUMB_CHECKER)
        board.alpha_composite(small)
        small = board
    path = os.path.join(folder, "result-%d.png" % n)
    try:
        small.convert("RGB").save(path)
    except OSError as err:
        print(f"batch: could not write the thumbnail {path}: {err}", file=sys.stderr, flush=True)
        return None
    return path


@functools.lru_cache(maxsize=8)
def _cached_board(size, cell):
    return _checkerboard(size, cell).convert("RGBA")


def _board(size, cell):
    """A checkerboard to composite onto: _checkerboard, drawn once per size."""
    return _cached_board(size, cell).copy()


def handle_batch(req):
    rid = req.get("id")
    outdir = req["output_dir"]
    pattern = req.get("pattern") or "{name}_nobg"
    batchnames.check_pattern(pattern)      # before any work, so nothing half-runs
    bg = req.get("bg", "transparent")
    choice = _batch_format(req, bg)
    files = _batch_sources(req)
    total = len(files)
    if total == 0:
        listed = req.get("files") is not None
        found = "No images are selected." if listed else "No images found in the input folder."
        raise NoImagesError(req.get("input_dir") or outdir, found)
    os.makedirs(outdir, exist_ok=True)
    thumbs = req.get("thumbs")
    if thumbs:
        os.makedirs(thumbs, exist_ok=True)
    get_session(_session_key(req["model"], _asked_precision(req)), rid)   # load, say where
    taken = batchnames.taken_by(files)     # a source is never an output
    writes = _StillWrites()
    t = time.time()

    def fail(i, f, name, e):
        """File `i` failed: say so, and go on with the run."""
        print(f"batch: {f} failed:", file=sys.stderr)
        traceback.print_exc()             # it's called while `e` is handled
        sys.stderr.flush()
        message = describe_error(e, {"input": f})
        writes.failed.append((i, {"name": name, "message": message}))
        out({"type": "batch_file", "input": f, "name": name, "state": "failed",
             "message": message, "id": rid})

    def finish(i, f, name, written, reason, notes=None):
        """File `i` is published: its thumbnail and its "done" reply, which
        says why it's in its format (a batchformat.Reason), with `notes`: what a
        refine found ("see_through"), or the edge quality an animation kept ("edge")."""
        published, shown = written
        if batchnames.Change.NUMBERED in published.change:
            writes.renamed += 1
        if batchnames.Change.SHORTENED in published.change:
            writes.shortened += 1
        done = {"type": "batch_file", "input": f, "name": name, "state": "done",
                "output": published.path, "reason": reason.value, **(notes or {}),
                "id": rid}
        if thumbs:
            done["thumb"] = _write_batch_thumb(shown(), thumbs, i, bg)
        out(done)

    def write_still(i, f, name, stem, result, target, notes):
        try:
            published = _publish_still(result, outdir, stem, target, taken)
        except Exception as e:  # noqa: BLE001 - reported per file, run goes on
            fail(i, f, name, e)
            return
        finish(i, f, name, (published, lambda: result), target.reason, notes)

    def canceled(i):
        writes.wait()                      # file i - 1's write ends first
        out({"type": "canceled", "scope": "batch", "done": i - 1,
             "total": total, "id": rid})

    for i, f in enumerate(files, 1):
        if _cancel.is_set():               # stop before starting the next file
            canceled(i)
            return
        name = os.path.basename(f)
        out({"type": "progress", "done": i - 1, "total": total, "name": name, "id": rid})
        working = {"type": "batch_file", "input": f, "name": name, "state": "working",
                   "id": rid}
        out(working)

        def on_frame(done, frames, working=working):
            # The tile counts the frames as they finish; done=0 before the first.
            out({**working, "frame": min(done + 1, frames), "frames": frames})

        # One file that can't be read must not cost the rest of the run.
        try:
            stem = batchnames.stem_for(pattern, f, i)
            animated = _animation_format(f)
            if animated is None:
                target = batchformat.still_target(f, choice, _batch_alpha(bg), _still_writes())
                notes = {}
                result = _batch_still(req, f, notes)
                writes.start(functools.partial(write_still, i, f, name, stem, result, target,
                                               notes))
                continue
            writes.wait()                  # an animation writes itself, after the still before it
            written = _batch_animation_file(req, f, animated, stem, outdir, taken, on_frame)
        except (_Canceled, EdgeAskCpuError):
            # A cancel that stopped a model download; or the GPU can't refine: the
            # run stops and asks once, rather than failing every file after it.
            writes.wait()
            raise
        except Exception as e:  # noqa: BLE001 - reported per file, run goes on
            fail(i, f, name, e)
            continue
        if written is None:                # a cancel between an animation's frames
            canceled(i)
            return
        # An animation keeps Soft at most (_animation_edge): its summary says so.
        asked = edgequality.of_request(req)
        notes = {"edge": _animation_edge(asked).value} if asked.runs_vitmatte else None
        finish(i, f, name, written, batchformat.Reason.OWN, notes)
    writes.wait()
    failed = [entry for _, entry in sorted(writes.failed, key=lambda item: item[0])]
    out({"type": "progress", "done": total, "total": total, "name": "",
         "id": rid})
    out({"type": "done_batch", "count": total - len(failed), "total": total,
         "failed": failed, "renamed": writes.renamed, "shortened": writes.shortened,
         "device": _last_device,
         "seconds": round(time.time() - t, 1), "outdir": outdir, "id": rid})


def _apply_transform(im, rot, fh, fv):
    """Bake the view's rotate/flip into a frame, matching ImageView.export_pixbuf
    (flip horizontal, flip vertical, then rotate clockwise) — so a rotated GIF
    comes out exactly like a rotated still would."""
    if fh:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    if fv:
        im = im.transpose(Image.FLIP_TOP_BOTTOM)
    rot %= 4
    if rot == 1:
        im = im.transpose(Image.ROTATE_270)    # 90 clockwise
    elif rot == 2:
        im = im.transpose(Image.ROTATE_180)
    elif rot == 3:
        im = im.transpose(Image.ROTATE_90)     # 90 counter-clockwise
    return im


def _compose_frame(orig, cut_rgba, bg, blur):
    """Put cut-out `cut_rgba` of picture `orig` onto background `bg`; returns RGBA.

    "blur" keeps the picture and blurs only the background: the sharp cut-out
    over the picture's background blurred without it, by strength `blur`
    (background.blur_behind).
    """
    if bg == "transparent":
        return cut_rgba
    if bg == "blur":
        base = background.blur_behind(orig, cut_rgba.getchannel("A"), blur).convert("RGBA")
    else:
        base = Image.new("RGBA", cut_rgba.size, _hex_to_rgb(bg) + (255,))
    base.alpha_composite(cut_rgba)
    return base


def _gif_palette_frame(path, transparent):
    """Load one processed frame from disk as a GIF-ready palette image. GIF only
    supports 1-bit alpha, so for a transparent background we reserve a palette
    index for the cut-out pixels (hard edges are inherent to the format)."""
    fr = Image.open(path)
    if not transparent:
        return fr.convert("RGB")
    p = fr.convert("RGB").quantize(colors=255)         # leave index 255 free
    mask = fr.getchannel("A").point(lambda a: 255 if a < 128 else 0)
    p.paste(255, mask)
    return p


@dataclass
class _Frames:
    """An animation's composed frames, as PNG files: what a writer assembles."""

    paths: list                  # one per frame, in order
    durations: list              # each frame's, in milliseconds
    loop: Optional[int]          # the source's loop count (0: forever); None: it had none
    poster: Optional[str] = None  # an APNG's default image, shown where it can't play


def _loop_option(frames):
    """The writer's loop argument: none when the source had no loop count,
    since a GIF written with any loop count, even 0, plays forever."""
    return {} if frames.loop is None else {"loop": frames.loop}


def _read_frame(path):
    """One frame PNG, read in full. Opened by name, Pillow closes a still's
    file once it's read, so a long animation doesn't run out of handles."""
    im = Image.open(path)
    im.load()
    return im


class _FrameFiles:
    """Frame PNGs for a writer's append_images, read one at a time.

    A writer may walk them twice (Pillow's PNG writer reads their modes
    first), so each walk reads the files again rather than holding them.
    """

    def __init__(self, paths):
        self._paths = paths

    def __iter__(self):
        return (_read_frame(p) for p in self._paths)


def _frames_to_gif(frames, dst, transparent):
    """Assemble frame PNGs into an animated GIF, loading them one at a time
    (streamed via a generator) so the rebuild stays memory-bounded."""
    first = _gif_palette_frame(frames.paths[0], transparent)
    rest = (_gif_palette_frame(p, transparent) for p in frames.paths[1:])
    kw = dict(save_all=True, append_images=rest, duration=frames.durations,
              optimize=False, **_loop_option(frames))
    if transparent:
        kw.update(transparency=255, disposal=2)
    first.save(dst, **kw)


def _frames_to_webp(frames, dst):
    """Assemble frame PNGs into an animated WebP, streamed like _frames_to_gif.
    WebP keeps the full alpha channel, so cut-out edges stay soft."""
    first = _read_frame(frames.paths[0])
    first.save(dst, save_all=True, append_images=_FrameFiles(frames.paths[1:]),
               duration=frames.durations, **_loop_option(frames), **_SAVE_OPTIONS[formats.WEBP])


def _frames_to_apng(frames, dst):
    """Assemble frame PNGs into an animated PNG. Each frame replaces the last
    (blend "source"), so a transparent pixel stays transparent instead of
    showing the frame before it. A poster goes first, as the default image."""
    options = dict(format="PNG", save_all=True, duration=frames.durations,
                   blend=PngImagePlugin.Blend.OP_SOURCE, **_loop_option(frames))
    if frames.poster is None:
        first, rest = _read_frame(frames.paths[0]), frames.paths[1:]
    else:
        first, rest = _read_frame(frames.poster), frames.paths
        options["default_image"] = True    # durations then count only the frames
    first.save(dst, append_images=_FrameFiles(rest), **options)


def _write_animation(frames, dst, fmt, alpha: formats.Alpha):
    """Assemble composed `frames` into an animation in `fmt` at `dst`;
    `alpha` says whether their background is transparent.

    Single and a batch both write through here, so the same frames and
    settings give the same file.
    """
    if fmt is formats.WEBP:
        _frames_to_webp(frames, dst)
    elif fmt is formats.PNG:
        _frames_to_apng(frames, dst)
    else:
        _frames_to_gif(frames, dst, alpha is formats.Alpha.TRANSPARENT)


def _has_poster(im):
    """Whether animation `im` opens with a poster: an APNG's default image,
    which Pillow reads as frame 0 but isn't played."""
    return bool(im.info.get("default_image"))


def _frame_count(im):
    """How many frames animation `im` plays: its poster isn't one."""
    return getattr(im, "n_frames", 1) - (1 if _has_poster(im) else 0)


def _render_frames(im, src, framedir, cut_of, look, on_frame):
    """Cut out and compose every frame of animation `im` (opened from `src`)
    as PNGs in `framedir`, upright and turned as `look` says, and its poster
    if it has one.

    `look` is the request: its "bg", "blur", "rot", "fh" and "fv".
    `on_frame(done, total)` runs after each frame; the poster isn't counted.
    Returns the _Frames, or None when a cancel arrived between frames.

    Raises:
        UnreadableImageError: a frame won't decode, as in a cut-off download.
    """
    bg = look.get("bg", "transparent")
    blur = look.get("blur", background.STRENGTH_DEFAULT)
    rot = int(look.get("rot", 0))
    fh, fv = bool(look.get("fh")), bool(look.get("fv"))
    n = getattr(im, "n_frames", 1)
    total = _frame_count(im)
    frames = _Frames([], [], im.info.get("loop"))
    for i in range(n):
        if _cancel.is_set():
            return None
        try:
            im.seek(i)
            decoded = im.convert("RGBA")
        except (OSError, EOFError) as e:
            name = os.path.basename(src)
            raise UnreadableImageError(
                src, "frame %d of %d: %s" % (i + 1, n, e),
                f"Can't read frame {i + 1} of {n} in {name}: {e}.") from e
        frame = _apply_transform(ImageOps.exif_transpose(decoded), rot, fh, fv)
        cut = cut_of(i, frame)
        fp = os.path.join(framedir, "f%05d.png" % i)
        _compose_frame(frame, cut, bg, blur).save(fp)
        if i == 0 and _has_poster(im):
            frames.poster = fp
            continue
        frames.paths.append(fp)
        # After decoding: a WebP frame's duration is set only once it loads.
        frames.durations.append(im.info.get("duration", 100))
        on_frame(len(frames.paths), total)
    if _cancel.is_set():
        return None
    return frames


def handle_gif(req):
    """Split an animated GIF or WebP into frames, remove each frame's
    background, and reassemble into the format the output path names. The
    model is loaded once and reused for every frame. Each finished frame is
    written to disk (not held in RAM) so a long animation stays memory-bounded
    during the slow per-frame inference. Progress is per frame; cancellable
    between frames.

    With "keep_dir", each frame's mask and cut-out are kept there too, for
    recomposite to put onto another background, or change the edge quality,
    later.
    """
    rid = req.get("id")
    model, edge = req["model"], _animation_edge(edgequality.of_request(req))
    asked = _asked_precision(req)
    kept = req.get("keep_dir")
    loaded = []

    def cut_of(i, frame):
        if not loaded:
            get_session(_session_key(model, asked), rid)   # once; reused for every frame
            loaded.append(True)
        mask = _mask_resilient(model, asked, rid, frame)
        cut = _cutout_of(frame, mask, edge, rid)
        if kept:
            mask.save(_kept_frame_mask(kept, i))
            cut.save(_kept_frame(kept, i, edge))
        return cut

    if kept:
        os.makedirs(kept, exist_ok=True)
        with open(os.path.join(kept, _KEPT_SOURCE), "w", encoding="utf-8") as f:
            json.dump(_file_stamp(req["input"]), f)
    _render_animation(req, cut_of, "gif_done", "gif")


# An animation's keep_dir notes its source file as it was, since recomposite
# reads that file again.
_KEPT_SOURCE = "source.json"


def _file_stamp(path):
    """What tells a file changed: its size and modification time."""
    st = os.stat(path)
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _kept_frame(folder, i, edge):
    """Where frame `i`'s cut-out at EdgeQuality `edge` is kept for re-compositing."""
    return os.path.join(folder, "f%05d%s.png" % (i, _EDGE_SUFFIXES[edge]))


def _kept_frame_mask(folder, i):
    """Where frame `i`'s mask, as the model made it, is kept."""
    return os.path.join(folder, "m%05d.png" % i)


def _render_animation(req, cut_of, done_type, scope):
    """Cut out (via `cut_of(i, frame)`) and compose every frame of the
    request's animation, then reassemble it at its output path.

    Reports "gif_progress" per frame and `done_type` at the end; a cancel
    between frames reports "canceled" with `scope`.
    """
    rid = req.get("id")
    src, dst = req["input"], req["output"]
    im = open_image(src)
    n = _frame_count(im)
    # Report 0/N up front so the progress bar appears immediately — the model
    # load + first-frame warmup (slow on BiRefNet) happen before frame 1 lands.
    out({"type": "gif_progress", "done": 0, "total": n, "id": rid})
    framedir = tempfile.mkdtemp(prefix="gifframes-", dir=os.path.dirname(dst) or None)
    t = time.time()
    try:
        rendered = _render_frames(
            im, src, framedir, cut_of, req,
            lambda done, total: out({"type": "gif_progress", "done": done, "total": total,
                                     "id": rid}))
        if rendered is None:
            out({"type": "canceled", "scope": scope, "id": rid})
            return
        # Single writes the source's own format (GIF, WebP or APNG), as its
        # output's name says.
        _write_animation(rendered, dst, formats.format_of(dst),
                         _batch_alpha(req.get("bg", "transparent")))
        # For a frontend whose GdkPixbuf has no loader for the animation.
        preview = dst + ".preview.png"
        shutil.copyfile(rendered.paths[0], preview)
        out({"type": done_type, "output": dst, "preview": preview, "frames": n,
             "device": _last_device, "seconds": round(time.time() - t, 2), "id": rid})
    finally:
        shutil.rmtree(framedir, ignore_errors=True)


def handle_turn(req):
    """Write animation "input" at "output", every frame turned by "rot", "fh"
    and "fv": Single's Save of an animated result turned in its Result view.

    The frames are turned as "gif" turns them, and written by the writer
    Generate used for the format, so each keeps its duration, the file its
    loop count, an APNG its poster, and a GIF its transparency and disposal.
    """
    src, dst = req["input"], req["output"]
    framedir = tempfile.mkdtemp(prefix="bgbg-turn-frames-")
    try:
        with open_image(src) as im:
            # Generate gives a GIF a transparent index only when its
            # background was removed.
            alpha = (formats.Alpha.TRANSPARENT if "transparency" in im.info
                     else formats.Alpha.FLATTENED)
            # Each frame as it is: no cut-out, nothing composed under it.
            turned = _render_frames(im, src, framedir, lambda _i, frame: frame,
                                    {"rot": req.get("rot", 0), "fh": req.get("fh"),
                                     "fv": req.get("fv")},
                                    lambda _done, _total: None)
        if turned is None:
            # Only a worker on its way out stops a save: nothing was written.
            out({"type": "error", "message": "The save was stopped.", "id": req.get("id")})
            return
        _write_animation(turned, dst, formats.format_of(dst), alpha)
    finally:
        shutil.rmtree(framedir, ignore_errors=True)
    out({"type": "converted", "output": dst, "frames": len(turned.paths), "id": req.get("id")})


# What recomposite says when an animation's source changed since its Generate.
SOURCE_CHANGED = "The original file changed; press Generate again."


def handle_recomposite(req):
    """Put a kept cut-out onto another background, without the model.

    The cut-out is the one "single" or "gif" kept for this input, or, for
    another edge quality, one cut from its kept mask. So the result is the
    file Generate would write with these settings. A still is one compose
    (with "edge_progress" while ViTMatte refines it, and a cancel between
    its tiles); an animation recomposes every frame, with progress, and a
    cancel stops it between frames.
    """
    rid = req.get("id")
    folder = req["keep_dir"]
    edge = edgequality.of_request(req)
    if "input" in req:                     # an animation, re-read from its source
        edge = _animation_edge(edge)
        with open(os.path.join(folder, _KEPT_SOURCE), encoding="utf-8") as f:
            kept_stamp = json.load(f)
        if _file_stamp(req["input"]) != kept_stamp:
            # Its frames would no longer match the kept cut-outs.
            out({"type": "error", "message": SOURCE_CHANGED, "id": rid})
            return
        _render_animation(
            req, lambda i, frame: _kept_cut(_kept_frame(folder, i, edge),
                                            _kept_frame_mask(folder, i), frame, edge,
                                            req_id=rid),
            "recomposited", "recomposite")
        return
    bg, dst = req.get("bg", "transparent"), req["output"]
    want_preview = req.get("preview", True)       # as for "single"
    png = _png_of(req)
    kept = _kept_cutout(folder, edge)
    own = None
    report = {}
    if bg == "transparent" and not want_preview and _copies_to(kept, dst):
        own = _own_cutout_bytes(kept, png)
    if own is not None:
        # Back to transparent: the kept cut-out is that result already, as a
        # fresh save would write it, so it's copied, not decoded and encoded.
        with open(dst, "wb") as f:
            f.write(own)
        preview = None
    else:
        img = Image.open(os.path.join(folder, _KEPT_PICTURE))
        device = Device.CPU if req.get("device") == Device.CPU.value else None
        res = _kept_cut(kept, os.path.join(folder, _KEPT_MASK), img, edge, png, rid, report,
                        os.path.join(folder, f"band-{rid}.png"), device)
        preview = _write_result(img, res, dst, bg,
                                req.get("blur", background.STRENGTH_DEFAULT), want_preview,
                                png)
    out({"type": "recomposited", "output": dst, "preview": preview or dst,
         "frames": 1, **report, "id": rid})


def _animation_edge(edge):
    """An animation's edge quality: Soft at most. ViTMatte frame by frame would
    flicker between frames, and cost minutes."""
    return EdgeQuality.SOFT if edge.runs_vitmatte else edge


def _own_cutout_bytes(path, png):
    """The bytes of kept cut-out `path` when this worker wrote it as `png`
    and it's unchanged since (its SHA-256 then); else None.

    A file written over since (say, a Generate onto a background whose
    output was that name), cut short, from elsewhere, or compressed another
    way then takes the decode and encode, which fails or converts as it
    always did.
    """
    digest, written_as = _own_cutouts.get(os.path.abspath(path), (None, None))
    if digest is None or written_as is not png:
        return None
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return None
    return data if hashlib.sha256(data).digest() == digest else None


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------
_cancel = threading.Event()
# How often Segment everything's progress goes out, at most.
_SEG_REPORT_S = 0.1
# {session, image, input, rung, size, maskdir, objects, known, want, mode,
# vram_free, steps}; an unload sets only session to None.
# known: {mask PNG: seg.KnownObject} for this image, so an edit of the objects
# reads only the PNGs it hasn't seen.
# steps: a _Steps of this image's full decodes, for the corrective clicks after them.
_seg = None
# How many of the latest full decodes _Steps keeps: 256 KB of logits each.
_SEG_STEPS_KEPT = 32


@dataclass(frozen=True)
class _Step:
    """A full decode's prompts, and the logits it answered them with."""

    points: tuple            # ((x, y), ...) in image px
    labels: tuple            # one per point: 1 keeps, 0 removes
    box: Optional[tuple]     # (x0, y0, x1, y1), clamped as decoded
    low: object              # its Decoded's [1, 1, 256, 256] logits

    def extended_by(self, points, labels, box):
        """Whether these prompts are this step's with more clicks after: a corrective click."""
        n = len(self.points)
        return (box == self.box and len(points) > n
                and tuple(points[:n]) == self.points and tuple(labels[:n]) == self.labels)


class _Steps:
    """One image's latest full decodes, by the mask PNG each one's reply named.

    A corrective click starts from the decode before it, as Meta's
    interactive predictor does: that step's own logits go in as the
    starting mask, so a removing click takes its part out of the mask the
    user saw. Without them, all the clicks decode afresh, and on SAM 2.1
    Tiny two of six keep-then-remove prompts keep the removed pixel.
    """

    def __init__(self):
        self._steps = {}

    def add(self, mask, step):
        self._steps.pop(mask, None)
        self._steps[mask] = step
        while len(self._steps) > _SEG_STEPS_KEPT:
            del self._steps[next(iter(self._steps))]

    def prior_after(self, mask, points, labels, box):
        """The logits to start from after the decode that wrote `mask`, or None.

        Only for a corrective click: the same box, the same clicks, and more.
        Any other change (a click taken back, a new box) decodes afresh.
        """
        step = self._steps.get(mask)
        return step.low if step is not None and step.extended_by(points, labels, box) else None
# Masks already solved by alpha matting, for one image:
# {(input, its stamp): {(mask PNG, its stamp): seg.save_alpha's dict}}.
# Turning matting off and on again, or the preview then Save, reuses them.
# It lives apart from _seg so it serves a worker that never loaded SAM.
_mattes = {}


class _Canceled(Exception):
    pass


# What a canceled request raises: its own _Canceled, or Segment's layers stopping midway.
_CANCELS = (_Canceled, segment_render.RenderCanceled) if _HAVE_SEG else (_Canceled,)


def _gpu_hint():
    return any(ort_engine.provider_name(p) in ort_engine.GPU_PROVIDERS
               for p in ort_engine.preferred_providers())


# ---- SAM's encoder makes room on the GPU ----
# SAM stays loaded from one image to the next. When a background-removal
# model needs more VRAM than is free (BiRefNet: ~5.3 GB on PyTorch, more than
# a 12 GB card on DirectML), SAM's encoder, its heavy half, is let go. Its
# decoder and the image's embedding stay, so clicks keep working.


def _on_gpu(session):
    """Whether a SAM session runs on the GPU: on PyTorch, or a GPU provider of ONNX Runtime's."""
    prov = session.provider()
    return prov == TORCH_PROVIDER or prov in ort_engine.GPU_PROVIDERS


def _release_sam_encoder(why):
    """Let SAM's encoder go, when it holds GPU memory; the next image loads it again."""
    session = _seg["session"] if _seg is not None else None
    if session is None or not session.encoder_loaded:
        return
    if not _on_gpu(session):
        return                      # on the CPU it costs RAM only; keep it for the next image
    session.release_encoder()
    gc.collect()
    sys.stderr.write(f"seg: released SAM's encoder: {why}\n")


def _vram_need(model, precision):
    """`model`'s measured peak VRAM in MiB in `precision`, on the engine that runs it, or None."""
    info = modelinfo.BG_MODELS.get(model)
    if _engine is selection.Engine.TORCH:
        _torch.wait()               # its GPU stack says which of PyTorch's figures applies
    stack = modelinfo.torch_stack(_torch.device)
    need = info.vram_mib(_engine, stack, precision) if info else None
    return need if isinstance(need, int) else None


def _make_room_for(model, precision):
    """Before a background-removal model loads in `precision`: free SAM's encoder
    if the model needs more VRAM than is free. The VRAM is probed only while
    the encoder is on the GPU."""
    session = _seg["session"] if _seg is not None else None
    if session is None or not session.encoder_loaded:
        return
    need = _vram_need(model, precision)
    vram = plat.probe_vram() if need is not None else None
    if vram and need > vram["free"]:
        _release_sam_encoder(f"{model} needs {need} MiB, {vram['free']} MiB is free")


def _encode(session, pil):
    """Encode `pil`, loading SAM's encoder again first if it was let go."""
    if session.encoder_loaded:
        session.encode(pil)
        return
    t = time.monotonic()
    session.encode(pil)
    sys.stderr.write("seg: loaded SAM's encoder again and encoded in %.2f s\n"
                     % (time.monotonic() - t))


def _seg_ready(rid):
    session = _seg["session"]
    prov = session.provider()
    label = (_torch.device if prov == TORCH_PROVIDER
             else ort_engine.PROVIDER_LABELS.get(prov, prov))
    reply = {"type": "seg_ready", "rung": _seg["rung"],
             "model": seg.MODELS[_seg["rung"]]["label"],
             "provider": prov, "label": label, "engine": _seg["engine"].value,
             "gpu": _on_gpu(session), "mode": _seg["mode"],
             "family": session.family, "vram_free": _seg["vram_free"],
             "prompts": sorted(p.value for p in session.prompts),
             "id": rid}
    if _sam_fault is not None:
        reply["gpu_failed"] = _sam_fault.reason     # on the CPU since: its row says why
    out(reply)


def _keeps_model(want):
    """Whether the next image can reuse the loaded SAM model.

    It can when the same model is asked for and the load picked what was
    asked; a fallback is picked anew, as the GPU may have room again.
    """
    return (_seg is not None and _seg["session"] is not None
            and _seg["want"] == want and _seg["mode"] != "fallback")


def _encode_next_image(pil, path, maskdir):
    """Encode the next image on the SAM model already loaded; False if it failed.

    The model is reached through _seg only, never a local of the caller's: a
    model that failed must be free to go before the fresh pick that follows
    probes the VRAM and loads another.
    """
    try:
        _encode(_seg["session"], pil)
    except Exception:  # noqa: BLE001 - a fresh load steps down or moves to the CPU
        print("seg: the loaded model failed on the next image; loading afresh:",
              file=sys.stderr)
        traceback.print_exc()
        sys.stderr.flush()
        return False
    _seg.update({"image": pil, "input": path, "size": pil.size, "maskdir": maskdir,
                 "objects": [], "known": {}, "steps": _Steps()})
    return True


def handle_seg_load(req):
    global _seg
    rid = req.get("id")
    path = req["input"]
    want = req.get("model", "auto")
    pil = _seg_rgb(path)
    # The input can be the user's own photo, so the masks never go next to it.
    maskdir = req.get("maskdir") or tempfile.mkdtemp(prefix="bg-be-gone-masks-")
    os.makedirs(maskdir, exist_ok=True)

    if _keeps_model(want) and _encode_next_image(pil, path, maskdir):
        _seg_ready(rid)
        return

    def on_step(rung, exc):
        out({"type": "seg_step", "rung": rung,
             "message": str(exc).splitlines()[0][:160], "id": rid})

    def on_progress(done, total):
        if _cancel.is_set():
            raise _Canceled()
        out({"type": "seg_download", "done": done, "total": total, "id": rid})

    # The previous image's model goes first: free VRAM is probed next, and a
    # session still holding its memory would make the pick smaller than it
    # should be, or need room for two models at once. Its masks are files.
    if _seg is not None and _seg["session"] is not None:
        _seg["session"] = None
        gc.collect()
        _torch.release_memory()
    try:
        if _sam_fault is not None:
            pick = _sam_cpu_load(pil, want, on_progress)
        else:
            pick = seg.auto_select_session(
                ort_engine.preferred_providers(), _gpu_hint(), want=want, probe_image=pil,
                on_step=on_step, on_progress=on_progress, **_sam_on_torch(rid))
    except _Canceled:
        out({"type": "seg_canceled", "id": rid})
        return
    _seg = {"session": pick.session, "image": pil, "input": path, "rung": pick.rung,
            "size": pil.size, "maskdir": maskdir, "objects": [], "known": {},
            "want": want, "mode": pick.mode, "vram_free": pick.vram_free,
            "engine": pick.engine, "steps": _Steps()}
    _seg_ready(rid)


def _sam_on_torch(rid):
    """auto_select_session's PyTorch arguments: none when SAM runs on ONNX Runtime.

    The PyTorch engine runs SAM once its start-up is over. When it failed,
    or SAM failed its check, the user hears why once, and ONNX Runtime runs
    it; a model that fails to load says so each time.
    """
    global _sam_torch_notified
    if _engine is not selection.Engine.TORCH:
        return {}
    _torch.wait()
    if not _torch.runs(TorchModel.SAM):
        _fall_back("Segment's models", _torch.why_not(TorchModel.SAM))
        if not _sam_torch_notified:
            _sam_torch_notified = True
            _notice(f"The PyTorch engine can't run Segment's models: "
                    f"{_torch.why_not(TorchModel.SAM)}. Using ONNX Runtime.", rid)
        return {}

    def backend(rung, progress):
        try:
            return _torch.new_sam(rung, progress=progress)
        except torch_birefnet.ChecksumMismatchError as err:
            raise seg.SegModelArchiveError(err.fname, str(err)) from err

    def failed(rung, exc):
        _fall_back(seg.MODELS[rung]["label"], f"{type(exc).__name__}: {exc}")
        _notice(f"The PyTorch engine can't run {seg.MODELS[rung]['label']} "
                f"({type(exc).__name__}: {exc}). Using ONNX Runtime.", rid)

    def release():
        gc.collect()
        _torch.release_memory()
    return {"torch_backend": backend, "on_torch_failed": failed, "release": release,
            "torch_stack": modelinfo.torch_stack(_torch.device)}


def _require_seg(rid):
    if _seg is None or _seg["session"] is None:
        out({"type": "error", "message": "Load an image to segment first.",
             "id": rid})
        return False
    return True


# ---- a GPU fault in Segment: one retry on a fresh model, then the CPU ----
@dataclass(frozen=True)
class _SamFault:
    """The GPU fault that moved Segment to the CPU, until the worker restarts."""

    reason: str                  # why, in a few words, as the user heard it
    rung: str                    # the model it moved; Auto keeps it on the next image
    engine: selection.Engine     # the engine it ran on, which runs it on the CPU too


_sam_fault = None


def _sam_model(rung, engine, device, progress=None):
    """A fresh SamSession for `rung` on `engine` and `device`, no image encoded yet."""
    if engine is selection.Engine.TORCH:
        return seg.SamSession(rung, seg.MODELS[rung]["family"],
                              _torch.new_sam(rung, progress=progress, device=device))
    providers = ort_engine.preferred_providers() if device is Device.GPU else [CPU_PROVIDER]
    return seg.SamSession.load(rung, providers, progress=progress)


def _sam_afresh(device):
    """Segment's model loaded again on `device`, with this image encoded in it.

    The model that failed goes first, so its memory is free for the new one.
    Its prompts' logits (_seg["steps"]) stay good: the same model encodes
    the same image.
    """
    _seg["session"] = None
    gc.collect()
    _torch.release_memory()
    session = _sam_model(_seg["rung"], _seg["engine"], device)
    _encode(session, _seg["image"])
    _seg["session"] = session
    return session


def _on_sam(rid, run):
    """`run(session)` on Segment's model, and what it returns.

    A GPU fault gets one retry on a fresh model on the GPU, as some pass. A
    second fault, or running out of VRAM on the retry, moves Segment to the
    CPU (_sam_to_cpu). Any other failure is raised as it is.
    """
    session = _seg["session"]
    try:
        return run(session)
    except Exception as err:  # noqa: BLE001  (all but a GPU fault is raised again)
        if not (_on_gpu(session) and gpufault.classify(err) is Failure.GPU_FAULT):
            raise
        _log_gpu_fault("Segment", err)
    session = None
    try:
        result = run(_sam_afresh(Device.GPU))
    except Exception as again:  # noqa: BLE001  (all but a GPU failure is raised again)
        if gpufault.classify(again) is Failure.OTHER:
            raise
        fault = again.with_traceback(None)
    else:
        _log_gpu_retried("Segment")
        return result
    _log_gpu_fault("Segment", fault)
    return _sam_to_cpu(rid, run, fault)


def _sam_to_cpu(rid, run, fault):
    """Move Segment to the CPU after `fault`, for good, and redo `run` there.

    The window hears it once: a notice, and the CPU as where Segment runs.
    A failure on the CPU too is CpuFallbackFailedError: no retry after it.
    """
    global _sam_fault
    reason = gpufault.reason(fault)
    _sam_fault = _SamFault(reason, _seg["rung"], _seg["engine"])
    try:
        session = _sam_afresh(Device.CPU)
    except (_Canceled, seg.SegCanceled):
        raise
    except Exception as err:
        raise CpuFallbackFailedError("Segment", reason, err) from err
    _tell_gpu_fault("Segment", reason, rid)
    out({"type": "device", **_CPU_DEVICE, "model": _seg["rung"],
         "engine": _seg["engine"].value, "gpu_failed": reason, "id": rid})
    try:
        return run(session)
    except (_Canceled, seg.SegCanceled):
        raise
    except Exception as err:
        raise CpuFallbackFailedError("Segment", reason, err) from err


def _sam_cpu_load(pil, want, on_progress):
    """seg_load's pick once a GPU fault moved Segment to the CPU: no ladder,
    no VRAM probe. A model picked by hand loads as it is; Auto keeps the one
    the fault moved."""
    rung = want if want in seg.LADDER else _sam_fault.rung
    session = _sam_model(rung, _sam_fault.engine, Device.CPU, progress=on_progress)
    _encode(session, pil)
    mode = "manual" if want in seg.LADDER else "auto"
    return seg.SamPick(session, rung, mode, None, _sam_fault.engine)


def handle_seg_everything(req):
    rid = req.get("id")
    if not _require_seg(rid):
        return

    def reporter(phase):
        """progress(done, total) for `phase`, sent at most every _SEG_REPORT_S and
        always at the end, so a 1,936-point grid doesn't flood the window."""
        last = [0.0]

        def progress(done, total):
            now = time.monotonic()
            if done < total and now - last[0] < _SEG_REPORT_S:
                return
            last[0] = now
            out({"type": "seg_progress", "phase": phase, "done": done,
                 "total": total, "id": rid})
        return progress

    def scan(session):
        # The grid is the device's: one a GPU fault moved to the CPU takes the CPU's.
        auto = seg.POINTS_PER_SIDE if _on_gpu(session) else seg.POINTS_PER_SIDE_CPU
        return session.scan_masks(points_per_side=int(req.get("points_per_side") or auto),
                                  cancel=_cancel, progress=reporter("points"),
                                  clean=_cleanup_of(req), smooth=_smoothing_of(req))

    t = time.time()
    total, masks = _on_sam(rid, scan)
    if _cancel.is_set():
        out({"type": "seg_canceled", "id": rid})
        return
    try:
        maps, objs, layers = seg.save_objects(
            masks, _seg["size"], _seg["maskdir"], f"e{rid}",
            cancel=_cancel, progress=reporter("layers"), total=total)
    except seg.SegCanceled:
        out({"type": "seg_canceled", "id": rid})
        return
    if _cancel.is_set():         # a cancel at the last moment still keeps the old objects
        out({"type": "seg_canceled", "id": rid})
        return
    _seg["objects"] = objs
    _seg["known"] = {o["mask"]: seg.KnownObject(o, layer)
                     for o, (_, layer) in zip(objs, layers)}
    out({"type": "seg_objects", "label_map": maps["label"],
         "general_map": maps["general"], "depth_map": maps["depth"],
         "count": len(objs), "objects": objs,
         "seconds": round(time.time() - t, 2), "id": rid})


def _cleanup_of(req):
    """A seg_refine's or seg_everything's "cleanup": on unless it says false."""
    return seg.Cleanup.OFF if req.get("cleanup") is False else seg.Cleanup.ON


def _smoothing_of(req):
    """A seg_refine's or seg_everything's "smooth": on unless it says false."""
    return seg.Smoothing.OFF if req.get("smooth") is False else seg.Smoothing.ON


def _clamped_box(box, size):
    """A box from the window, as (x0, y0, x1, y1) with x0 <= x1, inside the image."""
    if not box:
        return None
    W, H = size
    x0, y0, x1, y1 = (float(v) for v in box)
    x0, x1 = sorted((min(max(x0, 0.0), W), min(max(x1, 0.0), W)))
    y0, y1 = sorted((min(max(y0, 0.0), H), min(max(y1, 0.0), H)))
    return x0, y0, x1, y1


# Split's decodes for the loaded picture, under (points, labels): a drag or "Other shape"
# asks again with the same marks, and only a new mark needs SAM.
_split_decodes = {}
_SPLIT_DECODES_KEPT = 64


def handle_seg_split(req):
    """Split mode's parts of one object (segment_split): each part's hard pixels and
    territory, as crops the window reads without NumPy."""
    rid = req.get("id")
    if not _require_seg(rid):
        return
    t = time.time()
    width, height = _seg["size"]
    hit = req["hit"]
    x, y, w, h = hit["box"]
    boxes = [(x, y, x + w, y + h)]
    alpha = req.get("alpha")
    if alpha and alpha.get("path"):
        ax, ay, aw, ah = alpha["box"]
        boxes.append((ax, ay, ax + aw, ay + ah))
    # The map reaches past the soft edge by the matte's band: a matte or a refine
    # reaches no further. Past it, each pixel goes with the box's edge (Territory).
    band = max(2, round(seg.MATTE_BAND * max(w, h)))
    left = max(0, min(b[0] for b in boxes) - band)
    top = max(0, min(b[1] for b in boxes) - band)
    right = min(width, max(b[2] for b in boxes) + band)
    bottom = min(height, max(b[3] for b in boxes) + band)
    hard = seg.read_hit(hit, (width, height))[top:bottom, left:right]
    marks = [segment_split.Mark(str(m["id"]), int(m["x"]) - left, int(m["y"]) - top,
                                m.get("shape"), RestMark(m.get("rest", RestMark.SUGGESTED.value)))
             for m in req.get("marks") or ()]
    drags = [segment_split.Drag(tuple((float(px) - left, float(py) - top)
                                      for px, py in d["points"]),
                                float(d["radius"]), d.get("part"))
             for d in req.get("drags") or ()]
    key = (_seg["input"], left, top, right, bottom)

    def decode(point, others):
        points = [(point[0] + left + 0.5, point[1] + top + 0.5)]
        points += [(ox + left + 0.5, oy + top + 0.5) for ox, oy in others]
        labels = [1] + [0] * len(others)
        found = _split_decodes.get((key, tuple(points), tuple(labels)))
        if found is None:
            candidates = _on_sam(rid, lambda model: model.decode_candidates(
                points, labels, clean=_cleanup_of(req), smooth=_smoothing_of(req)))
            session = _seg["session"]
            found = []
            for candidate in candidates:
                crop = session._crop(candidate.low[0, 0])
                full = np.asarray(Image.fromarray(crop, mode="F").resize(
                    (width, height), Image.BILINEAR))
                found.append((candidate.score, np.ascontiguousarray(
                    full[top:bottom, left:right])))
            while len(_split_decodes) >= _SPLIT_DECODES_KEPT:
                del _split_decodes[next(iter(_split_decodes))]
            _split_decodes[(key, tuple(points), tuple(labels))] = found
        if _cancel.is_set():
            raise _Canceled()
        return found

    try:
        answer = segment_split.split(hard, marks, drags, decode, width * height)
    except _Canceled:
        out({"type": "seg_canceled", "id": rid})
        return
    stem = os.path.join(_seg["maskdir"], f"split-{uuid.uuid4().hex}")
    parts = []
    for part in answer.parts:
        mark = None
        if part.mark is not None:
            mark = [part.mark[0] + left, part.mark[1] + top]
        parts.append({
            "id": part.ident, "label": part.label, "mark": mark, "shapes": part.shapes,
            "shape": part.shape, "kind": part.kind.value,
            "hit": _split_crop(answer.labels == part.label, left, top,
                               f"{stem}.{part.label}.bits"),
            "territory": _split_crop(answer.territory == part.label, left, top,
                                     f"{stem}.{part.label}.land.bits", whole=True)})
    specks = None
    if answer.specks.any():
        specks = _split_crop(answer.specks, left, top, f"{stem}.specks.bits")
    out({"type": "seg_split", "box": [left, top, right, bottom], "parts": parts,
         "specks": specks, "floor": answer.speck_floor,
         "seconds": round(time.time() - t, 3), "id": rid})


def _split_crop(mask, left, top, path, whole=False):
    """A bool mask over Split's map box as a hit crop (seg_mask's), cropped to its pixels
    unless ``whole``."""
    if not whole:
        rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        if rows.size:
            y0, y1, x0, x1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
            mask, left, top = mask[y0:y1, x0:x1], left + x0, top + y0
    packed = np.packbits(mask, axis=1, bitorder="little")
    with open(path, "xb") as stream:
        stream.write(packed.tobytes())
    height, width = mask.shape
    return {"path": path, "box": [left, top, width, height], "stride": packed.shape[1],
            "area": int(mask.sum())}


def handle_seg_refine(req):
    """One decode from clicks, a box and a starting mask, in any mix.

    Dragging a box's handle sends one per step, each cancelling the one
    before: a decode can't be stopped midway, but writing its mask, which
    takes longer at 4K, is skipped once it's cancelled.
    """
    rid = req.get("id")
    if not _require_seg(rid):
        return
    session = _seg["session"]
    pts = req.get("points") or []
    points = [(float(p[0]), float(p[1])) for p in pts]
    labels = [int(p[2]) for p in pts]
    box = _clamped_box(req.get("box"), _seg["size"])
    clean, smooth = _cleanup_of(req), _smoothing_of(req)
    prior = None
    # A matching correction already has its starting mask. Only a miss
    # needs to read and resize the object's full-size PNG.
    if req.get("after") and seg.Prompt.MASK in session.prompts:
        prior = _seg["steps"].prior_after(req["after"], points, labels, box)
    if prior is None and req.get("mask"):
        prior = session.prior_from_mask(seg.load_union([req["mask"]]))
    ignored = []
    if prior is not None and seg.Prompt.MASK not in session.prompts:
        ignored.append(seg.Prompt.MASK.value)
        prior = None
    purpose = Purpose(req.get("purpose", Purpose.SELECT.value))
    if purpose is Purpose.FIND and not req.get("draft"):
        _answer_find(rid, points, labels, box, prior, ignored, clean, smooth)
        return
    try:
        decoded = _on_sam(rid, lambda model: model.decode(points, labels, box=box, prior=prior,
                                                          clean=clean, smooth=smooth))
    except seg.NoPromptError as e:
        out({"type": "error", "message": e.user_message, "id": rid})
        return
    if _cancel.is_set():
        out({"type": "seg_canceled", "id": rid})
        return
    session = _seg["session"]           # a fresh one, if a GPU fault replaced it
    mp = os.path.join(_seg["maskdir"], f"r{rid}.png")
    reply = {"type": "seg_mask", "mask": mp, "score": round(decoded.score, 3), "id": rid}
    if req.get("draft"):
        mask = session.preview_mask(decoded, seg.PREVIEW_SIDE)
        reply["bbox"], reply["contour"] = seg.save_preview(mask, _seg["size"], mp)
        reply["draft"] = True
    else:
        mask = session.full_mask(decoded)
        layer = seg.Layer.of(mask)
        reply["bbox"] = layer.bbox
        reply.update(seg.publish_mask(mask, layer, mp))
        if _cancel.is_set():
            out({"type": "seg_canceled", "id": rid})
            return
        reply["contour"] = seg.contour(mask)
        _seg["steps"].add(mp, _Step(tuple(points), tuple(labels), box, decoded.low))
    if ignored:
        reply["ignored"] = ignored
    out(reply)


class Purpose(enum.Enum):
    """What a seg_refine decode is for."""

    # Click to select and Refine: the best mask, as seg_mask.
    SELECT = "select"
    # A find for the Objects list: every mask the model gave, as seg_found.
    FIND = "find"


def _answer_find(rid, points, labels, box, prior, ignored, clean, smooth):
    """Answer a find with seg_found: each candidate's mask, largest first.

    The best is picked by the model's score before the sort, so a click
    keeps the mask Click to select would; an empty one gives way to the
    next best. Each full-size mask is written and dropped before the next
    is scaled up: three of them at 4K would hold 25 MB.
    """
    try:
        candidates = _on_sam(rid, lambda model: model.decode_candidates(
            points, labels, box=box, prior=prior, clean=clean, smooth=smooth))
    except seg.NoPromptError as e:
        out({"type": "error", "message": e.user_message, "id": rid})
        return
    session = _seg["session"]           # a fresh one, if a GPU fault replaced it
    found = []
    for candidate in candidates:
        if _cancel.is_set():
            out({"type": "seg_canceled", "id": rid})
            return
        mask = session.full_mask(candidate)
        layer = seg.Layer.of(mask)
        if layer.area == 0:
            continue                    # nothing to list, or keep
        path = os.path.join(_seg["maskdir"], f"r{rid}_{candidate.output}.png")
        found.append({"output": candidate.output, "score": candidate.score, "mask": path,
                      "bbox": layer.bbox, "area": layer.area,
                      **seg.publish_mask(mask, layer, path), "contour": seg.contour(mask)})
        # Whichever one is kept, Edit shape's clicks start from its logits.
        _seg["steps"].add(path, _Step(tuple(points), tuple(labels), box, candidate.low))
    if _cancel.is_set():
        out({"type": "seg_canceled", "id": rid})
        return
    best = max(found, key=lambda c: c["score"]) if found else None
    found.sort(key=lambda c: c["area"], reverse=True)
    reply = {"type": "seg_found", "candidates": found,
             "best_index": None if best is None else found.index(best), "id": rid}
    if ignored:
        reply["ignored"] = ignored
    out(reply)


def handle_seg_set_objects(req):
    """Take the window's objects after an edit, and send them back with new maps."""
    rid = req.get("id")
    if _seg is None:
        _require_seg(rid)
        return
    entries = [(int(o["id"]), list(o["masks"])) for o in req.get("objects") or []]
    maps, objs = seg.rebuild_objects(entries, _seg["size"], _seg["maskdir"], f"s{rid}",
                                     _seg["known"])
    _seg["objects"] = objs
    out({"type": "seg_objects", "label_map": maps["label"], "general_map": maps["general"],
         "depth_map": maps["depth"], "count": len(objs), "objects": objs, "id": rid})


def handle_seg_matte(req):
    """Solve each object's edge again with alpha matting (see seg.refine_matte).

    Needs no SAM model: only the picture and the masks. One object took
    0.2 s on a 700 px photo and 3.7 s on a 4K one; a cancel stops between
    objects.
    """
    rid = req.get("id")
    if "asset" in req:
        _matte_asset(req)
        return
    paths = list(req["masks"])
    picture = _seg_picture(req.get("input"), paths, rid)
    if picture is None:
        return
    t = time.time()
    results = _matted(picture, paths, rid)
    if results is None:
        out({"type": "seg_canceled", "id": rid})
        return
    out({"type": "seg_matte", "masks": results, "seconds": round(time.time() - t, 2),
         "id": rid})


def _matte_asset(req):
    """One object's matte for the redesigned page (segment_matte), from its decode's asset.

    It mattes SAM's hard mask itself, not its feather, into a new crop file.
    The window keeps the answer under the asset it names; this keeps nothing.
    A cancel is seen before the solve, which can't stop midway; once solved,
    the matte goes out, as it stays valid.
    """
    rid = req.get("id")
    asset = req["asset"]
    hit = asset["hit"]
    picture = _seg_picture(req.get("input"), [hit["path"]], rid)
    if picture is None:
        return
    if _cancel.is_set():
        out({"type": "seg_canceled", "id": rid})
        return
    t = time.time()
    size = picture.image.size
    alpha = seg.matte_edge(picture.image, seg.read_hit(hit, size),
                           seg.read_alpha(asset["alpha"], size))
    path = os.path.join(picture.maskdir, uuid.uuid4().hex + ".matte8")
    out({"type": "seg_matte", "source": hit["path"], "version": MATTE_VERSION,
         "alpha": seg.save_alpha_crop(alpha, path), "seconds": round(time.time() - t, 2),
         "id": rid})


# The picture seg_snap last worked on, as an array, under (its file, that file's stamp).
# Only the brush lane reads or writes it.
_snap_picture = None


def handle_seg_snap(req, cancel):
    """One Edit shape brush stroke's coverage, following the photo's edges (segment_snap).

    Runs on the brush lane, so a stroke answers while a decode, a matte or a
    Find all holds the worker thread. Needs no SAM model: only the picture,
    whose array is kept for the next stroke. A cancel is seen before the
    work, which takes a fraction of a second and can't stop midway.
    """
    global _snap_picture
    rid = req.get("id")
    stroke = Stroke.from_json(req["stroke"])
    src = req.get("input")
    key = (src, _stamp_or_none(src)) if src else None
    if key is None or _snap_picture is None or _snap_picture[0] != key:
        picture = _seg_picture(src, [src or ""], rid)
        if picture is None:
            return
        _snap_picture = ((picture.input, _stamp_or_none(picture.input)),
                         segment_snap.picture_of(picture.image))
    if cancel.is_set():
        out({"type": "seg_canceled", "id": rid})
        return
    t = time.time()
    coverage = segment_snap.snap(_snap_picture[1], stroke)
    out({"type": "seg_snap", "version": SNAP_VERSION, "coverage": coverage_reply(coverage),
         "seconds": round(time.time() - t, 3), "id": rid})


@dataclass(frozen=True)
class _SegPicture:
    """The picture Segment's masks were made from, and where its masks go."""

    image: Image.Image
    input: str          # its file, which names it in _mattes
    maskdir: str


def _seg_picture(src, paths, rid):
    """The picture at `src` (the loaded one when it's that, or `src` is None),
    or None after telling the window there is none."""
    if _seg is not None and (src is None or src == _seg["input"]):
        return _SegPicture(_seg["image"], _seg["input"], _seg["maskdir"])
    if src:
        return _SegPicture(_seg_rgb(src), src, os.path.dirname(paths[0]))
    _require_seg(rid)
    return None


def _stamp_or_none(path):
    """_file_stamp as a key, or None for a file that's gone (an input the window deleted)."""
    try:
        stamp = _file_stamp(path)
    except FileNotFoundError:
        return None
    return stamp["size"], stamp["mtime_ns"]


def _matted(picture, paths, rid):
    """Each mask in `paths` with its edge solved again by alpha matting (see
    seg.refine_matte), as [{"source", "mask", "bbox", "contour"}]; None when a
    cancel came first.

    A mask already solved for this picture is reused, so only the others
    take time: about 0.2 s each on a 700 px photo, 3.7 s on a 4K one. Each of
    those gets a seg_progress "matte" before it, and one more at the end.
    """
    image_key = (picture.input, _stamp_or_none(picture.input))
    if image_key not in _mattes:
        _mattes.clear()                    # another picture's are no use any more
        _mattes[image_key] = {}
    book = _mattes[image_key]

    def solved(key):
        saved = book.get(key)
        return saved if saved is not None and os.path.exists(saved["mask"]) else None

    keys = [(path, _stamp_or_none(path)) for path in paths]
    todo = sum(1 for key in keys if solved(key) is None)
    done = 0
    results = []
    for i, (path, key) in enumerate(zip(paths, keys)):
        if _cancel.is_set():
            return None
        saved = solved(key)
        if saved is None:
            out({"type": "seg_progress", "phase": "matte", "done": done, "total": todo,
                 "id": rid})
            alpha = seg.refine_matte(picture.image, seg.load_union([path]))
            saved = seg.save_alpha(alpha, os.path.join(picture.maskdir, f"matte{rid}_{i}.png"))
            book[key] = saved
            done += 1
        results.append({"source": path, **saved})
    if _cancel.is_set():
        return None
    if todo:
        out({"type": "seg_progress", "phase": "matte", "done": todo, "total": todo, "id": rid})
    return results


def handle_seg_extract(req):
    """Composite the given masks of an image, each solved by alpha matting first
    with "matte". Needs no model: after an unload, or in a restarted worker,
    the window still has its masks and the image."""
    rid = req.get("id")
    dst = req["output"]
    bg = req.get("bg", "transparent")
    blur = req.get("blur", background.STRENGTH_DEFAULT)
    if req.get("mask"):
        paths = [req["mask"]]
    elif "masks" in req:
        paths = list(req["masks"])
    elif _require_seg(rid):             # an older frontend names object ids
        ids = set(req.get("ids") or [])
        paths = [o["mask"] for o in _seg["objects"] if o["id"] in ids]
    else:
        return
    if not paths:
        out({"type": "error", "message": "Nothing selected to extract.",
             "id": rid})
        return
    picture = _seg_picture(req.get("input"), paths, rid)
    if picture is None:
        return
    t = time.time()
    if req.get("matte"):
        matted = _matted(picture, paths, rid)
        if matted is None:
            out({"type": "seg_canceled", "id": rid})
            return
        paths = [m["mask"] for m in matted]
    alpha = seg.load_union(paths)
    seg.composite_extract(picture.image, alpha, bg, dst, blur=blur,
                          png_options=_PNG_OPTIONS[_png_of(req)])
    out({"type": "seg_extracted", "output": dst,
         "seconds": round(time.time() - t, 2), "id": rid})


# ---- Segment's render lane ----
# seg_render runs on a thread of its own, beside the one SAM and every other
# request share, so Result redraws after an eye toggle while a Find all or a
# model load holds that one. It reads only its request's recipe, crop files
# and source picture, never _seg, and checks its own cancel event, never _cancel.

# Decoded crops, shared by every render: segment_render.Crops, made on first use.
_render_crops = None
# The render lane's one decoded source: {(path, its stamp): RGB picture}.
_render_sources = {}


class RenderSizeError(WorkerError, ValueError):
    def __init__(self, path, size, recipe_size):
        super().__init__(f"{path} is {size[0]} x {size[1]}, its recipe "
                         f"{recipe_size[0]} x {recipe_size[1]}")
        self.path = path
        self.size = size
        self.recipe_size = recipe_size


def _render_source(path):
    """The source picture as RGB, decoded once while the render lane keeps rendering it."""
    key = (path, _stamp_or_none(path))
    picture = _render_sources.get(key)
    if picture is None:
        _render_sources.clear()
        picture = _render_sources[key] = _seg_rgb(path)
    return picture


def handle_seg_render(req, cancel):
    """Result, or an action's hatch, from segment_recipe recipes (see segment_render).

    The output path is the attempt's own and is created, never rewritten,
    so a window still reading an older render never sees it change. A
    cancel stops it between bands, and nothing is left at the path.
    """
    global _render_crops
    rid = req.get("id")
    if _render_crops is None:
        _render_crops = segment_render.Crops()
    t = time.time()
    recipe = segment_recipe.Recipe.from_json(req["recipe"])
    try:
        if "proposed" in req:
            reply = _render_effect(req, recipe, cancel)
        else:
            reply = _render_result(req, recipe, cancel)
    except segment_render.RenderCanceled:
        out({"type": "seg_canceled", "id": rid})
        return
    out({**reply, "output": req["output"], "seconds": round(time.time() - t, 2), "id": rid})


# A refined Result's colors, tile by tile (edge_refine.colors_key): seg_colors estimates
# them on its own lane, and seg_render only ever reads them, so a render never waits for
# pymatting. The lock keeps the two lanes' reads and writes whole.
COLORS_CACHE_BYTES = 128 * 1024 * 1024
_colors_cache = edge_refine.TileCache(COLORS_CACHE_BYTES)
_colors_lock = threading.Lock()
# Keep the input key with the last colors shown. Eviction from the bounded cache
# doesn't make a displayed tile stale, but an edit in its overlap does.
_colors_shown = {}


class ColorsFrom(enum.Enum):
    """What a refined Result's colors may do for a tile not estimated yet."""

    CACHE = "cache"  # seg_render: show the tile's last colors, and say it's pending
    ESTIMATE = "estimate"  # seg_colors: estimate it now


def _soft_colors(picture, alpha, image_key, source, cancel=None):
    """The photo with the subject's colors under ``alpha``'s soft pixels, and the tiles
    still pending (ColorsFrom.CACHE leaves them; ESTIMATE solves them, so none).

    A pending tile shows the colors it last showed where it has them, and the photo's
    own otherwise.
    """
    image = np.asarray(picture)
    colors = np.array(image, np.uint8)
    pending = solved = 0
    with _colors_lock:
        # Another photo's last colors are never shown here again.
        for old in [old for old in _colors_shown if old[0] != image_key]:
            del _colors_shown[old]
    for rect in edge_refine.soft_tiles(alpha):
        _stop_if(cancel)
        key = edge_refine.colors_key(image_key, rect, alpha, edge_refine.OVERLAP)
        slot = (image_key, rect)
        with _colors_lock:
            last_key, last = _colors_shown.get(slot, (None, None))
            known = last if key == last_key else _colors_cache.get(key)
            if known is not None and key != last_key:
                _colors_shown[slot] = (key, known)
        if known is None and source is ColorsFrom.ESTIMATE:
            known = edge_refine.estimate_colors(image, alpha, rect, edge_refine.OVERLAP,
                                                _estimate_foreground)
            solved += 1
            with _colors_lock:
                _colors_cache.put(key, known)
                _colors_shown[slot] = (key, known)
        if known is None:
            pending += 1
            if last is None:
                continue
            known = last
        left, top, right, bottom = rect
        window = (slice(top, bottom), slice(left, right))
        here = (alpha[window] > 0) & (alpha[window] < edge_refine.KEPT)
        colors[window][here] = known.data[here]
    return colors, pending, solved


def handle_seg_colors(req, cancel):
    """A refined Result's colors, estimated for every tile not cached yet (CPU), on the
    colors lane: the render after it shows them, and Save waits for it."""
    rid = req.get("id")
    t = time.time()
    global _colors_crops
    if _colors_crops is None:
        _colors_crops = segment_render.Crops()
    recipe = segment_recipe.Recipe.from_json(req["recipe"])
    picture = _colors_source(req["input"])
    if picture.size != (recipe.width, recipe.height):
        raise RenderSizeError(req["input"], picture.size, (recipe.width, recipe.height))
    try:
        alpha = segment_render.render_alpha(recipe, _colors_crops, cancel)
    except segment_render.RenderCanceled:
        out({"type": "seg_canceled", "id": rid})
        return
    _, _, solved = _soft_colors(picture, alpha, _image_key(req["input"]), ColorsFrom.ESTIMATE,
                                cancel)
    out({"type": "seg_colors", "solved": solved, "seconds": round(time.time() - t, 2),
         "id": rid})


# The colors lane's own decoded crops and source (Crops isn't shared across threads).
_colors_crops = None
_colors_sources = {}


def _colors_source(path):
    key = (path, _stamp_or_none(path))
    picture = _colors_sources.get(key)
    if picture is None:
        _colors_sources.clear()
        picture = _colors_sources[key] = _seg_rgb(path)
    return picture


def _image_key(path):
    """Names a source's pixels for the caches: its path and its stamp."""
    return f"{os.path.abspath(path)}\0{_stamp_or_none(path)}"


def _render_result(req, recipe, cancel):
    """Result composited on its background, as a PNG: the preview, and what Save writes.

    "colors" (a refined Result's) puts the subject's colors under the soft edge, from
    the colors seg_colors estimated: a render never estimates them itself, and says
    how many tiles are still pending.
    """
    picture = _render_source(req["input"])
    if picture.size != (recipe.width, recipe.height):
        raise RenderSizeError(req["input"], picture.size, (recipe.width, recipe.height))
    edges = req.get("edges")
    foreground = None
    pending = None
    if req.get("colors"):
        alpha = segment_render.render_alpha(recipe, _render_crops, cancel)
        colors, pending, _ = _soft_colors(picture, alpha, _image_key(req["input"]),
                                          ColorsFrom.CACHE, cancel)
        foreground = Image.fromarray(colors, "RGB")
    elif edges is None:
        # Result's alpha already holds the photo's own (the recipe's source_alpha), once.
        alpha = segment_render.render_alpha(recipe, _render_crops, cancel)
    else:
        # A refined Result (seg_edges's artifact): its coverage, the photo's own alpha
        # multiplied in once, and the subject's colors under the refined edge. A
        # blurred background still comes from the photo itself.
        with Image.open(edges["coverage"]) as coverage:
            alpha = edge_refine.with_source(np.asarray(coverage.convert("L")),
                                            segment_render.source_alpha(recipe, _render_crops))
        with Image.open(edges["colors"]) as colors:
            foreground = colors.convert("RGB")
    options = {**_PNG_OPTIONS[_png_of(req)], "format": "PNG"}
    blur = req.get("blur", background.STRENGTH_DEFAULT)
    bg = req.get("bg", "transparent")
    _write_new(req["output"], lambda stream: seg.composite_extract(
        picture, alpha, bg, stream, blur=blur, png_options=options, foreground=foreground))
    reply = {"type": "seg_rendered", "digest": recipe.digest}
    if pending is not None:
        reply["colors_pending"] = pending
    return reply


# The edges lane's one decoded source, as the render lane's: {(path, its stamp): RGB},
# and its own decoded crops (segment_render.Crops isn't shared across threads).
_edges_sources = {}
_edges_crops = None
# How deep inside a cut a pixel is sure to stay cut, past the cut's own soft edge.
CUT_SEAM = 2


def _edges_source(path):
    key = (path, _stamp_or_none(path))
    picture = _edges_sources.get(key)
    if picture is None:
        _edges_sources.clear()
        picture = _edges_sources[key] = _seg_rgb(path)
    return picture


def _write_png(path, array, mode):
    """A uint8 array as a PNG at `path`, which must not exist yet (an attempt's own)."""
    _write_new(path, lambda stream: stream.write(_png_bytes(array, mode)))


def _png_bytes(array, mode):
    """A uint8 array as a PNG's bytes, as _write_png writes them."""
    stream = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(array), mode).save(stream, format="PNG",
                                                            **_PNG_OPTIONS[Png.FAST])
    return stream.getvalue()


@dataclass(frozen=True)
class _EdgesPlan:
    """What a Segment refine reads before ViTMatte: Result's layers, what the strokes
    decided, and the plan of its whole trimap."""

    # Strings: Segment's modules may be missing (_HAVE_SEG), and this still loads.
    recipe: "segment_recipe.Recipe"
    after: "segment_render.Layers"
    constraints: edge_refine.Constraints
    pieces: list
    planned: edge_refine.Plan
    reach: int  # how far any object's band reaches (edge_refine.reach)
    image_key: str
    model: str


# The edges lane's last plan, under what it read: planning Result's whole trimap takes
# a second or more on a large photo, and a check, then the refine, read the same one.
_edges_plans = {}


def _edges_plan(req, cancel):
    """seg_edges's plan for `req`, the last one again when it read the same inputs.

    In order: Result's coverage with the strokes ("recipe") and before them ("base",
    when the edit has any), the constraints (what a stroke decided, the photo's clear
    pixels, the inside of a cut), the plan of Result's whole trimap. The trimap is
    Result's with the strokes: they are the user's word, so none is put back after.
    """
    global _edges_crops
    if _edges_crops is None:
        _edges_crops = segment_render.Crops()
    crops = _edges_crops
    edge = edgequality.of_request(req)
    model = VITMATTE[edge].name
    image_key = f"{os.path.abspath(req['input'])}\0{_stamp_or_none(req['input'])}"
    read = json.dumps([req["recipe"], req.get("base"), req.get("intent", ()), image_key,
                       model], sort_keys=True)
    known = _edges_plans.get(read)
    if known is not None:
        return known
    recipe = segment_recipe.Recipe.from_json(req["recipe"])
    after = segment_render.render_layers(recipe, crops, cancel)
    before = after
    if req.get("base") is not None:
        before = segment_render.render_layers(segment_recipe.Recipe.from_json(req["base"]),
                                              crops, cancel)
    _stop_if(cancel)
    picture = _edges_source(req["input"])
    if picture.size != (recipe.width, recipe.height):
        raise RenderSizeError(req["input"], picture.size, (recipe.width, recipe.height))
    inside_cuts = (edge_refine.window_count(after.cutters, CUT_SEAM)
                   == (2 * CUT_SEAM + 1) ** 2) & (before.coverage == 0)
    if before is not after:
        # A stroke on a different kept object can reach inside this cut.
        inside_cuts &= after.coverage == 0
    intent = segment_render.result_intent(
        recipe, crops, [segment_recipe.RowIntent.from_json(entry)
                        for entry in req.get("intent", ())])
    constraints = edge_refine.merged(
        edge_refine.stroke_constraints(before.coverage, after.coverage),
        edge_refine.intent_constraints(after.coverage, intent.inside, intent.outside),
        edge_refine.Constraints(cut=inside_cuts),
        edge_refine.Constraints(cut=after.source == 0) if after.source is not None
        else edge_refine.Constraints())
    specks = None
    if intent.footprint is not None:
        specks = edge_refine.Specks(intent.footprint, after.coverage > before.coverage)
    pieces = [edge_refine.Piece(box, hard) for box, hard in after.objects]
    _stop_if(cancel)
    try:
        planned = edge_refine.plan(np.asarray(picture), after.coverage, image_key, model,
                                   _tiles, edge_refine.SEGMENT_BAND, pieces, constraints,
                                   shape=edge_refine.BandShape.WHOLE, cancel=cancel,
                                   specks=specks)
    except edge_refine.RefineCanceled:
        raise _Canceled() from None
    found = _EdgesPlan(recipe, after, constraints, pieces, planned,
                       edge_refine.reach(pieces, edge_refine.SEGMENT_BAND), image_key, model)
    _edges_plans.clear()
    _edges_plans[read] = found
    return found


def handle_seg_edges(req, cancel):
    """Segment's Result refined at Refined or Finest (edge_refine), for the rows asked:
    each row's refined edge, handed back from Result's one solve (segment_handback).

    Result's whole trimap is planned (_edges_plan), then only the tiles along the
    asked rows' zones run. Every row the refine touches gets its edge and its
    key: the asked ones, their parts and their cutters (scope_of). "check" asks
    for the keys alone: it answers before ViTMatte loads.

    It also writes Result's coverage with those rows refined, and the photo with
    the subject's colors under the band, which the renders composite from. The
    photo's own alpha comes last, in seg_render.

    Says each RefinePhase as it starts. A cancel is seen at every step, and
    answered seg_canceled (_dispatch).
    """
    rid = req.get("id")
    t = time.time()
    phases = _Phases(rid, t)
    phases(RefinePhase.PREPARE)
    found = _edges_plan(req, cancel)
    recipe, after, crops = found.recipe, found.after, _edges_crops
    unknown = found.planned.trimap == edge_refine.UNKNOWN
    asked = req.get("scope")
    scope = segment_handback.scope_of(recipe, recipe.result if asked is None else asked)
    zones = segment_handback.zones(recipe, crops, scope, unknown, found.reach)
    _stop_if(cancel)
    keys = segment_handback.row_keys(recipe, crops, found.planned, zones, found.model,
                                     found.image_key)
    if req.get("check"):
        out({"type": "seg_edges_check", "rows": [
            {"id": ident, "key": keys[ident]} for ident in scope],
            "seconds": round(time.time() - t, 2), "id": rid})
        return
    wanted = np.zeros(unknown.shape, bool)
    for zone in zones.values():
        wanted |= zone
    planned = edge_refine.scoped(found.planned, wanted, _tiles)
    exactly = edge_refine.exact(found.planned, planned)
    picture = _edges_source(req["input"])
    if picture.size != (recipe.width, recipe.height):
        raise RenderSizeError(req["input"], picture.size, (recipe.width, recipe.height))

    def progress(done, total, **extra):
        phases(RefinePhase.REFINE, done=done, total=total, **extra)

    def band(written):
        phases(RefinePhase.BAND, band=written)
    edge = edgequality.of_request(req)
    device = Device.CPU if req.get("device") == Device.CPU.value else None
    # The shimmer plays on the side Result keeps at Off, along the rows refined.
    kept = (after.coverage >= edge_refine.HARD) & wanted
    # The coverage's PNG is made beside the colors: it needs only the refined coverage.
    # It is written once the refine ends, so a cancel leaves none. Away from the tiles
    # run, Result keeps its own coverage.
    encoded = []

    def coverage_ready(refined_coverage):
        def encode(halt):
            _stop_if(halt)
            solved = np.where(exactly, refined_coverage, after.coverage)
            return solved, _png_bytes(solved, "L")
        encoded.append(edge_refine.Beside("edges-coverage-png", encode, cancel))
    try:
        # Colors only for a caller that composites this artifact: Segment's rows take
        # their edges, and seg_colors gives their colors on its own.
        estimate = _estimate_foreground if req.get("colors") else None
        refined = _refine(picture, after.coverage, edge, rid, cancel, progress,
                          found.image_key, _tiles, edge_refine.SEGMENT_BAND,
                          estimate, found.pieces, found.constraints, device,
                          _band_writer(req["band"], band, kept), edge_refine.BandShape.WHOLE,
                          phases, coverage_ready, planned=planned)
        _stop_if(cancel)
    except BaseException:
        for beside in encoded:
            beside.stop()
        raise
    coverage, png = encoded[-1].wait()
    rows = []
    if scope:
        tiles = [(left, top, right, bottom) for left, top, right, bottom in planned.tiles]
        region = (min(r[0] for r in tiles), min(r[1] for r in tiles),
                  max(r[2] for r in tiles), max(r[3] for r in tiles)) if tiles else (0, 0, 1, 1)
        # Once refined, these rows show their own edges, alone (segment_edges.shown): their
        # shares are handed back as Result will fill them then.
        shares = segment_handback.hand_back(recipe.alone(scope), crops, region, coverage,
                                            unknown, found.reach)
        edges = segment_handback.edges_of(recipe, crops, shares, scope, exactly)
        _stop_if(cancel)
        for ident in scope:
            entry = {"id": ident, "key": keys[ident]}
            refined_edge = edges.get(ident)
            if refined_edge is not None and req.get("rows") is not None:
                path = f"{req['rows']}.{ident}.alpha"
                _write_new(path, lambda stream, e=refined_edge: stream.write(e.pixels))
                entry.update(alpha=path, box=list(refined_edge.box))
            rows.append(entry)
    if req.get("coverage"):
        _write_new(req["coverage"], lambda stream: stream.write(png))
    if req.get("colors"):
        _write_png(req["colors"], refined.colors, "RGB")
    out({"type": "seg_edges", "coverage": req.get("coverage"), "colors": req.get("colors"),
         "rows": rows,
         "see_through": edge_refine.see_through(after.coverage, coverage, refined.band),
         "solved": refined.solved, "cached": refined.cached,
         "seconds": round(time.time() - t, 2), "id": rid})


def _render_effect(req, recipe, cancel):
    """The hatch of turning ``recipe`` into ``proposed``: one Loss byte a pixel of the box."""
    proposed = segment_recipe.Recipe.from_json(req["proposed"])
    x, y, width, height = (int(v) for v in req.get("box") or (0, 0, recipe.width, recipe.height))
    left, top = max(0, x), max(0, y)
    right = max(left, min(recipe.width, x + width))
    bottom = max(top, min(recipe.height, y + height))
    tile = segment_render.render_effect(recipe, proposed, _render_crops,
                                        (left, top, right, bottom), cancel)
    _write_new(req["output"], lambda stream: stream.write(tile.loss.tobytes()))
    return {"type": "seg_effect", "box": [left, top, right - left, bottom - top],
            "kept_by": list(tile.kept_by),
            "removed": int((tile.loss == Loss.REMOVED.value).sum()),
            "thinned": int((tile.loss == Loss.THINNED.value).sum())}


def _write_new(path, write):
    """Write a render's output at a path no attempt has used; a failure leaves nothing there.

    Opened to be created: a path some attempt already wrote raises FileExistsError.
    """
    with open(path, "xb") as stream:
        try:
            write(stream)
        except BaseException:
            stream.close()
            os.remove(path)
            raise


def handle_unload(req):
    """Release resident models to reclaim memory (RAM/VRAM). Runs on the worker
    thread, so it only fires when no task is in flight — never freeing a model
    out from under a running pass. Scope: "bg", "seg", or "all".

    Replies "unloaded" with the "scope" it freed now, and "deferred": the
    ViTMatte models a running refine holds, released when it ends.
    """
    global _seg
    rid = req.get("id")
    scope = req.get("scope", "all")
    freed = []
    deferred = []
    if scope in ("bg", "all") and (_sessions or _cpu_sessions or _torch_cpu_sessions):
        _drop_bg_sessions()
        freed.append("bg")
    if scope in ("seg", "all") and _seg is not None and _seg["session"] is not None:
        # Only the model: the image and masks stay, so Save still works from
        # the objects the window kept.
        _seg["session"] = None
        freed.append("seg")
    if _matters:
        # Edge quality's ViTMatte serves every page: any page's leave frees it,
        # at once, or when the refine holding it ends (never blocking this lane).
        released, held = _drop_matters()
        if released:
            freed.append("vitmatte")
        if held:
            deferred.append("vitmatte")
            print("unload: ViTMatte "
                  + ", ".join(VITMATTE[quality].size_of.value for quality in held)
                  + " stays loaded until its refine ends", file=sys.stderr, flush=True)
    if freed:
        gc.collect()
    if "seg" in freed:
        # On PyTorch the model's VRAM stays in its cache, out of other apps' reach.
        _torch.release_memory()
    out({"type": "unloaded", "scope": freed, "deferred": deferred, "id": rid})


def _settle_engine():
    """Settle which engine runs BiRefNet and SAM, from the engine settings,
    once at start-up: a change of the setting starts a new worker.

    Settled before "ready", which names it, so the frontend shows that
    engine's VRAM. Skipped layers go to the worker log.

    Returns:
        What to tell the user, for _apply_engine_choice, as an _EngineNotice:
        why PyTorch was asked for but can't run (switched off, or not
        installed), or that adding it failed during install, unless the user
        chose ONNX Runtime themselves. Else None.
    """
    global _engine, _engine_why
    installed, off = torch_birefnet.installed(), torch_birefnet.switched_off()
    usable = installed and not off
    choice = selection.resolve(
        pytorch=selection.PyTorch.USABLE if usable else selection.PyTorch.MISSING)
    # Only a missing PyTorch has an install failure to explain.
    failed_install = None if installed else selection.install_failure()
    # Automatic, not a choice of ONNX Runtime the user made in the setting or BGBG_ENGINE.
    automatic = choice.source in (selection.Source.PROFILE, selection.Source.DEFAULT)
    _engine_why = selection.AUTOMATIC_WHY.get(choice.source)
    if failed_install and automatic:
        _engine_why = _INSTALL_FAILED_WHY
    elif _engine_why is None:
        if choice.engine is selection.Engine.TORCH:
            _engine_why = "it's installed"
        else:
            _engine_why = f"{off} is set" if installed and off else "PyTorch isn't installed"
    for problem in choice.problems:
        sys.stderr.write(f"engine setting ignored: {problem}\n")
    _engine = choice.engine
    if _engine is selection.Engine.TORCH:
        off = torch_birefnet.switched_off()
        if off or not torch_birefnet.installed():
            _engine = selection.Engine.ORT
            if failed_install and not off:
                return _install_failed_notice(failed_install)
            why = f"{off} is set" if off else "this install doesn't have PyTorch"
            return _EngineNotice(f"The PyTorch engine was asked for by {choice.source.value}, "
                                 f"but {why}. Using ONNX Runtime.")
    elif failed_install and automatic:
        return _install_failed_notice(failed_install)
    return None


@dataclass(frozen=True)
class _EngineNotice:
    """What the start-up tells the user about the engine, and the button it asks for.

    A failed PyTorch install also names its reason, and `once`, which tells
    this failure apart from a later one: the window shows each once.
    """

    message: str
    action: Optional[selection.NoticeAction] = None
    reason: Optional[str] = None
    once: Optional[str] = None


# The Engine row's reason on Automatic when adding PyTorch failed: "Automatic:
# ONNX Runtime, because PyTorch's install failed". The notice says why.
_INSTALL_FAILED_WHY = "PyTorch's install failed"


def _install_failed_text(reason):
    """"PyTorch setup failed during install: <reason>", without the reason's own full stop."""
    return f"PyTorch setup failed during install: {reason.rstrip('. ')}"


def _in_release():
    """Whether this worker is Setup's release, which keeps Enable-PyTorch.ps1
    in tools\\ beside the worker: the window's GPU support runs it."""
    release = os.path.dirname(os.path.dirname(os.path.abspath(selection.default_profile_path())))
    return os.path.isfile(os.path.join(release, "tools", "Enable-PyTorch.ps1"))


def _install_failed_notice(reason):
    """What the toast says, with how to retry before the reason, which can be long.

    - A release: the toast's GPU support button retries, without closing
      bg-be-gone, so the text needs no retry of its own.
    - A source install: install.ps1 builds a new worker with PyTorch.
    """
    if _in_release():
        return _EngineNotice(f"PyTorch setup failed during install, so ONNX Runtime runs instead. "
                             f"Why: {reason}", selection.NoticeAction.GPU_SUPPORT, reason,
                             _install_failure_key(reason))
    return _EngineNotice(f"PyTorch setup failed during install, so ONNX Runtime runs instead. "
                         f"Retry: run install.ps1 again. Why: {reason}")


def _install_failure_key(reason):
    """This PyTorch failure, told apart from any other: its reason, and when it was recorded.

    Every try of Enable-PyTorch.ps1 writes the worker's profile anew, so a
    later failure with the same words is still a new one. A profile that
    can't be read is keyed by its reason alone.
    """
    try:
        written = os.stat(selection.default_profile_path()).st_mtime_ns
    except OSError:
        written = 0
    digest = hashlib.sha256(f"{written}:{reason}".encode()).hexdigest()
    return f"pytorch-install:{digest[:16]}"


def _apply_engine_choice(refusal):
    """Act on _settle_engine's choice, after "ready": tell the user why
    PyTorch can't run, or start loading it on its own thread, which BiRefNet
    and SAM jobs wait for.

    Once that start-up is over, an ``engine_started`` reply says how it went,
    so the Engine row can say what runs, without a job having to ask first.
    """
    if refusal:
        _notice(refusal.message, action=refusal.action, reason=refusal.reason,
                once=refusal.once)
    elif _engine is selection.Engine.TORCH:
        _torch.start()

        def report():
            _torch.wait()
            status = _torch.status()
            # "label", not engine_status's "device": a reply's "device" is
            # where a finished job ran, and the window reads it as that.
            out({"type": "engine_started", "engine": _engine.value, "state": status["state"],
                 "reason": status["reason"], "label": status["device"],
                 "failed": status["failed"], "half": status["half"],
                 "half_reason": status["half_reason"]})
        threading.Thread(target=report, name="torch-report", daemon=True).start()


def _torch_status():
    """The PyTorch engine's own state, started now if the settings chose ONNX Runtime."""
    off = torch_birefnet.switched_off()
    if off or not torch_birefnet.installed():
        failed_install = None if off else selection.install_failure()
        if off:
            why = f"{off} is set"
        elif failed_install:
            why = _install_failed_text(failed_install)
        else:
            why = "this install doesn't have PyTorch"
        return {"state": torch_birefnet.EngineState.FAILED.value, "reason": why, "device": None,
                "failed": {}}
    _torch.start()
    _torch.wait()
    return _torch.status()


def handle_engine_status(req):
    """Which engine BiRefNet runs on, once PyTorch's start-up (if any) is over.

    With ``"engine": "torch"``, PyTorch's own state instead, whatever the
    settings chose. The install scripts ask that before they keep PyTorch,
    so a saved choice of ONNX Runtime can't answer for it.
    """
    if req.get("engine") == selection.Engine.TORCH.value:
        out({"type": "engine_status", "engine": selection.Engine.TORCH.value, **_torch_status(),
             "id": req.get("id")})
        return
    status = {"state": "ready", "reason": None, "device": None, "failed": {}}
    if _engine is selection.Engine.TORCH:
        _torch.wait()
        status = _torch.status()
    out({"type": "engine_status", "engine": _engine.value, **status, "id": req.get("id")})


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
_HANDLERS = {
    "single": handle_single,
    "batch": handle_batch,
    "gif": handle_gif,
    "recomposite": handle_recomposite,
    "convert": handle_convert,
    "turn": handle_turn,
    "frames": handle_frames,
    "seg_load": handle_seg_load,
    "seg_everything": handle_seg_everything,
    "seg_refine": handle_seg_refine,
    "seg_split": handle_seg_split,
    "seg_set_objects": handle_seg_set_objects,
    "seg_matte": handle_seg_matte,
    "seg_extract": handle_seg_extract,
    "unload": handle_unload,
    "engine_status": handle_engine_status,
}
_SEG_OPS = {"seg_load", "seg_everything", "seg_refine", "seg_split", "seg_set_objects",
            "seg_matte", "seg_extract", "seg_render", "seg_snap", "seg_edges",
            "seg_colors"}
# The requests the render lane runs, never the worker thread (see _lane_loop).
# Each handler takes its request's own cancel event too.
_RENDER_HANDLERS = {
    "seg_render": handle_seg_render,
}
# The brush lane's: a stroke answers in a fraction of a second, so it never waits for a
# render of the whole photo, or for the worker thread's decode, matte or Find all.
_BRUSH_HANDLERS = {
    "seg_snap": handle_seg_snap,
}
# The edges lane's: Edge quality's refine of Segment's Result takes seconds, so it
# runs beside Result's renders and the worker thread's finds, never in their way;
# its tiles take turns on the GPU with them (GpuQueue).
_EDGES_HANDLERS = {
    "seg_edges": handle_seg_edges,
}
# The colors lane's: a refined Result's colors take seconds on the CPU, so they never
# hold up a render (which shows the last ones meanwhile) nor wait behind a refine.
_COLORS_HANDLERS = {
    "seg_colors": handle_seg_colors,
}
_BG_OPS = {"single", "batch", "gif"}


def _drop_bg_sessions():
    _sessions.clear()
    _cpu_sessions.clear()
    _torch_cpu_sessions.clear()     # its model stays on the CPU (_bg_gpu_faults); it loads again
    _fallback_notified.clear()
    _torch_models.clear()
    _torch.release_memory()


def _engines_on_offer():
    """The engines this worker can run, for the frontend's Engine setting."""
    on_offer = ["ort"]
    if torch_birefnet.installed() and not torch_birefnet.switched_off():
        on_offer.append("torch")
    return on_offer


def _installed_stack():
    """The GPU stack the installed torch was built for, read without importing torch.

    "ready" names it, so the model rows show that stack's VRAM from the start,
    not the higher figures until PyTorch's start-up is over (engine_started).
    """
    build = torch_birefnet.installed_build()
    stacks = {torch_birefnet.TorchBuild.ROCM: modelinfo.TorchStack.ROCM,
              torch_birefnet.TorchBuild.CUDA: modelinfo.TorchStack.CUDA}
    return stacks.get(build, modelinfo.TorchStack.UNKNOWN)


def _ready():
    out({"type": "ready",
         "engines": _engines_on_offer(),
         "engine": _engine.value,          # what runs BiRefNet and SAM, settled at start-up
         "engine_why": _engine_why,        # why, in a few words, for Automatic
         "torch_stack": _installed_stack().value,
         # Resolved here, after plat.prepare_process() may have moved it, so the
         # frontend's Engine row reads and writes the file this worker reads.
         "settings": selection.default_settings_path(),
         "models": list(ort_engine.sessions_names) if ort_engine.HAVE_REMBG else [],
         "providers": ort_engine.provider_names(),
         "bgremove": ort_engine.HAVE_REMBG,
         "seg": _HAVE_SEG,
         "seg_models": ([{"rung": r, "label": seg.MODELS[r]["label"],
                          "vram": seg.MODELS[r]["vram_gate"]}
                         for r in seg.LADDER] if _HAVE_SEG else []),
         # Edge quality's Refined and Finest: why they can't run here (null when
         # they can), and the stops whose weights are already downloaded.
         "vitmatte": {"unavailable": torch_vitmatte.unavailable(),
                      "downloaded": [q.value for q in VITMATTE
                                     if torch_vitmatte.downloaded(q)]}})


def _dispatch(req, handler=None):
    """Run a request with its handler (_HANDLERS's, unless ``handler`` is given),
    and turn what it raises into the window's reply."""
    op = req.get("op")
    rid = req.get("id")
    try:
        if op == "models":
            _ready()
            return
        if op in _BG_OPS and not ort_engine.HAVE_REMBG:
            out({"type": "error", "message":
                 "Background removal is not installed in this build.", "id": rid})
            return
        if op in _SEG_OPS and not _HAVE_SEG:
            out({"type": "error", "message":
                 "Segmentation is not installed in this build.", "id": rid})
            return
        handler = handler or _HANDLERS.get(op)
        if handler and op in _GPU_OPS:
            # One GPU job at a time across lanes: a refine's tiles wait for this one.
            with _gpu.held(_GPU_OPS[op]):
                handler(req)
        elif handler:
            handler(req)
    except EdgeAskCpuError as e:
        print(f"request {op} (id {rid}) stopped: {e}", file=sys.stderr, flush=True)
        out({"type": "edge_ask_cpu", "quality": e.quality.value, "reason": e.reason,
             "seconds": e.seconds, "message": e.user_message, "id": rid})
    except _CANCELS:
        # A cancel that stopped a model download (see _download_reporter), a refine at
        # any step, or the drawing of Result's layers it starts with.
        if op in _SEG_OPS:
            out({"type": "seg_canceled", "id": rid})
        else:
            out({"type": "canceled", "scope": op, "id": rid})
    except Exception as e:  # noqa: BLE001
        # stderr is the frontend's log file: the traceback is what a bug
        # report needs, the window gets the plain version.
        print(f"request {op} (id {rid}) failed:", file=sys.stderr)
        traceback.print_exc()
        sys.stderr.flush()
        out({"type": "error", "message": describe_error(e, req), "id": rid})


class CancelOutcome(enum.Enum):
    """What a cancel found when it arrived."""

    STOPPING = "stopping"        # the request was running: its event is set
    SKIPPED = "skipped"          # still queued: it is skipped when it comes up
    DROPPED = "dropped"          # neither: it already ended, or never came


class _Cancels:
    """Which requests a cancel has reached, by request id.

    The stdin thread hands requests and cancels in as they arrive; each lane
    (the worker thread, the render lane) runs one request at a time. A cancel
    for a running request sets that request's own event, and no other lane's.
    One for a request still queued is kept, and the request is skipped when
    it comes up. Any other cancel is dropped: request ids only grow, so one
    kept for an ended request would stay for good.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._running = {}          # request id -> its Event, one a lane at most
        self._waiting = set()       # ids queued and not yet started
        self._skipped = set()       # ids cancelled before they started

    def queue(self, rid):
        """`rid` is queued: a cancel for it is kept until it comes up."""
        with self._lock:
            self._waiting.add(rid)

    def start(self, rid):
        """Begin request `rid`: its cancel Event, or None if it was cancelled
        while queued and must be skipped."""
        with self._lock:
            self._waiting.discard(rid)
            if rid in self._skipped:
                self._skipped.discard(rid)
                return None
            event = threading.Event()
            self._running[rid] = event
            return event

    def finish(self, rid):
        with self._lock:
            self._running.pop(rid, None)

    def cancel(self, rid):
        with self._lock:
            if rid in self._running:
                self._running[rid].set()
                return CancelOutcome.STOPPING
            if rid in self._waiting:
                self._skipped.add(rid)
                return CancelOutcome.SKIPPED
            return CancelOutcome.DROPPED

    def cancel_all(self):
        """The worker is exiting: stop the running requests, skip the queued ones."""
        with self._lock:
            for event in self._running.values():
                event.set()
            self._skipped |= self._waiting


_cancels = _Cancels()


def _skipped(req):
    """Say a request cancelled while queued ended without running."""
    rid = req.get("id")
    if req.get("op") in _SEG_OPS:
        out({"type": "seg_canceled", "id": rid})
    else:
        out({"type": "canceled", "scope": req.get("op"), "id": rid})


def _worker_loop(q):
    global _cancel
    while True:
        req = q.get()
        if req is None:
            return
        rid = req.get("id")
        event = _cancels.start(rid)
        if event is None:
            # Cancelled while queued: it ends here, and says so.
            _skipped(req)
            continue
        # Handlers check the module's _cancel; for this request it is its own.
        _cancel = event
        try:
            _dispatch(req)
        finally:
            _cancels.finish(rid)


def _lane_loop(q, handlers):
    """A lane beside the worker thread: its requests (render's or brush's), one at a time.

    Its handler gets its request's own cancel event. It never sets or reads
    _cancel, which belongs to the worker thread's request: a preview's cancel
    must not stop a Find all.
    """
    while True:
        req = q.get()
        if req is None:
            return
        rid = req.get("id")
        event = _cancels.start(rid)
        if event is None:
            _skipped(req)
            continue
        try:
            _dispatch(req, functools.partial(handlers[req.get("op")], cancel=event))
        finally:
            _cancels.finish(rid)


def main():
    _claim_stdout()        # a stand-in that imports this module, then runs main
    refusal = _settle_engine()
    _ready()
    _apply_engine_choice(refusal)
    q = queue.Queue()
    worker_thread = threading.Thread(target=_worker_loop, args=(q,), daemon=True)
    worker_thread.start()
    render_q = queue.Queue()
    render_thread = threading.Thread(target=_lane_loop, args=(render_q, _RENDER_HANDLERS),
                                     name="render", daemon=True)
    render_thread.start()
    brush_q = queue.Queue()
    brush_thread = threading.Thread(target=_lane_loop, args=(brush_q, _BRUSH_HANDLERS),
                                    name="brush", daemon=True)
    brush_thread.start()
    edges_q = queue.Queue()
    edges_thread = threading.Thread(target=_lane_loop, args=(edges_q, _EDGES_HANDLERS),
                                    name="edges", daemon=True)
    edges_thread.start()
    colors_q = queue.Queue()
    colors_thread = threading.Thread(target=_lane_loop, args=(colors_q, _COLORS_HANDLERS),
                                     name="colors", daemon=True)
    colors_thread.start()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            sys.stderr.write("a line that isn't JSON is ignored: %.200r\n" % line)
            continue
        op = req.get("op")
        if op == "shutdown":
            break
        # Cancel is handled on the stdin thread so it can interrupt a running
        # task (segmentation checks _cancel between grid points; gif between
        # frames). It names the request it is for; "seg_cancel" is kept for
        # back-compat.
        if op in ("cancel", "seg_cancel"):
            if req.get("id") is None:
                sys.stderr.write("a cancel that names no request is ignored\n")
            elif _cancels.cancel(req["id"]) is CancelOutcome.DROPPED:
                sys.stderr.write(f"cancel for request {req['id']} dropped: "
                                 "it isn't queued or running\n")
            continue
        _cancels.queue(req.get("id"))
        lane = (render_q if op in _RENDER_HANDLERS else brush_q if op in _BRUSH_HANDLERS
                else edges_q if op in _EDGES_HANDLERS
                else colors_q if op in _COLORS_HANDLERS else q)
        lane.put(req)
    _exit_cleanly(q, worker_thread, ((render_q, render_thread), (brush_q, brush_thread),
                                     (edges_q, edges_thread), (colors_q, colors_thread)))


# How long an exit gives the worker thread to end its request once no write is
# in progress: enough to send its last replies, not to finish a model's image.
_EXIT_JOIN_S = 1.0


def _exit_cleanly(q, worker_thread, lanes):
    """Stop the worker thread and the lanes (each a queue and its thread), let a
    result being written get its name, say so in an "exiting" reply, and end
    the process.

    The frontend waits for that reply before it stops waiting for the exit.
    """
    _cancels.cancel_all()
    q.put(None)                            # the thread's loop ends after its request
    for lane_q, _thread in lanes:
        lane_q.put(None)                   # a render stops at its next band
    part = _wait_for_write()
    worker_thread.join(_EXIT_JOIN_S)
    for _q, thread in lanes:
        thread.join(_EXIT_JOIN_S)
    out({"type": "exiting", "part_left": part is Part.LEFT})
    if not (worker_thread.is_alive() or any(thread.is_alive() for _q, thread in lanes)):
        return
    # TRICK: os._exit skips the interpreter's finalization. That flushes stdout,
    # which the still-running worker thread (a model can't be stopped midway)
    # may hold the lock of; it then aborts: "could not acquire lock for
    # <stdout> at interpreter shutdown, possibly due to daemon threads". No
    # write is left to finish: _writing is held, or its part was deleted.
    sys.stderr.flush()
    os._exit(0)


def _wait_for_write():
    """Wait for a batch result being written to get its name, and keep the
    worker thread from starting another. Past _EXIT_WRITE_WAIT_S, delete its
    part file instead, where the system allows it."""
    if _writing.acquire(timeout=_EXIT_WRITE_WAIT_S):
        return Part.GONE
    part = _part_in_progress
    if part is None:
        return Part.GONE
    left = _remove_part(part)
    if left is Part.LEFT:
        sys.stderr.write("exit: a batch result was still being written after %.1f s, "
                         "and its part file %s stays\n" % (_EXIT_WRITE_WAIT_S, part))
    return left


if __name__ == "__main__":
    main()
