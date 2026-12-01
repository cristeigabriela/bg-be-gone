"""What each model is and what it costs: name, family, purpose, download, VRAM.

The model pickers show these, so a model's cost is clear before it's picked,
and a row on Auto can say what Auto chose. The frontend reads this module,
and segmentation.py sets Segment's Auto VRAM gates from the same SAM peaks.

Download sizes are the files' real sizes: rembg's release assets, SAM 2.1's
zips, MobileSAM's two ONNX files, and BiRefNet's (ToonOut's among them),
SAM 2.1's and MobileSAM's PyTorch checkpoints.

VRAM is measured, never estimated, as the peak GPU memory of the worker's own
process (Windows' "GPU Process Memory" counters, every 50 ms) through the real
worker: load, then a cutout or a Segment-everything pass on a 1600x1598 photo.
Measured on an RX 6750 XT (12 GB): ONNX Runtime on DirectML, PyTorch on ROCm.
A model with no measurement shows "VRAM unknown".

PyTorch has two figures. ROCm's is measured with expandable segments and
Segment everything's grid in batches of 16. CUDA was never measured, so it
keeps the higher figures ROCm had before both: they are safe, if pessimistic.
On ROCm, BiRefNet has one figure per Precision, fp16 and fp32.

ROCm's are measured with MIOpen's kernel cache warm, as it is from an
install's second run on. The very first run searches kernels and peaks
higher: 5,291 MiB for BiRefNet General, against 4,105 after.

Standard library only, so the frontend and the worker can both import it.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

from engines import HalfPrecision, Precision
from engines.describe import TORCH_AMD, TORCH_NVIDIA
from engines.selection import Engine

MIB = 1 << 20


class Family(enum.Enum):
    """The section a model is listed under in its picker."""

    BIREFNET = "BiRefNet"
    ISNET = "ISNet"
    U2NET = "U²-Net"
    SAM2 = "SAM 2.1"
    MOBILESAM = "MobileSAM"


class Measured(enum.Enum):
    """A VRAM measurement that came out as something other than a peak."""

    # The GPU computed NaN, so the worker runs the model on the CPU instead.
    RUNS_ON_CPU = "runs on the CPU here"


class TorchStack(enum.Enum):
    """The GPU stack under PyTorch, which says which of its VRAM figures apply."""

    ROCM = "rocm"  # AMD's, measured with expandable segments and grid batch 16
    CUDA = "cuda"  # NVIDIA's, never measured: the higher figures from before both
    UNKNOWN = "unknown"  # no PyTorch, or its build doesn't say: the higher figures, to be safe


def torch_stack(label: str | None) -> TorchStack:
    """The stack under PyTorch's device, from the label the worker names it by."""
    if label is None:
        return TorchStack.UNKNOWN
    return {TORCH_AMD: TorchStack.ROCM, TORCH_NVIDIA: TorchStack.CUDA}.get(
        label, TorchStack.UNKNOWN
    )


@dataclass(frozen=True)
class ModelInfo:
    """One model, as the pickers describe it."""

    key: str  # rembg's session name, or Segment's rung
    name: str  # full name, for the open picker
    short: str  # the row's value, short enough for the sidebar
    family: Family
    purpose: str  # a few words on when to pick it
    download: dict = field(default_factory=dict)  # Engine -> bytes to download
    vram: dict = field(default_factory=dict)  # Engine -> peak MiB or Measured
    # PyTorch's peaks on ROCm, where they were measured again (TorchStack):
    # Precision -> MiB. Where one is missing, vram's PyTorch figure applies.
    vram_rocm: dict = field(default_factory=dict)
    # Engine -> bytes of the file its fp16 runs from, where that is another
    # file than its fp32's. None so far: PyTorch runs both from one checkpoint.
    half_file: dict = field(default_factory=dict)

    def engine_for(self, engine: Engine) -> Engine:
        """The engine that runs this model when `engine` is asked for.

        PyTorch runs BiRefNet and SAM; every other model stays on ONNX Runtime.
        """
        return engine if engine in self.download else Engine.ORT

    def download_bytes(self, engine: Engine) -> int | None:
        return self.download.get(self.engine_for(engine))

    def vram_mib(
        self,
        engine: Engine,
        stack: TorchStack = TorchStack.UNKNOWN,
        precision: Precision = Precision.FULL,
    ) -> int | Measured | None:
        """The peak VRAM on the engine that runs it; for PyTorch, on `stack` in `precision`."""
        runs = self.engine_for(engine)
        if runs is Engine.TORCH and stack is TorchStack.ROCM and precision in self.vram_rocm:
            return self.vram_rocm[precision]
        return self.vram.get(runs)


@dataclass(frozen=True)
class SwitchCost:
    """What switching a model's precision costs on disk, where it needs another file."""

    fetch: int  # bytes of the other file, downloaded or converted once
    kept: int  # bytes of both files, which both stay


def precision_switch_cost(info: ModelInfo, engine: Engine) -> SwitchCost | None:
    """The disk a precision switch costs `info` on `engine`; None when one file serves both."""
    half = info.half_file.get(info.engine_for(engine))
    full = info.download_bytes(engine)
    if half is None or full is None:
        return None
    return SwitchCost(fetch=half, kept=half + full)


def switch_warning(cost: SwitchCost) -> str:
    """The Full precision row's warning when switching needs another file."""
    return "switching gets another copy of the model once (%s), and keeps both (%s on disk)" % (
        size_text(cost.fetch),
        size_text(cost.kept),
    )


def precision_row_subtitle(
    asked: Precision, half: HalfPrecision, engine: Engine, cost: SwitchCost | None
) -> str:
    """The Advanced "Full precision" row's subtitle: what BiRefNet runs in, and why.

    Args:
        asked: what the row asks for: FULL when it's on.
        half: whether fp16 holds up on this worker's GPU.
        engine: the engine that runs the model picked.
        cost: what switching costs on disk, where it needs another file.
    """
    if engine is not Engine.TORCH:
        text = "Applies when PyTorch runs BiRefNet"
    elif asked is Precision.FULL:
        text = "On: BiRefNet runs in full precision, in about twice the VRAM"
    elif half is HalfPrecision.UNUSABLE:
        text = (
            "Half precision broke on this GPU, so BiRefNet runs in full precision "
            "until bg-be-gone restarts"
        )
    else:
        text = "Off: BiRefNet runs in half precision, in about half the VRAM"
    return "%s; %s" % (text, switch_warning(cost)) if cost else text


def _birefnet(key, name, short, purpose, onnx, pth, vram_ort, vram_torch, rocm_half, rocm_full):
    return ModelInfo(
        key,
        name,
        short,
        Family.BIREFNET,
        purpose,
        download={Engine.ORT: onnx, Engine.TORCH: pth},
        vram={Engine.ORT: vram_ort, Engine.TORCH: vram_torch},
        vram_rocm={Precision.HALF: rocm_half, Precision.FULL: rocm_full},
    )


def _ort(key, name, short, family, purpose, onnx, vram):
    return ModelInfo(
        key, name, short, family, purpose, download={Engine.ORT: onnx}, vram={Engine.ORT: vram}
    )


# The two sizes every full-size BiRefNet shares: rembg's ONNX export, and the
# PyTorch checkpoint (ZhengPeng7/BiRefNet release v1) the PyTorch engine loads.
_BIREFNET_ONNX = 972_666_916
_BIREFNET_PTH = 885_082_437
# Their VRAM, in MiB. On DirectML a full BiRefNet filled the free VRAM (about
# 10 GB) and spilled 6.2 GB more into shared system memory, so its figure is
# the two together: what it asks for, more than a 12 GB card has.
_BIREFNET_ORT_MIB = 10_275 + 6_354
# PyTorch's: on CUDA (and where the stack isn't known), and on ROCm in fp16 and in
# fp32 (see TorchStack).
_BIREFNET_TORCH_MIB = 5_326
_BIREFNET_ROCM_HALF_MIB = 2_239
_BIREFNET_ROCM_FULL_MIB = 4_105
_BIREFNET_ROCM = (_BIREFNET_ROCM_HALF_MIB, _BIREFNET_ROCM_FULL_MIB)

TOONOUT = "toonout"
ISNET_ANIME = "isnet-anime"
# ToonOut: BiRefNet General's net (swin_v1_l) fine-tuned on anime, MIT. Its
# checkpoint is on Hugging Face (joelseytre/toonout); it has no ONNX export.
_TOONOUT_PTH = 885_046_394
# Its peaks in MiB, measured as above: fp32 on PyTorch's default allocator
# (the figure where the stack isn't known, as General's), then ROCm's with
# expandable segments. The same runs gave General's figures within 25 MiB.
_TOONOUT_TORCH_MIB = 5_329
_TOONOUT_ROCM_HALF_MIB = 2_227
_TOONOUT_ROCM_FULL_MIB = 4_105

# Background removal, in picker order: model key (rembg's session name, but
# for ToonOut) -> what it is.
BG_MODELS = {
    m.key: m
    for m in [
        _birefnet(
            "birefnet-general",
            "BiRefNet General",
            "BiRefNet",
            "best all-round",
            _BIREFNET_ONNX,
            _BIREFNET_PTH,
            _BIREFNET_ORT_MIB,
            _BIREFNET_TORCH_MIB,
            *_BIREFNET_ROCM,
        ),
        _birefnet(
            "birefnet-general-lite",
            "BiRefNet General Lite",
            "BiRefNet Lite",
            "faster and lighter than General",
            224_005_088,
            177_791_685,
            10_158 + 5_369,
            3_642,
            1_211,
            2_055,
        ),  # spills on DirectML too
        _birefnet(
            "birefnet-massive",
            "BiRefNet Massive",
            "BiRefNet Massive",
            "General, trained on more data",
            _BIREFNET_ONNX,
            _BIREFNET_PTH,
            _BIREFNET_ORT_MIB,
            _BIREFNET_TORCH_MIB,
            *_BIREFNET_ROCM,
        ),
        _birefnet(
            "birefnet-portrait",
            "BiRefNet Portrait",
            "BiRefNet Portrait",
            "people and portraits",
            _BIREFNET_ONNX,
            _BIREFNET_PTH,
            _BIREFNET_ORT_MIB,
            _BIREFNET_TORCH_MIB,
            *_BIREFNET_ROCM,
        ),
        _birefnet(
            "birefnet-hrsod",
            "BiRefNet HRSOD",
            "BiRefNet HRSOD",
            "high-resolution photos",
            _BIREFNET_ONNX,
            _BIREFNET_PTH,
            _BIREFNET_ORT_MIB,
            _BIREFNET_TORCH_MIB,
            *_BIREFNET_ROCM,
        ),
        _birefnet(
            "birefnet-dis",
            "BiRefNet DIS",
            "BiRefNet DIS",
            "fine detail, like hair and wires",
            _BIREFNET_ONNX,
            _BIREFNET_PTH,
            _BIREFNET_ORT_MIB,
            _BIREFNET_TORCH_MIB,
            *_BIREFNET_ROCM,
        ),
        ModelInfo(
            TOONOUT,
            "ToonOut",
            "ToonOut",
            Family.BIREFNET,
            "anime and illustrations, on PyTorch",
            download={Engine.TORCH: _TOONOUT_PTH},
            vram={Engine.TORCH: _TOONOUT_TORCH_MIB},
            vram_rocm={
                Precision.HALF: _TOONOUT_ROCM_HALF_MIB,
                Precision.FULL: _TOONOUT_ROCM_FULL_MIB,
            },
        ),
        _ort(
            "isnet-general-use",
            "ISNet General",
            "ISNet",
            Family.ISNET,
            "older all-round model",
            178_648_008,
            747,
        ),
        _ort(
            "isnet-anime",
            "ISNet Anime",
            "ISNet Anime",
            Family.ISNET,
            "anime and illustrations",
            176_069_933,
            709,
        ),
        _ort("u2net", "U²-Net", "U²-Net", Family.U2NET, "fast, rough edges", 175_997_641, 454),
        _ort(
            "u2net_human_seg",
            "U²-Net Human",
            "U²-Net Human",
            Family.U2NET,
            "fast, people only",
            175_997_641,
            454,
        ),
        _ort(
            "silueta",
            "Silueta",
            "Silueta",
            Family.U2NET,
            "U²-Net shrunk to a quarter of the size",
            44_173_029,
            332,
        ),
    ]
}

# Models only PyTorch runs -> the model ONNX Runtime runs in their place:
# where PyTorch can't run ToonOut, the anime Subject's ISNet Anime.
ONNX_STAND_INS = {TOONOUT: ISNET_ANIME}

# The Custom model picker's models, in its order: those ONNX Runtime runs too.
# A PyTorch-only one is the Subject's to pick (options.subject_model), which
# names its stand-in when that runs instead.
PICKER_MODELS = {k: m for k, m in BG_MODELS.items() if k not in ONNX_STAND_INS}

# rembg models the picker leaves out, each with why. The worker lists every
# rembg model, so a new rembg release that adds one fails the tests until it
# lands here or in BG_MODELS.
NOT_OFFERED = {
    "u2netp": "a 4 MB test-size U²-Net; Silueta is the small pick",
    "u2net_cloth_seg": "splits clothing into parts, not a background cutout",
    "birefnet-cod": "finds camouflaged objects, not a background cutout",
    "bria-rmbg": "licensed for non-commercial use only",
    "sam": "needs clicked prompts; Segment runs SAM 2.1 instead",
    "u2net_custom": "needs a model file of your own",
    "dis_custom": "needs a model file of your own",
    "ben_custom": "needs a model file of your own",
    # From rembg 2.0.88.
    "atlascloud": "sends the photo to Atlas Cloud's API, with an API key; the app stays local",
    "withoutbg": "sends the photo to withoutBG's API, with an API key; the app stays local",
    "birefnet-general-fp16": "BiRefNet General converted to fp16 on first use, not measured",
    "birefnet-dynamic": "BiRefNet for any input size, not measured",
}


def _sam(key, name, family, purpose, onnx, pt, vram_ort, vram_torch, vram_rocm):
    return ModelInfo(
        key,
        name,
        name,
        family,
        purpose,
        download={Engine.ORT: onnx, Engine.TORCH: pt},
        vram={Engine.ORT: vram_ort, Engine.TORCH: vram_torch},
        vram_rocm={Precision.FULL: vram_rocm},
    )  # SAM runs in fp32 only


# Segment's models, best first: rung -> what it is. On ONNX Runtime the
# download is the zip (SAM 2.1) or the two ONNX files (MobileSAM); on
# PyTorch, Meta's or MobileSAM's checkpoint.
#
# PyTorch's VRAM is the peak of the app's own SamSession in fp32, on the cat
# and dog photos: load, encode, prompts, then Segment everything. Two figures:
# CUDA's, with the grid in batches of 64 and PyTorch's default allocator, and
# ROCm's, in batches of 16 with expandable segments. With less free, the grid
# goes in smaller batches still (engines/torch_sam.py).
SEG_MODELS = {
    m.key: m
    for m in [
        _sam(
            "large",
            "SAM 2.1 Large",
            Family.SAM2,
            "most precise, slowest",
            805_244_997,
            898_083_611,
            3_041,
            5_184,
            2_571,
        ),
        _sam(
            "base_plus",
            "SAM 2.1 Base+",
            Family.SAM2,
            "precise, a little lighter than Large",
            271_998_747,
            323_606_802,
            2_591,
            4_601,
            1_987,
        ),
        _sam(
            "small",
            "SAM 2.1 Small",
            Family.SAM2,
            "balanced",
            142_896_844,
            184_416_285,
            2_392,
            4_632,
            1_284,
        ),
        _sam(
            "tiny",
            "SAM 2.1 Tiny",
            Family.SAM2,
            "fast, for smaller GPUs",
            116_507_723,
            156_008_466,
            2_347,
            4_354,
            1_263,
        ),
        _sam(
            "mobile",
            "MobileSAM",
            Family.MOBILESAM,
            "fastest, fine on the CPU",
            28_157_093 + 16_501_323,
            40_728_226,
            Measured.RUNS_ON_CPU,  # its encoder computes NaN on DirectML
            4_258,
            923,
        ),
    ]
}


def by_family(models: dict) -> list:
    """``[(Family, [key, ...]), ...]``: runs of one family, in the table's order."""
    sections = []
    for info in models.values():
        if not sections or sections[-1][0] is not info.family:
            sections.append((info.family, []))
        sections[-1][1].append(info.key)
    return sections


class Pick(enum.Enum):
    """How a row's model came to be the one in use.

    The first three values are the worker's ``seg_ready`` modes.
    """

    AUTO = "auto"  # Auto chose it
    MANUAL = "manual"  # picked by name in the row itself
    FALLBACK = "fallback"  # what ran after the first choice failed
    PRESET = "preset"  # a friendly preset (Subject) that maps to a model


class Device(enum.Enum):
    """Where a loaded model runs, as the worker reports it."""

    GPU = "gpu"
    CPU = "cpu"
    # Moved there by a GPU fault, until the worker restarts: no VRAM figure applies.
    CPU_SINCE_GPU_FAILED = "cpu since the gpu failed"


def size_text(n_bytes: int) -> str:
    """A download size the way Windows and GNOME Files show it: 928 MB, 1.2 GB."""
    mib = n_bytes / MIB
    if mib >= 1024:
        return "%.1f GB" % (mib / 1024)
    if mib >= 10:
        return "%d MB" % round(mib)
    return "%.1f MB" % mib


def vram_text(mib: int | Measured | None) -> str:
    if mib is None:
        return "VRAM unknown"
    if isinstance(mib, Measured):
        return mib.value
    if mib >= 1024:
        return "~%.1f GB VRAM" % (mib / 1024)
    return "~%d MB VRAM" % mib


def free_text(free_mib: int) -> str:
    """Free VRAM, as Auto's reason: "11.2 GB free"."""
    return "%.1f GB free" % (free_mib / 1024)


def entry_subtitle(
    info: ModelInfo,
    engine: Engine,
    stack: TorchStack = TorchStack.UNKNOWN,
    precision: Precision = Precision.FULL,
) -> str:
    """The second line of a model in an open picker: cost, then purpose."""
    parts = []
    size = info.download_bytes(engine)
    if size:
        parts.append(size_text(size) + " download")
    parts.append(vram_text(info.vram_mib(engine, stack, precision)))
    parts.append(info.purpose)
    return " · ".join(parts)


def row_subtitle(
    pick: Pick,
    info: ModelInfo | None,
    engine: Engine,
    why: str | None = None,
    name: str | None = None,
    device: Device = Device.GPU,
    stack: TorchStack = TorchStack.UNKNOWN,
    precision: Precision = Precision.FULL,
) -> str:
    """A model row's subtitle: what is in use and what it costs.

    Every model row renders through this, so a row on Auto always names its
    pick. The Engine row and Segment's live VRAM probe feed it too.

    Args:
        pick: how the model was chosen.
        info: the model, or None for one this module doesn't know.
        engine: the engine the app asked for; ``info`` says which one runs it.
        why: a few words on Auto's or the fallback's reason, e.g. "11.2 GB free".
        name: the model's name when ``info`` is None.
        device: where the model runs; on the CPU its VRAM doesn't apply.
        stack: the GPU stack under PyTorch, whose figure the row shows.
        precision: what BiRefNet runs in, or will: the worker's word once it ran.

    Returns:
        e.g. "Auto · SAM 2.1 Base+ · ~6.1 GB VRAM (11.2 GB free)" or
        "928 MB download · ~3.1 GB VRAM".
    """
    label = info.name if info else (name or "unknown model")
    vram = _vram_part(info, engine, device, stack, precision)
    if device is Device.CPU_SINCE_GPU_FAILED:
        why = None  # Auto's free VRAM: nothing on the row may still speak of the GPU
    size = info.download_bytes(engine) if info else None
    if pick is Pick.MANUAL:
        parts = [size_text(size) + " download"] if size else []
        parts.append(vram)
    elif pick is Pick.PRESET:
        parts = [label] + ([size_text(size)] if size else []) + [vram]
    else:
        lead = "Auto" if pick is Pick.AUTO else "Fallback"
        parts = [lead, label, vram]
    text = " · ".join(parts)
    return "%s (%s)" % (text, why) if why else text


def _vram_part(
    info: ModelInfo | None, engine: Engine, device: Device, stack: TorchStack, precision: Precision
) -> str:
    """The VRAM a row names, the same in every row: "on the CPU" when it runs there."""
    if device is Device.CPU:
        return "on the CPU"
    if device is Device.CPU_SINCE_GPU_FAILED:
        return "on the CPU, since the GPU failed"
    return vram_text(info.vram_mib(engine, stack, precision) if info else None)
