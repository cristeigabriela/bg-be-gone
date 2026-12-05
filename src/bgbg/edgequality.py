"""Edge quality: how a cut-out's edge is made, from the model's own to ViTMatte's.

One setting for Single, Batch and Segment: four levels, on the Edges button. It
lasts while the window runs and starts at Off every launch: nothing heavy
is ever armed before the user picks it. The window sends it in every request
that cuts something out, as "edge"; the worker reads it with
``of_request``, which also reads the "alpha" boolean older windows sent.

Standard library only: the window and the worker both import it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from bytesize import size_text


class EdgeQuality(Enum):
    """Edge quality's levels, from the cheapest to the finest."""

    # The model's own edge: BiRefNet's soft mask, or SAM's.
    OFF = "off"
    # Closed-form alpha matting (pymatting), in a band around the edge.
    SOFT = "soft"
    # ViTMatte Small on the edge's band.
    REFINED = "refined"
    # ViTMatte Base on the edge's band.
    FINEST = "finest"

    @property
    def label(self) -> str:
        return _LABELS[self]

    @property
    def index(self) -> int:
        """Where the level sits in STOPS, from 0."""
        return STOPS.index(self)

    @property
    def runs_vitmatte(self) -> bool:
        """Whether the stop runs ViTMatte: a model to download once, and run on release."""
        return self in (EdgeQuality.REFINED, EdgeQuality.FINEST)


STOPS = tuple(EdgeQuality)
"""The levels, as the Edges popover lists them, top to bottom."""

_LABELS = {
    EdgeQuality.OFF: "Off",
    EdgeQuality.SOFT: "Soft",
    EdgeQuality.REFINED: "Refined",
    EdgeQuality.FINEST: "Finest",
}

EDGE_KEY = "edge"
"""A request's key for its EdgeQuality's value."""

LEGACY_ALPHA_KEY = "alpha"
"""The boolean older windows sent for Alpha matting, now the Soft stop."""


class Size(Enum):
    """ViTMatte's two shapes (vitmatte.SMALL, vitmatte.BASE), as the window names them."""

    SMALL = "Small"
    BASE = "Base"


@dataclass(frozen=True)
class Weights:
    """One ViTMatte checkpoint on the Hugging Face Hub, pinned to a revision."""

    repo: str
    revision: str
    file: str
    sha256: str
    size: int  # bytes, the download the first use says it costs
    size_of: Size  # the network's shape
    # What its stop's subtitle says about the weights' terms, when they limit their use.
    terms: str | None = None

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.file}"

    @property
    def name(self) -> str:
        """What it's called in the models folder: its repo's name, and the file's own ending."""
        return f"{self.repo.rsplit('/', 1)[-1]}{self.file[self.file.index('.') :]}"


# hustvl's ViTMatte, as converted for transformers: one line per stop to swap.
# Refined is Small trained on Distinctions-646, the least encumbered, and it
# keeps drawn line art crisp where Composition-1k ghosts it. Finest is Base
# trained on Composition-1k: Adobe's dataset (Xu et al., CVPR 2017) is for
# non-commercial research, and Base's MAE backbone is CC BY-NC (NOTICE).
VITMATTE = {
    EdgeQuality.REFINED: Weights(
        "hustvl/vitmatte-small-distinctions-646",
        "6a0e75d7214b01f4d1163ede0f15b23afbbd480b",
        "model.safetensors",
        "7bbe217ec9d6945679b6191ccd071006a3975675326312df1ecb5518488049a8",
        103_294_572,
        Size.SMALL,
    ),
    EdgeQuality.FINEST: Weights(
        "hustvl/vitmatte-base-composition-1k",
        "bf486d01a7d9e3dbcc8400f7942835caf0eaf76e",
        "pytorch_model.bin",
        "b2521bcc4b719fb24611c39605b6642162fd7502e69b3cc846506ca921757b41",
        386_836_309,
        Size.BASE,
        "non-commercial weights",
    ),
}


class Runs(Enum):
    """Where ViTMatte runs in this worker, as far as the window knows."""

    GPU = "gpu"
    CPU = "cpu"
    # Not loaded yet, and PyTorch's start-up didn't say: it runs on the GPU if PyTorch has one.
    UNKNOWN = "unknown"


class Kernels(Enum):
    """Whether a refine's first GPU tiles also compile the GPU's kernels: 10-14 s, once
    (MIOpen keeps them). The worker's progress says so in its "warming" field."""

    READY = "ready"
    COMPILING = "compiling"

    @classmethod
    def of_progress(cls, reply: Mapping[str, Any]) -> Kernels:
        """What a refine's progress reply says about the GPU's kernels."""
        return cls.COMPILING if reply.get("warming") else cls.READY


class EdgesDevice(Enum):
    """Where a page's next refine runs: the GPU when there is one, or the CPU, once the
    user chose it after the GPU couldn't. CPU's value is the request's "device"."""

    AUTO = "auto"
    CPU = "cpu"


_COSTS = {
    EdgeQuality.OFF: "the model's own edge",
    EdgeQuality.SOFT: "alpha matting, a little slower",
}
_RUNS = {
    # Measured end to end in Segment on an RX 6750 XT (the committee's explorer,
    # 2026-12-01): 6-35 s a refine on 3-22 MP photos, loading, the band and the
    # colors included. The model alone is 2-3 s; the rest is the band and colors.
    Runs.GPU: "on the GPU, about 10-40 s per photo",
    # The trial's ViTMatte Small on a 1600 px photo took 86 s on the CPU; 287 s at 4K.
    Runs.CPU: "on the CPU, a minute or more per photo",
    Runs.UNKNOWN: "on PyTorch",
}


def last_time(seconds: float) -> str:
    """A level's cost once it ran here: "about 12 s last time here"."""
    return f"about {max(1, round(seconds))} s last time here"


class Download(Enum):
    """Whether a stop's ViTMatte weights are in the models folder yet."""

    DONE = "done"
    NEEDED = "needed"


def cost(
    quality: EdgeQuality,
    runs: Runs,
    download: Download,
    unavailable: str | None,
    last: float | None = None,
) -> str:
    """What a level costs here, for its line in the Edges popover:
    "ViTMatte Small on the GPU, about 10-40 s per photo · downloads 99 MB once".

    Once the level ran here, its measured time replaces the range: ``last``
    is its last refine's seconds. A level whose weights aren't downloaded yet
    says how much the first use downloads, once; Finest says its weights'
    terms. Where ViTMatte can't run, Refined and Finest say why.
    """
    if not quality.runs_vitmatte:
        return _COSTS[quality].capitalize()
    if unavailable is not None:
        return f"Needs PyTorch: {unavailable}"
    weights = VITMATTE[quality]
    runs_text = _RUNS[runs]
    if last is not None and runs is not Runs.UNKNOWN:
        runs_text = f"on the {runs.value.upper()}, {last_time(last)}"
    text = f"ViTMatte {weights.size_of.value} {runs_text}"
    if download is Download.NEEDED:
        text += f" · downloads {size_text(weights.size)} once"
    if weights.terms is not None:
        text += f" · {weights.terms}"
    return text


# ---------- what the window and the pages say about edges ----------
SEE_THROUGH_WARN = 0.075
"""The share of solid pixels a refine may make see-through before the toast warns
(edge_refine.see_through, at edge_refine.SEE_THROUGH).

Measured: Refined's worst fine photo 0.054, its mildest broken drawing 0.098;
Finest's worst fine 0.046, a clear break 0.113.
NOTE: tuned on one real broken drawing plus Segment's band breaks; the margins
are thin (about 1.3x either way)."""

REFINED_TOAST_S = 10
"""How long "Edges refined · hold \\ to compare" stays: long enough to look, and reach Undo."""
STAYS = 0
"""A toast timeout that keeps it until it's answered or dismissed: the see-through
warning and the CPU question."""

EDGES_REFINED = "Edges refined · hold {\\} to compare"
"""The toast after a refine. It can't hold a Compare button: a toast's button
can't be held, so it names the key."""
UNDO = "Undo"
BACK_TO_SOFT = "Back to Soft"
SAVE_WHEN_REFINED = "Save when refined"
SAVE_AS_SHOWN = "Save as shown"
ANIMATIONS_SOFT = "Animations keep Soft edges at most"
STOPPING = "Stopping…"
"""The footer from Stop until the worker says the refine stopped."""


class Phase(Enum):
    """What a refine is doing, as the worker's seg_progress "phase" says."""

    # The layers, the constraints, the plan and the trimap.
    PREPARE = "prepare"
    # The band is written: the shimmer plays on it.
    BAND = "band"
    LOAD = "load"
    # ViTMatte's weights, the first time: "done" and "total" are bytes.
    DOWNLOAD = "download"
    # ViTMatte's tiles: "done" and "total" count them.
    REFINE = "refine"
    # The foreground colors, tile by tile.
    COLORS = "colors"
    # A phase this window doesn't know: it's working all the same.
    WORKING = "working"

    @classmethod
    def of(cls, value: object) -> Phase:
        """The phase a progress reply names; WORKING for one this window doesn't know."""
        try:
            return cls(value)
        except ValueError:
            return cls.WORKING


def refining(quality: EdgeQuality, done: int, total: int) -> str:
    """The footer while ViTMatte refines, by the tiles it ran."""
    if not total:
        return f"Refining edges · {quality.label}"
    return f"Refining edges · {quality.label} · {done} of {total}"


def refine_stage(quality: EdgeQuality, phase: Phase, done: int = 0, total: int = 0) -> str:
    """The footer for a refine's phase: "Refining edges · Refined · matching colors · 4 of 12"."""
    head = f"Refining edges · {quality.label}"
    if phase in (Phase.PREPARE, Phase.BAND):
        return f"{head} · preparing"
    if phase is Phase.LOAD:
        return f"{head} · loading ViTMatte"
    if phase is Phase.DOWNLOAD:
        if total:
            return f"{head} · downloading ViTMatte · {size_text(done)} of {size_text(total)}"
        return f"{head} · downloading ViTMatte"
    if phase is Phase.REFINE:
        return refining(quality, done, total)
    if phase is Phase.COLORS:
        if total:
            return f"{head} · matching colors · {done} of {total}"
        return f"{head} · matching colors"
    return head


class Unrefined(Enum):
    """Why Refined or Finest shows the model's own edges, not a refine of Result as it is."""

    RUNNING = "running"
    STOPPED = "stopped"
    FAILED = "couldn't refine"
    OUT_OF_DATE = "out of date"


def unrefined(quality: EdgeQuality, why: Unrefined) -> str:
    """The footer while Result waits for Refine again: "Refined · stopped"."""
    return f"{quality.label} · {why.value}"


def save_question(quality: EdgeQuality, why: Unrefined) -> tuple[str, str]:
    """Save's question while Result shows the model's edges on Refined or Finest:
    (heading, body). Its answers are SAVE_WHEN_REFINED and SAVE_AS_SHOWN."""
    heading = {
        Unrefined.RUNNING: f"{quality.label} edges aren't ready yet",
        Unrefined.STOPPED: f"{quality.label} edges were stopped",
        Unrefined.FAILED: f"{quality.label} edges couldn't be refined",
        Unrefined.OUT_OF_DATE: f"{quality.label} edges are out of date",
    }[why]
    when = (
        "Save once the refine finishes"
        if why is Unrefined.RUNNING
        else "Refine Result and save it then"
    )
    return heading, f"{when}, or save Result as it shows now, with the model's own edges."


def preparing_gpu(quality: EdgeQuality) -> str:
    """The footer while ViTMatte's first run on the GPU compiles its kernels."""
    return f"Refining edges · {quality.label} · preparing the GPU, first time only"


def waiting_for(holder: str) -> str:
    """The footer while a refine waits for another GPU job: "Waiting for Find all"."""
    return f"Waiting for {holder}" if holder else "Waiting for the GPU"


def see_through(quality: EdgeQuality) -> str:
    """The toast when a refine made solid parts see-through: the gray-sketch case."""
    return f"{quality.label} made parts see-through · Compare to check"


def ask_cpu(quality: EdgeQuality, reason: str) -> str:
    """The toast when the GPU couldn't run a refine: it stopped, and asks."""
    because = f" ({reason})" if reason else ""
    return f"{quality.label} couldn't run on the GPU{because}"


def run_on_cpu(seconds: int) -> str:
    """Its button: the CPU, and about how long."""
    minutes = max(1, -(-seconds // 60))
    return f"Run on the CPU (about {minutes} min)"


class UnknownEdgeQualityError(ValueError):
    def __init__(self, value: object) -> None:
        super().__init__(f"unknown edge quality {value!r}")
        self.value = value


def at(index: int) -> EdgeQuality:
    """The level at ``index`` in STOPS, clamped to the ends."""
    return STOPS[min(max(index, 0), len(STOPS) - 1)]


def of_request(req: Mapping[str, Any]) -> EdgeQuality:
    """The edge quality a request asks for: its "edge", else its old "alpha" boolean.

    Raises:
        UnknownEdgeQualityError: "edge" names no stop.
    """
    value = req.get(EDGE_KEY)
    if value is None:
        return EdgeQuality.SOFT if req.get(LEGACY_ALPHA_KEY) else EdgeQuality.OFF
    try:
        return EdgeQuality(value)
    except ValueError as err:
        raise UnknownEdgeQualityError(value) from err
