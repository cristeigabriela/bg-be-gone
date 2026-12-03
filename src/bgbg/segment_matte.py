"""Live Edge quality for Segment: which edges to solve, in what order, and when Result is final.

The window owns this, on the system Python, like segment_document. It never
solves an edge itself.

Soft (alpha matting) solves each object's edge on its own: the worker gets
one object's matte at a time (seg_matte with an "asset"), so a click's
decode waits for one object at most. Every answer is kept under the exact
inputs it was solved from.

Refined and Finest (ViTMatte) refine Result's one trimap instead, on the
worker's edges lane (seg_edges), and only when asked: Refine edge (some
rows), picking the level, or "Refine again" (every row Result reads). Each
refined row's edge goes into the document (Row.edge) as one Undo step, so
an undo shows exactly what was shown. An edit never refines again by
itself: a stroke paints on top of a refined edge, and a change a refine's
tiles read makes it out of date (``stale``, from the worker's keys).

A matte's key is the open image, the decode the row's shape came from
(Row.asset, before brush strokes), and the matting's version. So switching
matting off and on, a brush stroke, an undo, or Save never solves again.

What gets solved, first to last:
  - EDIT: the object in Edit shape, kept or not.
  - RESULT: what Result shows now. Kept objects, the cutters cut from them,
    a kept compound's parts, and theirs in turn.
  - RECORDED: objects made by a click or a box, or edited, and every cutter,
    in the background, even with their eye off.
Untouched Find all suggestions wait until one of those needs them. Whole
photo and compounds need no solve of their own.

Result goes out as revisions: a provisional one with SAM's edges where a
matte isn't solved yet, then the final one once every matte EDIT and RESULT
need is. Save takes only the final revision on screen.

The page binds LiveMatting: after any change it asks ``plan``, sends
``next_job`` and renders what ``want`` returns, reading each row's matte
from ``MattePlan.mattes``. Answers go to ``answer``, renders to ``rendered``,
and Save asks ``save``. On Refined and Finest it also tells ``at`` Result's
refine inputs after each change, sends ``next_edges``, and hands its answer
to ``edges_answer``. What Result loses goes here too, so the same revision
renders again:
  - ``clear``: Result shows nothing, as with nothing kept.
  - ``failed``: a render failed, or went with the worker.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from itertools import count
from typing import Any, Union

from edgequality import EdgeQuality
from segment_document import (
    WHOLE_PHOTO,
    Box,
    Document,
    Draft,
    MaskAsset,
    SegmentDocumentError,
)
from segment_history import Outcome

MATTE_VERSION = 1
"""The matting's version, in every key: bump it when segmentation.matte_edge's output changes."""


class Need(Enum):
    """Why a row's edge is solved; the order they're solved in."""

    # The object in Edit shape, even unkept.
    EDIT = "edit"
    # Result shows it now: kept, cut from something kept, or part of a kept compound.
    RESULT = "result"
    # Made by a click or a box, edited, or a cutter: solved in the background, even eye-off.
    RECORDED = "recorded"


# What Result can't be final without: "Finishing edges 12 / 50" counts these.
REQUIRED = (Need.EDIT, Need.RESULT)


class Stage(Enum):
    """Whether a Result revision has every edge it needs matted."""

    # SAM's edges where a matte isn't solved yet. Never shown or saved as final.
    PROVISIONAL = "provisional"
    FINAL = "final"


class Run(Enum):
    """Whether matting goes on sending work."""

    RUNNING = "running"
    # Cancel: what's solved stays; Resume or Turn off matting.
    CANCELED = "canceled"
    # A solve failed: Retry (resume) or Turn off matting.
    FAILED = "failed"


class Edges(Enum):
    """What Result's header says about its edges."""

    OFF = "off"
    FINISHED = "finished"
    # "Finishing edges 12 / 50 · Cancel"
    FINISHING = "finishing"
    # After Cancel: Resume, or Turn off matting.
    PAUSED = "paused"
    FAILED = "failed"
    # Refined or Finest, and a refine an object shows reads differently now: "Refine
    # again". An edit never runs ViTMatte by itself.
    OUT_OF_DATE = "out of date"


class Wait(Enum):
    """Why Save waits. Each value is plain wording the UI can start from."""

    EDIT_OPEN = "Apply or discard the edit"
    NOTHING_KEPT = "Keep an object to save"
    FINISHING_EDGES = "Finishing edges"
    # Refined or Finest: a refined edge's colors are still being worked out (seg_colors).
    FINISHING_COLORS = "Finishing colors"
    EDGES_PAUSED = "Edges paused"
    EDGES_FAILED = "Couldn't finish edges"
    # Refined or Finest, and Result changed since its refine: Save asks "Refine first"
    # or "Save as shown".
    OUT_OF_DATE = "Edges out of date"
    # The final revision is wanted but not on screen yet.
    UPDATING = "Updating the result"


class Canceled(Enum):
    """A matte request the worker stopped before solving it."""

    CANCELED = "canceled"


class SegmentMatteError(SegmentDocumentError):
    """Base for every failure of a matte request."""


class MatteWorkerError(SegmentMatteError):
    def __init__(self, message: str) -> None:
        super().__init__(f"the worker couldn't matte the edge: {message}")
        self.message = message


class MatteReplyError(SegmentMatteError):
    def __init__(self, asked: str, answered: object) -> None:
        super().__init__(f"a matte of {asked} was answered for {answered}")
        self.asked = asked
        self.answered = answered


class MatteVersionError(SegmentMatteError):
    def __init__(self, asked: int, answered: object) -> None:
        super().__init__(f"matting version {asked} was asked for, the worker solved {answered}")
        self.asked = asked
        self.answered = answered


@dataclass(frozen=True)
class MatteKey:
    """The inputs of one solve: the open image, a row's decode, and the matting's version."""

    image: object
    asset: MaskAsset
    version: int = MATTE_VERSION


@dataclass(frozen=True)
class MatteAsset:
    """A solved edge: soft alpha in ``box`` (x, y, width, height), one byte a pixel.

    The worker's file, laid out as publish_mask's alpha crop, never rewritten.
    ``path`` is None when the matte has no pixels.
    """

    key: MatteKey
    path: str | None
    box: Box


@dataclass(frozen=True)
class Solved:
    matte: MatteAsset


@dataclass(frozen=True)
class Failed:
    cause: Exception


# What a matte request's reply comes to.
Answer = Union[
    Solved,
    Canceled,
    Failed,
]


@dataclass(frozen=True)
class MatteJob:
    """One object's matte, sent to the worker on its own."""

    serial: int
    row: int
    key: MatteKey
    need: Need

    def request(self, image_path: str) -> dict[str, Any]:
        """The seg_matte request, without its id: the window's job layer adds that."""
        return {"op": "seg_matte", "input": image_path, "asset": self.key.asset.record()}

    def answer(self, reply: Mapping[str, Any]) -> Answer:
        """What the worker's reply to ``request`` comes to."""
        kind = reply.get("type")
        if kind == "seg_canceled":
            return Canceled.CANCELED
        if kind != "seg_matte":
            return Failed(MatteWorkerError(str(reply.get("message", kind))))
        if reply.get("source") != self.key.asset.hit:
            return Failed(MatteReplyError(self.key.asset.hit, reply.get("source")))
        if reply.get("version") != self.key.version:
            return Failed(MatteVersionError(self.key.version, reply.get("version")))
        alpha = reply["alpha"]
        x, y, width, height = (int(value) for value in alpha["box"])
        return Solved(MatteAsset(self.key, alpha["path"], (x, y, width, height)))


@dataclass(frozen=True)
class EditingShape:
    """An open Edit shape session: its row, and the asset of its newest full decode.

    Before the first decode, that's the row's own asset. Brush strokes don't
    change it. None for a shape no decode made, which has no edge to solve.
    A compound in Edit solves its parts' edges, as Result does.
    """

    row: int
    asset: MaskAsset | None


@dataclass(frozen=True)
class Wanted:
    row: int
    key: MatteKey
    need: Need


@dataclass(frozen=True)
class Progress:
    done: int
    total: int


@dataclass(frozen=True)
class MattePlan:
    """The edges one state of the page wants, against what's solved so far.

    ``wanted`` is in solving order, one entry a key. ``leaves`` maps each row
    Result reads an edge of to its key, in render order.
    """

    wanted: tuple[Wanted, ...]
    leaves: tuple[tuple[int, MatteKey], ...]
    solved: Mapping[MatteKey, MatteAsset]

    def required(self) -> tuple[Wanted, ...]:
        return tuple(want for want in self.wanted if want.need in REQUIRED)

    def progress(self) -> Progress:
        required = self.required()
        return Progress(sum(1 for want in required if want.key in self.solved), len(required))

    def stage(self) -> Stage:
        done = all(want.key in self.solved for want in self.required())
        return Stage.FINAL if done else Stage.PROVISIONAL

    def mattes(self) -> dict[int, MatteAsset]:
        """Each row's solved matte, for a render to read; a row left out keeps SAM's edge."""
        return {row: self.solved[key] for row, key in self.leaves if key in self.solved}


def _leaves(document: Document, ident: int, seen: set[int]) -> Iterator[int]:
    """The rows whose own edges ``ident``'s shape reads: itself, a compound's parts, and cutters."""
    if ident in seen:
        return
    seen.add(ident)
    group = document.groups.get(ident)
    if group is not None:
        for part in group.included:
            yield from _leaves(document, part, seen)
    elif ident != WHOLE_PHOTO:
        yield ident
    for cut in document.cuts.values():
        if cut.base == ident:
            yield from _leaves(document, cut.cutter, seen)


def plan(
    document: Document,
    image: object,
    solved: Mapping[MatteKey, MatteAsset],
    editing: EditingShape | None = None,
) -> MattePlan:
    """What ``document``, with ``editing`` open, wants matted, in solving order (see Need)."""

    def asset_of(row: int) -> MaskAsset | None:
        if editing is not None and row == editing.row:
            return editing.asset
        return document.rows[row].asset if row in document.rows else None

    wanted: dict[MatteKey, Wanted] = {}
    leaves: dict[int, MatteKey] = {}

    def want(rows: Iterable[int], need: Need) -> None:
        for row in rows:
            asset = asset_of(row)
            if asset is None:
                continue
            key = MatteKey(image, asset)
            wanted.setdefault(key, Wanted(row, key, need))
            if need in REQUIRED:
                leaves.setdefault(row, key)

    if editing is not None:
        want(_leaves(document, editing.row, set()), Need.EDIT)
    for contributor in document.contributors():
        want(_leaves(document, contributor, set()), Need.RESULT)
    recorded = (ident for ident in document.order if document.rows[ident].draft != Draft())
    want(recorded, Need.RECORDED)
    for cut in document.cuts.values():
        want(_leaves(document, cut.cutter, set()), Need.RECORDED)
    return MattePlan(
        tuple(wanted.values()),
        tuple(leaves.items()),
        {key: solved[key] for key in wanted if key in solved},
    )


# NOTE: what a render reads besides its mattes: segment_render's render key,
# once it lands. Until then, any hashable value that names it.
Scene = Hashable


@dataclass(frozen=True)
class EdgesKey:
    """The inputs of one refine (seg_edges): what it reads (segment_edges.basis's recipe),
    that recipe without brush strokes (or None when it has none), the photo, the level,
    and the rows asked for.

    ``held`` is each scope row's k: the strokes the refine reads of it. The
    background isn't in it: a refined edge composites onto any background.
    """

    recipe: str
    base: str | None
    source: object
    quality: EdgeQuality
    scope: tuple[int, ...]
    held: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class RefinedRow:
    """One row's refined edge as seg_edges wrote it: its key, and its crop file, if it keeps
    one (a leaf, a group's edit layer)."""

    ident: int
    key: str
    path: str | None = None
    box: tuple[int, int, int, int] | None = None


@dataclass(frozen=True)
class EdgesArtifact:
    """A refine's answer: each refined row's edge, and how see-through it made Result."""

    key: EdgesKey
    rows: tuple[RefinedRow, ...]
    see_through: float = 0.0


@dataclass(frozen=True)
class EdgesJob:
    """One refine, sent on the edges lane on its own."""

    serial: int
    key: EdgesKey


@dataclass(frozen=True)
class RefineState:
    """The level before a refine, which the refine toast's Undo goes back to."""

    level: EdgeQuality


@dataclass(frozen=True)
class ResultRevision:
    """One render of Result: its scene, each leaf's matte (None: SAM's edge), and its stage.

    ``level`` is the Edge quality it was made at, which its refine's toasts name.
    """

    scene: Scene
    mattes: tuple[tuple[int, MatteKey | None], ...]
    stage: Stage
    level: EdgeQuality = EdgeQuality.OFF


@dataclass(frozen=True)
class Shown:
    revision: ResultRevision
    artifact: str


@dataclass(frozen=True)
class EdgeStatus:
    edges: Edges
    progress: Progress
    cause: Exception | None = None


@dataclass(frozen=True)
class SaveReady:
    """Save writes this render, already on screen: no solve and no render again."""

    revision: ResultRevision
    artifact: str


@dataclass(frozen=True)
class SaveWaiting:
    reason: Wait
    progress: Progress | None = None
    cause: Exception | None = None


@dataclass(frozen=True)
class Asked:
    """refine_now's mark: refine these rows as they are at the next render. () refines
    every row Result reads."""

    scope: tuple[int, ...]


class LiveMatting:
    """One open image's edges: its solved mattes, the one solve out, and Result's revisions.

    On Refined and Finest, the refines objects show live in the document
    (Row.edge); this holds the refine asked for and out, which of the shown
    ones read differently now (``stale``), and the colors still owed.
    """

    def __init__(self, image: object, quality: EdgeQuality = EdgeQuality.SOFT) -> None:
        # Keys of another image never match this one's.
        self.image = image
        self.quality = quality
        self.run = Run.RUNNING
        self.in_flight: MatteJob | None = None
        self._solved: dict[MatteKey, MatteAsset] = {}
        self._failure: Exception | None = None
        self._serials = count(1)
        self._wanted: ResultRevision | None = None
        self.shown: Shown | None = None
        # The refine's tiles, done and to do, as its seg_progress says.
        self.refining = Progress(0, 0)
        # Refined and Finest: the asked refine's inputs now, the refine asked for (Asked:
        # its rows as they are at the next render), and the refine out.
        self.current: EdgesKey | None = None
        self.asked: EdgesKey | Asked | None = None
        self.edges_in_flight: EdgesJob | None = None
        # The shown refines whose keys a check found changed, and the tiles whose colors
        # the last render showed from before (seg_colors owes them).
        self.stale: frozenset[int] = frozenset()
        self.colors_pending = 0

    def plan(self, document: Document, editing: EditingShape | None = None) -> MattePlan:
        """What this state of the page wants matted: each object's edge on Soft only."""
        if self.quality is not EdgeQuality.SOFT:
            return MattePlan((), (), {})
        return plan(document, self.image, self._solved, editing)

    def next_job(self, matte_plan: MattePlan) -> MatteJob | None:
        """The next edge to send, one at a time, so a decode can go before the one after."""
        if (self.quality is not EdgeQuality.SOFT or self.run is not Run.RUNNING
                or self.in_flight is not None):
            return None
        for want in matte_plan.wanted:
            if want.key not in self._solved:
                self.in_flight = MatteJob(next(self._serials), want.row, want.key, want.need)
                return self.in_flight
        return None

    def answer(self, job: MatteJob, answer: Answer) -> Outcome:
        """Take the worker's answer to the job out. A solve stays, even one no longer wanted."""
        if job != self.in_flight:
            return Outcome.IGNORED
        self.in_flight = None
        if isinstance(answer, Solved):
            self._solved[job.key] = answer.matte
        elif isinstance(answer, Failed):
            self._failure = answer.cause
            self.run = Run.FAILED
        return Outcome.APPLIED

    def lost(self) -> None:
        """The job out will get no answer, as after a worker restart: it goes out again."""
        self.in_flight = None

    def cancel(self) -> MatteJob | EdgesJob | None:
        """Stop solving edges, keeping what's solved; returns the job to cancel in the worker.

        A matte job stays out until its answer: it may finish first, and its
        matte is kept. On Refined and Finest it's the refine out, whose
        finished tiles stay cached in the worker.
        """
        if self.quality is EdgeQuality.OFF:
            return None
        self.run = Run.CANCELED
        if isinstance(self.asked, Asked):
            # Asked for, not sent yet: it's stopped as its rows are now.
            self.asked = self.current
        return self.edges_in_flight if self.quality.runs_vitmatte else self.in_flight

    def resume(self) -> None:
        """Resume after a cancel, or retry after a failure."""
        self.run = Run.RUNNING
        self._failure = None

    def switch(self, quality: EdgeQuality) -> MatteJob | EdgesJob | None:
        """Change the level; returns a job to cancel: Soft's matte when Soft is left, the
        refine out when its level is left. Solves and refined Results stay."""
        leaving_soft = self.quality is EdgeQuality.SOFT and quality is not EdgeQuality.SOFT
        refine_out = self.edges_in_flight
        self.quality = quality
        self.refining = Progress(0, 0)
        self.asked = None
        self.resume()
        if refine_out is not None:
            return refine_out
        return self.in_flight if leaving_soft else None

    # ---------- Refined and Finest: a refine is asked for, never automatic ----------
    def refine_now(self, scope: tuple[int, ...] = ()) -> None:
        """Refine ``scope`` as it is at the next render (() for every row Result reads):
        Refine edge, picking the level, or Refine again."""
        self.asked = Asked(scope)
        self.resume()

    def asked_scope(self) -> tuple[int, ...] | None:
        """The rows of the refine asked for or out, or None for none."""
        out = self.edges_in_flight
        if out is not None:
            return out.key.scope
        asked = self.asked
        if isinstance(asked, Asked):
            return asked.scope
        return asked.scope if asked is not None else None

    def asked_held(self) -> dict[int, int]:
        """Each row of the refine out and the k it reads: strokes added meanwhile paint on
        top of its answer (PLAN D5)."""
        out = self.edges_in_flight
        return dict(out.key.held) if out is not None else {}

    def at(self, key: EdgesKey | None) -> EdgesJob | None:
        """The asked refine's inputs now (None: nothing kept). Returns the refine out to
        cancel when they changed under it: an edit never waits for, nor reruns, ViTMatte."""
        self.current = key
        if isinstance(self.asked, Asked):
            self.asked = key
        out = self.edges_in_flight
        if out is not None and out.key != key:
            return out
        return None

    def next_edges(self) -> EdgesJob | None:
        """The refine to send: the one asked for, for its rows as they are."""
        key = self.current
        if (not self.quality.runs_vitmatte or key is None or key != self.asked
                or self.run is not Run.RUNNING or self.edges_in_flight is not None):
            return None
        self.refining = Progress(0, 0)
        self.edges_in_flight = EdgesJob(next(self._serials), key)
        return self.edges_in_flight

    def edges_answer(self, job: EdgesJob, answer: EdgesArtifact | Canceled | Failed) -> Outcome:
        """The worker's answer to the refine out. Its edges go to the document (the page's
        step): the refine asked for is done."""
        if job != self.edges_in_flight:
            return Outcome.IGNORED
        self.edges_in_flight = None
        if isinstance(answer, EdgesArtifact):
            self.asked = None
        elif isinstance(answer, Failed):
            self._failure = answer.cause
            self.run = Run.FAILED
        return Outcome.APPLIED

    def edges_lost(self) -> None:
        """The refine out will get no answer (abandoned, or a worker restart)."""
        self.edges_in_flight = None

    def snapshot(self) -> RefineState:
        """The level a refine starts from, for its toast's Undo."""
        return RefineState(self.quality)

    def _refined_status(self) -> EdgeStatus:
        """Refined's and Finest's: finishing while a refine is asked for, out of date when a
        refine an object shows reads differently now."""
        progress = self.refining
        asked = self.asked
        if asked is not None:
            if isinstance(asked, Asked) or self.edges_in_flight is not None:
                if self.run is Run.RUNNING:
                    return EdgeStatus(Edges.FINISHING, progress)
            elif asked == self.current and self.run is Run.RUNNING:
                return EdgeStatus(Edges.FINISHING, progress)
            if self.run is Run.CANCELED:
                return EdgeStatus(Edges.PAUSED, progress)
            if self.run is Run.FAILED:
                return EdgeStatus(Edges.FAILED, progress, self._failure)
            if asked != self.current:
                return EdgeStatus(Edges.OUT_OF_DATE, progress)
        if self.stale:
            return EdgeStatus(Edges.OUT_OF_DATE, progress)
        return EdgeStatus(Edges.FINISHED, progress)

    def status(self, matte_plan: MattePlan) -> EdgeStatus:
        if self.quality.runs_vitmatte:
            return self._refined_status()
        progress = matte_plan.progress()
        if self.quality is EdgeQuality.OFF:
            return EdgeStatus(Edges.OFF, progress)
        if matte_plan.stage() is Stage.FINAL:
            return EdgeStatus(Edges.FINISHED, progress)
        if self.run is Run.CANCELED:
            return EdgeStatus(Edges.PAUSED, progress)
        if self.run is Run.FAILED:
            return EdgeStatus(Edges.FAILED, progress, self._failure)
        return EdgeStatus(Edges.FINISHING, progress)

    def revision(self, matte_plan: MattePlan, scene: Scene) -> ResultRevision:
        """Result's revision for a scene and what's matted: its render key, mattes included.

        On Refined and Finest: the objects as they show (segment_edges.shown,
        in ``scene``), each with its refined edge or SAM's, final at once.
        """
        if self.quality.runs_vitmatte:
            return ResultRevision(scene, (), Stage.FINAL, level=self.quality)
        mattes = tuple(
            (row, key if key in matte_plan.solved else None) for row, key in matte_plan.leaves
        )
        level = self.quality if self.quality is EdgeQuality.SOFT else EdgeQuality.OFF
        return ResultRevision(scene, mattes, matte_plan.stage(), level=level)

    def want(self, revision: ResultRevision) -> ResultRevision | None:
        """The revision to render now, or None when the one already wanted serves.

        A provisional revision is rendered once per scene: edges solved after
        it show with the final one, not one render each.
        """
        wanted = self._wanted
        if wanted == revision:
            return None
        if (
            wanted is not None
            and wanted.scene == revision.scene
            and wanted.stage is Stage.PROVISIONAL
            and revision.stage is Stage.PROVISIONAL
        ):
            return None
        self._wanted = revision
        return revision

    def clear(self) -> None:
        """Result shows nothing, as with nothing kept: the next revision is wanted, whichever."""
        self._wanted = None
        self.shown = None

    def failed(self, revision: ResultRevision, cause: Exception | None = None) -> None:
        """A revision's render failed or went with the worker: asking for it again renders it.

        A refined render that failed with a ``cause`` stops refining, as a
        failed matte does: Retry (resume) asks for it again.
        """
        if revision == self._wanted:
            self._wanted = self.shown.revision if self.shown is not None else None
        if cause is not None and revision.level.runs_vitmatte and self.run is Run.RUNNING:
            self._failure = cause
            self.run = Run.FAILED

    def rendered(self, revision: ResultRevision, artifact: str) -> Outcome:
        """Show a finished render if it's the newest wanted: an older one never reaches Result."""
        if revision != self._wanted:
            return Outcome.IGNORED
        self.shown = Shown(revision, artifact)
        return Outcome.APPLIED

    def save(
        self,
        document: Document,
        matte_plan: MattePlan,
        scene: Scene,
        editing: EditingShape | None = None,
    ) -> SaveReady | SaveWaiting:
        """What Save writes: the final render on screen for this scene, or why it waits."""
        if editing is not None:
            return SaveWaiting(Wait.EDIT_OPEN)
        if not document.contributors():
            return SaveWaiting(Wait.NOTHING_KEPT)
        status = self.status(matte_plan)
        if status.edges is Edges.FINISHING:
            return SaveWaiting(Wait.FINISHING_EDGES, status.progress)
        if status.edges is Edges.PAUSED:
            return SaveWaiting(Wait.EDGES_PAUSED, status.progress)
        if status.edges is Edges.FAILED:
            return SaveWaiting(Wait.EDGES_FAILED, status.progress, status.cause)
        current = self.revision(matte_plan, scene)
        if self.shown is None or self.shown.revision != current:
            return SaveWaiting(Wait.UPDATING)
        if self.quality.runs_vitmatte and self.colors_pending:
            return SaveWaiting(Wait.FINISHING_COLORS)
        if status.edges is Edges.OUT_OF_DATE:
            # Result as it shows is on screen, an out-of-date refine in it: Save asks first.
            return SaveWaiting(Wait.OUT_OF_DATE)
        return SaveReady(self.shown.revision, self.shown.artifact)
