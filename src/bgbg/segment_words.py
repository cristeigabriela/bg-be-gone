"""Every sentence the Segment page says: the pointer badge, undo steps, toasts, waiting reasons.

The same four glyphs mean the same four things on every surface: ＋ adds to
the result, ○ takes a whole object out, − cuts one object out of another,
↩ puts a cut back. Nothing here imports GTK, so the wording is tested alone.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from bytesize import size_text
from edgequality import Download, EdgeQuality, Kernels, Phase, Runs, cost
from keys import cap
from segment_controller import (
    Action,
    Blocked,
    CutTarget,
    Find,
    Restore,
    SetEye,
)
from segment_document import (
    WHOLE_PHOTO,
    Document,
    Eye,
    PointSign,
    Refusal,
)
from segment_paint import Edge, PaintSign

KEEP = "＋"
UNKEEP = "○"
CUT = "−"
PUT_BACK = "↩"
WARNING = "⚠"
WALKED = "◆"
NOT_WALKED = "◇"
ADD_TO_GROUP = "☐"
IN_GROUP = "☑"

WHOLE_PHOTO_NAME = "Whole photo"
WHOLE_PHOTO_SUBTITLE = "Keep everything; cut objects to leave holes"

# Plain keep and un-keep shrink to their glyph only after this many of each.
COMPACT_AFTER_KEEPS = 5
COMPACT_AFTER_UNKEEPS = 3
COMPACT_REST_MS = 350
"""Resting this long on a shrunk badge brings its words back."""


class Labels(Enum):
    """The Pointer labels setting."""

    AUTO = "auto"
    ALWAYS_FULL = "always full"


class Shrink(Enum):
    """Whether a badge may shrink to its glyph."""

    # A plain keep or un-keep that changes no other eye.
    ALLOWED = "allowed"
    # Ctrl, cuts, put back, walks, refusals and clicks that change other eyes.
    NEVER = "never"


class Target(Enum):
    """Whether the pointer is still on the target it was on."""

    SAME = "same"
    NEW = "new"


class Membership(Enum):
    """Whether Combine has picked a row."""

    CHOSEN = "chosen"
    NOT_CHOSEN = "not chosen"


class Size(Enum):
    """How much of the badge shows."""

    FULL = "full"
    GLYPH = "glyph"


@dataclass(frozen=True)
class Badge:
    """The pill beside the pointer: a glyph, the sentence, and its small second part."""

    glyph: str
    text: str
    detail: str = ""
    shrink: Shrink = Shrink.NEVER

    def line(self, size: Size = Size.FULL) -> str:
        if size is Size.GLYPH:
            return self.glyph
        words = f"{self.glyph} {self.text}" if self.glyph else self.text
        return f"{words} · {self.detail}" if self.detail else words


def name(document: Document, ident: int | None) -> str:
    """A row's name as the page shows it."""
    if ident is None:
        return ""
    if ident == WHOLE_PHOTO:
        return WHOLE_PHOTO_NAME
    row = document.rows.get(ident)
    return row.name if row is not None else "Group"


def names(document: Document, idents: Sequence[int]) -> str:
    """"Hat", "Hat and Logo", "Hat, Logo and Pin"."""
    parts = [name(document, ident) for ident in idents]
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def cut_from(document: Document, base: int) -> str:
    """A cut sub-row's subtitle: "Cut out of Dog"."""
    return f"Cut out of {name(document, base)}"


def _inside(count: int) -> str:
    return f"and {count} inside" if count else ""


def _shrink(links: Sequence[int]) -> Shrink:
    """A click that changes other eyes always says so in full."""
    return Shrink.NEVER if links else Shrink.ALLOWED


def refusal(reason: Refusal) -> str:
    """A refusal as the badge says it, with the way forward where there is one."""
    if reason is Refusal.NO_SEPARATE_SHAPE:
        return "No separate shape found · {E} to edit shape"
    if reason is Refusal.NOTHING_FOUND:
        return "Nothing found here · try a box"
    return str(reason.value)


def badge(document: Document, action: Action, links: Sequence[int] = (),
          kept_by: int | None = None) -> Badge | None:
    """What a press here will do, before it happens; None where nothing is said (outside).

    ``links`` are the other eyes an eye change switches too; ``kept_by`` is a
    kept object that still covers the pixels a cut takes out of its base.
    """
    if isinstance(action, SetEye):
        target = name(document, action.row)
        if action.eye is Eye.OFF:
            return Badge(UNKEEP, f"Un-keep {target}", _inside(len(links)), _shrink(links))
        if action.inside is not None:
            return Badge(KEEP, "Keep too", f"inside {name(document, action.inside)}")
        return Badge(KEEP, f"Keep {target}", _inside(len(links)), _shrink(links))
    if isinstance(action, CutTarget):
        detail = f"still kept by {name(document, kept_by)}" if kept_by is not None else ""
        return Badge(CUT, f"Cut {name(document, action.cutter)} from "
                          f"{name(document, action.base)}", detail)
    if isinstance(action, Restore):
        return Badge(PUT_BACK, f"Put {names(document, cutters(document, action))} back in "
                               f"{name(document, action.base)}")
    if isinstance(action, Find):
        if action.base is not None:
            if action.box is not None:
                return Badge(CUT, f"Cut from {name(document, action.base)}")
            return Badge(CUT, f"Find a shape to cut from {name(document, action.base)}")
        if action.box is not None:
            return Badge("", "Find in box")
        return Badge(KEEP, "Find object here")
    if isinstance(action, Blocked):
        if action.reason is Refusal.OUTSIDE_PHOTO:
            return None
        return Badge("", refusal(action.reason))
    return None


def armed_badge() -> Badge:
    """N armed the next click or box as a fresh find."""
    return Badge(KEEP, "Find a new object", "click or drag")


class DraftPlace(Enum):
    """What the pointer is over on a find draft, so the badge says what a press does there."""

    HANDLE = "handle"
    POINT = "point"
    INSIDE_BOX = "inside box"
    ELSEWHERE = "elsewhere"


DRAFT_WAITING = "Waiting for the model"
"""On a new object's outline while SAM loads: it decodes as soon as the model is ready."""

DRAFT_TITLE = "New object"
DRAFT_HINT = "Click adds ＋, {Ctrl}-click adds −, drag for a box"
DRAFT_STEP = "new object step"
"""What Ctrl+Z takes back while a new object waits: its last point or box."""


def draft_keep(document: Document, base: int | None) -> str:
    """The draft bar's button: Keep, or for a Ctrl click or box "Cut from Person"."""
    return f"Cut from {name(document, base)}" if base is not None else "Keep"


def draft_badge(place: DraftPlace, sign: PointSign) -> Badge:
    """Over an open find draft: a click adds a point or takes one away, a drag works the box."""
    if place is DraftPlace.HANDLE:
        return Badge("", "Drag to resize the box")
    if place is DraftPlace.POINT:
        return Badge("", "Remove this point")
    glyph, text = ((KEEP, "Add this to the new object") if sign is PointSign.PLUS
                   else (CUT, "Take this out of the new object"))
    drag = "drag moves the box" if place is DraftPlace.INSIDE_BOX else "drag draws a box"
    return Badge(glyph, text, drag)


def draft_status(document: Document, base: int | None) -> str:
    """The footer while a find draft is open: how to refine it, and how to keep it."""
    keeps = "keeps it" if base is None else f"cuts it from {name(document, base)}"
    return f"{DRAFT_HINT} · {cap('Ctrl+Z')} steps back · {cap('Enter')} {keeps}"


def waiting_badge() -> Badge:
    """A click now waits behind Find all."""
    return Badge("", "Waiting for Find all", "{Esc} cancels the scan")


def walk_badge(document: Document, stack: Sequence[int], walked: int) -> Badge:
    """"◆◇◇ 2 of 3 · Shirt": where a walk is in the stack."""
    index = stack.index(walked)
    marks = "".join(WALKED if i == index else NOT_WALKED for i in range(len(stack)))
    return Badge(marks, f"{index + 1} of {len(stack)}", name(document, walked))


def combine_badge(document: Document, row: int, membership: Membership) -> Badge:
    if membership is Membership.CHOSEN:
        return Badge(IN_GROUP, f"Remove {name(document, row)} from group")
    return Badge(ADD_TO_GROUP, f"Add {name(document, row)} to group")


def peek_detail(count: int) -> str:
    """Said with the peek's hairlines: how many objects the pointer is over."""
    return f"{count} objects here" if count > 1 else ""


def cutters(document: Document, action: Restore) -> tuple[int, ...]:
    return tuple(document.cuts[relation].cutter for relation in action.relations
                 if relation in document.cuts)


def size(badge: Badge, labels: Labels, keeps: int, unkeeps: int, target: Target,
         rested_ms: float) -> Size:
    """Whether a badge shrinks to its glyph.

    Only a plain keep or un-keep, only while moving within the same target,
    only once someone has done enough of both, and never on a rest.
    """
    if (labels is Labels.ALWAYS_FULL or badge.shrink is Shrink.NEVER
            or target is Target.NEW or rested_ms >= COMPACT_REST_MS):
        return Size.FULL
    if keeps < COMPACT_AFTER_KEEPS or unkeeps < COMPACT_AFTER_UNKEEPS:
        return Size.FULL
    return Size.GLYPH


def step(document: Document, action: Action) -> str:
    """An undo step's name for a pointer or row action, from the document it acts on."""
    if isinstance(action, SetEye):
        verb = "Un-keep" if action.eye is Eye.OFF else "Keep"
        return f"{verb} {name(document, action.row)}"
    if isinstance(action, CutTarget):
        return f"Cut {name(document, action.cutter)} from {name(document, action.base)}"
    if isinstance(action, Restore):
        return (f"Put {names(document, cutters(document, action))} back in "
                f"{name(document, action.base)}")
    if isinstance(action, Find):
        if action.base is not None:
            return f"Cut a found object from {name(document, action.base)}"
        return "Find in box" if action.box is not None else "Find object"
    return ""


def delete_step(document: Document, ident: int) -> str:
    """"Delete Collar (also cut from Dog)", "Delete Group and its 2 parts"."""
    parts = document.parts(ident)
    if parts:
        noun = "part" if len(parts) == 1 else "parts"
        return f"Delete {name(document, ident)} and its {len(parts)} {noun}"
    bases = tuple(cut.base for cut in document.cuts.values() if cut.cutter == ident)
    if bases:
        return f"Delete {name(document, ident)} (also cut from {names(document, bases)})"
    return f"Delete {name(document, ident)}"


REFINE_EDGE = "Refine edge"

SAVE_DROPPED = "Couldn't refine, so nothing was saved"
"""The refine a "Save when refined" waited for failed: that Save is off."""
SAVE_DROPPED_WHY = "Save when refined waited for this refine, and it failed. The log says why"
"""Its dialog's body, under SAVE_DROPPED."""


def refine_unavailable(unavailable: str) -> str:
    """Why Refine edge can't run here: the reason the Edges button gives Refined, "Needs
    PyTorch: this install has no PyTorch"."""
    return cost(EdgeQuality.REFINED, Runs.UNKNOWN, Download.DONE, unavailable)


def refine_edge_item(unavailable: str | None) -> str:
    """The object menu's Refine edge; where ViTMatte can't run, grayed out with its reason."""
    if unavailable is None:
        return REFINE_EDGE
    return f"{REFINE_EDGE} · {refine_unavailable(unavailable)}"


def refine_hidden(document: Document, ident: int) -> str:
    """Refine edge on an object Result doesn't show: nothing to refine, and why."""
    return f"Show {name(document, ident)} first: Refine edge refines what Result shows"


def refine_step(document: Document, idents: Sequence[int]) -> str:
    """A refine's Undo step: "Refine Sweater's edge", "Refine edges of 3 objects"."""
    if len(idents) == 1:
        return f"Refine {name(document, idents[0])}'s edge"
    return f"Refine edges of {len(idents)} objects"


def edge_refined(document: Document, idents: Sequence[int]) -> str:
    """A refine's toast: "Sweater's edge refined", "Edges of 3 objects refined"."""
    if len(idents) == 1:
        return f"{name(document, idents[0])}'s edge refined"
    return f"Edges of {len(idents)} objects refined"


def refining(document: Document, idents: Sequence[int], phase: Phase, kernels: Kernels,
             done: int, total: int) -> str:
    """The footer while a refine of these objects runs, in each phase (edgequality.Phase):
    "Refining Sweater · 3 / 8 tiles", "Refining Sweater · preparing"."""
    what = name(document, idents[0]) if len(idents) == 1 else f"{len(idents)} objects"
    head = f"Refining {what}"
    if phase is Phase.REFINE and kernels is Kernels.COMPILING:
        # The first GPU tiles also compile its kernels: 10-14 s, once.
        return f"{head} · preparing the GPU, first time only"
    if phase in (Phase.PREPARE, Phase.BAND):
        return f"{head} · preparing"
    if phase is Phase.LOAD:
        return f"{head} · loading ViTMatte"
    if phase is Phase.DOWNLOAD:
        if total:
            return f"{head} · downloading ViTMatte · {size_text(done)} of {size_text(total)}"
        return f"{head} · downloading ViTMatte"
    if phase is Phase.REFINE and total:
        return f"{head} · {done} / {total} tiles"
    if phase is Phase.COLORS and total:
        return f"{head} · matching colors · {done} of {total}"
    if phase is Phase.COLORS:
        return f"{head} · matching colors"
    return head


def undo_tooltip(label: str | None) -> str:
    return f"Undo {label} · {cap('Ctrl+Z')}" if label else "Nothing to undo"


def redo_tooltip(label: str | None) -> str:
    return f"Redo {label} · {cap('Ctrl+Shift+Z')}" if label else "Nothing to redo"


def kept_wholes(count: int) -> str:
    return f"Kept {count} whole" + ("" if count == 1 else "s")


def kept_none(count: int) -> str:
    return f"Kept none · {count} object" + (" off" if count == 1 else "s off")


NAMED_AT_MOST = 2
"""A sentence about off-screen changes names this many objects; past it, it counts them."""


def _few(parts: Sequence[str]) -> str:
    """"Cat", "Cat and Dog", then "3 objects": a toast's line stays short."""
    if len(parts) > NAMED_AT_MOST:
        return f"{len(parts)} objects"
    return " and ".join(parts)


def off_screen(parts: Sequence[str]) -> str:
    """The toast for a change no view shows: "Cat changed off screen"."""
    return f"{_few(parts)} changed off screen"


def apply_off_screen(edited: str, parts: Sequence[str]) -> tuple[str, str]:
    """Apply's question when the edit changes objects off screen: (heading, body)."""
    return (f"Editing {edited} also changes {_few(parts)}",
            "That part of the result is off screen. Show takes you there; {Enter} applies.")


def finding(done: int, total: int) -> str:
    return f"Finding… {done} / {total}" if total else "Finding…"


def finishing_edges(done: int, total: int) -> str:
    return f"Finishing edges {done} / {total}"


class Waiting(Enum):
    """Why Save waits, said beside it."""

    NOTHING = ""
    EDIT_OPEN = "Apply or discard the edit"
    DRAFT_OPEN = "Keep or discard the new object"
    NOTHING_KEPT = "Keep an object to save"
    RENDERING = "Updating the result"
    FINDING = "Waiting for the find"


def edit_preview(document: Document, target: int) -> str:
    """Result's header while an object is edited: what the edit changes, from its active cuts."""
    shown = name(document, target)
    bases = tuple(cut.base for cut in document.cuts.values()
                  if cut.cutter == target and document.eye(cut.base) is Eye.ON)
    if bases:
        return f"Preview edit · {shown} cuts {names(document, bases)}"
    if target in document.rows and _shows(document, target):
        return f"Preview edit · {shown}"
    return "Preview edit · doesn't change the result"


def _shows(document: Document, ident: int) -> bool:
    """Whether a row contributes to Result: kept, or a part of a kept compound."""
    if document.eye(ident) is Eye.ON:
        return True
    return any(ident in group.included and document.eye(compound) is Eye.ON
               for compound, group in document.groups.items() if compound in document.rows)


def editing(document: Document, target: int) -> str:
    return f"✎ Editing {name(document, target)}"


def put_back_tooltip(document: Document, base: int, cutter: int) -> str:
    return f"Put {name(document, cutter)} back in {name(document, base)}"


def returns_with(document: Document, parent: int) -> str:
    return f"returns with {name(document, parent)}"


def cut_tag(document: Document, cutter: int) -> str:
    """The tag on a settled cut on Source: "− Collar cut out"."""
    return f"{CUT} {name(document, cutter)} cut out"


def paused_cut(document: Document, base: int) -> str:
    return f"Paused · {name(document, base)} hidden"


def inside(count: int) -> str:
    return f"{count} inside" if count else ""


def nearest(document: Document, ident: int) -> str:
    """Said on the nearest visible row while the pointer is over a collapsed one."""
    return f"› {name(document, ident)}"


def combine_bar(count: int) -> str:
    noun = "object" if count == 1 else "objects"
    return f"Combine {count} {noun}"


def split_bar(name: str, count: int) -> str:
    """Split mode's bar, and its Undo step: "Split Raccoons into 3"."""
    return f"Split {name} into {count}"


SPLIT_HINT = "Click each one · drag from a part to repaint it, across the object to cut"
SPLIT_WAITING = "Finding the parts…"
SPLIT_STEP = "split step"
SPLIT_MARK = "●"
SPLIT_REST = "○"


def other_shape(shape: int, shapes: int) -> str:
    """The bar's button: "Other shape · 2 of 3"."""
    return f"Other shape · {shape} of {shapes}"


class SplitPlace(Enum):
    """Where the pointer is in Split mode: what a click or a drag from there does."""

    MARK = "mark"
    REST_MARK = "rest mark"
    SPECK = "speck"
    PART = "part"
    OUTSIDE = "outside"


def split_failed(cause: str) -> str:
    """Why Split's parts didn't come: the worker's own words."""
    return f"{WARNING} Couldn't work out the parts: {cause}"


def split_badge(place: SplitPlace, part: int = 0, shapes: int = 0) -> Badge | None:
    """Split mode's badge: what a click here does, and a drag from here. ``shapes`` is
    how many shapes SAM offered a mark: with more than one, a right-click switches."""
    if place is SplitPlace.MARK:
        return Badge(SPLIT_MARK, "Remove this mark",
                     "right-click for another shape" if shapes > 1 else "")
    if place is SplitPlace.REST_MARK:
        return Badge(SPLIT_REST, "Keep this part")
    if place is SplitPlace.SPECK:
        return Badge(SPLIT_MARK, "Make this its own part")
    if place is SplitPlace.PART:
        return Badge(SPLIT_MARK, "Split here", f"drag to give to part {part}")
    return Badge(CUT, "Drag across the object to cut it")


def find_failed(cause: str) -> str:
    return f"{WARNING} {cause}"


def brush_badge(sign: PaintSign, edge: Edge) -> str:
    """The pill by Edit shape's brush ring: ＋ or −, and "whole disc" while Shift is held."""
    glyph = KEEP if sign is PaintSign.IN else CUT
    return f"{glyph} whole disc" if edge is Edge.EXACT else glyph


def snap_failed(cause: str) -> str:
    """Said when a stroke's edges couldn't be followed: it stays as the brush painted it."""
    return f"{WARNING} Painted the whole disc: couldn't follow the edges ({cause})"
