"""What a Segment click, drag or row action will do, decided before it happens.

The canvas and the Objects list both ask this module, so the badge, the
outline, the menu and the click itself always agree. Controller resolves
the pointer against one document: the target order, the walk, Ctrl's base
and cutter, and a press frozen until release.

SegmentSession binds those actions to one image's history, finds included.

Widget positions are in widget pixels; source positions are image pixels,
possibly fractional, floored to a pixel here.
"""
from __future__ import annotations

from collections.abc import (
    Callable,
    Mapping,
    Sequence,
)
from dataclasses import (
    dataclass,
    replace,
)
from enum import Enum
from hashlib import sha256
from math import dist, floor
from pathlib import Path
from typing import (
    Any,
    Union,
)
from uuid import uuid4

import tempfiles
from segment_document import (
    WHOLE_PHOTO,
    AcceptedEdge,
    Alpha,
    Chosen,
    CutRefusedError,
    Document,
    Draft,
    Eye,
    PointSign,
    Prompt,
    Refusal,
    Row,
    SegmentDocumentError,
    Touched,
    shared_pixels,
)
from segment_geometry import HitMask
from segment_history import (
    Command,
    Empty,
    FindAll,
    History,
    Outcome,
    PendingFind,
    Rejected,
    Scan,
    Slot,
    Status,
    Ticket,
)
from segment_recipe import (
    AssetStore,
    Recipe,
    compile_recipe,
    own_alpha,
)

WALK_RADIUS_PX = 6
"""A walked-to level lasts until the pointer moves this far, in widget pixels."""

BOX_LATCH_PX = 12
"""A press becomes a box once it moves this far along either widget axis."""

REFIND_MATCH_PERCENT = 90
"""A find covering this much of a known row, and it of the find, asks Replace or Keep separate."""

# A position in widget pixels, a position in source pixels, and a source pixel.
Widget = tuple[float, float]
Source = tuple[float, float]
Pixel = tuple[int, int]


class Keys(Enum):
    """The modifier held with a press or a hover."""

    PLAIN = "plain"
    # Cut instead of keep: Ctrl is the minus key everywhere.
    CTRL = "ctrl"


class Armed(Enum):
    """Whether N armed the next click or box as a fresh find."""

    NOTHING = "nothing"
    NEW_FIND = "new find"


class Drag(Enum):
    """What a press has become so far."""

    CLICK = "click"
    BOX = "box"


@dataclass(frozen=True)
class SetEye:
    """Keep or un-keep a row. ``inside`` names the kept whole a walked-to part is in."""

    row: int
    eye: Eye
    inside: int | None = None

    def apply(self, document: Document) -> None:
        document.set_eye(self.row, self.eye)


@dataclass(frozen=True)
class AcceptEdges:
    """Rows take a refine's edges (segment_document.AcceptedEdge): one Undo step."""

    edges: tuple[tuple[int, AcceptedEdge], ...]

    def apply(self, document: Document) -> None:
        document.accept_edges(dict(self.edges))


@dataclass(frozen=True)
class CutTarget:
    """Cut ``cutter`` out of ``base``, before it has a cut id."""

    base: int
    cutter: int
    chosen: Chosen

    def bind(self, relation: int) -> AddCut:
        return AddCut(relation, self.base, self.cutter, self.chosen)


@dataclass(frozen=True)
class AddCut:
    relation: int
    base: int
    cutter: int
    chosen: Chosen

    def apply(self, document: Document) -> None:
        refusal = document.cut_refusal(self.base, self.cutter, self.chosen)
        if refusal is None and document.eye(self.base) is Eye.OFF:
            refusal = Refusal.BASE_HIDDEN
        if refusal is not None:
            raise CutRefusedError(self.base, self.cutter, refusal)
        document.add_cut(self.relation, self.base, self.cutter)


@dataclass(frozen=True)
class Restore:
    """Put cuts back in their base."""

    base: int
    relations: tuple[int, ...]

    def apply(self, document: Document) -> None:
        document.restore(self.base, self.relations)


@dataclass(frozen=True)
class Find:
    """Ask SAM for an object: at ``point``, or in ``box``; cut from ``base`` if it's set.

    ``prompts`` are a draft's ＋ and − points, kept with Keep; with them,
    ``point`` only says where the find's marker goes.
    """

    point: Pixel
    base: int | None = None
    box: tuple[int, int, int, int] | None = None
    prompts: tuple[Prompt, ...] = ()


@dataclass(frozen=True)
class Blocked:
    """Nothing will happen, and why."""

    reason: Refusal


# What the pointer would do: its badge, its outline, and its click.
Action = Union[
    SetEye,
    CutTarget,
    Restore,
    Find,
    Blocked,
]


@dataclass(frozen=True)
class Walk:
    """A level chosen by Shift+scroll or Up/Down, held while the pointer stays near ``anchor``."""

    row: int
    anchor: Widget


@dataclass
class Press:
    """A press, frozen: what it promised, and what must still hold at release."""

    widget: Widget
    point: Pixel
    action: Action
    keys: Keys
    # The cut base under the press, which a Ctrl box keeps.
    base: int | None
    drag: Drag = Drag.CLICK
    # The other eyes an eye change promised to change too.
    links: tuple[int, ...] = ()


class Controller:
    """Resolves the pointer against one document."""

    def __init__(self, document: Document) -> None:
        self.doc = document
        self.armed = Armed.NOTHING
        self.walked: Walk | None = None
        self.press: Press | None = None
        # The canvas's own shapes for a click, with the document they're for: a refined
        # object's pixels of at least HALF, as Source outlines it. The document keeps its
        # hard masks; these count only while ``doc`` is that document.
        self.hit_shapes: tuple[Document, Mapping[int, HitMask]] | None = None

    def leave(self) -> None:
        self.walked = None

    def escape(self) -> None:
        self.armed = Armed.NOTHING
        self.press = None
        self.leave()

    def stack_at(self, point: Pixel) -> tuple[int, ...]:
        """The canvas objects at a pixel, largest first: a refined one where its edge is at
        least HALF (hit_shapes), the rest by their hard masks."""
        ids: tuple[int, ...] = self.doc.geometry.stack(*point)
        known = self.hit_shapes
        if known is None or known[0] is not self.doc or not known[1]:
            return ids
        shapes = known[1]
        x, y = point
        return tuple(ident for ident in self.doc.geometry.order
                     if (shapes[ident].covers(x, y) if ident in shapes else ident in ids))

    def _stack(self, widget: Widget, point: Pixel) -> tuple[int, ...]:
        """The canvas objects at a pixel, largest first; drops a walk that no longer holds."""
        ids = self.stack_at(point)
        if self.walked is not None:
            moved = dist(widget, self.walked.anchor) > WALK_RADIUS_PX
            if moved or self.walked.row not in ids:
                self.leave()
        return ids

    def walk(self, widget: Widget, source: Source, step: int) -> None:
        """Step through the stack at the pointer, from the kept base or the top."""
        point = floor(source[0]), floor(source[1])
        ids = self._stack(widget, point)
        if ids and self.press is None:
            current = self.walked.row if self.walked is not None else self._base(ids)
            index = ids.index(current) if current in ids else 0
            self.walked = Walk(ids[(index + step) % len(ids)], widget)

    def _base(self, ids: tuple[int, ...]) -> int | None:
        """The largest kept object in a stack, else Whole photo if it's kept."""
        for ident in ids:
            if self.doc.eye(ident) is Eye.ON:
                return ident
        return WHOLE_PHOTO if self.doc.photo is Eye.ON else None

    def target(self, widget: Widget, source: Source, keys: Keys = Keys.PLAIN) -> Action:
        """What a press here would do now. During a press, what it is doing."""
        if self.press is not None:
            return self._dragged(self.press, widget, source)
        x, y = source
        if not (0 <= x < self.doc.width and 0 <= y < self.doc.height):
            self.leave()
            return Blocked(Refusal.OUTSIDE_PHOTO)
        point = floor(x), floor(y)
        ids = self._stack(widget, point)
        walked = self.walked.row if self.walked is not None else None
        base = self._base(ids)
        if keys is Keys.CTRL:
            return self._cut_target(point, ids, walked, base)
        if self.armed is Armed.NEW_FIND:
            return Find(point)
        if walked is None:
            restore = self.doc.restore_at(*point)
            if restore:
                return Restore(*restore)
        if walked is not None:
            row = walked
        elif base in ids:
            row = base
        elif ids:
            row = ids[0]
        else:
            return Find(point)
        if self.doc.eye(row) is Eye.ON:
            return SetEye(row, Eye.OFF)
        inside = base if base in ids and ids.index(base) < ids.index(row) else None
        return SetEye(row, Eye.ON, inside)

    def _cut_target(self, point: Pixel, ids: tuple[int, ...], walked: int | None,
                    base: int | None) -> Action:
        """Ctrl: the base is the largest kept object; the cutter, a walked level or the next one."""
        if base is None:
            return Blocked(Refusal.NOTHING_TO_CUT)
        if self.armed is Armed.NEW_FIND:
            return Find(point, base)
        if walked is not None:
            refusal = self.doc.cut_refusal(base, walked, Chosen.BY_HAND)
            return Blocked(refusal) if refusal else CutTarget(base, walked, Chosen.BY_HAND)
        below_base = 0 if base == WHOLE_PHOTO else ids.index(base) + 1
        for cutter in ids[below_base:]:
            if self.doc.cut_refusal(base, cutter, Chosen.AUTOMATICALLY) is None:
                return CutTarget(base, cutter, Chosen.AUTOMATICALLY)
        return Find(point, base)

    def begin(self, widget: Widget, source: Source, keys: Keys = Keys.PLAIN,
              count: int = 1) -> None:
        """A press: freeze what it does. The second press of a double-click does nothing."""
        self.press = None
        if count != 1:
            return
        action = self.target(widget, source, keys)
        x, y = source
        if 0 <= x < self.doc.width and 0 <= y < self.doc.height:
            point = floor(x), floor(y)
            base = self._base(self.stack_at(point)) if keys is Keys.CTRL else None
            self.press = Press(widget, point, action, keys, base)
            if isinstance(action, SetEye):
                self.press.links = self.doc.eye_links(action.row, action.eye)
            self.armed = Armed.NOTHING

    def motion(self, widget: Widget, source: Source) -> Action | None:
        """What the press would do if released here; None without a press."""
        if self.press is None:
            return None
        return self._dragged(self.press, widget, source)

    def _dragged(self, press: Press, widget: Widget, source: Source) -> Action:
        moved = max(abs(now - then) for now, then in zip(widget, press.widget))
        if moved >= BOX_LATCH_PX:
            press.drag = Drag.BOX
        if press.drag is Drag.CLICK:
            return press.action
        if press.keys is Keys.CTRL and not self._live_base(press.base, press.point):
            return Blocked(Refusal.NOTHING_TO_CUT)
        x = max(0, min(self.doc.width, floor(source[0])))
        y = max(0, min(self.doc.height, floor(source[1])))
        x0, y0 = press.point
        box = min(x, x0), min(y, y0), max(x, x0), max(y, y0)
        return Find(press.point, press.base, box)

    def _live_base(self, base: int | None, point: Pixel) -> bool:
        """Whether a frozen cut base is still kept, and still under the press."""
        if base is None:
            return False
        if base == WHOLE_PHOTO:
            return self.doc.photo is Eye.ON
        return base in self.stack_at(point) and self.doc.eye(base) is Eye.ON

    def release(self, widget: Widget, source: Source) -> Action | None:
        """The press's action, if what it promised still holds; never a different target."""
        press = self.press
        action = self.motion(widget, source)
        self.press = None
        self.leave()
        if press is None or action is None:
            return None
        point = press.point
        stack = self.stack_at(point)
        if isinstance(action, SetEye):
            same_links = self.doc.eye_links(action.row, action.eye) == press.links
            if action.row in stack and self.doc.eye(action.row) != action.eye and same_links:
                return action
        elif isinstance(action, CutTarget):
            if action.cutter in stack and self._live_base(action.base, point):
                refusal = self.doc.cut_refusal(action.base, action.cutter, action.chosen)
                return Blocked(refusal) if refusal else action
        elif isinstance(action, Restore):
            if self.doc.restore_at(*point) == (action.base, action.relations):
                return action
        elif isinstance(action, Find) and action.base is not None:
            if self._live_base(action.base, point):
                return action
        else:
            return action
        return Blocked(Refusal.TARGET_CHANGED)


PREVIEW_CUT = -1
"""The id a cut gets in a preview of the cut, before the history allocates its own."""


def proposed(document: Document, action: Action | AddCut) -> Document | None:
    """The document as ``action`` would leave it, for its hatch and its "still kept by".

    None for an action whose shape only the worker can tell (a find), or a
    Blocked one. Compare the two with Document.effect_at, or render both
    recipes' effect (segment_render.render_effect) for the hatch.

    Raises:
        CutRefusedError: the document changed since the action was resolved.
    """
    if isinstance(action, CutTarget):
        action = action.bind(PREVIEW_CUT)
    if not isinstance(action, (SetEye, AddCut, Restore)):
        return None
    after = document.clone()
    action.apply(after)
    return after


class MissingCutIdError(SegmentDocumentError):
    def __init__(self, base: int) -> None:
        super().__init__(f"a find cut from {base} needs a reserved cut id")
        self.base = base


class UnknownMatchError(SegmentDocumentError):
    def __init__(self, ident: int, matches: tuple[int, ...]) -> None:
        super().__init__(f"object {ident} is not one of the matches {matches}")
        self.ident = ident
        self.matches = matches


class UnknownActionError(SegmentDocumentError):
    def __init__(self, action: object) -> None:
        super().__init__(f"no command for pick action {action!r}")
        self.action = action


class Reuse(Enum):
    """What a find that matches a known row does to that row's shape."""

    KEEP_SHAPE = "keep shape"
    REPLACE_SHAPE = "replace shape"


@dataclass(frozen=True)
class Found:
    """A find's answer, ready to apply: a new row, or a known one it found again."""

    request: Find
    row: Row
    existing: int | None
    relation: int | None
    reuse: Reuse = Reuse.KEEP_SHAPE

    def apply(self, document: Document) -> None:
        staged = document.clone()
        self._apply(staged)
        document.adopt(staged)

    def _apply(self, document: Document) -> None:
        base = self.request.base
        if base is not None and document.eye(base) is Eye.OFF:
            raise CutRefusedError(base, self.row.id, Refusal.BASE_HIDDEN)
        if self.existing is None:
            # A Ctrl find's object is a cutter, not kept on its own.
            eye = Eye.OFF if base is not None else Eye.ON
            document.add(replace(self.row, eye=eye, touched=Touched.WORKED_ON))
            target = self.row.id
        else:
            target = self.existing
            if self.reuse is Reuse.REPLACE_SHAPE:
                document.replace(target, self.row.mask, self.row.alpha, self.row.asset)
                document.remember_draft(target, self.row.draft)
            if base is None:
                document.set_eye(target, Eye.ON)
        if base is not None:
            refusal = document.cut_refusal(base, target, Chosen.AUTOMATICALLY)
            if refusal:
                raise CutRefusedError(base, target, refusal)
            if self.relation is None:
                raise MissingCutIdError(base)
            document.add_cut(self.relation, base, target)


@dataclass(frozen=True)
class ChooseMatch:
    """A find close to known rows: Replace one of ``existing``, or keep it ``separate``."""

    existing: tuple[int, ...]
    separate: Found

    def replace(self, ident: int) -> Found:
        if ident not in self.existing:
            raise UnknownMatchError(ident, self.existing)
        return replace(self.separate, existing=ident, reuse=Reuse.REPLACE_SHAPE)


def found(document: Document, request: Find, row: Row,
          relation: int | None = None) -> Found | ChooseMatch | Blocked:
    """Classify a find's answer against the document as it was at the find's slot.

    The same pixels as a known row reuse it. A near match, at
    REFIND_MATCH_PERCENT both ways, asks. Anything else is a new row.
    """
    seed = request.point if request.box is None else None
    if not row.mask.area or (seed is not None and not row.mask.covers(*seed)):
        return Blocked(Refusal.NO_SEPARATE_SHAPE if request.base is not None
                       else Refusal.NOTHING_FOUND)
    if request.base is not None and relation is None:
        raise MissingCutIdError(request.base)
    action = Found(request, row, existing=None, relation=relation)
    exact = document.matches(row.mask, seed)
    near = []
    if exact and exact[0] == request.base:
        # A Ctrl find that found its base again: the base is never its own cut.
        return Blocked(Refusal.NO_SEPARATE_SHAPE)
    if exact:
        action = replace(action, existing=exact[0])
    else:
        for ident in document.geometry.order:
            if ident == request.base:
                continue
            old = document.hard(ident)
            if seed is not None and not old.covers(*seed):
                continue
            shared = shared_pixels(old, row.mask)
            if 100 * shared >= REFIND_MATCH_PERCENT * max(old.area, row.mask.area):
                near.append(ident)
    if request.base is not None:
        base = request.base
        if (base != WHOLE_PHOTO and base not in document.rows) or document.eye(base) is Eye.OFF:
            return Blocked(Refusal.TARGET_CHANGED)
        trial = document.clone()
        try:
            action._apply(trial)
        except CutRefusedError as error:
            return Blocked(error.refusal)
    return ChooseMatch(tuple(near), action) if near else action


class SegmentSession:
    """Binds the canvas and the row actions to one image's history."""

    def __init__(self, document: Document) -> None:
        self.history = History(document)
        self.pointer = Controller(self.history.document)
        self.publish()

    def publish(self) -> None:
        """Point the pointer at the current document, its geometry worked out."""
        document = self.history.document
        document.prepare()
        self.pointer.doc = document

    def _intent(self, action: Action | AddCut) -> PendingFind | Command | Rejected:
        if isinstance(action, Find):
            targets = (action.base,) if action.base not in (None, WHOLE_PHOTO) else ()
            return PendingFind(action, targets)
        if isinstance(action, Blocked):
            return Rejected(action.reason)
        if isinstance(action, CutTarget):
            action = action.bind(self.history.allocate_id())
        if isinstance(action, AddCut):
            return Command(action.apply, (action.base, action.cutter))
        if isinstance(action, Restore):
            return Command(action.apply, (action.base,))
        if isinstance(action, SetEye):
            return Command(action.apply, (action.row,))
        raise UnknownActionError(action)

    def dispatch(self, action: Action | AddCut | None) -> Slot | Rejected | None:
        """Do what a click or a row action resolved to: a slot in history, or why not."""
        if action is None:
            return None
        intent = self._intent(action)
        if isinstance(intent, Rejected):
            return intent
        if isinstance(intent, PendingFind):
            return self.history.reserve(intent)
        return self.record(intent)

    def record(self, command: Command) -> Slot:
        slot = self.history.record(command)
        self.publish()
        return slot

    def wait_for_scan(self, scan: Slot, widget: Widget, source: Source,
                      keys: Keys = Keys.PLAIN, armed: Armed = Armed.NOTHING) -> Slot:
        """Hold a click made while ``scan`` runs, to resolve against the scene it leaves."""
        def resolve(document: Document, point: Source) -> PendingFind | Command | Rejected:
            cursor = Controller(document)
            cursor.armed = armed
            return self._intent(cursor.target(widget, point, keys))
        return self.history.pick_after(scan, source, resolve)

    def scan(self, request: object) -> Slot:
        return self.history.reserve(FindAll(request))

    def finish_scan(self, ticket: Ticket, records: Sequence[Mapping[str, Any]]) -> Outcome:
        """Adopt a Find all's objects, from the worker's publish_mask records."""
        slot = self.history.active(ticket)
        if slot is None or not isinstance(slot.intent, FindAll):
            return Outcome.IGNORED
        candidates = tuple(self._row(record) for record in records)
        done = self.history.finish(ticket, Scan(candidates))
        self.publish()
        return done

    def _row(self, record: Mapping[str, Any]) -> Row:
        ident = self.history.allocate_id()
        return Row.from_record(ident, f"Object {ident}", record)

    def finish_find(self, ticket: Ticket,
                    answer: Row | Mapping[str, Any] | None) -> Outcome:
        """Fill a find's slot with its object (a row or a publish_mask record), or nothing."""
        slot = self.history.active(ticket)
        if slot is None or not isinstance(slot.intent, PendingFind):
            return Outcome.IGNORED
        if answer is None:
            done = self.history.finish(ticket, Empty.NOTHING_FOUND)
            self.publish()
            return done
        request = slot.intent.request
        if not isinstance(request, Find):
            return Outcome.IGNORED
        row = answer if isinstance(answer, Row) else self._row(answer)
        prompts = request.prompts
        if not prompts and request.box is None:
            prompts = (Prompt(PointSign.PLUS, *request.point),)
        row = replace(row, draft=Draft(prompts=prompts, box=request.box))
        relation = self.history.allocate_id() if request.base is not None else None
        action = found(self.history.before(slot), request, row, relation)
        if isinstance(action, ChooseMatch):
            return self.history.offer(ticket, action)
        if isinstance(action, Blocked):
            done = self.history.finish(ticket, Rejected(action.reason))
        else:
            done = self.history.finish(ticket, self._command(action))
        self.publish()
        return done

    def _command(self, action: Found) -> Command:
        targets = tuple(ident for ident in (action.existing, action.request.base)
                        if ident not in (None, WHOLE_PHOTO))
        return Command(action.apply, targets)

    def choose(self, slot: Slot, use: int | None) -> Outcome:
        """Answer a re-find's choice: the id of a row to Replace, the new row's id, or None.

        The new row's id keeps it separate; None drops the find from history.
        """
        choice = slot.answer
        if slot.status is not Status.CHOOSING or not isinstance(choice, ChooseMatch):
            return Outcome.IGNORED
        if use is None:
            done = self.history.cancel(slot)
        else:
            action = choice.separate if use == choice.separate.row.id else choice.replace(use)
            done = self.history.choose(slot, self._command(action))
        self.publish()
        return done

    def cancel(self, slot: Slot) -> Outcome:
        canceled = self.history.cancel(slot)
        self.publish()
        return canceled

    def undo(self) -> Ticket | None:
        ticket = self.history.undo()
        self.publish()
        return ticket

    def redo(self) -> Slot | None:
        slot = self.history.redo()
        self.publish()
        return slot


PREVIEW_PNG = "fast"
"""seg_render's "png" for a file only the window reads: compressed less (worker.Png.FAST)."""

ATTEMPT_TAG_LENGTH = 8
"""Hex digits of a random tag in each attempt's file name, so no two attempts share one."""


class ImageState(Enum):
    """Whether the image a Renders draws is still open."""

    OPEN = "open"
    # Closed: its files are gone, and late replies only delete theirs.
    CLOSED = "closed"


class Purpose(Enum):
    """What a render is for. Each keeps its own newest attempt and its own shown file."""

    # Result, as Save would write it.
    RESULT = "result"
    # The hatch of the action under the pointer.
    HATCH = "hatch"


class Rendered(Enum):
    """What a render's reply did."""

    # It is the newest attempt: show it.
    SHOWN = "shown"
    # A newer change superseded it, or the image closed: its file is gone.
    STALE = "stale"
    # The newest attempt failed or was canceled; asking again sends it again.
    FAILED = "failed"


@dataclass(frozen=True)
class Output:
    """How Result is composited: ``background`` as seg_render's "bg", and its blur strength.

    ``colors`` asks for a refined Result's colors under its soft edge
    (seg_render's "colors"): the count of seg_colors answers so far, so a
    render after one reads the colors it brought. None for none.
    """

    background: str = "transparent"
    blur: int | None = None
    colors: int | None = None


@dataclass(frozen=True)
class RenderTicket:
    """One render attempt: its revision, the key of what it shows, and its own file."""

    image: object
    purpose: Purpose
    revision: int
    key: str
    output: str


@dataclass(frozen=True)
class RenderJob:
    """A seg_render request to send, without its id, and the ticket its reply must carry."""

    ticket: RenderTicket
    request: Mapping[str, Any]


@dataclass(frozen=True)
class RenderChange:
    """What a change means for the worker: an attempt to send, and an older one to cancel."""

    send: RenderJob | None = None
    cancel: RenderTicket | None = None


@dataclass
class _Lane:
    """One purpose's attempts: the key wanted now, the attempt in flight, the one shown."""

    wanted: str | None = None
    pending: RenderTicket | None = None
    shown: RenderTicket | None = None


class Renders:
    """One open image's renders: a revision per change, and only the newest is shown.

    A render's key names everything it shows: the recipe's digest (its
    crops, so a new matte too) and its output settings. A change asks for a
    new attempt only when the key changed, and supersedes the one in flight.

    Each attempt writes a file of its own, created by the worker and never
    rewritten, so a texture still loading from an older one never sees it change.

    A reply counts only for the newest attempt of its purpose. Any other's
    file is deleted when its reply comes, and a shown file when a newer one
    replaces it, or on close. An attempt the page takes back (withdraw, or a
    cancel) keeps its file until its reply: the worker may still be writing it.
    """

    def __init__(self, folder: Path, source: str, assets: AssetStore) -> None:
        self.folder = Path(folder)
        self.source = source
        self.assets = assets
        # Tickets from another image's renders never match this one's.
        self._image = object()
        self._revision = 0
        self._lanes = {purpose: _Lane() for purpose in Purpose}
        self._state = ImageState.OPEN

    def _ask(self, purpose: Purpose, key: str, suffix: str,
             request: Mapping[str, Any]) -> RenderChange:
        lane = self._lanes[purpose]
        if self._state is ImageState.CLOSED or key == lane.wanted:
            return RenderChange()
        superseded, lane.wanted, lane.pending = lane.pending, key, None
        if lane.shown is not None and key == lane.shown.key:
            # Back to what is shown, as after an eye toggled twice.
            return RenderChange(cancel=superseded)
        self._revision += 1
        tag = uuid4().hex[:ATTEMPT_TAG_LENGTH]
        output = self.folder / f"{purpose.value}-{self._revision}-{tag}{suffix}"
        ticket = RenderTicket(self._image, purpose, self._revision, key, str(output))
        lane.pending = ticket
        job = RenderJob(ticket, {**request, "output": str(output)})
        return RenderChange(job, superseded)

    def result(self, document: Document, output: Output = Output(),
               alpha_of: Callable[[Row], Alpha | None] = own_alpha) -> RenderChange:
        """Ask for Result as ``document`` now shows it. ``alpha_of`` as compile_recipe's."""
        recipe, settings = self._result_inputs(document, output, alpha_of)
        request = {"op": "seg_render", "recipe": recipe.to_json(), "input": self.source,
                   **settings}
        return self._ask(Purpose.RESULT, self._result_key(recipe, settings, output),
                         ".png", request)

    def result_key(self, document: Document, output: Output = Output(),
                   alpha_of: Callable[[Row], Alpha | None] = own_alpha) -> str:
        """The key ``result`` would give the same arguments: whether a render already
        shown is that one, without asking for it."""
        recipe, settings = self._result_inputs(document, output, alpha_of)
        return self._result_key(recipe, settings, output)

    @staticmethod
    def _result_key(recipe: Recipe, settings: Mapping[str, Any], output: Output) -> str:
        # Colors that landed since render the same request again: it reads newer ones.
        return _key(recipe.digest, sorted(settings.items()), output.colors)

    def _result_inputs(self, document: Document, output: Output,
                       alpha_of: Callable[[Row], Alpha | None]
                       ) -> tuple[Recipe, dict[str, Any]]:
        recipe = compile_recipe(document, self.assets, alpha_of)
        settings: dict[str, Any] = {"bg": output.background, "png": PREVIEW_PNG}
        if output.blur is not None:
            settings["blur"] = output.blur
        if output.colors is not None:
            settings["colors"] = True
        return recipe, settings

    def hatch(self, document: Document, after: Document,
              box: tuple[int, int, int, int] | None = None) -> RenderChange:
        """Ask for the hatch of turning ``document`` into ``after``, over ``box`` (x, y, w, h)."""
        now, then = compile_recipe(document, self.assets), compile_recipe(after, self.assets)
        request: dict[str, Any] = {"op": "seg_render", "recipe": now.to_json(),
                                   "proposed": then.to_json()}
        if box is not None:
            request["box"] = list(box)
        key = _key(now.digest, then.digest, box)
        return self._ask(Purpose.HATCH, key, ".effect8", request)

    def finish(self, ticket: RenderTicket, reply: Mapping[str, Any]) -> Rendered:
        """Take a render's last reply: seg_rendered or seg_effect, seg_canceled, or error."""
        lane = self._lanes[ticket.purpose]
        if (self._state is ImageState.CLOSED or ticket.image is not self._image
                or ticket != lane.pending):
            if lane.shown != ticket:
                _release(ticket.output)
            return Rendered.STALE
        lane.pending = None
        if reply.get("type") not in ("seg_rendered", "seg_effect"):
            # Nothing shows this key, so the same change asks again.
            lane.wanted = lane.shown.key if lane.shown is not None else None
            _release(ticket.output)
            return Rendered.FAILED
        if lane.shown is not None:
            _release(lane.shown.output)
        lane.shown = ticket
        return Rendered.SHOWN

    def withdraw(self, ticket: RenderTicket) -> None:
        """Take back the attempt in flight, unanswered: the same ask sends it again.

        Its file stays. The worker may still be writing it, so it goes with the
        request's last reply (SegmentPage._abandon).
        """
        lane = self._lanes[ticket.purpose]
        if ticket.image is not self._image or ticket != lane.pending:
            return
        lane.pending = None
        lane.wanted = lane.shown.key if lane.shown is not None else None

    def current(self, ticket: RenderTicket) -> bool:
        """Whether a shown render is still the newest, as after its texture loaded."""
        lane = self._lanes[ticket.purpose]
        return (self._state is ImageState.OPEN and lane.shown == ticket
                and lane.wanted == ticket.key)

    def shown(self, purpose: Purpose) -> RenderTicket | None:
        return self._lanes[purpose].shown

    def clear(self, purpose: Purpose) -> RenderChange:
        """Its view shows nothing now: the next ask sends, even for the key last shown.

        The attempt in flight comes back as the one to cancel; its reply is STALE.
        """
        lane = self._lanes[purpose]
        pending, lane.pending, lane.wanted = lane.pending, None, None
        if lane.shown is not None:
            _release(lane.shown.output)
            lane.shown = None
        return RenderChange(cancel=pending)

    def close(self) -> tuple[RenderTicket, ...]:
        """The image closed: delete shown files; returns the attempts still in flight, to cancel.

        Their replies, if they still come, are STALE and delete their files.
        """
        self._state = ImageState.CLOSED
        pending = []
        for lane in self._lanes.values():
            if lane.shown is not None:
                _release(lane.shown.output)
                lane.shown = None
            if lane.pending is not None:
                pending.append(lane.pending)
        return tuple(pending)


def _key(*parts: object) -> str:
    """A render key: what a render shows, as one string."""
    return sha256(repr(parts).encode()).hexdigest()


def _release(path: str) -> None:
    """Delete a render's file that nothing shows any more.

    A texture may still be loading from it: then it goes later (tempfiles).
    """
    tempfiles.remove(path)
