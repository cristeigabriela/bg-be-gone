"""What a Segment click, drag or row action will do, decided before it happens.

The canvas and the Objects list both ask this module, so the badge, the
outline, the menu and the click itself always agree. Controller resolves
the pointer against one document: the target order, the walk, Ctrl's base
and cutter, and a press frozen until release.

Widget positions are in widget pixels; source positions are image pixels,
possibly fractional, floored to a pixel here.
"""
from __future__ import annotations

from dataclasses import (
    dataclass,
)
from enum import Enum
from math import dist, floor
from typing import (
    Union,
)

from segment_document import (
    WHOLE_PHOTO,
    Chosen,
    CutRefusedError,
    Document,
    Eye,
    Refusal,
)

WALK_RADIUS_PX = 6
"""A walked-to level lasts until the pointer moves this far, in widget pixels."""

BOX_LATCH_PX = 12
"""A press becomes a box once it moves this far along either widget axis."""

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
    """Ask SAM for an object: at ``point``, or in ``box``; cut from ``base`` if it's set."""

    point: Pixel
    base: int | None = None
    box: tuple[int, int, int, int] | None = None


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

    def leave(self) -> None:
        self.walked = None

    def escape(self) -> None:
        self.armed = Armed.NOTHING
        self.press = None
        self.leave()

    def _stack(self, widget: Widget, point: Pixel) -> tuple[int, ...]:
        """The canvas objects at a pixel, largest first; drops a walk that no longer holds."""
        ids: tuple[int, ...] = self.doc.geometry.stack(*point)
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
            base = self._base(self.doc.geometry.stack(*point)) if keys is Keys.CTRL else None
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
        return base in self.doc.geometry.stack(*point) and self.doc.eye(base) is Eye.ON

    def release(self, widget: Widget, source: Source) -> Action | None:
        """The press's action, if what it promised still holds; never a different target."""
        press = self.press
        action = self.motion(widget, source)
        self.press = None
        self.leave()
        if press is None or action is None:
            return None
        point = press.point
        stack = self.doc.geometry.stack(*point)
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
