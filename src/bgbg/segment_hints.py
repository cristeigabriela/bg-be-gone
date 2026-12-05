"""Teaching that retires: Segment's hints, its first-use strip and its one-time toast.

A hint shows on the badge's second line while what it teaches is useful
there, one hint at a time. It retires after 3 uses of what it teaches or 8
showings, whichever comes first, and stays retired across launches. No
hint is ever triggered by an undo: an undo is often someone comparing.

Teaching keeps its counts as plain JSON-ready data, which the page stores
in settings.json under SETTINGS_KEY.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

SETTINGS_KEY = "segment_teaching"

RETIRE_AFTER_USES = 3
RETIRE_AFTER_SHOWINGS = 8

STRIP_TEXT = "Click an object, or drag a box around it"
CHANGED_TOAST = "Segment changed: one workspace, drag draws a box, {Space} pans"
CHANGED_BUTTON = "What's new"


class Hint(Enum):
    """A hint, by the sentence it shows."""

    CTRL_CUTS = "{Ctrl} cuts a part out"
    SHIFT_SCROLL = "{Shift}+scroll to choose"
    EDIT_SHAPE = "{E} to edit shape"
    SPACE_PANS = "{Space}+drag pans"
    NEW_FIND = "{N} finds a new object here"


class Lesson(Enum):
    """A one-time lesson: the first-use strip, or the "Segment changed" toast."""

    PENDING = "pending"
    DONE = "done"


class Tips(Enum):
    """Help's Hide tips: the hints, the strip and the toast all go."""

    SHOWN = "shown"
    HIDDEN = "hidden"


@dataclass
class _Count:
    uses: int = 0
    showings: int = 0

    @property
    def retired(self) -> bool:
        return self.uses >= RETIRE_AFTER_USES or self.showings >= RETIRE_AFTER_SHOWINGS


def _count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


@dataclass
class Teaching:
    """What the page has taught, and how often each gesture has been used."""

    counts: dict[Hint, _Count] = field(default_factory=lambda: {h: _Count() for h in Hint})
    tips: Tips = Tips.SHOWN
    strip: Lesson = Lesson.PENDING
    toast: Lesson = Lesson.PENDING
    # For the badge's compaction: plain keeps and un-keeps done so far.
    keeps: int = 0
    unkeeps: int = 0
    # The hint on screen now, so a showing counts once, not every frame.
    _showing: Hint | None = None

    @classmethod
    def load(cls, data: object) -> Teaching:
        """From settings.json's value; anything unreadable starts fresh."""
        teaching = cls()
        if not isinstance(data, Mapping):
            return teaching
        hints = data.get("hints")
        if isinstance(hints, Mapping):
            for hint in Hint:
                saved = hints.get(hint.name.lower())
                if isinstance(saved, Mapping):
                    teaching.counts[hint] = _Count(_count(saved.get("uses")),
                                                   _count(saved.get("showings")))
        teaching.tips = Tips.HIDDEN if data.get("tips") == Tips.HIDDEN.value else Tips.SHOWN
        teaching.strip = Lesson.DONE if data.get("strip") == Lesson.DONE.value else Lesson.PENDING
        teaching.toast = Lesson.DONE if data.get("toast") == Lesson.DONE.value else Lesson.PENDING
        teaching.keeps = _count(data.get("keeps"))
        teaching.unkeeps = _count(data.get("unkeeps"))
        return teaching

    def save(self) -> dict[str, Any]:
        return {
            "hints": {hint.name.lower(): {"uses": count.uses, "showings": count.showings}
                      for hint, count in self.counts.items()},
            "tips": self.tips.value,
            "strip": self.strip.value,
            "toast": self.toast.value,
            "keeps": self.keeps,
            "unkeeps": self.unkeeps,
        }

    def offer(self, *wanted: Hint) -> Hint | None:
        """The hint to show now, from those useful here, in their order; None if all retired.

        A new hint on screen counts as one showing.
        """
        chosen = None
        if self.tips is Tips.SHOWN:
            chosen = next((hint for hint in wanted if not self.counts[hint].retired), None)
        if chosen is not None and chosen is not self._showing:
            self.counts[chosen].showings += 1
        self._showing = chosen
        return chosen

    def used(self, hint: Hint) -> None:
        """Someone did what ``hint`` teaches."""
        self.counts[hint].uses += 1

    def kept(self) -> None:
        self.keeps += 1

    def unkept(self) -> None:
        self.unkeeps += 1

    def show_strip(self) -> bool:
        return self.tips is Tips.SHOWN and self.strip is Lesson.PENDING

    def finish_strip(self) -> None:
        """The first successful keep, or its ✕."""
        self.strip = Lesson.DONE

    def take_toast(self) -> bool:
        """Whether to show the one-time "Segment changed" toast now; only ever once."""
        if self.toast is Lesson.DONE:
            return False
        self.toast = Lesson.DONE
        return self.tips is Tips.SHOWN

    def hide_tips(self) -> None:
        self.tips = Tips.HIDDEN
        self._showing = None

    def show_again(self) -> None:
        """Help's Show hints again: every hint and the strip start over."""
        self.counts = {hint: _Count() for hint in Hint}
        self.tips = Tips.SHOWN
        self.strip = Lesson.PENDING
        self._showing = None
