"""A hint's keys, written in braces: "{Esc} cancels Split", "{Ctrl+Z} steps back".

Every sentence that tells someone to press a key writes the key this way, so
the window can draw it as a keycap (keycaps.py) and everything else can read
the plain sentence ("Esc cancels Split"): tests, tooltips' text, screen readers.

A brace holds one key or a combination joined by "+", named as the key's top
says: Esc, Enter, Ctrl, Shift, Space, Z, \\. Only a key's name makes a key, so a
brace in a file or an object's name ("{name}_nobg", "Group {2024}") stays text.
tests/test_keycaps_scan.py fails on a key named outside braces in the window's text.

Standard library only, so the Segment page's words (segment_words.py) can use it
without GTK.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN = re.compile(r"\{([^{}]+)\}")
JOIN = "+"
"""Between the keys of a combination, in the plain sentence and between its caps."""

NAMED = frozenset(
    {
        "Esc",
        "Enter",
        "Tab",
        "Space",
        "Backspace",
        "Delete",
        "Insert",
        "Home",
        "End",
        "Page Up",
        "Page Down",
        "Up",
        "Down",
        "Left",
        "Right",
        "Ctrl",
        "Shift",
        "Alt",
        "Super",
        *(f"F{n}" for n in range(1, 13)),
    }
)
"""The keys named by a word. Any other key is one character, as its top shows it:
"Z", "1", "[", "\\"; never a lowercase letter, which a key's top doesn't show.

One key, one name: Enter, never Return, though GTK's triggers say Return."""


def is_key(name: str) -> bool:
    if name in NAMED:
        return True
    return len(name) == 1 and not name.islower() and not name.isspace()


@dataclass(frozen=True)
class Text:
    """A run of the sentence's own words."""

    text: str


@dataclass(frozen=True)
class Keys:
    """One key, or a combination pressed together: ("Ctrl", "Z")."""

    names: tuple[str, ...]

    @property
    def text(self) -> str:
        return JOIN.join(self.names)


Part = Text | Keys


def cap(keys: str) -> str:
    """A key in a hint, for an f-string: f"Undo {label} · {cap('Ctrl+Z')}"."""
    return "{" + keys + "}"


def parse(hint: str) -> tuple[Part, ...]:
    """The hint's words and keys, in order: "{Esc} cancels" is (Keys(("Esc",)), Text(" cancels")).

    A brace that doesn't hold keys ("{name}", "{Ctrl+}"), or one left open, is just text.
    """
    parts: list[Part] = []
    at = 0
    for match in _TOKEN.finditer(hint):
        names = tuple(match.group(1).split(JOIN))
        if not all(is_key(name) for name in names):
            continue  # stays in the text around it: ``at`` doesn't move past it
        if match.start() > at:
            parts.append(Text(hint[at : match.start()]))
        parts.append(Keys(names))
        at = match.end()
    if at < len(hint):
        parts.append(Text(hint[at:]))
    return tuple(parts)


def plain(hint: str) -> str:
    """The sentence as it reads aloud: "{Ctrl+Z} steps back" is "Ctrl+Z steps back"."""
    return "".join(part.text for part in parse(hint))


def has_keys(hint: str) -> bool:
    return any(isinstance(part, Keys) for part in parse(hint))
