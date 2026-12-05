"""Every key the window names is in braces, so keycaps.py draws it as a cap.

A key named in plain text ("Esc cancels Split") shows as plain words beside
hints whose keys are caps. This reads the window's strings, docstrings and
comments aside, and fails on a key name outside braces, and on braces that
look like keys but aren't ones keys.py knows (a typo, or a key it lacks).

NOTE: a letter key inside a sentence ("E to edit shape") reads like any capital
word ("A click"), so only named keys (Esc, Ctrl, Space...) and a tooltip's
closing key ("Smaller brush · [") are caught. A new letter hint needs its braces
by eye.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import keys

SRC = Path(__file__).resolve().parent.parent / "src" / "bgbg"

# Not the window's own text: the automation server's key table, the terminal
# setup (setupcli), which can't draw a cap, and the models' code.
SKIPPED = ("automation.py", "setupcli.py", "keys.py")
SKIPPED_DIRS = ("birefnet", "mobilesam", "sam2_image", "vitmatte")

# The old Segment page in app.py: built, never shown (its NOTE in app.py), and
# going away with its code.
OLD_SEGMENT_PAGE = {
    "Click to add · Ctrl-click to remove · or drag a box  —  Enter: done · Esc: cancel",
    "Replace the object with the refined one (Enter)",
    "Leave the object as it was (Esc)",
    "Export the picked objects (Ctrl+S)",
    "Tip: hold Space to pan · click to keep objects · in Click to select, "
    "drag a box around an object, and Ctrl-click removes",
    "Refined (the model is %d%% sure) — Done or Enter keeps it, "
    "Ctrl+Z steps back, Esc puts it back.",
    "Refining: click to add, Ctrl-click to remove, or drag a box. "
    "Enter when done, Esc to leave it as it was.",
    "Finish refining first: Enter keeps it, Esc leaves it as it was.",
    "Drag a box around an object, or click it (Ctrl-click or right-click removes).",
}

# A key as GTK names it in a shortcut's trigger ("Return", "F1"), or one with
# modifiers ("<Control>z"): GTK reads these, nobody sees them.
TRIGGER = re.compile(r"^(<\w+>)*(Return|Escape|KP_Enter|Tab|F\d{1,2}|\w)$")

KEY_WORD = re.compile(
    r"\b(Esc|Enter|Return|Ctrl|Shift|Alt|Space|Tab|Backspace|F\d{1,2}|Page Up|Page Down)\b"
)
# A tooltip's key at its end, after " · " or in brackets: "Smaller brush · [", "(R)".
LONE_KEY = re.compile(r"· [A-Z0-9\[\]\\]$|\([A-Z0-9\\]\)|\(\\ key\)")
BRACE = re.compile(r"\{([^{}]+)\}")


def _not_text(tree: ast.AST) -> set[int]:
    """The ids of strings that aren't the window's text: docstrings, strings standing
    alone as comments, and the key handed to keys.cap(), which is a key already."""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            out.add(id(node.value))
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
            if name == "cap":
                out.update(id(arg) for arg in node.args)
    return out


def _strings(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    skip = _not_text(tree)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip:
            found.append((node.lineno, node.value))
    return found


def _files() -> list[Path]:
    return [
        path
        for path in sorted(SRC.rglob("*.py"))
        if path.name not in SKIPPED and not set(path.relative_to(SRC).parts) & set(SKIPPED_DIRS)
    ]


def _without_keys(text: str) -> str:
    """The text with its keys taken out: what's left must name none."""
    return "".join(part.text for part in keys.parse(text) if isinstance(part, keys.Text))


def test_the_window_names_every_key_in_braces() -> None:
    plain = []
    for path in _files():
        for line, text in _strings(path):
            if text in OLD_SEGMENT_PAGE or TRIGGER.match(text):
                continue
            rest = _without_keys(text)
            if KEY_WORD.search(rest) or LONE_KEY.search(rest):
                plain.append(f"{path.relative_to(SRC)}:{line}: {text!r}")
    assert not plain, (
        "these name a key in plain text: write it in braces, '{Esc} cancels', "
        "so it shows as a keycap (keys.py):\n" + "\n".join(plain)
    )


def test_every_brace_that_names_a_key_is_one_keys_knows() -> None:
    unknown = []
    for path in _files():
        for line, text in _strings(path):
            for match in BRACE.finditer(text):
                names = match.group(1).split(keys.JOIN)
                looks_like_keys = any(KEY_WORD.fullmatch(name) for name in names) or len(names) > 1
                if looks_like_keys and not all(keys.is_key(name) for name in names):
                    unknown.append(f"{path.relative_to(SRC)}:{line}: {match.group(0)}")
    assert not unknown, (
        "these braces would show as plain text, braces and all: name each key as keys.NAMED "
        "does, or add it there:\n" + "\n".join(unknown)
    )


RETURN = re.compile(r"\bReturn\b")


def test_the_window_calls_the_enter_key_enter() -> None:
    """One key, one name: what the window shows says Enter, never Return.

    GTK's own trigger names ("<Control>Return") stay: GTK reads them, nobody sees them.
    """
    returns = []
    for path in _files():
        for line, text in _strings(path):
            if text in OLD_SEGMENT_PAGE or TRIGGER.match(text):
                continue
            if RETURN.search(text):
                returns.append(f"{path.relative_to(SRC)}:{line}: {text!r}")
    assert not returns, "the key is Enter wherever the window names it:\n" + "\n".join(returns)
