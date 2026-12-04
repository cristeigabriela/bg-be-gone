"""Every size the app shows goes through bytesize.py, which counts 2^20 bytes to a MB.

A size formatted anywhere else can count in other units: GLib.format_size's
10^6 bytes to a MB made one Setup 180.9 MB in the update dialog and 172 MB in
the footer. This reads the source (as Python's syntax tree, not as text) and
names each place that formats a size itself.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "bgbg"
HELPER = SRC / "bytesize.py"
ELSEWHERE = Path(__file__).parent / "testdata" / "bytesize_elsewhere.py"

# Sizes formatted outside bytesize.py that are fine, by file and the function they're in.
ALLOWED = {
    # A worker log line, in exact MiB to match modelinfo's measured peaks.
    ("worker.py", "_make_room_for"),
}

# A unit right after a number: "MB", "GiB/s", but not "MBps".
_UNIT = r"\s*[KMG]i?B\b"
# A printf or str.format placeholder, then a unit: "%d MB", "%.1f GB", "{} KB".
_PLACEHOLDER_THEN_UNIT = re.compile(r"(%[-+ #0]*\d*(\.\d+)?[dfgis]|\{[^{}]*\})" + _UNIT)


class What(Enum):
    GLIB = "GLib.format_size called"
    LABELED = "a number labeled by hand"


@dataclass(frozen=True)
class Finding:
    path: Path
    line: int
    what: What

    def __str__(self) -> str:
        inside = self.path.is_relative_to(SRC)
        where = self.path.relative_to(SRC).as_posix() if inside else self.path.name
        return f"{where}:{self.line}: {self.what.value}: use bytesize.size_text"


def _labels_a_value(node: ast.JoinedStr) -> bool:
    """An f-string with a unit right after a value: f"{n / MIB:.1f} MB"."""
    pairs = zip(node.values, node.values[1:], strict=False)
    return any(
        isinstance(value, ast.FormattedValue)
        and isinstance(text, ast.Constant)
        and isinstance(text.value, str)
        and re.match(_UNIT, text.value) is not None
        for value, text in pairs
    )


def _what(node: ast.expr) -> What | None:
    if isinstance(node, ast.Call):
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        return What.GLIB if name in ("format_size", "format_size_full") else None
    if isinstance(node, ast.JoinedStr):
        return What.LABELED if _labels_a_value(node) else None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return What.LABELED if _PLACEHOLDER_THEN_UNIT.search(node.value) else None
    return None


def scan(path: Path) -> list[Finding]:
    """Each place in ``path`` that formats a size itself."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = []

    def visit(node: ast.AST, function: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name
        if isinstance(node, ast.expr) and (path.name, function) not in ALLOWED:
            what = _what(node)
            if what is not None:
                found.append(Finding(path, node.lineno, what))
        # An f-string's own text was checked with it: its parts aren't strings of their own.
        children = (
            [value for value in node.values if isinstance(value, ast.FormattedValue)]
            if isinstance(node, ast.JoinedStr)
            else ast.iter_child_nodes(node)
        )
        for child in children:
            visit(child, function)

    visit(tree, "")
    return found


def test_every_size_in_the_app_goes_through_bytesize():
    found = [
        finding for path in sorted(SRC.rglob("*.py")) if path != HELPER for finding in scan(path)
    ]
    assert not found, "a size formatted by hand can disagree with the rest:\n" + "\n".join(
        str(finding) for finding in found
    )


def test_the_scan_finds_each_way_of_formatting_a_size_elsewhere():
    lines = ELSEWHERE.read_text(encoding="utf-8").splitlines()
    expected = {
        (number, line.split("# scan: ")[1])
        for number, line in enumerate(lines, 1)
        if "# scan: " in line
    }
    found = {(finding.line, finding.what.value) for finding in scan(ELSEWHERE)}
    assert found == expected, "each marked line is one way a size escapes bytesize.py"
