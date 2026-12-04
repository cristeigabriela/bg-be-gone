"""The window and Segment delete their temp files through tempfiles.py, never by hand.

A delete by hand raises PermissionError on Windows when some process still has the
file open: the worker writing a render, or the window's own texture loader reading
one. Segment's Refine edge once died that way, its refine never sent. This reads the
source (as Python's syntax tree, not as text) and names each delete made by hand.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "bgbg"
ELSEWHERE = Path(__file__).parent / "testdata" / "tempfiles_elsewhere.py"

# os.remove and os.unlink, and pathlib's Path.unlink.
_DELETES = {("os", "remove"), ("os", "unlink")}


def window_modules() -> list[Path]:
    """The modules that delete the window's renders and temp files: app.py and Segment's."""
    return [SRC / "app.py", *sorted(SRC.glob("segment_*.py"))]


@dataclass(frozen=True)
class Finding:
    path: Path
    line: int
    call: str

    def __str__(self) -> str:
        return f"{self.path.name}:{self.line}: {self.call}: use tempfiles.remove"


def scan(path: Path) -> list[Finding]:
    """Each call in ``path`` that deletes a file itself."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        func = node.func
        owner = func.value.id if isinstance(func.value, ast.Name) else None
        if (owner, func.attr) in _DELETES or func.attr == "unlink":
            found.append(Finding(path, node.lineno, f"{owner or '...'}.{func.attr}"))
    return found


def test_the_window_deletes_its_temp_files_only_through_tempfiles():
    found = [finding for path in window_modules() for finding in scan(path)]
    assert not found, "a delete by hand can raise for a file in use:\n" + "\n".join(
        str(finding) for finding in found
    )


def test_the_scan_finds_each_way_of_deleting_a_file_by_hand():
    lines = ELSEWHERE.read_text(encoding="utf-8").splitlines()
    expected = {number for number, line in enumerate(lines, 1) if line.endswith("# scan")}
    found = {finding.line for finding in scan(ELSEWHERE)}
    assert found == expected, "each marked line is one way a delete escapes tempfiles.py"
