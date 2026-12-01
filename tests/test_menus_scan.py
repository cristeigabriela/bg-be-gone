"""Every popover menu comes from menus.py, which sizes it to its content.

A PopoverMenu made, given a model, or popped up anywhere else opens at GTK's
own size, which clipped Segment's menus. This reads the source (as Python's
syntax tree, not as text) and names each such place.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "bgbg"
FACTORY = SRC / "menus.py"
ELSEWHERE = Path(__file__).parent / "testdata" / "menus_elsewhere.py"

# Calls outside menus.py that are fine, by file and the function they're in.
ALLOWED = {
    # The UI driver's "activate" on a MenuButton: it opens the menu menus.py gave it.
    ("automation.py", "activate"),
}


class What(Enum):
    MADE = "PopoverMenu made"
    MODEL = "menu model set"
    POPUP = "popup() called"


@dataclass(frozen=True)
class Finding:
    path: Path
    line: int
    what: What

    def __str__(self) -> str:
        inside = self.path.is_relative_to(SRC)
        where = self.path.relative_to(SRC).as_posix() if inside else self.path.name
        return f"{where}:{self.line}: {self.what.value}: use menus.py"


def _what(call: ast.Call) -> What | None:
    func = call.func
    if any(keyword.arg == "menu_model" for keyword in call.keywords):
        return What.MODEL
    if not isinstance(func, ast.Attribute):
        return None
    if func.attr == "PopoverMenu":
        return What.MADE
    if (
        func.attr.startswith("new_from_model")
        and isinstance(func.value, ast.Attribute)
        and func.value.attr == "PopoverMenu"
    ):
        return What.MADE
    if func.attr == "set_menu_model":
        return What.MODEL
    if func.attr == "popup" and not call.args:
        return What.POPUP
    return None


def scan(path: Path) -> list[Finding]:
    """Each place in ``path`` that makes, fills or opens a menu itself."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = []

    def visit(node: ast.AST, function: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name
        if isinstance(node, ast.Call) and (path.name, function) not in ALLOWED:
            what = _what(node)
            if what is not None:
                found.append(Finding(path, node.lineno, what))
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(tree, "")
    return found


def test_every_menu_in_the_app_comes_from_menus_py():
    found = [
        finding for path in sorted(SRC.rglob("*.py")) if path != FACTORY for finding in scan(path)
    ]
    assert not found, "menus made outside menus.py open at GTK's own size and clip:\n" + "\n".join(
        str(finding) for finding in found
    )


def test_the_scan_finds_each_way_of_making_a_menu_elsewhere():
    lines = ELSEWHERE.read_text(encoding="utf-8").splitlines()
    expected = {
        (number, line.split("# scan: ")[1])
        for number, line in enumerate(lines, 1)
        if "# scan: " in line
    }
    found = {(finding.line, finding.what.value) for finding in scan(ELSEWHERE)}
    assert found == expected, "each marked line is one way a menu escapes menus.py"
