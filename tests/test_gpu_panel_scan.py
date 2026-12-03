"""Nothing in gpupanel.py greys out what the pointer may sit on; SteadyClicks waits instead.

GTK leaves a still pointer's target alone when a widget under it turns
sensitive again: greyed out where the pointer sits, a button misses its next
click until the pointer moves. This reads the source (as Python's syntax
tree, not as text) and names each place that can make a widget insensitive.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

PANEL = Path(__file__).resolve().parents[1] / "src" / "bgbg" / "gpupanel.py"
ELSEWHERE = Path(__file__).parent / "testdata" / "greyed_out_elsewhere.py"

# Places in gpupanel.py where greying out is right, by the function they're in.
ALLOWED: dict[str, str] = {
    "_show_item": "a first-run switch for what this PC can't have says so greyed out; "
    "only PyTorch's switch, where the pointer is then, changes it",
}


class What(Enum):
    SET = "greyed out by set_sensitive()"
    MADE = "made greyed out"
    PROPERTY = "greyed out by its sensitive property"


@dataclass(frozen=True)
class Finding:
    path: Path
    line: int
    what: What

    def __str__(self) -> str:
        return f"{self.path.name}:{self.line}: {self.what.value}: use SteadyClicks"


def _true(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _what(node: ast.AST) -> What | None:
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "set_sensitive":
            return None if node.args and _true(node.args[0]) else What.SET
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "set_property"
            and len(node.args) == 2
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "sensitive"
        ):
            return None if _true(node.args[1]) else What.PROPERTY
        if any(k.arg == "sensitive" and not _true(k.value) for k in node.keywords):
            return What.MADE
    if isinstance(node, ast.Assign) and not _true(node.value):
        for target in node.targets:
            if isinstance(target, ast.Attribute) and target.attr == "sensitive":
                return What.PROPERTY
    return None


def scan(path: Path, allowed: dict[str, str]) -> list[Finding]:
    """Each place in ``path`` that can grey a widget out, outside ``allowed``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = []

    def visit(node: ast.AST, function: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name
        if isinstance(node, (ast.Call, ast.Assign)) and function not in allowed:
            what = _what(node)
            if what is not None:
                found.append(Finding(path, node.lineno, what))
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(tree, "")
    return found


def test_nothing_in_gpu_support_greys_out_under_the_pointer():
    found = scan(PANEL, ALLOWED)
    assert not found, "greyed out under a still pointer, it misses the next click:\n" + "\n".join(
        str(finding) for finding in found
    )


def test_the_scan_finds_each_way_of_greying_out():
    lines = ELSEWHERE.read_text(encoding="utf-8").splitlines()
    expected = {
        (number, line.split("# scan: ")[1])
        for number, line in enumerate(lines, 1)
        if "# scan: " in line
    }
    found = {(finding.line, finding.what.value) for finding in scan(ELSEWHERE, {})}
    assert found == expected, "each marked line is one way to grey a widget out"
