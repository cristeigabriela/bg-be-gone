"""Every string the app shows uses US spelling: Color, not Colour.

Reads the string literals in src/bgbg. Docstrings, comments and names aren't
checked: no user sees them.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "bgbg"

# Model code copied from upstream projects, kept as they wrote it.
VENDORED = {"birefnet", "mobilesam", "sam2_image"}

# Values the app saves, kept byte for byte so what users already saved still reads.
PERSISTED = {
    "custom_colour",  # settings.json key: Single's Custom color
    "batch_colour",  # settings.json key: Batch's flat background color
    "colour",  # settings.json "batch_background" value: batchpage.Background.COLOUR
}

# A /* comment */ in the stylesheet string (style.py): never shown.
CSS_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)


def shown_strings() -> list[tuple[str, str]]:
    """Each string literal in the app's own code, with where it is, as "file:line"."""
    found = []
    for path in sorted(SRC.rglob("*.py")):
        if VENDORED.intersection(path.relative_to(SRC).parts):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        # A string standing alone as a statement is a docstring, for a module,
        # a class, a function or an attribute.
        docstrings = {
            id(node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        }
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstrings
                and node.value not in PERSISTED
            ):
                text = CSS_COMMENT.sub("", node.value)
                found.append((f"{path.relative_to(SRC)}:{node.lineno}", text))
    return found


@pytest.mark.parametrize(
    "british, us",
    [
        # Batch's Color toggle and row, Single's Custom color.
        pytest.param("colour", "color", id="colour"),
        # The F1 help: keep the brush's center on what you paint.
        pytest.param("centre", "center", id="centre"),
        # "Canceled." and "Canceling…" in every status line.
        pytest.param("cancell", "cancel", id="cancelled"),
        # The first GPU run's toast: it optimizes kernels.
        pytest.param("optimis", "optimiz", id="optimise"),
        # The rest have no string today; each is a common British habit to catch next time.
        pytest.param("behaviour", "behavior", id="behaviour"),
        pytest.param("labell", "label", id="labelled"),
        pytest.param("grey", "gray", id="grey"),
        pytest.param("favour", "favor", id="favour"),
        pytest.param("organis", "organiz", id="organise"),
        pytest.param("recognis", "recogniz", id="recognise"),
        # The verb only: "analysis" is US spelling too.
        pytest.param("analys(?:e|ed|es|ing)\\b", "analyz", id="analyse"),
        pytest.param("catalogue", "catalog", id="catalogue"),
        pytest.param("whilst", "while", id="whilst"),
    ],
)
def test_no_string_the_app_shows_uses_a_british_spelling(british: str, us: str) -> None:
    pattern = re.compile(rf"\b{british}", re.IGNORECASE)
    british_ones = [f"{where}: {text!r}" for where, text in shown_strings() if pattern.search(text)]
    assert not british_ones, (
        f"the app's strings are in US English, so write {us!r}:\n" + "\n".join(british_ones)
    )
