"""A hint's keys in braces (keys.py): which braces are keys, and the plain sentence."""

from __future__ import annotations

import pytest

from keys import Keys, Text, parse, plain


@pytest.mark.parametrize(
    ("hint", "parts"),
    [
        # One key, then the words.
        ("{Esc} cancels Split", (Keys(("Esc",)), Text(" cancels Split"))),
        # A combination is one Keys, its keys in the order they're said.
        (
            "{Ctrl+Shift+Z} redoes",
            (Keys(("Ctrl", "Shift", "Z")), Text(" redoes")),
        ),
        # Keys between words, and words glued to a key.
        (
            "Cut · {Ctrl}-click",
            (Text("Cut · "), Keys(("Ctrl",)), Text("-click")),
        ),
        # A one-character key, as its top shows it.
        ("hold {\\} to compare", (Text("hold "), Keys(("\\",)), Text(" to compare"))),
        # The odd one out: a brace that holds no key's name is the sentence's own text.
        ("{name}_nobg", (Text("{name}_nobg"),)),
    ],
    ids=["one key", "combination", "glued to words", "backslash", "not a key"],
)
def test_a_hint_splits_into_its_words_and_its_keys(hint: str, parts: tuple) -> None:
    assert parse(hint) == parts, f"{hint!r} reads as these words and keys"


@pytest.mark.parametrize(
    "hint",
    [
        # A lowercase letter: a pattern's token, never a key's top.
        "{n} numbers each file",
        # A combination with a part that's no key.
        "{Ctrl+click}",
        # A combination with nothing after its "+".
        "{Ctrl+}",
        # Left open.
        "{Esc cancels",
    ],
    ids=["lowercase letter", "not every part a key", "empty part", "left open"],
)
def test_a_brace_without_keys_stays_as_written(hint: str) -> None:
    assert parse(hint) == (Text(hint),), (
        "only key names make keys, so names and tokens show as typed"
    )


@pytest.mark.parametrize(
    ("hint", "sentence"),
    [
        # Screen readers and tooltip text read the keys as words.
        ("{Esc} cancels Split", "Esc cancels Split"),
        # A combination keeps its "+".
        ("Undo Keep Dog · {Ctrl+Z}", "Undo Keep Dog · Ctrl+Z"),
        # Braces that aren't keys stay.
        ("{name}_nobg", "{name}_nobg"),
    ],
    ids=["one key", "combination", "not a key"],
)
def test_the_plain_sentence_reads_each_key_by_its_name(hint: str, sentence: str) -> None:
    assert plain(hint) == sentence
