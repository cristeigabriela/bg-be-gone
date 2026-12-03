"""Live renaming in SegmentBinding: a name being typed shows everywhere, and only Enter
records it, as one step."""
from __future__ import annotations

from enum import Enum

import pytest

import segment_words as words
from segbinding import bind
from segment_document import Document, Eye, Row
from segscene import strip

PARENT, CUTTER, CUT = 1, 2, 10


def document() -> Document:
    found = Document(40, 1)
    found.add(Row(PARENT, "Raccoons", strip(0, 30), Eye.ON))
    found.add(Row(CUTTER, "Collar", strip(10, 4)))
    found.add_cut(CUT, PARENT, CUTTER)
    return found


def test_a_name_being_typed_shows_everywhere_and_records_nothing():
    binding, _ = bind(document())
    binding.type_name(CUTTER, "Leash")
    assert words.name(binding.document, CUTTER) == "Leash"
    assert words.cut_tag(binding.document, CUTTER).endswith("Leash cut out")
    hover = binding.hover((12.5, 0.5), (12.5, 0.5))
    assert hover.badge is not None and "Leash" in hover.badge.line()
    assert binding.session.history.document.rows[CUTTER].name == "Collar"
    assert binding.session.history.slots == []
    assert binding.undo_label() is None, "Ctrl+Z is the name's own while it's typed"


class End(Enum):
    ENTER = "Enter, or a click away: the typed name"
    ESC = "Esc: the old name back"
    EMPTY = "nothing left to call it"


@pytest.mark.parametrize("end", list(End), ids=[e.name.lower() for e in End])
def test_typing_ends_in_one_rename_step_or_none(end: End):
    binding, _ = bind(document())
    for text in ("L", "Le", "Leash"):
        binding.type_name(CUTTER, text)
    text = {End.ENTER: "Leash", End.ESC: "Collar", End.EMPTY: "  "}[end]
    binding.finish_typing(CUTTER, text)
    assert binding.typing is None
    slots = binding.session.history.slots
    if end is End.ENTER:
        assert len(slots) == 1 and binding.undo_label() == "Rename Collar"
        assert words.name(binding.document, CUTTER) == "Leash"
        binding.undo()
    else:
        assert slots == []
    assert words.name(binding.document, CUTTER) == "Collar"


def test_an_empty_name_while_typing_shows_the_old_one():
    binding, _ = bind(document())
    binding.type_name(CUTTER, "")
    assert words.name(binding.document, CUTTER) == "Collar"
