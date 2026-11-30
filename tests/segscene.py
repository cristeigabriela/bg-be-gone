"""Small Segment scenes for the document, controller and history tests.

Every object is a strip one pixel high, so a pixel's stack reads off its x.
"""
from __future__ import annotations

from collections.abc import Sequence

from segment_document import Alpha, Document, Eye, Row
from segment_geometry import HitMask

# The person scene's objects, by id.
PERSON = 1
SHIRT = 2
POCKET = 3
BUTTON = 4

# Pixels where the person scene's stack is: Person only; Person and Shirt; and
# Person, Shirt and Pocket.
PERSON_ONLY = 1
SHIRT_ONLY = 4
ON_POCKET = 6


def strip(x: int, width: int) -> HitMask:
    """A mask one pixel high over x to x + width - 1."""
    return HitMask.from_rows(x, 0, [[True] * width])


def soft(x: int, values: Sequence[int]) -> Alpha:
    """A soft edge one pixel high from x on, one alpha byte a pixel."""
    return Alpha(x, 0, len(values), 1, bytes(values))


def piece(ident: int, x: int, width: int, eye: Eye = Eye.OFF,
          name: str | None = None) -> Row:
    return Row(ident, name or str(ident), strip(x, width), eye)


def person_scene() -> Document:
    """A 32 x 1 photo, nothing kept: Person over 0-23, Shirt over 3-17 inside it,
    and in the shirt, Pocket over 5-7 and a Button at 10."""
    document = Document(32, 1)
    document.add(piece(PERSON, 0, 24, name="Person"))
    document.add(piece(SHIRT, 3, 15, name="Shirt"))
    document.add(piece(POCKET, 5, 3, name="Pocket"))
    document.add(piece(BUTTON, 10, 1, name="Button"))
    return document


def eyes(document: Document) -> tuple[int, ...]:
    """The rows whose eye is on, in list order."""
    return tuple(ident for ident in document.order if document.eye(ident) is Eye.ON)


def samples(document: Document) -> tuple[int, int, int]:
    """Result's alpha at the person scene's three sample pixels."""
    return tuple(document.result(x, 0) for x in (PERSON_ONLY, SHIRT_ONLY, ON_POCKET))
