"""Small Segment scenes for the document, controller, history and render tests.

Most objects are strips one pixel high, so a pixel's stack reads off its x.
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


def block(x: int, y: int, width: int, height: int) -> HitMask:
    """A filled rectangle's hard mask, for scenes taller than a strip."""
    return HitMask.from_rows(x, y, [[True] * width] * height)


def soft_block(x: int, y: int, row: Sequence[int], height: int) -> Alpha:
    """A soft edge of ``height`` rows from (x, y), each row the same alpha bytes."""
    return Alpha(x, y, len(row), height, bytes(row) * height)


# Two objects touching at x = 3 | 4 across a 5-row photo, each feathered on its own
# as publish_mask feathers (Pillow's GaussianBlur(0.8)): their max dips to 196 where they meet.
LEFT_EDGE = (255, 255, 248, 196, 59, 7, 0, 0)
RIGHT_EDGE = tuple(reversed(LEFT_EDGE))
LEFT, RIGHT = 1, 2
TOUCHING_SIZE = (8, 5)


def touching_scene(left: Eye = Eye.ON, right: Eye = Eye.ON) -> Document:
    """An 8 x 5 photo: Left's hard mask over x 0-3, Right's over 4-7, every row."""
    width, height = TOUCHING_SIZE
    document = Document(width, height)
    document.add(Row(LEFT, "Left", block(0, 0, 4, height), left,
                     alpha=soft_block(0, 0, LEFT_EDGE, height)))
    document.add(Row(RIGHT, "Right", block(4, 0, 4, height), right,
                     alpha=soft_block(0, 0, RIGHT_EDGE, height)))
    return document


def result_rows(document: Document) -> list[list[int]]:
    """Result's alpha at every pixel, row by row."""
    return [[document.result(x, y) for x in range(document.width)]
            for y in range(document.height)]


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


# The Hat and Logo scene: a kept Person, with Hat and Logo cut out of it.
HAT, LOGO, KEPT_SHIRT = 2, 3, 4
HAT_CUT, LOGO_CUT = 10, 11


def hat_and_logo_scene() -> Document:
    """Person over 0-3, its edge soft at 2; Hat over 0-3, soft at 2; Logo at 3; Shirt kept at 1."""
    document = Document(4, 1)
    document.add(Row(PERSON, "Person", strip(0, 4), Eye.ON, alpha=soft(0, (255, 255, 192, 255))))
    document.add(Row(HAT, "Hat", strip(0, 4), alpha=soft(0, (255, 255, 128, 255))))
    document.add(piece(LOGO, 3, 1))
    document.add(piece(KEPT_SHIRT, 1, 1, Eye.ON))
    document.add_cut(HAT_CUT, PERSON, HAT)
    document.add_cut(LOGO_CUT, PERSON, LOGO)
    return document


def eyes(document: Document) -> tuple[int, ...]:
    """The rows whose eye is on, in list order."""
    return tuple(ident for ident in document.order if document.eye(ident) is Eye.ON)


def samples(document: Document) -> tuple[int, int, int]:
    """Result's alpha at the person scene's three sample pixels."""
    return (
        document.result(PERSON_ONLY, 0),
        document.result(SHIRT_ONLY, 0),
        document.result(ON_POCKET, 0),
    )


# The Dog and Cat scene: a Collar that cuts two kept objects far apart.
DOG, CAT, COLLAR = 1, 2, 3
DOG_CUT, CAT_CUT = 10, 11

# Views of the Dog and Cat scene, as (left, top, right, bottom): Dog's half, and all of it.
DOGS_HALF = (0, 0, 12, 1)
EVERYTHING = (0, 0, 32, 1)


def dog_and_cat() -> Document:
    """A 32 x 1 photo: Dog over 0-11 and Cat over 20-31, kept; Collar over 8-23 cuts both."""
    document = Document(32, 1)
    document.add(piece(DOG, 0, 12, Eye.ON, name="Dog"))
    document.add(piece(CAT, 20, 12, Eye.ON, name="Cat"))
    document.add(piece(COLLAR, 8, 16, name="Collar"))
    document.add_cut(DOG_CUT, DOG, COLLAR)
    document.add_cut(CAT_CUT, CAT, COLLAR)
    return document
