"""What the Objects list shows: a tree of rows projected from one Segment document.

Whole photo is pinned first. Then every row in list order, nested under the
object it sits in (or its compound), with its cuts as sub-rows. Rows never
move when an eye changes: order comes from the document's list order only.
Plain Python, so the projection is tested without GTK.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import Enum

import segment_words as words
from segment_document import (
    WHOLE_PHOTO,
    Document,
    Eye,
)


class Kind(Enum):
    PHOTO = "photo"
    OBJECT = "object"
    GROUP = "group"
    CUT = "cut"


class Look(Enum):
    """A row's eye: different shapes, never only shades."""

    OPEN = "open"
    STRUCK = "struck"
    # Struck, with a link glyph: a parent turned it off, and brings it back.
    RETURNS = "returns"
    # A cut sub-row has no eye; its ↩ puts it back.
    NONE = "none"


class CutState(Enum):
    """Whether a cut applies now, or waits for its hidden base to be kept again."""

    ACTIVE = "active"
    PAUSED = "paused"


class Origin(Enum):
    """Where a row came from, for its subtitle."""

    FOUND = "Found"
    CLICK = "From a click"
    BOX = "From a box"
    EDITED = "Edited"
    GROUP = "Group"
    PHOTO = words.WHOLE_PHOTO_SUBTITLE


@dataclass(frozen=True)
class ListRow:
    """One row of the Objects list.

    ``key`` is stable while the row exists: ("photo", 0), ("object", id) or
    ("cut", cut id). ``ident`` is the row the eye and the menu act on: the
    object, or a cut's cutter. A cut's ``base`` is the object it cuts.
    """

    key: tuple[str, int]
    kind: Kind
    ident: int
    name: str
    subtitle: str
    look: Look
    children: tuple[ListRow, ...] = ()
    base: int | None = None
    relation: int | None = None
    cut_state: CutState = CutState.ACTIVE
    tooltip: str = ""
    # Its refine, at Refined and Finest; in ``subtitle`` too.
    edge: EdgeState | None = None

    def walk(self) -> Iterator[ListRow]:
        yield self
        for child in self.children:
            yield from child.walk()


def origin(document: Document, ident: int) -> Origin:
    if ident in document.groups:
        return Origin.GROUP
    row = document.rows[ident]
    if row.original is not None and row.mask != row.original:
        return Origin.EDITED
    if row.draft.box is not None:
        return Origin.BOX
    if row.draft.prompts:
        return Origin.CLICK
    return Origin.FOUND


class EdgeState(Enum):
    """What a row's subtitle says about its refine, at Refined and Finest. Always words,
    never color alone."""

    REFINING = "Refining…"
    REFINED = "Refined"
    OUT_OF_DATE = "Edges out of date"


def _subtitle(document: Document, ident: int, edge: EdgeState | None = None) -> str:
    kind = origin(document, ident)
    if kind is Origin.GROUP:
        count = len(document.groups[ident].members)
        said = f"Group · {count} part" + ("" if count == 1 else "s")
    else:
        said = str(kind.value)
    return said if edge is None else f"{said} · {edge.value}"


def _look(document: Document, ident: int) -> tuple[Look, str]:
    if document.eye(ident) is Eye.ON:
        return Look.OPEN, ""
    owner = document.returns.get(ident)
    if owner is not None:
        return Look.RETURNS, words.returns_with(document, owner)
    return Look.STRUCK, ""


def _cuts(document: Document, base: int) -> tuple[ListRow, ...]:
    hidden = document.eye(base) is Eye.OFF
    rows = []
    for relation, cut in document.cuts.items():
        if cut.base != base:
            continue
        cutter = words.name(document, cut.cutter)
        rows.append(ListRow(
            ("cut", relation), Kind.CUT, cut.cutter, cutter,
            words.paused_cut(document, base) if hidden else words.cut_from(document, base),
            Look.NONE, base=base, relation=relation,
            cut_state=CutState.PAUSED if hidden else CutState.ACTIVE,
            tooltip=words.put_back_tooltip(document, base, cut.cutter)))
    return tuple(rows)


def project(document: Document,
            edges: Mapping[int, EdgeState] | None = None) -> tuple[ListRow, ...]:
    """The list's top-level rows, each with its nested rows and cut sub-rows. ``edges``
    says each row's refine, at Refined and Finest."""
    said = edges or {}
    parents = document.parents()
    children: dict[int | None, list[int]] = {}
    for ident in document.order:
        parent = parents.get(ident)
        if parent not in document.rows:
            parent = None
        children.setdefault(parent, []).append(ident)

    def build(ident: int) -> ListRow:
        look, tooltip = _look(document, ident)
        nested = tuple(build(child) for child in children.get(ident, ()))
        kind = Kind.GROUP if ident in document.groups else Kind.OBJECT
        return ListRow(("object", ident), kind, ident, document.rows[ident].name,
                       _subtitle(document, ident, said.get(ident)), look,
                       _cuts(document, ident) + nested,
                       tooltip=tooltip, edge=said.get(ident))

    photo = ListRow(("photo", WHOLE_PHOTO), Kind.PHOTO, WHOLE_PHOTO, words.WHOLE_PHOTO_NAME,
                    Origin.PHOTO.value, _look(document, WHOLE_PHOTO)[0],
                    _cuts(document, WHOLE_PHOTO))
    return (photo, *(build(ident) for ident in children.get(None, ())))


def inside(row: ListRow) -> int:
    """How many rows a collapsed branch hides: "2 inside"."""
    return sum(1 for _ in row.walk()) - 1


def path_to(rows: tuple[ListRow, ...], key: tuple[str, int]) -> tuple[ListRow, ...]:
    """The rows from the top down to ``key``'s row; () when it isn't in the list."""
    for row in rows:
        if row.key == key:
            return (row,)
        below = path_to(row.children, key)
        if below:
            return (row, *below)
    return ()
