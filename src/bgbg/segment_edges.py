"""Which refine each object shows, and what a refine of it reads.

A refine hands each object its own refined edge, kept in the document
(Row.edge, segment_document.AcceptedEdge) with k: the strokes it read. Two
views of the document follow from it:

- **Shown:** what Result and Source draw at Refined and Finest. An object
  with an edge shows it, with its strokes after k painted on top. A group's
  edge is its edit layer, laid over its first k edits.
- **Basis:** what a refine, or a check of one, reads (PLAN D2). An object
  with an edge reads its own shape and its first k strokes only, so strokes
  painted on top never put a neighbor's refine out of date.

An edge shows only while the object's own shape is the one it was refined
from (own_basis): new points or another decode take it off at once.
Pure Python, as the window is.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import replace

import segment_paint as paint
import segment_partition
from segment_document import AcceptedEdge, Alpha, Document, Override, Row
from segment_geometry import HitMask
from segment_paint import Coverage, Stroke

AlphaOf = Callable[[Row], Alpha | None]


def replayed_strokes(row: Row) -> tuple[Stroke, ...]:
    """A row's brush strokes, in order (segment_binding.replayed_strokes's)."""
    return tuple(entry for entry in row.draft.strokes if isinstance(entry, Stroke))


def strokes(document: Document, ident: int) -> int:
    """What k counts for a row now: a leaf's brush strokes, a group's edits."""
    group = document.groups.get(ident)
    if group is not None:
        return len(group.edits)
    return len(replayed_strokes(document.row(ident)))


def own_basis(document: Document, ident: int, k: int) -> str:
    """Names a row's own shape with its first ``k`` strokes: a leaf's decode, prompts and
    strokes; a group's parts and edits. Its neighbors aren't in it: they go in the key."""
    row = document.row(ident)
    group = document.groups.get(ident)
    if group is None:
        return leaf_basis(row, k)
    named = ("group", group.members, group.edits[:k])
    return hashlib.sha256(repr(named).encode()).hexdigest()


def leaf_basis(row: Row, k: int) -> str:
    """own_basis for a leaf: its decode, prompts and first ``k`` strokes, and a piece's
    partition (segment_pieces), which its siblings share the decode with."""
    shape = row.asset if row.asset is not None else row.original or row.mask
    named: tuple[object, ...] = ("leaf", shape, row.draft.prompts, row.draft.box,
                                 replayed_strokes(row)[:k])
    if row.partition is not None:
        named = (*named, row.partition.digest)
    return hashlib.sha256(repr(named).encode()).hexdigest()


def shown_edge(document: Document, ident: int) -> AcceptedEdge | None:
    """The refine a row shows, or None: none kept, or its own shape changed since."""
    row = document.rows.get(ident)
    edge = row.edge if row is not None else None
    if edge is None or strokes(document, ident) < edge.strokes:
        return None
    if own_basis(document, ident, edge.strokes) != edge.basis:
        return None
    return edge


def dropped(document: Document) -> frozenset[int]:
    """The rows Result reads whose kept refine no longer fits their shape (a point or a
    stroke since took it away): out of date, as a refine whose inputs changed is."""
    kept = document.contributors()
    return frozenset(ident for ident, row in document.rows.items()
                     if row.edge is not None and shown_edge(document, ident) is None
                     and any(document.depends(contributor, ident) for contributor in kept))


def edged(document: Document) -> dict[int, AcceptedEdge]:
    """Every row's refine kept, shown or not."""
    return {ident: row.edge for ident, row in document.rows.items() if row.edge is not None}


def _region(edits: tuple[Override, ...]) -> HitMask:
    return paint.union(edit.region for edit in edits)


def shown(document: Document, alpha_of: AlphaOf, coverage: Coverage) -> tuple[Document, AlphaOf]:
    """The document as Result and Source draw it at Refined and Finest, and each row's
    soft edge in it (``alpha_of`` for a row that shows no refine).

    A piece of a Split showing its own refine fills seams alone: that edge was
    solved for it, and its family's seam would leave a see-through line where
    two pieces refined apart meet. One showing its parent's, clipped, fills
    them with that parent's other pieces (AcceptedEdge.clipped_from).
    """
    edges = {ident: edge for ident in document.rows
             if (edge := shown_edge(document, ident)) is not None}
    if not edges:
        return document, alpha_of
    width, height = document.width, document.height
    layered = document
    families = {ident: edge.clipped_from for ident, edge in edges.items()
                if document.rows[ident].partition is not None and ident not in document.groups}
    if any(document.family(ident) != family for ident, family in families.items()):
        layered = document.clone()
        layered.regroup(families)
    for ident, edge in edges.items():
        group = document.groups.get(ident)
        if group is None or not edge.strokes:
            continue
        if layered is document:
            layered = document.clone()
        read, later = group.edits[:edge.strokes], group.edits[edge.strokes:]
        # The layer keeps the hard pixels its edits made: only their values are refined.
        layered.restack(ident, read)
        region = _region(read)
        layer = Override(region, paint.intersect(layered.hard(ident), region), edge.alpha)
        layered.restack(ident, (*read, layer, *later))

    def shown_alpha(row: Row) -> Alpha | None:
        edge = edges.get(row.id)
        if edge is None or row.id in document.groups:
            return alpha_of(row)
        later = replayed_strokes(row)[edge.strokes:]
        if not later:
            return edge.alpha
        return paint.paint(row.mask, edge.alpha, list(later), width, height, coverage)[1]
    return layered, shown_alpha


def _first(draft_strokes: tuple[object, ...], k: int) -> tuple[object, ...]:
    """A draft's entries up to its k-th brush stroke."""
    kept, seen = [], 0
    for entry in draft_strokes:
        if isinstance(entry, Stroke):
            if seen == k:
                break
            seen += 1
        kept.append(entry)
    return tuple(kept)


def basis(document: Document, held: Mapping[int, int], decoded_alpha: AlphaOf,
          coverage: Coverage) -> Document:
    """The document a refine reads (PLAN D2): its rows' strokes are replayed_strokes.

    ``held`` maps each row whose later strokes don't count to its k: those with
    an edge, and those a refine out read. Every other row reads all its strokes.
    ``decoded_alpha`` is a row's soft edge as its decode gave it, before its own
    strokes: a piece of a Split's clipped from its parent's (segment_partition).
    """
    width, height = document.width, document.height
    read = document
    for ident, k in held.items():
        if ident not in document.rows or strokes(document, ident) <= k:
            continue
        if read is document:
            read = document.clone()
        group = document.groups.get(ident)
        if group is not None:
            read.restack(ident, group.edits[:k])
            continue
        row = document.row(ident)
        # The decode's own hard mask: row.mask holds every stroke already.
        if row.asset is not None:
            decoded = HitMask.read({"path": row.asset.hit, "box": row.asset.hit_box})
            start = segment_partition.through_partition(row, decoded, None, width, height,
                                                        coverage)[0]
        else:
            start = row.original or row.mask
        mask, alpha = paint.paint(start, decoded_alpha(row), list(replayed_strokes(row)[:k]),
                                  width, height, coverage)
        read.replace(ident, mask, alpha, row.asset)
        read.remember_draft(ident, replace(row.draft, strokes=_first(row.draft.strokes, k)))
    return read
