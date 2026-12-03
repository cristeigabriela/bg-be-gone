"""Split's pieces, made from their parent in the window.

The worker works out where each piece is (seg_split): its hard pixels, and
its territory, the parent's soft pixels nearest them (segment_document.Territory).
This takes the parent apart along those territories:

- **Pixels:** each piece is the parent clipped to its territory. The
  territories share every pixel once, so the pieces together are the parent.
- **Its decode:** pieces keep the parent's (Row.asset), so its matte is solved
  once (segment_partition).
- **Its refined edge:** clipped too, and named for the row it was refined for
  (AcceptedEdge.clipped_from). Its key is the parent's, so it shows out of
  date until Refine again.
- **Names:** "Raccoons 1, 2, 3"; a default "Object 7" becomes "Object {its id}".

Plain Python, as the document is.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace

import segment_edges
import segment_paint as paint
from segment_document import AcceptedEdge, Alpha, Document, Draft, Partition, Row, Territory
from segment_paint import Coverage, Stroke
from segment_partition import clip_alpha, clip_mask

# A default name, as SegmentSession gives a found object: "Object 7".
_DEFAULT = re.compile(r"Object (\d+)")
# A name that ends in a number: "Raccoons 2".
_NUMBERED = re.compile(r"(.*\S) (\d+)")


def names(document: Document, parent: int, idents: Sequence[int]) -> tuple[str, ...]:
    """The pieces' names: "Raccoons 1…N", or "Object {id}" for a default "Object 7".

    A piece split again numbers on from the highest of its kind ("Raccoons 4"),
    and so does a name another row already numbers.
    """
    name = document.row(parent).name
    default = _DEFAULT.fullmatch(name)
    if default is not None and int(default.group(1)) == parent:
        return tuple(f"Object {ident}" for ident in idents)
    numbered = _NUMBERED.fullmatch(name)
    base = numbered.group(1) if numbered is not None and document.family(parent) else name
    taken = [int(found.group(2)) for row in document.rows.values()
             if (found := _NUMBERED.fullmatch(row.name)) is not None and found.group(1) == base]
    start = max(taken, default=0) + 1
    return tuple(f"{base} {start + index}" for index in range(len(idents)))


def pieces(document: Document, parent: int, territories: Sequence[Territory],
           idents: Sequence[int], coverage: Coverage) -> tuple[Row, ...]:
    """The rows Split puts in ``parent``'s place, one per territory, in list order (top to
    bottom, then left to right); Document.split carries the rest over."""
    row = document.row(parent)
    before = row.partition
    inherited = (*(before.strokes if before is not None else ()),
                 *(entry for entry in row.draft.strokes if isinstance(entry, Stroke)))
    family = before.family if before is not None else parent
    earlier = before.territories if before is not None else ()
    cut = [(Partition(family, (*earlier, territory), inherited), territory)
           for territory in territories]
    masks = [clip_mask(row.mask, partition) for partition, _ in cut]
    # Top to bottom, then left to right: the first id goes to the topmost piece.
    ranked = sorted(range(len(cut)), key=lambda index: (masks[index].y, masks[index].x, index))
    shown = _shown_edge(document, parent, coverage)
    built = []
    for ident, name, index in zip(idents, names(document, parent, idents), ranked,
                                  strict=True):
        partition, mask = cut[index][0], masks[index]
        piece = Row(ident, name, mask, row.eye, clip_alpha(row.alpha, partition),
                    draft=Draft(), original=mask, asset=row.asset, partition=partition)
        if shown is not None:
            edge, alpha = shown
            clipped = clip_alpha(alpha, partition)
            assert clipped is not None
            piece = replace(piece, edge=AcceptedEdge(
                clipped, 0, segment_edges.leaf_basis(piece, 0), edge.key, edge.level,
                edge.clipped_from if edge.clipped_from is not None else parent))
        built.append(piece)
    return tuple(built)


def _shown_edge(document: Document, parent: int,
                coverage: Coverage) -> tuple[AcceptedEdge, Alpha] | None:
    """The parent's refine as it shows, its later strokes painted on top, or None."""
    edge = segment_edges.shown_edge(document, parent)
    if edge is None:
        return None
    row = document.row(parent)
    later = segment_edges.replayed_strokes(row)[edge.strokes:]
    if not later:
        return edge, edge.alpha
    alpha = paint.paint(row.mask, edge.alpha, list(later), document.width, document.height,
                        coverage)[1]
    return (edge, alpha) if alpha is not None else None
