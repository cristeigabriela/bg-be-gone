"""Edit shape's worker requests, which the Segment page sends itself.

Edit shape's brush strokes ask for their coverage here too (seg_snap, whose
format segment_brush owns). The rest of the page's model work has an owner
of its own:
  - finds and Find all: segment_jobs.SegmentJobs, one request per attempt
  - Result and the cut hatch: segment_controller.Renders, through seg_render
  - alpha matting: segment_matte.LiveMatting, one seg_matte at a time

Plain Python: the page sends what these build, and hands back what the
worker answers.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from segment_brush import SnapJob
from segment_document import PointSign, Prompt
from segment_history import EditRequest
from segment_splitting import SplitRequest

# A worker request or reply: one line of JSON.
Message = Mapping[str, Any]

# seg_refine's point labels: 1 keeps the region around a point, 0 takes it away.
_LABELS = {PointSign.PLUS: 1, PointSign.MINUS: 0}


def prompt_points(prompts: Sequence[Prompt]) -> list[list[float]]:
    """seg_refine's "points": each prompt at its pixel's centre, with its label."""
    return [[p.x + 0.5, p.y + 0.5, _LABELS[p.sign]] for p in prompts]


class Work(Protocol):
    """What the binding asks of the worker besides finds; the page sends each as a request."""

    def request_edit(self, request: EditRequest, start: str | None, after: str | None) -> None:
        """Decode an edit's draft; answer with SegmentBinding.edited.

        ``start`` is the object's starting mask PNG, ``after`` the full decode
        before this one, which a corrective click starts from.
        """

    def cancel(self, job: object) -> None:
        """Stop an edit decode (by its EditRequest); its reply is dropped."""

    def request_split(self, request: SplitRequest) -> None:
        """Work out Split mode's parts (seg_split) once SAM is loaded; answer with
        SegmentBinding.split_answered, or split_failed. One still out is dropped."""

    def cancel_split(self) -> None:
        """Drop Split mode's request still out, if one is."""

    def request_snap(self, job: SnapJob) -> None:
        """Work out a brush stroke's coverage (seg_snap); answer with SegmentBinding.snapped.

        Sent once the worker can take it: right after a restart, the next one.
        One that can't be sent answers with SegmentBinding.snap_failed.
        """


def edit_request(request: EditRequest, start: str | None, after: str | None) -> dict[str, Any]:
    """seg_refine for one revision of an edit: every prompt, replayed from the starting mask.

    With ``after``, the decode before this one, a corrective click (the same
    box and clicks, and more clicks) starts from that decode instead.
    """
    draft = request.draft
    out: dict[str, Any] = {
        "op": "seg_refine",
        "points": prompt_points(draft.prompts),
    }
    if draft.box is not None:
        out["box"] = list(draft.box)
    if start:
        out["mask"] = start
    if after:
        out["after"] = after
    return out


def record_of(reply: Message) -> dict[str, Any] | None:
    """A full seg_mask reply as a publish_mask record (hit and alpha), or None without one."""
    if reply.get("draft") or "hit" not in reply or "alpha" not in reply:
        return None
    return {"hit": reply["hit"], "alpha": reply["alpha"], "mask": reply["mask"],
            "contour": reply.get("contour") or []}
