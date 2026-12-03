"""Fakes for driving SegmentBinding as the canvas and the list do, without GTK or a worker."""
from __future__ import annotations

from dataclasses import dataclass, field

from segment_binding import SegmentBinding, Tool
from segment_controller import Keys, SegmentSession
from segment_document import Document, Eye
from segment_hints import Teaching
from segment_paint import Edge
from segscene import PERSON, person_scene, piece


@dataclass
class FakeWork:
    """The worker's side of the binding: what SegmentJobs sends, and Edit shape's decodes.

    It is both the jobs' Link (requests by id) and the binding's Work (edits).
    """

    sent: dict = field(default_factory=dict)        # request id -> request
    stopped: list = field(default_factory=list)     # request ids canceled
    edits: list = field(default_factory=list)       # (EditRequest, start PNG, after PNG)
    canceled: list = field(default_factory=list)    # edit decodes canceled
    snaps: list = field(default_factory=list)       # brush strokes' SnapJobs, as asked
    splits: list = field(default_factory=list)      # Split's SplitRequests, as asked
    split_cancels: int = 0
    _next: int = 1

    def send(self, req):
        rid, self._next = self._next, self._next + 1
        self.sent[rid] = req
        return rid

    def cancel(self, job):
        (self.stopped if isinstance(job, int) else self.canceled).append(job)

    def request_edit(self, request, start, after):
        self.edits.append((request, start, after))

    def request_snap(self, job):
        self.snaps.append(job)

    def request_split(self, request):
        self.splits.append(request)

    def cancel_split(self):
        self.split_cancels += 1

    def requests(self, op):
        """(request id, request) of every request with this op, in the order sent."""
        return [(rid, req) for rid, req in self.sent.items() if req["op"] == op]

    @property
    def finds(self):
        return self.requests("seg_refine")

    @property
    def scans(self):
        return self.requests("seg_everything")


@dataclass
class Clock:
    now: float = 0.0

    def __call__(self):
        return self.now


def bind(document: Document, start_png=lambda mask, alpha: None,
         on_notice=lambda text: None, clock: Clock | None = None,
         on_brush=lambda: None, **hooks) -> tuple[SegmentBinding, FakeWork]:
    """A binding over `document`; `start_png` names a shape's mask PNG, as the page's assets do.

    `clock` is in milliseconds, as the page's; a test moves it on to space a drag's motions.
    ``hooks`` are the binding's other page callbacks, such as ``on_toast``.
    """
    work = FakeWork()
    binding = SegmentBinding(SegmentSession(document), work, work, Teaching(), clock or Clock(),
                             on_notice=on_notice, start_png=start_png, on_brush=on_brush,
                             **hooks)
    return binding, work


def found(binding: SegmentBinding, rid: int, record: dict | None):
    """The worker's seg_found for find `rid`: one candidate, or none when it found nothing."""
    candidates = [{**record, "output": 0, "score": 0.9}] if record else []
    return binding.reply({"type": "seg_found", "candidates": candidates,
                          "best_index": 0 if record else None, "id": rid})


def failed(binding: SegmentBinding, rid: int, message: str):
    return binding.reply({"type": "error", "message": message, "id": rid})


def at(x: int) -> tuple[float, float]:
    """A source position in the middle of pixel (x, 0); widget pixels are the same here."""
    return x + 0.5, 0.5


def click(binding: SegmentBinding, x: int, keys: Keys = Keys.PLAIN):
    binding.press(at(x), at(x), keys)
    return binding.release(at(x), at(x))


def find_at(binding: SegmentBinding, x: int, keys: Keys = Keys.PLAIN):
    """A click where it finds, then Keep: the find goes out, as one Undo step."""
    click(binding, x, keys)
    assert binding.find_draft is not None, "a click that finds opens a draft first"
    return binding.keep_draft()


def drag(binding: SegmentBinding, start: tuple[float, float], end: tuple[float, float],
         keys: Keys = Keys.PLAIN):
    """A press at ``start``, one motion and a release at ``end``; widget and source pixels alike."""
    binding.press(start, start, keys)
    binding.drag(end, end)
    return binding.release(end, end)


def kept_person() -> Document:
    document = person_scene()
    document.set_eye(PERSON, Eye.ON)
    return document


def record(tmp_path, name: str, x: int, width: int) -> dict:
    """A publish_mask record for a strip, as the worker writes one."""
    mask = piece(0, x, width).mask
    box = [mask.x, mask.y, mask.width, mask.height]
    hit = tmp_path / f"{name}.bits"
    hit.write_bytes(mask.bits)
    alpha = tmp_path / f"{name}.alpha8"
    alpha.write_bytes(bytes([255]) * width)
    return {"hit": {"path": str(hit), "box": box, "stride": mask.stride, "area": mask.area},
            "alpha": {"path": str(alpha) if width else None, "box": box if width else [0] * 4},
            "mask": str(tmp_path / f"{name}.png")}


def painting_out(document: Document, target: int, x: int, shown: tuple,
                 **hooks) -> SegmentBinding:
    """An Edit shape of ``target`` that has painted out pixel (x, 0), the views showing ``shown``.

    A stroke needs no decode, so Apply can record it at once.
    """
    binding, _ = bind(document, **hooks)
    binding.on_screen = lambda: shown
    binding.begin_edit(target)
    binding.set_tool(Tool.PAINT_OUT)
    binding.set_brush_edge(Edge.EXACT)
    assert binding.editing is not None
    binding.editing.radius = 0.5                 # a one-pixel stroke
    binding.press(at(x), at(x))
    binding.release(at(x), at(x))
    return binding
