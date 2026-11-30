"""Segment everything's progress and cancel, on a stand-in for the SAM decoder.

The real models are hundreds of MB; the stand-in answers each grid point with
logits that cover one of two boxes, which is all `everything` needs.
"""
import enum
import gc
import threading
import weakref

import numpy as np
import pytest
from PIL import Image

import segmentation as seg

# The image: 400x300, so 1024-space is 1024x768 and the logits cover 256x192.
SIZE = (400, 300)


class Boxes:
    """A backend whose left grid points find the left box and right ones the
    right box, each with a confident score."""

    batch = 1

    def __init__(self, content_width):
        self.half = content_width / 2

    def decode(self, coords, labels, prior=None):
        logits = np.full((len(coords), 1, 256, 256), -8.0, np.float32)
        for k, (x, _) in enumerate(coords[:, 0]):
            if x < self.half:
                logits[k, 0, 20:170, 10:110] = 8.0
            else:
                logits[k, 0, 40:150, 140:240] = 8.0
        return logits, np.full((len(coords), 1), 0.95, np.float32)


class BoxesSession(seg.SamSession):
    """SamSession with the model replaced by Boxes, on a 400x300 photo."""

    def __init__(self):  # noqa: D107 - no encoder or decoder to load
        super().__init__("tiny", "sam2", None)
        self._size = SIZE
        self._scale = 1024.0 / max(SIZE)
        self._nw = round(SIZE[0] * self._scale)
        self._nh = round(SIZE[1] * self._scale)
        self.backend = Boxes(self._nw)


def test_progress_is_reported_for_every_grid_point():
    """The bar used to move only when a point passed the filters: 4 calls for
    256 points, the last at 217 of 256."""
    calls = []
    masks = BoxesSession().everything(points_per_side=8, progress=lambda d, t: calls.append((d, t)))
    assert calls == [(i, 64) for i in range(1, 65)], "one call per point, ending at 64 of 64"
    assert len(masks) == 2, "the duplicates of each box collapse to one object"
    assert all(m.shape == (SIZE[1], SIZE[0]) for m in masks), "masks come back at full size"


def test_a_cancel_stops_the_grid_early():
    cancel = threading.Event()
    seen = []

    def progress(done, total):
        seen.append(done)
        if done == 10:
            cancel.set()
    BoxesSession().everything(points_per_side=8, cancel=cancel, progress=progress)
    assert seen[-1] == 10, "no point is decoded after the cancel"


def test_building_layers_reports_each_object(tmp_path):
    masks = BoxesSession().everything(points_per_side=4)
    calls = []
    _, objects, _ = seg.save_objects(masks, SIZE, str(tmp_path), "e1",
                                     progress=lambda d, t: calls.append((d, t)))
    assert [o["id"] for o in objects] == [1, 2], "both objects are written"
    assert calls == [(1, 2), (2, 2)], "progress after each object, ending at 2 of 2"


def test_building_layers_stops_on_cancel(tmp_path):
    """Writing the objects out had no cancel: ~0.4 s each at 4K, up to 256 of them."""
    masks = BoxesSession().everything(points_per_side=4)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(seg.SegCanceled):
        seg.save_objects(masks, SIZE, str(tmp_path), "e1", cancel=cancel)
    assert not list(tmp_path.glob("*_obj*.png")), "no object is written after the cancel"


def test_a_cancel_after_the_grid_stops_before_dedup():
    """De-duplication and scaling up had no cancel check of their own."""
    cancel = threading.Event()

    def progress(done, total):
        if done == total:
            cancel.set()
    masks = BoxesSession().everything(points_per_side=4, cancel=cancel, progress=progress)
    assert masks == [], "a cancel set after the last point publishes nothing"


def test_layer_progress_ends_only_once_the_maps_are_written(tmp_path):
    """The counter reached its total before the lookup maps were built."""
    masks = BoxesSession().everything(points_per_side=4)
    seen = []

    def progress(done, total):
        seen.append((done, total, (tmp_path / "e1_depth.png").exists()))
    seg.save_objects(masks, SIZE, str(tmp_path), "e1", progress=progress)
    assert seen[-1] == (2, 2, True), "the last report comes after the maps"


def test_a_cancel_during_the_last_object_writes_no_maps(tmp_path):
    """A late cancel still published the new objects over the ones being kept."""
    masks = BoxesSession().everything(points_per_side=4)
    cancel = threading.Event()

    def progress(done, total):
        if done == total - 1:
            cancel.set()
    with pytest.raises(seg.SegCanceled):
        seg.save_objects(masks, SIZE, str(tmp_path), "e1", cancel=cancel, progress=progress)
    assert not (tmp_path / "e1_labelmap.png").exists(), "no lookup map is written after a cancel"


class Batch(np.ndarray):
    """A decode's output that a weak reference can follow (plain arrays can't)."""


def test_a_kept_candidate_doesnt_keep_its_whole_batch_alive(monkeypatch):
    """One survivor per 64-point batch held 16 batches, 768 MiB, on SAM 2.1."""
    session = BoxesSession()
    outputs = []
    decode = session.backend.decode

    def decode_and_watch(coords, labels, prior=None):
        logits, scores = decode(coords, labels, prior)
        logits = logits.view(Batch)
        outputs.append(weakref.ref(logits))
        return logits, scores
    session.backend.decode = decode_and_watch
    alive = []
    real_nms = seg._nms

    def nms(records, **kwargs):
        gc.collect()
        alive.append(sum(ref() is not None for ref in outputs))
        return real_nms(records, **kwargs)
    monkeypatch.setattr(seg, "_nms", nms)
    session.everything(points_per_side=4)
    # The loop's last variables may still hold its final batch; never more.
    assert alive[0] <= 1, "the candidates kept their own crops, not their batches (16 of them)"


def test_a_scan_releases_each_full_frame_before_expanding_the_next(tmp_path, monkeypatch):
    session = BoxesSession()
    previous = []
    upscale = session._upscale

    def checked_upscale(crop):
        assert all(ref() is None for ref in previous), "a completed object still owns its frame"
        mask = upscale(crop)
        previous.append(weakref.ref(mask))
        return mask

    monkeypatch.setattr(session, "_upscale", checked_upscale)
    total, masks = session.scan_masks(points_per_side=4)
    _, objects, _ = seg.save_objects(masks, SIZE, str(tmp_path), "scan", total=total)
    assert len(objects) == len(previous) == 2
    assert [o["area"] for o in objects] == sorted((o["area"] for o in objects), reverse=True)


def test_a_scan_assigns_ids_to_measured_areas_after_streaming(tmp_path):
    small = np.ones((5, 5), bool)
    small[1:] = False
    large = np.ones((5, 5), bool)
    _, objects, layers = seg.save_objects(iter([small, large]), (5, 5), str(tmp_path),
                                          "stream", total=2)
    assert [(o["id"], o["area"]) for o in objects] == [(1, 25), (2, 5)]
    assert [(oid, layer.area) for oid, layer in layers] == [(1, 25), (2, 5)]


def test_a_streamed_object_png_is_named_by_its_id_and_holds_that_object(tmp_path):
    small = np.zeros((5, 5), bool)
    small[0] = True
    large = np.ones((5, 5), bool)
    _, objects, _ = seg.save_objects(iter([small, large]), (5, 5), str(tmp_path),
                                     "stream", total=2)
    for obj in objects:
        assert obj["mask"] == str(tmp_path / f"stream_obj{obj['id']}.png"), \
            "a PNG's name says its id, as before scans streamed"
        with Image.open(obj["mask"]) as png:
            assert np.count_nonzero(np.asarray(png) >= 128) == obj["area"], \
                "the PNG named for an id is that object's"
    assert sorted(p.name for p in tmp_path.glob("*.png")) == [
        "stream_depth.png", "stream_general.png", "stream_labelmap.png",
        "stream_obj1.png", "stream_obj2.png"], "no PNG is left under its place in the scan"


class Answers:
    """A backend that answers every grid point with the same candidates, and notes the points."""

    batch = 1

    def __init__(self, *candidates):
        self.candidates = candidates      # (logits [256, 256], score) each
        self.points = []

    def decode(self, coords, labels, prior=None):
        self.points += coords[:, 0].tolist()
        logits = np.stack([low for low, _ in self.candidates])[None]
        scores = np.array([[score for _, score in self.candidates]], np.float32)
        return np.repeat(logits, len(coords), 0), np.repeat(scores, len(coords), 0)


def scan_session(backend, size=SIZE):
    session = BoxesSession()
    session._size = size
    session._scale = 1024.0 / max(size)
    session._nw = round(size[0] * session._scale)
    session._nh = round(size[1] * session._scale)
    session.backend = backend
    return session


def box_logits(y0, y1, x0, x1, inside=8.0):
    low = np.full((256, 256), -8.0, np.float32)
    low[y0:y1, x0:x1] = inside
    return low


def test_a_candidate_that_passes_is_kept_when_the_best_scored_one_fails():
    """Meta gates each of a point's three masks on its own; only the best was gated."""
    unstable = box_logits(20, 170, 10, 110, inside=0.5)    # barely over 0: not stable
    steady = box_logits(40, 150, 140, 240)
    session = scan_session(Answers((unstable, 0.97), (steady, 0.90)))
    masks = session.everything(points_per_side=2)
    assert len(masks) == 1, "the steady candidate is found, though it scored second"
    assert masks[0][150, 300], "and it is the steady one's object"


def test_the_grid_puts_each_point_in_the_middle_of_its_cell():
    """As Meta's build_point_grid: 2 per side over 1024 px are at 256 and 768, not 341 and 683."""
    backend = Answers((box_logits(0, 1, 0, 1, inside=-8.0), 0.5))
    scan_session(backend, (1024, 1024)).everything(points_per_side=2)
    assert sorted({x for x, _ in backend.points}) == [256.0, 768.0]
    assert sorted({y for _, y in backend.points}) == [256.0, 768.0]


class Found(enum.Enum):
    FOUND = "found"
    DROPPED = "dropped"


@pytest.mark.parametrize("points_per_side, found", [
    # Fast: half a 16-grid cell is more than 0.08% of the photo, which stays the floor.
    pytest.param(16, Found.DROPPED, id="fast"),
    # Maximum: half a 44-grid cell is 0.026%, so a 0.04% object is in.
    pytest.param(44, Found.FOUND, id="maximum"),
])
def test_a_finer_grid_keeps_smaller_objects(points_per_side, found):
    # A 5x4-cell object on a 4000x3000 photo: about 4,900 px, 0.04% of it.
    small = box_logits(100, 104, 100, 105)
    session = scan_session(Answers((small, 0.95)), (4000, 3000))
    masks = session.everything(points_per_side=points_per_side)
    assert (Found.FOUND if masks else Found.DROPPED) is found
