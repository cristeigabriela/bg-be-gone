"""The window's promise to the Segment page: a load it asks for calls back once, never zero times.

A dropped callback left the page waiting for the model forever: every find
queued behind it and none went out. These drive the window's own methods on
a small stand-in, since building the window starts a worker.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Adw", "1")
except ValueError:
    pytest.skip("GTK 4 or libadwaita is missing", allow_module_level=True)

import app  # noqa: E402
from worker_client import Requests  # noqa: E402

PHOTO = "photo.png"


class Window:
    """Just what asking for Segment's model reads, around the window's own methods."""

    ensure_seg_loaded = app.Window.ensure_seg_loaded
    _ensure_seg_loaded = app.Window._ensure_seg_loaded
    _seg_load_failure = app.Window._seg_load_failure
    _has_job = app.Window._has_job

    def __init__(self) -> None:
        self.source_path = PHOTO
        self._worker_state = app.WorkerState.UP
        self.seg_loaded_for = None
        self.seg_busy = False
        self.seg_pending = None
        self._requests = Requests()

    def _seg_model_choice(self) -> str:
        return app.SEG_AUTO

    def _toast(self, text: str) -> None:
        pass


@pytest.fixture
def heard():
    """What the page heard back: each ready() and each failed(why)."""
    calls = []
    return calls, (lambda: calls.append("ready")), (lambda why: calls.append(why))


def test_a_load_asked_for_while_another_finishes_calls_back_once_it_lands(heard):
    calls, ready, failed = heard
    window = Window()
    window.seg_busy = True                    # a cancelled load still finishing
    window._requests.add(7, SimpleNamespace(job=app.Job.SEG_LOAD))
    window.ensure_seg_loaded(ready, failed)
    assert calls == [], "nothing is loaded yet"
    window.seg_busy, window.seg_loaded_for = False, (PHOTO, app.SEG_AUTO)   # its seg_ready
    landed, window.seg_pending = window.seg_pending, None
    landed()
    assert calls == ["ready"], "the page hears once, so its finds go out"


def test_a_load_asked_for_while_segment_is_busy_otherwise_fails_visibly(heard):
    calls, ready, failed = heard
    window = Window()
    window.seg_busy = True                    # busy with no load to wait for
    window.ensure_seg_loaded(ready, failed)
    assert calls == ["Segment is busy. Try again in a moment."], "never a silent wait"


def test_a_load_asked_for_with_no_worker_fails_visibly(heard):
    calls, ready, failed = heard
    window = Window()
    window._worker_state = app.WorkerState.DOWN
    window.ensure_seg_loaded(ready, failed)
    assert calls == ["The background process isn't running."]
