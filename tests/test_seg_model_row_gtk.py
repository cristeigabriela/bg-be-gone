"""Segment's Model row keeps the model picked across a new worker, as a change of Engine brings.

Each change of Engine starts a new worker, and its "ready" lists the models
again. The row keeps the pick by name, and falls back to Auto only when the
new worker doesn't offer it, saying so.

app.Window's own methods run on a small stand-in around a real Model row,
since building the app's window starts a worker. Without GTK 4 and
libadwaita this skips.
"""

from __future__ import annotations

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    gi.require_version("Adw", "1")
except ValueError:
    pytest.skip("GTK 4 or libadwaita is missing", allow_module_level=True)
from gi.repository import Adw, Gdk, Gtk  # noqa: E402

if not Gtk.init_check() or Gdk.Display.get_default() is None:
    pytest.skip("no display to build GTK widgets on", allow_module_level=True)
Adw.init()

import app  # noqa: E402
from engines import selection  # noqa: E402
from modelinfo import TorchStack  # noqa: E402
from widgets import model_picker  # noqa: E402

EVERY_MODEL = [{"rung": "large", "label": "SAM 2.1 Large"},
               {"rung": "tiny", "label": "SAM 2.1 Tiny"}]
WITHOUT_TINY = [{"rung": "large", "label": "SAM 2.1 Large"}]


class Window:
    """Just what the Model row's methods read, around a real row."""

    _apply_seg_models = app.Window._apply_seg_models
    _seg_model_choice = app.Window._seg_model_choice
    _seg_label = app.Window._seg_label
    _describe_seg_model = app.Window._describe_seg_model
    _refresh_seg_subtitles = app.Window._refresh_seg_subtitles
    _on_seg_model_changed = app.Window._on_seg_model_changed

    def __init__(self) -> None:
        self._seg_models: list[dict[str, str]] = []
        self._seg_model_gone = None
        self._seg_in_use = None
        self._seg_engine = selection.Engine.ORT
        self._torch_stack = TorchStack.UNKNOWN
        self.seg_loaded_for = None
        self.seg_model_row, _ = model_picker("Model", [(None, [app.SEG_AUTO])],
                                             self._describe_seg_model)
        self.seg_model_row.connect("notify::selected", self._on_seg_model_changed)

    def _update_footer(self) -> None:
        pass

    def worker_ready(self, models: list[dict[str, str]]) -> None:
        """What the worker's "ready" does to the row."""
        self._seg_models = models
        self._apply_seg_models()

    def subtitle(self) -> str:
        return self.seg_model_row.get_subtitle() or ""

    def pick(self, rung: str) -> None:
        keys = [app.SEG_AUTO] + [m["rung"] for m in self._seg_models]
        self.seg_model_row.set_selected(keys.index(rung))


def test_a_new_worker_keeps_the_model_picked():
    window = Window()
    window.worker_ready(EVERY_MODEL)
    window.pick("tiny")

    window.worker_ready(EVERY_MODEL)  # Engine changed: the next worker is ready

    assert window._seg_model_choice() == "tiny", "the pick outlives the worker that offered it"
    assert "isn't available" not in window.subtitle()


def test_a_new_worker_without_the_model_picked_falls_back_to_auto_and_says_so():
    window = Window()
    window.worker_ready(EVERY_MODEL)
    window.pick("tiny")

    window.worker_ready(WITHOUT_TINY)

    assert window._seg_model_choice() == app.SEG_AUTO
    assert window.subtitle().startswith("SAM 2.1 Tiny isn't available · Auto")
    window.pick("large")
    assert "isn't available" not in window.subtitle(), (
        "a pick of its own: the row stops saying what went")
