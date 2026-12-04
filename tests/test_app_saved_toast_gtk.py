"""The "Saved …" toast offers a way to the saved file, in its folder.

app.Window's save reporting runs on a small stand-in window, since building
the app's window starts a worker. The opener is stubbed: a test never opens
a file manager on the desktop.
"""

from __future__ import annotations

import enum
from pathlib import Path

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
import formats  # noqa: E402


class Written(enum.Enum):
    """How the save reached its file."""

    DIRECT = "direct"  # rendered straight into the target's format (PNG)
    WORKER = "worker"  # re-encoded by the worker (WebP, JPEG)


class Toasts:
    """The window's toast overlay, keeping each toast it was given.

    A wrapper: libadwaita's ToastOverlay is final, so no subclass.
    """

    def __init__(self) -> None:
        self.overlay = Adw.ToastOverlay()
        self.shown: list[Adw.Toast] = []

    def add_toast(self, toast: Adw.Toast) -> None:
        self.shown.append(toast)
        self.overlay.add_toast(toast)


class Window(Adw.Window):
    """Just what a finished save reads, with the opener stubbed."""

    toast = app.Window.toast
    _toast = app.Window._toast  # the plain toast, for a save that offers no button
    _report_saved = app.Window._report_saved
    _on_save_reply = app.Window._on_save_reply

    def __init__(self) -> None:
        super().__init__()
        self.toasts = Toasts()
        self.set_content(self.toasts.overlay)
        self.remembered: dict[str, str] = {}
        self.outcomes: list[app.SaveOutcome] = []
        self.shown_in_folder: list[str] = []

    def _remember(self, **values: str) -> None:
        self.remembered.update(values)

    def _after_save(self, outcome: app.SaveOutcome) -> None:
        self.outcomes.append(outcome)

    def _show_in_folder(self, path: str) -> None:
        self.shown_in_folder.append(path)


def save(window: Window, folder: Path, written: Written) -> str:
    """Finish a save into `folder` the way `written` says; the saved file's path."""
    if written is Written.DIRECT:
        choices = formats.save_formats(formats.Alpha.TRANSPARENT)
        target = formats.save_target(str(folder / "vrge_object.png"), choices, formats.PNG)
        Path(target.path).write_bytes(b"png")
        window._report_saved(target, choices)
        return target.path
    choices = formats.save_formats(formats.Alpha.FLATTENED)
    target = formats.save_target(str(folder / "vrge_nobg.jpg"), choices, formats.PNG)
    part = folder / ".vrge_nobg.jpg.part.jpg"
    part.write_bytes(b"jpeg")
    staging = folder / "staging.png"
    staging.write_bytes(b"png")
    # No Try again here: the save succeeds.
    pending = app._PendingSave(target, choices, str(staging), str(part), lambda: None)
    window._on_save_reply(pending, {"type": "saved"})
    return target.path


@pytest.mark.parametrize("written", list(Written), ids=lambda w: w.value)
def test_the_saved_toast_shows_the_saved_file_in_its_folder(tmp_path, written):
    window = Window()
    path = save(window, tmp_path, written)
    assert window.outcomes == [app.SaveOutcome.WRITTEN], "the save went through"
    (toast,) = window.toasts.shown
    title = toast.get_title()
    label = toast.get_button_label()
    assert title == "Saved " + Path(path).name
    assert label == "Show in folder", "the toast offers the saved file's folder"
    toast.emit("button-clicked")
    window.destroy()
    assert window.shown_in_folder == [path], "the button shows exactly the saved file"
