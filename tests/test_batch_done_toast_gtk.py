"""The "Batch finished" toast offers a way to the batch's output folder.

A real Batch page on a small stand-in host; the opener is stubbed, so a test
never opens a file manager on the desktop.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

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

from batchpage import BatchPage, Matting  # noqa: E402


class Host:
    """The window around the Batch page, with no worker and the opener stubbed."""

    NOT_SENT = -1  # what BatchHost's senders answer when nothing went to a worker

    def __init__(self, tmpdir: str) -> None:
        self.tmpdir = tmpdir
        self.toasts: list[Adw.Toast] = []
        self.opened: list[str] = []

    def run_batch(self, req: dict) -> int:
        return self.NOT_SENT

    def cancel_batch(self) -> None:
        pass

    def send_batch_thumb(self, req: dict) -> int:
        return self.NOT_SENT

    def send_batch_preview(self, req: dict) -> int:
        return self.NOT_SENT

    def batch_model(self) -> str:
        return "u2net"

    def batch_matting(self) -> Matting:
        return Matting.OFF

    def setting(self, key: str) -> Any:
        return None

    def remembered_folder(self, key: str) -> Any:
        return None

    def remember(self, **values: Any) -> None:
        pass

    def worker_is_up(self) -> bool:
        return True

    def is_busy(self) -> bool:
        return False

    def open_folder(self, path: str) -> None:
        self.opened.append(path)

    def toast(self, text: str, button: str = "", clicked: Callable[[], None] | None = None) -> Any:
        toast = Adw.Toast(title=text)
        if button and clicked is not None:
            toast.set_button_label(button)
            toast.connect("button-clicked", lambda *_: clicked())
        self.toasts.append(toast)
        return toast


def test_the_batch_finished_toast_opens_the_output_folder(tmp_path):
    host = Host(str(tmp_path))
    page = BatchPage(host)
    outdir = str(tmp_path / "out")
    page.on_done(
        {"count": 3, "failed": [], "renamed": 0, "shortened": 0, "seconds": 1.5, "outdir": outdir}
    )
    (toast,) = host.toasts
    title = toast.get_title()
    label = toast.get_button_label()
    assert title == "Batch finished: 3 done"
    assert label == "Open folder", "the toast offers the folder the batch wrote to"
    toast.emit("button-clicked")
    assert host.opened == [outdir], "the button opens exactly the batch's output folder"


def test_the_batch_finished_toast_says_which_names_were_changed(tmp_path):
    """A name cut to fit the file system is a renamed file too: the user hears of it."""
    host = Host(str(tmp_path))
    page = BatchPage(host)
    page.on_done(
        {"count": 2, "failed": [], "renamed": 1, "shortened": 1, "seconds": 1.5, "outdir": "out"}
    )
    (toast,) = host.toasts
    assert toast.get_title() == (
        "Batch finished: 2 done (1 numbered, so nothing was overwritten; "
        "1 shortened to fit the file system's name limit)"
    ), "the summary counts both kinds of changed name"

