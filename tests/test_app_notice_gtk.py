"""A worker notice that asks for GPU support gets a button to it, where the
window has GPU support to open.

app.Window's notice handling runs on a small stand-in window, since building
the app's window starts a worker. Opening GPU support is recorded, not done.
"""

from __future__ import annotations

import enum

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

FAILED_INSTALL = (
    "PyTorch setup failed during install, so ONNX Runtime runs instead. "
    "Why: Installing windows-torch-rocm-gfx1031.txt failed"
)


class GpuSupport(enum.Enum):
    """Whether the window has a GPU support dialog to open."""

    # A Windows release: the window can add PyTorch itself.
    OFFERED = "offered"
    # Linux, or a source install: no dialog to open.
    MISSING = "missing"


class Toasts:
    """The window's toast overlay, keeping each toast it was given."""

    def __init__(self) -> None:
        self.overlay = Adw.ToastOverlay()
        self.shown: list[Adw.Toast] = []

    def add_toast(self, toast: Adw.Toast) -> None:
        self.shown.append(toast)
        self.overlay.add_toast(toast)


class Window(Adw.Window):
    """Just what a notice reads, with GPU support recorded instead of opened."""

    _show_notice = app.Window._show_notice

    def __init__(self, gpu_support: GpuSupport) -> None:
        super().__init__()
        self.toasts = Toasts()
        self.set_content(self.toasts.overlay)
        self._gpu_backend = object() if gpu_support is GpuSupport.OFFERED else None
        self.gpu_support_opened = 0

    def _on_gpu_support(self, *_) -> None:
        self.gpu_support_opened += 1


def notice(action: selection.NoticeAction | None = None) -> dict:
    msg = {"type": "notice", "message": FAILED_INSTALL, "id": None}
    if action is not None:
        msg["action"] = action.value
    return msg


def test_a_failed_pytorch_install_offers_gpu_support():
    window = Window(GpuSupport.OFFERED)
    window._show_notice(notice(selection.NoticeAction.GPU_SUPPORT))
    (toast,) = window.toasts.shown
    assert toast.get_button_label() == "GPU support…", (
        "the button names the dialog, as the menu does"
    )
    assert toast.get_timeout() == 0, "a notice stays until it's read"
    toast.emit("button-clicked")
    assert window.gpu_support_opened == 1, "the button opens GPU support"


def test_without_gpu_support_the_notice_has_no_button():
    window = Window(GpuSupport.MISSING)
    window._show_notice(notice(selection.NoticeAction.GPU_SUPPORT))
    (toast,) = window.toasts.shown
    assert toast.get_button_label() is None, "a button must not promise a dialog the window lacks"


def test_a_plain_notice_has_no_button():
    window = Window(GpuSupport.OFFERED)
    window._show_notice(notice())
    (toast,) = window.toasts.shown
    assert toast.get_button_label() is None, "only a notice that asks gets a button"
    title = toast.get_custom_title()
    assert isinstance(title, Gtk.Label), "the title is a label of its own, which can wrap"
    assert title.get_label() == FAILED_INSTALL, "the message is shown as the worker wrote it"
    assert title.get_wrap(), "a long reason wraps, where the toast's own title cuts it off"
