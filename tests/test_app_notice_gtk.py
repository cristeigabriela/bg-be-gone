"""The worker's notices in the window: the ones that ask for an answer are dialogs, shown once.

- **PyTorch couldn't be added:** a dialog with GPU support, where the window
  has GPU support to open; a toast without a button where it hasn't.
- **A GPU fault:** a dialog whose Restart starts a new worker.
- **Any other notice:** a toast that stays, its text wrapped.

app.Window's notice handling runs on a small stand-in window, since building
the app's window starts a worker. What each response does is recorded, not done.
"""

from __future__ import annotations

import enum
import time
from collections.abc import Callable

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    gi.require_version("Adw", "1")
except ValueError:
    pytest.skip("GTK 4 or libadwaita is missing", allow_module_level=True)
from gi.repository import Adw, Gdk, GLib, Gtk  # noqa: E402

if not Gtk.init_check() or Gdk.Display.get_default() is None:
    pytest.skip("no display to build GTK widgets on", allow_module_level=True)
Adw.init()

import app  # noqa: E402
import noticedialogs  # noqa: E402
import notices  # noqa: E402
from engines import selection  # noqa: E402

REASON = "Installing windows-torch-rocm-gfx1031.txt failed"
FAILED_INSTALL = f"PyTorch setup failed during install, so ONNX Runtime runs instead. Why: {REASON}"
FAULT = "device kernel image is invalid"
WAIT_S = 10.0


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


class Window(Adw.ApplicationWindow):
    """Just what a notice reads, with each response's work recorded instead of done."""

    _show_notice = app.Window._show_notice

    def __init__(self, gpu_support: GpuSupport, shown_before: tuple[str, ...] = ()) -> None:
        super().__init__()
        self.toasts = Toasts()
        self.set_content(self.toasts.overlay)
        self._gpu_backend = object() if gpu_support is GpuSupport.OFFERED else None
        self._ort_label = "DirectML"
        self._workers_started = 1
        self.saved: list[list[str]] = []
        self.notice_dialogs = noticedialogs.NoticeDialogs(self, shown_before, self.saved.append)
        self.gpu_support_opened = 0
        self.restarts = 0
        self.present()

    def launch_dialogs_done(self) -> None:
        """The launch's first-run setup and "What's new" are over: notices may show."""
        self.notice_dialogs.launch_step(lambda: None)

    def _on_gpu_support(self, *_) -> None:
        self.gpu_support_opened += 1

    def _restart_for_gpu(self) -> None:
        self.restarts += 1


def spin_until(ready: Callable[[], object], what: str) -> None:
    context = GLib.MainContext.default()
    deadline = time.monotonic() + WAIT_S
    while not ready():
        assert time.monotonic() < deadline, f"{what}: not within {WAIT_S:.0f} s"
        if not context.iteration(False):
            time.sleep(0.01)


def settle() -> None:
    context = GLib.MainContext.default()
    while context.pending():
        context.iteration(False)


def pytorch_notice(once: str = "pytorch-install:aaaa") -> dict:
    return {
        "type": "notice",
        "message": FAILED_INSTALL,
        "id": None,
        "action": selection.NoticeAction.GPU_SUPPORT.value,
        "reason": REASON,
        "once": once,
    }


def fault_notice(what: str = "Segment") -> dict:
    return {
        "type": "notice",
        "message": f"The GPU failed ({FAULT}), so {what} runs on the CPU until bg-be-gone "
        "restarts.",
        "id": 4,
        "action": selection.NoticeAction.RESTART.value,
        "reason": FAULT,
        "what": what,
    }


def shown(window: Window) -> Adw.AlertDialog:
    settle()
    dialog = window.notice_dialogs.dialog
    assert dialog is not None, "a dialog shows"
    return dialog


def answer(window: Window, dialog: Adw.AlertDialog, response: str) -> None:
    dialog.emit("response", response)
    dialog.force_close()
    spin_until(lambda: window.notice_dialogs.dialog is not dialog, "the dialog closes")


# ---------------------------------------------------------------------------
# PyTorch couldn't be added
# ---------------------------------------------------------------------------


def test_a_failed_pytorch_install_is_a_dialog_that_opens_gpu_support():
    window = Window(GpuSupport.OFFERED)
    window.launch_dialogs_done()
    window._show_notice(pytorch_notice())
    dialog = shown(window)
    assert dialog.get_heading() == "PyTorch couldn't be added"
    assert REASON in dialog.get_body() and "ONNX Runtime on DirectML" in dialog.get_body()
    assert dialog.get_response_appearance(notices.GPU_SUPPORT) is (
        Adw.ResponseAppearance.SUGGESTED
    ), "GPU support is the way forward: blue, and labeled"
    assert window.toasts.shown == [], "the dialog takes the toast's place"
    answer(window, dialog, notices.GPU_SUPPORT)
    assert window.gpu_support_opened == 1


def test_a_failed_pytorch_install_shows_once_however_often_the_worker_says_it():
    """The worker says it at every start; a restarted worker says it again."""
    window = Window(GpuSupport.OFFERED)
    window.launch_dialogs_done()
    window._show_notice(pytorch_notice())
    answer(window, shown(window), notices.CLOSE)
    window._show_notice(pytorch_notice())
    settle()
    assert window.notice_dialogs.dialog is None
    assert window.saved[-1] == ["pytorch-install:aaaa"], "saved, for the next launch"


def test_a_failure_an_earlier_launch_showed_doesnt_show_again():
    window = Window(GpuSupport.OFFERED, shown_before=("pytorch-install:aaaa",))
    window.launch_dialogs_done()
    window._show_notice(pytorch_notice())
    settle()
    assert window.notice_dialogs.dialog is None


def test_the_dialog_waits_for_the_launchs_own_dialogs():
    """It never takes the place of "What's new": the launch queue opens its gate after."""
    window = Window(GpuSupport.OFFERED)
    window._show_notice(pytorch_notice())
    settle()
    assert window.notice_dialogs.dialog is None, "the launch's dialogs aren't over yet"
    window.launch_dialogs_done()
    assert shown(window).get_heading() == "PyTorch couldn't be added"


def test_the_dialog_never_shows_over_another_dialog():
    window = Window(GpuSupport.OFFERED)
    window.launch_dialogs_done()
    other = Adw.AlertDialog(heading="bg-be-gone 1.6.0")
    other.add_response("close", "Close")
    other.present(window)
    window._show_notice(pytorch_notice())
    settle()
    assert window.notice_dialogs.dialog is None, "the update dialog is up"
    other.force_close()
    spin_until(lambda: window.notice_dialogs.dialog is not None, "it shows once that one closes")


def test_without_gpu_support_the_notice_stays_a_toast_without_a_button():
    window = Window(GpuSupport.MISSING)
    window.launch_dialogs_done()
    window._show_notice(pytorch_notice())
    settle()
    assert window.notice_dialogs.dialog is None
    (toast,) = window.toasts.shown
    assert toast.get_button_label() is None, "a button must not promise a dialog the window lacks"


# ---------------------------------------------------------------------------
# A GPU fault
# ---------------------------------------------------------------------------


def test_a_gpu_fault_is_a_dialog_whose_restart_starts_a_new_worker():
    window = Window(GpuSupport.OFFERED)
    window.launch_dialogs_done()
    window._show_notice(fault_notice())
    dialog = shown(window)
    assert dialog.get_heading() == "Segment moved to the CPU"
    assert FAULT in dialog.get_body()
    assert dialog.get_response_label(notices.CLOSE) == "Keep going on the CPU"
    assert dialog.get_response_label(notices.RESTART) == "Restart bg-be-gone"
    answer(window, dialog, notices.RESTART)
    assert window.restarts == 1


def test_keep_going_on_the_cpu_restarts_nothing():
    window = Window(GpuSupport.OFFERED)
    window.launch_dialogs_done()
    window._show_notice(fault_notice())
    answer(window, shown(window), notices.CLOSE)
    assert window.restarts == 0


def test_a_gpu_fault_shows_once_for_its_worker():
    window = Window(GpuSupport.OFFERED)
    window.launch_dialogs_done()
    window._show_notice(fault_notice())
    answer(window, shown(window), notices.CLOSE)
    window._show_notice(fault_notice())
    settle()
    assert window.notice_dialogs.dialog is None, "not once per image"
    window._workers_started += 1  # Restart started a new worker, which faulted too
    window._show_notice(fault_notice())
    assert shown(window).get_heading() == "Segment moved to the CPU"


# ---------------------------------------------------------------------------
# Any other notice
# ---------------------------------------------------------------------------


def test_a_plain_notice_stays_a_wrapped_toast():
    window = Window(GpuSupport.OFFERED)
    window.launch_dialogs_done()
    window._show_notice({"type": "notice", "message": FAILED_INSTALL, "id": None})
    settle()
    assert window.notice_dialogs.dialog is None
    (toast,) = window.toasts.shown
    assert toast.get_button_label() is None, "only a notice that asks gets a button"
    title = toast.get_custom_title()
    assert isinstance(title, Gtk.Label), "the title is a label of its own, which can wrap"
    assert title.get_label() == FAILED_INSTALL, "the message is shown as the worker wrote it"
    assert title.get_wrap(), "a long reason wraps, where the toast's own title cuts it off"
