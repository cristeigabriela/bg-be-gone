"""GPU support in the window: its rows, and when the window swaps in a runtime.

The widgets are gpupanel.py's own. The window's part (app.Window) runs on a
small stand-in window, since building the app's window starts a worker; its
GPU backend stands in for the GPU, the download and the GPU test.
"""

from __future__ import annotations

import enum
import threading
import time
from pathlib import Path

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
import gpubackend  # noqa: E402
import gpupanel  # noqa: E402
import gpusetup  # noqa: E402
from gpuruntime import Component  # noqa: E402
from gpusetup import Default, Gpu, Offer, Offers, State, Vendor  # noqa: E402

LOCKS = Path(__file__).parent / "testdata" / "gpu-setup" / "locks"
RTX_3060 = Gpu(Vendor.NVIDIA, "NVIDIA GeForce RTX 3060", cap=(8, 6), driver="580.65")


def until(condition, timeout_s: float = 10.0) -> None:
    """Run the main loop until `condition()` holds."""
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        GLib.MainContext.default().iteration(False)
        time.sleep(0.005)


def lock(name: str) -> gpusetup.Lock:
    return gpusetup.read_lock(str(LOCKS / name))


# ---------------------------------------------------------------------------
# A runtime's row
# ---------------------------------------------------------------------------
def test_a_runtime_waiting_for_the_current_job_says_so_and_offers_no_add():
    row = gpupanel.RuntimeRow(Component.TORCH, lambda r: None, lambda: None)
    row.show_offer(
        Offer(Component.TORCH, lock("linux-torch-cuda.txt"), Default.ON, state=State.STAGED)
    )
    assert row.mark.get_visible()
    assert row.mark.get_label() == "✓ Installed · waiting for the current job"
    assert not row.action.get_visible(), "no second install over the one that waits"


class BothRuntimes(gpubackend.AppImageRuntimes):
    """An RTX 3060 with neither runtime yet; an install runs until released or canceled."""

    def __init__(self):
        super().__init__("runtimes", "python")
        self.installs: list[Component] = []
        self.release = threading.Event()
        self.ended: list[Component] = []

    def scan(self) -> gpubackend.Scan:
        torch = Offer(Component.TORCH, lock("linux-torch-cuda.txt"), Default.ON)
        onnx = Offer(Component.ONNXRUNTIME, lock("linux-ort-cuda13.txt"), Default.ON)
        return gpubackend.Scan(RTX_3060, Offers(torch, onnx))

    def install(self, offer, gpu, report, cancel) -> str:
        self.installs.append(offer.component)
        try:
            while not self.release.is_set():
                if cancel.wait(0.05):
                    raise gpusetup.CanceledError()
            return "Stand-in GPU"
        finally:
            self.ended.append(offer.component)  # what it started is gone by now


def two_adds() -> tuple[BothRuntimes, gpupanel.RuntimeRow, gpupanel.RuntimeRow]:
    """GPU support with PyTorch installing, and the GPU ONNX Runtime's Add clicked meanwhile."""
    backend = BothRuntimes()
    dialog = gpupanel.GpuDialog(backend, lambda component: None)
    torch, onnx = dialog.rows[Component.TORCH], dialog.rows[Component.ONNXRUNTIME]
    until(lambda: onnx.offer is not None)
    torch.action.emit("clicked")
    until(lambda: backend.installs == [Component.TORCH])
    onnx.action.emit("clicked")
    return backend, torch, onnx


def test_an_add_clicked_while_another_runtime_installs_starts_after_it():
    """One install at a time, and no click goes nowhere: the second waits its turn."""
    backend, torch, onnx = two_adds()
    assert onnx.get_subtitle() == "Starts after PyTorch (CUDA 13)"
    assert onnx.action.get_label() == "Cancel"
    backend.release.set()
    until(lambda: backend.installs == [Component.TORCH, Component.ONNXRUNTIME])


def test_a_queued_add_can_be_canceled_before_it_starts():
    backend, torch, onnx = two_adds()
    onnx.action.emit("clicked")  # its Cancel
    assert onnx.action.get_label() == "Add"
    backend.release.set()
    until(lambda: torch.state is gpupanel.RowState.IDLE)
    settle_loop()
    assert backend.installs == [Component.TORCH], "only what wasn't canceled"


def test_canceling_keeps_the_button_clickable_for_the_add_it_turns_back_into():
    """Insensitive under the pointer, it would miss the Add click until the pointer moved."""
    backend = BothRuntimes()
    dialog = gpupanel.GpuDialog(backend, lambda component: None)
    torch = dialog.rows[Component.TORCH]
    until(lambda: torch.offer is not None)
    torch.action.emit("clicked")
    until(lambda: backend.installs == [Component.TORCH])
    torch.action.emit("clicked")  # its Cancel
    assert torch.action.get_label() == "Canceling…"
    assert torch.action.get_sensitive(), "the next click, once it says Add, must land"
    torch.action.emit("clicked")  # clicked again while canceling: nothing more happens
    until(lambda: torch.action.get_label() == "Add")
    settle_loop()
    assert backend.installs == [Component.TORCH], "a click while canceling starts nothing"
    torch.action.emit("clicked")
    until(lambda: backend.installs == [Component.TORCH, Component.TORCH])


def settle_loop(seconds: float = 0.5) -> None:
    """Run the main loop for a while, for what isn't meant to happen to have its chance."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        GLib.MainContext.default().iteration(False)
        time.sleep(0.005)


class HeldScan(BothRuntimes):
    """BothRuntimes, whose look for the GPU waits until `let_scan` is set."""

    def __init__(self):
        super().__init__()
        self.scans = 0
        self.let_scan = threading.Event()

    def scan(self) -> gpubackend.Scan:
        self.scans += 1
        self.let_scan.wait(10)
        return super().scan()


class Busy(enum.Enum):
    """What GPU support's Check again waits for."""

    SCANNING = "scanning"  # its own look for the GPU
    INSTALLING = "installing"  # a runtime's install, which looks again once done


# The scans by the time Check again is clickable again: the dialog's first, and
# the one after an install. The click while busy adds none.
SCANS_ONCE_DONE = {Busy.SCANNING: 1, Busy.INSTALLING: 2}


@pytest.mark.parametrize("busy", list(Busy), ids=[b.value for b in Busy])
def test_check_again_stays_clickable_while_busy_and_ignores_the_click(busy):
    """Greyed out under a still pointer, it would miss the click once done, until it moved."""
    backend = HeldScan()
    dialog = gpupanel.GpuDialog(backend, lambda component: None)
    torch = dialog.rows[Component.TORCH]
    if busy is Busy.INSTALLING:
        backend.let_scan.set()
        until(lambda: torch.offer is not None)
        torch.action.emit("clicked")
        until(lambda: backend.installs == [Component.TORCH])
    else:
        until(lambda: backend.scans == 1)
    assert dialog.check.get_sensitive(), "the click once it's done must land"
    dialog.check.emit("clicked")
    backend.let_scan.set()
    backend.release.set()
    until(lambda: dialog.found.get_title().startswith("Found") and not dialog.running())
    settle_loop()
    assert backend.scans == SCANS_ONCE_DONE[busy], "the click while busy looked for nothing"
    dialog.check.emit("clicked")
    until(lambda: backend.scans == SCANS_ONCE_DONE[busy] + 1)


# ---------------------------------------------------------------------------
# The window: a tested runtime waiting for the worker to close
# ---------------------------------------------------------------------------
class Waiting(gpubackend.AppImageRuntimes):
    """A backend with a tested runtime waiting, recording when it goes in place."""

    def __init__(self, events: list[str]):
        super().__init__("runtimes", "python")
        self.events = events
        self.left = True

    def waiting(self) -> bool:
        return self.left

    def put_in_place(self) -> None:
        self.events.append("put in place")
        self.left = False


class Worker:
    def __init__(self, events: list[str]):
        self.events = events
        self.ok = True
        self.next_id = 1

    def shutdown(self) -> None:
        self.events.append("worker shut down")


class Batch:
    def shutdown(self) -> None:
        pass


class Writer:
    def close(self) -> None:
        pass


class SwapWindow(Adw.Window):
    """Just what a Restart and closing the window run, with the worker stood in."""

    _restart_worker = app.Window._restart_worker
    _shut_down = app.Window._shut_down
    _start_first_worker = app.Window._start_first_worker
    _put_waiting_gpu_runtime_in_place = app.Window._put_waiting_gpu_runtime_in_place

    def __init__(self, tmp_path: Path):
        super().__init__()
        self.events: list[str] = []
        self.worker = Worker(self.events)
        self._gpu_backend = Waiting(self.events)
        self._gpu_dialog: gpupanel.GpuDialog | None = None
        self._engine_switch = None
        self.batch = Batch()
        self._settings_writer = Writer()
        self.tmpdir = str(tmp_path / "tmp")
        self.toasts: list[str] = []

    def _end_requests_in_flight(self) -> None:
        pass

    def _start_worker(self, first_id: int = 1) -> None:
        self.events.append("worker started")
        self.worker = Worker(self.events)

    def _show_worker_up(self) -> None:
        pass

    def _show_worker_down(self, text: str) -> None:
        pass

    def _remember(self, **values) -> None:
        pass

    def _toast(self, text: str) -> None:
        self.toasts.append(text)


class Exit(enum.Enum):
    """How the worker goes."""

    RESTART = "restart"  # the banner's Restart, after the worker stopped
    CLOSE = "close"  # the window closing


@pytest.mark.parametrize("exit", list(Exit), ids=[e.value for e in Exit])
def test_a_runtime_waiting_goes_in_place_whenever_the_worker_goes(tmp_path, exit):
    window = SwapWindow(tmp_path)
    if exit is Exit.RESTART:
        window._restart_worker()
    else:
        window._shut_down()
    assert window.events[:2] == ["worker shut down", "put in place"]


def test_what_the_last_close_left_waiting_goes_in_place_before_the_first_worker(tmp_path):
    """The close couldn't (a file in use, on Windows): the next start does, as promised."""
    window = SwapWindow(tmp_path)
    window.events.clear()
    assert window._start_first_worker() is None
    assert window.events == ["put in place", "worker started"]
