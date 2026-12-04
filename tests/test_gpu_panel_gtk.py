"""GPU support in the window: its rows, the first run's choices, the footer's jobs,
and when the window adds and swaps in a runtime.

The widgets are gpupanel.py's own. The window's part (app.Window) runs on a
small stand-in window, since building the app's window starts a worker; its
GPU backend stands in for the GPU, the download and the GPU test.
"""

from __future__ import annotations

import ast
import enum
import inspect
import textwrap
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
import setupcli  # noqa: E402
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
# The footer's jobs
# ---------------------------------------------------------------------------
def footer_job(name: str, gate: threading.Event, ran: list[str]):
    """A footer job that runs until `gate` opens."""

    def job_for(task: gpupanel.FooterTask) -> gpupanel.Job:
        def work(report, cancel):
            ran.append(name)
            gate.wait(10)
            return name

        def end(result, error):
            task.succeeded(f"{name} is done")

        return gpupanel.Job(work, task.progress, end)

    return job_for


def test_a_second_footer_job_waits_for_the_first_to_end():
    task = gpupanel.FooterTask()
    first, second = threading.Event(), threading.Event()
    ran: list[str] = []
    task.start("Getting GPU support for Silueta", footer_job("first", first, ran))
    running = task.job
    task.start("Downloading BiRefNet General", footer_job("second", second, ran))
    assert task.job is running, "the first keeps the footer, and its Cancel"
    until(lambda: ran == ["first"])
    first.set()
    until(lambda: ran == ["first", "second"])
    assert "Downloading BiRefNet General" in task.label.get_label()
    second.set()
    until(lambda: task.job is None)


def frames_painted(window: Gtk.Window, seconds: float) -> int:
    """How many frames `window` paints in `seconds` of its main loop."""
    clock = window.get_frame_clock()
    assert clock is not None, "the window is realized"
    painted = [0]
    handler = clock.connect("after-paint", lambda *_: painted.__setitem__(0, painted[0] + 1))
    settle_loop(seconds)
    clock.disconnect(handler)
    return painted[0]


def test_a_job_that_ended_pulsing_leaves_the_window_still():
    """A step with no total pulses the bar. A pulsing GtkProgressBar asks for a frame at
    every tick while it's realized, hidden or not: the window repainted ~90 times a second."""
    window = Gtk.Window()
    task = gpupanel.FooterTask()
    window.set_child(task)
    window.present()
    gate = threading.Event()

    def job_for(task: gpupanel.FooterTask) -> gpupanel.Job:
        def work(report, cancel):
            report(gpusetup.Progress(gpusetup.Step.CHECKING))  # no total: the bar pulses
            gate.wait(10)

        def end(result, error):
            task.succeeded("bg-be-gone 1.6.0 installs when you close bg-be-gone")

        return gpupanel.Job(work, task.progress, end)

    try:
        task.start("bg-be-gone 1.6.0", job_for)
        settle_loop(gpupanel.REDRAW_MS / 1000 * 2)  # the job's progress drawn: pulsing
        gate.set()
        until(lambda: task.job is None)
        settle_loop()
        assert frames_painted(window, 1.0) == 0, "nothing moves on screen, so nothing paints"
    finally:
        window.destroy()


def test_a_runtime_install_that_ended_pulsing_leaves_the_window_still():
    """GPU support's row: its install's Testing step has no total, so the bar pulses."""
    window = Gtk.Window()
    row = gpupanel.RuntimeRow(Component.TORCH, lambda r: None, lambda: None)
    rows = Gtk.ListBox()
    rows.append(row)
    window.set_child(rows)
    window.present()
    gate = threading.Event()

    def work(report, cancel):
        report(gpusetup.Progress(gpusetup.Step.TESTING))  # no total: the bar pulses
        gate.wait(10)
        return "AMD Radeon RX 6750 XT"

    try:
        row.started(gpupanel.Job(work, row.progress, row.finished))
        settle_loop(gpupanel.REDRAW_MS / 1000 * 2)  # the install's progress drawn: pulsing
        gate.set()
        until(lambda: row.state is gpupanel.RowState.IDLE)
        settle_loop()
        assert frames_painted(window, 1.0) == 0, "nothing moves on screen, so nothing paints"
    finally:
        window.destroy()


def canceled_footer_job(number: int, ended: list[int]):
    """A footer job that runs until its Cancel; `ended` gets `number` once it's gone."""

    def job_for(task):
        def work(report, cancel):
            cancel.wait(10)
            raise gpusetup.CanceledError()

        def end(result, error):
            ended.append(number)
            task.failed(gpupanel.failure_text(error))

        return gpupanel.Job(work, task.progress, end)

    return job_for


def test_the_footers_cancel_stays_clickable_for_the_job_after():
    """A canceled job's Cancel stays clickable, and in place, for the job after.

    Greyed out, or hidden and shown again, under a still pointer, it would miss
    the next click until the pointer moved.
    """
    task = gpupanel.FooterTask()
    ended: list[int] = []
    task.start("Getting GPU support for Silueta", canceled_footer_job(1, ended))
    task.start("Downloading BiRefNet General", canceled_footer_job(2, ended))
    shown: list[bool] = []
    task.cancel.connect("notify::visible", lambda button, _: shown.append(button.get_visible()))
    task.cancel.emit("clicked")
    assert task.cancel.get_sensitive(), "the next job's Cancel click must land"
    until(lambda: "Downloading BiRefNet General" in task.label.get_label())
    settle_loop()
    assert ended == [1], "one click cancels one job"
    assert False not in shown, "Cancel stays where it is for the job after"
    task.cancel.emit("clicked")
    until(lambda: ended == [1, 2])


# ---------------------------------------------------------------------------
# The first run's choices
# ---------------------------------------------------------------------------
@pytest.fixture
def rtx_runtimes(tmp_path, monkeypatch):
    """GPU support beside an AppImage, on a stand-in RTX 3060 with nothing installed."""
    # The first model's file and size come from the model catalog: not what's under test.
    monkeypatch.setattr(setupcli, "_model_path", lambda engine: None)
    monkeypatch.setattr(setupcli, "_model_size", lambda engine: 1 << 30)
    standin = {
        "vendor": "nvidia",
        "name": RTX_3060.name,
        "cap": "8.6",
        "driver": "580.65",
        "locks_dir": str(LOCKS),
        "probe_script": "",
    }
    return gpubackend.AppImageRuntimes(str(tmp_path / "runtimes"), "python", standin)


def test_the_first_runs_onnx_choice_follows_the_pytorch_switch(rtx_runtimes):
    dialog = gpupanel.FirstRunDialog(rtx_runtimes, {}, lambda picked: None)
    until(lambda: setupcli.Choice.ONNX in dialog._switches)
    torch = dialog._switches[setupcli.Choice.TORCH]
    onnx = dialog._switches[setupcli.Choice.ONNX]
    assert torch.get_active()
    assert onnx.get_title() == "GPU ONNX Runtime (CUDA 13)", "on PyTorch's CUDA libraries"
    torch.set_active(False)
    assert onnx.get_title() == "GPU ONNX Runtime (CUDA 12)", "with CUDA libraries of its own"
    torch.set_active(True)
    assert onnx.get_title() == "GPU ONNX Runtime (CUDA 13)"


class DamagedLock(gpubackend.AppImageRuntimes):
    def scan(self) -> gpubackend.Scan:
        raise gpusetup.LockError("linux-torch-cuda.txt", "torch has no hash")


def test_the_first_run_says_why_it_couldnt_look_for_the_gpu():
    """Not "Looking for a GPU…" for ever: a damaged lock is said, and Set up stays off."""
    dialog = gpupanel.FirstRunDialog(DamagedLock("runtimes", "python"), {}, lambda picked: None)
    until(lambda: dialog.found.get_title() != "Looking for a GPU…", timeout_s=3)
    assert dialog.found.get_title() == "Couldn't look for the GPU"
    assert "torch has no hash" in (dialog.found.get_subtitle() or "")
    assert dialog.go_clicks.clicks is gpupanel.Clicks.IGNORED, "nothing to set up"


def test_set_up_is_clickable_while_the_first_run_looks_and_ignores_the_click(
    rtx_runtimes, monkeypatch
):
    """Greyed out under a still pointer, it would miss the click once the GPU is found."""
    found = threading.Event()
    scan = rtx_runtimes.scan

    def held_scan() -> gpubackend.Scan:
        found.wait(10)
        return scan()

    monkeypatch.setattr(rtx_runtimes, "scan", held_scan)
    picked: list[list[setupcli.Choice]] = []
    dialog = gpupanel.FirstRunDialog(rtx_runtimes, {}, picked.append)
    assert dialog.go.get_sensitive(), "the click once the GPU is found must land"
    dialog.go.emit("clicked")
    assert picked == [], "nothing to set up before the GPU is found"
    found.set()
    until(lambda: setupcli.Choice.ONNX in dialog._switches)
    dialog.go.emit("clicked")
    assert picked and setupcli.Choice.TORCH in picked[0], "what's ticked is set up"


# ---------------------------------------------------------------------------
# The window: the GPU ONNX Runtime's automatic install
# ---------------------------------------------------------------------------
class Availability(enum.Enum):
    """Whether the GPU ONNX Runtime can install on the stand-in GPU."""

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"  # an AMD card before ROCm 7 is installed


class StandInRuntimes(gpubackend.AppImageRuntimes):
    """AppImage runtimes whose scan says what a case needs, and whose install waits."""

    def __init__(self, availability: Availability):
        super().__init__("runtimes", "python")
        self.availability = availability
        self.scans = 0
        self.installs: list[Offer] = []
        self.release = threading.Event()

    def scan(self) -> gpubackend.Scan:
        self.scans += 1
        onnx = (
            Offer(Component.ONNXRUNTIME, lock("linux-ort-cuda12.txt"), Default.ON)
            if self.availability is Availability.AVAILABLE
            else Offer(Component.ONNXRUNTIME, None, Default.OFF, why_not="it needs ROCm 7")
        )
        torch = Offer(Component.TORCH, None, Default.OFF, why_not="none here")
        return gpubackend.Scan(RTX_3060, Offers(torch, onnx))

    def install(self, offer, gpu, report, cancel) -> str:
        self.installs.append(offer)
        self.release.wait(10)
        return "Stand-in GPU"


class InstallingDialog:
    """GPU support's dialog, as far as the window asks, while one of its rows installs."""

    def running(self) -> bool:
        return True


class OpenDialog:
    """GPU support's dialog, open with nothing running, as far as the window asks."""

    def __init__(self):
        self.rescans = 0

    def running(self) -> bool:
        return False

    def rescan(self) -> None:
        self.rescans += 1


class OnnxWindow(Adw.Window):
    """Just what a worker's "device" message reaches, with the backend stood in."""

    _maybe_add_onnx_gpu = app.Window._maybe_add_onnx_gpu
    _rescan_gpu_dialog = app.Window._rescan_gpu_dialog

    def __init__(
        self, backend: StandInRuntimes, dialog: InstallingDialog | OpenDialog | None = None
    ):
        super().__init__()
        self._gpu_backend = backend
        self._gpu_dialog = dialog
        self._settings: dict[str, str] = {}
        self._onnx_auto_checked = False
        self.gpu_task = gpupanel.FooterTask()
        self.installed: list[Component] = []

    def _remember(self, **values: str) -> None:
        self._settings.update(values)

    def _on_gpu_installed(self, component: Component) -> None:
        self.installed.append(component)


def device(model: str, **extra) -> dict:
    """A worker's "device" message: `model` ran on the CPU."""
    return {"type": "device", "provider": "CPUExecutionProvider", "model": model, **extra}


def settle(window: OnnxWindow) -> None:
    """Let the scan thread report, and anything it starts begin."""
    settle_loop(1.0)


def test_an_onnx_only_model_on_the_cpu_installs_the_gpu_onnx_runtime_once():
    backend = StandInRuntimes(Availability.AVAILABLE)
    window = OnnxWindow(backend)
    window._maybe_add_onnx_gpu(device("silueta"))
    until(lambda: backend.installs)
    assert window._settings.get(app.ONNX_AUTO_KEY), "tried once: never again by itself"
    backend.release.set()
    until(lambda: window.installed == [Component.ONNXRUNTIME])


def test_gpu_support_open_meanwhile_shows_the_automatic_install_once_done():
    """Not Add for what the footer just put in place."""
    backend = StandInRuntimes(Availability.AVAILABLE)
    dialog = OpenDialog()
    window = OnnxWindow(backend, dialog)
    window._maybe_add_onnx_gpu(device("silueta"))
    until(lambda: backend.installs)
    seen = dialog.rescans
    backend.release.set()
    until(lambda: window.installed == [Component.ONNXRUNTIME])
    assert dialog.rescans > seen, "its rows say what's in place now"


@pytest.mark.parametrize(
    "message",
    [
        # A GPU fault moved Segment to the CPU: its rungs aren't models GPU ONNX runs.
        device("large", engine="torch", gpu_failed="out of memory"),
        # A background model a GPU fault moved to the CPU.
        device("silueta", engine="ort", gpu_failed="the GPU stopped responding"),
    ],
    ids=["segment after a fault", "a model after a fault"],
)
def test_a_cpu_run_after_a_gpu_fault_never_looks_for_the_gpu_onnx_runtime(message):
    backend = StandInRuntimes(Availability.AVAILABLE)
    window = OnnxWindow(backend)
    window._maybe_add_onnx_gpu(message)
    settle(window)
    assert backend.scans == 0
    assert app.ONNX_AUTO_KEY not in window._settings


def test_a_gpu_that_cant_run_it_yet_keeps_the_try_for_later():
    """An AMD card before ROCm 7 is installed: once it is, the next start tries."""
    backend = StandInRuntimes(Availability.UNAVAILABLE)
    window = OnnxWindow(backend)
    window._maybe_add_onnx_gpu(device("silueta"))
    until(lambda: backend.scans == 1)
    settle(window)
    assert app.ONNX_AUTO_KEY not in window._settings
    window._maybe_add_onnx_gpu(device("silueta"))
    settle(window)
    assert backend.scans == 1, "one look per session"


def test_the_automatic_install_waits_out_one_the_dialog_runs():
    backend = StandInRuntimes(Availability.AVAILABLE)
    window = OnnxWindow(backend, InstallingDialog())
    window._maybe_add_onnx_gpu(device("silueta"))
    settle(window)
    assert backend.scans == 0, "two setups at once: the second fails as busy"
    assert app.ONNX_AUTO_KEY not in window._settings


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
        self.pid = None

    def shutdown(self) -> None:
        self.events.append("worker shut down")


class Batch:
    def shutdown(self) -> None:
        pass


class Writer:
    def close(self) -> None:
        pass


class UpdatePanel:
    def stop(self) -> None:
        pass

    def closing(self, restart: Path | None, worker_pid: int | None) -> Path | None:
        return restart  # no Windows update: an AppImage's Restart, if any, starts after run()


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
        # The real window builds its update panel in __init__, before it can
        # be shown, so every close stops one.
        self.update_panel = UpdatePanel()
        # No Restart asked: a close only closes.
        self._restart_into = None
        self.tmpdir = str(tmp_path / "tmp")
        self.toasts: list[str] = []
        self.gpu_task = gpupanel.FooterTask()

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


def test_closing_the_window_stops_the_installs_it_runs(tmp_path):
    """Not a GPU test left running with no window: each install's cancel ends what it started."""
    window = SwapWindow(tmp_path)
    backend = BothRuntimes()
    dialog = gpupanel.GpuDialog(backend, lambda component: None)
    window._gpu_dialog = dialog
    torch = dialog.rows[Component.TORCH]
    until(lambda: torch.offer is not None)
    torch.action.emit("clicked")
    onnx = backend.scan().offers.onnx

    def job_for(task):
        def work(report, cancel):
            return backend.install(onnx, RTX_3060, report, cancel)

        return gpupanel.Job(work, task.progress, lambda result, error: None)

    window.gpu_task.start("Getting GPU support for Silueta", job_for)
    until(lambda: len(backend.installs) == 2)
    window._shut_down()
    assert sorted(backend.ended, key=lambda c: c.value) == [
        Component.ONNXRUNTIME,
        Component.TORCH,
    ], "both ended before the window was gone"


# ---------- the double and the window it stands in for ----------


def borrowed(double: type) -> list[str]:
    """The app.Window methods ``double`` runs as they are: the same function, borrowed."""
    return sorted(
        name
        for name, value in vars(double).items()
        if inspect.isfunction(value) and vars(app.Window).get(name) is value
    )


def borrowed_reads(double: type) -> dict[str, str]:
    """Each ``self.<name>`` the borrowed methods read, with the first method that reads it.

    A call to another borrowed method is followed into it, since it runs on the
    double too. A method the double defines itself ends the walk, and so does
    any call on another object (``self.batch.shutdown()`` is the stand-in Batch's).
    """
    shared = set(borrowed(double))
    reads: dict[str, str] = {}
    todo, seen = sorted(shared), set()
    while todo:
        method = todo.pop(0)
        if method in seen:
            continue
        seen.add(method)
        source = textwrap.dedent(inspect.getsource(vars(app.Window)[method]))
        for node in ast.walk(ast.parse(source)):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
                and isinstance(node.ctx, ast.Load)
            ):
                reads.setdefault(node.attr, f"Window.{method}")
                if node.attr in shared:
                    todo.append(node.attr)
    return reads


def test_the_double_has_everything_the_window_s_borrowed_methods_read(tmp_path):
    """A new field Window._shut_down reads fails here by name, not as an AttributeError
    in the middle of a GPU test."""
    window = SwapWindow(tmp_path)
    missing = [
        f"{name}, read by {method}"
        for name, method in sorted(borrowed_reads(SwapWindow).items())
        if not hasattr(window, name)
    ]
    assert missing == [], "SwapWindow lacks what the methods it borrows from app.Window read"
