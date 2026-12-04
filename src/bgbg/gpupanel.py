"""GPU support in the window: what this PC's GPU runs, and adding what it doesn't yet.

The main menu's "GPU support…" opens a dialog with a row per runtime
(PyTorch, and ONNX Runtime's GPU build). Each says what it runs and what it
costs, and offers Add or Update. While one installs, its row shows the step
and a bar with bytes and time left, and Cancel; the old state stays until
the new one has passed its GPU test. "Check again" looks for the GPU anew,
after a driver or ROCm install.

The work behind it is a Backend (gpubackend.py): gpusetup.py beside an
AppImage, and Enable-PyTorch.ps1 on Windows. The dialog only draws what they
report. Also here: the first run's dialog, and the footer's task for an
install nobody opened a dialog for.
"""

from __future__ import annotations

import enum
import threading
import time
from collections.abc import Callable
from typing import Generic, TypeVar

from gi.repository import Adw, Gio, GLib, Gtk, Pango

import gpubackend
import gpusetup
import setupcli
from bytesize import size_text
from gpubackend import AppImageRuntimes, Backend, Scan
from gpuruntime import Component
from gpusetup import Default, FileDetail, Offer, Progress, SetupError, State, Step
from setupcli import Choice

# How often a running install's row redraws: the install reports far more often.
REDRAW_MS = 250
ROW_BAR_PX = 240  # a row's bar: room for "1/5 Downloading · 640 MB / 1.9 GB · 5:10 left"
FOOTER_BAR_PX = 120  # the footer's bar, beside the words that say the same
DIALOG_PX = 560  # GPU support's width: a runtime row's title, button and bar on one line
# The first run's height, its four rows and their group's note: its rows come after the
# GPU scan, and a dialog keeps the height it opened with.
FIRST_RUN_PX = 470
GOOD_MARK = "✓"
FAIL_MARK = "✗"
# The states a row offers Add or Update in; in any other, nothing waits to install.
WANTS_INSTALL = (State.MISSING, State.OUTDATED)


T = TypeVar("T")


class Job(Generic[T]):
    """Runs `work` on a thread and hands its latest progress to the main loop.

    The work reports from its thread as often as it likes; `on_progress` sees
    the latest report every REDRAW_MS, and `on_end` the result or the error,
    both on the main loop.
    """

    def __init__(
        self,
        work: Callable[[Callable[[Progress], None], threading.Event], T],
        on_progress: Callable[[Progress], None],
        on_end: Callable[[T | None, BaseException | None], None],
    ):
        self.cancel = threading.Event()
        self.ended = threading.Event()  # the work returned or raised: what it started is gone
        self._latest: Progress | None = None
        self._shown: Progress | None = None
        self._lock = threading.Lock()
        self._on_progress = on_progress
        self._on_end = on_end
        self._timer = GLib.timeout_add(REDRAW_MS, self._redraw)
        threading.Thread(target=self._run, args=(work,), name="gpu-setup", daemon=True).start()

    def _report(self, progress: Progress) -> None:
        with self._lock:
            self._latest = progress

    def _run(self, work) -> None:
        try:
            result = work(self._report, self.cancel)
        except BaseException as err:  # noqa: BLE001 - shown in the window
            GLib.idle_add(self._end, None, err)
            return
        finally:
            self.ended.set()
        GLib.idle_add(self._end, result, None)

    def _redraw(self) -> bool:
        with self._lock:
            latest = self._latest
        if latest is not None:
            self._on_progress(latest)
        return GLib.SOURCE_CONTINUE

    def _end(self, result: T | None, error: BaseException | None) -> bool:
        GLib.source_remove(self._timer)
        self._redraw()
        self._on_end(result, error)
        return GLib.SOURCE_REMOVE


# How long a closing window waits for its installs to stop: a cancel kills pip
# or the GPU test within CANCEL_POLL_S, and drops a download at its next piece.
STOP_WAIT_S = 10


def stop_jobs(jobs: list[Job]) -> None:
    """Cancel `jobs` and wait for each to end, so nothing they started outlives the window."""
    for job in jobs:
        job.cancel.set()
    deadline = time.monotonic() + STOP_WAIT_S
    for job in jobs:
        job.ended.wait(max(0.0, deadline - time.monotonic()))


class RowState(enum.Enum):
    IDLE = "idle"
    QUEUED = "queued"  # Add was clicked while another row installs: it starts next
    RUNNING = "running"


class Mark(enum.Enum):
    """What a row's mark says beside its button."""

    NONE = "none"
    INSTALLED = "installed"  # blue, with a check mark: blue is "good" for every eye
    WAITING = "waiting"  # installed and tested; in use once the current job ends


class Clicks(enum.Enum):
    """What a button under SteadyClicks does with a click."""

    TAKEN = "taken"
    IGNORED = "ignored"  # busy: it looks dimmed, and a click does nothing


class SteadyClicks:
    """Runs `on_click` for `button`'s clicks, and keeps it clickable while busy.

    While busy it looks dimmed and ignores clicks, but never greys out. GTK
    leaves a still pointer's target alone when a button under it turns
    sensitive again: greyed out where the pointer sits, a button would miss
    its next click until the pointer moved. test_gpu_panel_scan.py keeps
    gpupanel.py from greying one out.
    """

    def __init__(
        self, button: Gtk.Button, on_click: Callable[[], None], clicks: Clicks = Clicks.TAKEN
    ):
        self.button = button
        self.clicks = Clicks.TAKEN
        self.set(clicks)
        button.connect("clicked", lambda *_: self._clicked(on_click))

    def set(self, clicks: Clicks) -> None:
        self.clicks = clicks
        if clicks is Clicks.IGNORED:
            self.button.add_css_class("dim-label")
        else:
            self.button.remove_css_class("dim-label")

    def _clicked(self, on_click: Callable[[], None]) -> None:
        if self.clicks is Clicks.TAKEN:
            on_click()


def describe_offer(offer: Offer, device: str | None = None) -> str:
    """A row's subtitle: what the runtime runs and what it costs, or why it can't.

    `device` is what an install's GPU test ran on, once one passed here.
    """
    if offer.state is State.BUILT_IN:
        return gpubackend.DIRECTML_RUNS_ONNX
    if not offer.available:
        return f"Not available: {offer.why_not}"
    runs = gpusetup.RUNS[offer.component]
    if offer.state in (State.INSTALLED, State.STAGED):
        return f"Runs on {device} · {runs}" if device else f"{runs[:1].upper()}{runs[1:]}"
    return f"{size_text(offer.download_bytes)} download · {runs}"


def step_text(progress: Progress, elapsed_s: float) -> str:
    """'Downloading · 640 MB / 1.9 GB · 4.2 MB/s · 5:10 left', a bar's text."""
    words = gpusetup.progress_text(progress, elapsed_s, FileDetail.HIDDEN)
    number = gpusetup.STEPS.index(progress.step) + 1
    return f"{number}/{len(gpusetup.STEPS)} {progress.step.value} · {words}"


NOTHING_CHANGED = "Nothing changed."


def failure_text(err: BaseException, outcome: str = NOTHING_CHANGED) -> str:
    """'✗ Testing failed: <why>. Nothing changed.', or that it was canceled.

    `outcome` says what happens now, where that's more than "Nothing changed".
    """
    if isinstance(err, gpusetup.CanceledError):
        return f"Canceled. {outcome}"
    where = err.step.value if isinstance(err, SetupError) and err.step else "Setup"
    return f"{FAIL_MARK} {where} failed: {err}. {outcome}"


def hide_progress(bar: Gtk.ProgressBar) -> None:
    """Hide ``bar``, ending its pulse: every bar here hides through this.

    TRICK: a bar that pulsed (a step with no total) asks GTK for a frame at every
    tick while it's realized, hidden or not; a fraction ends that pulsing mode.
    Hidden as it was, the window repainted ~90 times a second until the next job.
    """
    bar.set_fraction(0)
    bar.set_visible(False)


class RuntimeRow(Adw.ActionRow):
    """One runtime: its state, its Add or Update button, and its progress while it installs."""

    def __init__(
        self,
        component: Component,
        start: Callable[[RuntimeRow], None],
        open_log: Callable[[], None],
    ):
        super().__init__(title=gpusetup.NAMES[component])
        self.component = component
        self.offer: Offer | None = None
        self.state = RowState.IDLE
        self.job: Job[str] | None = None
        self.device: str | None = None  # what this session's install ran its GPU test on
        self._last_step: Step | None = None
        self._step_started = time.monotonic()
        self.set_subtitle_lines(3)

        self.bar = Gtk.ProgressBar(show_text=True, valign=Gtk.Align.CENTER, visible=False)
        self.bar.set_size_request(ROW_BAR_PX, -1)
        self.bar.set_ellipsize(Pango.EllipsizeMode.END)
        self.mark = Gtk.Label(visible=False, valign=Gtk.Align.CENTER)
        self.log_button = Gtk.Button(label="Open log", valign=Gtk.Align.CENTER, visible=False)
        self.log_button.add_css_class("flat")
        self.log_button.connect("clicked", lambda *_: open_log())
        self.action = Gtk.Button(valign=Gtk.Align.CENTER, visible=False)
        self.action_clicks = SteadyClicks(self.action, lambda: self._on_action(start))
        for widget in (self.bar, self.mark, self.log_button, self.action):
            self.add_suffix(widget)

    def show_offer(self, offer: Offer) -> None:
        self.offer = offer
        if self.state is RowState.RUNNING:
            return
        self.state = RowState.IDLE
        self.set_title(offer.title if offer.available else gpusetup.NAMES[offer.component])
        self.set_subtitle(describe_offer(offer, self.device))
        hide_progress(self.bar)
        self.log_button.set_visible(False)
        installed = offer.state is State.BUILT_IN or (
            offer.available and offer.state is State.INSTALLED
        )
        if offer.available and offer.state is State.STAGED:
            self._set_mark(Mark.WAITING)
        else:
            self._set_mark(Mark.INSTALLED if installed else Mark.NONE)
        labels = {State.MISSING: "Add", State.OUTDATED: "Update"}
        label = labels.get(offer.state) if offer.available else None
        self.action.set_visible(label is not None)
        if label:
            self.action.set_label(label)
            self.action.remove_css_class("destructive-action")
            self.action.add_css_class("suggested-action")

    def _set_mark(self, mark: Mark) -> None:
        labels = {
            Mark.INSTALLED: f"{GOOD_MARK} Installed",
            Mark.WAITING: f"{GOOD_MARK} Installed · waiting for the current job",
        }
        self.mark.set_label(labels.get(mark, ""))
        self.mark.set_visible(mark is not Mark.NONE)
        if mark is not Mark.NONE:
            self.mark.add_css_class("gpu-good")
        else:
            self.mark.remove_css_class("gpu-good")

    def _on_action(self, start: Callable[[RuntimeRow], None]) -> None:
        if self.state is RowState.RUNNING:
            if self.job is not None:
                self.job.cancel.set()
                self.action_clicks.set(Clicks.IGNORED)  # until it's Add again
                self.action.set_label("Canceling…")
            return
        start(self)

    def queued(self, after: str) -> None:
        """Waiting for another row's install: it starts once that ends, or Cancel drops it."""
        self.state = RowState.QUEUED
        self.mark.set_visible(False)
        self.log_button.set_visible(False)
        self.set_subtitle(f"Starts after {after}")
        self.action.set_label("Cancel")
        self.action.remove_css_class("suggested-action")
        self.action.set_visible(True)

    def started(self, job: Job[str]) -> None:
        self.job = job
        self.state = RowState.RUNNING
        self._last_step = None
        self.mark.set_visible(False)
        self.log_button.set_visible(False)
        self.bar.set_visible(True)
        self.bar.set_fraction(0)
        self.bar.set_text("Starting…")
        # Short while the bar takes the row's width: the bar says the rest.
        if self.offer is not None:
            self.set_subtitle(f"{size_text(self.offer.download_bytes)} download")
        self.action.set_label("Cancel")
        self.action.remove_css_class("suggested-action")
        self.action.set_visible(True)

    def progress(self, progress: Progress) -> None:
        if progress.step is not self._last_step:
            self._last_step = progress.step
            self._step_started = time.monotonic()
        self.bar.set_text(step_text(progress, time.monotonic() - self._step_started))
        if progress.fraction is None:
            self.bar.pulse()
        else:
            self.bar.set_fraction(progress.fraction)

    def finished(self, device: str | None, error: BaseException | None) -> None:
        self.state = RowState.IDLE
        self.job = None
        hide_progress(self.bar)
        self.action_clicks.set(Clicks.TAKEN)
        if error is None:
            self.device = device
            self._set_mark(Mark.INSTALLED)
            self.action.set_visible(False)
            self.set_subtitle(f"Runs on {device}. bg-be-gone uses it from the next job on.")
            return
        self.set_subtitle(failure_text(error))
        self._set_mark(Mark.NONE)
        canceled = isinstance(error, gpusetup.CanceledError)
        # A cancel offers the same button again; a failure offers Retry, and its log.
        self.log_button.set_visible(not canceled)
        if canceled and self.offer is not None and self.offer.state is State.OUTDATED:
            self.action.set_label("Update")
        else:
            self.action.set_label("Add" if canceled else "Retry")
        self.action.add_css_class("suggested-action")
        self.action.set_visible(True)


class GpuDialog(Adw.Dialog):
    """'GPU support': the GPU found, a row per runtime, and Check again.

    `queue` lists runtimes to install one after the other once the GPU is
    found, as the first run's Set up asks; `on_queue_done` runs after the last.
    """

    def __init__(
        self,
        backend: Backend,
        on_installed: Callable[[Component], None],
        queue: tuple[Component, ...] = (),
        on_queue_done: Callable[[], None] = lambda: None,
    ):
        super().__init__(title="GPU support", content_width=DIALOG_PX)
        self._backend = backend
        self._on_installed = on_installed
        self._queue = list(queue)
        self._on_queue_done = on_queue_done
        self._scan: Scan | None = None

        page = Adw.PreferencesPage()
        found_group = Adw.PreferencesGroup(title="This PC")
        self.found = Adw.ActionRow(title="Looking for a GPU…")
        self.found.add_prefix(Gtk.Image.new_from_icon_name("video-display-symbolic"))
        self.check = Gtk.Button(label="Check again", valign=Gtk.Align.CENTER)
        self.check_clicks = SteadyClicks(self.check, self.rescan)
        self.check.add_css_class("flat")
        self.check.set_tooltip_text("Look for the GPU again, after a driver or ROCm install")
        self.found.add_suffix(self.check)
        found_group.add(self.found)
        page.add(found_group)

        runtimes = Adw.PreferencesGroup(
            title="GPU runtimes",
            description="Each is checked against its hash, and tested on the GPU before it "
            "replaces what runs now.",
        )
        self.rows = {
            c: RuntimeRow(c, self._on_row_action, self._open_log)
            for c in (Component.TORCH, Component.ONNXRUNTIME)
        }
        for row in self.rows.values():
            runtimes.add(row)
        page.add(runtimes)

        view = Adw.ToolbarView()
        view.add_top_bar(Adw.HeaderBar())
        view.set_content(page)
        self.set_child(view)
        self.rescan()

    def running(self) -> bool:
        return any(r.state is RowState.RUNNING for r in self.rows.values())

    def stop(self) -> list[Job]:
        """Drop the installs queued; the ones running, for a closing window to stop."""
        self._queue.clear()
        return [r.job for r in self.rows.values() if r.job is not None]

    def _on_row_action(self, row: RuntimeRow) -> None:
        """Add or Update: now, or after the install that runs. A queued row's Cancel drops it.

        One install at a time; the button stays clickable either way: one made
        insensitive under the pointer misses the next click until the pointer moves.
        """
        if row.state is RowState.QUEUED:
            if row.component in self._queue:
                self._queue.remove(row.component)
            if row.offer is not None:
                row.show_offer(row.offer)
            return
        running = next((r for r in self.rows.values() if r.state is RowState.RUNNING), None)
        if running is not None:
            self._queue.append(row.component)
            row.queued(running.get_title())
            return
        self._start(row)

    def rescan(self) -> None:
        if self.running():
            return
        self.check_clicks.set(Clicks.IGNORED)
        self.found.set_title("Looking for a GPU…")
        self.found.set_subtitle("")

        def work():
            try:
                scan = self._backend.scan()
            except (OSError, SetupError) as err:
                GLib.idle_add(self._scan_failed, err)
                return
            GLib.idle_add(self._show_scan, scan)

        threading.Thread(target=work, name="gpu-scan", daemon=True).start()

    def _scan_failed(self, err: BaseException) -> bool:
        self.check_clicks.set(Clicks.TAKEN)
        self.found.set_title("Couldn't look for the GPU")
        self.found.set_subtitle(str(err))
        self._start_queued()  # on the offers it had: a queued row doesn't wait for ever
        return GLib.SOURCE_REMOVE

    def _show_scan(self, scan: Scan) -> bool:
        self._scan = scan
        self.check_clicks.set(Clicks.TAKEN)
        self.found.set_title(f"Found: {scan.gpu.label}")
        self.found.set_subtitle(scan.note)
        for offer in scan.offers:
            self.rows[offer.component].show_offer(offer)
        self._start_queued()  # after an install too: the next one in line
        return GLib.SOURCE_REMOVE

    def _start_queued(self) -> None:
        """Start the next queued runtime that can install; say so when none is left."""
        if self.running():
            return
        while self._queue:
            row = self.rows[self._queue.pop(0)]
            offer = row.offer
            if offer is not None and offer.available and offer.state in WANTS_INSTALL:
                self._start(row)
                return
            if row.state is RowState.QUEUED and offer is not None:
                row.show_offer(offer)  # nothing left to add
        done, self._on_queue_done = self._on_queue_done, lambda: None
        done()

    def _start(self, row: RuntimeRow) -> None:
        if self._scan is None or row.offer is None or self.running():
            return
        offer, gpu = row.offer, self._scan.gpu
        self.check_clicks.set(Clicks.IGNORED)

        def work(report, cancel):
            return self._backend.install(offer, gpu, report, cancel)

        def end(device, error):
            row.finished(device, error)
            self.check_clicks.set(Clicks.TAKEN)
            if error is None:
                self._on_installed(row.component)
                self.rescan()  # its offers change
            else:
                self._start_queued()

        row.started(Job(work, row.progress, end))

    def _open_log(self) -> None:
        Gio.AppInfo.launch_default_for_uri(GLib.filename_to_uri(self._backend.log_path), None)


# ---------------------------------------------------------------------------
# The first run
# ---------------------------------------------------------------------------
class FirstRunDialog(Adw.Dialog):
    """'Set up bg-be-gone', once, the first time an AppImage starts with no terminal.

    The same choices as `--setup` (setupcli.py), as switches with their sizes:
    a menu entry, PyTorch, the GPU ONNX Runtime and the first model. Set up
    hands the ticked ones to `on_setup`; Not now hands it none.
    """

    def __init__(
        self, runtimes: AppImageRuntimes, environ, on_setup: Callable[[list[setupcli.Choice]], None]
    ):
        super().__init__(
            title="Set up bg-be-gone",
            content_width=DIALOG_PX,
            content_height=FIRST_RUN_PX,
            can_close=False,
        )
        self._runtimes = runtimes
        self._environ = environ
        self._on_setup = on_setup
        self._switches: dict[setupcli.Choice, Adw.SwitchRow] = {}

        self.found = Adw.ActionRow(title="Looking for a GPU…")
        self.found.add_prefix(Gtk.Image.new_from_icon_name("video-display-symbolic"))
        top = Adw.PreferencesGroup()
        top.add(self.found)
        self.choices = Adw.PreferencesGroup(
            title="Set up",
            description="Everything goes in your home folder. Downloads are checked against "
            "their hashes; GPU support is tested on the GPU before it's used.",
        )
        page = Adw.PreferencesPage()
        page.add(top)
        page.add(self.choices)

        later = Gtk.Button(label="Not now")
        later.connect("clicked", lambda *_: self._close([]))
        self.go = Gtk.Button(label="Set up")
        self.go.add_css_class("suggested-action")
        # Nothing to set up until the GPU is found.
        self.go_clicks = SteadyClicks(self.go, lambda: self._close(self._picked()), Clicks.IGNORED)
        header = Adw.HeaderBar(show_end_title_buttons=False, show_start_title_buttons=False)
        header.pack_start(later)
        header.pack_end(self.go)
        view = Adw.ToolbarView()
        view.add_top_bar(header)
        view.set_content(page)
        self.set_child(view)

        # The lines with PyTorch coming and without, by whether it comes. Two
        # follow PyTorch's switch: NVIDIA's GPU ONNX Runtime build depends on
        # it (gpusetup.offers), and the first model is the engine's file.
        self._lines_with: dict[Default, dict[Choice, setupcli.Item]] = {}

        def work():
            try:
                scan = runtimes.scan()
                for wanted in Default:
                    lines = setupcli.build_items(
                        runtimes.offers(scan.gpu, wanted),
                        runtimes.root,
                        environ,
                        torch_wanted=wanted,
                    )
                    self._lines_with[wanted] = {item.choice: item for item in lines}
                items = setupcli.build_items(
                    runtimes.offers(scan.gpu, Default.ON), runtimes.root, environ
                )
            except (OSError, SetupError) as err:  # a damaged lock, an unreadable folder
                GLib.idle_add(self._scan_failed, err)
                return
            GLib.idle_add(self._show, scan, items)

        threading.Thread(target=work, name="gpu-scan", daemon=True).start()

    def _scan_failed(self, err: BaseException) -> bool:
        """Say why, as GPU support does; Not now is the way on."""
        self.found.set_title("Couldn't look for the GPU")
        self.found.set_subtitle(str(err))
        return GLib.SOURCE_REMOVE

    def _show(self, scan: Scan, items: list[setupcli.Item]) -> bool:
        self.found.set_title(f"Found: {scan.gpu.label}")
        self.found.set_subtitle(scan.note)
        for item in items:
            row = Adw.SwitchRow()
            self._switches[item.choice] = row
            self._show_item(item)
            row.set_active(item.pick is setupcli.Pick.ON)
            self.choices.add(row)
        self._switches[Choice.TORCH].connect("notify::active", self._on_torch_switched)
        self.go_clicks.set(Clicks.TAKEN)
        return GLib.SOURCE_REMOVE

    def _show_item(self, item: setupcli.Item) -> None:
        row = self._switches[item.choice]
        row.set_title(item.title)
        row.set_subtitle(f"Not available: {item.why_not}" if item.why_not else item.detail)
        row.set_sensitive(not item.why_not)

    def _on_torch_switched(self, torch: Adw.SwitchRow, _param) -> None:
        """Show the ONNX Runtime build and the model file for PyTorch coming, or not."""
        wanted = Default.ON if torch.get_active() and torch.get_sensitive() else Default.OFF
        for choice in (Choice.ONNX, Choice.MODEL):
            self._show_item(self._lines_with[wanted][choice])

    def _picked(self) -> list[setupcli.Choice]:
        return [c for c, row in self._switches.items() if row.get_active() and row.get_sensitive()]

    def _close(self, picked: list[setupcli.Choice]) -> None:
        self.force_close()
        self._on_setup(picked)


# ---------------------------------------------------------------------------
# A job in the footer
# ---------------------------------------------------------------------------
class FooterTask(Gtk.Box):
    """A background job in the window's footer: what it does, a bar, and Cancel.

    For work the user didn't open a dialog for: the GPU ONNX Runtime that
    installs itself the first time an ONNX-only model runs on the CPU, and the
    first model after the first run's setup.
    """

    def __init__(self):
        super().__init__(orientation=Gtk.Orientation.HORIZONTAL, spacing=8, visible=False)
        self.label = Gtk.Label(xalign=0)
        self.label.add_css_class("dim-label")
        self.label.set_ellipsize(Pango.EllipsizeMode.END)
        self.bar = Gtk.ProgressBar(valign=Gtk.Align.CENTER)
        self.bar.add_css_class("footer-progress")
        self.bar.set_size_request(FOOTER_BAR_PX, -1)
        self.cancel = Gtk.Button(label="Cancel", valign=Gtk.Align.CENTER)
        self.cancel_clicks = SteadyClicks(self.cancel, self._cancel)
        self.cancel.add_css_class("flat")
        for widget in (self.label, self.bar, self.cancel):
            self.append(widget)
        self.job: Job | None = None
        self._what = ""
        self._step_started = time.monotonic()
        self._last_step: Step | None = None
        self._next: list[tuple[str, Callable[[FooterTask], Job]]] = []

    def start(self, what: str, job_for: Callable[[FooterTask], Job]) -> None:
        """Show `what` ("Getting GPU support for ISNet General") and run its job.

        While another job runs, this one waits for it to end: the footer has
        one bar and one Cancel.
        """
        if self.job is not None:
            self._next.append((what, job_for))
            return
        self._what = what
        self._last_step = None
        self._show_good(Mark.NONE)
        self.label.set_label(what)
        self.bar.set_visible(True)
        self.bar.set_fraction(0)
        self.cancel.set_visible(True)
        self.cancel_clicks.set(Clicks.TAKEN)
        self.set_visible(True)
        self.job = job_for(self)

    def progress(self, progress: Progress) -> None:
        if progress.step is not self._last_step:
            self._last_step = progress.step
            self._step_started = time.monotonic()
        words = gpusetup.progress_text(
            progress, time.monotonic() - self._step_started, FileDetail.HIDDEN
        )
        self.label.set_label(f"{self._what} · {progress.step.value} · {words}")
        if progress.fraction is None:
            self.bar.pulse()
        else:
            self.bar.set_fraction(progress.fraction)

    def succeeded(self, text: str) -> None:
        """'✓ GPU support for Silueta is in place', in blue."""
        self._finish(f"{GOOD_MARK} {text}", Mark.INSTALLED)

    def failed(self, text: str) -> None:
        """failure_text's words, which carry their own ✗ (or say it was canceled)."""
        self._finish(text, Mark.NONE)

    def _finish(self, text: str, mark: Mark) -> None:
        """Say how it ended, without the bar, until the next job or a while passes.

        A job waiting its turn starts at once, with the bar and Cancel left where
        they are: hidden and shown again under a still pointer, Cancel would miss
        its next click until the pointer moved.
        """
        self.job = None
        if self._next:
            self.start(*self._next.pop(0))
            return
        hide_progress(self.bar)
        self.cancel.set_visible(False)
        self._show_good(mark)
        self.label.set_label(text)
        GLib.timeout_add_seconds(FOOTER_RESULT_S, self._hide_if, text)

    def _show_good(self, mark: Mark) -> None:
        if mark is Mark.INSTALLED:
            self.label.remove_css_class("dim-label")
            self.label.add_css_class("gpu-good")
        else:
            self.label.remove_css_class("gpu-good")
            self.label.add_css_class("dim-label")

    def _hide_if(self, text: str) -> bool:
        if self.job is None and self.label.get_label() == text:
            self.set_visible(False)
        return GLib.SOURCE_REMOVE

    def _cancel(self) -> None:
        if self.job is not None:
            self.job.cancel.set()
            self.cancel_clicks.set(Clicks.IGNORED)  # until the next job's

    def stop(self) -> list[Job]:
        """Drop the jobs waiting their turn; the running one, for a closing window to stop."""
        self._next.clear()
        return [self.job] if self.job is not None else []


FOOTER_RESULT_S = 12  # how long the footer says how a job ended
