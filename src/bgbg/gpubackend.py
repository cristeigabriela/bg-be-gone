"""The work behind GPU support (gpupanel.py): finding the GPU, and adding a runtime for it.

Two backends, one per kind of install:

- **AppImageRuntimes:** beside an AppImage, gpusetup.py installs PyTorch and
  the GPU ONNX Runtime into ~/.local/share/bg-be-gone/runtimes.
- **WindowsWorker:** on the Windows directml build, PyTorch goes into the
  worker itself. The window downloads and checks the lock's files
  (gpusetup.fetch), then the scripts Setup runs do the rest
  (Enable-PyTorch.ps1 -Stage). The tested worker waits beside the old one
  until the window closes its own worker; then put_in_place swaps them.

No GTK here, so tests drive them without a display.
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import IO, Protocol

import gpuruntime
import gpusetup
from gpuruntime import Component
from gpusetup import Default, Gpu, Offer, Offers, Progress, SetupError, State, Step

APP_DIR = os.path.dirname(os.path.abspath(__file__))


@dataclass(frozen=True)
class Scan:
    """What a look for the GPU found, and what each runtime can do on it."""

    gpu: Gpu
    offers: Offers
    note: str = ""  # something to fix first, such as /dev/kfd's permissions


class Backend(Protocol):
    """How this install finds the GPU and adds a runtime for it."""

    @property
    def log_path(self) -> str: ...

    def scan(self) -> Scan: ...

    def install(
        self,
        offer: Offer,
        gpu: Gpu,
        report: Callable[[Progress], None],
        cancel: threading.Event,
    ) -> str:
        """Install `offer`; the device its GPU test ran on. Raises SetupError."""
        ...

    def waiting(self) -> bool:
        """Whether an install waits for the window to close its worker (put_in_place)."""
        ...

    def put_in_place(self) -> None:
        """With the window's worker closed: swap in what install left waiting.

        Raises:
            OSError: the swap failed; the old one is back in place, and what
                waits still waits, for the next try.
        """
        ...

    def clear_leftovers(self) -> None:
        """Remove what a session that ended mid-install left; at the window's start."""
        ...


# ---------------------------------------------------------------------------
# Beside an AppImage
# ---------------------------------------------------------------------------
KFD_DENIED = (
    "ROCm can't open /dev/kfd: add yourself to the render group "
    "(sudo usermod -aG render $USER), log out and back in, then check again."
)
# A stand-in GPU for the UI tests (tests/ui), as BGBG_START_PAGE is a start
# page: a JSON file. Beside an AppImage it names the GPU, the locks and the
# GPU test to use; on Windows, the scripts and a worker folder of its own.
STANDIN_ENV = "BGBG_GPU_STANDIN"


class AppImageRuntimes:
    """The runtimes beside an AppImage, in ~/.local/share/bg-be-gone/runtimes (gpusetup.py)."""

    def __init__(self, root: str, python: str, standin: dict | None = None):
        self.root = root
        self.python = python
        self._standin = standin or {}
        self._context = gpusetup.Context(root=root, python=python)

    @property
    def log_path(self) -> str:
        return self._context.log_path

    @property
    def locks_dir(self) -> str:
        """The locks this AppImage ships, which its runtimes are judged against."""
        return self._standin.get("locks_dir") or gpusetup.LOCKS_DIR

    def scan(self) -> Scan:
        """The GPU, and what each runtime offers on its own.

        On its own: the ONNX Runtime offer is the one that runs without a
        PyTorch that isn't there (NVIDIA's CUDA 12 build, not CUDA 13's).
        """
        if self._standin:
            major, _, minor = self._standin.get("cap", "").partition(".")  # NVIDIA's, "8.6"
            gpu = gpusetup.Gpu(
                gpusetup.Vendor(self._standin["vendor"]),
                self._standin["name"],
                gfx=self._standin.get("gfx"),
                index=0,
                cap=(int(major), int(minor)) if major else None,
                driver=self._standin.get("driver"),
            )
            return Scan(gpu, self.offers(gpu, Default.OFF))
        gpu = gpusetup.detect()
        denied = gpu.vendor is gpusetup.Vendor.AMD and gpu.kfd is gpusetup.KfdAccess.DENIED
        return Scan(gpu, self.offers(gpu, Default.OFF), KFD_DENIED if denied else "")

    def offers(self, gpu: Gpu, torch_wanted: Default) -> Offers:
        """What `gpu` is offered, with PyTorch coming too or not (the first run's switch)."""
        if self._standin:
            return gpusetup.offers(
                gpu,
                self.root,
                locks_dir=self._standin["locks_dir"],
                run=lambda argv: "",
                torch_wanted=torch_wanted,
            )
        return gpusetup.offers(gpu, self.root, torch_wanted=torch_wanted)

    def install(self, offer, gpu, report, cancel) -> str:
        ctx = gpusetup.Context(root=self.root, python=self.python, progress=report, cancel=cancel)
        if self._standin:
            ctx.probe_script = self._standin["probe_script"]
        return gpusetup.install(offer, gpu, ctx).device

    def waiting(self) -> bool:
        """An update gpusetup left beside the runtime the window's worker runs on."""
        return any(os.path.isdir(gpuruntime.ready_folder(self.root, c)) for c in gpuruntime.ORDER)

    def put_in_place(self) -> None:
        problems = gpuruntime.promote(self.root)
        if problems:
            raise OSError(problems[0].reason)

    def clear_leftovers(self) -> None:
        pass  # gpusetup clears a killed setup's folders under its lock, when it next runs


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------
# The ONNX row on Windows: DirectML is the directml build's ONNX Runtime.
DIRECTML_RUNS_ONNX = "DirectML, part of this build, runs U²-Net, ISNet and Silueta on the GPU"
# What Enable-PyTorch.ps1 prints, which the window follows (its "==> " lines).
_TESTING = re.compile(r"^==> Starting the new worker")
_RUNS_ON = re.compile(r"^==> PyTorch runs on (?P<device>.+)$")
_STAGED = re.compile(r"^==> Staged: (?P<path>.+)$")
_FAILED = re.compile(r"^!! (?P<why>.+)$")
POWERSHELL_ARGS = ("-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File")


class ScriptFailedError(SetupError):
    """Enable-PyTorch.ps1 failed; its last words say why."""

    def __init__(self, why: str):
        super().__init__(why)


class WindowsWorker:
    """PyTorch added to the Windows directml worker, by the scripts Setup runs.

    `tools` holds Find-PyTorchGpu.ps1, Enable-PyTorch.ps1 and their locks, as
    the bundle ships them; `worker_dir` is the worker the window runs.
    """

    def __init__(self, tools: str, worker_dir: str, data_dir: str, powershell: str = "powershell"):
        self.tools = tools
        self.worker_dir = worker_dir.rstrip("\\/")
        self.powershell = powershell
        self._cache = os.path.join(data_dir, "runtime-downloads")
        self._log_path = os.path.join(data_dir, "setup.log")
        # The copies of the worker the window had the script build, one a line:
        # a session that ends before one moves in leaves it for the next to remove.
        self._copies_path = os.path.join(data_dir, "worker-copies.txt")
        self._copies_lock = threading.Lock()
        self._building: str | None = None  # the copy an install is building now
        # A tested worker, waiting for put_in_place. One a closed session couldn't
        # put in place (a file in use) waits for this one, in worker-tested.txt.
        self._tested_path = os.path.join(data_dir, "worker-tested.txt")
        self.staged: str | None = self._read_tested()

    @property
    def log_path(self) -> str:
        return self._log_path

    def _script(self, name: str, *args: str) -> list[str]:
        return [self.powershell, *POWERSHELL_ARGS, os.path.join(self.tools, name), *args]

    def scan(self) -> Scan:
        """Setup's own GPU check (Find-PyTorchGpu.ps1), and the worker's profile."""
        os.makedirs(self._cache, exist_ok=True)
        out = os.path.join(self._cache, "gpu-check.txt")
        subprocess.run(
            self._script("Find-PyTorchGpu.ps1", "-OutFile", out),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            creationflags=_no_window(),
            check=False,
        )
        answer = read_gpu_check(out)
        scan = scan_from(answer, os.path.join(self.tools, "locks"), self.worker_dir)
        if self.staged is not None and scan.offers.torch.available:
            # Tested, and waiting for the window's worker to close: not offered again.
            torch = dataclasses.replace(scan.offers.torch, state=State.STAGED)
            scan = dataclasses.replace(scan, offers=Offers(torch, scan.offers.onnx))
        return scan

    def install(self, offer, gpu, report, cancel) -> str:
        assert offer.lock is not None, "only an available offer installs"
        ctx = gpusetup.Context(
            root=os.path.dirname(self.worker_dir),
            cache=self._cache,
            log_path=self._log_path,
            progress=report,
            cancel=cancel,
            platform=gpusetup.Platform.WINDOWS_AMD64,
        )
        gpusetup.log(ctx, f"adding {offer.title} to {self.worker_dir} for {gpu.label}")
        files = gpusetup.fetch(ctx, offer.lock)
        report(Progress(Step.INSTALLING))
        # The window names the folder: the script's output comes in the console's
        # code page, which can't spell every profile folder's name.
        staged = f"{self.worker_dir}.new-{secrets.token_hex(4)}"
        with self._copies_lock:
            self._building = staged
            os.makedirs(os.path.dirname(self._copies_path), exist_ok=True)
            with open(self._copies_path, "a", encoding="utf-8") as copies:
                copies.write(staged + "\n")
        argv = self._script(
            "Enable-PyTorch.ps1",
            "-WorkerDir",
            self.worker_dir,
            "-FindLinks",
            self._cache,
            "-Stage",
            staged,
        )
        try:
            device = follow_script(argv, staged, report, cancel, ctx.log_path)
            with self._copies_lock:
                self.staged = staged
                with open(self._tested_path, "w", encoding="utf-8") as tested:
                    tested.write(staged + "\n")
        finally:
            with self._copies_lock:
                self._building = None
        for remote in files:
            gpuruntime.remove(os.path.join(self._cache, remote.filename))
        report(Progress(Step.DONE, 1, 1))
        return device

    def waiting(self) -> bool:
        return self.staged is not None

    def put_in_place(self) -> None:
        """Rename the staged worker in, then remove the old one in the background.

        The renames are Switch-OwnedFolder's (BgBeGone.Windows.psm1), done here
        so the window waits for two renames, not for PowerShell. The old
        folder goes by its inventory, as the scripts remove a worker. When a
        rename fails, the staged worker still waits, for the next restart.
        """
        staged = self.staged
        if staged is None:
            return
        if not os.path.isdir(staged):
            self._forget_tested()
            raise FileNotFoundError(errno.ENOENT, "the tested worker is gone", staged)
        old = f"{self.worker_dir}.old-{secrets.token_hex(4)}"
        os.rename(self.worker_dir, old)
        try:
            os.rename(staged, self.worker_dir)
        except OSError:
            os.rename(old, self.worker_dir)
            raise
        self._forget_tested()
        with open(self._log_path, "a", encoding="utf-8") as log:
            subprocess.Popen(
                self._script(
                    "Enable-PyTorch.ps1", "-WorkerDir", self.worker_dir, "-RemoveOld", old
                ),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=_no_window(),
            )

    def clear_leftovers(self) -> None:
        """Remove the copies of the worker an earlier session had built and never moved in.

        Only the window's own (worker-copies.txt), so each goes whole: a copy
        Setup's own run is building beside them stays. Runs on a thread: an
        install this session starts meanwhile keeps its copy.
        """
        with self._copies_lock:
            mine = {self.staged, self._building}
            listed = [path for path in self._read_copies() if path not in mine]
        gone = []
        for path in listed:
            gpuruntime.remove(path)
            if not os.path.lexists(path):
                gone.append(path)  # one with a file in use stays listed, for the next session
        with self._copies_lock:
            left = [path for path in self._read_copies() if path not in gone]
            with open(self._copies_path, "w", encoding="utf-8") as copies:
                copies.writelines(path + "\n" for path in left)

    def _read_tested(self) -> str | None:
        """The tested worker an earlier session left waiting, if it's still there."""
        try:
            with open(self._tested_path, encoding="utf-8") as tested:
                path = tested.read().strip()
        except FileNotFoundError:
            return None
        return path if path and os.path.isdir(path) else None

    def _forget_tested(self) -> None:
        with self._copies_lock:
            self.staged = None
            with contextlib.suppress(FileNotFoundError):
                os.remove(self._tested_path)

    def _read_copies(self) -> list[str]:
        try:
            with open(self._copies_path, encoding="utf-8") as copies:
                return [line.strip() for line in copies if line.strip()]
        except FileNotFoundError:
            return []


def _no_window() -> int:
    return subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def read_gpu_check(path: str) -> dict[str, str]:
    """Find-PyTorchGpu.ps1's key=value answer; an empty one when it wrote none."""
    try:
        with open(path, encoding="ascii", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return {"status": "Unsupported", "reason": "the GPU check didn't run"}
    return dict(line.split("=", 1) for line in lines if "=" in line)


def scan_from(answer: dict[str, str], locks_dir: str, worker_dir: str) -> Scan:
    """What GPU support offers on Windows, from the GPU check and the worker's records."""
    vendor = {"amd": gpusetup.Vendor.AMD, "nvidia": gpusetup.Vendor.NVIDIA}.get(
        answer.get("vendor", ""), gpusetup.Vendor.NONE
    )
    gpu = Gpu(vendor, answer.get("name") or "No GPU found", gfx=answer.get("gfx") or None)
    lock_name = answer.get("lock")
    if answer.get("status") == "Supported" and lock_name:
        lock = gpusetup.read_lock(os.path.join(locks_dir, lock_name))
        torch = Offer(Component.TORCH, lock, Default.ON, state=worker_torch_state(worker_dir, lock))
    else:
        torch = Offer(Component.TORCH, None, Default.OFF, why_not=answer.get("reason") or "no GPU")
    onnx = Offer(Component.ONNXRUNTIME, None, Default.OFF, state=State.BUILT_IN)
    return Scan(gpu, Offers(torch, onnx))


def worker_torch_state(worker_dir: str, lock: gpusetup.Lock) -> State:
    """Whether the worker has PyTorch (profile.json), and from this lock (versions.json)."""
    try:
        with open(os.path.join(worker_dir, "profile.json"), encoding="utf-8") as f:
            profile = json.load(f)
        with open(os.path.join(worker_dir, "versions.json"), encoding="utf-8") as f:
            versions = json.load(f)
    except (OSError, ValueError):
        return State.MISSING
    if "torch" not in profile.get("engines", []):
        return State.MISSING
    installed = versions.get("packages", {}).get("torch")
    return State.INSTALLED if installed == lock.pin_version("torch") else State.OUTDATED


def follow_script(
    argv: list[str],
    staged: str,
    report: Callable[[Progress], None],
    cancel: threading.Event,
    log_path: str,
) -> str:
    """Run Enable-PyTorch.ps1 -Stage `staged`, following its "==> " lines as steps.

    What its GPU test ran on. A cancel kills it with what it started (pip,
    the test worker), and removes `staged`. Its lines are only read for
    words: the console's code page can garble a path in them.

    Raises:
        CanceledError: canceled.
        ScriptFailedError: it failed, with its "!! " line as the reason.
    """
    with open(log_path, "a", encoding="utf-8") as log:
        log.write("\n==> " + " ".join(argv) + "\n")
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            creationflags=_no_window(),
        )
        killer = threading.Thread(target=_kill_on_cancel, args=(proc, cancel), daemon=True)
        killer.start()
        device = why = None
        said_staged = False
        step = Step.INSTALLING
        assert proc.stdout is not None, "Popen was asked for a stdout pipe"
        for raw in _lines(proc.stdout):
            log.write(raw)
            line = raw.strip()
            if _TESTING.match(line):
                step = Step.TESTING
                report(Progress(Step.TESTING))
            elif m := _RUNS_ON.match(line):
                device = m.group("device")
            elif _STAGED.match(line):
                said_staged = True
            elif m := _FAILED.match(line):
                why = m.group("why")
        code = proc.wait()
    if cancel.is_set():
        shutil.rmtree(staged, ignore_errors=True)
        raise gpusetup.CanceledError()
    if code != 0 or not said_staged or not os.path.isdir(staged):
        err = ScriptFailedError(why or f"Enable-PyTorch.ps1 exited with {code}; see {log_path}")
        err.step = step
        raise err
    return device or "the GPU"


def _lines(stream: IO[str]):
    yield from iter(stream.readline, "")


def _kill_on_cancel(proc: subprocess.Popen, cancel: threading.Event) -> None:
    while proc.poll() is None:
        if cancel.wait(0.2):
            if sys.platform == "win32":
                # The whole tree: pip and the test worker run under PowerShell.
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    capture_output=True,
                    creationflags=_no_window(),
                    check=False,
                )
            else:
                proc.kill()
            return


# ---------------------------------------------------------------------------
# Which one
# ---------------------------------------------------------------------------
def backend(environ, worker_python: str) -> Backend | None:
    """GPU support for this install; None where its installer adds it (a source install).

    Beside an AppImage, BGBG_RUNTIMES says where the runtimes go. On Windows,
    the directml build ships Enable-PyTorch.ps1 in tools\\ beside app\\, and
    `worker_python` is the worker's interpreter, at its folder's top.
    """
    root = environ.get(gpuruntime.ROOT_ENV)
    if root:
        python = environ.get("BGBG_VENV_PYTHON") or sys.executable
        return AppImageRuntimes(root, python, _standin(environ))
    if sys.platform == "win32":
        from plat.windows import data_dir

        # The UI tests' stand-in names its scripts and a worker folder of its
        # own: never the worker the test window runs.
        standin = _standin(environ) or {}
        tools = standin.get("tools") or os.path.normpath(
            os.path.join(APP_DIR, "..", "..", "..", "tools")
        )
        worker_dir = standin.get("worker_dir") or os.path.dirname(worker_python)
        if os.path.isfile(os.path.join(tools, "Enable-PyTorch.ps1")):
            return WindowsWorker(tools, worker_dir, data_dir())
    return None


def _standin(environ) -> dict | None:
    path = environ.get(STANDIN_ENV)
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)
