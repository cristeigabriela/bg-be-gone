#!/usr/bin/env python3
"""Drive bg-be-gone's real window from a script: launch a test instance, act, look, record.

Standard library and ctypes only; Windows. tools/uidrive.md has the guide.

    uidrive.py launch  [launch options]           start an instance, print its port
    uidrive.py run SCRIPT.json [--attach PORT | launch options] [--input posted|real]
    uidrive.py call PORT OP [JSON]                one request, its reply printed
    uidrive.py stop PORT                          close an instance this tool started
    uidrive.py analyze RECORDING                  redo a recording's frame analysis
    uidrive.py diff SESSION_A SESSION_B           compare their matching screenshots
    uidrive.py compare BEFORE AFTER --out DIR     before | after pictures, MP4 and GIF
    uidrive.py run SCRIPT.json --baseline main    the script on main and here, compared
    uidrive.py hidden --log FILE -- CMD...        run CMD on a hidden desktop (GTK tests)

Every instance gets its own application id, port and app folders, so it never
reaches a bg-be-gone the user runs (that one has no automation port at all),
and many run at once. Input comes in one of two ways:

- posted (the default): the app posts Win32 mouse and key messages to its own
  window. The real cursor and focus are untouched; it works on a hidden desktop.
- real: SendInput moves the real mouse and keyboard, for a final feel check. One
  real session at a time (a system-wide mutex); the instance is brought to the
  front first; moving the mouse yourself, or into a screen corner, stops it.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import enum
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src" / "bgbg"))
sys.path.insert(1, str(REPO / "tests"))
import rawpng  # noqa: E402
from releaseserver import Pace, ReleaseServer  # noqa: E402

REAL_APP_ID = "io.github.cristeigabriela.BgBeGone"  # the user's own app: never driven
ROOT = Path(tempfile.gettempdir()) / "uidrive"
FRAME_MS = 16.7  # one frame at 60 Hz
LATE_MS = 33.3  # two frames: one was dropped
IDLE_GAP_MS = 250.0  # a longer gap is the app resting, not a slow frame
CONNECT_TIMEOUT_S = 90.0


class Desktop(enum.Enum):
    HIDDEN = "hidden"  # a desktop of its own: never on screen, never takes focus
    REAL = "real"  # the user's desktop


class Renderer(enum.Enum):
    CAIRO = "cairo"  # software: no GPU in a driver session
    APP = "app"  # whatever the app picks for itself (its GPU path on Windows)


class InputWay(enum.Enum):
    POSTED = "posted"
    REAL = "real"


class Failure(enum.Enum):
    """What a request does when the app answers that it failed."""

    RAISE = "raise"  # raise UidriveError with the app's reason
    REPORT = "report"  # return the reply, "ok": false and all


class Stroke(enum.Enum):
    """A key going down or coming up."""

    DOWN = "down"
    UP = "up"


class UidriveError(Exception):
    pass


# ---------- Win32 ----------


class W:
    """Win32 calls. Python ships no binding for these constants, so each is named
    as in its header, which is cited beside it."""

    # winuser.h / winbase.h
    GENERIC_ALL = 0x10000000  # winnt.h
    CREATE_UNICODE_ENVIRONMENT = 0x00000400  # winbase.h, process creation flags
    CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # Windows only
    STARTF_USESTDHANDLES = 0x00000100  # winbase.h, STARTUPINFO.dwFlags
    EXTENDED_STARTUPINFO_PRESENT = 0x00080000  # winbase.h, process creation flags
    PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002  # winbase.h
    PROCESS_TERMINATE = 0x0001  # winnt.h, process access rights
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    SYNCHRONIZE = 0x00100000
    TH32CS_SNAPPROCESS = 0x00000002  # tlhelp32.h
    WAIT_OBJECT_0 = 0x00000000  # winbase.h, WaitForSingleObject's results
    WAIT_ABANDONED = 0x00000080
    WAIT_TIMEOUT = 0x00000102
    # winuser.h, SendInput: INPUT.type, MOUSEINPUT.dwFlags, KEYBDINPUT.dwFlags
    INPUT_MOUSE = 0
    INPUT_KEYBOARD = 1
    MOUSEEVENTF_MOVE = 0x0001
    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    MOUSEEVENTF_RIGHTDOWN = 0x0008
    MOUSEEVENTF_RIGHTUP = 0x0010
    MOUSEEVENTF_MIDDLEDOWN = 0x0020
    MOUSEEVENTF_MIDDLEUP = 0x0040
    MOUSEEVENTF_WHEEL = 0x0800
    MOUSEEVENTF_VIRTUALDESK = 0x4000
    MOUSEEVENTF_ABSOLUTE = 0x8000
    KEYEVENTF_EXTENDEDKEY = 0x0001
    KEYEVENTF_KEYUP = 0x0002
    WHEEL_DELTA = 120
    # winuser.h, GetSystemMetrics: the virtual screen, all monitors together
    SM_XVIRTUALSCREEN = 76
    SM_YVIRTUALSCREEN = 77
    SM_CXVIRTUALSCREEN = 78
    SM_CYVIRTUALSCREEN = 79
    # windef.h: DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, so screen pixels are physical
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4

    # Loaded on Windows only, so the module imports elsewhere and CI's Linux
    # pyright checks its pure parts. Each function that calls Win32 asserts
    # Windows first: type checkers read that, and skip the rest off Windows.
    if sys.platform == "win32":
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)


if sys.platform == "win32":
    W.user32.CreateDesktopW.restype = wt.HANDLE
    W.user32.OpenDesktopW.restype = wt.HANDLE
    W.user32.GetForegroundWindow.restype = wt.HWND
    W.user32.VkKeyScanW.argtypes = [wt.WCHAR]
    W.user32.VkKeyScanW.restype = ctypes.c_short
    W.kernel32.OpenProcess.restype = wt.HANDLE
    W.kernel32.CreateMutexW.restype = wt.HANDLE
    W.kernel32.CreateToolhelp32Snapshot.restype = wt.HANDLE


class STARTUPINFOW(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("lpReserved", wt.LPWSTR),
        ("lpDesktop", wt.LPWSTR),
        ("lpTitle", wt.LPWSTR),
        ("dwX", wt.DWORD),
        ("dwY", wt.DWORD),
        ("dwXSize", wt.DWORD),
        ("dwYSize", wt.DWORD),
        ("dwXCountChars", wt.DWORD),
        ("dwYCountChars", wt.DWORD),
        ("dwFillAttribute", wt.DWORD),
        ("dwFlags", wt.DWORD),
        ("wShowWindow", wt.WORD),
        ("cbReserved2", wt.WORD),
        ("lpReserved2", ctypes.c_void_p),
        ("hStdInput", wt.HANDLE),
        ("hStdOutput", wt.HANDLE),
        ("hStdError", wt.HANDLE),
    ]


class STARTUPINFOEXW(ctypes.Structure):
    _fields_ = [("StartupInfo", STARTUPINFOW), ("lpAttributeList", ctypes.c_void_p)]


class PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("hProcess", wt.HANDLE),
        ("hThread", wt.HANDLE),
        ("dwProcessId", wt.DWORD),
        ("dwThreadId", wt.DWORD),
    ]


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wt.DWORD),
        ("cntUsage", wt.DWORD),
        ("th32ProcessID", wt.DWORD),
        ("th32DefaultHeapID", ctypes.c_void_p),
        ("th32ModuleID", wt.DWORD),
        ("cntThreads", wt.DWORD),
        ("th32ParentProcessID", wt.DWORD),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", wt.DWORD),
        ("szExeFile", ctypes.c_wchar * 260),
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wt.LONG),
        ("dy", wt.LONG),
        ("mouseData", wt.DWORD),
        ("dwFlags", wt.DWORD),
        ("time", wt.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wt.WORD),
        ("wScan", wt.WORD),
        ("dwFlags", wt.DWORD),
        ("time", wt.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("_pad", ctypes.c_byte * 32),
    ]  # HARDWAREINPUT's room; never used


class INPUT(ctypes.Structure):
    _fields_ = [("type", wt.DWORD), ("u", _INPUTUNION)]


def _children_of(pid: int) -> list[int]:
    """Process ids whose parent is ``pid``, recursively."""
    assert sys.platform == "win32"
    snap = W.kernel32.CreateToolhelp32Snapshot(W.TH32CS_SNAPPROCESS, 0)
    parents: dict[int, list[int]] = {}
    entry = PROCESSENTRY32W()
    entry.dwSize = ctypes.sizeof(entry)
    ok = W.kernel32.Process32FirstW(snap, ctypes.byref(entry))
    while ok:
        parents.setdefault(entry.th32ParentProcessID, []).append(entry.th32ProcessID)
        ok = W.kernel32.Process32NextW(snap, ctypes.byref(entry))
    W.kernel32.CloseHandle(snap)
    out, todo = [], [pid]
    while todo:
        for child in parents.get(todo.pop(), []):
            if child not in out and child != pid:
                out.append(child)
                todo.append(child)
    return out


def _alive(pid: int) -> bool:
    assert sys.platform == "win32"
    handle = W.kernel32.OpenProcess(W.SYNCHRONIZE, False, pid)
    if not handle:
        return False
    try:
        return W.kernel32.WaitForSingleObject(handle, 0) == W.WAIT_TIMEOUT
    finally:
        W.kernel32.CloseHandle(handle)


def _terminate(pid: int) -> None:
    assert sys.platform == "win32"
    handle = W.kernel32.OpenProcess(W.PROCESS_TERMINATE, False, pid)
    if handle:
        W.kernel32.TerminateProcess(handle, 1)
        W.kernel32.CloseHandle(handle)


# ---------- launching ----------


@dataclass
class LaunchConfig:
    tree: Path  # the checkout whose src/bgbg/app.py runs
    python: Path  # a Python with GTK 4, libadwaita and PyGObject
    worker_python: Path  # a Python with the worker's packages
    desktop: Desktop = Desktop.HIDDEN
    renderer: Renderer = Renderer.CAIRO
    size: tuple[int, int] = (1300, 820)
    models: Path | None = None  # a models folder to hard-link in: no downloads
    image: Path | None = None
    scratch: Path | None = None
    settings: dict[str, Any] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)  # extra variables, e.g. GDK_DEBUG
    # The stand-in GitHub's latest release (e.g. v1.5.0); None: no release yet.
    release: str | None = None
    # Its metainfo, with that release's notes; by default the tree's own.
    release_notes: Path | None = None
    # How long it waits before each answer, so a recording can catch the banner rising.
    release_latency_s: float = 0.0
    # A folder whose files are the release's downloads, e.g. an AppImage and SHA256SUMS.
    release_assets: Path | None = None
    # A folder standing in for the repository at the release's tag, e.g. packaging/locks/.
    release_raw: Path | None = None
    # How the stand-in sends its downloads: slow, so a download's progress shows.
    release_pace: Pace = Pace.WHOLE


# What the stand-in release's files weigh, as v1.4.0's did, for the update dialog's size.
STAND_IN_SIZES = {
    "win64-setup.exe": 180_870_927,
    "cuda-win64-setup.exe": 1_466_765_946,
    "x86_64.AppImage": 225_778_168,
}
# Each instance's stand-in GitHub, by port, closed when the instance stops.
_STAND_INS: dict[int, ReleaseServer] = {}


def _stand_in(cfg: LaunchConfig) -> ReleaseServer:
    """A stand-in GitHub for one instance: no driven instance ever asks the real one.

    It serves ``cfg.release`` (none by default, so the check finds nothing),
    that release's metainfo and its files' sizes, and the files and repository
    files ``cfg.release_assets`` and ``cfg.release_raw`` hold.
    """
    notes = (
        cfg.release_notes or cfg.tree / "data" / "io.github.cristeigabriela.BgBeGone.metainfo.xml"
    )
    sizes = {}
    if cfg.release is not None:
        version = cfg.release.removeprefix("v")
        sizes = {f"bg-be-gone-{version}-{suffix}": n for suffix, n in STAND_IN_SIZES.items()}
    files = {}
    if cfg.release_assets is not None:
        files = {p.name: p.read_bytes() for p in cfg.release_assets.iterdir() if p.is_file()}
    raw = {}
    if cfg.release_raw is not None:
        raw = {
            p.relative_to(cfg.release_raw).as_posix(): p.read_bytes()
            for p in cfg.release_raw.rglob("*")
            if p.is_file()
        }
    return ReleaseServer(
        cfg.release,
        files,
        pace=cfg.release_pace,
        sizes=sizes,
        metainfo=notes.read_bytes(),
        latency_s=cfg.release_latency_s,
        raw=raw,
    )


@dataclass
class Instance:
    pid: int
    port: int
    app_id: str
    scratch: Path
    desktop: str | None
    log: Path

    def save(self) -> Path:
        (ROOT / "instances").mkdir(parents=True, exist_ok=True)
        path = ROOT / "instances" / f"{self.port}.json"
        path.write_text(
            json.dumps(
                {**self.__dict__, "scratch": str(self.scratch), "log": str(self.log)}, indent=1
            ),
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, port: int) -> Instance | None:
        path = ROOT / "instances" / f"{port}.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            data["pid"],
            data["port"],
            data["app_id"],
            Path(data["scratch"]),
            data["desktop"],
            Path(data["log"]),
        )


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _link_tree(source: Path, target: Path) -> None:
    """Hard-link every file of ``source`` into ``target``: no copies, and the
    instance's downloads never land in ``source``."""
    for path in source.rglob("*"):
        if path.is_dir():
            continue
        dest = target / path.relative_to(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            continue
        try:
            os.link(path, dest)
        except OSError as e:
            # Models run to gigabytes: copying them silently would fill the disk.
            raise UidriveError(
                f"can't hard-link {path} into {target} ({e.strerror}); "
                "put --scratch on the models' drive"
            ) from e


def _environment(
    cfg: LaunchConfig, scratch: Path, app_id: str, release_origin: str
) -> dict[str, str]:
    env = dict(os.environ)
    for name in (
        "BGBG_SELFTEST",
        "BGBG_AUTOGEN",
        "BGBG_WORKER",
        "BGBG_START_PAGE",
        "GSK_RENDERER",
        "GDK_DEBUG",
    ):
        env.pop(name, None)
    local = scratch / "localappdata"
    # Set, never defaulted: the user's own folders must never be the ones used.
    env["LOCALAPPDATA"] = str(local)
    env["XDG_CONFIG_HOME"] = str(scratch / "xdg-config")
    env["XDG_CACHE_HOME"] = str(scratch / "xdg-cache")
    env["BGBG_APP_ID"] = app_id
    env["BGBG_TMPDIR"] = str(scratch / "apptmp")
    env["BGBG_VENV_PYTHON"] = str(cfg.worker_python)
    # The update check asks the instance's stand-in GitHub, never github.com.
    env["BGBG_UPDATE_ORIGIN"] = release_origin
    env["PYTHONUTF8"] = "1"
    if cfg.renderer is Renderer.CAIRO:
        env["GSK_RENDERER"] = "cairo"
    env.update(cfg.env)
    return env


def _env_block(env: dict[str, str]) -> ctypes.Array:
    items = sorted(env.items(), key=lambda kv: kv[0].upper())
    return ctypes.create_unicode_buffer("".join(f"{k}={v}\0" for k, v in items) + "\0")


@dataclass
class _Started:
    hProcess: int
    hThread: int
    dwProcessId: int


def _spawn(
    command: list[str], env: dict[str, str], cwd: Path, log: Path, desktop_name: str | None
) -> tuple[_Started, int | None]:
    """Start ``command`` with its output in ``log``, on desktop ``desktop_name`` (made
    here) or the user's. Returns its handles, and the desktop's handle to close."""
    assert sys.platform == "win32"
    desktop = None
    import msvcrt

    with open(log, "wb") as out:
        handle = msvcrt.get_osfhandle(out.fileno())
        os.set_handle_inheritable(handle, True)
        six = STARTUPINFOEXW()
        si = six.StartupInfo
        si.cb = ctypes.sizeof(six)
        si.dwFlags = W.STARTF_USESTDHANDLES
        si.hStdOutput = si.hStdError = handle
        # Only the log is inherited: a pipe this process writes to (a caller's
        # `| tee`) would otherwise stay open until the app exits.
        inherit = (wt.HANDLE * 1)(handle)
        size = ctypes.c_size_t()
        W.kernel32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
        attributes = ctypes.create_string_buffer(size.value)
        if not W.kernel32.InitializeProcThreadAttributeList(attributes, 1, 0, ctypes.byref(size)):
            raise UidriveError(
                f"InitializeProcThreadAttributeList: Win32 error {ctypes.get_last_error()}"
            )
        if not W.kernel32.UpdateProcThreadAttribute(
            attributes,
            0,
            ctypes.c_size_t(W.PROC_THREAD_ATTRIBUTE_HANDLE_LIST),
            inherit,
            ctypes.sizeof(inherit),
            None,
            None,
        ):
            raise UidriveError(f"UpdateProcThreadAttribute: Win32 error {ctypes.get_last_error()}")
        six.lpAttributeList = ctypes.cast(attributes, ctypes.c_void_p)
        if desktop_name is not None:
            desktop = W.user32.CreateDesktopW(desktop_name, None, None, 0, W.GENERIC_ALL, None)
            if not desktop:
                raise UidriveError(f"CreateDesktopW: Win32 error {ctypes.get_last_error()}")
            si.lpDesktop = "WinSta0\\" + desktop_name
        pi = PROCESS_INFORMATION()
        try:
            ok = W.kernel32.CreateProcessW(
                None,
                ctypes.create_unicode_buffer(subprocess.list2cmdline(command)),
                None,
                None,
                True,
                W.CREATE_UNICODE_ENVIRONMENT | W.CREATE_NO_WINDOW | W.EXTENDED_STARTUPINFO_PRESENT,
                _env_block(env),
                str(cwd),
                ctypes.byref(six),
                ctypes.byref(pi),
            )
        finally:
            W.kernel32.DeleteProcThreadAttributeList(attributes)
        if not ok:
            if desktop:
                W.user32.CloseDesktop(desktop)
            raise UidriveError(f"CreateProcessW: Win32 error {ctypes.get_last_error()}")
    return _Started(pi.hProcess, pi.hThread, pi.dwProcessId), desktop


def run_hidden(command: list[str], log: Path, cwd: Path, timeout_s: float) -> int:
    """Run ``command`` on a hidden desktop of its own (GTK tests, say), output to ``log``;
    return its exit code. The app folders point into a scratch folder, as for an instance."""
    assert sys.platform == "win32"
    env = dict(os.environ)
    scratch = log.parent / f"{log.stem}-folders"
    env["LOCALAPPDATA"] = str(scratch / "localappdata")
    env["XDG_CONFIG_HOME"] = str(scratch / "xdg-config")
    env["XDG_CACHE_HOME"] = str(scratch / "xdg-cache")
    env["PYTHONUTF8"] = "1"
    pi, desktop = _spawn(command, env, cwd, log, f"uidrive-run-{os.getpid()}")
    try:
        W.kernel32.CloseHandle(pi.hThread)
        if W.kernel32.WaitForSingleObject(pi.hProcess, int(timeout_s * 1000)) == W.WAIT_TIMEOUT:
            for pid in [pi.dwProcessId, *_children_of(pi.dwProcessId)]:
                _terminate(pid)
            raise UidriveError(f"still running after {timeout_s:.0f} s; ended it. Output: {log}")
        code = wt.DWORD()
        W.kernel32.GetExitCodeProcess(pi.hProcess, ctypes.byref(code))
        return code.value
    finally:
        W.kernel32.CloseHandle(pi.hProcess)
        if desktop:
            W.user32.CloseDesktop(desktop)


def launch(cfg: LaunchConfig) -> Instance:
    """Start a test instance and wait for its automation server."""
    assert sys.platform == "win32"
    port = _free_port()
    app_id = f"{REAL_APP_ID}.Uidrive{os.getpid()}p{port}"
    scratch = cfg.scratch or ROOT / "instances" / f"p{port}"
    if scratch.exists():
        shutil.rmtree(scratch)
    data = scratch / "localappdata" / "bg-be-gone"
    (data / "config").mkdir(parents=True)
    (scratch / "apptmp").mkdir()
    settings = {
        "window_width": cfg.size[0],
        "window_height": cfg.size[1],
        "window_maximized": False,
        **cfg.settings,
    }
    (data / "config" / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    if cfg.models:
        _link_tree(cfg.models, data / "models")
    log = scratch / "app.out"
    command = [
        str(cfg.python),
        "-X",
        "utf8",
        str(cfg.tree / "src" / "bgbg" / "app.py"),
        f"--automation-port={port}",
    ]
    if cfg.image:
        command.append(str(cfg.image.resolve()))
    stand_in = _stand_in(cfg)
    _STAND_INS[port] = stand_in
    env = _environment(cfg, scratch, app_id, stand_in.origin)
    desktop_name = f"uidrive-{port}" if cfg.desktop is Desktop.HIDDEN else None
    try:
        pi, desktop = _spawn(command, env, cfg.tree, log, desktop_name)
    except UidriveError:
        _STAND_INS.pop(port).close()
        raise
    W.kernel32.CloseHandle(pi.hThread)
    instance = Instance(pi.dwProcessId, port, app_id, scratch, desktop_name, log)
    instance.save()
    try:
        # TRICK: a desktop dies with its last handle, and the app takes its own
        # only once user32 loads; ours is held until the server answers.
        deadline = time.monotonic() + CONNECT_TIMEOUT_S
        while True:
            try:
                Client(port).close()
                break
            except OSError:
                if W.kernel32.WaitForSingleObject(pi.hProcess, 0) == W.WAIT_OBJECT_0:
                    _STAND_INS.pop(port).close()
                    raise UidriveError(f"the app exited at start; its output: {log}") from None
                if time.monotonic() > deadline:
                    stop(instance)
                    raise UidriveError(
                        f"no automation server in {CONNECT_TIMEOUT_S:.0f} s; its output: {log}"
                    ) from None
                time.sleep(0.25)  # polling a port another process opens
    finally:
        W.kernel32.CloseHandle(pi.hProcess)
        if desktop:
            W.user32.CloseDesktop(desktop)
    return instance


def stop(instance: Instance, wait_s: float = 30.0) -> None:
    """Close the instance as its close button does; end it and its worker if that hangs."""
    try:
        with Client(instance.port) as client:
            client.request("close")
    except (OSError, UidriveError):
        pass
    deadline = time.monotonic() + wait_s
    while _alive(instance.pid) and time.monotonic() < deadline:
        time.sleep(0.2)  # polling another process's exit
    if _alive(instance.pid):
        for pid in [instance.pid, *_children_of(instance.pid)]:
            _terminate(pid)
    stand_in = _STAND_INS.pop(instance.port, None)
    if stand_in is not None:
        stand_in.close()
    path = ROOT / "instances" / f"{instance.port}.json"
    path.unlink(missing_ok=True)


class GpuError(UidriveError):
    """The worker's GPU stack failed: finds would fail one by one, quietly."""

    def __init__(self, line: str, log: Path) -> None:
        super().__init__(f"the worker hit a GPU error: {line.strip()} (log: {log})")
        self.line = line
        self.log = log


# What PyTorch and HIP print when a GPU can't run a model at all: a build for
# another card ("device kernel image is invalid", hipErrorNoBinaryForGpu) or no
# device. A find that fails this way fails the same way every time after,
# unless the worker gets past it (GPU_RECOVERED).
GPU_FATAL = (
    "kernel image is invalid",
    "hipErrorNoBinaryForGpu",
    "no kernel image",
    "CUDA error: invalid device function",
    "HIP error: invalid device function",
)


# What the worker logs once it got past a GPU fault; finds work again after either.
GPU_RECOVERED = (
    # A fresh GPU session ran it again (worker.py's _log_gpu_retried).
    "ran on a fresh GPU session after the fault",
    # The model moved to the CPU, in the notice the window shows too: "The GPU
    # failed (...), so Segment runs on the CPU until bg-be-gone restarts."
    # (worker.py's _gpu_fault_notice).
    "runs on the CPU until bg-be-gone restarts",
)
# How long after a fatal line the worker has to log that it recovered. At
# most, it loads the model afresh on the GPU, faults again, then loads and
# encodes it on the CPU: seconds for SAM 2.1 Tiny, tens of seconds for Large.
GPU_RECOVERY_S = 60.0
# How often settle() reads the log again while it waits for a recovery.
_RECOVERY_POLL_S = 0.5


@dataclass(frozen=True)
class _Fault:
    """A fatal line the worker hasn't yet said it recovered from."""

    line: str
    deadline: float  # by the watch's clock


class WorkerLogWatch:
    """Reads what an instance's worker logged since the last look, for GPU failures.

    A fatal line stops the session, unless the worker logs that it got past
    it (GPU_RECOVERED) within GPU_RECOVERY_S: then the session goes on.
    """

    def __init__(
        self,
        instance: Instance,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.log = instance.scratch / "localappdata" / "bg-be-gone" / "bg-be-gone-worker.log"
        self._read = 0
        self._clock = clock
        self._sleep = sleep
        self._fault: _Fault | None = None

    def check(self, client: Client | None = None) -> None:
        """Raise GpuError for a fatal GPU error the worker hasn't recovered from
        in time, or (with ``client``) when a Segment marker shows one."""
        if client is not None:
            markers = client.request("state")["state"].get("segment", {}).get("markers", [])
            for marker in markers:
                if any(pattern in marker.get("text", "") for pattern in GPU_FATAL):
                    raise GpuError(marker["text"], self.log)
        for line in self._new_lines():
            if any(pattern in line for pattern in GPU_FATAL) and self._fault is None:
                self._fault = _Fault(line, self._clock() + GPU_RECOVERY_S)
            elif any(pattern in line for pattern in GPU_RECOVERED):
                self._fault = None
        if self._fault is not None and self._clock() >= self._fault.deadline:
            fault, self._fault = self._fault, None
            raise GpuError(fault.line, self.log)

    def settle(self, client: Client | None = None) -> None:
        """check(), then wait out a fault still waiting for its recovery: the
        session's end must not pass for a recovery."""
        self.check(client)
        while self._fault is not None:
            self._sleep(_RECOVERY_POLL_S)
            self.check(client)

    def _new_lines(self) -> list[str]:
        """The lines logged since the last look."""
        if not self.log.exists():
            return []
        with open(self.log, "rb") as f:
            f.seek(self._read)
            new = f.read()
        self._read += len(new)
        return new.decode("utf-8", "replace").splitlines()


# ---------- the protocol ----------


class Client:
    """One connection to an instance's automation server."""

    def __init__(self, port: int, timeout_s: float = 660.0) -> None:
        self.port = port
        self._sock = socket.create_connection(("127.0.0.1", port), timeout=2.0)
        self._sock.settimeout(timeout_s)
        self._stream = self._sock.makefile("rwb")
        self._next = 1
        self.trace: list[dict[str, Any]] = []

    def __enter__(self) -> Client:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        try:
            self._stream.close()
        except OSError:
            pass  # the app closed itself, as Restart does: nothing left to flush to
        finally:
            self._sock.close()

    def request(self, op: str, failure: Failure = Failure.RAISE, **params: Any) -> dict[str, Any]:
        message = {"op": op, "id": self._next, **params}
        self._next += 1
        sent = time.perf_counter()
        self._stream.write(json.dumps(message).encode() + b"\n")
        self._stream.flush()
        line = self._stream.readline()
        if not line:
            raise UidriveError("the app closed the connection")
        reply = json.loads(line)
        self.trace.append(
            {
                "request": message,
                "reply": reply,
                "ms": round((time.perf_counter() - sent) * 1000, 1),
            }
        )
        if failure is Failure.RAISE and not reply.get("ok"):
            raise UidriveError(f"{op}: {reply.get('error')}")
        return reply


# ---------- real input ----------


class RealInput:
    """SendInput on the real desktop, for one instance, while holding the system-wide lock."""

    MUTEX = "Global\\bgbg-uidrive-real-input"
    CORNER_PX = 4
    YOURS_PX = 40  # the cursor this far from where it was put: the user took it back

    def __init__(self, client: Client, pid: int, hwnd: int, lock_timeout_s: float) -> None:
        self.client, self.pid, self.hwnd = client, pid, hwnd
        self.buttons: set[str] = set()
        self.keys: list[int] = []
        self._placed: tuple[int, int] | None = None
        # After the attributes, so type checkers off Windows still see them.
        assert sys.platform == "win32"
        W.user32.SetThreadDpiAwarenessContext(
            ctypes.c_void_p(W.DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
        )
        self._mutex = W.kernel32.CreateMutexW(None, False, self.MUTEX)
        if not self._mutex:
            raise UidriveError(f"CreateMutexW: Win32 error {ctypes.get_last_error()}")
        result = W.kernel32.WaitForSingleObject(self._mutex, int(lock_timeout_s * 1000))
        if result not in (W.WAIT_OBJECT_0, W.WAIT_ABANDONED):
            W.kernel32.CloseHandle(self._mutex)
            raise UidriveError(
                f"another real-input session held the mouse for "
                f"{lock_timeout_s:.0f} s; try again, or use --input posted"
            )
        # In front and not minimized from the start: a minimized window paints no
        # frames, so screenshots taken before the first input would wait for one.
        client.request("present", failure=Failure.REPORT)

    def close(self) -> None:
        assert sys.platform == "win32"
        try:
            self.release()
        finally:
            W.kernel32.ReleaseMutex(self._mutex)
            W.kernel32.CloseHandle(self._mutex)

    def _check(self) -> None:
        """Stop when the user took the mouse back; bring the instance to the front."""
        assert sys.platform == "win32"
        pos = wt.POINT()
        W.user32.GetCursorPos(ctypes.byref(pos))
        left = W.user32.GetSystemMetrics(W.SM_XVIRTUALSCREEN)
        top = W.user32.GetSystemMetrics(W.SM_YVIRTUALSCREEN)
        right = left + W.user32.GetSystemMetrics(W.SM_CXVIRTUALSCREEN) - 1
        bottom = top + W.user32.GetSystemMetrics(W.SM_CYVIRTUALSCREEN) - 1
        near = self.CORNER_PX
        if (
            min(abs(pos.x - left), abs(pos.x - right)) <= near
            and min(abs(pos.y - top), abs(pos.y - bottom)) <= near
        ):
            raise UidriveError("stopped: the mouse is in a screen corner (the fail-safe)")
        if self._placed and math.dist(self._placed, (pos.x, pos.y)) > self.YOURS_PX:
            raise UidriveError("stopped: the mouse moved by itself (the user took it back)")
        for _ in range(2):
            if self._foreground_pid() == self.pid:
                return
            self.client.request("present", failure=Failure.REPORT)
            W.user32.SetForegroundWindow(self.hwnd)
            time.sleep(0.15)  # the window manager activates asynchronously
        raise UidriveError(
            f"the test window isn't in front (pid {self._foreground_pid()} is); "
            "not sending input to another window"
        )

    def _foreground_pid(self) -> int:
        assert sys.platform == "win32"
        pid = wt.DWORD()
        W.user32.GetWindowThreadProcessId(W.user32.GetForegroundWindow(), ctypes.byref(pid))
        return pid.value

    def _send(self, *inputs: INPUT) -> None:
        assert sys.platform == "win32"
        array = (INPUT * len(inputs))(*inputs)
        if W.user32.SendInput(len(inputs), array, ctypes.sizeof(INPUT)) != len(inputs):
            raise UidriveError(f"SendInput: Win32 error {ctypes.get_last_error()}")

    def _mouse(
        self, flags: int, x: int | None = None, y: int | None = None, data: int = 0
    ) -> INPUT:
        assert sys.platform == "win32"
        dx = dy = 0
        if x is not None and y is not None:
            left = W.user32.GetSystemMetrics(W.SM_XVIRTUALSCREEN)
            top = W.user32.GetSystemMetrics(W.SM_YVIRTUALSCREEN)
            width = W.user32.GetSystemMetrics(W.SM_CXVIRTUALSCREEN)
            height = W.user32.GetSystemMetrics(W.SM_CYVIRTUALSCREEN)
            # MOUSEINPUT: absolute coordinates are 0..65535 across the virtual desktop.
            dx = round((x - left) * 65535 / max(1, width - 1))
            dy = round((y - top) * 65535 / max(1, height - 1))
            flags |= W.MOUSEEVENTF_ABSOLUTE | W.MOUSEEVENTF_VIRTUALDESK | W.MOUSEEVENTF_MOVE
        item = INPUT(W.INPUT_MOUSE)
        item.u.mi = MOUSEINPUT(dx, dy, data & 0xFFFFFFFF, flags, 0, 0)
        return item

    def _keyinput(self, vk: int, stroke: Stroke) -> INPUT:
        item = INPUT(W.INPUT_KEYBOARD)
        item.u.ki = KEYBDINPUT(vk, 0, W.KEYEVENTF_KEYUP if stroke is Stroke.UP else 0, 0, 0)
        return item

    _DOWN = {
        "left": W.MOUSEEVENTF_LEFTDOWN,
        "right": W.MOUSEEVENTF_RIGHTDOWN,
        "middle": W.MOUSEEVENTF_MIDDLEDOWN,
    }
    _UP = {
        "left": W.MOUSEEVENTF_LEFTUP,
        "right": W.MOUSEEVENTF_RIGHTUP,
        "middle": W.MOUSEEVENTF_MIDDLEUP,
    }

    def run(self, events: list[dict[str, Any]], to_screen: Any) -> list[dict[str, Any]]:
        """The same events ``input`` takes, sent for real. ``to_screen`` maps client px."""
        log = []
        # Paced against the clock: sleeping after each event added each event's
        # own cost (the checks, a round trip for its region) to the drag.
        due = time.perf_counter()
        for index, event in enumerate(events):
            time.sleep(max(0.0, due - time.perf_counter()))
            kind = event.get("kind")
            if kind == "wait":
                due += event.get("ms", 0) / 1000
                continue
            self._check()
            x = y = None
            if "at" in event:
                x, y = to_screen(*event["at"])
            if kind == "move":
                self._send(self._mouse(0, x, y))
                # A move without "at" stays put; _check would choke on (None, None).
                if x is not None and y is not None:
                    self._placed = (x, y)
            elif kind in ("down", "up"):
                button = event.get("button", "left")
                if x is not None and y is not None:
                    self._send(self._mouse(0, x, y))
                    self._placed = (x, y)
                flag = (self._DOWN if kind == "down" else self._UP)[button]
                self._send(self._mouse(flag))
                (self.buttons.add if kind == "down" else self.buttons.discard)(button)
            elif kind == "wheel":
                if x is not None and y is not None:
                    self._send(self._mouse(0, x, y))
                    self._placed = (x, y)
                delta = round(float(event.get("notches", 1)) * W.WHEEL_DELTA)
                self._send(self._mouse(W.MOUSEEVENTF_WHEEL, data=delta))
            elif kind == "mods":
                wanted = [_MOD_VK[m] for m in event.get("held", [])]
                for vk in [k for k in self.keys if k not in wanted]:
                    self._send(self._keyinput(vk, Stroke.UP))
                for vk in [k for k in wanted if k not in self.keys]:
                    self._send(self._keyinput(vk, Stroke.DOWN))
                self.keys = wanted
            elif kind == "key":
                vk = _vk(event["key"])
                action = event.get("action", "press")
                if action in ("press", "down"):
                    self._send(self._keyinput(vk, Stroke.DOWN))
                if action in ("press", "up"):
                    self._send(self._keyinput(vk, Stroke.UP))
            elif kind == "text":
                raise UidriveError(
                    "typing text is posted-input only: it would need the "
                    "clipboard or a keyboard layout map"
                )
            entry = {
                "index": index,
                "t_us": _app_us(self.client),
                "event": event,
                "client": event.get("at"),
            }
            if kind in ("move", "down", "up", "wheel") and event.get("at"):
                # For input-to-paint: where this event should change a frame.
                entry["region"] = self.client.request("region", at=event["at"])["region"]
            log.append(entry)
            due += event.get("after_ms", 0) / 1000
        return log

    def release(self) -> None:
        """Let go of every button and key still held, whatever happened."""
        for button in sorted(self.buttons):
            self._send(self._mouse(self._UP[button]))
        self.buttons.clear()
        for vk in self.keys:
            self._send(self._keyinput(vk, Stroke.UP))
        self.keys = []


# winuser.h virtual keys, as automation.py names them.
_MOD_VK = {"shift": 0x10, "ctrl": 0x11, "alt": 0x12}  # VK_SHIFT, VK_CONTROL, VK_MENU
_NAMED_VK = {
    "BackSpace": 0x08,
    "Tab": 0x09,
    "Return": 0x0D,
    "Enter": 0x0D,
    "Escape": 0x1B,
    "space": 0x20,
    "Page_Up": 0x21,
    "Page_Down": 0x22,
    "End": 0x23,
    "Home": 0x24,
    "Left": 0x25,
    "Up": 0x26,
    "Right": 0x27,
    "Down": 0x28,
    "Delete": 0x2E,
    **{f"F{n}": 0x70 + n - 1 for n in range(1, 13)},
}  # VK_F1 is 0x70


# Characters whose key moves with the keyboard layout: found through the layout in use.
_LAYOUT_VK = {"backslash": "\\"}


def _vk(name: str) -> int:
    if name in _NAMED_VK:
        return _NAMED_VK[name]
    if name in _LAYOUT_VK:
        assert sys.platform == "win32"
        found = W.user32.VkKeyScanW(_LAYOUT_VK[name])
        if found == -1:
            raise UidriveError(f"this keyboard layout has no key for {name!r}")
        return found & 0xFF  # the low byte is the key; the high one, the shift it needs
    if len(name) == 1 and name.isascii() and name.isalnum():
        return ord(name.upper())
    raise UidriveError(f"unknown key {name!r}")


_clock_offsets: dict[int, float] = {}


def _app_us(client: Client) -> int:
    """Now on the app's monotonic clock, from this process's, without a round trip each time."""
    if client.port not in _clock_offsets:
        before = time.perf_counter()
        app = client.request("clock")["clock_us"]
        after = time.perf_counter()
        _clock_offsets[client.port] = app - (before + after) / 2 * 1e6
    return round(time.perf_counter() * 1e6 + _clock_offsets[client.port])


# ---------- a session ----------


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "-" for c in text)[:48].strip("-")


class Session:
    """A driven run: every step, screenshot, state and recording lands in ``folder``."""

    def __init__(
        self,
        client: Client,
        folder: Path,
        way: InputWay = InputWay.POSTED,
        lock_timeout_s: float = 300.0,
    ) -> None:
        self.client = client
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.hello = client.request("hello")
        if self.hello.get("instance") == REAL_APP_ID:
            raise UidriveError("that port is the user's own bg-be-gone; refusing to drive it")
        self.n = 0
        self.inputs: list[dict[str, Any]] = []
        # What GTK saw of the last posted input: each press, release and key, and
        # the widget it landed on (empty for real input).
        self.seen: list[dict[str, Any]] = []
        self._steps = open(folder / "steps.jsonl", "a", encoding="utf-8")
        self._recording: Path | None = None
        self.real: RealInput | None = None
        if way is InputWay.REAL:
            self.real = RealInput(client, self.hello["pid"], self.hello["hwnd"], lock_timeout_s)
        (folder / "hello.json").write_text(json.dumps(self.hello, indent=1), encoding="utf-8")

    def close(self) -> None:
        try:
            if self._recording is not None:
                self.record_stop()
        finally:
            if self.real is not None:
                self.real.close()
            self._steps.close()
            (self.folder / "protocol.jsonl").write_text(
                "".join(json.dumps(t) + "\n" for t in self.client.trace), encoding="utf-8"
            )

    def _log(self, step: Any, result: Any, started: float) -> None:
        self._steps.write(
            json.dumps(
                {
                    "n": self.n,
                    "step": step,
                    "result": result,
                    "ms": round((time.perf_counter() - started) * 1000, 1),
                    "app_us": _app_us(self.client),
                }
            )
            + "\n"
        )
        self._steps.flush()

    def _name(self, name: str, suffix: str) -> Path:
        self.n += 1
        return self.folder / f"{self.n:03d}-{_slug(name)}{suffix}"

    # ----- looking -----
    def screenshot(self, name: str) -> Path:
        started = time.perf_counter()
        path = self._name(name, ".png")
        reply = self.client.request("screenshot", path=str(path))
        self._log({"screenshot": name}, {"path": path.name, "size": reply["size"]}, started)
        return path

    def state(self, name: str = "state") -> dict[str, Any]:
        started = time.perf_counter()
        reply = self.client.request("state")
        path = self._name(name, ".json")
        path.write_text(json.dumps(reply, indent=1), encoding="utf-8")
        self._log({"state": name}, {"path": path.name}, started)
        return reply

    def find(self, selector: dict[str, Any]) -> list[dict[str, Any]]:
        return self.client.request("find", selector=selector)["widgets"]

    def tree(self, name: str = "tree") -> dict[str, Any]:
        reply = self.client.request("tree")
        self._name(name, ".json").write_text(json.dumps(reply["tree"], indent=1), encoding="utf-8")
        return reply["tree"]

    def idle(
        self, timeout_ms: int = 60_000, quiet_ms: int = 300, failure: Failure = Failure.RAISE
    ) -> dict[str, Any]:
        started = time.perf_counter()
        reply = self.client.request(
            "idle", failure=failure, timeout_ms=timeout_ms, quiet_ms=quiet_ms
        )
        self._log({"idle": {"timeout_ms": timeout_ms, "quiet_ms": quiet_ms}}, reply, started)
        return reply

    # ----- acting without input -----
    def open(self, path: str | Path) -> None:
        started = time.perf_counter()
        reply = self.client.request("open", path=str(Path(path).resolve()))
        self._log({"open": str(path)}, reply, started)

    def goto(self, page: str) -> dict[str, Any]:
        started = time.perf_counter()
        reply = self.client.request("goto", page=page)
        self._log({"goto": page}, reply, started)
        return reply

    def activate(self, selector: dict[str, Any], **params: Any) -> dict[str, Any]:
        started = time.perf_counter()
        reply = self.client.request("activate", selector=selector, **params)
        self._log({"activate": selector, **params}, reply, started)
        return reply

    def zoom(
        self, zoom: float, at: list[float] | None = None, view: str = "segment"
    ) -> dict[str, Any]:
        """Set a canvas's zoom (1.0 fits the image), centred on image pixel ``at``."""
        started = time.perf_counter()
        params: dict[str, Any] = {"zoom": zoom, "view": view}
        if at is not None:
            params["at"] = at
        reply = self.client.request("zoom", **params)
        self._log({"zoom": zoom, "at": at, "view": view}, reply, started)
        return reply

    def action(self, name: str, **params: Any) -> dict[str, Any]:
        started = time.perf_counter()
        reply = self.client.request("action", name=name, **params)
        self._log({"action": name, **params}, reply, started)
        return reply

    # ----- input -----
    def point(self, where: Any) -> tuple[float, float]:
        """Client pixels for ``{"image": [x, y], "view": ...}``, ``{"widget": selector}``
        (its centre) or ``{"client": [x, y]}``."""
        if "client" in where:
            return float(where["client"][0]), float(where["client"][1])
        if "image" in where:
            reply = self.client.request(
                "map", view=where.get("view", "segment"), points=[where["image"]]
            )
            return tuple(reply["points"][0]["client"])  # type: ignore[return-value]
        if "widget" in where:
            widgets = self.find(where["widget"])
            index = int(where["widget"].get("index", 0))
            if len(widgets) <= index:
                raise UidriveError(f"no widget matches {where['widget']}")
            x, y, w, h = widgets[index]["client"]
            if w <= 0 or h <= 0:
                # Its centre is a guess: input there lands on whatever is drawn there.
                raise UidriveError(
                    f"{where['widget']} has no size yet ({w}x{h} at {x}, {y}): "
                    "its page isn't laid out; wait for a frame after showing it"
                )
            return x + w / 2, y + h / 2
        raise UidriveError(f"not a place: {where}")

    def input(self, events: list[dict[str, Any]], label: str = "input") -> list[dict[str, Any]]:
        started = time.perf_counter()
        if self.real is not None:
            hwnd = self.hello["hwnd"]

            def to_screen(x: float, y: float) -> tuple[int, int]:
                assert sys.platform == "win32"
                point = wt.POINT(round(x), round(y))
                W.user32.ClientToScreen(hwnd, ctypes.byref(point))
                return point.x, point.y

            try:
                log = self.real.run(events, to_screen)
            finally:
                self.real.release()
            self.seen = []
        else:
            reply = self.client.request("input", events=events)
            log = reply["log"]
            self.seen = reply.get("seen", [])
        for entry in log:
            entry["label"] = label
        self.inputs.extend(log)
        self._log({"input": label, "events": len(events)}, {"posted": len(log)}, started)
        return log

    def click(
        self,
        where: Any,
        button: str = "left",
        mods: list[str] | None = None,
        count: int = 1,
        hold_ms: int = 60,
    ) -> None:
        x, y = self.point(where)
        events: list[dict[str, Any]] = [
            {"kind": "mods", "held": mods or []},
            {"kind": "move", "at": [x, y], "after_ms": 30},
        ]
        for _ in range(count):
            events += [
                {"kind": "down", "button": button, "at": [x, y], "after_ms": hold_ms},
                {"kind": "up", "button": button, "at": [x, y], "after_ms": 40},
            ]
        events.append({"kind": "mods", "held": []})
        self.input(events, f"click {json.dumps(where)}")

    def drag(
        self, points: list[Any], ms: int = 400, button: str = "left", mods: list[str] | None = None
    ) -> None:
        """Press at the first place, move through the rest in ``ms``, release at the last."""
        path = [self.point(p) for p in points]
        events: list[dict[str, Any]] = [
            {"kind": "mods", "held": mods or []},
            {"kind": "move", "at": list(path[0]), "after_ms": 30},
            {"kind": "down", "button": button, "at": list(path[0]), "after_ms": 30},
        ]
        events += [
            {"kind": "move", "at": list(p), "after_ms": round(FRAME_MS)} for p in _along(path, ms)
        ]
        events += [
            {"kind": "up", "button": button, "at": list(path[-1]), "after_ms": 30},
            {"kind": "mods", "held": []},
        ]
        self.input(events, f"drag {json.dumps(points)}")

    def hover(self, points: list[Any], ms: int = 400) -> None:
        path = [self.point(p) for p in points]
        events = [{"kind": "move", "at": list(path[0]), "after_ms": round(FRAME_MS)}]
        events += [
            {"kind": "move", "at": list(p), "after_ms": round(FRAME_MS)} for p in _along(path, ms)
        ]
        self.input(events, f"hover {json.dumps(points)}")

    def key(self, key: str, mods: list[str] | None = None) -> None:
        self.input(
            [
                {"kind": "mods", "held": mods or []},
                {"kind": "key", "key": key, "after_ms": 30},
                {"kind": "mods", "held": []},
            ],
            f"key {'+'.join((mods or []) + [key])}",
        )

    def text(self, text: str) -> None:
        self.input([{"kind": "text", "text": text}], "text")

    def wheel(self, where: Any, notches: float, mods: list[str] | None = None) -> None:
        x, y = self.point(where)
        self.input(
            [
                {"kind": "mods", "held": mods or []},
                {"kind": "move", "at": [x, y], "after_ms": 30},
                {"kind": "wheel", "at": [x, y], "notches": notches, "after_ms": 30},
                {"kind": "mods", "held": []},
            ],
            f"wheel {notches}",
        )

    # ----- recording -----
    def record_start(
        self, name: str = "recording", capture: str = "pixels", every: int = 1, shrink: float = 0.5
    ) -> Path:
        """Record every painted frame into a folder of its own; ``shrink`` sizes the
        frames (smaller costs the app less), ``capture="times"`` keeps no pixels."""
        if self._recording is not None:
            raise UidriveError("already recording")
        folder = self._name(name, "")
        self.client.request(
            "record_start",
            folder=str(folder / "frames"),
            capture=capture,
            every=every,
            shrink=shrink,
        )
        self._recording = folder
        self._record_from = len(self.inputs)
        self._log({"record": "start"}, {"folder": folder.name}, time.perf_counter())
        return folder

    def record_stop(self) -> dict[str, Any]:
        """Stop, and analyse: frames.json, contact.png and video.mp4 in the recording's folder."""
        if self._recording is None:
            raise UidriveError("not recording")
        folder, self._recording = self._recording, None
        meta = self.client.request("record_stop")
        meta["inputs"] = self.inputs[self._record_from :]
        meta["origin_client"] = [round(v * self.hello["scale"]) for v in self.hello["origin"]]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "recording.json").write_text(json.dumps(meta), encoding="utf-8")
        report = analyze(folder)
        self._log(
            {"record": "stop"}, {"folder": folder.name, **report["summary"]}, time.perf_counter()
        )
        return report


def _along(path: list[tuple[float, float]], ms: int) -> Iterator[tuple[float, float]]:
    """Points along ``path`` one frame apart, ``ms`` in all, ending on its last point."""
    lengths = [math.dist(a, b) for a, b in zip(path, path[1:], strict=False)]
    total = sum(lengths) or 1.0
    steps = max(1, round(ms / FRAME_MS))
    for i in range(1, steps + 1):
        want = total * i / steps
        for (a, b), length in zip(zip(path, path[1:], strict=False), lengths, strict=False):
            if want <= length or (a, b) == (path[-2], path[-1]):
                t = 1.0 if length == 0 else min(1.0, want / length)
                yield a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
                break
            want -= length


# ---------- analysis ----------


def _region_changed(a: rawpng.Image, b: rawpng.Image, region: list[int]) -> bool:
    x, y, w, h = region
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(a.width, x + w), min(a.height, y + h)
    if x1 <= x0 or y1 <= y0 or (a.width, a.height) != (b.width, b.height):
        return (a.width, a.height) != (b.width, b.height)
    c = a.layout.channels
    for row in range(y0, y1):
        start = row * a.stride + x0 * c
        end = row * a.stride + x1 * c
        if a.pixels[start:end] != b.pixels[start:end]:
            return True
    return False


class _Frames:
    """Decoded frames, a few at a time."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._cache: dict[str, rawpng.Image] = {}

    def get(self, name: str) -> rawpng.Image:
        if name not in self._cache:
            if len(self._cache) > 8:
                self._cache.pop(next(iter(self._cache)))
            self._cache[name] = rawpng.read(self.folder / name)
        return self._cache[name]


def analyze(folder: Path) -> dict[str, Any]:
    """frames.json, contact.png and video.mp4 (with ffmpeg) from a recording's folder."""
    meta = json.loads((folder / "recording.json").read_text(encoding="utf-8"))
    frames = meta["frames"]
    gaps = []
    counts = {"ok": 0, "late": 0, "janky": 0, "rest": 0}
    for prev, cur in zip(frames, frames[1:], strict=False):
        gap = (cur["frame_us"] - prev["frame_us"]) / 1000
        # The capture ran in the previous frame's after-paint: the app's own share is the rest.
        own = gap - prev.get("capture_us", 0) / 1000
        verdict = (
            "ok"
            if own <= FRAME_MS * 1.1
            else "late"
            if own <= LATE_MS * 1.1
            else "janky"
            if own < IDLE_GAP_MS
            else "rest"
        )
        counts[verdict] += 1
        cur["gap_ms"] = round(gap, 2)
        cur["gap_less_capture_ms"] = round(own, 2)
        cur["verdict"] = verdict
        if verdict in ("late", "janky"):
            gaps.append(
                {
                    "frame": cur["index"],
                    "gap_ms": round(gap, 2),
                    "gap_less_capture_ms": round(own, 2),
                    "verdict": verdict,
                }
            )
    origin = meta.get("origin_client", [0, 0])
    shrink = float(meta.get("shrink", 1.0))
    store = _Frames(folder)
    latencies = []
    with_files = [f for f in frames if f.get("file")]
    for event in meta.get("inputs", []):
        region = event.get("region")
        if not region or not with_files:
            continue
        local = [
            round((region[0] - origin[0]) * shrink),
            round((region[1] - origin[1]) * shrink),
            max(1, round(region[2] * shrink)),
            max(1, round(region[3] * shrink)),
        ]
        before = [f for f in with_files if f["painted_us"] <= event["t_us"]]
        after = [f for f in with_files if f["painted_us"] > event["t_us"]]
        entry = {
            "input": event["index"],
            "label": event.get("label"),
            "kind": event["event"].get("kind"),
            "t_us": event["t_us"],
        }
        if not before or not after:
            entry["latency_ms"] = None
            latencies.append(entry)
            continue
        base = store.get(before[-1]["file"])
        entry["latency_ms"] = None
        for frame in after[:30]:
            if _region_changed(base, store.get(frame["file"]), local):
                entry["latency_ms"] = round((frame["painted_us"] - event["t_us"]) / 1000, 1)
                entry["frame"] = frame["index"]
                break
        latencies.append(entry)
    delivery = _delivery(meta.get("inputs", []))
    measured = sorted(e["latency_ms"] for e in latencies if e["latency_ms"] is not None)
    capture = sorted(f.get("capture_us", 0) / 1000 for f in frames)
    summary = {
        "frames": len(frames),
        "seconds": round((meta["stopped_us"] - meta["started_us"]) / 1e6, 2),
        "renderer": meta.get("renderer"),
        "gaps": counts,
        "refresh_interval_ms": (
            meta["refresh_interval_us"] / 1000 if meta.get("refresh_interval_us") else None
        ),
        "input_to_paint_ms": _spread(measured),
        "inputs_without_change": sum(1 for e in latencies if e["latency_ms"] is None),
        "input_delivery": delivery,
        "inputs_delivered_late": sum(1 for d in delivery if d["late"]),
        "capture_ms": _spread(capture),
        "note": (
            "Frame times are the frame clock's, under the renderer named here. "
            "Capturing a frame delays the next by capture_ms: verdicts take it off, "
            "but input-to-paint includes it; record with capture=times for timing "
            "alone. A gap of 250 ms or more counts as the app resting; a shorter one "
            "can't be told from an intended pause. input_delivery compares the time "
            "each gesture asked for with the time its events took to post: a late "
            "one is the driver lagging, and its numbers say nothing about the app."
        ),
    }
    report = {"summary": summary, "slow_gaps": gaps, "input_to_paint": latencies, "frames": frames}
    (folder / "frames.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    if with_files:
        contact_sheet(folder, with_files, meta["started_us"])
        _video(folder, with_files)
    return report


# A gesture delivered this much slower than asked is the driver's lag, not the app's.
DELIVERY_SLACK = 1.25
DELIVERY_SLACK_MS = 50


def _delivery(inputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """For each gesture (the events of one input call): the time its events asked
    for, first to last, and the time they took to post. A late one means the
    driver lagged, so its frame and latency numbers say nothing about the app."""
    calls: dict[str, list[dict[str, Any]]] = {}
    for event in inputs:
        calls.setdefault(event.get("label", "input"), []).append(event)
    out = []
    for label, events in calls.items():
        if len(events) < 2:
            continue
        asked = sum(e["event"].get("after_ms", 0) for e in events[:-1])
        delivered = (events[-1]["t_us"] - events[0]["t_us"]) / 1000
        out.append(
            {
                "label": label,
                "events": len(events),
                "asked_ms": asked,
                "delivered_ms": round(delivered, 1),
                "late": delivered > asked * DELIVERY_SLACK + DELIVERY_SLACK_MS,
            }
        )
    return out


def _spread(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    pick = lambda q: values[min(len(values) - 1, int(q * len(values)))]  # noqa: E731
    return {
        "min": round(values[0], 1),
        "median": round(pick(0.5), 1),
        "p90": round(pick(0.9), 1),
        "max": round(values[-1], 1),
    }


# A 3x5 pixel font for the contact sheet's labels: each glyph's rows, top first.
_GLYPHS = {
    "0": ("111", "101", "101", "101", "111"),
    "1": ("010", "110", "010", "010", "111"),
    "2": ("111", "001", "111", "100", "111"),
    "3": ("111", "001", "111", "001", "111"),
    "4": ("101", "101", "111", "001", "001"),
    "5": ("111", "100", "111", "001", "111"),
    "6": ("111", "100", "111", "101", "111"),
    "7": ("111", "001", "001", "001", "001"),
    "8": ("111", "101", "111", "101", "111"),
    "9": ("111", "101", "111", "001", "111"),
    ".": ("000", "000", "000", "000", "010"),
    "s": ("000", "011", "010", "001", "110"),
    " ": ("000", "000", "000", "000", "000"),
    "m": ("000", "000", "111", "111", "101"),
    "+": ("000", "010", "111", "010", "000"),
    "f": ("011", "010", "111", "010", "010"),
    "a": ("000", "011", "101", "101", "011"),
    "b": ("100", "110", "101", "101", "110"),
    "e": ("000", "111", "111", "100", "011"),
    "o": ("000", "010", "101", "101", "010"),
    "r": ("000", "101", "110", "100", "100"),
    "t": ("010", "111", "010", "010", "001"),
}


def _label(canvas: bytearray, width: int, x: int, y: int, text: str, size: int = 3) -> None:
    """Draw ``text`` white on a black box at (x, y) into an RGB ``canvas``."""
    w = (4 * len(text) + 1) * size
    h = 7 * size
    for yy in range(y, y + h):
        start = (yy * width + x) * 3
        canvas[start : start + w * 3] = bytes(w * 3)
    for i, ch in enumerate(text):
        for row, bits in enumerate(_GLYPHS.get(ch, _GLYPHS[" "])):
            for col, bit in enumerate(bits):
                if bit != "1":
                    continue
                for dy in range(size):
                    py = y + (row + 1) * size + dy
                    px = x + (i * 4 + col + 1) * size
                    start = (py * width + px) * 3
                    canvas[start : start + size * 3] = b"\xff" * (size * 3)


def _shrink(image: rawpng.Image, width: int) -> rawpng.Image:
    """Nearest-neighbour downscale to ``width``, as RGB."""
    step = image.width / width
    height = max(1, round(image.height / step))
    c = image.layout.channels
    cols = [min(image.width - 1, int(x * step)) * c for x in range(width)]
    out = bytearray()
    for y in range(height):
        row = image.row(min(image.height - 1, int(y * step)))
        if c == 3:
            out += b"".join(row[i : i + 3] for i in cols)
        else:
            out += b"".join(row[i : i + 3] for i in cols)
    return rawpng.Image(width, height, rawpng.Layout.RGB, bytes(out))


def contact_sheet(
    folder: Path,
    frames: list[dict[str, Any]],
    started_us: int,
    count: int = 16,
    columns: int = 4,
    tile: int = 420,
) -> Path:
    """``count`` evenly spaced frames in a grid, each labelled with its number and time."""
    if len(frames) <= count:
        chosen = frames
    else:
        chosen = [frames[round(i * (len(frames) - 1) / (count - 1))] for i in range(count)]
    tiles = [_shrink(rawpng.read(folder / f["file"]), tile) for f in chosen]
    tile_h = max(t.height for t in tiles)
    gap = 6
    rows = math.ceil(len(tiles) / columns)
    width = columns * tile + (columns + 1) * gap
    height = rows * tile_h + (rows + 1) * gap
    canvas = bytearray(b"\x40" * (width * height * 3))
    for i, (t, f) in enumerate(zip(tiles, chosen, strict=False)):
        ox = gap + (i % columns) * (tile + gap)
        oy = gap + (i // columns) * (tile_h + gap)
        for y in range(t.height):
            start = ((oy + y) * width + ox) * 3
            canvas[start : start + t.width * 3] = t.row(y)
        ms = (f["painted_us"] - started_us) / 1000
        _label(canvas, width, ox + 2, oy + 2, f"f{f['index']} +{ms:.0f}ms")
    path = folder / "contact.png"
    rawpng.write(
        path, rawpng.Image(width, height, rawpng.Layout.RGB, bytes(canvas)), rawpng.Speed.SMALL
    )
    return path


def _video(folder: Path, frames: list[dict[str, Any]]) -> Path | None:
    """video.mp4 at the frames' real timing, when ffmpeg is on PATH."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None or len(frames) < 2:
        return None
    lines = []
    for cur, nxt in zip(frames, frames[1:] + [None], strict=False):
        lines.append(f"file '{(folder / cur['file']).as_posix()}'")
        seconds = 0.05 if nxt is None else (nxt["painted_us"] - cur["painted_us"]) / 1e6
        lines.append(f"duration {seconds:.6f}")
    lines.append(f"file '{(folder / frames[-1]['file']).as_posix()}'")
    listing = folder / "frames.ffconcat"
    listing.write_text("ffconcat version 1.0\n" + "\n".join(lines) + "\n", encoding="utf-8")
    out = folder / "video.mp4"
    result = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(listing),
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-fps_mode",
            "vfr",
            "-pix_fmt",
            "yuv420p",
            str(out),
        ],
        capture_output=True,
        text=True,
        creationflags=W.CREATE_NO_WINDOW,
    )
    if result.returncode != 0:
        (folder / "video.err").write_text(result.stderr, encoding="utf-8")
        return None
    return out


def diff(a: Path, b: Path, out: Path | None = None) -> list[dict[str, Any]]:
    """Compare the screenshots two sessions took at steps of the same name."""

    def shots(folder: Path) -> dict[str, Path]:
        return {p.stem.split("-", 1)[1]: p for p in sorted(folder.glob("[0-9][0-9][0-9]-*.png"))}

    out = out or b / f"diff-vs-{a.name}"
    out.mkdir(parents=True, exist_ok=True)
    left, right = shots(a), shots(b)
    results = []
    for name in sorted(set(left) | set(right), key=lambda n: (right.get(n) or left[n]).name):
        if name not in left or name not in right:
            results.append({"step": name, "only_in": a.name if name in left else b.name})
            continue
        x, y = rawpng.read(left[name]), rawpng.read(right[name])
        if (x.width, x.height) != (y.width, y.height):
            results.append({"step": name, "sizes": [[x.width, x.height], [y.width, y.height]]})
            continue
        changed, box = 0, None
        canvas = bytearray()
        cx, cy = x.layout.channels, y.layout.channels
        for row in range(x.height):
            ra, rb = x.row(row), y.row(row)
            for col in range(x.width):
                pa = ra[col * cx : col * cx + 3]
                pb = rb[col * cy : col * cy + 3]
                if pa != pb:
                    changed += 1
                    box = (
                        [col, row, col, row]
                        if box is None
                        else [
                            min(box[0], col),
                            min(box[1], row),
                            max(box[2], col),
                            max(box[3], row),
                        ]
                    )
                    canvas += b"\xff\x00\xff"  # magenta: no red/green pair to tell apart
                else:
                    canvas += bytes(v // 3 for v in pb)
        entry = {"step": name, "changed_pixels": changed, "box": box}
        if changed:
            path = out / f"{name}.png"
            rawpng.write(path, rawpng.Image(x.width, x.height, rawpng.Layout.RGB, bytes(canvas)))
            entry["image"] = str(path)
        results.append(entry)
    (out / "diff.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return results


# ---------- before and after ----------

GIF_LIMIT_BYTES = 8 * 1024 * 1024  # GitHub shows a GIF this size inline in a PR body
_COMPARE_GAP = 8


def _crop(image: rawpng.Image, box: tuple[int, int, int, int] | None) -> rawpng.Image:
    if box is None:
        return image
    x, y, w, h = box
    x, y = max(0, x), max(0, y)
    w, h = min(w, image.width - x), min(h, image.height - y)
    c = image.layout.channels
    rows = b"".join(image.row(y + r)[x * c : (x + w) * c] for r in range(h))
    return rawpng.Image(w, h, image.layout, rows)


def _rgb(image: rawpng.Image) -> rawpng.Image:
    if image.layout is rawpng.Layout.RGB:
        return image
    out = bytearray()
    for y in range(image.height):
        row = image.row(y)
        out += b"".join(row[i : i + 3] for i in range(0, len(row), 4))
    return rawpng.Image(image.width, image.height, rawpng.Layout.RGB, bytes(out))


def side_by_side(before: rawpng.Image, after: rawpng.Image) -> rawpng.Image:
    """``before`` and ``after`` next to each other, each labelled above it, on grey."""
    before, after = _rgb(before), _rgb(after)
    header = 7 * 3 + 2 * _COMPARE_GAP
    width = before.width + after.width + 3 * _COMPARE_GAP
    height = header + max(before.height, after.height) + _COMPARE_GAP
    canvas = bytearray(b"\x40" * (width * height * 3))
    x = _COMPARE_GAP
    for name, image in (("before", before), ("after", after)):
        _label(canvas, width, x, _COMPARE_GAP, name)
        for row in range(image.height):
            start = ((header + row) * width + x) * 3
            canvas[start : start + image.width * 3] = image.row(row)
        x += image.width + _COMPARE_GAP
    return rawpng.Image(width, height, rawpng.Layout.RGB, bytes(canvas))


def _recordings(session: Path) -> dict[str, Path]:
    return {
        p.name.split("-", 1)[1]: p
        for p in sorted(session.glob("[0-9][0-9][0-9]-*"))
        if (p / "recording.json").exists()
    }


def _ffmpeg_ok(command: list[str], log: Path) -> bool:
    result = subprocess.run(
        command, capture_output=True, text=True, creationflags=W.CREATE_NO_WINDOW
    )
    if result.returncode != 0:
        log.write_text(result.stderr, encoding="utf-8")
    return result.returncode == 0


def _compare_video(
    before: Path, after: Path, out: Path, crop: tuple[int, int, int, int] | None, ffmpeg: str
) -> dict[str, Any]:
    """An MP4 and a GIF of two recordings side by side, each at its own real timing,
    under a "before | after" header."""
    for folder in (before, after):
        if not (folder / "frames.ffconcat").exists():
            analyze(folder)
    shrink = float(
        json.loads((before / "recording.json").read_text(encoding="utf-8")).get("shrink", 1.0)
    )
    box = None
    if crop is not None:
        x, y, w, h = (round(v * shrink) for v in crop)
        box = (x, y, w, h)
    chain = "" if box is None else f"crop={box[2]}:{box[3]}:{box[0]}:{box[1]},"
    first = _crop(rawpng.read(next((before / "frames").glob("*.png"))), box)
    blank = rawpng.Image(first.width, 1, rawpng.Layout.RGB, bytes(first.width * 3))
    full = side_by_side(blank, blank)
    header_rows = 7 * 3 + 2 * _COMPARE_GAP
    header = out.with_name(out.name + "-header.png")
    rawpng.write(header, _crop(full, (0, 0, full.width, header_rows)))
    # Each side starts at its own first frame; the shorter one holds its last.
    graph = (
        f"[0:v]{chain}setpts=PTS-STARTPTS[a];[1:v]{chain}setpts=PTS-STARTPTS[b];"
        f"[a][b]hstack=inputs=2:shortest=0[s];"
        f"[s]pad=iw+{3 * _COMPARE_GAP}:ih+{_COMPARE_GAP}:{_COMPARE_GAP}:0:0x404040[p];"
        f"[2:v][p]vstack=inputs=2:shortest=1[v]"
    )
    inputs = [
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(before / "frames.ffconcat"),
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(after / "frames.ffconcat"),
        "-loop",
        "1",
        "-i",
        str(header),
    ]
    log = out.with_name(out.name + "-ffmpeg.log")
    made: dict[str, Any] = {}
    mp4 = out.with_name(out.name + ".mp4")
    if _ffmpeg_ok(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            *inputs,
            "-filter_complex",
            graph + ";[v]pad=ceil(iw/2)*2:ceil(ih/2)*2[o]",
            "-map",
            "[o]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "28",
            "-fps_mode",
            "vfr",
            str(mp4),
        ],
        log,
    ):
        made["mp4"] = str(mp4)
    gif = out.with_name(out.name + ".gif")
    # Smaller and slower until it fits: GitHub won't show a bigger one inline.
    for width, fps in ((960, 15), (720, 12), (560, 10), (420, 8)):
        palette = (
            f";[v]fps={fps},scale={width}:-1:flags=lanczos,split[p1][p2];"
            "[p1]palettegen=stats_mode=diff[pal];[p2][pal]paletteuse=dither=bayer[o]"
        )
        if not _ffmpeg_ok(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                *inputs,
                "-filter_complex",
                graph + palette,
                "-map",
                "[o]",
                str(gif),
            ],
            log,
        ):
            break
        if gif.stat().st_size <= GIF_LIMIT_BYTES:
            made["gif"] = str(gif)
            made["gif_bytes"] = gif.stat().st_size
            break
    header.unlink(missing_ok=True)
    if made:
        log.unlink(missing_ok=True)
    else:
        made["video"] = f"ffmpeg failed; see {log}"
    return made


def _frame_stats(recording: Path) -> dict[str, Any]:
    """A recording's frame numbers to set side by side: its analysis's summary."""
    if not (recording / "frames.json").exists():
        analyze(recording)
    summary = json.loads((recording / "frames.json").read_text(encoding="utf-8"))["summary"]
    return {
        key: summary.get(key)
        for key in (
            "frames",
            "seconds",
            "renderer",
            "gaps",
            "input_to_paint_ms",
            "inputs_delivered_late",
        )
    }


def compare(
    before: Path, after: Path, out: Path, crop: tuple[int, int, int, int] | None = None
) -> list[dict[str, Any]]:
    """Before | after pictures for the screenshots two sessions took at steps of the
    same name, and videos (MP4 and GIF, with ffmpeg) for their recordings of the same
    name. ``crop`` is x, y, w, h in screenshot pixels."""
    out.mkdir(parents=True, exist_ok=True)

    def shots(folder: Path) -> dict[str, Path]:
        return {p.stem.split("-", 1)[1]: p for p in sorted(folder.glob("[0-9][0-9][0-9]-*.png"))}

    results: list[dict[str, Any]] = []
    left, right = shots(before), shots(after)
    for name in [n for n in left if n in right]:
        path = out / f"{name}.png"
        rawpng.write(
            path,
            side_by_side(
                _crop(rawpng.read(left[name]), crop), _crop(rawpng.read(right[name]), crop)
            ),
            rawpng.Speed.SMALL,
        )
        results.append({"step": name, "image": str(path)})
    ffmpeg = shutil.which("ffmpeg")
    left_rec, right_rec = _recordings(before), _recordings(after)
    for name in [n for n in left_rec if n in right_rec]:
        entry: dict[str, Any] = {"recording": name}
        a, b = left_rec[name] / "contact.png", right_rec[name] / "contact.png"
        if a.exists() and b.exists():
            sheet = out / f"{name}-contact.png"
            rawpng.write(sheet, side_by_side(rawpng.read(a), rawpng.read(b)), rawpng.Speed.SMALL)
            entry["contact"] = str(sheet)
        entry["stats"] = {
            "before": _frame_stats(left_rec[name]),
            "after": _frame_stats(right_rec[name]),
        }
        pictures = all(
            any((folder / "frames").glob("*.png")) for folder in (left_rec[name], right_rec[name])
        )
        if not pictures:
            entry["video"] = "recorded with capture=times: frame stats only"
        elif ffmpeg is None:
            entry["video"] = "ffmpeg isn't on PATH: contact sheets only"
        else:
            entry.update(_compare_video(left_rec[name], right_rec[name], out / name, crop, ffmpeg))
        results.append(entry)
    (out / "compare.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return results


# Where app.py starts the automation server, for a baseline that predates it:
# each line that's there already -> it with the server's lines added.
_HOOK = {
    "import offmain  # noqa: E402\n": (
        "import automation  # noqa: E402\nimport offmain  # noqa: E402\n"
    ),
    "        super().__init__(application_id=INSTANCE_ID, flags=flags)\n": (
        "        super().__init__(application_id=INSTANCE_ID, flags=flags)\n"
        "        automation.add_option(self)\n"
        "        self._automation_port = None\n"
    ),
    "    def do_startup(self):\n": (
        "    def do_handle_local_options(self, options):\n"
        "        self._automation_port = automation.port_of(options)\n"
        "        return -1\n\n"
        "    def do_startup(self):\n"
    ),
    "        plat.frontend_window(win)\n": (
        "        plat.frontend_window(win)\n"
        "        if self._automation_port is not None:\n"
        "            automation.serve(win, self._automation_port)\n"
    ),
}


def baseline_tree(ref: str) -> Path:
    """A checkout of ``ref`` to run as "before": a git worktree in uidrive's temp
    folder, with the automation server added when ``ref`` predates it."""
    sha = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--short", ref],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    tree = ROOT / "baselines" / sha
    if not tree.exists():
        subprocess.run(
            ["git", "-C", str(REPO), "worktree", "add", "--detach", str(tree), sha],
            capture_output=True,
            text=True,
            check=True,
        )
    bgbg = tree / "src" / "bgbg"
    if (bgbg / "automation.py").exists():
        return tree
    for name in ("automation.py", "rawpng.py"):
        shutil.copy2(REPO / "src" / "bgbg" / name, bgbg / name)
    with open(bgbg / "app.py", encoding="utf-8", newline="") as f:
        app = f.read()
    newline = "\r\n" if "\r\n" in app else "\n"
    for line, hooked in _HOOK.items():
        line, hooked = line.replace("\n", newline), hooked.replace("\n", newline)
        if app.count(line) != 1:
            raise UidriveError(
                f"{ref}'s app.py changed where the server hooks in: add it by hand in {tree}"
            )
        app = app.replace(line, hooked)
    with open(bgbg / "app.py", "w", encoding="utf-8", newline="") as f:
        f.write(app)
    return tree


# ---------- scripts ----------


def run_script(
    session: Session, steps: list[dict[str, Any]], watch: WorkerLogWatch | None = None
) -> None:
    """Run a JSON step list; each step is one key (see tools/uidrive.md). With
    ``watch``, a GPU failure in the worker's log stops the run at that step."""
    for step in steps:
        if watch is not None:
            watch.check(session.client)
        (op, arg), *_ = step.items()
        opts = {k: v for k, v in step.items() if k != op}
        if op == "open":
            session.open(arg)
        elif op == "goto":
            session.goto(arg)
        elif op == "idle":
            arg = dict(arg) if isinstance(arg, dict) else {}
            # "check": false in a script goes on when the app stays busy.
            failure = Failure.RAISE if arg.pop("check", True) else Failure.REPORT
            session.idle(failure=failure, **arg)
        elif op == "screenshot":
            session.screenshot(arg)
        elif op == "state":
            session.state(arg)
        elif op == "tree":
            session.tree(arg)
        elif op == "activate":
            session.activate(arg, **opts)
        elif op == "action":
            session.action(arg, **opts)
        elif op == "zoom":
            session.zoom(arg, **opts)
        elif op == "click":
            session.click(arg, **opts)
        elif op == "drag":
            session.drag(arg, **opts)
        elif op == "hover":
            session.hover(arg, **opts)
        elif op == "key":
            session.key(arg, **opts)
        elif op == "text":
            session.text(arg)
        elif op == "wheel":
            session.wheel(arg, **opts)
        elif op == "input":
            session.input(arg, **opts)
        elif op == "record":
            if arg != "stop":
                session.record_start(**({"name": arg} if arg != "start" else {}), **opts)
            else:
                report = session.record_stop()
                print(json.dumps(report["summary"]), flush=True)
        elif op == "sleep_ms":
            time.sleep(arg / 1000)
        else:
            raise UidriveError(f"unknown step {op!r}")
    if watch is not None:
        watch.settle(session.client)


def _launch_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tree", type=Path, default=REPO, help="the checkout to run (default: this one)"
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=None,
        help="the GTK Python (default: this one, when it has PyGObject)",
    )
    parser.add_argument("--worker-python", type=Path, help="the worker venv's Python")
    parser.add_argument(
        "--desktop", choices=[d.value for d in Desktop], default=Desktop.HIDDEN.value
    )
    parser.add_argument(
        "--renderer", choices=[r.value for r in Renderer], default=Renderer.CAIRO.value
    )
    parser.add_argument("--size", default="1300x820", help="window size, WxH")
    parser.add_argument("--models", type=Path, help="a models folder to link in")
    parser.add_argument("--image", type=Path, help="an image to open at start")
    parser.add_argument("--scratch", type=Path, help="the instance's own folder")
    parser.add_argument(
        "--setting",
        action="append",
        default=[],
        metavar="KEY=JSON",
        help="a settings.json value for the instance, e.g. seg_matting=true",
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="an environment variable for the instance, e.g. GDK_DEBUG=events",
    )
    parser.add_argument(
        "--release",
        metavar="TAG",
        help="the latest release the instance's stand-in GitHub names, e.g. v1.5.0 "
        "(default: none, so the update check finds nothing)",
    )
    parser.add_argument(
        "--release-notes",
        type=Path,
        metavar="METAINFO",
        help="that release's metainfo file (default: the tree's own)",
    )
    parser.add_argument(
        "--release-latency",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="how long the stand-in waits before each answer, e.g. to record the banner rising",
    )
    parser.add_argument(
        "--release-assets",
        type=Path,
        metavar="DIR",
        help="a folder whose files the stand-in serves as the release's downloads, "
        "e.g. an AppImage and SHA256SUMS",
    )
    parser.add_argument(
        "--release-raw",
        type=Path,
        metavar="DIR",
        help="a folder standing in for the repository at the release's tag, "
        "e.g. holding packaging/locks/",
    )
    parser.add_argument(
        "--release-pace",
        choices=[p.value for p in (Pace.WHOLE, Pace.SLOW)],
        default=Pace.WHOLE.value,
        help="how the stand-in sends its downloads: slow, so a download's progress shows",
    )


def _config(args: argparse.Namespace) -> LaunchConfig:
    python = args.python
    if python is None:
        try:
            import gi  # noqa: F401

            python = Path(sys.executable)
        except ImportError:
            raise UidriveError("--python: this Python has no PyGObject") from None
    if args.worker_python is None:
        raise UidriveError("--worker-python is needed to launch")
    width, height = (int(v) for v in args.size.lower().split("x"))
    settings = {}
    for item in args.setting:
        key, _, value = item.partition("=")
        settings[key] = json.loads(value)
    env = dict(item.split("=", 1) for item in args.env)
    return LaunchConfig(
        args.tree.resolve(),
        python,
        args.worker_python,
        Desktop(args.desktop),
        Renderer(args.renderer),
        (width, height),
        args.models,
        args.image,
        args.scratch,
        settings,
        env,
        args.release,
        args.release_notes,
        args.release_latency,
        args.release_assets,
        args.release_raw,
        Pace(args.release_pace),
    )


def main(argv: list[str]) -> int:
    # python -OO strips docstrings.
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("launch")
    _launch_args(p)
    p = sub.add_parser("run")
    p.add_argument("script", type=Path)
    p.add_argument("--attach", type=int, help="drive this port instead of launching")
    p.add_argument("--keep", action="store_true", help="leave a launched instance running")
    p.add_argument("--out", type=Path, help="the session folder")
    p.add_argument("--input", choices=[w.value for w in InputWay], default=InputWay.POSTED.value)
    p.add_argument(
        "--lock-timeout",
        type=float,
        default=300.0,
        help="seconds to wait for another real-input session",
    )
    p.add_argument(
        "--baseline",
        metavar="REF",
        help="run the script on REF too (e.g. main) and compare: before | after",
    )
    _launch_args(p)
    p = sub.add_parser("call")
    p.add_argument("port", type=int)
    p.add_argument("op")
    p.add_argument("params", nargs="?", default="{}")
    p = sub.add_parser("stop")
    p.add_argument("port", type=int)
    p = sub.add_parser("compare", help="before | after pictures and videos of two sessions")
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--crop", help="x,y,w,h in screenshot pixels")
    p = sub.add_parser("hidden", help="run a command on a hidden desktop, e.g. GTK tests")
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--timeout", type=float, default=900.0)
    p.add_argument("cmd", nargs=argparse.REMAINDER)
    p = sub.add_parser("analyze")
    p.add_argument("recording", type=Path, help="a recording's folder in a session")
    p = sub.add_parser("diff")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    args = parser.parse_args(argv)

    if args.command == "launch":
        instance = launch(_config(args))
        print(
            json.dumps(
                {
                    "port": instance.port,
                    "pid": instance.pid,
                    "scratch": str(instance.scratch),
                    "desktop": instance.desktop,
                }
            )
        )
        return 0
    if args.command == "call":
        with Client(args.port) as client:
            reply = client.request(args.op, failure=Failure.REPORT, **json.loads(args.params))
            print(json.dumps(reply, indent=1))
        return 0
    if args.command == "stop":
        instance = Instance.load(args.port)
        if instance is None:
            raise UidriveError(f"port {args.port} isn't an instance this tool started")
        stop(instance)
        return 0
    if args.command == "compare":
        crop = None
        if args.crop:
            x, y, w, h = (int(v) for v in args.crop.split(","))
            crop = (x, y, w, h)
        for entry in compare(args.before, args.after, args.out, crop):
            print(json.dumps(entry))
        return 0
    if args.command == "hidden":
        command = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
        code = run_hidden(command, args.log.resolve(), Path.cwd(), args.timeout)
        sys.stdout.write(args.log.read_text(encoding="utf-8", errors="replace"))
        return code
    if args.command == "analyze":
        print(json.dumps(analyze(args.recording)["summary"], indent=1))
        return 0
    if args.command == "diff":
        for entry in diff(args.a, args.b):
            print(json.dumps(entry))
        return 0

    if args.baseline:
        return _run_with_baseline(args)
    return _run(args, args.out)


def _run_with_baseline(args: argparse.Namespace) -> int:
    """The script on ``--baseline`` as "before", then on ``--tree`` as "after", and
    the comparison of the two."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    folder = args.out or ROOT / "sessions" / f"{stamp}-{args.script.stem}-vs-{args.baseline}"
    after_tree = args.tree
    args.tree = baseline_tree(args.baseline)
    _run(args, folder / "before")
    args.tree = after_tree
    _run(args, folder / "after")
    for entry in compare(folder / "before", folder / "after", folder / "compare"):
        print(json.dumps(entry))
    print(folder)
    return 0


def _run(args: argparse.Namespace, out: Path | None) -> int:
    steps = json.loads(args.script.read_text(encoding="utf-8"))
    if (
        InputWay(args.input) is InputWay.REAL
        and args.attach is None
        and Desktop(args.desktop) is Desktop.HIDDEN
    ):
        raise UidriveError("--input real moves the real mouse: it needs --desktop real")
    instance = None
    if args.attach is None:
        instance = launch(_config(args))
        port = instance.port
    else:
        port = args.attach
    stamp = time.strftime("%Y%m%d-%H%M%S")
    folder = out or ROOT / "sessions" / f"{stamp}-{args.script.stem}-{port}"
    try:
        with Client(port) as client:
            session = Session(client, folder, InputWay(args.input), args.lock_timeout)
            try:
                run_script(
                    session, steps, WorkerLogWatch(instance) if instance is not None else None
                )
            finally:
                session.close()
    finally:
        if instance is not None and not args.keep:
            stop(instance)
            if instance.log.exists():
                shutil.copy2(instance.log, folder / "app.out")
    print(folder)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except UidriveError as e:
        print(f"uidrive: {e}", file=sys.stderr)
        sys.exit(1)
