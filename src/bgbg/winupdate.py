"""Updating a Windows release in place: download its Setup, check it, run it once the app closes.

The window does the slow parts while it stays open:

1. **The download.** ``bg-be-gone-<version>-win64-setup.exe`` (or the cuda
   one), into ``<data dir>\\updates\\`` as a ``.part-<hex>`` file, checked
   against the release's SHA256SUMS, which is read first (releasefile.py, as
   the AppImage's update does). A cut-off, canceled or wrong download is
   removed, and nothing installed changes.
2. **Ready.** The checked Setup waits for the window to close. This install's
   record (`Pending`) says so, so a later launch knows it too.
3. **On close,** the window starts ``tools\\Apply-Update.ps1``, hidden. It waits
   for the app's processes to exit, then runs Setup silently with the
   install's scope and folder, and writes Setup's exit code to this install's
   result file. Restart to Update also starts the app again afterwards.
4. **The next launch** reads the result (`at_launch`): installed, waiting
   (bg-be-gone was reopened while Setup staged, so the ready copy waits for
   the next close), or failed, which the window then reports.

Each install keeps its record and result beside its "What's new" state
(whatsnew.StateFiles), so a source checkout or a second install sharing this
user's data folder never sees another's. The Setup itself is shared by file
name, and checked by hash every time it's used.

The install's scope (for everyone, or this user) comes from its uninstall
registration, matched by folder (`find_scope`).

Standard library and the app's plain modules only, so it's tested without
GTK. winupdatepanel.py draws it.
"""

from __future__ import annotations

import enum
import json
import ntpath
import os
import secrets
import sys
import tempfile
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import releasefile
import updates
import whatsnew
from gpusetup import Progress, Step
from updates import Endpoints, Latest, Version

# Where downloaded Setups wait, under the data folder: shared by this user's installs.
UPDATES_DIR = "updates"
# A download in progress: ".<asset>.part-<hex>", hidden from a casual look.
_PART_INFIX = ".part-"
# The helper Setup's bundle carries (package-windows.ps1).
HELPER = Path("tools") / "Apply-Update.ps1"
# This install's record and result, beside its "What's new" state.
PENDING_SUFFIX = ".update.json"
RESULT_SUFFIX = ".update-result.json"
# What the release's versions.json calls its Setup's AppId (package-windows.ps1).
SETUP_ID_KEY = "setup_id"


class WindowsUpdateError(Exception):
    """Base for the Windows update's own failures; the download's are releasefile's."""


class ScopeUnknownError(WindowsUpdateError):
    """No uninstall registration of this install's Setup names its folder."""

    def __init__(self, setup_id: str, app_dir: Path):
        super().__init__(f"no uninstall registration of {setup_id} names {app_dir}")
        self.setup_id = setup_id
        self.app_dir = app_dir


class HelperFailedError(WindowsUpdateError):
    """Apply-Update.ps1 couldn't be started."""

    def __init__(self, script: Path, reason: str):
        super().__init__(f"can't start {script}: {reason}")
        self.script = script
        self.reason = reason


# ---------------------------------------------------------------------------
# Downloading a Setup
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Downloaded:
    """A Setup that passed its checks."""

    path: Path
    sha256: str


def updates_dir(data_dir: Path) -> Path:
    return data_dir / UPDATES_DIR


def download_setup(
    endpoints: Endpoints,
    tag: str,
    asset: str,
    folder: Path,
    report: Callable[[Progress], None],
    cancel: threading.Event,
) -> Downloaded:
    """Download release ``tag``'s ``asset`` into ``folder``, and check it.

    A Setup already there with the hash SHA256SUMS gives is used as it is.
    Otherwise it downloads beside its final name and is renamed into place
    only once its size and hash pass. Every failure removes what it wrote.

    It blocks on the network: run it off the GTK thread.

    Args:
        report: each step's progress, as GPU setup reports it (gpupanel.FooterTask).

    Raises:
        releasefile.ReleaseFileError: a subclass for each way it fails;
            SHA256SUMS's before anything downloads.
        OSError: ``folder`` can't be written.
    """
    expected = releasefile.expected_sha256(endpoints, tag, asset)
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / asset
    if final.is_file() and releasefile.sha256_of(final, cancel) == expected:
        return Downloaded(final, expected)
    remove_parts(folder)
    part = folder / f".{asset}{_PART_INFIX}{secrets.token_hex(4)}"
    try:
        with open(part, "wb") as f:
            releasefile.fetch(endpoints.asset(tag, asset), f, asset, report, cancel)
        report(Progress(Step.CHECKING))
        releasefile.check(part, asset, expected, cancel)
        os.replace(part, final)
    finally:
        _remove_quietly(part)
    return Downloaded(final, expected)


def remove_parts(folder: Path) -> None:
    """Remove what interrupted downloads left in ``folder``.

    One another download is still writing stays: Windows refuses to delete
    a file that's open.
    """
    try:
        entries = list(folder.iterdir())
    except FileNotFoundError:
        return
    for entry in entries:
        if entry.name.startswith(".") and _PART_INFIX in entry.name:
            _remove_quietly(entry)


def _remove_quietly(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        pass  # in use, or no longer ours to remove: the next download tries again


# ---------------------------------------------------------------------------
# The install's scope
# ---------------------------------------------------------------------------

# Where Windows lists what can be uninstalled; Inno Setup names its key "<AppId>_is1".
UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall"
_INNO_KEY_SUFFIX = "_is1"
# The value Inno Setup writes with the install folder, without a trailing backslash.
APP_PATH_VALUE = "Inno Setup: App Path"


class Scope(enum.Enum):
    """Who an install is for, as its uninstall registration says."""

    ALL_USERS = "all-users"  # HKLM: Setup needs an administrator, and Windows asks
    CURRENT_USER = "current-user"  # HKCU

    @property
    def setup_switch(self) -> str:
        """Inno Setup's command-line override for this scope."""
        return "/ALLUSERS" if self is Scope.ALL_USERS else "/CURRENTUSER"

    @property
    def helper_word(self) -> str:
        """Apply-Update.ps1's -Scope value."""
        return "AllUsers" if self is Scope.ALL_USERS else "CurrentUser"


class Registry(Protocol):
    """The registry values the scope lookup reads; tests stand in for Windows'."""

    def value(self, scope: Scope, key: str, name: str) -> str | None:
        """Value ``name`` of ``key`` under ``scope``'s root; None when either is missing."""
        ...


class WindowsRegistry:
    """The real registry: HKLM's 64-bit view, where Setup's 64-bit install registers, and HKCU."""

    def value(self, scope: Scope, key: str, name: str) -> str | None:
        if sys.platform != "win32":
            return None
        import winreg

        if scope is Scope.ALL_USERS:
            root, view = winreg.HKEY_LOCAL_MACHINE, winreg.KEY_WOW64_64KEY
        else:
            root, view = winreg.HKEY_CURRENT_USER, 0
        try:
            with winreg.OpenKey(root, key, 0, winreg.KEY_READ | view) as opened:
                found, kind = winreg.QueryValueEx(opened, name)
        except OSError:
            return None  # no such key or value
        return found if kind == winreg.REG_SZ and isinstance(found, str) else None


def _folder_key(folder: str | Path) -> str:
    """``folder`` as Windows compares folders: case and a trailing separator don't count.

    ntpath, not os.path: these are Windows paths from the registry wherever
    the comparison runs, tests on Linux included.
    """
    return ntpath.normcase(ntpath.normpath(folder))


def find_scope(app_dir: Path, setup_id: str, registry: Registry) -> Scope:
    """The scope of the install in ``app_dir``: the one whose registration names that folder.

    Only this install's own Setup key is read, ``<setup_id>_is1``, in HKLM
    and then HKCU. A legacy all-users install records no scope anywhere
    else, so the registration is what tells.

    Raises:
        ScopeUnknownError: neither registration names ``app_dir``.
    """
    key = f"{UNINSTALL_KEY}\\{setup_id}{_INNO_KEY_SUFFIX}"
    for scope in (Scope.ALL_USERS, Scope.CURRENT_USER):
        folder = registry.value(scope, key, APP_PATH_VALUE)
        if folder and _folder_key(folder) == _folder_key(app_dir):
            return scope
    raise ScopeUnknownError(setup_id, app_dir)


def setup_id(runtime: Path) -> str | None:
    """The AppId of the Setup that installed ``runtime``, from its versions.json; None if unsaid."""
    try:
        record = json.loads((runtime / "versions.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    found = record.get(SETUP_ID_KEY) if isinstance(record, dict) else None
    return found if isinstance(found, str) and found else None


# ---------------------------------------------------------------------------
# This install's record: what's downloaded, and what the helper did with it
# ---------------------------------------------------------------------------


class Stage(enum.Enum):
    """How far an update of this install is."""

    OFFERED = "offered"  # nothing downloaded, or the last try failed
    DOWNLOADING = "downloading"  # the footer shows it, with Cancel
    READY = "ready"  # checked: it installs when the window closes
    APPLYING = "applying"  # the helper was started at a close; its result comes


@dataclass(frozen=True)
class Pending:
    """A checked Setup waiting for its install's window to close: this install's record."""

    version: Version
    tag: str
    setup: Path
    sha256: str
    stage: Stage  # READY, or APPLYING once a close started the helper
    helper_pid: int | None = None  # the helper a close started, while it may run

    def to_json(self) -> dict[str, object]:
        record: dict[str, object] = {
            "version": str(self.version),
            "tag": self.tag,
            "setup": str(self.setup),
            "sha256": self.sha256,
            "stage": self.stage.value,
        }
        if self.helper_pid is not None:
            record["helper_pid"] = self.helper_pid
        return record

    @classmethod
    def from_json(cls, record: object) -> Pending | None:
        """The record, or None for one that can't be read: it's then treated as no update."""
        if not isinstance(record, dict):
            return None
        try:
            stage = Stage(record["stage"])
            pid = record.get("helper_pid")
            pending = cls(
                Version.parse(record["version"]),
                str(record["tag"]),
                Path(record["setup"]),
                str(record["sha256"]),
                stage,
                pid if isinstance(pid, int) and not isinstance(pid, bool) else None,
            )
        except (KeyError, ValueError, TypeError):
            return None
        return pending if stage in (Stage.READY, Stage.APPLYING) else None


@dataclass(frozen=True)
class Records:
    """This install's update record and the helper's result file."""

    pending: Path
    result: Path

    @classmethod
    def of(cls, state_dir: Path, install_path: str) -> Records:
        """The files of the install at ``install_path``: named as its "What's new" state is."""
        state = whatsnew.StateFiles.of(state_dir, install_path).state
        stem = state.name.removesuffix(".json")
        return cls(state.with_name(stem + PENDING_SUFFIX), state.with_name(stem + RESULT_SUFFIX))

    def read_pending(self) -> Pending | None:
        try:
            return Pending.from_json(json.loads(self.pending.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return None

    def write_pending(self, pending: Pending) -> None:
        """Replace the record in one step.

        Raises:
            OSError: it couldn't be written.
        """
        _write_json(self.pending, pending.to_json())


def _write_json(path: Path, record: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(record, f)
        os.replace(tmp, path)
    finally:
        _remove_quietly(Path(tmp))


# ---------------------------------------------------------------------------
# The helper's result, read at the next launch
# ---------------------------------------------------------------------------


class SetupExit(enum.IntEnum):
    """Setup's exit codes that mean something here.

    Inno Setup's own (its "Setup Exit Codes" help page), and the one
    bgbegone.iss adds. Inno Setup ships no library to import them from.
    """

    INSTALLED = 0
    # bgbegone.iss: bg-be-gone was open at the swap, so the probed copy waits, ready.
    WAITING = 10
    # Inno Setup: PrepareToInstall refused, as the /APPUPDATE check does when
    # the scope or folder doesn't match this install's registration.
    PREPARE_REFUSED = 7


class Outcome(enum.Enum):
    """What the helper's run of Setup came to."""

    INSTALLED = "installed"
    WAITING = "waiting"  # reopened while Setup staged: the next close only swaps
    FAILED = "failed"  # the old version still runs


@dataclass(frozen=True)
class Result:
    """What Apply-Update.ps1 wrote once Setup exited."""

    version: Version
    exit_code: int
    setup_log: Path | None
    reason: str  # the helper's own failure, before Setup ran; "" when Setup ran

    @property
    def outcome(self) -> Outcome:
        if self.reason:
            return Outcome.FAILED
        if self.exit_code == SetupExit.INSTALLED:
            return Outcome.INSTALLED
        if self.exit_code == SetupExit.WAITING:
            return Outcome.WAITING
        return Outcome.FAILED


def read_result(path: Path) -> Result | None:
    """The helper's result file; None when there's none, or it can't be read."""
    try:
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        log = record.get("setup_log")
        return Result(
            Version.parse(record["version"]),
            int(record["exit_code"]),
            Path(log) if isinstance(log, str) and log else None,
            str(record.get("reason") or ""),
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


@dataclass(frozen=True)
class Launch:
    """What a launch finds about this install's update.

    ``stage`` is where the update stands now; ``failed`` is the result to
    report, once.
    """

    stage: Stage
    pending: Pending | None
    failed: Result | None = None
    installed: Version | None = None  # Setup put this version in, since the last launch


def at_launch(records: Records, running: Version) -> Launch:
    """Read this install's record and result, and settle them for this launch.

    - **Installed:** the Setup and the record go. The launcher can have
      finished the swap after Setup wrote that it was waiting.
    - **Waiting:** the record stays ready, so the next close runs the helper
      again, which only swaps.
    - **Failed:** the record goes, so a close doesn't run it again; the
      Setup stays for a retry, until a newer one replaces it. The window
      reports the result.
    - **No result yet:** a close started the helper, and it may still run
      (this window opened while Setup staged), or it never wrote one. Either
      way the update is still ready for the next close.
    """
    pending = records.read_pending()
    result = read_result(records.result)
    if result is not None:
        _remove_quietly(records.result)
    if pending is not None and pending.version <= running:
        _remove_quietly(records.pending)
        _remove_quietly(pending.setup)
        return Launch(Stage.OFFERED, None, installed=running)
    if result is None:
        if pending is None:
            return Launch(Stage.OFFERED, None)
        return Launch(pending.stage, pending)
    if pending is not None and pending.version != result.version:
        # Another update's result: a later Update started over since.
        return Launch(pending.stage, pending)
    outcome = result.outcome
    if outcome is Outcome.INSTALLED:
        if pending is not None:
            _remove_quietly(pending.setup)
        _remove_quietly(records.pending)
        return Launch(Stage.OFFERED, None, installed=result.version)
    if outcome is Outcome.WAITING and pending is not None:
        ready = Pending(pending.version, pending.tag, pending.setup, pending.sha256, Stage.READY)
        records.write_pending(ready)
        return Launch(Stage.READY, ready)
    _remove_quietly(records.pending)
    return Launch(Stage.OFFERED, None, failed=result)


def setup_log_reason(log: Path | None) -> str:
    """The last reason Setup's log gives for a failure; "" when it gives none.

    bgbegone.iss logs its scripts' failures as ``setup-prepare: !! <why>`` and
    ``setup-runtime: !! <why>``, and a refusal before extracting as
    ``PrepareToInstall failed: <why>``, as Inno Setup words it.
    """
    if log is None:
        return ""
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    for line in reversed(lines):
        for marker in ("PrepareToInstall failed: ", "!! "):
            at = line.find(marker)
            if at >= 0:
                return line[at + len(marker) :].strip()
    return ""


# ---------------------------------------------------------------------------
# The helper
# ---------------------------------------------------------------------------


class After(enum.Enum):
    """What the helper does once Setup has run."""

    CLOSE = "close"  # nothing more: the next launch is the new version
    RESTART = "restart"  # Restart to Update: it starts bg-be-gone again


@dataclass(frozen=True)
class Apply:
    """One run of Apply-Update.ps1."""

    setup: Path
    sha256: str
    version: Version
    scope: Scope
    app_dir: Path  # Setup's folder, {app}: the runtime's parent
    wait_pids: tuple[int, ...]
    setup_log: Path
    result: Path
    after: After


def helper_command(powershell: Path, runtime: Path, apply: Apply) -> list[str]:
    """Apply-Update.ps1's command line, from the installed runtime's tools.

    Windows PowerShell's own -File: the script's arguments reach it as they
    are, each one a list item, so no path is quoted or expanded on the way.
    """
    command = [
        str(powershell),
        "-NoProfile",
        "-NonInteractive",
        # Bypass for this one process: Windows' default policy refuses every .ps1.
        "-ExecutionPolicy",
        "Bypass",
        "-WindowStyle",
        "Hidden",
        "-File",
        str(runtime / HELPER),
        "-Setup",
        str(apply.setup),
        "-Sha256",
        apply.sha256,
        "-Version",
        str(apply.version),
        "-Scope",
        apply.scope.helper_word,
        "-App",
        str(apply.app_dir),
        # One argument: -File hands every value over as a string.
        "-WaitPid",
        ",".join(str(pid) for pid in apply.wait_pids),
        "-SetupLog",
        str(apply.setup_log),
        "-ResultFile",
        str(apply.result),
    ]
    if apply.after is After.RESTART:
        command.append("-Restart")
    return command


def windows_powershell(environ: Mapping[str, str]) -> Path:
    """Windows PowerShell 5.1, which every Windows has, as Setup runs it."""
    root = environ.get("SystemRoot") or r"C:\Windows"
    return Path(root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"


def setup_log_path(data_dir: Path, version: Version) -> Path:
    """Where Setup's log goes for an update to ``version``: kept for a bug report."""
    return updates_dir(data_dir) / f"setup-{version}.log"


def launcher_free(environ: Mapping[str, str], added: Mapping[str, str]) -> dict[str, str]:
    """``environ`` without what this run's launcher added, for a new launch to set afresh.

    The launcher keeps a variable already set (plat/winlaunch.py), so a
    restarted bg-be-gone would otherwise run the new version under the old
    one's BGBG_VERSION. A variable is the launcher's when it holds what the
    launcher sets; PATH loses the folder the launcher put first.

    Both are Windows environments, so Windows' rules hold on any OS: names
    ignore case (its own block spells ``Path``), and PATH's separator is ``;``.

    Args:
        added: what winlaunch.environment sets for this install, from an empty environment.
    """
    free = dict(environ)
    spelled = {name.upper(): name for name in free}  # each name as `environ` spells it
    for name, value in added.items():
        own = spelled.get(name.upper())
        if own is None:
            continue
        if own.upper() == "PATH":
            prefix = value.rstrip(ntpath.pathsep) + ntpath.pathsep
            if free[own].startswith(prefix):
                free[own] = free[own][len(prefix) :]
        elif free[own] == value:
            del free[own]
    return free


def start_helper(command: list[str], environ: Mapping[str, str], cwd: Path) -> int:
    """Start the helper hidden, outliving this process; its process id.

    Raises:
        HelperFailedError: it couldn't be started.
    """
    import subprocess

    def popen(flags: int) -> subprocess.Popen:
        return subprocess.Popen(
            command,
            env=dict(environ),
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
            close_fds=True,
        )

    script = Path(command[command.index("-File") + 1])
    if sys.platform != "win32":
        raise HelperFailedError(script, "only Windows runs Setup")
    # No console window, and out of any job the app was started in: a job
    # that kills its processes when it closes would take the helper with it.
    hidden = subprocess.CREATE_NO_WINDOW
    try:
        return popen(hidden | subprocess.CREATE_BREAKAWAY_FROM_JOB).pid
    except PermissionError:
        pass  # a job that allows no breakaway refuses it: started inside it, as any child is
    except OSError as err:
        raise HelperFailedError(script, str(err)) from err
    try:
        return popen(hidden).pid
    except OSError as err:
        raise HelperFailedError(script, str(err)) from err


def target(latest: Latest, variant: updates.Variant) -> str:
    """The Setup that updates a Windows release of ``variant`` to ``latest``."""
    name = updates.asset_name(updates.InstallKind.WINDOWS_RELEASE, latest.version, variant, "")
    assert name is not None  # a Windows release always has one
    return name
