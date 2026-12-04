"""The AppImage updating itself: the release's AppImage, downloaded beside it and renamed over it.

The update dialog's Update (updatepanel.py) runs `update` off the GTK thread:

1. **Downloading:** the release's ``bg-be-gone-<v>-x86_64.AppImage``, through
   download.fetch, into ``.<name>.new-<hex>`` beside ``$APPIMAGE``. Beside it,
   so the rename stays on one filesystem.
2. **Checking:** its size against the one the server announced, and its sha256
   against the release's SHA256SUMS, which is read first.
3. **Replacing:** it gets the old file's mode, executable, and is renamed over it.

A cut-off, canceled or wrong download, or a rename that fails, leaves the
installed AppImage as it was and removes the partial file. A folder it can't
write gets the release page instead (`Writable`).

The next launch runs the new version. Its "What's new" covers every version
since the old one with nothing recorded here: whatsnew.py's ``highest_run`` is
the version this path last ran, the one that updated itself.

Also here, for the GPU runtimes beside the AppImage (gpuruntime.py): which ones
the new release changes, for the update dialog, and which ones the running
release has outdated, for the toast after an update. And `start`, which
Restart uses to start the new AppImage once this one has closed.

Standard library only, so it's tested without GTK.
"""

from __future__ import annotations

import contextlib
import enum
import hashlib
import http.client
import logging
import os
import secrets
import stat
import subprocess
import threading
import urllib.error
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import BinaryIO

import download
import gpuruntime
import gpusetup
import updates
import whatsnew
from gpuruntime import Component
from gpusetup import Progress, State, Step
from updates import Endpoints, InstallKind, Latest, Variant

_log = logging.getLogger("bgbg")

# The release file that lists every asset's sha256, as sha256sum writes it.
SUMS = "SHA256SUMS"
# Where the repository keeps the GPU runtimes' locks; the AppImage ships the same folder.
LOCKS = "packaging/locks"
# Between the AppImage's own name and the random part, in its partial download's name.
NEW_INFIX = ".new-"
# What a folder's write test is named, so it can't be taken for anything of the user's.
PROBE_PREFIX = ".bg-be-gone-write-test-"
# The mode of an AppImage whose old file is gone, as `chmod +x` gives one under umask 022.
EXECUTABLE_MODE = 0o755
# Long enough for the OS to free a killed holder's update lock; another update holds it minutes.
LOCK_WAIT = whatsnew.LOCK_WAIT
_HASH_BLOCK = 1 << 20
# What a failed small read raises: no answer, an error status, or a broken protocol.
_READ_FAILED = (urllib.error.URLError, OSError, http.client.HTTPException)
FAIL_MARK = "✗"


class AppImageUpdateError(Exception):
    """Base for every failure updating the AppImage. The installed one stays as it was."""


class UnwritableFolderError(AppImageUpdateError):
    """The AppImage's folder takes no new file: the release page is the way instead."""

    def __init__(self, folder: Path, reason: str):
        super().__init__(f"can't write to {folder}: {reason}")
        self.folder = folder
        self.reason = reason


class UpdateBusyError(AppImageUpdateError):
    """Another bg-be-gone holds this AppImage's update lock."""

    def __init__(self, appimage: Path):
        super().__init__(f"another bg-be-gone is updating {appimage}")
        self.appimage = appimage


class UpdateLockError(AppImageUpdateError):
    """The update lock's file couldn't be made or opened."""

    def __init__(self, path: Path, reason: str):
        super().__init__(f"can't open the update lock {path}: {reason}")
        self.path = path
        self.reason = reason


class SumsError(AppImageUpdateError):
    """The release's SHA256SUMS couldn't be read, or doesn't list the AppImage."""

    def __init__(self, url: str, reason: str):
        super().__init__(f"can't check against {url}: {reason}")
        self.url = url
        self.reason = reason


class DownloadFailedError(AppImageUpdateError):
    def __init__(self, url: str, reason: str):
        super().__init__(f"downloading {url} failed: {reason}")
        self.url = url
        self.reason = reason


class CutOffError(AppImageUpdateError):
    """The download ended before the size the server announced."""

    def __init__(self, name: str, done: int, total: int):
        super().__init__(f"{name} stopped at {done} of {total} bytes")
        self.name = name
        self.done = done
        self.total = total


class HashMismatchError(AppImageUpdateError):
    def __init__(self, name: str, expected: str, actual: str):
        super().__init__(f"{name} isn't the file SHA256SUMS lists (its sha256 is {actual})")
        self.name = name
        self.expected = expected
        self.actual = actual


class CanceledError(AppImageUpdateError):
    def __init__(self):
        super().__init__("canceled")


class ReplaceFailedError(AppImageUpdateError):
    """The checked download couldn't be made executable, or renamed over the AppImage."""

    def __init__(self, appimage: Path, reason: str):
        super().__init__(f"can't put the new AppImage at {appimage}: {reason}")
        self.appimage = appimage
        self.reason = reason


# ---------------------------------------------------------------------------
# What to update
# ---------------------------------------------------------------------------


def appimage_of(kind: InstallKind, environ: Mapping[str, str]) -> Path | None:
    """The AppImage file this runs from, or None when it isn't an AppImage."""
    path = environ.get(updates.APPIMAGE_ENV)
    return Path(path) if kind is InstallKind.APPIMAGE and path else None


@dataclass(frozen=True)
class Target:
    """One AppImage's update: the file it replaces, and the release file that replaces it."""

    appimage: Path
    tag: str
    asset: str

    @classmethod
    def of(cls, appimage: Path, latest: Latest, machine: str) -> Target:
        """The update of ``appimage`` to ``latest``, for a PC whose machine is ``machine``."""
        asset = updates.asset_name(InstallKind.APPIMAGE, latest.version, Variant.DIRECTML, machine)
        assert asset is not None, "an AppImage always has a release file"
        return cls(appimage, latest.tag, asset)

    @property
    def folder(self) -> Path:
        return self.appimage.parent


class Writable(enum.Enum):
    """Whether the AppImage's folder takes the update's new file."""

    YES = "yes"
    NO = "no"  # Update opens the release page instead


def writable(folder: Path) -> Writable:
    """Whether a file can be made in ``folder``: the update's first step there.

    NOTE: one try, not tempfile.mkstemp: on Windows it takes a refused create
    for a name already taken, and tries the next name for ever.
    """
    probe = folder / f"{PROBE_PREFIX}{secrets.token_hex(8)}"
    try:
        with open(probe, "xb"):
            pass
    except OSError:
        return Writable.NO
    _remove(probe)
    return Writable.YES


# ---------------------------------------------------------------------------
# Updating
# ---------------------------------------------------------------------------


def update(
    endpoints: Endpoints,
    target: Target,
    state_root: Path,
    report: Callable[[Progress], None],
    cancel: threading.Event,
    lock_wait: timedelta = LOCK_WAIT,
) -> None:
    """Download, check and put the new AppImage in place of ``target.appimage``.

    It blocks on the network: run it off the GTK thread.

    Args:
        state_root: where the update lock goes (``plat.state_dir()``).
        report: each step's progress, as GPU setup reports it (gpupanel.FooterTask).
        cancel: set to stop the update; it ends with CanceledError.
        lock_wait: how long another update's lock is waited for.

    Raises:
        AppImageUpdateError: a subclass for each way it fails. The installed
            AppImage is as it was, and the partial file is gone.
    """
    with _update_lock(state_root, target.appimage, lock_wait):
        sweep(target.appimage)
        expected = expected_sha256(endpoints, target)
        new = target.folder / f".{target.appimage.name}{NEW_INFIX}{secrets.token_hex(4)}"
        try:
            file = open(new, "xb")  # noqa: SIM115 - closed by _download, or below
        except OSError as err:
            raise UnwritableFolderError(target.folder, err.strerror or str(err)) from err
        try:
            with file:
                _download(endpoints.asset(target.tag, target.asset), file, target, report, cancel)
            report(Progress(Step.CHECKING))
            _check(new, target.asset, expected, cancel)
            _replace(new, target.appimage)
        except BaseException:
            _remove(new)
            raise
    report(Progress(Step.DONE, 1, 1))


@contextlib.contextmanager
def _update_lock(state_root: Path, appimage: Path, wait: timedelta) -> Iterator[None]:
    """Hold this AppImage's update lock: one update of a file at a time.

    It's whatsnew.py's lock, held through an open file, so a killed holder
    frees it. Windows frees it a moment after the process ends, hence the wait.

    Raises:
        UpdateBusyError: another bg-be-gone held it for all of ``wait``.
        UpdateLockError: its file couldn't be made.
    """
    path = update_lock_path(state_root, appimage)
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(whatsnew.locked(path, wait))
        except whatsnew.StateBusyError as err:
            raise UpdateBusyError(appimage) from err
        except OSError as err:
            raise UpdateLockError(path, err.strerror or str(err)) from err
        yield


def update_lock_path(state_root: Path, appimage: Path) -> Path:
    """The update lock of the AppImage at ``appimage``, beside its "What's new" state."""
    state = whatsnew.StateFiles.of(state_root, str(appimage)).state
    return state.with_suffix(".update.lock")


def sweep(appimage: Path) -> None:
    """Remove the partial downloads a killed update left beside ``appimage``.

    Only under the update lock: an update holding it may be writing one.
    """
    prefix = f".{appimage.name}{NEW_INFIX}"
    try:
        names = os.listdir(appimage.parent)
    except OSError:
        return
    for name in names:
        if name.startswith(prefix):
            _remove(appimage.parent / name)


def expected_sha256(endpoints: Endpoints, target: Target) -> str:
    """The sha256 the release's SHA256SUMS lists for ``target.asset``.

    Raises:
        SumsError: it couldn't be read, or doesn't list the file.
    """
    url = endpoints.asset(target.tag, SUMS)
    try:
        body = download.ask(url).body
    except urllib.error.HTTPError as err:
        raise SumsError(url, f"HTTP {err.code}") from err
    except (*_READ_FAILED, download.TooLargeError) as err:
        raise SumsError(url, str(err)) from err
    listed = parse_sums(body.decode("utf-8", errors="replace"))
    if target.asset not in listed:
        raise SumsError(url, f"it doesn't list {target.asset}")
    return listed[target.asset]


def parse_sums(text: str) -> dict[str, str]:
    """A SHA256SUMS file's sha256 of each name, as sha256sum writes it.

    Each line is the hash, two spaces and the name; a ``*`` before the name
    marks a file hashed in binary mode, the same file. Other lines are skipped.
    """
    listed = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 2 or len(parts[0]) != hashlib.sha256().digest_size * 2:
            continue
        listed[parts[1].removeprefix("*")] = parts[0].lower()
    return listed


def _download(
    url: str,
    file: BinaryIO,
    target: Target,
    report: Callable[[Progress], None],
    cancel: threading.Event,
) -> None:
    meter = gpusetup.Meter(0)

    def progress(done: int, total: int) -> None:
        if cancel.is_set():
            raise CanceledError()
        meter.total = total
        meter.add(done - meter.done)
        report(Progress(Step.DOWNLOADING, done, total, rate=meter.rate, eta_s=meter.eta_s))

    try:
        fetched = download.fetch(url, file, progress)
    except _READ_FAILED as err:
        raise DownloadFailedError(url, str(err)) from err
    # A body cut short ends the download like a whole one (download.fetch).
    if fetched.total and fetched.done != fetched.total:
        raise CutOffError(target.asset, fetched.done, fetched.total)


def _check(path: Path, name: str, expected: str, cancel: threading.Event) -> None:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_HASH_BLOCK), b""):
            if cancel.is_set():
                raise CanceledError()
            digest.update(block)
    actual = digest.hexdigest()
    if actual != expected:
        raise HashMismatchError(name, expected, actual)


def _replace(new: Path, appimage: Path) -> None:
    """Give ``new`` the AppImage's mode, executable, then rename it over the AppImage.

    TRICK: a rename points the name at the new file, while a running AppImage
    keeps reading the old one through the handle its runtime holds. Linux frees
    the old file's data only once that handle closes.
    """
    try:
        mode = stat.S_IMODE(os.stat(appimage).st_mode) | stat.S_IXUSR
    except FileNotFoundError:
        mode = EXECUTABLE_MODE
    try:
        os.chmod(new, mode)
        os.replace(new, appimage)
    except OSError as err:
        raise ReplaceFailedError(appimage, err.strerror or str(err)) from err


def _remove(path: Path) -> None:
    with contextlib.suppress(FileNotFoundError):
        os.remove(path)


def failure_text(err: BaseException) -> str:
    """What the window says when an update ended without replacing anything."""
    if isinstance(err, CanceledError):
        return "Canceled. Nothing changed."
    return f"{FAIL_MARK} The update failed: {err}. Nothing changed."


# ---------------------------------------------------------------------------
# The GPU runtimes beside the AppImage
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Installed:
    """A GPU runtime in the runtimes folder, and the lock it was installed from."""

    component: Component
    title: str  # as GPU support names it: "PyTorch (gfx1031)"
    lock: str  # the lock's file name
    lock_sha256: str


def installed_runtimes(root: str | None) -> list[Installed]:
    """The runtimes installed in ``root``, in load order; none when there's no root.

    One whose runtime.json can't be read, or names no lock, is left out: GPU
    support offers to add it again.
    """
    found: list[Installed] = []
    if not root:
        return found
    for component in gpuruntime.ORDER:
        try:
            info = gpuruntime.read_info(os.path.join(root, component.value))
        except (OSError, ValueError):
            continue
        lock, sha = (info or {}).get("lock"), (info or {}).get("lock_sha256")
        if not isinstance(lock, str) or not isinstance(sha, str):
            continue
        title = (info or {}).get("title")
        name = title if isinstance(title, str) and title else gpusetup.NAMES[component]
        found.append(Installed(component, name, lock, sha))
    return found


@dataclass(frozen=True)
class RuntimeUpdate:
    """An installed GPU runtime whose lock the new release changed: GPU support updates it."""

    title: str
    download_bytes: int


def runtime_updates(endpoints: Endpoints, tag: str, root: str | None) -> list[RuntimeUpdate]:
    """The installed runtimes whose lock release ``tag`` changed, with their download size.

    Each lock is read from the tag's repository, by the name its runtime was
    installed from. A lock the release no longer has, or that can't be read,
    is left out: after the update, GPU support says what it offers.

    It blocks on the network: run it off the GTK thread.
    """
    changed: list[RuntimeUpdate] = []
    for runtime in installed_runtimes(root):
        url = endpoints.raw_file(tag, f"{LOCKS}/{runtime.lock}")
        try:
            body = download.ask(url).body
        except (*_READ_FAILED, download.TooLargeError) as err:
            _log.info("not comparing %s with %s's: %s", runtime.lock, tag, err)
            continue
        if hashlib.sha256(body).hexdigest() == runtime.lock_sha256:
            continue
        try:
            lock = gpusetup.parse_lock(runtime.lock, body.decode("utf-8"))
        except (gpusetup.LockError, UnicodeDecodeError) as err:
            _log.info("not comparing %s with %s's: %s", runtime.lock, tag, err)
            continue
        changed.append(RuntimeUpdate(runtime.title, lock.download_bytes))
    return changed


def outdated_runtimes(root: str | None, locks_dir: str) -> list[str]:
    """The titles of the installed runtimes this release's locks have outdated.

    As GPU support judges them (gpusetup.installed_state), by the lock of the
    same name this release ships. An update that waits for the next worker
    counts as done.
    """
    outdated = []
    for runtime in installed_runtimes(root):
        path = os.path.join(locks_dir, runtime.lock)
        if not os.path.isfile(path):
            continue
        try:
            lock = gpusetup.read_lock(path)
        except gpusetup.LockError:
            continue
        assert root is not None, "installed_runtimes found none without a root"
        if gpusetup.installed_state(root, runtime.component, lock) is State.OUTDATED:
            outdated.append(runtime.title)
    return outdated


def runtimes_toast_text(titles: list[str]) -> str:
    """The toast after an update that outdated a GPU runtime."""
    if len(titles) == 1:
        return f"{titles[0]} has an update in GPU support."
    return f"{', '.join(titles[:-1])} and {titles[-1]} have updates in GPU support."


@dataclass(frozen=True)
class Preview:
    """What the update dialog says of an AppImage's update, beside its size and notes."""

    writable: Writable
    folder: Path
    runtimes: tuple[RuntimeUpdate, ...]


def preview(endpoints: Endpoints, tag: str, appimage: Path, root: str | None) -> Preview:
    """Whether the update can write its folder, and which GPU runtimes it changes.

    It blocks on the network: run it off the GTK thread.
    """
    return Preview(
        writable(appimage.parent),
        appimage.parent,
        tuple(runtime_updates(endpoints, tag, root)),
    )


# ---------------------------------------------------------------------------
# Restart
# ---------------------------------------------------------------------------

# The running AppImage's mounted folder, which its runtime sets.
APPDIR_ENV = "APPDIR"


def restart_environment(environ: Mapping[str, str]) -> dict[str, str]:
    """The environment to start the new AppImage in: this one, less what this AppImage added.

    The AppImage's runtime, its AppRun and the GTK hook point variables into
    its mount (APPDIR): PYTHONHOME, the worker's paths, GTK's modules, and
    entries put first on lists such as XDG_DATA_DIRS. That mount goes away with
    this process, and the new AppImage adds its own.
    """
    appdir = environ.get(APPDIR_ENV)
    if not appdir:
        return dict(environ)
    inside = appdir.rstrip("/") + "/"
    clean = {}
    for name, value in environ.items():
        entries = value.split(os.pathsep)
        kept = [entry for entry in entries if entry != appdir and not entry.startswith(inside)]
        if len(kept) == len(entries):
            clean[name] = value  # nothing of the mount's
        elif kept:
            clean[name] = os.pathsep.join(kept)
    return clean


def start(appimage: Path, environ: Mapping[str, str]) -> subprocess.Popen[bytes]:
    """Start the AppImage at ``appimage`` on its own, to outlive this process.

    Restart calls it once the window has closed and bg-be-gone has given up its
    application id: started sooner, the new one would hand its launch to this one.

    Raises:
        OSError: it couldn't be started.
    """
    return subprocess.Popen(
        [str(appimage)],
        env=restart_environment(environ),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
