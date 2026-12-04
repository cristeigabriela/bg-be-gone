"""The "What's new" dialog's rules: which versions it covers, and showing it once per update.

The first launch after an update shows the notes of every version since the
one this install last ran. That version comes from:

- **A Windows upgrade:** Setup writes ``updated_from`` into the new runtime's
  versions.json, from the old one's ``app`` (packaging/setup-runtime.ps1).
- **Every install:** the highest version this install's path has run, from
  its state file. An AppImage replaced by hand falls back to it.

Each install keeps that state in ``plat.state_dir()/installs/<sha256 of its
path>.json``. Source installs and test builds keep none, and never show it.

`claim` reads the state, decides, and records the running version in one
step, under an OS lock held through an open handle. So two sessions of one
install show it once, and a crash after the claim can't show it again. The
OS frees the lock when its process dies, however it dies: an exclusive-create
lock file stays behind after a kill, and blocks every later launch.

Standard library and plat only, so it's tested without GTK. whatsnewdialog.py
draws what it decides.
"""

from __future__ import annotations

import enum
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path, PurePath

import plat
from plat import Lock
import releasenotes
import updates
from releasenotes import Release, Shown
from updates import BadVersionError, InstallKind, Version

# The Windows bundle's folder, which the launcher names (plat/winlaunch.py).
INSTALL_DIR_ENV = "BGBG_INSTALL_DIR"
# The AppImage's mounted folder, which its runtime sets.
APPDIR_ENV = "APPDIR"
METAINFO_NAME = "io.github.cristeigabriela.BgBeGone.metainfo.xml"
# The key Setup writes into the new runtime's versions.json.
UPDATED_FROM_KEY = "updated_from"
INSTALLS_DIR = "installs"
# The state file's keys.
INSTALL_KEY = "install"  # the install's path, for whoever opens the file
HIGHEST_RUN_KEY = "highest_run"  # the highest version this path has run
# How long a launch waits for another session's claim: a claim takes milliseconds.
LOCK_WAIT = timedelta(seconds=5)
_LOCK_RETRY_S = 0.05


class WhatsNewError(Exception):
    """Base for failures keeping an install's update history."""


class StateBusyError(WhatsNewError):
    """Another session held the install's lock for longer than a claim takes."""

    def __init__(self, path: Path, waited: timedelta):
        super().__init__(f"{path} stayed locked for {waited.total_seconds():g} s")
        self.path = path
        self.waited = waited


class StateUnwritableError(WhatsNewError):
    def __init__(self, path: Path, reason: str):
        super().__init__(f"can't write {path}: {reason}")
        self.path = path
        self.reason = reason


# ---------------------------------------------------------------------------
# Which install this is, and where its notes are
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Install:
    """An install that keeps an update history: its path, and the version Setup replaced."""

    path: str
    updated_from: Version | None


def install_of(kind: InstallKind, environ: Mapping[str, str]) -> Install | None:
    """The install running, or None for one that never shows "What's new".

    Only the kinds that update themselves do (`updates.Offer.PROMPT`): source installs
    and test builds never show it, and neither does a release whose launcher
    didn't say where it is.
    """
    if kind is InstallKind.WINDOWS_RELEASE:
        folder = environ.get(INSTALL_DIR_ENV)
        if not folder:
            return None
        return Install(folder, _updated_from(Path(folder) / "versions.json"))
    if kind is InstallKind.APPIMAGE:
        appimage = environ.get(updates.APPIMAGE_ENV)
        return Install(appimage, None) if appimage else None
    return None


def _updated_from(versions_json: Path) -> Version | None:
    """versions.json's ``updated_from``; None when Setup wrote none (a fresh install)."""
    try:
        record = json.loads(versions_json.read_text(encoding="utf-8-sig"))
        return Version.parse(record[UPDATED_FROM_KEY])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def metainfo_path(kind: InstallKind, environ: Mapping[str, str], app_dir: Path) -> Path | None:
    """The metainfo file that ships with this install; None if it has none.

    Args:
        app_dir: the app's code folder (``src/bgbg``), for a checkout's ``data/``.
    """
    candidates = []
    if kind in (InstallKind.WINDOWS_RELEASE, InstallKind.WINDOWS_TEST):
        folder = environ.get(INSTALL_DIR_ENV)
        if folder:
            candidates.append(Path(folder) / "share" / "metainfo" / METAINFO_NAME)
    elif kind is InstallKind.APPIMAGE:
        appdir = environ.get(APPDIR_ENV)
        if appdir:
            candidates.append(Path(appdir) / "usr" / "share" / "metainfo" / METAINFO_NAME)
    # A checkout: a source install, or a release kind named for development.
    candidates.append(app_dir.parent.parent / "data" / METAINFO_NAME)
    return next((path for path in candidates if path.is_file()), None)


def running_entry(releases: list[Release], running: Version) -> Release | None:
    """The running version's own entry, for About's "What's New"."""
    for release in releases:
        try:
            if Version.parse(release.version) == running:
                return release
        except BadVersionError:
            continue
    return None


# ---------------------------------------------------------------------------
# What shows
# ---------------------------------------------------------------------------


class Show(enum.Enum):
    """What the launch shows about the update it follows."""

    NOTHING = "nothing"  # a fresh install, a downgrade, or already shown
    DIALOG = "dialog"
    TOAST = "toast"  # no covered version has notes: "Updated to 1.5.0"


@dataclass(frozen=True)
class WhatsNew:
    """What the launch shows, and every entry it covers, newest first.

    Entries with no notes are covered too: the dialog leaves them out and
    says so, as the update dialog does (`releasenotes.with_notes`).
    """

    show: Show
    running: Version
    covered: tuple[Release, ...] = ()

    @property
    def shown(self) -> Shown:
        """The covered entries that have notes, and whether any was left out."""
        return releasenotes.with_notes(list(self.covered))


def decide(
    running: Version,
    updated_from: Version | None,
    highest_run: Version | None,
    releases: list[Release],
) -> WhatsNew:
    """What a launch of ``running`` shows.

    It covers every entry after the last version this install ran, up to the
    running one. That's the higher of Setup's ``updated_from`` and the state's
    ``highest_run``: notes already shown aren't shown again.

    Args:
        updated_from: the version Setup replaced; None off Windows, or on a fresh install.
        highest_run: the highest version this install's path ran; None before its first run.
        releases: the shipped metainfo's entries.
    """
    known = [version for version in (updated_from, highest_run) if version is not None]
    if not known:
        return WhatsNew(Show.NOTHING, running)  # a fresh install
    since = max(known)
    if running <= since:
        return WhatsNew(Show.NOTHING, running)  # a downgrade, a repair, or shown already
    covered = tuple(updates.notes_between(releases, since, running))
    if not releasenotes.with_notes(list(covered)).releases:
        return WhatsNew(Show.TOAST, running, covered)
    return WhatsNew(Show.DIALOG, running, covered)


def title(whats_new: WhatsNew) -> str:
    """The dialog's title, naming every covered version with notes, oldest first.

    "What's New in 1.5.0", "What's New in 1.4.1 & 1.5.0", "What's New in 1.3.0, 1.4.0 & 1.5.0".
    """
    versions = [release.version for release in reversed(whats_new.shown.releases)]
    if len(versions) == 1:
        return f"What's New in {versions[0]}"
    return f"What's New in {', '.join(versions[:-1])} & {versions[-1]}"


# ---------------------------------------------------------------------------
# The install's state, claimed under its lock
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StateFiles:
    """An install's state file, and the file its lock is held on."""

    state: Path
    lock: Path

    @classmethod
    def of(cls, root: Path, install_path: str) -> StateFiles:
        """The files of the install at ``install_path``, under ``root`` (``plat.state_dir()``).

        The path is compared as Windows does, case-insensitively, so a launch
        through another spelling of the same folder finds the same state.
        """
        # As "/" either way: MSYS2's Python, the bundle's own, separates with "/"
        # when MSYSTEM is set (launched from Git Bash) and "\" when it isn't.
        key = PurePath(os.path.normcase(os.path.abspath(install_path))).as_posix()
        name = hashlib.sha256(key.encode("utf-8")).hexdigest()
        folder = root / INSTALLS_DIR
        return cls(folder / f"{name}.json", folder / f"{name}.lock")


@contextmanager
def locked(path: Path, wait: timedelta = LOCK_WAIT) -> Iterator[None]:
    """Hold the OS lock on ``path`` for the block's length.

    The file is created if missing and never removed: the lock is on its
    handle, not on its existence, so a killed holder leaves nothing behind.

    Raises:
        StateBusyError: another process held it for all of ``wait``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as file:
        deadline = time.monotonic() + wait.total_seconds()
        while plat.try_lock_file(file) is Lock.HELD_ELSEWHERE:
            if time.monotonic() >= deadline:
                raise StateBusyError(path, wait)
            time.sleep(_LOCK_RETRY_S)
        try:
            yield
        finally:
            plat.unlock_file(file)


def _read_highest_run(path: Path) -> Version | None:
    """The state's highest version run; None for no file, or one that can't be read."""
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        return Version.parse(state[HIGHEST_RUN_KEY])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _write_state(path: Path, install_path: str, highest_run: Version) -> None:
    """Replace the state file in one step, so a reader never sees half of it."""
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".state.", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump({INSTALL_KEY: install_path, HIGHEST_RUN_KEY: str(highest_run)}, file)
        os.replace(tmp, path)
    except OSError as err:
        if tmp is not None and os.path.exists(tmp):
            os.remove(tmp)
        raise StateUnwritableError(path, str(err)) from err


def claim(
    root: Path,
    install: Install,
    running: Version,
    releases: list[Release],
    wait: timedelta = LOCK_WAIT,
) -> WhatsNew:
    """Decide what this launch shows, and record that ``running`` ran, in one step.

    Call it right before showing what it returns: once it's recorded, no
    other session, and no later launch, shows it again.

    Raises:
        StateBusyError: another session held the lock for all of ``wait``.
        StateUnwritableError: the state couldn't be saved; nothing shows, so
            it can't repeat at every launch.
    """
    files = StateFiles.of(root, install.path)
    with locked(files.lock, wait):
        highest_run = _read_highest_run(files.state)
        whats_new = decide(running, install.updated_from, highest_run, releases)
        if highest_run is None or running > highest_run:
            _write_state(files.state, install.path, running)
    return whats_new


# ---------------------------------------------------------------------------
# The launch's order
# ---------------------------------------------------------------------------

# A launch step: shows its dialog, if any, and calls the function it's given once that closes.
Step = Callable[[Callable[[], None]], None]


class LaunchQueue:
    """The launch's dialogs, one at a time, in the order given.

    The window's order is the AppImage's first-run setup, then "What's new",
    then the update banner. A step that shows nothing calls its ``done`` at
    once, and the next one runs.
    """

    def __init__(self, steps: Sequence[Step]):
        self._steps = list(steps)
        self._next = 0

    def start(self) -> None:
        self._run_next()

    def _run_next(self) -> None:
        if self._next >= len(self._steps):
            return
        index = self._next
        self._next += 1
        self._steps[index](lambda: self._done(index))

    def _done(self, index: int) -> None:
        # Only the running step moves the queue on: a dialog that reports its
        # close twice must not skip the step after it.
        if index == self._next - 1:
            self._run_next()
