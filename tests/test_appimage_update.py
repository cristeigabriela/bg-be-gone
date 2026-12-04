"""The AppImage updating itself (appimageupdate.py), against a stand-in GitHub (releaseserver.py).

What only Linux can show runs only there, in CI's ubuntu job: renaming over a
running executable, the executable bit, and starting the new AppImage.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import pytest

import appimageupdate
import releasenotes
import updates
import whatsnew
from appimageupdate import Target, Writable
from gpuruntime import Component
from gpusetup import Progress, Step
from releaseserver import Pace, ReleaseServer
from updates import Endpoints, InstallKind, Latest, Variant, Version
from whatsnew import Install, Show

TESTDATA = Path(__file__).parent / "testdata"
HERE = TESTDATA / "appimage-update"
# The locks the runtimes were installed from, and the next release's changed one.
INSTALLED_LOCKS = TESTDATA / "gpu-setup" / "locks"
NEXT_LOCKS = HERE / "locks"
TORCH_LOCK = "linux-torch-rocm-gfx1031.txt"
ORT_LOCK = "linux-ort-rocm-gfx1031.txt"
# Entries 1.6.0 (bullets), 1.5.1 (no notes), 1.5.0 (a paragraph) and 1.4.0.
METAINFO = TESTDATA / "updates" / "metainfo-1.6.0.xml"
HOLDER = TESTDATA / "whatsnew" / "hold_lock.py"
FAKE_APPIMAGE = HERE / "fake-appimage.sh"
# Holds its own file open while it runs, as a mounted AppImage does, under any name.
RUNNING_APPIMAGE = HERE / "running-appimage.py"

LATEST = Latest("v1.6.0", Version(1, 6, 0))
ASSET = "bg-be-gone-1.6.0-x86_64.AppImage"
NAME = "bg-be-gone.AppImage"
OLD = b"the 1.4.0 AppImage"
# A few pieces of releaseserver's slow pace, so a cancel lands mid-download.
NEW = bytes(range(256)) * 1024
WAIT_S = 30.0
# Another update's lock, waited for no longer than it takes to see it's held.
SHORT_WAIT = timedelta(seconds=0.3)
# The OS's own way to end a process at once: SIGKILL, or TerminateProcess on Windows.
KILL = getattr(signal, "SIGKILL", signal.SIGTERM)


def sums(**listed: bytes) -> bytes:
    """A SHA256SUMS file, as sha256sum writes it, for files given as name=bytes."""
    lines = [f"{hashlib.sha256(data).hexdigest()}  {name}" for name, data in listed.items()]
    return ("\n".join(lines) + "\n").encode()


def release_of(
    files: dict[str, bytes], pace: Pace = Pace.WHOLE, paces: dict[str, Pace] | None = None
) -> ReleaseServer:
    raw = {f"{appimageupdate.LOCKS}/{TORCH_LOCK}": (NEXT_LOCKS / TORCH_LOCK).read_bytes()}
    return ReleaseServer(LATEST.tag, files, pace=pace, raw=raw, paces=paces)


@pytest.fixture
def release() -> Iterator[ReleaseServer]:
    """v1.6.0, whose AppImage is NEW and whose SHA256SUMS lists it."""
    server = release_of({ASSET: NEW, appimageupdate.SUMS: sums(**{ASSET: NEW})})
    yield server
    server.close()


@pytest.fixture
def appimage(tmp_path) -> Path:
    """The installed 1.4.0 AppImage, in a folder of its own, as get.sh puts it."""
    folder = tmp_path / "Applications"
    folder.mkdir()
    path = folder / NAME
    path.write_bytes(OLD)
    path.chmod(0o755)
    return path


def update(
    server: ReleaseServer,
    appimage: Path,
    state: Path,
    cancel: threading.Event | None = None,
    reports: list[Progress] | None = None,
    lock_wait: timedelta = appimageupdate.LOCK_WAIT,
) -> None:
    appimageupdate.update(
        Endpoints.from_environ({updates.ORIGIN_ENV: server.origin}),
        Target.of(appimage, LATEST, "x86_64"),
        state,
        (reports if reports is not None else []).append,
        cancel or threading.Event(),
        lock_wait,
    )


def partials(appimage: Path) -> list[str]:
    """What an update left beside the AppImage: partial downloads, or write tests."""
    return sorted(name for name in os.listdir(appimage.parent) if name not in (NAME, "started.env"))


def asked(server: ReleaseServer, name: str) -> bool:
    return any(request.endswith(f"/{name}") for request in server.requests)


# ---------- replacing the AppImage ----------


def test_an_update_puts_the_release_s_appimage_in_place(release, appimage, tmp_path):
    reports: list[Progress] = []
    update(release, appimage, tmp_path / "state", reports=reports)
    assert appimage.read_bytes() == NEW, "the next launch runs the new version"
    assert partials(appimage) == [], "the download was renamed, not copied"
    steps = [report.step for report in reports]
    assert steps[0] is Step.DOWNLOADING and steps[-1] is Step.DONE
    assert Step.CHECKING in steps, "it's checked before it replaces anything"


def test_a_download_that_doesn_t_match_sha256sums_changes_nothing(appimage, tmp_path):
    server = release_of({ASSET: NEW, appimageupdate.SUMS: sums(**{ASSET: b"another file"})})
    try:
        with pytest.raises(appimageupdate.HashMismatchError):
            update(server, appimage, tmp_path / "state")
    finally:
        server.close()
    assert appimage.read_bytes() == OLD, "a file the release doesn't list never replaces it"
    assert partials(appimage) == [], "and the wrong download is removed"


def test_an_appimage_sha256sums_doesn_t_list_is_never_downloaded(appimage, tmp_path):
    other = "bg-be-gone-1.6.0-aarch64.AppImage"
    server = release_of({ASSET: NEW, appimageupdate.SUMS: sums(**{other: NEW})})
    try:
        with pytest.raises(appimageupdate.SumsError):
            update(server, appimage, tmp_path / "state")
    finally:
        server.close()
    assert not asked(server, ASSET), "with nothing to check it against, it isn't fetched"
    assert appimage.read_bytes() == OLD


def test_a_cut_off_download_changes_nothing(appimage, tmp_path):
    server = release_of(
        {ASSET: NEW, appimageupdate.SUMS: sums(**{ASSET: NEW})}, paces={ASSET: Pace.CUT_OFF}
    )
    try:
        with pytest.raises(appimageupdate.CutOffError):
            update(server, appimage, tmp_path / "state")
    finally:
        server.close()
    assert appimage.read_bytes() == OLD, "half an AppImage never takes the real name"
    assert partials(appimage) == [], "and the half is removed"


def test_a_canceled_download_changes_nothing_and_removes_its_partial(appimage, tmp_path):
    server = release_of({ASSET: NEW, appimageupdate.SUMS: sums(**{ASSET: NEW})}, Pace.SLOW)
    cancel = threading.Event()
    reports: list[Progress] = []

    def report(progress: Progress) -> None:
        reports.append(progress)
        cancel.set()  # Cancel, pressed once the first piece is in

    try:
        with pytest.raises(appimageupdate.CanceledError):
            appimageupdate.update(
                Endpoints.from_environ({updates.ORIGIN_ENV: server.origin}),
                Target.of(appimage, LATEST, "x86_64"),
                tmp_path / "state",
                report,
                cancel,
            )
    finally:
        server.close()
    downloaded = [report.done for report in reports if report.step is Step.DOWNLOADING]
    assert downloaded and downloaded[-1] < len(NEW), "it was canceled mid-download"
    assert all(report.step is Step.DOWNLOADING for report in reports), "and checked nothing"
    assert appimage.read_bytes() == OLD
    assert partials(appimage) == [], "the partial download is removed"


def test_a_rename_that_fails_changes_nothing(release, tmp_path):
    folder = tmp_path / "Applications"
    folder.mkdir()
    taken = folder / NAME
    taken.mkdir()  # a folder at the AppImage's name: no file can be renamed over it
    (taken / "kept").write_bytes(OLD)
    with pytest.raises(appimageupdate.ReplaceFailedError):
        update(release, taken, tmp_path / "state")
    assert (taken / "kept").read_bytes() == OLD, "what's at the name stays as it was"
    assert sorted(os.listdir(folder)) == [NAME], "and the checked download is removed"


def test_a_killed_update_s_partial_is_removed_by_the_next(release, appimage, tmp_path):
    left = appimage.parent / f".{NAME}{appimageupdate.NEW_INFIX}deadbeef"
    left.write_bytes(NEW[:100])
    theirs = appimage.parent / ".bg-be-gone.AppImage.backup"
    theirs.write_bytes(OLD)
    update(release, appimage, tmp_path / "state")
    assert not left.exists(), "nothing else writes it, and nothing else would remove it"
    assert theirs.exists(), "a file that isn't an update's partial stays"


def test_a_second_update_of_the_same_appimage_is_refused(release, appimage, tmp_path):
    state = tmp_path / "state"
    lock = appimageupdate.update_lock_path(state, appimage)
    holder = subprocess.Popen(
        [sys.executable, str(HOLDER), str(lock)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "held", "the other window took the lock"
        with pytest.raises(appimageupdate.UpdateBusyError):
            update(release, appimage, state, lock_wait=SHORT_WAIT)
        assert not asked(release, ASSET), "nothing is downloaded while another update runs"
        os.kill(holder.pid, KILL)
        holder.wait(timeout=WAIT_S)
        update(release, appimage, state)  # the OS frees the killed holder's lock
    finally:
        if holder.poll() is None:
            holder.kill()
        holder.wait(timeout=WAIT_S)
    assert appimage.read_bytes() == NEW


@pytest.fixture
def unwritable(tmp_path) -> Iterator[Path]:
    """The installed AppImage, in a folder the user can't make files in."""
    folder = tmp_path / "system-apps"
    folder.mkdir()
    path = folder / NAME
    path.write_bytes(OLD)
    with no_new_files(folder):
        yield path


@contextlib.contextmanager
def no_new_files(folder: Path) -> Iterator[None]:
    """Keep the user from making files in ``folder`` for the block's length."""
    if sys.platform == "win32":
        sid = _user_sid()
        _icacls(folder, "/deny", f"*{sid}:(WD,AD)")  # no new file, no new folder
        try:
            yield
        finally:
            _icacls(folder, "/remove:d", f"*{sid}")
        return
    if os.geteuid() == 0:
        pytest.skip("root writes anywhere")
    folder.chmod(0o555)
    try:
        yield
    finally:
        folder.chmod(0o755)


def _user_sid() -> str:
    line = subprocess.run(
        ["whoami", "/user", "/fo", "csv", "/nh"], capture_output=True, text=True, check=True
    ).stdout
    return line.strip().split(",")[-1].strip('"')


def _icacls(folder: Path, *args: str) -> None:
    subprocess.run(["icacls", str(folder), *args], capture_output=True, check=True)


def test_a_folder_it_can_t_write_is_told_apart(unwritable):
    assert appimageupdate.writable(unwritable.parent) is Writable.NO, (
        "the dialog says so, and Update opens the release page"
    )
    assert partials(unwritable) == [], "the write test leaves nothing behind"


def test_an_update_into_a_folder_it_can_t_write_downloads_nothing(release, unwritable, tmp_path):
    with pytest.raises(appimageupdate.UnwritableFolderError):
        update(release, unwritable, tmp_path / "state")
    assert not asked(release, ASSET), "a download that can't be put anywhere isn't started"
    assert unwritable.read_bytes() == OLD


def test_a_folder_it_can_write_is_told_apart(appimage):
    assert appimageupdate.writable(appimage.parent) is Writable.YES
    assert partials(appimage) == [], "the write test leaves nothing behind"


# ---------- only on Linux ----------

linux_only = pytest.mark.skipif(sys.platform == "win32", reason="an AppImage runs on Linux")


@linux_only
def test_the_new_appimage_keeps_the_old_one_s_mode_and_can_run(release, appimage, tmp_path):
    appimage.chmod(0o750)
    update(release, appimage, tmp_path / "state")
    assert stat.S_IMODE(appimage.stat().st_mode) == 0o750, "the user's own mode, executable"


@linux_only
def test_a_new_appimage_whose_old_one_lost_its_execute_bit_runs(release, appimage, tmp_path):
    appimage.chmod(0o644)
    update(release, appimage, tmp_path / "state")
    assert os.access(appimage, os.X_OK), "the next launch must be able to run it"


@linux_only
def test_an_appimage_replaced_while_it_runs_keeps_running(tmp_path):
    folder = tmp_path / "Applications"
    folder.mkdir()
    appimage = folder / NAME
    old = RUNNING_APPIMAGE.read_bytes()
    appimage.write_bytes(old)
    appimage.chmod(0o755)
    running = subprocess.Popen(
        [str(appimage)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    assert running.stdin is not None and running.stdout is not None
    assert running.stdout.readline().strip() == "running", "the old AppImage started"
    new = FAKE_APPIMAGE.read_bytes()
    server = release_of({ASSET: new, appimageupdate.SUMS: sums(**{ASSET: new})})
    try:
        update(server, appimage, tmp_path / "state")
        assert running.poll() is None, "the running copy keeps running"
        running.stdin.write("which file?\n")
        running.stdin.flush()
        assert running.stdout.readline().strip() == hashlib.sha256(old).hexdigest(), (
            "it still reads its own, old file through the handle it holds"
        )
        assert appimage.read_bytes() == new, "while its name holds the new one"
        rerun = subprocess.Popen([str(appimage)])  # the next launch
        _wait_for(folder / "started.env", "the new AppImage to start")
        rerun.kill()
        rerun.wait(timeout=WAIT_S)
    finally:
        server.close()
        running.kill()
        running.wait(timeout=WAIT_S)


def _wait_for(path: Path, what: str) -> None:
    deadline = time.monotonic() + WAIT_S
    while not (path.exists() and path.read_text(encoding="utf-8").endswith("\n")):
        assert time.monotonic() < deadline, f"{what}: not within {WAIT_S:.0f} s"
        time.sleep(0.05)  # polling another process's file


@linux_only
def test_restart_starts_the_new_appimage_on_its_own_without_the_old_mount_s_paths(
    tmp_path,
):
    assert sys.platform != "win32"
    appimage = tmp_path / NAME
    appimage.write_bytes(FAKE_APPIMAGE.read_bytes())
    appimage.chmod(0o755)
    old_mount = "/tmp/.mount_bg-be-OLD"
    environ = dict(
        os.environ,
        APPDIR=old_mount,
        PYTHONHOME=f"{old_mount}/usr",
        XDG_DATA_DIRS=f"{old_mount}/usr/share:/usr/local/share:/usr/share",
    )
    started = appimageupdate.start(appimage, environ)
    try:
        _wait_for(tmp_path / "started.env", "the new AppImage to start")
        env = (tmp_path / "started.env").read_text(encoding="utf-8")
        assert old_mount not in env, "nothing points into the mount that goes away"
        assert "XDG_DATA_DIRS=/usr/local/share:/usr/share\n" in env
        assert os.getsid(started.pid) != os.getsid(0), (
            "it's in a session of its own, so it outlives the window that started it"
        )
    finally:
        started.kill()
        started.wait(timeout=WAIT_S)


# ---------- what's new after it ----------


def test_an_app_driven_update_shows_what_s_new_once_for_the_versions_it_skipped(
    release, appimage, tmp_path
):
    """The updater records nothing: the version this path last ran is the baseline."""
    state = tmp_path / "state"
    entries = releasenotes.parse(METAINFO.read_bytes())
    install = Install(str(appimage), None)
    assert whatsnew.install_of(InstallKind.APPIMAGE, {updates.APPIMAGE_ENV: str(appimage)}) == (
        install
    ), "known by its path, with nothing recorded"
    assert whatsnew.claim(state, install, Version(1, 4, 0), entries).show is Show.NOTHING

    update(release, appimage, state)  # 1.4.0, running from the AppImage, updates it

    first = whatsnew.claim(state, install, LATEST.version, entries)
    assert first.show is Show.DIALOG
    assert [entry.version for entry in first.shown.releases] == ["1.6.0", "1.5.0"], (
        "every version after 1.4.0 with notes, newest first"
    )
    again = whatsnew.claim(state, install, LATEST.version, entries)
    assert again.show is Show.NOTHING, "shown once"


# ---------- SHA256SUMS ----------


@pytest.mark.parametrize(
    ("line", "listed"),
    [
        # sha256sum's text mode: two spaces.
        pytest.param(f"{'a' * 64}  {ASSET}", {ASSET: "a" * 64}, id="text-mode"),
        # Its binary mode marks the name with "*": the same file.
        pytest.param(f"{'b' * 64} *{ASSET}", {ASSET: "b" * 64}, id="binary-mode"),
        # Hashes compare in lowercase, as sha256sum prints them.
        pytest.param(f"{'C' * 64}  {ASSET}", {ASSET: "c" * 64}, id="uppercase"),
        # Not a sha256: another sum's line, or a stray one.
        pytest.param(f"{'d' * 40}  {ASSET}", {}, id="not-a-sha256"),
        pytest.param("# a comment", {}, id="comment"),
    ],
)
def test_sha256sums_lines_read_as_sha256sum_writes_them(line, listed):
    assert appimageupdate.parse_sums(line + "\n") == listed


def test_a_windows_run_named_an_appimage_asks_for_the_linux_file():
    """platform.machine() says AMD64 on Windows, where uname -m says x86_64."""
    name = updates.asset_name(InstallKind.APPIMAGE, Version(1, 6, 0), Variant.DIRECTML, "AMD64")
    assert name == ASSET


# ---------- the GPU runtimes ----------


def install_runtime(root: Path, component: Component, lock: Path) -> None:
    """A runtime as gpusetup installs it: its site/ and a runtime.json naming its lock."""
    folder = root / component.value
    (folder / "site").mkdir(parents=True)
    info = {
        "component": component.value,
        "lock": lock.name,
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "title": "PyTorch (gfx1031)" if component is Component.TORCH else "GPU ONNX Runtime",
    }
    (folder / "runtime.json").write_text(json.dumps(info), encoding="utf-8")


def test_a_runtime_whose_lock_the_release_changed_is_named_with_its_download(release, tmp_path):
    root = tmp_path / "runtimes"
    install_runtime(root, Component.TORCH, INSTALLED_LOCKS / TORCH_LOCK)
    changed = appimageupdate.runtime_updates(
        Endpoints.from_environ({updates.ORIGIN_ENV: release.origin}), LATEST.tag, str(root)
    )
    assert changed == [appimageupdate.RuntimeUpdate("PyTorch (gfx1031)", 1_717_986_918)], (
        "the size is the new lock's download, as GPU support's Update fetches it"
    )


def test_a_runtime_whose_lock_is_unchanged_is_not_named(tmp_path):
    root = tmp_path / "runtimes"
    install_runtime(root, Component.TORCH, INSTALLED_LOCKS / TORCH_LOCK)
    same = (INSTALLED_LOCKS / TORCH_LOCK).read_bytes()
    server = ReleaseServer(LATEST.tag, {}, raw={f"{appimageupdate.LOCKS}/{TORCH_LOCK}": same})
    try:
        changed = appimageupdate.runtime_updates(
            Endpoints.from_environ({updates.ORIGIN_ENV: server.origin}), LATEST.tag, str(root)
        )
    finally:
        server.close()
    assert changed == [], "it's kept as it is: GPU support stays"


def test_a_runtime_whose_lock_the_release_dropped_is_not_named(release, tmp_path):
    root = tmp_path / "runtimes"
    install_runtime(root, Component.ONNXRUNTIME, INSTALLED_LOCKS / ORT_LOCK)
    changed = appimageupdate.runtime_updates(
        Endpoints.from_environ({updates.ORIGIN_ENV: release.origin}), LATEST.tag, str(root)
    )
    assert changed == [], "with no lock to compare, GPU support says what it offers after"
    assert asked(release, ORT_LOCK), "it was looked for"


def test_no_runtimes_folder_asks_github_nothing(release):
    endpoints = Endpoints.from_environ({updates.ORIGIN_ENV: release.origin})
    assert appimageupdate.runtime_updates(endpoints, LATEST.tag, None) == []
    assert release.requests == []


def test_after_an_update_a_runtime_from_the_older_lock_is_outdated(tmp_path):
    root = tmp_path / "runtimes"
    install_runtime(root, Component.TORCH, INSTALLED_LOCKS / TORCH_LOCK)
    outdated = appimageupdate.outdated_runtimes(str(root), str(NEXT_LOCKS))
    assert outdated == ["PyTorch (gfx1031)"], "the toast points it to GPU support's Update"


def test_a_runtime_from_the_lock_this_release_ships_is_not_outdated(tmp_path):
    root = tmp_path / "runtimes"
    install_runtime(root, Component.TORCH, NEXT_LOCKS / TORCH_LOCK)
    assert appimageupdate.outdated_runtimes(str(root), str(NEXT_LOCKS)) == []


def test_a_runtime_update_waiting_for_the_next_worker_is_not_outdated(tmp_path):
    root = tmp_path / "runtimes"
    install_runtime(root, Component.TORCH, INSTALLED_LOCKS / TORCH_LOCK)
    ready = root / f".{Component.TORCH.value}.ready"
    install_runtime(ready.parent / "staging", Component.TORCH, NEXT_LOCKS / TORCH_LOCK)
    (ready.parent / "staging" / Component.TORCH.value).rename(ready)
    assert appimageupdate.outdated_runtimes(str(root), str(NEXT_LOCKS)) == [], (
        "GPU support updated it already; it goes in place at the next worker's start"
    )


@pytest.mark.parametrize(
    ("titles", "text"),
    [
        pytest.param(
            ["PyTorch (gfx1031)"], "PyTorch (gfx1031) has an update in GPU support.", id="one"
        ),
        pytest.param(
            ["PyTorch (gfx1031)", "GPU ONNX Runtime"],
            "PyTorch (gfx1031) and GPU ONNX Runtime have updates in GPU support.",
            id="two",
        ),
    ],
)
def test_the_toast_names_every_outdated_runtime(titles, text):
    assert appimageupdate.runtimes_toast_text(titles) == text


# ---------- restarting ----------


def test_the_new_appimage_s_environment_drops_what_the_old_mount_added():
    old = "/tmp/.mount_bg-be-OLD"
    environ = {
        "APPDIR": old,
        "PYTHONHOME": f"{old}/usr",
        "XDG_DATA_DIRS": os.pathsep.join([f"{old}/usr/share", "/usr/share"]),
        "HOME": "/home/someone",
        "EMPTY": "",
        # Its own name starts the same, but it's another folder.
        "NEIGHBOR": f"{old}-other/lib",
    }
    assert appimageupdate.restart_environment(environ) == {
        "XDG_DATA_DIRS": "/usr/share",
        "HOME": "/home/someone",
        "EMPTY": "",
        "NEIGHBOR": f"{old}-other/lib",
    }
