"""The "What's new" dialog's rules (whatsnew.py): which versions, once per update, and the lock."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import pytest

import releasenotes
import whatsnew
from releasenotes import Omitted, Release
from updates import InstallKind, Version
from whatsnew import (
    Install,
    LaunchQueue,
    Show,
    StateBusyError,
    StateUnwritableError,
    WhatsNew,
)

TESTDATA = Path(__file__).parent / "testdata"
# Entries 1.6.0 (bullets), 1.5.1 (no description), 1.5.0 (a paragraph) and 1.4.0.
METAINFO = TESTDATA / "updates" / "metainfo-1.6.0.xml"
HOLDER = TESTDATA / "whatsnew" / "hold_lock.py"
STATE_FILE = TESTDATA / "whatsnew" / "state_file.py"
APPIMAGE = "/home/someone/Applications/bg-be-gone.AppImage"
# The OS's own way to end a process at once: SIGKILL, or TerminateProcess on Windows.
KILL = getattr(signal, "SIGKILL", signal.SIGTERM)
SHORT_WAIT = timedelta(seconds=0.3)


def v(text: str) -> Version:
    return Version.parse(text)


@pytest.fixture
def releases() -> list[Release]:
    return releasenotes.parse(METAINFO.read_bytes())


def versions(result: whatsnew.WhatsNew) -> list[str]:
    return [release.version for release in result.shown.releases]


# ---------- which versions ----------


def test_a_fresh_install_shows_nothing(releases):
    result = whatsnew.decide(v("1.6.0"), None, None, releases)
    assert result.show is Show.NOTHING, "nothing ran here before, so nothing was updated"


def test_a_windows_upgrade_covers_every_version_after_the_one_setup_replaced(releases):
    result = whatsnew.decide(v("1.5.0"), v("1.4.0"), None, releases)
    assert result.show is Show.DIALOG
    assert versions(result) == ["1.5.0"], "1.4.0 was installed already; 1.5.0 is new"


def test_an_appimage_replaced_by_hand_covers_every_version_since_the_highest_it_ran(releases):
    result = whatsnew.decide(v("1.6.0"), None, v("1.4.0"), releases)
    assert result.show is Show.DIALOG
    assert versions(result) == ["1.6.0", "1.5.0"], "newest first, 1.5.1 left out: it has no notes"


@pytest.mark.parametrize(
    ("updated_from", "highest_run"),
    [
        # Setup put 1.5.0 over 1.6.0.
        pytest.param(v("1.6.0"), None, id="setup-replaced-a-newer-one"),
        # An older AppImage put over a newer one.
        pytest.param(None, v("1.6.0"), id="this-path-ran-a-newer-one"),
    ],
)
def test_a_downgrade_shows_nothing(releases, updated_from, highest_run):
    result = whatsnew.decide(v("1.5.0"), updated_from, highest_run, releases)
    assert result.show is Show.NOTHING, "a downgrade has nothing new to tell"


def test_a_repair_of_the_same_version_shows_nothing(releases):
    result = whatsnew.decide(v("1.5.0"), v("1.5.0"), None, releases)
    assert result.show is Show.NOTHING, "Setup replaced 1.5.0 with 1.5.0: nothing is new"


def test_versions_shown_already_are_not_shown_again(releases):
    # Setup's record says 1.4.0, but this path ran 1.5.0 since, and showed its notes then.
    result = whatsnew.decide(v("1.6.0"), v("1.4.0"), v("1.5.0"), releases)
    assert versions(result) == ["1.6.0"], "the higher of the two records is where it starts"


def test_some_versions_without_notes_are_left_out_and_said_so(releases):
    result = whatsnew.decide(v("1.6.0"), v("1.5.0"), None, releases)
    assert versions(result) == ["1.6.0"]
    assert result.shown.omitted is Omitted.SOME, (
        "1.5.1 has no notes, so the dialog says some are missing"
    )


def test_every_version_with_notes_leaves_nothing_out(releases):
    result = whatsnew.decide(v("1.5.0"), v("1.4.0"), None, releases)
    assert result.shown.omitted is Omitted.NONE


def test_no_version_with_notes_shows_a_toast_instead(releases):
    result = whatsnew.decide(v("1.5.1"), v("1.5.0"), None, releases)
    assert result.show is Show.TOAST, "an empty dialog says nothing: a toast names the version"
    assert result.running == v("1.5.1")


def test_no_metainfo_shows_a_toast_instead():
    result = whatsnew.decide(v("1.5.0"), v("1.4.0"), None, [])
    assert result.show is Show.TOAST, "an install without its notes still says it was updated"


@pytest.mark.parametrize(
    "kind",
    [
        pytest.param(InstallKind.WINDOWS_SOURCE, id="windows-source"),
        pytest.param(InstallKind.LINUX_SOURCE, id="linux-source"),
        # Its own AppId: the release installs beside it, so it never updates.
        pytest.param(InstallKind.WINDOWS_TEST, id="windows-test-build"),
    ],
)
def test_source_installs_and_test_builds_never_keep_an_update_history(tmp_path, kind):
    environ = {whatsnew.INSTALL_DIR_ENV: str(tmp_path), "APPIMAGE": APPIMAGE}
    assert whatsnew.install_of(kind, environ) is None, "they show nothing and record nothing"


def test_a_windows_release_reads_the_version_setup_replaced(tmp_path):
    shutil.copy(TESTDATA / "whatsnew" / "versions-upgraded.json", tmp_path / "versions.json")
    install = whatsnew.install_of(
        InstallKind.WINDOWS_RELEASE, {whatsnew.INSTALL_DIR_ENV: str(tmp_path)}
    )
    assert install == Install(str(tmp_path), v("1.4.0"))


def test_a_fresh_windows_install_has_no_version_setup_replaced(tmp_path):
    shutil.copy(TESTDATA / "whatsnew" / "versions-fresh.json", tmp_path / "versions.json")
    install = whatsnew.install_of(
        InstallKind.WINDOWS_RELEASE, {whatsnew.INSTALL_DIR_ENV: str(tmp_path)}
    )
    assert install == Install(str(tmp_path), None)


def test_a_windows_release_whose_launcher_named_no_folder_keeps_no_history():
    assert whatsnew.install_of(InstallKind.WINDOWS_RELEASE, {}) is None, (
        "without its folder there's no state to key, so it shows nothing rather than guess"
    )


def test_an_appimage_is_known_by_its_own_path():
    install = whatsnew.install_of(InstallKind.APPIMAGE, {"APPIMAGE": APPIMAGE})
    assert install == Install(APPIMAGE, None)


# ---------- the title ----------


def entries(*names: str) -> tuple[Release, ...]:
    return tuple(Release(name, None, (releasenotes.Paragraph("x"),)) for name in names)


@pytest.mark.parametrize(
    ("notes", "expected"),
    [
        pytest.param(entries("1.5.0"), "What's New in 1.5.0", id="one"),
        pytest.param(entries("1.5.0", "1.4.1"), "What's New in 1.4.1 & 1.5.0", id="two"),
        pytest.param(
            entries("1.5.0", "1.4.1", "1.4.0"), "What's New in 1.4.0, 1.4.1 & 1.5.0", id="three"
        ),
    ],
)
def test_the_title_names_every_version_oldest_first(notes, expected):
    assert whatsnew.title(WhatsNew(Show.DIALOG, Version(1, 5, 0), notes)) == expected


# ---------- once per update: the claim ----------


@pytest.fixture
def install() -> Install:
    return Install(APPIMAGE, None)


def test_the_first_claim_after_an_update_shows_it_and_the_next_does_not(tmp_path, releases):
    upgraded = Install(APPIMAGE, v("1.4.0"))
    first = whatsnew.claim(tmp_path, upgraded, v("1.6.0"), releases)
    second = whatsnew.claim(tmp_path, upgraded, v("1.6.0"), releases)
    assert first.show is Show.DIALOG
    assert second.show is Show.NOTHING, "the first claim recorded 1.6.0, so it shows once"


def test_a_fresh_install_records_its_version_for_the_next_update(tmp_path, install, releases):
    assert whatsnew.claim(tmp_path, install, v("1.4.0"), releases).show is Show.NOTHING
    later = whatsnew.claim(tmp_path, install, v("1.6.0"), releases)
    assert versions(later) == ["1.6.0", "1.5.0"], (
        "1.4.0 ran here, so the update covers what came after"
    )


def test_a_downgrade_keeps_the_highest_version_run(tmp_path, install, releases):
    whatsnew.claim(tmp_path, install, v("1.6.0"), releases)
    whatsnew.claim(tmp_path, install, v("1.5.0"), releases)
    back = whatsnew.claim(tmp_path, install, v("1.6.0"), releases)
    assert back.show is Show.NOTHING, "1.6.0's notes were shown before the downgrade"


def test_each_install_path_keeps_its_own_history(tmp_path, releases):
    whatsnew.claim(tmp_path, Install("/a/bg-be-gone.AppImage", None), v("1.4.0"), releases)
    other = whatsnew.claim(tmp_path, Install("/b/bg-be-gone.AppImage", None), v("1.6.0"), releases)
    assert other.show is Show.NOTHING, "the second path never ran 1.4.0: it's a fresh install"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows paths ignore case")
def test_two_spellings_of_one_windows_folder_share_one_history(tmp_path):
    upper = whatsnew.StateFiles.of(tmp_path, r"C:\Programs\BG-BE-GONE\runtime")
    lower = whatsnew.StateFiles.of(tmp_path, r"c:\programs\bg-be-gone\runtime")
    assert upper == lower, "Windows opens both as the same folder"


@pytest.mark.skipif(sys.platform != "win32", reason="MSYSTEM only changes MSYS2's Python")
def test_a_launch_from_an_msys2_shell_shares_the_history_of_one_from_the_start_menu(tmp_path):
    """MSYS2's Python, the bundle's own, makes "/" its separator when MSYSTEM is set,
    as Git Bash and MSYS2 shells set it; a Start menu launch has none."""
    install = r"C:\Users\someone\AppData\Local\Programs\bg-be-gone"
    shell = dict(os.environ, MSYSTEM="MINGW64")
    start_menu = {name: value for name, value in os.environ.items() if name != "MSYSTEM"}
    named = [
        subprocess.run(
            [sys.executable, str(STATE_FILE), str(tmp_path), install],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        for env in (shell, start_menu)
    ]
    assert named[0] == named[1], "one install, one history, however it was launched"


def test_a_state_that_cant_be_saved_shows_nothing(tmp_path, releases):
    upgraded = Install(APPIMAGE, v("1.4.0"))
    files = whatsnew.StateFiles.of(tmp_path, APPIMAGE)
    files.state.mkdir(parents=True)  # a folder where the file goes: replacing it fails
    with pytest.raises(StateUnwritableError):
        whatsnew.claim(tmp_path, upgraded, v("1.6.0"), releases)


def test_an_unreadable_state_counts_as_none(tmp_path, install, releases):
    files = whatsnew.StateFiles.of(tmp_path, APPIMAGE)
    files.state.parent.mkdir(parents=True)
    shutil.copy(TESTDATA / "updates" / "not-metainfo.html", files.state)
    result = whatsnew.claim(tmp_path, install, v("1.6.0"), releases)
    assert result.show is Show.NOTHING, "a damaged record can't say what ran, so it's a fresh start"
    again = whatsnew.claim(tmp_path, install, v("1.6.0"), releases)
    assert again.show is Show.NOTHING, "and the claim wrote a good one"


# ---------- the lock ----------


@pytest.fixture
def holder(tmp_path) -> Iterator[tuple[subprocess.Popen[str], Path]]:
    """Another session holding the install's lock, until the test kills it."""
    lock = whatsnew.StateFiles.of(tmp_path, APPIMAGE).lock
    process = subprocess.Popen(
        [sys.executable, str(HOLDER), str(lock)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None
    assert process.stdout.readline().strip() == "held", "the holder took the lock"
    yield process, lock
    if process.poll() is None:
        process.kill()
    process.wait(timeout=30)


def test_a_claim_waits_for_another_session_holding_the_lock(tmp_path, holder, install, releases):
    with pytest.raises(StateBusyError):
        whatsnew.claim(tmp_path, install, v("1.6.0"), releases, wait=SHORT_WAIT)
    assert not whatsnew.StateFiles.of(tmp_path, APPIMAGE).state.exists(), (
        "nothing is read or written without the lock"
    )


def test_a_session_killed_holding_the_lock_leaves_it_for_the_next_launch(
    tmp_path, holder, install, releases
):
    process, lock = holder
    os.kill(process.pid, KILL)
    process.wait(timeout=30)
    assert lock.exists(), "the lock file stays; only its lock went with the process"
    result = whatsnew.claim(tmp_path, install, v("1.4.0"), releases)
    assert result.show is Show.NOTHING, "the next launch took the lock and claimed"


# ---------- where the notes are ----------


def place(path: Path) -> Path:
    path.parent.mkdir(parents=True)
    shutil.copy(METAINFO, path)
    return path


def test_a_windows_bundle_reads_the_metainfo_it_carries(tmp_path):
    bundle = tmp_path / "runtime"
    shipped = place(bundle / "share" / "metainfo" / whatsnew.METAINFO_NAME)
    environ = {whatsnew.INSTALL_DIR_ENV: str(bundle)}
    found = whatsnew.metainfo_path(
        InstallKind.WINDOWS_RELEASE, environ, bundle / "app" / "src" / "bgbg"
    )
    assert found == shipped


def test_an_appimage_reads_the_metainfo_in_its_image(tmp_path):
    appdir = tmp_path / "AppDir"
    shipped = place(appdir / "usr" / "share" / "metainfo" / whatsnew.METAINFO_NAME)
    code = appdir / "usr" / "lib" / "bg-be-gone" / "src" / "bgbg"
    found = whatsnew.metainfo_path(InstallKind.APPIMAGE, {whatsnew.APPDIR_ENV: str(appdir)}, code)
    assert found == shipped


def test_a_checkout_reads_the_metainfo_in_its_data_folder(tmp_path):
    shipped = place(tmp_path / "data" / whatsnew.METAINFO_NAME)
    found = whatsnew.metainfo_path(InstallKind.LINUX_SOURCE, {}, tmp_path / "src" / "bgbg")
    assert found == shipped


def test_an_install_without_its_metainfo_has_none(tmp_path):
    environ = {whatsnew.INSTALL_DIR_ENV: str(tmp_path)}
    found = whatsnew.metainfo_path(
        InstallKind.WINDOWS_RELEASE, environ, tmp_path / "app" / "src" / "bgbg"
    )
    assert found is None


def test_about_shows_the_running_version_s_own_entry(releases):
    entry = whatsnew.running_entry(releases, v("1.5.0"))
    assert entry is not None and entry.version == "1.5.0"


# ---------- the launch's order ----------


def test_the_launch_runs_its_steps_in_order_each_after_the_last_closes():
    ran: list[str] = []
    closes: dict[str, object] = {}

    def step(name: str):
        def run(done):
            ran.append(name)
            closes[name] = done

        return run

    queue = LaunchQueue([step("first-run"), step("whats-new"), step("banner")])
    queue.start()
    assert ran == ["first-run"], "What's new waits for the first-run setup"
    closes["first-run"]()  # type: ignore[operator]
    assert ran == ["first-run", "whats-new"]
    closes["whats-new"]()  # type: ignore[operator]
    assert ran == ["first-run", "whats-new", "banner"]


def test_a_step_with_nothing_to_show_lets_the_next_run_at_once():
    ran: list[str] = []
    queue = LaunchQueue([lambda done: done(), lambda done: ran.append("banner")])
    queue.start()
    assert ran == ["banner"], "no first-run dialog: the banner isn't held for it"


def test_a_dialog_reporting_its_close_twice_doesn_t_skip_a_step():
    ran: list[str] = []
    first_done: list = []
    queue = LaunchQueue(
        [
            lambda done: first_done.append(done),
            lambda done: ran.append("whats-new"),
            lambda done: ran.append("banner"),
        ]
    )
    queue.start()
    first_done[0]()
    first_done[0]()
    assert ran == ["whats-new"], (
        "the banner waits for What's new, however often the first step ends"
    )
