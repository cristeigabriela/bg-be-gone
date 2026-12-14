"""Updating a Windows release in place (winupdate.py): the Setup's download and its checks,
the install's scope, the helper's command line, and this install's record across launches.

The downloads come from a stand-in GitHub (tests/releaseserver.py); no test reaches github.com.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

import releasefile
import updates
import winupdate
from releaseserver import Pace, ReleaseServer
from updates import Endpoints, Latest, Variant, Version
from gpusetup import Progress, Step
from releasefile import CanceledError, CutOffError, HashMismatchError, SumsError
from winupdate import (
    After,
    Apply,
    Outcome,
    Pending,
    Records,
    Result,
    Scope,
    ScopeUnknownError,
    Stage,
)

TESTDATA = Path(__file__).parent / "testdata" / "winupdate"
TAG = "v1.6.0"
ASSET = "bg-be-gone-1.6.0-win64-setup.exe"
SETUP_BYTES = (TESTDATA / "stand-in-setup.bin").read_bytes()
SETUP_SHA256 = hashlib.sha256(SETUP_BYTES).hexdigest()
# Many of the server's slow pieces, so a download can be stopped partway.
BIG = SETUP_BYTES * 200
SETUP_ID = "io.github.cristeigabriela.BgBeGone.UpdSetup"
RUNNING = Version(1, 5, 0)
NEWER = Version(1, 6, 0)


def sums_listing(digest: str, name: str = ASSET) -> bytes:
    """A SHA256SUMS as sha256sum writes it: the hash, two spaces, the name."""
    return f"{digest}  {name}\n".encode()


def serve(sums: bytes | None, pace: Pace = Pace.WHOLE, setup: bytes = SETUP_BYTES) -> ReleaseServer:
    files = {ASSET: setup}
    if sums is not None:
        files[releasefile.SUMS] = sums
    return ReleaseServer(TAG, files, paces={ASSET: pace})


@pytest.fixture
def release() -> Iterator[ReleaseServer]:
    """A stand-in release whose SHA256SUMS lists the stand-in Setup's real hash."""
    server = serve(sums_listing(SETUP_SHA256))
    yield server
    server.close()


def fetch(server: ReleaseServer, folder: Path, cancel: threading.Event | None = None):
    reports: list[Progress] = []
    got = winupdate.download_setup(
        Endpoints.from_environ({updates.ORIGIN_ENV: server.origin}),
        TAG,
        ASSET,
        folder,
        reports.append,
        cancel or threading.Event(),
    )
    return got, reports


def asset_gets(server: ReleaseServer) -> list[str]:
    return [r for r in server.requests if r.startswith("GET ") and r.endswith("/" + ASSET)]


def left_in(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


# ---------------------------------------------------------------------------
# Downloading the Setup
# ---------------------------------------------------------------------------


def test_a_setup_that_passes_its_checks_lands_under_its_own_name(release, tmp_path):
    got, reports = fetch(release, tmp_path)
    assert got.path == tmp_path / ASSET and got.sha256 == SETUP_SHA256
    assert got.path.read_bytes() == SETUP_BYTES
    assert left_in(tmp_path) == [ASSET], "the partial file is renamed, so nothing else stays"
    steps = [report.step for report in reports]
    assert steps[-1] is Step.CHECKING, "the hash is checked once it's all in"
    assert Step.DOWNLOADING in steps


def test_a_setup_already_downloaded_and_whole_is_used_without_downloading_again(release, tmp_path):
    fetch(release, tmp_path)
    fetch(release, tmp_path)
    assert len(asset_gets(release)) == 1, "the second Update found the checked Setup in place"


def test_a_setup_already_there_with_another_hash_is_downloaded_again(release, tmp_path):
    (tmp_path / ASSET).write_bytes(b"an older or broken download")
    got, _ = fetch(release, tmp_path)
    assert got.path.read_bytes() == SETUP_BYTES
    assert len(asset_gets(release)) == 1


def test_a_release_whose_sums_dont_list_the_setup_downloads_nothing(tmp_path):
    server = serve((TESTDATA / "SHA256SUMS-without-the-setup").read_bytes())
    try:
        with pytest.raises(SumsError):
            fetch(server, tmp_path)
        assert asset_gets(server) == [], "SHA256SUMS is read first, so nothing downloads"
    finally:
        server.close()
    assert left_in(tmp_path) == []


def test_a_release_without_sums_downloads_nothing(tmp_path):
    server = serve(None)
    try:
        with pytest.raises(SumsError):
            fetch(server, tmp_path)
        assert asset_gets(server) == []
    finally:
        server.close()


def test_a_setup_with_the_wrong_hash_is_removed_and_nothing_takes_its_name(tmp_path):
    server = serve(sums_listing("0" * 64))
    try:
        with pytest.raises(HashMismatchError) as raised:
            fetch(server, tmp_path)
    finally:
        server.close()
    assert raised.value.actual == SETUP_SHA256
    assert left_in(tmp_path) == [], "a Setup that failed its hash must never wait to be run"


def test_a_download_cut_off_short_of_its_announced_size_is_removed(tmp_path):
    server = serve(sums_listing(SETUP_SHA256), pace=Pace.CUT_OFF)
    try:
        with pytest.raises(CutOffError):
            fetch(server, tmp_path)
    finally:
        server.close()
    assert left_in(tmp_path) == []


def test_a_canceled_download_stops_and_leaves_nothing(tmp_path):
    server = serve(sums_listing(hashlib.sha256(BIG).hexdigest()), pace=Pace.SLOW, setup=BIG)
    cancel = threading.Event()
    reports: list[Progress] = []

    def report(progress: Progress) -> None:
        reports.append(progress)
        cancel.set()  # Cancel, as soon as the first bytes are in

    try:
        with pytest.raises(CanceledError):
            winupdate.download_setup(
                Endpoints.from_environ({updates.ORIGIN_ENV: server.origin}),
                TAG,
                ASSET,
                tmp_path,
                report,
                cancel,
            )
    finally:
        server.close()
    assert reports and reports[-1].done < len(BIG), "it stopped partway"
    assert left_in(tmp_path) == []


def test_parts_an_interrupted_download_left_go_at_the_next_one(release, tmp_path):
    stale = tmp_path / f".{ASSET}.part-0badc0de"
    stale.write_bytes(b"half a Setup from a killed app")
    fetch(release, tmp_path)
    assert left_in(tmp_path) == [ASSET]


# ---------------------------------------------------------------------------
# The install's scope
# ---------------------------------------------------------------------------


class StandInRegistry:
    """The uninstall registrations a test lays out: (scope, key): {value name: value}.

    It records every key read, so a test can check none but its own is."""

    def __init__(self, entries: dict[tuple[Scope, str], dict[str, str]]):
        self.entries = entries
        self.read: list[tuple[Scope, str]] = []

    def value(self, scope: Scope, key: str, name: str) -> str | None:
        self.read.append((scope, key))
        return self.entries.get((scope, key), {}).get(name)


OWN_KEY = rf"{winupdate.UNINSTALL_KEY}\{SETUP_ID}_is1"
APP = Path(r"C:\Program Files\bg-be-gone-UpdSetup")


def registered(scope: Scope, folder: str, key: str = OWN_KEY) -> StandInRegistry:
    return StandInRegistry({(scope, key): {winupdate.APP_PATH_VALUE: folder}})


@pytest.mark.parametrize(
    "scope",
    [
        # Registered under HKLM: Setup is passed /ALLUSERS, and Windows asks for UAC.
        Scope.ALL_USERS,
        # Registered under HKCU: /CURRENTUSER.
        Scope.CURRENT_USER,
    ],
    ids=["all-users", "current-user"],
)
def test_the_scope_is_the_one_whose_registration_names_the_install_folder(scope):
    assert winupdate.find_scope(APP, SETUP_ID, registered(scope, str(APP))) is scope


@pytest.mark.parametrize(
    "spelled",
    [
        # Windows' paths ignore case.
        str(APP).upper(),
        # A trailing backslash names the same folder.
        str(APP) + "\\",
    ],
    ids=["other-case", "trailing-backslash"],
)
def test_another_spelling_of_the_same_folder_matches(spelled):
    registry = registered(Scope.ALL_USERS, spelled)
    assert winupdate.find_scope(APP, SETUP_ID, registry) is Scope.ALL_USERS


def test_a_registration_of_another_folder_doesnt_give_its_scope():
    """A second copy installed elsewhere for everyone says nothing about this one."""
    registry = StandInRegistry(
        {
            (Scope.ALL_USERS, OWN_KEY): {winupdate.APP_PATH_VALUE: r"C:\Program Files\other"},
            (Scope.CURRENT_USER, OWN_KEY): {winupdate.APP_PATH_VALUE: str(APP)},
        }
    )
    assert winupdate.find_scope(APP, SETUP_ID, registry) is Scope.CURRENT_USER


def test_an_install_no_registration_names_has_no_scope():
    with pytest.raises(ScopeUnknownError):
        winupdate.find_scope(APP, SETUP_ID, registered(Scope.ALL_USERS, r"D:\elsewhere"))


def test_the_lookup_reads_only_this_installs_own_setup_key():
    """Another app's entry, or the real release's beside a test build, is never read."""
    registry = registered(Scope.CURRENT_USER, str(APP))
    winupdate.find_scope(APP, SETUP_ID, registry)
    assert {key for _, key in registry.read} == {OWN_KEY}


@pytest.mark.parametrize(
    ("scope", "switch", "word"),
    [
        (Scope.ALL_USERS, "/ALLUSERS", "AllUsers"),
        (Scope.CURRENT_USER, "/CURRENTUSER", "CurrentUser"),
    ],
    ids=["all-users", "current-user"],
)
def test_each_scope_names_inno_setups_switch_and_the_helpers_word(scope, switch, word):
    assert (scope.setup_switch, scope.helper_word) == (switch, word)


def test_the_setup_id_comes_from_the_runtimes_versions_json(tmp_path):
    (tmp_path / "versions.json").write_text(
        f'{{"app": "1.5.0", "setup_id": "{SETUP_ID}"}}', encoding="utf-8"
    )
    assert winupdate.setup_id(tmp_path) == SETUP_ID


def test_a_runtime_that_names_no_setup_id_has_none(tmp_path):
    """An install it can't name the registration of opens the release page instead."""
    (tmp_path / "versions.json").write_text('{"app": "1.5.0"}', encoding="utf-8")
    assert winupdate.setup_id(tmp_path) is None


# ---------------------------------------------------------------------------
# The helper's command line
# ---------------------------------------------------------------------------


def an_apply(after: After) -> Apply:
    return Apply(
        setup=Path(r"C:\Users\someone\AppData\Local\bg-be-gone\updates") / ASSET,
        sha256=SETUP_SHA256,
        version=NEWER,
        scope=Scope.ALL_USERS,
        app_dir=APP,
        wait_pids=(4242, 4343),
        setup_log=Path(r"C:\logs\setup-1.6.0.log"),
        result=Path(r"C:\state\abc.update-result.json"),
        after=after,
    )


def argument(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


def test_the_helper_runs_from_the_installed_runtime_with_every_argument():
    runtime = APP / "runtime"
    command = winupdate.helper_command(Path("powershell.exe"), runtime, an_apply(After.CLOSE))
    assert argument(command, "-File") == str(runtime / "tools" / "Apply-Update.ps1")
    assert argument(command, "-Setup") == str(an_apply(After.CLOSE).setup)
    assert argument(command, "-Sha256") == SETUP_SHA256
    assert argument(command, "-Version") == "1.6.0"
    assert argument(command, "-Scope") == "AllUsers"
    assert argument(command, "-App") == str(APP)
    assert argument(command, "-SetupLog") == r"C:\logs\setup-1.6.0.log"
    assert argument(command, "-ResultFile") == r"C:\state\abc.update-result.json"


def test_the_helper_gets_every_process_to_wait_for_as_one_argument():
    """-File hands the script strings, so the ids go comma-separated in one."""
    command = winupdate.helper_command(Path("powershell.exe"), APP, an_apply(After.CLOSE))
    assert argument(command, "-WaitPid") == "4242,4343"


@pytest.mark.parametrize(
    ("after", "restarts"),
    [
        # Closing the window: the next launch is the new version.
        (After.CLOSE, False),
        # Restart to Update: the helper starts bg-be-gone again.
        (After.RESTART, True),
    ],
    ids=["close", "restart"],
)
def test_only_restart_to_update_asks_the_helper_to_start_the_app_again(after, restarts):
    command = winupdate.helper_command(Path("powershell.exe"), APP, an_apply(after))
    assert ("-Restart" in command) is restarts


def test_the_launchers_own_variables_are_dropped_for_the_restarted_app():
    """The launcher keeps a variable already set, so the new version would run as the old."""
    added = {"PATH": r"C:\app\runtime\bin;", "BGBG_VERSION": "1.5.0", "BGBG_INSTALL_KIND": "w"}
    environ = {
        "PATH": r"C:\app\runtime\bin;C:\Windows",
        "BGBG_VERSION": "1.5.0",
        "BGBG_INSTALL_KIND": "w",
        "BGBG_UPDATE_ORIGIN": "http://127.0.0.1:1",
        "LOCALAPPDATA": r"C:\scratch",
    }
    assert winupdate.launcher_free(environ, added) == {
        "PATH": r"C:\Windows",
        "BGBG_UPDATE_ORIGIN": "http://127.0.0.1:1",
        "LOCALAPPDATA": r"C:\scratch",
    }


def test_the_launchers_folder_leaves_path_however_windows_spells_its_name():
    """Windows' variable names ignore case: its own environment block says Path."""
    added = {"PATH": r"C:\app\runtime\bin;"}
    environ = {"Path": r"C:\app\runtime\bin;C:\Windows"}
    assert winupdate.launcher_free(environ, added) == {"Path": r"C:\Windows"}


def test_a_variable_set_before_the_launcher_to_another_value_stays():
    """The launcher kept it, so it wasn't the launcher's: a developer's own setting."""
    environ = {"BGBG_VENV_PYTHON": r"C:\dev\worker\python.exe"}
    added = {"BGBG_VENV_PYTHON": r"C:\app\runtime\worker\python.exe"}
    assert winupdate.launcher_free(environ, added) == environ


# ---------------------------------------------------------------------------
# This install's record, and the helper's result, across launches
# ---------------------------------------------------------------------------


@pytest.fixture
def records(tmp_path) -> Records:
    return Records.of(tmp_path / "state", r"C:\Program Files\bg-be-gone\runtime")


def a_pending(tmp_path: Path, stage: Stage = Stage.READY) -> Pending:
    setup = tmp_path / "updates" / ASSET
    setup.parent.mkdir(parents=True, exist_ok=True)
    setup.write_bytes(SETUP_BYTES)
    return Pending(NEWER, TAG, setup, SETUP_SHA256, stage)


def write_result(records: Records, exit_code: int, version: str = "1.6.0", reason: str = ""):
    """What Apply-Update.ps1 writes: UTF-8, as its WriteAllText does."""
    records.result.parent.mkdir(parents=True, exist_ok=True)
    log = str(TESTDATA / "setup-runtime-failed.log").replace("\\", "\\\\")
    records.result.write_text(
        f'{{"version": "{version}", "exit_code": {exit_code}, "setup_log": "{log}", '
        f'"reason": "{reason}"}}',
        encoding="utf-8",
    )


def test_a_ready_update_is_still_ready_at_the_next_launch(records, tmp_path):
    """Closed without the helper (it couldn't start), or the app crashed: the next close runs it."""
    records.write_pending(a_pending(tmp_path))
    launch = winupdate.at_launch(records, RUNNING)
    assert launch.stage is Stage.READY and launch.pending == a_pending(tmp_path)


def test_an_installed_update_removes_its_setup_and_its_record(records, tmp_path):
    pending = a_pending(tmp_path, Stage.APPLYING)
    records.write_pending(pending)
    write_result(records, winupdate.SetupExit.INSTALLED)
    launch = winupdate.at_launch(records, RUNNING)
    assert launch.stage is Stage.OFFERED and launch.installed == NEWER
    assert not pending.setup.exists(), "an installed Setup is removed"
    assert not records.pending.exists() and not records.result.exists()


@pytest.mark.parametrize(
    "running",
    [
        # The launcher put in the copy that Setup left ready.
        pytest.param(NEWER, id="launcher-finished-swap"),
        # A newer manual install must never run an older Setup on close.
        pytest.param(Version(1, 6, 1), id="manual-upgrade"),
    ],
)
def test_a_finished_update_does_not_offer_restart_again(records, tmp_path, running):
    pending = a_pending(tmp_path, Stage.APPLYING)
    records.write_pending(pending)
    write_result(records, winupdate.SetupExit.WAITING)
    launch = winupdate.at_launch(records, running)
    assert launch.stage is Stage.OFFERED and launch.pending is None
    assert launch.installed == running, "the running version takes precedence over the old result"
    assert not records.pending.exists() and not records.result.exists()
    assert not pending.setup.exists(), "the next close has no older installer to run"


def test_an_update_waiting_on_the_reopened_app_stays_ready_for_the_next_close(records, tmp_path):
    """Setup exited 10: the probed copy waits, and the next close runs the helper again."""
    pending = a_pending(tmp_path, Stage.APPLYING)
    records.write_pending(pending)
    write_result(records, winupdate.SetupExit.WAITING)
    launch = winupdate.at_launch(records, RUNNING)
    assert launch.stage is Stage.READY and launch.failed is None
    assert records.read_pending() == a_pending(tmp_path, Stage.READY)
    assert pending.setup.exists(), "the next close runs the same Setup"
    assert not records.result.exists(), "a result is read once"


@pytest.mark.parametrize(
    ("exit_code", "reason"),
    [
        # Setup's own failure: the probe, the swap, anything after it started.
        (1, ""),
        # Inno Setup's PrepareToInstall refusal: the scope or folder didn't match.
        (winupdate.SetupExit.PREPARE_REFUSED, ""),
        # The helper's own: Setup never ran (here, its hash changed).
        (-1, "the downloaded Setup changed since its check"),
    ],
    ids=["setup-failed", "prepare-refused", "helper-failed"],
)
def test_a_failed_update_is_reported_once_and_isnt_run_again(records, tmp_path, exit_code, reason):
    pending = a_pending(tmp_path, Stage.APPLYING)
    records.write_pending(pending)
    write_result(records, exit_code, reason=reason)
    launch = winupdate.at_launch(records, RUNNING)
    assert launch.failed is not None and launch.failed.outcome is Outcome.FAILED
    assert launch.stage is Stage.OFFERED, "a close mustn't run a Setup that just failed again"
    assert pending.setup.exists(), "kept for Update to try again, until a newer one replaces it"
    again = winupdate.at_launch(records, RUNNING)
    assert again.failed is None, "the failure is reported at one launch, not at every one"
    assert again.stage is Stage.OFFERED, "nor does a later launch's close run that Setup again"


def test_another_updates_result_doesnt_settle_this_one(records, tmp_path):
    """A result for 1.5.9, from before a newer Update started over, says nothing of 1.6.0."""
    records.write_pending(a_pending(tmp_path))
    write_result(records, winupdate.SetupExit.INSTALLED, version="1.5.9")
    launch = winupdate.at_launch(records, RUNNING)
    assert launch.stage is Stage.READY and launch.installed is None


def test_one_installs_result_never_shows_in_another_install(tmp_path):
    """This user's release and an isolated build share the data folder, not their records."""
    state = tmp_path / "state"
    release = Records.of(state, r"C:\Users\someone\AppData\Local\Programs\bg-be-gone\runtime")
    isolated = Records.of(state, r"C:\scratch\bg-be-gone-UpdSetup\runtime")
    isolated.write_pending(a_pending(tmp_path, Stage.APPLYING))
    write_result(isolated, 1)
    assert winupdate.at_launch(release, RUNNING) == winupdate.Launch(Stage.OFFERED, None)
    assert winupdate.at_launch(isolated, RUNNING).failed is not None


def test_a_record_that_cant_be_read_is_no_update(records):
    records.pending.parent.mkdir(parents=True, exist_ok=True)
    records.pending.write_text("{ not json", encoding="utf-8")
    assert winupdate.at_launch(records, RUNNING).stage is Stage.OFFERED


@pytest.mark.parametrize(
    ("log", "reason"),
    [
        # The /APPUPDATE check refused, as Inno Setup logs PrepareToInstall's answer.
        (
            "setup-prepare-refused.log",
            r"This update is for the bg-be-gone in C:\Program Files\bg-be-gone, installed "
            "for this user, but its registration for this user names no folder. "
            "Nothing was changed.",
        ),
        # setup-runtime.ps1's own "!! <why>", through bgbegone.iss.
        (
            "setup-runtime-failed.log",
            "The new runtime didn't start, so the installed one stays: The worker in "
            r"C:\bg-be-gone\runtime.new-52415E1B\worker exited before it sent ready",
        ),
        # A log that says no reason: the dialog names the log instead.
        ("setup-installed.log", ""),
    ],
    ids=["prepare-refused", "runtime-failed", "no-reason"],
)
def test_setups_log_gives_the_reason_a_failure_reports(log, reason):
    # A missing log reads as "no reason" too, so the fixture must be there to test anything.
    assert (TESTDATA / log).is_file(), f"{log} is missing from the checkout (see .gitignore)"
    assert winupdate.setup_log_reason(TESTDATA / log) == reason


def test_a_result_written_by_powershell_with_a_bom_reads(records):
    """Windows PowerShell's Set-Content writes a BOM; the helper's writer doesn't. Either reads."""
    records.result.parent.mkdir(parents=True, exist_ok=True)
    records.result.write_bytes(b'\xef\xbb\xbf{"version": "1.6.0", "exit_code": 10, "reason": ""}')
    result = winupdate.read_result(records.result)
    assert result == Result(NEWER, 10, None, "")


def test_the_setup_is_this_installs_variants_real_asset():
    latest = Latest(TAG, NEWER)
    assert winupdate.target(latest, Variant.DIRECTML) == ASSET
    assert winupdate.target(latest, Variant.CUDA) == "bg-be-gone-1.6.0-cuda-win64-setup.exe"
