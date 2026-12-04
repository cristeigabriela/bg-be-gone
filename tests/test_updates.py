"""Finding out about updates (updates.py): versions, the check, install kinds and the rules.

The check runs against tests/releaseserver.py, a stand-in GitHub on this
machine: no test reaches github.com.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest

import releasenotes
import updates
from releaseserver import ReleaseServer
from updates import (
    Banner,
    Checks,
    Endpoints,
    InstallKind,
    Latest,
    LaunchStep,
    Trigger,
    Updates,
    Variant,
    Version,
)

TESTDATA = Path(__file__).parent / "testdata" / "updates"
HOUR = 60 * 60
DAY = 24 * HOUR
# A fixed "now" for the rules, in seconds since the epoch (2026-12-03).
NOW = 1_796_342_400.0
RUNNING = Version(1, 4, 0)
V150 = Latest("v1.5.0", Version(1, 5, 0))
DIRECTML_SETUP = "bg-be-gone-1.6.0-win64-setup.exe"
DIRECTML_SETUP_BYTES = 180_870_927  # v1.4.0's, as E1b measured it


@pytest.fixture
def release() -> Iterator[ReleaseServer]:
    """A stand-in GitHub whose latest release is v1.6.0, with its metainfo and its Setup's size."""
    server = ReleaseServer(
        "v1.6.0",
        {},
        sizes={DIRECTML_SETUP: DIRECTML_SETUP_BYTES},
        metainfo=(TESTDATA / "metainfo-1.6.0.xml").read_bytes(),
    )
    yield server
    server.close()


def endpoints_of(server: ReleaseServer) -> Endpoints:
    return Endpoints.from_environ({updates.ORIGIN_ENV: server.origin})


def offline() -> Endpoints:
    """An origin nothing answers at: a stand-in, closed before it's asked."""
    server = ReleaseServer("v1.6.0", {})
    closed = endpoints_of(server)
    server.close()
    return closed


# ---------- versions ----------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("1.4.0", Version(1, 4, 0)),
        # A tag, as GitHub names it.
        ("v1.5.0", Version(1, 5, 0)),
        ("v10.0.12", Version(10, 0, 12)),
    ],
    ids=["version", "tag", "many digits"],
)
def test_a_version_or_its_tag_parses(text, expected):
    assert Version.parse(text) == expected


@pytest.mark.parametrize(
    "text",
    ["1.4", "1.4.0-rc1", "latest", "", "vv1.4.0"],
    ids=["two parts", "prerelease", "a word", "empty", "two v's"],
)
def test_anything_else_is_not_a_version(text):
    with pytest.raises(updates.BadVersionError):
        Version.parse(text)


@pytest.mark.parametrize(
    "older, newer",
    [
        ("1.4.0", "1.4.1"),
        # Compared as numbers: as text, "1.10.0" sorts before "1.9.0".
        ("1.9.0", "1.10.0"),
        ("1.99.99", "2.0.0"),
    ],
    ids=["patch", "two-digit minor", "major"],
)
def test_versions_compare_as_numbers(older, newer):
    assert Version.parse(older) < Version.parse(newer)


# ---------- asking GitHub ----------


@pytest.mark.parametrize(
    "location, tag",
    [
        ("https://github.com/cristeigabriela/bg-be-gone/releases/tag/v1.5.0", "v1.5.0"),
        # The stand-in sends a path; it's read against the address asked.
        ("/cristeigabriela/bg-be-gone/releases/tag/v1.5.0", "v1.5.0"),
        ("https://github.com/cristeigabriela/bg-be-gone/releases/tag/v1.5.0/", "v1.5.0"),
        ("https://github.com/cristeigabriela/bg-be-gone/releases/tag/v1%2E5%2E0", "v1.5.0"),
    ],
    ids=["absolute", "relative", "trailing slash", "percent-encoded"],
)
def test_the_redirect_names_the_latest_tag(location, tag):
    asked = "https://github.com/cristeigabriela/bg-be-gone/releases/latest"
    assert updates.tag_from_location(asked, location) == tag


@pytest.mark.parametrize(
    "location",
    [
        # A repo with no release yet redirects to the release list.
        "https://github.com/cristeigabriela/bg-be-gone/releases",
        "https://github.com/cristeigabriela/bg-be-gone/releases/tag/",
        "https://github.com/login",
        None,
    ],
    ids=["release list", "empty tag", "elsewhere", "no location"],
)
def test_a_redirect_to_anything_but_a_tag_is_refused(location):
    with pytest.raises(updates.NoReleaseTagError):
        updates.tag_from_location("https://github.com/x/releases/latest", location)


def test_the_check_reads_the_tag_without_following_the_redirect(release):
    found = updates.fetch_latest(endpoints_of(release))
    assert found == Latest("v1.6.0", Version(1, 6, 0))
    assert release.requests == ["GET /cristeigabriela/bg-be-gone/releases/latest"], (
        "one request: following the redirect would fetch the release page for nothing"
    )


def test_every_request_sends_only_the_app_s_user_agent(release):
    found = updates.fetch_latest(endpoints_of(release))
    updates.details(endpoints_of(release), found, RUNNING, DIRECTML_SETUP)
    assert len(release.headers) == 3, "the latest tag, the metainfo and the size"
    for headers in release.headers:
        assert headers["User-Agent"] == "bg-be-gone", "GitHub learns the app's name, no version"
        ours = set(headers) - {"Host", "User-Agent", "Accept-Encoding", "Connection"}
        assert not ours, f"only HTTP's own headers go with it, not {ours}"


def test_no_release_yet_is_a_failed_check():
    server = ReleaseServer(None, {})
    try:
        with pytest.raises(updates.CheckFailedError):
            updates.fetch_latest(endpoints_of(server))
    finally:
        server.close()


def test_offline_is_a_failed_check_not_a_crash():
    with pytest.raises(updates.CheckFailedError):
        updates.fetch_latest(offline())


def test_the_notes_cover_every_version_after_the_running_one_newest_first(release):
    details = updates.details(
        endpoints_of(release), Latest("v1.6.0", Version(1, 6, 0)), RUNNING, None
    )
    assert details.notes_error is None
    assert [n.version for n in details.notes] == ["1.6.0", "1.5.1", "1.5.0"], (
        "1.4.0 is running, so its notes aren't news; 1.5.0-preview can't be placed"
    )


def test_notes_past_the_latest_release_are_left_out(release):
    releases = updates.release_notes(endpoints_of(release), "v1.6.0")
    notes = updates.notes_between(releases, RUNNING, Version(1, 5, 1))
    assert [n.version for n in notes] == ["1.5.1", "1.5.0"], "the dialog offers 1.5.1, not 1.6.0"


def test_the_size_is_the_install_s_own_asset_s(release):
    found = Latest("v1.6.0", Version(1, 6, 0))
    details = updates.details(endpoints_of(release), found, RUNNING, DIRECTML_SETUP)
    assert details.size == DIRECTML_SETUP_BYTES
    assert f"HEAD /cristeigabriela/bg-be-gone/releases/download/v1.6.0/{DIRECTML_SETUP}" in (
        release.requests
    ), "the size comes from a HEAD: nothing is downloaded"


def test_notes_that_fail_leave_the_size(release):
    release.metainfo = None
    found = Latest("v1.6.0", Version(1, 6, 0))
    details = updates.details(endpoints_of(release), found, RUNNING, DIRECTML_SETUP)
    assert isinstance(details.notes_error, updates.CheckFailedError), "the metainfo was a 404"
    assert details.size == DIRECTML_SETUP_BYTES, "one part failing doesn't take the other"


def test_a_size_that_fails_leaves_the_notes(release):
    found = Latest("v1.6.0", Version(1, 6, 0))
    details = updates.details(endpoints_of(release), found, RUNNING, "bg-be-gone-1.6.0-nothing.exe")
    assert isinstance(details.size_error, updates.CheckFailedError), (
        "that file isn't in the release"
    )
    assert details.size is None and details.notes, "the notes still came"


def test_a_metainfo_too_big_to_be_one_is_refused(release):
    # A real metainfo, padded with whitespace it parses past: only the size refuses it.
    real = (TESTDATA / "metainfo-1.6.0.xml").read_bytes()
    release.metainfo = real + b" " * (updates.METAINFO_MAX_BYTES + 1 - len(real))
    with pytest.raises(releasenotes.MalformedMetainfoError):
        updates.release_notes(endpoints_of(release), "v1.6.0")


# ---------- install kinds ----------


@pytest.mark.parametrize(
    "environ, system, kind",
    [
        # Setup's install, as winlaunch.py says.
        ({"BGBG_INSTALL_KIND": "windows-release"}, "win32", InstallKind.WINDOWS_RELEASE),
        ({"BGBG_INSTALL_KIND": "windows-test"}, "win32", InstallKind.WINDOWS_TEST),
        # The AppImage runtime sets APPIMAGE to the file an update replaces.
        ({"APPIMAGE": "/home/a/Applications/bg-be-gone.AppImage"}, "linux", InstallKind.APPIMAGE),
        # app.py from a checkout, or install.ps1's shortcut.
        ({}, "win32", InstallKind.WINDOWS_SOURCE),
        ({}, "linux", InstallKind.LINUX_SOURCE),
        # A word from a newer launcher: told apart as if unsaid.
        ({"BGBG_INSTALL_KIND": "flatpak"}, "linux", InstallKind.LINUX_SOURCE),
    ],
    ids=["release", "test build", "appimage", "windows checkout", "linux checkout", "unknown word"],
)
def test_the_install_kind(environ, system, kind):
    assert updates.install_kind(environ, system) is kind


def test_a_source_install_runs_its_code_s_version_not_the_one_install_ps1_froze():
    """install.ps1 records the checkout's version once; a `git pull` later moves the code on."""
    frozen = {updates.VERSION_ENV: "1.3.0"}
    version = updates.running_version(InstallKind.WINDOWS_SOURCE, frozen, "1.4.0")
    assert version == Version(1, 4, 0), "the marker compares the code that runs"


@pytest.mark.parametrize(
    "recorded, expected",
    [
        ("1.4.0", Version(1, 4, 0)),
        # No record (a build run by hand): the code it was built from.
        (None, Version(1, 3, 9)),
        ("garbled", Version(1, 3, 9)),
    ],
    ids=["recorded", "no record", "unreadable record"],
)
def test_a_release_runs_the_version_it_recorded(recorded, expected):
    environ = {} if recorded is None else {updates.VERSION_ENV: recorded}
    assert updates.running_version(InstallKind.APPIMAGE, environ, "1.3.9") == expected


@pytest.mark.parametrize(
    "kind, build, name",
    [
        (InstallKind.WINDOWS_RELEASE, Variant.DIRECTML, "bg-be-gone-1.5.0-win64-setup.exe"),
        (InstallKind.WINDOWS_RELEASE, Variant.CUDA, "bg-be-gone-1.5.0-cuda-win64-setup.exe"),
        (InstallKind.APPIMAGE, Variant.DIRECTML, "bg-be-gone-1.5.0-x86_64.AppImage"),
        # Nothing in a release updates a checkout or a test build.
        (InstallKind.WINDOWS_SOURCE, Variant.DIRECTML, None),
        (InstallKind.WINDOWS_TEST, Variant.DIRECTML, None),
    ],
    ids=["directml", "cuda", "appimage", "checkout", "test build"],
)
def test_the_asset_that_updates_this_install(kind, build, name):
    assert updates.asset_name(kind, Version(1, 5, 0), build, "x86_64") == name


def test_a_variant_the_launcher_didn_t_name_is_the_one_for_every_pc():
    assert updates.variant({}) is Variant.DIRECTML


# ---------- when to check ----------


def saved(checked_at: float, latest: Latest | None = V150) -> dict[str, object]:
    """settings.json after a check at ``checked_at`` that found ``latest``."""
    values: dict[str, object] = {
        updates.CHECKED_AT_KEY: checked_at,
        updates.OUTCOME_KEY: "found",
    }
    if latest is not None:
        values[updates.LATEST_KEY] = str(latest.version)
        values[updates.LATEST_TAG_KEY] = latest.tag
    return values


def release_install(settings: Mapping[str, object] | None = None) -> Updates:
    return Updates(InstallKind.WINDOWS_RELEASE, RUNNING, settings or {})


def test_the_first_launch_checks():
    step, _ = release_install().launch(NOW)
    assert step is LaunchStep.CHECK


def test_a_launch_within_the_hour_shows_what_the_last_check_found():
    updater = release_install(saved(NOW - 30 * 60))
    step, change = updater.launch(NOW)
    assert step is LaunchStep.USE_SAVED, (
        "Open with starts a launch per image: GitHub is asked hourly"
    )
    assert updater.marker() == V150, "the marker shows the saved version at once"
    assert change.banner is Banner.SHOWN, "and so does the banner"


@pytest.mark.parametrize(
    "ago_s",
    [HOUR, HOUR + 1, 3 * DAY],
    ids=["exactly an hour", "just over", "days"],
)
def test_a_launch_an_hour_after_the_last_check_checks_again(ago_s):
    step, _ = release_install(saved(NOW - ago_s)).launch(NOW)
    assert step is LaunchStep.CHECK


def test_a_clock_moved_back_doesn_t_stop_checks():
    """The last check is "in the future": waiting for it would stop checks for the jump's length."""
    step, _ = release_install(saved(NOW + 30 * DAY)).launch(NOW)
    assert step is LaunchStep.CHECK


def test_a_saved_check_that_can_t_be_read_means_checking():
    garbled = {updates.CHECKED_AT_KEY: "yesterday", updates.LATEST_KEY: "soon"}
    updater = release_install(garbled)
    step, _ = updater.launch(NOW)
    assert step is LaunchStep.CHECK and updater.marker() is None, "settings.json is hand-editable"


def test_a_check_while_open_shows_the_marker_but_not_the_banner():
    updater = release_install(saved(NOW - 2 * HOUR, latest=None))
    updater.launch(NOW)
    change = updater.found(V150, NOW + DAY, Trigger.WHILE_OPEN)
    assert updater.marker() == V150, "the marker says a version is out"
    assert change.banner is Banner.HIDDEN, "only a launch raises the banner"


def test_a_check_at_launch_that_finds_a_newer_version_raises_the_banner():
    updater = release_install()
    updater.launch(NOW)
    change = updater.found(V150, NOW, Trigger.LAUNCH)
    assert change.banner is Banner.SHOWN
    assert change.writes == saved(NOW), "the next launch within the hour shows it without asking"


def test_the_running_version_is_no_news():
    updater = release_install()
    updater.launch(NOW)
    change = updater.found(Latest("v1.4.0", RUNNING), NOW, Trigger.LAUNCH)
    assert updater.marker() is None and change.banner is Banner.HIDDEN


def test_offline_at_launch_is_silent_and_keeps_what_was_found_before():
    updater = release_install(saved(NOW - 2 * HOUR))
    updater.launch(NOW)
    change = updater.failed(NOW)
    assert change.banner is Banner.HIDDEN, "an offline launch is normal use: nothing pops up"
    assert updater.marker() == V150, "the version found before is still out"
    assert change.writes == {updates.CHECKED_AT_KEY: NOW, updates.OUTCOME_KEY: "failed"}


def test_about_says_when_the_check_failed():
    updater = release_install()
    updater.launch(NOW)
    updater.failed(NOW)
    assert updater.about_line() == "Couldn't check for updates."


def test_about_says_when_it_last_checked():
    updater = release_install()
    updater.launch(NOW)
    updater.found(Latest("v1.4.0", RUNNING), NOW, Trigger.LAUNCH)
    assert updater.about_line().startswith("Up to date. Last checked 2026-12-0"), (
        "the date of the check, in local time"
    )


def test_about_names_the_newer_version_and_the_running_one():
    updater = release_install(saved(NOW - 60))
    updater.launch(NOW)
    assert updater.about_line() == "1.5.0 is available (you have 1.4.0)."


# ---------- the silence ----------


def test_remind_me_hides_the_banner_for_three_days_but_never_the_marker():
    updater = release_install(saved(NOW - 60))
    updater.launch(NOW)
    change = updater.remind_later(NOW)
    assert change.writes == {updates.SILENCED_UNTIL_KEY: NOW + 3 * DAY}

    later = release_install({**saved(NOW + DAY - 60), **change.writes})
    _, at_launch = later.launch(NOW + DAY)
    assert at_launch.banner is Banner.HIDDEN, "a day later, still silenced"
    assert later.marker() == V150, "the marker is never silenced"


def test_the_silence_covers_every_version():
    """v1.2.0, 1.2.1 and 1.2.2 shipped the same day: a silence each one broke would last hours."""
    updater = release_install({updates.SILENCED_UNTIL_KEY: NOW + DAY})
    updater.launch(NOW)
    change = updater.found(Latest("v1.6.0", Version(1, 6, 0)), NOW, Trigger.LAUNCH)
    assert change.banner is Banner.HIDDEN


def test_the_banner_comes_back_after_three_days():
    updater = release_install({**saved(NOW - 60), updates.SILENCED_UNTIL_KEY: NOW - 1})
    _, change = updater.launch(NOW)
    assert change.banner is Banner.SHOWN


def test_a_silence_past_three_days_is_capped_and_saved():
    """Silenced, then the clock moved back a month: the silence would last a month."""
    updater = release_install({updates.SILENCED_UNTIL_KEY: NOW + 30 * DAY})
    _, change = updater.launch(NOW)
    assert change.writes == {updates.SILENCED_UNTIL_KEY: NOW + 3 * DAY}, (
        "capped to 3 days from now, and saved, so the next launch doesn't cap it again"
    )


def test_a_silence_of_exactly_three_days_is_left_alone():
    _, change = release_install({updates.SILENCED_UNTIL_KEY: NOW + 3 * DAY}).launch(NOW)
    assert change.writes == {}, "Remind Me's own time isn't a clock moved back"


def test_not_now_hides_the_banner_for_this_session_only():
    updater = release_install(saved(NOW - 60))
    updater.launch(NOW)
    assert updater.not_now().writes == {}, "nothing saved: the next launch asks again"
    change = updater.found(V150, NOW, Trigger.LAUNCH)
    assert change.banner is Banner.HIDDEN, "not again this session"

    _, next_launch = release_install(saved(NOW - 60)).launch(NOW + 60)
    assert next_launch.banner is Banner.SHOWN


# ---------- marker-only installs ----------


@pytest.mark.parametrize(
    "kind",
    [InstallKind.WINDOWS_SOURCE, InstallKind.LINUX_SOURCE, InstallKind.WINDOWS_TEST],
    ids=["windows checkout", "linux checkout", "test build"],
)
def test_checkouts_and_test_builds_show_the_marker_and_save_nothing(kind):
    updater = Updates(kind, RUNNING, saved(NOW - 60))
    step, _ = updater.launch(NOW)
    assert step is LaunchStep.CHECK, (
        "they check every launch: a release install's record isn't theirs"
    )
    change = updater.found(V150, NOW, Trigger.LAUNCH)
    assert updater.marker() == V150, "the marker shows"
    assert change.banner is Banner.HIDDEN, "no banner: many worktrees would each raise one"
    assert change.writes == {}, "no record: it would throttle the release install beside them"


# ---------- the switch ----------


def test_checks_switched_off_check_nothing_and_show_nothing():
    updater = release_install({**saved(NOW - 60), updates.CHECKS_KEY: "off"})
    step, change = updater.launch(NOW)
    assert step is LaunchStep.NOTHING, "no request goes out"
    assert updater.marker() is None and change.banner is Banner.HIDDEN
    assert updater.about_line() == "Checking for updates is off."


def test_the_switch_is_saved_by_every_install():
    updater = Updates(InstallKind.WINDOWS_SOURCE, RUNNING, {})
    assert updater.set_checks(Checks.OFF).writes == {updates.CHECKS_KEY: "off"}, (
        "it's the user's choice, so even a checkout keeps it"
    )
