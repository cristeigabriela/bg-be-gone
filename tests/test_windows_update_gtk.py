"""A Windows release's Update in the window (updatepanel.py, winupdatepanel.py): the Setup's
download in the footer, Restart to Update, the helper the close starts, and the next launch.

The release comes from a stand-in GitHub (tests/releaseserver.py). The install
is a scratch folder whose runtime names its Setup's AppId; its uninstall
registration is a stand-in, so no test reads the real registry. The helper's
start is recorded, not done: packaging/test-apply-update.ps1 checks the helper.

These need GTK 4, libadwaita and a display; without them they skip. Run them
on a hidden desktop (AGENTS.md, "Checks").
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    gi.require_version("Adw", "1")
except ValueError:
    pytest.skip("GTK 4 or libadwaita is missing", allow_module_level=True)
from gi.repository import Adw, Gdk, Gio, GLib, Gtk  # noqa: E402

if not Gtk.init_check() or Gdk.Display.get_default() is None:
    pytest.skip("no display to build GTK widgets on", allow_module_level=True)
Adw.init()

import gpupanel  # noqa: E402
import menus  # noqa: E402
import plat  # noqa: E402
import releasefile  # noqa: E402
import updatepanel  # noqa: E402
import updates  # noqa: E402
import whatsnew  # noqa: E402
import winupdate  # noqa: E402
import winupdatepanel  # noqa: E402
from releaseserver import Pace, ReleaseServer  # noqa: E402
from test_appimage_update import sums  # noqa: E402
from test_update_panel_gtk import click_response, spin_until  # noqa: E402
from updatepanel import Installing  # noqa: E402
from updates import InstallKind, Version  # noqa: E402
from winupdate import Records, Scope, Stage  # noqa: E402

TESTDATA = Path(__file__).parent / "testdata"
RUNNING = Version(1, 4, 0)
TAG = "v1.6.0"
ASSET = "bg-be-gone-1.6.0-win64-setup.exe"
SETUP = (TESTDATA / "winupdate" / "stand-in-setup.bin").read_bytes()
METAINFO = (TESTDATA / "updates" / "metainfo-1.6.0.xml").read_bytes()
SETUP_ID = "io.github.cristeigabriela.BgBeGone.UpdTest"
HELPER_PID = 4242


@dataclass
class Install:
    """A scratch Windows release: Setup's folder, and its runtime."""

    app_dir: Path

    @property
    def runtime(self) -> Path:
        return self.app_dir / "runtime"

    @property
    def records(self) -> Records:
        return Records.of(Path(plat.state_dir()), str(self.runtime))

    def updates(self) -> list[str]:
        """What's in the shared downloads folder."""
        folder = winupdate.updates_dir(Path(plat.state_dir()))
        return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


class Registry:
    """The uninstall registrations this test lays out, by scope: the folder each names."""

    def __init__(self, named: dict[Scope, Path]):
        self.named = named

    def value(self, scope: Scope, key: str, name: str) -> str | None:
        if not key.endswith(f"\\{SETUP_ID}_is1") or name != winupdate.APP_PATH_VALUE:
            return None
        folder = self.named.get(scope)
        return str(folder) if folder is not None else None


@dataclass
class Started:
    """A helper the close started: its command line, environment and folder."""

    command: list[str]
    environ: dict[str, str]
    cwd: Path

    def argument(self, name: str) -> str:
        return self.command[self.command.index(name) + 1]


class Window:
    """The parts of app.Window an update touches: the main menu and its button, the
    worker banner, the footer's task, settings.json, toasts and Restart."""

    def __init__(
        self,
        server: ReleaseServer,
        install: Install,
        kind: InstallKind,
        environ: dict[str, str],
        running: Version,
    ):
        self.window = Adw.ApplicationWindow()
        self.menu = Gio.Menu()
        self.menu.append("About bg-be-gone", "app.about")
        self.button = menus.menu_button(self.menu, icon_name=updatepanel.MENU_ICON)
        self.worker_banner = Adw.Banner(title="The background process stopped.")
        self.footer = gpupanel.FooterTask()
        self.saved: dict[str, object] = {}
        self.toasts: list[str] = []
        self.restarted: list[Path] = []
        self.opened: list[str] = []  # release pages: the real one opens the browser
        environ = {
            **environ,
            updates.ORIGIN_ENV: server.origin,
            whatsnew.INSTALL_DIR_ENV: str(install.runtime),
        }
        self.panel = updatepanel.UpdatePanel(
            self.window,
            kind,
            running,
            {},
            lambda **values: self.saved.update(values),
            self.toasts.append,
            environ,
        )
        self.panel.attach(
            self.menu, self.button, self.worker_banner, self.footer, self.restarted.append
        )
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        for child in (self.button, self.worker_banner, self.panel.banner, self.footer):
            box.append(child)
        self.window.set_content(box)
        self.window.present()

    def launch(self) -> None:
        self.panel.start()
        spin_until(lambda: self.panel.updates.marker() is not None, "the launch check")

    def update(self) -> None:
        """Update, in the dialog."""
        self.panel.open_dialog()
        dialog = self.panel.dialog
        assert dialog is not None, "the dialog is open"
        click_response(dialog, updatepanel.UPDATE)

    def first_row(self) -> str:
        section = self.menu.get_item_link(0, "section")
        model = section if section is not None else self.menu
        label = model.get_item_attribute_value(0, "label", GLib.VariantType.new("s"))
        assert label is not None
        return label.get_string()

    def downloaded(self) -> None:
        spin_until(
            lambda: self.footer.job is None and self.panel.installing is not Installing.DOWNLOADING,
            "the download",
        )

    def close(self, restart: Path | None = None, worker_pid: int | None = None) -> Path | None:
        """The window's close, as app.Window._shut_down runs it."""
        self.panel.stop()
        gpupanel.stop_jobs(self.footer.stop())
        return self.panel.closing(restart, worker_pid)


@pytest.fixture
def install(tmp_path) -> Install:
    """A per-user release at 1.4.0 that names its Setup's AppId."""
    app_dir = tmp_path / "Programs" / "bg-be-gone-UpdTest"
    (app_dir / "runtime").mkdir(parents=True)
    record = {"app": "1.4.0", "variant": "directml", winupdate.SETUP_ID_KEY: SETUP_ID}
    (app_dir / "runtime" / "versions.json").write_text(json.dumps(record), encoding="utf-8")
    return Install(app_dir)


@pytest.fixture
def started(monkeypatch, install) -> list[Started]:
    """The helpers the close starts, recorded instead of run; the install is this user's."""
    helpers: list[Started] = []

    def start(command, environ, cwd):
        helpers.append(Started(list(command), dict(environ), Path(cwd)))
        return HELPER_PID

    monkeypatch.setattr(winupdate, "start_helper", start)
    registry = Registry({Scope.CURRENT_USER: install.app_dir})
    monkeypatch.setattr(winupdate, "WindowsRegistry", lambda: registry)
    return helpers


def release_of(pace: Pace = Pace.WHOLE, setup: bytes = SETUP) -> ReleaseServer:
    server = ReleaseServer(
        TAG, {ASSET: setup, releasefile.SUMS: sums(**{ASSET: setup})}, paces={ASSET: pace}
    )
    server.metainfo = METAINFO
    return server


@pytest.fixture
def release() -> Iterator[ReleaseServer]:
    server = release_of()
    yield server
    server.close()


@pytest.fixture
def slow() -> Iterator[ReleaseServer]:
    """A Setup slow enough to stop midway: a piece per tick."""
    # About 70 of the server's slow pieces: over a second, so Cancel lands partway.
    server = release_of(Pace.SLOW, SETUP * 1600)
    yield server
    server.close()


@pytest.fixture
def windows(install, started, monkeypatch) -> Iterator[Callable[..., Window]]:
    made: list[Window] = []

    def make(
        server: ReleaseServer,
        kind: InstallKind = InstallKind.WINDOWS_RELEASE,
        environ: dict[str, str] | None = None,
        running: Version = RUNNING,
    ) -> Window:
        made.append(Window(server, install, kind, environ or {}, running))
        # The real one opens the browser.
        monkeypatch.setattr(made[-1].panel, "open_release_page", made[-1].opened.append)
        return made[-1]

    yield make
    for window in made:
        gpupanel.stop_jobs(window.footer.stop())
        window.panel.stop()
        window.window.destroy()


# ---------------------------------------------------------------------------
# Update: the download, then Restart to Update
# ---------------------------------------------------------------------------


def test_update_downloads_the_setup_then_the_banner_offers_restart_to_update(
    release, install, windows
):
    window = windows(release)
    window.launch()
    window.update()
    window.downloaded()
    assert window.panel.installing is Installing.READY
    assert install.updates() == [ASSET], "the checked Setup waits, and nothing else"
    assert install.records.read_pending() is not None, "a later launch knows it's ready"
    assert window.footer.label.get_label() == (
        "✓ bg-be-gone 1.6.0 installs when you close bg-be-gone"
    )
    assert window.footer.label.has_css_class("gpu-good"), "blue, with its check mark"
    banner = window.panel.banner
    assert banner.get_revealed()
    assert banner.get_title() == "bg-be-gone 1.6.0 installs when you close bg-be-gone"
    assert banner.get_button_label() == "Restart to Update"
    assert window.first_row() == "Restart to Update"
    assert window.panel.about_line() == "1.6.0 is downloaded. It installs when bg-be-gone closes."


def test_while_it_downloads_the_footer_shows_how_far_and_the_banner_waits(slow, windows):
    window = windows(slow)
    window.launch()
    assert window.panel.banner.get_revealed()
    window.update()
    spin_until(lambda: "Downloading ·" in window.footer.label.get_label(), "the progress")
    assert window.footer.label.get_label().startswith("bg-be-gone 1.6.0 · Downloading · ")
    assert window.footer.cancel.get_visible()
    assert not window.panel.banner.get_revealed(), "the footer says it; the banner waits"
    window.downloaded()


def test_the_dialog_and_the_footer_give_the_setup_one_size(slow, windows):
    """The dialog said 180.9 MB, in 10^6 bytes, and the footer 172 MB, in 2^20: one file."""
    window = windows(slow)
    window.launch()
    window.panel.open_dialog()
    dialog = window.panel.dialog
    assert dialog is not None, "the dialog is open"
    spin_until(lambda: "download" in dialog.get_body(), "the notes and size loading")
    said = re.search(r"The download is (.+?)\. ", dialog.get_body())
    assert said is not None, dialog.get_body()
    click_response(dialog, updatepanel.UPDATE)

    def total() -> re.Match[str] | None:
        return re.search(r"Downloading · .+? / (.+?)(?: · |$)", window.footer.label.get_label())

    spin_until(total, "the footer's progress")
    counted = total()
    assert counted is not None
    # The slow Setup is 4,352,000 bytes: 4.15 MB of 2^20 bytes.
    assert (said[1], counted[1]) == ("4.2 MB", "4.2 MB"), "one file, one size, in one unit"
    window.downloaded()


def test_cancel_in_the_footer_leaves_nothing_and_offers_the_update_again(slow, install, windows):
    window = windows(slow)
    window.launch()
    window.update()
    spin_until(lambda: "Downloading ·" in window.footer.label.get_label(), "the download")
    window.footer.cancel.emit("clicked")
    window.downloaded()
    assert window.footer.label.get_label() == "Canceled. Nothing changed."
    assert window.panel.installing is Installing.OFFERED
    assert install.updates() == [], "the partial download is gone"
    assert install.records.read_pending() is None
    assert window.panel.banner.get_revealed(), "the update is offered again"


def test_a_setup_that_fails_its_hash_leaves_nothing(install, windows):
    server = ReleaseServer(TAG, {ASSET: SETUP, releasefile.SUMS: sums(**{ASSET: b"another"})})
    server.metainfo = METAINFO
    try:
        window = windows(server)
        window.launch()
        window.update()
        window.downloaded()
    finally:
        server.close()
    assert window.footer.label.get_label().startswith("✗ The update failed: ")
    assert window.panel.installing is Installing.OFFERED
    assert install.updates() == [] and install.records.read_pending() is None


def test_an_install_no_registration_names_opens_the_release_page(release, monkeypatch, windows):
    """Setup couldn't be told its scope: the release page, as before."""
    monkeypatch.setattr(winupdate, "WindowsRegistry", lambda: Registry({}))
    window = windows(release)
    window.launch()
    window.update()
    assert window.opened == [TAG]
    assert window.footer.job is None, "nothing downloads"


def test_a_release_that_names_no_setup_opens_the_release_page(release, install, windows):
    """Its versions.json has no setup_id, so its registration can't be found."""
    (install.runtime / "versions.json").write_text('{"app": "1.4.0"}', encoding="utf-8")
    window = windows(release)
    assert window.panel.windows is None
    window.launch()
    window.update()
    assert window.opened == [TAG]


# ---------------------------------------------------------------------------
# The close
# ---------------------------------------------------------------------------


def test_closing_with_the_update_ready_starts_the_helper_for_this_install(
    release, install, started, windows
):
    window = windows(release)
    window.launch()
    window.update()
    window.downloaded()
    assert window.close(worker_pid=77) is None, "nothing for the app to start itself"
    (helper,) = started
    assert helper.argument("-File") == str(install.runtime / "tools" / "Apply-Update.ps1")
    assert helper.argument("-WaitPid") == f"{os.getpid()},77", "the app, then its worker"
    assert helper.argument("-Scope") == "CurrentUser", "its registration is this user's"
    assert helper.argument("-App") == str(install.app_dir)
    assert helper.argument("-Version") == "1.6.0"
    assert "-Restart" not in helper.command, "a plain close: the next launch is the new version"
    pending = install.records.read_pending()
    assert pending is not None and pending.stage is Stage.APPLYING
    assert pending.helper_pid == HELPER_PID


def test_restart_to_update_closes_the_window_and_the_helper_restarts_the_app(
    release, install, started, windows
):
    window = windows(release)
    window.launch()
    window.update()
    window.downloaded()
    window.panel.banner.emit("button-clicked")
    assert window.restarted == [install.runtime], "through the window's normal close"
    assert window.close(restart=window.restarted[0]) is None
    (helper,) = started
    assert "-Restart" in helper.command, "the helper starts bg-be-gone after Setup"


def test_closing_during_the_download_leaves_nothing_and_starts_no_helper(
    slow, install, started, windows
):
    window = windows(slow)
    window.launch()
    window.update()
    spin_until(lambda: "Downloading ·" in window.footer.label.get_label(), "the download")
    window.close()
    assert started == [], "no Setup waits to be run"
    assert install.records.read_pending() is None
    assert install.updates() == [], "the partial download is gone"


def test_the_restarted_app_gets_no_variable_the_old_launcher_set(
    release, started, windows, monkeypatch
):
    """The new version's launcher sets them afresh, from its own versions.json."""
    monkeypatch.setattr(
        winupdatepanel, "_launcher_added", lambda environ: {"BGBG_VERSION": "1.4.0"}
    )
    window = windows(release, environ={"BGBG_VERSION": "1.4.0", "LOCALAPPDATA": "scratch"})
    window.launch()
    window.update()
    window.downloaded()
    window.close()
    (helper,) = started
    assert "BGBG_VERSION" not in helper.environ
    assert helper.environ["LOCALAPPDATA"] == "scratch", "what the launcher didn't set stays"


# ---------------------------------------------------------------------------
# The next launch
# ---------------------------------------------------------------------------


def test_a_ready_update_is_offered_again_at_the_next_launch(release, install, windows):
    """Closed before the helper could start: the next close installs it."""
    first = windows(release)
    first.launch()
    first.update()
    first.downloaded()
    first.panel.stop()
    later = windows(release)
    later.launch()
    assert later.panel.installing is Installing.READY
    assert later.panel.banner.get_title() == "bg-be-gone 1.6.0 installs when you close bg-be-gone"


def test_a_restart_that_swapped_the_ready_copy_never_installs_it_again(
    release, install, windows, started
):
    first = windows(release)
    first.launch()
    first.update()
    first.downloaded()
    first.close()
    result = {"version": "1.6.0", "exit_code": winupdate.SetupExit.WAITING}
    install.records.result.write_text(json.dumps(result), encoding="utf-8")

    # Setup couldn't rename the runtime, but the launcher could.
    later = windows(release, running=Version(1, 6, 0))
    assert later.panel.installing is Installing.OFFERED, "there is nothing left to restart for"
    assert later.panel.update_failed is None
    later.close()
    assert len(started) == 1, "closing the updated window must not start another helper"


def test_a_failed_update_is_reported_once_at_the_next_launch(release, install, windows):
    first = windows(release)
    first.launch()
    first.update()
    first.downloaded()
    first.close()
    log = install.app_dir / "setup-1.6.0.log"
    log.write_text("setup-runtime: !! The new runtime didn't start\n", encoding="utf-8")
    result = {"version": "1.6.0", "exit_code": 1, "setup_log": str(log), "reason": ""}
    install.records.result.write_text(json.dumps(result), encoding="utf-8")
    later = windows(release)
    failed = later.panel.update_failed
    assert failed is not None
    assert failed.heading == "bg-be-gone 1.6.0 couldn't be installed"
    assert "The new runtime didn't start." in failed.body
    assert "bg-be-gone 1.4.0 still runs" in failed.body and str(log) in failed.body
    assert later.panel.installing is Installing.OFFERED, "its close doesn't run it again"
    assert windows(release).panel.update_failed is None, "once, not at every launch"


@pytest.mark.parametrize(
    "kind",
    [
        # package-windows.ps1 -TestName: the release's Setup would install beside it.
        InstallKind.WINDOWS_TEST,
        # install.ps1 from a checkout: its code moves with git.
        InstallKind.WINDOWS_SOURCE,
        # The AppImage replaces itself whole (appimageupdate.py).
        InstallKind.APPIMAGE,
    ],
    ids=lambda kind: kind.value,
)
def test_only_a_windows_release_updates_through_setup(release, windows, kind):
    assert windows(release, kind).panel.windows is None
