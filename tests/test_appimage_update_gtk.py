"""An AppImage's Update in the window (updatepanel.py): the dialog's GPU line, the download
in the footer with Cancel, Restart, and the release page where it can't update itself.

The window's close, which Restart goes through, runs on a small stand-in around
app.Window's own handlers, since building the app's window starts a worker.

These need GTK 4, libadwaita and a display; without them they skip. Run them
on a hidden desktop (AGENTS.md, "Checks").
"""

from __future__ import annotations

import enum
from collections.abc import Callable, Iterator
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

import app  # noqa: E402
import appimageupdate  # noqa: E402
import gpubackend  # noqa: E402
import gpupanel  # noqa: E402
import gpuruntime  # noqa: E402
import menus  # noqa: E402
import updatepanel  # noqa: E402
import updates  # noqa: E402
import whatsnew  # noqa: E402
from gpuruntime import Component  # noqa: E402
from releaseserver import Pace, ReleaseServer  # noqa: E402
from test_appimage_update import (  # noqa: E402
    ASSET,
    INSTALLED_LOCKS,
    NAME,
    NEXT_LOCKS,
    NEW,
    OLD,
    TORCH_LOCK,
    install_runtime,
    no_new_files,
    partials,
    release_of,
    sums,
)
from test_update_panel_gtk import spin_until  # noqa: E402
from updatepanel import Installing  # noqa: E402
from updates import InstallKind, Version  # noqa: E402

TESTDATA = Path(__file__).parent / "testdata"
RUNNING = Version(1, 4, 0)
METAINFO = (TESTDATA / "updates" / "metainfo-1.6.0.xml").read_bytes()
# Long enough at releaseserver's slow pace (about 1.3 s) for the footer to redraw it.
BIG = NEW * 16


class Window:
    """The parts of app.Window an update touches: the main menu and its button, the
    worker banner, the footer's task, settings.json, toasts and Restart."""

    def __init__(self, server: ReleaseServer, appimage: Path, kind: InstallKind, runtimes: Path):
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
            updates.ORIGIN_ENV: server.origin,
            updates.APPIMAGE_ENV: str(appimage),
            gpuruntime.ROOT_ENV: str(runtimes),
        }
        self.panel = updatepanel.UpdatePanel(
            self.window,
            kind,
            RUNNING,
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

    def dialog_body(self) -> str:
        """The update dialog's text, once its notes, size and GPU runtimes have loaded."""
        self.panel.open_dialog()
        dialog = self.panel.dialog
        assert dialog is not None, "the dialog is open"
        spin_until(lambda: "download" in dialog.get_body(), "the dialog's details loading")
        return dialog.get_body()

    def update(self) -> None:
        """Update, in the dialog."""
        self.panel.open_dialog()
        self.respond(updatepanel.UPDATE)

    def respond(self, response: str) -> None:
        """Answer the open dialog, as its button does."""
        dialog = self.panel.dialog
        assert dialog is not None, "the dialog is open"
        dialog.emit("response", response)
        dialog.force_close()

    def first_row(self) -> str:
        section = self.menu.get_item_link(0, "section")
        model = section if section is not None else self.menu
        label = model.get_item_attribute_value(0, "label", GLib.VariantType.new("s"))
        assert label is not None
        return label.get_string()

    def close(self) -> None:
        gpupanel.stop_jobs(self.footer.stop())
        self.panel.stop()
        if self.panel.dialog is not None:
            self.panel.dialog.force_close()
        self.window.destroy()


@pytest.fixture
def appimage(tmp_path) -> Path:
    folder = tmp_path / "Applications"
    folder.mkdir()
    path = folder / NAME
    path.write_bytes(OLD)
    return path


@pytest.fixture
def unwritable(tmp_path) -> Iterator[Path]:
    """The installed AppImage, in a folder the user can't make files in."""
    folder = tmp_path / "system-apps"
    folder.mkdir()
    path = folder / NAME
    path.write_bytes(OLD)
    with no_new_files(folder):
        yield path


@pytest.fixture
def release() -> Iterator[ReleaseServer]:
    """v1.6.0, with its notes, its AppImage and SHA256SUMS, and a changed PyTorch lock."""
    server = release_of({ASSET: NEW, appimageupdate.SUMS: sums(**{ASSET: NEW})})
    server.metainfo = METAINFO
    yield server
    server.close()


@pytest.fixture
def windows(tmp_path, monkeypatch) -> Iterator[Callable[..., Window]]:
    made: list[Window] = []

    def make(
        server: ReleaseServer, appimage: Path, kind: InstallKind = InstallKind.APPIMAGE
    ) -> Window:
        made.append(Window(server, appimage, kind, tmp_path / "runtimes"))
        # The real one opens the browser.
        monkeypatch.setattr(made[-1].panel, "open_release_page", made[-1].opened.append)
        return made[-1]

    yield make
    for window in made:
        window.close()


def footer_ended(window: Window) -> bool:
    return window.footer.job is None and window.panel.installing is not Installing.DOWNLOADING


def test_the_dialog_names_a_gpu_runtime_the_release_changes_with_its_size(
    release, appimage, windows, tmp_path
):
    install_runtime(tmp_path / "runtimes", Component.TORCH, INSTALLED_LOCKS / TORCH_LOCK)
    window = windows(release, appimage)
    window.launch()
    body = window.dialog_body()
    assert "Your models and settings stay." in body
    assert "PyTorch (gfx1031) needs an update too, from GPU support: 1.6 GB." in body, (
        "the new lock's download, in GPU support's own units"
    )


def test_the_dialog_says_nothing_of_gpu_runtimes_none_of_which_changed(release, appimage, windows):
    window = windows(release, appimage)
    window.launch()
    assert "GPU support" not in window.dialog_body(), "no runtime is installed"


def test_update_downloads_in_the_footer_then_the_banner_offers_restart(release, appimage, windows):
    window = windows(release, appimage)
    window.launch()
    window.update()
    spin_until(lambda: footer_ended(window), "the download")
    assert window.panel.installing is Installing.IN_PLACE
    assert appimage.read_bytes() == NEW, "the next launch runs 1.6.0"
    assert window.footer.label.get_label() == "✓ bg-be-gone 1.6.0 is installed"
    assert window.footer.label.has_css_class("gpu-good"), "blue, with its check mark"
    banner = window.panel.banner
    assert banner.get_revealed()
    assert banner.get_title() == "bg-be-gone 1.6.0 is installed. It starts next time."
    assert banner.get_button_label() == updatepanel.RESTART
    assert window.first_row() == "Restart to use 1.6.0"


def test_while_it_downloads_the_footer_shows_how_far_and_the_banner_waits(appimage, windows):
    server = release_of({ASSET: BIG, appimageupdate.SUMS: sums(**{ASSET: BIG})}, Pace.SLOW)
    try:
        window = windows(server, appimage)
        window.launch()
        assert window.panel.banner.get_revealed()
        window.update()
        spin_until(
            lambda: "Downloading ·" in window.footer.label.get_label(), "the download's progress"
        )
        assert window.footer.label.get_label().startswith("bg-be-gone 1.6.0 · Downloading · ")
        assert window.footer.bar.get_visible() and window.footer.cancel.get_visible()
        assert not window.panel.banner.get_revealed(), "the footer says it; the banner waits"
        spin_until(lambda: footer_ended(window), "the download")
    finally:
        server.close()


def test_cancel_in_the_footer_changes_nothing_and_offers_the_update_again(appimage, windows):
    server = release_of({ASSET: BIG, appimageupdate.SUMS: sums(**{ASSET: BIG})}, Pace.SLOW)
    try:
        window = windows(server, appimage)
        window.launch()
        window.update()
        spin_until(lambda: "Downloading ·" in window.footer.label.get_label(), "the download")
        window.footer.cancel.emit("clicked")
        spin_until(lambda: footer_ended(window), "the cancel")
    finally:
        server.close()
    assert window.footer.label.get_label() == "Canceled. Nothing changed."
    assert appimage.read_bytes() == OLD
    assert partials(appimage) == [], "the partial download is removed"
    assert window.panel.installing is Installing.OFFERED
    banner = window.panel.banner
    assert banner.get_revealed() and banner.get_button_label() == updatepanel.SEE_WHATS_NEW, (
        "the update is offered again"
    )


def test_restart_goes_through_the_window_with_the_new_appimage(release, appimage, windows):
    window = windows(release, appimage)
    window.launch()
    window.update()
    spin_until(lambda: footer_ended(window), "the download")
    window.panel.banner.emit("button-clicked")
    assert window.restarted == [appimage]


def test_a_folder_it_can_t_write_says_so_and_update_opens_the_release_page(
    release, unwritable, windows
):
    window = windows(release, unwritable)
    window.launch()
    body = window.dialog_body()
    assert f"bg-be-gone can't write to {unwritable.parent}, so Update opens the release page." in (
        body
    )
    window.respond(updatepanel.CLOSED)
    window.update()
    spin_until(lambda: window.opened, "the release page")
    assert window.opened == ["v1.6.0"]
    assert unwritable.read_bytes() == OLD
    assert window.panel.installing is Installing.OFFERED


def test_a_windows_release_s_update_still_opens_the_release_page(release, appimage, windows):
    window = windows(release, appimage, InstallKind.WINDOWS_RELEASE)
    window.launch()
    window.update()
    assert window.opened == ["v1.6.0"], "Setup installs on Windows; until then, its page"
    assert window.footer.job is None, "nothing downloads"


# ---------- Restart's close ----------


class Closing(Adw.ApplicationWindow):
    """Just what app.Window's close reads, around its own close handler and Restart."""

    _on_close = app.Window._on_close
    restart_into = app.Window.restart_into

    def __init__(self, batch: app.Job | None):
        super().__init__()
        self._quit = app.Quit.NOT_ASKED
        self._restart_into = None
        self._batch = batch
        self.shut_down = 0
        self.stopped_batch = 0
        self.connect("close-request", self._on_close)
        self.present()

    def _saves_running(self) -> bool:
        return False

    def _has_job(self, job) -> bool:
        return job is self._batch

    def _shut_down(self) -> None:
        self.shut_down += 1

    def _stop_batch_then_quit(self) -> None:
        self.stopped_batch += 1

    def _toast(self, text: str) -> None:
        pass


@pytest.fixture
def closing() -> Iterator[Callable[[app.Job | None], Closing]]:
    made: list[Closing] = []

    def make(batch: app.Job | None) -> Closing:
        made.append(Closing(batch))
        return made[-1]

    yield make
    for window in made:
        dialog = window.get_visible_dialog()
        if dialog is not None:
            dialog.force_close()
        window.destroy()


def test_restart_with_nothing_running_closes_and_keeps_the_appimage_to_start(closing):
    window = closing(None)
    window.restart_into(Path("/home/someone/Applications") / NAME)
    assert window.shut_down == 1, "the normal close ran"
    assert window._restart_into == Path("/home/someone/Applications") / NAME


class After(enum.Enum):
    """What the batch question's answer does to Restart."""

    RESTARTS = "restarts"  # the batch stops, the window closes, and the new one starts
    STAYS = "stays"  # nothing closes, and a later close is only a close


@pytest.mark.parametrize(
    ("answer", "after"),
    [
        pytest.param("quit", After.RESTARTS, id="stop-and-quit"),
        pytest.param("keep", After.STAYS, id="keep-running"),
    ],
)
def test_restart_during_a_batch_asks_first(closing, answer, after):
    window = closing(app.Job.BATCH)
    appimage = Path("/home/someone/Applications") / NAME
    window.restart_into(appimage)
    dialog = window.get_visible_dialog()
    assert isinstance(dialog, Adw.AlertDialog), "a running batch asks before Restart closes"
    assert window.shut_down == 0
    dialog.emit("response", answer)
    assert window.stopped_batch == (1 if after is After.RESTARTS else 0)
    assert window._restart_into == (appimage if after is After.RESTARTS else None)


# ---------- GPU support's toast, the launch after an update ----------


class Launched:
    """Just what app.Window's launch step for GPU support reads: the GPU backend, the
    "What's new" claim, and toasts."""

    offer_gpu_updates = app.Window.offer_gpu_updates

    def __init__(self, runtimes: Path, whats_new: whatsnew.WhatsNew | None):
        locks = {"locks_dir": str(NEXT_LOCKS)}  # the release now running ships the changed lock
        self._gpu_backend = gpubackend.AppImageRuntimes(str(runtimes), "python", locks)
        self._whats_new = whats_new
        self.toasts: list[tuple[str, str]] = []
        self.done = 0

    def toast(self, text: str, button: str, clicked: Callable[[], None], timeout: int) -> None:
        self.toasts.append((text, button))

    def _on_gpu_support(self) -> None:
        pass

    def step(self) -> None:
        self.offer_gpu_updates(self._done)

    def _done(self) -> None:
        self.done += 1


class Launch(enum.Enum):
    """What the launch follows, as its "What's new" claim says."""

    AN_UPDATE = "an update"  # the claim covered versions since the last run
    NO_UPDATE = "no update"  # a fresh install, or the same version again


@pytest.mark.parametrize(
    ("launch", "toasts"),
    [
        pytest.param(
            Launch.AN_UPDATE,
            [("PyTorch (gfx1031) has an update in GPU support.", app.GPU_SUPPORT)],
            id="after-an-update",
        ),
        pytest.param(Launch.NO_UPDATE, [], id="any-other-launch"),
    ],
)
def test_the_launch_after_an_update_points_an_outdated_runtime_to_gpu_support(
    tmp_path, launch, toasts
):
    runtimes = tmp_path / "runtimes"
    install_runtime(runtimes, Component.TORCH, INSTALLED_LOCKS / TORCH_LOCK)
    show = whatsnew.Show.DIALOG if launch is Launch.AN_UPDATE else whatsnew.Show.NOTHING
    window = Launched(runtimes, whatsnew.WhatsNew(show, Version(1, 6, 0)))
    window.step()
    assert window.toasts == toasts, "one toast, and only after an update"
    assert window.done == 1, "the banner's turn comes next either way"
