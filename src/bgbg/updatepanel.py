"""The window's update parts: the marker, the banner and the update dialog.

updates.py decides what shows and when; this module only draws it, runs the
checks off the GTK thread, and saves what each event says to save.

- **The marker:** a down arrow on the main menu button's corner, over its own
  icon, with a tooltip, and the menu's first row reads "Update to 1.5.0…". It's
  never silenced.
- **The banner:** "bg-be-gone 1.5.0 is available", below the worker banner,
  and hidden while that one is up. Release installs only.
- **The dialog:** the version, the download size, and the notes of every
  version since the running one, with Update Now and Remind Me in 3 Days.
  Closing it reminds in 3 days too.
- **The switch:** "Check for updates", a check item in the main menu.
- **Updating:** an AppImage downloads its new self in the footer, with Cancel,
  then the banner offers Restart (appimageupdate.py). A Windows release
  downloads its Setup the same way, which installs when the window closes,
  or at once with Restart to Update (winupdatepanel.py). Every other install
  opens the release page.
"""

from __future__ import annotations

import enum
import functools
import logging
import os
import platform
import time
from collections.abc import Callable, Mapping
from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gdk, Gio, GLib, Gtk  # noqa: E402

import appimageupdate  # noqa: E402
import gpupanel  # noqa: E402
import gpuruntime  # noqa: E402
import gpusetup  # noqa: E402
import notices  # noqa: E402
import offmain  # noqa: E402
import plat  # noqa: E402
import releasefile  # noqa: E402
import releasenotes  # noqa: E402
import updates  # noqa: E402
import winupdatepanel  # noqa: E402
from appimageupdate import Preview, Writable  # noqa: E402
from releasenotes import Bullets, Paragraph, Release  # noqa: E402
from updates import Banner, Checks, Details, InstallKind, Latest, LaunchStep, Trigger  # noqa: E402
from winupdate import After, Stage  # noqa: E402

_log = logging.getLogger("bgbg")

MENU_ICON = "open-menu-symbolic"
BADGE_CLASS = "update-badge"
# The marker's badge: a down arrow into a line, as a download reads, the app's own
# symbolic icon so it needs no icon theme (the AppImage ships none).
BADGE_ICON = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "assets", "icons", "update-badge-symbolic.svg"
)
# How big the arrow draws, in logical pixels: the badge is this plus its padding.
BADGE_ICON_SIZE = 12
# The arrow on an accent-blue disc, ringed in the header bar's color so it stands apart
# from the menu icon in both color schemes. The arrow's shape carries the news; the blue
# is extra.
CSS = f"""
.{BADGE_CLASS} {{
  margin: 1px;
  padding: 1px;
  border-radius: 9999px;
  color: var(--accent-fg-color);
  background-color: var(--accent-bg-color);
  box-shadow: 0 0 0 2px var(--headerbar-bg-color);
}}
"""
UPDATE_ACTION = "update"  # the menu's "Update to 1.5.0…" row
SEE_WHATS_NEW = "See What's New"  # the banner's button while an update is offered
RESTART = "Restart"  # its button once Update put the new version in place
CHECKS_ACTION = "check-updates"  # the menu's switch
SWITCH_LABEL = "Check for updates"
# How tall the dialog's notes may grow before they scroll, in logical pixels.
NOTES_MAX_HEIGHT = 360

# The dialog's responses. Escape and the close button are REMIND: the only "not yet".
UPDATE = "update"
REMIND = "remind"

# What a source install or a test build says instead of opening the dialog.
_MARKER_ONLY_HINT = {
    InstallKind.WINDOWS_SOURCE: "Update your checkout, then run install.ps1 again.",
    InstallKind.LINUX_SOURCE: "Update your checkout, then run install.sh again.",
    InstallKind.WINDOWS_TEST: "This test build doesn't update; the release installs beside it.",
}


class Checking(enum.Enum):
    """Whether a check is out."""

    IDLE = "idle"
    OUT = "out"


class Life(enum.Enum):
    """Whether the window still takes check results."""

    RUNNING = "running"
    STOPPED = "stopped"


class Hold(enum.Enum):
    """Whether the launch's dialogs keep the banner down: it rises after them."""

    HELD = "held"
    FREE = "free"


class Installing(enum.Enum):
    """How far Update got in this session."""

    OFFERED = "offered"  # not started, or it ended without a change
    DOWNLOADING = "downloading"  # the footer shows it, with Cancel; the banner waits
    IN_PLACE = "in place"  # the next launch runs it: the banner offers Restart
    # Windows: the checked Setup installs when the window closes; the banner
    # offers Restart to Update.
    READY = "ready"


# The window's Restart: its normal close, then the AppImage at the path starts.
Restart = Callable[[Path], None]


class UpdatePanel:
    """The marker, the banner and the dialog of one window.

    Put `switch_item` in the main menu and call `attach` while the window is
    built, then `start` once it's on screen.
    """

    def __init__(
        self,
        window: Gtk.ApplicationWindow,
        kind: InstallKind,
        running: updates.Version,
        settings: Mapping[str, object],
        remember: Callable[..., None],
        toast: Callable[[str], None],
        environ: Mapping[str, str] = os.environ,
    ):
        """
        Args:
            window: the window whose actions and dialogs these are.
            settings: settings.json as the window read it.
            remember: saves settings.json keys, as the window's _remember does.
            toast: shows a short message.
            environ: where the launcher's install details and ORIGIN_ENV are.
        """
        self.window = window
        self.updates = updates.Updates(kind, running, settings)
        self._endpoints = updates.Endpoints.from_environ(environ)
        self._variant = updates.variant(environ)
        self._remember = remember
        self._toast = toast
        self._menu: Gio.Menu | None = None
        self._menu_button: Gtk.MenuButton | None = None
        self._marker_row: Gio.Menu | None = None  # the section holding "Update to …"
        self._worker_banner: Adw.Banner | None = None
        self._wanted = Banner.HIDDEN  # the banner, once the worker banner lets it show
        self._hold = Hold.FREE
        # The dialog's, by tag: the notes and size, and an AppImage's preview.
        self._details: tuple[str, Details, Preview | None] | None = None
        # An AppImage updates itself; any other install has None here.
        self.appimage = appimageupdate.appimage_of(kind, environ)
        self._runtimes = environ.get(gpuruntime.ROOT_ENV)
        self._footer: gpupanel.FooterTask | None = None
        self._restart: Restart | None = None
        self.installing = Installing.OFFERED
        self._in_place: Latest | None = None  # the version Update put in place
        # A Windows release updates through its Setup; any other install has None here.
        self.windows = winupdatepanel.WindowsUpdate.of(kind, running, environ)
        self._ready: Latest | None = None  # Windows: the version that installs on close
        # Windows: the last close's update failed; the window shows it once, as a dialog.
        self.update_failed: notices.Notice | None = None
        self._notes_area: Gtk.Stack | None = None
        self.dialog: Adw.AlertDialog | None = None
        self.timer = 0  # the 24-hour check's GLib source
        self._life = Life.RUNNING
        self.checking = Checking.IDLE

        # The window puts it over the menu button's top-right corner, in a Gtk.Overlay.
        self.badge = Gtk.Image(
            gicon=Gio.FileIcon.new(Gio.File.new_for_path(BADGE_ICON)),
            pixel_size=BADGE_ICON_SIZE,
            css_classes=[BADGE_CLASS],
            halign=Gtk.Align.END,
            valign=Gtk.Align.START,
            can_target=False,  # a click on the arrow opens the menu under it
            visible=False,
            accessible_role=Gtk.AccessibleRole.PRESENTATION,  # the button says it
        )
        display = Gdk.Display.get_default()
        if display is not None:
            _style(display)

        self.banner = Adw.Banner(button_label=SEE_WHATS_NEW)
        self.banner.connect("button-clicked", lambda *_: self._on_banner_button())

        update = Gio.SimpleAction.new(UPDATE_ACTION, None)
        update.connect("activate", lambda *_: self._on_update_row())
        window.add_action(update)
        on = self.updates.checks is Checks.ON
        switch = Gio.SimpleAction.new_stateful(CHECKS_ACTION, None, GLib.Variant.new_boolean(on))
        switch.connect("change-state", self._on_switch)
        window.add_action(switch)
        if self.windows is not None:
            self._settle_windows_launch(self.windows)

    # ---------- building ----------

    def switch_item(self) -> Gio.MenuItem:
        """The main menu's "Check for updates" check item."""
        return Gio.MenuItem.new(SWITCH_LABEL, f"win.{CHECKS_ACTION}")

    def attach(
        self,
        menu: Gio.Menu,
        button: Gtk.MenuButton,
        worker_banner: Adw.Banner,
        footer: gpupanel.FooterTask | None = None,
        restart: Restart | None = None,
    ) -> None:
        """Take the main menu and its button for the marker, and follow the worker banner.

        Args:
            footer: where an AppImage's update shows its progress, and Cancel.
            restart: the window's Restart, which the banner offers once it's in place.
        """
        self._menu = menu
        self._menu_button = button
        self._worker_banner = worker_banner
        self._footer = footer
        self._restart = restart
        worker_banner.connect("notify::revealed", lambda *_: self._sync_banner())

    # ---------- checking ----------

    def start(self) -> None:
        """The launch's step: check, or show what the check within the hour found."""
        step, change = self.updates.launch(time.time())
        self._save(change.writes)
        self._show_marker()
        if step is LaunchStep.CHECK:
            self.check(Trigger.LAUNCH)
        elif change.banner is Banner.SHOWN:
            self.show_banner()
        seconds = int(updates.WHILE_OPEN_INTERVAL.total_seconds())
        self.timer = GLib.timeout_add_seconds(seconds, self._on_timer)

    def stop(self) -> None:
        """No more checks: the window is closing, and so is its settings writer."""
        self._life = Life.STOPPED
        if self.timer:
            GLib.source_remove(self.timer)
            self.timer = 0
        if self.windows is not None:
            self.windows.stop()  # a download that ends from here on records nothing

    def _on_timer(self) -> bool:
        if self.updates.checks is Checks.ON:
            self.check(Trigger.WHILE_OPEN)
        return GLib.SOURCE_CONTINUE

    def check(self, trigger: Trigger) -> None:
        """Ask GitHub for the latest version, off the GTK thread."""
        endpoints = self._endpoints
        self.checking = Checking.OUT
        offmain.run(
            lambda: updates.fetch_latest(endpoints), lambda got: self._checked(got, trigger)
        )

    def _checked(self, got: Latest | Exception, trigger: Trigger) -> None:
        self.checking = Checking.IDLE
        if self._life is Life.STOPPED:
            return  # it came back after the window closed: nothing left to show or save
        now = time.time()
        if isinstance(got, Latest):
            change = self.updates.found(got, now, trigger)
        else:
            if isinstance(got, updates.UpdateError):
                _log.info("checking for updates failed: %s", got)
            else:
                _log.error("checking for updates failed", exc_info=got)
            change = self.updates.failed(now)
        self._save(change.writes)
        self._show_marker()
        if change.banner is Banner.SHOWN:
            self.show_banner()

    def _save(self, writes: dict[str, object]) -> None:
        if writes:
            self._remember(**writes)

    # ---------- the marker ----------

    def _show_marker(self) -> None:
        """The badge, the menu button's tooltip and the menu's first row, as the marker says."""
        newer = self.updates.marker()
        self.badge.set_visible(newer is not None)
        if self._menu_button is not None:
            tip = "Main menu" if newer is None else f"Main menu: {newer.version} is available"
            self._menu_button.set_tooltip_text(tip)
            self._menu_button.update_property([Gtk.AccessibleProperty.LABEL], [tip])
        if self._menu is not None:
            if self._marker_row is not None:
                self._menu.remove(0)
                self._marker_row = None
            if newer is not None:
                self._marker_row = Gio.Menu()
                self._marker_row.append(self._row_label(newer), f"win.{UPDATE_ACTION}")
                self._menu.insert_section(0, None, self._marker_row)
        self._sync_banner()

    def _row_label(self, newer: Latest) -> str:
        if self.installing is Installing.IN_PLACE and self._in_place is not None:
            return f"Restart to use {self._in_place.version}"
        if self.installing is Installing.READY:
            return winupdatepanel.RESTART_TO_UPDATE
        return f"Update to {newer.version}…"

    def _on_update_row(self) -> None:
        newer = self.updates.marker()
        if newer is None:
            return
        if self.installing in (Installing.IN_PLACE, Installing.READY):
            self.restart()
            return
        if self.updates.kind.offer is updates.Offer.PROMPT:
            self.open_dialog()
            return
        self._toast(
            f"bg-be-gone {newer.version} is available. {_MARKER_ONLY_HINT[self.updates.kind]}"
        )

    def _on_switch(self, action: Gio.SimpleAction, value: GLib.Variant) -> None:
        action.set_state(value)
        checks = Checks.ON if value.get_boolean() else Checks.OFF
        self._save(self.updates.set_checks(checks).writes)
        self._show_marker()
        if checks is Checks.ON:
            # Switched back on: find out now, for the marker.
            self.check(Trigger.WHILE_OPEN)

    # ---------- the banner ----------

    def show_banner(self) -> None:
        """Raise the banner. Its only way up, so a launch can queue it behind other dialogs."""
        self._wanted = Banner.SHOWN
        self._sync_banner()

    def hold_banner(self) -> None:
        """Keep the banner down while the launch's dialogs show; `release_banner` lets it up.

        A `show_banner` meanwhile is kept, and takes effect on release.
        """
        self._hold = Hold.HELD
        self._sync_banner()

    def release_banner(self) -> None:
        self._hold = Hold.FREE
        self._sync_banner()

    def _sync_banner(self) -> None:
        newer = self.updates.marker()
        if newer is None:
            self._wanted = Banner.HIDDEN
        worker = self._worker_banner is not None and self._worker_banner.get_revealed()
        free = not worker and self._hold is Hold.FREE
        if self.installing is Installing.IN_PLACE and self._in_place is not None:
            # Asked for this session, so no silence hides it.
            self.banner.set_title(
                f"bg-be-gone {self._in_place.version} is installed. It starts next time."
            )
            self.banner.set_button_label(RESTART)
            self.banner.set_revealed(free)
            return
        if self.installing is Installing.READY and self._ready is not None:
            # Asked for, as above: it shows at every launch until it's in.
            self.banner.set_title(winupdatepanel.READY_TEXT.format(version=self._ready.version))
            self.banner.set_button_label(winupdatepanel.RESTART_TO_UPDATE)
            self.banner.set_revealed(free)
            return
        self.banner.set_button_label(SEE_WHATS_NEW)
        if newer is not None:
            self.banner.set_title(f"bg-be-gone {newer.version} is available")
        # While it downloads, the footer shows it, with Cancel.
        offered = self.installing is Installing.OFFERED
        self.banner.set_revealed(self._wanted is Banner.SHOWN and free and offered)

    def _on_banner_button(self) -> None:
        if self.installing in (Installing.IN_PLACE, Installing.READY):
            self.restart()
        else:
            self.open_dialog()

    def _hide_banner(self) -> None:
        self._wanted = Banner.HIDDEN
        self._sync_banner()

    # ---------- the dialog ----------

    def open_dialog(self) -> None:
        """The update dialog for the newest version found; its notes and size load in it."""
        newer = self.updates.marker()
        if newer is None or self.updates.kind.offer is not updates.Offer.PROMPT:
            return
        dialog = Adw.AlertDialog(heading=f"bg-be-gone {newer.version}")
        dialog.add_response(REMIND, "Remind Me in 3 Days")
        dialog.add_response(UPDATE, "Update Now")
        dialog.set_response_appearance(UPDATE, Adw.ResponseAppearance.SUGGESTED)
        # No default response: a stray Enter mustn't start a download and a restart.
        # Update Now takes a click, or Space or Enter on the button itself.
        dialog.set_close_response(REMIND)
        # Wide enough for the notes to read as lines, not a column.
        dialog.set_prefer_wide_layout(True)
        # It takes the dialog's first focus, which a dialog gives a button otherwise:
        # Enter then has nothing to press (see set_close_response's comment above).
        self._notes_area = Gtk.Stack(vhomogeneous=False, focusable=True)
        self._notes_area.add_named(Adw.Spinner(height_request=32), "loading")
        dialog.set_extra_child(self._notes_area)
        dialog.set_focus(self._notes_area)
        dialog.connect("response", self._on_response, newer)
        self.dialog = dialog
        self._fill(newer, None, None)
        dialog.present(self.window)
        if self._details is not None and self._details[0] == newer.tag:
            self._fill(newer, *self._details[1:])
            return
        endpoints, running = self._endpoints, self.updates.running
        asset = updates.asset_name(
            self.updates.kind, newer.version, self._variant, platform.machine()
        )
        appimage, runtimes = self.appimage, self._runtimes

        def load() -> tuple[Details, Preview | None]:
            details = updates.details(endpoints, newer, running, asset)
            if appimage is None:
                return details, None
            return details, appimageupdate.preview(endpoints, newer.tag, appimage, runtimes)

        offmain.run(load, lambda got: self._loaded(newer, dialog, got))

    def _loaded(
        self,
        newer: Latest,
        dialog: Adw.AlertDialog,
        got: tuple[Details, Preview | None] | Exception,
    ) -> None:
        if isinstance(got, Exception):
            _log.error("loading the update's notes failed", exc_info=got)
            details, preview = Details([], updates.DetailsFailedError(got), None, None), None
        else:
            details, preview = got
            self._details = (newer.tag, details, preview)
        if dialog is self.dialog:
            self._fill(newer, details, preview)

    def _fill(self, newer: Latest, details: Details | None, preview: Preview | None) -> None:
        """The dialog's text; ``details`` None while the notes and size load."""
        assert self.dialog is not None and self._notes_area is not None
        self.dialog.set_body(self.body(newer, details, preview))
        if details is None:
            self._notes_area.set_visible_child_name("loading")
            return
        old = self._notes_area.get_child_by_name("notes")
        if old is not None:
            self._notes_area.remove(old)
        self._notes_area.add_named(notes_view(details), "notes")
        self._notes_area.set_visible_child_name("notes")

    def body(self, newer: Latest, details: Details | None, preview: Preview | None = None) -> str:
        """The dialog's text above the notes.

        An AppImage's ``preview`` adds a line for each GPU runtime the release
        changes, and says when Update can only open the release page.
        """
        lines = [f"You have {self.updates.running}."]
        if details is not None and details.size is not None:
            lines.append(f"The download is {GLib.format_size(details.size)}.")
        lines.append("Your models and settings stay.")
        for runtime in preview.runtimes if preview is not None else ():
            # In GPU support's own units, so its Update shows the same size.
            size = gpusetup.format_bytes(runtime.download_bytes)
            lines.append(f"{runtime.title} needs an update too, from GPU support: {size}.")
        if preview is not None and preview.writable is Writable.NO:
            lines.append(
                f"bg-be-gone can't write to {preview.folder}, so Update opens the release page."
            )
        return " ".join(lines)

    def _on_response(self, dialog: Adw.AlertDialog, response: str, newer: Latest) -> None:
        if dialog is self.dialog:
            self.dialog = None
        if response == UPDATE:
            self.install(newer)
        elif response == REMIND:
            self._save(self.updates.remind_later(time.time()).writes)
            self._hide_banner()

    def install(self, newer: Latest) -> None:
        """Update: the one place an update starts.

        An AppImage downloads its new self in the footer and renames it over
        itself (appimageupdate.py). Every other install opens the release page.

        A Windows release downloads its Setup in the footer, which installs
        when the window closes (winupdatepanel.py).
        """
        if self.windows is not None and self._footer is not None:
            self._install_windows(newer, self.windows, self._footer)
            return
        if self.appimage is None or self._footer is None:
            self.open_release_page(newer.tag)
            return
        if self.installing is not Installing.OFFERED:
            return  # the footer shows the download, or the banner offers Restart
        self._download(newer, self.appimage, self._footer)

    def _download(self, newer: Latest, appimage: Path, footer: gpupanel.FooterTask) -> None:
        target = appimageupdate.Target.of(appimage, newer, platform.machine())
        endpoints, state = self._endpoints, Path(plat.state_dir())
        self.installing = Installing.DOWNLOADING
        self._sync_banner()

        def job_for(task: gpupanel.FooterTask) -> gpupanel.Job[None]:
            def work(report, cancel) -> None:
                appimageupdate.update(endpoints, target, state, report, cancel)

            def end(_result: None, error: BaseException | None) -> None:
                self._downloaded(newer, task, error)

            return gpupanel.Job(work, task.progress, end)

        # The footer's own words, then the step: "bg-be-gone 1.6.0 · Downloading · 64 MB / …".
        footer.start(f"bg-be-gone {newer.version}", job_for)

    def _downloaded(
        self, newer: Latest, task: gpupanel.FooterTask, error: BaseException | None
    ) -> None:
        if self._life is Life.STOPPED:
            return  # the window closed, and its close canceled the download
        if error is None:
            self.installing, self._in_place = Installing.IN_PLACE, newer
            task.succeeded(f"bg-be-gone {newer.version} is installed")
            self._show_marker()  # the menu's row offers Restart too
            return
        self.installing = Installing.OFFERED
        if isinstance(error, appimageupdate.UnwritableFolderError):
            task.failed(f"Can't write to {error.folder}: the release page has {newer.version}.")
            self.open_release_page(newer.tag)
        else:
            stopped = (appimageupdate.AppImageUpdateError, releasefile.ReleaseFileError)
            if isinstance(error, stopped):
                _log.warning("updating the AppImage stopped: %s", error)
            else:
                _log.error("updating the AppImage failed", exc_info=error)
            task.failed(appimageupdate.failure_text(error))
        self._sync_banner()

    def _install_windows(
        self, newer: Latest, windows: winupdatepanel.WindowsUpdate, footer: gpupanel.FooterTask
    ) -> None:
        if self.installing is not Installing.OFFERED:
            return  # the footer shows the download, or the banner offers Restart to Update
        if windows.scope() is None:
            # No uninstall registration names this folder: Setup can't be told its scope.
            self.open_release_page(newer.tag)
            return
        windows.download(self._endpoints, newer, self._variant, footer, self._windows_changed)

    def _windows_changed(self) -> None:
        """The Windows update's stage moved: the banner, the menu's row and About follow."""
        windows = self.windows
        if self._life is Life.STOPPED or windows is None:
            return
        pending = windows.pending
        if windows.stage is Stage.DOWNLOADING:
            self.installing = Installing.DOWNLOADING
        elif windows.stage in (Stage.READY, Stage.APPLYING) and pending is not None:
            self.installing = Installing.READY
            self._ready = Latest(pending.tag, pending.version)
        else:
            self.installing = Installing.OFFERED
        self._show_marker()

    def _settle_windows_launch(self, windows: winupdatepanel.WindowsUpdate) -> None:
        """What the last close's helper did: still ready, or failed, which shows as a dialog."""
        launch = windows.at_launch()
        self._windows_changed()
        failed = launch.failed
        if failed is None:
            return
        again = Latest(f"v{failed.version}", failed.version)
        log = failed.setup_log
        self.update_failed = windows.failure_notice(
            failed,
            lambda: self.install(again),
            lambda: self._open_file(log) if log is not None else None,
        )

    def _open_file(self, path: Path) -> None:
        launcher = Gtk.FileLauncher.new(Gio.File.new_for_path(str(path)))

        def done(launcher: Gtk.FileLauncher, result: Gio.AsyncResult) -> None:
            try:
                launcher.launch_finish(result)
            except GLib.Error as err:
                self._toast(f"Couldn't open {path}: {err.message}")

        launcher.launch(self.window, None, done)

    def restart(self) -> None:
        """Restart into the version Update put in place, through the window's normal close.

        On Windows the close's helper installs it first, then starts bg-be-gone again.
        """
        if self._restart is None:
            return
        if self.windows is not None and self.installing is Installing.READY:
            self._restart(self.windows.runtime)
        elif self.appimage is not None:
            self._restart(self.appimage)

    def closing(self, restart: Path | None, worker_pid: int | None) -> Path | None:
        """The window closes, Restart asked or not: what to start once the app has gone.

        A Windows update's helper starts here, hidden; with Restart it starts
        bg-be-gone again itself, after Setup, so nothing is left to start. An
        AppImage's Restart starts the new file once run() returns.

        Args:
            restart: what the window's Restart asked to start; None for a plain close.
            worker_pid: the worker's process, which the helper waits for too.
        """
        if self.windows is not None:
            self.windows.close(After.CLOSE if restart is None else After.RESTART, worker_pid)
            return None
        return restart

    def open_release_page(self, tag: str) -> None:
        """Release ``tag``'s page on GitHub, in the browser."""
        launcher = Gtk.UriLauncher.new(self._endpoints.release_page(tag))

        def done(launcher: Gtk.UriLauncher, result: Gio.AsyncResult) -> None:
            try:
                launcher.launch_finish(result)
            except GLib.Error as err:
                self._toast(f"Couldn't open the release page: {err.message}")

        launcher.launch(self.window, None, done)

    def about_line(self) -> str:
        if self.installing is Installing.IN_PLACE and self._in_place is not None:
            return f"{self._in_place.version} is installed. It starts when bg-be-gone restarts."
        if self.installing is Installing.READY and self._ready is not None:
            return f"{self._ready.version} is downloaded. It installs when bg-be-gone closes."
        return self.updates.about_line()


@functools.cache
def _style(display: Gdk.Display) -> None:
    """The badge's CSS, once per display however many panels there are."""
    provider = Gtk.CssProvider()
    provider.load_from_string(CSS)
    Gtk.StyleContext.add_provider_for_display(
        display, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
    )


def notes_view(details: Details) -> Gtk.Widget:
    """The notes: a heading per version, its paragraphs and bullets, scrolling past a height."""
    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
    shown = releasenotes.with_notes(details.notes)
    if details.notes_error is not None:
        box.append(_text("Couldn't load the notes. The release page has them."))
    elif not shown.releases:
        box.append(_text("These versions have no notes here. The release page has them."))
    for release in shown.releases:
        box.append(_version_heading(release))
        for block in release.blocks:
            if isinstance(block, Paragraph):
                box.append(_text(block.text))
            elif isinstance(block, Bullets):
                for item in block.items:
                    box.append(_text(f"• {item}"))
    if shown.releases and shown.omitted is releasenotes.Omitted.SOME:
        # Set apart, so it doesn't read as the last version's own notes.
        closing = _text(releasenotes.NO_NOTES)
        closing.add_css_class("dimmed")
        closing.set_margin_top(6)
        box.append(closing)
    scrolled = Gtk.ScrolledWindow(
        hscrollbar_policy=Gtk.PolicyType.NEVER,
        propagate_natural_height=True,
        max_content_height=NOTES_MAX_HEIGHT,
        child=box,
    )
    return scrolled


def _version_heading(release: Release) -> Gtk.Label:
    heading = _text(release.version)
    heading.add_css_class("heading")
    heading.set_margin_top(6)
    return heading


def _text(text: str) -> Gtk.Label:
    return Gtk.Label(label=text, wrap=True, xalign=0, natural_wrap_mode=Gtk.NaturalWrapMode.WORD)
