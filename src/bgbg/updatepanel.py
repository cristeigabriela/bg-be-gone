"""The window's update parts: the marker, the banner and the update dialog.

updates.py decides what shows and when; this module only draws it, runs the
checks off the GTK thread, and saves what each event says to save.

- **The marker:** a down arrow on the main menu button's corner, over its own
  icon, with a tooltip, and the menu's first row reads "Update to 1.5.0…". It's
  never silenced.
- **The banner:** "bg-be-gone 1.5.0 is available", below the worker banner,
  and hidden while that one is up. Release installs only.
- **The dialog:** the version, the download size, and the notes of every
  version since the running one, with Update, Remind Me in 3 Days and Not Now.
- **The switch:** "Check for updates", a check item in the main menu.
"""

from __future__ import annotations

import enum
import functools
import logging
import os
import platform
import time
from collections.abc import Callable, Mapping

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gdk, Gio, GLib, Gtk  # noqa: E402

import offmain  # noqa: E402
import releasenotes  # noqa: E402
import updates  # noqa: E402
from releasenotes import Bullets, Paragraph, Release  # noqa: E402
from updates import Banner, Checks, Details, InstallKind, Latest, LaunchStep, Trigger  # noqa: E402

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
CHECKS_ACTION = "check-updates"  # the menu's switch
SWITCH_LABEL = "Check for updates"
# How tall the dialog's notes may grow before they scroll, in logical pixels.
NOTES_MAX_HEIGHT = 360

# The dialog's responses.
UPDATE = "update"
REMIND = "remind"
NOT_NOW = "not-now"
CLOSED = "closed"  # Escape: nothing changes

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
        self._details: tuple[str, Details] | None = None  # the dialog's, by tag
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

        self.banner = Adw.Banner(button_label="See What's New")
        self.banner.connect("button-clicked", lambda *_: self.open_dialog())

        update = Gio.SimpleAction.new(UPDATE_ACTION, None)
        update.connect("activate", lambda *_: self._on_update_row())
        window.add_action(update)
        on = self.updates.checks is Checks.ON
        switch = Gio.SimpleAction.new_stateful(CHECKS_ACTION, None, GLib.Variant.new_boolean(on))
        switch.connect("change-state", self._on_switch)
        window.add_action(switch)

    # ---------- building ----------

    def switch_item(self) -> Gio.MenuItem:
        """The main menu's "Check for updates" check item."""
        return Gio.MenuItem.new(SWITCH_LABEL, f"win.{CHECKS_ACTION}")

    def attach(self, menu: Gio.Menu, button: Gtk.MenuButton, worker_banner: Adw.Banner) -> None:
        """Take the main menu and its button for the marker, and follow the worker banner."""
        self._menu = menu
        self._menu_button = button
        self._worker_banner = worker_banner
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
                self._marker_row.append(f"Update to {newer.version}…", f"win.{UPDATE_ACTION}")
                self._menu.insert_section(0, None, self._marker_row)
        self._sync_banner()

    def _on_update_row(self) -> None:
        newer = self.updates.marker()
        if newer is None:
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
        shown = self._wanted is Banner.SHOWN and not worker and self._hold is Hold.FREE
        if newer is not None:
            self.banner.set_title(f"bg-be-gone {newer.version} is available")
        self.banner.set_revealed(shown)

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
        dialog.add_response(NOT_NOW, "Not Now")
        dialog.add_response(REMIND, "Remind Me in 3 Days")
        dialog.add_response(UPDATE, "Update")
        dialog.set_response_appearance(UPDATE, Adw.ResponseAppearance.SUGGESTED)
        dialog.set_default_response(UPDATE)
        dialog.set_close_response(CLOSED)
        # Wide enough for the notes to read as lines, not a column.
        dialog.set_prefer_wide_layout(True)
        self._notes_area = Gtk.Stack(vhomogeneous=False)
        self._notes_area.add_named(Adw.Spinner(height_request=32), "loading")
        dialog.set_extra_child(self._notes_area)
        dialog.connect("response", self._on_response, newer)
        self.dialog = dialog
        self._fill(newer, None)
        dialog.present(self.window)
        if self._details is not None and self._details[0] == newer.tag:
            self._fill(newer, self._details[1])
            return
        endpoints, running = self._endpoints, self.updates.running
        asset = updates.asset_name(
            self.updates.kind, newer.version, self._variant, platform.machine()
        )
        offmain.run(
            lambda: updates.details(endpoints, newer, running, asset),
            lambda got: self._loaded(newer, dialog, got),
        )

    def _loaded(self, newer: Latest, dialog: Adw.AlertDialog, got: Details | Exception) -> None:
        if not isinstance(got, Details):
            _log.error("loading the update's notes failed", exc_info=got)
            got = Details([], updates.DetailsFailedError(got), None, None)
        else:
            self._details = (newer.tag, got)
        if dialog is self.dialog:
            self._fill(newer, got)

    def _fill(self, newer: Latest, details: Details | None) -> None:
        """The dialog's text; ``details`` None while the notes and size load."""
        assert self.dialog is not None and self._notes_area is not None
        self.dialog.set_body(self.body(newer, details))
        if details is None:
            self._notes_area.set_visible_child_name("loading")
            return
        old = self._notes_area.get_child_by_name("notes")
        if old is not None:
            self._notes_area.remove(old)
        self._notes_area.add_named(notes_view(details), "notes")
        self._notes_area.set_visible_child_name("notes")

    def body(self, newer: Latest, details: Details | None) -> str:
        """The dialog's text above the notes."""
        lines = [f"You have {self.updates.running}."]
        if details is not None and details.size is not None:
            lines.append(f"The download is {GLib.format_size(details.size)}.")
        lines.append("Your models and settings stay.")
        # NOTE: a Linux GPU runtime whose lock changed in this release adds its
        # own line here, with its size (the design's B2).
        return " ".join(lines)

    def _on_response(self, dialog: Adw.AlertDialog, response: str, newer: Latest) -> None:
        if dialog is self.dialog:
            self.dialog = None
        if response == UPDATE:
            self.install(newer)
        elif response == REMIND:
            self._save(self.updates.remind_later(time.time()).writes)
            self._hide_banner()
        elif response == NOT_NOW:
            self.updates.not_now()
            self._hide_banner()

    def install(self, newer: Latest) -> None:
        """Update: the release's page, in the browser.

        NOTE: the one place an update starts. Installing in place replaces it
        (Setup on Windows, the AppImage on Linux).
        """
        self.open_release_page(newer.tag)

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
