"""The window's update parts (updatepanel.py): the marker, the menu row, the banner, the dialog
and the switch, checking against a stand-in GitHub (tests/releaseserver.py).

These need GTK 4, libadwaita and a display; without them they skip. Run them
on a hidden desktop (AGENTS.md, "Checks").
"""

from __future__ import annotations

import time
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

import menus  # noqa: E402
import releasenotes  # noqa: E402
import updatepanel  # noqa: E402
import updates  # noqa: E402
from releaseserver import ReleaseServer  # noqa: E402
from updates import InstallKind, Trigger, Version  # noqa: E402

TESTDATA = Path(__file__).parent / "testdata" / "updates"
RUNNING = Version(1, 4, 0)
SETUP = "bg-be-gone-1.6.0-win64-setup.exe"
SETUP_BYTES = 180_870_927
WAIT_S = 20.0


def spin_until(ready: Callable[[], object], what: str, timeout_s: float = WAIT_S) -> None:
    """Run GTK's main loop until ``ready()`` is true: a check answers on it."""
    context = GLib.MainContext.default()
    deadline = time.monotonic() + timeout_s
    while not ready():
        assert time.monotonic() < deadline, f"{what}: not within {timeout_s:.0f} s"
        if not context.iteration(False):
            time.sleep(0.01)  # nothing to dispatch yet: the check's thread is still out


def settle(seconds: float = 0.0) -> None:
    """Run GTK's main loop for ``seconds``, and what's pending then."""
    context = GLib.MainContext.default()
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not context.iteration(False):
            time.sleep(0.01)
    while context.pending():
        context.iteration(False)


@pytest.fixture
def release() -> Iterator[ReleaseServer]:
    """A stand-in GitHub whose latest release is v1.6.0."""
    server = ReleaseServer(
        "v1.6.0",
        {},
        sizes={SETUP: SETUP_BYTES},
        metainfo=(TESTDATA / "metainfo-1.6.0.xml").read_bytes(),
    )
    yield server
    server.close()


class Window:
    """The parts of app.Window the panel touches: a main menu and its button, the
    worker banner, settings.json and toasts."""

    def __init__(self, origin: str, kind: InstallKind, settings: dict | None = None):
        # An application window, as app.Window is: the panel's actions are "win." ones.
        self.window = Adw.ApplicationWindow()
        self.menu = Gio.Menu()
        self.menu.append("About bg-be-gone", "app.about")
        self.button = menus.menu_button(self.menu, icon_name=updatepanel.MENU_ICON)
        self.worker_banner = Adw.Banner(title="The background process stopped.")
        self.saved: dict[str, object] = {}
        self.toasts: list[str] = []
        environ = {updates.ORIGIN_ENV: origin}
        self.panel = updatepanel.UpdatePanel(
            self.window,
            kind,
            RUNNING,
            settings or {},
            lambda **values: self.saved.update(values),
            self.toasts.append,
            environ,
        )
        self.menu.insert_item(self.menu.get_n_items() - 1, self.panel.switch_item())
        self.panel.attach(self.menu, self.button, self.worker_banner)
        # The badge sits on the button's corner, as app.py packs it.
        corner = Gtk.Overlay(child=self.button)
        corner.add_overlay(self.panel.badge)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        for child in (corner, self.worker_banner, self.panel.banner):
            box.append(child)
        self.window.set_content(box)
        self.window.present()

    def marked(self) -> bool:
        """The marker: the menu's own icon, with the arrow badge on its corner on screen."""
        context = GLib.MainContext.default()
        while context.pending():  # what changed gets mapped, or unmapped
            context.iteration(False)
        return (
            self.button.get_icon_name() == updatepanel.MENU_ICON
            and _draws_the_arrow(self.panel.badge)
            and self.panel.badge.get_mapped()
        )

    def labels(self) -> list[str]:
        """The main menu's top-level rows, as their labels read."""
        kind = GLib.VariantType.new("s")
        found = []
        for i in range(self.menu.get_n_items()):
            label = self.menu.get_item_attribute_value(i, "label", kind)
            if label is not None:
                found.append(label.get_string())
        return found

    def launch(self) -> None:
        """The launch step, and its check's answer if it asked."""
        before = dict(self.saved)
        self.panel.start()
        spin_until(lambda: self.saved != before or self.panel.updates.outcome, "the launch check")

    def first_row(self) -> str:
        """The main menu's first row, as its label reads (inside a section, if it's one)."""
        model: Gio.MenuModel = self.menu
        section = model.get_item_link(0, "section")
        if section is not None:
            model = section
        label = model.get_item_attribute_value(0, "label", GLib.VariantType.new("s"))
        assert label is not None, "the menu's first row has a label"
        return label.get_string()

    def close(self) -> None:
        self.panel.stop()
        if self.panel.dialog is not None:
            self.panel.dialog.force_close()
        self.window.destroy()


def _draws_the_arrow(badge: Gtk.Widget) -> bool:
    """The badge is the app's own arrow, as a symbolic icon: it takes the badge's colors."""
    if not isinstance(badge, Gtk.Image) or not isinstance(badge.get_gicon(), Gio.FileIcon):
        return False
    icon = badge.get_gicon()
    assert isinstance(icon, Gio.FileIcon)
    # The same file, however its path is spelled: GIO gives back backslashes, while
    # MSYS2's Python writes "/" when MSYSTEM is set, as Git Bash sets it.
    if not icon.get_file().equal(Gio.File.new_for_path(updatepanel.BADGE_ICON)):
        return False
    theme = Gtk.IconTheme.get_for_display(badge.get_display())
    paintable = theme.lookup_by_gicon(
        icon, updatepanel.BADGE_ICON_SIZE, 1, Gtk.TextDirection.NONE, Gtk.IconLookupFlags(0)
    )
    return paintable.is_symbolic()


@pytest.fixture
def windows() -> Iterator[Callable[..., Window]]:
    made: list[Window] = []

    def make(origin: str, kind: InstallKind = InstallKind.WINDOWS_RELEASE, **kw) -> Window:
        made.append(Window(origin, kind, **kw))
        return made[-1]

    yield make
    for window in made:
        window.close()


def test_a_newer_release_puts_a_badge_on_the_menu_s_own_icon(release, windows):
    window = windows(release.origin)
    assert not window.marked(), "no badge before the check"
    window.launch()
    assert window.marked(), "the menu keeps its icon, and an arrow's shape says there's news"
    assert "1.6.0 is available" in (window.button.get_tooltip_text() or "")


def test_the_switch_reads_check_for_updates(release, windows):
    window = windows(release.origin)
    assert "Check for updates" in window.labels(), "plain words, nothing to alarm anyone"


def test_the_menu_s_first_row_offers_the_update(release, windows):
    window = windows(release.origin)
    window.launch()
    assert window.first_row() == "Update to 1.6.0…"


def test_a_launch_that_finds_a_newer_release_raises_the_banner_and_saves_the_check(
    release, windows
):
    window = windows(release.origin)
    window.launch()
    assert window.panel.banner.get_revealed()
    assert window.panel.banner.get_title() == "bg-be-gone 1.6.0 is available"
    assert window.saved[updates.LATEST_KEY] == "1.6.0", "the next launch within the hour shows it"


def test_up_to_date_shows_no_marker_and_no_banner(windows):
    server = ReleaseServer("v1.4.0", {})
    try:
        window = windows(server.origin)
        window.launch()
    finally:
        server.close()
    assert not window.marked()
    assert not window.first_row().startswith("Update to"), "no update row"
    assert not window.panel.banner.get_revealed()


def test_the_banner_hides_while_the_worker_banner_is_up(release, windows):
    window = windows(release.origin)
    window.launch()
    window.worker_banner.set_revealed(True)
    assert not window.panel.banner.get_revealed(), "the worker banner keeps the top while it's up"
    window.worker_banner.set_revealed(False)
    assert window.panel.banner.get_revealed(), "and the update banner comes back after"


def test_offline_at_launch_shows_nothing_and_about_says_so(windows):
    server = ReleaseServer("v1.6.0", {})
    origin = server.origin
    server.close()
    window = windows(origin)
    window.launch()
    assert window.toasts == [] and not window.panel.banner.get_revealed(), (
        "an offline launch is silent"
    )
    assert window.panel.about_line() == "Couldn't check for updates."


def test_a_checkout_shows_the_marker_and_no_banner_or_dialog(release, windows):
    window = windows(release.origin, InstallKind.WINDOWS_SOURCE)
    window.launch()
    assert window.marked(), "the marker shows"
    assert not window.panel.banner.get_revealed(), "no banner"
    window.window.activate_action(f"win.{updatepanel.UPDATE_ACTION}", None)
    assert window.panel.dialog is None, "the row says what to do instead of opening the dialog"
    assert window.toasts == [
        "bg-be-gone 1.6.0 is available. Update your checkout, then run install.ps1 again."
    ]
    assert window.saved == {}, "a checkout saves no record"


def test_the_while_open_check_shows_the_marker_but_not_the_banner(release, windows):
    release.tag = "v1.4.0"
    window = windows(release.origin)
    window.launch()
    release.tag = "v1.6.0"  # released while the window is open
    window.panel.check(Trigger.WHILE_OPEN)  # what the 24-hour timer does
    spin_until(lambda: window.panel.updates.marker() is not None, "the 24-hour check")
    assert window.marked()
    assert not window.panel.banner.get_revealed(), "only a launch raises the banner"


def test_see_what_s_new_opens_the_dialog_with_the_size_and_the_notes(release, windows):
    window = windows(release.origin)
    window.launch()
    window.panel.banner.emit("button-clicked")
    dialog = window.panel.dialog
    assert isinstance(dialog, Adw.AlertDialog)
    assert dialog.get_heading() == "bg-be-gone 1.6.0"
    spin_until(lambda: "download" in dialog.get_body(), "the notes and size loading")
    # SETUP_BYTES in 2^20 bytes to a MB, as GPU support and the footer count it.
    assert dialog.get_body() == (
        "You have 1.4.0. The download is 172 MB. Your models and settings stay."
    )
    labels = [w.get_label() for w in _descendants(dialog) if isinstance(w, Gtk.Label)]
    assert {"1.6.0", "1.5.0"} <= set(labels), "every version since 1.4.0 with notes has a heading"
    assert "• Reopen an image and its objects come back" in labels
    assert "1.5.1" not in labels, "1.5.1 has no notes: a bare heading reads as a failed load"
    (notes,) = [  # the notes' own scrolled area, not the dialog's
        w
        for w in _descendants(dialog)
        if isinstance(w, Gtk.ScrolledWindow)
        and w.get_max_content_height() == updatepanel.NOTES_MAX_HEIGHT
    ]
    last = [w.get_label() for w in _descendants(notes) if isinstance(w, Gtk.Label)][-1]
    assert last == releasenotes.NO_NOTES, "the notes end saying a version was left out"
    assert [dialog.get_response_label(r) for r in ("remind", "update")] == [
        "Remind Me in 3 Days",
        "Update Now",
    ]
    assert dialog.get_response_appearance("update") is Adw.ResponseAppearance.SUGGESTED, (
        "Update Now is the way forward: blue, and labeled"
    )


def test_remind_me_hides_the_banner_saves_three_days_and_keeps_the_marker(release, windows):
    window = windows(release.origin)
    window.launch()
    window.panel.open_dialog()
    asked = time.time()
    _respond(window, updatepanel.REMIND)
    until = window.saved[updates.SILENCED_UNTIL_KEY]
    assert isinstance(until, float) and abs(until - (asked + 3 * 24 * 3600)) < 60
    assert not window.panel.banner.get_revealed()
    assert window.marked(), "the marker is never silenced"


def test_closing_the_dialog_reminds_in_three_days(release, windows):
    """Escape and the close button: Remind Me in 3 Days is the only "not yet"."""
    window = windows(release.origin)
    window.launch()
    window.panel.open_dialog()
    dialog = window.panel.dialog
    assert dialog is not None, "the dialog is open"
    asked = time.time()
    dialog.close()  # as Escape does
    spin_until(lambda: updates.SILENCED_UNTIL_KEY in window.saved, "the silence saved")
    until = window.saved[updates.SILENCED_UNTIL_KEY]
    assert isinstance(until, float) and abs(until - (asked + 3 * 24 * 3600)) < 60
    assert not window.panel.banner.get_revealed()


def test_enter_on_the_dialog_starts_no_update(release, windows, monkeypatch):
    """No default response: a stray Enter would download the Setup and restart on close."""
    window = windows(release.origin)
    window.launch()
    started = []
    monkeypatch.setattr(window.panel, "install", started.append)
    # The window in front, as hers is: keys and the dialog's first focus go to it.
    window.window.present()
    spin_until(window.window.is_active, "the window in front")
    window.panel.open_dialog()
    dialog = window.panel.dialog
    assert dialog is not None, "the dialog is open"
    spin_until(lambda: dialog.get_mapped(), "the dialog on screen")
    settle(seconds=1.0)  # its opening animation: a dialog sets its first focus as it ends
    # Enter, as GTK binds it: the default widget, else the focused one, is activated.
    focus = window.window.get_focus()
    assert not isinstance(focus, Gtk.Button), (
        f"Enter activates the focused button, here {focus.get_label() if focus else None!r}"
    )
    window.window.emit("activate-default")
    settle(seconds=1.0)  # a response comes a few frames after its button is activated
    assert started == [], "Update Now takes a click on it"
    assert window.panel.dialog is dialog, "and the dialog stays open"


def test_update_starts_the_update_of_the_version_offered(release, windows, monkeypatch):
    window = windows(release.origin)
    window.launch()
    started = []
    # The real one opens the release page in the browser.
    monkeypatch.setattr(window.panel, "install", started.append)
    window.panel.open_dialog()
    _respond(window, updatepanel.UPDATE)
    assert [latest.tag for latest in started] == ["v1.6.0"]


def test_the_switch_off_removes_the_marker_and_is_saved(release, windows):
    window = windows(release.origin)
    window.launch()
    window.window.activate_action(f"win.{updatepanel.CHECKS_ACTION}", None)  # a click on it
    assert window.saved[updates.CHECKS_KEY] == "off"
    assert not window.marked()
    assert not window.panel.banner.get_revealed()
    assert not window.first_row().startswith("Update to"), "no update row"


def test_checks_switched_off_ask_github_nothing_at_launch(release, windows):
    window = windows(release.origin, settings={updates.CHECKS_KEY: "off"})
    window.panel.start()
    assert window.panel.checking is updatepanel.Checking.IDLE, "no check goes out"
    state = window.window.lookup_action(updatepanel.CHECKS_ACTION).get_state()
    assert state is not None and not state.get_boolean(), "the menu shows the switch off"


def click_response(dialog: Adw.AlertDialog, response: str) -> None:
    """Click ``response``'s own button, as she does.

    Not an emitted "response" then a close: the close fires the close
    response too, Remind Me in 3 Days, as Escape does.
    """
    label = dialog.get_response_label(response)
    [button] = [
        w for w in _descendants(dialog) if isinstance(w, Gtk.Button) and w.get_label() == label
    ]
    button.emit("clicked")


def _respond(window: Window, response: str) -> None:
    """Answer the open dialog, as its button does."""
    dialog = window.panel.dialog
    assert dialog is not None, "the dialog is open"
    click_response(dialog, response)


def _descendants(widget: Gtk.Widget) -> Iterator[Gtk.Widget]:
    child = widget.get_first_child()
    while child is not None:
        yield child
        yield from _descendants(child)
        child = child.get_next_sibling()
