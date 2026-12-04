"""The "What's new" dialog and its toast (whatsnewdialog.py), and the banner held behind them.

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
from gi.repository import Adw, Gdk, GLib, Gtk  # noqa: E402

if not Gtk.init_check() or Gdk.Display.get_default() is None:
    pytest.skip("no display to build GTK widgets on", allow_module_level=True)
Adw.init()

import releasenotes  # noqa: E402
import updatepanel  # noqa: E402
import updates  # noqa: E402
import whatsnew  # noqa: E402
import whatsnewdialog  # noqa: E402
from releaseserver import ReleaseServer  # noqa: E402
from updates import InstallKind, Version  # noqa: E402
from whatsnew import Install, WhatsNew  # noqa: E402
from whatsnewdialog import WhatsNewDialog  # noqa: E402

TESTDATA = Path(__file__).parent / "testdata"
# Entries 1.6.0 (bullets), 1.5.1 (no description), 1.5.0 (a paragraph) and 1.4.0.
METAINFO = TESTDATA / "updates" / "metainfo-1.6.0.xml"
# The real notes of 1.0.0 to 1.4.0: long paragraphs, more than the dialog shows at once.
SHIPPED = TESTDATA / "release-notes" / "metainfo-v1.4.0.xml"
# Ten versions past 1.4.0, 1.5.0 to 1.5.9, each a line and a bullet.
TEN = TESTDATA / "whatsnew" / "metainfo-ten-versions.xml"
APPIMAGE = "/home/someone/Applications/bg-be-gone.AppImage"
WAIT_S = 20.0


def spin_until(ready: Callable[[], object], what: str, timeout_s: float = WAIT_S) -> None:
    """Run GTK's main loop until ``ready()`` is true."""
    context = GLib.MainContext.default()
    deadline = time.monotonic() + timeout_s
    while not ready():
        assert time.monotonic() < deadline, f"{what}: not within {timeout_s:.0f} s"
        if not context.iteration(False):
            time.sleep(0.01)  # nothing to dispatch yet: a thread is still out


def covering(metainfo: Path, since: str, running: str) -> WhatsNew:
    releases = releasenotes.parse(metainfo.read_bytes())
    return whatsnew.decide(Version.parse(running), Version.parse(since), None, releases)


@pytest.fixture
def window() -> Iterator[Adw.ApplicationWindow]:
    """A window the size of the smaller one the app is driven at."""
    made = Adw.ApplicationWindow(default_width=1460, default_height=845)
    made.set_content(Gtk.Box())
    made.present()
    yield made
    made.destroy()


class Presented:
    """A dialog presented over ``window``, and how often its close reached the launch."""

    def __init__(self, window: Adw.ApplicationWindow, whats_new: WhatsNew):
        self.pages: list[str] = []
        self.closes = 0
        self.dialog = WhatsNewDialog(whats_new, lambda: self.pages.append("release page"))
        self.dialog.connect("closed", self._closed)
        self.dialog.present(window)
        spin_until(lambda: self.dialog.get_mapped() and self.dialog.notes.get_height(), "laid out")

    def _closed(self, *_) -> None:
        self.closes += 1


def labels(widget: Gtk.Widget) -> list[str]:
    return [w.get_label() for w in _descendants(widget) if isinstance(w, Gtk.Label)]


# ---------- the title ----------


@pytest.mark.parametrize(
    ("metainfo", "since", "running", "title"),
    [
        pytest.param(METAINFO, "1.4.0", "1.5.0", "What's New in 1.5.0", id="one"),
        # 1.5.1 has no notes, so the title leaves it out too.
        pytest.param(METAINFO, "1.4.0", "1.6.0", "What's New in 1.5.0 & 1.6.0", id="two"),
        # The real notes: every release up to 1.4.0.
        pytest.param(
            SHIPPED,
            "1.0.0",
            "1.4.0",
            "What's New in 1.1.0, 1.2.0, 1.2.1, 1.2.2, 1.3.0 & 1.4.0",
            id="many",
        ),
    ],
)
def test_the_title_names_every_covered_version_with_notes(window, metainfo, since, running, title):
    shown = Presented(window, covering(metainfo, since, running))
    assert shown.dialog.get_title() == title
    assert title in labels(shown.dialog), "the body shows it too, where a long one wraps"


def test_a_long_title_wraps_inside_the_dialog_s_width(window):
    shown = Presented(window, covering(TEN, "1.4.0", "1.5.9"))
    heading = next(
        w
        for w in _descendants(shown.dialog)
        if isinstance(w, Gtk.Label) and w.has_css_class("title-2")
    )
    sheet = shown.dialog.get_child()  # the dialog itself spans the window it's shown over
    assert sheet is not None and sheet.get_width() == whatsnewdialog.WIDTH, "it stays 440 px wide"
    assert heading.get_layout().get_line_count() > 1, "ten versions wrap onto more lines"


# ---------- the body ----------


def test_long_notes_scroll_inside_a_capped_height(window):
    shown = Presented(window, covering(SHIPPED, "1.0.0", "1.4.0"))
    notes = shown.dialog.notes
    assert isinstance(notes, Gtk.ScrolledWindow)
    assert notes.get_height() <= updatepanel.NOTES_MAX_HEIGHT, "the notes stop growing at 360 px"
    adjustment = notes.get_vadjustment()
    assert adjustment.get_upper() > adjustment.get_page_size(), "the rest scrolls into view"


def test_each_version_has_a_heading_and_its_bullets(window):
    shown = Presented(window, covering(METAINFO, "1.4.0", "1.6.0"))
    text = labels(shown.dialog)
    assert {"1.6.0", "1.5.0"} <= set(text)
    assert "• Reopen an image and its objects come back" in text


def test_versions_without_notes_are_said_to_be_missing(window):
    whats_new = covering(METAINFO, "1.5.0", "1.6.0")
    assert whats_new.shown.omitted is releasenotes.Omitted.SOME, "1.5.1 has no notes"
    shown = Presented(window, whats_new)
    assert releasenotes.NO_NOTES in labels(shown.dialog)
    assert "1.5.1" not in labels(shown.dialog), "a version with no notes gets no empty heading"


def test_every_version_with_notes_says_nothing_is_missing(window):
    shown = Presented(window, covering(METAINFO, "1.4.0", "1.5.0"))
    assert releasenotes.NO_NOTES not in labels(shown.dialog)


# ---------- the buttons ----------


def test_got_it_is_the_suggested_button_with_its_label(window):
    shown = Presented(window, covering(METAINFO, "1.4.0", "1.5.0"))
    got_it = shown.dialog.got_it
    assert got_it.get_label() == whatsnewdialog.GOT_IT, "always labeled, never a color alone"
    assert got_it.has_css_class("suggested-action"), "it follows the accent color"


def test_see_release_notes_carries_the_outside_link_glyph_and_opens_the_page(window):
    shown = Presented(window, covering(METAINFO, "1.4.0", "1.5.0"))
    content = next(w for w in _descendants(shown.dialog) if isinstance(w, Adw.ButtonContent))
    assert content.get_label() == whatsnewdialog.SEE_RELEASE_NOTES
    assert content.get_icon_name() == whatsnewdialog.LINK_ICON
    button = content.get_parent()
    assert isinstance(button, Gtk.Button)
    button.emit("clicked")
    assert shown.pages == ["release page"]
    assert shown.closes == 0, "the notes stay open beside the page"


def test_got_it_closes_the_dialog_once(window):
    shown = Presented(window, covering(METAINFO, "1.4.0", "1.5.0"))
    shown.dialog.got_it.emit("clicked")
    spin_until(lambda: shown.closes, "the dialog closing")
    assert shown.closes == 1, "the launch's next step runs once"


def test_escape_and_the_close_button_act_as_got_it(window):
    shown = Presented(window, covering(METAINFO, "1.4.0", "1.5.0"))
    assert shown.dialog.get_can_close(), "Escape and the close button close it"
    shown.dialog.close()  # what both do
    spin_until(lambda: shown.closes, "the dialog closing")
    assert shown.closes == 1


# ---------- claiming, then showing ----------


class Launch:
    """One launch's "What's new" step, with a window, its toasts and the pages it opened."""

    def __init__(self, window: Adw.ApplicationWindow, install: Install | None, running: str):
        self.toasts: list[tuple[str, str]] = []
        self.pages: list[str] = []
        self.done = 0
        self.claimed: list[WhatsNew] = []
        whatsnewdialog.offer(
            window,
            install,
            METAINFO,
            Version.parse(running),
            self.pages.append,
            lambda text, button, clicked, timeout: self.toasts.append((text, button)),
            self._done,
            self.claimed.append,
        )

    def _done(self) -> None:
        self.done += 1


def dialogs(window: Adw.ApplicationWindow) -> list[Gtk.Widget]:
    return [w for w in _descendants(window) if isinstance(w, WhatsNewDialog)]


def test_the_first_launch_after_an_update_shows_it_and_the_next_does_not(window):
    upgraded = Install(APPIMAGE, Version(1, 4, 0))
    Launch(window, upgraded, "1.6.0")
    spin_until(lambda: dialogs(window), "the dialog")
    dialogs(window)[0].force_close()  # type: ignore[attr-defined]
    spin_until(lambda: not dialogs(window), "the dialog closing")
    again = Launch(window, upgraded, "1.6.0")
    spin_until(lambda: again.done, "the second launch's step")
    assert not dialogs(window), "it was recorded when shown, so it shows once"


def test_a_launch_whose_versions_have_no_notes_shows_the_toast(window):
    launch = Launch(window, Install(APPIMAGE, Version(1, 5, 0)), "1.5.1")
    spin_until(lambda: launch.done, "the step")
    assert launch.toasts == [("Updated to 1.5.1", whatsnewdialog.SEE_RELEASE_NOTES)]
    assert not dialogs(window)


def test_the_launch_s_next_step_hears_whether_it_follows_an_update(window):
    """GPU support's toast after an update reads it (app.Window.offer_gpu_updates)."""
    launch = Launch(window, Install(APPIMAGE, Version(1, 5, 0)), "1.5.1")
    spin_until(lambda: launch.done, "the step")
    assert [claim.show for claim in launch.claimed] == [whatsnew.Show.TOAST]


def test_an_install_that_never_shows_it_moves_the_launch_on_at_once(window):
    launch = Launch(window, None, "1.6.0")
    assert launch.done == 1, "a checkout's launch goes straight to the banner"


# ---------- the banner waits for the launch's dialogs ----------


@pytest.fixture
def release() -> Iterator[ReleaseServer]:
    server = ReleaseServer("v1.6.0", {}, metainfo=METAINFO.read_bytes())
    yield server
    server.close()


def test_the_banner_waits_until_the_launch_s_dialogs_are_done(window, release):
    panel = updatepanel.UpdatePanel(
        window,
        InstallKind.WINDOWS_RELEASE,
        Version(1, 4, 0),
        {},
        lambda **values: None,
        lambda text: None,
        {updates.ORIGIN_ENV: release.origin},
    )
    try:
        panel.hold_banner()
        panel.start()
        spin_until(lambda: panel.updates.marker() is not None, "the launch check")
        assert not panel.banner.get_revealed(), "What's new is still up"
        panel.release_banner()
        assert panel.banner.get_revealed(), "the check found 1.6.0, so the banner comes up now"
    finally:
        panel.stop()


def _descendants(widget: Gtk.Widget) -> Iterator[Gtk.Widget]:
    child = widget.get_first_child()
    while child is not None:
        yield child
        yield from _descendants(child)
        child = child.get_next_sibling()
