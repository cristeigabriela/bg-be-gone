"""The "What's new" dialog the first launch after an update shows, and its toast.

whatsnew.py decides what shows, and records it; this module only draws it.

- **The dialog:** an `Adw.Dialog` titled with every covered version, their
  notes in a scrolled area, and See Release Notes beside Got It.
- **The toast:** "Updated to 1.5.0", with See Release Notes, when no covered
  version has notes.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gtk  # noqa: E402

import offmain  # noqa: E402
import plat  # noqa: E402
import releasenotes  # noqa: E402
import updatepanel  # noqa: E402
import whatsnew  # noqa: E402
from releasenotes import Release  # noqa: E402
from updates import Details, Version  # noqa: E402
from whatsnew import Install, Show, WhatsNew  # noqa: E402

_log = logging.getLogger("bgbg")

# The dialog's width in logical pixels: the notes read as lines, not a column.
WIDTH = 440
# The space around the title, the notes and the buttons, as libadwaita's dialogs keep it.
MARGIN = 24
SEE_RELEASE_NOTES = "See Release Notes"
GOT_IT = "Got It"
LINK_ICON = "adw-external-link-symbolic"
# The toast stays long enough to reach its button.
TOAST_S = 10


class WhatsNewDialog(Adw.Dialog):
    """The notes of every version since the last one this install ran.

    Got It, Escape and the close button all just close it: it was recorded as
    shown when it was presented (whatsnew.claim).
    """

    def __init__(self, whats_new: WhatsNew, open_release_page: Callable[[], None]):
        title = whatsnew.title(whats_new)
        super().__init__(title=title, content_width=WIDTH)

        heading = Gtk.Label(
            label=title,
            wrap=True,
            xalign=0,
            natural_wrap_mode=Gtk.NaturalWrapMode.WORD,
            css_classes=["title-2"],
            margin_start=MARGIN,
            margin_end=MARGIN,
            margin_bottom=12,
        )
        # Every covered entry: the update dialog's view leaves out those with
        # no notes, and ends with releasenotes.NO_NOTES when it did.
        self.notes = updatepanel.notes_view(Details(list(whats_new.covered), None, None, None))
        self.notes.set_margin_start(MARGIN)
        self.notes.set_margin_end(MARGIN)
        body = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        body.append(heading)
        body.append(self.notes)

        see = Gtk.Button(child=Adw.ButtonContent(icon_name=LINK_ICON, label=SEE_RELEASE_NOTES))
        see.connect("clicked", lambda *_: open_release_page())
        self.got_it = Gtk.Button(label=GOT_IT, css_classes=["suggested-action"])
        self.got_it.connect("clicked", lambda *_: self.close())
        buttons = Gtk.Box(
            spacing=12,
            halign=Gtk.Align.END,
            margin_start=MARGIN,
            margin_end=MARGIN,
            margin_top=MARGIN,
            margin_bottom=MARGIN,
        )
        buttons.append(see)
        buttons.append(self.got_it)

        view = Adw.ToolbarView()
        # The close button only: the title wraps in the body, which a header bar can't.
        view.add_top_bar(Adw.HeaderBar(show_title=False))
        view.set_content(body)
        view.add_bottom_bar(buttons)
        self.set_child(view)
        self.set_default_widget(self.got_it)
        self.set_focus(self.got_it)


def toast_text(whats_new: WhatsNew) -> str:
    """The toast's text, when no covered version has notes."""
    return f"Updated to {whats_new.running}"


# Shows a toast with a button: the window's toast(text, button, clicked, timeout=...).
Toast = Callable[..., object]


def offer(
    parent: Gtk.Widget,
    install: Install | None,
    metainfo: Path | None,
    running: Version,
    open_release_page: Callable[[str], None],
    toast: Toast,
    done: Callable[[], None],
    claimed_as: Callable[[WhatsNew], None] = lambda _: None,
) -> None:
    """The launch's "What's new" step: claim it off the GTK thread, then show what it says.

    ``done`` runs once the dialog closes, or at once when only a toast shows,
    or nothing.

    Args:
        install: whatsnew.install_of's; None for an install that never shows it.
        metainfo: the notes this install ships (whatsnew.metainfo_path).
        open_release_page: opens a tag's release page (UpdatePanel.open_release_page).
        claimed_as: gets the claim's answer, before anything shows: whether
            this launch follows an update.
    """
    if install is None:
        done()
        return
    root = Path(plat.state_dir())

    def work() -> WhatsNew:
        return whatsnew.claim(root, install, running, read_releases(metainfo))

    def claimed(got: WhatsNew | Exception) -> None:
        if isinstance(got, Exception):
            if isinstance(got, whatsnew.WhatsNewError):
                _log.warning("not showing what's new: %s", got)
            else:
                _log.error("claiming what's new failed", exc_info=got)
            done()
            return
        claimed_as(got)
        if got.show is Show.DIALOG:
            tag = f"v{got.running}"
            dialog = WhatsNewDialog(got, lambda: open_release_page(tag))
            dialog.connect("closed", lambda *_: done())
            dialog.present(parent)
            return
        elif got.show is Show.TOAST:
            tag = f"v{got.running}"
            toast(
                toast_text(got), SEE_RELEASE_NOTES, lambda: open_release_page(tag), timeout=TOAST_S
            )
        done()

    offmain.run(work, claimed)


def read_releases(metainfo: Path | None) -> list[Release]:
    """The entries of the metainfo this install ships; none if it has none, or it can't be read."""
    if metainfo is None:
        return []
    try:
        return releasenotes.parse(metainfo.read_bytes())
    except (OSError, releasenotes.ReleaseNotesError) as err:
        _log.warning("can't read the release notes in %s: %s", metainfo, err)
        return []
