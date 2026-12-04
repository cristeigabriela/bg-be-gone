"""The window's notice dialogs: notices.py's queue, drawn as `Adw.AlertDialog`s.

notices.py decides what each says and when it may show; this module only
presents the next one when the window has no other dialog up, and saves
which ones showed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw  # noqa: E402

import notices  # noqa: E402
from notices import Activity, Look, Notice, NoticeQueue, Remember, Screen  # noqa: E402


def alert(notice: Notice) -> Adw.AlertDialog:
    """``notice`` as an `Adw.AlertDialog`: its buttons left to right, Escape as Close."""
    dialog = Adw.AlertDialog(heading=notice.heading, body=notice.body)
    for response in notice.responses:
        dialog.add_response(response.id, response.label)
        if response.look is Look.SUGGESTED:
            dialog.set_response_appearance(response.id, Adw.ResponseAppearance.SUGGESTED)
    dialog.set_default_response(notice.suggested or notices.CLOSE)
    dialog.set_close_response(notices.CLOSE)
    return dialog


class NoticeDialogs:
    """One window's notice dialogs, one at a time, never over another dialog."""

    def __init__(
        self,
        window: Adw.ApplicationWindow,
        shown_before: Iterable[str],
        save_shown: Callable[[list[str]], None],
    ):
        """
        Args:
            shown_before: settings.json's notices.SHOWN_KEY.
            save_shown: saves that list anew once a notice that stays shown has shown.
        """
        self._window = window
        self._queue = NoticeQueue(shown_before)
        self._save_shown = save_shown
        # Another dialog on screen, and its "closed" handler: its close lets the next show.
        self._waiting_on: tuple[Adw.Dialog, int] | None = None
        self._launch_done: Callable[[], None] | None = None
        self.dialog: Adw.AlertDialog | None = None  # the one showing

    def add(self, notice: Notice) -> None:
        """Show ``notice`` once nothing is in its way; one seen already doesn't come back."""
        self._queue.add(notice)
        self._pump()

    def launch_step(self, done: Callable[[], None]) -> None:
        """The launch's step (whatsnew.LaunchQueue): the notices known by now, then done()."""
        self._queue.open()
        self._launch_done = done
        self._pump()

    def _pump(self) -> None:
        if self._waiting_on is not None:
            return  # its close pumps again
        visible = self._window.get_visible_dialog()
        if visible is not None and visible is not self.dialog:
            self._waiting_on = (visible, visible.connect("closed", self._other_closed))
            return
        notice = self._queue.next(Screen.FREE if visible is None else Screen.BUSY)
        if notice is None:
            if self._queue.activity is Activity.IDLE:
                self._end_launch_step()
            return
        dialog = alert(notice)
        dialog.connect("response", lambda _d, response: notice.answer(response))
        dialog.connect("closed", self._closed)
        self.dialog = dialog
        dialog.present(self._window)
        if notice.remember is Remember.ALWAYS:
            # Saved as it shows, so a crash can't show it again at every launch.
            self._save_shown(self._queue.saved())

    def _other_closed(self, dialog: Adw.Dialog) -> None:
        if self._waiting_on is not None and dialog is self._waiting_on[0]:
            dialog.disconnect(self._waiting_on[1])
            self._waiting_on = None
        self._pump()

    def _closed(self, dialog: Adw.Dialog) -> None:
        if dialog is self.dialog:
            self.dialog = None
            self._queue.closed()
        self._pump()

    def _end_launch_step(self) -> None:
        done, self._launch_done = self._launch_done, None
        if done is not None:
            done()
