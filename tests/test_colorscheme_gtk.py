"""The main menu's color-scheme row: a choice sets libadwaita's style and is remembered.

These need GTK 4, libadwaita and a display; without them they skip. The UI
suite (tests/ui/test_window_ui.py) checks the same in the real window.
"""

from __future__ import annotations

from pathlib import Path

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    gi.require_version("Adw", "1")
except ValueError:
    pytest.skip("GTK 4 or libadwaita is missing", allow_module_level=True)
from gi.repository import Adw, Gdk, Gio, Gtk  # noqa: E402

if not Gtk.init_check() or Gdk.Display.get_default() is None:
    pytest.skip("no display to build GTK widgets on", allow_module_level=True)
Adw.init()

import colorscheme  # noqa: E402
import settings  # noqa: E402
from colorscheme import Scheme  # noqa: E402


@pytest.fixture(autouse=True)
def _follow_system_after():
    """The style manager is one for the whole process: each test leaves it as it found it."""
    yield
    Adw.StyleManager.get_default().set_color_scheme(Adw.ColorScheme.DEFAULT)


class Launch:
    """One launch's window, as far as the scheme goes: the menu's row and the action,
    restored from settings.json and saving to it as app.Window does."""

    def __init__(self, path: Path) -> None:
        self.writer = settings.Writer(path, delay_s=0.0)
        start = colorscheme.remembered(settings.load(path).get(colorscheme.SETTING))
        actions = Gio.SimpleActionGroup()
        actions.add_action(
            colorscheme.action(
                start, lambda scheme: self.writer.set(**{colorscheme.SETTING: scheme.value})
            )
        )
        self.row = colorscheme.switcher()
        self.row.insert_action_group("win", actions)

    def circle(self, scheme: Scheme) -> Gtk.CheckButton:
        circles = [c for c in _children(self.row) if c.has_css_class(scheme.value)]
        assert len(circles) == 1, f"the row has no one {scheme.value} circle"
        circle = circles[0]
        assert isinstance(circle, Gtk.CheckButton)
        return circle

    def quit(self) -> None:
        self.writer.close()


def _children(widget: Gtk.Widget) -> list[Gtk.Widget]:
    found = []
    child = widget.get_first_child()
    while child is not None:
        found.append(child)
        child = child.get_next_sibling()
    return found


def test_choosing_light_sets_the_style_and_a_relaunch_restores_it(tmp_path):
    path = tmp_path / "settings.json"
    manager = Adw.StyleManager.get_default()

    first = Launch(path)
    assert manager.get_color_scheme() == Adw.ColorScheme.DEFAULT, (
        "with nothing remembered, the window follows the system"
    )
    first.circle(Scheme.LIGHT).activate()  # what a click or Space on it does
    assert manager.get_color_scheme() == Adw.ColorScheme.FORCE_LIGHT, (
        "choosing Light shows the window light"
    )
    first.quit()
    assert settings.load(path)[colorscheme.SETTING] == "light", "Light is remembered"

    manager.set_color_scheme(Adw.ColorScheme.DEFAULT)  # a new process starts here
    second = Launch(path)
    assert manager.get_color_scheme() == Adw.ColorScheme.FORCE_LIGHT, (
        "the next launch opens light again"
    )
    assert second.circle(Scheme.LIGHT).get_active(), "the menu shows Light as the choice"
    second.quit()


def test_choosing_follow_system_again_goes_back_to_the_system(tmp_path):
    path = tmp_path / "settings.json"
    settings.update(path, **{colorscheme.SETTING: "dark"})
    launch = Launch(path)
    manager = Adw.StyleManager.get_default()
    assert manager.get_color_scheme() == Adw.ColorScheme.FORCE_DARK, "Dark was remembered"

    launch.circle(Scheme.FOLLOW).activate()
    launch.quit()
    assert manager.get_color_scheme() == Adw.ColorScheme.DEFAULT, (
        "Follow system hands the choice back to the system"
    )
    assert settings.load(path)[colorscheme.SETTING] == "follow", "and is remembered as such"


@pytest.mark.parametrize(
    ("stored", "scheme"),
    [
        # The usual: what the row saved.
        ("dark", Scheme.DARK),
        # No key yet, as on every install before this one.
        (None, Scheme.FOLLOW),
        # A hand-edited file: a name the app doesn't know.
        ("purple", Scheme.FOLLOW),
        # Or not a string at all.
        (["light"], Scheme.FOLLOW),
    ],
    ids=["saved", "missing", "unknown-name", "not-a-string"],
)
def test_a_remembered_value_names_a_scheme_or_follows_the_system(stored, scheme):
    assert colorscheme.remembered(stored) is scheme, "a value naming no scheme follows the system"
