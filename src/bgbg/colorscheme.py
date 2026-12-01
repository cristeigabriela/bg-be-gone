"""Light, dark, or the system's: the window's color scheme, and the menu row that picks it.

The row is the one GNOME apps put at the top of their main menu (Text Editor,
Loupe): three circles, Follow system, Light and Dark, each a radio button for
one state of a window action. Choosing one sets libadwaita's style manager
and is remembered in settings.json.
"""

from __future__ import annotations

import enum
from collections.abc import Callable

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gio, GLib, GObject, Gtk  # noqa: E402

SETTING = "color_scheme"  # its settings.json key
ACTION = "color-scheme"  # the window's action: its state is a Scheme's value
MENU_ITEM = "color-scheme"  # the menu's custom item the row fills


class Scheme(enum.Enum):
    """The window's color scheme, as settings.json remembers it."""

    FOLLOW = "follow"  # the system's light or dark
    LIGHT = "light"
    DARK = "dark"


_ADW_SCHEME = {
    Scheme.FOLLOW: Adw.ColorScheme.DEFAULT,
    Scheme.LIGHT: Adw.ColorScheme.FORCE_LIGHT,
    Scheme.DARK: Adw.ColorScheme.FORCE_DARK,
}

# Each circle's name, for its tooltip and screen readers, as GNOME apps word them.
_NAMES = {
    Scheme.FOLLOW: "Follow system style",
    Scheme.LIGHT: "Light style",
    Scheme.DARK: "Dark style",
}


def remembered(value: object) -> Scheme:
    """The scheme a settings.json value names: Follow system when it's missing or unknown."""
    try:
        return Scheme(value)
    except ValueError:
        return Scheme.FOLLOW


def apply(scheme: Scheme) -> None:
    """Show every window in ``scheme``."""
    Adw.StyleManager.get_default().set_color_scheme(_ADW_SCHEME[scheme])


def action(start: Scheme, remember: Callable[[Scheme], None]) -> Gio.SimpleAction:
    """The window's color-scheme action, in ``start``, which it applies now.

    Each change applies the new scheme, then hands it to ``remember``;
    applying ``start`` remembers nothing.
    """
    apply(start)
    state = Gio.SimpleAction.new_stateful(
        ACTION, GLib.VariantType.new("s"), GLib.Variant.new_string(start.value)
    )

    def change(act: Gio.SimpleAction, value: GLib.Variant) -> None:
        scheme = remembered(value.get_string())
        act.set_state(GLib.Variant.new_string(scheme.value))
        apply(scheme)
        remember(scheme)

    state.connect("change-state", change)
    return state


def switcher() -> Gtk.Widget:
    """The menu's row of circles; each sets the window's color-scheme action to its scheme."""
    row = Gtk.Box(halign=Gtk.Align.CENTER, spacing=18, css_classes=["scheme-switcher"])
    for scheme in Scheme:
        circle = Gtk.CheckButton(
            action_name=f"win.{ACTION}",
            action_target=GLib.Variant.new_string(scheme.value),
            tooltip_text=_NAMES[scheme],
            css_classes=[scheme.value],
        )
        circle.update_property([Gtk.AccessibleProperty.LABEL], [_NAMES[scheme]])
        if scheme is Scheme.FOLLOW:
            # Where the system has no light or dark of its own (a desktop with
            # no portal), following it can't mean anything, as in GNOME's apps.
            Adw.StyleManager.get_default().bind_property(
                "system-supports-color-schemes",
                circle,
                "visible",
                GObject.BindingFlags.SYNC_CREATE,
            )
        row.append(circle)
    return row


def menu_section() -> Gio.Menu:
    """The menu section that holds the row: a custom item ``switcher()`` fills."""
    item = Gio.MenuItem.new(None, None)
    item.set_attribute_value("custom", GLib.Variant.new_string(MENU_ITEM))
    section = Gio.Menu()
    section.append_item(item)
    return section
