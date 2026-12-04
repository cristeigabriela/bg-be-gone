"""Every popover menu in the app is made here, so each opens at its content's full size.

GtkPopoverMenu, left to itself, opened Segment's menus scrolling both ways
with their keys and section titles clipped (below). A menu made anywhere
else would bring that back, so tests/test_menus_scan.py fails on any
PopoverMenu, popup() or menu model set outside this module.

- `context_menu` and `popup_at`: a right-click menu on a widget.
- `menu_button` and `set_menu`: a MenuButton's menu.
"""

from __future__ import annotations

import enum
import logging
from collections.abc import Iterator
from typing import Any

from gi.repository import Gdk, Gio, GLib, Gtk

_log = logging.getLogger("bgbg")


class Fit(enum.Enum):
    """Whether a menu was set to open at its content's full size."""

    FITTED = "fitted"
    # GTK's PopoverMenu no longer has the ScrolledWindow and Stack inside that `fit` sets:
    # the menu keeps GTK's own sizing, which clipped.
    GTK_CHANGED = "gtk-changed"


def context_menu(parent: Gtk.Widget) -> Gtk.PopoverMenu:
    """A right-click menu on `parent`, opened by `popup_at`."""
    menu = Gtk.PopoverMenu(has_arrow=False)
    # It opens from the pointer's corner, as a context menu does, not centred on it.
    menu.set_halign(Gtk.Align.START)
    menu.set_parent(parent)
    fit(menu)
    return menu


def popup_at(menu: Gtk.PopoverMenu, model: Gio.MenuModel, x: float, y: float) -> None:
    """Open `menu` with `model`, from `x, y` in its parent, once GTK has built its rows."""
    menu.set_menu_model(model)
    rect = Gdk.Rectangle()
    rect.x, rect.y, rect.width, rect.height = int(x), int(y), 1, 1
    menu.set_pointing_to(rect)
    # HACK: GTK adds a new model's separators and section titles in an idle at default
    # priority (GtkMenuSectionBox; https://gitlab.gnome.org/GNOME/gtk/-/issues/5436).
    # On Windows the popup takes its size when it opens and doesn't grow after.
    #
    # From a lower-priority idle it opens with them all. The real fix is upstream: GTK
    # building them when the model is set.
    GLib.idle_add(_popup_when_built, menu, priority=GLib.PRIORITY_DEFAULT_IDLE)


def menu_button(model: Gio.MenuModel, **props: Any) -> Gtk.MenuButton:
    """A MenuButton (`props` are its properties) whose menu holds `model`."""
    button = Gtk.MenuButton(**props)
    set_menu(button, model)
    return button


def set_menu(button: Gtk.MenuButton, model: Gio.MenuModel) -> None:
    """Give `button` a menu holding `model`.

    MenuButton's own menu_model makes a PopoverMenu that `fit` never saw.
    """
    menu = Gtk.PopoverMenu.new_from_model(model)
    fit(menu)
    button.set_popover(menu)


def fit(menu: Gtk.PopoverMenu) -> Fit:
    """Make `menu` open, and stay, at the full width and height of its content.

    A new model keeps it: the ScrolledWindow and Stack it sets outlive models.
    """
    scrolled = [w for w in _descendants(menu) if isinstance(w, Gtk.ScrolledWindow)]
    stacks = [w for w in _descendants(menu) if isinstance(w, Gtk.Stack)]
    if not scrolled or not stacks:
        _log.warning("GtkPopoverMenu's ScrolledWindow or Stack is gone: menus may clip")
        return Fit.GTK_CHANGED
    # HACK: GtkPopoverMenu puts its pages in a Stack in a ScrolledWindow of its own,
    # which scrolls sideways (hscrollbar AUTOMATIC) instead of growing, and keys and
    # section titles were clipped. Never scrolling sideways makes the menu at least as
    # wide as its widest page.
    #
    # A page taller than the one it opened on (a long submenu) scrolled too: the popup
    # is sized only when presented, and GTK leaves presenting it again to the parent.
    # It's presented again once the Stack settles on the new page. The real fix is
    # upstream: GtkPopoverMenu sizing its popup to its content itself.
    for window in scrolled:
        window.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        window.set_propagate_natural_width(True)
        window.set_propagate_natural_height(True)
        window.get_vadjustment().connect("changed", _on_height_changed, window, menu)
    for stack in stacks:
        stack.connect("notify::transition-running", _on_page_settled, menu)
    return Fit.FITTED


def _on_page_settled(stack: Gtk.Stack, _pspec: Any, menu: Gtk.PopoverMenu) -> None:
    if not stack.get_transition_running():
        _present_again(menu)


def _on_height_changed(
    adjustment: Gtk.Adjustment, window: Gtk.ScrolledWindow, menu: Gtk.PopoverMenu
) -> None:
    """Make room beside the rows for a classic scrollbar, only while one shows.

    Only a menu taller than the screen's room scrolls. With GTK's gtk-overlay-scrolling
    off, GTK draws a classic scrollbar there, over 15 px of the rows' right edge, unless
    the policy is ALWAYS, which asks for its width.

    That setting comes from GTK's settings.ini on Windows, and from GNOME's own setting
    on Linux. GTK 4.24 holds no lookup of Windows' "Always show scrollbars"; whether
    that toggle reaches it is unchecked.
    """
    settings = Gtk.Settings.get_default()
    overlay = (
        window.get_overlay_scrolling()
        and settings is not None
        and settings.get_property("gtk-overlay-scrolling")
    )
    scrolls = adjustment.get_upper() > adjustment.get_page_size()
    wanted = Gtk.PolicyType.ALWAYS if scrolls and not overlay else Gtk.PolicyType.AUTOMATIC
    if window.get_policy()[1] != wanted:
        window.set_policy(Gtk.PolicyType.NEVER, wanted)
        # HACK: this runs inside the menu's layout. Presenting now keeps the popup open
        # (without it, the resize the policy queued closes it), but sizes it as it was
        # measured before the policy changed: the rows end under the bar.
        #
        # Presenting once more after this layout gives it the bar's width. The real fix
        # is upstream: GtkPopoverMenu sizing its popup to its content itself.
        _present_again(menu)
        GLib.idle_add(_present_again_later, menu)


def _present_again(menu: Gtk.PopoverMenu) -> None:
    """Size the open popup to its content again, as a MenuButton does on each layout."""
    if menu.get_mapped():
        menu.queue_resize()
        menu.present()


def _present_again_later(menu: Gtk.PopoverMenu) -> bool:
    _present_again(menu)
    return GLib.SOURCE_REMOVE


def _popup_when_built(menu: Gtk.PopoverMenu) -> bool:
    # Gone from the screen since the click (its window closed): popping up from a parent
    # with no window crashed GTK.
    parent = menu.get_parent()
    if parent is not None and parent.get_mapped():
        menu.popup()
    return GLib.SOURCE_REMOVE


def _descendants(widget: Gtk.Widget) -> Iterator[Gtk.Widget]:
    """Every widget under `widget`, depth first."""
    child = widget.get_first_child()
    while child is not None:
        yield child
        yield from _descendants(child)
        child = child.get_next_sibling()
