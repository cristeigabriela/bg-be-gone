"""Menus made outside menus.py, each line one way: test_menus_scan.py must find them all.

Each marked line ends in a comment naming the finding the scan reports for it.
"""

from gi.repository import Gio, Gtk


def every_way(parent: Gtk.Widget, button: Gtk.MenuButton, model: Gio.MenuModel) -> None:
    menu = Gtk.PopoverMenu()  # scan: PopoverMenu made
    menu.set_parent(parent)
    other = Gtk.PopoverMenu.new_from_model(model)  # scan: PopoverMenu made
    other.set_parent(parent)
    menu.set_menu_model(model)  # scan: menu model set
    menu.popup()  # scan: popup() called
    button.set_menu_model(model)  # scan: menu model set
    Gtk.MenuButton(menu_model=model)  # scan: menu model set
