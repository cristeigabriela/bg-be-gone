"""Widgets greyed out, each marked line one way: test_gpu_panel_scan.py must find them all.

Each marked line ends in a comment naming the finding the scan reports for it.
The unmarked ones only ever make a widget sensitive.
"""

from gi.repository import Gtk


def every_way(button: Gtk.Button, other: Gtk.Button) -> None:
    button.set_sensitive(False)  # scan: greyed out by set_sensitive()
    button.set_sensitive(other.get_sensitive())  # scan: greyed out by set_sensitive()
    button.set_sensitive(True)
    Gtk.Button(label="Set up", sensitive=False)  # scan: made greyed out
    Gtk.Button(label="Set up", sensitive=True)
    button.set_property("sensitive", False)  # scan: greyed out by its sensitive property
    button.set_property("sensitive", True)
    button.props.sensitive = other.get_sensitive()  # scan: greyed out by its sensitive property
    button.props.sensitive = True
