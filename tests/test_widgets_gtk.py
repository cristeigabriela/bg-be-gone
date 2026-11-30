"""The shared action bar's GTK widgets, on a real window.

These need GTK 4, libadwaita and a display; without them they skip.
"""

from __future__ import annotations

import time

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    gi.require_version("Graphene", "1.0")
    gi.require_version("Adw", "1")
except ValueError:
    pytest.skip("GTK 4 or libadwaita is missing", allow_module_level=True)
from gi.repository import Adw, Gdk, GLib, Graphene, Gtk  # noqa: E402

if not Gtk.init_check() or Gdk.Display.get_default() is None:
    pytest.skip("no display to build GTK widgets on", allow_module_level=True)
Adw.init()

from widgets import action_bar  # noqa: E402

DEADLINE_S = 10.0


def spin(until, failure="the window didn't get there in time", deadline=DEADLINE_S):
    """Run the main loop until ``until()`` holds, or fail with `failure` at the deadline."""
    end = time.monotonic() + deadline
    context = GLib.MainContext.default()
    while not until():
        if time.monotonic() > end:
            raise AssertionError(failure)
        context.iteration(False)
        time.sleep(0.005)  # a poll interval, as test_segment_page_gtk.py's spin()


def drawn(window, widget):
    """What `widget` draws on its frame clock's current frame, as PNG bytes.

    None while it draws nothing, as a spinner can on the frame it starts.
    """
    width, height = widget.get_width(), widget.get_height()
    snapshot = Gtk.Snapshot()
    Gtk.WidgetPaintable.new(widget).snapshot(snapshot, width, height)
    node = snapshot.to_node()
    if node is None:
        return None
    texture = window.get_renderer().render_texture(node, Graphene.Rect().init(0, 0, width, height))
    return texture.save_to_png_bytes().get_data()


def allocated(widget):
    return widget.get_width(), widget.get_height()


def next_frame(window):
    """Run the main loop until `window` paints one more frame, laid out first."""
    clock = window.get_frame_clock()
    painted = []  # the frame's counter, once it's painted
    handler = clock.connect("after-paint", lambda clock: painted.append(clock.get_frame_counter()))
    clock.request_phase(Gdk.FrameClockPhase.AFTER_PAINT)
    spin(lambda: painted, "the window painted no frame")
    clock.disconnect(handler)


@pytest.fixture
def window():
    win = Gtk.Window()
    yield win
    win.destroy()


def test_the_busy_spinner_still_turns_after_its_page_was_hidden_and_shown(window):
    """Generate after a visit to another page shows a spinner that moves.

    Gtk.Spinner (GTK 4.24) pauses when unmapped and never resumes, so it
    draws one still, full ring for as long as it runs.
    """
    bar, _status, spinner = action_bar()
    pages = Gtk.Stack()
    pages.add_named(bar, "single")
    pages.add_named(Gtk.Label(label="another page"), "batch")
    window.set_child(pages)
    window.present()
    spin(spinner.get_mapped)
    pages.set_visible_child_name("batch")
    spin(lambda: not spinner.get_mapped())
    pages.set_visible_child_name("single")
    spin(spinner.get_mapped)

    spinner.start()
    spin(lambda: drawn(window, spinner) is not None, "the started spinner drew nothing")
    first = drawn(window, spinner)
    # Any later picture that differs is a turn; a frozen ring never gives one.
    spin(
        lambda: drawn(window, spinner) not in (None, first),
        "the spinner drew the same picture for %g s: it's frozen, not turning" % DEADLINE_S,
    )


def test_starting_and_stopping_the_busy_spinner_leaves_the_bar_as_it_was(window):
    """The bar keeps its height and the spinner its slot, busy or not.

    The page below the bar expands, so a spinner that asked to expand would
    take half the page's height for the bar while it runs.
    """
    bar, _status, spinner = action_bar()
    page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
    page.append(bar)
    page.append(Gtk.Box(vexpand=True))
    window.set_default_size(600, 400)
    window.set_child(page)
    window.present()
    spin(lambda: bar.get_height() > 0)
    idle = allocated(bar), allocated(spinner)

    spinner.start()
    next_frame(window)
    assert (allocated(bar), allocated(spinner)) == idle, "start moved the bar or its spinner slot"
    spinner.stop()
    next_frame(window)
    assert (allocated(bar), allocated(spinner)) == idle, "stop moved the bar or its spinner slot"
