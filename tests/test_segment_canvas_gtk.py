"""The Segment canvas's motion: it runs on the frame clock only while something moves,
Find all shimmers, and the still layers are drawn once, not on every pointer move.

These need GTK 4, libadwaita and a display; without them they skip.
"""
from __future__ import annotations

import time
from enum import Enum

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
except ValueError:
    pytest.skip("GTK 4 is missing", allow_module_level=True)
from gi.repository import GdkPixbuf, GLib, Gtk  # noqa: E402

if not Gtk.init_check():
    pytest.skip("no display to build GTK widgets on", allow_module_level=True)

from test_segment_page_gtk import HEIGHT, WIDTH, Host, found_all, spin, strip_record  # noqa: E402

import segment_motion as motion  # noqa: E402
from segment_canvas import Movement, _Caching, _Renderer, _Slot  # noqa: E402
from segment_document import Eye  # noqa: E402
from segment_page import SegmentPage, Visibility  # noqa: E402

class _Pointer:
    """What a motion controller reports: no keys held."""

    def get_current_event_state(self):
        return 0


def _frames(ms: float) -> None:
    """Run the main loop for ``ms``, so the frame clock ticks and the canvas draws."""
    end = time.monotonic() + ms / 1000.0
    context = GLib.MainContext.default()
    while time.monotonic() < end:
        context.iteration(False)
        time.sleep(0.002)


def _hover(canvas, x: float, y: float) -> None:
    spin(lambda: canvas.image_to_widget(x, y) is not None)
    at = canvas.image_to_widget(x, y)
    canvas._on_motion(_Pointer(), *at)


def found_all_reply(page, host, tmp_path):
    """Answer the Find all already sent, as found_all does."""
    (rid, _request), = host.requests("seg_everything")
    objects = [strip_record(tmp_path, "person", 0, 40), strip_record(tmp_path, "shirt", 10, 10)]
    page.on_reply(rid, {"type": "seg_objects", "objects": objects, "id": rid})
    # The reply's crops are read off the GTK thread: its rows land a moment later.
    spin(lambda: page.binding.document.order
         and page.binding.pointer.doc is page.binding.document)


@pytest.fixture
def page(tmp_path):
    """The Segment page in a window, with a grey photo open, as test_segment_page_gtk's."""
    host = Host(str(tmp_path))
    page = SegmentPage(host)
    page.restore()
    window = Gtk.Window(child=page.widget)
    window.set_default_size(1200, 700)
    window.present()
    pixbuf = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, False, 8, WIDTH, HEIGHT)
    pixbuf.fill(0x808080FF)
    page.show_source(pixbuf)
    page.page_shown(Visibility.SHOWN)
    yield page, host
    window.destroy()


@pytest.fixture
def animations():
    """Motion allowed for the test, as the user's settings would have it; restored after."""
    settings = Gtk.Settings.get_default()
    was = settings.get_property("gtk-enable-animations")
    reduced = settings.get_property("gtk-interface-reduced-motion")
    settings.set_property("gtk-enable-animations", True)
    settings.set_property("gtk-interface-reduced-motion", Gtk.ReducedMotion.NO_PREFERENCE)
    yield settings
    settings.set_property("gtk-enable-animations", was)
    settings.set_property("gtk-interface-reduced-motion", reduced)


class Stillness(Enum):
    """The setting that asks for no motion."""

    ANIMATIONS_OFF = "animations off"
    REDUCED_MOTION = "reduced motion"


def test_the_tick_runs_while_a_target_is_hovered_and_stops_once_nothing_moves(
        page, tmp_path, animations):
    page, host = page
    found_all(page, host, tmp_path)
    canvas = page.canvas
    _frames(motion.REVEAL_MS + 100)
    _hover(canvas, 5.5, 0.5)
    _frames(200)
    assert canvas._tick_id, "the target's ants march for as long as it's hovered"
    canvas._on_leave(None)
    _frames(motion.MORPH_MS + 200)
    assert not canvas._tick_id, "with no target and the outline gone, the canvas sleeps"


def test_a_hovered_target_settles_into_steady_motion_once_its_sweep_ends(
        page, tmp_path, animations):
    page, host = page
    found_all(page, host, tmp_path)
    canvas = page.canvas
    _frames(motion.REVEAL_MS + 100)
    _hover(canvas, 5.5, 0.5)
    _frames(20)
    assert canvas.movement() is Movement.CHANGING, "the outline sweeps in first"
    _frames(motion.MORPH_MS + 150)
    assert canvas.movement() is Movement.STEADY, \
        "then only the ants and the glow loop: tools waiting for idle don't wait on them"
    canvas._on_leave(None)
    _frames(motion.MORPH_MS + 150)
    assert canvas.movement() is Movement.STILL


@pytest.mark.parametrize("stillness", [
    # GTK's own switch.
    pytest.param(Stillness.ANIMATIONS_OFF, id="animations-off"),
    # What GTK 4.24 sets from Windows' "Animation effects" switch.
    pytest.param(Stillness.REDUCED_MOTION, id="reduced-motion"),
])
def test_with_motion_turned_off_nothing_ticks(page, tmp_path, animations, stillness):
    page, host = page
    found_all(page, host, tmp_path)
    if stillness is Stillness.ANIMATIONS_OFF:
        animations.set_property("gtk-enable-animations", False)
    else:
        animations.set_property("gtk-interface-reduced-motion", Gtk.ReducedMotion.REDUCE)
    canvas = page.canvas
    _hover(canvas, 5.5, 0.5)
    _frames(150)
    assert not canvas._tick_id, "no motion asked for: the ants hold still, so nothing redraws"


def test_find_all_shimmers_until_its_masks_arrive(page, tmp_path, animations):
    page, host = page
    canvas = page.canvas
    page.find_all()
    _frames(50)
    assert canvas._scanning and canvas._tick_id, "Find all sweeps its shimmer over Source"
    found_all_reply(page, host, tmp_path)
    _frames(motion.REVEAL_MS + 150)
    assert not canvas._scanning, "the masks are in: the shimmer stops"
    assert not canvas._tick_id, "and with the reveal over, nothing else moves"


def test_the_still_layers_are_drawn_once_while_the_pointer_moves(page, tmp_path, animations):
    page, host = page
    person, _shirt = found_all(page, host, tmp_path)
    canvas = page.canvas
    page.binding.set_eye(person, Eye.ON)
    spin(lambda: page.binding.pointer.doc is page.binding.document)
    _frames(motion.POP_MS + 150)
    still = canvas._layers.get(_Slot.OVERLAY)
    assert still is not None and still.texture is not None, "the still outlines are cached"
    for x in (2.5, 12.5, 30.5, 45.5):
        _hover(canvas, x, 0.5)
        _frames(40)
    assert canvas._layers.get(_Slot.OVERLAY) is still, \
        "pointer moves change only the moving layers; the still ones are reused"


def test_a_keep_draws_the_still_layers_again(page, tmp_path, animations):
    page, host = page
    person, shirt = found_all(page, host, tmp_path)
    canvas = page.canvas
    _frames(motion.REVEAL_MS + 100)
    before = canvas._layers.get(_Slot.OVERLAY)
    page.binding.set_eye(shirt, Eye.ON)
    spin(lambda: page.binding.pointer.doc is page.binding.document)
    _frames(motion.POP_MS + 150)
    assert canvas._layers.get(_Slot.OVERLAY) is not before, \
        "a kept object changes the still outlines and the dim, so they are drawn again"


def test_find_all_moves_the_footer_bar_and_fades_it_out_when_its_masks_arrive(page, tmp_path):
    page, host = page
    page.find_all()
    (rid, _request), = host.requests("seg_everything")
    page.on_reply(rid, {"type": "seg_progress", "phase": "points", "done": 3, "total": 16,
                        "id": rid})
    assert host.footer_progress == [(3, 16)], "the footer bar counts Find all's points"
    found_all_reply(page, host, tmp_path)
    assert host.footer_progress[-1] is None, "Find all is done: the bar fades out"


class _FailingRenderer:
    """A renderer that can't make textures, as a lost GL context leaves one."""

    def render_texture(self, node, viewport):
        raise GLib.Error("gdk_gl_context_make_current() failed")


def test_a_renderer_that_cant_cache_layers_still_gets_them_drawn(page, tmp_path, monkeypatch):
    page, host = page
    person, _shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    spin(lambda: page.binding.pointer.doc is page.binding.document)
    canvas = page.canvas
    spin(lambda: canvas.get_width() > 0)
    _frames(motion.POP_MS + 150)
    monkeypatch.setattr(canvas, "_renderer", lambda: (_FailingRenderer(), _Renderer.GPU))
    canvas._layers.clear()
    snapshot = Gtk.Snapshot()
    canvas.do_snapshot(snapshot)
    node = snapshot.to_node()
    assert canvas._caching is _Caching.BROKEN, "a failed texture turns caching off"
    assert node is not None and "MaskNode" in repr(_kinds(node)), \
        "the dim and the outlines are drawn directly instead of left out"


def _kinds(node):
    """Every node type in a render node tree."""
    found = [type(node).__name__]
    for name in ("get_child", "get_source", "get_mask"):
        child = getattr(node, name, None)
        if callable(child):
            try:
                found += _kinds(child())
            except TypeError:
                pass
    if hasattr(node, "get_n_children"):
        for index in range(node.get_n_children()):
            found += _kinds(node.get_child(index))
    return found

