"""The automation server (automation.py) over its socket, against a small window.

These need GTK 4 and a display; without them they skip. On Windows they run
on a hidden desktop as well as on the user's, since input is posted to the
window itself: nothing here moves the real mouse or takes the focus.
"""

from __future__ import annotations

import json
import socket
import sys
import threading
import time

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    gi.require_version("GdkPixbuf", "2.0")
except ValueError:
    pytest.skip("GTK 4 is missing", allow_module_level=True)
from gi.repository import Gdk, GdkPixbuf, GLib, Gtk  # noqa: E402

if not Gtk.init_check() or Gdk.Display.get_default() is None:
    pytest.skip("no display to build GTK widgets on", allow_module_level=True)
if sys.platform != "win32":
    pytest.skip("input is posted as Win32 messages", allow_module_level=True)

import automation  # noqa: E402
import rawpng  # noqa: E402
from viewer import ImageView  # noqa: E402

DEADLINE_S = 20.0
IMAGE_W, IMAGE_H = 100, 50
POPOVER_W, POPOVER_H = 120, 80
SWATCH = (1.0, 0.0, 1.0)  # magenta: nothing else in the window is
SWATCH_BYTES = bytes([255, 0, 255])  # SWATCH as an RGB pixel


def spin(until, deadline=DEADLINE_S):
    end = time.monotonic() + deadline
    context = GLib.MainContext.default()
    while not until():
        if time.monotonic() > end:
            raise AssertionError("didn't get there in time")
        context.iteration(False)
        time.sleep(0.002)


def run_main_loop(seconds):
    """Let GTK lay out and paint for ``seconds``."""
    end = time.monotonic() + seconds
    spin(lambda: time.monotonic() > end)


class Seen:
    """What the window's controllers saw."""

    def __init__(self):
        self.clicks = 0
        self.drag: list[tuple[str, float, float, Gdk.ModifierType]] = []
        self.motion: list[tuple[float, float]] = []
        self.scroll: list[float] = []
        self.keys: list[tuple[int, Gdk.ModifierType]] = []


class Target:
    """A window with a button, a switch, an image canvas and an input pad."""

    def __init__(self):
        self.seen = Seen()
        self.reasons: list[str] = []
        self._window = Gtk.Window(title="automation test")
        self._window.set_default_size(700, 300)
        box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        side = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.button = Gtk.Button(label="Press me")
        self.button.connect("clicked", self._clicked)
        side.append(self.button)
        self.switch = Gtk.Switch()
        side.append(self.switch)
        box.append(side)
        self.canvas = ImageView()
        self.canvas.set_size_request(4 * IMAGE_W, 4 * IMAGE_H)
        # Exactly 4 times the image, so it fills the canvas with no letterbox.
        self.canvas.set_valign(Gtk.Align.START)
        self.canvas.set_halign(Gtk.Align.START)
        pixbuf = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, False, 8, IMAGE_W, IMAGE_H)
        assert pixbuf is not None, "GdkPixbuf returns None only when out of memory"
        pixbuf.fill(0x3366CCFF)
        self.canvas.set_pixbuf(pixbuf)
        box.append(self.canvas)
        self.pad = Gtk.DrawingArea()
        self.pad.set_size_request(200, 200)
        self.pad.set_name("pad")
        drag = Gtk.GestureDrag()
        drag.connect("drag-begin", self._drag, "begin")
        drag.connect("drag-update", self._drag, "update")
        drag.connect("drag-end", self._drag, "end")
        self.pad.add_controller(drag)
        motion = Gtk.EventControllerMotion()
        motion.connect("motion", lambda _c, x, y: self.seen.motion.append((x, y)))
        self.pad.add_controller(motion)
        scroll = Gtk.EventControllerScroll(flags=Gtk.EventControllerScrollFlags.VERTICAL)
        scroll.connect("scroll", lambda _c, _dx, dy: (self.seen.scroll.append(dy), True)[1])
        self.pad.add_controller(scroll)
        box.append(self.pad)
        keys = Gtk.EventControllerKey()
        keys.set_propagation_phase(Gtk.PropagationPhase.CAPTURE)
        keys.connect("key-pressed", self._key)
        self._window.add_controller(keys)
        # A menu button whose popover is one flat colour, to find in a capture.
        swatch = Gtk.DrawingArea(content_width=POPOVER_W, content_height=POPOVER_H)

        def paint_swatch(_area, cr, _w, _h):
            cr.set_source_rgb(*SWATCH)
            cr.paint()

        swatch.set_draw_func(paint_swatch)
        self.menu = Gtk.MenuButton(label="Menu", popover=Gtk.Popover(child=swatch))
        side.append(self.menu)
        self._window.set_child(box)

    def _clicked(self, _button):
        self.seen.clicks += 1

    def _drag(self, gesture, x, y, phase):
        state = gesture.get_current_event_state()
        self.seen.drag.append((phase, x, y, state))

    def _key(self, _controller, keyval, _keycode, state):
        self.seen.keys.append((keyval, state))
        return False

    @property
    def window(self):
        return self._window

    def state(self):
        return {"clicks": self.seen.clicks}

    def busy(self):
        return list(self.reasons)

    def steady(self):
        return False  # no steady loop: every paint counts

    def open(self, path):
        raise automation.AutomationError("no opening here")

    def goto(self, page):
        raise automation.AutomationError("no pages here")

    def view(self, name):
        return self.canvas


@pytest.fixture(scope="module")
def target():
    target = Target()
    target.window.present()
    spin(lambda: target.window.get_mapped() and target.pad.get_width() > 0)
    run_main_loop(0.2)  # one more layout pass
    yield target
    target.window.destroy()


@pytest.fixture(scope="module")
def server(target):
    server = automation.Server(target, 0)
    yield server
    server.close()


def ask(server, *requests):
    """Send ``requests`` over the socket from another thread; spin GTK until all are answered."""
    answers = []

    def client():
        with socket.create_connection(("127.0.0.1", server.port)) as sock:
            stream = sock.makefile("rwb")
            for request in requests:
                stream.write(json.dumps(request).encode() + b"\n")
                stream.flush()
                answers.append(json.loads(stream.readline()))

    thread = threading.Thread(target=client)
    thread.start()
    spin(lambda: not thread.is_alive())
    return answers


def centre(widget_reply):
    x, y, w, h = widget_reply["client"]
    return [x + w / 2, y + h / 2]


def find_one(server, selector):
    (reply,) = ask(server, {"op": "find", "selector": selector})
    (widget,) = reply["widgets"]
    return widget


def test_hello_names_the_window_and_its_handle(server):
    (hello,) = ask(server, {"op": "hello"})

    assert hello["ok"] and hello["hwnd"]
    assert hello["scale"] > 0


def test_unknown_ops_say_which_exist(server):
    (reply,) = ask(server, {"op": "fly"})

    assert not reply["ok"]
    assert "hello" in reply["error"]


def test_find_and_activate_a_switch(server, target):
    before = target.switch.get_active()

    (reply,) = ask(server, {"op": "activate", "selector": {"type": "GtkSwitch"}})

    assert reply["ok"], reply
    assert target.switch.get_active() is not before


def test_image_pixels_map_onto_the_canvas_corners(server):
    canvas = find_one(server, {"type": "ImageView"})
    (reply,) = ask(server, {"op": "map", "points": [[0, 0], [IMAGE_W, IMAGE_H]]})

    x, y, w, h = canvas["client"]
    top_left, bottom_right = (p["client"] for p in reply["points"])
    # The image fills the canvas exactly: it's 4 times its size, same shape.
    assert top_left == pytest.approx([x, y], abs=1)
    assert bottom_right == pytest.approx([x + w, y + h], abs=1)


def test_a_posted_click_clicks_the_button_and_logs_its_region(server, target):
    button = find_one(server, {"text": "Press me", "type": "GtkButton"})
    at = centre(button)
    before = target.seen.clicks

    (reply,) = ask(
        server,
        {
            "op": "input",
            "events": [
                {"kind": "move", "at": at, "after_ms": 20},
                {"kind": "down", "at": at, "after_ms": 40},
                {"kind": "up", "at": at, "after_ms": 40},
            ],
        },
    )
    spin(lambda: target.seen.clicks > before)

    assert reply["ok"], reply
    assert reply["log"][1]["region"] == button["client"]


def test_clicks_on_the_same_spot_all_click(server, target):
    # Each used to leave the button again at once: GDK stamped posted messages
    # with the real cursor's position, so only the first click of a spot worked.
    button = find_one(server, {"text": "Press me", "type": "GtkButton"})
    at = centre(button)
    before = target.seen.clicks
    click = [
        {"kind": "move", "at": at, "after_ms": 20},
        {"kind": "down", "at": at, "after_ms": 40},
        {"kind": "up", "at": at, "after_ms": 120},
    ]

    ask(server, {"op": "input", "events": click * 5})
    spin(lambda: target.seen.clicks >= before + 5)

    assert target.seen.clicks == before + 5


def test_a_posted_drag_with_ctrl_reaches_the_gesture(server, target):
    pad = find_one(server, {"name": "pad"})
    x, y = centre(pad)
    target.seen.drag.clear()

    (reply,) = ask(
        server,
        {
            "op": "input",
            "events": [
                {"kind": "mods", "held": ["ctrl"]},
                {"kind": "move", "at": [x, y], "after_ms": 20},
                {"kind": "down", "at": [x, y], "after_ms": 20},
                {"kind": "move", "at": [x + 20, y + 10], "after_ms": 20},
                {"kind": "move", "at": [x + 40, y + 20], "after_ms": 20},
                {"kind": "up", "at": [x + 40, y + 20], "after_ms": 20},
                {"kind": "mods", "held": []},
            ],
        },
    )
    spin(lambda: any(phase == "end" for phase, *_ in target.seen.drag))

    assert reply["ok"], reply
    phases = [phase for phase, *_ in target.seen.drag]
    assert phases[0] == "begin" and phases[-1] == "end"
    _phase, _x, _y, state = target.seen.drag[0]
    assert state & Gdk.ModifierType.CONTROL_MASK
    (hello,) = ask(server, {"op": "hello"})
    scale = hello["scale"]
    _phase, dx, dy, _state = target.seen.drag[-1]
    assert (dx * scale, dy * scale) == pytest.approx((40, 20), abs=1.5)


def test_posted_moves_are_hover_motion(server, target):
    pad = find_one(server, {"name": "pad"})
    x, y = centre(pad)
    target.seen.motion.clear()

    ask(
        server,
        {
            "op": "input",
            "events": [
                {"kind": "move", "at": [x - 30, y], "after_ms": 20},
                {"kind": "move", "at": [x, y], "after_ms": 20},
                {"kind": "move", "at": [x + 30, y], "after_ms": 20},
            ],
        },
    )
    spin(lambda: len(target.seen.motion) >= 3)

    xs = [mx for mx, _my in target.seen.motion[-3:]]
    assert xs == sorted(xs)


def test_a_posted_wheel_scrolls(server, target):
    pad = find_one(server, {"name": "pad"})
    target.seen.scroll.clear()

    ask(
        server,
        {
            "op": "input",
            "events": [
                {"kind": "move", "at": centre(pad), "after_ms": 20},
                {"kind": "wheel", "at": centre(pad), "notches": -1, "after_ms": 20},
            ],
        },
    )
    spin(lambda: target.seen.scroll)

    assert target.seen.scroll[0] > 0  # a notch towards the user scrolls down


def test_each_wheel_notch_zooms_the_canvas_a_step(server, target):
    # GTK makes one scroll event of each WM_MOUSEWHEEL, and the canvas zooms a
    # step (1.1x) per event: two notches in one message zoomed once.
    target.canvas.reset_view()
    at = centre(find_one(server, {"type": "ImageView"}))

    def wheel(notches):
        ask(
            server,
            {
                "op": "input",
                "events": [
                    {"kind": "move", "at": at, "after_ms": 20},
                    {"kind": "wheel", "at": at, "notches": notches, "after_ms": 20},
                ],
            },
        )
        run_main_loop(0.1)
        return target.canvas.zoom

    assert wheel(2) == pytest.approx(1.1**2), "two notches away from the user: two steps in"
    assert wheel(-2) == pytest.approx(1.0), "two back: where it started"


def test_zoom_centres_the_canvas_on_an_image_pixel(server, target):
    canvas = find_one(server, {"type": "ImageView"})

    (zoomed,) = ask(server, {"op": "zoom", "zoom": 4.0, "at": [25, 10]})
    (mapped,) = ask(server, {"op": "map", "points": [[25, 10]]})
    target.canvas.reset_view()

    x, y, w, h = canvas["client"]
    assert zoomed["view"]["zoom"] == 4.0
    assert mapped["points"][0]["client"] == pytest.approx([x + w / 2, y + h / 2], abs=1)


def test_posted_keys_arrive_with_their_modifiers(server, target):
    target.seen.keys.clear()

    ask(
        server,
        {
            "op": "input",
            "events": [
                {"kind": "key", "key": "Escape", "after_ms": 20},
                {"kind": "mods", "held": ["ctrl"]},
                {"kind": "key", "key": "z", "after_ms": 20},
                {"kind": "mods", "held": []},
            ],
        },
    )
    spin(lambda: any(k == Gdk.KEY_z for k, _s in target.seen.keys))

    assert target.seen.keys[0][0] == Gdk.KEY_Escape
    z_state = next(s for k, s in target.seen.keys if k == Gdk.KEY_z)
    assert z_state & Gdk.ModifierType.CONTROL_MASK


def test_a_bad_event_still_releases_the_held_button(server, target):
    pad = find_one(server, {"name": "pad"})
    x, y = centre(pad)
    target.seen.drag.clear()

    (reply,) = ask(
        server,
        {
            "op": "input",
            "events": [
                {"kind": "move", "at": [x, y], "after_ms": 20},
                {"kind": "down", "at": [x, y], "after_ms": 20},
                {"kind": "move", "at": [x + 30, y], "after_ms": 20},
                {"kind": "fly"},
            ],
        },
    )
    spin(lambda: any(phase == "end" for phase, *_ in target.seen.drag))

    assert not reply["ok"]
    assert "event 3" in reply["error"]


def test_a_screenshot_is_the_window_at_client_size(server, target, tmp_path):
    (reply,) = ask(server, {"op": "screenshot", "path": str(tmp_path / "shot.png")})

    image = rawpng.read(tmp_path / "shot.png")
    scale = reply["scale"]
    assert (image.width, image.height) == (
        round(target.window.get_width() * scale),
        round(target.window.get_height() * scale),
    )


def swatch_pixels(path):
    image = rawpng.read(path)
    return sum(image.row(y).count(SWATCH_BYTES) for y in range(image.height))


def test_a_screenshot_shows_an_open_popover(server, target, tmp_path):
    # A popover is a surface of its own, outside the window's paintable.
    (closed,) = ask(server, {"op": "screenshot", "path": str(tmp_path / "closed.png")})
    target.menu.popup()
    spin(lambda: target.menu.get_popover().get_mapped())
    run_main_loop(0.2)  # its first frame
    try:
        (opened,) = ask(server, {"op": "screenshot", "path": str(tmp_path / "open.png")})
    finally:
        target.menu.popdown()

    scale = opened["scale"]
    shown = swatch_pixels(tmp_path / "open.png")
    assert swatch_pixels(tmp_path / "closed.png") == 0
    assert shown >= 0.5 * POPOVER_W * POPOVER_H * scale**2, (
        "the open popover's content is in the capture"
    )


def test_a_recording_keeps_each_painted_frame(server, target, tmp_path):
    (started,) = ask(server, {"op": "record_start", "folder": str(tmp_path / "frames")})
    # Frame files are named relative to the recording's folder: frames/NNNNNN.png.
    for _ in range(3):
        target.pad.queue_draw()
        run_main_loop(0.05)
    (stopped,) = ask(server, {"op": "record_stop"})

    assert started["ok"] and stopped["ok"]
    frames = [f for f in stopped["frames"] if f.get("file")]
    assert frames, f"no frame was recorded: {stopped}"
    assert (tmp_path / frames[0]["file"]).exists()
    times = [f["frame_us"] for f in stopped["frames"]]
    assert times == sorted(times)


def test_idle_waits_for_the_busy_reasons_to_clear(server, target):
    target.reasons[:] = ["a job runs"]
    GLib.timeout_add(300, lambda: (target.reasons.clear(), False)[1])

    (reply,) = ask(server, {"op": "idle", "timeout_ms": 5000, "quiet_ms": 0})

    assert reply["idle"] and reply["waited_ms"] >= 250


def test_idle_gives_up_naming_what_is_busy(server, target):
    target.reasons[:] = ["a job runs"]

    (reply,) = ask(server, {"op": "idle", "timeout_ms": 200, "quiet_ms": 0})
    target.reasons.clear()

    assert not reply["ok"]
    assert reply["busy"] == ["a job runs"]


def test_a_result_render_still_scheduled_keeps_the_window_busy():
    """A reply that asks for a render (seg_colors) leaves nothing out until it's sent: idle
    there would let a UI test read Result before it changes."""
    from types import SimpleNamespace
    from typing import Any, cast

    page = SimpleNamespace(_jobs={}, _load=None, binding=None, _render_timer=7)
    win = SimpleNamespace(
        worker=SimpleNamespace(_queued=None, ok=True),
        _requests=None,
        busy=False,
        seg_busy=False,
        segment=page,
    )
    # A stand-in with only what busy() reads: no worker, no Segment jobs.
    target = automation.WindowTarget(cast(Any, win))

    assert target.busy() == ["Segment's Result render is scheduled"]
    page._render_timer = 0
    assert target.busy() == []


class PageTarget(Target):
    """Segment's page with no worker (test_segment_page_gtk.Host), in a window of its own."""

    def __init__(self, tmp_path):
        from segment_page import SegmentPage, Visibility
        from test_segment_page_gtk import HEIGHT, WIDTH, Host

        self.seen = Seen()
        self.reasons = []
        self.host = Host(str(tmp_path))
        self.page = SegmentPage(self.host)
        self.page.restore()
        self._window = Gtk.Window(child=self.page.widget)
        self._window.set_default_size(1000, 600)
        self._window.present()
        pixbuf = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, False, 8, WIDTH, HEIGHT)
        assert pixbuf is not None, "GdkPixbuf returns None only when out of memory"
        pixbuf.fill(0x808080FF)
        self.page.show_source(pixbuf)
        self.page.page_shown(Visibility.SHOWN)

    def view(self, name):
        return self.page.canvas


def test_clicks_in_a_row_on_segment_each_land_as_a_point_of_the_draft(tmp_path):
    target = PageTarget(tmp_path)
    spin(lambda: target.page.canvas.get_width() > 0)
    run_main_loop(0.3)
    server = automation.Server(target, 0)

    def points():
        binding = target.page.binding
        assert binding is not None, "show_source gave the page its image"
        draft = binding.find_draft
        return len(draft.prompts) if draft is not None else 0

    try:
        for x in (8, 40, 24):
            (mapped,) = ask(server, {"op": "map", "points": [[x, 16]]})
            at = mapped["points"][0]["client"]
            (reply,) = ask(
                server,
                {
                    "op": "input",
                    "events": [
                        {"kind": "move", "at": at, "after_ms": 20},
                        {"kind": "down", "at": at, "after_ms": 60},
                        {"kind": "up", "at": at, "after_ms": 300},
                    ],
                },
            )
            # A click that reached something else (the Objects list over Source) says so.
            landed = [e.get("widget") for e in reply["seen"] if e["type"] == "button-press"]
            on_canvas = landed and all("SegmentCanvas" in (w or "") for w in landed)
            assert on_canvas, f"the click landed on {landed}, not Segment's canvas: it's covered"
        # The first click opens a new object's draft; each one after adds a point to it.
        spin(lambda: points() == 3, deadline=5)
    finally:
        server.close()
        target.window.destroy()
