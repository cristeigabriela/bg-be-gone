"""Single's Compare, held after a refine: the model's own edges, on Result's background.

app.Window's Generate, refine and background-change handlers run on a small
stand-in window around a real Result view, since building the app's window
starts a worker. A fake worker answers each request as the real one would
name its file, with a picture that says what it was asked for: its left half
is the background, its right half the subject, colored by its edges.
"""

from __future__ import annotations

import enum
import os
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    gi.require_version("Adw", "1")
    gi.require_version("GdkPixbuf", "2.0")
    gi.require_version("Graphene", "1.0")
except ValueError:
    pytest.skip("GTK 4 or libadwaita is missing", allow_module_level=True)
from gi.repository import Adw, Gdk, GdkPixbuf, GLib, Graphene, Gtk  # noqa: E402

if not Gtk.init_check() or Gdk.Display.get_default() is None:
    pytest.skip("no display to build GTK widgets on", allow_module_level=True)
Adw.init()

import app  # noqa: E402
import edgequality  # noqa: E402
from edgequality import EdgeQuality  # noqa: E402
from edgesbutton import CompareButton, EdgesButton  # noqa: E402
from segment_motion import REVEAL_MS  # noqa: E402
from viewer import Compare, ImageView  # noqa: E402

WIDTH, HEIGHT = 64, 32  # the photo: background on the left half, subject on the right
WAIT_S = 10.0
# Longer than a background change's debounce (app._RECOMPOSITE_DELAY_MS): when
# nothing new is asked within it, nothing more will be.
QUIET_MS = 400
GREEN_SCREEN = "#00ff00"
TRANSPARENT = "transparent"

# What the fake worker paints: RGBA, as GdkPixbuf.fill takes it.
_BACKGROUNDS = {GREEN_SCREEN: 0x00FF00FF, TRANSPARENT: 0x00000000}
_SUBJECTS = {EdgeQuality.OFF: 0xFF0000FF, EdgeQuality.REFINED: 0x0000FFFF}
# The checkerboard's greys lean a little blue (38, 38, 43 in the dark scheme): still grey.
_CHECKER_TINT = 16


class Shows(enum.Enum):
    """What a half of Result shows on screen."""

    GREEN_SCREEN = "green screen"
    SEE_THROUGH = "see-through"  # the view's checkerboard, through a transparent background
    MODELS_EDGES = "the model's own edges"  # the subject, cut at Off
    REFINED_EDGES = "refined edges"  # the subject, cut at Refined


def shows(red: int, green: int, blue: int) -> Shows:
    """What a pixel of the fake worker's pictures, as drawn, shows."""
    if (red, blue) == (0, 0) and green > 200:
        return Shows.GREEN_SCREEN
    if (green, blue) == (0, 0) and red > 200:
        return Shows.MODELS_EDGES
    if (red, green) == (0, 0) and blue > 200:
        return Shows.REFINED_EDGES
    if max(red, green, blue) - min(red, green, blue) < _CHECKER_TINT:
        return Shows.SEE_THROUGH
    raise AssertionError(f"a pixel no fake picture has: {(red, green, blue)}")


def paint(path: str, bg: str, edge: EdgeQuality) -> None:
    """The fake worker's result: `bg` on the left half, the subject at `edge` on the right."""
    picture = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, True, 8, WIDTH, HEIGHT)
    assert picture is not None, "GdkPixbuf returns None only when out of memory"
    picture.fill(_BACKGROUNDS[bg])
    picture.new_subpixbuf(WIDTH // 2, 0, WIDTH // 2, HEIGHT).fill(_SUBJECTS[edge])
    picture.savev(path, "png", [], [])


def spin(until: Callable[[], Any], what: str) -> Any:
    """Run the main loop until `until()` is truthy."""
    context = GLib.MainContext.default()
    deadline = time.monotonic() + WAIT_S
    while not (value := until()):
        assert time.monotonic() < deadline, f"{what}: not within {WAIT_S:.0f} s"
        if not context.iteration(False):
            time.sleep(0.005)
    return value


def settle_ms(ms: int) -> None:
    """Run the main loop for `ms`: debounces fire, decodes land."""
    context = GLib.MainContext.default()
    end = time.monotonic() + ms / 1000
    while time.monotonic() < end:
        if not context.iteration(False):
            time.sleep(0.005)


class Worker:
    """The worker's side: every request Single sends, answered when the test says."""

    def __init__(self) -> None:
        self.sent: list[dict] = []
        self.answered: set[int] = set()

    def send(self, req: dict) -> int:
        self.sent.append(req)
        req["id"] = len(self.sent)
        return req["id"]

    def cancel(self, rid: int) -> None:
        pass  # Single abandons what it cancels here: any reply is dropped

    def waiting(self) -> list[dict]:
        return [req for req in self.sent if req["id"] not in self.answered]

    def reply_to(self, req: dict) -> dict:
        """The reply the real worker sends once `req` is done, its picture written."""
        self.answered.add(req["id"])
        edge = EdgeQuality(req[app.EDGE_KEY])
        paint(req["output"], req["bg"], edge)
        if req["op"] == "single":
            return {"type": "done_single", "output": req["output"], "seconds": 1.0, "id": req["id"]}
        assert req["op"] == "recomposite", f"Single asked for {req['op']!r}"
        return {
            "type": "recomposited",
            "output": req["output"],
            "preview": req["output"],
            "frames": 1,
            "see_through": 0.0,
            "id": req["id"],
        }


class Single(app.Window):
    """The window's own handlers, around just what Single's Generate, Edges, Compare
    and a background change use: a real Result view, Edges and Compare buttons."""

    def __init__(self, folder: str) -> None:
        # Not app.Window's own __init__: that builds every page and starts a worker.
        Adw.ApplicationWindow.__init__(self)
        self.set_default_size(400, 300)
        self.tmpdir = folder
        self.worker = Worker()
        self._requests = app.Requests()
        self._encoded_inputs: set[str] = set()
        self._engine_switch = None
        self._quit = app.Quit.NOT_ASKED
        self.busy = False
        self.result_output: str | None = None
        self._result_alpha = app.formats.Alpha.TRANSPARENT
        self._result_decode = app._Decode.SHOWN
        self._animations: set[str] = set()
        self._animation_saves: dict[str, int] = {}
        self._live_results: set[str] = set()
        self._live_made = 0
        self._kept: app._Kept | None = None
        self._recomposite_timer = 0
        self._edge_quality = EdgeQuality.OFF
        self._edges_on = app.EdgesDevice.AUTO
        self._refine_from = EdgeQuality.OFF
        self._undone: EdgeQuality | None = None
        self._edges_toast = None
        self._vitmatte_unavailable = None
        self._vitmatte_downloaded = {EdgeQuality.REFINED, EdgeQuality.FINEST}
        self._vitmatte_noticed: set[EdgeQuality] = set()
        self._vitmatte_runs = edgequality.Runs.CPU
        self._edge_seconds: dict[EdgeQuality, float] = {}
        self._off_seen = None
        self._compares_made = 0
        self.bg = GREEN_SCREEN
        self.blur = 20
        self.toasts_shown: list[tuple[str, Callable[[], None]]] = []

        self.status = Gtk.Label()
        self.save_btn = Gtk.Button()
        self.gen_cancel_btn = Gtk.Button()
        self.res_edges_button = EdgesButton()
        self.res_compare_button = CompareButton()
        self.res_panel = SimpleNamespace(view=ImageView())
        self.res_panel.view.set_hexpand(True)
        self.res_panel.view.set_vexpand(True)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        box.append(self.res_edges_button)
        box.append(self.res_compare_button)
        box.append(self.res_panel.view)
        self.set_content(box)

    def get_settings(self) -> tuple[str, str, EdgeQuality, int]:
        return "birefnet", self.bg, self._edge_quality, self.blur

    def edges_toast(self, level, text, button, clicked, timeout):
        self.toasts_shown.append((text, clicked))

    def _set_busy(self, busy: bool, **_details: Any) -> None:  # noqa: FBT001 app.Window's own
        self.busy = busy

    # ----- what the test does -----

    def generate(self) -> None:
        """Generate, as _on_generate sends it: the model's own edges first."""
        kept = app._Kept(os.path.join(self.tmpdir, "kept-1"), self.bg, self.blur, EdgeQuality.OFF)
        os.makedirs(kept.folder)
        self.busy = True
        self._send_job(
            app.Job.SINGLE,
            {
                "op": "single",
                "input": "photo.png",
                "output": os.path.join(self.tmpdir, "result.png"),
                app.EDGE_KEY: EdgeQuality.OFF.value,
                "bg": self.bg,
                "blur": self.blur,
                "keep_dir": kept.folder,
            },
            alpha=app._alpha_of(self.bg),
            kept=kept,
        )

    def answer(self, which: Callable[[dict], bool] = lambda _req: True) -> None:
        """The worker answers every request `which` picks, as Single sends them,
        until Single has asked for nothing more of that kind and Result is drawn."""
        while True:
            settle_ms(QUIET_MS)
            picked = [req for req in self.worker.waiting() if which(req)]
            if not picked:
                return
            for req in picked:
                self._on_worker_message(self.worker.reply_to(req))

    def hold_compare(self) -> tuple[Shows, Shows]:
        """Compare held, as its key or button holds it: what Result's two halves show."""
        view = self.res_panel.view
        view.compare(Compare.BEFORE)
        try:
            return self.drawn()
        finally:
            view.compare(Compare.NOW)

    def drawn(self) -> tuple[Shows, Shows]:
        """What Result's view draws now: (its background half, its subject half)."""
        view = self.res_panel.view
        width, height = view.get_width(), view.get_height()
        snapshot = Gtk.Snapshot.new()
        # Drawn now, as its next frame would be: a WidgetPaintable waits for that frame.
        view.do_snapshot(snapshot)
        node = snapshot.to_node()
        assert node is not None, "Result draws something"
        renderer = self.get_renderer()
        assert renderer is not None, "the window is realized"
        texture = renderer.render_texture(node, Graphene.Rect().init(0, 0, width, height))
        downloader = Gdk.TextureDownloader.new(texture)
        downloader.set_format(Gdk.MemoryFormat.R8G8B8)
        data, stride = downloader.download_bytes()
        pixels = data.get_data()

        def at(image_x: int) -> Shows:
            where = view.image_to_widget(image_x, HEIGHT // 2)
            assert where is not None, "Result shows the photo"
            offset = round(where[1]) * stride + round(where[0]) * 3
            return shows(*pixels[offset : offset + 3])

        return at(WIDTH // 4), at(WIDTH * 3 // 4)


@pytest.fixture
def single(tmp_path):
    window = Single(str(tmp_path))
    window.present()
    spin(lambda: window.res_panel.view.get_width() > 0, "Result laid out")
    yield window
    window.destroy()


def refined_on_green_screen(single: Single) -> None:
    """Generate on the green screen, then Refined: its refine shown, the reveal over."""
    single.generate()
    single.answer()
    assert single.drawn() == (Shows.GREEN_SCREEN, Shows.MODELS_EDGES), "Generate's result"
    single.set_edge_quality(EdgeQuality.REFINED)
    single.answer()
    settle_ms(int(2 * REVEAL_MS))  # past the reveal's fade, with room for a slow frame
    assert single.drawn() == (Shows.GREEN_SCREEN, Shows.REFINED_EDGES), "the refine shows"


def test_compare_after_a_refine_shows_the_models_own_edges(single):
    refined_on_green_screen(single)
    assert single.res_compare_button.get_sensitive(), "Compare has a picture to show"
    assert single.hold_compare() == (Shows.GREEN_SCREEN, Shows.MODELS_EDGES), (
        "the model's own edges, on the green screen"
    )
    assert single.toasts_shown, "the refine's toast, with its Undo"


def test_compare_after_a_background_change_shows_the_new_background(single):
    """A refined result switched from the green screen to Transparent: Compare
    showed the green screen while held."""
    refined_on_green_screen(single)

    single.bg = TRANSPARENT
    single._on_output_changed()
    single.answer()

    assert single.drawn() == (Shows.SEE_THROUGH, Shows.REFINED_EDGES), "the new background"
    assert single.res_compare_button.get_sensitive(), "Compare is still offered"
    assert single.hold_compare() == (Shows.SEE_THROUGH, Shows.MODELS_EDGES), (
        "the model's own edges, on the background Result has now"
    )


def test_compare_waits_for_its_picture_rather_than_show_the_old_background(single):
    refined_on_green_screen(single)

    single.bg = TRANSPARENT
    single._on_output_changed()
    # Only the background change is answered: Compare's own picture is still out.
    single.answer(lambda req: req[app.EDGE_KEY] == EdgeQuality.REFINED.value)

    assert single.drawn() == (Shows.SEE_THROUGH, Shows.REFINED_EDGES), "the new background"
    assert not single.res_compare_button.get_sensitive(), "Compare waits, grayed"
    assert single.hold_compare() == (Shows.SEE_THROUGH, Shows.REFINED_EDGES), (
        "held anyway, by its key: Result as it is, never the old background"
    )

    single.answer()
    assert single.res_compare_button.get_sensitive(), "its picture came"
    assert single.hold_compare() == (Shows.SEE_THROUGH, Shows.MODELS_EDGES), (
        "the model's own edges, on the background Result has now"
    )


def test_undo_after_a_background_change_goes_back_to_the_models_edges_on_it(single):
    refined_on_green_screen(single)
    single.bg = TRANSPARENT
    single._on_output_changed()
    single.answer()

    ((_text, undo),) = single.toasts_shown
    undo()
    single.answer()

    assert single.drawn() == (Shows.SEE_THROUGH, Shows.MODELS_EDGES), "back to Off"
    assert not single.res_compare_button.get_sensitive(), "nothing refined to compare"
    assert single.hold_compare() == (Shows.SEE_THROUGH, Shows.MODELS_EDGES), (
        "held anyway, by its key: Result as it is"
    )
