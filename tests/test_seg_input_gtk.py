"""Segment's one input file: what SAM and Result's renders read for the open image.

The window writes it as an image opens. It must hold the pixels the page's
document is in, or the worker refuses to render (a turned photo: "192 x 256,
its recipe 256 x 192"), renders white (16-bit gray), or never renders at
all (an animation, whose input waited for a model load). Model loads must
only read it: Result keeps its path for as long as the image is open.

These drive the window's own methods on a stand-in, since building the
window starts a worker. Everything else the window would touch is a no-op.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    gi.require_version("GdkPixbuf", "2.0")
    gi.require_version("Adw", "1")
except ValueError:
    pytest.skip("GTK 4 or libadwaita is missing", allow_module_level=True)
from gi.repository import Gdk, GdkPixbuf, GLib, Gtk  # noqa: E402

if not Gtk.init_check() or Gdk.Display.get_default() is None:
    pytest.skip("no display to build GTK widgets on", allow_module_level=True)

import app  # noqa: E402
from viewer import ICC_PROFILE, ImageView  # noqa: E402
from worker_client import Requests  # noqa: E402

TESTDATA = Path(__file__).parent / "testdata"
DEADLINE_S = 10.0
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# Where IHDR keeps the bit depth: past the signature (8), the chunk's length (4)
# and type (4), and the width and height (4 each).
IHDR_BIT_DEPTH = 24
EIGHT_BITS = 8

# The window's methods that open an image and hand Segment its input, run as they are.
REAL = {"_load_source", "_show_source", "_has_job", "_start_seg_input", "_encode_seg_input",
        "_when_seg_input", "segment_input", "ensure_seg_loaded", "_ensure_seg_loaded",
        "_seg_load_failure", "_prepare_input", "_remove_temp_input"}


class Ignored:
    """Any widget or helper the window would touch besides those: every call does nothing."""

    def __getattr__(self, name: str) -> Ignored:
        return self

    def __call__(self, *args: Any, **kwargs: Any) -> Ignored:
        return self


class Segment:
    """The Segment page, as far as the window tells it things."""

    def __init__(self) -> None:
        self.document: GdkPixbuf.Pixbuf | None = None
        self.inputs_ready = 0

    def show_source(self, pixbuf: GdkPixbuf.Pixbuf) -> None:
        self.document = pixbuf

    def input_ready(self) -> None:
        self.inputs_ready += 1


class Panel:
    def __init__(self) -> None:
        self.view = ImageView()


class Window:
    """The window's own methods in REAL, on just the state they read."""

    def __init__(self, tmpdir: Path) -> None:
        self.tmpdir = str(tmpdir)
        self.source_path = None
        self.busy = False
        self.seg_busy = False
        self.seg_pending = None
        self.seg_loaded_for = None
        self._worker_state = app.WorkerState.UP
        self._requests = Requests()
        self._preparing: dict = {}
        self._encoded_inputs: set = set()
        self._inputs_made = 0
        self._seg_input = None
        self.src_panel, self.seg_panel = Panel(), Panel()
        self.segment = Segment()
        self.sent: list[dict] = []

    def __getattr__(self, name: str) -> Any:
        method = getattr(app.Window, name, None) if name in REAL else None
        return Ignored() if method is None else method.__get__(self)

    def _send_job(self, job: app.Job, req: dict, **details: Any) -> int:
        self.sent.append(req)
        return len(self.sent)

    def _seg_model_choice(self) -> str:
        return app.SEG_AUTO

    def loads(self) -> list[dict]:
        return [req for req in self.sent if req["op"] == "seg_load"]

    def load_model(self) -> dict:
        """Ask for SAM as the page does, and answer the load the window sends."""
        before = len(self.loads())
        self.ensure_seg_loaded(lambda: None, lambda why: None)
        spin(lambda: len(self.loads()) > before)
        self.seg_busy, self.seg_loaded_for = False, (self.source_path, app.SEG_AUTO)
        return self.loads()[-1]


def spin(until, deadline=DEADLINE_S):
    """Run the main loop until ``until()`` holds: the input is encoded off the thread."""
    end = time.monotonic() + deadline
    context = GLib.MainContext.default()
    while not until():
        if time.monotonic() > end:
            raise AssertionError("the window didn't get there in time")
        context.iteration(False)
        time.sleep(0.005)


@pytest.fixture
def window(tmp_path):
    return Window(tmp_path)


def opened(window: Window, name: str) -> str:
    """Open a fixture as the window does; Segment's input once it's there."""
    window._load_source(str(TESTDATA / name))
    spin(lambda: window.segment_input() is not None)
    return window.segment_input()


def bit_depth(path: str) -> int | None:
    """A PNG's bits per channel (its IHDR's), or None for any other file."""
    with open(path, "rb") as stream:
        head = stream.read(IHDR_BIT_DEPTH + 1)
    if not head.startswith(PNG_SIGNATURE):
        return None
    return head[IHDR_BIT_DEPTH]


def decoded(path: str | Path) -> GdkPixbuf.Pixbuf:
    pixbuf = GdkPixbuf.Pixbuf.new_from_file(str(path))
    assert pixbuf is not None, "GdkPixbuf raises on a file it can't read"
    return pixbuf


def size(pixbuf: GdkPixbuf.Pixbuf) -> tuple[int, int]:
    return pixbuf.get_width(), pixbuf.get_height()


def rgb_rows(pixbuf: GdkPixbuf.Pixbuf) -> list[bytes]:
    """Each row's red, green and blue, whatever the rowstride and alpha."""
    pixels, stride = pixbuf.get_pixels(), pixbuf.get_rowstride()
    channels = pixbuf.get_n_channels()
    rows = []
    for y in range(pixbuf.get_height()):
        row = pixels[y * stride:y * stride + pixbuf.get_width() * channels]
        rows.append(bytes(b for i, b in enumerate(row) if i % channels < 3))
    return rows


@pytest.mark.parametrize("name", [
    "subject.jpg",
    # Stored 192 x 256 with EXIF Orientation 6: the page shows it 256 x 192.
    "oriented-6.jpg",
    # 16-bit gray: Pillow's own conversion clips it to white.
    "subject16.tif",
    # Animated: the page shows its first frame.
    "animated.gif",
], ids=["photo", "turned-photo", "16-bit-gray", "animation"])
def test_segments_input_is_an_8_bit_png_of_the_documents_own_pixels(window, name):
    path = opened(window, name)
    document = window.segment.document
    assert document is not None, "the page got the opened image"
    assert bit_depth(path) == EIGHT_BITS, "the worker reads a PNG of 8 bits a channel"
    written = decoded(path)
    assert size(written) == size(document), "the document's coordinates are its pixels'"
    assert rgb_rows(written) == rgb_rows(document), "the pixels the page shows, upright"


@pytest.mark.parametrize("name", ["oriented-6.jpg", "animated.gif"],
                         ids=["turned-photo", "animation"])
def test_sam_loads_the_same_input_and_a_reload_keeps_it(window, name):
    """A reload deleted the input Result still read, and wrote another in its place."""
    path = opened(window, name)
    assert window.load_model()["input"] == path, "SAM sees the pixels Result renders"
    window.seg_loaded_for = None             # another model picked: it loads again
    assert window.load_model()["input"] == path, "the reload reads the same file"
    assert os.path.exists(path), "Result's renders still read it"


def test_result_hears_the_input_is_ready_without_a_model_load(window):
    """Whole photo on an animation waited forever: only a model load made its input."""
    opened(window, "animated.gif")
    assert window.segment.inputs_ready == 1, "Result renders once it's written"
    assert window.loads() == [], "no model was needed for it"


def test_opening_another_image_replaces_the_input(window):
    first = opened(window, "subject.jpg")
    second = opened(window, "animated.gif")
    assert second != first
    assert not os.path.exists(first), "the last image's input goes with it"
    assert os.path.exists(second)


@pytest.mark.parametrize("name", ["tagged.jpg", "tagged-6.jpg"],
                         ids=["photo", "turned-photo"])
def test_the_input_keeps_the_sources_color_profile(window, name):
    """Segment's Save writes the input's profile (test_seg_render_worker.py): it must be there."""
    path = opened(window, name)
    profile = decoded(TESTDATA / name).get_option(ICC_PROFILE)
    assert profile, "the fixture carries a profile (make_profile_fixtures.py)"
    assert decoded(path).get_option(ICC_PROFILE) == profile
