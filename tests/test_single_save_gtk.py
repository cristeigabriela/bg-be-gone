"""Single's views and Save, on the files they read and write.

app.Window's save and background-change handlers run on a small stand-in
window around two real ImageViews, since building the app's window starts a
worker. The worker and the save dialog are stubbed: the worker's own side
(turning an animation, keeping a profile in WebP and JPEG) is tested over its
pipe, in test_worker.py.
"""

from __future__ import annotations

import enum
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    gi.require_version("Adw", "1")
    gi.require_version("GdkPixbuf", "2.0")
except ValueError:
    pytest.skip("GTK 4 or libadwaita is missing", allow_module_level=True)
from gi.repository import Adw, Gdk, GdkPixbuf, GLib, Gtk  # noqa: E402

if not Gtk.init_check() or Gdk.Display.get_default() is None:
    pytest.skip("no display to build GTK widgets on", allow_module_level=True)
Adw.init()

import app  # noqa: E402
import formats  # noqa: E402
from viewer import ICC_PROFILE, ImageView  # noqa: E402

TESTDATA = Path(__file__).parent / "testdata"
SUBJECT = TESTDATA / "subject.png"
WAIT_S = 10.0  # a save of a 256 px picture, off the UI thread


class Stored(enum.Enum):
    """How a profiled photo is stored (tests/testdata/make_profile_fixtures.py)."""

    UPRIGHT = "tagged.jpg"
    TURNED = "tagged-6.jpg"  # EXIF Orientation 6: the view turns it upright


def profile_in(pixbuf: GdkPixbuf.Pixbuf | None) -> str | None:
    """The color profile `pixbuf` carries, base64, as GdkPixbuf keeps it; None for none."""
    assert pixbuf is not None, "a picture is decoded"
    return pixbuf.get_option(ICC_PROFILE)


def profile_of(path: Path) -> str:
    """The color profile GdkPixbuf reads from the file at `path`."""
    profile = profile_in(GdkPixbuf.Pixbuf.new_from_file(str(path)))
    assert profile, f"{path.name} has a color profile"
    return profile


def wait_for(reading: Callable[[], Any], what: str) -> Any:
    """Run the main loop until `reading()` is truthy: a save's callbacks land there."""
    context = GLib.MainContext.default()
    deadline = time.monotonic() + WAIT_S
    while not (value := reading()):
        assert time.monotonic() < deadline, f"{what}: not within {WAIT_S:.0f} s"
        if not context.iteration(False):
            time.sleep(0.01)  # the save's thread is still writing
    return value


class Single(Adw.Window):
    """Just what Single's Save and a background change read: its Source and
    Result views. Each save goes to `target`; each worker request is kept."""

    _on_save = app.Window._on_save
    _save_result = app.Window._save_result
    _save_via_worker = app.Window._save_via_worker
    _hold_animation = app.Window._hold_animation
    _remove_animation = app.Window._remove_animation
    _replace_result = app.Window._replace_result
    _on_recomposited = app.Window._on_recomposited

    def __init__(self, folder: Path, target: str = "cut.png") -> None:
        super().__init__()
        self.tmpdir = str(folder / "temp")
        Path(self.tmpdir).mkdir()
        self.target = str(folder / target)
        self.source_path = str(SUBJECT)
        self.src_panel = SimpleNamespace(view=ImageView())
        self.res_panel = SimpleNamespace(view=ImageView())
        self.result_output: str | None = None
        self._result_alpha = formats.Alpha.TRANSPARENT
        self._animations: set[str] = set()
        self._animation_saves: dict[str, int] = {}
        self._live_results: set[str] = set()
        self._saves_writing = 0
        self._kept: app._Kept | None = None
        self.status = Gtk.Label()
        self.save_btn = Gtk.Button()
        self.sent: list[dict] = []  # requests to the worker
        self.saved: list[str] = []  # saves reported written
        self.failures: list[BaseException] = []

    def _has_job(self, *_jobs: app.Job) -> bool:
        return False

    def _ask_save_path(self, _stem, choices, save, dismissed=None) -> None:
        default = formats.default_save_format(self.source_path, choices)
        save(formats.save_target(self.target, choices, default), choices)

    def _send_job(self, _job: app.Job, req: dict, **_details: Any) -> int:
        self.sent.append(req)
        return len(self.sent)

    def _report_saved(self, target: formats.SaveTarget, _choices) -> None:
        self.saved.append(target.path)

    def _report_save_failure(self, _target, exc: BaseException) -> None:
        self.failures.append(exc)

    def _after_save(self, _outcome) -> None:
        pass

    def _recomposite_over(self) -> None:
        pass

    def _sync_compare(self) -> None:
        pass  # Compare's picture: test_single_compare_gtk.py

    def show_result(self, path: Path) -> None:
        """Show `path` in Result as Single's result."""
        assert self.res_panel.view.load_file(str(path))
        self.result_output = str(path)


# ----- the views -----


def test_a_file_that_fails_to_open_leaves_the_animation_playing():
    """A failed open stopped the GIF on Single before the decode, which then failed."""
    view = ImageView()
    assert view.load_file(str(TESTDATA / "animated.gif"))
    shown = view.pixbuf

    assert not view.load_file(str(TESTDATA / "not_an_image.webp")), "the file doesn't decode"

    assert view.is_animated(), "the animation shown still plays"
    assert view.pixbuf is shown, "the frame shown stays"


class Shown(enum.Enum):
    """How the view shows a file."""

    PLAYING = "playing"
    STILL = "still"


@pytest.mark.parametrize(
    "fixture, name, shown",
    [
        ("animated.gif", "moving.png", Shown.PLAYING),  # a GIF, whatever its name says
        ("poster.apng", "poster.apng", Shown.STILL),  # GdkPixbuf has no APNG player
    ],
    ids=["gif-named-png", "apng"],
)
def test_the_view_plays_what_the_file_holds_not_what_its_name_says(tmp_path, fixture, name, shown):
    path = tmp_path / name
    shutil.copyfile(TESTDATA / fixture, path)
    view = ImageView()
    assert view.load_file(str(path)), "it shows, playing or still"
    assert view.is_animated() is (shown is Shown.PLAYING)


# ----- Save -----


@pytest.mark.parametrize("stored", list(Stored), ids=lambda s: s.name.lower())
def test_a_still_saved_as_png_keeps_the_sources_color_profile(tmp_path, stored):
    """The result has the source's pixels, so it needs the source's profile:
    without it a wide-gamut photo looks washed out in a color-managed viewer."""
    single = Single(tmp_path)
    source = TESTDATA / stored.value
    assert single.src_panel.view.load_file(str(source))
    single.show_result(SUBJECT)  # the worker's PNG, with no profile of its own

    single._on_save()

    (saved,) = wait_for(lambda: single.saved, "the PNG written")
    written = GdkPixbuf.Pixbuf.new_from_file(saved)
    assert profile_in(written) == profile_of(source), "the source's profile"


def test_a_still_saved_as_webp_hands_the_worker_its_color_profile(tmp_path):
    """The worker encodes WebP and JPEG from a PNG Single hands it: that PNG
    must carry the profile for the worker to keep it."""
    single = Single(tmp_path, "cut.webp")
    source = TESTDATA / Stored.UPRIGHT.value
    assert single.src_panel.view.load_file(str(source))
    single.show_result(SUBJECT)

    single._on_save()

    (req,) = wait_for(lambda: single.sent, "the worker asked to encode the WebP")
    assert req["op"] == "convert" and req["output"].endswith(".webp")
    handed = GdkPixbuf.Pixbuf.new_from_file(req["input"])
    assert profile_in(handed) == profile_of(source), "the hand-off is tagged"


# Animated results, as Generate names them in its temp folder.
ANIMATED_RESULTS = pytest.mark.parametrize(
    "fixture, result",
    [
        # A GIF, which the Result view plays.
        ("animated.gif", "result-1.gif"),
        # An APNG with a poster, named as a still PNG is: the view shows one frame.
        ("poster.apng", "result-1.png"),
    ],
    ids=["gif", "apng"],
)


@ANIMATED_RESULTS
def test_an_animation_saved_as_shown_is_the_workers_file(tmp_path, fixture, result):
    single = Single(tmp_path, "cut" + Path(result).suffix)
    path = Path(single.tmpdir) / result
    shutil.copyfile(TESTDATA / fixture, path)
    single.show_result(path)

    single._on_save()

    (saved,) = wait_for(lambda: single.saved, "the animation saved")
    assert Path(saved).read_bytes() == path.read_bytes(), "every frame, byte for byte"
    assert single.sent == [], "no re-encode"


@ANIMATED_RESULTS
def test_an_animation_turned_in_result_is_saved_turned(tmp_path, fixture, result):
    """Save copied the worker's file, whatever Result's Rotate and Flip showed."""
    single = Single(tmp_path, "cut" + Path(result).suffix)
    path = Path(single.tmpdir) / result
    shutil.copyfile(TESTDATA / fixture, path)
    single.show_result(path)
    view = single.res_panel.view
    view.rot, view.fh = 1, True  # Rotate right, Flip horizontal

    single._on_save()

    (req,) = wait_for(lambda: single.sent, "the worker asked to turn the animation")
    assert {k: req[k] for k in ("op", "rot", "fh", "fv")} == {
        "op": "turn",
        "rot": 1,
        "fh": True,
        "fv": False,
    }, "every frame turned as Result shows it"
    assert Path(req["input"]).read_bytes() == path.read_bytes(), "from a copy of the result"
    assert Path(req["output"]).suffix == path.suffix, "in its own format"
    assert single.saved == [], "written once the worker is done"


# ----- a background change -----


@pytest.mark.parametrize(
    "fixture, frames",
    [
        # A still, decoded off the UI thread.
        ("subject.png", 1),
        # An animation, loaded at once and played.
        ("animated.gif", 3),
    ],
    ids=["still", "animation"],
)
def test_a_background_change_keeps_results_rotate_and_flip(tmp_path, fixture, frames):
    """It reloaded the result upright, so Save wrote it unturned."""
    single = Single(tmp_path)
    shown = Path(single.tmpdir) / ("result-1" + Path(fixture).suffix)
    shutil.copyfile(TESTDATA / fixture, shown)
    single.show_result(shown)
    view = single.res_panel.view
    view.rot, view.fh = 1, True
    kept = app._Kept(str(tmp_path / "kept"), "transparent", 20, app.EdgeQuality.OFF)
    single._kept = kept
    live = Path(single.tmpdir) / ("live-1" + Path(fixture).suffix)
    shutil.copyfile(TESTDATA / fixture, live)
    req = app._InFlight(
        app.Job.RECOMPOSITE,
        alpha=formats.Alpha.FLATTENED,
        kept=app._Kept(kept.folder, "#ffffff", 20, app.EdgeQuality.OFF),
    )
    single.save_btn.set_sensitive(False)

    single._on_recomposited(req, {"output": str(live), "preview": str(live), "frames": frames})

    wait_for(single.save_btn.get_sensitive, "the new background shown")
    assert single.result_output == str(live), "the new background is the result"
    assert view.transform() == (1, True, False), "Result stays turned as the user left it"
