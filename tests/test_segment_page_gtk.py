"""The Segment page's GTK binding: rows, canvas and Result run the same actions.

These need GTK 4, libadwaita and a display; without them they skip. The
behaviour itself is tested without GTK in test_segment_binding.py.
"""
from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Gdk", "4.0")
    gi.require_version("GdkPixbuf", "2.0")
    gi.require_version("Adw", "1")
except ValueError:
    pytest.skip("GTK 4 or libadwaita is missing", allow_module_level=True)
from gi.repository import Adw, Gdk, GdkPixbuf, Gio, GLib, Gtk  # noqa: E402

if not Gtk.init_check() or Gdk.Display.get_default() is None:
    pytest.skip("no display to build GTK widgets on", allow_module_level=True)
Adw.init()

from app import SegSupport, seg_settings_visible  # noqa: E402
from segment_binding import Mark, Tool  # noqa: E402
from segment_brush import SNAP_VERSION, coverage_reply  # noqa: E402
from segment_controller import Find, Keys, SetEye  # noqa: E402
from segment_document import WHOLE_PHOTO, Alpha, Eye  # noqa: E402
from segment_hints import CHANGED_TOAST  # noqa: E402
import segment_edges  # noqa: E402
import segment_motion as motion  # noqa: E402
from edgequality import (  # noqa: E402
    BACK_TO_SOFT,
    SAVE_WHEN_REFINED,
    STOPPING,
    UNDO,
    EdgeQuality,
)
from edgesbutton import GPU_SUPPORT, GpuLink, Offer, Slot  # noqa: E402
from segment_matte import MATTE_VERSION  # noqa: E402
from segment_page import (  # noqa: E402
    EDGE_PX,
    REFINE_SHARE,
    RENDER_DELAY_MS,
    SegmentPage,
    Visibility,
    badge_start,
)
from segment_paint import Edge  # noqa: E402
from segment_rows import EdgeState, Kind  # noqa: E402
from segment_words import SAVE_DROPPED  # noqa: E402
from test_menus_gtk import assert_shows_all, settle  # noqa: E402
from viewer import ImageView  # noqa: E402

WIDTH, HEIGHT = 64, 32
DEADLINE_S = 10.0


def spin(until, deadline=DEADLINE_S):
    """Run the main loop until ``until()`` holds; the page works out geometry off the thread."""
    end = time.monotonic() + deadline
    context = GLib.MainContext.default()
    while not until():
        if time.monotonic() > end:
            raise AssertionError("the page didn't get there in time")
        context.iteration(False)
        time.sleep(0.005)


def settle_ms(ms):
    """Run the main loop for ``ms``: long enough for what's not supposed to happen."""
    end = time.monotonic() + ms / 1000
    context = GLib.MainContext.default()
    while time.monotonic() < end:
        context.iteration(False)
        time.sleep(0.005)


class Panel:
    """Result's panel, as the window makes it: a box with an ImageView."""

    def __init__(self):
        self.box = Gtk.Box()
        self.view = ImageView()
        self.box.append(self.view)
        self.folds = []

    def add_tool(self, widget):
        self.box.append(widget)

    def fold_orientation(self, fold):
        self.folds.append(fold)


class Bar(Enum):
    """What the fake motion's bar shows."""

    HIDDEN = "hidden"
    PULSE = "pulse"  # working, with no count
    FRACTION = "fraction"


class Motion:
    """The window's ProgressMotion, as far as the page drives it: the bar shows, then goes."""

    def __init__(self, bar):
        self.bar = bar
        self.shows = Bar.HIDDEN

    def move_to(self, fraction):
        self.shows = Bar.FRACTION
        self.bar.set_visible(True)
        self.bar.set_fraction(fraction)

    def unknown(self):
        self.shows = Bar.PULSE
        self.bar.set_visible(True)

    def fade_out(self):
        self.shows = Bar.HIDDEN
        self.bar.set_visible(False)


@dataclass
class Toast:
    """An Adw.Toast, as far as the page uses one: it can be dismissed."""

    title: str
    button: str = ""
    clicked: object = None
    dismissed: bool = False

    def dismiss(self):
        self.dismissed = True


class Sam(Enum):
    """Whether the window's SAM is loaded, or still loading until the test says it's done."""

    READY = "ready"
    LOADING = "loading"


@dataclass
class Host:
    """The window's side of the page, recording what the page asks of the worker."""

    tmpdir: str
    sent: list = field(default_factory=list)
    abandoned: list = field(default_factory=list)
    settings: dict = field(default_factory=dict)
    toasts: list = field(default_factory=list)
    # Every Toast the page showed, with its button, in order.
    shown: list = field(default_factory=list)
    # Each failed save's dialog: (its heading, its Try again).
    save_failures: list = field(default_factory=list)
    # Requests the page asked the worker to stop, keeping their last reply (cancel_segment).
    canceled: list = field(default_factory=list)
    # Each refine's measured time, as (level, seconds) (refined_in).
    timings: list = field(default_factory=list)
    saved: list = field(default_factory=list)
    footer: object = None
    sam: Sam = Sam.READY
    loads: list = field(default_factory=list)      # ready() of each wait for SAM
    # The footer bar's progress, in order: (done, total), or None when it faded out.
    footer_progress: list = field(default_factory=list)

    def send_segment(self, request):
        self.sent.append(request)
        return len(self.sent)

    def abandon_segment(self, rids):
        self.abandoned.extend(rids)

    def cancel_segment(self, rid):
        self.canceled.append(rid)

    def ensure_seg_loaded(self, ready, failed):
        if self.sam is Sam.LOADING:
            self.loads.append(ready)
            return
        ready()

    def sam_loaded(self):
        self.sam = Sam.READY
        loads, self.loads = self.loads, []
        for ready in loads:
            ready()

    # The window's input file for the open image; None while it's still being written.
    input: str | None = "input.png"

    def segment_input(self):
        return self.input

    matting: EdgeQuality = EdgeQuality.OFF
    background: str = "transparent"

    def output_settings(self):
        return self.background, 30, self.matting

    def output_button(self):
        return Gtk.Button(label="Output")

    def set_output_label(self, button, shown):
        pass

    def result_view(self):
        return Panel()

    def save_segment(self, path, background):
        self.saved.append((path, background))

    def seg_detail(self):
        return None

    def setting(self, key):
        return self.settings.get(key)

    # Why ViTMatte can't run in the worker, as its hello said; None where it can.
    unavailable: str | None = None

    def vitmatte_unavailable(self):
        return self.unavailable

    # Whether "Needs PyTorch" leads to GPU support, and each time it was opened.
    gpu_link: GpuLink = GpuLink.HIDDEN
    gpu_opened: int = 0

    def gpu_support(self):
        return self.gpu_link

    def open_gpu_support(self):
        self.gpu_opened += 1

    def remember(self, **values):
        self.settings.update(values)

    def toast(self, text, button="", clicked=None, timeout=3):
        self.toasts.append(text)
        toast = Toast(text, button, clicked)
        self.shown.append(toast)
        return toast

    def save_failed(self, heading, reason, retry):
        self.save_failures.append((heading, retry))

    def edges_toast(self, level, text, button, clicked, timeout):
        return self.toast(text, button, clicked, timeout)

    def refined_in(self, quality, seconds):
        self.timings.append((quality, seconds))

    def open_help(self):
        pass

    def set_footer_extra(self, widget):
        self.footer = widget

    # The page, once built: the window tells it of a level change at once, as here.
    page: SegmentPage | None = None

    def set_edge_quality(self, quality):
        if quality is self.matting:
            return
        self.matting = quality
        if self.page is not None:
            self.page.output_changed()

    def seg_cleanup(self):
        return {}

    def progress_motion(self, bar):
        return Motion(bar)
    def progress(self, done, total):
        self.footer_progress.append((done, total))

    def progress_done(self):
        self.footer_progress.append(None)

    def requests(self, op):
        return [(rid, req) for rid, req in enumerate(self.sent, 1) if req["op"] == op]


def strip_record(tmp_path, name, x, width):
    """A publish_mask record for a strip over the photo's top row."""
    stride = (width + 7) // 8
    bits = sum(1 << col for col in range(width)).to_bytes(stride, "little")
    hit = tmp_path / f"{name}.bits"
    hit.write_bytes(bits)
    alpha = tmp_path / f"{name}.alpha8"
    alpha.write_bytes(bytes([255]) * width)
    box = [x, 0, width, 1]
    return {"hit": {"path": str(hit), "box": box, "stride": stride, "area": width},
            "alpha": {"path": str(alpha), "box": box}, "mask": str(tmp_path / f"{name}.png"),
            "contour": []}


@pytest.fixture
def page(tmp_path):
    host = Host(str(tmp_path))
    page = SegmentPage(host)
    host.page = page
    page.restore()
    window = Gtk.Window(child=page.widget)
    window.set_default_size(1200, 700)
    window.present()
    pixbuf = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, False, 8, WIDTH, HEIGHT)
    assert pixbuf is not None, "GdkPixbuf returns None only when out of memory"
    pixbuf.fill(0x808080FF)
    page.show_source(pixbuf)
    page.page_shown(Visibility.SHOWN)
    yield page, host
    window.destroy()


def found_all(page, host, tmp_path):
    """Find all, answered with Person (x 0-39) and Shirt (x 10-19) inside it."""
    page.find_all()
    (rid, request), = host.requests("seg_everything")
    objects = [strip_record(tmp_path, "person", 0, 40), strip_record(tmp_path, "shirt", 10, 10)]
    page.on_reply(rid, {"type": "seg_objects", "objects": objects, "id": rid})
    # The reply's crops are read off the GTK thread: its rows land a moment later.
    spin(lambda: page.binding.document.order
         and page.binding.pointer.doc is page.binding.document)
    return page.binding.document.order


def rendered(page, rid, render):
    """The worker's seg_rendered for a render request: a PNG at its output."""
    picture = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, True, 8, WIDTH, HEIGHT)
    assert picture is not None, "GdkPixbuf returns None only when out of memory"
    picture.fill(0x00000000)
    picture.savev(render["output"], "png", [], [])
    page.on_reply(rid, {"type": "seg_rendered", "output": render["output"], "id": rid})
    spin(lambda: page.can_save())


def rendered_into_result(page, rid, render):
    """``rendered``'s reply, waiting for Result's view to show it: a provisional one
    shows while edges finish, though Save waits."""
    picture = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, True, 8, WIDTH, HEIGHT)
    assert picture is not None, "GdkPixbuf returns None only when out of memory"
    picture.savev(render["output"], "png", [], [])
    page.on_reply(rid, {"type": "seg_rendered", "output": render["output"], "id": rid})
    spin(lambda: page.result.view.has_image())


def rendered_file(page, rid, render):
    """``rendered``'s reply, for a render nothing waits on (Compare's)."""
    picture = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, True, 8, WIDTH, HEIGHT)
    assert picture is not None, "GdkPixbuf returns None only when out of memory"
    picture.savev(render["output"], "png", [], [])
    page.on_reply(rid, {"type": "seg_rendered", "output": render["output"], "id": rid})


def rows(page):
    return [page.tree.get_row(i).get_item().row for i in range(page.tree.get_n_items())]


def test_find_all_fills_the_list_nested_and_unticked(page, tmp_path):
    page, host = page
    person, shirt = found_all(page, host, tmp_path)
    listed = rows(page)
    assert [row.kind for row in listed] == [Kind.PHOTO, Kind.OBJECT, Kind.OBJECT]
    assert [row.ident for row in listed[1:]] == [person, shirt], "Shirt nests under Person"
    assert page.binding.document.contributors() == (), "suggestions arrive unticked"
    assert page.status.get_text().startswith("Click an object")


def test_a_rows_eye_and_a_click_run_the_same_action_and_result_follows(page, tmp_path):
    page, host = page
    person, shirt = found_all(page, host, tmp_path)
    eye = page._row_widgets[("object", person)].get_first_child().get_next_sibling()
    eye.emit("clicked")
    assert page.binding.document.eye(person) is Eye.ON
    name = page.binding.document.rows[person].name
    assert page.binding.undo_label() == f"Keep {name}"
    spin(lambda: host.requests("seg_render"))
    (rid, render), = host.requests("seg_render")
    shapes = {shape["id"]: shape for shape in render["recipe"]["shapes"]}
    assert render["recipe"]["result"] == [person]
    assert shapes[person]["leaf"]["hit"]["path"] == str(tmp_path / "person.bits"), (
        "the recipe names the worker's own crop file")
    rendered(page, rid, render)
    assert page.save() is True, "Save writes the render on screen"
    (saved, _), = host.saved
    assert Path(saved).read_bytes() == Path(render["output"]).read_bytes()
    page.canvas.binding.press((5.5, 0.5), (5.5, 0.5))
    page.canvas.binding.release((5.5, 0.5), (5.5, 0.5))
    assert page.binding.document.eye(person) is Eye.OFF
    assert page.binding.undo_label() == f"Un-keep {name}"
    assert page.undo_btn.get_tooltip_text() == f"Undo Un-keep {name} · Ctrl+Z"


def test_result_waiting_for_the_input_renders_once_the_window_writes_it(tmp_path):
    """Whole photo on an animation never rendered: only a model load released the wait."""
    host = Host(str(tmp_path), input=None)       # the window is still writing it
    page = SegmentPage(host)
    page.restore()
    pixbuf = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, False, 8, WIDTH, HEIGHT)
    assert pixbuf is not None, "GdkPixbuf returns None only when out of memory"
    pixbuf.fill(0x808080FF)
    page.show_source(pixbuf)
    assert page.binding is not None, "an image is open"
    page.binding.set_eye(WHOLE_PHOTO, Eye.ON)
    end = time.monotonic() + 3 * RENDER_DELAY_MS / 1000
    while time.monotonic() < end:                # past the render's debounce
        GLib.MainContext.default().iteration(False)
        time.sleep(0.005)
    assert host.requests("seg_render") == [], "nothing to render from yet"
    host.input = "input.png"
    page.input_ready()
    spin(lambda: host.requests("seg_render"))
    (_rid, render), = host.requests("seg_render")
    assert render["input"] == "input.png" and render["recipe"]["result"] == [WHOLE_PHOTO]
    assert host.loads == [], "no model load was needed"


def test_a_cut_renders_as_a_cut_in_the_recipe(page, tmp_path):
    page, host = page
    person, shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    page.binding.cut_from(person, shirt)
    spin(lambda: any(shirt in shape.get("cuts", ())
                     for _, req in host.requests("seg_render")
                     for shape in req["recipe"]["shapes"]))
    recipe = host.requests("seg_render")[-1][1]["recipe"]
    shapes = {shape["id"]: shape for shape in recipe["shapes"]}
    assert shapes[person]["cuts"] == [shirt], "Person's Result has Shirt cut out, soft-edged"


def test_matting_solves_the_kept_edge_and_result_reads_the_matte(page, tmp_path):
    page, host = page
    host.matting = EdgeQuality.SOFT
    page.output_changed()
    person, _shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    spin(lambda: host.requests("seg_matte"))
    (rid, request), = host.requests("seg_matte")
    assert request["asset"]["hit"]["path"] == str(tmp_path / "person.bits")
    matte = tmp_path / "person-matte.alpha8"
    matte.write_bytes(bytes([200]) * 40)
    page.on_reply(rid, {"type": "seg_matte", "source": request["asset"]["hit"]["path"],
                        "version": MATTE_VERSION,
                        "alpha": {"path": str(matte), "box": [0, 0, 40, 1]}, "id": rid})
    spin(lambda: any(shape.get("leaf", {}).get("alpha", {}).get("path") == str(matte)
                     for _, req in host.requests("seg_render")
                     for shape in req["recipe"]["shapes"]))


def refines(host):
    """The refines asked for so far; never a check of their keys."""
    return [(rid, req) for rid, req in host.requests("seg_edges") if not req.get("check")]


def checks(host):
    """The checks of the shown refines' keys asked for so far (seg_edges "check")."""
    return [(rid, req) for rid, req in host.requests("seg_edges") if req.get("check")]


def answer_checks(page, host):
    """Answer each check still out: every key as the refine gave it (edges_answer's)."""
    for rid, request in checks(host):
        if rid in page._jobs:
            page.on_reply(rid, {"type": "seg_edges_check", "id": rid, "rows": [
                {"id": ident, "key": f"k1-{ident}"} for ident in request["scope"]]})


def results(host):
    """Result's renders asked for so far, Compare's included; never a cut's hatch."""
    return [(rid, req) for rid, req in host.requests("seg_render") if "proposed" not in req]


# Each found row's strip on the photo's top row, by its place in the list: Person
# x 0-39, Shirt x 10-19. A group of them spans Person's.
SPANS = {0: (0, 40), 1: (10, 10)}
EDGE_ALPHA = 200
"""Every pixel of a test refine's edge: softer than SAM's, so a render reading it differs."""


def edges_answer(page, rid, request, see_through=0.0, seconds=None, value=EDGE_ALPHA,
                 key="k1", pixels=None):
    """The worker's seg_edges for a refine: each row it refined (the asked rows, or every
    kept one, with a group's parts and their cutters) gets an edge at "<rows>.<id>.alpha"
    and a key. Every pixel is ``value``, or ``pixels`` gives a row's own."""
    document = page.binding.document
    asked = request.get("scope") or [ident for ident in document.contributors()
                                     if ident in document.rows]
    touched = list(asked)
    for ident in asked:
        group = document.groups.get(ident)
        touched += [part for part in group.members if part not in touched] if group else []
    touched += [cut.cutter for cut in document.cuts.values()
                if cut.base in touched and cut.cutter not in touched]
    rows = []
    for ident in touched:
        x, width = SPANS.get(document.order.index(ident), SPANS[0])
        path = f"{request['rows']}.{ident}.alpha"
        Path(path).write_bytes((pixels or {}).get(ident, bytes([value]) * width))
        rows.append({"id": ident, "key": f"{key}-{ident}", "alpha": path,
                     "box": [x, 0, width, 1]})
    reply = {"type": "seg_edges", "rows": rows, "see_through": see_through,
             "solved": 1, "cached": 0, "id": rid}
    if seconds is not None:
        reply["seconds"] = seconds
    page.on_reply(rid, reply)


def leaf_alpha(render, ident):
    """The crop file a render's recipe draws ``ident``'s soft edge from."""
    shape = next(shape for shape in render["recipe"]["shapes"] if shape["id"] == ident)
    return shape["leaf"]["alpha"]["path"]


def refining(page, host, tmp_path, quality=EdgeQuality.REFINED):
    """Person kept at Off and shown; then ``quality`` picked: its refine is out.
    Returns the refine's id and request."""
    person, _shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    spin(lambda: results(host))
    rendered(page, *results(host)[0])
    host.set_edge_quality(quality)
    spin(lambda: refines(host))
    return refines(host)[-1]


def asked_to_save(page, monkeypatch):
    """Save, when it asks: the question it presents, not shown on screen."""
    presented = []
    monkeypatch.setattr(Adw.AlertDialog, "present",
                        lambda dialog, _parent: presented.append(dialog))
    assert page.save() is True
    (dialog,) = presented
    return dialog


def refined_toasts(host):
    """The toasts that said a refine landed: "Person's edge refined"."""
    return [toast for toast in host.shown if toast.title.endswith(" refined")]


def render_after(page, host, answer):
    """Run ``answer`` (a reply that changes Result), then return the render it asked for."""
    before = len(results(host))
    answer()
    spin(lambda: len(results(host)) > before)
    return results(host)[-1]


def refined_result(page, host, tmp_path, quality=EdgeQuality.REFINED, see_through=0.0):
    """Person kept at Off and shown; then ``quality`` picked, refined and shown.
    Returns the refine's request and the refined render's."""
    rid, refine = refining(page, host, tmp_path, quality)
    rid, render = render_after(page, host, lambda: edges_answer(page, rid, refine, see_through))
    rendered(page, rid, render)
    return refine, render


@pytest.mark.parametrize("quality", [EdgeQuality.REFINED, EdgeQuality.FINEST],
                         ids=["refined", "finest"])
def test_picking_a_refined_level_refines_every_kept_object_and_result_draws_its_edge(
        page, tmp_path, quality):
    page, host = page
    person, _shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    spin(lambda: results(host))
    (rid, first), = results(host)
    rendered(page, rid, first)
    assert refines(host) == [], "Off refines nothing"
    host.set_edge_quality(quality)
    spin(lambda: refines(host))
    (rid, refine), = refines(host)
    assert not host.requests("seg_matte"), "ViTMatte solves no object on its own"
    assert refine["recipe"] == first["recipe"], "the refine reads the objects as they show"
    assert refine["edge"] == quality.value and "base" not in refine, "no brush strokes"
    assert not {"scope", "coverage", "colors"} & set(refine), (
        "every kept object; it hands back each one's edge, and no picture to composite")
    assert page.slot.slot is Slot.STOP, "the slot offers Stop while it refines"
    assert page.save_btn.get_sensitive(), "Save asks, rather than wait in silence"
    rid, second = render_after(page, host, lambda: edges_answer(page, rid, refine))
    name = page.binding.document.rows[person].name
    assert page.binding.undo_label() == f"Refine {name}'s edge", "one Undo step"
    assert leaf_alpha(second, person) == f"{refine['rows']}.{person}.alpha", (
        "Result draws Person's refined edge, from the worker's own file")
    assert second["colors"] is True, "with the colors under it"
    rendered(page, rid, second)
    assert (page.slot.slot, page.slot.offered()) == (Slot.COMPARE, Offer.ENABLED), (
        "Compare, with Result at Off (the render before) to show")


def test_save_waits_until_the_refined_render_is_on_screen(page, tmp_path):
    page, host = page
    person, _shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    spin(lambda: host.requests("seg_render"))
    rid, render = host.requests("seg_render")[0]
    picture = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, True, 8, WIDTH, HEIGHT)
    assert picture is not None, "GdkPixbuf returns None only when out of memory"
    picture.savev(render["output"], "png", [], [])
    page.on_reply(rid, {"type": "seg_rendered", "output": render["output"], "id": rid})
    assert not page.can_save(), "the render is written, but Result still shows the one before"
    spin(lambda: page.can_save())


def subtitle(page, ident):
    return next(row.subtitle for row in rows(page) for row in row.walk() if row.ident == ident)


def test_a_found_objects_row_says_its_refine_though_not_where_it_came_from(page, tmp_path):
    """A found row's second line leaves out "Found" (noise beside its name), but never its
    refine: "Refined" shows on every row."""
    page, host = page
    refined_result(page, host, tmp_path)
    person, _shirt = page.binding.document.order
    row = next(found for top in rows(page) for found in top.walk() if found.ident == person)
    assert page._row_detail(row) == "Refined"


def test_an_edit_never_refines_by_itself_and_a_check_says_when_its_edge_is_out_of_date(
        page, tmp_path, monkeypatch):
    page, host = page
    refine, _render = refined_result(page, host, tmp_path)
    person, shirt = page.binding.document.order
    assert subtitle(page, person).endswith("· Refined")
    page.binding.set_eye(shirt, Eye.ON)
    spin(lambda: checks(host) and checks(host)[-1][1]["recipe"] != refine["recipe"])
    rid, check = checks(host)[-1]
    assert check["scope"] == [person], "only the objects that show a refine are checked"
    assert page.slot.slot is Slot.COMPARE, "Person's edge shows meanwhile: nothing waits"
    page.on_reply(rid, {"type": "seg_edges_check", "rows": [{"id": person, "key": "k2"}],
                        "id": rid})
    spin(lambda: page.slot.slot is Slot.REFINE_AGAIN)
    assert len(refines(host)) == 1, "an edit never reruns ViTMatte"
    assert "Refined · out of date" in page.status.get_text()
    assert subtitle(page, person).endswith("· Edges out of date"), "words, not a color alone"
    rendered(page, *results(host)[-1])
    dialog = asked_to_save(page, monkeypatch)
    assert host.saved == [], "Save asks first; it never saves old edges"
    assert dialog.get_response_enabled("shown"), "Result as it shows is on screen"
    dialog.emit("response", "refined")
    spin(lambda: len(refines(host)) == 2)
    assert refines(host)[-1][1]["scope"] == [person], "Refine first refines Person alone"


def test_an_edit_cancels_the_refine_out(page, tmp_path):
    page, host = page
    rid, refine = refining(page, host, tmp_path)
    shirt = page.binding.document.order[1]
    page.binding.set_eye(shirt, Eye.ON)
    spin(lambda: rid in host.abandoned)
    edges_answer(page, rid, refine)              # too late: it was abandoned
    assert page.slot.slot is Slot.REFINE_AGAIN
    assert len(refines(host)) == 1
    assert all(row.edge is None for row in page.binding.document.rows.values())


def test_undo_onto_a_refined_result_shows_it_without_refining(page, tmp_path):
    page, host = page
    _refine, refined_render = refined_result(page, host, tmp_path)
    shirt = page.binding.document.order[1]
    rendered(page, *render_after(page, host, lambda: page.binding.set_eye(shirt, Eye.ON)))
    _rid, back = render_after(page, host, page.binding.undo)
    assert back["recipe"] == refined_render["recipe"], "the refined edge, at once"
    assert len(refines(host)) == 1


def test_ctrl_z_takes_a_refine_back_and_redo_brings_it_without_refining(page, tmp_path):
    page, host = page
    _refine, refined_render = refined_result(page, host, tmp_path)
    person = page.binding.document.order[0]
    rid, back = render_after(page, host, page.binding.undo)
    assert page.binding.document.rows[person].edge is None
    assert back["recipe"] == results(host)[0][1]["recipe"], "SAM's edge again"
    rendered(page, rid, back)
    rid, again = render_after(page, host, page.binding.redo)
    assert again["recipe"] == refined_render["recipe"]
    rendered(page, rid, again)
    assert len(refines(host)) == 1 and len(refined_toasts(host)) == 1, (
        "Redo is no news: no refine, and no toast")


@pytest.mark.parametrize("end", ["seg_canceled", "error"])
def test_stop_keeps_the_level_and_says_stopping_until_the_worker_answers(page, tmp_path, end):
    page, host = page
    rid, _refine = refining(page, host, tmp_path)
    page.slot.button(Slot.STOP).emit("clicked")
    assert host.canceled == [rid] and rid not in host.abandoned, "its last reply still comes"
    assert host.matting is EdgeQuality.REFINED, "Stop keeps the level"
    assert STOPPING in page.status.get_text()
    assert (page.slot.slot, page.slot.offered()) == (Slot.STOP, Offer.DISABLED)
    page.on_reply(rid, {"type": end, "message": "stopped", "id": rid})
    assert "Refined · stopped" in page.status.get_text(), (
        "a worker that errors on its way out stopped all the same")
    assert (page.slot.slot, page.slot.offered()) == (Slot.REFINE_AGAIN, Offer.ENABLED)
    assert not page.edges_bar.get_visible()


def test_esc_stops_the_refine_and_keeps_the_level(page, tmp_path):
    page, host = page
    rid, _refine = refining(page, host, tmp_path, EdgeQuality.FINEST)
    assert "{Esc} stops" in page.status.get_text()
    assert page.escape() is True
    assert host.canceled == [rid] and host.matting is EdgeQuality.FINEST
    page.on_reply(rid, {"type": "seg_canceled", "id": rid})
    assert page.escape() is False, "nothing left to stop: Esc goes on to the window"


def test_soft_stops_and_resumes_its_edges(page, tmp_path):
    page, host = page
    host.set_edge_quality(EdgeQuality.SOFT)
    person, _shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    spin(lambda: host.requests("seg_matte"))
    (rid, _request), = host.requests("seg_matte")
    assert page.slot.slot is Slot.STOP
    page.slot.button(Slot.STOP).emit("clicked")
    assert rid in host.abandoned and host.matting is EdgeQuality.SOFT
    assert page.slot.slot is Slot.RESUME
    page.slot.button(Slot.RESUME).emit("clicked")
    spin(lambda: len(host.requests("seg_matte")) == 2)


def test_a_refine_toast_offers_undo_back_to_the_level_and_edge_before(page, tmp_path):
    page, host = page
    refined_result(page, host, tmp_path)
    spin(lambda: refined_toasts(host))
    person = page.binding.document.order[0]
    name = page.binding.document.rows[person].name
    toast = refined_toasts(host)[-1]
    assert (toast.title, toast.button) == (f"{name}'s edge refined", UNDO)
    rid, back = render_after(page, host, toast.clicked)
    assert host.matting is EdgeQuality.OFF
    assert page.binding.document.rows[person].edge is None, "its step is taken back too"
    assert page.binding.redo_label() == f"Refine {name}'s edge"
    rendered(page, rid, back)
    assert len(refined_toasts(host)) == 1, "an Undo is no news: no toast for it"


def test_refine_edge_again_and_its_undo_goes_back_to_the_edge_before(page, tmp_path):
    page, host = page
    refined_result(page, host, tmp_path)
    person = page.binding.document.order[0]
    first = page.binding.document.rows[person].edge
    page.refine_edge(person)
    spin(lambda: len(refines(host)) == 2)
    rid, again = refines(host)[-1]
    assert again["scope"] == [person], "Refine edge refines that object alone"
    rid, render = render_after(page, host,
                               lambda: edges_answer(page, rid, again, value=150, key="k2"))
    rendered(page, rid, render)
    spin(lambda: len(refined_toasts(host)) == 2)
    refined_toasts(host)[-1].clicked()
    assert host.matting is EdgeQuality.REFINED, "the level was Refined before it too"
    assert page.binding.document.rows[person].edge == first, "Person's edge before it"
    assert len(refines(host)) == 2, "Undo never refines"


class Entry(Enum):
    """Where Refine edge is asked for."""

    # The object menu's "Refine edge".
    MENU = "menu"
    # R with the pointer over the object on Source.
    KEY = "key"


@pytest.mark.parametrize("entry", list(Entry), ids=[entry.value for entry in Entry])
def test_refine_edge_at_off_sets_refined_and_refines_that_object_alone(page, tmp_path, entry):
    page, host = page
    person, shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    page.binding.set_eye(shirt, Eye.ON)
    spin(lambda: results(host))
    rendered(page, *results(host)[-1])
    _rid, before = results(host)[-1]
    if entry is Entry.MENU:
        page._actions.activate_action("refine-edge", GLib.Variant("x", person))
    else:
        page.canvas._pointer = page.canvas.image_to_widget(5.5, 0.5)    # Person only
        assert page._on_canvas_key(Gdk.KEY_r, Gdk.ModifierType(0)) is True
    assert host.matting is EdgeQuality.REFINED
    spin(lambda: refines(host))
    (rid, refine), = refines(host)
    assert refine["scope"] == [person], "Shirt keeps SAM's edge until it's refined too"
    assert subtitle(page, person).endswith("· Refining…")
    name = page.binding.document.rows[person].name
    # The footer names the object in every phase (segment_words.refining has each).
    assert f"Refining {name} · preparing" in page.status.get_text()
    page.on_reply(rid, {"type": "seg_progress", "phase": "refine", "done": 0, "total": 8,
                        "warming": True, "id": rid})
    assert f"Refining {name} · preparing the GPU, first time only" in page.status.get_text()
    page.on_reply(rid, {"type": "seg_progress", "phase": "refine", "done": 3, "total": 8,
                        "id": rid})
    assert f"Refining {name} · 3 / 8 tiles" in page.status.get_text()
    rid, render = render_after(page, host, lambda: edges_answer(page, rid, refine))
    assert leaf_alpha(render, person) == f"{refine['rows']}.{person}.alpha"
    assert leaf_alpha(render, shirt) == leaf_alpha(before, shirt), "Shirt draws SAM's edge"
    assert subtitle(page, person).endswith("· Refined")
    assert not subtitle(page, shirt).endswith("Refined")


def test_refine_edge_on_an_object_result_doesnt_show_changes_nothing_and_says_why(page,
                                                                                  tmp_path):
    page, host = page
    person, _shirt = found_all(page, host, tmp_path)
    assert page.binding.document.eye(person) is Eye.OFF, "found, not kept"
    page.refine_edge(person)
    settle_ms(3 * RENDER_DELAY_MS)
    assert host.matting is EdgeQuality.OFF, "the level stays"
    assert refines(host) == [], "nothing to refine"
    name = page.binding.document.rows[person].name
    assert host.shown[-1].title == f"Show {name} first: Refine edge refines what Result shows"


NO_PYTORCH = "this install has no PyTorch"
"""A worker's hello without PyTorch (torch_vitmatte.unavailable)."""


def test_refine_edge_without_pytorch_is_grayed_out_saying_why_and_never_runs(page, tmp_path):
    """No PyTorch in the worker: Edges grays out Refined, saying why, and Refine edge
    follows it in the menu, on R and on the Edit bar. No refine goes out that can't run."""
    page, host = page
    host.unavailable = NO_PYTORCH
    person, _shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    spin(lambda: results(host))
    rendered(page, *results(host)[-1])
    page.sync_refine_edge()                     # as the window does at the worker's hello
    why = "Needs PyTorch: this install has no PyTorch"
    menu = page._object_menu(person)
    items = [label for index in range(menu.get_n_items())
             for label in labels(menu.get_item_link(index, Gio.MENU_LINK_SECTION))]
    assert f"Refine edge · {why}" in items, "the menu item says why"
    assert page._actions.get_action_enabled("refine-edge") is False, "grayed out"
    page._actions.activate_action("refine-edge", GLib.Variant("x", person))
    page.canvas._pointer = page.canvas.image_to_widget(5.5, 0.5)    # Person only
    assert page._on_canvas_key(Gdk.KEY_r, Gdk.ModifierType(0)) is True
    assert host.shown[-1].title == why, "R says why"
    page.edit(person)
    assert page.edit_refine_btn.get_sensitive() is False
    assert page.edit_refine_btn.get_tooltip_text() == why
    page.edit_refine_btn.emit("clicked")
    settle_ms(3 * RENDER_DELAY_MS)
    assert refines(host) == [], "nothing sent that can't run"
    assert host.matting is EdgeQuality.OFF, "the level stays"


@pytest.mark.parametrize("link", list(GpuLink), ids=[link.value for link in GpuLink])
def test_refine_edge_without_pytorch_leads_to_gpu_support_as_edges_does(page, tmp_path, link):
    """Where the window can add PyTorch (SHOWN), Refine edge's "Needs PyTorch" leads to
    GPU support, as the Edges popover's does: a menu item below it, and R's toast's button.
    Where it can't (HIDDEN), neither shows."""
    page, host = page
    host.unavailable, host.gpu_link = NO_PYTORCH, link
    person, _shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    spin(lambda: results(host))
    rendered(page, *results(host)[-1])
    menu = page._object_menu(person)
    actions = [section.get_item_attribute_value(i, "action").unpack()
               for index in range(menu.get_n_items())
               if (section := menu.get_item_link(index, Gio.MENU_LINK_SECTION)) is not None
               for i in range(section.get_n_items())]
    shown = link is GpuLink.SHOWN
    assert ("win.gpu-support" in actions) is shown, "the menu's GPU support item"
    page.canvas._pointer = page.canvas.image_to_widget(5.5, 0.5)    # Person only
    assert page._on_canvas_key(Gdk.KEY_r, Gdk.ModifierType(0)) is True
    toast = host.shown[-1]
    assert toast.button == (GPU_SUPPORT if shown else ""), "R's toast's button"
    if shown:
        toast.clicked()
        assert host.gpu_opened == 1
    assert refines(host) == []


def test_ctrl_z_after_refine_edge_at_soft_goes_back_to_soft_as_its_toast_does(page,
                                                                              tmp_path):
    """Design P8: the refine toast's Undo and Ctrl+Z are the same step. Refine edge at Soft
    set Refined: Ctrl+Z takes the refine back and Edges back to Soft; Redo brings both,
    refining nothing again."""
    page, host = page
    person, _shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    spin(lambda: results(host))
    rendered(page, *results(host)[-1])
    host.set_edge_quality(EdgeQuality.SOFT)
    page.refine_edge(person)
    assert host.matting is EdgeQuality.REFINED
    spin(lambda: refines(host))
    rid, refine = refines(host)[-1]
    rendered(page, *render_after(page, host, lambda: edges_answer(page, rid, refine)))
    assert page.binding.document.rows[person].edge is not None
    assert page.undo() is True
    assert page.binding.document.rows[person].edge is None
    assert host.matting is EdgeQuality.SOFT, "Ctrl+Z goes back to the level it started at"
    assert page.redo() is True
    assert page.binding.document.rows[person].edge is not None
    assert host.matting is EdgeQuality.REFINED, "and Redo brings the refine's level back"
    settle_ms(3 * RENDER_DELAY_MS)
    assert len(refines(host)) == 1, "nothing refines again: the step holds the refine"


class InEdit(Enum):
    """How Refine edge is asked for inside Edit shape."""

    # R on the canvas.
    KEY = "key"
    # The Edit bar's "Refine edge" button.
    BUTTON = "button"


def refined_in_edit(page, host, tmp_path, entry):
    """Person kept at Off, opened in Edit shape and refined there through ``entry``; the
    refine answered and rendered. Returns Person and the page history's length before."""
    person, _shirt = found_all(page, host, tmp_path)
    binding = page.binding
    binding.set_eye(person, Eye.ON)
    spin(lambda: results(host))
    rendered(page, *results(host)[-1])
    page.edit(person)
    steps = len(binding.session.history.slots)
    if entry is InEdit.KEY:
        assert page._on_canvas_key(Gdk.KEY_r, Gdk.ModifierType(0)) is True
    else:
        page.edit_refine_btn.emit("clicked")
    assert host.matting is EdgeQuality.REFINED
    spin(lambda: refines(host))
    (rid, refine), = refines(host)
    assert refine["scope"] == [person]
    name = binding.document.rows[person].name
    assert f"Refining {name} · preparing" in page.status.get_text(), "named in Edit too"
    shown = render_after(page, host, lambda: edges_answer(page, rid, refine))
    assert leaf_alpha(shown[1], person) == f"{refine['rows']}.{person}.alpha", (
        "Result shows the refine while Edit is open")
    rendered_into_result(page, *shown)          # Save waits for Apply: not rendered()
    return person, steps


@pytest.mark.parametrize("entry", list(InEdit), ids=[entry.value for entry in InEdit])
def test_refine_edge_in_edit_is_an_edit_step_that_apply_keeps(page, tmp_path, entry):
    page, host = page
    person, steps = refined_in_edit(page, host, tmp_path, entry)
    binding = page.binding
    assert binding.editing is not None and person in binding.editing.edit.edges
    assert binding.document.rows[person].edge is None, "the row's only once applied"
    assert len(binding.session.history.slots) == steps, "an edit step, not a page step"
    binding.undo()
    assert not binding.editing.edit.edges, "Edit's Undo takes it back"
    binding.redo()
    assert person in binding.editing.edit.edges, "and its Redo brings it"
    binding.apply_edit()
    assert binding.editing is None
    assert binding.document.rows[person].edge is not None, "Apply keeps it"
    binding.undo()
    assert binding.document.rows[person].edge is None, "one page step with the edit"


def test_ctrl_z_in_edit_after_a_refine_from_off_goes_back_to_off_as_its_toast_does(page,
                                                                                  tmp_path):
    page, host = page
    person, _steps = refined_in_edit(page, host, tmp_path, InEdit.KEY)
    editing = page.binding.editing
    assert page.undo() is True
    assert host.matting is EdgeQuality.OFF, "Edit's Ctrl+Z takes Edges back to Off"
    assert not editing.edit.edges, "and the refine back"
    assert page.redo() is True
    assert person in editing.edit.edges and host.matting is EdgeQuality.REFINED
    settle_ms(3 * RENDER_DELAY_MS)
    assert len(refines(host)) == 1, "nothing refines again: the edit step holds the refine"


def test_refine_edge_in_edit_goes_with_discard_and_its_toast_undo_is_edits(page, tmp_path):
    page, host = page
    person, _steps = refined_in_edit(page, host, tmp_path, InEdit.KEY)
    binding = page.binding
    spin(lambda: refined_toasts(host))
    toast = refined_toasts(host)[-1]
    toast.clicked()
    assert binding.editing is not None and not binding.editing.edit.edges, (
        "the toast's Undo is Edit's Undo")
    binding.redo()
    binding.discard_edit()
    assert binding.editing is None
    assert binding.document.rows[person].edge is None, "Discard takes the refine back too"


class Touched(Enum):
    """The rows a refine in Edit shape gives an edge besides the edited one."""

    # Editing a group: its refine hands each part its edge.
    PARTS = "group parts"
    # Editing Person, with Shirt cut out of it: the cut's rim is Person's edge too.
    CUTTER = "cutter"


@pytest.mark.parametrize("touched", list(Touched), ids=[touched.value for touched in Touched])
def test_discard_after_a_refine_in_edit_takes_back_every_row_it_touched(page, tmp_path,
                                                                         touched):
    page, host = page
    person, shirt = found_all(page, host, tmp_path)
    binding = page.binding
    binding.set_eye(person, Eye.ON)
    target = person
    if touched is Touched.CUTTER:
        binding.cut_from(person, shirt)
    else:
        binding.set_eye(shirt, Eye.ON)
        binding.start_combine()
        binding.toggle_operand(person)
        binding.toggle_operand(shirt)
        binding.finish_combine()
        (target,) = binding.document.groups
    answered = set()
    refined_until_quiet(page, host, answered)
    page.edit(target)
    steps = len(binding.session.history.slots)
    assert page._on_canvas_key(Gdk.KEY_r, Gdk.ModifierType(0)) is True
    spin(lambda: refines(host))
    refined_until_quiet(page, host, answered)
    document = binding.document
    assert binding.editing is not None and document.rows[shirt].edge is None, (
        "every row the refine touched waits in the edit step, not the page's")
    assert len(binding.session.history.slots) == steps, "an edit step, not a page step"
    binding.discard_edit()
    assert [ident for ident, row in binding.document.rows.items() if row.edge is not None] == [], (
        "Discard takes back every edge the refine gave")
    assert len(binding.session.history.slots) == steps, "nothing went into page history"


def test_a_refine_restored_by_undo_gets_no_toast_and_compare_shows_at_once(page, tmp_path):
    page, host = page
    _refine, refined_render = refined_result(page, host, tmp_path)
    spin(lambda: refined_toasts(host))
    answer_checks(page, host)
    shirt = page.binding.document.order[1]
    rendered(page, *render_after(page, host, lambda: page.binding.set_eye(shirt, Eye.ON)))
    answer_checks(page, host)
    _rid, back = render_after(page, host, page.binding.undo)
    assert back["recipe"] == refined_render["recipe"]
    asked = len(results(host))
    rendered(page, *results(host)[-1])
    assert len(refined_toasts(host)) == 1, "an undo back onto a refine is no news"
    # Result at Off for this state is the first render, seen before the refine: Compare
    # shows it at once, with no render of its own.
    spin(lambda: page.slot.offered() is Offer.ENABLED)
    settle_ms(3 * RENDER_DELAY_MS)
    assert len(results(host)) == asked
    assert page.slot.slot is Slot.COMPARE


def test_compare_after_a_background_change_waits_for_the_models_edges_on_it(page, tmp_path):
    """Single's Compare showed the old background after a change: Segment's renders
    Result at Off again, on the new background, and offers nothing until it comes."""
    page, host = page
    _refine, refined_render = refined_result(page, host, tmp_path)
    answer_checks(page, host)
    assert page.slot.offered() is Offer.ENABLED, "Compare, on the transparent background"
    host.background = "#00ff00"
    rid, recolored = render_after(page, host, page.output_changed)
    assert (recolored["bg"], recolored["recipe"]) == ("#00ff00", refined_render["recipe"]), (
        "Result keeps its refined edge, on the green screen")
    assert page.slot.offered() is Offer.ENABLED, "until then, Result and Compare match"
    rid, off = render_after(page, host, lambda: rendered(page, rid, recolored))
    assert "colors" not in off and off["bg"] == "#00ff00", "Result at Off, on the green screen"
    assert not page.result.view.has_before(), "the transparent one is let go"
    assert page.slot.offered() is Offer.DISABLED, "nothing to compare with yet"
    rendered_file(page, rid, off)
    spin(lambda: page.slot.offered() is Offer.ENABLED)


def test_compares_render_never_holds_up_an_edits(page, tmp_path):
    """The worker takes requests in order: Compare's render, still out when an edit
    comes, is taken back, so the edit's render is next. Compare asks again later."""
    page, host = page
    refined_result(page, host, tmp_path)
    answer_checks(page, host)
    shirt = page.binding.document.order[1]
    rendered(page, *render_after(page, host, lambda: page.binding.set_eye(shirt, Eye.ON)))
    # Result at Off with Shirt was never seen: Compare renders it, once the check is in.
    compare_rid, compare = render_after(page, host, lambda: answer_checks(page, host))
    assert "colors" not in compare, "Compare's render, of Result at Off"
    rendered(page, *render_after(page, host, page.binding.undo))
    assert compare_rid in host.canceled, (
        "the edit's render goes next: Compare's comes back out of the worker's queue")
    asked = len(results(host))
    rendered(page, *render_after(page, host, page.binding.redo))   # Shirt kept again
    spin(lambda: len(results(host)) > asked + 1)
    _rid, again = results(host)[-1]
    assert again["recipe"] == compare["recipe"] and "colors" not in again, (
        "once nothing else is out, Compare asks for its picture again")


@pytest.mark.skipif(sys.platform != "win32",
                    reason="only Windows refuses to delete a file a process has open")
def test_refine_edge_goes_out_while_the_worker_still_writes_compares_render(page, tmp_path):
    """Refine edge takes Compare's render back out of the worker's queue, while the worker
    may still be writing its file. Deleting it then raised WinError 32: the refine never
    went, and the page said "Refining" for good. The file goes with the worker's last reply."""
    page, host = page
    refined_result(page, host, tmp_path)
    answer_checks(page, host)
    person, shirt = page.binding.document.order
    rendered(page, *render_after(page, host, lambda: page.binding.set_eye(shirt, Eye.ON)))
    compare_rid, compare = render_after(page, host, lambda: answer_checks(page, host))
    assert "colors" not in compare, "Compare's render, of Result at Off"
    output = Path(compare["output"])
    with output.open("xb") as writing:           # as the worker's _write_new opens it
        page.refine_edge(person)
        spin(lambda: len(refines(host)) == 2)
        assert refines(host)[-1][1]["scope"] == [person], "the refine goes all the same"
        assert compare_rid in host.canceled, "Compare's render comes back out of the queue"
        assert output.exists(), "the worker still has it open"
        writing.write(b"png")
    page.on_reply(compare_rid, {"type": "seg_rendered", "output": str(output), "id": compare_rid})
    assert not output.exists(), "its last reply came: the worker is done with it"


def test_compares_render_waits_for_the_pages_own_work(page, tmp_path):
    """Compare's picture is wanted while a cut's hatch is out: it goes once that ends."""
    page, host = page
    refined_result(page, host, tmp_path)
    answer_checks(page, host)
    host.background = "#00ff00"                # Result at Off on it: never seen
    recolored = render_after(page, host, page.output_changed)
    canvas = page.canvas
    canvas._pointer = canvas.image_to_widget(15.5, 0.5)
    canvas._keys = Keys.CTRL                   # Ctrl over Shirt: a cut's hatch goes out
    canvas.rehover()
    spin(lambda: any("proposed" in req for _, req in host.requests("seg_render")))
    hatch_rid, hatch = next((rid, req) for rid, req in host.requests("seg_render")
                            if "proposed" in req)
    asked = len(results(host))
    rendered(page, *recolored)
    settle_ms(3 * RENDER_DELAY_MS)
    assert len(results(host)) == asked, "Compare's render waits while the hatch is out"
    Path(hatch["output"]).write_bytes(bytes(hatch["box"][2] * hatch["box"][3]))
    page.on_reply(hatch_rid, {"type": "seg_effect", "box": hatch["box"],
                              "output": hatch["output"], "id": hatch_rid})
    spin(lambda: len(results(host)) > asked)
    assert "colors" not in results(host)[-1][1], "then it goes: Result at Off"


def test_a_refine_that_made_parts_see_through_offers_soft(page, tmp_path):
    page, host = page
    refined_result(page, host, tmp_path, see_through=0.5)
    spin(lambda: host.shown and "see-through" in host.shown[-1].title)
    toast = host.shown[-1]
    assert toast.button == BACK_TO_SOFT
    toast.clicked()
    assert host.matting is EdgeQuality.SOFT


def test_a_newer_refine_takes_down_the_see_through_warning(page, tmp_path):
    page, host = page
    refined_result(page, host, tmp_path, see_through=0.5)
    spin(lambda: host.shown and "see-through" in host.shown[-1].title)
    warning = host.shown[-1]
    page.binding.set_eye(page.binding.document.order[1], Eye.ON)
    page.refine_again()
    spin(lambda: len(refines(host)) == 2)
    assert warning.dismissed, "it was about the refine before"


def test_save_when_refined_saves_once_the_refine_shows(page, tmp_path, monkeypatch):
    page, host = page
    rid, refine = refining(page, host, tmp_path)
    dialog = asked_to_save(page, monkeypatch)
    assert dialog.get_response_label("refined") == SAVE_WHEN_REFINED
    dialog.emit("response", "refined")
    assert host.saved == []
    rendered(page, *render_after(page, host, lambda: edges_answer(page, rid, refine)))
    spin(lambda: host.saved)
    assert len(host.saved) == 1


def test_save_when_refined_waits_for_the_refines_colors(page, tmp_path, monkeypatch):
    """The refine's first render still owes colors: Save can't go yet, so "Save when
    refined" waits for them, and goes once they're in."""
    page, host = page
    rid, refine = refining(page, host, tmp_path)
    asked_to_save(page, monkeypatch).emit("response", "refined")
    answered = {rid, *(ident for ident, _render in results(host))}
    edges_answer(page, rid, refine)
    refined_until_quiet(page, host, answered, colors_pending=2)
    assert host.saved == [], "the colors are still on their way"
    (colors_rid, _colors), = host.requests("seg_colors")
    page.on_reply(colors_rid, {"type": "seg_colors", "solved": 2, "id": colors_rid})
    refined_until_quiet(page, host, answered)
    spin(lambda: host.saved)
    assert len(host.saved) == 1


class Landed(Enum):
    """What the refine left out when it landed under an open Save question."""

    # Its render is on screen with its colors: Save goes at once.
    READY = "ready"
    # Its render still owes colors: Save goes once they're in.
    COLORS = "colors pending"


@pytest.mark.parametrize("landed", list(Landed), ids=[landed.value for landed in Landed])
def test_save_when_refined_answered_after_the_refine_landed_saves(page, tmp_path,
                                                                  monkeypatch, landed):
    page, host = page
    rid, refine = refining(page, host, tmp_path)
    dialog = asked_to_save(page, monkeypatch)
    answered = {rid, *(ident for ident, _render in results(host))}
    edges_answer(page, rid, refine)
    pending = 2 if landed is Landed.COLORS else 0
    refined_until_quiet(page, host, answered, colors_pending=pending)
    assert host.saved == [], "the question is still open"
    dialog.emit("response", "refined")
    if landed is Landed.COLORS:
        assert host.saved == [], "the colors are still on their way"
        (colors_rid, _colors), = host.requests("seg_colors")
        page.on_reply(colors_rid, {"type": "seg_colors", "solved": 2, "id": colors_rid})
        refined_until_quiet(page, host, answered)
    spin(lambda: host.saved)
    assert len(host.saved) == 1
    assert len(refines(host)) == 1, "nothing refines again"


def test_save_when_refined_is_dropped_by_a_stop(page, tmp_path, monkeypatch):
    """Stop, then Refine again of the same objects: the Save was for the refine the user
    stopped."""
    page, host = page
    rid, refine = refining(page, host, tmp_path)
    asked_to_save(page, monkeypatch).emit("response", "refined")
    page.stop_edges()
    page.on_reply(rid, {"type": "seg_canceled", "id": rid})
    page.refine_again()
    spin(lambda: len(refines(host)) == 2)
    rid, again = refines(host)[-1]
    assert again["recipe"] == refine["recipe"], "the same objects, refined again"
    rendered(page, *render_after(page, host, lambda: edges_answer(page, rid, again)))
    settle_ms(3 * RENDER_DELAY_MS)
    assert host.saved == [], "Stop dropped the Save that waited for it"


class Fails(Enum):
    """When the refine fails, against Save's question."""

    # After "Save when refined": the Save waiting for it is dropped.
    AFTER_THE_ANSWER = "after the answer"
    # While the question is open: the answer comes after the refine failed.
    WHILE_ASKING = "while asking"


@pytest.mark.parametrize("fails", list(Fails), ids=[fails.value for fails in Fails])
def test_save_when_refined_is_dropped_by_a_failed_refine_saying_so(page, tmp_path,
                                                                  monkeypatch, fails):
    """The refine "Save when refined" waits for fails: that Save is off, and a dialog says
    so beside the slot's Refine again. A later refine saves nothing."""
    page, host = page
    rid, refine = refining(page, host, tmp_path)
    dialog = asked_to_save(page, monkeypatch)
    if fails is Fails.AFTER_THE_ANSWER:
        dialog.emit("response", "refined")
    page.on_reply(rid, {"type": "error", "message": "No module named 'torch'", "id": rid})
    if fails is Fails.WHILE_ASKING:
        dialog.emit("response", "refined")
    [(heading, try_again)] = host.save_failures
    assert heading == SAVE_DROPPED, "a dialog says so, with Try again"
    assert (page.slot.slot, page.slot.offered()) == (Slot.REFINE_AGAIN, Offer.ENABLED)
    assert page.save_btn.get_sensitive(), "Save asks again, rather than wait in silence"
    page.refine_again()
    spin(lambda: len(refines(host)) == 2)
    rid, again = refines(host)[-1]
    rendered(page, *render_after(page, host, lambda: edges_answer(page, rid, again)))
    settle_ms(3 * RENDER_DELAY_MS)
    assert host.saved == [], "the failure dropped the Save that waited for it"


def test_picking_finest_after_refined_refines_again_from_sams_edges(page, tmp_path):
    """Refined, then Finest: Finest refines anew, reading SAM's edges, never Refined's;
    Refined's edge shows meanwhile."""
    page, host = page
    first, refined_render = refined_result(page, host, tmp_path)
    host.set_edge_quality(EdgeQuality.FINEST)
    spin(lambda: len(refines(host)) == 2)
    _rid, finest = refines(host)[-1]
    assert finest["edge"] == EdgeQuality.FINEST.value
    assert finest["recipe"] == first["recipe"], "it reads SAM's edges"
    person = page.binding.document.order[0]
    assert page.binding.document.rows[person].edge is not None, "Refined's edge stays"


def test_keep_none_cancels_the_refine_out(page, tmp_path):
    page, host = page
    rid, _refine = refining(page, host, tmp_path)
    page.keep_none()
    spin(lambda: rid in host.abandoned)
    assert page.slot.slot is not Slot.STOP


def test_a_refine_reports_its_time_for_the_cost_line(page, tmp_path):
    page, host = page
    rid, refine = refining(page, host, tmp_path)
    edges_answer(page, rid, refine, seconds=12.5)
    assert host.timings == [(EdgeQuality.REFINED, 12.5)]


def test_the_footer_and_the_bar_follow_each_phase(page, tmp_path):
    page, host = page
    rid, _refine = refining(page, host, tmp_path)
    motion = page._edges_motion
    assert motion.shows is Bar.PULSE, "the bar pulses from the click"

    def progress(phase, done=0, total=0):
        page.on_reply(rid, {"type": "seg_progress", "phase": phase, "done": done,
                            "total": total, "id": rid})
        return page.status.get_text()
    assert "Refined · preparing" in progress("prepare")
    assert "downloading ViTMatte · 1.0 MB of 2.0 MB" in progress("download", 2**20, 2**21)
    assert "loading ViTMatte" in progress("load")
    assert motion.shows is Bar.PULSE, "no count to show yet"
    assert "3 of 4" in progress("refine", 3, 4)
    assert page.edges_bar.get_fraction() == pytest.approx(REFINE_SHARE * 3 / 4), (
        "the tiles fill the bar's first part")
    assert "matching colors · 1 of 2" in progress("colors", 1, 2)
    assert page.edges_bar.get_fraction() == pytest.approx(
        REFINE_SHARE + (1 - REFINE_SHARE) / 2), "the colors fill the rest"
    text = progress("warming-up")
    assert text.startswith("Refining edges · Refined"), "a phase it doesn't know is working"
    assert motion.shows is Bar.PULSE


def test_the_gpu_failing_twice_asks_before_the_cpu(page, tmp_path):
    page, host = page
    rid, refine = refining(page, host, tmp_path)
    assert "device" not in refine, "the GPU first"
    page.on_reply(rid, {"type": "edge_ask_cpu", "quality": "refined", "reason": "out of memory",
                        "seconds": 90, "message": "", "id": rid})
    toast = host.shown[-1]
    assert toast.button == "Run on the CPU (about 2 min)"
    assert len(refines(host)) == 1, "nothing runs on the CPU until the user says so"
    toast.clicked()
    spin(lambda: len(refines(host)) == 2)
    rid, refine = refines(host)[-1]
    assert refine["device"] == "cpu"
    rendered(page, *render_after(page, host, lambda: edges_answer(page, rid, refine)))
    page.binding.set_eye(page.binding.document.order[1], Eye.ON)
    page.refine_again()
    spin(lambda: len(refines(host)) == 3)
    assert "device" not in refines(host)[-1][1], (
        "the CPU was for that one refine: the next tries the GPU first")


class DragGesture:
    """The canvas's GestureDrag, as its handlers read it: where the press began."""

    def __init__(self, x, y):
        self.start = (x, y)

    def get_start_point(self):
        return True, *self.start

    def get_current_event_state(self):
        return Gdk.ModifierType(0)


def canvas_drag(canvas, start, end, steps=8, moved=lambda: None):
    """A press, motions and a release on the canvas, in source pixels, through its handlers.

    ``moved`` runs after the motions, before the release.
    """
    x0, y0 = canvas.image_to_widget(*start)
    x1, y1 = canvas.image_to_widget(*end)
    gesture = DragGesture(x0, y0)
    canvas._on_press(gesture, x0, y0)
    for step in range(1, steps + 1):
        canvas._on_drag(gesture, (x1 - x0) * step / steps, (y1 - y0) * step / steps)
    moved()
    canvas._on_release(gesture, x1 - x0, y1 - y0)


def drafts(host):
    return [(rid, req) for rid, req in host.requests("seg_refine") if req.get("draft")]


def test_a_dragged_box_waits_in_its_bar_decodes_when_it_rests_and_enter_keeps_it(page):
    page, host = page
    canvas = page.canvas
    spin(lambda: canvas.get_width() > 0)
    hovers = []
    canvas.on_hover = lambda hover, x, y: hovers.append(hover)

    def no_badge_while_dragged():
        # The press resolved what a click would do; once the box latched, nothing more.
        latched = hovers.index(None)
        assert [hover for hover in hovers[latched:] if hover is not None] == [], (
            "a box drag moves only the box: no hit test, no badge")
    canvas_drag(canvas, (8.0, 4.0), (40.0, 28.0), moved=no_badge_while_dragged)
    assert page.bars.get_visible_child_name() == "draft"
    assert page.draft_keep_btn.get_label() == "Keep"
    assert host.requests("seg_refine") == [], "the decode waits for the box to rest"
    spin(lambda: drafts(host))
    (rid, draft), = drafts(host)
    assert draft["box"] == list(page.binding.find_draft.box)
    contour = [[[8, 4], [40, 4], [40, 28], [8, 28]]]
    page.on_reply(rid, {"type": "seg_mask", "mask": "draft.png", "contour": contour,
                        "draft": True, "id": rid})
    assert page.binding.find_draft.outline == (((8.0, 4.0), (40.0, 4.0), (40.0, 28.0),
                                               (8.0, 28.0)),)
    canvas.do_snapshot(Gtk.Snapshot())          # the outline, labelled Draft, and the handles
    assert page.confirm() is True, "Enter keeps the box"
    (_, find), = [(rid, req) for rid, req in host.requests("seg_refine") if not req.get("draft")]
    assert find["box"] == [8, 4, 40, 28] and find["purpose"] == "find"
    assert page.bars.get_visible_child_name() == "pick"
    assert len(page.binding.session.history.slots) == 1, "the kept box is one Undo step"


def test_a_box_changed_before_its_decode_lands_asks_again_and_drops_the_old_answer(page):
    page, host = page
    canvas = page.canvas
    spin(lambda: canvas.get_width() > 0)
    canvas_drag(canvas, (8.0, 4.0), (40.0, 28.0))
    spin(lambda: drafts(host))
    (old, _), = drafts(host)
    canvas_drag(canvas, (40.0, 28.0), (56.0, 30.0))   # the bottom-right handle
    spin(lambda: len(drafts(host)) == 2)
    assert old in host.abandoned, "the older box's decode is stopped"
    stale = [[[0, 0], [1, 0], [1, 1]]]
    page.on_reply(old, {"type": "seg_mask", "mask": "old.png", "contour": stale, "draft": True,
                        "id": old})
    assert page.binding.find_draft.outline == (), "an answer for the older draft never shows"


def test_a_box_drawn_while_sam_loads_waits_for_the_model_then_decodes_and_keeps(page):
    page, host = page
    host.sam = Sam.LOADING
    canvas = page.canvas
    spin(lambda: canvas.get_width() > 0)
    canvas_drag(canvas, (8.0, 4.0), (40.0, 28.0))
    spin(lambda: host.loads)                    # its decode asked for the model
    assert page.binding.find_draft.box == (8, 4, 40, 28), "the box stays while SAM loads"
    assert canvas.draft_note == "Waiting for the model"
    assert drafts(host) == []
    canvas.do_snapshot(Gtk.Snapshot())          # the box, saying it waits for the model
    host.sam_loaded()
    (_, draft), = drafts(host)
    assert draft["box"] == [8, 4, 40, 28], "the decode goes the moment the model is ready"
    assert canvas.draft_note == ""
    assert page.confirm() is True
    (_, find), = [(rid, req) for rid, req in host.requests("seg_refine") if not req.get("draft")]
    assert find["box"] == [8, 4, 40, 28], "Keep finds the box"


def test_keep_while_sam_loads_finds_the_box_once_the_model_is_ready(page):
    page, host = page
    host.sam = Sam.LOADING
    canvas = page.canvas
    spin(lambda: canvas.get_width() > 0)
    canvas_drag(canvas, (8.0, 4.0), (40.0, 28.0))
    assert page.confirm() is True               # Enter before the decode even went out
    assert page.binding.find_draft is None
    assert len(page.binding.session.history.slots) == 1, "the find waits in history"
    host.sam_loaded()
    (_, find), = [(rid, req) for rid, req in host.requests("seg_refine") if not req.get("draft")]
    assert find["box"] == [8, 4, 40, 28]


def test_a_click_on_nothing_previews_its_draft_and_esc_drops_it(page):
    page, host = page
    canvas = page.canvas
    spin(lambda: canvas.get_width() > 0)
    canvas_drag(canvas, (20.5, 10.5), (20.5, 10.5), steps=1)     # a click
    assert page.bars.get_visible_child_name() == "draft"
    spin(lambda: drafts(host))
    (_, draft), = drafts(host)
    assert draft["points"] == [[20.5, 10.5, 1]] and "box" not in draft
    canvas.do_snapshot(Gtk.Snapshot())          # its ＋ point
    assert page.escape() is True
    assert page.binding.find_draft is None and page.bars.get_visible_child_name() == "pick"
    assert [req for _, req in host.requests("seg_refine") if not req.get("draft")] == [], (
        "a discarded draft finds nothing")


def test_the_first_use_strip_hides_while_a_new_object_waits(page):
    page, _host = page
    canvas = page.canvas
    spin(lambda: canvas.get_width() > 0)
    assert page.strip.get_reveal_child(), "a first use shows how to start"
    canvas_drag(canvas, (20.5, 10.5), (20.5, 10.5), steps=1)     # a click
    assert not page.strip.get_reveal_child(), (
        "'Click an object, or drag a box' would contradict the draft's own bar")
    page.escape()
    assert page.strip.get_reveal_child(), "the strip comes back until it's done teaching"


def test_the_badge_names_the_click_and_edit_shape_swaps_the_bar(page, tmp_path):
    page, host = page
    person, _shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    spin(lambda: page.binding.pointer.doc is page.binding.document)
    name = page.binding.document.rows[person].name
    page._on_hover(page.binding.hover((5.5, 0.5), (5.5, 0.5)), 40.0, 40.0)
    assert page.badge.get_visible() and page.badge_lbl.get_text() == f"○ Un-keep {name}"
    page.edit(person)
    assert page.bars.get_visible_child_name() == "edit"
    assert page.editing_lbl.get_text() == f"✎ Editing {name}"
    assert page.waiting_lbl.get_text() == "Apply or discard the edit"
    assert page.status.get_text().endswith("{Esc} discards the edit")
    assert page.escape() is True
    assert page.bars.get_visible_child_name() == "pick"


def test_save_says_what_it_does_once_nothing_waits(page, tmp_path):
    """Save's tooltip says why it waits while it does, and otherwise what it saves and its key."""
    page, host = page
    assert page.save_btn.get_tooltip_text() == "Keep an object to save", (
        "with nothing kept, the tooltip says why Save waits")
    person, _shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    spin(lambda: results(host))
    (rid, render), = results(host)
    rendered(page, rid, render)
    assert page.save_btn.get_tooltip_text() == "Save what Result shows · Ctrl+S", (
        "nothing waits: the tooltip says what Save does, not nothing")


def labels(menu):
    return [menu.get_item_attribute_value(i, "label").unpack() for i in range(menu.get_n_items())]


def test_the_right_click_menu_lists_the_objects_here_then_the_targets_actions(page, tmp_path):
    page, host = page
    person, shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    spin(lambda: page.binding.pointer.doc is page.binding.document)
    page._on_menu(20.0, 20.0, (12.5, 0.5))
    model = page.menu.get_menu_model()
    first = model.get_item_link(0, Gio.MENU_LINK_SECTION)
    assert labels(first) == ["Objects here", "Find object here"]
    here = first.get_item_link(0, Gio.MENU_LINK_SUBMENU)
    names = [page.binding.document.rows[ident].name for ident in (person, shirt)]
    assert labels(here) == names, "the stack at the pixel, largest first"
    actions = model.get_item_link(1, Gio.MENU_LINK_SECTION)
    assert labels(actions)[0] == "Un-keep", "the badge's target: a click here un-keeps Person"


def test_the_canvas_menu_shows_all_of_itself(page, tmp_path):
    """GTK adds a menu's separators after it's built; the menu opens with room for them."""
    page, host = page
    person, _shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    spin(lambda: page.binding.pointer.doc is page.binding.document)
    page._on_menu(20.0, 20.0, (12.5, 0.5))
    settle(page.menu.get_mapped)

    assert_shows_all(page.menu, "the canvas menu")


def found_with_other_shapes(page, host, tmp_path):
    """A find at an empty pixel, answered with three shapes: the row gets two others."""
    page.binding.find_here((50.5, 0.5))
    spin(lambda: host.requests("seg_refine"))
    (rid, _), = host.requests("seg_refine")
    shapes = [strip_record(tmp_path, f"shape-{n}", 44, width)
              for n, width in enumerate((12, 9, 6), 1)]
    page.on_reply(rid, {"type": "seg_found", "id": rid, "best_index": 0, "candidates": [
        {**shape, "output": n, "score": score}
        for n, (shape, score) in enumerate(zip(shapes, (0.95, 0.71, 0.4), strict=True))]})
    spin(lambda: page.binding.document.order
         and page.binding.pointer.doc is page.binding.document)
    ident, = page.binding.document.order
    spin(lambda: ("object", ident) in page._row_widgets)
    return ident


class Reached(Enum):
    """A refine Source draws on an object other than the one refined."""

    # Person and Shirt combined, the group refined: it draws as its refined parts make it.
    GROUP = "group"
    # Shirt cut from Person, Shirt refined: its rim bites Person's fill, and the cut's
    # outline follows it.
    CUTTER = "cutter"


@pytest.mark.parametrize("reached", list(Reached), ids=[reached.value for reached in Reached])
def test_source_draws_a_refine_that_reaches_a_group_or_a_cuts_base(page, tmp_path, reached):
    page, host = page
    person, shirt = found_all(page, host, tmp_path)
    binding = page.binding
    binding.set_eye(person, Eye.ON)
    spin(lambda: results(host))
    rendered(page, *results(host)[-1])
    if reached is Reached.GROUP:
        binding.set_eye(shirt, Eye.ON)
        binding.start_combine()
        binding.toggle_operand(person)
        binding.toggle_operand(shirt)
        binding.finish_combine()
        (refined,) = binding.document.groups
        shown = refined
        # The part refined across x 0-39 faint, under HALF; the one across x 10-19 solid.
        order = binding.document.order
        widths = {ident: SPANS.get(order.index(ident), SPANS[0])[1] for ident in (person, shirt)}
        pixels = {ident: bytes([255 if width == 10 else 60]) * width
                  for ident, width in widths.items()}
    else:
        binding.cut_from(person, shirt)
        refined, shown = shirt, person
        # Shirt's left half solid, its right half under HALF: only the left half cuts.
        pixels = {shirt: bytes([255]) * 5 + bytes([100]) * 5}
    page.refine_edge(refined)
    spin(lambda: refines(host))
    rid, refine = refines(host)[-1]
    render_after(page, host, lambda: edges_answer(page, rid, refine, pixels=pixels))
    canvas = page.canvas
    spin(lambda: dict(canvas.scene.shapes).get(shown) is not None)
    outline = dict(canvas.scene.shapes)[shown]
    if reached is Reached.GROUP:
        assert (outline.x, outline.width, outline.area) == (10, 10, 10), (
            "the group at HALF: its solid part, not its parts' hard union (x 0-39)")
    else:
        assert (outline.x, outline.width, outline.area) == (0, 40, 35), (
            "Person less the cutter's solid half (x 10-14); its faint half bites under HALF")
        (cut,) = canvas.scene.cuts
        assert (cut.x, cut.width, cut.area) == (10, 5, 5), "the cut's outline follows the rim"


def test_a_rows_menu_with_other_shapes_shows_all_of_itself(page, tmp_path):
    """Its "Other shapes SAM found" title is wider than its rows: it was cut off."""
    page, host = page
    ident = found_with_other_shapes(page, host, tmp_path)
    assert page._alternates_menu(ident).get_n_items() == 2, "the row offers its other shapes"
    row = page._items[("object", ident)].row
    widget = page._row_widgets[("object", ident)]
    # Laid out, as a row someone right-clicks is: a menu on a row not laid out yet waits
    # for it, and by then GTK has built its rows.
    settle(lambda: widget.get_mapped() and widget.get_width() > 0)
    page._open_row_menu(row, widget, widget.get_width() / 2, widget.get_height() / 2)
    settle(page._row_menu.get_mapped)

    assert_shows_all(page._row_menu, "a row's menu")


def test_the_changed_toast_shows_once(page, tmp_path):
    page, host = page
    assert host.toasts.count("Segment changed: one workspace, drag draws a box, {Space} pans") == 1
    page.page_shown(Visibility.HIDDEN)
    page.page_shown(Visibility.SHOWN)
    assert len(host.toasts) == 1


def tree_row(page, ident):
    return next(page.tree.get_row(i) for i in range(page.tree.get_n_items())
                if page.tree.get_row(i).get_item().row.key == ("object", ident))


def test_a_branch_collapses_only_by_hand_and_stays_so_when_the_list_changes(page, tmp_path):
    page, host = page
    person, shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    page.binding.cut_from(person, shirt)        # a cut sub-row: the list's shape changes
    assert tree_row(page, person).get_expanded(), "a rebuild never collapses a branch"
    tree_row(page, person).set_expanded(False)
    page.binding.undo()                         # the shape changes back
    assert not tree_row(page, person).get_expanded(), "a collapsed branch is remembered"


def test_every_canvas_state_draws_without_error(page, tmp_path):
    """A drawing error inside GTK's own snapshot only prints; called here, it fails the test."""
    page, host = page
    person, shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    spin(lambda: page.binding.pointer.doc is page.binding.document and page.canvas.get_width())
    canvas = page.canvas
    canvas._pointer = canvas.image_to_widget(15.5, 0.5)
    canvas._keys = Keys.CTRL                   # a cut's ants, and its hatch from the worker
    canvas.rehover()
    spin(lambda: any("proposed" in req for _, req in host.requests("seg_render")))
    rid, hatch = next((rid, req) for rid, req in host.requests("seg_render") if "proposed" in req)
    x, y, width, height = hatch["box"]
    Path(hatch["output"]).write_bytes(bytes([2]) * (width * height))   # every pixel REMOVED
    page.on_reply(rid, {"type": "seg_effect", "box": hatch["box"], "output": hatch["output"],
                        "id": rid})
    assert canvas.hatch is not None, "the hatch shows the worker's own effect tile"
    canvas.do_snapshot(Gtk.Snapshot())
    page.binding.cut_from(person, shirt)
    canvas._pointer = canvas.image_to_widget(30.5, 0.5)
    canvas.rehover()
    canvas.do_snapshot(Gtk.Snapshot())
    page.binding.find_here((50.5, 0.5))         # a numbered pending find
    canvas.do_snapshot(Gtk.Snapshot())
    page.edit(person)
    binding = page.binding
    binding.press((0.0, 0.0), (2.0, 0.2))      # a box drawn in Edit shape, with handles
    binding.drag((40.0, 20.0), (30.0, 10.0))
    binding.release((40.0, 20.0), (30.0, 10.0))
    binding.press((5.0, 0.0), (35.5, 0.5))     # a ＋ point
    binding.release((5.0, 0.0), (35.5, 0.5))
    binding.set_tool(Tool.PAINT_IN)             # the brush ring
    canvas._keys = Keys.PLAIN
    assert binding.editing.draft.box is not None and binding.editing.draft.prompts
    canvas.do_snapshot(Gtk.Snapshot())


def test_source_draws_a_refined_edge_its_fill_soft_and_its_outline_at_half(page, tmp_path):
    """Source pairs with Result: the fill follows the refined edge, and the outline and ants
    its pixels of at least HALF. The shimmer plays along the band, the reveal as it lands."""
    page, host = page
    rid, refine = refining(page, host, tmp_path)
    person = page.binding.document.order[0]
    canvas = page.canvas
    band = tmp_path / "band.png"
    strip = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, False, 8, 40, 1)
    assert strip is not None, "GdkPixbuf returns None only when out of memory"
    strip.fill(0xFFFFFFFF)
    strip.savev(str(band), "png", [], [])
    page.on_reply(rid, {"type": "seg_progress", "phase": "band",
                        "band": {"path": str(band), "box": [0, 0, 40, 1]}, "id": rid})
    spin(lambda: canvas._band is not None)
    canvas.do_snapshot(Gtk.Snapshot())          # the shimmer, along the band only
    # Strands at the left, opaque enough; a faint feather at the right, under HALF.
    edge = bytes([200]) * 20 + bytes([60]) * 20
    refined = render_after(page, host,
                           lambda: edges_answer(page, rid, refine, pixels={person: edge}))
    spin(lambda: canvas.scene.kept_soft)
    (soft,), (kept,) = canvas.scene.kept_soft, canvas.scene.kept
    assert soft.pixels == edge, "the fill follows the refined edge, faint where it's faint"
    assert (kept.x, kept.width, kept.area) == (0, 20, 20), "the outline, at HALF"
    assert dict(canvas.scene.shapes) == {person: kept}, "the ants follow it too"
    assert canvas._edge_reveal_t0 is not None or not motion.animations_on(), (
        "Source reveals the new edge")
    canvas.do_snapshot(Gtk.Snapshot())          # mid-reveal
    rendered(page, *refined)
    assert canvas._band is None, "the shimmer stops once the refine is in"
    host.set_edge_quality(EdgeQuality.OFF)
    assert canvas.scene.kept_soft == () and canvas.scene.kept[0].width == 40, (
        "at Off, Source draws SAM's edge again")


def test_a_click_on_source_hits_a_refined_object_where_its_edge_is_at_least_half(
        page, tmp_path):
    """Source's click target pairs with its outline: a refined object's pixels of at least
    HALF. The document keeps its hard masks."""
    page, host = page
    rid, refine = refining(page, host, tmp_path)
    person = page.binding.document.order[0]
    edge = bytes([200]) * 20 + bytes([60]) * 20     # strands, then a faint feather
    refined = render_after(page, host,
                           lambda: edges_answer(page, rid, refine, pixels={person: edge}))
    rendered(page, *refined)
    spin(lambda: page.canvas.scene.kept_soft)
    binding = page.binding

    def target(x):
        at = (x, 0.5)
        return binding.pointer.target(page.canvas.image_to_widget(*at), at)
    assert target(5.5) == SetEye(person, Eye.OFF), "the strands are Person's"
    assert target(30.5) == Find((30, 0)), "the faint feather isn't Person's to click"
    assert binding.document.hard(person).width == 40, "the document keeps its hard mask"
    host.set_edge_quality(EdgeQuality.OFF)
    assert target(30.5) == SetEye(person, Eye.OFF), "at Off, SAM's edge is the target again"


class Level(Enum):
    """The Edge quality an Edit shape opens at."""

    # SAM's soft edge: the tint is the decode's own.
    OFF = "off"
    # A refine shows: the tint is the refined edge, the outline that at HALF.
    REFINED = "refined"


@pytest.mark.parametrize("level", list(Level), ids=[level.value for level in Level])
def test_edit_tints_the_soft_edge_being_painted_on(page, tmp_path, level):
    page, host = page
    if level is Level.REFINED:
        rid, refine = refining(page, host, tmp_path)
        person = page.binding.document.order[0]
        edge = bytes([200]) * 20 + bytes([60]) * 20
        refined = render_after(page, host,
                               lambda: edges_answer(page, rid, refine, pixels={person: edge}))
        rendered(page, *refined)
    else:
        person, _shirt = found_all(page, host, tmp_path)
        page.binding.set_eye(person, Eye.ON)
        edge = bytes([255]) * 40                 # strip_record's decode
    page.edit(person)
    scene = page.canvas.scene
    assert scene.edit_soft is not None and scene.edit_soft.pixels == edge, (
        "the tint is the soft edge the strokes paint on")
    assert scene.edit.width == (20 if level is Level.REFINED else 40), "the outline at HALF"
    page.canvas.do_snapshot(Gtk.Snapshot())


def test_resting_the_pointer_shows_the_peek_after_its_delay(page, tmp_path):
    page, host = page
    person, shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    spin(lambda: page.binding.pointer.doc is page.binding.document and page.canvas.get_width())
    canvas = page.canvas
    canvas.peek_ms = 1
    canvas._pointer = canvas.image_to_widget(15.5, 0.5)
    canvas._restart_rest()                      # what each pointer motion does
    spin(lambda: canvas.hover_state is not None and canvas.hover_state.peek)
    assert canvas.hover_state.peek == (shirt,), "the other object under the pointer, outlined"


@pytest.mark.parametrize(("page", "support", "shown"), [
    # Before the worker's "ready": the group shows at once, not an empty sidebar.
    ("segment", SegSupport.UNKNOWN, Visibility.SHOWN),
    ("segment", SegSupport.AVAILABLE, Visibility.SHOWN),
    # A worker without SAM: its tab hides, and so does the group.
    ("segment", SegSupport.MISSING, Visibility.HIDDEN),
    # Single keeps its own Model group, whatever the worker says.
    ("single", SegSupport.UNKNOWN, Visibility.HIDDEN),
], ids=["segment-before-ready", "segment-ready", "segment-without-sam", "single"])
def test_segments_settings_show_on_its_page_before_the_worker_is_ready(page, support, shown):
    visible = seg_settings_visible(page, support)
    assert visible == (shown is Visibility.SHOWN), "only a worker that lacks SAM hides them"


def test_the_badge_stays_centered_under_the_pointer_as_it_moves(page, tmp_path):
    page, host = page
    found_all(page, host, tmp_path)
    canvas = page.canvas
    spin(lambda: canvas.get_width() > 0)
    x, y = canvas.get_width() / 2, canvas.get_height() / 2
    def center():
        found, bounds = page.badge.compute_bounds(page.source_overlay)
        return bounds.get_x() + bounds.get_width() / 2 if found else None

    for step in range(3):                      # the pointer moves right, a pixel at a time
        canvas._refresh((x + step, y), canvas.widget_to_image(x + step, y))
        # The first text change is the one that jumped: placed with the old text's width.
        pointer = x + step
        spin(lambda pointer=pointer: page.badge.get_visible() and center() is not None
             and abs(center() - pointer) <= 1)


@pytest.mark.parametrize(("x", "expected"), [
    # In the middle: centered under the pointer.
    (500, 425),
    # Near the left edge: it stops at the edge instead of spilling out.
    (20, EDGE_PX),
    # Near the right edge: likewise, its right side at the edge.
    (990, 1000 - EDGE_PX - 150),
], ids=["middle-centered", "left-edge-stops", "right-edge-stops"])
def test_the_badge_sits_centered_under_the_pointer_inside_the_canvas(x, expected):
    assert badge_start(x, width=150, room=1000) == expected


def test_a_markers_label_stays_inside_the_canvas_at_its_right_edge(page, tmp_path):
    page, host = page
    spin(lambda: page.canvas.get_width() > 0)
    edge = page.canvas.widget_to_image(page.canvas.get_width() - 3, page.canvas.get_height() / 2)
    page.binding.find_here(edge)                  # a find at the canvas's right edge
    page.binding.leave_page()                     # held: its marker reads "1 · Paused"
    page._place_chips()
    (chip,) = page._chips
    spin(lambda: chip.get_width() > 0)
    assert chip.get_margin_start() + chip.get_width() <= page.canvas.get_width(), \
        "the label turns to the disc's left rather than run past the edge"


def test_coming_back_to_segment_resumes_a_find_all_left_running(page, tmp_path):
    page, host = page
    page.find_all()
    assert len(host.requests("seg_everything")) == 1
    page.page_shown(Visibility.HIDDEN)            # to Single, say, to run Generate
    page.page_shown(Visibility.SHOWN)
    assert len(host.requests("seg_everything")) == 2, "it goes again with no Resume to find"
    assert not page.banner.get_revealed(), "nothing is left paused"


def test_a_find_after_a_visit_that_held_nothing_goes_out_at_once(page):
    page, host = page
    page.page_shown(Visibility.HIDDEN)            # to Single, to run Generate, with nothing out
    page.page_shown(Visibility.SHOWN)
    page.binding.find_here((5, 0))
    assert [marker.mark for marker in page.binding.markers()] == [Mark.PENDING], \
        "the find runs, not \"1 · Paused\" until another visit"
    assert len(host.requests("seg_refine")) == 1, "its request goes to the worker"


# Matting on, as in the report: live matting remembers Result's revision too.
@pytest.mark.parametrize("matting", [EdgeQuality.OFF, EdgeQuality.SOFT], ids=["off", "soft"])
def test_keeping_the_same_object_again_after_nothing_was_kept_renders_result(
        page, tmp_path, matting):
    page, host = page
    host.matting = matting
    page.output_changed()
    person, _shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    spin(lambda: host.requests("seg_render"))
    (rid, render), = host.requests("seg_render")
    rendered_into_result(page, rid, render)
    page.binding.set_eye(person, Eye.OFF)            # nothing kept: Result's view empties
    spin(lambda: not page.result.view.has_image())
    page.binding.set_eye(person, Eye.ON)             # the very Result shown before
    spin(lambda: len(host.requests("seg_render")) == 2)
    again, render_again = host.requests("seg_render")[1]
    assert render_again["recipe"]["result"] == [person], (
        "Result renders again, not \"Your result appears here\" until another change")
    rendered_into_result(page, again, render_again)


def test_a_render_out_when_nothing_is_kept_any_more_is_stopped(page, tmp_path):
    page, host = page
    person, _shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    spin(lambda: host.requests("seg_render"))
    (rid, render), = host.requests("seg_render")
    page.binding.set_eye(person, Eye.OFF)
    spin(lambda: not page.result.view.has_image() and not page._render_timer)
    assert rid in host.canceled, "the worker stops it"
    rendered_file(page, rid, render)                # it finished all the same
    settle_ms(3 * RENDER_DELAY_MS)
    assert not page.result.view.has_image(), (
        "its reply would fill the empty Result with an un-kept object")
    assert not Path(render["output"]).exists(), "written for nothing: its reply deletes it"


class RenderLoss(Enum):
    """How Result's render out ends without a picture."""

    # The worker exited with it out.
    WORKER_LOST = "worker_lost"
    # The worker answered it with an error.
    ERROR = "error"


@pytest.mark.parametrize("matting", [EdgeQuality.OFF, EdgeQuality.SOFT], ids=["off", "soft"])
@pytest.mark.parametrize("loss", list(RenderLoss))
def test_a_render_lost_on_the_way_is_asked_again(page, tmp_path, loss, matting):
    page, host = page
    host.matting = matting
    page.output_changed()
    person, _shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    spin(lambda: host.requests("seg_render"))
    (rid, _render), = host.requests("seg_render")
    if loss is RenderLoss.WORKER_LOST:
        page.requests_lost()
    else:
        page.on_reply(rid, {"type": "error", "message": "out of memory", "id": rid})
        page.output_changed()            # any later ask for Result: the same one
    spin(lambda: len(host.requests("seg_render")) == 2)
    (_, first), (_, again) = host.requests("seg_render")
    assert again["recipe"] == first["recipe"], (
        "the lost render goes out again, not remembered as asked for until another change")


def test_with_no_image_result_offers_no_edges_actions(tmp_path):
    page = SegmentPage(Host(str(tmp_path)))
    page.restore()
    window = Gtk.Window(child=page.widget)
    window.present()
    page.page_shown(Visibility.SHOWN)
    shown = (page.slot.slot, page.slot.offered(), page.edges_bar.get_visible())
    window.destroy()
    assert shown == (Slot.COMPARE, Offer.DISABLED, False), (
        "nothing is loaded, so there are no edges to finish")


def test_with_matting_off_result_offers_no_edges_actions(page, tmp_path):
    page, host = page
    person, _shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    spin(lambda: host.requests("seg_render"))
    shown = (page.slot.slot, page.slot.offered(), page.edges_bar.get_visible())
    assert shown == (Slot.COMPARE, Offer.DISABLED, False), (
        "the edges are off: nothing to stop, nor to compare with")


def test_a_stroke_out_at_a_worker_restart_asks_the_next_worker_and_apply_waits(page, tmp_path):
    """A stroke's seg_snap lost with the worker goes again to the next one; Apply waits for it."""
    page, host = page
    person, _shirt = found_all(page, host, tmp_path)
    page.edit(person)
    binding = page.binding
    binding.set_tool(Tool.PAINT_IN)
    binding.editing.radius = 2.0
    binding.press((0.0, 0.0), (45.5, 0.5))
    binding.release((0.0, 0.0), (45.5, 0.5))
    spin(lambda: len(host.requests("seg_snap")) == 1)
    (lost, request), = host.requests("seg_snap")
    assert request["stroke"]["edge"] == Edge.FOLLOW.value and request["input"] == "input.png"
    page.requests_lost()
    spin(lambda: len(host.requests("seg_snap")) == 2)
    again, sent_again = host.requests("seg_snap")[1]
    assert sent_again["stroke"] == request["stroke"], "the same stroke asks the next worker"
    binding.apply_edit()
    assert binding.editing is not None, "Apply waits for the stroke's coverage"
    coverage = coverage_reply(Alpha(43, 0, 5, 1, bytes([255, 255, 255, 0, 0])))
    page.on_reply(lost, {"type": "seg_snap", "version": SNAP_VERSION, "coverage": coverage,
                         "id": lost})
    assert binding.editing is not None, "the lost request's late answer is dropped"
    page.on_reply(again, {"type": "seg_snap", "version": SNAP_VERSION, "coverage": coverage,
                          "id": again})
    assert binding.editing is None, "the next worker's answer lets Apply through"
    hard = binding.document.hard(person)
    assert [hard.covers(x, 0) for x in range(43, 48)] == [True, True, True, False, False], (
        "the row takes the coverage's pixels, not the whole disc")


def test_with_no_image_the_list_is_closed_and_find_all_isnt_suggested(tmp_path):
    host = Host(str(tmp_path))
    page = SegmentPage(host)
    host.page = page
    page.restore()
    window = Gtk.Window(child=page.widget)
    window.set_default_size(1600, 700)          # wide enough for the list to dock
    window.present()
    spin(lambda: page.widget.get_width() > 0)
    page.page_shown(Visibility.SHOWN)
    empty = (page.split.get_show_sidebar(), page.find_all_btn.has_css_class("suggested-action"))
    pixbuf = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, False, 8, WIDTH, HEIGHT)
    page.show_source(pixbuf)
    opened = (page.split.get_show_sidebar(), page.find_all_btn.has_css_class("suggested-action"))
    window.destroy()
    assert empty == (False, False), "nothing to list, and nothing to find in yet"
    assert opened == (True, True), "an image brings the list back, as it was left"
    remembered = host.settings.get("segment_list_shown")
    assert remembered is not False, "closing it for no image isn't a choice to remember"


def matte_answer(page, host, tmp_path, rid, request, name):
    """The worker's seg_matte for a request: a constant matte file."""
    matte = tmp_path / f"{name}-matte.alpha8"
    matte.write_bytes(bytes([200]) * 40)
    page.on_reply(rid, {"type": "seg_matte", "source": request["asset"]["hit"]["path"],
                        "version": MATTE_VERSION,
                        "alpha": {"path": str(matte), "box": request["asset"]["hit"]["box"]},
                        "id": rid})
    return str(matte)


def render_alphas(request):
    return {shape.get("leaf", {}).get("alpha", {}).get("path")
            for shape in request["recipe"]["shapes"]}


def test_while_edges_finish_result_keeps_sams_edges_for_every_object(page, tmp_path):
    page, host = page
    host.matting = EdgeQuality.SOFT
    page.output_changed()
    person, shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    spin(lambda: host.requests("seg_matte"))
    (rid, request), = host.requests("seg_matte")
    matte = matte_answer(page, host, tmp_path, rid, request, "person")
    spin(lambda: any(matte in render_alphas(req) for _, req in host.requests("seg_render")))
    before = len(host.requests("seg_render"))
    page.binding.set_eye(shirt, Eye.ON)          # a new edge to finish
    spin(lambda: len(host.requests("seg_render")) > before)
    (_, provisional), *_ = host.requests("seg_render")[before:]
    assert page.slot.slot is Slot.STOP, "edges are unfinished: the slot offers Stop"
    assert page.waiting_lbl.get_text() == "", "Result's header says it; beside Save would repeat it"
    assert "Finishing edges" in (page.save_btn.get_tooltip_text() or "")
    assert matte not in render_alphas(provisional), \
        "Person matted and Shirt not looked half done: until both are, neither is"


def test_a_found_again_choice_gets_the_footer_with_real_buttons(page, tmp_path):
    page, host = page
    person, shirt = found_all(page, host, tmp_path)
    page.binding.find_here((15.5, 0.5))           # the menu's Find object here
    spin(lambda: host.requests("seg_refine"))
    (rid, _), = host.requests("seg_refine")
    again = strip_record(tmp_path, "shirt-again", 10, 9)          # 9 of Shirt's 10 px
    page.on_reply(rid, {"type": "seg_found", "id": rid, "best_index": 0,
                        "candidates": [{**again, "output": 0, "score": 0.9}]})
    spin(lambda: page.binding.choice() is not None)
    assert page.status.get_text() == "{Esc} drops the new find", \
        "the choice fills the footer: only what Esc does stays beside it"
    buttons = host.footer.get_last_child()
    assert buttons.has_css_class("linked"), "Replace and Keep separate read as one question"
    labels = []
    child = buttons.get_first_child()
    while child is not None:
        labels.append(child.get_label())
        child = child.get_next_sibling()
    shirt_name = page.binding.document.rows[shirt].name
    assert labels == [f"Replace {shirt_name}", "Keep separate"]


def test_a_found_again_choice_waits_out_combine_then_can_be_answered(page, tmp_path):
    page, host = page
    _person, shirt = found_all(page, host, tmp_path)
    page.binding.find_here((15.5, 0.5))
    spin(lambda: host.requests("seg_refine"))
    (rid, _), = host.requests("seg_refine")
    again = strip_record(tmp_path, "shirt-again", 10, 9)
    page.on_reply(rid, {"type": "seg_found", "id": rid, "best_index": 0,
                        "candidates": [{**again, "output": 0, "score": 0.9}]})
    spin(lambda: page.binding.choice() is not None)
    page.binding.start_combine()
    assert not host.footer.get_sensitive(), "Combine is the mode on screen: the choice waits"
    page.binding.cancel_combine()
    assert host.footer.get_sensitive() and page.binding.choice() is not None, \
        "Combine closed: the choice is there, and answerable"


def test_a_finds_reply_reads_its_crop_files_off_the_gtk_thread(page, tmp_path, monkeypatch):
    page, host = page
    readers = []
    real = Path.read_bytes

    def read_bytes(path):
        readers.append(threading.current_thread() is threading.main_thread())
        return real(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    found_all(page, host, tmp_path)
    assert readers, "the reply's crops were read"
    assert not any(readers), "reading a find's crops on the GTK thread held it 50-60 ms"


def test_the_segment_changed_toast_goes_when_segment_does(tmp_path):
    host = Host(str(tmp_path))
    page = SegmentPage(host)
    page.restore()
    page.page_shown(Visibility.SHOWN)
    toast = page._changed_toast
    assert toast is not None and toast.title == CHANGED_TOAST
    page.page_shown(Visibility.HIDDEN)                # to Single or Batch
    assert toast.dismissed, "it's about Segment: it doesn't follow onto another page"


def zoomed_to_the_middle(page):
    """Source zoomed 4x on the photo's middle, so its top row (where the strips are) is off it.

    Result is hidden, as the narrow switcher hides it while Source shows.
    """
    page.result.box.set_visible(False)
    spin(lambda: page.canvas.visible_region() is not None
         and not page.result.view.get_mapped())
    page.canvas.zoom = 4.0
    region = page.canvas.visible_region()
    assert region[1] > 0, "the top row is off screen"
    return region


def test_an_empty_result_beside_a_zoomed_source_shows_the_change(page, tmp_path):
    page, host = page
    _, shirt = found_all(page, host, tmp_path)
    spin(lambda: page.canvas.visible_region() is not None and page.result.view.get_mapped())
    page.canvas.zoom = 4.0
    page.binding.set_eye(shirt, Eye.ON)
    assert shown_toasts(host, "Show") == [], "Result's first render comes in fitted: it shows"


def test_a_zoomed_result_beside_a_zoomed_source_doesnt_show_the_change(page, tmp_path):
    page, host = page
    _, shirt = found_all(page, host, tmp_path)
    picture = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, True, 8, WIDTH, HEIGHT)
    page.result.view.set_pixbuf(picture)
    spin(lambda: page.canvas.visible_region() is not None
         and page.result.view.visible_region() is not None)
    page.canvas.zoom = page.result.view.zoom = 4.0
    page.binding.set_eye(shirt, Eye.ON)
    assert len(shown_toasts(host, "Show")) == 1, "neither pane shows the top row"


def shown_toasts(host, button):
    return [toast for toast in host.shown if toast.button == button]


def test_a_keep_off_screen_toasts_and_show_brings_it_into_view(page, tmp_path):
    page, host = page
    _, shirt = found_all(page, host, tmp_path)
    zoomed_to_the_middle(page)
    page.binding.set_eye(shirt, Eye.ON)
    name = page.binding.document.rows[shirt].name
    (toast,) = shown_toasts(host, "Show")
    assert toast.title == f"{name} changed off screen"
    toast.clicked()
    left, top, right, bottom = page.canvas.visible_region()
    assert left <= 10 and top == 0 and right >= 20, "Show brought Shirt's row into Source"
    assert page.canvas.zoom > 1.0, "the change fits zoomed in: Show only panned"


def test_a_keep_on_screen_says_nothing(page, tmp_path):
    page, host = page
    _, shirt = found_all(page, host, tmp_path)
    spin(lambda: page.canvas.visible_region() == (0, 0, WIDTH, HEIGHT))
    page.binding.set_eye(shirt, Eye.ON)
    assert shown_toasts(host, "Show") == [], "Source shows the whole photo"


def test_a_newer_off_screen_toast_replaces_the_last(page, tmp_path):
    page, host = page
    person, shirt = found_all(page, host, tmp_path)
    zoomed_to_the_middle(page)
    page.binding.set_eye(shirt, Eye.ON)
    page.binding.set_eye(shirt, Eye.OFF)
    first, second = shown_toasts(host, "Show")
    assert first.dismissed and not second.dismissed, "toasts replace each other, never stack"


def test_an_off_screen_toast_waits_out_a_pan(page, tmp_path):
    page, host = page
    _, shirt = found_all(page, host, tmp_path)
    zoomed_to_the_middle(page)
    page.canvas._begin_pan()                     # a middle-drag starts
    page.binding.set_eye(shirt, Eye.ON)
    assert shown_toasts(host, "Show") == [], "nothing pops up mid-drag"
    page.canvas._end_pan()
    assert len(shown_toasts(host, "Show")) == 1, "said once the pan rests"


def a_new_image(page):
    pixbuf = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, False, 8, WIDTH, HEIGHT)
    assert pixbuf is not None, "GdkPixbuf returns None only when out of memory"
    pixbuf.fill(0x404040FF)
    page.show_source(pixbuf)


def found_on_this_image(page, host, tmp_path):
    """found_all(), for the second image: its Find all is the newest one sent."""
    page.find_all()
    rid, _request = host.requests("seg_everything")[-1]
    objects = [strip_record(tmp_path, "person", 0, 40), strip_record(tmp_path, "shirt", 10, 10)]
    page.on_reply(rid, {"type": "seg_objects", "objects": objects, "id": rid})
    spin(lambda: page.binding.document.order
         and page.binding.pointer.doc is page.binding.document)
    return page.binding.document.order


def kept_none(page, host, tmp_path, found):
    """Keep Shirt, then Keep none: the toast that offers to undo it."""
    _, shirt = found(page, host, tmp_path)
    page.binding.set_eye(shirt, Eye.ON)
    page.keep_none()
    return shown_toasts(host, "Undo")[-1]


def test_a_new_image_takes_down_the_last_ones_undo_toast_and_it_never_undoes_there(
        page, tmp_path):
    page, host = page
    old = kept_none(page, host, tmp_path, found_all)
    old_seq = page.binding.session.history.slots[-1].seq

    a_new_image(page)
    assert old.dismissed, "its Undo is the last image's"
    kept_none(page, host, tmp_path, found_on_this_image)
    history = page.binding.session.history.slots
    assert history[-1].seq == old_seq, "the new image's history counts from where the last one did"
    steps = len(history)
    old.clicked()
    assert len(page.binding.session.history.slots) == steps, (
        "the last image's Undo undid the same-numbered change on this one")


def test_a_new_image_takes_down_the_last_ones_show_toast_and_it_never_moves_the_view(
        page, tmp_path):
    page, host = page
    _, shirt = found_all(page, host, tmp_path)
    zoomed_to_the_middle(page)
    page.binding.set_eye(shirt, Eye.ON)
    (old,) = shown_toasts(host, "Show")

    a_new_image(page)
    assert old.dismissed, "its Show is the last image's"
    region = zoomed_to_the_middle(page)
    old.clicked()
    assert page.canvas.visible_region() == region, (
        "the last image's Show moved this one to where its change was")


class Edited(Enum):
    """Which object Edit shape paints, and how it's tied to what Result shows."""

    # Person, kept on its own.
    KEPT = "kept"
    # Person, with Shirt cut out of it.
    CUT_FROM = "cut from"
    # Shirt, cut out of Person.
    CUTTER = "cutter"
    # Person, a part of a kept group of Person and Shirt.
    GROUP_PART = "group part"


MATTE_ALPHA = 200
"""Every pixel of a test matte: softer than SAM's opaque edge, so a stroke on it shows."""


def answer_mattes(page, host, tmp_path, answered):
    """Answer each seg_matte not answered yet with a constant matte as large as its crop."""
    for rid, request in host.requests("seg_matte"):
        if rid in answered:
            continue
        answered.add(rid)
        x, y, width, height = request["asset"]["hit"]["box"]
        matte = tmp_path / f"matte-{rid}.alpha8"
        matte.write_bytes(bytes([MATTE_ALPHA]) * (width * height))
        page.on_reply(rid, {"type": "seg_matte", "source": request["asset"]["hit"]["path"],
                            "version": MATTE_VERSION,
                            "alpha": {"path": str(matte), "box": [x, y, width, height]},
                            "id": rid})


def answer_renders(page, host, answered):
    """Answer each Result render not answered yet with a blank picture at its output."""
    for rid, request in host.requests("seg_render"):
        if rid in answered or "proposed" in request:
            continue
        answered.add(rid)
        picture = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, True, 8, WIDTH, HEIGHT)
        assert picture is not None, "GdkPixbuf returns None only when out of memory"
        picture.fill(0x00000000)
        picture.savev(request["output"], "png", [], [])
        page.on_reply(rid, {"type": "seg_rendered", "output": request["output"], "id": rid})


def answer_until_quiet(page, host, tmp_path, answered):
    """Answer the worker until Result asks for nothing more: every edge solved and rendered."""
    give_up = time.monotonic() + DEADLINE_S
    while True:
        asked = len(host.sent)
        end = time.monotonic() + 3 * RENDER_DELAY_MS / 1000
        while time.monotonic() < end:            # past the render's debounce
            GLib.MainContext.default().iteration(False)
            time.sleep(0.005)
        answer_mattes(page, host, tmp_path, answered)
        answer_renders(page, host, answered)
        if len(host.sent) == asked:
            return
        if time.monotonic() > give_up:
            raise AssertionError("the page kept asking the worker")


def shows_the_stroke(host, tmp_path, target):
    """Whether Result's newest render reads ``target``'s matte with the stroke replayed onto it.

    Every matte here is a matte-*.alpha8 file; a stroke replayed onto one is a crop of its own.
    """
    *_, (_rid, newest) = (request for request in host.requests("seg_render")
                          if "proposed" not in request[1])
    shape = next(shape for shape in newest["recipe"]["shapes"] if shape["id"] == target)
    mattes = {str(path) for path in tmp_path.glob("matte-*.alpha8")}
    return shape["leaf"]["alpha"]["path"] not in mattes


def painted(page, host, tmp_path, edited, answered, tool=None):
    """Edge quality Soft, a stroke painted in Edit shape on the ``edited`` object, every
    edge solved.

    The stroke runs over x 23 to 27, with ``tool``, or by default one that changes SAM's
    edge there. Returns the object in Edit shape.
    """
    host.matting = EdgeQuality.SOFT
    page.output_changed()
    person, shirt = found_all(page, host, tmp_path)
    binding = page.binding
    binding.set_eye(person, Eye.ON)
    if edited in (Edited.CUT_FROM, Edited.CUTTER):
        binding.cut_from(person, shirt)
    if edited is Edited.GROUP_PART:
        binding.set_eye(shirt, Eye.ON)
        binding.start_combine()
        binding.toggle_operand(person)
        binding.toggle_operand(shirt)
        binding.finish_combine()
    answer_until_quiet(page, host, tmp_path, answered)
    target = shirt if edited is Edited.CUTTER else person

    page.edit(target)
    # Shirt grows into Person, cutting more of it; Person loses pixels of its own.
    if tool is None:
        tool = Tool.PAINT_IN if edited is Edited.CUTTER else Tool.PAINT_OUT
    binding.set_tool(tool)
    binding.editing.radius = 2.0
    binding.press((0.0, 0.0), (25.5, 0.5))
    binding.release((0.0, 0.0), (25.5, 0.5))
    spin(lambda: host.requests("seg_snap"))
    (snap, _request), = host.requests("seg_snap")
    coverage = coverage_reply(Alpha(23, 0, 5, 1, bytes([255] * 5)))
    page.on_reply(snap, {"type": "seg_snap", "version": SNAP_VERSION, "coverage": coverage,
                         "id": snap})
    answer_until_quiet(page, host, tmp_path, answered)
    return target


# Matting on, as in the report: Result replays an object's brush strokes onto its matte.
@pytest.mark.parametrize("edited", list(Edited))
def test_result_shows_an_applied_stroke(page, tmp_path, edited):
    page, host = page
    answered = set()
    target = painted(page, host, tmp_path, edited, answered)
    page.binding.apply_edit()
    assert page.binding.editing is None, "the stroke's coverage is in: Apply goes through"
    answer_until_quiet(page, host, tmp_path, answered)
    assert shows_the_stroke(host, tmp_path, target), (
        "Result shows the applied stroke, not a render from before it")
    assert page.can_save(), "Save writes what Result shows"


def test_result_shows_an_applied_stroke_that_changes_only_the_matte(page, tmp_path):
    """Paint in where SAM's edge is already opaque: only the softer matte changes."""
    page, host = page
    answered = set()
    target = painted(page, host, tmp_path, Edited.KEPT, answered, Tool.PAINT_IN)
    page.binding.apply_edit()
    answer_until_quiet(page, host, tmp_path, answered)
    assert shows_the_stroke(host, tmp_path, target), (
        "Result shows the stroke on the matte, though SAM's edge is the same")


@pytest.mark.parametrize("edited", list(Edited))
def test_result_previews_a_stroke_on_a_matted_object(page, tmp_path, edited):
    """What Result previews in Edit shape is what Apply records: the stroke on the matte."""
    page, host = page
    target = painted(page, host, tmp_path, edited, set())
    assert page.binding.editing is not None, "still in Edit shape"
    assert shows_the_stroke(host, tmp_path, target), (
        "Result's preview shows the stroke, not the matte as it was before it")


# ---------- Refined: strokes after a refine paint on top of its edge ----------
def answer_refined(page, host, answered, colors_pending):
    """Answer each refine, check and Result render not answered yet. A check finds every
    key as the refine gave it; a render says ``colors_pending`` tiles still owe colors."""
    for rid, request in host.requests("seg_edges"):
        if rid in answered:
            continue
        answered.add(rid)
        if request.get("check"):
            page.on_reply(rid, {"type": "seg_edges_check", "id": rid, "rows": [
                {"id": ident, "key": f"k1-{ident}"} for ident in request["scope"]]})
        else:
            edges_answer(page, rid, request)
    for rid, request in results(host):
        if rid in answered:
            continue
        answered.add(rid)
        picture = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, True, 8, WIDTH, HEIGHT)
        assert picture is not None, "GdkPixbuf returns None only when out of memory"
        picture.fill(0x00000000)
        picture.savev(request["output"], "png", [], [])
        page.on_reply(rid, {"type": "seg_rendered", "output": request["output"],
                            "colors_pending": colors_pending, "id": rid})


def refined_until_quiet(page, host, answered, colors_pending=0):
    """answer_refined until the page asks for nothing more; seg_colors stays unanswered."""
    give_up = time.monotonic() + DEADLINE_S
    while True:
        asked = len(host.sent)
        settle_ms(3 * RENDER_DELAY_MS)          # past the render's debounce
        answer_refined(page, host, answered, colors_pending)
        if len(host.sent) == asked:
            return
        if time.monotonic() > give_up:
            raise AssertionError("the page kept asking the worker")


def refined_then_painted(page, host, tmp_path, edited, answered, colors_pending=0):
    """Edge quality Refined on ``edited``'s objects, refined and shown; then a stroke in
    Edit shape on the edited object (x 23 to 27), applied. Returns the edited object and
    the recipe Result showed before the stroke."""
    person, shirt = found_all(page, host, tmp_path)
    binding = page.binding
    binding.set_eye(person, Eye.ON)
    if edited in (Edited.CUT_FROM, Edited.CUTTER):
        binding.cut_from(person, shirt)
    if edited is Edited.GROUP_PART:
        binding.set_eye(shirt, Eye.ON)
        binding.start_combine()
        binding.toggle_operand(person)
        binding.toggle_operand(shirt)
        binding.finish_combine()
    refined_until_quiet(page, host, answered)
    host.set_edge_quality(EdgeQuality.REFINED)
    refined_until_quiet(page, host, answered, colors_pending)
    before = results(host)[-1][1]["recipe"]
    target = shirt if edited is Edited.CUTTER else person
    assert binding.document.rows[target].edge is not None, "the edited object was refined"
    page.edit(target)
    binding.set_tool(Tool.PAINT_IN if edited is Edited.CUTTER else Tool.PAINT_OUT)
    binding.editing.radius = 2.0
    binding.press((0.0, 0.0), (25.5, 0.5))
    binding.release((0.0, 0.0), (25.5, 0.5))
    spin(lambda: host.requests("seg_snap"))
    (snap, _request), = host.requests("seg_snap")
    coverage = coverage_reply(Alpha(23, 0, 5, 1, bytes([255] * 5)))
    page.on_reply(snap, {"type": "seg_snap", "version": SNAP_VERSION, "coverage": coverage,
                         "id": snap})
    refined_until_quiet(page, host, answered, colors_pending)
    binding.apply_edit()
    assert binding.editing is None, "the stroke's coverage is in: Apply goes through"
    return target, before


@pytest.mark.parametrize("edited", list(Edited), ids=[edited.value for edited in Edited])
def test_a_stroke_after_a_refine_paints_on_top_of_its_edge(page, tmp_path, edited):
    page, host = page
    answered = set()
    target, before = refined_then_painted(page, host, tmp_path, edited, answered)
    refined_until_quiet(page, host, answered)
    document = page.binding.document
    assert segment_edges.shown_edge(document, target) is not None, (
        "the refine still shows: the stroke paints on top of it")
    assert len(refines(host)) == 1, "a stroke never refines again by itself"
    assert results(host)[-1][1]["recipe"] != before, "Result shows the stroke"
    assert not subtitle(page, target).endswith("out of date")
    assert page.can_save(), "Save writes what Result shows"


def test_refine_edge_after_a_stroke_on_top_folds_the_stroke_in(page, tmp_path):
    """A stroke paints on top of a refine (k stays); Refine edge then reads every stroke
    into its trimap, so its edge reads them all (k counts the stroke)."""
    page, host = page
    answered = set()
    target, _before = refined_then_painted(page, host, tmp_path, Edited.KEPT, answered)
    refined_until_quiet(page, host, answered)
    document = page.binding.document
    assert document.rows[target].edge.strokes == 0, "the stroke paints on top"
    page.refine_edge(target)
    spin(lambda: len(refines(host)) == 2)
    _rid, request = refines(host)[-1]
    assert request["scope"] == [target]
    assert "intent" in request, "the stroke goes into the trimap"
    refined_until_quiet(page, host, answered)
    assert page.binding.document.rows[target].edge.strokes == 1, "its edge read the stroke"


def test_a_point_that_takes_a_refine_away_marks_it_out_of_date(page, tmp_path, monkeypatch):
    """A ＋ point in Edit shape changes Person's SAM shape: its refine no longer fits and
    Result shows SAM's edge. Out of date, as a refine whose inputs changed: the row says it
    and Save asks."""
    page, host = page
    answered = set()
    person, _shirt = found_all(page, host, tmp_path)
    binding = page.binding
    binding.set_eye(person, Eye.ON)
    refined_until_quiet(page, host, answered)
    host.set_edge_quality(EdgeQuality.REFINED)
    refined_until_quiet(page, host, answered)
    assert binding.document.rows[person].edge is not None, "Person was refined"
    page.edit(person)
    binding.press((5.0, 0.0), (35.5, 0.5))
    binding.release((5.0, 0.0), (35.5, 0.5))
    spin(lambda: host.requests("seg_refine"))
    (rid, _decode), = host.requests("seg_refine")
    page.on_reply(rid, {"type": "seg_mask", **strip_record(tmp_path, "pointed", 0, 36),
                        "id": rid})
    spin(lambda: binding.editing.pending is None)
    refined_until_quiet(page, host, answered)
    binding.apply_edit()
    assert binding.editing is None, "the point's decode is in: Apply goes through"
    refined_until_quiet(page, host, answered)
    assert page._live.stale == {person}, "the refine the point took away is out of date"
    row = next(found for top in rows(page) for found in top.walk() if found.ident == person)
    assert row.edge is EdgeState.OUT_OF_DATE
    asked_to_save(page, monkeypatch)


def test_a_render_after_a_stroke_never_waits_on_colors_and_save_waits_for_them(page, tmp_path):
    """PLAN D7: colors never hold up a render. With a colors pass still out, a stroke on
    a refined edge renders at once with the colors there are; only Save waits for them."""
    page, host = page
    answered = set()
    # The refined render leaves 2 tiles' colors to estimate: seg_colors goes out, and
    # nothing answers it until the stroke has rendered.
    _target, before = refined_then_painted(page, host, tmp_path, Edited.KEPT, answered,
                                           colors_pending=2)
    (colors_rid, colors), = host.requests("seg_colors")
    stroke_rid, stroke = results(host)[-1]
    assert stroke_rid > colors_rid and stroke["recipe"] != before, (
        "the stroke's render went out after the colors pass, without waiting for it")
    refined_until_quiet(page, host, answered, colors_pending=1)
    assert host.requests("seg_colors") == [(colors_rid, colors)], "one colors pass at a time"
    assert not page.can_save() and page.save() is False, "Save waits for the colors"
    assert page.save_btn.get_tooltip_text() == "Finishing colors"
    assert "Finishing colors" in page.status.get_text(), "Result's header says it"
    rid, again = render_after(page, host, lambda: page.on_reply(
        colors_rid, {"type": "seg_colors", "solved": 2, "id": colors_rid}))
    assert again["recipe"] == stroke["recipe"], "the same Result, with the colors that landed"
    refined_until_quiet(page, host, answered, colors_pending=0)
    assert page.can_save() and page.save() is True, "the colors landed: Save goes through"
