"""The Segment page's GTK binding: rows, canvas and Result run the same actions.

These need GTK 4, libadwaita and a display; without them they skip. The
behaviour itself is tested without GTK in test_segment_binding.py.
"""
from __future__ import annotations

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
from segment_controller import Keys  # noqa: E402
from segment_document import WHOLE_PHOTO, Alpha, Eye  # noqa: E402
from segment_hints import CHANGED_TOAST  # noqa: E402
from segment_matte import MATTE_VERSION, Matting  # noqa: E402
from segment_page import (  # noqa: E402
    EDGE_PX,
    RENDER_DELAY_MS,
    SegmentPage,
    Visibility,
    badge_start,
)
from segment_paint import Edge  # noqa: E402
from segment_rows import Kind  # noqa: E402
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


class Panel:
    """Result's panel, as the window makes it: a box with an ImageView."""

    def __init__(self):
        self.box = Gtk.Box()
        self.view = ImageView()
        self.box.append(self.view)

    def add_tool(self, widget):
        self.box.append(widget)


class Motion:
    """The window's ProgressMotion, as far as the page drives it: the bar shows, then goes."""

    def __init__(self, bar):
        self.bar = bar

    def move_to(self, fraction):
        self.bar.set_visible(True)
        self.bar.set_fraction(fraction)

    def fade_out(self):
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

    matting: Matting = Matting.OFF

    def output_settings(self):
        return "transparent", 30, self.matting

    def output_button(self):
        return Gtk.Button(label="Output")

    def result_view(self):
        return Panel()

    def save_segment(self, path, background):
        self.saved.append((path, background))

    def seg_detail(self):
        return None

    def setting(self, key):
        return self.settings.get(key)

    def remember(self, **values):
        self.settings.update(values)

    def toast(self, text, button="", clicked=None):
        self.toasts.append(text)
        toast = Toast(text, button, clicked)
        self.shown.append(toast)
        return toast

    def open_help(self):
        pass

    def set_footer_extra(self, widget):
        self.footer = widget

    def set_matting(self, matting):
        self.matting = matting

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
    host.matting = Matting.ON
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
    assert page.status.get_text().endswith("Esc discards the edit")
    assert page.escape() is True
    assert page.bars.get_visible_child_name() == "pick"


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
    assert host.toasts.count("Segment changed: one workspace, drag draws a box, Space pans") == 1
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
@pytest.mark.parametrize("matting", list(Matting))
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
    (rid, _render), = host.requests("seg_render")
    page.binding.set_eye(person, Eye.OFF)
    spin(lambda: not page.result.view.has_image() and not page._render_timer)
    assert rid in host.abandoned, "its reply would fill the empty Result with an un-kept object"


class RenderLoss(Enum):
    """How Result's render out ends without a picture."""

    # The worker exited with it out.
    WORKER_LOST = "worker_lost"
    # The worker answered it with an error.
    ERROR = "error"


@pytest.mark.parametrize("matting", list(Matting))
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
    shown = (page.edges_menu.get_visible(), page.edges_bar.get_visible())
    window.destroy()
    assert shown == (False, False), "nothing is loaded, so there are no edges to finish"


def test_with_matting_off_result_offers_no_edges_actions(page, tmp_path):
    page, host = page
    person, _shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    spin(lambda: host.requests("seg_render"))
    assert not page.edges_menu.get_visible() and not page.edges_bar.get_visible(), \
        "matting is off: Cancel and Turn off matting have nothing to act on"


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
    host.matting = Matting.ON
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
    assert page.edges_menu.get_visible(), "edges are unfinished: their menu is in Result's header"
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
    assert page.status.get_text() == "Esc drops the new find", \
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
    """Matting on, a stroke painted in Edit shape on the ``edited`` object, every edge solved.

    The stroke runs over x 23 to 27, with ``tool``, or by default one that changes SAM's
    edge there. Returns the object in Edit shape.
    """
    host.matting = Matting.ON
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
