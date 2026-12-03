"""Segment, driven in the real window: drafts, finds, Combine, the badge, Find all, undo.

Each test starts its own instance (conftest.py). They assert on what the app
reports (rows, drafts, finds, markers, mode, widget rectangles, frame times),
never on pixels, and wait on that state rather than for fixed times: on a busy
machine a find can take seconds, and a GPU's first model load minutes.
"""

from __future__ import annotations

import enum

import pytest

from drive import (
    BACKGROUND,
    BLUE,
    BLUE_BOX,
    GREEN,
    HAIR,
    PURPLE,
    RED,
    YELLOW,
    Page,
)

# Frame gaps above this, while a box is dragged on a small image, are a stall a
# person sees. Drawn with Cairo on a CPU with no capture cost, gaps run 8 to
# 40 ms on an idle machine; a full suite beside other work saw one of 500 ms.
DRAG_GAP_LIMIT_MS = 250
# The drag's first frames start its draft decode and aren't counted.
DRAG_WARMUP_MS = 150
# The badge may change sides once in a sweep: near the canvas's right edge.
BADGE_SIDE_CHANGES = 1
# Find all's shimmer redraws while it scans: a still one paints a frame or two.
# On a CPU the scan and Cairo share the cores, and it ran at 5 to 6 frames a
# second: about 200 frames in a scan of ui-shapes.png.
SHIMMER_FRAMES = 50
# How long a key's, a click's or a tab's effect may take to show in the state.
KEY_TIMEOUT_S = 10.0
# How long a draft's decode may take once the model is loaded, on a busy CPU.
DECODE_TIMEOUT_S = 180.0
# Result's view: the one ImageView on Segment (Source is a SegmentCanvas).
RESULT = {"widget": {"type": "ImageView"}}
# How far a pan drag on Result goes from its centre, in window pixels.
PAN_DRAG_PX = (60, 40)


def statuses(seg):
    return [slot["status"] for slot in seg.segment().get("slots", [])]


def prompts(seg):
    """How many points the open draft has; 0 for no draft."""
    draft = seg.draft()
    return len(draft["prompts"]) if draft is not None else 0


def decoded(seg):
    """The open draft, once its outline is decoded; None before."""
    seg.wait_model()
    draft = seg.draft()
    return draft if draft is not None and draft["outline"] else None


def test_a_click_opens_a_draft_and_keep_keeps_its_object(app):
    seg = app()
    seg.open_on(Page.SEGMENT)

    seg.draft_at(RED)
    draft = seg.wait_for(lambda: decoded(seg), DECODE_TIMEOUT_S, "the draft's outline")
    seg.keep()
    rows = seg.wait_rows(1)

    assert len(draft["prompts"]) == 1, "a click on nothing is a draft"
    assert [row["eye"] for row in seg.segment()["rows"]] == ["ON"], "Keep keeps what it found"
    assert rows == ["Object 1"] and seg.draft() is None


def test_a_dragged_box_waits_as_a_draft_and_enter_keeps_the_object_inside(app):
    seg = app()
    seg.open_on(Page.SEGMENT)

    seg.drag_box(BLUE_BOX)
    seg.wait_for(lambda: decoded(seg), DECODE_TIMEOUT_S, "the box draft's outline")
    drafted = seg.rows()
    seg.keep()

    assert drafted == [], "a dragged box finds nothing until Keep"
    assert seg.wait_rows(1) == ["Object 1"], "Keep makes one find, kept"


def test_escape_drops_a_draft_and_finds_nothing(app):
    seg = app()
    seg.open_on(Page.SEGMENT)

    seg.draft_at(RED)
    seg.wait_for(lambda: decoded(seg), DECODE_TIMEOUT_S, "the draft's outline")
    seg.session.key("Escape")

    seg.wait_for(lambda: seg.draft() is None, KEY_TIMEOUT_S, "Esc dropping the new object")
    assert seg.rows() == [] and seg.slots() == [], "nothing was found or recorded"


def test_more_clicks_refine_a_draft_and_ctrl_z_takes_one_back(app):
    seg = app()
    seg.open_on(Page.SEGMENT)

    seg.draft_at(RED)
    seg.wait_for(lambda: prompts(seg) == 1, KEY_TIMEOUT_S, "the first point")
    seg.draft_at(PURPLE)
    seg.wait_for(
        lambda: prompts(seg) == 2, KEY_TIMEOUT_S, "a second click adding a point to the same draft"
    )
    seg.session.key("z", mods=["ctrl"])

    seg.wait_for(lambda: prompts(seg) == 1, KEY_TIMEOUT_S, "Ctrl+Z taking the last point back")
    assert seg.rows() == [], "nothing is found before Keep"


def draft_with_the_pointer_over_result(seg):
    """A kept object, so Result shows a picture, then a two-point draft; the pointer
    ends over Result. The picture matters: the hover focus grab skipped an empty view,
    so without one the hover would prove nothing."""
    seg.find_at(BLUE)
    seg.wait_rows(1)
    seg.settle()
    seg.draft_at(RED)
    seg.wait_for(lambda: prompts(seg) == 1, KEY_TIMEOUT_S, "the draft's first point")
    seg.draft_at(PURPLE)
    seg.wait_for(lambda: prompts(seg) == 2, KEY_TIMEOUT_S, "the draft's second point")
    seg.session.hover([RESULT], ms=200)


def test_hovering_result_leaves_the_keyboard_focus_where_it_was(app):
    seg = app()
    seg.open_on(Page.SEGMENT)
    draft_with_the_pointer_over_result(seg)

    focused = [widget["type"] for widget in seg.session.find({"has_focus": True})]

    assert focused == ["SegmentCanvas"], (
        f"the draft's clicks focused Source, and hovering Result must not move it: {focused}"
    )


def test_enter_keeps_the_draft_with_the_pointer_over_result(app):
    seg = app()
    seg.open_on(Page.SEGMENT)
    draft_with_the_pointer_over_result(seg)

    seg.keep()

    assert seg.wait_rows(2, KEY_TIMEOUT_S) == ["Object 1", "Object 2"], "Enter kept the draft"


def test_escape_drops_the_draft_with_the_pointer_over_result(app):
    seg = app()
    seg.open_on(Page.SEGMENT)
    draft_with_the_pointer_over_result(seg)

    seg.session.key("Escape")

    seg.wait_for(lambda: seg.draft() is None, KEY_TIMEOUT_S, "Esc dropping the draft")
    assert seg.rows() == ["Object 1"], "Esc found nothing new"


def test_ctrl_z_takes_a_draft_point_back_with_the_pointer_over_result(app):
    seg = app()
    seg.open_on(Page.SEGMENT)
    draft_with_the_pointer_over_result(seg)

    seg.session.key("z", mods=["ctrl"])

    seg.wait_for(lambda: prompts(seg) == 1, KEY_TIMEOUT_S, "Ctrl+Z taking the last point back")


def test_space_held_over_result_pans_result_and_enter_still_keeps_the_draft(app):
    seg = app()
    seg.open_on(Page.SEGMENT)
    draft_with_the_pointer_over_result(seg)
    before = seg.segment()["result_view"]["pan"]
    x, y = seg.session.point(RESULT)
    panned_to = {"client": [x + PAN_DRAG_PX[0], y + PAN_DRAG_PX[1]]}

    seg.session.input([{"kind": "key", "key": "space", "action": "down"}], "hold Space")
    held = seg.segment()
    seg.session.drag([RESULT, panned_to], ms=200)
    panned = seg.segment()["result_view"]["pan"]
    seg.session.input([{"kind": "key", "key": "space", "action": "up"}], "let Space go")
    let_go = seg.segment()
    seg.keep()

    assert held["result_view"]["space_held"], "Space over Result holds Result's pan"
    assert not held["view"]["space_held"], "Space over Result isn't Source's"
    assert panned != before, "a drag with Space held panned Result"
    assert not let_go["result_view"]["space_held"], "letting Space go ends the pan"
    assert seg.wait_rows(2, KEY_TIMEOUT_S) == ["Object 1", "Object 2"], "Enter kept the draft"


def test_space_let_go_on_another_tab_leaves_segment_unheld(app):
    seg = app()
    seg.open_on(Page.SEGMENT)
    seg.session.hover([{"image": RED}], ms=200)

    seg.session.input([{"kind": "key", "key": "space", "action": "down"}], "hold Space")
    held = seg.segment()
    seg.goto(Page.SINGLE)
    seg.on_page(Page.SINGLE)
    seg.session.input([{"kind": "key", "key": "space", "action": "up"}], "let Space go on Single")
    seg.goto(Page.SEGMENT)
    seg.on_page(Page.SEGMENT)
    back = seg.segment()

    assert held["view"]["space_held"], "Space over Source holds Source's pan"
    assert not back["view"]["space_held"], "Space let go on Single: a plain drag must not pan"
    assert not back["result_view"]["space_held"]


def test_escape_while_the_model_loads_drops_the_find_and_the_next_click_works(app):
    seg = app()
    seg.open_on(Page.SEGMENT)

    seg.find_at(RED)  # the first find loads the model: it waits
    seg.wait_for(
        lambda: "PENDING" in statuses(seg), KEY_TIMEOUT_S, "the find waiting for the model"
    )
    seg.session.key("Escape")
    seg.wait_for(
        lambda: "PENDING" not in statuses(seg), KEY_TIMEOUT_S, "Esc dropping the waiting find"
    )
    seg.wait_model()
    seg.find_at(BLUE)

    assert seg.wait_rows(1) == ["Object 1"], "only the find after Esc keeps an object"


def test_finds_left_pending_finish_after_leaving_and_coming_back(app):
    seg = app()
    seg.open_on(Page.SEGMENT)

    seg.find_at(RED)  # both wait for the model to load
    seg.find_at(YELLOW)
    seg.switch_to(Page.SINGLE)
    seg.wait_for(lambda: seg.state()["page"] == Page.SINGLE.value, KEY_TIMEOUT_S, "Single")
    seg.switch_to(Page.SEGMENT)
    seg.wait_for(lambda: seg.state()["page"] == Page.SEGMENT.value, KEY_TIMEOUT_S, "Segment")
    back = seg.segment()

    assert back["held"] == "RUNNING", "coming back resumes Segment's model work"
    assert "PAUSED" not in [marker["mark"] for marker in back["markers"]]
    assert len(seg.wait_rows(2)) == 2, "both finds finished"


def kept_two(app):
    seg = app()
    seg.open_on(Page.SEGMENT)
    seg.find_at(RED)
    seg.wait_rows(1)
    seg.find_at(PURPLE)
    seg.wait_rows(2)
    return seg


def test_escape_leaves_combine(app):
    seg = kept_two(app)

    seg.session.action("seg.combine")
    seg.wait_for(lambda: seg.segment()["combine"] is not None, KEY_TIMEOUT_S, "Combine opening")
    entered = seg.segment()["combine"]
    seg.session.key("Escape")

    assert entered == [], "Combine opened, nothing ticked yet"
    seg.wait_for(lambda: seg.segment()["combine"] is None, KEY_TIMEOUT_S, "Esc leaving Combine")


def test_cancel_leaves_combine(app):
    seg = kept_two(app)

    seg.session.action("seg.combine")
    seg.wait_for(lambda: seg.segment()["combine"] is not None, KEY_TIMEOUT_S, "Combine opening")
    seg.quiet()  # Combine's bar has crossfaded in: Cancel takes the click
    seg.session.click({"widget": {"type": "GtkButton", "text": "Cancel"}})
    landed = [e.get("widget") for e in seg.session.seen if e["type"] == "button-press"]

    seg.wait_for(
        lambda: seg.segment()["combine"] is None,
        KEY_TIMEOUT_S,
        f"Cancel leaving Combine (the click landed on {landed})",
    )


def test_the_hover_badge_stays_on_one_side_of_the_pointer(app):
    seg = app()
    seg.open_on(Page.SEGMENT)
    seg.find_at(RED)  # loads the model: the badge shows only after
    seg.wait_rows(1)
    seg.settle()

    sides = []
    for x in range(40, 580, 20):
        point = seg.session.point({"image": [x, 145]})
        seg.session.hover([{"client": list(point)}], ms=50)
        badge = seg.session.find({"class": "seg-badge"})
        if badge and badge[0]["visible"] and "client" in badge[0]:
            left = badge[0]["client"][0]
            sides.append("right" if left > point[0] else "left")

    changes = sum(1 for a, b in zip(sides, sides[1:], strict=False) if a != b)
    assert len(sides) > 10, "the badge showed while the pointer crossed the photo"
    assert changes <= BADGE_SIDE_CHANGES, f"the badge jumped sides: {sides}"


def test_the_sidebar_is_as_wide_on_every_page(app):
    seg = app()
    seg.open_on(Page.SEGMENT)

    widths = {}
    for page in Page:
        seg.switch_to(page)
        seg.on_page(page)
        widths[page.value] = seg.widget(**{"class": "sidebar-pane"})["client"][2]

    assert len(set(widths.values())) == 1, f"the sidebar changes width between pages: {widths}"


def test_find_all_shimmers_while_it_scans(app):
    seg = app()
    seg.open_on(Page.SEGMENT)
    seg.find_at(GREEN)  # the model loads here, not during the scan
    seg.wait_rows(1)
    seg.settle()

    seg.session.record_start("find-all", capture="times")
    seg.session.click({"widget": {"type": "AdwButtonContent", "text": "Find all objects"}})
    scanning = seg.wait_for(
        lambda: seg.segment().get("scanning"), KEY_TIMEOUT_S, "Find all scanning"
    )
    seg.wait_for(lambda: not seg.segment().get("scanning"), 300.0, "Find all ending")
    report = seg.session.record_stop()

    moving = [frame for frame in report["frames"] if frame.get("verdict") != "rest"]
    assert scanning, "Find all scanned"
    assert len(moving) >= SHIMMER_FRAMES, f"the shimmer didn't animate: {report['summary']}"


def test_undo_and_redo_take_a_find_back_and_forth(app):
    seg = app()
    seg.open_on(Page.SEGMENT)
    seg.find_at(BLUE)
    seg.wait_rows(1)
    seg.settle()

    seg.session.key("z", mods=["ctrl"])
    undone = seg.wait_rows(0, KEY_TIMEOUT_S)
    seg.session.key("z", mods=["ctrl", "shift"])
    redone = seg.wait_rows(1, KEY_TIMEOUT_S)

    assert undone == [], "Ctrl+Z took the find back"
    assert redone == ["Object 1"], "Ctrl+Shift+Z brought it back"


def test_a_box_drag_on_a_small_image_never_stalls_a_frame(app):
    seg = app()
    seg.open_on(Page.SEGMENT)
    seg.find_at(BACKGROUND)  # the model loads before the drag
    seg.wait_model()
    seg.settle()

    seg.session.record_start("drag", capture="times")
    seg.drag_box(BLUE_BOX, ms=800)
    report = seg.session.record_stop()

    moves = [event["t_us"] for event in seg.session.inputs if event["label"].startswith("drag")]
    start = moves[0] + DRAG_WARMUP_MS * 1000
    during = [
        frame
        for frame in report["frames"]
        if start <= frame["frame_us"] <= moves[-1] and "gap_ms" in frame
    ]
    late = [d for d in report["summary"]["input_delivery"] if d["late"]]
    assert not late, f"the driver delivered the drag late, so its frames say nothing: {late}"
    assert during, "frames were painted during the drag"
    worst = max(frame["gap_ms"] for frame in during)
    assert worst <= DRAG_GAP_LIMIT_MS, f"a frame took {worst} ms during the drag"


class When(enum.Enum):
    """When the click comes, after the image opens."""

    AT_ONCE = "at once"  # before the window has settled
    SETTLED = "settled"  # after the worker is idle


def presses_land_on(seg, pixel) -> list[str]:
    """The widgets GTK gave a click's press to, from the driver's record of what it saw."""
    x, y = seg.session.point({"image": pixel})
    events = [
        {"kind": "mods", "held": []},
        {"kind": "move", "at": [x, y], "after_ms": 30},
        {"kind": "down", "button": "left", "at": [x, y], "after_ms": 60},
        {"kind": "up", "button": "left", "at": [x, y], "after_ms": 40},
    ]
    seen = seg.client.request("input", events=events)["seen"]
    return [entry["widget"] for entry in seen if entry["type"] == "button-press"]


@pytest.mark.parametrize(
    "size, when",
    [
        ((1460, 845), When.AT_ONCE),  # her window: the panel docks after Result
        ((1460, 845), When.SETTLED),
        ((1300, 820), When.AT_ONCE),  # the driver's default size, narrower still
        ((1920, 1032), When.AT_ONCE),  # wide enough to dock: the list shows, beside Source
    ],
    ids=["1460-at-once", "1460-settled", "1300-at-once", "1920-at-once"],
)
def test_the_objects_list_never_opens_over_source_unasked(app, size, when):
    seg = app(size=size)
    seg.open_on(Page.SEGMENT)
    if when is When.SETTLED:
        seg.settle()
    split = seg.widget(type="AdwOverlaySplitView")
    listed = seg.session.find({"type": "GtkLabel", "text": "Objects"})
    if split.get("collapsed"):
        overlay = bool(split.get("show_sidebar")) or bool(listed)
        assert not overlay, "an overlay list covers Source until it's asked for"
    else:
        assert listed, "where it docks, the list opens beside Source"
    landed = presses_land_on(seg, RED)
    on_canvas = bool(landed) and all("SegmentCanvas" in widget for widget in landed)
    assert on_canvas, f"a click on Source reaches the canvas, not an overlay: {landed}"


# Every row's thumbnail tile, in logical pixels: segment_page.THUMB_PX.
THUMB_PX = 28
# The Objects list's hint while Whole photo is its only row: segment_page.LIST_HINT.
LIST_HINT = "Click an object, or drag a box around it, to add it here"


class Listed(enum.Enum):
    """What the Objects list holds when it's measured."""

    WHOLE_PHOTO = "whole photo"  # nothing found yet: the hint shows under the row
    ONE_FOUND = "one found"  # a found object below it: no hint


def overlay_of(seg, rect) -> list[int]:
    """The view (Source's or Result's overlay) that ``rect`` is drawn in."""
    middle = rect[0] + rect[2] // 2
    overlays = [found["client"] for found in seg.session.find({"type": "GtkOverlay"})]
    return next(r for r in overlays if r[0] <= middle < r[0] + r[2] and r[1] <= rect[1])


@pytest.mark.parametrize(
    "listed",
    [Listed.WHOLE_PHOTO, Listed.ONE_FOUND],
    ids=["whole-photo-only", "one-found"],
)
def test_the_objects_panel_keeps_its_rows_on_one_grid(app, listed):
    """One row height, one tile size, the title over the eyes, the hint under the names,
    and a found object's row on one line."""
    seg = app(size=(1920, 1032))  # wide enough that the panel docks after Result
    seg.open_on(Page.SEGMENT)
    names = ["Whole photo"]
    if listed is Listed.ONE_FOUND:
        seg.find_at(RED)
        names += seg.wait_rows(1)
        seg.quiet()
    title = seg.widget(type="GtkLabel", text="Objects")["client"]
    eyes = [eye["client"] for eye in seg.session.find({"class": "seg-eye"})]
    assert all(eye[0] == title[0] for eye in eyes), f"the title heads the eyes: {title}, {eyes}"
    tiles = [tile["client"][2:] for tile in seg.session.find({"class": "seg-thumb"})]
    assert len(tiles) == len(names), f"one thumbnail per row: {tiles}"
    square = [THUMB_PX, THUMB_PX]
    assert all(tile == square for tile in tiles), f"every tile is one size: {tiles}"
    starts = {seg.widget(type="GtkLabel", text=name)["client"][0] for name in names}
    assert len(starts) == 1, f"top-level names start at one x: {starts}"
    hint = seg.session.find({"type": "GtkLabel", "text": LIST_HINT})
    if listed is Listed.WHOLE_PHOTO:
        assert hint, "with only Whole photo listed, the panel says how objects get there"
        assert hint[0]["client"][0] in starts, "the hint lines up with the names"
    else:
        assert not hint, "once an object is listed, the hint goes"
        found = seg.session.find({"type": "GtkLabel", "text": "Found"})
        assert not found, "where an object came from isn't a second line"


@pytest.mark.parametrize(
    "size",
    [(1460, 845), (1920, 1032)],
    ids=["1460", "1920"],  # her two window sizes: both dock it
)
def test_the_docked_objects_panel_sits_after_result_at_the_page_edge(app, size):
    """As a layers panel: right of Result, out to the page's right edge."""
    seg = app(size=size)
    seg.open_on(Page.SEGMENT)
    view = seg.widget(type="AdwOverlaySplitView")
    assert not view.get("collapsed"), "her window docks the panel, not over Result's tools"
    split = view["client"]
    # The settings sidebar is a sidebar pane too: the Objects panel is the rightmost.
    panes = [pane["client"] for pane in seg.session.find({"class": "sidebar-pane"})]
    panel = max(panes, key=lambda rect: rect[0])
    result = overlay_of(seg, seg.widget(type="GtkLabel", text="Your result appears here")["client"])
    assert panel[0] >= result[0] + result[2], f"the panel comes after Result: {result}, {panel}"
    assert panel[0] + panel[2] == split[0] + split[2], f"it reaches the edge: {panel}, {split}"


def test_the_hint_pill_stays_clear_of_the_overlaid_panel(app):
    """The panel slides in over Result from the right: the pill stays whole in Source."""
    seg = app(size=(1300, 820))  # narrower than her window: the panel overlays Result
    seg.open_on(Page.SEGMENT)
    seg.session.activate({"text": "Objects list"})
    seg.wait_for(
        lambda: seg.session.find({"class": "overlay-pane"}), KEY_TIMEOUT_S, "the panel opening"
    )
    seg.quiet()
    panel = seg.widget(**{"class": "overlay-pane"})["client"]
    pill = seg.widget(**{"class": "seg-strip"})["client"]
    source = overlay_of(seg, pill)
    pill_end, source_end = pill[0] + pill[2], source[0] + source[2]
    assert pill_end <= panel[0], f"the pill ends left of the panel: {pill}, panel {panel}"
    assert pill[0] >= source[0] and pill_end <= source_end, f"the pill is in Source: {pill}"


class Opens(enum.Enum):
    """How a row's menu is asked for."""

    RIGHT_CLICK = "right-click"
    SHIFT_F10 = "shift+F10"  # the keyboard's way, on the focused row


@pytest.mark.parametrize("opens", [Opens.RIGHT_CLICK, Opens.SHIFT_F10], ids=["click", "keys"])
def test_a_rows_actions_open_from_the_row_itself(app, opens):
    """No ⋮ on each row: right-click or Shift+F10 on it opens the object's menu."""
    seg = app(size=(1920, 1032))
    seg.open_on(Page.SEGMENT)
    seg.find_at(RED)
    name = seg.wait_rows(1)[0]
    seg.quiet()
    header = seg.widget(type="GtkLabel", text="Objects")["client"]
    below = header[1] + header[3]
    buttons = [b["client"] for b in seg.session.find({"type": "GtkMenuButton"})]
    in_rows = [b for b in buttons if b[0] >= header[0] and b[1] >= below]
    assert not in_rows, f"rows carry no ⋮, only the header does: {in_rows}"
    label = {"widget": {"type": "GtkLabel", "text": name}}
    if opens is Opens.RIGHT_CLICK:
        seg.session.click(label, button="right")
    else:
        seg.session.click(label)
        seg.session.key("F10", mods=["shift"])
    seg.wait_for(lambda: seg.session.find({"text": "Edit shape"}), KEY_TIMEOUT_S, "the row's menu")
    seg.session.key("Escape")


# The sweater on HAIR, in image pixels: two clicks on it, then Ctrl-clicks on the face
# and the hair, which its first find takes in.
SWEATER = ([1118, 899], [382, 981])
NOT_SWEATER = ([818, 382], [545, 600])
# Brush strokes after the refine: Paint in along the shoulder hole with brush 2, Paint out
# down the undershirt with brush 3, two sizes bigger.
PAINT_IN = ([1123, 857], [1156, 858], [1194, 860])
PAINT_OUT = ([571, 747], [577, 796], [584, 850])
# How close Source zooms in to click a refined fringe pixel (fit is 1).
FRINGE_ZOOM = 4.0
# A refine of the sweater, ViTMatte's first load included. Each sweater test takes under
# 40 s on a GPU here; ViTMatte's CPU timing (edgequality: 86 s for a whole 1600 px photo)
# suggests a minute or two on a CPU. A refine that fails says so in the state at once;
# this bounds one that never answers.
REFINE_TIMEOUT_S = 300.0
# The worker's kill switch for PyTorch (torch_birefnet.NO_TORCH): a worker with PyTorch
# runs as one without, as CI's does.
NO_TORCH = {"BGBG_NO_TORCH": "1"}
# More rows than an object's menu has: Down past them all means the item isn't there.
MENU_ROWS_MAX = 20


def pick_from_the_menu(seg, item: str) -> None:
    """Pick ``item`` in the open menu with the keyboard, as a person can.

    A posted click can't pick a menu item: a popover is a window of its own, and the
    click lands on the main window under it, which closes the menu.
    """
    focused = {"type": "GtkModelButton", "text": item, "has-focus": True}
    for _ in range(MENU_ROWS_MAX):
        seg.session.key("Down")
        if seg.session.find(focused):
            seg.session.key("Return")
            return
    raise AssertionError(f"{item} never got the keyboard focus in the menu")


def sweater_row(seg):
    """The sweater's row as the app reports it: its edge state and the strokes it read."""
    (row,) = seg.segment()["rows"]
    return row


def refined_while(seg, done, what: str) -> list[str]:
    """Wait for ``done(segment state)``, a refine's end; returns each footer seen meanwhile."""
    footers: list[str] = []

    def landed():
        state = seg.segment()
        footers.append(state["status"])
        # A failed refine never lands: fail now, with what the footer says, not at the end.
        assert state["refine"]["edges"] != "FAILED", f"the refine failed: {state['status']}"
        return done(state)

    seg.wait_for(landed, REFINE_TIMEOUT_S, what)
    return footers


def keep_the_sweater(seg) -> str:
    """Keep the sweater on HAIR. Returns its name."""
    seg.open_on(Page.SEGMENT, HAIR)
    for pixel in SWEATER:
        seg.session.click({"image": pixel})
        seg.settle()
    for pixel in NOT_SWEATER:
        seg.session.click({"image": pixel}, mods=["ctrl"])
        seg.settle()
    seg.wait_for(lambda: decoded(seg), DECODE_TIMEOUT_S, "the sweater's draft")
    seg.keep()
    seg.wait_rows(1)
    seg.settle()
    return sweater_row(seg)["name"]


def refine_the_sweater(seg) -> str:
    """Keep the sweater on HAIR, then pick Refine edge from its menu. Returns its name."""
    name = keep_the_sweater(seg)
    seg.session.click({"image": SWEATER[0]}, button="right")
    seg.wait_for(lambda: seg.session.find({"text": "Refine edge"}), KEY_TIMEOUT_S, "the menu")
    pick_from_the_menu(seg, "Refine edge")
    return name


def test_refine_edge_without_pytorch_is_grayed_out_saying_why(app):
    """A worker without PyTorch, as CI's: the Edges button grays out Refined, saying why,
    and Refine edge follows it. The menu item and the Edit bar's button are grayed out with
    that reason; R in Edit shape says it, and nothing refines."""
    seg = app(size=(1460, 845), env=NO_TORCH)
    keep_the_sweater(seg)
    seg.session.click({"image": SWEATER[0]}, button="right")
    refine = {"type": "GtkModelButton", "contains": "Refine edge"}
    (item,) = seg.wait_for(lambda: seg.session.find(refine), KEY_TIMEOUT_S, "the menu")
    assert item["text"].startswith("Refine edge · Needs PyTorch: "), item["text"]
    assert item["sensitive"] is False, "grayed out"
    pick_from_the_menu(seg, "Edit shape")
    seg.wait_for(lambda: seg.segment()["editing"], KEY_TIMEOUT_S, "Edit shape opening")
    seg.settle()
    button = seg.widget(type="GtkButton", text="Refine edge")
    assert button["tooltip_text"].startswith("Needs PyTorch: "), button
    assert button["sensitive"] is False, "grayed out"
    seg.session.key("r")
    seg.wait_for(
        lambda: seg.session.find({"contains": button["tooltip_text"], "type": "GtkLabel"}),
        KEY_TIMEOUT_S,
        "R's toast saying why",
    )
    seg.settle()
    state = seg.segment()
    assert (state["refine"]["out"], state["refine"]["scope"]) == (False, None), "nothing refines"
    assert state["refine"]["edges"] == "OFF", "Edges stays off"


@pytest.mark.vitmatte
def test_save_when_refined_waits_for_the_refines_colors_then_saves(app):
    """Ctrl+S while the sweater refines, then "Save when refined": the refine's first
    render owes its colors (the worker estimates them on a lane of their own), and Save
    goes once they're in, not before and not never."""
    seg = app(size=(1460, 845))
    refine_the_sweater(seg)
    seg.wait_for(lambda: seg.segment()["refine"]["out"], KEY_TIMEOUT_S, "the refine out")
    seg.session.key("s", mods=["ctrl"])
    seg.wait_for(
        lambda: seg.session.find({"text": "Save when refined"}), KEY_TIMEOUT_S, "Save's question"
    )
    seg.session.key("Return")  # its default answer

    def saves():
        return sorted(seg.instance.scratch.rglob("segment-save-*.png"))

    refined_while(
        seg,
        lambda state: (
            state["rows"][0]["edge"] == "REFINED"
            and not state["refine"]["out"]
            and state["refine"]["colors_pending"] == 0
        ),
        "the sweater refined, its colors in",
    )
    assert seg.segment()["refine"]["colors_round"] >= 1, (
        "the refine's render owed colors: the case this test is about"
    )
    seg.wait_for(saves, KEY_TIMEOUT_S, "Save, once the colors are in")
    seg.settle()
    assert len(saves()) == 1, "one Save"


@pytest.mark.vitmatte
@pytest.mark.parametrize("size", [(1460, 845), (1920, 1032)], ids=["1460", "1920"])
def test_refine_edge_on_the_sweater_shows_on_source_and_strokes_paint_on_top(app, size):
    """The design's flow: Refine edge from the object's menu sets Refined and refines the
    sweater alone, the footer naming it; Source fills from its edge, and a click on its
    refined fringe hits it; strokes after it paint on top, with no refine again and nothing
    out of date; R in Edit shape then folds them in, and Apply keeps that."""
    seg = app(size=size)
    name = refine_the_sweater(seg)
    footers = refined_while(
        seg, lambda state: state["rows"][0]["edge"] == "REFINED", "the sweater refined"
    )
    assert any(f.startswith(f"Refining {name} · ") for f in footers), (
        f"the footer names the object while it refines: {sorted(set(footers))}"
    )
    seg.settle()
    state = seg.segment()["refine"]
    assert state["source_soft"] == 1, "Source fills the sweater from its refined edge"
    assert sweater_row(seg)["edge_strokes"] == 0
    # A click on a strand the refine took in, past SAM's hard mask, hits the sweater.
    fringe = state["fringe"]
    assert fringe is not None, "the refine reaches past SAM's mask somewhere at HALF"
    seg.session.zoom(FRINGE_ZOOM, at=fringe)
    seg.settle()
    seg.session.click({"image": [fringe[0] + 0.5, fringe[1] + 0.5]})
    seg.settle()
    assert sweater_row(seg)["eye"] == "OFF", "the click on its fringe took the sweater out"
    seg.session.key("z", mods=["ctrl"])
    seg.wait_for(lambda: sweater_row(seg)["eye"] == "ON", KEY_TIMEOUT_S, "Undo")
    seg.session.zoom(1.0)
    seg.settle()
    # The menu again, not E: E after the menu opened no Edit shape in this run (where the
    # keyboard focus goes once a menu closes is the canvas's own story).
    seg.session.click({"image": SWEATER[0]}, button="right")
    seg.wait_for(lambda: seg.session.find({"text": "Edit shape"}), KEY_TIMEOUT_S, "the menu")
    pick_from_the_menu(seg, "Edit shape")
    seg.wait_for(lambda: seg.segment()["editing"], KEY_TIMEOUT_S, "Edit shape opening")
    seg.settle()
    seg.session.key("2")
    seg.session.drag([{"image": pixel} for pixel in PAINT_IN], ms=800)
    seg.settle()
    seg.session.key("3")
    for _ in range(2):
        seg.session.click({"widget": {"text": "Bigger brush · ]"}})
    seg.session.drag([{"image": pixel} for pixel in PAINT_OUT], ms=800)
    seg.settle()
    seg.session.key("Return")
    seg.settle()
    seg.wait_for(lambda: seg.segment()["refine"]["stale"] == [], KEY_TIMEOUT_S, "the check")
    row, state = sweater_row(seg), seg.segment()["refine"]
    assert row["edge"] == "REFINED", "the strokes paint on top: the refine still shows"
    assert (row["edge_strokes"], state["out"], state["scope"]) == (0, False, None), (
        "no refine again: the strokes paint on top of the one it has"
    )
    assert state["source_soft"] == 1
    # R inside Edit shape folds the strokes in: an edit step, which Apply keeps.
    seg.session.click({"image": SWEATER[0]}, button="right")
    seg.wait_for(lambda: seg.session.find({"text": "Edit shape"}), KEY_TIMEOUT_S, "the menu")
    pick_from_the_menu(seg, "Edit shape")
    seg.wait_for(lambda: seg.segment()["editing"], KEY_TIMEOUT_S, "Edit shape opening")
    seg.settle()
    seg.session.key("r")
    footers = refined_while(
        seg, lambda state: (state["editing"] or {}).get("refined"), "the refine in Edit"
    )
    assert any(f.startswith(f"Refining {name} · ") for f in footers), (
        f"the footer names the object in Edit too: {sorted(set(footers))}"
    )
    assert sweater_row(seg)["edge_strokes"] == 0, "the row's own until Apply"
    seg.session.key("Return")
    seg.wait_for(lambda: not seg.segment()["editing"], KEY_TIMEOUT_S, "Apply")
    seg.settle()
    row, state = sweater_row(seg), seg.segment()["refine"]
    assert (row["edge"], row["edge_strokes"]) == ("REFINED", 2), (
        "Apply keeps the refine made in Edit, with both strokes read into it"
    )
    assert state["source_soft"] == 1
