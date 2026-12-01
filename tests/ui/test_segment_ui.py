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
        ((1460, 845), When.AT_ONCE),  # her window: the list overlays below 1200 px of page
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
THUMB_PX = 32
# The Objects list's hint while Whole photo is its only row: segment_page.LIST_HINT.
LIST_HINT = "Click an object, or drag a box around it, to add it here"


class Listed(enum.Enum):
    """What the Objects list holds when it's measured."""

    WHOLE_PHOTO = "whole photo"  # nothing found yet: the hint shows under the row
    ONE_FOUND = "one found"  # a found object below it: no hint


@pytest.mark.parametrize(
    "listed",
    [Listed.WHOLE_PHOTO, Listed.ONE_FOUND],
    ids=["whole-photo-only", "one-found"],
)
def test_the_objects_pane_lines_its_title_up_with_the_row_names(app, listed):
    """The pane reads as one sidebar: its title over the names, one tile size, a hint
    only while there's nothing to list."""
    seg = app(size=(1920, 1032))  # wide enough that the list docks beside Source
    seg.open_on(Page.SEGMENT)
    names = ["Whole photo"]
    if listed is Listed.ONE_FOUND:
        seg.find_at(RED)
        names += seg.wait_rows(1)
        seg.quiet()
    title = seg.widget(type="GtkLabel", text="Objects")["client"]
    for name in names:
        row = seg.widget(type="GtkLabel", text=name)["client"]
        assert row[0] == title[0], f"the title heads the names' column: {name!r} at {row}"
    tiles = [tile["client"][2:] for tile in seg.session.find({"class": "seg-thumb"})]
    assert len(tiles) == len(names), f"one thumbnail per row: {tiles}"
    square = [THUMB_PX, THUMB_PX]
    assert all(tile == square for tile in tiles), f"a taller row doesn't grow its tile: {tiles}"
    hint = seg.session.find({"type": "GtkLabel", "text": LIST_HINT})
    if listed is Listed.WHOLE_PHOTO:
        assert hint, "with only Whole photo listed, the pane says how objects get there"
    else:
        assert not hint, "once an object is listed, the hint goes"


def test_the_docked_objects_pane_meets_the_settings_sidebar(app):
    """No strip of page between the two sidebars: they read as one edge, not two tones."""
    seg = app(size=(1920, 1032))  # wide enough that the list docks beside Source
    seg.open_on(Page.SEGMENT)
    settings, objects = sorted(
        (pane["client"] for pane in seg.session.find({"class": "sidebar-pane"})),
        key=lambda rect: rect[0],
    )
    settings_end = settings[0] + settings[2]
    assert objects[0] == settings_end, f"the panes touch: {settings} then {objects}"


def test_the_hint_pill_sits_in_the_part_of_source_the_overlaid_list_leaves(app):
    """Over Source, the list covers its left part: the pill moves right of it, whole."""
    seg = app(size=(1460, 845))  # her window: the list overlays Source
    seg.open_on(Page.SEGMENT)
    seg.session.activate({"text": "Objects list"})
    seg.wait_for(
        lambda: seg.session.find({"class": "overlay-pane"}), KEY_TIMEOUT_S, "the list opening"
    )
    seg.quiet()
    pane = seg.widget(**{"class": "overlay-pane"})["client"]
    pill = seg.widget(**{"class": "seg-strip"})["client"]
    # Source's view: the overlay the pill is drawn in.
    middle = pill[0] + pill[2] // 2
    overlays = [found["client"] for found in seg.session.find({"type": "GtkOverlay"})]
    source = next(r for r in overlays if r[0] <= middle < r[0] + r[2] and r[1] <= pill[1])
    pane_end, source_end = pane[0] + pane[2], source[0] + source[2]
    assert pill[0] >= pane_end, f"the pill starts right of the list: {pill}, list ends {pane_end}"
    assert pill[0] + pill[2] <= source_end, f"the pill ends inside Source: {pill}, {source}"
