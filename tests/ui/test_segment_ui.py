"""Segment, driven in the real window: finds, Combine, the badge, Find all, undo.

Each test starts its own instance (conftest.py). They assert on what the app
reports (rows, finds, markers, mode, widget rectangles, frame times), never
on pixels.
"""
from __future__ import annotations

import enum

import pytest

from drive import (
    BACKGROUND,
    STEP_TIMEOUT_MS as STEP_MS,
    BLUE,
    BLUE_BOX,
    GREEN,
    PURPLE,
    RED,
    YELLOW,
    Page,
)

# Frame gaps above this, while a box is dragged on a small image, are a stall a
# person sees. Drawn with Cairo on a CPU, with no capture cost: gaps run 8 to
# 40 ms there, so this leaves room for a busy machine and still fails a stall.
DRAG_GAP_LIMIT_MS = 150
# The badge may change sides once in a sweep: near the canvas's right edge.
BADGE_SIDE_CHANGES = 1
# Find all's shimmer redraws while it scans: a still one paints a frame or two.
# On a CPU the scan and Cairo share the cores, and it ran at 5 to 6 frames a
# second: about 200 frames in a scan of ui-shapes.png.
SHIMMER_FRAMES = 50


def test_a_click_opens_a_draft_and_keep_keeps_its_object(app):
    seg = app()
    seg.open_on(Page.SEGMENT)

    seg.draft_at(RED)
    seg.settle()
    draft = seg.draft()
    seg.keep()
    seg.settle()

    assert draft is not None and len(draft["prompts"]) == 1, "a click on nothing is a draft"
    assert draft["outline"], "the draft shows its decoded outline before Keep"
    rows = seg.segment()["rows"]
    assert [row["eye"] for row in rows] == ["ON"], "Keep keeps what it found"
    assert seg.draft() is None


def test_a_dragged_box_waits_as_a_draft_and_enter_keeps_the_object_inside(app):
    seg = app()
    seg.open_on(Page.SEGMENT)

    seg.session.drag([{"image": BLUE_BOX[0]}, {"image": BLUE_BOX[1]}], ms=400)
    seg.settle()
    drafted = seg.rows()
    seg.keep()
    seg.settle()

    assert drafted == [], "a dragged box finds nothing until Keep"
    assert seg.rows() == ["Object 1"], "Keep makes one find, kept"


def test_escape_drops_a_draft_and_finds_nothing(app):
    seg = app()
    seg.open_on(Page.SEGMENT)

    seg.draft_at(RED)
    seg.settle()
    seg.session.key("Escape")
    seg.settle(STEP_MS)

    assert seg.draft() is None, "Esc drops the new object"
    assert seg.rows() == [] and seg.slots() == [], "nothing was found or recorded"


def test_more_clicks_refine_a_draft_and_ctrl_z_takes_one_back(app):
    seg = app()
    seg.open_on(Page.SEGMENT)

    seg.draft_at(RED)
    seg.draft_at(PURPLE)
    seg.settle()
    refined = seg.draft()
    seg.session.key("z", mods=["ctrl"])
    seg.settle(STEP_MS)

    assert len(refined["prompts"]) == 2, "a second click adds a point to the same draft"
    assert len(seg.draft()["prompts"]) == 1, "Ctrl+Z takes the last point back"
    assert seg.rows() == [], "nothing is found before Keep"


def test_escape_while_the_model_loads_drops_the_find_and_the_next_click_works(app):
    seg = app()
    seg.open_on(Page.SEGMENT)

    seg.find_at(RED)                 # the first find loads the model: it waits
    seg.session.key("Escape")
    escaped = seg.segment()
    seg.settle()
    seg.find_at(BLUE)
    seg.settle()

    assert "PENDING" not in [slot["status"] for slot in escaped["slots"]], \
        "Esc drops the waiting find"
    assert seg.rows() == ["Object 1"], "only the click after Esc keeps an object"


def test_finds_left_pending_finish_after_leaving_and_coming_back(app):
    seg = app()
    seg.open_on(Page.SEGMENT)

    seg.find_at(RED)                 # both wait for the model to load
    seg.find_at(YELLOW)
    seg.switch_to(Page.SINGLE)
    seg.switch_to(Page.SEGMENT)
    back = seg.segment()
    seg.settle()

    assert back["held"] == "RUNNING", "coming back resumes Segment's model work"
    assert "PAUSED" not in [marker["mark"] for marker in back["markers"]]
    assert len(seg.rows()) == 2, "both finds finished"


def kept_two(app):
    seg = app()
    seg.open_on(Page.SEGMENT)
    for pixel in (RED, PURPLE):
        seg.find_at(pixel)
        seg.settle()
    assert len(seg.rows()) == 2
    return seg


def test_escape_leaves_combine(app):
    seg = kept_two(app)

    seg.session.action("seg.combine")
    entered = seg.segment()["combine"]
    seg.session.key("Escape")
    seg.settle(STEP_MS)

    assert entered == [], "Combine opened, nothing ticked yet"
    assert seg.segment()["combine"] is None, "Esc left Combine"


def test_cancel_leaves_combine(app):
    seg = kept_two(app)

    seg.session.action("seg.combine")
    seg.session.click({"widget": {"type": "GtkButton", "text": "Cancel"}})
    seg.settle(STEP_MS)

    assert seg.segment()["combine"] is None, "Cancel left Combine"


def test_the_hover_badge_stays_on_one_side_of_the_pointer(app):
    seg = app()
    seg.open_on(Page.SEGMENT)
    seg.find_at(RED)                 # loads the model: the badge shows only after
    seg.settle()

    sides = []
    for x in range(40, 580, 20):
        point = seg.session.point({"image": [x, 145]})
        seg.session.hover([{"client": list(point)}], ms=50)
        badge = seg.session.find({"class": "seg-badge"})
        if badge and badge[0]["visible"] and "client" in badge[0]:
            left = badge[0]["client"][0]
            sides.append("right" if left > point[0] else "left")

    changes = sum(1 for a, b in zip(sides, sides[1:]) if a != b)
    assert len(sides) > 10, "the badge showed while the pointer crossed the photo"
    assert changes <= BADGE_SIDE_CHANGES, f"the badge jumped sides: {sides}"


def test_the_sidebar_is_as_wide_on_every_page(app):
    seg = app()
    seg.open_on(Page.SEGMENT)

    widths = {}
    for page in Page:
        seg.switch_to(page)
        seg.session.idle(timeout_ms=10_000)
        widths[page.value] = seg.widget(**{"class": "sidebar-pane"})["client"][2]

    assert len(set(widths.values())) == 1, f"the sidebar changes width between pages: {widths}"


def test_find_all_shimmers_while_it_scans(app):
    seg = app()
    seg.open_on(Page.SEGMENT)
    seg.find_at(GREEN)               # the model loads here, not during the scan
    seg.settle()

    seg.session.record_start("find-all", capture="times")
    seg.session.click({"widget": {"type": "AdwButtonContent", "text": "Find all objects"}})
    scanning = seg.wait_for(lambda: seg.segment().get("scanning"))
    seg.settle()
    report = seg.session.record_stop()

    moving = [frame for frame in report["frames"] if frame.get("verdict") != "rest"]
    assert scanning, "Find all scanned"
    assert len(moving) >= SHIMMER_FRAMES, f"the shimmer didn't animate: {report['summary']}"


def test_undo_and_redo_take_a_find_back_and_forth(app):
    seg = app()
    seg.open_on(Page.SEGMENT)
    seg.find_at(BLUE)
    seg.settle()

    seg.session.key("z", mods=["ctrl"])
    seg.settle(STEP_MS)
    undone = seg.rows()
    seg.session.key("z", mods=["ctrl", "shift"])
    seg.settle(STEP_MS)
    redone = seg.rows()

    assert undone == [], "Ctrl+Z took the find back"
    assert redone == ["Object 1"], "Ctrl+Shift+Z brought it back"


def test_a_box_drag_on_a_small_image_never_stalls_a_frame(app):
    seg = app()
    seg.open_on(Page.SEGMENT)
    seg.find_at(BACKGROUND)          # the model loads before the drag
    seg.settle()

    seg.session.record_start("drag", capture="times")
    seg.session.drag([{"image": BLUE_BOX[0]}, {"image": BLUE_BOX[1]}], ms=800)
    report = seg.session.record_stop()

    moves = [event["t_us"] for event in seg.session.inputs
             if event["label"].startswith("drag")]
    during = [frame for frame in report["frames"]
              if moves[0] <= frame["frame_us"] <= moves[-1] and "gap_ms" in frame]
    assert during, "frames were painted during the drag"
    worst = max(frame["gap_ms"] for frame in during)
    assert worst <= DRAG_GAP_LIMIT_MS, f"a frame took {worst} ms during the drag"


class When(enum.Enum):
    """When the click comes, after the image opens."""

    AT_ONCE = "at once"          # before the window has settled
    SETTLED = "settled"          # after the worker is idle


def presses_land_on(seg, pixel) -> list[str]:
    """The widgets GTK gave a click's press to, from the driver's record of what it saw."""
    x, y = seg.session.point({"image": pixel})
    events = [{"kind": "mods", "held": []},
              {"kind": "move", "at": [x, y], "after_ms": 30},
              {"kind": "down", "button": "left", "at": [x, y], "after_ms": 60},
              {"kind": "up", "button": "left", "at": [x, y], "after_ms": 40}]
    seen = seg.client.request("input", events=events)["seen"]
    return [entry["widget"] for entry in seen if entry["type"] == "button-press"]


@pytest.mark.parametrize("size, when", [
    ((1460, 845), When.AT_ONCE),     # her window: the list overlays below 1200 px of page
    ((1460, 845), When.SETTLED),
    ((1300, 820), When.AT_ONCE),     # the driver's default size, narrower still
    ((1920, 1032), When.AT_ONCE),    # wide enough to dock: the list shows, beside Source
], ids=["1460-at-once", "1460-settled", "1300-at-once", "1920-at-once"])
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
