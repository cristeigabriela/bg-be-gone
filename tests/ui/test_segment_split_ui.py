"""Split and live renaming, driven in the real window on drawn raccoons.

ui-raccoons.png (tests/testdata/make_split_fixture.py) is three cartoon
raccoons in a stack: the top one stands apart, the bottom two touch. Kept as
one object, Split shows the top one as its own part at once, and a click on
each of the other two splits them. The tests wait on the state the app
reports, never on fixed times: a model's first load can take minutes.
"""

from __future__ import annotations

from drive import TESTDATA, Page

RACCOONS = TESTDATA / "ui-raccoons.png"
# A belly pixel of each raccoon, in image pixels, top to bottom. The bottom one's is
# below its belly's middle: after the first click, the suggested rest mark sits at the
# deepest point of what's left, about there on MobileSAM, and a click on it removes it.
TOP, MIDDLE, BOTTOM = [280, 330], [270, 800], [300, 1250]
KEY_TIMEOUT_S = 10.0
# A Split answer, or a find, once the model is loaded, on a busy machine.
SPLIT_TIMEOUT_S = 180.0
# The badge over the suggested rest mark (segment_words.split_badge).
ON_REST_MARK = "Remove the suggested mark"


def kept_raccoons(app):
    """The three raccoons kept as one object: a click on each, then Keep."""
    seg = app()
    seg.open_on(Page.SEGMENT, RACCOONS)
    seg.draft_at(TOP)
    for belly in (MIDDLE, BOTTOM):
        seg.session.click({"image": belly})
    seg.wait_for(lambda: (seg.draft() or {}).get("outline"), SPLIT_TIMEOUT_S, "the draft")
    seg.keep()
    seg.wait_rows(1)
    seg.settle()
    return seg


def split_state(seg):
    """Split's state, once its parts for the newest gesture are in; None before."""
    split = seg.segment()["split"]
    return split if split is not None and not split["waiting"] and split["parts"] else None


def test_split_shows_the_apart_raccoon_at_once_and_a_click_on_each_splits_the_rest(app):
    seg = kept_raccoons(app)
    (row,) = seg.segment()["rows"]

    seg.session.action("seg.split", args=row["id"], type="x")
    opened = seg.wait_for(lambda: split_state(seg), SPLIT_TIMEOUT_S, "Split's first parts")
    seg.session.screenshot("split-opened")
    for belly in (MIDDLE, BOTTOM):
        revision = seg.segment()["split"]["revision"]
        seg.session.hover([{"image": belly}], ms=100)
        seg.quiet()
        assert ON_REST_MARK not in seg.segment()["status"], (
            f"a click at {belly} would land on the suggested mark, and take it away"
        )
        seg.session.click({"image": belly})
        seg.wait_for(
            lambda r=revision: (split_state(seg) or {}).get("revision", r) > r,
            SPLIT_TIMEOUT_S,
            f"the parts after a click at {belly}",
        )
    marked = seg.wait_for(lambda: split_state(seg), SPLIT_TIMEOUT_S, "the three parts")
    seg.session.screenshot("split-marked")
    seg.session.key("Return")
    seg.wait_for(lambda: seg.segment()["split"] is None, SPLIT_TIMEOUT_S, "Enter splitting")
    after = seg.segment()

    assert [part["kind"] for part in opened["parts"]] == ["PIECE", "PIECE"], (
        "the apart raccoon and the touching pair, as parts with no click"
    )
    assert [part["kind"] for part in marked["parts"]] == ["PIECE", "CLICK", "CLICK"], (
        "a click on each: three parts, no rest mark"
    )
    assert len(after["rows"]) == 3
    assert after["undo"] == f"Split {row['name']} into 3"
    seg.session.screenshot("split-done")


def test_cancel_leaves_split_with_nothing_changed(app):
    seg = kept_raccoons(app)
    (row,) = seg.segment()["rows"]
    seg.session.action("seg.split", args=row["id"], type="x")
    seg.wait_for(lambda: split_state(seg), SPLIT_TIMEOUT_S, "Split's first parts")
    seg.quiet()  # Split's bar has crossfaded in: Cancel takes the click
    seg.session.click({"widget": {"type": "GtkButton", "text": "Cancel"}})
    seg.wait_for(lambda: seg.segment()["split"] is None, KEY_TIMEOUT_S, "Cancel leaving Split")
    assert [r["id"] for r in seg.segment()["rows"]] == [row["id"]]


def test_a_name_being_typed_shows_at_once_and_enter_records_it(app):
    seg = kept_raccoons(app)
    (row,) = seg.segment()["rows"]
    seg.session.action("seg.rename", args=row["id"], type="x")
    seg.session.key("a", mods=["ctrl"])
    for letter in "stack":  # key by key: uidrive's text step typed nothing here
        seg.session.key(letter)
    seg.wait_for(
        lambda: seg.segment()["naming"] == [row["id"], "stack"], KEY_TIMEOUT_S, "the typed name"
    )
    typing = seg.segment()
    seg.session.screenshot("naming")
    seg.session.key("Return")
    seg.wait_for(lambda: seg.segment()["naming"] is None, KEY_TIMEOUT_S, "Enter ending it")
    after = seg.segment()

    assert typing["undo"] is None, "page Undo waits while the name is typed"
    assert [r["name"] for r in after["rows"]] == ["stack"]
    assert after["undo"] == f"Rename {row['name']}"
