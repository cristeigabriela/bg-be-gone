"""Split and live renaming on the Segment page's GTK side: the menu, the bar, the canvas's
parts, the worker's seg_split, and the list's name as it's typed.

These need GTK 4, libadwaita and a display; without them they skip. The
mode itself is tested without GTK in test_segment_split_mode.py, and names
in test_segment_live_rename.py.
"""
from __future__ import annotations

from enum import Enum

import pytest

gi = pytest.importorskip("gi")
try:
    gi.require_version("Gtk", "4.0")
    gi.require_version("Adw", "1")
except ValueError:
    pytest.skip("GTK 4 or libadwaita is missing", allow_module_level=True)
from gi.repository import Gdk, Gio, GLib, Gtk  # noqa: E402

if not Gtk.init_check() or Gdk.Display.get_default() is None:
    pytest.skip("no display to build GTK widgets on", allow_module_level=True)

import test_segment_canvas_gtk  # noqa: E402
import test_segment_page_gtk  # noqa: E402
from segment_canvas import Movement, SplitWork  # noqa: E402
from segment_document import Eye  # noqa: E402
from segment_splitting import PartKind  # noqa: E402
from test_segment_page_gtk import WIDTH, found_all, rows, spin  # noqa: E402

# test_segment_page_gtk's page in its window, and its Host; test_segment_canvas_gtk's
# motion switched on. pytest finds a fixture by the name this module holds it under.
page = test_segment_page_gtk.page
animations = test_segment_canvas_gtk.animations

BOX = [0, 0, WIDTH, 2]


def labels(menu: Gio.MenuModel) -> list[str]:
    """Every item's label in a menu, its sections and submenus' titles included."""
    out = []
    for index in range(menu.get_n_items()):
        label = menu.get_item_attribute_value(index, "label", GLib.VariantType.new("s"))
        if label is not None:
            out.append(label.unpack())
        section = menu.get_item_link(index, Gio.MENU_LINK_SECTION)
        if section is not None:
            out.extend(labels(section))
    return out


def crop(tmp_path, name: str, left: int, right: int, box=None) -> dict:
    """A hit crop of columns left..right - 1 on the top row, over ``box`` (x, y, w, h)
    when given, else over just those columns."""
    x, y, width, height = box or (left, 0, right - left, 1)
    stride = (width + 7) // 8
    line = sum(1 << (col - x) for col in range(left, right))
    rows_ = [line.to_bytes(stride, "little")] + [bytes(stride)] * (height - 1)
    path = tmp_path / f"{name}.bits"
    path.write_bytes(b"".join(rows_))
    return {"path": str(path), "box": [x, y, width, height], "stride": stride,
            "area": right - left}


def answer_split(page, host, tmp_path, rid: int, cut: int = 20, mark=None):
    """seg_split's parts for Person (x 0-39): left of ``cut``, and right of it."""
    whole = (0, 0, WIDTH, 2)
    parts = [{"id": "m1" if mark else "island:0,0", "label": 1, "mark": mark,
              "shapes": 2 if mark else 0, "shape": 0, "kind": "click" if mark else "piece",
              "hit": crop(tmp_path, f"left{rid}", 0, cut),
              "territory": crop(tmp_path, f"left-t{rid}", 0, cut, whole)},
             {"id": "island:20,0", "label": 2, "mark": None, "shapes": 0, "shape": 0,
              "kind": "piece", "hit": crop(tmp_path, f"right{rid}", cut, 40),
              "territory": crop(tmp_path, f"right-t{rid}", cut, WIDTH, whole)}]
    page.on_reply(rid, {"type": "seg_split", "box": BOX, "parts": parts, "specks": None,
                        "floor": 64, "id": rid})


def splitting(page, host, tmp_path):
    person, shirt = found_all(page, host, tmp_path)
    page.binding.set_eye(person, Eye.ON)
    page._actions.activate_action("split", GLib.Variant("x", person))
    return person, shirt


def test_split_from_the_menu_shows_its_bar_and_parts_and_splits_as_one_step(page, tmp_path):
    page, host = page
    person, shirt = splitting(page, host, tmp_path)
    assert "Split…" in labels(page._object_menu(person))
    assert page.bars.get_visible_child_name() == "split"
    (rid, request), = host.requests("seg_split")
    assert request["hit"]["stride"] == 5 and request["marks"] == [] and request["drags"] == []
    assert page.canvas.scene.split_work is SplitWork.WORKING, (
        "the shimmer plays while the parts are worked out")
    answer_split(page, host, tmp_path, rid)
    spin(lambda: page.canvas.scene.parts)
    name = page.binding.document.rows[person].name
    assert page.split_lbl.get_text() == f"Split {name} into 2"
    assert page.split_btn.get_sensitive() and page.canvas.scene.split_work is SplitWork.IDLE
    assert [tag.text() for tag in page.canvas.scene.part_tags] == ["1", "2"]
    assert not page.split_shape_btn.get_visible(), "no click yet: no Other shape"
    page.split_btn.emit("clicked")
    assert page.bars.get_visible_child_name() == "pick"
    assert person not in page.binding.document.rows
    assert page.binding.undo_label() == f"Split {name} into 2"
    pieces = [ident for ident in page.binding.document.order if ident != shirt]
    assert name == f"Object {person}", "a default name: each piece is named by its id"
    assert {row.name for row in rows(page)} >= {f"Object {ident}" for ident in pieces}
    page.undo()
    assert person in page.binding.document.rows


def test_a_click_asks_again_and_other_shape_names_its_choice(page, tmp_path):
    page, host = page
    splitting(page, host, tmp_path)
    (rid, _), = host.requests("seg_split")
    answer_split(page, host, tmp_path, rid)
    spin(lambda: page.canvas.scene.parts)
    page.binding.press((5.5, 0.5), (5.5, 0.5))
    page.binding.release((5.5, 0.5), (5.5, 0.5))
    rid, request = host.requests("seg_split")[-1]
    assert request["marks"] == [{"id": "m1", "x": 5, "y": 0, "rest": "suggested"}]
    answer_split(page, host, tmp_path, rid, cut=24, mark=[5, 0])
    spin(lambda: page.canvas.scene.part_tags and
         page.canvas.scene.part_tags[0].kind is PartKind.CLICK)
    assert page.split_shape_btn.get_visible()
    assert page.split_shape_btn.get_label() == "Other shape · 1 of 2"
    assert page.canvas.scene.part_tags[0].text() == "● 1"


def test_an_older_revisions_answer_never_shows(page, tmp_path):
    page, host = page
    splitting(page, host, tmp_path)
    (first, _), = host.requests("seg_split")
    answer_split(page, host, tmp_path, first)
    spin(lambda: page.canvas.scene.parts)
    page.binding.press((5.5, 0.5), (5.5, 0.5))
    page.binding.release((5.5, 0.5), (5.5, 0.5))
    assert first in host.abandoned or len(host.requests("seg_split")) == 2
    answer_split(page, host, tmp_path, first, cut=30)
    for _ in range(20):
        GLib.MainContext.default().iteration(False)
    assert page.binding.splitting.answer.parts[0].hit.width == 20, "revision 0's, kept"


def test_outlines_tween_as_the_parts_change_and_pieces_out_of_the_object(page, tmp_path,
                                                                         animations):
    page, host = page
    canvas = page.canvas
    splitting(page, host, tmp_path)
    (rid, _), = host.requests("seg_split")
    answer_split(page, host, tmp_path, rid)
    spin(lambda: canvas.scene.parts)
    opened = canvas.scene.parts
    assert set(canvas._tweens) == set(opened), "each part tweens out of the object's outline"
    assert canvas.movement() is Movement.CHANGING
    canvas._tweens.clear()

    page.binding.press((5.5, 0.5), (5.5, 0.5))
    page.binding.release((5.5, 0.5), (5.5, 0.5))
    rid, _ = host.requests("seg_split")[-1]
    answer_split(page, host, tmp_path, rid, mark=[5, 0])
    spin(lambda: canvas.scene.part_tags[0].kind is PartKind.CLICK)
    assert canvas.scene.parts == opened and not canvas._tweens, (
        "a mark that leaves every outline as it was tweens nothing")

    page.binding.press((30.5, 0.5), (30.5, 0.5))
    page.binding.release((30.5, 0.5), (30.5, 0.5))
    rid, _ = host.requests("seg_split")[-1]
    answer_split(page, host, tmp_path, rid, cut=30, mark=[5, 0])
    spin(lambda: canvas.scene.parts != opened)
    assert set(canvas._tweens) == set(canvas.scene.parts), (
        "every part that changed tweens, each from the part it was")
    canvas._tweens.clear()

    kept = canvas.scene.kept
    page.split_btn.emit("clicked")
    spin(lambda: canvas.scene.kept != kept)              # the pieces' geometry, worked out
    pieces = set(canvas._tweens)
    assert len(pieces) == 2 and pieces <= set(canvas.scene.kept), (
        "Split's pieces tween out of the object's outline, together")


class Member(Enum):
    GROUP = "the group"
    PART = "a part of it"


@pytest.mark.parametrize("member", list(Member), ids=[m.name.lower() for m in Member])
def test_split_isnt_offered_inside_a_group(page, tmp_path, member: Member):
    page, host = page
    person, shirt = found_all(page, host, tmp_path)
    binding = page.binding
    binding.set_eye(person, Eye.ON)
    binding.set_eye(shirt, Eye.ON)
    binding.start_combine()
    binding.toggle_operand(person)
    binding.toggle_operand(shirt)
    binding.finish_combine()
    (group,) = binding.document.groups
    ident = group if member is Member.GROUP else person
    assert "Split…" not in labels(page._object_menu(ident))
    assert "Rename…" in labels(page._object_menu(ident))


def name_label(page, ident) -> Gtk.EditableLabel:
    widget = page._row_widgets[("object", ident)]
    stack = [widget]
    while stack:
        found = stack.pop()
        if isinstance(found, Gtk.EditableLabel):
            return found
        child = found.get_first_child()
        while child is not None:
            stack.append(child)
            child = child.get_next_sibling()
    raise AssertionError("the row has no name label")


class Finish(Enum):
    COMMIT = "Enter, or a click away"
    ESC = "Esc"


@pytest.mark.parametrize("finish", list(Finish), ids=[f.name.lower() for f in Finish])
def test_a_name_being_typed_shows_everywhere_until_it_ends(page, tmp_path, finish: Finish):
    page, host = page
    person, shirt = found_all(page, host, tmp_path)
    binding = page.binding
    binding.set_eye(person, Eye.ON)
    binding.cut_from(person, shirt)
    spin(lambda: page.canvas.scene.cut_tags)
    steps = len(binding.session.history.slots)
    old = binding.document.rows[shirt].name
    page._rename(shirt)
    label = name_label(page, shirt)
    for text in ("L", "Le", "Leash"):
        label.set_text(text)
    assert binding.typing == (shirt, "Leash")
    assert label.get_text() == "Leash", "the list's refresh leaves the name being typed alone"
    assert page.canvas.scene.cut_tags == ("− Leash cut out",), "the canvas follows"
    assert not page.undo_btn.get_sensitive(), "page Undo waits while the name is typed"
    assert page.undo() is False
    label.stop_editing(finish is Finish.COMMIT)
    assert binding.typing is None
    shown = "Leash" if finish is Finish.COMMIT else old
    assert binding.document.rows[shirt].name == shown
    spin(lambda: page.canvas.scene.cut_tags == (f"− {shown} cut out",))
    assert len(binding.session.history.slots) == steps + (finish is Finish.COMMIT)
    if finish is Finish.COMMIT:
        assert binding.undo_label() == f"Rename {old}"
