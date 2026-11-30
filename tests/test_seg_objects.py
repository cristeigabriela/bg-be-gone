"""Objects after an edit: refined, merged or removed, with lookup maps to match."""
import numpy as np
from PIL import Image

import segmentation as seg
from segment_geometry import HitMask

SIZE = (120, 80)


def write_mask(path, top, left, h, w):
    mask = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    mask[top:top + h, left:left + w] = 255
    Image.fromarray(mask, "L").save(path)
    return str(path)


def id_at(label_map, x, y):
    r, g, _ = Image.open(label_map).convert("RGB").getpixel((x, y))
    return r + g * 256


def test_merging_two_objects_makes_one_that_covers_both(tmp_path):
    left = write_mask(tmp_path / "left.png", 10, 10, 20, 20)
    right = write_mask(tmp_path / "right.png", 10, 60, 20, 20)
    maps, objects = seg.rebuild_objects([(7, [left, right])], SIZE, str(tmp_path), "s1", {})
    assert [o["id"] for o in objects] == [7], "one object, under the id the window gave"
    assert objects[0]["bbox"] == [10, 10, 70, 20], "its box spans both"
    assert objects[0]["mask"] not in (left, right), "the merged mask is a new file"
    assert id_at(maps["label"], 15, 15) == 7 and id_at(maps["label"], 65, 15) == 7, \
        "clicking either part finds the merged object"


def test_an_object_already_seen_isnt_read_again(tmp_path):
    first = write_mask(tmp_path / "first.png", 10, 10, 20, 20)
    known = {}
    seg.rebuild_objects([(1, [first])], SIZE, str(tmp_path), "s1", known)
    (tmp_path / "first.png").unlink()        # a second read would fail
    maps, objects = seg.rebuild_objects([(3, [first])], SIZE, str(tmp_path), "s2", known)
    assert objects[0]["id"] == 3, "it takes the id it's given now"
    assert id_at(maps["label"], 15, 15) == 3, "the maps use that id"


def test_the_smaller_object_is_on_top_where_two_overlap(tmp_path):
    big = write_mask(tmp_path / "big.png", 0, 0, 60, 60)
    small = write_mask(tmp_path / "small.png", 20, 20, 10, 10)
    maps, _ = seg.rebuild_objects([(1, [small]), (2, [big])], SIZE, str(tmp_path), "s1", {})
    assert id_at(maps["label"], 25, 25) == 1, "the specific map finds the smaller one"
    assert id_at(maps["general"], 25, 25) == 2, "the general map finds the bigger one"


def test_an_object_left_empty_is_dropped(tmp_path):
    empty = str(tmp_path / "empty.png")
    Image.new("L", SIZE, 0).save(empty)
    kept = write_mask(tmp_path / "kept.png", 10, 10, 20, 20)
    _, objects = seg.rebuild_objects([(1, [empty]), (2, [kept])], SIZE, str(tmp_path), "s1", {})
    assert [o["id"] for o in objects] == [2], "an object with no pixels has nothing to show"


def test_refining_an_object_100_times_keeps_one_cached(tmp_path):
    """Each Done replaces the object's PNG; the replaced ones' crops must go."""
    known = {}
    for i in range(100):
        mask = write_mask(tmp_path / f"refined{i}.png", 10, 10, 20 + i % 5, 20)
        seg.rebuild_objects([(1, [mask])], SIZE, str(tmp_path), f"s{i}", known)
    assert list(known) == [mask], "only the object as it is now stays cached"


def test_a_full_width_layer_owns_its_rows():
    mask = np.zeros((7, 13), bool)
    mask[3] = True
    layer = seg.Layer.of(mask)
    assert not np.shares_memory(mask, layer.crop), "the crop must release the other six rows"


def test_soft_crop_reconstructs_the_mask_while_the_hard_wire_remains_pickable(tmp_path):
    mask = np.zeros((21, 31), bool)
    mask[10, 8:21] = True
    _, objects, _ = seg.save_objects([mask], (31, 21), str(tmp_path), "wire")
    obj = objects[0]
    hard = HitMask.read(obj["hit"])
    assert hard.area == obj["hit"]["area"] == 13
    assert obj["hit"]["stride"] == 2
    assert hard.covers(20, 10) and not hard.covers(20, 11)
    x, y, width, height = obj["alpha"]["box"]
    with open(obj["alpha"]["path"], "rb") as stream:
        crop = Image.frombytes("L", (width, height), stream.read())
    rebuilt = Image.new("L", (31, 21))
    rebuilt.paste(crop, (x, y))
    with Image.open(obj["mask"]) as full:
        assert full.tobytes() == rebuilt.tobytes()
    assert rebuilt.getpixel((20, 11)) > 0, "feather extends outside the hit box"
