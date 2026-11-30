"""Which objects' Result changes no view shows: the rule behind Apply's question and Show."""
from __future__ import annotations

from segment_document import WHOLE_PHOTO, Document, Eye
from segment_unseen import OffScreen, off_screen, result_changes
from segscene import (
    CAT,
    COLLAR,
    DOG,
    DOG_CUT,
    DOGS_HALF,
    EVERYTHING,
    dog_and_cat,
    piece,
)

BLANKET = 4


def narrower_collar(document: Document) -> Document:
    """Collar over 10-21: it gives Dog 8-9 back, and Cat 22-23."""
    after = document.clone()
    after.replace(COLLAR, piece(COLLAR, 10, 12).mask)
    return after


def test_a_cutter_edit_changes_each_base_only_where_the_cutter_changed():
    before = dog_and_cat()
    changes = result_changes(before, narrower_collar(before))
    assert set(changes) == {DOG, CAT}, "the edited cutter is in Result only through its bases"
    assert (changes[DOG].x, changes[DOG].width) == (8, 2)
    assert (changes[CAT].x, changes[CAT].width) == (22, 2)


def test_a_pixel_another_kept_object_still_covers_is_no_change():
    before = dog_and_cat()
    before.add(piece(BLANKET, 20, 4, Eye.ON, name="Blanket"))   # kept over Cat's 20-23
    assert CAT not in result_changes(before, narrower_collar(before)), \
        "Blanket keeps Cat's pixels 22-23 in Result, so Result doesn't change there"


def test_a_cut_on_a_hidden_base_changes_no_output():
    before = dog_and_cat()
    before.set_eye(CAT, Eye.OFF)              # Cat's cut is paused
    assert set(result_changes(before, narrower_collar(before))) == {DOG}, \
        "a paused cut changes nothing anyone sees"


def test_whole_photo_counts_as_a_base_its_cutter_changes():
    before = Document(32, 1)
    before.add(piece(COLLAR, 8, 16, name="Collar"))
    before.photo = Eye.ON
    before.add_cut(DOG_CUT, WHOLE_PHOTO, COLLAR)
    changes = result_changes(before, narrower_collar(before))
    assert list(changes) == [WHOLE_PHOTO]
    assert changes[WHOLE_PHOTO].area == 4, "Whole photo gets 8-9 and 22-23 back"


def test_only_the_rows_with_none_of_their_change_on_screen_are_off_screen():
    before = dog_and_cat()
    changes = result_changes(before, narrower_collar(before))
    assert off_screen(changes, (DOGS_HALF,)) == OffScreen((CAT,), (22, 0, 24, 1))
    assert off_screen(changes, (EVERYTHING,)) is None, "every change shows: nothing to say"


def test_a_row_with_part_of_its_change_on_screen_is_seen():
    before = dog_and_cat()
    changes = result_changes(before, narrower_collar(before))
    assert off_screen(changes, ((0, 0, 23, 1),)) is None, "Cat's pixel 22 shows, so Cat is seen"


def test_with_no_view_showing_any_pixel_every_change_is_off_screen():
    before = dog_and_cat()
    changes = result_changes(before, narrower_collar(before))
    assert off_screen(changes, ()) == OffScreen((DOG, CAT), (8, 0, 24, 1))
