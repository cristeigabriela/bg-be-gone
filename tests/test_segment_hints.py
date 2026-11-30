"""Segment's teaching: hints that retire, a first-use strip, and a toast shown once."""
from segment_hints import Hint, Teaching, Tips


def test_a_hint_retires_after_three_uses_or_eight_showings_and_is_remembered():
    teaching = Teaching()
    for _ in range(3):
        teaching.used(Hint.CTRL_CUTS)
    assert teaching.offer(Hint.CTRL_CUTS, Hint.NEW_FIND) is Hint.NEW_FIND
    for _ in range(8):
        teaching.offer(Hint.NEW_FIND)
        teaching.offer()                    # gone from the badge, then back: a new showing
    assert teaching.offer(Hint.NEW_FIND) is None
    again = Teaching.load(teaching.save())
    assert again.offer(Hint.NEW_FIND, Hint.CTRL_CUTS) is None, "remembered across launches"


def test_a_hint_held_on_screen_counts_one_showing():
    teaching = Teaching()
    for _ in range(20):
        teaching.offer(Hint.EDIT_SHAPE)
    assert teaching.counts[Hint.EDIT_SHAPE].showings == 1


def test_hide_tips_and_show_hints_again():
    teaching = Teaching()
    teaching.hide_tips()
    assert teaching.offer(Hint.EDIT_SHAPE) is None and not teaching.show_strip()
    teaching.finish_strip()
    teaching.show_again()
    assert teaching.tips is Tips.SHOWN and teaching.show_strip()
    assert teaching.offer(Hint.EDIT_SHAPE) is Hint.EDIT_SHAPE


def test_the_changed_toast_shows_once():
    teaching = Teaching()
    assert teaching.take_toast() is True
    assert Teaching.load(teaching.save()).take_toast() is False


def test_unreadable_teaching_starts_fresh():
    assert Teaching.load({"hints": "nope", "keeps": -4, "tips": 3}).save() == Teaching().save()
