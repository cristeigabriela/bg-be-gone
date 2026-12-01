"""Toasts for changes that land off screen, driven as the page drives the binding.

A step whose change no view shows toasts once, with Show; one the user can
see says nothing, and a step with a toast of its own isn't said twice.
"""
from __future__ import annotations

from segbinding import bind, click, find_at, found, painting_out, record
from segment_binding import ApplyAnswer, OffScreenNotice
from segment_document import Document, Eye
from segscene import CAT, COLLAR, DOG, DOGS_HALF, EVERYTHING, dog_and_cat, piece

# A pixel of Collar over Cat: painting it out gives it back to Cat.
ON_CAT = 22


class Page:
    """What the page hears from the binding: its toasts and its off-screen toasts."""

    def __init__(self) -> None:
        self.toasts: list[str] = []
        self.off_screen: list[OffScreenNotice] = []

    def hooks(self) -> dict:
        return {"on_toast": lambda text, undo: self.toasts.append(text),
                "on_off_screen": self.off_screen.append}


def a_find_landing(tmp_path, shown: tuple) -> tuple:
    """A find on empty space at 26, kept; it lands over 20-31 with the views showing ``shown``."""
    page = Page()
    document = Document(32, 1)
    document.add(piece(DOG, 0, 12, Eye.ON, name="Dog"))
    binding, work = bind(document, **page.hooks())
    find_at(binding, 26)
    binding.on_screen = lambda: shown            # the view moved while the find was out
    (rid, _), = work.finds
    found(binding, rid, record(tmp_path, "cat", 20, 12))
    return binding, page


def test_a_find_that_lands_off_screen_toasts_with_where_to_show(tmp_path):
    binding, page = a_find_landing(tmp_path, (DOGS_HALF,))
    (notice,) = page.off_screen
    new = binding.document.order[-1]
    assert notice == OffScreenNotice(f"{binding.document.rows[new].name} changed off screen",
                                     (20, 0, 32, 1))


def test_a_find_that_lands_on_screen_says_nothing(tmp_path):
    _, page = a_find_landing(tmp_path, (EVERYTHING,))
    assert page.off_screen == []


def test_a_click_that_changes_what_shows_says_nothing():
    page = Page()
    binding, _ = bind(dog_and_cat(), **page.hooks())
    binding.on_screen = lambda: (DOGS_HALF,)
    click(binding, 2)                            # un-keeps Dog, on screen
    assert binding.document.eye(DOG) is Eye.OFF and page.off_screen == []


def test_a_row_eye_for_an_object_off_screen_toasts():
    page = Page()
    binding, _ = bind(dog_and_cat(), **page.hooks())
    binding.on_screen = lambda: (DOGS_HALF,)
    binding.set_eye(CAT, Eye.OFF)
    assert [notice.text for notice in page.off_screen] == ["Cat changed off screen"]


def test_a_bulk_step_off_screen_toasts_once():
    page = Page()
    binding, _ = bind(dog_and_cat(), **page.hooks())
    binding.on_screen = lambda: (DOGS_HALF,)
    binding.keep_none()
    assert page.toasts == ["Kept none · 2 objects off"]
    assert page.off_screen == [], "its own toast says it already"


def test_an_apply_asked_about_first_says_nothing_after():
    page = Page()
    binding = painting_out(dog_and_cat(), COLLAR, ON_CAT, (DOGS_HALF,), **page.hooks())
    binding.apply_edit()
    binding.answer_apply(ApplyAnswer.APPLY)
    assert binding.editing is None and page.off_screen == [], "it asked already"
