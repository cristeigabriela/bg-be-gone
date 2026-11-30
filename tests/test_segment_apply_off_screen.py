"""Apply's question about changes nobody can see, driven as the page drives the binding.

Editing a cutter applies at once, unless an object it cuts changes where no
view shows: then Apply asks first, naming that object.
"""
from __future__ import annotations

from segbinding import painting_out
from segment_binding import ApplyAnswer, AskApply
from segment_document import Eye
from segment_history import Outcome
from segscene import CAT, COLLAR, DOGS_HALF, EVERYTHING, dog_and_cat

# Collar's pixels over each base: painting one out gives that base the pixel back.
ON_DOG, ON_CAT = 9, 22


def test_apply_asks_first_when_a_base_changes_off_screen():
    asked: list[AskApply] = []
    binding = painting_out(dog_and_cat(), COLLAR, ON_CAT, (DOGS_HALF,), on_ask_apply=asked.append)
    assert binding.apply_edit() is Outcome.IGNORED, "Cat's change is off screen: ask, don't apply"
    (question,) = asked
    assert question.off_screen.rows == (CAT,), "it names only the object that changes unseen"
    assert question.heading == "Editing Collar also changes Cat"
    assert binding.editing is not None and binding.session.history.slots == []
    assert binding.answer_apply(ApplyAnswer.APPLY) is Outcome.APPLIED
    assert not binding.document.hard(COLLAR).covers(ON_CAT, 0)


def test_apply_is_at_once_when_the_change_is_on_screen():
    asked: list[AskApply] = []
    binding = painting_out(dog_and_cat(), COLLAR, ON_DOG, (DOGS_HALF,), on_ask_apply=asked.append)
    assert binding.apply_edit() is Outcome.APPLIED
    assert asked == [], "Dog's change shows: nothing to ask"


def test_a_paused_cut_on_a_hidden_base_never_asks():
    asked: list[AskApply] = []
    document = dog_and_cat()
    document.set_eye(CAT, Eye.OFF)
    binding = painting_out(document, COLLAR, ON_CAT, (DOGS_HALF,), on_ask_apply=asked.append)
    assert binding.apply_edit() is Outcome.APPLIED, "a paused cut changes no output"
    assert asked == []


def test_show_keeps_editing_and_enter_then_applies_once_it_shows():
    asked: list[AskApply] = []
    binding = painting_out(dog_and_cat(), COLLAR, ON_CAT, (DOGS_HALF,), on_ask_apply=asked.append)
    binding.apply_edit()
    assert binding.answer_apply(ApplyAnswer.SHOW) is Outcome.IGNORED
    assert binding.editing is not None and binding.asking is None
    binding.on_screen = lambda: (EVERYTHING,)    # Show brought Cat's change into view
    assert binding.apply_edit() is Outcome.APPLIED
    assert len(asked) == 1, "seen now: Enter applies without asking again"


def test_keep_editing_asks_again_on_the_next_enter():
    asked: list[AskApply] = []
    binding = painting_out(dog_and_cat(), COLLAR, ON_CAT, (DOGS_HALF,), on_ask_apply=asked.append)
    binding.apply_edit()
    binding.answer_apply(ApplyAnswer.STAY)
    assert binding.editing is not None
    binding.apply_edit()
    assert len(asked) == 2, "the change is still off screen"
