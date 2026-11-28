"""A press of the pointer is a click or a drag, never both."""
import enum

import pytest

from gesture import Press


class Was(enum.Enum):
    CLICK = "click"
    DRAG = "drag"


@pytest.mark.parametrize("moves, release, was", [
    # A small wobble stays a click.
    pytest.param([(1, 1), (2, 1)], (2, 1), Was.CLICK, id="wobble"),
    # 3 px right and 3 down: 4.2 px away, so a drag, though each axis is under 4.
    pytest.param([(3, 3)], (3, 3), Was.DRAG, id="diagonal"),
    # Out past the threshold and back: still the drag it became.
    pytest.param([(10, 0), (1, 0)], (0, 0), Was.DRAG, id="out-and-back"),
    # Released diagonally without any move in between: a drag too.
    pytest.param([], (3, 3), Was.DRAG, id="release-only"),
])
def test_a_press_is_a_click_only_if_it_never_went_far(moves, release, was):
    press = Press()
    for dx, dy in moves:
        press.moved(dx, dy)
    assert (Was.CLICK if press.is_click(*release) else Was.DRAG) is was
