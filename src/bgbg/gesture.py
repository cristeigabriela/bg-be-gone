"""Whether a press of the pointer was a click or a drag.

The view's click and drag handlers both ask one Press, so a gesture is one
or the other, never both: a box drawn, or a point added.
"""
import math

# A press that moves less than this far from where it began, in screen px, is
# a click; one that goes further is a drag.
CLICK_SLOP_PX = 4.0


class Press:
    """One press of the pointer, from press to release.

    It becomes a drag once the pointer has gone CLICK_SLOP_PX from where it
    began, and stays one: coming back before the release doesn't make it a
    click.
    """

    def __init__(self):
        self.dragged = False

    def moved(self, dx, dy):
        """The pointer is (dx, dy) from the press; True once this press is a drag."""
        if math.hypot(dx, dy) >= CLICK_SLOP_PX:
            self.dragged = True
        return self.dragged

    def is_click(self, dx, dy):
        """Released (dx, dy) from the press: whether this press was a click."""
        return not self.moved(dx, dy)
