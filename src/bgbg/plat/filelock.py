"""What taking an OS file lock gave: shared by both platforms' ``try_lock_file``."""

import enum


class Lock(enum.Enum):
    TAKEN = "taken"  # this handle holds it now
    HELD_ELSEWHERE = "held elsewhere"  # another handle, in this process or another, holds it
