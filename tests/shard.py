"""Which tests one CI runner takes when the suite is split across several (`--shard K/N`).

CI runs the unit tests and the UI suite on a few runners at once, each with
`--shard 1/3`, `--shard 2/3` and so on. Every runner collects the same tests in
the same order, so each one keeps its own share and the shards together run
every test exactly once.
"""

from __future__ import annotations

import dataclasses

import pytest


@dataclasses.dataclass(frozen=True)
class Shard:
    """Shard `index` of `count`, counted from 1: every `count`th test, from the `index`th.

    Round robin, not one block each: a file's tests tend to cost alike (each
    test_batch test starts a worker), so dealing them out keeps the shards even.
    """

    index: int
    count: int

    @classmethod
    def parse(cls, text: str) -> Shard:
        """The shard `--shard` names, as `K/N` with K from 1 to N."""
        try:
            index, count = (int(part) for part in text.split("/"))
        except ValueError as err:
            raise pytest.UsageError(f"--shard takes K/N, like 2/3, not {text!r}") from err
        # 0/3 or 4/3 would keep no test at all, and an empty shard looks like a pass.
        if not 1 <= index <= count:
            raise pytest.UsageError(f"--shard {text}: K must be from 1 to N")
        return cls(index, count)

    def takes(self, position: int) -> bool:
        """Whether the test at `position` (from 0, in collection order) runs in this shard."""
        return position % self.count == self.index - 1
