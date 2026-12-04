"""`--shard K/N`: each CI runner's share of the tests (tests/shard.py)."""

import pytest
from shard import Shard


@pytest.mark.parametrize(
    "tests, count",
    [
        # More tests than shards, not a multiple: the shards differ by one test.
        pytest.param(7, 3, id="uneven"),
        # Fewer tests than shards: a shard may get none, but none is lost.
        pytest.param(2, 3, id="fewer-tests-than-shards"),
        # One shard is the whole suite.
        pytest.param(5, 1, id="one-shard"),
    ],
)
def test_every_test_runs_in_exactly_one_shard(tests, count):
    shards = [Shard(index, count) for index in range(1, count + 1)]
    for position in range(tests):
        takers = [shard.index for shard in shards if shard.takes(position)]
        assert len(takers) == 1, (
            f"test {position} ran in shards {takers}: the shards together must run each test once"
        )


@pytest.mark.parametrize(
    "text",
    [
        # Counted from 1, so shard 0 doesn't exist.
        pytest.param("0/3", id="zero"),
        # Past the last shard.
        pytest.param("4/3", id="past-the-last"),
        # No count.
        pytest.param("3", id="no-count"),
        # Not numbers.
        pytest.param("a/b", id="not-numbers"),
    ],
)
def test_a_shard_that_would_keep_no_test_is_refused(text):
    # A bad --shard stops the run: 0/3 or 4/3 would keep no test, and pass.
    with pytest.raises(pytest.UsageError):
        Shard.parse(text)


def test_k_of_n_names_that_shard():
    assert Shard.parse("2/3") == Shard(2, 3), "--shard 2/3 is the second of three"
