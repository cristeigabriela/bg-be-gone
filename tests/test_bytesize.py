"""Sizes as text (bytesize.py): the one way every part of the window says a size."""

import pytest

from bytesize import size_text


@pytest.mark.parametrize(
    "n_bytes, expected",
    [
        # Nothing yet, as a download starts.
        (0, "0.0 MB"),
        # Under 10 MB keeps a decimal, so a small file's sizes still differ.
        (4_574_861, "4.4 MB"),
        # From 10 MB on, whole MB.
        (44_173_029, "42 MB"),
        # BiRefNet's ONNX export, as the model rows say it.
        (972_666_916, "928 MB"),
        # 1.02 GB in 10^9 bytes, but under 2^30.
        (1_024_331_469, "977 MB"),
        # From 2^30 on, GB with a decimal.
        (1_200_000_000, "1.1 GB"),
    ],
    ids=["empty", "tiny", "small", "large", "just under a gibibyte", "over a gibibyte"],
)
def test_sizes_count_2_to_the_20_bytes_to_a_mb(n_bytes, expected):
    assert size_text(n_bytes) == expected, "binary units, labeled as Windows Explorer labels them"
