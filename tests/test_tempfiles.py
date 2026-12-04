"""The window's temp files go even when a process still has one open, and a delete never raises.

On Windows a file open without FILE_SHARE_DELETE can't be deleted (WinError 32), and
Python's open() never shares it: Segment's Refine edge once died deleting a render the
worker was still writing.
"""

from __future__ import annotations

import sys

import pytest

import tempfiles


@pytest.fixture(autouse=True)
def nothing_waits():
    """Each test starts and ends with no file waiting, so none leaks into the next."""
    assert tempfiles.waiting() == frozenset()
    yield
    assert tempfiles.waiting() == frozenset(), "every file a test held open goes before it ends"


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses to delete an open file")
def test_a_file_in_use_waits_and_goes_at_the_next_remove(tmp_path):
    render = tmp_path / "result-3-f257a548.png"
    other = tmp_path / "result-4-5c971420.png"
    other.write_bytes(b"done")
    with render.open("xb") as writing:  # as the worker's _write_new opens it
        tempfiles.remove(render)
        assert render.exists(), "Windows can't delete it while it's open"
        assert tempfiles.waiting() == {str(render)}, "it waits for whatever holds it"
        writing.write(b"png")
    tempfiles.remove(other)
    assert not render.exists(), "let go of, it goes at the next remove"
    assert not other.exists()


def test_a_file_already_gone_is_no_error_and_nothing_waits(tmp_path):
    """A canceled render the worker never started has no file: its reply's delete finds none."""
    tempfiles.remove(tmp_path / "never-written.png")
    assert tempfiles.waiting() == frozenset(), "nothing to wait for"
