"""The release job's check on the metainfo's notes (tools/check_release_notes.py).

Against the real files of v1.3.0 (6 entries) and v1.4.0 (all 6, plus 1.4.0).
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import check_release_notes  # noqa: E402
from check_release_notes import DroppedEntry, MissingEntry  # noqa: E402
from updates import Version  # noqa: E402

TESTDATA = Path(__file__).parent / "testdata" / "release-notes"
V130 = TESTDATA / "metainfo-v1.3.0.xml"
V140 = TESTDATA / "metainfo-v1.4.0.xml"


def run(version: str, metainfo: Path, previous: Path) -> int:
    return check_release_notes.main(
        ["--version", version, "--metainfo", str(metainfo), "--previous", str(previous)]
    )


def test_a_release_with_its_entry_and_every_past_one_passes():
    assert run("1.4.0", V140, V130) == 0, "v1.4.0 kept v1.3.0's six entries and added its own"


def test_a_release_without_its_own_entry_fails(capsys):
    assert run("1.5.0", V140, V140) == 1
    assert "no <release> entry for 1.5.0" in capsys.readouterr().out


def test_a_release_that_drops_a_past_entry_fails(capsys):
    # v1.3.0's file has its own entry, but not 1.4.0's, which the "previous" one had.
    assert run("1.3.0", V130, V140) == 1
    assert "the entry for 1.4.0" in capsys.readouterr().out


def test_every_problem_is_named():
    releases = check_release_notes.releasenotes.parse(V130.read_bytes())
    previous = check_release_notes.releasenotes.parse(V140.read_bytes())
    found = check_release_notes.problems(Version(1, 5, 0), releases, previous, "v1.4.0")
    assert found == [MissingEntry("1.5.0"), DroppedEntry("1.4.0", "v1.4.0")]


TAGS = ["v1.0.0", "v1.2.2", "v1.9.0", "v1.10.0", "v1.4.0", "stack-pre-pyright-fix", "vnext"]


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        pytest.param("1.5.0", "v1.4.0", id="the-newest-before-it"),
        # As text, "v1.9.0" sorts after "v1.10.0".
        pytest.param("1.11.0", "v1.10.0", id="compared-as-versions"),
        # The tag being released is there already when the job runs.
        pytest.param("1.4.0", "v1.2.2", id="not-its-own-tag"),
        pytest.param("1.0.0", None, id="the-first-release"),
    ],
)
def test_the_previous_release_is_the_newest_tag_before_it(version, expected):
    assert check_release_notes.previous_tag(Version.parse(version), TAGS) == expected
