#!/usr/bin/env python3
"""Check a release's notes before it's built: the release job (release.yml) runs this first.

The app's "What's new" dialog and About read every version's notes from the
metainfo it ships. So a release fails here when:

- **its version has no ``<release>`` entry,** and the dialog would have nothing to say;
- **an entry the previous release had is gone,** and an upgrade over it
  would skip that version's notes.

In the release job, it reads the working tree's metainfo, and the previous
``v*`` tag's through git:

    python3 tools/check_release_notes.py --version 1.5.0

Its tests give both files instead (``--metainfo FILE --previous FILE``).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src" / "bgbg"))

import releasenotes  # noqa: E402
from releasenotes import Release  # noqa: E402
from updates import BadVersionError, Version  # noqa: E402

METAINFO = "data/io.github.cristeigabriela.BgBeGone.metainfo.xml"


class ReleaseNotesCheckError(Exception):
    """Base for failures reading what the check compares."""


class GitError(ReleaseNotesCheckError):
    def __init__(self, command: list[str], reason: str):
        super().__init__(f"{' '.join(command)} failed: {reason}")
        self.command = command
        self.reason = reason


@dataclass(frozen=True)
class MissingEntry:
    """The release's own version has no entry."""

    version: str

    def __str__(self) -> str:
        return f"the metainfo has no <release> entry for {self.version}"


@dataclass(frozen=True)
class DroppedEntry:
    """An entry the previous release had is gone."""

    version: str
    previous_tag: str

    def __str__(self) -> str:
        return f"the entry for {self.version}, which {self.previous_tag} had, is gone"


Problem = MissingEntry | DroppedEntry


def problems(
    version: Version, current: list[Release], previous: list[Release], previous_tag: str
) -> list[Problem]:
    """What's wrong with ``current``, the metainfo of release ``version``; empty when it's fine.

    Args:
        previous: the previous release's entries; empty for the first release.
    """
    have = {release.version for release in current}
    found: list[Problem] = []
    if str(version) not in have:
        found.append(MissingEntry(str(version)))
    found += [
        DroppedEntry(release.version, previous_tag)
        for release in previous
        if release.version not in have
    ]
    return found


def previous_tag(version: Version, tags: list[str]) -> str | None:
    """The newest ``vX.Y.Z`` tag before ``version``; None for the first release.

    Compared as versions, so v1.10.0 comes after v1.9.0. Other tags are ignored.
    """
    earlier = []
    for tag in tags:
        if not tag.startswith("v"):
            continue
        try:
            tagged = Version.parse(tag)
        except BadVersionError:
            continue
        if tagged < version:
            earlier.append((tagged, tag))
    return max(earlier)[1] if earlier else None


def _git(*args: str) -> str:
    command = ["git", "-C", str(REPO), *args]
    try:
        done = subprocess.run(command, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as err:
        reason = getattr(err, "stderr", None) or str(err)
        raise GitError(command, reason.strip()) from err
    return done.stdout


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check a release's notes in the metainfo before it's built."
    )
    parser.add_argument("--version", required=True, help="the release's version, e.g. 1.5.0")
    parser.add_argument(
        "--metainfo", type=Path, default=REPO / METAINFO, help="its metainfo (default: the tree's)"
    )
    parser.add_argument(
        "--previous", type=Path, help="the previous release's metainfo (default: from git)"
    )
    args = parser.parse_args(argv)
    version = Version.parse(args.version)
    current = releasenotes.parse(args.metainfo.read_bytes())
    if args.previous is not None:
        tag = args.previous.name
        previous = releasenotes.parse(args.previous.read_bytes())
    else:
        tag = previous_tag(version, _git("tag", "--list", "v*").split())
        previous = (
            [] if tag is None else releasenotes.parse(_git("show", f"{tag}:{METAINFO}").encode())
        )
    found = problems(version, current, previous, tag or "no earlier release")
    for problem in found:
        print(f"::error::{problem}")
    if not found:
        print(f"{version}'s notes are in the metainfo, with every entry {tag or 'before'} had.")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
