"""Rename patterns: only bare tokens, and every expanded name stays a file name.

Publishing: a finished result takes a free name and never replaces a file.
"""

import enum
import os
import sys

import pytest

import batchnames


class Disk(enum.Enum):
    HARD_LINKS = "hard links"  # NTFS, ext4 and the like
    NO_HARD_LINKS = "no hard links"  # FAT, exFAT, some network shares


@pytest.fixture(params=list(Disk), ids=[d.name.lower() for d in Disk])
def disk(request, monkeypatch):
    """Publishing on each kind of disk; one without hard links refuses os.link."""
    if request.param is Disk.NO_HARD_LINKS:

        def no_link(src, dst):
            raise PermissionError(1, "Operation not permitted", dst)

        monkeypatch.setattr(batchnames.os, "link", no_link)
    return request.param


def test_publishing_never_replaces_a_file_that_took_the_name(tmp_path, disk):
    """A file that appeared under the name while the result rendered is kept."""
    existing = tmp_path / "cat_nobg.png"
    existing.write_bytes(b"a file that appeared meanwhile")
    part = batchnames.new_part(str(tmp_path), ".png")
    with open(part, "wb") as f:
        f.write(b"the finished result")
    published = batchnames.publish(part, str(tmp_path), "cat_nobg", ".png", set())
    assert existing.read_bytes() == b"a file that appeared meanwhile", "the existing file is kept"
    assert published.path == str(tmp_path / "cat_nobg (2).png"), "the result takes the next number"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cat_nobg (2).png", "cat_nobg.png"], (
        "the unfinished part file is gone"
    )


@pytest.mark.skipif(
    sys.platform != "win32", reason="Windows' rename never replaces a file; POSIX's rename does"
)
def test_without_hard_links_a_file_written_just_before_the_move_is_kept(tmp_path, monkeypatch):
    """On exFAT, a sync client could write the name between the claim and the
    move, and the result then replaced that file."""

    def no_link(src, dst):
        raise PermissionError(1, "Operation not permitted", dst)

    monkeypatch.setattr(batchnames.os, "link", no_link)
    target = tmp_path / "cat_nobg.png"
    synced = []

    def client_writes_first(real):
        """os.replace or os.rename, with a sync client writing the name just before."""

        def move(src, dst):
            if os.path.abspath(dst) == str(target) and not synced:
                synced.append(dst)
                target.write_bytes(b"a photo the sync client wrote")
            return real(src, dst)

        return move

    monkeypatch.setattr(batchnames.os, "replace", client_writes_first(os.replace))
    monkeypatch.setattr(batchnames.os, "rename", client_writes_first(os.rename))
    part = batchnames.new_part(str(tmp_path), ".png")
    with open(part, "wb") as f:
        f.write(b"the finished result")
    published = batchnames.publish(part, str(tmp_path), "cat_nobg", ".png", set())
    assert target.read_bytes() == b"a photo the sync client wrote", "the synced file is kept"
    assert published.path == str(tmp_path / "cat_nobg (2).png"), "the result takes the next number"


@pytest.mark.parametrize(
    "existing, sources",
    [
        # An empty folder: the plain name.
        ([], []),
        # A file has the name: the next number.
        (["cat_nobg.webp"], []),
        # A source of the batch has it (input folder = output folder): skipped too.
        ([], ["cat_nobg.webp"]),
        # Two numbers gone: the third.
        (["cat_nobg.webp", "cat_nobg (2).webp"], []),
    ],
    ids=["free", "file-there", "a-source", "two-taken"],
)
def test_the_name_shown_before_a_run_is_the_one_the_result_gets(tmp_path, existing, sources):
    """The Batch page shows `cat.jpg -> cat_nobg (2).webp` ahead of a run."""
    for name in existing:
        (tmp_path / name).write_bytes(b"")
    taken = batchnames.taken_by([str(tmp_path / s) for s in sources])
    shown = batchnames.first_free(str(tmp_path), "cat_nobg", ".webp", set(taken))
    part = batchnames.new_part(str(tmp_path), ".webp")
    assert batchnames.publish(part, str(tmp_path), "cat_nobg", ".webp", taken) == shown, (
        "the example and the run follow the same rule"
    )


# The longest file name NTFS and ext4 take, the disks the tests run on.
NAME_MAX = 255


@pytest.mark.parametrize(
    "stem, existing, want, change",
    [
        # 251 + ".png" is 255: at the limit, and kept whole.
        ("a" * 251, [], "a" * 251 + ".png", batchnames.Change.NONE),
        # Past the limit: the stem is cut until the name fits.
        ("a" * 260, [], "a" * 251 + ".png", batchnames.Change.SHORTENED),
        # At the limit and taken: " (2)" pushed it past, so it's cut to make room.
        (
            "a" * 251,
            ["a" * 251 + ".png"],
            "a" * 247 + " (2).png",
            batchnames.Change.NUMBERED | batchnames.Change.SHORTENED,
        ),
    ],
    ids=["at-the-limit", "past-the-limit", "numbered-past-the-limit"],
)
def test_a_long_name_is_cut_to_fit_and_the_preview_names_it_as_the_run_does(
    tmp_path, stem, existing, want, change
):
    """A 251-character name plus " (2)" failed with errno 22, as names past the limit did."""
    for name in existing:
        (tmp_path / name).write_bytes(b"an earlier result")
    shown = batchnames.first_free(str(tmp_path), stem, ".png", set())
    part = batchnames.new_part(str(tmp_path), ".png")
    published = batchnames.publish(part, str(tmp_path), stem, ".png", set())
    assert published == shown, "the example and the run give the same name"
    assert published == batchnames.Name(str(tmp_path / want), change), (
        "the name fits the file system's %d, and says how it changed" % NAME_MAX
    )
    assert os.path.getsize(published.path) == 0, "the part file took the name"


# Each stem is "ab" and then `end`; the room is what "ab" + `room_for` + ".png"
# takes, which ends inside the last character a reader sees.
@pytest.mark.parametrize(
    "end, room_for, kept",
    [
        # e and a combining acute accent: é, decomposed.
        ("é", "e", ""),
        # Thumbs up with a skin tone.
        ("\U0001f44d\U0001f3fd", "\U0001f44d", ""),
        # Woman, zero width joiner, laptop: one emoji, "woman technologist".
        ("\U0001f469‍\U0001f4bb", "\U0001f469‍", ""),
        # Brazil's flag: two regional indicator letters, B and R.
        ("\U0001f1e7\U0001f1f7", "\U0001f1e7", ""),
        # Brazil's and France's flags: the first stays whole, the second goes.
        (
            "\U0001f1e7\U0001f1f7\U0001f1eb\U0001f1f7",
            "\U0001f1e7\U0001f1f7\U0001f1eb",
            "\U0001f1e7\U0001f1f7",
        ),
        # A Korean syllable as its jamo: initial g, then the vowel a.
        ("가", "ᄀ", ""),
        # The odd one out: one code point, past the BMP, so two UTF-16 units (a
        # surrogate pair) or 4 UTF-8 bytes. The room holds one unit or byte.
        ("\U0001f600", "x", ""),
    ],
    ids=["accent", "skin-tone", "zwj", "flag", "second-flag", "jamo", "surrogate-pair"],
)
def test_a_name_is_never_cut_inside_a_character(end, room_for, kept):
    """Cutting a code point at a time left a bare letter, half an emoji or half a flag."""
    room = batchnames.name_length("ab" + room_for + ".png")
    assert batchnames.fit("ab" + end, ".png", room) == "ab" + kept, (
        "the cut falls before the character it would have split"
    )


def test_a_cut_keeps_as_much_of_the_name_as_fits():
    room = batchnames.name_length("abcd.png")
    assert batchnames.fit("abcdef", ".png", room) == "abcd", "only what doesn't fit is cut"


@pytest.mark.parametrize(
    "pattern",
    [
        # "{n:c}" expands item 47 to "/", which os.path.join takes as the root.
        "{n:c}outside",
        # A nested field raised KeyError, not BatchPatternError, from the UI callback.
        "{name:{missing}}",
        # A zero-padded number reads well, but is still a format spec.
        "{n:03}",
    ],
    ids=["char-format", "nested-field", "padding"],
)
def test_anything_but_a_bare_token_is_refused_as_a_pattern_error(pattern):
    with pytest.raises(batchnames.BatchPatternError):
        batchnames.check_pattern(pattern)


@pytest.mark.parametrize(
    "source",
    [
        # The parent folder's name: the check that runs before anything is joined.
        "..",
        # Nothing left to call the file.
        "",
    ],
    ids=["parent-folder", "empty"],
)
def test_an_expanded_name_that_is_no_plain_file_name_is_refused(source):
    with pytest.raises(batchnames.BatchPatternError):
        batchnames.stem_for("{name}", source, 1)


def test_a_bare_token_pattern_names_files():
    assert batchnames.stem_for("{name}_{n}", "/photos/cat.jpg", 7) == "cat_7", (
        "the supported tokens still fill in"
    )
