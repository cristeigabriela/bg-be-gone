"""What a save writes into first, and what it tells the user after."""

import os

import pytest

import formats
import saving

TRANSPARENT = formats.save_formats(formats.Alpha.TRANSPARENT)  # PNG, WebP
FLATTENED = formats.save_formats(formats.Alpha.FLATTENED)  # PNG, WebP, JPEG


@pytest.mark.parametrize(
    "typed, choices, notice",
    [
        # The typed name was used as is: nothing to explain.
        pytest.param("cut.png", TRANSPARENT, "Saved cut.png", id="kept"),
        # No suffix typed: the default's was added, which needs no word either.
        pytest.param("cut", TRANSPARENT, "Saved cut.png", id="added"),
        # JPEG for a transparent result: the one case that names the transparency.
        pytest.param(
            "cut.jpg",
            TRANSPARENT,
            "Saved cut.png as PNG: JPEG can't keep the transparency.",
            id="jpeg-for-transparent",
        ),
        # A format bg-be-gone doesn't write, whatever the result.
        pytest.param(
            "cut.tif",
            FLATTENED,
            "Saved cut.png as PNG: this result can't be saved as TIFF.",
            id="unwritable-format",
        ),
    ],
)
def test_the_save_notice_says_why_only_when_the_typed_format_was_replaced(
    tmp_path, typed, choices, notice
):
    target = formats.save_target(str(tmp_path / typed), choices, choices[0])
    assert saving.saved_notice(target, choices) == notice, "the user learns what was saved"


def test_a_save_writes_into_an_empty_file_beside_its_target_in_its_format(tmp_path):
    """Beside it, so it's swapped in whole; in its suffix, as the worker picks the format by it."""
    target = formats.save_target(str(tmp_path / "cut.webp"), TRANSPARENT, formats.PNG)
    part = saving.part_beside(target)
    assert os.path.dirname(part) == str(tmp_path), "in the target's own folder"
    assert os.path.basename(part).startswith("."), "hidden"
    assert part.endswith(".part.webp"), "in the target's format"
    assert os.path.getsize(part) == 0, "made, and empty, so the name is ours"


def test_two_saves_to_one_target_never_share_a_file(tmp_path):
    target = formats.save_target(str(tmp_path / "cut.png"), TRANSPARENT, formats.PNG)
    assert saving.part_beside(target) != saving.part_beside(target), "each gets its own"


def test_a_save_named_at_the_file_systems_limit_has_a_file_to_write_into(tmp_path):
    """The part was named after the target, so a 249-character name made a
    264-character part, past NTFS's and ext4's 255, and the save failed."""
    target = formats.save_target(str(tmp_path / ("a" * 251 + ".png")), TRANSPARENT, formats.PNG)
    part = saving.part_beside(target)
    os.replace(part, target.path)
    assert os.listdir(tmp_path) == ["a" * 251 + ".png"], "the save swaps in under its full name"
