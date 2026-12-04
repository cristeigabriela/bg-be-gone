"""Reading release notes out of a metainfo file (releasenotes.py)."""

from pathlib import Path

import pytest

import releasenotes
from releasenotes import Bullets, MalformedMetainfoError, Paragraph

TESTDATA = Path(__file__).parent / "testdata" / "updates"
SHIPPED = (
    Path(__file__).resolve().parents[1] / "data" / "io.github.cristeigabriela.BgBeGone.metainfo.xml"
)


def read(name: str) -> list[releasenotes.Release]:
    return releasenotes.parse((TESTDATA / name).read_bytes())


def test_every_entry_of_the_shipped_metainfo_is_read_newest_first():
    releases = releasenotes.parse(SHIPPED.read_bytes())
    versions = [release.version for release in releases]
    assert versions[-1] == "1.0.0", "the oldest entry is the first release"
    assert versions == sorted(
        versions, key=lambda v: tuple(map(int, v.split("."))), reverse=True
    ), "the file lists its entries newest first, and parse keeps that order"
    assert all(release.blocks for release in releases), "every shipped entry has a description"


def test_a_paragraph_wrapped_across_lines_reads_as_one_line():
    newest = read("metainfo-1.6.0.xml")[0]
    assert newest.blocks[0] == Paragraph("Segment remembers your objects between sessions."), (
        "the file's line breaks and indents are layout, not text"
    )


def test_a_list_keeps_its_items_and_drops_their_inline_markup():
    newest = read("metainfo-1.6.0.xml")[0]
    assert newest.blocks[1] == Bullets(
        ("Reopen an image and its objects come back", "Batch keeps every output folder you used")
    ), "an <em> inside an item is still part of its text"


def test_a_translated_paragraph_is_left_out():
    entry = next(r for r in read("metainfo-1.6.0.xml") if r.version == "1.5.0")
    assert entry.blocks == (Paragraph("bg-be-gone tells you when a new version is out."),), (
        "the app is in English: the German copy must not show beside the original"
    )


def test_an_entry_with_no_description_has_no_blocks():
    entry = next(r for r in read("metainfo-1.6.0.xml") if r.version == "1.5.1")
    assert entry.blocks == () and entry.date == "2026-12-12", (
        "a version with no notes still counts as a version, with its date"
    )


def test_a_version_with_no_notes_is_left_out_and_said_so():
    newest, empty, _preview, older, _running = read("metainfo-1.6.0.xml")
    shown = releasenotes.with_notes([newest, empty, older])
    assert [r.version for r in shown.releases] == ["1.6.0", "1.5.0"], (
        "1.5.1 has nothing to say: a bare heading reads as notes that failed to load"
    )
    assert shown.omitted is releasenotes.Omitted.SOME, "the reader learns some were left out"


def test_versions_that_all_have_notes_are_all_shown_with_nothing_said():
    releases = releasenotes.parse(SHIPPED.read_bytes())
    shown = releasenotes.with_notes(releases)
    assert shown.releases == releases
    assert shown.omitted is releasenotes.Omitted.NONE


@pytest.mark.parametrize(
    "name",
    [
        # What a captive portal serves in place of the file.
        "not-metainfo.html",
        # A <release> that doesn't say which version it is.
        "release-without-version.xml",
    ],
    ids=["not xml", "release without a version"],
)
def test_a_file_that_isnt_a_usable_metainfo_is_refused(name):
    with pytest.raises(MalformedMetainfoError):
        read(name)


def test_an_entry_reads_back_as_about_s_markup():
    newest = read("metainfo-1.6.0.xml")[0]
    assert releasenotes.markup(newest) == (
        "<p>Segment remembers your objects between sessions.</p>"
        "<ul><li>Reopen an image and its objects come back</li>"
        "<li>Batch keeps every output folder you used</li></ul>"
    ), "About shows the same paragraphs and bullets as the What's new dialog"


def test_text_that_looks_like_markup_stays_text():
    entry = releasenotes.Release("1.5.0", None, (Paragraph("Edges under 1 px <b> & more"),))
    assert releasenotes.markup(entry) == "<p>Edges under 1 px &lt;b&gt; &amp; more</p>", (
        "an entry's text must never turn into markup About would parse, or refuse"
    )
