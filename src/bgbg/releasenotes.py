"""The release notes in the app's metainfo file: one entry per version, as AppStream writes them.

Each ``<release>`` in ``data/io.github.cristeigabriela.BgBeGone.metainfo.xml``
holds a version, a date and a short description made of paragraphs and
bulleted lists. The update dialog shows the entries of every version newer
than the one running, from the new release's own metainfo; the "What's new"
dialog shows them from the copy that ships with the app.

This module reads the file, leaves out entries with no notes (`with_notes`)
for both dialogs, and gives an entry back as markup for About's "What's New".
Which versions to show is the caller's call (updates.py, whatsnew.py), and
drawing them is updatepanel.py's.

Standard library only, so it runs without GTK.
"""

from __future__ import annotations

import enum
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from xml.sax.saxutils import escape

# AppStream marks a translated paragraph with xml:lang; the app shows the untranslated text.
_LANG = "{http://www.w3.org/XML/1998/namespace}lang"
# The line that ends the notes when a version with none was left out.
NO_NOTES = "Some versions have no notes here"


class ReleaseNotesError(Exception):
    """Base for failures reading release notes."""


class MalformedMetainfoError(ReleaseNotesError):
    def __init__(self, reason: str):
        super().__init__(f"the metainfo can't be read: {reason}")
        self.reason = reason


@dataclass(frozen=True)
class Paragraph:
    """A ``<p>``: one line of text, its whitespace collapsed."""

    text: str


@dataclass(frozen=True)
class Bullets:
    """A ``<ul>`` or ``<ol>``: its items, in order."""

    items: tuple[str, ...]


Block = Paragraph | Bullets


@dataclass(frozen=True)
class Release:
    """One ``<release>`` entry: its version as written, its date, and its description."""

    version: str
    date: str | None
    blocks: tuple[Block, ...]


class Omitted(enum.Enum):
    """Whether a version with no notes was left out of what shows."""

    NONE = "none"
    SOME = "some"  # the notes end with NO_NOTES


@dataclass(frozen=True)
class Shown:
    """The entries to show, and whether any was left out."""

    releases: list[Release]
    omitted: Omitted


def with_notes(releases: list[Release]) -> Shown:
    """The entries that have notes, in order.

    An entry with no description is left out: under its heading alone, it
    reads as notes that failed to load.
    """
    kept = [release for release in releases if release.blocks]
    return Shown(kept, Omitted.SOME if len(kept) < len(releases) else Omitted.NONE)


def parse(data: bytes) -> list[Release]:
    """Every ``<release>`` in a metainfo file, in the file's order (newest first, by convention).

    A release with no description has no blocks. Paragraphs and items keep
    their text and drop inline markup (``<em>``, ``<code>``).

    Raises:
        MalformedMetainfoError: the data isn't XML, or a release has no version.
    """
    try:
        root = ElementTree.fromstring(data)
    except ElementTree.ParseError as err:
        raise MalformedMetainfoError(str(err)) from err
    releases = []
    for element in root.iterfind("releases/release"):
        version = element.get("version")
        if not version:
            raise MalformedMetainfoError("a <release> has no version")
        description = element.find("description")
        blocks = () if description is None else tuple(_blocks(description))
        releases.append(Release(version, element.get("date"), blocks))
    return releases


def markup(release: Release) -> str:
    """The entry as AppStream description markup, which ``Adw.AboutDialog`` shows as its notes.

    Paragraphs and items are escaped: they hold text, not markup.
    """
    parts = []
    for block in release.blocks:
        if isinstance(block, Paragraph):
            parts.append(f"<p>{escape(block.text)}</p>")
        else:
            items = "".join(f"<li>{escape(item)}</li>" for item in block.items)
            parts.append(f"<ul>{items}</ul>")
    return "".join(parts)


def _blocks(description: ElementTree.Element):
    for child in description:
        if child.get(_LANG) is not None:
            continue
        if child.tag == "p":
            yield Paragraph(_text(child))
        elif child.tag in ("ul", "ol"):
            items = (item for item in child.iterfind("li") if item.get(_LANG) is None)
            yield Bullets(tuple(_text(item) for item in items))


def _text(element: ElementTree.Element) -> str:
    """The element's text without its markup, line breaks and indents as single spaces."""
    return " ".join("".join(element.itertext()).split())
