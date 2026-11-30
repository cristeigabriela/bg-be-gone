"""What a batch writes each image as: the Format row's choice, decided per file.

Standard library only: the worker decides each file's format with it, and
the frontend names the run's first result and counts what changes, by the
same rules.

Original, the default, writes each still in its source's own format. It
gives way to PNG, lossless and read everywhere, only when that format can't
hold the result:

* a transparent result (Remove) in a format without an alpha channel: JPEG,
  BMP, and GIF, whose pixels are clear or opaque, so soft edges go jagged
* a format bg-be-gone reads but doesn't write: HEIF

An animation always keeps its own format, whatever the row says.
"""

from __future__ import annotations

import enum
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import formats
from formats import Alpha, ImageFormat, Transparency


class BatchFormat(enum.Enum):
    """The Format row's choice for stills; its value is the key a batch
    request and the settings file name it by."""

    ORIGINAL = "original"  # each image's own format, when it can hold the result
    PNG = "png"
    WEBP = "webp"
    JPEG = "jpeg"


# The one format each fixed choice writes every still in.
_FIXED = {
    BatchFormat.PNG: formats.PNG,
    BatchFormat.WEBP: formats.WEBP,
    BatchFormat.JPEG: formats.JPEG,
}
# What Original writes a still as when its own format won't do.
FALLBACK = formats.PNG


# The settings file's keys for the choice, and for the marker saying it was
# saved with Original on offer.
FORMAT_KEY = "batch_format"
MIGRATED_KEY = "batch_format_migrated"


def restored_choice(setting: Callable[[str], object]) -> BatchFormat:
    """The Format row's choice from the settings file, read with `setting(key)`.

    A choice saved before Original existed was most often the old default,
    PNG, saved on every launch. Without the marker it becomes Original, once:
    format_settings writes the marker with the next save, so a later pick,
    PNG included, is kept.
    """
    if setting(MIGRATED_KEY) is not True:
        return BatchFormat.ORIGINAL
    stored = setting(FORMAT_KEY)
    return next((c for c in BatchFormat if c.value == stored), BatchFormat.ORIGINAL)


def format_settings(choice: BatchFormat) -> dict[str, object]:
    """What the settings file remembers of `choice`, marker included."""
    return {FORMAT_KEY: choice.value, MIGRATED_KEY: True}


def label(choice: BatchFormat) -> str:
    """The choice's name on the Format row."""
    return "Original" if choice is BatchFormat.ORIGINAL else _FIXED[choice].name


def written_choice(choice: BatchFormat, alpha: Alpha) -> BatchFormat:
    """What a run writes with `choice` picked: JPEG gives way to PNG while
    the result is transparent. Original decides each file for itself."""
    if choice is BatchFormat.JPEG and alpha is Alpha.TRANSPARENT:
        return BatchFormat.PNG
    return choice


class Reason(enum.Enum):
    """Why a result is written in the format it is."""

    OWN = "own"  # its source's own format
    PICKED = "picked"  # the one format picked for every still
    NO_TRANSPARENCY = "no_transparency"  # PNG: its own can't keep the transparency
    NOT_WRITABLE = "not_writable"  # PNG: bg-be-gone doesn't write its own


@dataclass(frozen=True)
class Target:
    """What a batch writes one source as, and why."""

    format: ImageFormat
    suffix: str  # the result's, with the dot
    reason: Reason
    source: ImageFormat | None  # what the source's name says it is

    @property
    def note(self) -> str | None:
        """A few words on why the result isn't in its source's format, for
        the name preview: "JPEG has no transparency". None when it is."""
        source = self.source
        # still_target makes an unknown source NOT_WRITABLE, so this one has a source.
        if self.reason is Reason.NO_TRANSPARENCY and source is not None:
            if source.transparency is Transparency.ON_OFF:
                return "%s can't keep soft edges" % source.name
            return "%s has no transparency" % source.name
        if self.reason is Reason.NOT_WRITABLE:
            return "bg-be-gone can't write %s" % _name(self.source)
        return None


def _name(source: ImageFormat | None) -> str:
    return "this format" if source is None else source.name


def still_target(
    path: str,
    choice: BatchFormat,
    alpha: Alpha,
    writable: Iterable[ImageFormat] = formats.STILL_WRITE_FORMATS,
) -> Target:
    """What a still at `path` is written as, by its name alone.

    `writable` is what this install can encode: the worker narrows the
    default to what its Pillow really has.
    """
    source = formats.format_of(path)
    if choice is not BatchFormat.ORIGINAL:
        fixed = _FIXED[choice]
        return Target(fixed, fixed.suffix, Reason.PICKED, source)
    if source not in tuple(writable):
        return Target(FALLBACK, FALLBACK.suffix, Reason.NOT_WRITABLE, source)
    if alpha is Alpha.TRANSPARENT and source.transparency is not Transparency.ALPHA:
        return Target(FALLBACK, FALLBACK.suffix, Reason.NO_TRANSPARENCY, source)
    return Target(source, formats.result_suffix(path, source), Reason.OWN, source)


def batch_target(path: str, choice: BatchFormat, alpha: Alpha) -> Target:
    """What the file at `path` is written as: an animation, read by its
    structure, keeps its own format; a still goes by still_target."""
    animated = formats.animated_format(path)
    if animated is None:
        return still_target(path, choice, alpha)
    return Target(
        animated, formats.result_suffix(path, animated), Reason.OWN, formats.format_of(path)
    )


def changes_note(changed: Iterable[tuple[ImageFormat | None, Reason]]) -> str:
    """Which results give way to PNG, and why, from each one's (source
    format, reason): "PNG for 3 JPEGs and 1 BMP, to keep the transparency."
    Results in their own or the picked format aren't counted; "" when none
    gave way."""
    counts = Counter(
        (source, reason)
        for source, reason in changed
        if reason in (Reason.NO_TRANSPARENCY, Reason.NOT_WRITABLE)
    )
    sentences = []
    for reason in (Reason.NO_TRANSPARENCY, Reason.NOT_WRITABLE):
        here = [(source, n) for (source, r), n in counts.items() if r is reason]
        if not here:
            continue
        here.sort(key=lambda item: _order(item[0]))
        listed = _join(
            ["%d %s%s" % (n, _name(source), "" if n == 1 else "s") for source, n in here]
        )
        if reason is Reason.NO_TRANSPARENCY:
            sentences.append("%s for %s, to keep the transparency." % (FALLBACK.name, listed))
        else:
            names = _join([_name(source) for source, _ in here], "or")
            sentences.append(
                "%s for %s: bg-be-gone can't write %s." % (FALLBACK.name, listed, names)
            )
    return " ".join(sentences)


def _order(source: ImageFormat | None) -> int:
    """READ_FORMATS's order, so a note lists formats the same way each time."""
    return (
        formats.READ_FORMATS.index(source)
        if source in formats.READ_FORMATS
        else len(formats.READ_FORMATS)
    )


def _join(words: list[str], last: str = "and") -> str:
    """ "a", "a and b", "a, b and c"."""
    if len(words) == 1:
        return words[0]
    return "%s %s %s" % (", ".join(words[:-1]), last, words[-1])
