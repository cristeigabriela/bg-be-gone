"""Output names for a batch run, and putting each finished result under one.

Standard library only: the worker names and publishes the outputs, and the
frontend can check a rename pattern with the same rules while it is typed.
"""

import enum
import os
import secrets
import string
import sys
import unicodedata
from typing import NamedTuple

# The tokens a rename pattern may use, and what each one is.
TOKENS = {
    "name": "the source file's name, without its extension",
    "n": "the file's number in the batch, from 1",
}
# Characters Windows refuses in a file name, refused everywhere so a pattern
# that works on one system works on the other.
_BAD_CHARS = '<>:"/\\|?*'
# What a name may not be, whatever made it: these would leave the output folder.
_SEPARATORS = {"/", "\\", os.sep}
_NOT_FILE_NAMES = {"", ".", ".."}


class BatchPatternError(ValueError):
    """A rename pattern that can't name files.

    `user_message` is the sentence the window shows.
    """

    def __init__(self, pattern, reason, user_message):
        super().__init__(f"bad rename pattern {pattern!r}: {reason}")
        self.pattern = pattern
        self.reason = reason
        self.user_message = user_message


def _check_tokens(pattern):
    """Only bare {name} and {n}: a format spec, a conversion or a nested field
    could make one file's name leave the folder ("{n:c}" makes item 47 "/")."""
    try:
        parsed = list(string.Formatter().parse(pattern))
    except ValueError as err:
        raise BatchPatternError(
            pattern, str(err), "The rename pattern has a { or } without its pair."
        ) from err
    for _, field, spec, conversion in parsed:
        if field is None:
            continue
        if field not in TOKENS:
            raise BatchPatternError(
                pattern,
                f"unknown token {{{field}}}",
                "The rename pattern uses {%s}, which isn't a token. Use {name} or {n}." % field,
            )
        if spec or conversion:
            raise BatchPatternError(
                pattern,
                f"{{{field}}} has a format spec or conversion",
                "The rename pattern can only use {name} and {n}, with nothing else in the braces.",
            )


def stem_for(pattern, source, n):
    """The output name (without extension) `pattern` gives `source`, the n-th file.

    Raises:
        BatchPatternError: the pattern uses more than bare tokens, or the name
            it gives isn't a plain file name (empty, "..", or with a separator).
    """
    _check_tokens(pattern)
    name = os.path.splitext(os.path.basename(source))[0]
    stem = pattern.format(name=name, n=n)
    if stem.strip() in _NOT_FILE_NAMES or set(stem) & _SEPARATORS:
        raise BatchPatternError(
            pattern,
            f"{stem!r} is not a file name",
            "The rename pattern gives %r, which can't be a file name." % stem,
        )
    return stem


def check_pattern(pattern):
    """Raise BatchPatternError if `pattern` can't name files.

    On top of stem_for's checks, the pattern's own text may not hold a folder
    separator or a character Windows refuses: outputs stay in the output folder.
    A source's own name is not checked here, since it is already a valid name.
    """
    _check_tokens(pattern)
    bad = sorted(set(pattern.format(name="example", n=1)) & set(_BAD_CHARS))
    if bad:
        raise BatchPatternError(
            pattern,
            f"name has {''.join(bad)}",
            "File names can't contain %s, so the rename pattern can't either." % " ".join(bad),
        )
    stem_for(pattern, "example.png", 1)


def _path_key(path):
    """A path as a case-insensitive disk compares it.

    Lowercased on every system: Windows and macOS disks ignore case, so two
    names that differ only in case must never be handed out as two outputs.
    """
    return os.path.normcase(os.path.abspath(path)).casefold()


# What every part file's name starts with: hidden, and plainly bg-be-gone's.
PART_PREFIX = ".bg-be-gone-"


def new_part(folder: str, suffix: str) -> str:
    """A new, empty, hidden file in `folder` for one result to be written into.

    It is the caller's own: nothing else has its name, so writing it, or
    deleting it after a failure, can't touch anyone's file. The caller then
    gives it its real name. Its own name is short and never holds the
    result's, so a result named up to the file system's limit still fits.

    It ends in `suffix` (".png", ".webp", ".jpg"), since the worker picks the
    format to write from the name. Created like any file (mode 0666 less the
    umask), since it becomes the result.
    """
    while True:
        part = os.path.join(folder, "%s%s.part%s" % (PART_PREFIX, secrets.token_hex(8), suffix))
        try:
            os.close(os.open(part, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666))
            return part
        except FileExistsError:
            continue


class Change(enum.Flag):
    """How a result's name differs from the plain ``stem + suffix``."""

    NONE = 0
    NUMBERED = enum.auto()  # "cat_nobg (2).png": the plain name was taken
    SHORTENED = enum.auto()  # the stem was cut to fit the file system's longest name


class Name(NamedTuple):
    """Where a result goes, and how its name differs from the plain one."""

    path: str
    change: Change


def _candidates(outdir, stem, suffix):
    """The names a result may take, in order: ``stem.png``, ``stem (2).png``...

    Each is cut to the longest name the output folder's file system takes,
    so a long stem still gets its number.
    """
    longest = _longest_name(outdir)
    n = 1
    while True:
        tail = suffix if n == 1 else " (%d)%s" % (n, suffix)
        kept = fit(stem, tail, longest)
        change = Change.NONE if n == 1 else Change.NUMBERED
        if kept != stem:
            change |= Change.SHORTENED
        yield Name(os.path.join(outdir, kept + tail), change)
        n += 1


def publish(part, outdir, stem, suffix, taken) -> Name:
    """Give the finished `part` the first free name, ``stem.png``, ``stem (2).png``,
    ``stem (3).png``... (in `suffix`), and return it.

    A name is taken only by an operation that fails when the name exists, so
    a file that appears at any moment, even while its result was rendered, is
    never written over. A name in `taken` (the batch's sources and earlier
    outputs, as _path_key keys) is skipped too. The published path is added
    to `taken`; `part` is gone afterwards.
    """
    for name in _candidates(outdir, stem, suffix):
        if _path_key(name.path) in taken:
            continue
        try:
            _move_no_replace(part, name.path)
        except FileExistsError:
            continue
        taken.add(_path_key(name.path))
        return name
    raise AssertionError("_candidates never runs out of names")


def first_free(outdir, stem, suffix, taken) -> Name:
    """The name publish() would give a result if it ran now; it claims nothing.

    For showing a run's names ahead of it: a file that appears before the
    result is written still moves it to the next number.
    """
    for name in _candidates(outdir, stem, suffix):
        if _path_key(name.path) not in taken and not os.path.lexists(name.path):
            return name
    raise AssertionError("_candidates never runs out of names")


def fit(stem: str, tail: str, longest: int | None) -> str:
    """`stem`, cut short so that ``stem + tail`` is at most `longest` long, as
    name_length measures it; whole when it fits, or when `longest` is None.

    It is cut only between characters as a reader sees them, never inside
    one: an accent stays on its letter, an emoji keeps its skin tone and the
    emoji it's joined to, and a flag keeps both its letters. A str holds code
    points, so a UTF-16 surrogate pair is never split either. When not even
    one character fits, `stem` comes back whole, for the file system to refuse.
    """
    if longest is None or name_length(stem + tail) <= longest:
        return stem
    for end in range(len(stem) - 1, 0, -1):
        if _between_characters(stem, end) and name_length(stem[:end] + tail) <= longest:
            return stem[:end]
    return stem


_ZERO_WIDTH_JOINER = unicodedata.lookup("ZERO WIDTH JOINER")
# Code points that are part of the character before them, by their name's start.
_JOINING_NAMES = (
    "EMOJI MODIFIER",  # a skin tone, on the emoji before it
    "HANGUL JUNGSEONG",  # a Korean syllable's vowel, decomposed
    "HANGUL JONGSEONG",  # ... and its final consonant
)
_REGIONAL_INDICATOR = "REGIONAL INDICATOR SYMBOL LETTER"


def _between_characters(text: str, i: int) -> bool:
    """Whether a cut before ``text[i]`` falls between two characters as a reader sees them."""
    here, before = text[i], text[i - 1]
    if unicodedata.category(here) in ("Mn", "Mc", "Me"):  # a combining mark
        return False
    if _ZERO_WIDTH_JOINER in (here, before):
        return False
    if unicodedata.name(here, "").startswith(_JOINING_NAMES):
        return False
    if _is_regional_indicator(here) and _is_regional_indicator(before):
        # Flags are pairs of these: a cut after an odd run of them splits one.
        run = 0
        while run < i and _is_regional_indicator(text[i - 1 - run]):
            run += 1
        return run % 2 == 0
    return True


def _is_regional_indicator(ch: str) -> bool:
    return unicodedata.name(ch, "").startswith(_REGIONAL_INDICATOR)


def _nearest_folder(folder: str) -> str:
    """`folder`, or the nearest one above it that exists: a run makes its
    output folder, on the disk of the folder it's made in."""
    path = os.path.abspath(folder)
    while not os.path.isdir(path):
        parent = os.path.dirname(path)
        if parent == path:
            break
        path = parent
    return path


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    def name_length(name: str) -> int:
        """A file name's length as Windows limits it: in UTF-16 code units."""
        return len(name.encode("utf-16-le", "surrogatepass")) // 2

    def _longest_name(folder: str) -> int | None:
        """The longest file name the volume holding `folder` takes, or None
        if Windows can't say."""
        kernel32 = ctypes.WinDLL("kernel32")
        path = _nearest_folder(folder)
        # The volume's root is a prefix of the path, with a backslash after it.
        root = ctypes.create_unicode_buffer(len(path) + 2)
        if not kernel32.GetVolumePathNameW(path, root, len(root)):
            return None
        longest = wintypes.DWORD()
        if not kernel32.GetVolumeInformationW(
            root, None, 0, None, ctypes.byref(longest), None, None, 0
        ):
            return None
        return longest.value
else:

    def name_length(name: str) -> int:
        """A file name's length as POSIX limits it: in bytes, encoded as it's stored."""
        return len(os.fsencode(name))

    def _longest_name(folder: str) -> int | None:
        """The longest file name the file system holding `folder` takes, or
        None if it can't say."""
        try:
            return os.pathconf(_nearest_folder(folder), "PC_NAME_MAX")
        except OSError:
            return None


def _move_no_replace(src, dst):
    """Move `src` to `dst`, raising FileExistsError instead of replacing a file.

    A hard link fails when `dst` exists, so link-then-unlink never replaces.
    """
    try:
        os.link(src, dst)
    except FileExistsError:
        raise
    except OSError:
        # No hard links on this disk (FAT, exFAT, some network shares).
        _rename_no_replace(src, dst)
        return
    os.remove(src)


if os.name == "nt":

    def _rename_no_replace(src, dst):
        """Windows' rename fails with FileExistsError when `dst` exists, in one step."""
        os.rename(src, dst)
else:

    def _rename_no_replace(src, dst):
        """Claim `dst`, then move `src` over the claim.

        NOTE: this has a race the link doesn't: a file put at `dst` between
        the two calls would be replaced. POSIX's rename replaces silently.
        """
        os.close(os.open(dst, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666))
        os.replace(src, dst)


def taken_by(files):
    """The _path_key keys of `files`, for publish to keep clear of."""
    return {_path_key(f) for f in files}
