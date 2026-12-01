"""How a save writes its file and says it did, without GTK.

The window's Save asks where (formats.save_target), then writes beside the
target and swaps the file in whole; this module holds the pieces that need
no window, so they can be tested on their own.
"""

import os

import batchnames
import formats


def part_beside(target):
    """An empty temp file next to `target`, named in its format, to save into.

    Beside it, so os.replace() swaps it in whole; in its format's suffix, so
    the worker, which picks the format from the name, writes the right one.
    A batch's part file, so a target named up to the file system's limit
    still has one. Not mkstemp: its files are private (0600), and this one
    becomes the saved image, which gets the usual permissions the umask allows.
    """
    return batchnames.new_part(os.path.dirname(target.path), target.format.suffix)


def saved_notice(target, choices):
    """The toast after a save, saying why when the typed format wasn't used."""
    name = os.path.basename(target.path)
    if target.change is not formats.SuffixChange.REPLACED:
        return "Saved " + name
    if target.typed is formats.JPEG and choices == formats.save_formats(formats.Alpha.TRANSPARENT):
        reason = "JPEG can't keep the transparency"
    else:
        reason = "this result can't be saved as %s" % target.typed.name
    return "Saved %s as %s: %s." % (name, target.format.name, reason)
