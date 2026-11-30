"""How a save writes its file and says it did, without GTK.

The window's Save asks where (formats.save_target), then writes beside the
target and swaps the file in whole; this module holds the pieces that need
no window, so they can be tested on their own.
"""

import os
import secrets

import formats


def part_beside(target):
    """An empty temp file next to `target`, named in its format, to save into.

    Beside it, so os.replace() swaps it in whole; in its format's suffix, so
    the worker, which picks the format from the name, writes the right one.
    Not mkstemp: its files are private (0600), and this one becomes the
    saved image, which gets the usual permissions the umask allows.
    """
    folder, name = os.path.split(target.path)
    while True:
        part = os.path.join(
            folder, ".%s.%s.part%s" % (name, secrets.token_hex(4), target.format.suffix)
        )
        try:
            os.close(os.open(part, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666))
            return part
        except FileExistsError:
            continue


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
