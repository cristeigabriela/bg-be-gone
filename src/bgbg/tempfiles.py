"""Deleting the window's temporary files, even one some process still has open.

On Windows a file can't be deleted while a process has it open without
FILE_SHARE_DELETE, and Python's ``open`` never shares it. A render the worker is
still writing, or one the window's own texture loader is reading, then fails
with PermissionError (WinError 32).

Such a delete must never abort the action that made it. So a file in use waits
here instead: each later ``remove`` tries it again, and the window's temp
folder, which holds every one of them, goes when the window closes.
"""

from __future__ import annotations

import logging
import os
import threading

_log = logging.getLogger("bgbg")

# Files whose delete found them in use, to try again at the next remove().
_waiting: set[str] = set()
# remove() runs on the GTK thread and on offmain's threads (a Save's staging file).
_lock = threading.Lock()


def remove(path: str | os.PathLike[str]) -> None:
    """Delete one of the window's temporary files; one already gone is fine.

    One still in use goes at a later call, along with that call's own file. It
    never raises: a failure is logged, and the action that asked goes on.
    """
    with _lock:
        for earlier in sorted(_waiting):
            _try(earlier)
        _try(os.fspath(path))


def waiting() -> frozenset[str]:
    """The files still waiting for whatever holds them to let go."""
    with _lock:
        return frozenset(_waiting)


def _try(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except PermissionError as err:
        # In use (WinError 32), or already being deleted: it goes at a later call.
        if path not in _waiting:
            _log.info("%s is in use; deleting it later: %s", path, err)
        _waiting.add(path)
        return
    except OSError as err:
        _log.warning("can't delete the temporary file %s: %s", path, err)
    _waiting.discard(path)
