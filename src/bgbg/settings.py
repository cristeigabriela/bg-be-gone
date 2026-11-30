"""The user's remembered choices, in ``settings.json`` in the config folder.

Other parts of the app keep their own keys in the same file (the engine
choice, which engines/selection.py reads, for one), so every write reads the
file, changes only the keys it is given, and replaces the file in one step. A
file that can't be read is never overwritten: it may hold keys this code
doesn't know.

Standard library only, so the frontend and the worker can both import it.
"""

import json
import os
import tempfile
import threading
import time

import plat

# Serializes read-modify-replace within this process, so two writers can't
# each publish a copy missing the other's key. Nothing locks across
# processes: only the frontend writes this file; the worker only reads it.
_WRITE_LOCK = threading.Lock()


def default_path():
    """settings.json in the config folder.

    Read when called: gpu.env can move the config folder at the worker's start-up.
    """
    return os.path.join(plat.config_dir(), "settings.json")


class SettingsError(Exception):
    """Base for failures reading or writing settings.json."""


class UnreadableSettingsError(SettingsError):
    def __init__(self, path, reason):
        super().__init__(f"can't read {path}: {reason}")
        self.path = path
        self.reason = reason


class UnwritableSettingsError(SettingsError):
    def __init__(self, path, reason):
        super().__init__(f"can't write {path}: {reason}")
        self.path = path
        self.reason = reason


def load(path=None):
    """Every key in the settings file; empty when there is no file yet.

    Raises:
        UnreadableSettingsError: the file exists but isn't a JSON object.
    """
    path = path or default_path()
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return {}
    # ValueError covers both bad JSON and bytes that aren't UTF-8; RecursionError,
    # JSON nested deeper than the parser can follow.
    except (OSError, ValueError, RecursionError) as err:
        raise UnreadableSettingsError(path, str(err)) from err
    if not isinstance(data, dict):
        raise UnreadableSettingsError(path, "not a JSON object")
    return data


def update(path=None, **values):
    """Set `values` in the settings file, keeping every other key.

    Raises:
        UnreadableSettingsError: the file exists but can't be read; it is left alone.
        UnwritableSettingsError: the new file couldn't be written.
    """
    path = path or default_path()
    with _WRITE_LOCK:
        data = load(path)
        data.update(values)
        tmp = None
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            # A temp file of this write's own, so no other writer truncates it.
            fd, tmp = tempfile.mkstemp(
                dir=os.path.dirname(path), prefix=".settings.", suffix=".tmp"
            )
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, sort_keys=True)
            os.replace(tmp, path)
        except OSError as err:
            if tmp is not None and os.path.exists(tmp):
                os.remove(tmp)
            raise UnwritableSettingsError(path, str(err)) from err


class ClosedWriterError(SettingsError):
    def __init__(self):
        super().__init__("the settings writer is closed")


class Writer:
    """Saves remembered values on a thread of its own, many quick changes as one write.

    A write makes a temp file and replaces settings.json. On Windows the
    antivirus scan of that new file held the window's thread for up to 300 ms
    in a single drag.

    So set() only notes the values, and the writer thread saves them once
    nothing new came for ``delay_s``. One thread does every write, in order,
    so an older value never lands after a newer one.

    close() writes what is still waiting, so a quit keeps the last change.
    """

    def __init__(self, path=None, delay_s=0.5, on_error=None):
        """
        Args:
            path: the settings file; by default the config folder's.
            delay_s: how long values wait for more before they're written.
            on_error: called with each SettingsError, on the writer thread.
        """
        self._path = path
        self._delay_s = delay_s
        self._on_error = on_error or (lambda err: None)
        self._pending = {}
        self._due = 0.0  # when the pending values are written, monotonic
        self._writing = False
        self._closed = False
        self._changed = threading.Condition()
        self._thread = threading.Thread(target=self._run, daemon=True, name="settings-writer")
        self._thread.start()

    def set(self, **values):
        """Save `values` once changes settle; the newest value of a key wins.

        Raises:
            ClosedWriterError: close() already ran.
        """
        with self._changed:
            if self._closed:
                raise ClosedWriterError()
            self._pending.update(values)
            self._due = time.monotonic() + self._delay_s
            self._changed.notify_all()

    def flush(self):
        """Write what is waiting now, and return once it's on disk (or has failed)."""
        with self._changed:
            self._due = 0.0
            self._changed.notify_all()
            self._changed.wait_for(lambda: not self._pending and not self._writing)

    def close(self):
        """Write what is waiting, then stop the thread. Later set() calls raise."""
        with self._changed:
            self._closed = True
            self._due = 0.0
            self._changed.notify_all()
        self._thread.join()

    def _run(self):
        while True:
            with self._changed:
                while not self._due_now():
                    if self._closed and not self._pending:
                        return
                    wait_s = self._due - time.monotonic() if self._pending else None
                    self._changed.wait(wait_s)
                values, self._pending = self._pending, {}
                self._writing = True
            try:
                update(self._path, **values)
            except SettingsError as err:
                self._on_error(err)
            finally:
                with self._changed:
                    self._writing = False
                    self._changed.notify_all()

    def _due_now(self):
        """Whether waiting values should be written now; called with the condition held."""
        return bool(self._pending) and time.monotonic() >= self._due


# A remembered window side outside this range is not a size to restore.
_MIN_WINDOW_SIDE, _MAX_WINDOW_SIDE = 200, 16384


def window_dimension(value):
    """A remembered window width or height, or None when it isn't a sane one."""
    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and _MIN_WINDOW_SIDE <= value <= _MAX_WINDOW_SIDE
    ):
        return value
    return None


def existing_folder(value):
    """A remembered folder, or None when it isn't a path to one that exists."""
    try:
        return value if isinstance(value, str) and os.path.isdir(value) else None
    except ValueError:  # a path with a NUL in it
        return None
