"""A release's file, downloaded and checked against the release's SHA256SUMS.

Both of the app's own updates download this way: the AppImage's new self
(appimageupdate.py) and a Windows release's Setup (winupdate.py).

- **SHA256SUMS first** (`expected_sha256`): a release that doesn't list the
  file stops before anything downloads.
- **The download** (`fetch`): through download.fetch, which resumes a
  connection that stalls. Its progress is GPU setup's, for the footer's task.
  A body cut short of the announced size is an error.
- **The check** (`check`): the file's sha256 against the listed one.

Each failure is its own `ReleaseFileError`; the caller removes what it wrote.

Standard library and the app's download module only, so it's tested without GTK.
"""

from __future__ import annotations

import hashlib
import http.client
import threading
import urllib.error
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import download
import gpusetup
from gpusetup import Progress, Step
from updates import Endpoints

# The release file that lists every asset's sha256, as sha256sum writes it.
SUMS = "SHA256SUMS"
FAIL_MARK = "✗"
_HASH_BLOCK = 1 << 20
# What a failed read raises: no answer, an error status, or a broken protocol.
_READ_FAILED = (urllib.error.URLError, OSError, http.client.HTTPException)


class ReleaseFileError(Exception):
    """Base for every failure getting a release's file. Nothing installed changed."""


class SumsError(ReleaseFileError):
    """The release's SHA256SUMS couldn't be read, or doesn't list the file."""

    def __init__(self, url: str, reason: str):
        super().__init__(f"can't check against {url}: {reason}")
        self.url = url
        self.reason = reason


class DownloadFailedError(ReleaseFileError):
    def __init__(self, url: str, reason: str):
        super().__init__(f"downloading {url} failed: {reason}")
        self.url = url
        self.reason = reason


class CutOffError(ReleaseFileError):
    """The download ended before the size the server announced."""

    def __init__(self, name: str, done: int, total: int):
        super().__init__(f"{name} stopped at {done} of {total} bytes")
        self.name = name
        self.done = done
        self.total = total


class HashMismatchError(ReleaseFileError):
    def __init__(self, name: str, expected: str, actual: str):
        super().__init__(f"{name} isn't the file SHA256SUMS lists (its sha256 is {actual})")
        self.name = name
        self.expected = expected
        self.actual = actual


class CanceledError(ReleaseFileError):
    def __init__(self):
        super().__init__("canceled")


def expected_sha256(endpoints: Endpoints, tag: str, asset: str) -> str:
    """The sha256 release ``tag``'s SHA256SUMS lists for ``asset``.

    Raises:
        SumsError: it couldn't be read, or doesn't list the file.
    """
    url = endpoints.asset(tag, SUMS)
    try:
        body = download.ask(url).body
    except urllib.error.HTTPError as err:
        raise SumsError(url, f"HTTP {err.code}") from err
    except (*_READ_FAILED, download.TooLargeError) as err:
        raise SumsError(url, str(err)) from err
    listed = parse_sums(body.decode("utf-8", errors="replace"))
    if asset not in listed:
        raise SumsError(url, f"it doesn't list {asset}")
    return listed[asset]


def parse_sums(text: str) -> dict[str, str]:
    """A SHA256SUMS file's sha256 of each name, as sha256sum writes it.

    Each line is the hash, two spaces and the name; a ``*`` before the name
    marks a file hashed in binary mode, the same file. Other lines are skipped.
    """
    listed = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 2 or len(parts[0]) != hashlib.sha256().digest_size * 2:
            continue
        listed[parts[1].removeprefix("*")] = parts[0].lower()
    return listed


def fetch(
    url: str,
    file: BinaryIO,
    name: str,
    report: Callable[[Progress], None],
    cancel: threading.Event,
) -> None:
    """Download ``url`` into ``file``, reporting as GPU setup does, until ``cancel`` is set.

    Raises:
        CanceledError, DownloadFailedError, CutOffError.
    """
    meter = gpusetup.Meter(0)

    def progress(done: int, total: int) -> None:
        if cancel.is_set():
            raise CanceledError()  # download.fetch lets it through: the download stops
        meter.total = total
        meter.add(done - meter.done)
        report(Progress(Step.DOWNLOADING, done, total, rate=meter.rate, eta_s=meter.eta_s))

    try:
        fetched = download.fetch(url, file, progress)
    except _READ_FAILED as err:
        raise DownloadFailedError(url, str(err)) from err
    # A body cut short ends the download like a whole one (download.fetch).
    if fetched.total and fetched.done != fetched.total:
        raise CutOffError(name, fetched.done, fetched.total)


def sha256_of(path: Path, cancel: threading.Event) -> str:
    """``path``'s sha256, in lowercase hex.

    Raises:
        CanceledError: ``cancel`` was set meanwhile.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_HASH_BLOCK), b""):
            if cancel.is_set():
                raise CanceledError()
            digest.update(block)
    return digest.hexdigest()


def check(path: Path, name: str, expected: str, cancel: threading.Event) -> None:
    """Raises:
    HashMismatchError: ``path`` isn't the file SHA256SUMS lists as ``name``.
    CanceledError: ``cancel`` was set meanwhile.
    """
    actual = sha256_of(path, cancel)
    if actual != expected:
        raise HashMismatchError(name, expected, actual)


def failure_text(err: BaseException) -> str:
    """What the window says when an update ended without changing anything."""
    if isinstance(err, CanceledError):
        return "Canceled. Nothing changed."
    return f"{FAIL_MARK} The update failed: {err}. Nothing changed."
