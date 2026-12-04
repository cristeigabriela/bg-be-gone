"""Every model download: one body over as many connections as it takes.

One connection can go bad while the line is fine: a ToonOut download crawled
at 0.4 MB/s while a fresh connection from the same Python got 10.4 MB/s. A
connection that stalls or crawls is dropped, and the next asks for the rest
with a Range request.

rembg fetches its models through pooch, which rembg_downloads() hands this
module's transfer.

The app's small reads come here too: read_page() for a package index's page,
and ask() for a header, a redirect or a short document, as the update check
makes. They're one connection each, with fetch()'s stall timeout.

Standard library only: the PyTorch engine downloads before torch is imported.
tests/test_download_scan.py fails on a URL opened anywhere else in src/.
"""

from __future__ import annotations

import contextlib
import enum
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from email.message import Message
from http import HTTPMethod, HTTPStatus
from typing import BinaryIO

# progress(done, total) in bytes, after each block; total is 0 while the
# server hasn't said. It may raise to stop the download (a cancel does).
Progress = Callable[[int, int], None]


@dataclass(frozen=True)
class DownloadPace:
    """When a download drops its connection and reconnects (fetch).

    One connection can go bad while the line is fine: a ToonOut download
    crawled at 0.4 MB/s while a fresh connection from the same Python got
    10.4 MB/s. A new connection asks for the rest with a Range request.
    """

    # No byte for this long: the connection is dead. Also urlopen's timeout, so
    # a dead one can't hang, and the longest a cancel waits during a stall.
    stall_s: float
    # The rate is judged over windows this long, which smooths out bursts.
    window_s: float
    # Crawling: `crawl_windows` windows in a row under 1/`crawl_factor` of the
    # best window this download reached.
    crawl_factor: float
    crawl_windows: int
    # Reconnects one download may make; a stall after the last one fails it.
    reconnects: int


# NOTE: a healthy connection's pauses are a few TCP retransmits, well under
# 15 s. A line that is slow from the start sets its own best, so it is only
# dropped if it then falls to a tenth of that for 15 s.
PACE = DownloadPace(stall_s=15.0, window_s=5.0, crawl_factor=10.0, crawl_windows=3, reconnects=5)

# The most one read takes. read1 returns what has arrived, so the rate is
# judged, and a cancel seen, while a slow connection trickles.
_BLOCK = 1 << 20

# "bytes <first>-<last>/<size>", the size "*" when the server doesn't know it.
_CONTENT_RANGE = re.compile(r"bytes (\d+)-\d+/(\d+|\*)")


class DownloadStalledError(TimeoutError):
    """A download went silent on every connection it was allowed."""

    def __init__(self, url: str, done: int, connections: int):
        super().__init__(f"download of {url} stalled at byte {done}, on {connections} connections")
        self.url, self.done, self.connections = url, done, connections


@dataclass(frozen=True)
class Fetched:
    """How a download ended: the bytes written, and the size the server announced."""

    done: int
    total: int  # 0 when the server never said


def fetch(
    url: str, f: BinaryIO, progress: Progress | None, pace: DownloadPace | None = None
) -> Fetched:
    """Write the body at `url` to `f`, over as many connections as `pace` allows.

    A connection that stalls or crawls is dropped, and the next asks `url`
    for the rest with "Range: bytes=<done>-". A body cut short ends the
    download like a whole one: the caller's size or hash check catches it.

    Args:
        url: asked anew on every connection, never where it redirected to:
            a CDN's signed link expires.
        f: an empty file, opened for writing and seeking.
        progress: see Progress.
        pace: PACE when None, read at the call.

    Raises:
        DownloadStalledError: every connection went silent.
        urllib.error.URLError: the server can't be reached, or answered
            with an HTTP error (HTTPError).
    """
    transfer = _Download(url, f, progress, pace or PACE)
    transfer.run()
    return Fetched(transfer.done, transfer.total)


class _Rate(enum.Enum):
    """A connection's rate, as _Speedometer judges it."""

    MOVING = "moving"
    CRAWLING = "crawling"  # far below this download's best, on a connection that was fast


class _Ending(enum.Enum):
    """Why one connection's reading ended."""

    BODY_END = "body-end"  # all of the body, or as much as the server sent
    CRAWLED = "crawled"  # dropped for crawling; the next connection resumes


class _Speedometer:
    """A download's rate over windows of `pace.window_s`, against the best it reached."""

    def __init__(self, pace: DownloadPace):
        self._pace = pace
        self._best = 0.0  # bytes per second, over the whole download
        self._connection_best = 0.0
        self._slow_windows = 0
        self._window_start = 0.0
        self._window_done = 0

    def connected(self, done: int) -> None:
        """A new connection starts at byte `done`."""
        self._connection_best = 0.0
        self._slow_windows = 0
        self._window_start, self._window_done = time.monotonic(), done

    def judge(self, done: int) -> _Rate:
        """The rate now that `done` bytes are in."""
        now = time.monotonic()
        elapsed = now - self._window_start
        if elapsed < self._pace.window_s:
            return _Rate.MOVING
        rate = (done - self._window_done) / elapsed
        self._window_start, self._window_done = now, done
        crawl_line = self._best / self._pace.crawl_factor
        self._slow_windows = self._slow_windows + 1 if rate < crawl_line else 0
        self._best = max(self._best, rate)
        self._connection_best = max(self._connection_best, rate)
        if self._slow_windows < self._pace.crawl_windows:
            return _Rate.MOVING
        if self._connection_best < crawl_line:
            # A fresh connection that was never faster: the line itself is
            # slow now, and another connection wouldn't help.
            self.settle()
            return _Rate.MOVING
        return _Rate.CRAWLING

    def settle(self) -> None:
        """Take this connection's best as the download's: slow, but what there is."""
        self._best = self._connection_best
        self._slow_windows = 0


class _Download:
    """One body written to `f`, over as many connections as `pace` allows (see fetch)."""

    def __init__(self, url: str, f: BinaryIO, progress: Progress | None, pace: DownloadPace):
        self._url, self._f, self._progress = url, f, progress
        self._pace = pace
        self._meter = _Speedometer(self._pace)
        self._reconnects_left = self._pace.reconnects
        self.done = 0
        self.total = 0  # 0 while the server hasn't said

    def run(self) -> None:
        while True:
            try:
                if self._connection() is _Ending.BODY_END:
                    return
            except (TimeoutError, urllib.error.URLError) as err:
                if not _timed_out(err):
                    raise
                if not self._reconnects_left:
                    connections = self._pace.reconnects + 1
                    raise DownloadStalledError(self._url, self.done, connections) from err
            self._reconnects_left -= 1

    def _connection(self) -> _Ending:
        """Read one connection's body, until its end or until it crawls."""
        with self._open() as response:
            self._meter.connected(self.done)
            while True:
                block = response.read1(_BLOCK)
                if not block:
                    # A body cut short ends here too, and the caller's check fails it.
                    return _Ending.BODY_END
                self._f.write(block)
                self.done += len(block)
                if self._progress:
                    self._progress(self.done, self.total)
                if self._meter.judge(self.done) is _Rate.CRAWLING:
                    if self._reconnects_left:
                        return _Ending.CRAWLED
                    self._meter.settle()  # slow beats failed: keep reading

    def _open(self):
        """A response for the bytes from self.done on: the rest, or the whole body again."""
        if self.done:
            ask = urllib.request.Request(self._url, headers={"Range": f"bytes={self.done}-"})
            response = urllib.request.urlopen(ask, timeout=self._pace.stall_s)
            if response.status == HTTPStatus.PARTIAL_CONTENT and self._continues(response):
                return response
            if response.status == HTTPStatus.OK:
                self._start_over(response)  # Range ignored: here is the whole body
                return response
            # Other bytes, or another file's (its size changed): start over.
            response.close()
        response = urllib.request.urlopen(self._url, timeout=self._pace.stall_s)
        self._start_over(response)
        return response

    def _continues(self, response) -> bool:
        """True when a 206 `response` carries on this download's file from self.done.

        Its size must be the first response's, so a file changed upstream
        is never spliced onto the old one's start.
        """
        match = _CONTENT_RANGE.fullmatch(response.headers.get("Content-Range") or "")
        if not match or int(match[1]) != self.done:
            return False
        # A first response with no length leaves nothing to compare.
        return not self.total or match[2] == str(self.total)

    def _start_over(self, response) -> None:
        self._f.seek(0)
        self._f.truncate()
        self.done = 0
        self.total = int(response.headers.get("Content-Length") or 0)


@dataclass(frozen=True)
class Page:
    """A small document, such as a package index's page, and where it ended up."""

    body: bytes
    url: str  # after redirects: the base its relative links resolve against


def read_page(url: str, pace: DownloadPace | None = None) -> Page:
    """Read a small document whole, following redirects.

    AMD's package index redirects each project's page to another folder, and
    the page's links are relative to that one, so the caller needs the URL
    it ended at. A page is small, so it gets one connection, with fetch()'s
    stall timeout.

    Raises:
        urllib.error.URLError: the server can't be reached, or answered
            with an HTTP error (HTTPError).
        TimeoutError: it went silent.
    """
    with urllib.request.urlopen(url, timeout=(pace or PACE).stall_s) as response:
        return Page(response.read(), response.geturl())


# What ask() sends as the User-Agent: the app's name, no version.
USER_AGENT = "bg-be-gone"
# The most body ask() takes in, unless its caller says: past it, a read isn't small.
SMALL_MAX_BYTES = 1 << 20
REDIRECTS = frozenset(
    {
        HTTPStatus.MOVED_PERMANENTLY,
        HTTPStatus.FOUND,
        HTTPStatus.SEE_OTHER,
        HTTPStatus.TEMPORARY_REDIRECT,
        HTTPStatus.PERMANENT_REDIRECT,
    }
)


class Redirect(enum.Enum):
    """What ask() does with a redirect."""

    FOLLOW = "follow"
    KEEP = "keep"  # the redirect is the answer, so its Location can be read


class TooLargeError(Exception):
    """A small read's body ran past its cap."""

    def __init__(self, url: str, max_bytes: int):
        super().__init__(f"{url} answered with over {max_bytes} bytes")
        self.url, self.max_bytes = url, max_bytes


@dataclass(frozen=True)
class Answer:
    """What a small read got back."""

    status: int
    headers: Message
    body: bytes  # empty for a HEAD, and for a kept redirect


class _KeepRedirect(urllib.request.HTTPRedirectHandler):
    """Hands a redirect back as an HTTPError, unfollowed, so ask() can answer with it."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


# urlopen's own handlers, proxies from the environment included, but for redirects.
_KEEPS_REDIRECTS = urllib.request.build_opener(_KeepRedirect)


def ask(
    url: str,
    method: HTTPMethod = HTTPMethod.GET,
    redirect: Redirect = Redirect.FOLLOW,
    max_bytes: int = SMALL_MAX_BYTES,
    pace: DownloadPace | None = None,
) -> Answer:
    """Ask `url` something small: a header, where it redirects, or a short document.

    For what the app reads about a file, not the file: one connection with
    fetch()'s stall timeout, and no resume. A file goes through fetch().
    The request sends the User-Agent USER_AGENT, and no other header of ours.

    Raises:
        urllib.error.HTTPError: an error status, or a redirect not kept that
            couldn't be followed.
        urllib.error.URLError, http.client.HTTPException: the server can't be
            reached, or broke the protocol.
        TimeoutError: it went silent.
        TooLargeError: the body runs past `max_bytes`.
    """
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT}, method=method)
    timeout = (pace or PACE).stall_s
    try:
        if redirect is Redirect.KEEP:
            response = _KEEPS_REDIRECTS.open(request, timeout=timeout)
        else:
            response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as err:
        if redirect is not Redirect.KEEP or err.code not in REDIRECTS:
            raise
        with err:
            return Answer(err.code, err.headers, b"")
    with response:
        body = response.read(max_bytes + 1)
        if len(body) > max_bytes:
            raise TooLargeError(url, max_bytes)
        return Answer(response.status, response.headers, body)


def _timed_out(err: OSError) -> bool:
    """True for a silent connection: a read's timeout, or urlopen's (inside a URLError)."""
    return isinstance(err, TimeoutError) or isinstance(getattr(err, "reason", None), TimeoutError)


class PoochDownloader:
    """pooch's downloader hook (``pooch.retrieve(downloader=...)``), over fetch().

    pooch still decides whether the file is there already (its hash), writes
    to a temporary file of its own, checks the hash and moves the file into
    place. Only the transfer is fetch()'s.
    """

    def __init__(self, progress: Progress | None):
        self._progress = progress

    def __call__(self, url: str, output_file: str, pooch: object) -> None:
        """Download `url` into `output_file`, the temporary file pooch made for it.

        NOTE: no `check_only`: only pooch.Pooch.is_available passes it, and
        nothing here calls that.
        """
        with open(output_file, "wb") as f:
            fetch(url, f, self._progress)


@contextlib.contextmanager
def rembg_downloads(progress: Progress | None) -> Iterator[None]:
    """Route rembg's model downloads through fetch() while the block runs.

    HACK: rembg's sessions call ``pooch.retrieve(..., progressbar=True)``,
    with no way to pass a downloader. pooch would fetch over its own
    connection, with a 30 s timeout and no resume, and draw its progress on
    stderr. This swaps in a pooch.retrieve that hands pooch a PoochDownloader.

    The real fix is a downloader hook in rembg's ``download_models``.
    """
    import pooch

    real = pooch.retrieve

    def retrieve(*args, **kwargs):
        kwargs.pop("progressbar", None)  # the downloader reports progress instead
        kwargs["downloader"] = PoochDownloader(progress)
        return real(*args, **kwargs)

    pooch.retrieve = retrieve
    try:
        yield
    finally:
        pooch.retrieve = real
