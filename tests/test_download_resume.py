"""Segment's and rembg's model downloads resume a connection that stalls or crawls.

Both go through download.fetch, as the PyTorch checkpoints do
(test_torch_engine.py has that path's tests). Each test here runs on both:

- Segment: segmentation._download, as ensure_model calls it.
- rembg: rembg's own u2netp download_models(), with pooch's MD5 check,
  routed as the worker and prefetch.py route it (download.rembg_downloads).

The stand-in server (resumeserver.py) plays each connection as the test
says. The pace is cut to fractions of a second, and a download that hasn't
ended by the deadline fails its test.
"""

import enum
import os
import socket
import threading
import time
import urllib.error
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

import pytest

import download
import segmentation as seg
from resumeserver import Connection, Pace, Ranges, Request, ResumeServer

# rembg's file name for u2netp, which the stand-in serves for both paths.
U2NETP = "u2netp.onnx"
# The first connection's bytes before it stalls or crawls.
FAST_PART = 256 << 10
# How long a download here may take, with reconnects. Without them, a
# stalled one never ends, and a crawling one takes minutes.
DOWNLOAD_DEADLINE_S = 10.0


class Fetcher(enum.Enum):
    """Which code downloads the model."""

    SEGMENT = "segment"
    REMBG = "rembg"


FETCHERS = [pytest.param(fetcher, id=fetcher.value) for fetcher in Fetcher]


@pytest.fixture(scope="session")
def u2netp_bytes() -> bytes:
    """The suite's u2netp: in CI, the cached copy in U2NET_HOME.

    The served bytes must be the real model: the rembg path checks their MD5.
    """
    from rembg.sessions.u2netp import U2netpSession

    return Path(U2netpSession.download_models()).read_bytes()


@pytest.fixture
def fast_pace(monkeypatch) -> download.DownloadPace:
    """PACE in fractions of a second, so a stall or a crawl shows in about one."""
    pace = download.DownloadPace(
        stall_s=1.0, window_s=0.25, crawl_factor=10.0, crawl_windows=3, reconnects=2
    )
    monkeypatch.setattr(download, "PACE", pace)
    return pace


@pytest.fixture
def served(u2netp_bytes):
    """Stand-in servers of u2netp (resumeserver.py); every one is closed after the test."""
    servers = []

    def serve(connections: list[Connection], ranges: Ranges = Ranges.HONORED) -> ResumeServer:
        server = ResumeServer(U2NETP, u2netp_bytes, connections, ranges=ranges)
        servers.append(server)
        return server

    yield serve
    for server in servers:
        server.close()


# download(server URL, models folder, progress): the file it wrote.
Download = Callable[[str, Path, download.Progress | None], Path]


@pytest.fixture
def downloads(monkeypatch) -> dict[Fetcher, Download]:
    """Each Fetcher's Download."""

    def by_segment(url: str, models: Path, progress) -> Path:
        dst = models / U2NETP
        seg._download(f"{url}/{U2NETP}", str(dst), progress)
        return dst

    def by_rembg(url: str, models: Path, progress) -> Path:
        import pooch
        from rembg.sessions.u2netp import U2netpSession

        # Only the address changes, as in testdata/local_download_worker.py.
        real = pooch.retrieve

        def from_stand_in(asked, *args, **kwargs):
            return real(f"{url}/{os.path.basename(urlsplit(asked).path)}", *args, **kwargs)

        monkeypatch.setattr(pooch, "retrieve", from_stand_in)
        monkeypatch.setenv("U2NET_HOME", str(models))
        with download.rembg_downloads(progress):
            return Path(U2netpSession.download_models())

    return {Fetcher.SEGMENT: by_segment, Fetcher.REMBG: by_rembg}


def within_deadline(run: Callable[[], Path]) -> Path:
    """`run()`, on a thread; fails the test if it hasn't ended by the deadline."""
    ended: list[Path | BaseException] = []

    def target():
        try:
            ended.append(run())
        except BaseException as err:  # noqa: BLE001  (re-raised on the test's thread)
            ended.append(err)

    thread = threading.Thread(target=target, name="test-download", daemon=True)
    thread.start()
    thread.join(DOWNLOAD_DEADLINE_S)
    assert ended, f"the download must end within {DOWNLOAD_DEADLINE_S} s"
    if isinstance(ended[0], BaseException):
        raise ended[0]
    return ended[0]


def files_in(models: Path) -> list[Path]:
    """The files left in `models`; the folders pooch makes are no model."""
    return [p for p in models.rglob("*") if p.is_file()]


@pytest.mark.parametrize("fetcher", FETCHERS)
def test_a_stalled_download_resumes_from_its_last_byte(
    served, fast_pace, downloads, tmp_path, u2netp_bytes, fetcher
):
    """One silent connection failed the download after a 30 s or 60 s timeout."""
    server = served([Connection(Pace.STALL, fast=FAST_PART), Connection(Pace.WHOLE)])
    seen = []
    models = tmp_path / "models"
    got = within_deadline(
        lambda: downloads[fetcher](server.url, models, lambda done, total: seen.append(done))
    )
    assert got.read_bytes() == u2netp_bytes, "the resumed file is the model, and verifies"
    assert server.requests == [
        Request(f"/{U2NETP}", None),
        Request(f"/{U2NETP}", f"bytes={FAST_PART}-"),
    ], "the second connection asks for the rest, from the first byte it lacks"
    assert seen == sorted(seen), "progress carries on from where it was, never back to 0"
    assert seen[-1] == len(u2netp_bytes), "the last report is the finished download"


@pytest.mark.parametrize("fetcher", FETCHERS)
def test_a_crawling_download_reconnects_and_resumes(
    served, fast_pace, downloads, tmp_path, u2netp_bytes, fetcher
):
    """A connection gone slow stayed slow, for minutes, on a line that was fast."""
    server = served([Connection(Pace.CRAWL, fast=FAST_PART), Connection(Pace.WHOLE)])
    got = within_deadline(lambda: downloads[fetcher](server.url, tmp_path / "models", None))
    assert got.read_bytes() == u2netp_bytes, "the resumed file is the model, and verifies"
    ranges = [r.range for r in server.requests]
    assert len(ranges) == 2 and ranges[0] is None, ranges
    resumed_at = int(ranges[1].removeprefix("bytes=").removesuffix("-"))
    assert resumed_at > FAST_PART, "the bytes the crawl brought are kept"


@pytest.mark.parametrize("fetcher", FETCHERS)
def test_a_resume_the_server_ignores_starts_over(
    served, fast_pace, downloads, tmp_path, u2netp_bytes, fetcher
):
    """A 200 to the Range request is the whole file again: written from byte 0, not spliced."""
    connections = [Connection(Pace.STALL, fast=FAST_PART), Connection(Pace.WHOLE)]
    server = served(connections, ranges=Ranges.IGNORED)
    got = within_deadline(lambda: downloads[fetcher](server.url, tmp_path / "models", None))
    assert got.read_bytes() == u2netp_bytes, "the file is whole, not two copies spliced"
    assert [r.range for r in server.requests] == [None, f"bytes={FAST_PART}-"]


@pytest.mark.parametrize("fetcher", FETCHERS)
def test_a_download_that_always_stalls_fails_after_its_reconnects(
    served, fast_pace, downloads, tmp_path, fetcher
):
    server = served([Connection(Pace.STALL, fast=FAST_PART)])
    models = tmp_path / "models"
    with pytest.raises(download.DownloadStalledError) as stalled:
        within_deadline(lambda: downloads[fetcher](server.url, models, None))
    connections = fast_pace.reconnects + 1
    assert len(server.requests) == connections, "the first connection and each reconnect"
    assert stalled.value.done == connections * FAST_PART, "each connection's bytes were kept"
    assert files_in(models) == [], "nothing half-downloaded is left behind"


def closed_port() -> int:
    """A port on this machine that nothing listens on, so a connection is refused."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("fetcher", FETCHERS)
def test_an_offline_machine_fails_at_once_without_reconnecting(downloads, tmp_path, fetcher):
    """A refused connection isn't a stall: at the real pace, it fails before one stall's wait."""
    models = tmp_path / "models"
    started = time.monotonic()
    with pytest.raises(urllib.error.URLError) as refused:
        within_deadline(
            lambda: downloads[fetcher](f"http://127.0.0.1:{closed_port()}", models, None)
        )
    took = time.monotonic() - started
    assert isinstance(refused.value.reason, ConnectionRefusedError), refused.value
    assert took < download.PACE.stall_s, f"failed in {took:.1f} s, not after reconnects"
    assert files_in(models) == [], "nothing is left behind"
