"""A stand-in GitHub release on this machine, for get.sh's tests and the app's update check.

It answers what get.sh and the app ask GitHub, under the same paths:

- /<repo>/releases/latest redirects to /<repo>/releases/tag/<tag>, as GitHub does
  (a 404 when there's no release);
- /<repo>/releases/download/<tag>/<file> serves a file of the release, or only
  its size to a HEAD, for a file given by size;
- /<repo>/<tag>/<path> serves a file of the repository at the tag, as
  raw.githubusercontent.com does: the metainfo, or a GPU runtime's lock;
- anything else is a 404.

get.sh only knows https://github.com; tests put a `curl` first on PATH that
sends those URLs here instead (testdata/get-sh/curl). The app's check comes
here when BGBG_UPDATE_ORIGIN names this server's origin.

Run as a script, it serves a folder until killed, for packaging/test-get-sh.sh:

    python tests/releaseserver.py FOLDER TAG PORT_FILE
"""

from __future__ import annotations

import enum
import http.server
import sys
import threading
from http import HTTPStatus
from pathlib import Path

REPO = "cristeigabriela/bg-be-gone"
METAINFO = "data/io.github.cristeigabriela.BgBeGone.metainfo.xml"
# The pace of a slow body: a piece this size, then a tick's pause.
SLOW_PIECE = 64 * 1024
SLOW_TICK_S = 0.02


class Pace(enum.Enum):
    """How the server sends a file."""

    WHOLE = "whole"
    SLOW = "slow"  # a piece per tick, so a download's progress shows
    CUT_OFF = "cut-off"  # the whole size announced, half the body sent, then the connection closed


class Reply(enum.Enum):
    """What an answer carries: a HEAD request's headers, or a GET's body too."""

    HEADERS = "headers"
    BODY = "body"


class ReleaseServer:
    """Serves `files` (name: bytes) as release `tag`, at `pace`.

    - `tag` None: no release yet, so the latest release is a 404.
    - `sizes` (name: bytes): files a HEAD tells the size of, with no body to download.
    - `metainfo`: the release's metainfo file; a 404 when None.
    - `raw` (path in the repository: bytes): other files of the repository at
      `tag`, such as "packaging/locks/linux-torch-rocm-gfx1031.txt".
    - `latency_s`: how long each answer waits, as a slow network does, so a
      recording can start before the app hears back.
    - `paces` (name: Pace): a release file's own pace, over `pace`, such as
      the AppImage cut off while SHA256SUMS comes whole.
    """

    def __init__(
        self,
        tag: str | None,
        files: dict[str, bytes],
        pace: Pace = Pace.WHOLE,
        sizes: dict[str, int] | None = None,
        metainfo: bytes | None = None,
        latency_s: float = 0.0,
        raw: dict[str, bytes] | None = None,
        paces: dict[str, Pace] | None = None,
    ):
        self.tag = tag
        self.files = files
        self.pace = pace
        self.sizes = sizes or {}
        self.metainfo = metainfo
        self.raw = raw or {}
        self.latency_s = latency_s
        self.paces = paces or {}
        self.requests: list[str] = []
        # Each request's headers, in order, as the server read them.
        self.headers: list[dict[str, str]] = []
        self.closing = threading.Event()
        self._http = _Server(self)
        self._thread = threading.Thread(target=self._http.serve_forever, daemon=True)
        self._thread.start()

    @property
    def origin(self) -> str:
        host, port = self._http.server_address[:2]
        return f"http://{host}:{port}"

    def close(self) -> None:
        self.closing.set()
        self._http.shutdown()
        self._http.server_close()


class _Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, owner: ReleaseServer):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.owner = owner


class _Handler(http.server.BaseHTTPRequestHandler):
    server: _Server

    def log_message(self, format, *args):  # noqa: A002 - the base class's name
        pass

    def do_HEAD(self):  # noqa: N802 - http.server's name
        self._answer(Reply.HEADERS)

    def do_GET(self):  # noqa: N802 - http.server's name
        self._answer(Reply.BODY)

    def _answer(self, reply: Reply) -> None:
        owner = self.server.owner
        owner.requests.append(f"{self.command} {self.path}")
        owner.headers.append(dict(self.headers.items()))
        if owner.closing.wait(owner.latency_s):
            return  # closing: the app sees a dropped connection, as offline
        releases = f"/{REPO}/releases"
        if owner.tag is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if self.path == f"{releases}/latest":
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", f"{releases}/tag/{owner.tag}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path == f"{releases}/tag/{owner.tag}":
            self._send(b"<html>the release's page</html>", reply)
            return
        if self.path == f"/{REPO}/{owner.tag}/{METAINFO}" and owner.metainfo is not None:
            self._send(owner.metainfo, reply)
            return
        repository = f"/{REPO}/{owner.tag}/"
        path = self.path[len(repository) :] if self.path.startswith(repository) else None
        if path in owner.raw:
            self._send(owner.raw[path], reply)
            return
        prefix = f"{releases}/download/{owner.tag}/"
        name = self.path[len(prefix) :] if self.path.startswith(prefix) else None
        if name in owner.files:
            self._send(owner.files[name], reply, owner.paces.get(name, owner.pace))
            return
        if name in owner.sizes and reply is Reply.HEADERS:
            self._send_headers(owner.sizes[name])
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def _send_headers(self, length: int) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Length", str(length))
        self.end_headers()

    def _send(self, data: bytes, reply: Reply, pace: Pace | None = None) -> None:
        pace = pace or self.server.owner.pace
        self._send_headers(len(data))
        if reply is Reply.HEADERS:
            return
        if pace is Pace.WHOLE:
            self.wfile.write(data)
            return
        if pace is Pace.CUT_OFF:
            self.wfile.write(data[: len(data) // 2])
            self.close_connection = True
            return
        for start in range(0, len(data), SLOW_PIECE):
            if self.server.owner.closing.wait(SLOW_TICK_S):
                return
            try:
                self.wfile.write(data[start : start + SLOW_PIECE])
            except OSError:
                return  # the client hung up


def main(argv: list[str]) -> int:
    folder, tag, port_file = Path(argv[0]), argv[1], Path(argv[2])
    files = {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}
    server = ReleaseServer(tag, files)
    port_file.write_text(server.origin, encoding="ascii")
    print(f"serving {sorted(files)} as {tag} at {server.origin}", flush=True)
    threading.Event().wait()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
