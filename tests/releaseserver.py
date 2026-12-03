"""A stand-in GitHub release on this machine, for get.sh's tests.

It answers the three things get.sh asks GitHub, under the same paths:

- /<repo>/releases/latest redirects to /<repo>/releases/tag/<tag>, as GitHub does;
- /<repo>/releases/download/<tag>/<file> serves a file of the release;
- anything else is a 404.

get.sh only knows https://github.com; tests put a `curl` first on PATH that
sends those URLs here instead (testdata/get-sh/curl).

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
# The pace of a slow body: a piece this size, then a tick's pause.
SLOW_PIECE = 64 * 1024
SLOW_TICK_S = 0.02


class Pace(enum.Enum):
    """How the server sends a file."""

    WHOLE = "whole"
    SLOW = "slow"  # a piece per tick, so a download's progress shows


class Reply(enum.Enum):
    """What an answer carries: a HEAD request's headers, or a GET's body too."""

    HEADERS = "headers"
    BODY = "body"


class ReleaseServer:
    """Serves `files` (name: bytes) as release `tag`, at `pace`."""

    def __init__(self, tag: str, files: dict[str, bytes], pace: Pace = Pace.WHOLE):
        self.tag = tag
        self.files = files
        self.pace = pace
        self.requests: list[str] = []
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
        releases = f"/{REPO}/releases"
        if self.path == f"{releases}/latest":
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", f"{releases}/tag/{owner.tag}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path == f"{releases}/tag/{owner.tag}":
            self._send(b"<html>the release's page</html>", reply)
            return
        prefix = f"{releases}/download/{owner.tag}/"
        name = self.path[len(prefix) :] if self.path.startswith(prefix) else None
        if name in owner.files:
            self._send(owner.files[name], reply)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def _send(self, data: bytes, reply: Reply) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if reply is Reply.HEADERS:
            return
        if self.server.owner.pace is Pace.WHOLE:
            self.wfile.write(data)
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
