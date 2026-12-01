"""A stand-in download server whose connections go bad, and that can resume.

A checkpoint's download reconnects when its connection stalls or crawls, and
asks for the rest with a Range request (engines/torch_birefnet._Download).
This server plays each connection as its test says, and answers Range as a
real server does, or ignores it as some do.
"""

import enum
import http.server
import re
import threading
from dataclasses import dataclass
from http import HTTPStatus
from urllib.parse import parse_qs, urlsplit

# A crawling or steady connection's pace: a piece, then a tick's pause.
CRAWL_PIECE, CRAWL_TICK_S = 1024, 0.05  # ~20 KB/s
STEADY_PIECE, STEADY_TICK_S = 4096, 0.01  # ~400 KB/s, less on Windows' coarser timer

_RANGE = re.compile(r"bytes=(\d+)-")


class Pace(enum.Enum):
    """How one connection sends its body, after its first `fast` bytes."""

    # The rest at once.
    WHOLE = "whole"
    # Nothing more, until the server closes: the connection went silent.
    STALL = "stall"
    # The rest a piece per crawl tick: a connection gone bad.
    CRAWL = "crawl"
    # The whole body a piece per steady tick, from its first byte: a slow line.
    STEADY = "steady"


@dataclass(frozen=True)
class Connection:
    """One connection's body: `fast` bytes at once, then the rest as `pace` says."""

    pace: Pace
    fast: int = 0


class Ranges(enum.Enum):
    """What the server does with a Range request."""

    # A 206 with the bytes asked for.
    HONORED = "honored"
    # A 200 with the whole body, as a server without range support answers.
    IGNORED = "ignored"
    # A 206 of the right bytes whose size isn't the file's: it changed upstream.
    OTHER_SIZE = "other-size"


class Route(enum.Enum):
    """Where the file's URL leads."""

    # Straight to the file.
    DIRECT = "direct"
    # A 302 to a signed CDN link, as Hugging Face's resolve URLs do. Only the
    # newest link works: an older one answers 403, as an expired one would.
    SIGNED_REDIRECT = "signed-redirect"


@dataclass(frozen=True)
class Request:
    """A request the server got: its path and its Range header, if any."""

    path: str
    range: str | None


class ResumeServer:
    """Serves `data` at <url>/<name>; the nth connection to the file plays `connections[n]`.

    The last connection's play repeats for any connection after it.
    """

    def __init__(
        self,
        name: str,
        data: bytes,
        connections: list[Connection],
        ranges: Ranges = Ranges.HONORED,
        route: Route = Route.DIRECT,
    ):
        self.name, self.data = name, data
        self.connections, self.ranges, self.route = connections, ranges, route
        self.requests: list[Request] = []
        self.closing = threading.Event()
        self._served = 0  # bodies started, which picks each one's Connection
        self._signed = 0  # CDN links handed out; only the newest works
        self._lock = threading.Lock()
        self._http = _Server(self)
        self._thread = threading.Thread(
            target=self._http.serve_forever, name="resume-server", daemon=True
        )
        self._thread.start()

    @property
    def url(self) -> str:
        host, port = self._http.server_address[:2]
        return f"http://{host}:{port}"

    def sign(self) -> str:
        """A new CDN link for the file; it makes every older one expire."""
        with self._lock:
            self._signed += 1
            return f"/cdn/{self.name}?token={self._signed}"

    def signed_link_works(self, token: str) -> bool:
        with self._lock:
            return token == str(self._signed)

    def next_connection(self) -> Connection:
        with self._lock:
            play = self.connections[min(self._served, len(self.connections) - 1)]
            self._served += 1
            return play

    def close(self) -> None:
        self.closing.set()  # ends a stalled or trickling body still being sent
        self._http.shutdown()
        self._http.server_close()
        self._thread.join()


class _Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, stand_in: ResumeServer):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.stand_in = stand_in


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _Server

    def log_message(self, format, *args):  # noqa: A002  (the base class's name)
        pass  # keeps pytest's output to the test's own

    def do_GET(self):
        stand_in = self.server.stand_in
        stand_in.requests.append(Request(self.path, self.headers.get("Range")))
        url = urlsplit(self.path)
        if url.path == f"/{stand_in.name}" and stand_in.route is Route.SIGNED_REDIRECT:
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", stand_in.sign())
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if url.path == f"/cdn/{stand_in.name}" and stand_in.route is Route.SIGNED_REDIRECT:
            token = parse_qs(url.query).get("token", [""])[0]
            if not stand_in.signed_link_works(token):
                self.send_error(HTTPStatus.FORBIDDEN)
                return
        elif url.path != f"/{stand_in.name}":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self._send_body(stand_in)

    def _send_body(self, stand_in: ResumeServer) -> None:
        data, size = stand_in.data, len(stand_in.data)
        asked = _RANGE.fullmatch(self.headers.get("Range") or "")
        if asked and stand_in.ranges is not Ranges.IGNORED:
            start = int(asked[1])
            told = size + 1 if stand_in.ranges is Ranges.OTHER_SIZE else size
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Range", f"bytes {start}-{size - 1}/{told}")
        else:
            start = 0
            self.send_response(HTTPStatus.OK)
        body = data[start:]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        play = stand_in.next_connection()
        try:
            self.wfile.write(body[: play.fast])
            self.wfile.flush()
            rest = body[play.fast :]
            if play.pace is Pace.WHOLE:
                self.wfile.write(rest)
            elif play.pace is Pace.STALL:
                stand_in.closing.wait()
            else:
                piece, tick = (
                    (CRAWL_PIECE, CRAWL_TICK_S)
                    if play.pace is Pace.CRAWL
                    else (STEADY_PIECE, STEADY_TICK_S)
                )
                for at in range(0, len(rest), piece):
                    if stand_in.closing.wait(tick):
                        return
                    self.wfile.write(rest[at : at + piece])
                    self.wfile.flush()
        except ConnectionError:
            pass  # the client dropped this connection, as a reconnect does
