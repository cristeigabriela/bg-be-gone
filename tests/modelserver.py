"""A stand-in, on this machine, for the server rembg downloads its models from.

rembg fetches a model from GitHub on its first use. A test of that first use
serves the model from here instead, through testdata/local_download_worker.py,
so it never depends on what GitHub answers. The body comes whole, cut short or
slowly, as a real connection's can.
"""

import enum
import http.server
import threading
from http import HTTPStatus
from pathlib import Path

# Body.SLOW's pace: a piece this size, then a tick's pause. The whole of
# u2netp (~4.5 MB) takes ~45 s like this, so a cancel always lands mid-body.
SLOW_PIECE = 1024
SLOW_TICK_S = 0.01


class Body(enum.Enum):
    """How the server sends the model."""

    # All of it, its length announced.
    WHOLE = "whole"
    # Its whole length announced, then half the bytes and a close: a dropped
    # connection, which the client can tell from the missing bytes.
    CUT_SHORT_SIZED = "cut-short-sized"
    # No length announced, then half the bytes and a close: the body seems to
    # end normally, and only the model's hash shows the damage.
    CUT_SHORT_UNSIZED = "cut-short-unsized"
    # All of it, its length announced, a piece per tick, as over a slow link.
    SLOW = "slow"


class ModelServer:
    """Serves `model` at <url>/<its file name>, sending its body as `body` says."""

    def __init__(self, model: Path, body: Body):
        self.name = model.name
        self.data = model.read_bytes()
        self.body = body
        # Every path asked for, in order, so a test can tell the model came from here.
        self.requests: list[str] = []
        self.closing = threading.Event()
        self._http = _Server(self)
        self._thread = threading.Thread(target=self._http.serve_forever,
                                         name="model-server", daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        host, port = self._http.server_address[:2]
        return f"http://{host}:{port}"

    def close(self) -> None:
        self.closing.set()              # ends a slow body still being sent
        self._http.shutdown()
        self._http.server_close()
        self._thread.join()


class _Server(http.server.ThreadingHTTPServer):
    """The HTTP server, holding the ModelServer its handlers answer for."""

    def __init__(self, stand_in: ModelServer):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.stand_in = stand_in


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _Server

    def log_message(self, format, *args):  # noqa: A002  (the base class's name)
        pass                               # keeps pytest's output to the test's own

    def do_GET(self):
        stand_in = self.server.stand_in
        stand_in.requests.append(self.path)
        if self.path.rsplit("/", 1)[-1] != stand_in.name:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        data, body = stand_in.data, stand_in.body
        if body is Body.CUT_SHORT_UNSIZED:
            # HTTP/1.0 with no length: the close is what ends the body.
            self.protocol_version = "HTTP/1.0"
        self.send_response(HTTPStatus.OK)
        if body is not Body.CUT_SHORT_UNSIZED:
            self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            if body in (Body.CUT_SHORT_SIZED, Body.CUT_SHORT_UNSIZED):
                self.wfile.write(data[: len(data) // 2])
                self.close_connection = True
            elif body is Body.SLOW:
                for start in range(0, len(data), SLOW_PIECE):
                    if stand_in.closing.wait(SLOW_TICK_S):
                        return
                    self.wfile.write(data[start:start + SLOW_PIECE])
            else:
                self.wfile.write(data)
        except ConnectionError:
            pass                        # the client stopped reading, as a cancel does
