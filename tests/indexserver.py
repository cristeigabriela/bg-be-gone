"""A stand-in package index on this machine, for GPU setup tests.

It serves simple-index pages (PEP 503) and the files they link, the way AMD's
index does: each project's page redirects to another folder, and its links
are relative to that one. A test builds the wheels and the lock that pins
them (make_wheel, write_lock), so the hashes are real.
"""

from __future__ import annotations

import enum
import hashlib
import http.server
import io
import threading
import zipfile
from http import HTTPStatus
from pathlib import Path

# Body.SLOW's pace: a piece this size, then a tick's pause.
SLOW_PIECE = 4096
SLOW_TICK_S = 0.01


class Body(enum.Enum):
    """How the server sends a file."""

    WHOLE = "whole"
    SLOW = "slow"  # a piece per tick, so a cancel lands mid-file


class IndexServer:
    """Serves the files in `files` (name: bytes) under <url>/simple/<project>/."""

    def __init__(self, files: dict[str, bytes], body: Body = Body.WHOLE):
        self.files = files
        self.body = body
        self.requests: list[str] = []
        self.closing = threading.Event()
        self._http = _Server(self)
        self._thread = threading.Thread(target=self._http.serve_forever, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        host, port = self._http.server_address[:2]
        return f"http://{host}:{port}/simple/"

    def close(self) -> None:
        self.closing.set()
        self._http.shutdown()
        self._http.server_close()

    def page(self, project: str) -> bytes:
        links = [
            f'<a href="{name}">{name}</a>'
            for name in sorted(self.files)
            if _project(name) == project
        ]
        return ("<html><body>" + "\n".join(links) + "</body></html>").encode()


def _project(filename: str) -> str:
    """The normalized project a wheel's file name is for."""
    return filename.split("-")[0].replace("_", "-").lower()


class _Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, owner: IndexServer):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.owner = owner


class _Handler(http.server.BaseHTTPRequestHandler):
    server: _Server

    def log_message(self, format, *args):  # noqa: A002 - the base class's name
        pass

    def do_GET(self):  # noqa: N802 - http.server's name
        owner = self.server.owner
        owner.requests.append(self.path)
        parts = [p for p in self.path.split("/") if p]
        # /simple/<project>/ moves to /moved/<project>/, as AMD's index does.
        if len(parts) == 2 and parts[0] == "simple":
            self.send_response(HTTPStatus.MOVED_PERMANENTLY)
            self.send_header("Location", f"/moved/{parts[1]}/")
            self.end_headers()
            return
        if len(parts) == 2 and parts[0] == "moved":
            self._send(owner.page(parts[1]), Body.WHOLE)
            return
        if len(parts) == 3 and parts[0] == "moved" and parts[2] in owner.files:
            self._send(owner.files[parts[2]], owner.body)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def _send(self, data: bytes, body: Body):
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if body is Body.WHOLE:
            self.wfile.write(data)
            return
        for start in range(0, len(data), SLOW_PIECE):
            if self.server.owner.closing.wait(SLOW_TICK_S):
                return
            try:
                self.wfile.write(data[start : start + SLOW_PIECE])
            except OSError:
                return  # the client hung up: a cancel


def make_wheel(package_dir: Path, name: str, version: str, padding: int = 0) -> tuple[str, bytes]:
    """A wheel holding `package_dir` as package `name`: (file name, bytes).

    `padding` bytes of filler make it big enough to cancel mid-download.
    Entries carry a fixed date, so the same input gives the same bytes.
    """
    dist = f"{name}-{version}"
    files: dict[str, bytes] = {}
    for path in sorted(package_dir.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            files[f"{name}/{path.relative_to(package_dir).as_posix()}"] = path.read_bytes()
    if padding:
        files[f"{name}/filler.bin"] = bytes(padding)
    files[f"{dist}.dist-info/METADATA"] = (
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    ).encode()
    files[f"{dist}.dist-info/WHEEL"] = (
        b"Wheel-Version: 1.0\nGenerator: indexserver\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    )
    record = [f"{n},," for n in files] + [f"{dist}.dist-info/RECORD,,"]
    files[f"{dist}.dist-info/RECORD"] = ("\n".join(record) + "\n").encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for entry, data in files.items():
            info = zipfile.ZipInfo(entry, date_time=(2026, 1, 1, 0, 0, 0))
            z.writestr(info, data)
    return f"{dist}-py3-none-any.whl", buffer.getvalue()


def write_lock(
    path: Path,
    index_url: str,
    pins: dict[str, tuple[str, bytes]],
    extra_headers: tuple[str, ...] = (),
) -> Path:
    """A lock pinning each wheel in `pins` ({name==version: (file, bytes)}) by its real hash."""
    lines = [
        f"# Index-Url: {index_url}",
        f"# Download-Bytes: {sum(len(data) for _, data in pins.values())}",
    ]
    lines += [f"# {h}" for h in extra_headers]
    for pin, (_, data) in pins.items():
        lines += [f"{pin} \\", f"    --hash=sha256:{hashlib.sha256(data).hexdigest()}"]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path
