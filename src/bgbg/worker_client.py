"""The window's side of the worker: its process, its pipe, and the requests still out.

The window runs on the system Python with PyGObject, the worker in its own
environment, and they speak line-delimited JSON (see worker.py's docstring).
This module owns the frontend half: starting the process, writing requests
in order, reading replies off the main loop, and keeping each request by id
until its last reply.

It imports no GTK: the caller hands Worker the function that posts a reply
to its main loop, so the client can be tested over a real pipe on its own.
What a reply means to the window stays in app.Window.
"""

from __future__ import annotations

import json
import logging
import subprocess
import threading
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar

_log = logging.getLogger("bgbg")

# How long shutting the worker down waits for its "exiting" reply: past its
# own wait for a batch result being written (5 s), with room to say so.
_WORKER_EXIT_WAIT_S = 8

Message = dict[str, Any]
Handler = Callable[[Message], object]
# Posts handler(message) to the window's main loop, from the reader thread.
Dispatch = Callable[[Handler, Message], None]


def reason_text(exc: BaseException) -> str:
    """The OS's own words for an OSError, else the exception's first line."""
    if isinstance(exc, OSError) and exc.strerror:
        return exc.strerror
    return (str(exc).splitlines() or [type(exc).__name__])[0]


def exit_code_text(code: int) -> str:
    """An exit code as people look it up: a negative one names the signal,
    and a Windows crash code (above 255) reads in hex."""
    if code < 0:
        return "%d (killed by signal %d)" % (code, -code)
    if code > 255:
        return "0x%08X" % code
    return str(code)


@dataclass(frozen=True)
class Launch:
    """How to start the worker process."""

    python: str  # the worker environment's interpreter
    script: str  # worker.py, or a stand-in for it
    log_path: str  # where its stderr goes: the app's log
    env: dict[str, str] | None  # its environment; None inherits the window's
    creationflags: int  # Popen's, e.g. no console window on Windows


class Worker:
    """Owns the worker subprocess and dispatches replies to the main loop.

    When the process ends on its own (a crash, a failed start), the window
    gets a ``{"type": "worker_exited", "code": N}`` message, as if the worker
    had sent it.
    """

    def __init__(
        self, launch: Launch, dispatch: Dispatch, on_message: Handler, first_id: int = 1
    ) -> None:
        self._dispatch = dispatch
        self._on_message = on_message
        # A restarted worker continues the old one's ids, so a late reply or
        # a request still tracked from before can never match a new request.
        self._next_id = first_id
        self._closing = False
        self._exiting = threading.Event()  # set by the worker's "exiting" reply
        self._exit_reply: Message | None = None
        self.ok = False
        self.error: str | None = None
        # Requests sent before the worker's "ready", in order; None once it came.
        self._queued: list[Message] | None = []
        try:
            self._logf = open(launch.log_path, "a")
            self.proc = subprocess.Popen(
                [launch.python, launch.script],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._logf,
                text=True,
                bufsize=1,
                creationflags=launch.creationflags,
                env=launch.env,
            )
            threading.Thread(target=self._reader, daemon=True).start()
            self.ok = True
        except OSError as e:
            self.error = reason_text(e)
            _log.error("starting the worker %s %s failed", launch.python, launch.script, exc_info=e)

    def _reader(self) -> None:
        stdout = self.proc.stdout
        assert stdout is not None, "Popen was asked for a stdout pipe"
        for line in stdout:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                msg = None
            if not isinstance(msg, dict):
                # Every reply is an object. The worker keeps this pipe for replies
                # (worker._claim_stdout), so anything else is worth a line in the log.
                _log.warning("the worker wrote a line that isn't a reply: %.200r", line)
                continue
            if msg.get("type") == "exiting":
                # Its last reply, which shutdown() waits for, off the main loop.
                self._exit_reply = msg
                self._exiting.set()
                continue
            self._dispatch(self._on_message, msg)
        # stdout closes when the process ends: say so, unless we asked it to.
        # From here on nothing is sent: no reply would ever come.
        code = self.proc.wait()
        self.ok = False
        if not self._closing:
            self._dispatch(self._on_message, {"type": "worker_exited", "code": code})

    @property
    def pid(self) -> int | None:
        """The worker's process id; None when it never started."""
        proc = getattr(self, "proc", None)  # set only once Popen succeeded
        return proc.pid if proc is not None else None

    @property
    def next_id(self) -> int:
        return self._next_id

    def send(self, req: Message) -> int:
        """Send `req` with an id of its own; return the id, or -1 when the
        worker isn't there to answer (never started, exited, or its pipe broke)."""
        if not self.ok:
            return -1
        rid = self._next_id
        self._next_id += 1
        req["id"] = rid
        self._post(req)
        if not self.ok:
            return -1  # writing it found the pipe broken
        return rid

    def cancel(self, rid: int) -> None:
        """Ask the worker to stop request `rid`: running, or skipped when it
        comes up. Written as is, since send() would give it an id of its own,
        and here the id names the target."""
        if not self.ok:
            return
        self._post({"op": "cancel", "id": rid})

    def _post(self, message: Message) -> None:
        """Write `message` now, or hold it until "ready", in order: a cancel
        sent that early waits behind the request it names."""
        if self._queued is not None:
            self._queued.append(message)
        else:
            self._write(message)

    def _write(self, req: Message) -> None:
        stdin = self.proc.stdin
        assert stdin is not None, "Popen was asked for a stdin pipe"
        try:
            stdin.write(json.dumps(req) + "\n")
            stdin.flush()
        except (OSError, ValueError):  # ValueError: the pipe is already closed
            self.ok = False  # the reader reports the exit itself

    def started(self) -> None:
        """The worker sent "ready": send what waited for it."""
        queued, self._queued = self._queued or [], None
        for req in queued:
            self._write(req)

    def shutdown(self) -> None:
        """Ask the worker to exit, and wait for its "exiting": a batch result
        being written gets its name first, or its part file is deleted."""
        if not self.ok:
            return
        self._closing = True
        stdin = self.proc.stdin
        assert stdin is not None, "Popen was asked for a stdin pipe"
        try:
            stdin.write('{"op":"shutdown"}\n')
            stdin.flush()
        except (OSError, ValueError):  # ValueError: the pipe is already closed
            pass
        if not self._exiting.wait(_WORKER_EXIT_WAIT_S):
            _log.warning("the worker didn't say it was exiting in %d s", _WORKER_EXIT_WAIT_S)
        elif self._exit_reply is not None and self._exit_reply.get("part_left"):
            _log.warning("the worker exited mid-write; its log names the part file left")
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.terminate()


class Tracked(Protocol):
    """What Requests keeps for a request: at least what it is for."""

    @property
    def job(self) -> Hashable: ...


T = TypeVar("T", bound=Tracked)


class Requests(Generic[T]):
    """Every request sent to the worker until its last reply, by id.

    A request given up on (abandon) moves aside: its late replies are to be
    dropped, but it is still kept until it ends, so whatever it holds (a
    temporary input) can be cleaned up then.
    """

    def __init__(self) -> None:
        self._live: dict[int, T] = {}
        self._abandoned: dict[int, T] = {}

    def add(self, rid: int, request: T) -> None:
        self._live[rid] = request

    def get(self, rid: int) -> T | None:
        """The live request `rid`, or None: never sent, ended, or abandoned."""
        return self._live.get(rid)

    def end(self, rid: int) -> T | None:
        """Forget live request `rid` at its last reply; None if it wasn't live."""
        return self._live.pop(rid, None)

    def has(self, *jobs: Hashable) -> bool:
        return any(req.job in jobs for req in self._live.values())

    def rids(self, *jobs: Hashable) -> list[int]:
        return [rid for rid, req in self._live.items() if req.job in jobs]

    def any_live(self) -> bool:
        return bool(self._live)

    def live_count(self) -> int:
        """How many requests are awaited: sent, not ended, not abandoned."""
        return len(self._live)

    def abandon(self, rids: Iterable[int]) -> None:
        """Move live requests `rids` aside: their replies are no longer awaited."""
        for rid in rids:
            self._abandoned[rid] = self._live.pop(rid)

    def is_abandoned(self, rid: int) -> bool:
        return rid in self._abandoned

    def end_abandoned(self, rid: int) -> T:
        """Forget abandoned request `rid` at its last reply."""
        return self._abandoned.pop(rid)

    def drop_abandoned(self) -> list[T]:
        """Forget every abandoned request, which a new worker will never answer."""
        dropped = list(self._abandoned.values())
        self._abandoned.clear()
        return dropped

    def drop_all(self) -> list[T]:
        """Forget every request, live or abandoned: nothing will answer them now."""
        dropped = list(self._live.values()) + list(self._abandoned.values())
        self._live.clear()
        self._abandoned.clear()
        return dropped
