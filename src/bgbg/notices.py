"""Notices that need an answer: what each dialog says, and showing them one at a time, each once.

Four kinds of failure stop the user with an `Adw.AlertDialog` instead of a toast:

- **A failed update** (winupdate.py): what went wrong, that the old version
  still runs, and Setup's log for a bug report.
- **PyTorch couldn't be added,** by Setup's PyTorch task or an update: why,
  and what keeps BiRefNet running meanwhile. GPU support tries again.
- **A GPU fault** moved a model to the CPU: Restart starts a new worker, which
  tries the GPU again.
- **A failed save:** Try again, or the log.

`NoticeQueue` shows them one at a time, in `ORDER`:

- **Never over another dialog.** The window waits for any dialog on screen
  ("What's new", the update dialog, GPU support) to close first.
- **After the launch's own dialogs.** The queue's gate opens at its step in
  the launch (whatsnew.LaunchQueue): after the first-run setup and "What's
  new", before the update banner.
- **Each failure once.** A notice with a key shows once for it: a failed
  PyTorch install across launches (its key is saved), a GPU fault for the
  worker it happened in.

Standard library only, so it's tested without GTK. noticedialogs.py draws it.
"""

from __future__ import annotations

import enum
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

# settings.json's list of the keys of notices shown in earlier sessions.
SHOWN_KEY = "notices_shown"
# How many of those it keeps: a failure older than this many others won't come back.
SHOWN_KEPT = 20

# The responses' ids.
CLOSE = "close"
GPU_SUPPORT = "gpu-support"
RESTART = "restart"
TRY_AGAIN = "try-again"
OPEN_LOG = "open-log"


class Kind(enum.Enum):
    """What a notice is about."""

    UPDATE_FAILED = "update-failed"
    PYTORCH_FAILED = "pytorch-failed"
    GPU_FAULT = "gpu-fault"
    SAVE_FAILED = "save-failed"


# Which shows first when several wait: the launch's own news, then the session's.
ORDER = (Kind.UPDATE_FAILED, Kind.PYTORCH_FAILED, Kind.GPU_FAULT, Kind.SAVE_FAILED)


class Remember(enum.Enum):
    """How long a notice's key keeps it from showing again."""

    SESSION = "session"  # this window's life: a GPU fault, for the worker it hit
    ALWAYS = "always"  # saved: a failed PyTorch install, shown once across launches


class Look(enum.Enum):
    """A response's look: libadwaita's suggested style is blue and always labeled."""

    PLAIN = "plain"
    SUGGESTED = "suggested"


@dataclass(frozen=True)
class Response:
    """One button: its id, its label, its look, and what it does (None: it only closes)."""

    id: str
    label: str
    look: Look = Look.PLAIN
    act: Callable[[], None] | None = field(default=None, compare=False)


@dataclass(frozen=True)
class Notice:
    """One dialog: what it's about, its key, its text and its buttons, left to right.

    Escape and the window's close act as `CLOSE`.
    """

    kind: Kind
    heading: str
    body: str
    responses: tuple[Response, ...]
    key: str | None = None  # None: shown every time, as each failed save is
    remember: Remember = Remember.SESSION

    @property
    def suggested(self) -> str | None:
        return next((r.id for r in self.responses if r.look is Look.SUGGESTED), None)

    def answer(self, response: str) -> None:
        """Run what the button with id ``response`` does; Escape is CLOSE."""
        for candidate in self.responses:
            if candidate.id == response and candidate.act is not None:
                candidate.act()


# ---------------------------------------------------------------------------
# What each one says
# ---------------------------------------------------------------------------


def _sentence(text: str) -> str:
    """``text`` as a sentence: a capital first, one full stop last."""
    text = text.strip().rstrip(".")
    return text[:1].upper() + text[1:] + "." if text else ""


def update_failed(
    version: str,
    running: str,
    why: str,
    setup_log: str | None,
    try_again: Callable[[], None],
    open_log: Callable[[], None],
) -> Notice:
    """The update to ``version`` didn't install: why, that ``running`` still runs, and the log."""
    lines = [_sentence(why), f"bg-be-gone {running} still runs, as before."]
    if setup_log:
        lines.append(f"Setup's log, for a bug report: {setup_log}")
    responses = [Response(CLOSE, "Close")]
    if setup_log:
        responses.append(Response(OPEN_LOG, "Open log", act=open_log))
    responses.append(Response(TRY_AGAIN, "Try again", Look.SUGGESTED, try_again))
    return Notice(
        Kind.UPDATE_FAILED,
        f"bg-be-gone {version} couldn't be installed",
        "\n\n".join(lines),
        tuple(responses),
    )


def update_failed_why(exit_code: int, reason: str, log_reason: str) -> str:
    """Why an update failed, in words: the helper's own reason, Setup's log's, or its exit code."""
    if reason:
        return reason
    if log_reason:
        return log_reason
    return f"Setup stopped with exit code {exit_code}"


def pytorch_failed(
    reason: str, runs_on: str | None, open_gpu_support: Callable[[], None], key: str
) -> Notice:
    """PyTorch couldn't be added: why, and what runs BiRefNet meanwhile.

    Args:
        runs_on: what ONNX Runtime runs on, as GPU support names it ("DirectML"); None if unknown.
    """
    where = f"ONNX Runtime on {runs_on}" if runs_on else "ONNX Runtime"
    body = (
        f"Adding it failed: {_sentence(reason)}\n\n"
        f"BiRefNet keeps running meanwhile, with {where}. GPU support can try again."
    )
    return Notice(
        Kind.PYTORCH_FAILED,
        "PyTorch couldn't be added",
        body,
        (
            Response(CLOSE, "Close"),
            Response(GPU_SUPPORT, "GPU support…", Look.SUGGESTED, open_gpu_support),
        ),
        key,
        Remember.ALWAYS,
    )


def gpu_fault(what: str, reason: str, restart: Callable[[], None], worker: int) -> Notice:
    """A GPU fault moved ``what`` to the CPU, in worker ``worker`` (this window's count of them)."""
    body = (
        f"The GPU failed ({reason}), so {what} runs on the CPU, more slowly, until "
        "bg-be-gone restarts.\n\n"
        "Restarting starts its background process again, which tries the GPU again. "
        "Your images stay open, and a running job finishes first."
    )
    return Notice(
        Kind.GPU_FAULT,
        f"{what} moved to the CPU",
        body,
        (
            Response(CLOSE, "Keep going on the CPU"),
            Response(RESTART, "Restart bg-be-gone", Look.SUGGESTED, restart),
        ),
        f"gpu-fault:{worker}:{what}",
    )


def save_failed(
    heading: str, reason: str, try_again: Callable[[], None], open_log: Callable[[], None]
) -> Notice:
    """A save failed: ``heading`` says what ("Couldn't save cat.png"), ``reason`` why."""
    return Notice(
        Kind.SAVE_FAILED,
        heading,
        _sentence(reason),
        (
            Response(CLOSE, "Close"),
            Response(OPEN_LOG, "Open log", act=open_log),
            Response(TRY_AGAIN, "Try again", Look.SUGGESTED, try_again),
        ),
    )


# ---------------------------------------------------------------------------
# One at a time
# ---------------------------------------------------------------------------


class Gate(enum.Enum):
    """Whether the launch's own dialogs are over."""

    CLOSED = "closed"  # the first-run setup or "What's new" may still come
    OPEN = "open"


class Screen(enum.Enum):
    """Whether another dialog is on screen."""

    FREE = "free"
    BUSY = "busy"


class Added(enum.Enum):
    QUEUED = "queued"
    SEEN = "seen"  # shown already for its key, or waiting already


class Activity(enum.Enum):
    IDLE = "idle"  # nothing shows, and nothing waits
    ACTIVE = "active"


class NoticeQueue:
    """The notices waiting, and which ones have shown.

    The window asks `next` whenever a dialog closes or a notice comes; it
    gets one only with the gate open, the screen free and none showing.
    """

    def __init__(self, shown_before: Iterable[str] = ()):
        """
        Args:
            shown_before: the saved keys of notices earlier sessions showed (SHOWN_KEY).
        """
        saved = list(shown_before)
        self.gate = Gate.CLOSED
        self.showing: Notice | None = None
        self._waiting: list[Notice] = []
        self._shown: set[str] = set(saved)
        self._saved: list[str] = saved[-SHOWN_KEPT:]

    def add(self, notice: Notice) -> Added:
        if notice.key is not None and (
            notice.key in self._shown
            or any(waiting.key == notice.key for waiting in self._waiting)
            or (self.showing is not None and self.showing.key == notice.key)
        ):
            return Added.SEEN
        self._waiting.append(notice)
        return Added.QUEUED

    def open(self) -> None:
        self.gate = Gate.OPEN

    def next(self, screen: Screen) -> Notice | None:
        """The notice to show now, marked as shown; None when it must wait, or none waits."""
        if self.gate is Gate.CLOSED or screen is Screen.BUSY or self.showing is not None:
            return None
        if not self._waiting:
            return None
        # By ORDER, then in the order they came.
        notice = min(self._waiting, key=lambda n: ORDER.index(n.kind))
        self._waiting.remove(notice)
        self.showing = notice
        if notice.key is not None:
            self._shown.add(notice.key)
            if notice.remember is Remember.ALWAYS:
                self._saved = [*self._saved, notice.key][-SHOWN_KEPT:]
        return notice

    def closed(self) -> None:
        """The notice showing closed."""
        self.showing = None

    @property
    def activity(self) -> Activity:
        """Whether a notice shows or waits: the launch's step ends once none does."""
        return Activity.IDLE if self.showing is None and not self._waiting else Activity.ACTIVE

    def saved(self) -> list[str]:
        """The keys to save in SHOWN_KEY: the ones shown that stay shown across launches."""
        return list(self._saved)
