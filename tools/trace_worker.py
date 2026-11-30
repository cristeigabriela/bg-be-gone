"""Run the worker as the window does, and keep every line each way in a trace.

    BGBG_WORKER=tools/trace_worker.py BGBG_TRACE=run.jsonl  (then start the app)
    python tools/trace_worker.py --compare A.jsonl B.jsonl [--root A_DIR B_DIR]

The window starts BGBG_WORKER with the worker's Python. This script starts the
real worker, src/bgbg/worker.py, with that same Python, and passes stdin and
stdout through, byte for byte, a line at a time. Each line is also appended to
BGBG_TRACE as {"to": "worker" or "window", "line": ...}.

--compare says whether two traces hold the same conversation: the same lines,
in order, once each run's own folder (--root, e.g. its BGBG_TMPDIR) and the
timings ("seconds") are taken out. Two runs of one scripted session before and
after a change should compare equal.
"""

from __future__ import annotations

import argparse
import enum
import json
import os
import subprocess
import sys
import threading
from typing import Any

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(REPO, "src", "bgbg", "worker.py")
# Reply fields that measure time, so differ between two runs of the same session.
TIMINGS = {"seconds"}


class Comparison(enum.Enum):
    """Whether two traces hold the same conversation."""

    SAME = "same"
    DIFFERENT = "different"


class Trace:
    """BGBG_TRACE, appended one JSON line per line passed through."""

    def __init__(self, path: str) -> None:
        self._file = open(path, "a", encoding="utf-8")
        self._lock = threading.Lock()

    def add(self, to: str, raw: bytes) -> None:
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        with self._lock:
            self._file.write(json.dumps({"to": to, "line": line}) + "\n")
            self._file.flush()


def relay() -> None:
    """Be the worker for the window: run the real one, and trace both directions."""
    trace = Trace(os.environ["BGBG_TRACE"])
    # No console window of its own on Windows, as the window starts the worker.
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    child = subprocess.Popen(
        [sys.executable, WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, creationflags=flags
    )
    to_child, from_child = child.stdin, child.stdout
    assert to_child is not None and from_child is not None, "both were asked for as pipes"

    def to_worker() -> None:
        for raw in sys.stdin.buffer:
            trace.add("worker", raw)
            to_child.write(raw)
            to_child.flush()
        to_child.close()

    threading.Thread(target=to_worker, daemon=True).start()
    for raw in from_child:
        trace.add("window", raw)
        sys.stdout.buffer.write(raw)
        sys.stdout.buffer.flush()
    # The worker closed stdout, so it is exiting: end with its code, as it would.
    # os._exit, as the worker's own exit does: the stdin thread may still hold
    # stdin's lock, and an ordinary exit then aborts waiting for it.
    os._exit(child.wait())


def _normalized(value: Any, roots: list[str]) -> Any:
    """`value` with each run's own folder replaced by <root> and timings dropped."""
    if isinstance(value, dict):
        return {k: _normalized(v, roots) for k, v in value.items() if k not in TIMINGS}
    if isinstance(value, list):
        return [_normalized(v, roots) for v in value]
    if isinstance(value, str):
        text = value.replace("\\", "/")
        for root in roots:
            text = text.replace(root, "<root>")
        return text
    return value


def _conversation(path: str, root: str | None) -> list[tuple[str, Any]]:
    """The lines of trace `path`, each as (who it went to, its message normalized)."""
    roots = [root.replace("\\", "/")] if root else []
    lines = []
    with open(path, encoding="utf-8") as f:
        for entry in map(json.loads, f):
            try:
                message = json.loads(entry["line"])
            except ValueError:
                message = entry["line"]
            lines.append((entry["to"], _normalized(message, roots)))
    return lines


def compare(a: str, b: str, roots: tuple[str | None, str | None]) -> Comparison:
    """Whether two traces hold the same conversation; prints where they first differ."""
    first, second = _conversation(a, roots[0]), _conversation(b, roots[1])
    # Not strict: a trace that runs longer is told apart below, after the shared lines.
    for i, (x, y) in enumerate(zip(first, second, strict=False)):
        if x != y:
            print(f"line {i + 1} differs:\n  {a}: {x}\n  {b}: {y}")
            return Comparison.DIFFERENT
    if len(first) != len(second):
        print(f"{a} has {len(first)} lines, {b} has {len(second)}")
        return Comparison.DIFFERENT
    print(f"the same conversation: {len(first)} lines")
    return Comparison.SAME


def main() -> None:
    if len(sys.argv) == 1:
        relay()
    parser = argparse.ArgumentParser(description="Compare two traces of the worker's pipe.")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"), required=True)
    parser.add_argument(
        "--root",
        nargs=2,
        metavar=("A_DIR", "B_DIR"),
        default=(None, None),
        help="each run's own folder, e.g. its BGBG_TMPDIR",
    )
    args = parser.parse_args()
    a, b = args.compare
    sys.exit(0 if compare(a, b, tuple(args.root)) is Comparison.SAME else 1)


if __name__ == "__main__":
    main()
