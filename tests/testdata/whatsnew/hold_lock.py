"""Hold an install's lock until killed: a session that dies while it holds the lock.

tests/test_whatsnew.py starts it with the lock file's path, waits for "held",
then kills it by its PID.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src" / "bgbg"))

import whatsnew  # noqa: E402

with whatsnew.locked(Path(sys.argv[1])):
    print("held", flush=True)
    sys.stdin.read()  # until killed, or until the test closes stdin
