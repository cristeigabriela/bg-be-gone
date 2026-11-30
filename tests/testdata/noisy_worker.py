"""Run the worker with a library that writes to stdout while it works.

Usage: python noisy_worker.py <src/bgbg>

Before each frames request runs, it prints a bare JSON number, then writes
text with no newline, once through Python and once through the C runtime's
fd 1, as a native library would. None of it may reach the replies' pipe.
"""

import os
import sys

sys.path.insert(0, sys.argv[1])
import worker  # noqa: E402  (prepares the process first, as the worker does)

NOISE = "noise from a library, with no newline"
_frames = worker._HANDLERS["frames"]


def _noisy_frames(req):
    print(42, flush=True)
    sys.stdout.write(NOISE)
    sys.stdout.flush()
    os.write(1, NOISE.encode())
    _frames(req)


worker._HANDLERS["frames"] = _noisy_frames
worker.main()
