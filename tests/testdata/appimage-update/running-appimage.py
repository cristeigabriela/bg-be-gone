#!/usr/bin/env python3
"""A stand-in running AppImage for tests/test_appimage_update.py.

It holds its own file open, as the AppImage runtime holds the image it mounts,
under whatever name it was started by. Each line on stdin asks it for the
sha256 of the file it holds; it answers on stdout, and waits for the next.
"""

import hashlib
import sys

held = open(sys.argv[0], "rb")  # noqa: SIM115 - held until the process ends
print("running", flush=True)
for _ in sys.stdin:
    held.seek(0)
    print(hashlib.sha256(held.read()).hexdigest(), flush=True)
