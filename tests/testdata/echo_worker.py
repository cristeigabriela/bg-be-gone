"""A stand-in worker that answers every request with what it got.

Usage: python echo_worker.py

Each line it reads comes back as {"type": "got", "message": <the line's JSON>}.
Three ops do more:
- "noise": first a line that isn't a reply (a bare 42), then the answer.
- "exit": exits with the request's "code", as a crash would.
- "shutdown": says "exiting", as the real worker does last, and exits.
"""

import json
import sys

for line in sys.stdin:
    message = json.loads(line)
    op = message.get("op")
    if op == "shutdown":
        print(json.dumps({"type": "exiting", "part_left": False}), flush=True)
        sys.exit(0)
    if op == "exit":
        sys.exit(message["code"])
    if op == "noise":
        print(42, flush=True)
    print(json.dumps({"type": "got", "message": message}), flush=True)
