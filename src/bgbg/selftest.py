"""The start-up check that CI and the smoke tests run: does the worker come up?

With BGBG_SELFTEST set to a file path, the app writes the worker's "ready"
message (or why it never came) there as JSON, then quits.
"""

import json
import os

# Where the result goes; None when this isn't a self-test.
PATH = os.environ.get("BGBG_SELFTEST")


TIMEOUT_S = 300  # generous: ready took 9 s locally; CI runners are slower


def finish(win, result):
    """Write the self-test's `result` where BGBG_SELFTEST says, and close `win`."""
    assert PATH is not None, "only a self-test finishes one"
    result = dict(result, opened=win.get_application().opened)
    # Written aside and renamed, so a watcher never reads half a file.
    with open(PATH + ".part", "w", encoding="utf-8") as f:
        json.dump(result, f)
    os.replace(PATH + ".part", PATH)
    win.close()  # close-request shuts the worker down, then the app exits
    return False  # one-shot when used as a GLib timeout
