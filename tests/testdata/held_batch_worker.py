"""Run the worker with a batch that stops at one step, so a test can act there.

Usage: python held_batch_worker.py <src/bgbg> <step>

When a batch reaches <step>, the worker replies {"type": "held", "step": S}
first, so the test knows where it is. The steps:

- "model": the cut-out never finishes, as with a slow model on a big photo.
- "second-frame": an animation's second frame waits for the batch's cancel,
  then completes, so the cancel always lands between frames.
- "write-during-exit": encoding a result waits until a shutdown is waiting
  for it, then completes, so the exit always finds a write in progress.
- "write-stuck": encoding never finishes, as on a share that stopped answering.
- "write-fails": encoding a result fails, as on a full disk.

The waits are handshakes, not delays, so a busy machine changes nothing.
"""

import errno
import sys
import threading

sys.path.insert(0, sys.argv[1])
import worker  # noqa: E402  (prepares the process first, as the worker does)

STEP = sys.argv[2]
# A failure guard only: how long a step waits for the test's side of a
# handshake before it gives up. A passing run never gets near it.
HANDSHAKE_GUARD_S = 120


def reached():
    worker.out({"type": "held", "step": STEP})


def model_never_finishes(*_args, **_kwargs):
    reached()
    threading.Event().wait()


real_remove = worker._mask_resilient
cut_outs = []


def second_frame_after_cancel(*args, **kwargs):
    cut_outs.append(None)
    if len(cut_outs) == 2:
        reached()
        # The running request's own cancel event, set when the test cancels it.
        if not worker._cancel.wait(HANDSHAKE_GUARD_S):
            raise RuntimeError("the test never cancelled the batch")
    return real_remove(*args, **kwargs)


# A batch writes each still through _encode_still, in the format it decided.
real_save = worker._encode_still
real_wait_for_write = worker._wait_for_write
exit_waiting = threading.Event()


def wait_for_write_seen():
    exit_waiting.set()
    return real_wait_for_write()


def save_during_exit(im, dst, fmt):
    reached()
    if not exit_waiting.wait(HANDSHAKE_GUARD_S):
        raise RuntimeError("the test never shut the worker down")
    real_save(im, dst, fmt)


def stuck_save(_im, _dst, _fmt):
    reached()
    threading.Event().wait()


def failing_save(_im, dst, _fmt):
    reached()
    raise OSError(errno.ENOSPC, "No space left on device", dst)


if STEP == "model":
    worker._mask_resilient = model_never_finishes
elif STEP == "second-frame":
    worker._mask_resilient = second_frame_after_cancel
elif STEP == "write-during-exit":
    worker._encode_still = save_during_exit
    worker._wait_for_write = wait_for_write_seen
    # The exit's own limits become failure guards too: this step tests that
    # the write is waited for, not how long the wait may be (the
    # "write-stuck" step does).
    worker._EXIT_WRITE_WAIT_S = worker._EXIT_JOIN_S = HANDSHAKE_GUARD_S
elif STEP == "write-stuck":
    worker._encode_still = stuck_save
elif STEP == "write-fails":
    worker._encode_still = failing_save
else:
    sys.exit("unknown step %r" % STEP)
worker.main()
