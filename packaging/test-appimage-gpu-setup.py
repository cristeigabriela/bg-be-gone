"""Install real GPU runtime locks with an AppImage's own Python, on a runner without a GPU.

    <AppDir>/usr/bin/python3 packaging/test-appimage-gpu-setup.py <AppDir> <lock>...

For each lock, it runs GPU setup (src/bgbg/gpusetup.py) as `--setup` would on
the GPU the lock is for. With no GPU here, the last step, Testing, must fail.
Everything before it must pass: the real downloads from the lock's index,
their hashes, and pip installing them offline with the bundled Python
(TheRock's `rocm` sdist included). Then nothing may be left behind.

It prints each step as it starts, so the job log doubles as a transcript.
Exits non-zero on anything else.
"""

import os
import re
import sys
import tempfile

appdir, locks = sys.argv[1], sys.argv[2:]
sys.path.insert(0, os.path.join(appdir, "usr", "lib", "bg-be-gone", "src", "bgbg"))

import bytesize  # noqa: E402
import gpusetup  # noqa: E402
from gpuruntime import Component  # noqa: E402
from gpusetup import Default, Gpu, Step, Vendor  # noqa: E402

# The GPU each lock is for, as gpusetup.detect would report it on that PC.
GPUS = {
    "linux-torch-rocm-gfx1201.txt": Gpu(Vendor.AMD, "AMD Radeon RX 9070", gfx="gfx1201", index=0),
    "linux-ort-rocm.txt": Gpu(Vendor.AMD, "AMD Radeon RX 9070", gfx="gfx1201", index=0),
    "linux-ort-cuda12.txt": Gpu(
        Vendor.NVIDIA, "NVIDIA GeForce GTX 1080", cap=(6, 1), driver="591.44"
    ),
}
# What the worker says when torch can't be imported at all: the trial folder wasn't loaded.
LOG_TAIL = 4000  # characters of setup's log a failure prints: pip's error and what led to it
NOT_LOADED = re.compile(r"doesn't have PyTorch|No module named 'torch'")

failures = 0
for path in locks:
    name = os.path.basename(path)
    lock = gpusetup.read_lock(path)
    component = Component.TORCH if "-torch-" in name else Component.ONNXRUNTIME
    offer = gpusetup.Offer(component, lock, Default.ON)
    work = tempfile.mkdtemp(prefix="gpu-setup-")
    seen = []

    def report(progress, seen=seen):
        if not seen or seen[-1] is not progress.step:
            seen.append(progress.step)
            print(f"  {progress.step.value}", flush=True)

    ctx = gpusetup.Context(
        root=os.path.join(work, "runtimes"),
        cache=os.path.join(work, "cache"),
        log_path=os.path.join(work, "setup.log"),
        progress=report,
    )
    print(f"== {name}: {offer.title}, {bytesize.size_text(lock.download_bytes)}", flush=True)
    try:
        gpusetup.install(offer, GPUS[name], ctx)
    except gpusetup.ProbeFailedError as err:
        print(f"  Testing failed, as it must without a GPU: {err.reason}")
        if component is Component.TORCH and NOT_LOADED.search(err.reason):
            print("FAIL: the worker didn't load the staged PyTorch")
            failures += 1
    except gpusetup.SetupError as err:
        print(f"FAIL: {name} failed in {err.step.value if err.step else '?'}: {err}")
        with open(ctx.log_path, encoding="utf-8") as f:
            print(f.read()[-LOG_TAIL:])
        failures += 1
        continue
    else:
        print(f"FAIL: {name} passed its GPU test on a runner without a GPU")
        failures += 1
    if seen[:4] != [Step.DOWNLOADING, Step.CHECKING, Step.INSTALLING, Step.TESTING]:
        print(f"FAIL: the steps were {[s.value for s in seen]}")
        failures += 1
    left = sorted(os.listdir(ctx.root))
    if [e for e in left if e != ".setup.lock"]:
        print(f"FAIL: a failed install left {left} in the runtimes folder")
        failures += 1

sys.exit(1 if failures else 0)
