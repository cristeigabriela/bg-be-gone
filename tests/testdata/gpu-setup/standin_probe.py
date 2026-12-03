"""A stand-in for gpuprobe.py, for GPU setup tests: the GPU is the one boundary faked.

It checks it was handed the staged folder (BGBG_RUNTIME_TRIAL) with the
component's package in it, then passes or fails as STANDIN_PROBE says. Like
gpuprobe.py, its last line says on what it ran, or why it couldn't. With
STANDIN_PROBE_WAIT set it takes two minutes first, as a first start that
compiles kernels can.
"""

import os
import sys
import time

component = sys.argv[1]
name, _, folder = os.environ.get("BGBG_RUNTIME_TRIAL", "").partition("=")
if name != component or not os.path.isdir(os.path.join(folder, "site", component)):
    print(f"the trial folder holds no {component}: {folder!r}")
    sys.exit(3)
if os.environ.get("STANDIN_PROBE_WAIT"):
    time.sleep(120)  # a first start compiling kernels: only a cancel ends it in time
if os.environ.get("STANDIN_PROBE") == "fail":
    print("the stand-in GPU has no device code for this build")
    sys.exit(1)
print("Stand-in GPU")
