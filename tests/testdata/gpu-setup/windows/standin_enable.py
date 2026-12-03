"""A stand-in for Enable-PyTorch.ps1 -Stage, for the window's side of it (gpubackend.py).

It prints the script's "==> " lines, building the staged worker at argv[2],
then ends as argv[1] says:

- pass: the test ran on "Stand-in GPU", and the worker is staged.
- fail: the test failed, with the script's "!! <why>" line, exit 1.
- hang: it never ends, as a first start compiling kernels can; only a
  cancel stops it.
"""

import os
import sys
import time

mode, staged = sys.argv[1], sys.argv[2]
os.makedirs(staged)
print(f"==> Copying the worker to {staged}", flush=True)
print("==> Installing PyTorch from the downloads", flush=True)
print("==> Starting the new worker's PyTorch engine", flush=True)
if mode == "hang":
    while True:
        time.sleep(1)  # a stand-in process, ended by the test's cancel
if mode == "fail":
    print("!! PyTorch can't run BiRefNet on this GPU: no HIP device", flush=True)
    sys.exit(1)
print("==> PyTorch runs on Stand-in GPU", flush=True)
print(f"==> Staged: {staged}", flush=True)
