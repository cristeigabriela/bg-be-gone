"""A stand-in for the worker, for GPU setup tests: it loads the runtimes as the worker does.

It puts the runtimes on sys.path (gpuruntime.activate, from plat/linux.py's
start), imports the PyTorch stand-in and says which wheel it came from. Then
it waits between jobs, as the worker does, until a line on stdin starts the
next one, which imports a submodule the first didn't need (torch.lazy).

Usage: standin_worker.py <src/bgbg>; BGBG_RUNTIMES names the runtimes folder.
"""

import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])

import gpuruntime  # noqa: E402

gpuruntime.activate()

import torch  # noqa: E402

assert torch.__file__, "a package from a folder"
started = next(Path(torch.__file__).parent.parent.glob("torch-*.dist-info")).name
print(f"started on {started}", flush=True)
sys.stdin.readline()

import torch.lazy  # noqa: E402

print(f"next job on {torch.lazy.INSTALLED_FROM}", flush=True)
