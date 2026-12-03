"""Check that a GPU runtime runs on this GPU, the way the app will run it.

GPU setup (gpusetup.py) runs this on a staged runtime folder, named in
BGBG_RUNTIME_TRIAL, before that folder replaces the installed one:

    python gpuprobe.py torch         a worker's PyTorch engine must start on the GPU
    python gpuprobe.py onnxruntime   a small model must run on the GPU provider

Exit status 0 means it ran on the GPU; the last line printed says on what. On
anything else, the last line says why not.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gpuruntime  # noqa: E402
from gpuruntime import Component  # noqa: E402

# MIOpen compiles its kernels on a GPU's first start, which can take minutes.
WORKER_TIMEOUT_S = 600

# A 930-byte ONNX model: Conv -> Relu -> Mul -> Add -> Softmax -> Pool -> Gemm,
# enough to pull in MIOpen or cuDNN, the provider's own kernels and the BLAS.
# Over a 1x3x8x8 input of ones the output is four 0.25s, so sum == 1. The same
# model as install.sh's PROBE_MODEL_B64.
PROBE_MODEL_B64 = (
    "CAg6lwcKPQoBeAoBdwoCY2ISAWMiBENvbnYqFQoMa2VybmVsX3NoYXBlQANAA6ABByoRCgRwYWRzQAFAAUABQAGgAQcK"
    "DAoBYxIBciIEUmVsdQoQCgFyCgN0d28SAW0iA011bAoQCgFtCgNvbmUSAWEiA0FkZAocCgFhEgFzIgdTb2Z0bWF4KgsK"
    "BGF4aXMYAaABAgoZCgFzEgFnIhFHbG9iYWxBdmVyYWdlUG9vbAoWCgFnCgVzaGFwZRIBZiIHUmVzaGFwZQoUCgFmCgJn"
    "dwoCZ2ISAXkiBEdlbW0SBXByb2JlKsADCAQIAwgDCAMQAUIBd0qwAwAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIA/AAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIA/"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AIA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAACoaCAQQAUICY2JK"
    "EAAAAAAAAAAAAAAAAAAAAAAqDRABQgN0d29KBAAAAEAqDRABQgNvbmVKBAAAgD8qHQgCEAdCBXNoYXBlShABAAAAAAAA"
    "AAQAAAAAAAAAKkwIBAgEEAFCAmd3SkAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAAAAAACAPwAA"
    "AAAAAAAAAAAAAAAAAAAAAIA/KhoIBBABQgJnYkoQAAAAAAAAAAAAAAAAAAAAAFobCgF4EhYKFAgBEhAKAggBCgIIAwoC"
    "CAgKAggIYhMKAXkSDgoMCAESCAoCCAEKAggEQgQKABAN"
)

# The providers a GPU runtime brings, in the order they're tried.
GPU_PROVIDERS = ("CUDAExecutionProvider", "ROCMExecutionProvider")


class ProbeError(Exception):
    """Why the runtime can't run on this GPU, as the last line says it."""


def probe_torch() -> str:
    """Start the worker as the app does and ask its PyTorch engine whether it runs."""
    env = dict(os.environ, BGBG_ENGINE=Component.TORCH.value)
    worker = subprocess.Popen(
        [sys.executable, os.path.join(HERE, "worker.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        env=env,
    )
    assert worker.stdin is not None and worker.stdout is not None
    timer = threading.Timer(WORKER_TIMEOUT_S, worker.kill)
    timer.start()

    def wait(kind):
        assert worker.stdout is not None
        for line in worker.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg.get("type") == kind:
                return msg
        raise ProbeError(f"the worker exited before it sent {kind}")

    try:
        wait("ready")
        # By name: PyTorch's own state, whatever a saved setting chose.
        worker.stdin.write('{"op":"engine_status","engine":"torch","id":1}\n')
        worker.stdin.flush()
        status = wait("engine_status")
        worker.stdin.write('{"op":"shutdown"}\n')
        worker.stdin.close()
        worker.wait(15)
    finally:
        timer.cancel()
        if worker.poll() is None:
            worker.kill()
    if status.get("engine") != Component.TORCH.value or status.get("state") != "ready":
        raise ProbeError(status.get("reason") or "PyTorch didn't start")
    return status.get("device") or "the GPU"


def probe_onnxruntime() -> str:
    """Run the probe model on the runtime's GPU provider; onnxruntime falls back quietly."""
    import plat

    plat.prepare_process()
    import numpy as np
    import onnxruntime as ort

    unusable = plat.unusable_providers()
    available = [p for p in GPU_PROVIDERS if p in ort.get_available_providers()]
    if not available:
        raise ProbeError("this ONNX Runtime has no GPU provider")
    provider = available[0]
    if provider in unusable:
        raise ProbeError(f"{provider} has no device code for this GPU")
    options = ort.SessionOptions()
    options.log_severity_level = 3  # errors only: the provider-load failure, no INFO flood
    session = ort.InferenceSession(base64.b64decode(PROBE_MODEL_B64), options, providers=[provider])
    # onnxruntime does not raise when a provider fails to load: it runs on the CPU.
    if provider not in session.get_providers():
        raise ProbeError(f"{provider} didn't load (it fell back to {session.get_providers()[0]})")
    out = session.run(None, {"x": np.ones((1, 3, 8, 8), np.float32)})[0]
    if not np.isfinite(out).all() or abs(float(out.sum()) - 1.0) > 1e-4:
        raise ProbeError(f"{provider} ran but returned wrong numbers (sum={float(out.sum())!r})")
    return provider.removesuffix("ExecutionProvider")


PROBES = {Component.TORCH: probe_torch, Component.ONNXRUNTIME: probe_onnxruntime}


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    component = Component(argv[1])
    trial = os.environ.get(gpuruntime.TRIAL_ENV, "")
    if not trial.startswith(component.value + "="):
        print(f"{gpuruntime.TRIAL_ENV} names no {component.value} folder to test")
        return 2
    try:
        print(PROBES[component]())
    except ProbeError as err:
        print(err)
        return 1
    except Exception as err:  # noqa: BLE001 - the outermost edge: any failure is the answer
        print(f"{type(err).__name__}: {err}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
