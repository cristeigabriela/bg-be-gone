"""The PyTorch engine: rembg's BiRefNet models and Segment's SAM models, run
natively from the checkpoints their ONNX files were exported from.

rembg ships BiRefNet as ONNX exports whose deformable convolutions became
gather ops that materialise every 7x7 tap at once (784 MB tensors), which
overflows a 12 GB card on DirectML. PyTorch runs the real op. On the CPU,
BiRefNet-general-lite reproduced rembg's ONNX masks exactly (mean abs diff
0.0, IoU 1.0).

SAM 2.1 and MobileSAM run from Meta's and MobileSAM's own checkpoints, on
the vendored model code in sam2_image/ and mobilesam/. PyTorch batches
Segment everything's grid, which ONNX exports can't: SAM 2.1 Large took
8.7 s for a 32x32 grid one point at a time and 4.3 s in batches of 64, on
an RX 6750 XT, against 48 s on DirectML.

This module imports no torch: :class:`TorchEngine` imports it on a thread of
its own, so the worker answers at once while PyTorch loads (about 3 s warm on
Windows, up to 40 s right after install while antivirus scans its DLLs). The
code that needs torch is in engines/torch_session.py (BiRefNet) and
engines/torch_sam.py (SAM). The worker decides when to use this engine
(engines/selection.py) and falls back to ONNX Runtime when it can't start
or load.
"""

from __future__ import annotations

import enum
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from http import HTTPStatus
from typing import BinaryIO

import plat
from engines import Device, EngineError, HalfPrecision, Precision, TorchModel
from engines.describe import TORCH_AMD, TORCH_NVIDIA

_RELEASE = "https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/"
# ToonOut's Hugging Face repository, pinned to the revision its checkpoint was checked at.
_TOONOUT = (
    "https://huggingface.co/joelseytre/toonout/resolve/cbf720eca394edcde66b861a8a8c20fbabe9c748/"
)


@dataclass(frozen=True)
class Checkpoint:
    """One BiRefNet checkpoint the PyTorch engine loads: where it comes from, and what it is."""

    source: str  # the folder URL it downloads from; the file is source + fname
    fname: str
    backbone: str
    sha256: str

    @property
    def url(self) -> str:
        return self.source + self.fname


# Model key -> its checkpoint. rembg's models come from BiRefNet's v1 release;
# their checkpoint names are the stems of rembg 2.0.76's ONNX file names.
# ToonOut is BiRefNet fine-tuned on anime (MIT), with no ONNX export: it runs
# on this engine only (modelinfo.ONNX_STAND_INS).
MODELS = {
    "birefnet-general": Checkpoint(
        _RELEASE,
        "BiRefNet-general-epoch_244.pth",
        "swin_v1_l",
        "11341a6a1c12646627e8d28da025bfec8aad027929d377cbe8fd4759636cc77c",
    ),
    "birefnet-general-lite": Checkpoint(
        _RELEASE,
        "BiRefNet-general-bb_swin_v1_tiny-epoch_232.pth",
        "swin_v1_t",
        "6a1e050c6ec2697e5ed268455df544782b023acf8643ab771250979094875ab1",
    ),
    "birefnet-portrait": Checkpoint(
        _RELEASE,
        "BiRefNet-portrait-epoch_150.pth",
        "swin_v1_l",
        "5f942b1d2196fd4c3dfd8e9335d4ea8e7d7541346450c04c0cf4405ed66adfd7",
    ),
    "birefnet-dis": Checkpoint(
        _RELEASE,
        "BiRefNet-DIS-epoch_590.pth",
        "swin_v1_l",
        "31602ac94f0bc994b88e4226077db345a35b32890b1e0c1b9f7cfa2802c5ee13",
    ),
    "birefnet-hrsod": Checkpoint(
        _RELEASE,
        "BiRefNet-HRSOD_DHU-epoch_115.pth",
        "swin_v1_l",
        "8e5141259a566b94ebe83e6306dd2e9ebcaa1e0c2d217311bc676b4d6ed1701d",
    ),
    "birefnet-cod": Checkpoint(
        _RELEASE,
        "BiRefNet-COD-epoch_125.pth",
        "swin_v1_l",
        "f6feaae33dc7d8f32bcb77226547ce3ff7099b772917acebf5955b3299614bb8",
    ),
    "birefnet-massive": Checkpoint(
        _RELEASE,
        "BiRefNet-massive-TR_DIS5K_TR_TEs-epoch_420.pth",
        "swin_v1_l",
        "36e932fb35a7b96c9dc1c5f9522b7156cdad241fb40e3a82fe8ea6b0adfbd673",
    ),
    "toonout": Checkpoint(
        _TOONOUT,
        "birefnet_finetuned_toonout.pth",
        "swin_v1_l",
        "8c7f8a0bc24400f4caade76622f75ff22ca1e93e169add9d2b70093e2487fbe5",
    ),
}

# SAM's checkpoints, rung -> (URL, file name, sha256). SAM 2.1's from Meta's
# release (sam2's checkpoints/download_ckpts.sh), MobileSAM's from its
# repository at the commit its code is vendored from.
_SAM2_RELEASE = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/"
SAM_MODELS = {
    "large": (
        _SAM2_RELEASE + "sam2.1_hiera_large.pt",
        "sam2.1_hiera_large.pt",
        "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318",
    ),
    "base_plus": (
        _SAM2_RELEASE + "sam2.1_hiera_base_plus.pt",
        "sam2.1_hiera_base_plus.pt",
        "a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5",
    ),
    "small": (
        _SAM2_RELEASE + "sam2.1_hiera_small.pt",
        "sam2.1_hiera_small.pt",
        "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38",
    ),
    "tiny": (
        _SAM2_RELEASE + "sam2.1_hiera_tiny.pt",
        "sam2.1_hiera_tiny.pt",
        "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69",
    ),
    "mobile": (
        "https://github.com/ChaoningZhang/MobileSAM/raw/f706ad9/weights/mobile_sam.pt",
        "mobile_sam.pt",
        "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f",
    ),
}

# Variables that stop this engine before torch is imported: BGBG_NO_TORCH
# stops any PyTorch, BGBG_NO_ROCM only a ROCm build of it (see switched_off).
NO_TORCH = "BGBG_NO_TORCH"
NO_ROCM = "BGBG_NO_ROCM"

# PyTorch's allocator settings, in the order ROCm's torch reads them
# (HIPAllocatorConfig.h): the CUDA name, then HIP's, then the generic one.
# The first one set wins, so a default under the CUDA name would mask the others.
ALLOCATOR_VARS = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
# Segments that grow in place, instead of a new block per size. Measured on an
# RX 6750 XT over 64 images: BiRefNet General's peak went from 5,683 to
# 4,102 MiB, its masks bit-identical; SAM 2.1 Large's, from 3,883 to 2,606.
EXPANDABLE_SEGMENTS = "expandable_segments:True"


class TorchEngineError(EngineError):
    """Base for every failure of the PyTorch engine."""


class ChecksumMismatchError(TorchEngineError, OSError):
    def __init__(self, fname, expected, actual):
        super().__init__(f"{fname}: checksum mismatch (expected {expected}, got {actual})")
        self.fname, self.expected, self.actual = fname, expected, actual


class NonFiniteMaskError(TorchEngineError, RuntimeError):
    """BiRefNet's logits came out NaN or infinite: a broken kernel, or fp16 overflow.

    A RuntimeError, so the worker's GPU-failure fallback catches it. Defined
    here, not with the session, so the worker can catch it without torch.
    """

    def __init__(self, model, device, precision):
        super().__init__(f"{model}: non-finite mask on {device} in {precision.value}")
        self.model, self.device, self.precision = model, device, precision


class EngineState(enum.Enum):
    OFF = "off"  # not asked for, switched off, or not installed
    STARTING = "starting"  # importing torch on its thread
    READY = "ready"  # runs on the GPU; each model has passed its check, or not
    FAILED = "failed"  # torch is there but can't run any model on a GPU


# Each model's check that the device has the kernels it needs: the module
# with its check_device(). A model that fails its check runs on ONNX
# Runtime while the others still run on PyTorch.
_CHECKS = {
    TorchModel.BIREFNET: "engines.torch_session",
    TorchModel.SAM: "engines.torch_sam",
}


def installed():
    """True when torch is in this interpreter, judged without importing it."""
    return importlib.util.find_spec("torch") is not None


class TorchBuild(enum.Enum):
    """Which GPU stack the installed torch was built for."""

    ROCM = "rocm"
    CUDA = "cuda"
    UNKNOWN = "unknown"  # no version that says, or no metadata at all


def installed_build():
    """The installed torch's build, from its version (2.15.0+rocm10.2.0), without importing it."""
    try:
        version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return TorchBuild.UNKNOWN
    local = version.partition("+")[2].lower()
    if local.startswith("rocm"):
        return TorchBuild.ROCM
    if local.startswith("cu"):
        return TorchBuild.CUDA
    return TorchBuild.UNKNOWN


def switched_off(environ=os.environ, build=None):
    """The kill switch that stops this engine, or None.

    BGBG_NO_ROCM takes the AMD GPU out of the picture, so it stops a build
    that says it's ROCm's. A build that doesn't say may well be CUDA's: a
    plain 2.5.1 from PyPI is.

    Args:
        environ: where to read the switches.
        build: the installed TorchBuild; read from torch's metadata when None.
    """
    if environ.get(NO_TORCH):
        return NO_TORCH
    if environ.get(NO_ROCM) and (build or installed_build()) is TorchBuild.ROCM:
        return NO_ROCM
    return None


def default_allocator(environ=os.environ) -> str | None:
    """Turn on expandable segments, unless the user configured PyTorch's allocator.

    Before torch is imported: it reads these variables once.

    Args:
        environ: the environment to read, and to set the default in.

    Returns:
        The variable of the user's that stays in charge, or None when the
        default was set. One set to nothing counts: it asks for PyTorch's own default.
    """
    for name in ALLOCATOR_VARS:
        if name in environ:
            return name
    environ[ALLOCATOR_VARS[0]] = EXPANDABLE_SEGMENTS
    return None


def checkpoint_dir():
    return os.path.join(plat.models_dir(), "birefnet")


def sam_checkpoint_dir():
    return os.path.join(plat.models_dir(), "sam")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _verified(path, digest):
    """True when `path` has `digest`, re-hashing only when the file changed.

    Hashing a 900 MB checkpoint takes seconds, so a sidecar records the size
    and modification time it was last checked at, with the digest that matched.
    """
    sidecar = path + ".verified"
    st = os.stat(path)
    stamp = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": digest}
    try:
        with open(sidecar, encoding="utf-8") as f:
            # NOTE: on purpose, an unchanged size and time skip the hash. A file
            # damaged in place with both kept still fails torch.load, which
            # falls back to ONNX Runtime.
            if json.load(f) == stamp:
                return True
    except (OSError, ValueError):
        pass
    if _sha256(path) != digest:
        return False
    with open(sidecar, "w", encoding="utf-8") as f:
        json.dump(stamp, f)
    return True


def ensure_checkpoint(model, models_dir=None, progress=None):
    """Path to the verified checkpoint for `model`, downloading it if needed.

    A cached file is checked too: one that no longer matches its SHA-256
    (cut short, or changed on disk) is downloaded again.
    """
    checkpoint = MODELS[model]
    return _ensure_verified(
        checkpoint.url,
        checkpoint.fname,
        checkpoint.sha256,
        models_dir or checkpoint_dir(),
        progress,
    )


def ensure_sam_checkpoint(rung, models_dir=None, progress=None):
    """Path to the verified checkpoint for SAM's `rung`, downloading it if needed."""
    url, fname, digest = SAM_MODELS[rung]
    # NOTE: as for BiRefNet, a cached file whose size and time match its
    # .verified sidecar isn't hashed again (see _verified).
    return _ensure_verified(url, fname, digest, models_dir or sam_checkpoint_dir(), progress)


def _ensure_verified(url, fname, digest, models_dir, progress):
    """`fname` in `models_dir` with `digest`, downloaded from `url` when it isn't."""
    path = os.path.join(models_dir, fname)
    if os.path.exists(path) and _verified(path, digest):
        return path
    os.makedirs(models_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=models_dir, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            _Download(url, f, progress).run()
        actual = _sha256(tmp)
        if actual != digest:
            raise ChecksumMismatchError(fname, digest, actual)
        shutil.move(tmp, path)
        _verified(path, digest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


@dataclass(frozen=True)
class DownloadPace:
    """When a checkpoint's download drops its connection and reconnects (_Download).

    One connection can go bad while the line is fine: a ToonOut download
    crawled at 0.4 MB/s while a fresh connection from the same Python got
    10.4 MB/s. A new connection asks for the rest with a Range request.
    """

    # No byte for this long: the connection is dead. Also urlopen's timeout, so
    # a dead one can't hang, and the longest a cancel waits during a stall.
    stall_s: float
    # The rate is judged over windows this long, which smooths out bursts.
    window_s: float
    # Crawling: `crawl_windows` windows in a row under 1/`crawl_factor` of the
    # best window this download reached.
    crawl_factor: float
    crawl_windows: int
    # Reconnects one download may make; a stall after the last one fails it.
    reconnects: int


# NOTE: a healthy connection's pauses are a few TCP retransmits, well under
# 15 s. A line that is slow from the start sets its own best, so it is only
# dropped if it then falls to a tenth of that for 15 s.
PACE = DownloadPace(stall_s=15.0, window_s=5.0, crawl_factor=10.0, crawl_windows=3, reconnects=5)

# The most one read takes. read1 returns what has arrived, so the rate is
# judged, and a cancel seen, while a slow connection trickles.
_BLOCK = 1 << 20

# "bytes <first>-<last>/<size>", the size "*" when the server doesn't know it.
_CONTENT_RANGE = re.compile(r"bytes (\d+)-\d+/(\d+|\*)")


class DownloadStalledError(TorchEngineError, TimeoutError):
    """A checkpoint's download went silent on every connection it was allowed."""

    def __init__(self, url: str, done: int, connections: int):
        super().__init__(f"download of {url} stalled at byte {done}, on {connections} connections")
        self.url, self.done, self.connections = url, done, connections


class _Rate(enum.Enum):
    """A connection's rate, as _Speedometer judges it."""

    MOVING = "moving"
    CRAWLING = "crawling"  # far below this download's best, on a connection that was fast


class _Ending(enum.Enum):
    """Why one connection's reading ended."""

    BODY_END = "body-end"  # all of the body, or as much as the server sent
    CRAWLED = "crawled"  # dropped for crawling; the next connection resumes


class _Speedometer:
    """A download's rate over windows of `pace.window_s`, against the best it reached."""

    def __init__(self, pace: DownloadPace):
        self._pace = pace
        self._best = 0.0  # bytes per second, over the whole download
        self._connection_best = 0.0
        self._slow_windows = 0
        self._window_start = 0.0
        self._window_done = 0

    def connected(self, done: int) -> None:
        """A new connection starts at byte `done`."""
        self._connection_best = 0.0
        self._slow_windows = 0
        self._window_start, self._window_done = time.monotonic(), done

    def judge(self, done: int) -> _Rate:
        """The rate now that `done` bytes are in."""
        now = time.monotonic()
        elapsed = now - self._window_start
        if elapsed < self._pace.window_s:
            return _Rate.MOVING
        rate = (done - self._window_done) / elapsed
        self._window_start, self._window_done = now, done
        crawl_line = self._best / self._pace.crawl_factor
        self._slow_windows = self._slow_windows + 1 if rate < crawl_line else 0
        self._best = max(self._best, rate)
        self._connection_best = max(self._connection_best, rate)
        if self._slow_windows < self._pace.crawl_windows:
            return _Rate.MOVING
        if self._connection_best < crawl_line:
            # A fresh connection that was never faster: the line itself is
            # slow now, and another connection wouldn't help.
            self.settle()
            return _Rate.MOVING
        return _Rate.CRAWLING

    def settle(self) -> None:
        """Take this connection's best as the download's: slow, but what there is."""
        self._best = self._connection_best
        self._slow_windows = 0


class _Download:
    """One checkpoint's body written to `f`, over as many connections as PACE allows.

    A connection that stalls or crawls is dropped, and the next asks for the
    rest with "Range: bytes=<done>-". Each asks `url` itself, never where it
    redirected to: a CDN's signed link expires.
    """

    def __init__(self, url: str, f: BinaryIO, progress: Callable[[int, int], None] | None):
        self._url, self._f, self._progress = url, f, progress
        self._pace = PACE
        self._meter = _Speedometer(self._pace)
        self._reconnects_left = self._pace.reconnects
        self._done = 0
        self._total = 0  # 0 while the server hasn't said

    def run(self) -> None:
        while True:
            try:
                if self._connection() is _Ending.BODY_END:
                    return
            except (TimeoutError, urllib.error.URLError) as err:
                if not _timed_out(err):
                    raise
                if not self._reconnects_left:
                    connections = self._pace.reconnects + 1
                    raise DownloadStalledError(self._url, self._done, connections) from err
            self._reconnects_left -= 1

    def _connection(self) -> _Ending:
        """Read one connection's body, until its end or until it crawls."""
        with self._open() as response:
            self._meter.connected(self._done)
            while True:
                block = response.read1(_BLOCK)
                if not block:
                    # A body cut short ends here too, and the hash check fails it.
                    return _Ending.BODY_END
                self._f.write(block)
                self._done += len(block)
                if self._progress:
                    self._progress(self._done, self._total)
                if self._meter.judge(self._done) is _Rate.CRAWLING:
                    if self._reconnects_left:
                        return _Ending.CRAWLED
                    self._meter.settle()  # slow beats failed: keep reading

    def _open(self):
        """A response for the bytes from self._done on: the rest, or the whole body again."""
        if self._done:
            ask = urllib.request.Request(self._url, headers={"Range": f"bytes={self._done}-"})
            response = urllib.request.urlopen(ask, timeout=self._pace.stall_s)
            if response.status == HTTPStatus.PARTIAL_CONTENT and self._continues(response):
                return response
            if response.status == HTTPStatus.OK:
                self._start_over(response)  # Range ignored: here is the whole body
                return response
            # Other bytes, or another file's (its size changed): start over.
            response.close()
        response = urllib.request.urlopen(self._url, timeout=self._pace.stall_s)
        self._start_over(response)
        return response

    def _continues(self, response) -> bool:
        """True when a 206 `response` carries on this download's file from self._done.

        Its size must be the first response's, so a file changed upstream
        is never spliced onto the old one's start.
        """
        match = _CONTENT_RANGE.fullmatch(response.headers.get("Content-Range") or "")
        if not match or int(match[1]) != self._done:
            return False
        # A first response with no length leaves nothing to compare.
        return not self._total or match[2] == str(self._total)

    def _start_over(self, response) -> None:
        self._f.seek(0)
        self._f.truncate()
        self._done = 0
        self._total = int(response.headers.get("Content-Length") or 0)


def _timed_out(err: OSError) -> bool:
    """True for a silent connection: a read's timeout, or urlopen's (inside a URLError)."""
    return isinstance(err, TimeoutError) or isinstance(getattr(err, "reason", None), TimeoutError)


class TorchEngine:
    """PyTorch, loaded on a thread of its own, and the sessions it builds.

    ``start()`` returns at once; ``wait()`` blocks until the start-up is over.
    A failure is kept in ``reason`` for the worker to tell the user, and a
    model's own in ``failed``.
    """

    def __init__(self):
        self.state = EngineState.OFF
        self.reason = None
        self.device = None  # e.g. "AMD (ROCm)" once ready
        self.failed = {}  # TorchModel -> why it can't run here, for those that can't
        # Whether BiRefNet's fp16 holds up here, and why not. Unusable lasts
        # this worker's life: a page change drops sessions, not this.
        self.half = HalfPrecision.USABLE
        self.half_reason = None
        self._done = threading.Event()
        self._done.set()
        self._torch = None

    def start(self):
        if self.state in (EngineState.STARTING, EngineState.READY):
            return
        # MIOpen (ROCm's convolution library) compiles kernels on first use;
        # one folder keeps them between launches. Before torch is imported.
        cache = plat.kernel_cache_dir()
        os.environ.setdefault("MIOPEN_USER_DB_PATH", os.path.join(cache, "db"))
        os.environ.setdefault("MIOPEN_CUSTOM_CACHE_DIR", os.path.join(cache, "cache"))
        default_allocator()
        self.state, self.reason, self.failed = EngineState.STARTING, None, {}
        self._done.clear()
        try:
            threading.Thread(target=self._start_up, name="torch-init", daemon=True).start()
        except RuntimeError as err:
            # Waiters must still get an answer: ONNX Runtime, and why.
            self.state, self.reason = EngineState.FAILED, f"the PyTorch loader didn't start ({err})"
            self._done.set()

    def _start_up(self):
        try:
            import torch

            # The GPU first: without one, nothing else here can run.
            if not torch.cuda.is_available():
                raise TorchEngineError(f"PyTorch {torch.__version__} sees no ROCm or CUDA GPU")
            # No per-shape kernel search: it re-runs on every launch, and on
            # RDNA2 MIOpen's exhaustive search is known to hang.
            torch.backends.cudnn.benchmark = False
            for model in TorchModel:
                try:
                    self._check(model)
                except Exception as err:  # noqa: BLE001  (that model runs on ONNX Runtime)
                    self.failed[model] = f"{type(err).__name__}: {err}"
            if len(self.failed) == len(TorchModel):
                raise TorchEngineError("; ".join(self.failed.values()))
            if TorchModel.BIREFNET not in self.failed:
                try:
                    self._check_half()
                except Exception as err:  # noqa: BLE001  (BiRefNet runs in fp32 instead)
                    self.give_up_half(f"{type(err).__name__}: {err}")
            self._torch = torch
            self.device = TORCH_AMD if torch.version.hip else TORCH_NVIDIA
            self.state = EngineState.READY
        except Exception as err:  # noqa: BLE001  (any failure means: use ONNX Runtime)
            self.state, self.reason = EngineState.FAILED, f"{type(err).__name__}: {err}"
        finally:
            self._done.set()

    @staticmethod
    def _check(model):
        """Run `model`'s device check (see _CHECKS); raises when the GPU can't run it."""
        importlib.import_module(_CHECKS[model]).check_device()

    @staticmethod
    def _check_half():
        """Run BiRefNet's kinds of op in fp16; raises when they come out non-finite."""
        importlib.import_module(_CHECKS[TorchModel.BIREFNET]).check_half()

    def give_up_half(self, reason):
        """BiRefNet's fp16 broke here: run it in fp32 until the worker restarts.

        Never a reason to leave PyTorch: fp32 on it is still faster and
        lighter than ONNX Runtime.
        """
        self.half, self.half_reason = HalfPrecision.UNUSABLE, reason

    def precision_for(self, asked):
        """The precision BiRefNet runs in when `asked` is: fp32 once fp16 broke here."""
        return Precision.FULL if self.half is HalfPrecision.UNUSABLE else asked

    def wait(self, timeout=None):
        self._done.wait(timeout)
        return self.state

    def runs(self, model):
        """Whether `model` runs on PyTorch: started, and its check passed."""
        return self.state is EngineState.READY and model not in self.failed

    def why_not(self, model):
        """Why `model` doesn't run on PyTorch: the engine's failure, or its own."""
        return self.failed.get(model) or self.reason or f"the PyTorch engine is {self.state.value}"

    def status(self):
        """The start-up's outcome, with each model's that failed its check, and fp16's."""
        return {
            "state": self.state.value,
            "reason": self.reason,
            "device": self.device,
            "failed": {model.value: why for model, why in self.failed.items()},
            "half": self.half.value,
            "half_reason": self.half_reason,
        }

    def new_session(self, model, precision, progress=None, device=Device.GPU):
        """A rembg-compatible session for `model` in `precision` on `device`; raises
        when it can't load.

        Always built from the checkpoint: casting an fp16 net back keeps its
        rounded weights.
        """
        if not self.runs(TorchModel.BIREFNET):
            raise TorchEngineError(self.why_not(TorchModel.BIREFNET))
        from engines import torch_session

        return torch_session.TorchSession(
            model,
            ensure_checkpoint(model, progress=progress),
            MODELS[model].backbone,
            device=device.value,
            precision=precision,
        )

    def new_sam(self, rung, progress=None, device=Device.GPU):
        """A SamSession backend for SAM's `rung` on `device`; raises when it can't load."""
        if not self.runs(TorchModel.SAM):
            raise TorchEngineError(self.why_not(TorchModel.SAM))
        from engines import torch_sam

        return torch_sam.load(rung, ensure_sam_checkpoint(rung, progress=progress), device.value)

    def release_memory(self):
        """Hand PyTorch's cached VRAM back, e.g. before a CPU retry.

        After a GPU fault the GPU stack can refuse even this. Nothing waits
        on the memory coming back, so the refusal goes to the log, and the
        CPU retry it came before still runs.
        """
        if self._torch is None:
            return
        try:
            self._torch.cuda.empty_cache()
        except RuntimeError as err:  # torch.AcceleratorError is one
            sys.stderr.write(f"PyTorch kept its cached VRAM: {type(err).__name__}: {err}\n")
