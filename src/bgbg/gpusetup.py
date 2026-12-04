"""Linux GPU support for the AppImage: what this PC's GPU can run, and installing it.

Finds the GPU (amdkfd for AMD, nvidia-smi for NVIDIA), offers the hash-checked
locks in packaging/locks that fit it, and installs one into the runtimes folder
the worker loads (gpuruntime.py), in five steps:

1. Downloading: each file the lock pins, from the index it names.
2. Checking: each file's sha256 against the lock.
3. Installing: pip, offline, from those files only, into a staged folder.
4. Testing: a worker started on the staged folder must run on the GPU.
5. Done: the staged folder goes in place. An update waits beside the old
   one until the next worker starts (gpuruntime.promote).

A failure or a cancel at any step leaves the old folder as it was. `--setup`
(setupcli.py) and the window's GPU row both run it.

The choices mirror install.sh's (packaging/torch-linux.sh), which reads the
same locks for a source install. Standard library only.
"""

from __future__ import annotations

import contextlib
import enum
import hashlib
import html
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import download
import gpuruntime
from gpuruntime import Component

APP_DIR = os.path.dirname(os.path.abspath(__file__))
# A checkout keeps the locks in packaging/locks; the AppImage keeps that layout.
LOCKS_DIR = os.path.join(os.path.dirname(os.path.dirname(APP_DIR)), "packaging", "locks")

# PyTorch's CUDA 13.2 build needs compute capability 7.5 and driver branch
# R580 (as packaging/torch-linux.sh).
TORCH_CUDA_MIN_CAP = (7, 5)
TORCH_CUDA_MIN_DRIVER = 580

# What installing takes on disk, against what it downloads: TheRock's gfx1201
# lock downloads 1.93 GiB and unpacks to 6.6 GiB. Plus the download itself.
UNPACKED_PER_DOWNLOADED = 4

# MIOpen compiles its kernels on a GPU's first start, which can take minutes.
PROBE_TIMEOUT_S = 900
# How often a wait on pip, the GPU test or the index looks for a cancel.
CANCEL_POLL_S = 0.2


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class SetupError(Exception):
    """Base for every failure of GPU setup. `step` is the step it failed in."""

    step: Step | None = None


class LockError(SetupError):
    def __init__(self, path: str, reason: str):
        super().__init__(f"can't use {os.path.basename(path)}: {reason}")
        self.path, self.reason = path, reason


class IndexLookupError(SetupError):
    """The index has no file for a pin, or can't be read."""

    def __init__(self, pin: str, reason: str):
        super().__init__(f"can't find {pin}: {reason}")
        self.pin, self.reason = pin, reason


class DownloadFailedError(SetupError):
    def __init__(self, url: str, reason: str):
        super().__init__(f"downloading {url} failed: {reason}")
        self.url, self.reason = url, reason


class HashMismatchError(SetupError):
    def __init__(self, filename: str, expected: list[str], actual: str):
        super().__init__(f"{filename} isn't the file the lock pins (its sha256 is {actual})")
        self.filename, self.expected, self.actual = filename, expected, actual


class NoSpaceError(SetupError):
    def __init__(self, folder: str, needed: int, free: int):
        super().__init__(
            f"{folder} has {format_bytes(free)} free; this needs about {format_bytes(needed)}"
        )
        self.folder, self.needed, self.free = folder, needed, free


class InstallFailedError(SetupError):
    def __init__(self, returncode: int, log_path: str):
        super().__init__(f"pip exited with {returncode}; its output is in {log_path}")
        self.returncode, self.log_path = returncode, log_path


class ProbeFailedError(SetupError):
    """The staged runtime installed, but couldn't run on the GPU."""

    def __init__(self, component: Component, reason: str):
        super().__init__(f"{NAMES[component]} couldn't run on the GPU: {reason}")
        self.component, self.reason = component, reason


class BusyError(SetupError):
    def __init__(self, lock_path: str):
        super().__init__(f"another setup is running ({lock_path} is held)")
        self.lock_path = lock_path


class CanceledError(SetupError):
    def __init__(self):
        super().__init__("canceled")


class FolderError(SetupError):
    """A folder or file setup needs couldn't be made, written or renamed."""

    def __init__(self, err: OSError):
        if err.strerror and err.filename:
            super().__init__(f"{err.strerror}: {err.filename}")
        else:
            super().__init__(str(err))
        self.err = err


# ---------------------------------------------------------------------------
# Locks
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Pin:
    """One package a lock pins: by version from its index, or by URL."""

    name: str
    version: str | None
    url: str | None
    hashes: tuple[str, ...]

    def __str__(self):
        return f"{self.name}=={self.version}" if self.version else f"{self.name} @ {self.url}"


@dataclass(frozen=True)
class Lock:
    """A pinned, hash-checked list of what one GPU runtime installs.

    The header's "# Key: value" lines say where it installs from and what it
    needs; lock-torch.ps1 and lock-linux-ort.py write them.
    """

    path: str
    headers: dict[str, str]
    pins: tuple[Pin, ...]

    @property
    def name(self) -> str:
        return os.path.basename(self.path)

    @property
    def index_url(self) -> str:
        return self.headers.get("Index-Url", "")

    @property
    def download_bytes(self) -> int:
        return int(self.headers.get("Download-Bytes", "0") or 0)

    @property
    def requires(self) -> str | None:
        """Another lock whose files this one runs on (its CUDA libraries)."""
        return self.headers.get("Requires")

    @property
    def gfx_targets(self) -> set[str]:
        """The AMD targets an ONNX Runtime ROCm build has device code for."""
        return set(self.headers.get("Gfx-Targets", "").split())

    @property
    def needs_libs(self) -> list[str]:
        """System libraries it links and doesn't ship: a ROCm 7 install's."""
        return self.headers.get("Needs-Libs", "").split()

    @property
    def min_cap(self) -> tuple[int, int] | None:
        value = self.headers.get("Min-Compute-Capability")
        return _version_tuple(value) if value else None

    @property
    def min_driver(self) -> int | None:
        value = self.headers.get("Min-Driver")
        return int(value) if value else None

    def sha256(self) -> str:
        with open(self.path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()

    def pin_version(self, name: str) -> str | None:
        for pin in self.pins:
            if _normalize(pin.name) == _normalize(name):
                return pin.version
        return None


_PIN_VERSION = re.compile(r"^([A-Za-z0-9_.-]+)==([^\s;\\]+)")
_PIN_URL = re.compile(r"^([A-Za-z0-9_.-]+) @ (\S+)")
_HASH = re.compile(r"--hash=sha256:([0-9a-f]{64})")
_HEADER = re.compile(r"^# ([A-Z][A-Za-z-]+): (.*)$")


def read_lock(path: str) -> Lock:
    """Parse a lock file.

    Raises:
        LockError: it can't be read, or a pin has no hash.
    """
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError as err:
        raise LockError(path, str(err)) from err
    return parse_lock(path, text)


def parse_lock(path: str, text: str) -> Lock:
    """Parse a lock's text; `path` names it, as a file or a release's copy of one.

    Raises:
        LockError: a pin has no hash, or it pins nothing.
    """
    lines = text.splitlines()
    headers: dict[str, str] = {}
    pins: list[Pin] = []
    current: dict | None = None

    def close():
        if current:
            if not current["hashes"]:
                raise LockError(path, f"{current['name']} has no hash")
            pins.append(
                Pin(current["name"], current["version"], current["url"], tuple(current["hashes"]))
            )

    for raw in lines:
        line = raw.rstrip()
        if m := _HEADER.match(line):
            headers.setdefault(m.group(1), m.group(2).strip())
            continue
        m = _PIN_VERSION.match(line)
        u = None if m else _PIN_URL.match(line)
        if m or u:
            close()
            if m:
                current = {"name": m.group(1), "version": m.group(2), "url": None, "hashes": []}
            elif u:
                current = {"name": u.group(1), "version": None, "url": u.group(2), "hashes": []}
        if current is not None:
            current["hashes"] += _HASH.findall(line)
    close()
    if not pins:
        raise LockError(path, "it pins nothing")
    return Lock(path, headers, tuple(pins))


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _version_tuple(text: str) -> tuple[int, int]:
    major, _, minor = text.partition(".")
    return int(major), int(minor or 0)


# ---------------------------------------------------------------------------
# Finding each pinned file on its index
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RemoteFile:
    pin: Pin
    url: str
    filename: str


class Platform(enum.Enum):
    """Where the Python 3.12 that installs a lock runs, as wheel platform tags say it.

    The AppImage's Python on Linux, and the Windows worker's (python-build-standalone,
    BgBeGone.Windows.psm1's $PythonVersion). The window on Windows runs another
    Python (MSYS2's), so the platform is the worker's, not the running one's.
    """

    LINUX_X86_64 = re.compile(
        r"^(linux_x86_64|manylinux(1|2010|2014)_x86_64|manylinux_2_\d+_x86_64|any)$"
    )
    WINDOWS_AMD64 = re.compile(r"^(win_amd64|any)$")

    @classmethod
    def here(cls) -> Platform:
        return cls.WINDOWS_AMD64 if sys.platform == "win32" else cls.LINUX_X86_64


_PYTHONS = {"cp312", "py3", "py2.py3", "cp3", "py312"}


def _fits(filename: str, platform: Platform) -> bool:
    """True when a wheel's tags fit the installing Python, or the file is an sdist."""
    if filename.endswith((".tar.gz", ".zip")):
        return True
    parts = filename[:-4].split("-") if filename.endswith(".whl") else []
    if len(parts) < 5:
        return False
    python, _abi, tags = parts[-3:]
    return bool(set(python.split(".")) & _PYTHONS) and any(
        platform.value.match(t) for t in tags.split(".")
    )


def _links(page: download.Page) -> Iterator[tuple[str, str]]:
    """(absolute URL, filename) for each link on a simple-index page."""
    for href in re.findall(r'<a\s[^>]*href="([^"]+)"', page.body.decode("utf-8", "replace")):
        url = urllib.parse.urljoin(page.url, html.unescape(href)).split("#")[0]
        yield url, urllib.parse.unquote(url.rsplit("/", 1)[-1])


def find_files(
    lock: Lock, read_page=download.read_page, platform: Platform | None = None
) -> list[RemoteFile]:
    """The file each pin installs on `platform` (this one's), as its index lists it.

    A lock pins every platform's hashes, so the name picks this platform's
    file, and Checking compares its hash.

    Raises:
        IndexLookupError: the index can't be read, or lists no file that fits.
    """
    platform = platform or Platform.here()
    found = []
    for pin in lock.pins:
        if pin.url:
            found.append(RemoteFile(pin, pin.url, urllib.parse.unquote(pin.url.rsplit("/", 1)[-1])))
            continue
        project = _normalize(pin.name)
        try:
            page = read_page(urllib.parse.urljoin(lock.index_url, project + "/"))
        except (OSError, urllib.error.URLError) as err:
            raise IndexLookupError(str(pin), str(err)) from err
        stem = re.sub(r"[-_.]+", "_", pin.name).lower() + "-" + (pin.version or "")
        candidates = []
        for url, filename in _links(page):
            lower = filename.lower()
            matches_wheel = lower.startswith(stem.lower() + "-") and lower.endswith(".whl")
            # "rocm-10.2.0.tar.gz": the name normalizes, the version stays as written.
            name, _, version = lower.removesuffix(".tar.gz").rpartition("-")
            matches_sdist = (
                lower.endswith(".tar.gz")
                and _normalize(name) == _normalize(pin.name)
                and version == pin.version
            )
            if (matches_wheel or matches_sdist) and _fits(filename, platform):
                candidates.append(RemoteFile(pin, url, filename))
        if not candidates:
            raise IndexLookupError(str(pin), f"{lock.index_url} lists no file for this platform")
        # A wheel over the sdist, when the index has both.
        candidates.sort(key=lambda f: not f.filename.endswith(".whl"))
        found.append(candidates[0])
    return found


# ---------------------------------------------------------------------------
# The GPU
# ---------------------------------------------------------------------------
class Vendor(enum.Enum):
    AMD = "amd"
    NVIDIA = "nvidia"
    NONE = "none"


class KfdAccess(enum.Enum):
    """Whether ROCm can open /dev/kfd: only members of the render group can."""

    OPEN = "open"
    DENIED = "denied"


@dataclass(frozen=True)
class Gpu:
    """The GPU setup installs for, in the words the prompts use."""

    vendor: Vendor
    name: str  # "AMD Radeon RX 9070/9070 XT/9070 GRE", "NVIDIA GeForce GTX 1080"
    gfx: str | None = None  # AMD's LLVM target, from amdkfd
    index: int | None = None  # its index among amdkfd's GPUs, for ROCR_VISIBLE_DEVICES
    gpu_count: int = 1  # AMD GPUs amdkfd lists (an APU and a Radeon is 2)
    cap: tuple[int, int] | None = None  # NVIDIA compute capability
    driver: str | None = None  # NVIDIA driver version
    kfd: KfdAccess = KfdAccess.OPEN

    @property
    def label(self) -> str:
        """'AMD Radeon RX 9070 (gfx1201)', for "Found: ..."."""
        if self.vendor is Vendor.AMD and self.gfx:
            return f"{self.name} ({self.gfx})"
        if self.vendor is Vendor.NVIDIA and self.cap:
            return f"{self.name} (compute capability {self.cap[0]}.{self.cap[1]})"
        return self.name


Run = Callable[[list[str]], str]


def _run(argv: list[str]) -> str:
    """A probe command's stdout; empty when it's missing or fails."""
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _nvidia(run: Run) -> Gpu | None:
    out = run(
        ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"]
    )
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and re.fullmatch(r"\d+\.\d+", parts[1]):
            name = parts[0] if parts[0].startswith("NVIDIA") else f"NVIDIA {parts[0]}"
            return Gpu(Vendor.NVIDIA, name, cap=_version_tuple(parts[1]), driver=parts[2])
    return None


def _kfd_agents(nodes: str) -> list[dict]:
    """amdkfd's GPUs in node order: {"gfx", "location", "simds"} (plat/linux.py's numbering)."""
    agents = []
    try:
        names = sorted((n for n in os.listdir(nodes) if n.isdigit()), key=int)
    except OSError:
        return agents
    for name in names:
        fields = {}
        try:
            with open(os.path.join(nodes, name, "properties")) as f:
                for line in f:
                    key, _, value = line.strip().partition(" ")
                    fields[key] = value
            v = int(fields.get("gfx_target_version", "0"))
        except (OSError, ValueError):
            continue
        if not v:
            continue  # a CPU node
        agents.append(
            {
                "gfx": "gfx%d%x%x" % (v // 10000, v // 100 % 100, v % 100),
                "domain": int(fields.get("domain", "0") or 0),
                "location": int(fields.get("location_id", "0") or 0),
                "simds": int(fields.get("simd_count", "0") or 0),
            }
        )
    return agents


def _amd_name(agent: dict, run: Run) -> str:
    """The card's marketing name, from lspci's PCI ID database when it's there."""
    location = agent["location"]
    slot = "%04x:%02x:%02x.%x" % (
        agent["domain"],
        location >> 8,
        (location >> 3) & 0x1F,
        location & 0x7,
    )
    out = run(["lspci", "-mm", "-s", slot])
    fields = re.findall(r'"([^"]*)"', out)
    if len(fields) >= 3:
        # "Navi 48 [Radeon RX 9070/9070 XT/9070 GRE]": the part in brackets.
        m = re.search(r"\[([^\]]+)\]", fields[2])
        return f"AMD {m.group(1) if m else fields[2]}"
    return "AMD GPU"


def detect(
    locks_dir: str = LOCKS_DIR,
    kfd_nodes: str = "/sys/class/kfd/kfd/topology/nodes",
    run: Run = _run,
    kfd_device: str = "/dev/kfd",
) -> Gpu:
    """The GPU setup installs for: NVIDIA first, as install.sh decides, then AMD.

    On AMD, the first GPU amdkfd lists that a lock covers: on a PC with an
    APU and a Radeon, the Radeon. Without one, the first GPU, so the prompt
    can say why it gets nothing.
    """
    nvidia = _nvidia(run)
    if nvidia:
        return nvidia
    agents = _kfd_agents(kfd_nodes)
    if not agents:
        return Gpu(Vendor.NONE, "no NVIDIA or AMD GPU")
    covered = _covered_gfx(locks_dir)
    pick = next((i for i, a in enumerate(agents) if a["gfx"] in covered), 0)
    agent = agents[pick]
    return Gpu(
        Vendor.AMD,
        _amd_name(agent, run),
        gfx=agent["gfx"],
        index=pick,
        gpu_count=len(agents),
        kfd=KfdAccess.OPEN if os.access(kfd_device, os.R_OK | os.W_OK) else KfdAccess.DENIED,
    )


def _covered_gfx(locks_dir: str) -> set[str]:
    covered = set()
    for name in _lock_names(locks_dir):
        if m := re.fullmatch(r"linux-torch-rocm-(gfx[0-9a-f]+)\.txt", name):
            covered.add(m.group(1))
        elif name.startswith("linux-ort-rocm"):
            with contextlib.suppress(LockError):
                covered |= read_lock(os.path.join(locks_dir, name)).gfx_targets
    return covered


def _lock_names(locks_dir: str) -> list[str]:
    try:
        return sorted(os.listdir(locks_dir))
    except OSError:
        return []


# ---------------------------------------------------------------------------
# What to offer
# ---------------------------------------------------------------------------
class Default(enum.Enum):
    """Whether an offer starts ticked."""

    ON = "on"
    OFF = "off"


class State(enum.Enum):
    """An offer against what's installed."""

    MISSING = "missing"
    INSTALLED = "installed"  # from this very lock
    OUTDATED = "outdated"  # from another lock: an update
    STAGED = "staged"  # this lock, tested, waiting for no worker to run on the old one
    BUILT_IN = "built in"  # part of this build, with nothing to add: Windows' DirectML


NAMES = {Component.TORCH: "PyTorch", Component.ONNXRUNTIME: "GPU ONNX Runtime"}
# What each one runs, for the line under its choice.
RUNS = {
    Component.TORCH: "BiRefNet, ToonOut, Segment and Refined/Finest edges on the GPU",
    Component.ONNXRUNTIME: "U²-Net, ISNet and Silueta on the GPU",
}


@dataclass(frozen=True)
class Offer:
    """One thing setup can install, or why it can't."""

    component: Component
    lock: Lock | None  # None when there is nothing for this GPU
    default: Default
    why_not: str | None = None  # when lock is None
    state: State = State.MISSING

    @property
    def available(self) -> bool:
        return self.lock is not None

    @property
    def title(self) -> str:
        """'PyTorch for gfx1201', 'GPU ONNX Runtime (CUDA 12)'."""
        name = NAMES[self.component]
        if not self.lock:
            return name
        flavor = re.sub(r"^(linux|windows)-", "", self.lock.name).removesuffix(".txt")
        detail = {
            "torch-cuda": "CUDA 13",
            "ort-cuda13": "CUDA 13",
            "ort-cuda12": "CUDA 12",
            "ort-rocm": "ROCm 7",
        }.get(flavor)
        if detail is None and (m := re.search(r"(gfx[0-9a-f]+)$", flavor)):
            detail = f"ROCm 7, {m.group(1)}" if flavor.startswith("ort-") else m.group(1)
        return f"{name} ({detail})" if detail else name

    @property
    def download_bytes(self) -> int:
        return self.lock.download_bytes if self.lock else 0


@dataclass(frozen=True)
class Offers:
    torch: Offer
    onnx: Offer

    def __iter__(self):
        return iter((self.torch, self.onnx))


def installed_state(root: str, component: Component, lock: Lock | None) -> State:
    """Whether `lock` is what's installed for `component` in `root`, or waits to be.

    A folder without its site/ is missing too: the worker can't load it
    (gpuruntime.activate), and Add puts it back.
    """
    folder = os.path.join(root, component.value)
    info = _info(folder)
    if not info or not lock or not os.path.isdir(os.path.join(folder, gpuruntime.SITE_DIR)):
        return State.MISSING
    if _from(info, lock):
        return State.INSTALLED
    if _from(_info(gpuruntime.ready_folder(root, component)), lock):
        return State.STAGED
    return State.OUTDATED


def _info(folder: str) -> dict | None:
    try:
        return gpuruntime.read_info(folder)
    except (OSError, ValueError):
        return None


def _from(info: dict | None, lock: Lock) -> bool:
    """Whether a runtime.json says its folder was installed from `lock`, as it is now."""
    if not info:
        return False
    return info.get("lock") == lock.name and info.get("lock_sha256") == lock.sha256()


def _lock(locks_dir: str, name: str) -> Lock | None:
    path = os.path.join(locks_dir, name)
    if not os.path.isfile(path):
        return None
    return read_lock(path)


def _torch_offer(gpu: Gpu, locks_dir: str) -> tuple[Lock | None, str | None]:
    if gpu.vendor is Vendor.AMD:
        lock = _lock(locks_dir, f"linux-torch-rocm-{gpu.gfx}.txt")
        return (lock, None) if lock else (None, f"bg-be-gone has no PyTorch build for {gpu.gfx}")
    if gpu.vendor is Vendor.NVIDIA:
        assert gpu.cap is not None
        if gpu.cap < TORCH_CUDA_MIN_CAP:
            return None, (
                "PyTorch's CUDA build needs an RTX 20 series or newer (compute "
                "capability 7.5); this GPU is %d.%d" % gpu.cap
            )
        if _driver_major(gpu.driver) < TORCH_CUDA_MIN_DRIVER:
            return None, (
                f"PyTorch's CUDA build needs NVIDIA driver {TORCH_CUDA_MIN_DRIVER} or "
                f"later; this one is {gpu.driver}"
            )
        lock = _lock(locks_dir, "linux-torch-cuda.txt")
        return (lock, None) if lock else (None, "bg-be-gone has no PyTorch build for CUDA")
    return None, "no NVIDIA or AMD GPU was found"


def _driver_major(driver: str | None) -> int:
    try:
        return int((driver or "0").split(".")[0])
    except ValueError:
        return 0


def find_library(soname: str, run: Run = _run, environ=os.environ) -> str | None:
    """Where the loader would find a system library, or None."""
    for line in run(["ldconfig", "-p"]).splitlines():
        parts = line.strip().split(" => ")
        if len(parts) == 2 and parts[0].split(" ")[0] == soname:
            return parts[1]
    dirs = [d for d in environ.get("LD_LIBRARY_PATH", "").split(":") if d]
    dirs += ["/opt/rocm/lib"] + sorted(
        (os.path.join("/opt", d, "lib") for d in _listdir("/opt") if d.startswith("rocm-")),
        reverse=True,
    )
    for d in dirs:
        if os.path.exists(os.path.join(d, soname)):
            return os.path.join(d, soname)
    return None


def _listdir(path: str) -> list[str]:
    try:
        return os.listdir(path)
    except OSError:
        return []


def _onnx_offer(
    gpu: Gpu, locks_dir: str, torch: Lock | None, run: Run
) -> tuple[Lock | None, str | None]:
    if gpu.vendor is Vendor.NVIDIA:
        assert gpu.cap is not None
        if torch:
            # The CUDA 13 build runs on PyTorch's CUDA libraries: about 250 MB on top.
            lock = _lock(locks_dir, "linux-ort-cuda13.txt")
            if lock:
                return lock, None
        lock = _lock(locks_dir, "linux-ort-cuda12.txt")
        if not lock:
            return None, "bg-be-gone has no GPU ONNX Runtime for CUDA 12"
        if lock.min_cap and gpu.cap < lock.min_cap:
            return None, (
                "ONNX Runtime's CUDA build needs a GTX 10 series or newer (compute "
                "capability %d.%d); this GPU is %d.%d" % (*lock.min_cap, *gpu.cap)
            )
        if lock.min_driver and _driver_major(gpu.driver) < lock.min_driver:
            return None, (
                f"ONNX Runtime's CUDA build needs NVIDIA driver {lock.min_driver} or "
                f"later; this one is {gpu.driver}"
            )
        return lock, None
    if gpu.vendor is Vendor.AMD:
        rocm = [
            read_lock(os.path.join(locks_dir, n))
            for n in _lock_names(locks_dir)
            if n.startswith("linux-ort-rocm")
        ]
        lock = next((lk for lk in rocm if gpu.gfx in lk.gfx_targets), None)
        if not lock:
            return None, f"ONNX Runtime's ROCm build has no device code for {gpu.gfx}"
        missing = [lib for lib in lock.needs_libs if not find_library(lib, run)]
        if missing:
            return None, f"it needs ROCm 7 installed ({missing[0]} wasn't found)"
        return lock, None
    return None, "no NVIDIA or AMD GPU was found"


def offers(
    gpu: Gpu,
    root: str,
    locks_dir: str = LOCKS_DIR,
    run: Run = _run,
    torch_wanted: Default = Default.ON,
) -> Offers:
    """What setup can install for `gpu`, each ticked or not by default.

    PyTorch is the default. The GPU ONNX Runtime is ticked only when it is
    the GPU's one way to run (a GTX 10, or AMD with ROCm 7 and no PyTorch
    build), and unticked when PyTorch covers the GPU.

    Args:
        torch_wanted: whether PyTorch is ticked. NVIDIA's ONNX Runtime
            build depends on it: on top of PyTorch it reuses its CUDA
            libraries, and without it it brings its own.
    """
    torch_lock, torch_why = _torch_offer(gpu, locks_dir)
    torch_state = installed_state(root, Component.TORCH, torch_lock)
    with_torch = torch_lock is not None and (
        torch_wanted is Default.ON or torch_state is not State.MISSING
    )
    onnx_lock, onnx_why = _onnx_offer(gpu, locks_dir, torch_lock if with_torch else None, run)
    torch = Offer(
        Component.TORCH,
        torch_lock,
        Default.ON if torch_lock else Default.OFF,
        torch_why,
        torch_state,
    )
    onnx_default = Default.OFF if torch_lock or not onnx_lock else Default.ON
    onnx = Offer(
        Component.ONNXRUNTIME,
        onnx_lock,
        onnx_default,
        onnx_why,
        installed_state(root, Component.ONNXRUNTIME, onnx_lock),
    )
    return Offers(torch, onnx)


# ---------------------------------------------------------------------------
# Installing
# ---------------------------------------------------------------------------
class Step(enum.Enum):
    DOWNLOADING = "Downloading"
    CHECKING = "Checking"
    INSTALLING = "Installing"
    TESTING = "Testing"
    DONE = "Done"


STEPS = tuple(Step)


@dataclass(frozen=True)
class Progress:
    """Where an install is, for a progress bar and its text."""

    step: Step
    done: int = 0  # bytes downloaded, or files checked
    total: int = 0  # 0 when unknown (a pulsing bar)
    filename: str = ""
    file_done: int = 0
    file_total: int = 0
    rate: float = 0.0  # bytes per second, while downloading
    eta_s: float | None = None

    @property
    def fraction(self) -> float | None:
        return min(1.0, self.done / self.total) if self.total else None


class Placed(enum.Enum):
    """Where a finished install went."""

    IN_PLACE = "in place"  # a first install: the next worker loads it
    WAITING = "waiting"  # an update, beside the old one until the next worker starts


@dataclass
class Installed:
    """What a finished install put in place."""

    component: Component
    lock: Lock
    device: str  # what the test ran on, as the worker named it
    placed: Placed


@dataclass
class Context:
    """Where an install runs, and how it reports."""

    root: str = field(default_factory=gpuruntime.default_root)
    cache: str = field(default_factory=lambda: _cache_dir("runtime-downloads"))
    log_path: str = field(default_factory=lambda: os.path.join(_cache_dir(""), "setup.log"))
    python: str = sys.executable
    # Runs a staged folder on the GPU (gpuprobe.py); tests stand in for the GPU here.
    probe_script: str = os.path.join(APP_DIR, "gpuprobe.py")
    progress: Callable[[Progress], None] = lambda p: None
    cancel: threading.Event = field(default_factory=threading.Event)
    read_page: Callable[[str], download.Page] = download.read_page
    platform: Platform = field(default_factory=Platform.here)


def _cache_dir(name: str) -> str:
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(cache, "bg-be-gone", name)


class Meter:
    """Overall bytes, speed and time left, over a sliding window.

    The app's own update downloads with it too (appimageupdate.py).
    """

    WINDOW_S = 5.0

    def __init__(self, total: int):
        self.total, self.done = total, 0
        self._samples: list[tuple[float, int]] = []

    def add(self, n: int) -> None:
        self.done += n
        now = time.monotonic()
        self._samples.append((now, self.done))
        while len(self._samples) > 2 and now - self._samples[0][0] > self.WINDOW_S:
            self._samples.pop(0)

    @property
    def rate(self) -> float:
        if len(self._samples) < 2:
            return 0.0
        (t0, d0), (t1, d1) = self._samples[0], self._samples[-1]
        return (d1 - d0) / (t1 - t0) if t1 > t0 else 0.0

    @property
    def eta_s(self) -> float | None:
        rate = self.rate
        return max(0.0, self.total - self.done) / rate if rate > 0 and self.total else None


@contextlib.contextmanager
def _exclusive(root: str) -> Iterator[None]:
    """One setup at a time: the window's and a terminal's could both swap folders."""
    try:
        held = gpuruntime.take_setup_lock(root)
    except BlockingIOError as err:
        raise BusyError(os.path.join(root, gpuruntime.LOCK_FILE)) from err
    with held:
        yield


def _check_space(ctx: Context, lock: Lock) -> None:
    needed = lock.download_bytes * (UNPACKED_PER_DOWNLOADED + 1)
    probe = ctx.root
    while not os.path.isdir(probe) and os.path.dirname(probe) != probe:
        probe = os.path.dirname(probe)
    free = shutil.disk_usage(probe).free
    if free < needed:
        raise NoSpaceError(probe, needed, free)


def _download(ctx: Context, files: list[RemoteFile], lock: Lock) -> None:
    os.makedirs(ctx.cache, exist_ok=True)
    meter = Meter(lock.download_bytes)
    for remote in files:
        if ctx.cancel.is_set():
            raise CanceledError()
        target = os.path.join(ctx.cache, remote.filename)
        if os.path.isfile(target):
            meter.add(os.path.getsize(target))  # finished by an earlier run; Checking judges it
            continue
        part = target + ".part"
        last = [0]

        def progress(done, total, remote=remote, last=last):
            if ctx.cancel.is_set():
                raise CanceledError()
            meter.add(done - last[0])
            last[0] = done
            ctx.progress(
                Progress(
                    Step.DOWNLOADING,
                    meter.done,
                    meter.total,
                    remote.filename,
                    done,
                    total,
                    meter.rate,
                    meter.eta_s,
                )
            )

        try:
            with open(part, "wb") as f:
                download.fetch(remote.url, f, progress)
        except CanceledError:
            gpuruntime.remove(part)
            raise
        except (OSError, urllib.error.URLError) as err:
            gpuruntime.remove(part)
            raise DownloadFailedError(remote.url, str(err)) from err
        os.replace(part, target)


def _check(ctx: Context, files: list[RemoteFile]) -> None:
    for i, remote in enumerate(files):
        if ctx.cancel.is_set():
            raise CanceledError()
        ctx.progress(Progress(Step.CHECKING, i, len(files), remote.filename))
        path = os.path.join(ctx.cache, remote.filename)
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda f=f: f.read(1 << 20), b""):
                digest.update(block)
        actual = digest.hexdigest()
        if actual not in remote.pin.hashes:
            gpuruntime.remove(path)  # so the next try downloads it again
            raise HashMismatchError(remote.filename, list(remote.pin.hashes), actual)
    ctx.progress(Progress(Step.CHECKING, len(files), len(files)))


def _wait(ctx: Context, proc: subprocess.Popen, timeout_s: float | None = None) -> int:
    """Wait for `proc`, killing it on a cancel or a timeout."""
    deadline = time.monotonic() + timeout_s if timeout_s else None
    while proc.poll() is None:
        if ctx.cancel.wait(CANCEL_POLL_S):
            proc.kill()
            proc.wait()
            raise CanceledError()
        if deadline and time.monotonic() > deadline:
            proc.kill()
            proc.wait()
            return -9
    return proc.returncode


def log(ctx: Context, text: str) -> None:
    os.makedirs(os.path.dirname(ctx.log_path), exist_ok=True)
    with open(ctx.log_path, "a", encoding="utf-8") as f:
        f.write(f"\n==> {time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")


def _requirements(ctx: Context, lock: Lock, files: list[RemoteFile]) -> str:
    """`lock` for pip, with each pin by URL turned into the file fetch checked.

    pip downloads a URL pin itself, --no-index or not: this way it installs
    the checked file, without a second download.
    """
    local = {
        remote.pin: pathlib.Path(ctx.cache, remote.filename).as_uri()
        for remote in files
        if remote.pin.url
    }
    lines = []
    for pin in lock.pins:
        spec = f"{pin.name} @ {local[pin]}" if pin in local else str(pin)
        lines.append(" ".join([spec, *(f"--hash=sha256:{h}" for h in pin.hashes)]))
    path = os.path.join(ctx.cache, f"{lock.name}.pip.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def _pip(ctx: Context, lock: Lock, files: list[RemoteFile], site: str) -> None:
    ctx.progress(Progress(Step.INSTALLING))
    requirements = _requirements(ctx, lock, files)
    argv = [
        ctx.python,
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--no-input",
        "--progress-bar",
        "off",
        "--no-index",
        "--find-links",
        ctx.cache,
        "--no-deps",
        "--require-hashes",
        "--target",
        site,
        "-r",
        requirements,
    ]
    log(ctx, " ".join(argv))
    try:
        with open(ctx.log_path, "a", encoding="utf-8") as log_file:
            proc = subprocess.Popen(
                argv, stdout=log_file, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL
            )
            code = _wait(ctx, proc)
    finally:
        gpuruntime.remove(requirements)
    if code != 0:
        raise InstallFailedError(code, ctx.log_path)


def _trial_env(ctx: Context, component: Component, staged: str) -> dict[str, str]:
    env = dict(os.environ)
    env[gpuruntime.ROOT_ENV] = ctx.root
    env[gpuruntime.TRIAL_ENV] = f"{component.value}={staged}"
    for name in ("BGBG_NO_TORCH", "BGBG_NO_ROCM"):
        env.pop(name, None)
    return env


def _probe(ctx: Context, component: Component, staged: str, gpu: Gpu) -> str:
    """Run the staged folder on the GPU the way the app will; what it ran on."""
    ctx.progress(Progress(Step.TESTING))
    env = _trial_env(ctx, component, staged)
    if gpu.vendor is Vendor.AMD and gpu.gpu_count > 1 and gpu.index is not None:
        env.setdefault("ROCR_VISIBLE_DEVICES", str(gpu.index))
    argv = [ctx.python, ctx.probe_script, component.value]
    log(ctx, " ".join(argv))
    out_path = os.path.join(staged, "probe.out")
    with (
        open(out_path, "w", encoding="utf-8") as out,
        open(ctx.log_path, "a", encoding="utf-8") as log_file,
    ):
        proc = subprocess.Popen(
            argv, stdout=out, stderr=log_file, stdin=subprocess.DEVNULL, env=env
        )
        code = _wait(ctx, proc, PROBE_TIMEOUT_S)
    with open(out_path, encoding="utf-8") as f:
        said = f.read().strip()
    gpuruntime.remove(out_path)
    if code != 0:
        raise ProbeFailedError(
            component,
            said.splitlines()[-1] if said else f"the test exited with {code}; see {ctx.log_path}",
        )
    return said.splitlines()[-1] if said else "the GPU"


def _put_in_place(root: str, component: Component, staged: str) -> Placed:
    """A first install goes in place; an update waits beside what a worker may run on."""
    if not os.path.exists(os.path.join(root, component.value)):
        gpuruntime.swap(root, component, staged)
        return Placed.IN_PLACE
    ready = gpuruntime.ready_folder(root, component)
    gpuruntime.remove(ready)  # an earlier update that never went in place
    os.rename(staged, ready)
    return Placed.WAITING


def _cancelable(
    ctx: Context, read_page: Callable[[str], download.Page]
) -> Callable[[str], download.Page]:
    """`read_page`, which a cancel ends at once, without waiting for the index to answer.

    The read goes on in its own thread until it answers or times out; its
    answer goes nowhere.
    """

    def read(url: str) -> download.Page:
        answer: list[download.Page] = []
        failed: list[BaseException] = []
        done = threading.Event()

        def run() -> None:
            try:
                answer.append(read_page(url))
            except BaseException as err:  # noqa: BLE001 - raised again below
                failed.append(err)
            finally:
                done.set()

        threading.Thread(target=run, name="index-read", daemon=True).start()
        while not done.wait(CANCEL_POLL_S):
            if ctx.cancel.is_set():
                raise CanceledError()
        if failed:
            raise failed[0]
        if ctx.cancel.is_set():
            raise CanceledError()
        return answer[0]

    return read


def fetch(ctx: Context, lock: Lock) -> list[RemoteFile]:
    """Download `lock`'s files into ctx.cache and check each against its hash.

    Installing from there needs no network. Windows' GPU support runs this,
    then Enable-PyTorch.ps1 -FindLinks on the folder.

    Raises:
        SetupError: with the step it failed in, Downloading or Checking.
    """
    step = Step.DOWNLOADING
    try:
        _check_space(ctx, lock)
        ctx.progress(Progress(Step.DOWNLOADING, 0, lock.download_bytes))
        files = find_files(lock, _cancelable(ctx, ctx.read_page), ctx.platform)
        _download(ctx, files, lock)
        step = Step.CHECKING
        _check(ctx, files)
        return files
    except SetupError as err:
        err.step = step
        raise
    except OSError as err:
        # The cache folder, or a file in it.
        failure = FolderError(err)
        failure.step = step
        raise failure from err


def install(offer: Offer, gpu: Gpu, ctx: Context | None = None) -> Installed:
    """Download, check, install and test `offer`'s lock, then put it in place.

    An update waits beside the runtime it replaces until no worker runs on it
    (gpuruntime.promote): a worker imports parts of it by path, long after it
    starts.

    Raises:
        SetupError: a subclass for each way it fails, with the step it
            failed in; the installed runtime is left as it was.
    """
    ctx = ctx or Context()
    assert offer.lock is not None, "only an available offer installs"
    lock = offer.lock
    step = Step.DOWNLOADING
    staged = None
    try:
        with _exclusive(ctx.root):
            gpuruntime.sweep(ctx.root)  # what a killed setup left
            log(ctx, f"installing {offer.title} from {lock.name} for {gpu.label}")
            if (
                lock.requires
                and installed_state(
                    ctx.root, Component.TORCH, _lock(os.path.dirname(lock.path), lock.requires)
                )
                is State.MISSING
            ):
                raise LockError(lock.path, "it runs on PyTorch's CUDA libraries; add PyTorch first")
            files = fetch(ctx, lock)
            step = Step.INSTALLING
            staged = tempfile.mkdtemp(prefix=f".{offer.component.value}.new-", dir=ctx.root)
            _pip(ctx, lock, files, os.path.join(staged, gpuruntime.SITE_DIR))
            _write_info(staged, offer, lock, gpu)
            step = Step.TESTING
            device = _probe(ctx, offer.component, staged, gpu)
            placed = _put_in_place(ctx.root, offer.component, staged)
            staged = None
            _write_binding(ctx.root, gpu)
            for remote in files:
                gpuruntime.remove(os.path.join(ctx.cache, remote.filename))
            ctx.progress(Progress(Step.DONE, 1, 1))
            log(ctx, f"done: {offer.title} runs on {device} ({placed.value})")
            return Installed(offer.component, lock, device, placed)
    except SetupError as err:
        err.step = err.step or step  # fetch names its own
        _log_failure(ctx, err)
        raise
    except OSError as err:
        # A folder or file it needs: the runtimes folder, the cache, a rename.
        failure = FolderError(err)
        failure.step = step
        _log_failure(ctx, failure)
        raise failure from err
    finally:
        if staged:
            gpuruntime.remove(staged)


def _log_failure(ctx: Context, err: SetupError) -> None:
    """Log why an install failed; a log that can't be written keeps the failure as it is."""
    assert err.step is not None
    with contextlib.suppress(OSError):
        log(ctx, f"failed in {err.step.value}: {err}")


def _write_info(staged: str, offer: Offer, lock: Lock, gpu: Gpu) -> None:
    info = {
        "component": offer.component.value,
        "lock": lock.name,
        "lock_sha256": lock.sha256(),
        "title": offer.title,
        "gpu": gpu.label,
        "installed": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if lock.requires:
        info["requires"] = Component.TORCH.value
    with open(os.path.join(staged, gpuruntime.INFO_FILE), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


def _write_binding(root: str, gpu: Gpu) -> None:
    """Record the GPU the test ran on, when there is more than one to choose from."""
    path = os.path.join(root, gpuruntime.GPU_FILE)
    if gpu.vendor is Vendor.AMD and gpu.gpu_count > 1 and gpu.index is not None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"rocr_visible_devices": str(gpu.index), "gfx": gpu.gfx}, f)
    elif gpu.vendor is Vendor.AMD:
        gpuruntime.remove(path)


def format_bytes(n: int) -> str:
    """'1.9 GB', '250 MB', in the 2^30 units the installers use."""
    if n >= 1 << 30:
        return f"{n / (1 << 30):.1f} GB"
    if n >= 1 << 20:
        return f"{n / (1 << 20):.0f} MB"
    return f"{max(n, 0) / 1024:.0f} KB"


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return ""
    seconds = int(seconds + 0.5)
    if seconds >= 3600:
        return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"
    return f"{seconds // 60}:{seconds % 60:02d}"


class FileDetail(enum.Enum):
    """Whether progress text names the file downloading: a terminal has room, a row doesn't."""

    SHOWN = "shown"
    HIDDEN = "hidden"


def progress_text(progress: Progress, elapsed_s: float, file: FileDetail) -> str:
    """'640 MB / 1.9 GB · 4.2 MB/s · 5:10 left' while downloading; the time a step took otherwise.

    The terminal and the window both say it this way, after the step's name.
    """
    if progress.step is Step.DOWNLOADING and progress.total:
        parts = [f"{format_bytes(progress.done)} / {format_bytes(progress.total)}"]
        if progress.rate:
            parts.append(f"{progress.rate / (1 << 20):.1f} MB/s")
        if progress.eta_s is not None:
            parts.append(f"{format_duration(progress.eta_s)} left")
        if file is FileDetail.SHOWN and progress.filename and progress.file_total:
            parts.append(
                f"{_short(progress.filename)} "
                f"{format_bytes(progress.file_done)} / {format_bytes(progress.file_total)}"
            )
        return " · ".join(parts)
    if progress.step is Step.CHECKING and progress.total:
        return f"{progress.done} / {progress.total} files"
    return f"{format_duration(elapsed_s)} so far"


def _short(filename: str, keep: int = 28) -> str:
    return filename if len(filename) <= keep else filename[: keep - 3] + "..."
