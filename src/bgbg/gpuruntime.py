"""The GPU runtimes Linux setup adds beside an AppImage, and how the worker loads them.

An AppImage's own files are read-only, so setup (gpusetup.py) installs PyTorch
and a GPU build of ONNX Runtime into the data folder, one folder per component:

    ~/.local/share/bg-be-gone/runtimes/
        torch/         site/ (the packages) and runtime.json (what's in them)
        onnxruntime/   site/ and runtime.json
        gpu.json       the GPU setup tested, on a PC with more than one

The AppRun names this folder in BGBG_RUNTIMES. A source install doesn't, so its
venv, which has PyTorch of its own, never loads these.

A worker imports parts of a runtime long after it starts (torch's submodules,
ONNX Runtime's GPU provider), by path. So an update never replaces a folder a
worker may be running on: it waits beside it as .<component>.ready, and goes
in place (promote) before the next worker loads anything.

Standard library only: plat/linux.py runs activate() before onnxruntime or
torch is imported.
"""

from __future__ import annotations

import enum
import glob
import json
import os
import shutil
import sys
import tempfile
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from typing import IO

# Set by the AppRun: the runtimes folder. Internal plumbing, not a user setting.
ROOT_ENV = "BGBG_RUNTIMES"
# Set by setup while it tests a staged folder: "<component>=<folder>".
TRIAL_ENV = "BGBG_RUNTIME_TRIAL"
# Each component folder's description, written last by setup: without it the
# folder isn't a finished one.
INFO_FILE = "runtime.json"
SITE_DIR = "site"
GPU_FILE = "gpu.json"
# Held by whatever changes the folders: a setup, or promote. One at a time.
LOCK_FILE = ".setup.lock"


class Component(enum.Enum):
    """What a runtime folder holds."""

    TORCH = "torch"
    ONNXRUNTIME = "onnxruntime"


class Placement(enum.Enum):
    """Where a component's packages go on sys.path, against the image's own."""

    # Replaces a package the image has: a GPU onnxruntime over its CPU one.
    BEFORE_IMAGE = "before-image"
    # Adds packages the image lacks, and never shadows its numpy, which numba needs.
    AFTER_IMAGE = "after-image"


PLACEMENT = {Component.TORCH: Placement.AFTER_IMAGE, Component.ONNXRUNTIME: Placement.BEFORE_IMAGE}
# Loaded in this order, so a component can require one before it.
ORDER = (Component.TORCH, Component.ONNXRUNTIME)


def default_root(environ=os.environ) -> str:
    """Where setup keeps the runtimes: runtimes/ in the data folder."""
    data = environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(data, "bg-be-gone", "runtimes")


@dataclass(frozen=True)
class Problem:
    """A runtime folder the worker skipped, and why, for its log."""

    component: Component
    reason: str


@dataclass
class Loaded:
    """What activate() put on sys.path."""

    sites: list[str] = field(default_factory=list)
    problems: list[Problem] = field(default_factory=list)

    def library_dirs(self) -> list[str]:
        """The CUDA library folders (nvidia/*/lib) in the loaded runtimes, sorted."""
        found = []
        for site in self.sites:
            found += glob.glob(os.path.join(site, "nvidia", "*", "lib"))
        return sorted(found)


def read_info(folder: str) -> dict | None:
    """A component folder's runtime.json, or None when there is none.

    Raises:
        OSError, ValueError: it is there but can't be read as a JSON object.
    """
    try:
        with open(os.path.join(folder, INFO_FILE), encoding="utf-8") as f:
            info = json.load(f)
    except FileNotFoundError:
        return None
    if not isinstance(info, dict):
        raise ValueError(f"{INFO_FILE} is not a JSON object")
    return info


def _trial(environ) -> tuple[Component, str] | None:
    """The staged folder setup is testing, from TRIAL_ENV."""
    name, sep, folder = environ.get(TRIAL_ENV, "").partition("=")
    if not sep:
        return None
    try:
        return Component(name), folder
    except ValueError:
        return None


def component_folder(root: str, component: Component, environ=os.environ) -> str:
    """The folder a component loads from: its trial folder while setup tests one."""
    trial = _trial(environ)
    if trial and trial[0] is component:
        return trial[1]
    return os.path.join(root, component.value)


def ready_folder(root: str, component: Component) -> str:
    """Where a tested update waits until no worker runs on the component it replaces."""
    return os.path.join(root, f".{component.value}.ready")


def take_setup_lock(root: str) -> IO[str]:
    """Hold the lock on `root`'s folders; closing the file lets go.

    Raises:
        BlockingIOError: another setup holds it.
        OSError: `root` can't be made.
    """
    os.makedirs(root, exist_ok=True)
    held = open(os.path.join(root, LOCK_FILE), "a+")
    if sys.platform == "win32":  # where only the tests run this
        return held
    import fcntl

    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        held.close()
        raise
    return held


def remove(path: str) -> None:
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path, ignore_errors=True)
    else:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass


def swap(root: str, component: Component, staged: str) -> None:
    """Put `staged` in place of the component's folder; only two renames apart.

    Raises:
        OSError: a rename failed; the old folder is back in place.
    """
    live = os.path.join(root, component.value)
    old = None
    if os.path.exists(live):
        old = tempfile.mkdtemp(prefix=f".{component.value}.old-", dir=root)
        os.rmdir(old)
        os.rename(live, old)
    try:
        os.rename(staged, live)
    except OSError:
        if old:
            os.rename(old, live)
        raise
    if old:
        remove(old)


def sweep(root: str) -> None:
    """Remove what a killed setup left: staged (.<c>.new-*) and set-aside (.<c>.old-*) folders.

    Only with setup's lock held, when no setup is writing them.
    """
    try:
        names = os.listdir(root)
    except OSError:
        return
    for name in names:
        if any(name.startswith((f".{c.value}.new-", f".{c.value}.old-")) for c in Component):
            remove(os.path.join(root, name))


def promote(root: str) -> list[Problem]:
    """Put each tested update in place of the folder it replaces.

    Only with no worker running on the runtimes: at a worker's start, before
    it imports any, or once the window has closed its worker. While a setup
    runs, they wait for the next start.
    """
    waiting = [c for c in ORDER if os.path.isdir(ready_folder(root, c))]
    if not waiting:
        return []
    try:
        held = take_setup_lock(root)
    except BlockingIOError:
        return []
    except OSError as err:
        return [Problem(c, f"can't put its update in place: {err}") for c in waiting]
    problems = []
    with held:
        for component in waiting:
            try:
                swap(root, component, ready_folder(root, component))
            except OSError as err:
                problems.append(Problem(component, f"can't put its update in place: {err}"))
        sweep(root)
    return problems


def _insert(path: list[str], site: str, placement: Placement) -> None:
    if placement is Placement.AFTER_IMAGE:
        path.append(site)
        return
    # Right before the image's site-packages: the app's folder and the stdlib stay first.
    for i, entry in enumerate(path):
        if os.path.basename(entry.rstrip("/")) in ("site-packages", "dist-packages"):
            path.insert(i, site)
            return
    path.append(site)


def activate(
    environ: MutableMapping[str, str] = os.environ, path: list[str] | None = None
) -> Loaded:
    """Put the finished runtimes on `path`, and apply the GPU binding setup recorded.

    A worker's start puts a waiting update in place first (promote); setup's
    GPU test, which runs on a staged folder, leaves them waiting.

    Never raises: a folder that can't be used is skipped, and is in the
    result's problems for the worker log.

    Args:
        environ: where to read ROOT_ENV and TRIAL_ENV, and to set the binding.
        path: a list standing in for sys.path; sys.path itself when None.
    """
    path = sys.path if path is None else path
    loaded = Loaded()
    root = environ.get(ROOT_ENV)
    if not root:
        return loaded
    if _trial(environ) is None:
        loaded.problems += promote(root)
    present = set()
    for component in ORDER:
        folder = component_folder(root, component, environ)
        try:
            info = read_info(folder)
        except (OSError, ValueError) as err:
            loaded.problems.append(Problem(component, f"can't read {INFO_FILE}: {err}"))
            continue
        if info is None:
            continue
        needs = info.get("requires")
        if needs and needs not in {c.value for c in present}:
            loaded.problems.append(Problem(component, f"it needs {needs}, which isn't installed"))
            continue
        site = os.path.join(folder, SITE_DIR)
        if not os.path.isdir(site):
            loaded.problems.append(Problem(component, f"{site} is missing"))
            continue
        _insert(path, site, PLACEMENT[component])
        loaded.sites.append(site)
        present.add(component)
    _bind_gpu(root, environ)
    return loaded


def _bind_gpu(root: str, environ: MutableMapping[str, str]) -> None:
    """Run on the GPU setup tested, on a PC with two (an APU and a Radeon, say).

    A binding the session set wins, so it stays overridable per launch.
    """
    try:
        with open(os.path.join(root, GPU_FILE), encoding="utf-8") as f:
            binding = json.load(f)
    except (OSError, ValueError):
        return
    visible = binding.get("rocr_visible_devices") if isinstance(binding, dict) else None
    if isinstance(visible, str) and visible:
        environ.setdefault("ROCR_VISIBLE_DEVICES", visible)
