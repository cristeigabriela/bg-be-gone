"""The AppImage's worker loads the GPU runtimes Linux setup added, and nothing else.

An AppImage's own files are read-only, so setup puts PyTorch and a GPU build of
ONNX Runtime in runtimes/ under the data folder (gpuruntime.py). These pin
where each lands on sys.path: a GPU ONNX Runtime must win over the image's
CPU one, while PyTorch must not shadow the image's numpy.
"""

import json
import os
import sys
from pathlib import Path

import pytest

import gpuruntime
from gpuruntime import Component
from plat import linux

IMAGE_SITE = "/tmp/.mount_bgbg/usr/lib/python3.12/site-packages"
IMAGE_PATH = [
    "/tmp/.mount_bgbg/usr/lib/bg-be-gone/src/bgbg",
    "/tmp/.mount_bgbg/usr/lib/python312.zip",
    "/tmp/.mount_bgbg/usr/lib/python3.12",
    IMAGE_SITE,
]


def add_runtime(root: Path, component: Component, requires: Component | None = None) -> Path:
    """A finished runtime folder, as setup leaves it: site/ and runtime.json."""
    site = root / component.value / "site"
    site.mkdir(parents=True)
    info = {"component": component.value, "lock": f"linux-{component.value}.txt"}
    if requires:
        info["requires"] = requires.value
    (root / component.value / gpuruntime.INFO_FILE).write_text(json.dumps(info), encoding="utf-8")
    return site


def test_a_source_install_never_loads_the_runtimes(tmp_path):
    """Only the AppRun names the runtimes folder; a source install's venv has its own PyTorch."""
    add_runtime(tmp_path, Component.TORCH)
    path = list(IMAGE_PATH)
    loaded = gpuruntime.activate({}, path)
    assert loaded.sites == [], "without BGBG_RUNTIMES nothing is loaded"
    assert path == IMAGE_PATH, "sys.path is left as it was"


def test_pytorch_goes_after_the_images_own_packages(tmp_path):
    """PyTorch's lock pins its own numpy; the image's numpy (which numba needs) must win."""
    site = add_runtime(tmp_path, Component.TORCH)
    path = list(IMAGE_PATH)
    gpuruntime.activate({gpuruntime.ROOT_ENV: str(tmp_path)}, path)
    assert path == [*IMAGE_PATH, str(site)], (
        "PyTorch is found last, after the image's site-packages"
    )


def test_a_gpu_onnx_runtime_goes_before_the_images_cpu_one(tmp_path):
    """Both are the package `onnxruntime`; the first on sys.path is the one imported."""
    site = add_runtime(tmp_path, Component.ONNXRUNTIME)
    path = list(IMAGE_PATH)
    gpuruntime.activate({gpuruntime.ROOT_ENV: str(tmp_path)}, path)
    assert path.index(str(site)) == path.index(IMAGE_SITE) - 1, (
        "the GPU build sits right before the image's site-packages"
    )
    assert path[: path.index(str(site))] == IMAGE_PATH[:-1], (
        "the app and the stdlib still come first"
    )


def test_a_runtime_that_needs_pytorch_is_skipped_without_it(tmp_path):
    """The CUDA 13 ONNX Runtime uses PyTorch's CUDA libraries, so it can't run on its own."""
    add_runtime(tmp_path, Component.ONNXRUNTIME, requires=Component.TORCH)
    path = list(IMAGE_PATH)
    loaded = gpuruntime.activate({gpuruntime.ROOT_ENV: str(tmp_path)}, path)
    assert path == IMAGE_PATH, "without PyTorch's libraries it would fail to load, so it stays out"
    assert [p.component for p in loaded.problems] == [Component.ONNXRUNTIME], (
        "the worker log says why it was skipped"
    )


def test_a_folder_without_its_runtime_info_is_ignored(tmp_path):
    """Setup writes runtime.json last; a folder without it is not one setup finished."""
    (tmp_path / Component.TORCH.value / "site").mkdir(parents=True)
    path = list(IMAGE_PATH)
    loaded = gpuruntime.activate({gpuruntime.ROOT_ENV: str(tmp_path)}, path)
    assert path == IMAGE_PATH, "an unfinished folder is never loaded"
    assert loaded.problems == [], "a missing runtime is not a problem to log"


def test_an_unreadable_runtime_info_is_skipped_and_reported(tmp_path):
    add_runtime(tmp_path, Component.TORCH)
    (tmp_path / Component.TORCH.value / gpuruntime.INFO_FILE).write_text("{", encoding="utf-8")
    path = list(IMAGE_PATH)
    loaded = gpuruntime.activate({gpuruntime.ROOT_ENV: str(tmp_path)}, path)
    assert path == IMAGE_PATH, "a broken runtime is skipped, so the worker still starts"
    assert [p.component for p in loaded.problems] == [Component.TORCH], "and the log says which"


def test_a_trial_folder_stands_in_for_its_component(tmp_path):
    """Setup tests a staged folder by starting a worker on it, before it replaces the old one."""
    add_runtime(tmp_path / "root", Component.TORCH)
    staged = add_runtime(tmp_path / "staged", Component.TORCH)
    path = list(IMAGE_PATH)
    trial = f"{Component.TORCH.value}={staged.parent}"
    environ = {gpuruntime.ROOT_ENV: str(tmp_path / "root"), gpuruntime.TRIAL_ENV: trial}
    gpuruntime.activate(environ, path)
    assert path == [*IMAGE_PATH, str(staged)], "the staged folder runs, not the installed one"


def test_nvidia_library_folders_are_found_in_each_runtime(tmp_path):
    """onnxruntime-gpu links CUDA libraries that live in nvidia/*/lib, on PyTorch's side too."""
    torch_site = add_runtime(tmp_path, Component.TORCH)
    (torch_site / "nvidia" / "cu13" / "lib").mkdir(parents=True)
    (torch_site / "nvidia" / "cudnn" / "lib").mkdir(parents=True)
    loaded = gpuruntime.activate({gpuruntime.ROOT_ENV: str(tmp_path)}, list(IMAGE_PATH))
    found = sorted(Path(d).relative_to(torch_site).as_posix() for d in loaded.library_dirs())
    assert found == ["nvidia/cu13/lib", "nvidia/cudnn/lib"], "every nvidia library folder is listed"


@pytest.mark.parametrize(
    "binding, expected",
    [
        # Two AMD GPUs: setup tested the second one, so the worker runs on it.
        ({"rocr_visible_devices": "1"}, "1"),
        # One GPU: nothing to bind.
        (None, None),
    ],
    ids=["two gpus", "one gpu"],
)
def test_the_gpu_setup_tested_is_the_one_the_worker_runs_on(tmp_path, binding, expected):
    add_runtime(tmp_path, Component.TORCH)
    if binding:
        (tmp_path / gpuruntime.GPU_FILE).write_text(json.dumps(binding), encoding="utf-8")
    environ = {gpuruntime.ROOT_ENV: str(tmp_path)}
    gpuruntime.activate(environ, list(IMAGE_PATH))
    assert environ.get("ROCR_VISIBLE_DEVICES") == expected, "the binding setup recorded applies"


def test_the_rocm_check_reads_the_runtimes_onnxruntime(tmp_path, monkeypatch):
    """The device-code check must ask the onnxruntime the worker will import, not the image's."""
    site = add_runtime(tmp_path, Component.ONNXRUNTIME)
    capi = site / "onnxruntime" / "capi"
    capi.mkdir(parents=True)
    (site / "onnxruntime" / "__init__.py").write_text("", encoding="utf-8")
    provider = capi / "libonnxruntime_providers_rocm.so"
    provider.write_bytes(b"\0amdgcn-amd-amdhsa--gfx1201\0")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv(gpuruntime.ROOT_ENV, str(tmp_path))
    monkeypatch.setattr(linux, "_load_gpu_env", lambda: None)
    monkeypatch.setattr(linux, "_check_rocm_arch", lambda: None)
    monkeypatch.setattr(linux, "_ensure_gpu_libs", lambda: None)
    linux.prepare_process()
    assert linux._rocm_ep_path() == str(provider), "the runtime's provider is the one checked"
    assert linux._rocm_ep_has_arch("gfx1201"), "and its device code is read"


def test_the_runtimes_cuda_libraries_go_on_the_loader_path(tmp_path, monkeypatch):
    """onnxruntime-gpu links libcudart and the rest, which the loader finds via LD_LIBRARY_PATH."""
    site = add_runtime(tmp_path, Component.TORCH)
    (site / "nvidia" / "cu13" / "lib").mkdir(parents=True)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv(gpuruntime.ROOT_ENV, str(tmp_path))
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    monkeypatch.setattr(linux, "_load_gpu_env", lambda: None)
    monkeypatch.setattr(linux, "_check_rocm_arch", lambda: None)
    execs = []
    monkeypatch.setattr(linux.os, "execv", lambda exe, argv: execs.append(argv))
    linux.prepare_process()
    assert str(site / "nvidia" / "cu13" / "lib") in os.environ["LD_LIBRARY_PATH"].split(
        os.pathsep
    ), "the runtime's CUDA libraries are on the loader path"
    assert len(execs) == 1, "the worker restarts once, so the loader reads the new path"


def test_a_binding_the_session_set_wins(tmp_path):
    add_runtime(tmp_path, Component.TORCH)
    (tmp_path / gpuruntime.GPU_FILE).write_text('{"rocr_visible_devices": "1"}', encoding="utf-8")
    environ = {gpuruntime.ROOT_ENV: str(tmp_path), "ROCR_VISIBLE_DEVICES": "0"}
    gpuruntime.activate(environ, list(IMAGE_PATH))
    assert environ["ROCR_VISIBLE_DEVICES"] == "0", "a per-launch choice stays overridable"
