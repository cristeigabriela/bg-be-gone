"""Linux GPU setup: what it offers each GPU, and that an install never breaks what's there.

No runner has an AMD or NVIDIA GPU, so the GPU is stood in for at its edges:
amdkfd's nodes and lspci's answer come from testdata, nvidia-smi's row from
each case, and the test that a staged runtime runs on the GPU is
testdata/gpu-setup/standin_probe.py. The downloads, hash checks, pip and the
folder swap are real, against a stand-in package index (indexserver.py).
"""

from __future__ import annotations

import enum
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import download
import gpubackend
import gpuruntime
import gpusetup
from bytesize import size_text
from gpuruntime import Component
from gpusetup import Default, Gpu, State, Step, Vendor
from indexserver import Body, IndexServer, make_wheel, write_lock

TESTDATA = Path(__file__).parent / "testdata" / "gpu-setup"
LOCKS = TESTDATA / "locks"
PACKAGES = TESTDATA / "packages"
KFD = TESTDATA / "kfd"
SHARED_KFD = Path(__file__).resolve().parent.parent / "packaging" / "testdata" / "kfd"
SRC = Path(__file__).resolve().parent.parent / "src" / "bgbg"


class Rocm(enum.Enum):
    """Whether the stand-in system has ROCm 7's libraries."""

    INSTALLED = "installed"
    MISSING = "missing"


def system(rocm: Rocm):
    """A stand-in for the commands setup asks: ldconfig knows ROCm 7's libraries, or not."""

    def run(argv):
        if argv[0] == "ldconfig" and rocm is Rocm.INSTALLED:
            return (
                "\tlibamdhip64.so.7 (libc6,x86-64) => /opt/rocm/lib/libamdhip64.so.7\n"
                "\tlibMIOpen.so.1 (libc6,x86-64) => /opt/rocm/lib/libMIOpen.so.1\n"
            )
        return ""

    return run


def amd(gfx):
    return Gpu(Vendor.AMD, "AMD Radeon", gfx=gfx, index=0)


def nvidia(cap, driver):
    return Gpu(Vendor.NVIDIA, "NVIDIA GeForce", cap=cap, driver=driver)


# ---------------------------------------------------------------------------
# What each GPU is offered
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "gpu, rocm, torch, onnx, onnx_default",
    [
        # An RX 9070 on a distro without ROCm: PyTorch brings its own ROCm.
        (amd("gfx1201"), Rocm.MISSING, "linux-torch-rocm-gfx1201.txt", None, Default.OFF),
        # With ROCm 7 the ONNX Runtime build is offered too, unticked: PyTorch is the default.
        (
            amd("gfx1201"),
            Rocm.INSTALLED,
            "linux-torch-rocm-gfx1201.txt",
            "linux-ort-rocm.txt",
            Default.OFF,
        ),
        # The RX 6750 XT, which only the custom gfx1031 build has device code for.
        (
            amd("gfx1031"),
            Rocm.INSTALLED,
            "linux-torch-rocm-gfx1031.txt",
            "linux-ort-rocm-gfx1031.txt",
            Default.OFF,
        ),
        # An MI210: no PyTorch lock, so ONNX Runtime is its one GPU path, ticked.
        (amd("gfx90a"), Rocm.INSTALLED, None, "linux-ort-rocm.txt", Default.ON),
        # An APU nothing covers: the CPU.
        (amd("gfx1035"), Rocm.INSTALLED, None, None, Default.OFF),
        # An RTX 4070: CUDA 13 ONNX Runtime on top of PyTorch's libraries, unticked.
        (
            nvidia((8, 9), "591.44"),
            Rocm.MISSING,
            "linux-torch-cuda.txt",
            "linux-ort-cuda13.txt",
            Default.OFF,
        ),
        # The odd one out: an RTX 4070 on driver 570 can't run PyTorch's CUDA 13, so CUDA 12
        # ONNX Runtime is its one GPU path.
        (nvidia((8, 9), "570.86.15"), Rocm.MISSING, None, "linux-ort-cuda12.txt", Default.ON),
        # A GTX 1080: no PyTorch, CUDA 12 ONNX Runtime ticked.
        (nvidia((6, 1), "591.44"), Rocm.MISSING, None, "linux-ort-cuda12.txt", Default.ON),
        # A GTX 970: the CUDA 12 build has no code for compute capability 5.2.
        (nvidia((5, 2), "591.44"), Rocm.MISSING, None, None, Default.OFF),
        # A GTX 1080 on driver 470, older than CUDA 12 needs.
        (nvidia((6, 1), "470.256.02"), Rocm.MISSING, None, None, Default.OFF),
        # No GPU at all.
        (Gpu(Vendor.NONE, "no GPU"), Rocm.MISSING, None, None, Default.OFF),
    ],
    ids=[
        "rx 9070 without rocm",
        "rx 9070 with rocm 7",
        "rx 6750 xt with rocm 7",
        "mi210 with rocm 7",
        "apu",
        "rtx 4070",
        "rtx 4070 on driver 570",
        "gtx 1080",
        "gtx 970",
        "gtx 1080 on driver 470",
        "no gpu",
    ],
)
def test_each_gpu_is_offered_what_runs_on_it(tmp_path, gpu, rocm, torch, onnx, onnx_default):
    offers = gpusetup.offers(gpu, str(tmp_path), str(LOCKS), system(rocm))
    assert (offers.torch.lock.name if offers.torch.lock else None) == torch, "the PyTorch lock"
    assert (offers.onnx.lock.name if offers.onnx.lock else None) == onnx, "the ONNX Runtime lock"
    assert offers.torch.default is (Default.ON if torch else Default.OFF), (
        "PyTorch is ticked whenever the GPU has a build: it's the default"
    )
    assert offers.onnx.default is onnx_default, (
        "ONNX Runtime is ticked only when it is the GPU's one way to run"
    )
    for offer in offers:
        assert offer.available or offer.why_not, "an offer that can't install says why"


@pytest.mark.parametrize(
    "gpu, rocm, words",
    [
        (amd("gfx1201"), Rocm.MISSING, "needs ROCm 7 installed (libamdhip64.so.7"),
        (nvidia((5, 2), "591.44"), Rocm.MISSING, "GTX 10 series or newer"),
        (nvidia((6, 1), "470.256.02"), Rocm.MISSING, "driver 525 or later"),
    ],
    ids=["no rocm", "too old a gpu", "too old a driver"],
)
def test_an_onnx_runtime_that_cant_run_says_why_in_plain_words(tmp_path, gpu, rocm, words):
    offer = gpusetup.offers(gpu, str(tmp_path), str(LOCKS), system(rocm)).onnx
    assert offer.why_not and words in offer.why_not, "the prompt can tell the user what to change"


def test_without_pytorch_nvidia_gets_the_onnx_runtime_that_brings_its_own_libraries(tmp_path):
    """The CUDA 13 build reuses PyTorch's CUDA libraries; unticking PyTorch must not strand it."""
    gpu = nvidia((8, 9), "591.44")
    offers = gpusetup.offers(
        gpu, str(tmp_path), str(LOCKS), system(Rocm.MISSING), torch_wanted=Default.OFF
    )
    assert offers.onnx.lock and offers.onnx.lock.name == "linux-ort-cuda12.txt"


def test_a_runtime_installed_from_another_lock_is_an_update(tmp_path):
    gpu = amd("gfx1201")
    folder = tmp_path / Component.TORCH.value
    (folder / gpuruntime.SITE_DIR).mkdir(parents=True)
    info = {"lock": "linux-torch-rocm-gfx1201.txt", "lock_sha256": "an older lock's"}
    (folder / gpuruntime.INFO_FILE).write_text(json.dumps(info), encoding="utf-8")
    offers = gpusetup.offers(gpu, str(tmp_path), str(LOCKS), system(Rocm.MISSING))
    assert offers.torch.state is State.OUTDATED, "the GPU row offers to update it"


def test_offers_name_the_build_and_its_download_size(tmp_path):
    offer = gpusetup.offers(amd("gfx1201"), str(tmp_path), str(LOCKS), system(Rocm.MISSING)).torch
    assert offer.title == "PyTorch (gfx1201)"
    assert size_text(offer.download_bytes) == "1.9 GB", "the size the choice shows"


# ---------------------------------------------------------------------------
# Finding the GPU
# ---------------------------------------------------------------------------
def standin(lspci: str = "", smi: str = ""):
    def run(argv):
        return {"lspci": lspci, "nvidia-smi": smi}.get(argv[0], "")

    return run


def test_an_rx_9070_is_found_by_its_name_and_target(tmp_path):
    lspci = (TESTDATA / "lspci-rx9070.txt").read_text(encoding="ascii")
    gpu = gpusetup.detect(str(LOCKS), str(KFD / "rx9070" / "nodes"), standin(lspci=lspci))
    assert gpu.vendor is Vendor.AMD
    assert gpu.label == "AMD Radeon RX 9070/9070 XT/9070 GRE (gfx1201)", "Found: says this"
    assert gpu.index == 0, "the first GPU node; node 0 is the CPU"


def test_without_lspci_an_amd_gpu_is_still_named_by_its_target():
    gpu = gpusetup.detect(str(LOCKS), str(KFD / "rx9070" / "nodes"), standin())
    assert gpu.label == "AMD GPU (gfx1201)"


def test_with_an_apu_and_a_radeon_the_radeon_is_picked():
    gpu = gpusetup.detect(str(LOCKS), str(SHARED_KFD / "apu-and-rx6750" / "nodes"), standin())
    assert (gpu.gfx, gpu.index, gpu.gpu_count) == ("gfx1031", 1, 2), (
        "the APU has no build; the RX 6750 XT, GPU 1 of 2, is bound in gpu.json"
    )


def test_nvidia_is_found_first_as_install_sh_does():
    smi = "NVIDIA GeForce GTX 1080, 6.1, 591.44\n"
    gpu = gpusetup.detect(str(LOCKS), str(KFD / "rx9070" / "nodes"), standin(smi=smi))
    assert (gpu.vendor, gpu.cap, gpu.driver) == (Vendor.NVIDIA, (6, 1), "591.44")
    assert gpu.label == "NVIDIA GeForce GTX 1080 (compute capability 6.1)"


def test_a_pin_with_only_an_sdist_finds_it():
    """TheRock's `rocm` package is an sdist only: rocm-10.2.0.tar.gz, as AMD's index lists it."""
    lock = gpusetup.read_lock(str(TESTDATA / "index" / "rocm-sdist-lock.txt"))
    page = (TESTDATA / "index" / "rocm.html").read_bytes()
    # AMD's index redirects each project page; links are relative to where it lands.
    pages = {"https://index.example/whl/rocm/": download.Page(page, "https://moved.example/rocm/")}
    (found,) = gpusetup.find_files(lock, pages.__getitem__)
    assert found.filename == "rocm-10.2.0.tar.gz", "the pinned version, not 10.0 or 10.1"
    assert found.url == "https://moved.example/rocm/rocm-10.2.0.tar.gz", "relative to the page"


# ---------------------------------------------------------------------------
# Installing
# ---------------------------------------------------------------------------
@pytest.fixture
def index():
    servers = []

    def serve(files, body=Body.WHOLE):
        server = IndexServer(files, body)
        servers.append(server)
        return server

    yield serve
    for server in servers:
        server.close()


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """A Context in the test's folders, with the stand-in GPU passing its test."""
    monkeypatch.setenv("STANDIN_PROBE", "pass")
    steps = []
    ctx = gpusetup.Context(
        root=str(tmp_path / "runtimes"),
        cache=str(tmp_path / "cache"),
        log_path=str(tmp_path / "setup.log"),
        python=sys.executable,
        probe_script=str(TESTDATA / "standin_probe.py"),
        progress=steps.append,
    )
    ctx.steps = steps  # type: ignore[attr-defined]
    return ctx


def torch_offer(tmp_path, server, wheel, extra_headers=()):
    lock = write_lock(
        tmp_path / "linux-torch-rocm-gfx1201.txt",
        server.url,
        {"torch==2.15.0": wheel},
        extra_headers,
    )
    return gpusetup.Offer(Component.TORCH, gpusetup.read_lock(str(lock)), Default.ON)


def leftovers(root: Path) -> list[str]:
    """Staged or set-aside folders an install must never leave behind."""
    return sorted(p.name for p in root.iterdir() if p.name.startswith(".torch."))


def old_torch(root: Path) -> Path:
    """An installed PyTorch folder from before, with a marker to tell it apart."""
    site = root / Component.TORCH.value / gpuruntime.SITE_DIR
    site.mkdir(parents=True)
    (site / "old-marker").write_text("from before", encoding="utf-8")
    info = {"lock": "linux-torch-rocm-gfx1201.txt", "lock_sha256": "an older lock's"}
    (root / Component.TORCH.value / gpuruntime.INFO_FILE).write_text(
        json.dumps(info), encoding="utf-8"
    )
    return site / "old-marker"


def test_an_install_puts_the_runtime_where_the_worker_loads_it(tmp_path, index, setup):
    wheel = make_wheel(PACKAGES / "torch", "torch", "2.15.0")
    server = index({wheel[0]: wheel[1]})
    offer = torch_offer(tmp_path, server, wheel)
    done = gpusetup.install(offer, amd("gfx1201"), setup)
    root = Path(setup.root)
    assert (root / "torch" / "site" / "torch" / "__init__.py").is_file(), "pip put it in site/"
    info = json.loads((root / "torch" / gpuruntime.INFO_FILE).read_text(encoding="utf-8"))
    assert offer.lock
    assert info["lock"] == offer.lock.name and info["lock_sha256"] == offer.lock.sha256()
    assert gpusetup.installed_state(str(root), Component.TORCH, offer.lock) is State.INSTALLED
    assert done.device == "Stand-in GPU", "what the test ran on, for the Done line"
    assert leftovers(root) == [], "no staged folder is left"
    assert list(Path(setup.cache).iterdir()) == [], "the downloads go once installed"


def test_a_runtime_whose_packages_are_gone_is_offered_again(tmp_path, index, setup):
    """Its runtime.json alone isn't a runtime: the worker can't load it (no site/)."""
    wheel = make_wheel(PACKAGES / "torch", "torch", "2.15.0")
    offer = torch_offer(tmp_path, index({wheel[0]: wheel[1]}), wheel)
    gpusetup.install(offer, amd("gfx1201"), setup)
    torch = Path(setup.root) / "torch"
    (torch / gpuruntime.SITE_DIR).rename(torch / "site-moved")
    state = gpusetup.installed_state(setup.root, Component.TORCH, offer.lock)
    assert state is State.MISSING, "Add puts it back"


def test_a_wheel_a_lock_pins_by_url_is_downloaded_once(tmp_path, index, setup):
    """pip installs the file setup checked, not the URL again (the gfx1031 ONNX Runtime)."""
    name, data = make_wheel(PACKAGES / "torch", "torch", "2.15.0")
    server = index({name: data})
    url = server.url.replace("/simple/", "/moved/torch/") + name
    lock = write_lock(
        tmp_path / "linux-torch-rocm-gfx1201.txt", server.url, {f"torch @ {url}": (name, data)}
    )
    offer = gpusetup.Offer(Component.TORCH, gpusetup.read_lock(str(lock)), Default.ON)
    gpusetup.install(offer, amd("gfx1201"), setup)
    assert (Path(setup.root) / "torch" / "site" / "torch" / "__init__.py").is_file()
    assert server.requests == [f"/moved/torch/{name}"], "one download, checked, then installed"


def test_the_steps_are_reported_in_order(tmp_path, index, setup):
    wheel = make_wheel(PACKAGES / "torch", "torch", "2.15.0")
    server = index({wheel[0]: wheel[1]})
    gpusetup.install(torch_offer(tmp_path, server, wheel), amd("gfx1201"), setup)
    seen = []
    for progress in setup.steps:
        if not seen or seen[-1] is not progress.step:
            seen.append(progress.step)
    assert seen == list(gpusetup.STEPS), "Downloading, Checking, Installing, Testing, Done"
    downloads = [p for p in setup.steps if p.step is Step.DOWNLOADING and p.filename]
    assert downloads[-1].done == downloads[-1].total == len(wheel[1]), (
        "the overall count reaches the lock's download size"
    )


def test_an_update_takes_the_old_ones_place_when_the_next_worker_starts(tmp_path, index, setup):
    root = Path(setup.root)
    marker = old_torch(root)
    wheel = make_wheel(PACKAGES / "torch", "torch", "2.15.0")
    server = index({wheel[0]: wheel[1]})
    offer = torch_offer(tmp_path, server, wheel)
    gpusetup.install(offer, amd("gfx1201"), setup)
    assert marker.exists(), "a worker may be running on the old one: it stays until one starts"
    assert gpusetup.installed_state(str(root), Component.TORCH, offer.lock) is State.STAGED, (
        "tested and waiting: setup doesn't offer it again"
    )
    loaded = gpuruntime.activate({gpuruntime.ROOT_ENV: str(root)}, path=[])
    assert loaded.problems == []
    assert not marker.exists(), "the new folder took the old one's place"
    assert gpusetup.installed_state(str(root), Component.TORCH, offer.lock) is State.INSTALLED
    assert leftovers(root) == [], "and the old one is gone, not set aside"


def start_worker(root: Path) -> subprocess.Popen:
    """The stand-in worker, started on the runtimes in `root`; it says what it loaded."""
    worker = subprocess.Popen(
        [sys.executable, str(TESTDATA / "standin_worker.py"), str(SRC)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, gpuruntime.ROOT_ENV: str(root)},
    )
    assert worker.stdout is not None
    return worker


def test_an_update_never_changes_the_files_under_a_running_worker(tmp_path, index, setup):
    """A worker between jobs imports more of PyTorch later: all of it from the one it started on."""
    root = Path(setup.root)
    first = make_wheel(PACKAGES / "torch", "torch", "2.15.0")
    gpusetup.install(
        torch_offer(tmp_path, index({first[0]: first[1]}), first), amd("gfx1201"), setup
    )
    worker = start_worker(root)
    assert worker.stdin and worker.stdout
    try:
        assert worker.stdout.readline().strip() == "started on torch-2.15.0.dist-info"
        update = make_wheel(PACKAGES / "torch", "torch", "2.16.0")
        lock = write_lock(
            tmp_path / "linux-torch-rocm-gfx1201.txt",
            index({update[0]: update[1]}).url,
            {"torch==2.16.0": update},
        )
        offer = gpusetup.Offer(Component.TORCH, gpusetup.read_lock(str(lock)), Default.ON)
        gpusetup.install(offer, amd("gfx1201"), setup)
        worker.stdin.write("next job\n")
        worker.stdin.flush()
        assert worker.stdout.readline().strip() == "next job on torch-2.15.0.dist-info", (
            "the update waits: no file of the running PyTorch changed"
        )
    finally:
        worker.stdin.close()
        worker.wait(30)
    worker = start_worker(root)
    assert worker.stdin and worker.stdout
    try:
        assert worker.stdout.readline().strip() == "started on torch-2.16.0.dist-info", (
            "the next worker starts on the update"
        )
    finally:
        worker.stdin.close()
        worker.wait(30)


def test_an_install_clears_what_a_killed_one_left(tmp_path, index, setup):
    """A closed terminal kills setup mid-install; the next install clears what it left."""
    root = Path(setup.root)
    killed = [".torch.new-k1ll3d", ".onnxruntime.old-k1ll3d"]
    for name in killed:
        (root / name / gpuruntime.SITE_DIR).mkdir(parents=True)
    wheel = make_wheel(PACKAGES / "torch", "torch", "2.15.0")
    server = index({wheel[0]: wheel[1]})
    gpusetup.install(torch_offer(tmp_path, server, wheel), amd("gfx1201"), setup)
    assert [name for name in killed if (root / name).exists()] == []


def test_a_file_that_isnt_the_pinned_one_changes_nothing(tmp_path, index, setup):
    marker = old_torch(Path(setup.root))
    wheel = make_wheel(PACKAGES / "torch", "torch", "2.15.0")
    tampered = make_wheel(PACKAGES / "torch", "torch", "2.15.0", padding=1)
    server = index({wheel[0]: tampered[1]})  # served under the pinned file's name
    with pytest.raises(gpusetup.HashMismatchError) as caught:
        gpusetup.install(torch_offer(tmp_path, server, wheel), amd("gfx1201"), setup)
    assert caught.value.step is Step.CHECKING, "it fails in Checking, before pip runs"
    assert marker.exists(), "the installed runtime is as it was"
    assert not (Path(setup.cache) / wheel[0]).exists(), "the bad file goes, so a retry downloads it"


def test_a_runtime_that_cant_run_on_the_gpu_changes_nothing(tmp_path, index, setup, monkeypatch):
    monkeypatch.setenv("STANDIN_PROBE", "fail")
    marker = old_torch(Path(setup.root))
    wheel = make_wheel(PACKAGES / "torch", "torch", "2.15.0")
    server = index({wheel[0]: wheel[1]})
    with pytest.raises(gpusetup.ProbeFailedError) as caught:
        gpusetup.install(torch_offer(tmp_path, server, wheel), amd("gfx1201"), setup)
    assert caught.value.step is Step.TESTING
    assert "no device code" in caught.value.reason, "the test's own words say why"
    assert marker.exists(), "the installed runtime is as it was"
    assert leftovers(Path(setup.root)) == [], "the staged folder is removed"


def test_a_cancel_mid_download_changes_nothing(tmp_path, index, setup):
    marker = old_torch(Path(setup.root))
    wheel = make_wheel(PACKAGES / "torch", "torch", "2.15.0", padding=4 << 20)
    server = index({wheel[0]: wheel[1]}, Body.SLOW)
    steps = setup.steps

    def cancel_once_moving(progress):
        steps.append(progress)
        if progress.step is Step.DOWNLOADING and progress.file_done:
            setup.cancel.set()

    setup.progress = cancel_once_moving
    with pytest.raises(gpusetup.CanceledError):
        gpusetup.install(torch_offer(tmp_path, server, wheel), amd("gfx1201"), setup)
    assert marker.exists(), "the installed runtime is as it was"
    assert list(Path(setup.cache).iterdir()) == [], "the partial file is removed"
    assert leftovers(Path(setup.root)) == []


def test_a_cancel_while_the_index_stalls_ends_at_once_and_downloads_nothing(tmp_path, index, setup):
    wheel = make_wheel(PACKAGES / "torch", "torch", "2.15.0")
    server = index({wheel[0]: wheel[1]})
    asked, answer = threading.Event(), threading.Event()
    page = server.page

    def stalled_page(project):
        asked.set()
        answer.wait(10)
        return page(project)

    server.page = stalled_page
    ended: list[BaseException] = []

    def run():
        try:
            gpusetup.install(torch_offer(tmp_path, server, wheel), amd("gfx1201"), setup)
        except BaseException as err:  # noqa: BLE001 - what the test looks at
            ended.append(err)

    worker = threading.Thread(target=run)
    worker.start()
    assert asked.wait(5)
    setup.cancel.set()
    worker.join(2)
    stalled = worker.is_alive()
    answer.set()
    worker.join(10)
    assert not stalled, "Cancel doesn't wait for the index to answer"
    assert ended and isinstance(ended[0], gpusetup.CanceledError)
    time.sleep(0.5)  # the abandoned read gets its answer meanwhile
    assert not any(path.endswith(".whl") for path in server.requests), "nothing is downloaded"


def test_a_cancel_while_testing_changes_nothing(tmp_path, index, setup, monkeypatch):
    """The GPU test can take minutes (MIOpen compiles kernels); Cancel must stop it."""
    monkeypatch.setenv("STANDIN_PROBE_WAIT", "1")
    marker = old_torch(Path(setup.root))
    wheel = make_wheel(PACKAGES / "torch", "torch", "2.15.0")
    server = index({wheel[0]: wheel[1]})
    testing = threading.Event()

    def cancel_when_testing(progress):
        if progress.step is Step.TESTING:
            testing.set()
            setup.cancel.set()

    setup.progress = cancel_when_testing
    with pytest.raises(gpusetup.CanceledError):
        gpusetup.install(torch_offer(tmp_path, server, wheel), amd("gfx1201"), setup)
    assert testing.is_set(), "it was canceled in Testing"
    assert marker.exists(), "the installed runtime is as it was"
    assert leftovers(Path(setup.root)) == []


def test_pip_failing_names_the_log_with_its_output(tmp_path, index, setup):
    not_a_wheel = ("torch-2.15.0-py3-none-any.whl", b"not a zip file")
    server = index({not_a_wheel[0]: not_a_wheel[1]})
    with pytest.raises(gpusetup.InstallFailedError) as caught:
        gpusetup.install(torch_offer(tmp_path, server, not_a_wheel), amd("gfx1201"), setup)
    assert caught.value.step is Step.INSTALLING
    log = Path(caught.value.log_path).read_text(encoding="utf-8")
    assert "torch-2.15.0-py3-none-any.whl" in log, (
        "pip's own output went to the log, not the screen"
    )
    assert leftovers(Path(setup.root)) == []


def test_a_pin_the_index_doesnt_list_fails_before_downloading(tmp_path, index, setup):
    wheel = make_wheel(PACKAGES / "torch", "torch", "2.15.0")
    server = index({})
    with pytest.raises(gpusetup.IndexLookupError) as caught:
        gpusetup.install(torch_offer(tmp_path, server, wheel), amd("gfx1201"), setup)
    assert caught.value.step is Step.DOWNLOADING
    assert "torch==2.15.0" in str(caught.value), "the error names the pin"


def test_too_little_free_space_fails_before_downloading(tmp_path, index, setup):
    wheel = make_wheel(PACKAGES / "torch", "torch", "2.15.0")
    server = index({wheel[0]: wheel[1]})
    offer = torch_offer(tmp_path, server, wheel)
    assert offer.lock
    huge = gpusetup.Lock(
        offer.lock.path, {**offer.lock.headers, "Download-Bytes": str(1 << 60)}, offer.lock.pins
    )
    with pytest.raises(gpusetup.NoSpaceError):
        gpusetup.install(gpusetup.Offer(Component.TORCH, huge, Default.ON), amd("gfx1201"), setup)
    assert server.requests == [], "nothing was downloaded"


def test_an_onnx_runtime_on_pytorchs_libraries_needs_pytorch_first(tmp_path, index, setup):
    wheel = make_wheel(PACKAGES / "onnxruntime", "onnxruntime", "1.32.0")
    server = index({wheel[0]: wheel[1]})
    (tmp_path / "linux-torch-cuda.txt").write_text(
        (LOCKS / "linux-torch-cuda.txt").read_text(encoding="ascii"), encoding="ascii"
    )
    lock = write_lock(
        tmp_path / "linux-ort-cuda13.txt",
        server.url,
        {"onnxruntime==1.32.0": wheel},
        ("Requires: linux-torch-cuda.txt",),
    )
    offer = gpusetup.Offer(Component.ONNXRUNTIME, gpusetup.read_lock(str(lock)), Default.OFF)
    with pytest.raises(gpusetup.LockError, match="add PyTorch first"):
        gpusetup.install(offer, nvidia((8, 9), "591.44"), setup)
    assert server.requests == [], "nothing was downloaded"


@pytest.mark.skipif(sys.platform == "win32", reason="the setup lock is flock's, on Linux")
def test_two_setups_never_run_at_once(tmp_path, index, setup):
    assert sys.platform != "win32"  # for pyright: fcntl is Linux's
    import fcntl

    wheel = make_wheel(PACKAGES / "torch", "torch", "2.15.0")
    server = index({wheel[0]: wheel[1]})
    Path(setup.root).mkdir(parents=True)
    with open(Path(setup.root) / ".setup.lock", "a+") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(gpusetup.BusyError):
            gpusetup.install(torch_offer(tmp_path, server, wheel), amd("gfx1201"), setup)


# ---------------------------------------------------------------------------
# Windows: PyTorch added to the directml worker (gpubackend.WindowsWorker)
# ---------------------------------------------------------------------------
WINDOWS = TESTDATA / "windows"


class Mode(enum.Enum):
    """How the stand-in Enable-PyTorch.ps1 -Stage ends (windows/standin_enable.py)."""

    PASS = "pass"
    FAIL = "fail"
    HANG = "hang"


@pytest.mark.parametrize(
    ("platform", "wheel"),
    [
        (gpusetup.Platform.LINUX_X86_64, "torch-2.15.0-cp312-cp312-manylinux_2_28_x86_64.whl"),
        # The worker's Python 3.12, not the window's MSYS2 Python.
        (gpusetup.Platform.WINDOWS_AMD64, "torch-2.15.0-cp312-cp312-win_amd64.whl"),
    ],
    ids=["linux", "windows"],
)
def test_each_platform_gets_its_own_wheel(platform, wheel):
    lock = gpusetup.read_lock(str(TESTDATA / "index" / "torch-lock.txt"))
    page = (TESTDATA / "index" / "torch.html").read_bytes()
    pages = {
        "https://index.example/whl/torch/": download.Page(page, "https://index.example/whl/torch/")
    }
    (found,) = gpusetup.find_files(lock, pages.__getitem__, platform)
    assert found.filename == wheel


@pytest.mark.parametrize(
    ("case", "state"),
    [
        ("no-pytorch", State.MISSING),
        ("pytorch", State.INSTALLED),
        # versions.json names another torch than the lock: a release moved it on.
        ("older-pytorch", State.OUTDATED),
    ],
    ids=["missing", "installed", "outdated"],
)
def test_windows_offers_pytorch_against_what_the_worker_has(case, state):
    answer = gpubackend.read_gpu_check(str(WINDOWS / case / "gpu-check.txt"))
    scan = gpubackend.scan_from(answer, str(WINDOWS / "locks"), str(WINDOWS / case / "worker"))
    assert scan.gpu.label == "AMD Radeon RX 9070 XT (gfx1201)"
    assert scan.offers.torch.title == "PyTorch (gfx1201)"
    assert scan.offers.torch.state is state
    assert scan.offers.onnx.state is State.BUILT_IN, "DirectML runs the ONNX models already"


def test_windows_says_why_a_gpu_gets_no_pytorch_in_the_gpu_checks_words():
    answer = gpubackend.read_gpu_check(str(WINDOWS / "gtx-1080" / "gpu-check.txt"))
    scan = gpubackend.scan_from(
        answer, str(WINDOWS / "locks"), str(WINDOWS / "no-pytorch" / "worker")
    )
    assert not scan.offers.torch.available
    assert scan.offers.torch.why_not == (
        "PyTorch's CUDA build needs an RTX 20 series or newer (compute capability 7.5); "
        "this GPU is 6.1"
    )


def test_a_gpu_check_that_wrote_nothing_offers_nothing():
    answer = gpubackend.read_gpu_check(str(WINDOWS / "nothing-here.txt"))
    scan = gpubackend.scan_from(
        answer, str(WINDOWS / "locks"), str(WINDOWS / "no-pytorch" / "worker")
    )
    assert scan.offers.torch.why_not == "the GPU check didn't run"


def run_standin(tmp_path, mode: Mode, cancel_at: Step | None = None):
    """Follow the stand-in script as the window follows Enable-PyTorch.ps1 -Stage."""
    staged = tmp_path / "worker.new-1234abcd"
    argv = [sys.executable, str(WINDOWS / "standin_enable.py"), mode.value, str(staged)]
    cancel = threading.Event()
    steps = []

    def report(progress):
        steps.append(progress.step)
        if progress.step is cancel_at:
            cancel.set()

    device = gpubackend.follow_script(
        argv, str(staged), report, cancel, str(tmp_path / "setup.log")
    )
    return device, steps, staged


def test_windows_follows_the_scripts_steps_to_the_staged_worker(tmp_path):
    device, steps, staged = run_standin(tmp_path, Mode.PASS)
    assert device == "Stand-in GPU"
    assert staged.is_dir()
    assert steps == [Step.TESTING], "Installing is the window's to say; Testing the script's"
    assert "==> PyTorch runs on Stand-in GPU" in (tmp_path / "setup.log").read_text("utf-8")


def test_windows_says_why_the_script_failed_in_its_own_words(tmp_path):
    with pytest.raises(gpubackend.ScriptFailedError) as failed:
        run_standin(tmp_path, Mode.FAIL)
    assert str(failed.value) == "PyTorch can't run BiRefNet on this GPU: no HIP device"
    assert failed.value.step is Step.TESTING


def test_a_cancel_while_the_script_tests_removes_the_worker_it_built(tmp_path):
    with pytest.raises(gpusetup.CanceledError):
        run_standin(tmp_path, Mode.HANG, cancel_at=Step.TESTING)
    assert not (tmp_path / "worker.new-1234abcd").exists()


@pytest.fixture
def staged_worker(tmp_path, monkeypatch):
    """A worker, a tested one staged beside it, and the background clean-up recorded."""
    worker = tmp_path / "worker"
    worker.mkdir()
    (worker / "which.txt").write_text("old", encoding="utf-8")
    staged = tmp_path / "worker.new-1234abcd"
    staged.mkdir()
    (staged / "which.txt").write_text("new", encoding="utf-8")
    started = []
    monkeypatch.setattr(gpubackend.subprocess, "Popen", lambda argv, **kw: started.append(argv))
    backend = gpubackend.WindowsWorker(str(tmp_path / "tools"), str(worker), str(tmp_path / "data"))
    (tmp_path / "data").mkdir()
    backend.staged = str(staged)
    return backend, worker, started


def test_putting_the_staged_worker_in_place_swaps_it_and_removes_the_old_one_after(staged_worker):
    backend, worker, started = staged_worker
    backend.put_in_place()
    assert (worker / "which.txt").read_text("utf-8") == "new"
    assert not backend.waiting()
    (argv,) = started
    old = argv[argv.index("-RemoveOld") + 1]
    assert Path(old, "which.txt").read_text("utf-8") == "old", "removed by the script, later"


def test_a_staged_worker_that_cant_move_in_leaves_the_old_one_in_place(staged_worker):
    backend, worker, started = staged_worker
    backend.staged = str(worker.parent / "worker.new-gone")
    with pytest.raises(OSError):
        backend.put_in_place()
    assert (worker / "which.txt").read_text("utf-8") == "old"
    assert started == [], "nothing to remove"


WINDOWS_ONLY = pytest.mark.skipif(
    sys.platform != "win32", reason="Windows PowerShell runs the directml build's scripts"
)


@pytest.fixture
def directml(tmp_path, index):
    """A directml worker in a profile folder named outside the console's code page.

    Its scripts are the stand-ins the UI tests run (windows/tools), under the
    real Windows PowerShell; the download, hash check and renames are real.
    """
    worker = tmp_path / "João Gonçalves" / "AppData" / "worker"
    worker.mkdir(parents=True)
    (worker / "which.txt").write_text("old", encoding="utf-8")
    tools = tmp_path / "tools"
    shutil.copytree(WINDOWS / "tools", tools)
    (tools / "locks").mkdir()
    wheel = make_wheel(PACKAGES / "torch", "torch", "2.15.0")
    lock = write_lock(
        tools / "locks" / "windows-torch-rocm-gfx1201.txt",
        index({wheel[0]: wheel[1]}).url,
        {"torch==2.15.0": wheel},
    )
    offer = gpusetup.Offer(Component.TORCH, gpusetup.read_lock(str(lock)), Default.ON)
    backend = gpubackend.WindowsWorker(str(tools), str(worker), str(tmp_path / "data"))
    return backend, worker, offer


def staged_folders(worker: Path) -> list[str]:
    return sorted(p.name for p in worker.parent.glob(f"{worker.name}.new-*"))


@WINDOWS_ONLY
def test_windows_puts_the_worker_in_place_whatever_letters_the_profile_has(directml, monkeypatch):
    backend, worker, offer = directml
    device = backend.install(offer, amd("gfx1201"), lambda progress: None, threading.Event())
    assert device == "Stand-in GPU"
    monkeypatch.setattr(gpubackend.subprocess, "Popen", lambda argv, **kw: None)  # -RemoveOld
    backend.put_in_place()
    assert (worker / "installed.txt").read_text("utf-8").startswith("torch-2.15.0"), (
        "the tested worker is the one in place"
    )
    assert staged_folders(worker) == [], "no copy of the worker is left behind"


@WINDOWS_ONLY
def test_a_tested_worker_waiting_for_the_window_is_never_offered_again(directml):
    backend, worker, offer = directml
    backend.install(offer, amd("gfx1201"), lambda progress: None, threading.Event())
    scan = backend.scan()
    assert scan.offers.torch.state is State.STAGED, "no Add: one install waits already"


@WINDOWS_ONLY
def test_a_tested_worker_that_cant_move_in_yet_waits_for_the_next_try(directml, monkeypatch):
    backend, worker, offer = directml
    backend.install(offer, amd("gfx1201"), lambda progress: None, threading.Event())
    monkeypatch.setattr(gpubackend.subprocess, "Popen", lambda argv, **kw: None)  # -RemoveOld
    # A file open in the worker (a scanner reading it) keeps Windows from renaming its folder.
    with open(worker / "which.txt", encoding="utf-8"), pytest.raises(OSError):
        backend.put_in_place()
    assert backend.waiting(), "the tested worker is still there for the next restart"
    assert (worker / "which.txt").read_text("utf-8") == "old"
    backend.put_in_place()
    assert (worker / "installed.txt").is_file()


@WINDOWS_ONLY
def test_the_window_clears_worker_copies_a_closed_session_left(directml, tmp_path):
    backend, worker, offer = directml
    # A session closed while its copy was still being built: it never passed its test.
    unfinished = worker.parent / "worker.new-0badc0de"
    unfinished.mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "worker-copies.txt").write_text(f"{unfinished}\n", encoding="utf-8")
    # Setup's own run ("Add PyTorch to bg-be-gone") builds its copy here too.
    setups = worker.parent / "worker.new-5678ef90"
    setups.mkdir()
    next_session = gpubackend.WindowsWorker(backend.tools, str(worker), str(tmp_path / "data"))
    next_session.clear_leftovers()
    assert staged_folders(worker) == [setups.name], "only the window's own copies go"
    assert (worker / "which.txt").read_text("utf-8") == "old"


@WINDOWS_ONLY
def test_a_tested_worker_a_closed_session_couldnt_move_in_moves_in_at_the_next_start(
    directml, tmp_path, monkeypatch
):
    """As the toast promised: "It's tried again when bg-be-gone restarts"."""
    backend, worker, offer = directml
    backend.install(offer, amd("gfx1201"), lambda progress: None, threading.Event())
    monkeypatch.setattr(gpubackend.subprocess, "Popen", lambda argv, **kw: None)  # -RemoveOld
    with open(worker / "which.txt", encoding="utf-8"), pytest.raises(OSError):
        backend.put_in_place()  # the window's close, with a file in the worker open
    next_session = gpubackend.WindowsWorker(backend.tools, str(worker), str(tmp_path / "data"))
    next_session.clear_leftovers()
    assert next_session.waiting(), "the tested copy stays, for this start to put in place"
    next_session.put_in_place()
    assert (worker / "installed.txt").is_file()
    assert staged_folders(worker) == []
    third_session = gpubackend.WindowsWorker(backend.tools, str(worker), str(tmp_path / "data"))
    assert not third_session.waiting(), "in place: nothing waits any more"


RTX_3060 = Gpu(Vendor.NVIDIA, "NVIDIA GeForce RTX 3060", cap=(8, 6), driver="580.65")


def test_an_rtx_without_pytorch_is_offered_the_onnx_runtime_that_brings_its_own_libraries(
    tmp_path, monkeypatch
):
    """CUDA 13's runs on PyTorch's CUDA libraries: without PyTorch it can only fail."""
    monkeypatch.setattr(gpusetup, "detect", lambda: RTX_3060)
    backend = gpubackend.AppImageRuntimes(str(tmp_path / "runtimes"), sys.executable)
    onnx = backend.scan().offers.onnx
    assert onnx.lock is not None
    assert onnx.lock.name == "linux-ort-cuda12.txt"


def test_the_window_puts_an_update_in_place_once_its_worker_is_closed(tmp_path, index, setup):
    root = Path(setup.root)
    marker = old_torch(root)
    wheel = make_wheel(PACKAGES / "torch", "torch", "2.15.0")
    gpusetup.install(
        torch_offer(tmp_path, index({wheel[0]: wheel[1]}), wheel), amd("gfx1201"), setup
    )
    backend = gpubackend.AppImageRuntimes(str(root), sys.executable)
    assert backend.waiting(), "the window closes its worker first"
    backend.put_in_place()
    assert not marker.exists()
    assert not backend.waiting()
