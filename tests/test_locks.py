"""The PyTorch locks the installers add: hash-checked, self-describing, and one per GPU target.

Enable-PyTorch.ps1 and install.sh install from packaging/locks with
--require-hashes, from the index each lock names, and quote the size each
lock records. These checks keep a regenerated or hand-edited lock from
breaking that on a user's PC, which no CI runner can try (none has the GPU).
"""

import re
from pathlib import Path

import pytest

LOCKS = Path(__file__).resolve().parent.parent / "packaging" / "locks"
MODULE = LOCKS.parent / "BgBeGone.Windows.psm1"
TORCH_LOCKS = sorted(LOCKS.glob("*-torch-*.txt"))

PIN = re.compile(r"^([A-Za-z0-9_.-]+)==(\S+)")
HASH = re.compile(r"--hash=sha256:([0-9a-f]+)\b")


def entries(lock):
    """{name: [sha256, ...]} for each pinned package in a lock."""
    pins, name = {}, None
    for line in lock.read_text(encoding="ascii").splitlines():
        if m := PIN.match(line):
            name = m.group(1)
            pins[name] = []
        elif name and (m := HASH.search(line)):
            pins[name].append(m.group(1))
    return pins


def header(lock, key):
    m = re.search(rf"^# {key}: (\S+)$", lock.read_text(encoding="ascii"), re.MULTILINE)
    return m.group(1) if m else None


def torch_pin(lock):
    """The torch version a lock pins, e.g. 2.15.0+cu132."""
    m = re.search(r"^torch==(\S+)", lock.read_text(encoding="ascii"), re.MULTILINE)
    return m.group(1) if m else None


def test_there_are_torch_locks():
    assert TORCH_LOCKS, "packaging/locks holds no PyTorch lock"


@pytest.mark.parametrize("lock", TORCH_LOCKS, ids=lambda p: p.name)
def test_every_pin_has_a_sha256_hash(lock):
    pins = entries(lock)
    assert "torch" in pins, "a PyTorch lock pins torch"
    for name, hashes in pins.items():
        assert hashes, f"{name} has no hash, so --require-hashes refuses the whole lock"
        bad = [h for h in hashes if len(h) != 64]
        assert not bad, f"{name} has a sha256 that isn't 64 hex digits: {bad}"


@pytest.mark.parametrize("lock", TORCH_LOCKS, ids=lambda p: p.name)
def test_every_lock_names_its_index_and_size(lock):
    index = header(lock, "Index-Url")
    assert index and index.startswith("https://") and index.endswith("/"), (
        "the installers download from the index the lock names"
    )
    size = header(lock, "Download-Bytes")
    assert size and int(size) > 100 * 2**20, "the prompts quote the lock's download size"


@pytest.mark.parametrize("lock", TORCH_LOCKS, ids=lambda p: p.name)
def test_the_build_matches_the_index(lock):
    torch = torch_pin(lock)
    index = header(lock, "Index-Url")
    assert torch is not None and index is not None, "a PyTorch lock pins torch and names its index"
    if "-torch-rocm-" in lock.name:
        gfx = lock.stem.rsplit("-", 1)[1]
        assert "+rocm" in torch and "repo.amd.com" in index, "AMD's PyTorch comes from AMD's index"
        assert f"amd-torch-device-{gfx}" in entries(lock), (
            "the lock carries device code for its own gfx target, and no other's"
        )
    else:
        assert "+cu" in torch and "download.pytorch.org" in index, (
            "the CUDA build comes from PyTorch's index"
        )


def gfx_targets(prefix):
    return {p.stem.rsplit("-", 1)[1] for p in LOCKS.glob(f"{prefix}-torch-rocm-gfx*.txt")}


def test_windows_detects_exactly_the_targets_it_has_locks_for():
    """The device table in the module and the locks list the same AMD targets."""
    table = set(re.findall(r"Gfx = '(gfx[0-9a-f]+)'", MODULE.read_text(encoding="ascii")))
    assert table == gfx_targets("windows"), (
        "a detected target without a lock is never offered; a lock no GPU maps to is dead weight"
    )


def test_linux_and_windows_lock_the_same_targets():
    linux = gfx_targets("linux")
    if not linux:
        pytest.skip("no Linux PyTorch locks yet")
    assert linux == gfx_targets("windows")


def test_both_systems_pin_the_same_torch():
    versions = {}
    for lock in TORCH_LOCKS:
        torch = torch_pin(lock)
        assert torch is not None, f"{lock.name} pins no torch"
        versions.setdefault(torch.split("+")[0], []).append(lock.name)
    assert len(versions) == 1, f"every lock pins one torch release: {versions}"


# The GPU ONNX Runtime locks Linux setup adds beside an AppImage (lock-linux-ort.py).
ORT_LOCKS = sorted(LOCKS.glob("linux-ort-*.txt"))
ORT_PIN = re.compile(r"^([A-Za-z0-9_.-]+)(?:==\S+| @ \S+)")


def ort_entries(lock):
    """{name: [sha256, ...]}, for pins by version and by URL alike."""
    pins, name = {}, None
    for line in lock.read_text(encoding="ascii").splitlines():
        if m := ORT_PIN.match(line):
            name = m.group(1)
            pins[name] = []
        elif name and (m := HASH.search(line)):
            pins[name].append(m.group(1))
    return pins


def test_there_are_onnx_runtime_locks():
    assert ORT_LOCKS, "packaging/locks holds no GPU ONNX Runtime lock"


@pytest.mark.parametrize("lock", ORT_LOCKS, ids=lambda p: p.name)
def test_an_onnx_runtime_lock_pins_onnx_runtime_with_hashes_and_its_size(lock):
    pins = ort_entries(lock)
    assert {"onnxruntime-gpu", "onnxruntime-rocm"} & set(pins), "it installs an ONNX Runtime"
    for name, hashes in pins.items():
        assert hashes and all(len(h) == 64 for h in hashes), f"{name} needs a sha256 hash"
    assert (header(lock, "Index-Url") or "").startswith("https://"), "setup finds each pin there"
    assert int(header(lock, "Download-Bytes") or 0) > 10 * 2**20, "the prompts quote its size"


@pytest.mark.parametrize("lock", [p for p in ORT_LOCKS if "-rocm" in p.name], ids=lambda p: p.name)
def test_a_rocm_lock_says_which_gpus_and_libraries_it_needs(lock):
    """Setup offers it only for a target it has code for, on a system with these libraries."""
    assert re.fullmatch(r"(gfx[0-9a-f]+ ?)+", header_line(lock, "Gfx-Targets") or ""), (
        "Gfx-Targets lists the targets it has device code for"
    )
    assert "libamdhip64.so.7" in (header_line(lock, "Needs-Libs") or ""), "it links ROCm 7's HIP"


def header_line(lock, key):
    m = re.search(rf"^# {key}: (.+)$", lock.read_text(encoding="ascii"), re.MULTILINE)
    return m.group(1) if m else None


def test_the_cuda_13_lock_adds_only_what_pytorchs_lock_lacks():
    """It runs on PyTorch's CUDA libraries: pinning another version of one would load two."""
    lock = LOCKS / "linux-ort-cuda13.txt"
    requires = header(lock, "Requires")
    assert requires, "it names the lock it runs on"
    required = LOCKS / requires
    assert required.is_file(), "it names the lock it runs on"
    overlap = set(ort_entries(lock)) & set(entries(required))
    assert not overlap, f"pinned in both: {sorted(overlap)}"
