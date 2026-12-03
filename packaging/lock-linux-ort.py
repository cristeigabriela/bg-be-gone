# /// script
# requires-python = ">=3.11"
# dependencies = ["pyelftools==0.32"]
# ///
"""Regenerate the GPU ONNX Runtime locks Linux setup installs beside an AppImage.

    uv run packaging/lock-linux-ort.py

Writes, in packaging/locks:

- linux-ort-cuda12.txt: onnxruntime-gpu on CUDA 12 with NVIDIA's libraries,
  for GPUs PyTorch's CUDA 13 build doesn't run on (a GTX 10).
- linux-ort-cuda13.txt: onnxruntime-gpu on CUDA 13, on top of PyTorch's lock:
  it pins only what linux-torch-cuda.txt doesn't already install.
- linux-ort-rocm.txt: the stock onnxruntime-rocm, which needs ROCm 7 installed.
- linux-ort-rocm-gfx1031.txt: the gfx1031 build (RX 6700/6750 XT), from its
  own release.

Each lists only ONNX Runtime and the GPU libraries it brings: the AppImage
already has numpy, protobuf and the rest. Setup (src/bgbg/gpusetup.py)
installs them with --no-deps --require-hashes, and reads the header:

    # Index-Url:               where each pin is found
    # Download-Bytes:          what installing it downloads, for the prompts
    # Requires:                the lock whose files it runs on
    # Min-Compute-Capability:  the oldest NVIDIA GPU its kernels run on
    # Min-Driver:              the oldest NVIDIA driver branch its CUDA runs on
    # Gfx-Targets:             the AMD targets the ROCm build has device code for
    # Needs-Libs:              the system libraries the ROCm build links

The ROCm headers are read from each provider binary itself, so a new
onnxruntime-rocm can't claim a GPU it has no code for.
"""

from __future__ import annotations

import hashlib
import io
import re
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCKS = ROOT / "packaging" / "locks"
sys.path.insert(0, str(ROOT / "src" / "bgbg"))

import gpusetup  # noqa: E402
from elftools.elf.dynamic import DynamicSection  # noqa: E402
from elftools.elf.elffile import ELFFile  # noqa: E402

PYPI = "https://pypi.org/simple/"
PLATFORM = "x86_64-manylinux_2_28"
# onnxruntime-rocm's wheels are manylinux_2_34: glibc 2.34 or newer, as ROCm 7 needs anyway.
ROCM_PLATFORM = "x86_64-manylinux_2_34"

# ONNX Runtime 1.24.4 is PyPI's last onnxruntime-gpu on CUDA 12 (1.25 moved to
# CUDA 13); the Windows CUDA worker pins it too (windows-worker-cuda.txt).
# cuDNN 9.10 is the last with device code for Pascal (sm_60, sm_61) in every
# library, beside Turing up to Blackwell; from 9.11, cudnn_ops and cudnn_cnn
# start at sm_75. Windows pins the same (lock-windows-worker.ps1).
CUDA12 = [
    "onnxruntime-gpu[cuda,cudnn]==1.24.4",
    "nvidia-cublas-cu12",
    "nvidia-cudnn-cu12==9.10.2.21",
]
# Its CUDA build carries kernels for sm_60 up (sm_60 runs on a GTX 10's 6.1);
# CUDA 12 needs driver branch R525 or later.
CUDA12_HEADERS = ["Min-Compute-Capability: 6.0", "Min-Driver: 525"]
CUDA13 = ["onnxruntime-gpu[cuda,cudnn]==1.32.0"]
# The last onnxruntime-rocm: ONNX Runtime 1.23 removed the ROCm provider.
ROCM = ["onnxruntime-rocm==1.22.2.post3"]
GFX1031_URL = (
    "https://github.com/cristeigabriela/onnxruntime-rocm-gfx1031/releases/download/"
    "v1.22.2-gfx1031/onnxruntime_rocm-1.22.2-cp312-cp312-linux_x86_64.whl"
)

# What a lock keeps: ONNX Runtime and NVIDIA's libraries. The AppImage has the rest.
KEEP = re.compile(r"^(onnxruntime(-gpu|-rocm)?|nvidia-.*)$")
# Libraries every Linux has; Needs-Libs lists the rest.
SYSTEM_LIBS = re.compile(r"^(libc|libm|libdl|libpthread|librt|libgcc_s|libstdc\+\+|ld-linux)")


def compile_lock(requirements: list[str], extra: list[str], platform: str = PLATFORM) -> str:
    """uv's hash-pinned lock for `requirements`, as text."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "lock.txt"
        subprocess.run(
            [
                "uv",
                "pip",
                "compile",
                "-",
                "-o",
                str(out),
                "--generate-hashes",
                "--quiet",
                "--python-platform",
                platform,
                "--python-version",
                "3.12",
                "--no-header",
                "--index-url",
                PYPI,
                *extra,
            ],
            input="\n".join(requirements),
            text=True,
            check=True,
        )
        return out.read_text(encoding="utf-8")


def entries(text: str) -> list[list[str]]:
    """The lock's entries, each its lines: `name==version \\`, its hashes and `# via`."""
    found: list[list[str]] = []
    for line in text.splitlines():
        if re.match(r"^[A-Za-z0-9_.-]+(==| @ )", line):
            found.append([line])
        elif found and line.startswith(" "):
            found[-1].append(line)
    return found


def pinned(entry: list[str]) -> str:
    return re.split(r"==| @ ", entry[0])[0].lower()


def write(name: str, text: str, headers: list[str], keep=KEEP.match) -> Path:
    """Write the entries of `text` that `keep` keeps, under the header setup reads."""
    path = LOCKS / name
    kept = [e for e in entries(text) if keep(pinned(e))]
    body = [line for e in kept for line in e if not line.strip().startswith("#")]

    def render(size: int) -> str:
        head = [
            "# This file was autogenerated by packaging/lock-linux-ort.py",
            f"# Index-Url: {PYPI}",
            f"# Download-Bytes: {size}",
            *headers,
        ]
        return "\n".join(head + body) + "\n"

    # Written once to find each file, then again with what they weigh.
    path.write_text(render(0), encoding="ascii", newline="\n")
    # Linux's files, wherever this runs.
    files = gpusetup.find_files(
        gpusetup.read_lock(str(path)), platform=gpusetup.Platform.LINUX_X86_64
    )
    size = sum(_size(f.url) for f in files)
    path.write_text(render(size), encoding="ascii", newline="\n")
    print(f"{name}: {len(kept)} pins, {size / 2**20:.0f} MB")
    return path


def _size(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        return int(response.headers["Content-Length"])


def rocm_headers(path: Path) -> list[str]:
    """Gfx-Targets and Needs-Libs, read from the ROCm provider in the lock's wheel."""
    lock = gpusetup.read_lock(str(path))
    files = gpusetup.find_files(lock, platform=gpusetup.Platform.LINUX_X86_64)
    (wheel,) = [f for f in files if "onnxruntime" in f.filename]
    with urllib.request.urlopen(wheel.url, timeout=300) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    assert digest in wheel.pin.hashes, f"{wheel.filename} hashes to {digest}, not the lock's"
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        provider = z.read("onnxruntime/capi/libonnxruntime_providers_rocm.so")
    targets = sorted(set(re.findall(rb"amdgcn-amd-amdhsa--(gfx[0-9a-f]+)", provider)))
    elf = ELFFile(io.BytesIO(provider))
    needed = [
        tag.needed
        for section in elf.iter_sections()
        if isinstance(section, DynamicSection)
        for tag in section.iter_tags()
        if tag.entry.d_tag == "DT_NEEDED"
    ]
    libs = [lib for lib in needed if not SYSTEM_LIBS.match(lib)]
    return [
        f"# Gfx-Targets: {' '.join(t.decode() for t in targets)}",
        f"# Needs-Libs: {' '.join(libs)}",
    ]


def main() -> None:
    write("linux-ort-cuda12.txt", compile_lock(CUDA12, []), [f"# {h}" for h in CUDA12_HEADERS])

    torch = LOCKS / "linux-torch-cuda.txt"
    torch_pins = {pinned(e): e[0] for e in entries(torch.read_text(encoding="ascii"))}
    text = compile_lock(CUDA13, ["-c", str(torch)])

    def new_to_torch(name: str) -> bool:
        return bool(KEEP.match(name)) and name not in torch_pins

    write("linux-ort-cuda13.txt", text, ["# Requires: linux-torch-cuda.txt"], new_to_torch)

    for name, requirement in (
        ("linux-ort-rocm.txt", ROCM),
        ("linux-ort-rocm-gfx1031.txt", [f"onnxruntime-rocm @ {GFX1031_URL}"]),
    ):
        path = write(name, compile_lock(requirement, ["--no-deps"], ROCM_PLATFORM), [])
        lines = path.read_text(encoding="ascii").splitlines()
        lines[3:3] = rocm_headers(path)
        path.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")


if __name__ == "__main__":
    main()
