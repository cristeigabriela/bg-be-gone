# shellcheck shell=bash
# The TORCH_* results are read by whoever sources this file.
# shellcheck disable=SC2034
#
# PyTorch on top of the Linux worker venv: which build this GPU runs, and the
# pinned, hash-checked lock it installs from (packaging/lock-torch.ps1 writes
# them). Sourced by install.sh, and by packaging/test-torch-linux.sh, which
# runs it on stand-in GPUs. Only definitions: sourcing it does nothing.
#
# - AMD: TheRock's wheels for the card's own gfx target, which install.sh
#   reads from the kernel driver (amdkfd). Each target's wheels carry device
#   code for that target alone, so no card ever runs another's kernels.
# - NVIDIA: PyTorch's CUDA wheels, for compute capability 7.5 and up.
# - Anything else: none; ONNX Runtime runs BiRefNet as before.

# PyTorch 2.15's CUDA 13.2 wheels carry kernels for compute capability 7.5
# (Turing, RTX 20 and GTX 16) up to 12.0 (Blackwell, RTX 50); RTX 40 runs the
# 8.6 ones. CUDA 13 needs driver branch R580 or later. Both from PyTorch's
# RELEASE.md and NVIDIA's CUDA 13 release notes.
TORCH_CUDA_MIN_CAP="7.5"
TORCH_CUDA_MIN_DRIVER=580

# The value of a "# Key: value" line in a lock's header. A checkout made on
# Windows can end its lines in CRLF, so the CR goes too.
lock_header() {
  tr -d '\r' <"$1" | sed -n "s/^# $2: //p" | head -n 1
}

# A GB as the prompts count it (2^30 bytes), as the Windows installers do.
BYTES_PER_GB=1073741824

# "about 1.2 GB" for a byte count.
format_size() {
  awk -v b="${1:-0}" -v gb="$BYTES_PER_GB" 'BEGIN { if (b <= 0) print "a few GB"; else printf "about %.1f GB\n", b / gb }'
}

# The first NVIDIA GPU as "name|compute capability|driver version", as its
# driver's nvidia-smi reports it. Fails without nvidia-smi or a GPU.
nvidia_gpu_info() {
  command -v nvidia-smi >/dev/null 2>&1 || return 1
  local line
  line="$(nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader 2>/dev/null | head -n 1)" || return 1
  printf '%s\n' "$line" | awk -F', *' 'NF == 3 && $2 ~ /^[0-9]+\.[0-9]+$/ { print $1 "|" $2 "|" $3; ok = 1 } END { exit !ok }'
}

# True when version $1 (major.minor) is at least $2.
version_at_least() {
  awk -v a="$1" -v b="$2" 'BEGIN { split(a, x, "."); split(b, y, ".");
    exit !((x[1] + 0 > y[1] + 0) || (x[1] + 0 == y[1] + 0 && x[2] + 0 >= y[2] + 0)) }'
}

# Decide which PyTorch build runs here, from the vendor install.sh detected
# ($1: amd, nvidia or anything else), the AMD gfx target ($2, from amdkfd)
# and the locks folder ($3). Sets:
#   TORCH_STATUS  supported when there is a build for this GPU, else unsupported
#   TORCH_REASON  why not, when not
#   TORCH_GPU     the GPU, worded for a prompt
#   TORCH_GFX, TORCH_CUDA, TORCH_LOCK, TORCH_INDEX, TORCH_BYTES
pick_torch_build() {
  local vendor="$1" arch="$2" locks="$3" info name cap driver
  TORCH_STATUS=unsupported TORCH_REASON="" TORCH_GPU="" TORCH_GFX="" TORCH_CUDA=""
  TORCH_LOCK="" TORCH_INDEX="" TORCH_BYTES=0
  case "$vendor" in
    amd)
      if [ -z "$arch" ]; then
        TORCH_GPU="your AMD GPU"
        TORCH_REASON="the kernel driver reports no gfx target for it"
        return
      fi
      TORCH_GPU="your AMD GPU ($arch)"
      TORCH_GFX="$arch"
      TORCH_LOCK="$locks/linux-torch-rocm-$arch.txt"
      ;;
    nvidia)
      if ! info="$(nvidia_gpu_info)"; then
        TORCH_GPU="your NVIDIA GPU"
        TORCH_REASON="nvidia-smi didn't report it"
        return
      fi
      IFS='|' read -r name cap driver <<<"$info"
      TORCH_GPU="$name"
      if ! version_at_least "$cap" "$TORCH_CUDA_MIN_CAP"; then
        TORCH_REASON="PyTorch's CUDA build needs an RTX 20 series or newer (compute capability $TORCH_CUDA_MIN_CAP); this GPU is $cap"
        return
      fi
      if [ "${driver%%.*}" -lt "$TORCH_CUDA_MIN_DRIVER" ] 2>/dev/null; then
        TORCH_REASON="PyTorch's CUDA build needs NVIDIA driver $TORCH_CUDA_MIN_DRIVER or later; this one is $driver. Update the driver, then run ./install.sh again"
        return
      fi
      TORCH_LOCK="$locks/linux-torch-cuda.txt"
      ;;
    *)
      TORCH_REASON="no NVIDIA or AMD GPU was found"
      return
      ;;
  esac
  if [ ! -f "$TORCH_LOCK" ]; then
    TORCH_REASON="bg-be-gone has no PyTorch build for ${TORCH_GFX:-it} yet"
    TORCH_LOCK=""
    return
  fi
  TORCH_INDEX="$(lock_header "$TORCH_LOCK" Index-Url)"
  TORCH_BYTES="$(lock_header "$TORCH_LOCK" Download-Bytes)"
  if [ -z "$TORCH_INDEX" ]; then
    TORCH_REASON="$TORCH_LOCK names no index"
    return
  fi
  if [ "$vendor" = nvidia ]; then
    # The CUDA version is in torch's local version: 2.15.0+cu132 is 13.2.
    TORCH_CUDA="$(tr -d '\r' <"$TORCH_LOCK" | sed -n 's/^torch==[^+]*+cu\([0-9]*\)\([0-9]\)[ \\]*$/\1.\2/p' | head -n 1)"
  fi
  TORCH_STATUS=supported
}

# profile.json for a venv with PyTorch (after pick_torch_build): what is
# installed, which engines/selection.py reads. $1 is the ONNX Runtime
# flavour (cpu, cuda or rocm).
torch_profile_json() {
  local detail
  if [ -n "$TORCH_GFX" ]; then
    detail="\"vendor\": \"amd\", \"gfx\": \"$TORCH_GFX\""
  else
    detail="\"vendor\": \"nvidia\", \"cuda\": \"$TORCH_CUDA\""
  fi
  printf '{"engines": ["torch", "ort"], "variant": "%s", "torch": {%s}}\n' "$1" "$detail"
}
