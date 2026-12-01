#!/usr/bin/env bash
# Install bg-be-gone for the current user: build the worker virtualenv,
# register the desktop entry and icon. Re-runnable (idempotent).
set -euo pipefail

ROOT="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
DATA="${XDG_DATA_HOME:-$HOME/.local/share}/bg-be-gone"
VENV="$DATA/venv"
GPU_ENV="$DATA/gpu.env"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
ICONS="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/512x512/apps"
BINDIR="$HOME/.local/bin"

# Worker needs Python 3.11 or 3.12 (onnxruntime); the system Python may be newer.
PYVER="3.12"

# --segment-only builds a lean venv with just the Segment Anything stack
# (onnxruntime + numpy + pillow) and no rembg/BiRefNet.
SEGMENT_ONLY="${BGBG_SEGMENT_ONLY:-0}"
# Whether to fetch the default background-removal model now, so the first run
# works offline: "ask" on a terminal (the answer defaults to yes), "no".
FETCH_MODEL=ask
[ -n "${BGBG_NO_MODEL_DOWNLOAD:-}" ] && FETCH_MODEL=no
# Whether to add PyTorch for the GPU: "ask" on a terminal (the answer defaults
# to yes), "yes" without one, "no".
WANT_TORCH=ask
[ -t 0 ] || WANT_TORCH=yes
[ -n "${BGBG_NO_PYTORCH:-}" ] && WANT_TORCH=no
for arg in "$@"; do
  case "$arg" in
    --segment-only) SEGMENT_ONLY=1 ;;
    --no-model-download) FETCH_MODEL=no ;;
    --no-pytorch) WANT_TORCH=no ;;
    -h|--help)
      echo "Usage: ./install.sh [--segment-only] [--no-model-download] [--no-pytorch]"
      echo
      echo "  --no-model-download  don't fetch BiRefNet General (~970 MB) now;"
      echo "                       the first background removal downloads it"
      echo "  --no-pytorch         don't add PyTorch for the GPU; BiRefNet runs"
      echo "                       on ONNX Runtime"
      echo
      echo "Environment:"
      echo "  BGBG_VENDOR=nvidia|amd|cpu    skip GPU autodetection"
      echo "  BGBG_NO_ROCM=1                make the worker ignore the AMD GPU"
      echo "  BGBG_NO_MODEL_DOWNLOAD=1      same as --no-model-download"
      echo "  BGBG_NO_PYTORCH=1             same as --no-pytorch"
      exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 1 ;;
  esac
done

msg()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
ok()   { printf '\033[1;32m  ok\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m!!\033[0m %s\n' "$*"; }

# pick_torch_build and the other PyTorch helpers.
# shellcheck source=packaging/torch-linux.sh
. "$ROOT/packaging/torch-linux.sh"

# ---------------------------------------------------------------------------
# Frontend: the window runs on the system Python, with the distro's GTK
# ---------------------------------------------------------------------------

gtk_packages_hint() {
  local id="" like=""
  if [ -r /etc/os-release ]; then
    # shellcheck disable=SC1091
    id="$(. /etc/os-release; echo "${ID:-}")"
    # shellcheck disable=SC1091
    like="$(. /etc/os-release; echo "${ID_LIKE:-}")"
  fi
  case "$id $like" in
    *arch*|*cachyos*|*manjaro*|*endeavouros*) echo "sudo pacman -S gtk4 libadwaita python-gobject" ;;
    *fedora*|*rhel*|*centos*) echo "sudo dnf install gtk4 libadwaita python3-gobject" ;;
    *debian*|*ubuntu*) echo "sudo apt install gir1.2-gtk-4.0 gir1.2-adw-1 python3-gi" ;;
    *) echo "install GTK 4, libadwaita and PyGObject for your distro" ;;
  esac
}

# Without these, launching the app shows nothing at all, so say so up front.
FRONTEND_OK=1
check_frontend() {
  local out
  if out="$(python3 -c "import gi; gi.require_version('Gtk', '4.0'); \
gi.require_version('Adw', '1'); from gi.repository import Gtk, Adw" 2>&1)"; then
    ok "GTK 4 and libadwaita load in $(command -v python3)"
    return
  fi
  FRONTEND_OK=0
  warn "The window can't start: python3 can't load GTK 4 and libadwaita."
  printf '%s\n' "$out" | tail -n 2 | sed 's/^/     /' >&2
  warn "Install them with:"
  warn "  $(gtk_packages_hint)"
}

# ---------------------------------------------------------------------------
# Default model, fetched now so the first background removal works offline
# ---------------------------------------------------------------------------

DEFAULT_MODEL="birefnet-general"

# Where the worker's rembg keeps its models, asked of that rembg: the default
# moved from ~/.u2net (2.0.76) to ~/.rembg (2.0.88); U2NET_HOME still wins.
rembg_home() {
  "$VENV/bin/python" -I -c \
    'from rembg.sessions.base import BaseSession; print(BaseSession.u2net_home())'
}

# Which file the default model is for the engine BiRefNet will run on: the
# PyTorch checkpoint once the venv has PyTorch (its profile lists it), else
# rembg's ONNX export.
model_engine() {
  if [ -f "$TORCH_PROFILE" ] && grep -q '"torch"' "$TORCH_PROFILE"; then echo torch; else echo onnx; fi
}

# The checkpoint the PyTorch engine loads, asked of the engine itself.
torch_checkpoint() {
  "$VENV/bin/python" -I - "$ROOT/src/bgbg" "$DEFAULT_MODEL" <<'PY'
import os, sys
sys.path.insert(0, sys.argv[1])
from engines import torch_birefnet
print(os.path.join(torch_birefnet.checkpoint_dir(), torch_birefnet.MODELS[sys.argv[2]].fname))
PY
}

# rembg 2.0.88 keeps a model in <home>/models/<name>/; 2.0.76, in <home>.
model_downloaded() {
  local checkpoint
  if [ "$(model_engine)" = torch ]; then
    checkpoint="$(torch_checkpoint)" && [ -f "$checkpoint" ]
    return
  fi
  [ -f "$U2NET_DIR/$DEFAULT_MODEL.onnx" ] ||
    [ -f "$U2NET_DIR/models/$DEFAULT_MODEL/$DEFAULT_MODEL.onnx" ]
}

fetch_default_model() {
  [ "$SEGMENT_ONLY" = 1 ] && return
  local engine size dest="" checkpoint
  engine="$(model_engine)"
  if [ "$engine" = torch ]; then
    size="~850 MB"
    if checkpoint="$(torch_checkpoint)"; then dest="$(dirname "$checkpoint")"; fi
  else
    size="~970 MB"
    dest="$U2NET_DIR"
  fi
  if [ "$FETCH_MODEL" = no ]; then
    msg "Not downloading $DEFAULT_MODEL now; the first background removal will."
    return
  fi
  if [ -t 0 ]; then
    local answer=""
    read -r -p "Download the background-removal model now (BiRefNet General, $size), so the first run works offline? [Y/n] " answer || true
    case "$answer" in
      n|N|no|No|NO) msg "Skipped; the first background removal downloads it."; return ;;
    esac
  fi
  msg "Downloading $DEFAULT_MODEL ($size, for $([ "$engine" = torch ] && echo PyTorch || echo "ONNX Runtime"))"
  # With the worker's own interpreter, into the folder the engine reads.
  if [ -n "$dest" ] && "$VENV/bin/python" "$ROOT/src/bgbg/prefetch.py" "$engine" "$DEFAULT_MODEL" "$dest" && model_downloaded; then
    ok "Model ready; background removal works offline"
  else
    warn "The download failed; the first background removal will try again."
  fi
}

# ---------------------------------------------------------------------------
# GPU detection
# ---------------------------------------------------------------------------

# The amdgpu kernel driver publishes each compute agent's LLVM target through
# amdkfd as packed decimal (major*10000 + minor*100 + step), so 100301 is
# gfx1031. This is the authoritative answer and — unlike rocminfo — it is
# readable without ROCm installed, which is exactly the case on a first run.
amd_gfx_archs() {
  local f v maj min stp
  for f in /sys/class/kfd/kfd/topology/nodes/*/properties; do
    [ -r "$f" ] || continue
    v="$(awk '$1 == "gfx_target_version" { print $2; exit }' "$f")"
    # Skip nodes with no or a non-numeric target (the CPU node reports 0).
    case "${v:-}" in ''|0|*[!0-9]*) continue ;; esac
    # minor and step are nibbles in the LLVM name (step 10 -> gfx90a).
    maj=$(( v / 10000 )); min=$(( v / 100 % 100 )); stp=$(( v % 100 ))
    printf 'gfx%d%x%x\n' "$maj" "$min" "$stp"
  done | sort -u
}

detect_vendor() {
  if [ -n "${BGBG_VENDOR:-}" ]; then echo "$BGBG_VENDOR"; return; fi
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    echo nvidia; return
  fi
  # /dev/kfd only exists once amdgpu has bound a compute-capable card.
  if [ -e /dev/kfd ] && [ -n "$(amd_gfx_archs)" ]; then echo amd; return; fi
  if command -v rocminfo >/dev/null 2>&1 \
     || lspci 2>/dev/null | grep -Eiq 'amd/ati|advanced micro devices.*\[.*(radeon|navi|vega)'; then
    echo amd; return
  fi
  echo cpu
}

# ---------------------------------------------------------------------------
# ROCm
# ---------------------------------------------------------------------------

# The ROCm provider is used only when it carries device code for the card that
# is actually installed — never via HSA_OVERRIDE_GFX_VERSION. Making a card run
# a sibling's kernels is the usual advice for GPUs ROCm does not support, but on
# an RX 6750 XT (gfx1031 posing as gfx1030 — same ISA, twice the CUs) it emits
# NaN on BiRefNet and then hangs the GPU hard enough to force a full reset,
# taking the desktop compositor with it.
#
# For a card the stock wheel does not cover, supply a provider built for it via
# BGBG_ROCM_WHEEL (see github.com/cristeigabriela/onnxruntime-rocm-gfx1031).
# Otherwise the CPU is used: slower, but correct, and it cannot wedge the box.

# Wheel to install for AMD. An explicit BGBG_ROCM_WHEEL wins; otherwise a
# sibling checkout of the gfx1031 build repo; otherwise PyPI.
amd_wheel_source() {
  if [ -n "${BGBG_ROCM_WHEEL:-}" ]; then echo "$BGBG_ROCM_WHEEL"; return; fi
  local sibling=()
  shopt -s nullglob
  sibling=("$ROOT/../onnxruntime-rocm-gfx1031/dist"/onnxruntime_rocm-*-cp"${PYVER/./}"-*.whl)
  shopt -u nullglob
  if [ "${#sibling[@]}" -gt 0 ]; then echo "${sibling[${#sibling[@]}-1]}"; return; fi
  echo "onnxruntime-rocm"
}

# True if the installed ROCm provider contains device code for $1. hipcc tags
# every embedded offload bundle with its target triple, so this asks the binary
# rather than trusting a list of what some wheel is assumed to ship.
ep_has_arch() {
  local so=()
  shopt -s nullglob
  so=("$VENV"/lib/python*/site-packages/onnxruntime/capi/libonnxruntime_providers_rocm.so)
  shopt -u nullglob
  [ "${#so[@]}" -gt 0 ] || return 1
  grep -qa "amdgcn-amd-amdhsa--$1" "${so[0]}"
}

# A 930-byte ONNX model: Conv -> Relu -> Mul -> Add -> Softmax -> Pool -> Gemm,
# which is enough to pull in MIOpen, onnxruntime's own HIP kernels and rocBLAS.
# Over a 1x3x8x8 input of ones the output is four 0.25s, so sum == 1. A Conv on
# its own is not enough: MIOpen JIT-compiles for the live arch and passes even
# where the precompiled onnxruntime kernels abort.
PROBE_MODEL_B64='CAg6lwcKPQoBeAoBdwoCY2ISAWMiBENvbnYqFQoMa2VybmVsX3NoYXBlQANAA6ABByoRCgRwYWRzQAFAAUABQAGgAQcKDAoBYxIBciIEUmVsdQoQCgFyCgN0d28SAW0iA011bAoQCgFtCgNvbmUSAWEiA0FkZAocCgFhEgFzIgdTb2Z0bWF4KgsKBGF4aXMYAaABAgoZCgFzEgFnIhFHbG9iYWxBdmVyYWdlUG9vbAoWCgFnCgVzaGFwZRIBZiIHUmVzaGFwZQoUCgFmCgJndwoCZ2ISAXkiBEdlbW0SBXByb2JlKsADCAQIAwgDCAMQAUIBd0qwAwAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAACoaCAQQAUICY2JKEAAAAAAAAAAAAAAAAAAAAAAqDRABQgN0d29KBAAAAEAqDRABQgNvbmVKBAAAgD8qHQgCEAdCBXNoYXBlShABAAAAAAAAAAQAAAAAAAAAKkwIBAgEEAFCAmd3SkAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAAAAAAIA/KhoIBBABQgJnYkoQAAAAAAAAAAAAAAAAAAAAAFobCgF4EhYKFAgBEhAKAggBCgIIAwoCCAgKAggIYhMKAXkSDgoMCAESCAoCCAEKAggEQgQKABAN'

# Exit 0 means the model genuinely ran on $1 (an execution provider name) and
# returned the right numbers. HSA_OVERRIDE_GFX_VERSION is explicitly cleared:
# the provider is only ever used when it has native code for this card, so an
# override could only push it onto the wrong chip's kernels.
gpu_probe() {
  env -u HSA_OVERRIDE_GFX_VERSION "$VENV/bin/python" - <<PY 2>&1
import base64, sys
import numpy as np
import onnxruntime as ort

so = ort.SessionOptions()
so.log_severity_level = 3   # errors only: the provider-load failure, no INFO flood
s = ort.InferenceSession(base64.b64decode("$PROBE_MODEL_B64"), so,
                         providers=["$1"])
# onnxruntime does NOT raise when a provider fails to load — it drops the
# request and quietly runs on the CPU, so check the provider is really there.
if "$1" not in s.get_providers():
    sys.exit("provider not active (fell back to %s)" % ", ".join(s.get_providers()))
out = s.run(None, {"x": np.ones((1, 3, 8, 8), np.float32)})[0]
if not np.isfinite(out).all() or abs(float(out.sum()) - 1.0) > 1e-4:
    sys.exit("provider ran but returned garbage (sum=%r)" % float(out.sum()))
PY
}

rocm_packages_hint() {
  local id="" like=""
  if [ -r /etc/os-release ]; then
    # shellcheck disable=SC1091
    id="$(. /etc/os-release; echo "${ID:-}")"
    # shellcheck disable=SC1091
    like="$(. /etc/os-release; echo "${ID_LIKE:-}")"
  fi
  case "$id $like" in
    *arch*|*cachyos*|*manjaro*|*endeavouros*)
      echo "sudo pacman -S --needed rocm-hip-runtime miopen-hip rocblas hipblas hipfft hipsparse rocm-smi-lib roctracer" ;;
    *fedora*|*rhel*|*centos*)
      echo "sudo dnf install rocm-hip miopen rocblas hipblas hipfft hipsparse rocm-smi" ;;
    *debian*|*ubuntu*)
      echo "sudo apt install rocm-hip-runtime miopen-hip rocblas hipblas hipfft hipsparse rocm-smi-lib roctracer  # needs AMD's repo, see https://rocm.docs.amd.com" ;;
    *suse*)
      echo "sudo zypper install rocm-hip-runtime miopen-hip rocblas hipblas hipfft hipsparse" ;;
    *)
      echo "install the ROCm runtime for your distro — https://rocm.docs.amd.com" ;;
  esac
}

# Decide how the worker should talk to the AMD GPU and record it in gpu.env,
# which worker.py sources before it imports onnxruntime.
configure_rocm() {
  local arch="$AMD_ARCH" out

  if [ -z "$arch" ]; then
    warn "AMD GPU detected but the kernel exposes no compute agent."
    warn "Load the amdgpu driver (and check /dev/kfd exists), then re-run."
    rm -f "$GPU_ENV"; return
  fi
  msg "AMD compute agent: $arch"
  [ "$(echo "$AMD_AGENTS" | wc -l)" -gt 1 ] && \
    warn "Multiple agents ($(echo "$AMD_AGENTS" | cut -d' ' -f2 | tr '\n' ' ')); using $arch, agent $AMD_AGENT."

  if [ ! -w /dev/kfd ]; then
    warn "No write access to /dev/kfd — ROCm needs it. Add yourself to the"
    warn "'render' and 'video' groups, then log back in."
  fi

  # Refuse the GPU unless the provider genuinely has code for this card.
  if ! ep_has_arch "$arch"; then
    warn "This onnxruntime-rocm build has no device code for $arch."
    warn "Using the CPU: impersonating another GPU with HSA_OVERRIDE_GFX_VERSION"
    warn "can produce silently wrong output and hard-reset the GPU."
    warn "For a build targeting $arch, see:"
    warn "  https://github.com/cristeigabriela/onnxruntime-rocm-gfx1031"
    warn "then re-run with BGBG_ROCM_WHEEL=/path/to/wheel ./install.sh"
    rm -f "$GPU_ENV"
    return
  fi
  msg "Provider has native $arch device code"

  msg "Verifying the ROCm provider (running a model on the GPU)"
  if out="$(gpu_probe ROCMExecutionProvider)"; then
    mkdir -p "$DATA"
    {
      echo "# Written by bg-be-gone install.sh — sourced by the worker at startup."
      echo "# Delete this file and re-run ./install.sh to redetect."
      echo "# GPU: $arch"
      echo "#"
      echo "# HSA_OVERRIDE_GFX_VERSION is deliberately absent and must stay that"
      echo "# way: the provider carries real $arch device code, so nothing needs"
      echo "# to impersonate anything. Forcing an override here would push"
      echo "# rocBLAS onto kernels for a different chip."
      echo "MIOPEN_LOG_LEVEL=3"
    } > "$GPU_ENV"
    ok "GPU acceleration verified — native $arch kernels"
    return
  fi

  warn "The ROCm provider could not run; bg-be-gone will fall back to the CPU."
  printf '%s\n' "$out" | tail -n 6 | sed 's/^/     /' >&2
  if printf '%s' "$out" | grep -q 'cannot open shared object file'; then
    warn "The ROCm runtime libraries are missing. Install them with:"
    warn "  $(rocm_packages_hint)"
    warn "then re-run ./install.sh"
  fi
  rm -f "$GPU_ENV"
}

# ---------------------------------------------------------------------------
# Virtualenv
# ---------------------------------------------------------------------------

VENDOR="$(detect_vendor)"

# On AMD, the one GPU both engines run on (torch-linux.sh, pick_amd_agent):
# its index among the GPUs amdkfd lists, and its gfx target.
AMD_AGENTS="" AMD_AGENT="" AMD_ARCH=""
if [ "$VENDOR" = amd ]; then
  AMD_AGENTS="$(amd_gpu_agents)"
  read -r AMD_AGENT AMD_ARCH <<<"$(pick_amd_agent "$AMD_AGENTS" "$ROOT/packaging/locks")" || true
  # With two GPUs (an APU and a Radeon, say), every probe below and the
  # worker (bind_amd_gpu) see only that one, so what passed is what runs.
  if [ -n "$AMD_AGENT" ] && [ "$(echo "$AMD_AGENTS" | wc -l)" -gt 1 ]; then
    export ROCR_VISIBLE_DEVICES="$AMD_AGENT"
  fi
fi

# Record the GPU binding in gpu.env, which the worker reads at start-up.
# After configure_rocm, which rewrites or removes the file.
bind_amd_gpu() {
  [ -n "${ROCR_VISIBLE_DEVICES:-}" ] || return 0
  mkdir -p "$DATA"
  if [ ! -f "$GPU_ENV" ]; then
    echo "# Written by bg-be-gone install.sh; sourced by the worker at startup." > "$GPU_ENV"
  fi
  {
    echo "# The one GPU bg-be-gone runs on: $AMD_ARCH, GPU $AMD_AGENT in amdkfd's order."
    echo "ROCR_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES"
  } >> "$GPU_ENV"
}

have_module() {
  # Look up the package without importing it (importing onnxruntime needs the
  # GPU libs on LD_LIBRARY_PATH, which are only set at worker runtime).
  "$VENV/bin/python" -c \
    "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('$1') else 1)" \
    >/dev/null 2>&1
}

have_dist() {
  "$VENV/bin/python" - "$1" >/dev/null 2>&1 <<'PY'
import sys
from importlib.metadata import distribution, PackageNotFoundError
try:
    distribution(sys.argv[1])
except PackageNotFoundError:
    sys.exit(1)
PY
}

deps_present() {
  # In segment-only mode there is no rembg, so probe onnxruntime instead.
  local pkg="rembg"; [ "$SEGMENT_ONLY" = 1 ] && pkg="onnxruntime"
  have_module "$pkg" || return 1
  # A venv from before HEIC support gets pi-heif added on a re-run.
  have_module pi_heif || return 1
  # A venv built before GPU support (or on other hardware) has the wrong
  # runtime; the vendor wheel is what makes it worth reusing.
  case "$VENDOR" in
    amd)    have_dist onnxruntime-rocm || return 1 ;;
    nvidia) have_dist onnxruntime-gpu  || return 1 ;;
  esac
  return 0
}

pip_uninstall() {
  if command -v uv >/dev/null 2>&1; then
    uv pip uninstall --python "$VENV/bin/python" "$@" >/dev/null 2>&1 || true
  else
    "$VENV/bin/python" -m pip uninstall -y "$@" >/dev/null 2>&1 || true
  fi
}

make_venv() {
  if [ -x "$VENV/bin/python" ] && deps_present; then
    msg "Reusing existing worker venv at $VENV"
    return
  fi
  mkdir -p "$DATA"
  if [ -x "$VENV/bin/python" ]; then
    msg "Found venv without dependencies; installing into it"
    if command -v uv >/dev/null 2>&1; then
      PIP=(uv pip install --python "$VENV/bin/python")
    else
      PIP=("$VENV/bin/python" -m pip install --upgrade)
    fi
  elif command -v uv >/dev/null 2>&1; then
    msg "Creating venv (Python $PYVER) with uv"
    uv venv --python "$PYVER" "$VENV"
    PIP=(uv pip install --python "$VENV/bin/python")
  else
    local py
    py="$(command -v "python$PYVER" || true)"
    [ -z "$py" ] && py="$(command -v python3.11 || true)"
    if [ -z "$py" ]; then
      warn "Need 'uv' or python$PYVER. Install uv: https://docs.astral.sh/uv/"
      exit 1
    fi
    msg "Creating venv with $py"
    "$py" -m venv "$VENV"
    PIP=("$VENV/bin/python" -m pip install --upgrade)
    "${PIP[@]}" pip >/dev/null
  fi

  msg "Detected GPU vendor: $VENDOR"

  # Every onnxruntime flavour unpacks over the same onnxruntime/ package, so they
  # cannot coexist: whichever lands second wins the files and leaves the other's
  # metadata dangling. Clear the others before the ROCm build goes in.
  if [ "$VENDOR" = amd ]; then
    for d in onnxruntime onnxruntime-migraphx; do
      if have_dist "$d"; then
        msg "Removing $d (conflicts with onnxruntime-rocm)"
        pip_uninstall "$d"
      fi
    done
  fi

  # onnxruntime-rocm declares no dependencies at all, so name what the stock
  # onnxruntime pulls in. A locally built wheel needs the same.
  local ORT_AMD_DEPS=(numpy flatbuffers packaging protobuf coloredlogs sympy)
  local ORT_AMD_WHEEL=""
  # Pillow reads the other formats itself; HEIC needs libheif, and pi-heif is
  # its decode-only build. Installed with the rest so one resolve sees rembg's
  # Pillow range.
  local CODECS=(pi-heif)
  if [ "$VENDOR" = amd ]; then
    ORT_AMD_WHEEL="$(amd_wheel_source)"
    case "$ORT_AMD_WHEEL" in
      onnxruntime-rocm) msg "onnxruntime-rocm from PyPI" ;;
      *) msg "onnxruntime-rocm from $ORT_AMD_WHEEL" ;;
    esac
  fi

  if [ "$SEGMENT_ONLY" = 1 ]; then
    msg "Segmentation-only venv (no rembg/BiRefNet)"
    # pymatting softens Segment's edges when Alpha matting is on.
    case "$VENDOR" in
      nvidia)
        "${PIP[@]}" onnxruntime-gpu numpy pillow pymatting "${CODECS[@]}" \
          nvidia-cuda-runtime nvidia-cublas nvidia-cufft nvidia-curand nvidia-cudnn-cu13
        ;;
      amd)
        "${PIP[@]}" "$ORT_AMD_WHEEL" "${ORT_AMD_DEPS[@]}" pillow pymatting "${CODECS[@]}"
        ;;
      *)
        "${PIP[@]}" onnxruntime numpy pillow pymatting "${CODECS[@]}"
        ;;
    esac
    return
  fi
  case "$VENDOR" in
    nvidia)
      "${PIP[@]}" "rembg[gpu]" "numba>=0.60" "llvmlite>=0.43" "${CODECS[@]}" \
        nvidia-cuda-runtime nvidia-cublas nvidia-cufft nvidia-curand nvidia-cudnn-cu13
      ;;
    amd)
      # Plain "rembg", not rembg[rocm]: that extra pins its own onnxruntime-rocm
      # from PyPI, which would clobber a wheel built for this card.
      "${PIP[@]}" rembg "numba>=0.60" "llvmlite>=0.43" "${CODECS[@]}" \
        "$ORT_AMD_WHEEL" "${ORT_AMD_DEPS[@]}"
      ;;
    *)
      "${PIP[@]}" "rembg[cpu]" "numba>=0.60" "llvmlite>=0.43" "${CODECS[@]}"
      ;;
  esac
}

# ---------------------------------------------------------------------------
# PyTorch on top, with ONNX Runtime kept as the fallback
# ---------------------------------------------------------------------------

TORCH_PROFILE="$VENV/profile.json"   # sys.prefix, where engines/selection.py reads it

# Already in: the profile names this build, and torch is the version the lock pins.
torch_installed() {
  local want have
  [ -f "$TORCH_PROFILE" ] || return 1
  grep -q "\"${TORCH_GFX:-$TORCH_CUDA}\"" "$TORCH_PROFILE" || return 1
  want="$(sed -n 's/^torch==\([^ ]*\).*/\1/p' "$TORCH_LOCK" | head -n 1)"
  have="$("$VENV/bin/python" -I -c 'from importlib.metadata import version; print(version("torch"))' 2>/dev/null)" || return 1
  [ -n "$want" ] && [ "$want" = "$have" ]
}

# Start the worker in the venv at $1 the way the app does, and ask its PyTorch
# engine whether it runs: the GPU runtime, torchvision's compiled ops and
# BiRefNet's code, all checked by the worker itself. The worker drops any
# HSA_OVERRIDE_GFX_VERSION itself (plat/linux.py), as the app's will.
torch_probe() {
  env -u BGBG_NO_TORCH -u BGBG_NO_ROCM BGBG_ENGINE=torch \
    "$1/bin/python" - "$ROOT/src/bgbg/worker.py" <<'PY' 2>&1
import json, subprocess, sys, threading

# The worker's own log stays out of the answer: engine_status says why it failed.
worker = subprocess.Popen([sys.executable, sys.argv[1]], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
# MIOpen compiles its kernels on the first start, which can take minutes.
timer = threading.Timer(600, worker.kill)
timer.start()

def wait(kind):
    for line in worker.stdout:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg.get("type") == kind:
            return msg
    sys.exit(f"the worker exited before it sent {kind}")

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
if status.get("engine") != "torch" or status.get("state") != "ready":
    sys.exit(f"PyTorch can't run BiRefNet here: {status.get('reason')}")
print(status.get("device") or "the GPU")
PY
}

install_pytorch() {
  # return 0, not a bare return: under set -e a bare one hands back the
  # failed test before it, which would stop the install here.
  [ "$SEGMENT_ONLY" = 1 ] && return 0
  case "$VENDOR" in amd|nvidia) ;; *) return 0 ;; esac
  pick_torch_build "$VENDOR" "$AMD_ARCH" "$ROOT/packaging/locks"
  if [ "$TORCH_STATUS" != supported ]; then
    msg "No PyTorch for $TORCH_GPU: $TORCH_REASON. BiRefNet runs on ONNX Runtime."
    return
  fi
  if torch_installed; then
    ok "PyTorch for $TORCH_GPU is already installed"
    return
  fi
  local size host answer
  size="$(format_size "$TORCH_BYTES")"
  host="$(printf '%s' "$TORCH_INDEX" | sed 's|^[a-z]*://\([^/]*\).*|\1|')"
  if [ "$WANT_TORCH" = no ]; then
    msg "Not adding PyTorch for $TORCH_GPU (--no-pytorch); BiRefNet runs on ONNX Runtime."
    return
  fi
  if [ "$WANT_TORCH" = ask ]; then
    read -r -p "Install PyTorch for $TORCH_GPU ($size download from $host)? BiRefNet runs faster on it, with ONNX Runtime as the fallback. [Y/n] " answer || true
    case "$answer" in
      n|N|no|No|NO) msg "Skipped; BiRefNet runs on ONNX Runtime. Re-run ./install.sh to add PyTorch later."; return ;;
    esac
  fi
  msg "Installing PyTorch for $TORCH_GPU ($size from $host; --no-pytorch skips it)"
  local flavour
  flavour="$(case "$VENDOR" in amd) echo rocm ;; nvidia) echo cuda ;; esac)"
  if stage_torch "$VENV" "$TORCH_LOCK" "$TORCH_INDEX" torch_probe "$(torch_profile_json "$flavour")"; then
    ok "PyTorch runs on $TORCH_PROBE_OUT; BiRefNet uses it, with ONNX Runtime as the fallback"
    return 0
  fi
  warn "PyTorch couldn't run on $TORCH_GPU, so it stays out; BiRefNet runs on ONNX Runtime as before."
  if [ -n "$TORCH_PROBE_OUT" ]; then printf '%s\n' "$TORCH_PROBE_OUT" | tail -n 6 | sed 's/^/     /' >&2; fi
}

install_desktop() {
  mkdir -p "$APPS" "$ICONS" "$BINDIR"
  # Symlink (not copy) so the launcher resolves back to this checkout.
  ln -sfn "$ROOT/bin/bg-be-gone" "$BINDIR/bg-be-gone"
  install -m 0644 "$ROOT/data/io.github.cristeigabriela.BgBeGone.png" \
    "$ICONS/io.github.cristeigabriela.BgBeGone.png"
  sed "s|^Exec=bg-be-gone|Exec=$BINDIR/bg-be-gone|" \
    "$ROOT/data/io.github.cristeigabriela.BgBeGone.desktop" > "$APPS/io.github.cristeigabriela.BgBeGone.desktop"
  if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$APPS" || true
  fi
  if command -v gtk4-update-icon-cache >/dev/null 2>&1; then
    gtk4-update-icon-cache -qtf "${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor" || true
  fi
}

check_frontend
make_venv
# Runs on every install, not just a fresh venv: a driver, ROCm or wheel upgrade
# can change which arch actually works.
if [ "$VENDOR" = amd ]; then configure_rocm; bind_amd_gpu; else rm -f "$GPU_ENV"; fi
install_pytorch
# A segmentation-only build has no rembg, and no model of its to fetch.
U2NET_DIR=""
if [ "$SEGMENT_ONLY" != 1 ] && ! U2NET_DIR="$(rembg_home)"; then
  warn "Couldn't ask rembg where it keeps its models."
  U2NET_DIR="${U2NET_HOME:-$HOME/.rembg}"
fi
if [ "$SEGMENT_ONLY" != 1 ] && model_downloaded; then
  ok "$DEFAULT_MODEL is already downloaded"
else
  fetch_default_model
fi
install_desktop
msg "Installed. Launch 'bg-be-gone' or find it in your app menu."
msg "The app runs from this folder ($ROOT): keep it here. After moving it, run ./install.sh again."
if [ "$SEGMENT_ONLY" = 1 ]; then
  msg "Segmentation-only build. First segment downloads a SAM model to"
  msg "  ~/.cache/bg-be-gone/models/ (~110-770 MB depending on your GPU/VRAM)."
elif ! model_downloaded; then
  msg "First background removal downloads the model (~1 GB)."
  msg "First segmentation downloads a SAM model to ~/.cache/bg-be-gone/models/."
else
  msg "First segmentation downloads a SAM model to ~/.cache/bg-be-gone/models/."
fi
if [ "$FRONTEND_OK" = 0 ]; then
  warn "Before launching, install GTK 4 and libadwaita: $(gtk_packages_hint)"
fi
