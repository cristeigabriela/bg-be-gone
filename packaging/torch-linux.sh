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

# Where amdkfd lists its nodes: CPUs and GPUs, one folder each.
KFD_NODES=/sys/class/kfd/kfd/topology/nodes

# The AMD GPUs amdkfd lists in $1 (default $KFD_NODES), one per line as
# "<index> <gfx target>", in node order. The index counts GPU nodes only,
# which is how ROCm's runtime numbers them for ROCR_VISIBLE_DEVICES. The
# target is packed as major*10000 + minor*100 + step, minor and step being
# nibbles in the name: 100301 is gfx1031 (as install.sh's amd_gfx_archs).
amd_gpu_agents() {
  local nodes="${1:-$KFD_NODES}" node v i=0
  [ -d "$nodes" ] || return 0
  while IFS= read -r node; do
    v="$(tr -d '\r' <"$nodes/$node/properties" 2>/dev/null | awk '$1 == "gfx_target_version" { print $2; exit }' || true)"
    # A CPU node reports 0.
    case "${v:-}" in ''|0|*[!0-9]*) continue ;; esac
    printf '%d gfx%d%x%x\n' "$i" $((v / 10000)) $((v / 100 % 100)) $((v % 100))
    i=$((i + 1))
  done < <(find "$nodes" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort -n)
}

# Of the GPUs amd_gpu_agents listed in $1, the one PyTorch runs on: the first
# with a lock in $2. Only discrete Radeons have locks, so on a PC with an APU
# and a Radeon this is the Radeon. Without one, the first GPU, whose target
# then says why there is no build. Prints "<index> <gfx target>".
pick_amd_agent() {
  local agents="$1" locks="$2" idx arch
  while read -r idx arch; do
    if [ -n "$arch" ] && [ -f "$locks/linux-torch-rocm-$arch.txt" ]; then
      echo "$idx $arch"
      return 0
    fi
  done <<<"$agents"
  head -n 1 <<<"$agents"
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

# Install into the venv at $1, with uv where there is one.
venv_install() {
  local venv="$1"
  shift
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$venv/bin/python" "$@"
  else
    "$venv/bin/python" -m pip install --disable-pip-version-check "$@"
  fi
}

# The scripts a package installs into the copy at $1 name that copy's own
# python in their first lines. Point them at $2, where the copy will live.
retarget_scripts() {
  "$1/bin/python" -I - "$1" "$2" <<'PY'
import os, sys

staged, live = (os.fsencode(p) for p in sys.argv[1:3])
bindir = os.path.join(staged, b"bin")
for name in os.listdir(bindir):
    path = os.path.join(bindir, name)
    if os.path.islink(path) or not os.path.isfile(path):
        continue
    with open(path, "rb") as f:
        if f.read(2) != b"#!":
            continue
        f.seek(0)
        text = f.read()
    if staged + b"/" in text:
        with open(path, "wb") as f:
            f.write(text.replace(staged + b"/", live + b"/"))
PY
}

# Put the copy at $2 in place of the venv at $1. The venv is renamed aside
# first and removed only once the copy is in, so a whole venv is at $1 at
# every step but the two renames.
swap_venv() {
  local venv="$1" staged="$2" old="$1.old-$$"
  [ ! -e "$old" ] || return 1
  mv "$venv" "$old" || return 1
  if ! mv "$staged" "$venv"; then
    mv "$old" "$venv"
    return 1
  fi
  rm -rf "$old"
}

# Add PyTorch to the venv at $1 without ever changing it: the lock $2 goes
# into a copy beside it, from the index $3, every file hash-checked. Then
# "$4 <copy>" probes the copy, its profile.json becomes $5, and only then
# does the copy replace the venv. On any failure the copy goes and the venv
# is as it was. TORCH_PROBE_OUT holds what the probe printed.
stage_torch() {
  local venv="$1" lock="$2" index="$3" probe="$4" profile="$5" staged
  TORCH_PROBE_OUT=""
  staged="$(mktemp -d "$venv.new-XXXXXXXX")" || return 1
  if cp -a "$venv/." "$staged/" \
     && venv_install "$staged" --no-deps --require-hashes --index-url "$index" -r "$lock" \
     && TORCH_PROBE_OUT="$("$probe" "$staged")" \
     && retarget_scripts "$staged" "$venv" \
     && printf '%s\n' "$profile" >"$staged/profile.json" \
     && swap_venv "$venv" "$staged"; then
    return 0
  fi
  rm -rf "$staged"
  return 1
}
