#!/usr/bin/env bash
# Check which PyTorch build install.sh picks for a GPU, on the stand-in GPUs
# in testdata/torch-linux-gpus.txt: a fake nvidia-smi on PATH, and gfx
# targets as amdkfd would report them. For CI (no GPU) and local runs. Exits
# non-zero when any answer is wrong.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=packaging/torch-linux.sh
. "$HERE/torch-linux.sh"
LOCKS="$HERE/testdata/torch-locks"

failures=0
check() {   # what, actual, expected
  if [ "$2" != "$3" ]; then
    printf 'FAIL: %s: expected "%s", got "%s"\n' "$1" "$3" "$2"
    failures=$((failures + 1))
  fi
}
check_has() {   # what, text, part
  case "$2" in
    *"$3"*) ;;
    *) printf 'FAIL: %s: "%s" does not say "%s"\n' "$1" "$2" "$3"; failures=$((failures + 1)) ;;
  esac
}

scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
# nvidia-smi answering with $SMI_ROW, as the driver's would, or with the
# message it prints when it finds no GPU.
cat >"$scratch/nvidia-smi" <<'EOF'
#!/usr/bin/env bash
[ -n "${SMI_ROW:-}" ] || { echo "No devices were found"; exit 6; }
printf '%s\n' "$SMI_ROW"
EOF
chmod +x "$scratch/nvidia-smi"
PATH="$scratch:$PATH"

# --- Which build, per GPU ---------------------------------------------------
while IFS='|' read -r what vendor arch smi status lock cuda reason; do
  case "$what" in ''|'#'*) continue ;; esac
  SMI_ROW="$smi" pick_torch_build "$vendor" "$arch" "$LOCKS"
  check "$what: status" "$TORCH_STATUS" "$status"
  [ -z "$lock" ] || check "$what: lock" "${TORCH_LOCK##*/}" "$lock"
  [ -z "$cuda" ] || check "$what: CUDA" "$TORCH_CUDA" "$cuda"
  [ -z "$reason" ] || check_has "$what: reason" "$TORCH_REASON" "$reason"
  [ "$status" = supported ] || check "$what: no lock" "$TORCH_LOCK" ""
  printf '%-34s %-12s %s\n' "$what" "$TORCH_STATUS" "${TORCH_GFX:-${TORCH_CUDA:+CUDA $TORCH_CUDA}} $TORCH_REASON"
# Without the CRs a checkout made on Windows ends its lines with.
done < <(tr -d '\r' <"$HERE/testdata/torch-linux-gpus.txt")

# --- What a supported build carries ------------------------------------------
pick_torch_build amd gfx1031 "$LOCKS"
check "gfx1031: index" "$TORCH_INDEX" https://stable.repo.amd.com/rocm/whl-next/
check "gfx1031: size" "$(format_size "$TORCH_BYTES")" "about 1.2 GB"
check "gfx1031: profile" "$(torch_profile_json rocm)" \
  '{"engines": ["torch", "ort"], "variant": "rocm", "torch": {"vendor": "amd", "gfx": "gfx1031"}}'
SMI_ROW="NVIDIA GeForce RTX 4070, 8.9, 591.44" pick_torch_build nvidia "" "$LOCKS"
check "RTX 4070: name" "$TORCH_GPU" "NVIDIA GeForce RTX 4070"
check "RTX 4070: profile" "$(torch_profile_json cuda)" \
  '{"engines": ["torch", "ort"], "variant": "cuda", "torch": {"vendor": "nvidia", "cuda": "13.2"}}'

# --- The repo's own locks -----------------------------------------------------
for lock in "$HERE"/locks/linux-torch-*.txt; do
  [ -e "$lock" ] || continue
  check "${lock##*/}: names an index" "$([ -n "$(lock_header "$lock" Index-Url)" ] && echo yes)" yes
  check "${lock##*/}: says its size" "$([ "$(lock_header "$lock" Download-Bytes)" -gt 0 ] && echo yes)" yes
done

if [ "$failures" -gt 0 ]; then
  echo "$failures detection check(s) failed"
  exit 1
fi
echo "Every detection check passed."
