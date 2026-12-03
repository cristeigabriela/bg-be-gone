#!/usr/bin/env bash
# Run an AppImage's --setup on a CI runner, which has no GPU. Usage:
#
#   packaging/test-appimage-setup.sh dist/bg-be-gone-*.AppImage
#
# 1. --setup end to end, in a home of its own: it finds no GPU, and offers and
#    installs nothing for one.
# 2. Real GPU runtime locks installed with the AppImage's own Python
#    (test-appimage-gpu-setup.py): every step passes but the GPU test.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
IMAGE="$(readlink -f "$1")"
export APPIMAGE_EXTRACT_AND_RUN=1   # no FUSE on a runner
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT

export HOME="$scratch/home"
export XDG_DATA_HOME="$HOME/.local/share" XDG_CACHE_HOME="$HOME/.cache" XDG_CONFIG_HOME="$HOME/.config"
mkdir -p "$HOME"

echo "==> --setup without a GPU"
"$IMAGE" --setup --yes --no-model | tee "$scratch/setup.log"
grep -q "Found: no NVIDIA or AMD GPU" "$scratch/setup.log"
grep -q "All set" "$scratch/setup.log"
test -f "$XDG_DATA_HOME/applications/io.github.cristeigabriela.BgBeGone.desktop"
grep -q "^Exec=$IMAGE %f" "$XDG_DATA_HOME/applications/io.github.cristeigabriela.BgBeGone.desktop"
test "$(readlink "$HOME/.local/bin/bg-be-gone")" = "$IMAGE"

echo "==> real locks, with the AppImage's own Python"
(cd "$scratch" && "$IMAGE" --appimage-extract >/dev/null)
appdir="$scratch/squashfs-root"
PYTHONHOME="$appdir/usr" "$appdir/usr/bin/python3" "$HERE/test-appimage-gpu-setup.py" "$appdir" \
  "$appdir/usr/lib/bg-be-gone/packaging/locks/linux-torch-rocm-gfx1201.txt" \
  "$appdir/usr/lib/bg-be-gone/packaging/locks/linux-ort-rocm.txt"
