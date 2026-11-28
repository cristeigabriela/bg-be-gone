#!/usr/bin/env bash
# Remove bg-be-gone desktop integration and (optionally) the worker venv.
set -euo pipefail

DATA="${XDG_DATA_HOME:-$HOME/.local/share}/bg-be-gone"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
ICONS="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/512x512/apps"
BINDIR="$HOME/.local/bin"

rm -f "$APPS/io.github.cristeigabriela.BgBeGone.desktop"
rm -f "$ICONS/io.github.cristeigabriela.BgBeGone.png"
rm -f "$BINDIR/bg-be-gone"
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$APPS" || true
fi

if [ "${1:-}" = "--purge" ]; then
  # The venv holds PyTorch too, when install.sh added it.
  rm -rf "$DATA"
  echo "Removed venv at $DATA"
  # The kernels PyTorch's MIOpen compiled on AMD (plat/linux.py kernel_cache_dir).
  MIOPEN_CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/bg-be-gone/miopen"
  if [ -d "$MIOPEN_CACHE" ]; then
    rm -rf "$MIOPEN_CACHE"
    echo "Removed PyTorch's kernel cache at $MIOPEN_CACHE"
  fi
else
  echo "Left worker venv at $DATA (re-run with --purge to remove it)."
fi
echo "Uninstalled desktop integration."
