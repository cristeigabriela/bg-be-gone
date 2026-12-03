#!/usr/bin/env bash
# get.sh end to end, with a release's own AppImage, on a runner (no GPU):
#
#   packaging/test-get-sh.sh dist/bg-be-gone-<version>-x86_64.AppImage
#
# The AppImage and its SHA256SUMS are served as a stand-in release
# (tests/releaseserver.py), and a curl first on PATH sends GitHub's URLs there
# (tests/testdata/get-sh/curl). get.sh itself runs unchanged, as
# `curl ... | sh` runs it:
#
# 1. With no terminal (CI, cron): --setup takes its defaults and finishes,
#    without waiting for an answer.
# 2. In a terminal (script(1)): --setup shows its menu, and Enter starts it.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="$(readlink -f "$1")"
NAME="$(basename "$IMAGE")"
VERSION="${NAME#bg-be-gone-}"
VERSION="${VERSION%-x86_64.AppImage}"
export APPIMAGE_EXTRACT_AND_RUN=1   # no FUSE on a runner
scratch="$(mktemp -d)"
server=""
trap '[ -n "$server" ] && kill "$server"; rm -rf "$scratch"' EXIT

mkdir "$scratch/release" "$scratch/bin"
cp "$IMAGE" "$scratch/release/"
(cd "$scratch/release" && sha256sum "$NAME" >SHA256SUMS)
python3 "$ROOT/tests/releaseserver.py" "$scratch/release" "v$VERSION" "$scratch/origin" &
server=$!
for _ in $(seq 50); do [ -s "$scratch/origin" ] && break; sleep 0.2; done
GET_SH_TEST_ORIGIN="$(cat "$scratch/origin")"
GET_SH_TEST_CURL="$(command -v curl)"
export GET_SH_TEST_ORIGIN GET_SH_TEST_CURL
cp "$ROOT/tests/testdata/get-sh/curl" "$scratch/bin/curl"
chmod +x "$scratch/bin/curl"
export PATH="$scratch/bin:$PATH"

# A home of its own for each run.
home() {
    export HOME="$scratch/$1"
    export XDG_DATA_HOME="$HOME/.local/share" XDG_CACHE_HOME="$HOME/.cache" XDG_CONFIG_HOME="$HOME/.config"
    mkdir -p "$HOME"
}

installed() {
    test -x "$HOME/Applications/bg-be-gone.AppImage"
    cmp "$IMAGE" "$HOME/Applications/bg-be-gone.AppImage"
    test "$(readlink "$HOME/.local/bin/bg-be-gone")" = "$HOME/Applications/bg-be-gone.AppImage"
}

echo "==> curl | sh with no terminal: --setup's defaults"
home no-terminal
# setsid: no controlling terminal, so not even /dev/tty can ask.
setsid -w timeout 600 sh -s -- --no-model <"$ROOT/get.sh" 2>&1 | tee "$HOME/get.log" ||
    { echo "!! get.sh failed"; exit 1; }
grep -q "All set" "$HOME/get.log"
installed

echo "==> curl | sh in a terminal: --setup's menu, then Enter"
home terminal
# Enter, and the pipe stays open until get.sh is done.
timeout 600 script -qefc "sh -s -- --no-model <'$ROOT/get.sh'" "$HOME/get.log" \
    < <(printf '\n'; sleep 900) || { echo "!! get.sh failed"; cat "$HOME/get.log"; exit 1; }
cat "$HOME/get.log"
grep -q "Type a number" "$HOME/get.log" || { echo "!! --setup didn't show its menu"; exit 1; }
grep -q "All set" "$HOME/get.log"
installed
