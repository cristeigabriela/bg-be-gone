#!/bin/sh
# Install bg-be-gone on Linux, from the latest release:
#
#   curl -fsSL https://raw.githubusercontent.com/cristeigabriela/bg-be-gone/main/get.sh | sh
#
# 1. Finds the latest release on GitHub.
# 2. Downloads its AppImage, with its progress.
# 3. Checks it against the release's SHA256SUMS.
# 4. Puts it in ~/Applications/bg-be-gone.AppImage. Run again, it updates it.
# 5. Runs its --setup: a menu entry, GPU support for this PC, the first model.
#
# Arguments go to --setup: `curl ... | sh -s -- --no-model` (`--help` lists them).
#
# Everything is in functions, and the last line runs them: a download cut off
# halfway runs nothing.

REPO="cristeigabriela/bg-be-gone"
GET_URL="https://raw.githubusercontent.com/$REPO/main/get.sh"
RETRY="curl -fsSL $GET_URL | sh"
DEST_DIR="$HOME/Applications"
DEST="$DEST_DIR/bg-be-gone.AppImage"
STEPS=5

# --- Output ------------------------------------------------------------------
# A terminal gets a progress line that redraws in place, with color unless
# NO_COLOR is set. A pipe, a file or TERM=dumb gets plain lines.
init_output() {
    LINES_ARE=plain   # or live: a line that redraws in place
    COLOR=off
    if [ -t 1 ] && [ "${TERM:-dumb}" != dumb ]; then
        LINES_ARE=live
        [ -z "${NO_COLOR+set}" ] && COLOR=on
    fi
    case "${LC_ALL:-${LC_CTYPE:-${LANG:-}}}" in
        *UTF-8* | *utf8* | *UTF8* | *utf-8*) OK="✓" FAIL="✗" DOT="·" ;;
        *) OK="ok" FAIL="x" DOT="-" ;;
    esac
}

style() { # style CODE TEXT
    if [ "$COLOR" = on ]; then printf '\033[%sm%s\033[0m' "$1" "$2"; else printf '%s' "$2"; fi
}

line() { printf '%s\n' "$*"; }

# The live line the next one replaces.
status() {
    if [ "$LINES_ARE" = live ]; then printf '\r\033[K%s' "$*"; fi
}

end_status() {
    if [ "$LINES_ARE" = live ]; then printf '\r\033[K'; fi
}

# A path as the user would type it: ~/Applications/..., not /home/sam/Applications/...
home_path() {
    case "$1" in
        "$HOME"/*) printf '~%s' "${1#"$HOME"}" ;;
        *) printf '%s' "$1" ;;
    esac
}

step() { # step N NAME DETAIL
    line "  [$1/$STEPS] $(style 1 "$2")  $3"
}

# Blue, never green: the colorblind-safe "good", always with a mark too.
good() { line "  $(style '1;34' "$OK $*")"; }

fail() { # fail WHAT [HOW TO FIX]
    end_status
    line "  $(style 1 "$FAIL $1")" >&2
    [ -n "${2:-}" ] && line "    $2" >&2
    line "    Nothing was installed. Retry: $RETRY" >&2
    exit 1
}

# --- Sizes and times, as --setup says them (2^20 bytes to a MB) ---------------
bytes_text() {
    awk -v n="$1" 'BEGIN {
        if (n >= 1073741824) printf "%.1f GB", n / 1073741824
        else if (n >= 1048576) printf "%.0f MB", n / 1048576
        else printf "%.0f KB", n / 1024 }'
}

duration_text() {
    awk -v s="$1" 'BEGIN {
        s = int(s + 0.5)
        if (s >= 3600) printf "%d:%02d:%02d", s / 3600, (s / 60) % 60, s % 60
        else printf "%d:%02d", s / 60, s % 60 }'
}

# '120 MB / 171 MB · 5.2 MB/s · 0:10 left'
progress_text() { # DONE TOTAL ELAPSED_S
    text="$(bytes_text "$1")"
    [ "$2" -gt 0 ] && text="$text / $(bytes_text "$2")"
    if [ "$3" -gt 0 ] && [ "$1" -gt 0 ]; then
        text="$text $DOT $(awk -v n="$1" -v s="$3" 'BEGIN { printf "%.1f MB/s", n / s / 1048576 }')"
        if [ "$2" -gt "$1" ]; then
            left=$(( ($2 - $1) * $3 / $1 ))
            text="$text $DOT $(duration_text "$left") left"
        fi
    fi
    printf '%s' "$text"
}

# --- The steps -----------------------------------------------------------------
check_system() {
    [ "$(uname -s)" = Linux ] || fail "bg-be-gone's AppImage is for Linux." \
        "On Windows, get the installer from https://github.com/$REPO/releases/latest"
    [ "$(uname -m)" = x86_64 ] || fail "bg-be-gone's AppImage is for x86_64 PCs; this one is $(uname -m)."
    command -v curl >/dev/null 2>&1 || fail "curl isn't installed." "Install it with your package manager."
    if command -v sha256sum >/dev/null 2>&1; then
        SHA256="sha256sum"
    elif command -v shasum >/dev/null 2>&1; then
        SHA256="shasum -a 256"
    else
        fail "Neither sha256sum nor shasum is installed, to check the download." \
            "Install coreutils with your package manager."
    fi
    # mv would put the AppImage inside a folder of that name, and call it installed.
    if [ -d "$DEST" ]; then
        fail "$(home_path "$DEST") is a folder, so the AppImage can't go there." \
            "Move or rename that folder, then retry."
    fi
}

find_release() {
    # /releases/latest redirects to the latest release's page, named for its tag.
    page="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/$REPO/releases/latest")" ||
        fail "Couldn't reach GitHub to find the latest release." "Check your connection."
    TAG="${page##*/}"
    case "$TAG" in
        v[0-9]*) ;;
        *) fail "GitHub didn't name a latest release (it sent $page)." ;;
    esac
    VERSION="${TAG#v}"
    NAME="bg-be-gone-$VERSION-x86_64.AppImage"
    BASE="https://github.com/$REPO/releases/download/$TAG"
    curl -fsSL -o "$WORK/SHA256SUMS" "$BASE/SHA256SUMS" ||
        fail "Couldn't download $TAG's SHA256SUMS."
    # sha256sum's own format: the hash, two spaces, the name.
    EXPECTED="$(awk -v name="$NAME" '$2 == name || $2 == "*" name { print $1 }' "$WORK/SHA256SUMS")"
    [ -n "$EXPECTED" ] ||
        fail "$TAG has no $NAME to install." "Its files are at https://github.com/$REPO/releases/tag/$TAG"
    # The size, for the progress line: the last Content-Length, after the redirects.
    TOTAL="$(curl -fsSLI "$BASE/$NAME" 2>/dev/null |
        awk 'tolower($1) == "content-length:" { n = $2 } END { print n + 0 }')" || TOTAL=0
    case "$TOTAL" in '' | *[!0-9]*) TOTAL=0 ;; esac
    size=""
    [ "$TOTAL" -gt 0 ] && size=", $(bytes_text "$TOTAL")"
    step 1 Finding "the latest release: $TAG ($NAME$size)"
}

download() {
    start=$(date +%s)
    curl -fsSL -o "$WORK/$NAME" "$BASE/$NAME" 2>"$WORK/curl.log" &
    CURL_PID=$!
    tenth=0
    while kill -0 "$CURL_PID" 2>/dev/null; do
        done_bytes=0
        [ -f "$WORK/$NAME" ] && done_bytes=$(($(wc -c <"$WORK/$NAME")))
        elapsed=$(($(date +%s) - start))
        text="$(progress_text "$done_bytes" "$TOTAL" "$elapsed")"
        if [ "$LINES_ARE" = live ]; then
            status "  [2/$STEPS] $(style 1 Downloading)  $text"
        elif [ "$TOTAL" -gt 0 ] && [ $((done_bytes * 10 / TOTAL)) -gt "$tenth" ]; then
            # Plain output can't redraw: a line every tenth.
            tenth=$((done_bytes * 10 / TOTAL))
            step 2 Downloading "$text"
        fi
        sleep 1
    done
    if ! wait "$CURL_PID"; then
        CURL_PID=""
        fail "Downloading $NAME failed: $(tail -n 1 "$WORK/curl.log")" "Check your connection."
    fi
    CURL_PID=""
    got=$(($(wc -c <"$WORK/$NAME")))
    end_status
    step 2 Downloading "$(bytes_text "$got") in $(duration_text $(($(date +%s) - start)))"
}

check() {
    actual="$($SHA256 "$WORK/$NAME" | awk '{ print $1 }')"
    [ "$actual" = "$EXPECTED" ] || fail "The download doesn't match the release's SHA256SUMS." \
        "Expected $EXPECTED, got $actual. It may have been cut short, or changed on the way."
    step 3 Checking "its sha256 matches the release's SHA256SUMS"
}

install_appimage() {
    mkdir -p "$DEST_DIR" || fail "Couldn't make $DEST_DIR."
    # Copied beside its place, then renamed over it: a running copy keeps
    # working, and no half-written file ever has the real name.
    if ! { cp "$WORK/$NAME" "$DEST.partial" && chmod +x "$DEST.partial" && mv -f "$DEST.partial" "$DEST"; }; then
        rm -f "$DEST.partial"
        fail "Couldn't write $DEST."
    fi
    STAGE=installed
    step 4 Installing "$(home_path "$DEST")"
}

# After step 4, whatever stops setup: the AppImage stays, and says how to finish.
setup_unfinished() { # setup_unfinished WHAT_HAPPENED
    line "  $(style 1 "$FAIL bg-be-gone $VERSION is installed, but $1")" >&2
    # Plain --setup: its menu shows each choice, and why one isn't available.
    line "    Run it again: $(home_path "$DEST") --setup" >&2
    line "    If it says FUSE is missing, install your distribution's fuse package first." >&2
}

run_setup() {
    step 5 "Setting up" "$(home_path "$DEST") --setup $*"
    line
    if "$DEST" --setup "$@"; then
        return 0
    fi
    line
    # Setup says itself what failed, or which choice this PC can't have; it
    # still did the rest.
    setup_unfinished "its setup didn't do everything: it says what above."
    exit 1
}

# Ctrl-C or a kill: what it says depends on whether the AppImage is in place yet.
stopped() {
    end_status
    line
    if [ "$STAGE" = installed ]; then
        setup_unfinished "its setup didn't finish."
    else
        line "Stopped. Nothing was installed."
    fi
    exit 130
}

cleanup() {
    [ -n "${CURL_PID:-}" ] && kill "$CURL_PID" 2>/dev/null
    [ -n "${WORK:-}" ] && rm -rf "$WORK"
}

main() {
    set -u
    init_output
    CURL_PID=""
    WORK=""
    STAGE=downloading   # then installed, once step 4 put the AppImage in place
    trap cleanup EXIT
    trap stopped INT TERM
    line "$(style 1 "bg-be-gone install")"
    line
    check_system
    WORK="$(mktemp -d)" || fail "Couldn't make a folder for the download."
    find_release
    download
    check
    install_appimage
    run_setup "$@"
}

main "$@"
