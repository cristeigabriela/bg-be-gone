"""get.sh, against a stand-in release on this machine (releaseserver.py).

The release's AppImage is a stand-in script that records the arguments its
--setup got. A `curl` first on PATH (testdata/get-sh/curl) sends GitHub's URLs
to the stand-in server, and a `uname` says this is a Linux x86_64 PC, so get.sh
runs unchanged. Every test runs in each POSIX shell found: dash (Debian's
and Ubuntu's sh), bash in POSIX mode, busybox sh.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
from releaseserver import ReleaseServer  # noqa: E402

GET_SH = TESTS.parent / "get.sh"
CURL_SHIM = TESTS / "testdata" / "get-sh" / "curl"
TAG = "v9.9.9"
APPIMAGE = "bg-be-gone-9.9.9-x86_64.AppImage"
OTHERS = ("bg-be-gone-9.9.9-win64-setup.exe", "bg-be-gone-9.9.9-cuda-win64-setup.exe")
RETRY = "curl -fsSL https://raw.githubusercontent.com/cristeigabriela/bg-be-gone/main/get.sh | sh"
# Big enough that a slow download takes a few seconds.
FILLER = 3 << 20

# Records what its --setup got, and exits with what setup-exit says (0 without it).
# It prints setup-says, as setup prints its own result. With setup-signal, it
# first sends that signal to get.sh, as Ctrl-C would.
STANDIN = (
    "#!/bin/sh\n"
    'echo "stand-in AppImage ran: $*"\n'
    'printf \'%s\\n\' "$@" > "$HOME/setup-args.txt"\n'
    'if [ -f "$HOME/setup-says" ]; then cat "$HOME/setup-says"; fi\n'
    'if [ -f "$HOME/setup-signal" ]; then kill -s "$(cat "$HOME/setup-signal")" "$PPID"; fi\n'
    'exit "$(cat "$HOME/setup-exit" 2>/dev/null || echo 0)"\n'
)

UNAME = '#!/bin/sh\ncase "$1" in -m) echo x86_64 ;; *) echo Linux ;; esac\n'


def _shells() -> list[pytest.param]:
    """Each POSIX shell here, as [program, args...]."""
    found = []
    # Git for Windows has dash and bash beside its git; PATH may not.
    extra = []
    git = shutil.which("git")
    if sys.platform == "win32" and git:
        # git is in <root>/cmd or <root>/mingw64/bin; the shells in <root>/usr/bin.
        extra = [p / "usr" / "bin" for p in Path(git).resolve().parents]
    for name, args, ident in (
        ("dash", [], "dash"),
        ("bash", ["--posix"], "bash-posix"),
        ("busybox", ["sh"], "busybox"),
    ):
        path = shutil.which(name, path=os.pathsep.join(map(str, extra))) if extra else None
        path = path or (shutil.which(name) if sys.platform != "win32" else None)
        if path:
            found.append(pytest.param([path, *args], id=ident))
    return found or [pytest.param(None, id="no-posix-shell")]


@dataclass
class Release:
    server: ReleaseServer
    home: Path
    env: dict[str, str]
    shell: list[str]

    def run(self, *args: str, script: str | None = None) -> subprocess.CompletedProcess:
        """get.sh with `args`, its script on stdin as `curl | sh` gives it."""
        text = _script() if script is None else script
        return subprocess.run(
            [*self.shell, "-s", "--", *args],
            input=text.encode(),
            env=self.env,
            capture_output=True,
            timeout=120,
        )

    @property
    def installed(self) -> Path:
        return self.home / "Applications" / "bg-be-gone.AppImage"


def _lf(path: Path) -> str:
    """A script as sh needs it, though a Windows checkout gives it CRLF line ends."""
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def _script() -> str:
    return _lf(GET_SH)


def _sums(files: dict[str, bytes]) -> bytes:
    return "".join(f"{hashlib.sha256(d).hexdigest()}  {n}\n" for n, d in files.items()).encode()


def _standin_files(appimage: bytes) -> dict[str, bytes]:
    files = {APPIMAGE: appimage, **{name: b"windows" for name in OTHERS}}
    return {**files, "SHA256SUMS": _sums(files)}


@pytest.fixture(params=_shells())
def shell(request):
    if request.param is None:
        pytest.skip("no POSIX shell to run get.sh in")
    return request.param


@pytest.fixture
def release(tmp_path, shell):
    """A stand-in release with the AppImage and SHA256SUMS; get.sh's world around it."""
    curl = shutil.which("curl")
    if curl is None:
        pytest.skip("get.sh needs curl")
    appimage = STANDIN.encode() + b"# " + b"x" * FILLER + b"\n"
    server = ReleaseServer(TAG, _standin_files(appimage))
    shims = tmp_path / "bin"
    shims.mkdir()
    (shims / "curl").write_text(_lf(CURL_SHIM), encoding="ascii", newline="\n")
    (shims / "uname").write_text(UNAME, encoding="ascii", newline="\n")
    for shim in shims.iterdir():
        shim.chmod(shim.stat().st_mode | stat.S_IXUSR)
    home = tmp_path / "home"
    home.mkdir()
    env = {
        **os.environ,
        "HOME": str(home),
        "PATH": os.pathsep.join([str(shims), os.environ.get("PATH", "")]),
        "GET_SH_TEST_ORIGIN": server.origin,
        "GET_SH_TEST_CURL": curl,
        "LANG": "C.UTF-8",
    }
    env.pop("LC_ALL", None)
    env.pop("NO_COLOR", None)
    yield Release(server, home, env, shell)
    server.close()


def test_it_installs_the_latest_appimage_and_runs_its_setup(release):
    result = release.run("--no-model")
    out = result.stdout.decode()
    assert result.returncode == 0, out + result.stderr.decode()
    assert release.installed.read_bytes() == release.server.files[APPIMAGE], "the release's file"
    assert os.access(release.installed, os.X_OK) or sys.platform == "win32", "it can run"
    assert (release.home / "setup-args.txt").read_text().split() == ["--setup", "--no-model"], (
        "--setup ran, with get.sh's arguments"
    )
    for step in (
        "[1/5] Finding",
        "[2/5] Downloading",
        "[3/5] Checking",
        "[4/5] Installing",
        "[5/5] Setting up",
    ):
        assert step in out, f"{step!r} in:\n{out}"
    assert f"{TAG} ({APPIMAGE}, 3 MB)" in out, "it names what it found, and its size"
    assert "\x1b[" not in out, "a pipe gets no escape codes"


def test_running_it_again_replaces_the_appimage(release):
    release.installed.parent.mkdir()
    release.installed.write_bytes(b"an older bg-be-gone")
    result = release.run("--no-model")
    assert result.returncode == 0, result.stdout.decode() + result.stderr.decode()
    assert release.installed.read_bytes() == release.server.files[APPIMAGE], "the new one"
    assert not list(release.installed.parent.glob("*.partial")), "nothing half-written stays"


def test_a_download_that_doesnt_match_sha256sums_installs_nothing(release):
    files = release.server.files
    files[APPIMAGE] = files[APPIMAGE] + b"changed on the way"
    result = release.run()
    err = result.stderr.decode()
    assert result.returncode == 1, result.stdout.decode()
    assert "doesn't match the release's SHA256SUMS" in err, err
    assert RETRY in err, "it says how to retry"
    assert not release.installed.exists(), "nothing installed"
    assert not (release.home / "setup-args.txt").exists(), "nothing ran"


def test_a_release_without_this_appimage_says_so(release):
    # 1.3.0's shape: an AppImage per GPU, none of them the one for every PC.
    files = {"bg-be-gone-9.9.9-cpu-x86_64.AppImage": b"old shape"}
    release.server.files = {**files, "SHA256SUMS": _sums(files)}
    result = release.run()
    err = result.stderr.decode()
    assert result.returncode == 1, result.stdout.decode()
    assert f"{TAG} has no {APPIMAGE} to install" in err, err
    assert not release.installed.exists()


def test_a_setup_that_fails_points_at_what_setup_said(release):
    """As `--pytorch` on a PC PyTorch can't run on: setup does the rest, says
    which choice it refused, and exits 1. get.sh mustn't talk over that."""
    refused = "✗ PyTorch isn't available: no NVIDIA or AMD GPU was found\n"
    (release.home / "setup-says").write_text(refused, encoding="utf-8", newline="\n")
    (release.home / "setup-exit").write_text("1")
    result = release.run("--pytorch")
    out, err = result.stdout.decode(), result.stderr.decode()
    assert result.returncode == 1, out + err
    assert refused in out, "setup's own words come through"
    assert "is installed, but its setup didn't do everything: it says what above." in err, err
    assert "didn't finish" not in err, "setup did finish: it ran the rest"
    assert "Run it again: ~/Applications/bg-be-gone.AppImage --setup" in err, err
    assert "Nothing was installed" not in err, err
    assert release.installed.exists(), "the AppImage stays: only its setup failed"


@pytest.mark.parametrize("signal", ["INT", "TERM"])
def test_stopped_during_setup_says_the_appimage_is_installed(release, signal):
    """Ctrl-C (INT) or a kill (TERM) after step 4: the AppImage is in place."""
    (release.home / "setup-signal").write_text(signal)
    (release.home / "setup-exit").write_text("130")
    result = release.run()
    err = result.stderr.decode()
    assert result.returncode == 130, result.stdout.decode() + err
    assert release.installed.read_bytes() == release.server.files[APPIMAGE], "it stays installed"
    assert "Nothing was installed" not in err, err
    assert "is installed, but its setup didn't finish" in err, err
    assert "Run it again: ~/Applications/bg-be-gone.AppImage --setup" in err, err


def test_a_folder_where_the_appimage_goes_installs_nothing(release):
    """mv would put the download inside the folder; get.sh must stop first."""
    release.installed.mkdir(parents=True)
    result = release.run()
    err = result.stderr.decode()
    assert result.returncode == 1, result.stdout.decode() + err
    assert "~/Applications/bg-be-gone.AppImage is a folder" in err, err
    assert "Nothing was installed" in err, err
    assert list(release.installed.iterdir()) == [], "nothing went into the folder"
    assert release.server.requests == [], "it stopped before downloading"
    assert not (release.home / "setup-args.txt").exists(), "nothing ran"


def _cut_at(where: str) -> int:
    text = _script()
    return {
        "a quarter": len(text) // 4,
        "halfway": len(text) // 2,
        "before main's definition": text.rindex("main()"),
        # Inside `main "$@"`: the call that would run everything.
        "inside the last line": len(text) - 3,
    }[where]


@pytest.mark.parametrize(
    "where", ["a quarter", "halfway", "before main's definition", "inside the last line"]
)
def test_a_script_cut_off_halfway_runs_nothing(release, where):
    """A dropped connection hands sh part of the script; none of it may run."""
    result = release.run(script=_script()[: _cut_at(where)])
    assert result.stdout == b"", result.stdout.decode()
    assert release.server.requests == [], "it asked GitHub for nothing"
    assert not release.installed.exists(), "nothing installed"
