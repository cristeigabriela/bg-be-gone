"""`--setup` in a terminal: what it says, in what order, and what it keeps off the screen.

It runs the real command against a stand-in RX 9070 (gpusetup's tests have
the details): a local package index, real pip, and the stand-in GPU test.
"""

from __future__ import annotations

import functools
import io
import json
import re
import sys
from pathlib import Path

import pytest

import gpusetup
import settings
import setupcli
from indexserver import IndexServer, make_wheel, write_lock

TESTDATA = Path(__file__).parent / "testdata" / "gpu-setup"
ANSI = re.compile(r"\x1b\[")


@pytest.fixture
def rx9070(tmp_path, monkeypatch):
    """setupcli.System for an RX 9070 without ROCm, its PyTorch lock served locally."""
    monkeypatch.setenv("STANDIN_PROBE", "pass")
    wheel = make_wheel(TESTDATA / "packages" / "torch", "torch", "2.15.0")
    server = IndexServer({wheel[0]: wheel[1]})
    locks = tmp_path / "locks"
    locks.mkdir()
    write_lock(locks / "linux-torch-rocm-gfx1201.txt", server.url, {"torch==2.15.0": wheel})
    gpu = gpusetup.Gpu(
        gpusetup.Vendor.AMD, "AMD Radeon RX 9070/9070 XT/9070 GRE", gfx="gfx1201", index=0
    )
    log = tmp_path / "setup.log"
    system = setupcli.System(
        detect=lambda: gpu,
        offers=functools.partial(gpusetup.offers, locks_dir=str(locks), run=lambda argv: ""),
        context=lambda root: gpusetup.Context(
            root=root,
            cache=str(tmp_path / "cache"),
            log_path=str(log),
            python=sys.executable,
            probe_script=str(TESTDATA / "standin_probe.py"),
        ),
    )
    environ = {"BGBG_RUNTIMES": str(tmp_path / "runtimes"), "TERM": "xterm"}
    yield system, environ, log
    server.close()


def run_setup(system, environ, monkeypatch) -> tuple[int, str]:
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    code = setupcli.main(["--yes", "--no-menu", "--no-model"], environ, system)
    return code, out.getvalue()


def test_setup_says_what_it_found_and_runs_each_step_in_order(rx9070, monkeypatch):
    system, environ, log = rx9070
    code, out = run_setup(system, environ, monkeypatch)
    assert code == 0, out
    assert "Found: AMD Radeon RX 9070/9070 XT/9070 GRE (gfx1201)" in out
    assert re.search(r"\[x\]  PyTorch \(gfx1201\)", out), "PyTorch is ticked by default"
    steps = re.findall(r"\[(\d)/5\] (\w+)", out)
    assert steps == [
        ("1", "Downloading"),
        ("2", "Checking"),
        ("3", "Installing"),
        ("4", "Testing"),
    ], "a clear step list, in order"
    assert "Done: PyTorch runs on Stand-in GPU" in out


def test_pips_output_goes_to_the_log_not_the_screen(rx9070, monkeypatch):
    system, environ, log = rx9070
    code, out = run_setup(system, environ, monkeypatch)
    assert code == 0, out
    assert "Successfully installed" not in out, "no walls of pip output"
    assert "Successfully installed" in log.read_text(encoding="utf-8"), "it's all in the log"
    assert str(log) in out, "the Installing step names the log"


def test_without_a_terminal_there_is_no_color_or_redrawing(rx9070, monkeypatch):
    system, environ, log = rx9070
    code, out = run_setup(system, environ, monkeypatch)
    assert not ANSI.search(out) and "\r" not in out, "piped output is plain lines"


def test_a_failure_says_what_went_wrong_and_how_to_retry(rx9070, monkeypatch):
    system, environ, log = rx9070
    monkeypatch.setenv("STANDIN_PROBE", "fail")
    code, out = run_setup(system, environ, monkeypatch)
    assert code == 1
    assert (
        "Testing failed: PyTorch couldn't run on the GPU: the stand-in GPU has no device code"
        in out
    )
    assert "Nothing changed" in out
    assert f"Log: {log}" in out
    assert "Retry: bg-be-gone --setup" in out, "the exact command to run again"


class FakeTerminal(io.StringIO):
    def isatty(self):
        return True


@pytest.mark.parametrize(
    "environ, output",
    [
        # A terminal: colors and redrawing.
        ({"TERM": "xterm-256color"}, setupcli.Output.LIVE_COLOR),
        # NO_COLOR (no-color.org) keeps the redrawing, drops the color.
        ({"TERM": "xterm-256color", "NO_COLOR": "1"}, setupcli.Output.LIVE),
    ],
    ids=["terminal", "no color"],
)
def test_a_terminal_gets_a_redrawn_status_line(environ, output):
    term = FakeTerminal()
    screen = setupcli.Screen(term, environ)
    assert screen.output is output
    screen.status("640 MB / 1.9 GB")
    screen.status("700 MB / 1.9 GB")
    screen.line(screen.good("Done"))
    out = term.getvalue()
    assert out.count("\r\x1b[2K") >= 2, "each status replaces the last"
    blue = "\x1b[1;34m" in out
    assert blue == (output is setupcli.Output.LIVE_COLOR), "blue for good, unless NO_COLOR"


def test_a_dumb_terminal_gets_plain_lines():
    term = FakeTerminal()
    screen = setupcli.Screen(term, {"TERM": "dumb"})
    screen.status("640 MB / 1.9 GB", 0.33)
    screen.status("650 MB / 1.9 GB", 0.34)  # the same tenth: not printed again
    assert term.getvalue() == "640 MB / 1.9 GB\n"


@pytest.mark.parametrize(
    "path, exec_arg",
    [
        # Most paths need no quoting.
        (
            "/home/sam/Apps/bg-be-gone-1.4.0-x86_64.AppImage",
            "/home/sam/Apps/bg-be-gone-1.4.0-x86_64.AppImage",
        ),
        # A space: double quotes, never a shell's single quotes.
        ("/home/sam/My Apps/bg.AppImage", '"/home/sam/My Apps/bg.AppImage"'),
        # $ and " get a backslash, which the string escaping then doubles.
        ('/home/sam/$HOME "x"/bg.AppImage', '"/home/sam/\\\\$HOME \\\\"x\\\\"/bg.AppImage"'),
    ],
    ids=["plain", "space", "dollar and quote"],
)
def test_the_menu_entry_quotes_the_appimage_path_as_the_desktop_spec_says(path, exec_arg):
    assert setupcli.desktop_quote(path) == exec_arg


@pytest.mark.skipif(sys.platform == "win32", reason="a symlink needs privileges on Windows")
def test_the_menu_entry_and_the_command_run_this_appimage(tmp_path, monkeypatch):
    image = tmp_path / "My Apps" / "bg-be-gone.AppImage"
    image.parent.mkdir()
    image.write_bytes(b"")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    environ = {"XDG_DATA_HOME": str(tmp_path / "home" / ".local" / "share")}
    desktop = Path(setupcli.install_menu_entry(str(image), environ))
    lines = desktop.read_text(encoding="utf-8").splitlines()
    assert f'Exec="{image}" %f' in lines
    assert sum(ln.startswith("Exec=") for ln in lines) == 1
    link = tmp_path / "home" / ".local" / "bin" / "bg-be-gone"
    assert link.resolve() == image
    setupcli.install_menu_entry(str(image), environ)  # a second run replaces both
    assert link.resolve() == image


RTX_3060 = gpusetup.Gpu(
    gpusetup.Vendor.NVIDIA, "NVIDIA GeForce RTX 3060", cap=(8, 6), driver="580.65"
)


@pytest.fixture
def rtx(tmp_path, monkeypatch):
    """The menu for an RTX 3060 with nothing installed: PyTorch and both ONNX Runtime builds."""
    # The first model's file and size come from the model catalog: not what's under test.
    monkeypatch.setattr(setupcli, "_model_path", lambda engine: None)
    monkeypatch.setattr(setupcli, "_model_size", lambda engine: 1 << 30)
    system = setupcli.System(
        detect=lambda: RTX_3060,
        offers=functools.partial(
            gpusetup.offers, locks_dir=str(TESTDATA / "locks"), run=lambda argv: ""
        ),
    )
    root = str(tmp_path / "runtimes")
    items = setupcli.build_items(system.offers(RTX_3060, root), root, environ={})
    return system, root, items


def typing(monkeypatch, *answers: str) -> None:
    """The user types `answers` at the menu, one per prompt."""
    typed = iter(answers)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(typed))


def ask(rtx) -> dict[setupcli.Choice, setupcli.Item]:
    system, root, items = rtx
    chosen = setupcli.ask(
        setupcli.Screen(io.StringIO(), {"TERM": "dumb"}), items, RTX_3060, root, system
    )
    assert chosen is not None
    return {i.choice: i for i in chosen}


ON, OFF = setupcli.Pick.ON, setupcli.Pick.OFF


@pytest.mark.parametrize(
    "answers, torch, onnx, model",
    [
        # PyTorch, ticked by default, goes off and stays off.
        (("2", ""), OFF, OFF, ON),
        # The GPU ONNX Runtime, ticked before PyTorch goes off, stays ticked.
        (("3", "2", ""), OFF, ON, ON),
        # The first model, unticked before PyTorch goes off, stays unticked.
        (("4", "2", ""), OFF, OFF, OFF),
        # Off and on again: back where it started.
        (("2", "2", ""), ON, OFF, ON),
    ],
    ids=["pytorch off", "onnx kept", "model kept", "pytorch back on"],
)
def test_each_switch_in_the_menu_stays_as_the_user_set_it(
    rtx, monkeypatch, answers, torch, onnx, model
):
    typing(monkeypatch, *answers)
    chosen = ask(rtx)
    assert chosen[setupcli.Choice.TORCH].pick is torch
    assert chosen[setupcli.Choice.ONNX].pick is onnx
    assert chosen[setupcli.Choice.MODEL].pick is model


@pytest.mark.parametrize(
    "tty_answers, asked",
    [
        # `curl ... | bash`: stdin is the script, but the terminal is there to ask in.
        ("2\n\n", True),
        # No terminal at all (a service, CI): the defaults, as --yes.
        (None, False),
    ],
    ids=["piped, with a terminal", "no terminal"],
)
def test_setup_asks_in_the_terminal_even_when_stdin_is_a_pipe(
    rx9070, monkeypatch, tmp_path, tty_answers, asked
):
    system, environ, log = rx9070
    tty = tmp_path / "tty"
    if tty_answers is not None:
        tty.write_text(tty_answers, encoding="utf-8")
    monkeypatch.setattr(setupcli, "TTY", str(tty), raising=False)
    monkeypatch.setattr(sys, "stdin", io.StringIO("#!/bin/sh\n"))  # the piped script
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    code = setupcli.main(["--no-menu", "--no-model"], environ, system)
    assert code == 0, out.getvalue()
    assert ("Type a number" in out.getvalue()) == asked
    installed = (Path(environ["BGBG_RUNTIMES"]) / "torch").is_dir()
    assert installed == (not asked), "asked: PyTorch was switched off; not asked: the defaults"


def test_a_folder_setup_cant_make_is_a_failure_with_a_retry_not_a_traceback(
    rx9070, monkeypatch, tmp_path
):
    system, environ, log = rx9070
    blocker = tmp_path / "share"
    blocker.write_text("a file where the data folder must go", encoding="utf-8")
    environ = {**environ, "BGBG_RUNTIMES": str(blocker / "runtimes")}
    code, out = run_setup(system, environ, monkeypatch)
    assert code == 1, out
    assert "Downloading failed:" in out
    assert "Retry: bg-be-gone --setup" in out


def test_a_flag_asking_for_what_this_gpu_cant_have_fails_and_says_why(monkeypatch, tmp_path):
    """--pytorch on a GTX 1080: the user asked for it by name, so it's no "All set"."""
    monkeypatch.setattr(setupcli, "_model_path", lambda engine: None)
    gtx1080 = gpusetup.Gpu(
        gpusetup.Vendor.NVIDIA, "NVIDIA GeForce GTX 1080", cap=(6, 1), driver="580.65"
    )
    system = setupcli.System(
        detect=lambda: gtx1080,
        offers=functools.partial(
            gpusetup.offers, locks_dir=str(TESTDATA / "locks"), run=lambda argv: ""
        ),
    )
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    argv = ["--yes", "--no-menu", "--no-model", "--pytorch", "--no-onnx-gpu"]
    code = setupcli.main(argv, {"BGBG_RUNTIMES": str(tmp_path / "runtimes")}, system)
    said = out.getvalue()
    assert code == 1, said
    assert "PyTorch isn't available: PyTorch's CUDA build needs an RTX 20 series" in said
    assert "All set" not in said
    assert "Retry:" not in said, "running it again can't help"


def test_setup_from_a_terminal_counts_as_the_first_runs_setup(rx9070, monkeypatch, tmp_path):
    """The window's first start offers what --setup already did: never twice."""
    system, environ, log = rx9070
    path = tmp_path / "config" / "settings.json"
    monkeypatch.setattr(settings, "default_path", lambda: str(path))
    code, out = run_setup(system, environ, monkeypatch)
    assert code == 0, out
    assert json.loads(path.read_text(encoding="utf-8")).get("first_run_setup")


def test_plain_output_says_a_slow_step_is_still_going_only_now_and_then(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(setupcli.time, "monotonic", lambda: now[0])
    term = FakeTerminal()
    screen = setupcli.Screen(term, {"TERM": "dumb"})
    for seconds in range(61):  # a redraw every second for a minute
        now[0] = 100.0 + seconds
        screen.status(f"{seconds} s so far")
    assert term.getvalue() == "30 s so far\n60 s so far\n", "every 30 s, not every redraw"
