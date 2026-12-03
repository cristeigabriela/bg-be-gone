"""`bg-be-gone.AppImage --setup`: set the AppImage up from a terminal.

It says what it found, offers each choice with its size and default, and then
runs them one by one with the same five steps everywhere (Downloading,
Checking, Installing, Testing, Done):

- a menu entry, and `bg-be-gone` in ~/.local/bin, both pointing at this AppImage
- GPU support (gpusetup.py): PyTorch, and the GPU ONNX Runtime
- the first background model, so the first cutout works offline

pip's own output goes to a log, never the screen. On a terminal the progress
redraws in place; piped or under `TERM=dumb`, it prints a line per step and
every tenth of a download, without color. Ctrl-C cancels, and leaves
everything as it was.
"""

from __future__ import annotations

import argparse
import contextlib
import enum
import os
import shlex
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import TypeVar

import download
import gpuruntime
import gpusetup
from gpuruntime import Component
from gpusetup import Default, Offer, Progress, SetupError, State, Step

APP_ID = "io.github.cristeigabriela.BgBeGone"
# The controlling terminal: where answers come from when stdin is a pipe (curl | bash).
TTY = "/dev/tty"
DEFAULT_MODEL = "birefnet-general"
MODEL_NAME = "BiRefNet General"

T = TypeVar("T")


class Pick(enum.Enum):
    """Whether a menu line is ticked."""

    ON = "on"
    OFF = "off"


class Output(enum.Enum):
    """What setup's output can do where it goes."""

    LIVE_COLOR = "live, colored"  # a terminal: status lines redraw, with color
    LIVE = "live"  # a terminal with NO_COLOR set
    PLAIN = "plain"  # a pipe, a file or TERM=dumb: lines only, no escape codes


class Choice(enum.Enum):
    """One line of the setup menu."""

    MENU = "menu"
    TORCH = "torch"
    ONNX = "onnx"
    MODEL = "model"


# The menu's order, which is also the order they run in: GPU support before
# the model, so the model is the engine's own file.
ORDER = (Choice.MENU, Choice.TORCH, Choice.ONNX, Choice.MODEL)
COMPONENT = {Choice.TORCH: Component.TORCH, Choice.ONNX: Component.ONNXRUNTIME}


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
class Screen:
    """Where setup writes: a terminal it redraws, or a plain stream it appends to."""

    BAR = 24  # the progress bar's width, in characters
    FALLBACK_SIZE = (100, 20)  # columns and lines, when the terminal won't say
    PLAIN_QUIET_S = 30  # plain output's longest silence in a step with no fraction

    def __init__(self, stream=None, environ=os.environ):
        self.stream = stream or sys.stdout
        stream = self.stream
        if not stream.isatty() or environ.get("TERM", "") == "dumb":
            self.output = Output.PLAIN
        elif "NO_COLOR" in environ:  # no-color.org
            self.output = Output.LIVE
        else:
            self.output = Output.LIVE_COLOR
        utf8 = (getattr(stream, "encoding", "") or "").lower().replace("-", "") == "utf8"
        self.ok_mark = "✓" if utf8 else "ok"
        self.fail_mark = "✗" if utf8 else "x"
        self.arrow = "→" if utf8 else "->"
        self._status_drawn = 0  # the length of the status line drawn, which the next replaces
        self._last_plain = -1.0  # the last tenth of a download plain output printed
        self._plain_at = time.monotonic()  # when plain output last printed

    def _style(self, text: str, code: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if self.output is Output.LIVE_COLOR else text

    def bold(self, text: str) -> str:
        return self._style(text, "1")

    def good(self, text: str) -> str:
        # Blue, never green: the colorblind-safe "good", always with a mark or words too.
        return self._style(text, "1;34")

    def dim(self, text: str) -> str:
        return self._style(text, "2")

    def line(self, text: str = "") -> None:
        self.clear_status()
        self.stream.write(text + "\n")
        self.stream.flush()

    def status(self, text: str, fraction: float | None = None) -> None:
        """A line the next one replaces, on a terminal.

        Plain output can't replace a line, so it prints a download a tenth at
        a time, and a step with nothing to count every PLAIN_QUIET_S.
        """
        if self.output is not Output.PLAIN:
            width = shutil.get_terminal_size(self.FALLBACK_SIZE).columns - 1
            self.stream.write("\r\x1b[2K" + text[:width])
            self.stream.flush()
            self._status_drawn = len(text)
            return
        if fraction is None:
            # Only time passing: a line now and then says it's still going.
            if time.monotonic() - self._plain_at < self.PLAIN_QUIET_S:
                return
        else:
            tenth = int(fraction * 10) / 10
            if tenth == self._last_plain:
                return
            self._last_plain = tenth
        self._plain_at = time.monotonic()
        self.stream.write(text + "\n")
        self.stream.flush()

    def clear_status(self) -> None:
        if self._status_drawn:
            self.stream.write("\r\x1b[2K")
            self._status_drawn = 0
        self._last_plain = -1.0
        self._plain_at = time.monotonic()

    def bar(self, fraction: float | None) -> str:
        if fraction is None:
            return ""
        filled = int(fraction * self.BAR)
        return "[" + "#" * filled + "-" * (self.BAR - filled) + "] "


def describe(progress: Progress, started: float) -> tuple[str, float | None]:
    """A status line for `progress`: bytes, speed and time left while downloading."""
    if progress.step is Step.DOWNLOADING and progress.total:
        parts = [
            f"{gpusetup.format_bytes(progress.done)} / {gpusetup.format_bytes(progress.total)}"
        ]
        if progress.rate:
            parts.append(f"{progress.rate / (1 << 20):.1f} MB/s")
        if progress.eta_s is not None:
            parts.append(f"{gpusetup.format_duration(progress.eta_s)} left")
        if progress.filename and progress.file_total:
            parts.append(
                f"{_short(progress.filename)} "
                f"{gpusetup.format_bytes(progress.file_done)} / "
                f"{gpusetup.format_bytes(progress.file_total)}"
            )
        return " · ".join(parts), progress.fraction
    if progress.step is Step.CHECKING and progress.total:
        return f"{progress.done} / {progress.total} files", progress.fraction
    elapsed = gpusetup.format_duration(time.monotonic() - started)
    return f"{elapsed} so far", None


def _short(filename: str, keep: int = 28) -> str:
    return filename if len(filename) <= keep else filename[: keep - 3] + "..."


# What each step is doing, said once when it starts.
STEP_DETAIL = {
    Step.DOWNLOADING: "from {host}",
    Step.CHECKING: "each file's sha256 against the lock",
    Step.INSTALLING: "with pip, offline; its output goes to {log}",
    Step.TESTING: "on the GPU, as the app runs it (a first start can take a few minutes)",
}


class Runner:
    """Runs one job on a thread and draws its progress; Ctrl-C cancels it.

    The job reports from its thread; only this one draws. Each step the job
    enters is queued, so a step quicker than a redraw still gets its line.
    """

    REDRAW_S = 0.25

    def __init__(self, screen: Screen, steps: tuple[Step, ...]):
        self.screen = screen
        self.steps = steps
        self.cancel = threading.Event()
        self._lock = threading.Lock()
        self._progress: Progress | None = None
        self._entered: list[Step] = []  # steps entered since the last redraw
        self._last_step: Step | None = None  # as the job reported it
        self._drawn_step: Step | None = None
        self._step_started = time.monotonic()

    def report(self, progress: Progress) -> None:
        with self._lock:
            if progress.step is not self._last_step:
                self._entered.append(progress.step)
                self._last_step = progress.step
            self._progress = progress

    def run(self, job: Callable[[], T], details: dict[Step, str]) -> T:
        result: list[T] = []
        error: list[BaseException] = []

        def body():
            try:
                result.append(job())
            except BaseException as err:  # noqa: BLE001 - handed to the drawing thread
                error.append(err)

        worker = threading.Thread(target=body, name="setup-job", daemon=True)
        worker.start()
        try:
            while worker.is_alive():
                worker.join(self.REDRAW_S)
                self._draw(details)
        except KeyboardInterrupt:
            self.cancel.set()
            self.screen.line("  Canceling...")
            worker.join()
        self._draw(details)
        self.screen.clear_status()
        if error:
            raise error[0]
        return result[0]

    def _draw(self, details: dict[Step, str]) -> None:
        with self._lock:
            progress, entered = self._progress, self._entered
            self._entered = []
        for step in entered:
            self._drawn_step = step
            self._step_started = time.monotonic()
            if step is Step.DONE:
                continue
            number = self.steps.index(step) + 1
            detail = details.get(step, "")
            head = self.screen.bold(f"  [{number}/{len(self.steps)}] {step.value}")
            self.screen.line(head + (f"  {self.screen.dim(detail)}" if detail else ""))
        if progress is None or progress.step is Step.DONE:
            return
        text, fraction = describe(progress, self._step_started)
        self.screen.status("        " + self.screen.bar(fraction) + text, fraction)


# ---------------------------------------------------------------------------
# The choices
# ---------------------------------------------------------------------------
@dataclass
class Item:
    choice: Choice
    title: str
    detail: str  # size, and what it's for
    pick: Pick
    why_not: str | None = None  # can't be chosen, and why
    note: str = ""  # "installed", "update available"


def _appimage(environ=os.environ) -> str | None:
    """The AppImage file this runs from; the AppImage runtime sets APPIMAGE."""
    path = environ.get("APPIMAGE")
    return path if path and os.path.isfile(path) else None


def _model_engine(root: str) -> Component:
    """The engine BiRefNet will run on once setup is done: PyTorch when it's installed."""
    try:
        info = gpuruntime.read_info(os.path.join(root, Component.TORCH.value))
    except (OSError, ValueError):
        info = None
    return Component.TORCH if info else Component.ONNXRUNTIME


def _model_size(engine: Component) -> int:
    import modelinfo
    from engines.selection import Engine

    info = modelinfo.BG_MODELS[DEFAULT_MODEL]
    return info.download[Engine.TORCH if engine is Component.TORCH else Engine.ORT]


def _model_path(engine: Component) -> str | None:
    """Where the first model goes for `engine`: the file to check for."""
    if engine is Component.TORCH:
        from engines import torch_birefnet

        return os.path.join(
            torch_birefnet.checkpoint_dir(), torch_birefnet.MODELS[DEFAULT_MODEL].fname
        )
    try:
        from rembg.sessions.base import BaseSession
    except ImportError:
        return None
    home = BaseSession.u2net_home()
    for path in (
        os.path.join(home, f"{DEFAULT_MODEL}.onnx"),
        os.path.join(home, "models", DEFAULT_MODEL, f"{DEFAULT_MODEL}.onnx"),
    ):
        if os.path.isfile(path):
            return path
    return os.path.join(home, f"{DEFAULT_MODEL}.onnx")


def _offer_item(choice: Choice, offer: Offer) -> Item:
    if not offer.available:
        return Item(choice, gpusetup.NAMES[offer.component], "", Pick.OFF, why_not=offer.why_not)
    detail = (
        f"{gpusetup.format_bytes(offer.download_bytes)} download · {gpusetup.RUNS[offer.component]}"
    )
    note = {
        State.INSTALLED: "installed",
        State.OUTDATED: "update available",
        State.STAGED: "installed, in use from bg-be-gone's next start",
    }.get(offer.state, "")
    # Ticked: an update, or what this GPU should have and doesn't yet.
    wanted = offer.state is State.OUTDATED or (
        offer.default is Default.ON and offer.state is State.MISSING
    )
    return Item(choice, offer.title, detail, Pick.ON if wanted else Pick.OFF, note=note)


def build_items(
    offers: gpusetup.Offers, root: str, environ=os.environ, torch_wanted: Default | None = None
) -> list[Item]:
    """The menu's lines for `offers`; `torch_wanted` keeps the user's PyTorch choice."""
    items = []
    if _appimage(environ):
        items.append(
            Item(
                Choice.MENU,
                "Menu entry",
                "bg-be-gone in your app menu, and `bg-be-gone` in ~/.local/bin",
                Pick.ON,
            )
        )
    else:
        items.append(
            Item(
                Choice.MENU,
                "Menu entry",
                "",
                Pick.OFF,
                why_not="this isn't running from an AppImage",
            )
        )
    torch = _offer_item(Choice.TORCH, offers.torch)
    if torch_wanted is not None and not torch.why_not:
        torch.pick = Pick.ON if torch_wanted is Default.ON else Pick.OFF
    items += [torch, _offer_item(Choice.ONNX, offers.onnx)]
    # The model is the file of the engine BiRefNet will run on once setup is done.
    with_torch = torch.pick is Pick.ON or offers.torch.state is not State.MISSING
    engine = Component.TORCH if with_torch else _model_engine(root)
    path = _model_path(engine)
    have = bool(path and os.path.isfile(path))
    size = gpusetup.format_bytes(_model_size(engine))
    items.append(
        Item(
            Choice.MODEL,
            "First model",
            f"{MODEL_NAME}, {size}, so the first cutout works offline",
            Pick.OFF if have else Pick.ON,
            note="downloaded" if have else "",
        )
    )
    return items


def show_items(screen: Screen, items: list[Item]) -> None:
    width = max(len(i.title) for i in items) + 2
    for n, item in enumerate(items, 1):
        if item.why_not:
            screen.line(
                f"  {n}  [ ]  {item.title:<{width}}{screen.dim('not available: ' + item.why_not)}"
            )
            continue
        box = "[x]" if item.pick is Pick.ON else "[ ]"
        note = f"  ({item.note})" if item.note else ""
        screen.line(f"  {n}  {box}  {item.title:<{width}}{item.detail}{note}")


# ---------------------------------------------------------------------------
# The jobs
# ---------------------------------------------------------------------------
# The characters the desktop-entry spec says an Exec argument must be quoted for.
DESKTOP_RESERVED = set(" \t\n\"'\\><~|&;$*?#()`")


def desktop_quote(arg: str) -> str:
    """`arg` as one argument of a .desktop file's Exec key.

    The spec's quoting isn't a shell's: double quotes only, with ", `, $ and \\
    escaped by a backslash inside them. The key's value is a string too, so
    each of those backslashes is then written as two.
    """
    if not DESKTOP_RESERVED & set(arg):
        return arg
    quoted = "".join("\\" + c if c in '"`$\\' else c for c in arg)
    return '"' + quoted.replace("\\", "\\\\") + '"'


def install_menu_entry(appimage: str, environ=os.environ) -> str:
    """The .desktop file, its icon, and ~/.local/bin/bg-be-gone, all pointing at `appimage`."""
    home = os.path.expanduser("~")
    data = environ.get("XDG_DATA_HOME") or os.path.join(home, ".local", "share")
    apps = os.path.join(data, "applications")
    icons = os.path.join(data, "icons", "hicolor", "512x512", "apps")
    bindir = os.path.join(home, ".local", "bin")
    for d in (apps, icons, bindir):
        os.makedirs(d, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    # The AppImage keeps data/ beside src/, as a checkout does.
    data_dir = os.path.join(os.path.dirname(os.path.dirname(here)), "data")
    shutil.copyfile(os.path.join(data_dir, f"{APP_ID}.png"), os.path.join(icons, f"{APP_ID}.png"))
    with open(os.path.join(data_dir, f"{APP_ID}.desktop"), encoding="utf-8") as f:
        entry = f.read()
    exec_line = f"Exec={desktop_quote(appimage)} %f"
    entry = "\n".join(exec_line if ln.startswith("Exec=") else ln for ln in entry.splitlines())
    desktop = os.path.join(apps, f"{APP_ID}.desktop")
    with open(desktop + ".new", "w", encoding="utf-8") as f:
        f.write(entry + "\n")
    os.replace(desktop + ".new", desktop)
    link = os.path.join(bindir, "bg-be-gone")
    if os.path.islink(link) or os.path.exists(link):
        os.remove(link)
    os.symlink(appimage, link)
    return desktop


def fetch_model(
    engine: Component, report: Callable[[Progress], None], cancel: threading.Event
) -> str:
    """Download the first model for `engine`; its hash is checked as it lands."""
    total = _model_size(engine)
    started = time.monotonic()

    def progress(done, size):
        if cancel.is_set():
            raise gpusetup.CanceledError()
        elapsed = time.monotonic() - started
        rate = done / elapsed if elapsed > 0.5 else 0.0
        eta = (size - done) / rate if rate and size else None
        report(Progress(Step.DOWNLOADING, done, size or total, rate=rate, eta_s=eta))

    report(Progress(Step.DOWNLOADING, 0, total))
    if engine is Component.TORCH:
        from engines import torch_birefnet

        path = torch_birefnet.ensure_checkpoint(DEFAULT_MODEL, None, progress)
    else:
        from rembg.sessions import sessions_class

        cls = next(c for c in sessions_class if c.name() == DEFAULT_MODEL)
        with download.rembg_downloads(progress):
            path = cls.download_models()
    report(Progress(Step.DONE, 1, 1))
    return str(path)


# ---------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------
@dataclass
class System:
    """What setup asks of this PC; tests stand in for the GPU here."""

    detect: Callable[[], gpusetup.Gpu] = gpusetup.detect
    # offers(gpu, root, torch_wanted=...), as gpusetup.offers
    offers: Callable[..., gpusetup.Offers] = gpusetup.offers
    context: Callable[[str], gpusetup.Context] = field(
        default=lambda root: gpusetup.Context(root=root)
    )


def _item(items: list[Item], choice: Choice) -> Item:
    return next(i for i in items if i.choice is choice)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="bg-be-gone --setup",
        description="Set up bg-be-gone: a menu entry, GPU support and the first model.",
    )
    parser.add_argument(
        "--yes", action="store_true", help="take the defaults without asking (no terminal needed)"
    )
    for choice, what in (
        (Choice.MENU, "the menu entry"),
        (Choice.TORCH, "PyTorch"),
        (Choice.ONNX, "the GPU ONNX Runtime"),
        (Choice.MODEL, "the first model"),
    ):
        flag = {
            Choice.MENU: "menu",
            Choice.TORCH: "pytorch",
            Choice.ONNX: "onnx-gpu",
            Choice.MODEL: "model",
        }[choice]
        group = parser.add_mutually_exclusive_group()
        group.add_argument(
            f"--{flag}",
            dest=choice.value,
            action="store_const",
            const=Pick.ON,
            help=f"set up {what}",
        )
        group.add_argument(
            f"--no-{flag}",
            dest=choice.value,
            action="store_const",
            const=Pick.OFF,
            help=f"skip {what}",
        )
    return parser.parse_args(argv)


def retry_command(environ=os.environ) -> str:
    appimage = _appimage(environ)
    return f"{shlex.quote(appimage)} --setup" if appimage else "bg-be-gone --setup"


@contextlib.contextmanager
def keyboard(screen: Screen) -> Iterator[Callable[[str], str] | None]:
    """How to ask the user: input() on a terminal, or the terminal itself; None without one.

    Under `curl ... | bash`, stdin is the script's pipe, but the terminal is
    still there: answers come from it (TTY) and the prompt goes to the screen.
    """
    if sys.stdin.isatty():
        yield input
        return
    try:
        terminal = open(TTY, encoding="utf-8")
    except OSError:
        yield None
        return

    def read(prompt: str) -> str:
        screen.stream.write(prompt)
        screen.stream.flush()
        line = terminal.readline()
        if not line:
            raise EOFError
        return line.rstrip("\r\n")

    with terminal:
        yield read


def ask(
    screen: Screen,
    items: list[Item],
    gpu,
    root,
    system: System,
    read: Callable[[str], str] | None = None,
    environ=os.environ,
) -> list[Item] | None:
    """Let the user switch lines on and off; None when they quit.

    `read` asks a question and returns the answer: input() unless keyboard() found another way.
    """
    read = read or input
    while True:
        show_items(screen, items)
        screen.line()
        try:
            answer = read("Type a number to switch it on or off, Enter to start, q to quit: ")
        except EOFError:
            return items
        answer = answer.strip().lower()
        if not answer:
            return items
        if answer in ("q", "quit"):
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(items):
            item = items[int(answer) - 1]
            if item.why_not:
                screen.line(f"  {item.title} isn't available: {item.why_not}")
            else:
                item.pick = Pick.OFF if item.pick is Pick.ON else Pick.ON
                if item.choice is Choice.TORCH:
                    # NVIDIA's ONNX Runtime build depends on whether PyTorch comes too.
                    wanted = Default.ON if item.pick is Pick.ON else Default.OFF
                    offers = system.offers(gpu, root, torch_wanted=wanted)
                    items = _refresh(items, offers, root, environ)
        else:
            screen.line(f"  {answer!r} isn't one of the numbers.")
        screen.line()


def _refresh(items: list[Item], offers: gpusetup.Offers, root: str, environ) -> list[Item]:
    """Rebuild the menu for new offers, keeping each line as the user switched it."""
    chosen = {i.choice: i.pick for i in items if not i.why_not}
    wanted = Default.ON if chosen.get(Choice.TORCH) is Pick.ON else Default.OFF
    fresh = build_items(offers, root, environ, torch_wanted=wanted)
    for item in fresh:
        if item.choice in chosen and not item.why_not:
            item.pick = chosen[item.choice]
    return fresh


def _apply_flags(items: list[Item], flags: argparse.Namespace) -> None:
    for item in items:
        wanted = getattr(flags, item.choice.value)
        if wanted is not None and not item.why_not:
            item.pick = wanted


def _refused(items: list[Item], flags: argparse.Namespace) -> list[Item]:
    """What a flag asked for by name and this PC can't have: a failure, not a skip."""
    return [i for i in items if i.why_not and getattr(flags, i.choice.value) is Pick.ON]


def main(argv: list[str], environ=os.environ, system: System | None = None) -> int:
    flags = parse_args(argv)
    system = system or System()
    screen = Screen(environ=environ)
    try:
        return _main(flags, screen, environ, system)
    except KeyboardInterrupt:
        screen.line()
        screen.line("Stopped. Nothing was changed.")
        return 130


def _main(flags, screen: Screen, environ, system: System) -> int:
    root = environ.get(gpuruntime.ROOT_ENV) or gpuruntime.default_root(environ)
    screen.line(screen.bold("bg-be-gone setup"))
    screen.line()
    gpu = system.detect()
    screen.line(f"Found: {gpu.label}")
    if gpu.vendor is gpusetup.Vendor.AMD and gpu.kfd is gpusetup.KfdAccess.DENIED:
        screen.line(
            "  ROCm can't open /dev/kfd: add yourself to the render group "
            "(sudo usermod -aG render $USER), log out and back in, then run this again."
        )
    screen.line()
    torch_wanted = Default.OFF if flags.torch is Pick.OFF else Default.ON
    items = build_items(system.offers(gpu, root, torch_wanted=torch_wanted), root, environ)
    _apply_flags(items, flags)
    with keyboard(screen) as read:
        if read is not None and not flags.yes:
            chosen = ask(screen, items, gpu, root, system, read, environ)
            if chosen is None:
                screen.line("Nothing was changed.")
                return 0
            items = chosen
        else:
            show_items(screen, items)
            screen.line()
            screen.line(
                "Starting with these choices (no terminal to ask in; --help lists the flags)."
            )
    wanted = Default.ON if _item(items, Choice.TORCH).pick is Pick.ON else Default.OFF
    offers = system.offers(gpu, root, torch_wanted=wanted)
    refused = _refused(items, flags)
    return run_items(screen, items, offers, gpu, system.context(root), environ, refused)


def run_items(
    screen: Screen,
    items: list[Item],
    offers: gpusetup.Offers,
    gpu: gpusetup.Gpu,
    ctx: gpusetup.Context,
    environ,
    refused: list[Item] | None = None,
) -> int:
    """Run each chosen item in order: 0 when all went well, 1 when one failed, 130 on a cancel.

    `refused` items, asked for by a flag and not available here, count as failed.
    """
    failed = []
    for item in items:
        if item.pick is Pick.OFF or item.why_not:
            continue
        screen.line()
        if item.choice is Choice.MENU:
            appimage = _appimage(environ)
            assert appimage
            try:
                desktop = install_menu_entry(appimage, environ)
            except OSError as err:
                failed.append(item)
                screen.line(f"{screen.fail_mark} Menu entry failed: {err}")
                continue
            screen.line(f"{screen.good(screen.ok_mark)} Menu entry: {desktop}")
            continue
        if item.choice is Choice.MODEL:
            engine = _model_engine(ctx.root)
            runner = Runner(screen, (Step.DOWNLOADING, Step.DONE))
            screen.line(
                screen.bold(f"{MODEL_NAME} ({'PyTorch' if engine is Component.TORCH else 'ONNX'})")
            )
            try:
                runner.run(lambda e=engine, r=runner: fetch_model(e, r.report, r.cancel), {})
            except gpusetup.CanceledError:
                screen.line("  Canceled. The first cutout downloads it instead.")
                return 130
            except (OSError, download.DownloadStalledError) as err:
                failed.append(item)
                screen.line(f"  {screen.fail_mark} Downloading failed: {err}")
                screen.line("    The first cutout will try again.")
                continue
            screen.line(
                f"  {screen.good(screen.ok_mark + ' Done:')} the first cutout works offline"
            )
            continue
        offer = offers.torch if item.choice is Choice.TORCH else offers.onnx
        status = run_offer(screen, offer, gpu, ctx, environ)
        if status == 130:
            return 130
        if status:
            failed.append(item)
    screen.line()
    for item in refused or []:
        screen.line(f"{screen.fail_mark} {item.title} isn't available: {item.why_not}")
    if failed:
        screen.line(
            f"Finished, but {len(failed)} step{'s' if len(failed) > 1 else ''} failed. "
            f"Retry: {retry_command(environ)}"
        )
    if failed or refused:
        return 1
    screen.line(screen.good(f"{screen.ok_mark} All set.") + " Open bg-be-gone from your app menu.")
    return 0


def run_offer(screen: Screen, offer: Offer, gpu, ctx: gpusetup.Context, environ) -> int:
    """Install one GPU runtime, drawing its steps: 0 done, 1 failed, 130 canceled."""
    assert offer.lock is not None
    steps = tuple(gpusetup.STEPS)
    runner = Runner(screen, steps)
    ctx.progress, ctx.cancel = runner.report, runner.cancel
    host = offer.lock.index_url.split("/")[2] if "//" in offer.lock.index_url else ""
    details = {step: text.format(host=host, log=ctx.log_path) for step, text in STEP_DETAIL.items()}
    screen.line(
        screen.bold(f"{offer.title}") + f"  {gpusetup.format_bytes(offer.download_bytes)}"
        f" · {f' {screen.arrow} '.join(s.value for s in steps)}"
    )
    try:
        done = runner.run(lambda: gpusetup.install(offer, gpu, ctx), details)
    except gpusetup.CanceledError:
        screen.line(f"  Canceled. Nothing changed. Retry: {retry_command(environ)}")
        return 130
    except SetupError as err:
        where = err.step.value if err.step else "Setup"
        screen.line(f"  {screen.fail_mark} {where} failed: {err}")
        screen.line("    Nothing changed: bg-be-gone runs as it did before.")
        screen.line(f"    Log: {ctx.log_path}")
        screen.line(f"    Retry: {retry_command(environ)}")
        return 1
    when = {
        gpusetup.Placed.IN_PLACE: "",
        # An update: the app may be running on the old one.
        gpusetup.Placed.WAITING: "; bg-be-gone uses it from its next start",
    }[done.placed]
    screen.line(
        f"  {screen.good(screen.ok_mark + ' Done:')} {gpusetup.NAMES[offer.component]} "
        f"runs on {done.device}{when}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
