"""The UI suite's instances: each test starts bg-be-gone of its own and drives it.

Skipped unless pytest runs with ``--ui`` and ``--ui-worker-python``, on Windows,
under a Python with GTK 4 (AGENTS.md, "The UI suite").
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

# How long the worker's Python may take to say whether ViTMatte runs: an import or two.
VITMATTE_CHECK_TIMEOUT_S = 60
# The worker's own answer (torch_vitmatte.unavailable), printed; empty when it runs.
_VITMATTE_CHECK = "from engines import torch_vitmatte; print(torch_vitmatte.unavailable() or '')"

# The test body's report, for the app fixture to tell a failed test at teardown.
_CALL_REPORT = pytest.StashKey[pytest.TestReport]()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    if report.when == "call":
        item.stash[_CALL_REPORT] = report
    return report


def pytest_collection_modifyitems(config, items):
    here = Path(__file__).parent
    reason = _why_not(config)
    vitmatte: str | None = None
    for item in items:
        if here in Path(item.fspath).parents:
            item.add_marker(pytest.mark.ui)
            if reason:
                item.add_marker(pytest.mark.skip(reason=reason))
            elif item.get_closest_marker("vitmatte"):
                if vitmatte is None:
                    vitmatte = _why_no_vitmatte(config)
                if vitmatte:
                    item.add_marker(pytest.mark.skip(reason=vitmatte))


def _why_not(config) -> str | None:
    if not config.getoption("--ui"):
        return "the UI suite runs with --ui"
    if sys.platform != "win32":
        return "the UI driver is Windows only"
    if not config.getoption("--ui-worker-python"):
        return "the UI suite needs --ui-worker-python"
    try:
        import gi

        gi.require_version("Gtk", "4.0")
        from gi.repository import Gtk  # noqa: F401
    except (ImportError, ValueError):
        return "the UI suite runs under a Python with GTK 4 (PyGObject)"
    return None


def _why_no_vitmatte(config) -> str:
    """Why the UI worker can't refine with ViTMatte, as the worker itself judges it at
    its hello (no PyTorch, or PyTorch switched off); empty when it can."""
    reply = subprocess.run(
        [config.getoption("--ui-worker-python"), "-c", _VITMATTE_CHECK],
        cwd=REPO / "src" / "bgbg",
        capture_output=True,
        text=True,
        timeout=VITMATTE_CHECK_TIMEOUT_S,
        check=True,
    )
    unavailable = reply.stdout.strip()
    return f"ViTMatte can't run in the UI worker: {unavailable}" if unavailable else ""


@pytest.fixture
def app(request, tmp_path):
    """Start an instance: ``app(size=(w, h), settings={...}, env={...})`` -> a drive.App.

    ``release="v1.5.0"`` makes its stand-in GitHub name that as the latest
    release (none by default), with ``release_notes`` as its metainfo file.
    ``release_assets``, ``release_raw`` and ``release_pace`` are uidrive's
    ``--release-*`` options: the release's downloads, its repository files, and
    how fast it sends them.

    Each runs on a hidden desktop with posted input and Cairo drawing, and is
    closed after the test. Its session folder (screenshots, state dumps) is in
    the test's tmp_path, kept for a look when the test fails; a failed test
    adds a screenshot and a state dump of where it stopped (``NNN-failed``).
    """
    import drive

    config = request.config
    started: list[drive.App] = []
    scratch = Path(config.getoption("--ui-scratch") or tmp_path / "instances")

    def start(
        size: tuple[int, int] = drive.SIZE,
        settings: dict | None = None,
        env: dict[str, str] | None = None,
        release: str | None = None,
        release_notes: Path | None = None,
        release_assets: Path | None = None,
        release_raw: Path | None = None,
        release_pace: drive.uidrive.Pace = drive.uidrive.Pace.WHOLE,
    ) -> drive.App:
        name = f"{request.node.name[:40]}-{len(started)}"
        instance = drive.App.start(
            worker_python=Path(config.getoption("--ui-worker-python")),
            models=config.getoption("--ui-models"),
            scratch=scratch / name,
            session=tmp_path / name,
            size=size,
            settings=settings or {},
            env=env or {},
            release=release,
            release_notes=release_notes,
            release_assets=release_assets,
            release_raw=release_raw,
            release_pace=release_pace,
        )
        started.append(instance)
        return instance

    yield start
    report = request.node.stash.get(_CALL_REPORT, None)
    failed = report is not None and report.failed
    for instance in started:
        try:
            if failed:
                instance.save_last_look()
        finally:
            instance.close()
