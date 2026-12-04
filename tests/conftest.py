import sys
from pathlib import Path

import pytest

# The app's modules import each other by bare name (the worker runs as a script
# from src/bgbg), so the unit tests import them the same way.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "bgbg"))

from shard import Shard  # noqa: E402
from workerpipe import Worker  # noqa: E402


def pytest_addoption(parser):
    # CI splits the unit tests and the UI suite across runners (tests/shard.py).
    parser.addoption("--shard", metavar="K/N", help="run only shard K of N, e.g. 2/3")
    # tests/ui drives real windows, so it runs only when asked (AGENTS.md, "The UI suite").
    group = parser.getgroup("ui", "the UI suite in tests/ui")
    group.addoption("--ui", action="store_true", help="run the UI suite")
    group.addoption("--ui-worker-python", help="the worker's Python, for the UI suite")
    group.addoption("--ui-models", help="a models folder to link into each instance")
    group.addoption(
        "--ui-scratch",
        help="where instances keep their folders (default: a "
        "temp folder); on the models' drive, to link them",
    )


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    # Last, so the shard splits the tests in the order and the set every other
    # hook leaves: each runner must deal out the same list.
    text = config.getoption("--shard")
    if text is None:
        return
    shard = Shard.parse(text)
    kept, others = [], []
    for position, item in enumerate(items):
        (kept if shard.takes(position) else others).append(item)
    config.hook.pytest_deselected(items=others)
    items[:] = kept


def pytest_configure(config):
    config.addinivalue_line("markers", "ui: drives the real window (run with --ui)")
    config.addinivalue_line(
        "markers", "vitmatte: a UI test that refines with ViTMatte, so its worker needs PyTorch"
    )


# Where the app keeps its settings, logs, downloaded models and install
# records: %LOCALAPPDATA% on Windows, the XDG folders elsewhere.
_APP_FOLDERS = ("LOCALAPPDATA", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME")


@pytest.fixture(autouse=True)
def _scratch_app_folders(tmp_path, monkeypatch):
    """Point the app's folders at the test's own, for it and the workers it starts.

    Otherwise a test reads this machine's real settings (an Engine choice
    turns into a start-up notice) and can write into an installed app's
    folders. A test that sets one of these itself still wins.
    """
    for name in _APP_FOLDERS:
        monkeypatch.setenv(name, str(tmp_path / "app-folders" / name.lower()))


@pytest.fixture
def worker(tmp_path):
    w = Worker(tmp_path / "worker.log")
    yield w
    w.close()


@pytest.fixture
def start_worker(tmp_path):
    """Start workers with a given environment; every one is shut down after the test."""
    started = []

    def start(env, command=None):
        w = Worker(tmp_path / f"worker-{len(started)}.log", env=env, command=command)
        started.append(w)
        return w

    yield start
    for w in started:
        w.close()
