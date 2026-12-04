"""tools/uidrive.py without a window: drag paths, frame analysis, the real-input
lock, and letting go of held keys and buttons when a step fails."""

from __future__ import annotations

import json
import shutil
import sys
import threading
from pathlib import Path

import pytest

import rawpng

if sys.platform != "win32":
    pytest.skip("uidrive drives Windows", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import uidrive  # noqa: E402

TESTDATA = Path(__file__).parent / "testdata"


def solid(width, height, rgb):
    return rawpng.Image(width, height, rawpng.Layout.RGB, bytes(rgb) * (width * height))


# ---------- input paths ----------


def test_a_drag_path_is_one_point_a_frame_and_ends_on_its_last_point():
    points = list(uidrive._along([(0.0, 0.0), (100.0, 0.0), (100.0, 50.0)], ms=150))

    assert len(points) == round(150 / uidrive.FRAME_MS)
    assert points[-1] == pytest.approx((100.0, 50.0))
    xs = [x for x, _y in points]
    assert xs == sorted(xs)


# ---------- frame analysis ----------


def recording(tmp_path, changes_at, input_at_us):
    """A recording of 6 frames 16 ms apart, the region changing from frame ``changes_at``."""
    folder = tmp_path / "rec"
    (folder / "frames").mkdir(parents=True)
    frames = []
    for i in range(6):
        image = solid(8, 8, (200, 0, 0) if i >= changes_at else (0, 0, 200))
        rawpng.write(folder / "frames" / f"{i:06d}.png", image)
        t = 1_000_000 + i * 16_000
        frames.append(
            {
                "index": i,
                "counter": i,
                "frame_us": t,
                "painted_us": t + 2_000,
                "file": f"frames/{i:06d}.png",
                "capture_us": 1_000,
            }
        )
    meta = {
        "frames": frames,
        "started_us": 1_000_000,
        "stopped_us": 1_100_000,
        "refresh_interval_us": 16_667,
        "renderer": "CairoRenderer",
        "shrink": 1.0,
        "origin_client": [0, 0],
        "inputs": [
            {
                "index": 0,
                "t_us": input_at_us,
                "label": "click",
                "event": {"kind": "down"},
                "client": [2, 2],
                "region": [0, 0, 8, 8],
            }
        ],
    }
    (folder / "recording.json").write_text(json.dumps(meta), encoding="utf-8")
    return folder


def test_input_to_paint_is_the_first_frame_whose_region_changed(tmp_path):
    folder = recording(tmp_path, changes_at=3, input_at_us=1_020_000)

    report = uidrive.analyze(folder)

    (entry,) = report["input_to_paint"]
    # Frame 3 painted at 1_000_000 + 48_000 + 2_000; the input came at 1_020_000.
    assert entry["frame"] == 3
    assert entry["latency_ms"] == 30.0
    assert (folder / "contact.png").exists()


def test_frame_gaps_count_without_the_capture_that_delayed_them(tmp_path):
    folder = recording(tmp_path, changes_at=1, input_at_us=1_000_000)

    report = uidrive.analyze(folder)

    assert report["summary"]["gaps"] == {"ok": 5, "late": 0, "janky": 0, "rest": 0}


def test_diff_names_the_changed_pixels(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    rawpng.write(a / "001-step.png", solid(4, 4, (10, 10, 10)))
    changed = bytearray(solid(4, 4, (10, 10, 10)).pixels)
    changed[3 * (4 * 2 + 1) : 3 * (4 * 2 + 1) + 3] = b"\xff\xff\xff"  # the pixel at (1, 2)
    rawpng.write(b / "001-step.png", rawpng.Image(4, 4, rawpng.Layout.RGB, bytes(changed)))

    (entry,) = uidrive.diff(a, b, tmp_path / "out")

    assert entry["changed_pixels"] == 1
    assert entry["box"] == [1, 2, 1, 2]


# ---------- real input ----------


class FakeClient:
    port = 0

    def request(self, op, failure=None, **params):
        if op == "hello":
            return {
                "ok": True,
                "pid": 1,
                "hwnd": 0,
                "instance": "test",
                "scale": 1.0,
                "origin": [0, 0],
            }
        if op == "clock":
            return {"ok": True, "clock_us": 0}
        if op == "region":
            return {"ok": True, "region": None}
        return {"ok": True}

    trace: list = []


class UnlaidClient(FakeClient):
    """A window whose page shows but isn't laid out yet: its widgets have no size.

    The client rectangle is the one Batch's Blur toggle reported in a failed UI run.
    """

    def __init__(self):
        self.ops: list[str] = []

    def request(self, op, failure=None, **params):
        self.ops.append(op)
        if op == "find":
            return {"ok": True, "widgets": [{"label": "Blur", "client": [429, 71, 16, 0]}]}
        return super().request(op, failure, **params)


def test_a_click_on_a_widget_with_no_size_fails_instead_of_aiming_at_a_guess(tmp_path):
    client = UnlaidClient()
    session = uidrive.Session(client, tmp_path)

    with pytest.raises(uidrive.UidriveError, match="has no size yet"):
        session.click({"widget": {"text": "Blur"}})
    session.close()

    assert "input" not in client.ops, "nothing was posted to the window"


@pytest.fixture
def lock_name(monkeypatch):
    monkeypatch.setattr(uidrive.RealInput, "MUTEX", f"Local\\bgbg-uidrive-test-{id(object())}")


def test_a_second_real_session_waits_for_the_first_then_gives_up(lock_name):
    first = uidrive.RealInput(FakeClient(), 1, 0, lock_timeout_s=1)
    outcome = []

    def second():
        try:
            uidrive.RealInput(FakeClient(), 1, 0, lock_timeout_s=0.2)
            outcome.append("got it")
        except uidrive.UidriveError as e:
            outcome.append(str(e))

    # The mutex is per thread: the same thread would simply take it again.
    thread = threading.Thread(target=second)
    thread.start()
    thread.join()
    first.close()

    assert "another real-input session" in outcome[0]


def test_a_failing_step_still_lets_go_of_the_button_and_ctrl(lock_name, monkeypatch, tmp_path):
    sent = []
    monkeypatch.setattr(uidrive.RealInput, "_check", lambda self: None)
    monkeypatch.setattr(uidrive.RealInput, "_send", lambda self, *inputs: sent.extend(inputs))
    session = uidrive.Session(FakeClient(), tmp_path, uidrive.InputWay.REAL, lock_timeout_s=1)
    events = [
        {"kind": "mods", "held": ["ctrl"]},
        {"kind": "down", "button": "left", "at": [5, 5]},
        {"kind": "text", "text": "posted input only"},
    ]

    with pytest.raises(uidrive.UidriveError, match="posted-input only"):
        session.input(events)
    session.close()

    button, key = sent[-2:]
    assert button.type == uidrive.W.INPUT_MOUSE
    assert button.u.mi.dwFlags == uidrive.W.MOUSEEVENTF_LEFTUP
    assert key.type == uidrive.W.INPUT_KEYBOARD
    assert (key.u.ki.wVk, key.u.ki.dwFlags) == (uidrive._MOD_VK["ctrl"], uidrive.W.KEYEVENTF_KEYUP)


# ---------- the worker's GPU ----------


class Clock:
    """The watch's clock, moved by hand; its sleep moves it too."""

    def __init__(self):
        self.now = 0.0

    def sleep(self, seconds):
        self.now += seconds


def log_watch(tmp_path, clock, sleep=None):
    instance = uidrive.Instance(0, 0, "test", tmp_path, None, tmp_path / "app.out")
    watch = uidrive.WorkerLogWatch(instance, clock=lambda: clock.now, sleep=sleep or clock.sleep)
    watch.log.parent.mkdir(parents=True)
    return watch


def test_a_gpu_kernel_error_the_worker_never_recovers_from_stops_the_session_once(tmp_path):
    clock = Clock()
    watch = log_watch(tmp_path, clock)
    watch.check()  # no log yet: nothing to say

    shutil.copy(TESTDATA / "uidrive" / "worker-gpu-error.txt", watch.log)
    watch.check()  # the worker may still move to the CPU
    clock.now = uidrive.GPU_RECOVERY_S
    with pytest.raises(uidrive.GpuError, match="kernel image is invalid"):
        watch.check()
    with open(watch.log, "a", encoding="utf-8") as log:
        log.write("worker INFO: a later, healthy line\n")

    watch.check()  # the error was reported once; only new lines count after it


@pytest.mark.parametrize(
    "fixture",
    [
        # A fault, then the line that a fresh GPU session ran it: the fault passed.
        pytest.param("worker-gpu-retried.txt", id="fresh-gpu-session"),
        # A fault, its retry's fault, then the notice that Segment runs on the CPU.
        pytest.param("worker-gpu-recovered.txt", id="moved-to-cpu"),
    ],
)
def test_a_gpu_kernel_error_the_worker_recovers_from_lets_the_session_go_on(tmp_path, fixture):
    clock = Clock()
    watch = log_watch(tmp_path, clock)
    shutil.copy(TESTDATA / "uidrive" / fixture, watch.log)
    watch.check()
    clock.now = 10 * uidrive.GPU_RECOVERY_S
    watch.settle()  # recovered: nothing to wait for, nothing to raise


def test_the_sessions_end_waits_for_a_recovery_and_stops_without_one(tmp_path):
    """A fault just before the last step: settle waits out the time the worker has."""
    clock = Clock()
    watch = log_watch(tmp_path, clock)
    shutil.copy(TESTDATA / "uidrive" / "worker-gpu-error.txt", watch.log)
    with pytest.raises(uidrive.GpuError, match="kernel image is invalid"):
        watch.settle()
    assert clock.now >= uidrive.GPU_RECOVERY_S, "it waited for the recovery first"


def test_the_sessions_end_goes_on_once_a_late_recovery_is_logged(tmp_path):
    clock = Clock()
    recovered = (TESTDATA / "uidrive" / "worker-gpu-recovered.txt").read_text(encoding="utf-8")

    def sleep_then_recover(seconds):
        clock.sleep(seconds)
        with open(watch.log, "a", encoding="utf-8") as log:
            log.write(recovered.splitlines()[-1] + "\n")

    watch = log_watch(tmp_path, clock, sleep=sleep_then_recover)
    shutil.copy(TESTDATA / "uidrive" / "worker-gpu-error.txt", watch.log)
    watch.settle()  # no GpuError: the notice came while it waited
    assert clock.now < uidrive.GPU_RECOVERY_S, "it stopped waiting at the notice"


def times_only_session(root, name):
    """A session with one recording made with capture=times: frame times, no pictures."""
    folder = root / name / "001-drag"
    (folder / "frames").mkdir(parents=True)
    frames = [
        {
            "index": i,
            "counter": i,
            "frame_us": 1_000_000 + i * 16_000,
            "painted_us": 1_002_000 + i * 16_000,
        }
        for i in range(6)
    ]
    meta = {
        "frames": frames,
        "started_us": 1_000_000,
        "stopped_us": 1_100_000,
        "refresh_interval_us": 16_667,
        "renderer": "CairoRenderer",
        "shrink": 0.5,
        "origin_client": [0, 0],
        "inputs": [],
    }
    (folder / "recording.json").write_text(json.dumps(meta), encoding="utf-8")
    return root / name


def test_compare_sets_times_only_recordings_side_by_side_by_their_numbers(tmp_path):
    before = times_only_session(tmp_path, "before")
    after = times_only_session(tmp_path, "after")

    (entry,) = uidrive.compare(before, after, tmp_path / "compare")

    assert entry["stats"]["before"]["frames"] == entry["stats"]["after"]["frames"] == 6
    assert "capture=times" in entry["video"], "no pictures, so no video: said, not crashed"


# ---------- the stand-in GitHub ----------


def stand_in_answer(config: uidrive.LaunchConfig, tmp_path: Path) -> str:
    """What the update check of an instance launched with ``config`` hears, as a URL."""
    import updates

    stand_in = uidrive._stand_in(config)
    try:
        env = uidrive._environment(config, tmp_path, "test.app", stand_in.origin)
        endpoints = updates.Endpoints.from_environ(env)
        try:
            return updates.fetch_latest(endpoints).tag
        except updates.CheckFailedError as err:
            assert err.url.startswith(stand_in.origin), "the check asked the stand-in"
            return err.reason
    finally:
        stand_in.close()


def test_a_driven_instance_asks_its_stand_in_github_which_has_no_release_by_default(tmp_path):
    config = uidrive.LaunchConfig(uidrive.REPO, Path(sys.executable), Path(sys.executable))
    # GitHub answers a repo with no release yet the same way.
    assert stand_in_answer(config, tmp_path) == "HTTP 404", "no driven instance reaches GitHub"


def test_a_driven_instance_s_stand_in_names_the_release_asked_for(tmp_path):
    config = uidrive.LaunchConfig(
        uidrive.REPO, Path(sys.executable), Path(sys.executable), release="v9.8.7"
    )
    assert stand_in_answer(config, tmp_path) == "v9.8.7"
