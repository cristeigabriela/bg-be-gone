"""The UI suite's view of one driven instance: tools/uidrive.py's Session, plus
the places and readings the tests share.

Places are pixels of tests/testdata/ui-shapes.png on Segment's Source canvas.
"""

from __future__ import annotations

import enum
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

if sys.platform != "win32":
    # Before uidrive, which needs Windows to import: CI's Linux job collects tests/ui.
    pytest.skip("the UI driver is Windows only", allow_module_level=True)

import modelinfo  # noqa: E402
import uidrive  # noqa: E402

TESTDATA = Path(__file__).resolve().parents[1] / "testdata"
SHAPES = TESTDATA / "ui-shapes.png"
SUBJECT = TESTDATA / "subject.png"
# A real photo with hair and a sweater, 2935x1957 (NOTICE: "Test photo").
HAIR = TESTDATA / "hair-woman.jpg"
SIZE = (1460, 845)
LOAD_TIMEOUT_MS = 180_000  # a find, once the model is loaded, on a busy CPU
# Loading Segment's model: seconds for a CPU worker's MobileSAM, but minutes for a
# GPU's first load (MIOpen tunes its kernels for SAM 2.1 Large on ROCm).
MODEL_TIMEOUT_S = 900.0
STEP_TIMEOUT_MS = 60_000
QUIET_MS = 300  # no frame painted for this long: an animation is over

# The shapes in ui-shapes.png (tests/testdata/make_ui_fixtures.py): a pixel inside
# each, and a box around the blue block, in image pixels.
RED = [135, 145]
BLUE = [335, 135]
YELLOW = [330, 285]
PURPLE = [150, 305]
GREEN = [505, 250]
BLUE_BOX = [[245, 65], [425, 205]]
BACKGROUND = [560, 40]


# The canvas class's GType name, as the server reports a press's widget.
_CANVAS = "SegmentCanvas"


class Page(enum.Enum):
    SINGLE = "single"
    BATCH = "batch"
    SEGMENT = "segment"


@dataclass
class App:
    """One instance this test started, and its driven session."""

    instance: uidrive.Instance
    client: uidrive.Client
    session: uidrive.Session
    watch: uidrive.WorkerLogWatch
    # When goto() or switch_to() last changed the page, on the app's clock.
    _switched_us: int | None = field(default=None, init=False)

    @classmethod
    def start(
        cls,
        worker_python: Path,
        models: str | None,
        scratch: Path,
        session: Path,
        size: tuple[int, int],
        settings: dict[str, Any],
        env: dict[str, str],
        release: str | None = None,
        release_notes: Path | None = None,
        release_assets: Path | None = None,
        release_raw: Path | None = None,
        release_pace: uidrive.Pace = uidrive.Pace.WHOLE,
    ) -> App:
        model = settings.get("model")
        # The window ignores a model its picker doesn't offer and runs its first one,
        # BiRefNet General: a 1 GB download, and 8-13 GB of RAM on a CPU worker.
        assert model is None or model in modelinfo.PICKER_MODELS, (
            f"the window doesn't offer {model!r}: pick one of modelinfo.PICKER_MODELS"
        )
        if scratch.exists():
            shutil.rmtree(scratch)
        config = uidrive.LaunchConfig(
            tree=uidrive.REPO,
            python=Path(sys.executable),
            worker_python=worker_python,
            size=size,
            models=Path(models) if models else None,
            scratch=scratch,
            settings=settings,
            env=env,
            release=release,
            release_notes=release_notes,
            release_assets=release_assets,
            release_raw=release_raw,
            release_pace=release_pace,
        )
        instance = uidrive.launch(config)
        client = uidrive.Client(instance.port)
        return cls(
            instance, client, uidrive.Session(client, session), uidrive.WorkerLogWatch(instance)
        )

    def save_last_look(self) -> None:
        """Save a screenshot and a state dump of the window as a failed test left it."""
        try:
            self.session.screenshot("failed")
            self.session.state("failed")
        except (OSError, uidrive.UidriveError) as e:
            # The app may have died, and that is the failure's own story: the
            # session's earlier files and app.out still hold it.
            print(f"no last look at {self.session.folder}: {e}", file=sys.stderr)

    def close(self) -> None:
        try:
            self.session.close()
            self.client.close()
        finally:
            uidrive.stop(self.instance)

    # ----- readings -----
    def state(self) -> dict[str, Any]:
        return self.client.request("state")["state"]

    def segment(self) -> dict[str, Any]:
        return self.state()["segment"]

    def rows(self) -> list[str]:
        return [row["name"] for row in self.segment().get("rows", [])]

    def slots(self) -> list[str]:
        return [slot["status"] for slot in self.segment().get("slots", [])]

    def widget(self, **selector: Any) -> dict[str, Any]:
        """The one widget on screen that ``selector`` names."""
        found = self.session.find(selector)
        assert found, f"no widget on screen matches {selector}"
        return found[0]

    def wait_for(self, reading: Any, timeout_s: float = 30.0, what: str = "") -> Any:
        """Poll ``reading()`` until it's truthy; return it. The app's state has no
        events. Fails saying ``what`` was awaited when it doesn't come in time."""
        deadline = time.monotonic() + timeout_s
        while True:
            value = reading()
            if value:
                return value
            waited = f"{what or reading.__name__}: not within {timeout_s:.0f} s"
            assert time.monotonic() < deadline, waited
            time.sleep(0.05)  # polling another process's state, with a deadline

    # ----- acting -----
    def open_on(self, page: Page, image: Path = SHAPES) -> None:
        self.session.goto(page.value)
        self.session.open(image)
        # Idle includes the worker getting ready, which a busy machine slows.
        self.session.idle(timeout_ms=LOAD_TIMEOUT_MS)

    def goto(self, page: Page) -> None:
        """Show ``page`` without input; on_page() waits until it is laid out."""
        self._switched_us = self.session.goto(page.value)["clock_us"]

    def switch_to(self, page: Page) -> None:
        """Click the page's tab, as a person does; on_page() waits until it is laid out."""
        self.session.click(
            {"widget": {"type": "AdwViewSwitcherButton", "text": page.value.capitalize()}}
        )
        seen = self.session.seen
        assert seen, f"the click on the {page.value} tab reached no widget"
        # The tab switches the page while GTK handles the click, before any frame.
        self._switched_us = max(event["t_us"] for event in seen)

    def draft_at(self, pixel: list[int]) -> None:
        """A click on nothing: it opens a new object's draft, which finds nothing yet."""
        self.session.click({"image": pixel})
        self.landed_on_canvas(f"a click at image pixel {pixel}")

    def keep(self) -> None:
        """Enter: the draft's find goes out, as one Undo step."""
        self.session.key("Return")

    def find_at(self, pixel: list[int]) -> None:
        """A click on nothing, then Keep: the find goes out."""
        self.draft_at(pixel)
        self.keep()

    def draft(self) -> dict[str, Any] | None:
        """The new object waiting for Keep: its prompts, box and outline; None for none."""
        return self.segment().get("find_draft")

    def drag_box(self, corners: list[list[int]], ms: int = 400) -> None:
        """Drag a box between two pixels of the photo on Segment's Source canvas."""
        self.session.drag([{"image": corners[0]}, {"image": corners[1]}], ms=ms)
        self.landed_on_canvas(f"a drag from image pixel {corners[0]}")

    def landed_on_canvas(self, what: str) -> None:
        """Fail, saying where, when the last input's presses didn't reach the canvas.

        Something drawn over the canvas takes them instead; at 1460x845 that
        was the Objects list, shown as an overlay with a dim over Source.
        """
        presses = [e for e in self.session.seen if e["type"] == "button-press"]
        landed = [e.get("widget") or "nothing" for e in presses]
        assert presses, f"{what} reached no widget: GTK saw no press"
        assert all(_CANVAS in name for name in landed), (
            f"{what} landed on {', '.join(landed)}, not Segment's canvas: something "
            "covers the canvas there (the Objects list as an overlay, at this size?)"
        )

    def wait_model(self) -> None:
        """Wait while Segment's model loads for the open image, if it does."""

        def ready() -> bool:
            reply = self.client.request("state")
            loading = "Segment's model is loading" in reply["busy"]
            return reply["state"].get("seg_model_ready") or not loading

        self.wait_for(ready, MODEL_TIMEOUT_S, "Segment's model loading")

    def wait_rows(self, count: int, timeout_s: float = LOAD_TIMEOUT_MS / 1000) -> list[str]:
        """Wait until the Objects list holds ``count`` objects; return their names.

        Waits on the list itself: a find's reply reaches it after its crops are
        read off the GTK thread, so being idle alone doesn't say it's there.
        """
        self.wait_model()

        def counted() -> tuple[list[str]] | None:
            self.watch.check(self.client)
            rows = self.rows()
            return (rows,) if len(rows) == count else None  # a tuple: true for no rows too

        return self.wait_for(counted, timeout_s, f"the Objects list holding {count}")[0]

    def quiet(self, timeout_s: float = 30.0) -> None:
        """Wait until nothing has painted for a moment: a bar's crossfade is over, so
        a click lands on what it shows. Unlike idle, a worker at work doesn't count."""
        self.wait_for(
            lambda: self.client.request("state")["quiet_ms"] >= QUIET_MS,
            timeout_s,
            "the window to stop animating",
        )

    def on_page(self, page: Page, timeout_s: float = 30.0) -> None:
        """Wait until ``page`` shows, a frame has painted since goto() or switch_to()
        showed it, and nothing has painted for a moment: the tab change's crossfade
        is over. Unlike idle, a worker still starting doesn't count.

        Quiet alone isn't enough: a window quiet before the change reads quiet
        right after it, before the frame that lays the page out. Its widgets
        then have no size yet, and a click aims at a guess.
        """
        switched = self._switched_us
        assert switched is not None, "on_page() waits after goto() or switch_to()"

        def there() -> bool:
            reply = self.client.request("state")
            return (
                reply["state"]["page"] == page.value
                and reply["frame_us"] > switched
                and reply["quiet_ms"] >= QUIET_MS
            )

        self.wait_for(there, timeout_s, f"{page.value} shown and laid out, its tab change over")

    def settle(self, timeout_ms: int = LOAD_TIMEOUT_MS) -> None:
        """Wait for idle; a GPU failure in the worker's log fails the test here."""
        self.session.idle(timeout_ms=timeout_ms)
        self.watch.check(self.client)
