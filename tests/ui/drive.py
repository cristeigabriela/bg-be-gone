"""The UI suite's view of one driven instance: tools/uidrive.py's Session, plus
the places and readings the tests share.

Places are pixels of tests/testdata/ui-shapes.png on Segment's Source canvas.
"""
from __future__ import annotations

import enum
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

if sys.platform != "win32":
    # Before uidrive, which needs Windows to import: CI's Linux job collects tests/ui.
    pytest.skip("the UI driver is Windows only", allow_module_level=True)

import uidrive  # noqa: E402

TESTDATA = Path(__file__).resolve().parents[1] / "testdata"
SHAPES = TESTDATA / "ui-shapes.png"
SUBJECT = TESTDATA / "subject.png"
SIZE = (1460, 845)
LOAD_TIMEOUT_MS = 180_000      # a first find loads the model: slow on a CPU
STEP_TIMEOUT_MS = 60_000

# The shapes in ui-shapes.png (tests/testdata/make_ui_fixtures.py): a pixel inside
# each, and a box around the blue block, in image pixels.
RED = [135, 145]
BLUE = [335, 135]
YELLOW = [330, 285]
PURPLE = [150, 305]
GREEN = [505, 250]
BLUE_BOX = [[245, 65], [425, 205]]
BACKGROUND = [560, 40]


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

    @classmethod
    def start(cls, worker_python: Path, models: str | None, scratch: Path, session: Path,
              size: tuple[int, int], settings: dict[str, Any]) -> App:
        if scratch.exists():
            shutil.rmtree(scratch)
        config = uidrive.LaunchConfig(
            tree=uidrive.REPO, python=Path(sys.executable), worker_python=worker_python,
            size=size, models=Path(models) if models else None, scratch=scratch,
            settings=settings)
        instance = uidrive.launch(config)
        client = uidrive.Client(instance.port)
        return cls(instance, client, uidrive.Session(client, session),
                   uidrive.WorkerLogWatch(instance))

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

    def wait_for(self, reading: Any, timeout_s: float = 30.0) -> Any:
        """Poll ``reading()`` until it's truthy; return it. The app's state has no events."""
        deadline = time.monotonic() + timeout_s
        while True:
            value = reading()
            if value:
                return value
            assert time.monotonic() < deadline, f"{reading.__name__} didn't come in {timeout_s} s"
            time.sleep(0.05)   # polling another process's state, with a deadline

    # ----- acting -----
    def open_on(self, page: Page, image: Path = SHAPES) -> None:
        self.session.goto(page.value)
        self.session.open(image)
        self.session.idle(timeout_ms=STEP_TIMEOUT_MS)

    def switch_to(self, page: Page) -> None:
        """Click the page's tab, as a person does."""
        self.session.click({"widget": {"type": "AdwViewSwitcherButton",
                                       "text": page.value.capitalize()}})

    def draft_at(self, pixel: list[int]) -> None:
        """A click on nothing: it opens a new object's draft, which finds nothing yet."""
        self.session.click({"image": pixel})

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

    def settle(self, timeout_ms: int = LOAD_TIMEOUT_MS) -> None:
        """Wait for idle; a GPU failure in the worker's log fails the test here."""
        self.session.idle(timeout_ms=timeout_ms)
        self.watch.check(self.client)
