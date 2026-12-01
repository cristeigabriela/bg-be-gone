"""The window around the pages, driven in the real window."""

from __future__ import annotations

import json

import pytest
import uidrive
from drive import Page


def sidebar_width(app) -> float:
    """The settings sidebar's width as the window lays it out, in logical pixels."""
    return app.widget(type="ScrolledWindow", **{"class": "sidebar-pane"})["logical"][2]


@pytest.mark.parametrize(
    "size",
    [
        (1460, 845),  # her usual window
        (1920, 1032),  # maximized on her screen
    ],
    ids=["1460x845", "1920x1032"],
)
def test_the_settings_sidebar_keeps_one_width_on_every_tab(app, size):
    window = app(size=size)
    # Before the worker is ready: Single's rows change once it reports, which moved
    # a width measured from them by 5 px.
    window.session.goto(Page.SEGMENT.value)
    widths = {"segment, early": sidebar_width(window)}
    window.settle()
    for page in (Page.SINGLE, Page.BATCH, Page.SEGMENT):
        window.switch_to(page)
        window.on_page(page)
        widths[page.value] = sidebar_width(window)
    assert len(set(widths.values())) == 1, f"the sidebar moves between tabs: {widths}"


def test_a_chosen_color_scheme_shows_and_comes_back_next_launch(app):
    window = app()
    assert window.state()["style"]["scheme"] == "default", "a first launch follows the system"
    # What the Light circle at the top of the main menu does: posted clicks can't
    # reach a popover, which is a surface of its own.
    window.session.action("win.color-scheme", args="light", type="s")
    assert window.state()["style"] == {"scheme": "force-light", "dark": False}
    uidrive.stop(window.instance)  # quits as the close button does: the choice is saved
    saved = window.instance.scratch / "localappdata" / "bg-be-gone" / "config" / "settings.json"
    remembered = json.loads(saved.read_text(encoding="utf-8"))
    assert remembered["color_scheme"] == "light", "the choice is in settings.json"

    again = app(settings=remembered)
    assert again.state()["style"] == {"scheme": "force-light", "dark": False}, (
        "the next launch opens light again"
    )
