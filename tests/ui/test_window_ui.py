"""The window around the pages, driven in the real window."""

from __future__ import annotations

import pytest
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
