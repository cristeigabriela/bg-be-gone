"""A newer release, found at launch: the marker, the banner and its dialog, driven for real.

Each instance's update check asks its own stand-in GitHub (tools/uidrive.py),
here one whose latest release is a version past the code's.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import releasenotes
import updates

# updatepanel draws with GTK: the CPU job, which collects tests/ui too, has none.
pytest.importorskip("gi")
import updatepanel  # noqa: E402

METAINFO = (
    Path(__file__).resolve().parents[2] / "data" / "io.github.cristeigabriela.BgBeGone.metainfo.xml"
)
# The newest entry is the code's own version; the stand-in release is the next minor one.
_CODE = updates.Version.parse(releasenotes.parse(METAINFO.read_bytes())[0].version)
NEWER = updates.Version(_CODE.major, _CODE.minor + 1, 0)
# A release install, as Setup's launcher says, though it runs from this checkout.
RELEASE_INSTALL = {updates.KIND_ENV: updates.InstallKind.WINDOWS_RELEASE.value}
CHECK_TIMEOUT_S = 60.0


def update_banner(app) -> dict[str, Any] | None:
    """The update banner, shown or not."""
    found = app.session.find(
        {"type": "AdwBanner", "text": f"bg-be-gone {NEWER} is available", "visible": "any"}
    )
    return found[0] if found else None


def marker(app) -> dict[str, Any] | None:
    """The arrow badge on the main menu's corner, on screen; the menu keeps its own icon."""
    menu = app.session.find({"type": "GtkMenuButton", "icon_name": updatepanel.MENU_ICON})
    found = app.session.find({"type": "GtkImage", "class": updatepanel.BADGE_CLASS})
    return found[0] if found and menu else None


def test_a_newer_release_raises_the_banner_whose_dialog_can_silence_it(app):
    window = app(env=RELEASE_INSTALL, release=f"v{NEWER}")
    window.wait_for(lambda: marker(window), CHECK_TIMEOUT_S, "the menu icon marking the update")
    window.wait_for(
        lambda: (update_banner(window) or {}).get("revealed"), CHECK_TIMEOUT_S, "the update banner"
    )
    window.quiet()
    window.session.screenshot("banner")

    window.session.click({"widget": {"type": "GtkButton", "text": "See What's New"}})
    window.wait_for(
        lambda: window.session.find({"type": "AdwAlertDialog"}), 30.0, "the update dialog"
    )
    window.quiet()
    window.session.screenshot("dialog")

    window.session.click({"widget": {"text": "Remind Me in 3 Days"}})
    window.wait_for(
        lambda: not (update_banner(window) or {}).get("revealed"), 30.0, "the banner hiding"
    )
    assert marker(window), "the marker is never silenced"


def test_a_source_install_shows_the_marker_only(app):
    window = app(release=f"v{NEWER}")  # run from a checkout, as the suite does
    window.wait_for(lambda: marker(window), CHECK_TIMEOUT_S, "the menu icon marking the update")
    window.quiet()
    banner = update_banner(window)
    assert banner is not None and not banner.get("revealed"), (
        "a checkout doesn't update itself, so no banner offers it"
    )
