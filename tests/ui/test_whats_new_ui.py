"""The first launch after an update: "What's new", its toast, and the banner after it, driven.

Each instance runs from this checkout as a Windows release would: a stand-in
bundle folder holds the versions.json Setup wrote (with ``updated_from``) and
the metainfo the release ships. The instance's own LOCALAPPDATA holds its
install state, so each launch is the first after its update.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

import updates
import whatsnew

# whatsnewdialog draws with GTK: the CPU job, which collects tests/ui too, has none.
pytest.importorskip("gi")
import whatsnewdialog  # noqa: E402

TESTDATA = Path(__file__).resolve().parents[1] / "testdata"
# Entries 1.6.0 (bullets), 1.5.1 (no description), 1.5.0 (a paragraph) and 1.4.0.
METAINFO = TESTDATA / "updates" / "metainfo-1.6.0.xml"
WAIT_S = 60.0


def release_install(tmp_path: Path, running: str, updated_from: str) -> dict[str, str]:
    """The environment of a Windows release ``running``, which Setup put over ``updated_from``."""
    bundle = tmp_path / "bundle"
    shutil.copy(METAINFO, _mkdir(bundle / "share" / "metainfo") / whatsnew.METAINFO_NAME)
    record = {"app": running, "variant": "directml", whatsnew.UPDATED_FROM_KEY: updated_from}
    (bundle / "versions.json").write_text(json.dumps(record), encoding="utf-8")
    return {
        updates.KIND_ENV: updates.InstallKind.WINDOWS_RELEASE.value,
        updates.VERSION_ENV: running,
        whatsnew.INSTALL_DIR_ENV: str(bundle),
    }


def _mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def shown(app, text: str) -> dict[str, Any] | None:
    found = app.session.find({"text": text})
    return found[0] if found else None


def banner(app, version: str) -> dict[str, Any] | None:
    found = app.session.find(
        {"type": "AdwBanner", "text": f"bg-be-gone {version} is available", "visible": "any"}
    )
    return found[0] if found else None


def test_an_upgrade_shows_the_notes_of_every_version_since_and_escape_closes_it(app, tmp_path):
    window = app(env=release_install(tmp_path, "1.6.0", "1.4.0"))
    window.wait_for(lambda: shown(window, "What's New in 1.5.0 & 1.6.0"), WAIT_S, "the dialog")
    window.quiet()
    window.session.screenshot("whats-new")
    assert shown(window, "• Reopen an image and its objects come back"), "1.6.0's bullets show"
    assert shown(window, "Some versions have no notes here"), "1.5.1 has none, and it says so"
    window.session.key("Escape")
    window.wait_for(
        lambda: not shown(window, "What's New in 1.5.0 & 1.6.0"), WAIT_S, "Escape closing it"
    )


def test_an_upgrade_whose_versions_have_no_notes_shows_a_toast(app, tmp_path):
    window = app(env=release_install(tmp_path, "1.5.1", "1.5.0"))
    window.wait_for(lambda: shown(window, "Updated to 1.5.1"), WAIT_S, "the toast")
    window.quiet()
    window.session.screenshot("toast")
    assert shown(window, whatsnewdialog.SEE_RELEASE_NOTES), "the toast links the release page"


def test_the_update_banner_waits_until_what_s_new_is_closed(app, tmp_path):
    window = app(env=release_install(tmp_path, "1.6.0", "1.4.0"), release="v1.7.0")
    window.wait_for(lambda: shown(window, "What's New in 1.5.0 & 1.6.0"), WAIT_S, "the dialog")
    window.wait_for(lambda: banner(window, "1.7.0"), WAIT_S, "the check finding 1.7.0")
    window.quiet()
    assert not (banner(window, "1.7.0") or {}).get("revealed"), "What's new comes first"
    window.session.click({"widget": {"type": "GtkButton", "text": whatsnewdialog.GOT_IT}})
    window.wait_for(
        lambda: (banner(window, "1.7.0") or {}).get("revealed"), WAIT_S, "the banner after it"
    )
