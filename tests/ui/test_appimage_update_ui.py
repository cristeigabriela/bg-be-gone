"""An AppImage's Update, driven for real: the dialog's GPU line, the download in the footer
and its Cancel, then Restart.

The instance runs from this checkout as an AppImage would: BGBG_INSTALL_KIND names
it one, and APPIMAGE is a scratch file. Its stand-in GitHub (tools/uidrive.py)
serves a stand-in AppImage with its SHA256SUMS, slowly, and a PyTorch lock that
changed since the installed runtime's.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

import appimageupdate
import gpuruntime
import releasenotes
import setupcli
import updates

# updatepanel draws with GTK: the CPU job, which collects tests/ui too, has none.
pytest.importorskip("gi")
import uidrive  # noqa: E402
import updatepanel  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
TESTDATA = REPO / "tests" / "testdata"
METAINFO = REPO / "data" / "io.github.cristeigabriela.BgBeGone.metainfo.xml"
# The newest entry is the code's own version; the stand-in release is the next minor one.
_CODE = updates.Version.parse(releasenotes.parse(METAINFO.read_bytes())[0].version)
NEWER = updates.Version(_CODE.major, _CODE.minor + 1, 0)
ASSET = f"bg-be-gone-{NEWER}-x86_64.AppImage"
TORCH_LOCK = "linux-torch-rocm-gfx1031.txt"
OLD = b"the running AppImage"
# Long enough at the stand-in's slow pace (about 2.6 s) for Cancel to land mid-download.
NEW = bytes(range(256)) * 32 * 1024
TIMEOUT_S = 60.0


def stand_in_release(folder: Path) -> tuple[Path, Path]:
    """The release's downloads, and its repository's changed PyTorch lock."""
    assets = folder / "assets"
    assets.mkdir()
    (assets / ASSET).write_bytes(NEW)
    sums = f"{hashlib.sha256(NEW).hexdigest()}  {ASSET}\n"
    (assets / appimageupdate.SUMS).write_text(sums, encoding="ascii", newline="\n")
    raw = folder / "raw"
    locks = raw / appimageupdate.LOCKS
    locks.mkdir(parents=True)
    changed = TESTDATA / "appimage-update" / "locks" / TORCH_LOCK
    (locks / TORCH_LOCK).write_bytes(changed.read_bytes())
    return assets, raw


def installed_pytorch(runtimes: Path) -> None:
    """PyTorch beside the AppImage, from the lock the release has since changed."""
    lock = TESTDATA / "gpu-setup" / "locks" / TORCH_LOCK
    folder = runtimes / "torch"
    (folder / gpuruntime.SITE_DIR).mkdir(parents=True)
    info = {
        "component": "torch",
        "lock": TORCH_LOCK,
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "title": "PyTorch (gfx1031)",
    }
    (folder / gpuruntime.INFO_FILE).write_text(json.dumps(info), encoding="utf-8")


def banner(app) -> dict[str, Any] | None:
    found = app.session.find({"type": "AdwBanner", "visible": "any"})
    updates_banner = [b for b in found if str(b.get("title", "")).startswith("bg-be-gone")]
    return updates_banner[0] if updates_banner else None


def footer_says(app, text: str) -> bool:
    return bool(app.session.find({"type": "GtkLabel", "contains": text}))


def test_update_downloads_in_the_footer_can_be_canceled_then_restarts(app, tmp_path):
    assets, raw = stand_in_release(tmp_path)
    runtimes = tmp_path / "runtimes"
    installed_pytorch(runtimes)
    appimage = tmp_path / "Applications" / "bg-be-gone.AppImage"
    appimage.parent.mkdir()
    appimage.write_bytes(OLD)
    window = app(
        env={
            updates.KIND_ENV: updates.InstallKind.APPIMAGE.value,
            updates.APPIMAGE_ENV: str(appimage),
            gpuruntime.ROOT_ENV: str(runtimes),
        },
        # The AppImage's first-run setup was offered before: no dialog ahead of the banner.
        settings={setupcli.FIRST_RUN_KEY: "offered"},
        release=f"v{NEWER}",
        release_assets=assets,
        release_raw=raw,
        release_pace=uidrive.Pace.SLOW,
    )
    window.wait_for(lambda: (banner(window) or {}).get("revealed"), TIMEOUT_S, "the banner")
    window.quiet()  # the banner has slid in

    window.session.click({"widget": {"type": "GtkButton", "text": updatepanel.SEE_WHATS_NEW}})
    window.wait_for(
        lambda: window.session.find({"contains": "PyTorch (gfx1031) needs an update too"}),
        TIMEOUT_S,
        "the dialog naming the changed PyTorch",
    )
    window.quiet()
    window.session.screenshot("dialog")

    window.session.click({"widget": {"text": "Update Now"}})
    window.wait_for(lambda: footer_says(window, "Downloading ·"), TIMEOUT_S, "the download")
    window.session.screenshot("downloading")
    # The footer's Cancel, the flat one: Single's own Cancel is in its toolbar.
    window.session.click({"widget": {"type": "GtkButton", "text": "Cancel", "class": "flat"}})
    window.wait_for(lambda: footer_says(window, "Canceled. Nothing changed."), TIMEOUT_S, "Cancel")
    assert appimage.read_bytes() == OLD, "a canceled update changes nothing"
    assert os.listdir(appimage.parent) == [appimage.name], "and leaves no partial file"
    window.quiet()  # the banner, back, has slid in

    window.session.click({"widget": {"type": "GtkButton", "text": updatepanel.SEE_WHATS_NEW}})
    window.wait_for(lambda: window.session.find({"type": "AdwAlertDialog"}), 30.0, "the dialog")
    window.session.click({"widget": {"text": "Update Now"}})
    window.wait_for(
        lambda: str((banner(window) or {}).get("title", "")).endswith("It starts next time."),
        TIMEOUT_S,
        "the banner offering Restart",
    )
    window.quiet()
    window.session.screenshot("installed")
    assert appimage.read_bytes() == NEW, "the next launch runs the new version"

    # The click closes the app, which may go before it answers the click: the log says.
    with contextlib.suppress(OSError, uidrive.UidriveError):
        window.session.click({"widget": {"type": "GtkButton", "text": updatepanel.RESTART}})
    # The app's log, once the window has closed and bg-be-gone has let go of its id.
    # Windows can't run an AppImage, so it says it couldn't; Linux starts it.
    log = window.instance.scratch / "localappdata" / "bg-be-gone" / "bg-be-gone-worker.log"
    started = window.wait_for(
        lambda: [line for line in _lines(log) if "couldn't start" in line], TIMEOUT_S, "Restart"
    )
    assert appimage.name in started[0], "it starts the AppImage Update put in place"


def _lines(log: Path) -> list[str]:
    try:
        return log.read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return []
