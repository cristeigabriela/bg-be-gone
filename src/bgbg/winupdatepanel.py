"""A Windows release's own update, in the window: the download in the footer, then Setup on close.

winupdate.py does the work and keeps this install's record; this module
runs it off the GTK thread and tells updatepanel.py what to show:

- **Downloading:** the footer's task (gpupanel.FooterTask), with Cancel, as
  GPU support's own downloads show. The update banner waits meanwhile.
- **Ready:** the banner says the update installs when bg-be-gone closes, and
  offers Restart to Update.
- **Closing:** the window's close starts Apply-Update.ps1, hidden, with this
  process and its worker to wait for. A download still running stops, and
  leaves nothing.
- **The next launch:** a failure becomes a dialog (notices.py).
"""

from __future__ import annotations

import enum
import logging
import os
import sys
import threading
from collections.abc import Callable, Mapping
from pathlib import Path

import gpupanel
import notices
import plat
import releasefile
import updates
import whatsnew
import winupdate
from updates import Endpoints, Latest, Version
from winupdate import After, Downloaded, Pending, Records, Scope, Stage

_log = logging.getLogger("bgbg")

# What the footer and the banner say.
READY_TEXT = "bg-be-gone {version} installs when you close bg-be-gone"
RESTART_TO_UPDATE = "Restart to Update"


class Window(enum.Enum):
    """Whether the window still takes a download's end."""

    OPEN = "open"
    CLOSED = "closed"  # a download that ends now records nothing: nothing waits


class WindowsUpdate:
    """One window's update of the Windows release it runs from.

    Build it with `of`, which gives None for any other kind of install.
    """

    def __init__(
        self,
        install: whatsnew.Install,
        setup_id: str,
        running: Version,
        environ: Mapping[str, str],
        registry: winupdate.Registry,
    ):
        self.running = running
        self.runtime = Path(install.path)
        self.app_dir = self.runtime.parent
        self.setup_id = setup_id
        self._environ = environ
        self._registry = registry
        self._data_dir = Path(plat.state_dir())
        self.records = Records.of(self._data_dir, install.path)
        self.stage = Stage.OFFERED
        self.pending: Pending | None = None
        self._window = Window.OPEN

    @classmethod
    def of(
        cls,
        kind: updates.InstallKind,
        running: Version,
        environ: Mapping[str, str],
        registry: winupdate.Registry | None = None,
    ) -> WindowsUpdate | None:
        """This install's updater; None but for a Windows release that names its Setup."""
        if kind is not updates.InstallKind.WINDOWS_RELEASE:
            return None
        install = whatsnew.install_of(kind, environ)
        if install is None:
            return None
        setup_id = winupdate.setup_id(Path(install.path))
        if setup_id is None:
            _log.info("this release names no Setup AppId, so Update opens the release page")
            return None
        return cls(install, setup_id, running, environ, registry or winupdate.WindowsRegistry())

    # ---------- the launch ----------

    def at_launch(self) -> winupdate.Launch:
        """Settle what the last close's helper did; the window reports a failure."""
        launch = winupdate.at_launch(self.records, self.running)
        self.stage, self.pending = launch.stage, launch.pending
        if launch.installed is not None:
            _log.info("the update to %s was installed", launch.installed)
        return launch

    def failure_notice(
        self, failed: winupdate.Result, try_again: Callable[[], None], open_log: Callable[[], None]
    ) -> notices.Notice:
        """The dialog for an update the helper couldn't install."""
        why = notices.update_failed_why(
            failed.exit_code, failed.reason, winupdate.setup_log_reason(failed.setup_log)
        )
        _log.warning(
            "the update to %s failed (exit %s): %s; Setup's log: %s",
            failed.version,
            failed.exit_code,
            why,
            failed.setup_log,
        )
        log = str(failed.setup_log) if failed.setup_log is not None else None
        return notices.update_failed(
            str(failed.version), str(self.running), why, log, try_again, open_log
        )

    # ---------- Update ----------

    def scope(self) -> Scope | None:
        """This install's scope, from its uninstall registration; None when none names it."""
        try:
            return winupdate.find_scope(self.app_dir, self.setup_id, self._registry)
        except winupdate.ScopeUnknownError as err:
            _log.warning("%s, so Update opens the release page", err)
            return None

    def download(
        self,
        endpoints: Endpoints,
        newer: Latest,
        variant: updates.Variant,
        footer: gpupanel.FooterTask,
        changed: Callable[[], None],
    ) -> None:
        """Download ``newer``'s Setup in the footer; ``changed`` runs as the stage moves."""
        if self.stage is Stage.DOWNLOADING:
            return
        asset = winupdate.target(newer, variant)
        folder = winupdate.updates_dir(self._data_dir)
        self.stage = Stage.DOWNLOADING
        changed()

        def job_for(task: gpupanel.FooterTask) -> gpupanel.Job[Downloaded]:
            def work(report, cancel: threading.Event) -> Downloaded:
                return winupdate.download_setup(endpoints, newer.tag, asset, folder, report, cancel)

            def end(got: Downloaded | None, error: BaseException | None) -> None:
                self._downloaded(newer, task, got, error, changed)

            return gpupanel.Job(work, task.progress, end)

        # The footer's own words, then the step: "bg-be-gone 1.6.0 · Downloading · 64 MB / …".
        footer.start(f"bg-be-gone {newer.version}", job_for)

    def _downloaded(
        self,
        newer: Latest,
        task: gpupanel.FooterTask,
        got: Downloaded | None,
        error: BaseException | None,
        changed: Callable[[], None],
    ) -> None:
        if self._window is Window.CLOSED:
            return  # the window closed, and its close canceled the download
        if error is None and got is not None:
            old = self.pending
            pending = Pending(newer.version, newer.tag, got.path, got.sha256, Stage.READY)
            try:
                self.records.write_pending(pending)
            except OSError as err:
                error = err
            else:
                if old is not None and old.setup != got.path:
                    # A newer one replaces it.
                    _remove_quietly(old.setup)
                self.stage, self.pending = Stage.READY, pending
                task.succeeded(READY_TEXT.format(version=newer.version))
                changed()
                return
        self.stage = Stage.READY if self.pending is not None else Stage.OFFERED
        if isinstance(error, (releasefile.ReleaseFileError, OSError)):
            _log.warning("downloading the update stopped: %s", error)
        else:
            _log.error("downloading the update failed", exc_info=error)
        task.failed(releasefile.failure_text(error or releasefile.CanceledError()))
        changed()

    # ---------- the close ----------

    def stop(self) -> None:
        """The window is closing: a download that ends from here on records nothing."""
        self._window = Window.CLOSED

    def close(self, after: After, worker_pid: int | None) -> None:
        """The window is closing: a ready update's helper starts, hidden.

        A download still running was stopped with the footer's other jobs
        (gpupanel.stop_jobs), and removed what it wrote; nothing waits then.
        """
        self.stop()
        pending = self.pending
        if self.stage not in (Stage.READY, Stage.APPLYING) or pending is None:
            return
        scope = self.scope()
        if scope is None:
            return
        pids = [os.getpid()]
        if worker_pid is not None:
            pids.append(worker_pid)
        if pending.helper_pid is not None:
            # An earlier close's helper may still run: this one goes after it.
            pids.append(pending.helper_pid)
        apply = winupdate.Apply(
            setup=pending.setup,
            sha256=pending.sha256,
            version=pending.version,
            scope=scope,
            app_dir=self.app_dir,
            wait_pids=tuple(pids),
            setup_log=winupdate.setup_log_path(self._data_dir, pending.version),
            result=self.records.result,
            after=after,
        )
        command = winupdate.helper_command(
            winupdate.windows_powershell(self._environ), self.runtime, apply
        )
        environ = winupdate.launcher_free(self._environ, _launcher_added(self._environ))
        try:
            helper = winupdate.start_helper(command, environ, winupdate.updates_dir(self._data_dir))
        except winupdate.HelperFailedError as err:
            _log.error("%s; the update waits for the next close", err)
            return
        applying = Pending(
            pending.version, pending.tag, pending.setup, pending.sha256, Stage.APPLYING, helper
        )
        try:
            self.records.write_pending(applying)
        except OSError as err:
            _log.warning("couldn't record that the update is installing: %s", err)
        self.stage, self.pending = Stage.APPLYING, applying
        _log.info("installing %s once bg-be-gone exits (helper %s)", pending.version, helper)


def _launcher_added(environ: Mapping[str, str]) -> dict[str, str]:
    """What this run's launcher added to the environment (plat/winlaunch.py), to take out again."""
    from plat import winlaunch

    script = Path(winlaunch.__file__)
    paths, _ = winlaunch.layout([sys.argv[0]], script=str(script), interpreter=sys.executable)
    return winlaunch.environment(paths, {})


def _remove_quietly(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass  # gone already, or in use: a later download replaces it
