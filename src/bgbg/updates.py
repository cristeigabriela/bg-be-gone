"""Finding out that a newer bg-be-gone is out: the check, versions, schedule and install kind.

The check asks GitHub without its API, so no rate limit applies:

- **The latest version:** ``github.com/<repo>/releases/latest`` answers with a
  redirect to the latest release's page; its ``Location`` names the tag. The
  redirect isn't followed.
- **The notes:** that tag's metainfo file, from ``raw.githubusercontent.com``.
  It holds every version's entry, so the versions skipped are covered too.
- **The size:** a ``HEAD`` on this install's release asset.

Every request sends the User-Agent ``bg-be-gone`` and nothing else of ours.

`Updates` holds the rules: when to check, what the marker and banner show,
the 3-day silence, and what's saved in settings.json. updatepanel.py draws
what it decides.

Standard library only, so it's tested without GTK.
"""

from __future__ import annotations

import enum
import http.client
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from http import HTTPStatus

import releasenotes
from releasenotes import Release

REPO = "cristeigabriela/bg-be-gone"
GITHUB = "https://github.com"
RAW = "https://raw.githubusercontent.com"
METAINFO = "data/io.github.cristeigabriela.BgBeGone.metainfo.xml"
USER_AGENT = "bg-be-gone"
REQUEST_TIMEOUT_S = 10
# The metainfo was 4,225 bytes at 1.4.0; anything far past that isn't one.
METAINFO_MAX_BYTES = 1024 * 1024

# BGBG_UPDATE_ORIGIN: for development and tests only. One origin that stands
# in for both github.com and raw.githubusercontent.com (tests/releaseserver.py),
# so no test and no driven instance reaches GitHub.
ORIGIN_ENV = "BGBG_UPDATE_ORIGIN"
# The launcher's word on what kind of install this is (plat/winlaunch.py). For
# development and tests only, it also lets a checkout act as a release install.
KIND_ENV = "BGBG_INSTALL_KIND"
# The Windows release's variant, from its versions.json (plat/winlaunch.py).
VARIANT_ENV = "BGBG_VARIANT"
# The release's version, from versions.json or the AppImage's AppRun.
VERSION_ENV = "BGBG_VERSION"
# The AppImage's own path, which its runtime sets: the file an update replaces.
APPIMAGE_ENV = "APPIMAGE"

# A launch checks at most this often: "Open with" starts one launch per image.
LAUNCH_INTERVAL = timedelta(hours=1)
# An open window checks again this often, for the marker only.
WHILE_OPEN_INTERVAL = timedelta(hours=24)
# Remind Me in 3 Days.
SILENCE = timedelta(days=3)

_REDIRECTS = {
    HTTPStatus.MOVED_PERMANENTLY,
    HTTPStatus.FOUND,
    HTTPStatus.SEE_OTHER,
    HTTPStatus.TEMPORARY_REDIRECT,
    HTTPStatus.PERMANENT_REDIRECT,
}


class UpdateError(Exception):
    """Base for failures finding out about updates."""


class BadVersionError(UpdateError, ValueError):
    def __init__(self, text: str):
        super().__init__(f"not a version: {text!r}")
        self.text = text


class CheckFailedError(UpdateError):
    """GitHub couldn't be reached, or answered with an error."""

    def __init__(self, url: str, reason: str):
        super().__init__(f"can't reach {url}: {reason}")
        self.url = url
        self.reason = reason


class NoReleaseTagError(UpdateError):
    """The latest-release address didn't redirect to a release's tag."""

    def __init__(self, url: str, location: str | None):
        super().__init__(f"{url} named no release tag (Location: {location!r})")
        self.url = url
        self.location = location


class DetailsFailedError(UpdateError):
    """Fetching the dialog's notes and size broke in a way `details` doesn't expect."""

    def __init__(self, cause: BaseException):
        super().__init__(f"the update's details couldn't load: {cause!r}")
        self.cause = cause


_VERSION = re.compile(r"v?(\d+)\.(\d+)\.(\d+)")


@dataclass(frozen=True, order=True)
class Version:
    """A release version, ``1.4.0``; a tag's leading ``v`` is dropped."""

    major: int
    minor: int
    patch: int

    @classmethod
    def parse(cls, text: str) -> Version:
        """Raises:
        BadVersionError: ``text`` isn't ``X.Y.Z`` or ``vX.Y.Z``.
        """
        match = _VERSION.fullmatch(text.strip())
        if match is None:
            raise BadVersionError(text)
        return cls(*(int(part) for part in match.groups()))

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"


# ---------- what kind of install this is ----------


class Offer(enum.Enum):
    """How far an install goes when a newer version is out."""

    # The marker, the banner and its dialog; the check and the silence are saved.
    PROMPT = "prompt"
    # The marker only, and nothing saved: a checkout or a test build doesn't
    # update itself, and many of them on one PC would each raise a banner.
    MARKER_ONLY = "marker-only"


class VersionFrom(enum.Enum):
    """Where an install's running version comes from."""

    # What the release recorded when it was built: BGBG_VERSION, from the
    # Windows bundle's versions.json or the AppImage's AppRun.
    RELEASE = "release"
    # The code itself (app.py's CODE_VERSION). install.ps1 records the version
    # at install time, which a later `git pull` leaves behind.
    CODE = "code"


class InstallKind(enum.Enum):
    """What kind of install is running."""

    WINDOWS_RELEASE = "windows-release"  # Setup's install of a release
    WINDOWS_TEST = "windows-test"  # a build made with package-windows.ps1 -TestName
    WINDOWS_SOURCE = "windows-source"  # install.ps1 from a checkout, or app.py run from one
    APPIMAGE = "appimage"
    LINUX_SOURCE = "linux-source"  # install.sh from a checkout, or app.py run from one

    @property
    def offer(self) -> Offer:
        if self in (InstallKind.WINDOWS_RELEASE, InstallKind.APPIMAGE):
            return Offer.PROMPT
        return Offer.MARKER_ONLY

    @property
    def version_from(self) -> VersionFrom:
        if self in (InstallKind.WINDOWS_SOURCE, InstallKind.LINUX_SOURCE):
            return VersionFrom.CODE
        return VersionFrom.RELEASE


class Variant(enum.Enum):
    """The Windows release's build, which names its Setup."""

    DIRECTML = "directml"  # the one for every PC
    CUDA = "cuda"


def install_kind(environ: Mapping[str, str], system: str = sys.platform) -> InstallKind:
    """The kind of install this is.

    The launcher's word comes first. An AppImage is known by APPIMAGE_ENV.
    Anything else runs from a checkout.
    """
    named = environ.get(KIND_ENV)
    if named:
        try:
            return InstallKind(named)
        except ValueError:
            pass  # a word this version doesn't know: told apart as below
    if environ.get(APPIMAGE_ENV):
        return InstallKind.APPIMAGE
    return InstallKind.WINDOWS_SOURCE if system == "win32" else InstallKind.LINUX_SOURCE


def running_version(kind: InstallKind, environ: Mapping[str, str], code_version: str) -> Version:
    """The version running: the release's record, or the code's own (`VersionFrom`).

    A release with no usable record falls back to the code's version, which
    it was built from.
    """
    if kind.version_from is VersionFrom.RELEASE:
        try:
            return Version.parse(environ.get(VERSION_ENV) or "")
        except BadVersionError:
            pass
    return Version.parse(code_version)


def variant(environ: Mapping[str, str]) -> Variant:
    """The Windows release's variant; directml, the one for every PC, when unknown."""
    try:
        return Variant(environ.get(VARIANT_ENV))
    except ValueError:
        return Variant.DIRECTML


def asset_name(kind: InstallKind, version: Version, build: Variant, machine: str) -> str | None:
    """The release file that would update this install, as release.yml names it; None if none."""
    if kind is InstallKind.WINDOWS_RELEASE:
        if build is Variant.DIRECTML:
            return f"bg-be-gone-{version}-win64-setup.exe"
        return f"bg-be-gone-{version}-{build.value}-win64-setup.exe"
    if kind is InstallKind.APPIMAGE:
        # build-appimage.sh names it after `uname -m`, which platform.machine() is.
        return f"bg-be-gone-{version}-{machine}.AppImage"
    return None


# ---------- asking GitHub ----------


@dataclass(frozen=True)
class Endpoints:
    """Where the check asks: GitHub, or the stand-in that ORIGIN_ENV names."""

    github: str
    raw: str

    @classmethod
    def from_environ(cls, environ: Mapping[str, str]) -> Endpoints:
        origin = (environ.get(ORIGIN_ENV) or "").rstrip("/")
        return cls(origin, origin) if origin else cls(GITHUB, RAW)

    def latest(self) -> str:
        return f"{self.github}/{REPO}/releases/latest"

    def release_page(self, tag: str) -> str:
        return f"{self.github}/{REPO}/releases/tag/{urllib.parse.quote(tag)}"

    def asset(self, tag: str, name: str) -> str:
        quoted = urllib.parse.quote(tag), urllib.parse.quote(name)
        return f"{self.github}/{REPO}/releases/download/{quoted[0]}/{quoted[1]}"

    def metainfo(self, tag: str) -> str:
        return f"{self.raw}/{REPO}/{urllib.parse.quote(tag)}/{METAINFO}"


@dataclass(frozen=True)
class Latest:
    """The latest release: its tag as GitHub names it, and its version."""

    tag: str
    version: Version


class _KeepRedirect(urllib.request.HTTPRedirectHandler):
    """Hands a redirect back as an HTTPError, unfollowed, so its Location can be read."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_UNFOLLOWED = urllib.request.build_opener(_KeepRedirect)


def _request(url: str, method: str = "GET") -> urllib.request.Request:
    return urllib.request.Request(url, headers={"User-Agent": USER_AGENT}, method=method)


def fetch_latest(endpoints: Endpoints) -> Latest:
    """The latest release, from the redirect GitHub answers ``releases/latest`` with.

    Raises:
        CheckFailedError: no answer, or an error status.
        NoReleaseTagError: no redirect, or one to something other than a tag.
        BadVersionError: the tag isn't a version.
    """
    url = endpoints.latest()
    try:
        with _UNFOLLOWED.open(_request(url), timeout=REQUEST_TIMEOUT_S):
            pass
    except urllib.error.HTTPError as err:
        with err:
            if err.code not in _REDIRECTS:
                raise CheckFailedError(url, f"HTTP {err.code}") from err
            location = err.headers.get("Location")
    except (urllib.error.URLError, OSError, http.client.HTTPException) as err:
        raise CheckFailedError(url, str(err)) from err
    else:
        raise NoReleaseTagError(url, None)  # answered without a redirect
    tag = tag_from_location(url, location)
    return Latest(tag, Version.parse(tag))


def tag_from_location(url: str, location: str | None) -> str:
    """The tag a ``releases/latest`` redirect points at.

    GitHub sends an absolute ``Location``; a relative one is read against ``url``.

    Raises:
        NoReleaseTagError: the Location isn't ``.../releases/tag/<tag>``.
    """
    if not location:
        raise NoReleaseTagError(url, location)
    path = urllib.parse.urlsplit(urllib.parse.urljoin(url, location)).path
    parts = path.rstrip("/").split("/")
    if len(parts) < 3 or parts[-3:-1] != ["releases", "tag"] or not parts[-1]:
        raise NoReleaseTagError(url, location)
    return urllib.parse.unquote(parts[-1])


def release_notes(endpoints: Endpoints, tag: str) -> list[Release]:
    """Every entry in the metainfo of release ``tag``.

    Raises:
        CheckFailedError: the file couldn't be fetched.
        releasenotes.MalformedMetainfoError: it isn't a metainfo file.
    """
    url = endpoints.metainfo(tag)
    try:
        with urllib.request.urlopen(_request(url), timeout=REQUEST_TIMEOUT_S) as response:
            data = response.read(METAINFO_MAX_BYTES + 1)
    except (urllib.error.URLError, OSError, http.client.HTTPException) as err:
        raise CheckFailedError(url, str(err)) from err
    if len(data) > METAINFO_MAX_BYTES:
        raise releasenotes.MalformedMetainfoError(f"over {METAINFO_MAX_BYTES} bytes")
    return releasenotes.parse(data)


def asset_size(endpoints: Endpoints, tag: str, name: str) -> int | None:
    """The size in bytes of release file ``name``, from a ``HEAD``; None when unsaid.

    GitHub redirects a download to its file store; the size is the store's.

    Raises:
        CheckFailedError: no answer, or an error status (404 for a missing file).
    """
    url = endpoints.asset(tag, name)
    try:
        with urllib.request.urlopen(_request(url, "HEAD"), timeout=REQUEST_TIMEOUT_S) as response:
            length = response.headers.get("Content-Length")
    except (urllib.error.URLError, OSError, http.client.HTTPException) as err:
        raise CheckFailedError(url, str(err)) from err
    try:
        return int(length) if length is not None else None
    except ValueError:
        return None


def notes_between(releases: list[Release], running: Version, latest: Version) -> list[Release]:
    """The entries after ``running``, up to ``latest``, newest first.

    An entry whose version isn't ``X.Y.Z`` is left out: it can't be placed.
    """
    placed = []
    for release in releases:
        try:
            version = Version.parse(release.version)
        except BadVersionError:
            continue
        if running < version <= latest:
            placed.append((version, release))
    return [release for _, release in sorted(placed, key=lambda pair: pair[0], reverse=True)]


@dataclass(frozen=True)
class Details:
    """What the update dialog shows beside the version.

    Each part may fail on its own: the notes with ``notes_error`` set, the
    size as None.
    """

    notes: list[Release]
    notes_error: UpdateError | releasenotes.ReleaseNotesError | None
    size: int | None
    size_error: UpdateError | None


def details(endpoints: Endpoints, found: Latest, running: Version, asset: str | None) -> Details:
    """The notes from ``running`` to ``found``, and the size of ``asset``.

    It blocks on the network: run it off the GTK thread.
    """
    notes: list[Release] = []
    notes_error: UpdateError | releasenotes.ReleaseNotesError | None = None
    try:
        notes = notes_between(release_notes(endpoints, found.tag), running, found.version)
    except (UpdateError, releasenotes.ReleaseNotesError) as err:
        notes_error = err
    size: int | None = None
    size_error: UpdateError | None = None
    if asset is not None:
        try:
            size = asset_size(endpoints, found.tag, asset)
        except UpdateError as err:
            size_error = err
    return Details(notes, notes_error, size, size_error)


# ---------- what's saved, and what shows ----------

CHECKS_KEY = "update_checks"  # a Checks value: the menu's switch
CHECKED_AT_KEY = "update_checked_at"  # when the last check ended, in seconds since the epoch
OUTCOME_KEY = "update_check_outcome"  # an Outcome value: how it ended
LATEST_KEY = "update_latest"  # the newest version the last check that got through found
LATEST_TAG_KEY = "update_latest_tag"  # that version's tag, for its notes and its page
SILENCED_UNTIL_KEY = "update_silenced_until"  # Remind Me in 3 Days: until when, in seconds


class Checks(enum.Enum):
    """The menu's "Check for updates" switch."""

    ON = "on"
    OFF = "off"


class Outcome(enum.Enum):
    """How a check ended."""

    FOUND = "found"  # GitHub named the latest version
    FAILED = "failed"  # offline, or an error: silent, and About says so


class Trigger(enum.Enum):
    """What started a check."""

    LAUNCH = "launch"  # may raise the banner
    WHILE_OPEN = "while-open"  # every 24 h: the marker only


class LaunchStep(enum.Enum):
    """What a launch does about updates."""

    CHECK = "check"
    # Checked within the hour: the saved result stands, so the marker and the
    # banner show without asking again.
    USE_SAVED = "use-saved"
    NOTHING = "nothing"  # checks are off


class Banner(enum.Enum):
    SHOWN = "shown"
    HIDDEN = "hidden"


class Dismissed(enum.Enum):
    """Whether Not Now hid the banner for this session."""

    NO = "no"
    THIS_SESSION = "this-session"


@dataclass(frozen=True)
class Change:
    """What an event changes: the settings.json keys to save, and whether the banner rises."""

    writes: dict[str, object]
    banner: Banner = Banner.HIDDEN


def _number(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value == value:
        return float(value)
    return None


def _enum(kind, value: object, default):
    try:
        return kind(value)
    except ValueError:
        return default


def _version(value: object) -> Version | None:
    try:
        return Version.parse(value) if isinstance(value, str) else None
    except BadVersionError:
        return None


class Updates:
    """The update rules for one session: when to check, what shows, and what's saved.

    It never touches settings.json or the network itself: each event returns
    a `Change` whose writes the window saves. An install that offers the
    marker only (`Offer.MARKER_ONLY`) reads only the switch, and saves only it.
    """

    def __init__(self, kind: InstallKind, running: Version, settings: Mapping[str, object]):
        self.kind = kind
        self.running = running
        self.checks = _enum(Checks, settings.get(CHECKS_KEY), Checks.ON)
        self.latest: Latest | None = None
        self.outcome: Outcome | None = None
        self.checked_at: float | None = None
        self.silenced_until: float | None = None
        self.dismissed = Dismissed.NO
        if kind.offer is not Offer.PROMPT:
            return
        self.checked_at = _number(settings.get(CHECKED_AT_KEY))
        self.outcome = _enum(Outcome, settings.get(OUTCOME_KEY), None)
        found = _version(settings.get(LATEST_KEY))
        tag = settings.get(LATEST_TAG_KEY)
        if found is not None:
            self.latest = Latest(tag if isinstance(tag, str) and tag else f"v{found}", found)
        self.silenced_until = _number(settings.get(SILENCED_UNTIL_KEY))

    def _saved(self, writes: dict[str, object]) -> dict[str, object]:
        return writes if self.kind.offer is Offer.PROMPT else {}

    def launch(self, now: float) -> tuple[LaunchStep, Change]:
        """What this launch does, and what it changes before any check.

        A silence further ahead than Remind Me sets means the clock moved back
        since: it's capped to 3 days from now, and saved.
        """
        writes: dict[str, object] = {}
        ceiling = now + SILENCE.total_seconds()
        if self.silenced_until is not None and self.silenced_until > ceiling:
            self.silenced_until = ceiling
            writes[SILENCED_UNTIL_KEY] = ceiling
        if self.checks is Checks.OFF:
            return LaunchStep.NOTHING, Change(self._saved(writes))
        if self.kind.offer is Offer.MARKER_ONLY or self._launch_check_due(now):
            return LaunchStep.CHECK, Change(self._saved(writes))
        return LaunchStep.USE_SAVED, Change(self._saved(writes), self._banner(now))

    def _launch_check_due(self, now: float) -> bool:
        if self.checked_at is None:
            return True
        # A last check "in the future" means the clock moved back: waiting for
        # it to come round again could stop checks for as long as the jump.
        if self.checked_at > now:
            return True
        return now - self.checked_at >= LAUNCH_INTERVAL.total_seconds()

    def found(self, latest: Latest, now: float, trigger: Trigger) -> Change:
        """A check got through and GitHub named ``latest``."""
        self.latest, self.outcome, self.checked_at = latest, Outcome.FOUND, now
        writes = {
            CHECKED_AT_KEY: now,
            OUTCOME_KEY: Outcome.FOUND.value,
            LATEST_KEY: str(latest.version),
            LATEST_TAG_KEY: latest.tag,
        }
        banner = self._banner(now) if trigger is Trigger.LAUNCH else Banner.HIDDEN
        return Change(self._saved(writes), banner)

    def failed(self, now: float) -> Change:
        """A check failed: offline, or an error. Silent; what was found before still shows."""
        self.outcome, self.checked_at = Outcome.FAILED, now
        return Change(self._saved({CHECKED_AT_KEY: now, OUTCOME_KEY: Outcome.FAILED.value}))

    def marker(self) -> Latest | None:
        """The newer release the marker names; None when there's none, or checks are off."""
        if self.checks is Checks.OFF or self.latest is None:
            return None
        return self.latest if self.latest.version > self.running else None

    def _banner(self, now: float) -> Banner:
        if (
            self.kind.offer is not Offer.PROMPT
            or self.marker() is None
            or self.dismissed is Dismissed.THIS_SESSION
            or (self.silenced_until is not None and now < self.silenced_until)
        ):
            return Banner.HIDDEN
        return Banner.SHOWN

    def remind_later(self, now: float) -> Change:
        """Remind Me in 3 Days: the banner hides for three days, for every version."""
        self.silenced_until = now + SILENCE.total_seconds()
        return Change(self._saved({SILENCED_UNTIL_KEY: self.silenced_until}))

    def not_now(self) -> Change:
        """Not Now: the banner hides for this session; nothing is saved."""
        self.dismissed = Dismissed.THIS_SESSION
        return Change({})

    def set_checks(self, checks: Checks) -> Change:
        """The menu's switch. Saved by every install: it's the user's choice, not a record."""
        self.checks = checks
        return Change({CHECKS_KEY: checks.value})

    def about_line(self) -> str:
        """What About says about updates."""
        newer = self.marker()
        if newer is not None:
            return f"{newer.version} is available (you have {self.running})."
        if self.checks is Checks.OFF:
            return "Checking for updates is off."
        if self.outcome is Outcome.FAILED:
            return "Couldn't check for updates."
        if self.outcome is Outcome.FOUND and self.checked_at is not None:
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(self.checked_at))
            return f"Up to date. Last checked {when}."
        return "Not checked for updates yet."
