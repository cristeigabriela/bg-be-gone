"""Which engine runs BiRefNet and SAM, from the settings that can name one.

The first layer with an opinion wins:

1. the in-app setting: ``engine`` in ``settings.json`` in the config folder
2. the ``BGBG_ENGINE`` environment variable: for the installers' probes,
   benchmarks and tests. Users have the setting.
3. the installer's profile: ``profile.json`` in the worker interpreter's
   ``sys.prefix`` (the venv on Linux). It lists the engines the installer
   put in (``"engines": ["torch", "ort"]``), and PyTorch is its choice when
   it is there. Installs from before that name one (``"engine": "torch"``).
   ``BGBG_PROFILE`` names another file instead, as ``BGBG_GPU_ENV`` does for
   ``gpu.env``. When adding PyTorch failed, the profile says why
   (``"torch_failed": "<reason>"``; see ``install_failure``).
4. PyTorch when it is installed, else ONNX Runtime

PyTorch is always preferred and ONNX Runtime always the fallback: the
worker falls back to it, with a notice, when PyTorch fails to start or a
model fails to load on it.

Each layer says ``auto``, ``ort`` or ``torch``. ``auto``, or a missing file,
key or variable, defers to the next layer. So does a layer that can't be
read; the choice keeps its error for the worker to log.

Standard library only, so the frontend can import it to offer the setting.
"""

from __future__ import annotations

import enum
import json
import os
import sys
from dataclasses import dataclass

import settings
from engines import EngineError

ENV_VAR = "BGBG_ENGINE"
PROFILE_ENV_VAR = "BGBG_PROFILE"
# The key both JSON files name the engine under.
_ENGINE_KEY = "engine"
# The profile's list of the engines installed, in place of _ENGINE_KEY.
_ENGINES_KEY = "engines"
# Why adding PyTorch to this worker failed, as Enable-PyTorch.ps1 recorded it.
_TORCH_FAILED_KEY = "torch_failed"


class Engine(enum.Enum):
    AUTO = "auto"  # no opinion: the next layer decides
    ORT = "ort"  # ONNX Runtime, through rembg
    TORCH = "torch"  # PyTorch, for BiRefNet and SAM


class PyTorch(enum.Enum):
    """Whether PyTorch is there for Automatic to prefer, as the worker judges it."""

    USABLE = "usable"  # installed, and no kill switch set
    MISSING = "missing"  # not installed, or switched off


class Source(enum.Enum):
    """Where a choice came from, worded to go in a message."""

    SETTING = "the engine setting"
    ENV = ENV_VAR
    PROFILE = "the install profile"
    DEFAULT = "the default"


# Why Automatic picked what it did, per layer, for the Engine row: "Automatic:
# PyTorch, because <why>".
AUTOMATIC_WHY = {
    Source.ENV: f"{ENV_VAR} names it",
    Source.PROFILE: "the installer put it in",
}


class EngineSettingError(EngineError):
    """A layer names an engine in a way that can't be used, so it is skipped."""

    def __init__(self, source: Source, message: str):
        super().__init__(message)
        self.source = source


class UnknownEngineError(EngineSettingError):
    def __init__(self, source: Source, value: object):
        super().__init__(
            source,
            f"{source.value} names an unknown engine {value!r} (expected auto, ort or torch)",
        )
        self.value = value


class UnreadableSettingError(EngineSettingError):
    def __init__(self, source: Source, path: str, reason: str):
        super().__init__(source, f"can't read {source.value} at {path}: {reason}")
        self.path = path
        self.reason = reason


@dataclass(frozen=True)
class Choice:
    engine: Engine  # ORT or TORCH, never AUTO
    source: Source  # the layer that decided
    problems: tuple[EngineSettingError, ...] = ()  # layers skipped on the way


def _parse(source: Source, value: object) -> Engine:
    if not isinstance(value, str):
        raise UnknownEngineError(source, value)
    try:
        return Engine(value.strip().lower())
    except ValueError as err:
        raise UnknownEngineError(source, value) from err


def _read_object(source: Source, path: str) -> dict | None:
    """The JSON object in `path`, or None when there is no file."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return None
    # ValueError covers bad JSON and bytes that aren't UTF-8; RecursionError,
    # JSON nested deeper than the parser can follow.
    except (OSError, ValueError, RecursionError) as err:
        raise UnreadableSettingError(source, path, str(err)) from err
    if not isinstance(data, dict):
        raise UnreadableSettingError(source, path, "not a JSON object")
    return data


def _from_file(source: Source, path: str) -> Engine:
    data = _read_object(source, path)
    if data is None or _ENGINE_KEY not in data:
        return Engine.AUTO
    return _parse(source, data[_ENGINE_KEY])


def _from_profile(path: str) -> Engine:
    """The profile's engine: PyTorch when the installer put it in, else ONNX Runtime."""
    data = _read_object(Source.PROFILE, path)
    if data is None:
        return Engine.AUTO
    if _ENGINES_KEY not in data:
        # A profile from before the list names one engine, if any.
        return _parse(Source.PROFILE, data[_ENGINE_KEY]) if _ENGINE_KEY in data else Engine.AUTO
    engines = data[_ENGINES_KEY]
    if not isinstance(engines, list) or not engines:
        raise UnknownEngineError(Source.PROFILE, engines)
    installed = {_parse(Source.PROFILE, e) for e in engines}
    if Engine.AUTO in installed:
        # "auto" is a preference, not something an installer puts in.
        raise UnknownEngineError(Source.PROFILE, engines)
    return Engine.TORCH if Engine.TORCH in installed else Engine.ORT


def _from_env(environ) -> Engine:
    value = environ.get(ENV_VAR, "")
    if not value.strip():
        return Engine.AUTO
    return _parse(Source.ENV, value)


def default_settings_path() -> str:
    # The window's own settings file: settings.py owns where it is.
    return settings.default_path()


def default_profile_path(environ=os.environ) -> str:
    return environ.get(PROFILE_ENV_VAR) or os.path.join(sys.prefix, "profile.json")


class NoticeAction(enum.Enum):
    """A button the worker asks the window to put on a notice.

    The worker's "notice" reply names it in "action"; the window adds the
    button only where it can do what the button says.
    """

    # Opens GPU support, where adding PyTorch can be tried again.
    GPU_SUPPORT = "gpu-support"
    # Restarts the worker: a GPU fault moved a model to the CPU until it restarts.
    RESTART = "restart"


def install_failure(profile_path: str | None = None, environ=os.environ) -> str | None:
    """Why adding PyTorch to this worker failed, or None.

    Enable-PyTorch.ps1 records it in the profile when it fails, so the
    window can say why PyTorch is missing and how to retry. A later run that
    succeeds writes the profile anew, without it.

    Args:
        profile_path: the installer's profile; by default the worker's.
        environ: the environment to read ``BGBG_PROFILE`` from.
    """
    try:
        data = _read_object(Source.PROFILE, profile_path or default_profile_path(environ))
    except UnreadableSettingError:
        # resolve() reports an unreadable profile; this one only adds a reason.
        return None
    reason = data.get(_TORCH_FAILED_KEY) if data else None
    if not isinstance(reason, str) or not reason.strip():
        return None
    return reason.strip()


def read_setting(settings_path: str | None = None) -> Engine:
    """The in-app setting alone: what the Engine row shows. AUTO when unset or unreadable."""
    try:
        return _from_file(Source.SETTING, settings_path or default_settings_path())
    except EngineSettingError:
        return Engine.AUTO


def save_setting(engine: Engine, settings_path: str | None = None) -> None:
    """Write the in-app setting, keeping any other keys the file holds.

    Through settings.update, the one writer of this file in the window: it is
    replaced in one step, so the worker never reads half of one, and writes of
    the window's other settings can't drop this key.

    Raises:
        settings.SettingsError: the file can't be read (it is left alone) or written.
    """
    settings.update(settings_path or default_settings_path(), **{_ENGINE_KEY: engine.value})


def resolve(
    settings_path: str | None = None,
    environ=os.environ,
    profile_path: str | None = None,
    pytorch: PyTorch = PyTorch.MISSING,
) -> Choice:
    """The engine the settings ask for, and which layer asked.

    Args:
        settings_path: the app's settings file; by default the config folder's.
        environ: the environment to read ``BGBG_ENGINE`` and ``BGBG_PROFILE`` from.
        profile_path: the installer's profile; by default the worker's.
        pytorch: whether PyTorch is there to run. The worker judges it;
            this module imports nothing to know.

    Returns:
        The first layer's choice that isn't ``auto``, or else PyTorch when
        it's installed and ONNX Runtime when not. Never raises: a layer that
        can't be read is in ``problems`` instead.
    """
    settings_path = settings_path or default_settings_path()
    profile_path = profile_path or default_profile_path(environ)
    layers = [
        (Source.SETTING, lambda: _from_file(Source.SETTING, settings_path)),
        (Source.ENV, lambda: _from_env(environ)),
        (Source.PROFILE, lambda: _from_profile(profile_path)),
    ]
    problems = []
    for source, read in layers:
        try:
            engine = read()
        except EngineSettingError as err:
            problems.append(err)
            continue
        if engine is not Engine.AUTO:
            return Choice(engine, source, tuple(problems))
    return Choice(
        Engine.TORCH if pytorch is PyTorch.USABLE else Engine.ORT, Source.DEFAULT, tuple(problems)
    )
