"""Which engine the settings pick: the app setting, BGBG_ENGINE, then the profile."""

import json
import shutil
from pathlib import Path

import pytest

from engines.selection import (
    Engine,
    PyTorch,
    Source,
    UnknownEngineError,
    UnreadableSettingError,
    install_failure,
    read_setting,
    resolve,
    save_setting,
)

ENGINE_DATA = Path(__file__).parent / "testdata" / "engine"


@pytest.fixture
def layers(tmp_path):
    """resolve() over fixture files by name; None stands for a file that isn't there."""

    def run(setting=None, env="", profile=None):
        def path(name):
            return str(ENGINE_DATA / name if name else tmp_path / "absent.json")

        return resolve(
            settings_path=path(setting), environ={"BGBG_ENGINE": env}, profile_path=path(profile)
        )

    return run


@pytest.mark.parametrize(
    "profile, expected",
    [
        # What installers write: the engines put in. The variant and the
        # torch details are not the engine's business.
        ("profile-engines-torch-amd.json", Engine.TORCH),
        ("profile-engines-torch-nvidia.json", Engine.TORCH),
        ("profile-engines-ort.json", Engine.ORT),
        # What installs from before the list wrote: the one engine.
        ("profile-torch.json", Engine.TORCH),
        ("profile-ort.json", Engine.ORT),
    ],
    ids=["torch on amd", "torch on nvidia", "ort only", "old shape: torch", "old shape: ort"],
)
def test_the_profile_picks_the_engine_when_nothing_else_does(layers, profile, expected):
    choice = layers(profile=profile)
    assert (choice.engine, choice.source) == (expected, Source.PROFILE), (
        "with no setting and no BGBG_ENGINE, the installer's profile decides"
    )
    assert choice.problems == (), "a valid profile is not a problem"


@pytest.mark.parametrize(
    "profile",
    [
        # Every install and AppImage today.
        None,
        # A profile that only records the variant.
        "profile-no-engine.json",
    ],
    ids=["no profile", "no engine key"],
)
def test_without_an_engine_anywhere_or_pytorch_it_is_onnx_runtime(layers, profile):
    choice = layers(profile=profile)
    assert (choice.engine, choice.source) == (Engine.ORT, Source.DEFAULT), (
        "nothing names an engine, so the worker keeps the engine it has always used"
    )
    assert choice.problems == (), "an absent profile or key is normal, not a problem to log"


@pytest.mark.parametrize(
    "profile, problem",
    [
        # Not JSON at all.
        ("profile-not-json.json", UnreadableSettingError),
        # JSON, but not an object.
        ("profile-list.json", UnreadableSettingError),
        # Bytes that aren't UTF-8.
        ("profile-not-utf8.json", UnreadableSettingError),
        # An engine this build doesn't know.
        ("profile-unknown.json", UnknownEngineError),
        # An engine that isn't a string.
        ("profile-number.json", UnknownEngineError),
        # A list of engines with one this build doesn't know.
        ("profile-engines-unknown.json", UnknownEngineError),
        # A list with nothing installed.
        ("profile-engines-empty.json", UnknownEngineError),
        # "auto" is a preference, not an engine an installer puts in.
        ("profile-engines-auto.json", UnknownEngineError),
        # The list's key holding one string.
        ("profile-engines-string.json", UnknownEngineError),
    ],
    ids=[
        "not json",
        "not an object",
        "not utf-8",
        "unknown engine",
        "engine not a string",
        "unknown engine in the list",
        "empty list",
        "auto in the list",
        "list not a list",
    ],
)
def test_a_broken_profile_means_onnx_runtime_and_is_reported(layers, profile, problem):
    choice = layers(profile=profile)
    assert (choice.engine, choice.source) == (Engine.ORT, Source.DEFAULT), (
        "a profile that can't be used must not stop the worker from starting"
    )
    assert [type(p) for p in choice.problems] == [problem], (
        "the worker logs why the profile was skipped"
    )
    assert choice.problems[0].source is Source.PROFILE, "the problem names the profile"


@pytest.mark.parametrize(
    "setting, env, profile, expected",
    [
        # The in-app setting beats the environment...
        ("settings-torch.json", "ort", None, (Engine.TORCH, Source.SETTING)),
        # ...and the profile.
        ("settings-ort.json", "", "profile-torch.json", (Engine.ORT, Source.SETTING)),
        # "auto" in the app hands the choice to the environment.
        ("settings-auto.json", "torch", "profile-ort.json", (Engine.TORCH, Source.ENV)),
        # The environment beats the profile.
        (None, "ort", "profile-torch.json", (Engine.ORT, Source.ENV)),
        # "auto" in the environment hands it to the profile.
        (None, "auto", "profile-torch.json", (Engine.TORCH, Source.PROFILE)),
        # The environment is read the way people type it.
        (None, " Torch ", None, (Engine.TORCH, Source.ENV)),
    ],
    ids=[
        "setting beats env",
        "setting beats profile",
        "auto setting defers to env",
        "env beats profile",
        "auto env defers to profile",
        "env ignores case and spaces",
    ],
)
def test_the_first_layer_with_an_opinion_wins(layers, setting, env, profile, expected):
    choice = layers(setting=setting, env=env, profile=profile)
    assert (choice.engine, choice.source) == expected, (
        "precedence is the in-app setting, then BGBG_ENGINE, then the profile"
    )


def test_json_nested_too_deep_to_parse_is_an_unreadable_profile(tmp_path):
    """json raises RecursionError here, not ValueError; it must not reach the worker."""
    deep = tmp_path / "profile.json"
    deep.write_text("[" * 100_000)  # generated: far past any recursion limit
    choice = resolve(
        settings_path=str(tmp_path / "absent.json"), environ={}, profile_path=str(deep)
    )
    assert choice.engine is Engine.ORT, "the worker still starts on ONNX Runtime"
    assert [type(p) for p in choice.problems] == [UnreadableSettingError], (
        "and the profile is reported as unreadable"
    )


def test_bgbg_profile_points_at_another_profile(tmp_path):
    """Packagers and tests can name the profile, as BGBG_GPU_ENV names gpu.env."""
    choice = resolve(
        settings_path=str(tmp_path / "absent.json"),
        environ={"BGBG_PROFILE": str(ENGINE_DATA / "profile-torch.json")},
    )
    assert (choice.engine, choice.source) == (Engine.TORCH, Source.PROFILE), (
        "the profile BGBG_PROFILE names is the one read"
    )


def test_a_broken_layer_hands_the_choice_to_the_next_one(layers):
    choice = layers(env="cuda", profile="profile-torch.json")
    assert (choice.engine, choice.source) == (Engine.TORCH, Source.PROFILE), (
        "an unusable BGBG_ENGINE has no opinion, so the profile still decides"
    )
    assert [p.source for p in choice.problems] == [Source.ENV], "and the bad value is reported"


def test_the_engine_setting_is_saved_without_losing_other_settings(tmp_path):
    """The Engine row writes settings.json; resolve() must read it back as
    the first layer, and whatever else the file holds stays."""
    path = tmp_path / "config" / "settings.json"
    path.parent.mkdir()
    shutil.copy(ENGINE_DATA / "settings-other-keys.json", path)
    save_setting(Engine.TORCH, str(path))
    assert read_setting(str(path)) is Engine.TORCH, "the row shows what it saved"
    choice = resolve(settings_path=str(path), environ={}, profile_path=str(tmp_path / "none.json"))
    assert (choice.engine, choice.source) == (Engine.TORCH, Source.SETTING), (
        "the saved setting is the first layer resolve() reads"
    )
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["theme"] == "dark", "other keys are kept"


@pytest.mark.parametrize(
    "profile",
    [
        # No installer profile: a dev checkout, or an AppImage.
        pytest.param(None, id="no-profile"),
        # A profile that only records the variant.
        pytest.param("profile-no-engine.json", id="no-engine-key"),
    ],
)
def test_with_nothing_named_pytorch_is_preferred_when_installed(tmp_path, profile):
    path = str(ENGINE_DATA / profile) if profile else str(tmp_path / "absent.json")
    choice = resolve(
        settings_path=str(tmp_path / "absent.json"),
        environ={},
        profile_path=path,
        pytorch=PyTorch.USABLE,
    )
    assert (choice.engine, choice.source) == (Engine.TORCH, Source.DEFAULT), (
        "Automatic prefers PyTorch; ONNX Runtime is the fallback"
    )


@pytest.mark.parametrize(
    "profile, expected",
    [
        # Enable-PyTorch.ps1 failed and said why.
        pytest.param(
            "profile-torch-failed.json",
            "PyTorch can't run BiRefNet on this GPU: no HIP device. Update the graphics "
            "driver and retry; DirectML keeps running BiRefNet meanwhile.",
            id="failed",
        ),
        # PyTorch went in, or was never asked for: nothing failed.
        pytest.param("profile-engines-torch-amd.json", None, id="torch-installed"),
        pytest.param("profile-engines-ort.json", None, id="ort-only"),
        # No profile, or one that can't be read: resolve() reports that, not this.
        pytest.param(None, None, id="no-profile"),
        pytest.param("profile-not-json.json", None, id="not-json"),
    ],
)
def test_the_profile_says_why_adding_pytorch_failed(tmp_path, profile, expected):
    path = str(ENGINE_DATA / profile) if profile else str(tmp_path / "absent.json")
    assert install_failure(path) == expected


def test_a_profile_without_pytorch_still_wins_over_the_preference(tmp_path):
    """The installer put ONNX Runtime alone in; a torch found anyway isn't one it vouched for."""
    choice = resolve(
        settings_path=str(tmp_path / "absent.json"),
        environ={},
        profile_path=str(ENGINE_DATA / "profile-engines-ort.json"),
        pytorch=PyTorch.USABLE,
    )
    assert (choice.engine, choice.source) == (Engine.ORT, Source.PROFILE)
