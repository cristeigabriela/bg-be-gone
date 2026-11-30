"""The Linux worker never runs its GPU as another gfx target, whatever the session exports."""

import os

import pytest

from plat import linux


@pytest.mark.parametrize(
    "environ, dropped",
    [
        # The usual advice for an unsupported card: one override for every GPU.
        ({"HSA_OVERRIDE_GFX_VERSION": "10.3.0", "HOME": "/home/u"}, ["HSA_OVERRIDE_GFX_VERSION"]),
        # ROCm's per-device form, one per GPU index.
        (
            {"HSA_OVERRIDE_GFX_VERSION_0": "10.3.0", "HSA_OVERRIDE_GFX_VERSION_1": "11.0.0"},
            ["HSA_OVERRIDE_GFX_VERSION_0", "HSA_OVERRIDE_GFX_VERSION_1"],
        ),
        # Nothing to drop.
        ({"HOME": "/home/u"}, []),
    ],
    ids=["one for every gpu", "per device", "none set"],
)
def test_every_gfx_override_is_dropped(environ, dropped):
    env = dict(environ)
    assert linux._drop_gfx_overrides(env) == dropped, "the worker logs what it ignored"
    assert not [k for k in env if k.startswith("HSA_OVERRIDE_GFX_VERSION")], "none is left"
    assert env.get("HOME") == environ.get("HOME"), "nothing else is touched"


def test_neither_the_session_nor_gpu_env_can_set_one(monkeypatch):
    """prepare_process drops an override after gpu.env is read, before the GPU runtime loads."""
    monkeypatch.setenv("HSA_OVERRIDE_GFX_VERSION", "10.3.0")  # from the session

    def gpu_env_sets_one():
        os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION_0", "10.3.0")

    seen = {}
    monkeypatch.setattr(linux, "_load_gpu_env", gpu_env_sets_one)
    monkeypatch.setattr(
        linux, "_check_rocm_arch", lambda: seen.setdefault("at_check", dict(os.environ))
    )
    monkeypatch.setattr(linux, "_ensure_gpu_libs", lambda: None)
    linux.prepare_process()
    leftover = [k for k in seen["at_check"] if k.startswith("HSA_OVERRIDE_GFX_VERSION")]
    assert leftover == [], "the ROCm check, and everything after it, sees no override"
