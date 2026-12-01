"""What each Subject runs: the anime one runs ToonOut where PyTorch runs it, else ISNet Anime."""

import pytest

import modelinfo
from engines.selection import Engine
from options import (
    ANIME_SUBJECT,
    SUBJECTS,
    TOONOUT_DIDNT_LOAD,
    TOONOUT_NEEDS_PYTORCH,
    SubjectModel,
    subject_model,
)


@pytest.mark.parametrize(
    "subject, bg_engine, toonout_engine, expected",
    [
        # PyTorch runs BiRefNet: the anime Subject runs ToonOut.
        pytest.param(
            ANIME_SUBJECT,
            Engine.TORCH,
            Engine.TORCH,
            SubjectModel(modelinfo.TOONOUT),
            id="pytorch",
        ),
        # ONNX Runtime does (no PyTorch, or the Engine setting): ISNet Anime, and why.
        pytest.param(
            ANIME_SUBJECT,
            Engine.ORT,
            Engine.ORT,
            SubjectModel(modelinfo.ISNET_ANIME, TOONOUT_NEEDS_PYTORCH),
            id="onnx-runtime",
        ),
        # PyTorch runs BiRefNet, but ToonOut's session fell back: its stand-in ran.
        pytest.param(
            ANIME_SUBJECT,
            Engine.TORCH,
            Engine.ORT,
            SubjectModel(modelinfo.ISNET_ANIME, TOONOUT_DIDNT_LOAD),
            id="toonout-fell-back",
        ),
        # The odd one out: every other Subject runs its own model on either engine.
        pytest.param(
            "birefnet-general",
            Engine.TORCH,
            Engine.TORCH,
            SubjectModel("birefnet-general"),
            id="general",
        ),
    ],
)
def test_a_subject_runs_the_model_its_engine_can(subject, bg_engine, toonout_engine, expected):
    assert subject_model(subject, bg_engine, toonout_engine) == expected, (
        "the row names, and the request asks for, the model that can run here"
    )


def test_the_anime_subject_keeps_its_saved_value():
    assert ("Anime / illustration", "isnet-anime") in SUBJECTS, (
        "settings.json remembers it by this value; a new one would forget the choice"
    )


def test_the_custom_picker_offers_no_model_only_pytorch_runs():
    assert modelinfo.TOONOUT not in modelinfo.PICKER_MODELS, (
        "picked there on ONNX Runtime, its stand-in would run under its name"
    )
