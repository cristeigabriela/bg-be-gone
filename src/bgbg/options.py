"""The choices the window's rows offer: subjects, engines and backgrounds.

Each list holds (what the row shows, the value it stands for), in the
row's order, and a row's value is what settings.json remembers for it.
BG_SHORT_NAMES gives the Output button's shorter name for each background.
"""

from __future__ import annotations

from dataclasses import dataclass

import modelinfo
from engines import selection

# The anime Subject's value. It names ISNet Anime, the model it always ran,
# so saved settings keep loading; subject_model says which model it runs.
ANIME_SUBJECT = modelinfo.ISNET_ANIME

SUBJECTS = [
    ("General (objects, scenes)", "birefnet-general"),
    ("Person / portrait", "birefnet-portrait"),
    ("Anime / illustration", ANIME_SUBJECT),
    ("Fast (lower quality)", "u2net"),
]

# Why the anime Subject runs ISNet Anime instead of ToonOut, for its subtitle.
TOONOUT_NEEDS_PYTORCH = "ToonOut needs PyTorch"
TOONOUT_DIDNT_LOAD = "ToonOut didn't load"


@dataclass(frozen=True)
class SubjectModel:
    """The model a Subject runs, and why, when it isn't the Subject's first choice."""

    key: str
    why: str | None = None


def subject_model(
    subject: str, bg_engine: selection.Engine, toonout_engine: selection.Engine
) -> SubjectModel:
    """The model `subject` runs: for anime, ToonOut where PyTorch runs it, else ISNet Anime.

    Args:
        subject: a SUBJECTS value.
        bg_engine: the engine the worker runs BiRefNet on (ORT or TORCH).
        toonout_engine: the engine ToonOut's session was made on, else bg_engine.
            ONNX Runtime when it failed to load on PyTorch, and ISNet Anime ran.
    """
    if subject != ANIME_SUBJECT:
        return SubjectModel(subject)
    if toonout_engine is selection.Engine.TORCH:
        return SubjectModel(modelinfo.TOONOUT)
    if bg_engine is selection.Engine.TORCH:
        return SubjectModel(modelinfo.ISNET_ANIME, TOONOUT_DIDNT_LOAD)
    return SubjectModel(modelinfo.ISNET_ANIME, TOONOUT_NEEDS_PYTORCH)


CUSTOM_SUBJECT = "custom"  # the Subject entry that reveals the Model row
# Model > Advanced > Engine: what runs BiRefNet. Automatic leaves it to the
# install's profile, then ONNX Runtime (engines/selection.py).
ENGINES = [
    ("Automatic", selection.Engine.AUTO),
    ("ONNX Runtime", selection.Engine.ORT),
    ("PyTorch", selection.Engine.TORCH),
]


# The Output button's short name for each background.
BG_SHORT_NAMES = {
    "transparent": "Transparent",
    "blur": "Blur",
    "#ffffff": "White",
    "#000000": "Black",
    "#00b140": "Green screen",
    "custom": "Custom",
}
BGS = [
    ("Transparent", "transparent"),
    ("Blur background", "blur"),
    ("White", "#ffffff"),
    ("Black", "#000000"),
    ("Green screen", "#00b140"),
    ("Custom…", "custom"),
]
