"""The choices the window's rows offer: subjects, engines and backgrounds.

Each list holds (what the row shows, the value it stands for), in the
row's order, and a row's value is what settings.json remembers for it.
BG_SHORT_NAMES gives the Output button's shorter name for each background.
"""

from engines import selection

SUBJECTS = [
    ("General (objects, scenes)", "birefnet-general"),
    ("Person / portrait", "birefnet-portrait"),
    ("Anime / illustration", "isnet-anime"),
    ("Fast (lower quality)", "u2net"),
]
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
