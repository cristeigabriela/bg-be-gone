"""Count how many frame files an animation writer holds open at once.

Usage: python open_frames_probe.py <src/bgbg> <folder> <png|gif|webp> <frames>

Writes <frames> small frame PNGs into <folder>, assembles them with the
worker's own writer, and prints the most frame files that were open at the
same moment, as {"most_open": N}. A writer that opens every frame before it
encodes runs out of file handles on a long animation.
"""

import builtins
import json
import os
import sys

sys.path.insert(0, sys.argv[1])
import worker  # noqa: E402  (prepares the process first, as the worker does)
import formats  # noqa: E402
from PIL import Image  # noqa: E402

FOLDER, KIND, FRAMES = sys.argv[2], sys.argv[3], int(sys.argv[4])
FORMATS = {"png": formats.PNG, "gif": formats.GIF, "webp": formats.WEBP}
# Each frame differs, so no writer merges two of them into one.
SIDE = 16

paths = []
for i in range(FRAMES):
    path = os.path.join(FOLDER, "f%05d.png" % i)
    Image.new("RGBA", (SIDE, SIDE), (i % 256, i // 256, 128, 255)).save(path)
    paths.append(path)

frame_files = {os.path.normcase(p) for p in paths}
open_now = set()
most_open = 0
real_open = builtins.open


class _Tracked:
    """A frame file that counts itself open until it's closed."""

    def __init__(self, f, key):
        self._f, self._key = f, key
        open_now.add(key)

    def close(self):
        open_now.discard(self._key)
        self._f.close()

    def __getattr__(self, name):
        return getattr(self._f, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def tracking_open(file, mode="r", *args, **kwargs):
    global most_open
    f = real_open(file, mode, *args, **kwargs)
    key = os.path.normcase(os.fspath(file)) if isinstance(file, (str, os.PathLike)) else None
    if key in frame_files:
        f = _Tracked(f, (key, id(f)))
        most_open = max(most_open, len(open_now))
    return f


builtins.open = tracking_open
worker._write_animation(
    worker._Frames(paths, [40] * FRAMES, 0),
    os.path.join(FOLDER, "out." + KIND),
    FORMATS[KIND],
    formats.Alpha.TRANSPARENT,
)
builtins.open = real_open
print(json.dumps({"most_open": most_open}))
