"""Deletes made by hand, each marked line one way: test_tempfiles_scan.py must find them all."""

import os
import shutil
from pathlib import Path

import tempfiles


def every_way(path: str) -> None:
    os.remove(path)  # scan
    os.unlink(path)  # scan
    Path(path).unlink(missing_ok=True)  # scan
    # Not deletes by hand: the helper itself, and a whole folder that ignores errors.
    tempfiles.remove(path)
    shutil.rmtree(path, ignore_errors=True)
