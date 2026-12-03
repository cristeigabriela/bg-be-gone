"""A submodule imported only when a job needs it, as the real PyTorch imports many."""

from pathlib import Path

# The wheel this very file came from, read from the dist-info beside it.
INSTALLED_FROM = next(Path(__file__).parent.parent.glob("torch-*.dist-info")).name
