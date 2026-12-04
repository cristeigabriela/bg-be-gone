"""A byte count as text: the one way bg-be-gone says a size.

Binary units, labeled the way Windows Explorer labels them: a MB is 2^20
bytes, a GB 2^30. Every size the app shows goes through size_text, so one
file shows one size everywhere.

tests/test_bytesize_scan.py fails on a size formatted anywhere else.

NOTE: GLib.format_size counts 10^6 bytes to a MB, so a file reads about 5%
bigger there than here. Don't use it.

Standard library only, so the window, the worker and --setup can all import it.
"""

from __future__ import annotations

MIB = 1 << 20
GIB = 1 << 30


def size_text(n_bytes: float) -> str:
    """'4.4 MB', '928 MB', '1.9 GB': a decimal under 10 MB, where it still tells sizes apart."""
    if n_bytes >= GIB:
        return "%.1f GB" % (n_bytes / GIB)
    mib = max(n_bytes, 0) / MIB
    if mib >= 10:
        return "%d MB" % round(mib)
    return "%.1f MB" % mib
