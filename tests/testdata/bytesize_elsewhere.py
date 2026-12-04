"""Sizes formatted outside bytesize.py, each line one way: test_bytesize_scan.py must find them all.

Each marked line ends in a comment naming the finding the scan reports for it.
"""

from gi.repository import GLib

MIB = 1 << 20


def every_way(done: int, total: int, rate: float) -> list[str]:
    iec = GLib.FormatSizeFlags.IEC_UNITS
    return [
        GLib.format_size(total),  # scan: GLib.format_size called
        GLib.format_size_full(total, iec),  # scan: GLib.format_size called
        f"{done // MIB} MB",  # scan: a number labeled by hand
        f"{rate / MIB:.1f} MB/s",  # scan: a number labeled by hand
        f"{total / MIB:.0f}MiB",  # scan: a number labeled by hand
        "%d of %d MB" % (done // MIB, total // MIB),  # scan: a number labeled by hand
        "%.1f GB" % (total / (1 << 30)),  # scan: a number labeled by hand
        "{} KB".format(done // 1024),  # noqa: UP032  # scan: a number labeled by hand
        # Not sizes: a word that only looks like a unit, and prose with a number in it.
        f"{done} MBps of {total} bytes",
        "a 4 MB test-size model",
    ]
