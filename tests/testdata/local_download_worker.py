"""Run the worker with its model downloads served by a stand-in on this machine.

Usage: python local_download_worker.py <src/bgbg> <server URL> [fast-pace]

rembg downloads each model from a fixed GitHub URL through pooch.retrieve.
This asks <server URL>/<the file's name> instead (tests/modelserver.py or
tests/resumeserver.py). Only the address changes: the download, pooch's hash
check, and the worker's reports, all run as they do for a real download.

With fast-pace, a download gives up on a connection in about a second
(download.PACE), not 15 s.
"""

import os
import sys
from urllib.parse import urlsplit

sys.path.insert(0, sys.argv[1])
import worker  # noqa: E402  (prepares the process first, as the worker does)
import download  # noqa: E402
import pooch  # noqa: E402

SERVER = sys.argv[2]
FAST_PACE = "fast-pace"
real_retrieve = pooch.retrieve


def retrieve_from_server(url, *args, **kwargs):
    name = os.path.basename(urlsplit(url).path)
    return real_retrieve(f"{SERVER}/{name}", *args, **kwargs)


pooch.retrieve = retrieve_from_server
if sys.argv[3:] == [FAST_PACE]:
    download.PACE = download.DownloadPace(
        stall_s=1.0, window_s=0.25, crawl_factor=10.0, crawl_windows=3, reconnects=2
    )
worker.main()
