"""Run the worker with its model downloads served by a stand-in on this machine.

Usage: python local_download_worker.py <src/bgbg> <server URL>

rembg downloads each model from a fixed GitHub URL through pooch.retrieve.
This asks <server URL>/<the file's name> instead (tests/modelserver.py). Only
the address changes: pooch's download and hash check, and the worker's
reports, all run as they do for a real download.
"""

import os
import sys
from urllib.parse import urlsplit

sys.path.insert(0, sys.argv[1])
import worker  # noqa: E402  (prepares the process first, as the worker does)
import pooch  # noqa: E402

SERVER = sys.argv[2]
real_retrieve = pooch.retrieve


def retrieve_from_server(url, *args, **kwargs):
    name = os.path.basename(urlsplit(url).path)
    return real_retrieve(f"{SERVER}/{name}", *args, **kwargs)


pooch.retrieve = retrieve_from_server
worker.main()
