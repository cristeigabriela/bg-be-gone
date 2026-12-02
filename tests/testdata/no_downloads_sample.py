# Calls test_download_scan.py must not count as downloads. Never run: only parsed.


def counts(window):
    # A local named like a network module, as automation.py's request table is.
    requests = window.requests
    return requests.live_count()
