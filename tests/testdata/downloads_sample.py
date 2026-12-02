# Each kind of call test_download_scan.py must find, one per line from line 7.
# Never run: only parsed.
import requests


def downloads(url, urlopen, pooch, http, urllib):
    urllib.request.urlopen(url)
    urlopen(url)
    requests.get(url)
    pooch.retrieve(url, None)
    http.client.HTTPSConnection("example.invalid")
