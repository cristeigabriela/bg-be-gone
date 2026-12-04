"""download.ask, the app's way to read something small: a header, a redirect, a short document.

It runs against tests/releaseserver.py, a stand-in GitHub on this machine.
"""

from __future__ import annotations

import urllib.error
from collections.abc import Iterator
from http import HTTPMethod, HTTPStatus

import pytest

import download
from releaseserver import METAINFO, REPO, ReleaseServer

SETUP = "bg-be-gone-1.6.0-win64-setup.exe"
SETUP_BYTES = 180_870_927
NOTES = b"<component><releases/></component>"


@pytest.fixture
def release() -> Iterator[ReleaseServer]:
    server = ReleaseServer("v1.6.0", {}, sizes={SETUP: SETUP_BYTES}, metainfo=NOTES)
    yield server
    server.close()


def test_a_kept_redirect_is_the_answer(release):
    answer = download.ask(
        f"{release.origin}/{REPO}/releases/latest", redirect=download.Redirect.KEEP
    )
    assert answer.status == HTTPStatus.FOUND
    assert answer.headers["Location"] == f"/{REPO}/releases/tag/v1.6.0"
    assert release.requests == [f"GET /{REPO}/releases/latest"], "the redirect isn't followed"


def test_a_followed_redirect_answers_from_where_it_led(release):
    answer = download.ask(f"{release.origin}/{REPO}/releases/latest")
    assert answer.status == HTTPStatus.OK
    assert answer.body == b"<html>the release's page</html>"


def test_a_head_reads_the_headers_and_no_body(release):
    url = f"{release.origin}/{REPO}/releases/download/v1.6.0/{SETUP}"
    answer = download.ask(url, method=HTTPMethod.HEAD)
    assert answer.headers["Content-Length"] == str(SETUP_BYTES)
    assert answer.body == b""
    assert release.requests == [f"HEAD /{REPO}/releases/download/v1.6.0/{SETUP}"]


def test_a_body_within_its_cap_is_read_whole(release):
    answer = download.ask(f"{release.origin}/{REPO}/v1.6.0/{METAINFO}", max_bytes=len(NOTES))
    assert answer.body == NOTES


def test_a_body_past_its_cap_is_refused(release):
    with pytest.raises(download.TooLargeError):
        download.ask(f"{release.origin}/{REPO}/v1.6.0/{METAINFO}", max_bytes=len(NOTES) - 1)


def test_an_error_status_raises(release):
    with pytest.raises(urllib.error.HTTPError) as raised:
        download.ask(f"{release.origin}/{REPO}/releases/download/v1.6.0/nothing.exe")
    assert raised.value.code == HTTPStatus.NOT_FOUND


def test_it_sends_the_app_s_user_agent_and_nothing_else_of_ours(release):
    download.ask(f"{release.origin}/{REPO}/releases/latest", redirect=download.Redirect.KEEP)
    (headers,) = release.headers
    assert headers["User-Agent"] == "bg-be-gone", "the app's name, no version"
    ours = set(headers) - {"Host", "User-Agent", "Accept-Encoding", "Connection"}
    assert not ours, f"only HTTP's own headers go with it, not {ours}"
