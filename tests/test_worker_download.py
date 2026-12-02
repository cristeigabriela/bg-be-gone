"""A model's first download, as the window sees it.

Each test downloads rembg's smallest model (u2netp, ~4.5 MB) into an empty
folder, from a stand-in server on this machine (modelserver.py), never from
GitHub. The stand-in serves the suite's own copy of u2netp, so the cut-out
after the download is real.
"""

import enum
import os
import sys
from pathlib import Path

import pytest

from modelserver import Body, ModelServer
from resumeserver import Connection, Pace, ResumeServer
from workerpipe import TESTDATA, WORKER

LAUNCHER = TESTDATA / "local_download_worker.py"
# What the window says when a model's server can't be reached (worker.describe_error).
NO_INTERNET = (
    "No internet connection. The model is downloaded once, on its first use: connect and try again."
)


@pytest.fixture(scope="session")
def u2netp() -> Path:
    """The suite's u2netp: in CI, the cached copy in U2NET_HOME.

    Only a cache miss downloads it, as test_worker.py's first cut-out would.
    """
    from rembg.sessions.u2netp import U2netpSession

    return Path(U2netpSession.download_models())


@pytest.fixture
def serve_u2netp(u2netp):
    """Start stand-in servers of u2netp; every one is closed after the test."""
    servers = []

    def serve(body: Body) -> ModelServer:
        server = ModelServer(u2netp, body)
        servers.append(server)
        return server

    yield serve
    for server in servers:
        server.close()


class WorkerPace(enum.Enum):
    """How soon the worker's downloads give up on a connection (download.PACE)."""

    REAL = "real"  # 15 s
    FAST = "fast-pace"  # about a second, for a server whose connections stall


def start_downloading(
    start_worker,
    server: ModelServer | ResumeServer,
    models: Path,
    pace: WorkerPace = WorkerPace.REAL,
):
    """A worker with no models in `models` yet, which downloads them from `server`."""
    command = [sys.executable, str(LAUNCHER), str(WORKER.parent), server.url]
    if pace is WorkerPace.FAST:
        command.append(pace.value)
    return start_worker(dict(os.environ, U2NET_HOME=str(models)), command=command)


def single_cutout(tmp_path):
    """A cut-out of the test subject with u2netp, which the worker must download first."""
    return {
        "op": "single",
        "model": "u2netp",
        "input": str(TESTDATA / "subject.png"),
        "output": str(tmp_path / "out.png"),
    }


def test_the_first_use_of_a_model_reports_its_download(start_worker, serve_u2netp, tmp_path):
    """The status said "Loading…" through a ~1 GB download, with no size or progress."""
    server = serve_u2netp(Body.WHOLE)
    worker = start_downloading(start_worker, server, tmp_path / "models")
    reply, seen = worker.ask(single_cutout(tmp_path), until={"done_single", "error"})
    assert reply["type"] == "done_single", "the cut-out still succeeds: %s" % reply.get("message")
    assert server.requests == ["/u2netp.onnx"], "the model came from the stand-in, once"
    downloads = [r for r in seen if r.get("type") == "download"]
    assert downloads, "the download is reported while it runs"
    last = downloads[-1]
    assert last["model"] == "u2netp", "the report names the model"
    assert last["total"] == len(server.data), "the report has the size in bytes"
    assert last["done"] == last["total"], "the last report is the finished download"


def test_a_cancel_stops_a_first_download_and_leaves_no_model(start_worker, serve_u2netp, tmp_path):
    """Cancel did nothing during a download; the user waited out ~1 GB."""
    models = tmp_path / "models"
    # Slow, so the download is still running when the cancel arrives.
    server = serve_u2netp(Body.SLOW)
    worker = start_downloading(start_worker, server, models)
    rid = worker.send(single_cutout(tmp_path))
    while True:
        reply = worker.next_reply()
        if reply.get("type") == "download":
            worker.write({"op": "cancel", "id": rid})
        if reply.get("type") in ("done_single", "canceled", "error"):
            break
    assert reply["type"] == "canceled", "the download stops: %s" % reply
    assert server.requests == ["/u2netp.onnx"], "the model came from the stand-in, once"
    # Files only: rembg 2.0.88 keeps a model in <home>/models/<name>/, a folder
    # pooch makes before it downloads, and that folder is no model.
    left = [p for p in models.rglob("*") if p.is_file()]
    assert left == [], "neither the model nor a partial download is left"


@pytest.mark.parametrize(
    "body",
    [
        # The connection drops before the length it announced; the MD5 notices.
        pytest.param(Body.CUT_SHORT_SIZED, id="cut-short-sized"),
        # No length to check against, as in CI's failures: only the MD5 notices.
        pytest.param(Body.CUT_SHORT_UNSIZED, id="cut-short-unsized"),
    ],
)
def test_a_download_cut_short_says_so_and_leaves_no_model(
    start_worker, serve_u2netp, tmp_path, body
):
    """A cut-off download said "Something went wrong: MD5 hash of downloaded file…"."""
    models = tmp_path / "models"
    worker = start_downloading(start_worker, serve_u2netp(body), models)
    reply, _seen = worker.ask(single_cutout(tmp_path), until={"done_single", "error"})
    assert reply["type"] == "error", "a damaged model never runs: %s" % reply
    assert reply["message"] == (
        "The u2netp model's download was cut off or damaged, so none of it was kept. Try again."
    ), "the window names the model and the damage, and says what to do"
    left = [p for p in models.rglob("*") if p.is_file()]
    assert left == [], "neither the model nor a partial download is left"


# The first connection's bytes before it goes silent.
FAST_PART = 256 << 10


def test_a_first_download_that_stalls_resumes_and_the_cutout_runs(start_worker, u2netp, tmp_path):
    """A connection that went silent failed the job after 30 s, as if there were no internet."""
    connections = [Connection(Pace.STALL, fast=FAST_PART), Connection(Pace.WHOLE)]
    server = ResumeServer(u2netp.name, u2netp.read_bytes(), connections)
    try:
        worker = start_downloading(start_worker, server, tmp_path / "models", WorkerPace.FAST)
        reply, seen = worker.ask(single_cutout(tmp_path), until={"done_single", "error"})
    finally:
        server.close()
    assert reply["type"] == "done_single", "the cut-out still succeeds: %s" % reply.get("message")
    assert [r.range for r in server.requests] == [None, f"bytes={FAST_PART}-"], (
        "the second connection asks for the rest"
    )
    last = [r for r in seen if r.get("type") == "download"][-1]
    assert last["done"] == last["total"] == len(server.data), "the last report is the whole model"


def test_a_server_that_answers_404_is_not_called_offline(start_worker, u2netp, tmp_path):
    """The server answered, so the network is fine: the error names what it said."""
    # It serves another name, so u2netp's path answers 404.
    server = ResumeServer("other.onnx", b"", [Connection(Pace.WHOLE)])
    try:
        worker = start_downloading(start_worker, server, tmp_path / "models")
        reply, _seen = worker.ask(single_cutout(tmp_path), until={"done_single", "error"})
    finally:
        server.close()
    assert reply["type"] == "error", reply
    assert reply["message"] != NO_INTERNET, "a 404 isn't offline"
    assert reply["message"].startswith("Something went wrong: "), reply["message"]
    assert "404" in reply["message"], "the error says what the server answered"
