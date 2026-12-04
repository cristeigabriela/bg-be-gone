"""No URL in src/ is opened around download.py.

Every download goes through download.fetch, which resumes a connection that
stalls or crawls. A download over a connection of its own fails for good on
one timeout, as Segment's and rembg's did. This scan fails on any call
outside download.py that opens a URL.

A small read, such as the update check's redirect, metainfo and HEAD, goes
through download.ask: one connection, fetch's stall timeout, the app's
User-Agent, and a cap on the body, so a file can't pass as a small read.

rembg calls pooch from its own code, outside src/: test_download_resume.py
and test_worker_download.py cover that route.
"""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src" / "bgbg"
TESTDATA = Path(__file__).parent / "testdata"
# The one module that may open URLs.
HELPER = SRC / "download.py"

# Calls that open a URL, by the name they're called by.
FUNCTIONS = {"urlopen", "urlretrieve", "build_opener", "HTTPConnection", "HTTPSConnection"}
# Modules whose every call goes over the network, and pooch's downloads.
MODULES = {"requests", "httpx", "aiohttp", "urllib3"}
POOCH = {"retrieve", "create"}


def dotted(node: ast.expr) -> list[str]:
    """`a.b.c` as ["a", "b", "c"]; [] for a call on anything but a name."""
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        head = dotted(node.value)
        return [*head, node.attr] if head else []
    return []


def imported(tree: ast.Module) -> set[str]:
    """The names `tree` binds by importing a module: "requests" for `import requests`."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
    return names


def downloads_in(path: Path) -> list[str]:
    """Each call in `path` that opens a URL, as "line: name"."""
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    # Only an imported module counts: a local `requests` may be anything.
    network_modules = MODULES & imported(tree)
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = dotted(node.func)
        if not name:
            continue
        opens_url = (
            name[-1] in FUNCTIONS
            or name[0] in network_modules
            or (name[0] == "pooch" and name[-1] in POOCH)
        )
        if opens_url:
            found.append(f"{node.lineno}: {'.'.join(name)}")
    return found


def test_the_scan_sees_each_kind_of_download():
    """A scan that finds nothing must be because there's nothing, not because it's blind."""
    assert downloads_in(TESTDATA / "downloads_sample.py") == [
        "7: urllib.request.urlopen",
        "8: urlopen",
        "9: requests.get",
        "10: pooch.retrieve",
        "11: http.client.HTTPSConnection",
    ]


def test_the_scan_ignores_a_local_named_like_a_network_module():
    assert downloads_in(TESTDATA / "no_downloads_sample.py") == [], (
        "only an imported requests goes over the network"
    )


MODULES_BUT_HELPER = [
    pytest.param(path, id=path.relative_to(SRC).as_posix())
    for path in sorted(SRC.rglob("*.py"))
    if path != HELPER
]


@pytest.mark.parametrize("module", MODULES_BUT_HELPER)
def test_no_module_downloads_around_the_helper(module: Path):
    assert downloads_in(module) == [], (
        f"{module.relative_to(SRC)} opens a URL itself: download a file through download.fetch "
        "(or download.rembg_downloads for rembg), which resumes a stalled connection; "
        "read a header, a redirect or a short document through download.ask, "
        "which caps the body and sends the app's User-Agent"
    )
