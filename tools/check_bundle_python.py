"""Check that a release's Python has every module it ships, and reaches GitHub over HTTPS.

Run it with the release's own Python, once the release is built. release.yml
runs it on both releases, and packaging.yml on the Windows one:

    dist\\BgBeGone\\bin\\python.exe -I tools\\check_bundle_python.py
    PYTHONHOME=squashfs-root/usr squashfs-root/usr/bin/python3 tools/check_bundle_python.py

The AppImage's Python builds most of the stdlib's modules, ``_ssl`` included,
into libpython, so its ``lib-dynload`` holds few or none.

It fails when:

- **a shipped extension module doesn't import:** a ``lib-dynload`` module
  whose DLLs the bundle left out ("DLL load failed"). 1.5.0 shipped ``_ssl``
  without OpenSSL's DLLs, so its update check could never reach GitHub;
- **the default SSL context has no certificates to verify against;**
- **the update check fails:** ``updates.fetch_latest`` against github.com,
  the same request the window sends. ``--offline`` skips it.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.machinery
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src" / "bgbg"))


@dataclass(frozen=True)
class ImportFailure:
    """A shipped extension module that doesn't import."""

    module: str
    reason: str

    def __str__(self) -> str:
        return f"{self.module} doesn't import: {self.reason}"


def lib_dynload() -> Path:
    """The interpreter's own lib-dynload folder, from sys.path."""
    for entry in sys.path:
        path = Path(entry)
        if path.name == "lib-dynload" and path.is_dir():
            return path
    raise SystemExit(f"::error::{sys.executable} has no lib-dynload folder on sys.path")


def extension_modules(folder: Path) -> list[str]:
    """Each extension module in ``folder``, by the name it imports as."""
    suffixes = tuple(importlib.machinery.EXTENSION_SUFFIXES)
    return sorted(f.name.split(".", 1)[0] for f in folder.iterdir() if f.name.endswith(suffixes))


def import_failures(modules: list[str]) -> list[ImportFailure]:
    found = []
    for module in modules:
        try:
            importlib.import_module(module)
        except ImportError as err:
            found.append(ImportFailure(module, str(err)))
    return found


def ca_certificates() -> str | None:
    """What the default SSL context verifies against; None when it has nothing.

    A context that only names a folder (OpenSSL's ``capath``) loads from it
    per lookup, so that folder counts when it exists.
    """
    import ssl

    context = ssl.create_default_context()
    count = context.cert_store_stats()["x509_ca"]
    if count:
        return f"{count} CA certificates loaded"
    capath = ssl.get_default_verify_paths().capath
    if capath and Path(capath).is_dir():
        return f"the CA folder {capath}"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check that a release's Python has every module it ships, and HTTPS."
    )
    parser.add_argument(
        "--offline", action="store_true", help="skip the update check against github.com"
    )
    args = parser.parse_args(argv)
    print(f"Python {sys.version} at {sys.executable}")

    folder = lib_dynload()
    modules = extension_modules(folder)
    failures = import_failures(modules)
    for failure in failures:
        print(f"::error::{failure}")
    print(f"{len(modules) - len(failures)} of {len(modules)} modules in {folder} import")
    if failures:
        return 1

    # Only now: with a module's DLL missing, the list above names it, where
    # importing ssl (or updates, through download) first would stop at a traceback.
    import ssl

    import updates

    print(f"{ssl.OPENSSL_VERSION}; default verify paths: {ssl.get_default_verify_paths()}")
    certificates = ca_certificates()
    if certificates is None:
        print("::error::the default SSL context has no CA certificates to verify against")
        return 1
    print(f"The default SSL context verifies against {certificates}")

    if args.offline:
        return 0
    endpoints = updates.Endpoints(updates.GITHUB, updates.RAW)
    try:
        latest = updates.fetch_latest(endpoints)
    except updates.UpdateError as err:
        print(f"::error::the update check failed: {err}")
        return 1
    print(f"The update check reached {endpoints.latest()}: the latest release is {latest.tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
