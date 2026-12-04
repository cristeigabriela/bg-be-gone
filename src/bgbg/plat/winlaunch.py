"""Start bg-be-gone on Windows.

Shortcuts, "Open with" and Setup all run MSYS2's windowless interpreter on
this file::

    <gtk>\\bin\\pythonw.exe <app>\\plat\\winlaunch.py [--install=<folder>] [FILE]

It tells the app where its worker and icon are, then runs the app in this
same process. Every path comes from where this file and the interpreter are,
so nothing is expanded or re-quoted on the way: a folder named "José" or
"%TEMP%" reaches the app as it is.

GTK itself gets no paths from here. MSYS2's GLib, GTK and gdk-pixbuf find
their typelibs, schemas, loaders and data next to their own DLLs, and on
Windows GLib's g_getenv() expands %VAR% inside a variable's value, so a
GSETTINGS_SCHEMA_DIR under a "%TEMP%" folder would point somewhere else.

- The release bundle needs no argument. The interpreter's bin\\ sits in the
  bundle, the app in app\\src\\bgbg, the worker in worker\\.
- A source install runs the checkout's copy and names its install folder,
  where the worker and the app icon live; install.ps1 records the rest in
  that folder's bg-be-gone-install.json.

The app learns what kind of install it is from here (updates.py): a release,
a test build or a source install. A source install's version is left to the
app, which takes the one its code carries: install.ps1 recorded the
checkout's version once, and a later pull moves the code on.

A release also names its own folder (BGBG_INSTALL_DIR), where the app finds
the metainfo it ships and the version Setup replaced, and which keys its
update history (whatsnew.py).

The release bundle is Setup's runtime folder, which an upgrade replaces by
renaming it aside and renaming the new one in. So the launcher holds the
bundle's versions.json open for as long as the app runs: Windows then
refuses that rename, and Setup waits for the app to close (hold_runtime).
"""

import json
import os
import sys
from enum import Enum

_INSTALL_FLAG = "--install="
_MANIFEST = "bg-be-gone-install.json"
_VERSIONS = "versions.json"

# Set on a start this launcher hands over to (relaunch): the handle of a
# pipe to close once the new process holds the runtime. Launcher plumbing,
# removed from the environment before the app starts.
_HANDOFF_ENV = "BGBG_LAUNCH_HANDOFF"

# PE header offsets (Microsoft's PE format), for comparing a loaded image
# with its file. The loader rewrites ImageBase in memory, and nothing else.
_PE_POINTER = 0x3C
_PE_SIGNATURE_SIZE = 4
_COFF_HEADER_SIZE = 20
_SIZE_OF_HEADERS = 60
_IMAGE_BASE = {0x10B: (28, 4), 0x20B: (24, 8)}  # optional header magic: (offset, size)

# updates.InstallKind's values, spelled out: this runs before the app's
# modules can be imported. tests/test_winlaunch.py checks they agree.
RELEASE = "windows-release"
TEST_BUILD = "windows-test"  # package-windows.ps1 -TestName
SOURCE = "windows-source"
KINDS = (RELEASE, TEST_BUILD, SOURCE)
# whatsnew.INSTALL_DIR_ENV, spelled out for the same reason.
INSTALL_DIR_ENV = "BGBG_INSTALL_DIR"


class LaunchError(Exception):
    """The install this launcher was pointed at can't be started."""


class Runtime(Enum):
    """What this process found when it took hold of the release bundle."""

    # Every program and library it loaded is the bundle's current file.
    CURRENT = "current"
    # An upgrade swapped the bundle between this process's start and its
    # hold: it runs the old interpreter, and must start again from the new.
    REPLACED = "replaced"


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as err:
        raise LaunchError(f"can't read {path}: {err}") from err


def layout(argv, script=__file__, interpreter=sys.executable):
    """Where everything is, and the arguments left for the app.

    Args:
        argv: this process's arguments, including any ``--install=`` flag.
        script: this file; its folder's parent is the app's source folder.
        interpreter: the frontend's pythonw.exe; its folder's parent is
            GTK's prefix (MSYS2's ucrt64, or the bundle).

    Returns:
        ``(paths, app_argv)``: a dict of the places below, and argv without
        the flag.
    """
    app_dir = os.path.dirname(os.path.dirname(os.path.abspath(script)))
    gtk_root = os.path.dirname(os.path.dirname(os.path.abspath(interpreter)))
    install = None
    app_argv = [argv[0]]
    for arg in argv[1:]:
        if arg.startswith(_INSTALL_FLAG) and install is None:
            install = arg[len(_INSTALL_FLAG) :]
        else:
            app_argv.append(arg)

    app_id = None
    variant = None
    bundle = None
    if install is None:  # the release bundle: one folder holds it all
        root = bundle = gtk_root
        versions = _read_json(os.path.join(root, _VERSIONS))
        version = versions.get("app")
        variant = versions.get("variant")
        kind = TEST_BUILD if versions.get("test_name") else RELEASE
    else:
        root = install
        manifest = _read_json(os.path.join(root, _MANIFEST))
        version = None  # the code's own (module doc)
        kind = SOURCE
        # install.ps1 -AppId: a second install that runs beside the usual one.
        app_id = manifest.get("app_id")
    paths = {
        "app": app_dir,
        "gtk": gtk_root,
        "worker_python": os.path.join(root, "worker", "python.exe"),
        # The hicolor theme folder that holds the app icon.
        "icons": os.path.join(root, "share", "icons"),
        "version": version,
        "app_id": app_id,
        "kind": kind,
        "variant": variant,
        # The release bundle Setup swaps on upgrade; None for a source install.
        "bundle": bundle,
    }
    return paths, app_argv


def image_matches_file(loaded, on_disk):
    """Whether a loaded program or library is the file now at its path.

    Both are the image's headers, as many bytes as its SizeOfHeaders: from
    memory and from the file. A rebuilt file differs in them (its time stamp
    at least), and the loader changes only ImageBase, which is skipped.
    """
    if len(on_disk) < len(loaded):
        return False
    pe = int.from_bytes(loaded[_PE_POINTER : _PE_POINTER + 4], "little")
    optional = pe + _PE_SIGNATURE_SIZE + _COFF_HEADER_SIZE
    magic = int.from_bytes(loaded[optional : optional + 2], "little")
    offset, size = _IMAGE_BASE[magic]
    start, end = optional + offset, optional + offset + size
    return loaded[:start] == on_disk[:start] and loaded[end:] == on_disk[end : len(loaded)]


def _loaded_images():
    """(path, base address) of each program and library in this process.

    The path is the one it loaded from. After its folder was renamed, the
    same path names whatever file is there now.
    """
    # Type checkers skip the rest off Windows, where ctypes has no WinDLL.
    assert sys.platform == "win32"
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GetModuleFileNameW.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    psapi.EnumProcessModules.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.HMODULE),
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    count = 256
    while True:
        modules = (wintypes.HMODULE * count)()
        needed = wintypes.DWORD()
        if not psapi.EnumProcessModules(
            kernel32.GetCurrentProcess(), modules, ctypes.sizeof(modules), ctypes.byref(needed)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        if needed.value <= ctypes.sizeof(modules):
            break
        count = needed.value // ctypes.sizeof(wintypes.HMODULE)
    name = ctypes.create_unicode_buffer(32768)
    for module in modules[: needed.value // ctypes.sizeof(wintypes.HMODULE)]:
        if kernel32.GetModuleFileNameW(module, name, len(name)):
            yield name.value, module


def stale_images(bundle, images=None):
    """The programs and libraries loaded from ``bundle`` that aren't its files now.

    Args:
        bundle: the release bundle's folder.
        images: (path, base address) pairs; by default this process's own.

    Returns:
        The paths, in load order.
    """
    import ctypes

    prefix = os.path.normcase(os.path.abspath(bundle)) + os.sep
    stale = []
    for path, base in _loaded_images() if images is None else images:
        if not os.path.normcase(path).startswith(prefix):
            continue
        pe = ctypes.c_uint32.from_address(base + _PE_POINTER).value
        optional = base + pe + _PE_SIGNATURE_SIZE + _COFF_HEADER_SIZE
        size = ctypes.c_uint32.from_address(optional + _SIZE_OF_HEADERS).value
        loaded = ctypes.string_at(base, size)
        try:
            with open(path, "rb") as f:
                on_disk = f.read(size)
        except OSError:
            on_disk = b""
        if not image_matches_file(loaded, on_disk):
            stale.append(path)
    return stale


def hold_runtime(bundle, environ):
    """Hold the bundle's versions.json open, so Setup can't swap the bundle out.

    Open read-only, sharing reading and writing but not deleting, which
    makes Windows refuse a rename of any folder above it. The file object
    must stay referenced for as long as the app runs.

    The swap could have happened between this process's start and the open:
    its interpreter would then be the old one, on the new one's code. So the
    images it loaded from the bundle are compared with the bundle's files.

    A start this launcher handed over to (relaunch) only closes the handoff.

    Returns:
        ``(file, Runtime)``, or ``(None, Runtime.CURRENT)`` when the bundle
        has no versions.json, as before Setup kept one.
    """
    try:
        # No `with`: the caller keeps it open while the app runs.
        held = open(os.path.join(bundle, _VERSIONS), "rb")
    except FileNotFoundError:
        return None, Runtime.CURRENT
    handoff = environ.pop(_HANDOFF_ENV, None)
    if handoff is not None:
        # Only relaunch, on Windows, sets it; type checkers then skip the rest off Windows.
        assert sys.platform == "win32"
        import _winapi

        # The launcher that started this one held the bundle until now.
        _winapi.CloseHandle(int(handoff))
        return held, Runtime.CURRENT
    if stale_images(bundle):
        return held, Runtime.REPLACED
    return held, Runtime.CURRENT


def relaunch(argv, environ):
    """Start this launch again from the bundle's current interpreter, then end.

    The new process gets the write end of a pipe; it closes it once it holds
    the bundle itself (hold_runtime), and this one holds it until then, so
    no swap fits in between.

    Args:
        argv: the new process's command line, its program first.
        environ: its environment.

    Returns:
        This process's exit code.
    """
    # Type checkers skip the rest off Windows, where msvcrt and handle inheritance don't exist.
    assert sys.platform == "win32"
    import msvcrt
    import subprocess

    read_fd, write_fd = os.pipe()
    write_handle = msvcrt.get_osfhandle(write_fd)
    os.set_handle_inheritable(write_handle, True)
    startup = subprocess.STARTUPINFO()
    # Only the pipe is inherited, not every handle this process has open.
    startup.lpAttributeList = {"handle_list": [write_handle]}
    env = dict(environ)
    env[_HANDOFF_ENV] = str(write_handle)
    subprocess.Popen(argv, env=env, startupinfo=startup, close_fds=True)
    os.close(write_fd)
    # Ends when the new process closes its end, or ends itself.
    with os.fdopen(read_fd, "rb") as handoff:
        handoff.read()
    return 0


def environment(paths, environ):
    """The variables to set before the app starts, as a dict.

    Only variables Python code reads, plus PATH for the helper programs GLib
    starts; GLib would expand a '%' in anything else (see the module doc).
    """
    env = {
        "PATH": os.pathsep.join([os.path.join(paths["gtk"], "bin"), environ.get("PATH", "")]),
        "BGBG_WORKER": os.path.join(paths["app"], "worker.py"),
        "BGBG_ICON_DIR": paths["icons"],
        # A launcher setting wins, so a test or a developer can point elsewhere.
        "BGBG_VENV_PYTHON": environ.get("BGBG_VENV_PYTHON") or paths["worker_python"],
    }
    if paths["version"] and not environ.get("BGBG_VERSION"):
        env["BGBG_VERSION"] = paths["version"]
    if paths["app_id"] and not environ.get("BGBG_APP_ID"):
        env["BGBG_APP_ID"] = paths["app_id"]
    if not environ.get("BGBG_INSTALL_KIND"):
        env["BGBG_INSTALL_KIND"] = paths["kind"]
    if paths["variant"] and not environ.get("BGBG_VARIANT"):
        env["BGBG_VARIANT"] = paths["variant"]
    if paths["bundle"] and not environ.get(INSTALL_DIR_ENV):
        env[INSTALL_DIR_ENV] = paths["bundle"]
    return env


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    paths, app_argv = layout(argv)
    held = None
    if paths["bundle"]:
        held, runtime = hold_runtime(paths["bundle"], os.environ)
        if runtime is Runtime.REPLACED:
            return relaunch([sys.executable, *sys.orig_argv[1:]], os.environ)
    os.environ.update(environment(paths, os.environ))
    # The app's folder instead of this one, so `import plat` finds the package
    # and nothing imports windows.py by its bare name.
    sys.path[0] = paths["app"]
    sys.argv = app_argv
    import app

    try:
        return app.main()
    finally:
        if held is not None:
            held.close()


if __name__ == "__main__":
    sys.exit(main())
