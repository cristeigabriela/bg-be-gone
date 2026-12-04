"""Where the Windows launcher finds GTK, the app and the worker, and how it
holds the release bundle against an upgrade's swap.

The path logic runs on every system; the hold and the stale-image check need
Windows. The real start through a shortcut is checked on Windows by
packaging/test-windows-launch.ps1.
"""

import json
import os
import shutil
import sys

import pytest

import updates
import whatsnew
from plat import winlaunch

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows file and loader rules")

# The folder names a user can give that a shell would rewrite: an accent, a
# space, and a literal %TEMP% that cmd.exe and WScript.Shell.Run would expand.
AWKWARD = ["Programmes de José", "%TEMP%"]


@pytest.fixture
def bundle(tmp_path):
    """An unzipped release bundle under awkward folder names."""
    root = tmp_path.joinpath(*AWKWARD, "BgBeGone")
    (root / "bin").mkdir(parents=True)
    (root / "app" / "src" / "bgbg" / "plat").mkdir(parents=True)
    (root / "versions.json").write_text(json.dumps({"app": "1.2.0"}), encoding="utf-8")
    return root


def paths_for(script, interpreter, *args):
    return winlaunch.layout(
        ["winlaunch.py", *args], script=str(script), interpreter=str(interpreter)
    )


def test_a_bundle_finds_everything_next_to_itself(bundle):
    script = bundle / "app" / "src" / "bgbg" / "plat" / "winlaunch.py"
    paths, _ = paths_for(script, bundle / "bin" / "pythonw.exe")
    assert paths["gtk"] == str(bundle), "the bundle's bin\\.. holds GTK's lib and share"
    assert paths["app"] == str(bundle / "app" / "src" / "bgbg"), (
        "the app is the script's parent folder"
    )
    assert paths["worker_python"] == str(bundle / "worker" / "python.exe"), (
        "the worker ships inside the bundle"
    )
    assert paths["version"] == "1.2.0", "the version comes from the bundle's versions.json"


def test_awkward_folder_names_reach_the_environment_unchanged(bundle):
    script = bundle / "app" / "src" / "bgbg" / "plat" / "winlaunch.py"
    paths, _ = paths_for(script, bundle / "bin" / "pythonw.exe")
    env = winlaunch.environment(paths, {"PATH": "C:\\Windows"})
    for name in ("BGBG_VENV_PYTHON", "BGBG_WORKER", "BGBG_ICON_DIR"):
        assert all(part in env[name] for part in AWKWARD), (
            f"{name} must keep 'José' and the literal '%TEMP%' as they are"
        )


# GLib reads these with g_getenv(), which on Windows expands %VAR% in the value.
GLIB_PATH_VARIABLES = [
    "GI_TYPELIB_PATH",
    "GSETTINGS_SCHEMA_DIR",
    "GDK_PIXBUF_MODULE_FILE",
    "GDK_PIXBUF_MODULEDIR",
    "XDG_DATA_DIRS",
]


def test_no_path_reaches_glib_through_a_variable_it_would_expand(bundle):
    """Under a folder named %TEMP%, GLib would turn GSETTINGS_SCHEMA_DIR into
    a path inside the real temp folder; MSYS2's GLib finds its own files."""
    script = bundle / "app" / "src" / "bgbg" / "plat" / "winlaunch.py"
    paths, _ = paths_for(script, bundle / "bin" / "pythonw.exe")
    env = winlaunch.environment(paths, {})
    assert not [name for name in GLIB_PATH_VARIABLES if name in env], (
        "the launcher must leave GLib's own path variables unset"
    )


def test_a_source_install_takes_its_worker_from_the_install_folder(tmp_path):
    checkout = tmp_path / "checkout" / "src" / "bgbg"
    gtk = tmp_path / "prefix" / "msys64" / "ucrt64"
    install = tmp_path.joinpath(*AWKWARD, "bg-be-gone")
    install.mkdir(parents=True)
    (install / "bg-be-gone-install.json").write_text(
        json.dumps({"app_version": "1.3.0"}), encoding="utf-8"
    )
    paths, app_argv = paths_for(
        checkout / "plat" / "winlaunch.py",
        gtk / "bin" / "pythonw.exe",
        f"--install={install}",
        "C:\\photos\\%TEMP% é.png",
    )
    assert paths["worker_python"] == str(install / "worker" / "python.exe"), (
        "a source install's worker is in its install folder, not the checkout"
    )
    assert paths["icons"] == str(install / "share" / "icons"), "the app icon is the install's"
    assert app_argv == ["winlaunch.py", "C:\\photos\\%TEMP% é.png"], (
        "the flag is the launcher's; the file to open reaches the app unchanged"
    )


def test_a_side_by_side_install_starts_as_its_own_instance(tmp_path):
    """install.ps1 -AppId: a test install must not open its window inside the
    usual one, which runs under the app's own single-instance id."""
    install = tmp_path / "bg-be-gone-test"
    install.mkdir()
    (install / "bg-be-gone-install.json").write_text(
        json.dumps({"app_id": "io.github.cristeigabriela.BgBeGone.Test"}), encoding="utf-8"
    )
    paths, _ = paths_for(
        tmp_path / "src" / "bgbg" / "plat" / "winlaunch.py",
        tmp_path / "ucrt64" / "bin" / "pythonw.exe",
        f"--install={install}",
    )
    env = winlaunch.environment(paths, {})
    assert env["BGBG_APP_ID"] == "io.github.cristeigabriela.BgBeGone.Test", (
        "the install's own app id reaches the app"
    )


def bundle_env(bundle, versions):
    """The app's environment when the bundle's versions.json holds ``versions``."""
    (bundle / "versions.json").write_text(json.dumps(versions), encoding="utf-8")
    script = bundle / "app" / "src" / "bgbg" / "plat" / "winlaunch.py"
    paths, _ = paths_for(script, bundle / "bin" / "pythonw.exe")
    return winlaunch.environment(paths, {})


def test_a_release_bundle_tells_the_app_it_is_one_and_which_variant(bundle):
    env = bundle_env(bundle, {"app": "1.4.0", "variant": "cuda"})
    assert env["BGBG_INSTALL_KIND"] == "windows-release", "a release offers its own update"
    assert env["BGBG_VARIANT"] == "cuda", "the update downloads this variant's Setup"
    assert env["BGBG_VERSION"] == "1.4.0"


def test_a_test_build_tells_the_app_it_is_one(bundle):
    """package-windows.ps1 -TestName records the name: a release's Setup installs beside it."""
    env = bundle_env(bundle, {"app": "1.4.0", "variant": "directml", "test_name": "Upd"})
    assert env["BGBG_INSTALL_KIND"] == "windows-test"


def test_a_source_install_runs_as_one_with_its_code_s_version(tmp_path):
    """install.ps1 froze app_version when it ran; the checkout's code moves on with each pull."""
    install = tmp_path / "bg-be-gone"
    install.mkdir()
    (install / "bg-be-gone-install.json").write_text(
        json.dumps({"app_version": "1.3.0"}), encoding="utf-8"
    )
    paths, _ = paths_for(
        tmp_path / "src" / "bgbg" / "plat" / "winlaunch.py",
        tmp_path / "ucrt64" / "bin" / "pythonw.exe",
        f"--install={install}",
    )
    env = winlaunch.environment(paths, {})
    assert env["BGBG_INSTALL_KIND"] == "windows-source"
    assert "BGBG_VERSION" not in env, "the app takes the version its code carries, not 1.3.0"


def test_a_release_bundle_tells_the_app_its_folder(bundle):
    """The app reads updated_from and the metainfo there, and keys its update history by it."""
    env = bundle_env(bundle, {"app": "1.4.0", "variant": "directml"})
    assert env[whatsnew.INSTALL_DIR_ENV] == str(bundle)


def test_a_source_install_names_no_bundle_folder(tmp_path):
    install = tmp_path / "bg-be-gone"
    install.mkdir()
    (install / "bg-be-gone-install.json").write_text(json.dumps({}), encoding="utf-8")
    paths, _ = paths_for(
        tmp_path / "src" / "bgbg" / "plat" / "winlaunch.py",
        tmp_path / "ucrt64" / "bin" / "pythonw.exe",
        f"--install={install}",
    )
    env = winlaunch.environment(paths, {})
    assert whatsnew.INSTALL_DIR_ENV not in env, "a checkout keeps no update history"


def test_the_launcher_names_the_folder_as_the_app_reads_it():
    """winlaunch.py runs before the app's modules can be imported, so it spells the name out."""
    assert winlaunch.INSTALL_DIR_ENV == whatsnew.INSTALL_DIR_ENV


def test_every_kind_the_launcher_names_is_one_the_app_knows():
    """winlaunch.py runs before the app's modules can be imported, so it spells the kinds out."""
    known = {kind.value for kind in updates.InstallKind}
    assert set(winlaunch.KINDS) <= known, "a kind the app doesn't know reads as a checkout"


def test_a_launcher_setting_for_the_kind_wins(bundle):
    """For development and tests: a driven bundle can act as another kind of install."""
    script = bundle / "app" / "src" / "bgbg" / "plat" / "winlaunch.py"
    paths, _ = paths_for(script, bundle / "bin" / "pythonw.exe")
    env = winlaunch.environment(paths, {"BGBG_INSTALL_KIND": "windows-source"})
    assert "BGBG_INSTALL_KIND" not in env, "the setting already in the environment stays"


def test_only_the_release_bundle_is_held_against_a_swap(tmp_path, bundle):
    script = bundle / "app" / "src" / "bgbg" / "plat" / "winlaunch.py"
    paths, _ = paths_for(script, bundle / "bin" / "pythonw.exe")
    assert paths["bundle"] == str(bundle), (
        "Setup swaps the release bundle, so the launcher holds it"
    )
    install = tmp_path / "source-install"
    install.mkdir()
    paths, _ = paths_for(
        tmp_path / "src" / "bgbg" / "plat" / "winlaunch.py",
        tmp_path / "ucrt64" / "bin" / "pythonw.exe",
        f"--install={install}",
    )
    assert paths["bundle"] is None, "a source install's folders aren't swapped by Setup"


@pytest.fixture
def loaded_library(tmp_path):
    """A library loaded from bundle\\bin, as the interpreter's own DLLs are.

    Yields the bundle and the library's path; unloads it after.
    """
    # Only windows_only tests use it.
    assert sys.platform == "win32"  # for pyright: WinDLL is Windows'
    import ctypes

    bundle = tmp_path / "runtime"
    (bundle / "bin").mkdir(parents=True)
    library = bundle / "bin" / "probe.dll"
    shutil.copy(os.path.join(os.environ["SystemRoot"], "System32", "version.dll"), library)
    handle = ctypes.WinDLL(str(library))
    yield bundle, library
    ctypes.WinDLL("kernel32").FreeLibrary(ctypes.c_void_p(handle._handle))


@windows_only
def test_a_library_still_at_its_path_is_not_stale(loaded_library):
    bundle, _ = loaded_library
    assert winlaunch.stale_images(bundle) == [], (
        "the loader rewrites only ImageBase, so a library matches its own file"
    )


@windows_only
def test_a_library_swapped_out_after_it_loaded_is_stale(loaded_library):
    """Setup renamed the bundle aside and a rebuilt one in, after this process
    loaded its interpreter: the same path now names another file."""
    bundle, library = loaded_library
    os.rename(bundle, f"{bundle}.old-0000abcd")
    (bundle / "bin").mkdir(parents=True)
    rebuilt = bytearray(open(f"{bundle}.old-0000abcd\\bin\\probe.dll", "rb").read())
    pe = int.from_bytes(rebuilt[0x3C:0x40], "little")
    # A rebuild's time stamp, in the COFF header right after "PE\0\0".
    rebuilt[pe + 8 : pe + 12] = (int.from_bytes(rebuilt[pe + 8 : pe + 12], "little") ^ 1).to_bytes(
        4, "little"
    )
    library.write_bytes(bytes(rebuilt))
    stale = winlaunch.stale_images(bundle)
    # Compared as files: Windows spells the path with "\", and MSYS2's Python
    # with MSYSTEM set spells str(library) with "/".
    assert len(stale) == 1 and os.path.samefile(stale[0], library), (
        f"the loaded library isn't the file at its path, so the launch must start again: {stale}"
    )


@windows_only
def test_holding_the_bundle_refuses_its_swap_but_not_the_workers(bundle):
    """Setup's swap renames the bundle; the window's GPU support renames
    bundle\\worker while it runs. The hold must stop the first only."""
    (bundle / "worker").mkdir()
    held, runtime = winlaunch.hold_runtime(str(bundle), {})
    assert held is not None, "the bundle has a versions.json to hold"
    try:
        assert runtime is winlaunch.Runtime.CURRENT, "nothing was swapped"
        with pytest.raises(PermissionError):
            os.rename(bundle, f"{bundle}.old-0000abcd")
        os.rename(bundle / "worker", bundle / "worker.old-0000abcd")
    finally:
        held.close()
    os.rename(bundle, f"{bundle}.old-0000abcd")


def test_a_bundle_without_versions_json_starts_as_before(bundle):
    (bundle / "versions.json").unlink()
    held, runtime = winlaunch.hold_runtime(str(bundle), {})
    assert (held, runtime) == (None, winlaunch.Runtime.CURRENT), (
        "a bundle from before Setup kept versions.json has nothing to hold"
    )


@windows_only
def test_a_handed_over_start_lets_its_launcher_go(bundle):
    """relaunch's old process waits on a pipe the new one closes once it holds
    the bundle; the handle must not reach the app's environment."""
    assert sys.platform == "win32"  # for pyright: msvcrt is Windows'
    import msvcrt

    read_fd, write_fd = os.pipe()
    environ = {"BGBG_LAUNCH_HANDOFF": str(msvcrt.get_osfhandle(write_fd))}
    held, runtime = winlaunch.hold_runtime(str(bundle), environ)
    assert held is not None, "the bundle has a versions.json to hold"
    try:
        assert os.read(read_fd, 1) == b"", "the old launcher must see the pipe closed"
        assert runtime is winlaunch.Runtime.CURRENT, "its launcher already held the current bundle"
        assert "BGBG_LAUNCH_HANDOFF" not in environ, "launcher plumbing must not reach the app"
    finally:
        held.close()
        os.close(read_fd)


def test_a_launcher_setting_for_the_worker_wins(bundle):
    script = bundle / "app" / "src" / "bgbg" / "plat" / "winlaunch.py"
    paths, _ = paths_for(script, bundle / "bin" / "pythonw.exe")
    env = winlaunch.environment(paths, {"BGBG_VENV_PYTHON": "D:\\dev\\worker\\python.exe"})
    assert env["BGBG_VENV_PYTHON"] == "D:\\dev\\worker\\python.exe", (
        "a developer or a test can point the app at another worker"
    )
