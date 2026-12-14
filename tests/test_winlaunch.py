"""Where the Windows launcher finds GTK, the app and the worker, and how it
holds the release bundle against an upgrade's swap.

The path logic runs on every system; the hold and the stale-image check need
Windows. The real start through a shortcut is checked on Windows by
packaging/test-windows-launch.ps1.
"""

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import updates
import whatsnew
import winupdate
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


# ---------------------------------------------------------------------------
# A copy Setup left ready: swapped in at start, before the hold
# ---------------------------------------------------------------------------
PACKAGING = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "packaging")
# What a release carries in tools\ for its swap (package-windows.ps1).
SWAP_TOOLS = ("setup-runtime.ps1", "BgBeGone.Windows.psm1", "RestartManager.cs")
# Named as Setup names it: the hex in capitals (bgbegone.iss, StagingDir).
STAGED = "runtime.new-0000AAAA"


def powershell(script):
    """Run Windows PowerShell on ``script``, with the packaging module loaded; its output."""
    assert sys.platform == "win32"  # for pyright: CREATE_NO_WINDOW is Windows'
    module = os.path.join(PACKAGING, "BgBeGone.Windows.psm1")
    done = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            f"$ErrorActionPreference = 'Stop'; Import-Module '{module}'; {script}",
        ],
        capture_output=True,
        text=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
        check=True,
    )
    return done.stdout.strip()


def stand_in_runtime(folder, version):
    """A release's runtime at ``folder``: its tools, a file, versions.json."""
    (folder / "tools").mkdir(parents=True)
    for name in SWAP_TOOLS:
        shutil.copy(os.path.join(PACKAGING, name), folder / "tools" / name)
    (folder / "bin").mkdir()
    (folder / "bin" / "held.txt").write_text("a file a scan could hold", encoding="utf-8")
    (folder / "versions.json").write_text(json.dumps({"app": version}), encoding="utf-8")


@pytest.fixture
def ready_install(tmp_path, monkeypatch):
    """Setup's folder with runtime at 1.5.0 and a copy of 1.5.1 Setup left ready.

    Returns the runtime's path. The swap's data folder is a scratch one.
    """
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    folder = tmp_path / "bg-be-gone"
    stand_in_runtime(folder / "runtime", "1.5.0")
    stand_in_runtime(folder / STAGED, "1.5.1")
    source = powershell(
        f"Write-Inventory '{folder / 'runtime'}'; Write-Inventory '{folder / STAGED}'; "
        f"Get-RuntimeIdentity '{folder / 'runtime'}'"
    )
    write_record(folder, source=source, target_app="1.5.1")
    return folder / "runtime"


def write_record(folder, source, target_app, state="ready"):
    (folder / "setup-staging.txt").write_text(
        f"staging={STAGED}\r\nstate={state}\r\nsource={source}\r\n"
        f"target=app={target_app};variant=directml;parts=0000;pytorch=none\r\n",
        encoding="utf-8",
    )


def installed_version(runtime):
    return json.loads((runtime / "versions.json").read_text(encoding="utf-8"))["app"]


def no_powershell(*args, **kwargs):
    raise AssertionError(f"PowerShell started with nothing to swap: {args}")


@windows_only
def test_a_shortcut_during_restart_leaves_the_runtime_free_for_setup(ready_install, monkeypatch):
    """A real helper waiting for the app to exit already owes this install a launch."""
    assert sys.platform == "win32"
    packaging = Path(PACKAGING)
    fixtures = packaging / "testdata" / "apply-update"
    folder = ready_install.parent
    setup = folder / "stand-in-setup.cmd"
    shutil.copy(fixtures / setup.name, setup)
    closed = folder / "closed"
    result = folder / "result.json"
    arguments = folder / "args"
    monkeypatch.setenv("BGBG_TEST_ARGS", str(arguments))
    monkeypatch.setenv("BGBG_TEST_EXIT", "0")
    monkeypatch.delenv("BGBG_LAUNCH_HANDOFF", raising=False)
    shell = ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File"]
    app = subprocess.Popen(
        [*shell, fixtures / "stand-in-app.ps1", "-Until", closed],
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    apply = winupdate.Apply(
        setup=setup,
        sha256=hashlib.sha256(setup.read_bytes()).hexdigest(),
        version=updates.Version(1, 5, 1),
        scope=winupdate.Scope.CURRENT_USER,
        app_dir=folder,
        wait_pids=(app.pid,),
        setup_log=folder / "setup.log",
        result=result,
        after=winupdate.After.RESTART,
    )
    helper = None
    try:
        shutil.copy(packaging / "Apply-Update.ps1", ready_install / "tools")
        command = winupdate.helper_command(Path("powershell.exe"), ready_install, apply)
        helper = subprocess.Popen(command, creationflags=subprocess.CREATE_NO_WINDOW)
        deadline = time.monotonic() + 10
        tick = threading.Event()
        while not winlaunch._restart_pending(ready_install):
            assert helper.poll() is None and time.monotonic() < deadline, "no restart promised"
            tick.wait(0.05)
        assert not winlaunch._restart_pending(folder / "other" / "runtime"), "only this install"
        paths = {"bundle": str(ready_install)}
        monkeypatch.setattr(winlaunch, "layout", lambda argv: (paths, argv))
        assert winlaunch.main(["winlaunch.py"]) == 0
        assert installed_version(ready_install) == "1.5.0", "Setup owns the swap during restart"
    finally:
        closed.touch()
        app.wait(timeout=10)
        if helper is not None:
            helper.wait(timeout=15)
    receipt = json.loads(result.read_text(encoding="utf-8"))
    assert receipt["exit_code"] == 0, receipt["reason"]
    assert "/APPUPDATE" in arguments.read_text(), "Setup ran after the app closed"
    assert not winlaunch._restart_pending(ready_install), "the helper's own launch must go through"


@windows_only
def test_a_ready_copy_goes_in_and_the_start_begins_again_from_it(ready_install, monkeypatch):
    """main() swaps before it holds the bundle, then starts the new runtime's interpreter."""
    relaunched = []
    paths = {
        "app": str(ready_install / "app"),
        "gtk": str(ready_install),
        "worker_python": "",
        "icons": "",
        "version": "1.5.0",
        "app_id": None,
        "kind": winlaunch.RELEASE,
        "variant": None,
        "bundle": str(ready_install),
    }
    monkeypatch.setattr(winlaunch, "layout", lambda argv: (paths, argv))
    monkeypatch.setattr(winlaunch, "relaunch", lambda argv, environ: relaunched.append(argv) or 0)
    monkeypatch.delenv("BGBG_LAUNCH_HANDOFF", raising=False)
    assert winlaunch.main(["winlaunch.py"]) == 0
    assert installed_version(ready_install) == "1.5.1", "the ready copy is the runtime now"
    assert not (ready_install.parent / "setup-staging.txt").exists(), "Setup's record goes with it"
    assert len(relaunched) == 1, "this process runs the old runtime, so the start begins again"


@windows_only
def test_a_start_from_inside_the_runtime_steps_out_for_the_swap(ready_install, monkeypatch):
    """Windows refuses to rename a folder that is a process's current one."""
    monkeypatch.chdir(ready_install / "bin")
    assert winlaunch.finish_ready_update(str(ready_install), os.environ) is winlaunch.Update.SWAPPED
    assert installed_version(ready_install) == "1.5.1", "the ready copy is the runtime now"
    assert os.path.samefile(os.getcwd(), ready_install / "bin"), "the start is back where it was"


@windows_only
def test_a_refused_swap_starts_the_version_installed_now(ready_install):
    """Another program holds a file in the runtime past the swap's retries."""
    with open(ready_install / "bin" / "held.txt", "rb"):
        update = winlaunch.finish_ready_update(str(ready_install), os.environ)
    assert update is winlaunch.Update.KEPT, "the swap was refused"
    assert installed_version(ready_install) == "1.5.0", "the installed runtime stays"
    record = (ready_install.parent / "setup-staging.txt").read_text(encoding="utf-8")
    assert "state=ready" in record, "the copy waits, ready, for the next start or Setup"


@windows_only
def test_a_ready_copy_from_another_install_is_left_alone(ready_install):
    write_record(ready_install.parent, source="0" * 64, target_app="1.5.1")
    assert winlaunch.finish_ready_update(str(ready_install), os.environ) is winlaunch.Update.KEPT
    assert installed_version(ready_install) == "1.5.0", (
        "a copy built from another install never goes in"
    )
    assert (ready_install.parent / STAGED).is_dir(), "it stays for Setup to discard"


@windows_only
def test_a_ready_copy_of_another_release_than_its_record_names_is_left_alone(ready_install):
    """A leftover of another Setup: the copy holds 1.5.1, its record says 1.5.0 was staged."""
    source = powershell(f"Get-RuntimeIdentity '{ready_install}'")
    write_record(ready_install.parent, source=source, target_app="1.5.0")
    assert winlaunch.finish_ready_update(str(ready_install), os.environ) is winlaunch.Update.KEPT
    assert installed_version(ready_install) == "1.5.0", "only the release Setup staged goes in"


def test_no_ready_copy_starts_no_powershell(tmp_path):
    runtime = tmp_path / "bg-be-gone" / "runtime"
    runtime.mkdir(parents=True)
    update = winlaunch.finish_ready_update(str(runtime), {}, run=no_powershell)
    assert update is winlaunch.Update.NONE, "most starts have nothing to swap"
    write_record(runtime.parent, source="x", target_app="1.5.1", state="staging")
    (runtime.parent / STAGED).mkdir()
    update = winlaunch.finish_ready_update(str(runtime), {}, run=no_powershell)
    assert update is winlaunch.Update.NONE, "a copy Setup is still building isn't ready"


@windows_only
def test_an_install_this_user_cant_change_starts_no_powershell(tmp_path):
    """An install for every user, started without admin: the record is read-only to it."""
    runtime = tmp_path / "bg-be-gone" / "runtime"
    runtime.mkdir(parents=True)
    (runtime.parent / STAGED).mkdir()
    write_record(runtime.parent, source="x", target_app="1.5.1")
    record = runtime.parent / "setup-staging.txt"
    # On Windows, no write bit is FILE_ATTRIBUTE_READONLY: opening it for writing is refused.
    os.chmod(record, stat.S_IREAD)
    try:
        update = winlaunch.finish_ready_update(str(runtime), {}, run=no_powershell)
    finally:
        os.chmod(record, stat.S_IREAD | stat.S_IWRITE)
    assert update is winlaunch.Update.NONE, "it can't swap, so it doesn't try"
