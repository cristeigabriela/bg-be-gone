<#
.SYNOPSIS
  Install bg-be-gone for the current user on Windows, from this checkout.

.DESCRIPTION
  Windows counterpart to install.sh. Sets up its own GTK4/libadwaita runtime
  (an MSYS2 copy with pinned packages), builds the ML worker and creates a
  Start Menu shortcut. Re-runnable: a re-run updates in place, and a failed
  worker build keeps the previous worker.

  Two Pythons by design: the GTK frontend runs on MSYS2's mingw pythonw.exe
  (PyGObject's ABI); the worker runs on a standalone CPython 3.12 (onnxruntime
  ships only MSVC wheels). They talk over the worker's JSON pipe.

  Before writing anything it checks every place it would write: each must be
  free, or recorded as its own in <Prefix>\bg-be-gone-install.json by an
  earlier run. What it creates goes in that manifest, and every folder it
  builds carries an inventory of its files; uninstall.ps1 removes exactly
  those.

.PARAMETER Variant
  Worker ML stack: directml (default; any DirectX 12 GPU, with the CPU to
  fall back on), cpu, cuda (NVIDIA before the RTX 50 series), or seg
  (Segment Anything only). rocm, the name earlier versions gave directml with
  AMD's PyTorch, means directml.

  On directml, PyTorch for the GPU goes on top when bg-be-gone has a build
  for it: TheRock's ROCm wheels on an AMD Radeon RX 5000 to 9000, PyTorch's
  CUDA ones on an NVIDIA RTX 20 or newer. BiRefNet then runs on PyTorch, and
  DirectML stays underneath as the fallback.

.PARAMETER NoPyTorch
  Don't add PyTorch; BiRefNet runs on DirectML.

.PARAMETER GfxArch
  The AMD GPU's gfx target (e.g. gfx1031), instead of detecting the GPU.

.PARAMETER SegmentOnly
  Shortcut for -Variant seg.

.PARAMETER Msys2Root
  Use an existing MSYS2 (e.g. C:\msys64) instead of bg-be-gone's own copy.
  It is never changed: the install checks its packages and GTK version, and
  stops with the pacman command to run if they don't match.

.PARAMETER Prefix
  Folder for the worker and GTK runtime. Default %LOCALAPPDATA%\bg-be-gone.
  Downloaded models stay under %LOCALAPPDATA%\bg-be-gone either way.

.PARAMETER ShortcutName
  The Start Menu entry's name. Default bg-be-gone.

.PARAMETER AppId
  The application id the app runs under, for a second install beside the
  usual one (e.g. io.github.cristeigabriela.BgBeGone.Test). By default it is
  the app's own, and a second launch opens a window in the first.

.PARAMETER NoShortcut
  Skip the Start Menu shortcut (e.g. for a test install under -Prefix).

.PARAMETER SkipModelDownload
  Don't download the default background-removal model now; the app fetches
  it on first use instead.
#>
[CmdletBinding()]
param(
    [ValidateSet('directml', 'rocm', 'cpu', 'cuda', 'seg')]
    [string]$Variant = 'directml',
    [switch]$NoPyTorch,
    [ValidatePattern('^gfx[0-9a-f]+$')]
    [string]$GfxArch,
    [switch]$SegmentOnly,
    [string]$Msys2Root,
    [string]$Prefix = (Join-Path $env:LOCALAPPDATA 'bg-be-gone'),
    [ValidatePattern('^[^\\/:*?"<>|]+$')]
    [string]$ShortcutName = 'bg-be-gone',
    [ValidatePattern('^[A-Za-z][A-Za-z0-9_]*(\.[A-Za-z][A-Za-z0-9_-]*)+$')]
    [string]$AppId,
    [switch]$NoShortcut,
    [switch]$SkipModelDownload
)

# Any failure stops the install before it says "Installed". The programs it
# runs (pacman, uv, pip) go through Invoke-NativeShown, with their exit codes
# checked; the few steps allowed to fail say so where they are.
$ErrorActionPreference = 'Stop'
if ($SegmentOnly) { $Variant = 'seg' }
# rocm is what earlier versions called directml with AMD's PyTorch on top;
# directml adds PyTorch for every GPU it has a build for.
if ($Variant -eq 'rocm') { $Variant = 'directml' }

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Packaging = Join-Path $Root 'packaging'
$AppDir = Join-Path $Root 'src\bgbg'
Import-Module (Join-Path $Packaging 'BgBeGone.Windows.psm1') -Force -ErrorAction Stop

# Against PowerShell's location; [IO.Path]::GetFullPath would use the process's.
$Prefix = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Prefix).TrimEnd('\')
$ModelData = Join-Path $env:LOCALAPPDATA 'bg-be-gone'
$ManifestName = 'bg-be-gone-install.json'
$ManifestPath = Join-Path $Prefix $ManifestName
$WorkerDir = Join-Path $Prefix 'worker'
$PngName = 'io.github.cristeigabriela.BgBeGone.png'
$IconRel = "share\icons\hicolor\512x512\apps\$PngName"
$Version = '1.2.0'
try {
    $tomlVer = Select-String -Path (Join-Path $Root 'pyproject.toml') -Pattern '^version\s*=\s*"([^"]+)"' -ErrorAction Stop
    if ($tomlVer) { $Version = $tomlVer.Matches[0].Groups[1].Value }
} catch {
    Write-Verbose "pyproject.toml has no version line; using $Version"
}

function Msg  { param($m) Write-Host "==> $m" -ForegroundColor Cyan }

# --- Which PyTorch, said before anything downloads ------------------------------
# Every run builds a new worker, so PyTorch goes in on every run that wants it.
$torchBuild = $null
if ($Variant -eq 'directml' -and -not $NoPyTorch) {
    try {
        $torchBuild = Find-PyTorchBuild -LockDir (Join-Path $Packaging 'locks') -GfxArch $GfxArch
    } catch {
        # Tolerated: without PyTorch the install is the DirectML one, which runs anyway.
        Write-Warning "Couldn't tell which GPU this is, so PyTorch is left out: $_"
    }
    if ($torchBuild -and $torchBuild.Status -eq 'Supported') {
        Msg ("PyTorch for $($torchBuild.Name) goes on top of DirectML: $(Format-DownloadSize $torchBuild.DownloadBytes) " +
             "from $(([Uri]$torchBuild.IndexUrl).Host). -NoPyTorch skips it.")
    } elseif ($torchBuild) {
        Msg "No PyTorch for $(if ($torchBuild.Name) { $torchBuild.Name } else { 'this PC' }): $($torchBuild.Reason). BiRefNet runs on DirectML."
        $torchBuild = $null
    }
}

# --- 0. What this install may write ---------------------------------------------
$previous = $null
if (Test-Path -LiteralPath $ManifestPath) {
    $previous = Get-Content -LiteralPath $ManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
}
$owned = New-Object System.Collections.Generic.List[string]
$shortcuts = New-Object System.Collections.Generic.List[string]
if ($previous) {
    foreach ($p in @($previous.owned)) { if ($p) { $owned.Add($p) } }
    foreach ($s in @($previous.shortcuts)) { if ($s) { $shortcuts.Add($s) } }
}
$legacy = (-not $previous) -and (Test-LegacyInstall $Prefix)
if ($legacy) {
    # An install from before the manifest: its files are this program's, and
    # its worker is replaced below, so give it the inventory it lacked.
    Msg "Taking over the earlier install at $Prefix"
    foreach ($p in 'BgBeGone.cmd', 'BgBeGone.vbs', 'bg-be-gone.ico', $IconRel, 'worker') {
        if (Test-Path -LiteralPath (Join-Path $Prefix $p)) { $owned.Add($p) }
    }
    $oldLnk = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs\bg-be-gone.lnk'
    if ((Test-Path -LiteralPath $oldLnk) -and
        ((Read-AppShortcut $oldLnk).Target -eq (Join-Path $Prefix 'BgBeGone.vbs'))) {
        $shortcuts.Add($oldLnk)
    }
}

# An -Msys2Root is someone else's, even inside $Prefix; only the default is ours.
$ownMsys2 = -not $Msys2Root
if ($ownMsys2) { $Msys2Root = Join-Path $Prefix 'msys64' }
$Msys2Root = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Msys2Root).TrimEnd('\')

$writes = @($ManifestName, 'bg-be-gone.ico', $IconRel, 'worker')
if ($ownMsys2) { $writes += 'msys64' }
$taken = @($writes | Where-Object { (Test-Path -LiteralPath (Join-Path $Prefix $_)) -and -not $owned.Contains($_) })
$lnkPath = $null
if (-not $NoShortcut) {
    $lnkPath = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\$ShortcutName.lnk"
    if ((Test-Path -LiteralPath $lnkPath) -and -not $shortcuts.Contains($lnkPath)) { $taken += $lnkPath }
}
if ($taken) {
    throw ("These already exist and weren't made by a bg-be-gone install here, so nothing was changed:`n  " +
           ($taken -join "`n  ") + "`nPick another -Prefix or -ShortcutName, or move them away.")
}
if (Test-Path -LiteralPath $Prefix) {
    Assert-NoReparseBelow -Root $Prefix -Path $Prefix
} else {
    New-Item -ItemType Directory -Path $Prefix -ErrorAction Stop | Out-Null
}
# The worker gets replaced below; only files its package records prove ours go.
if ($legacy) { Write-LegacyInventory -WorkerDir $WorkerDir -LockDir (Join-Path $Packaging 'locks') }

function Add-Owned { param([string[]]$Paths) foreach ($p in $Paths) { if (-not $owned.Contains($p)) { $owned.Add($p) } } }

function Save-Manifest {
    param($Gtk)
    $manifest = [ordered]@{
        format      = 2
        root        = $Prefix
        app_version = $Version
        variant     = $Variant
        source      = $Root
        msys2_root  = $Msys2Root
        data_dir    = $ModelData
        app_id      = $AppId
        gtk         = $Gtk
        owned       = @($owned)
        shortcuts   = @($shortcuts)
    }
    Write-Utf8File $ManifestPath ($manifest | ConvertTo-Json -Depth 4)
}

# Recorded before the first download, so uninstall can clean up a failed run.
Add-Owned $ManifestName
Save-Manifest $null
# Models and settings are shared by every install of this user; the record
# lets uninstall -Purge tell whether another install still uses them.
Register-DataUser -DataDir $ModelData -Prefix $Prefix

# --- 1. GTK runtime -------------------------------------------------------------
$gtkRecord = Join-Path (New-PrivateTempDir 'bgbg-gtk') 'gtk.json'
if ($ownMsys2) {
    Add-Owned 'msys64'
    Save-Manifest $null
    # The manifest named msys64 before it was made, and preflight found it
    # free, so without an inventory (an interrupted first run) all of it is ours.
    $before = if (Test-Inventory $Msys2Root) { @(Get-TreeFiles $Msys2Root -Include FilesAndFolders) } else { @() }
    Msg "Setting up bg-be-gone's own GTK runtime at $Msys2Root"
    try {
        & (Join-Path $Packaging 'install-windows-gtk.ps1') -Msys2Root $Msys2Root -Mode Owned -RecordFile $gtkRecord
        # What the shortcut starts; inside the tree, so its inventory lists it.
        $null = Install-LaunchModule -GtkRoot (Join-Path $Msys2Root 'ucrt64') -AppDir $AppDir -Install $Prefix
    } finally {
        # Even after a failure, so what a partial run unpacked is on record.
        if (Test-Path -LiteralPath $Msys2Root) { Update-Inventory -Root $Msys2Root -Before $before }
    }
} else {
    Msg "Checking the GTK runtime at $Msys2Root (it is not changed)"
    & (Join-Path $Packaging 'install-windows-gtk.ps1') -Msys2Root $Msys2Root -Mode Check -RecordFile $gtkRecord
}
$gtk = Get-Content -LiteralPath $gtkRecord -Raw -Encoding UTF8 | ConvertFrom-Json
Remove-Item -LiteralPath (Split-Path -Parent $gtkRecord) -Recurse -Force
$GtkRoot = Join-Path $Msys2Root 'ucrt64'

# --- 2. Worker ------------------------------------------------------------------
Add-Owned 'worker'
Save-Manifest $gtk
# A failed build throws here, and the previous worker (if any) stays in place.
& (Join-Path $Packaging 'build-windows-worker.ps1') -Variant $Variant -Dest $WorkerDir
$withTorch = $false
if ($torchBuild) {
    $torchArgs = @{ WorkerDir = $WorkerDir }
    if ($GfxArch) { $torchArgs.GfxArch = $GfxArch }
    try {
        & (Join-Path $Packaging 'Enable-PyTorch.ps1') @torchArgs
        $withTorch = $true
    } catch {
        Write-Warning "PyTorch could not be added: $_"
        Write-Warning "The directml worker is installed and runs BiRefNet through DirectML."
    }
}
$installed = if ($withTorch) { "$Variant, with PyTorch" } else { $Variant }

# --- 3. Icon and shortcut -------------------------------------------------------
# The app icon goes in a hicolor theme dir, as install.sh does on Linux; the
# launcher hands it to GTK, which shows it on the window and taskbar.
# Recorded before they are written, so a run that fails from here on leaves
# nothing uninstall.ps1 can't remove, and nothing that blocks a re-run.
Add-Owned $IconRel, 'bg-be-gone.ico'
Save-Manifest $gtk
New-Item -ItemType Directory -Force -Path (Split-Path -Parent (Join-Path $Prefix $IconRel)) -ErrorAction Stop | Out-Null
Copy-Item -LiteralPath (Join-Path $Root "data\$PngName") (Join-Path $Prefix $IconRel) -Force -ErrorAction Stop
$icoPath = Join-Path $Prefix 'bg-be-gone.ico'
New-AppIcon -Png (Join-Path $Root "data\$PngName") -Ico $icoPath

# bg-be-gone's own MSYS2 holds the launch module; a shared one is not ours to
# write into, so its shortcut names the paths instead.
$mode = if ($ownMsys2) { 'Module' } else { 'Paths' }
$launch = Get-LaunchCommand -GtkRoot $GtkRoot -Mode $mode -AppDir $AppDir -Install $Prefix
if ($lnkPath) {
    New-AppShortcut -Path $lnkPath -Command $launch -Icon $icoPath
    if (-not $shortcuts.Contains($lnkPath)) { $shortcuts.Add($lnkPath) }
}

# The pre-manifest launcher pair, replaced by the shortcut above.
foreach ($old in 'BgBeGone.cmd', 'BgBeGone.vbs') {
    if ($legacy -and $owned.Contains($old)) {
        # Tolerated: the new shortcut works without this cleanup.
        try { Remove-Item -LiteralPath (Join-Path $Prefix $old) -Force } catch { Write-Warning "Could not remove the old $($old): $_" }
        $null = $owned.Remove($old)
    }
}
if ($legacy) {
    $oldLnk = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs\bg-be-gone.lnk'
    if ($shortcuts.Contains($oldLnk) -and $oldLnk -ne $lnkPath) {
        # Tolerated, as above.
        try { Remove-Item -LiteralPath $oldLnk -Force } catch { Write-Warning "Could not remove the old shortcut: $_" }
        $null = $shortcuts.Remove($oldLnk)
    }
}
Save-Manifest $gtk
if ($lnkPath) {
    Msg "Installed ($installed). Launch $ShortcutName from the Start Menu."
} else {
    Msg "Installed ($installed). Start it with: `"$($launch.Program)`" $(ConvertTo-CommandLine $launch.Arguments)"
}

# --- 4. Default model (optional) ------------------------------------------------
# Last, so skipping or failing it leaves a complete install: the app downloads
# the model on first use anyway.
if ($Variant -eq 'seg') {
    Msg "Segmentation-only. The first segment downloads a SAM model to $ModelData\models."
} elseif ($SkipModelDownload) {
    Msg "The first background removal downloads BiRefNet (about 1 GB) to $ModelData."
} else {
    Msg "Downloading the default model, BiRefNet General (about 1 GB). Ctrl+C skips it; the app fetches it on first use."
    # The PyTorch engine loads BiRefNet's own checkpoint, not rembg's ONNX file.
    $fetch = if ($withTorch) {
        @((Join-Path $AppDir 'prefetch.py'), 'torch', 'birefnet-general', (Join-Path $ModelData 'models\birefnet'))
    } else {
        @((Join-Path $AppDir 'prefetch.py'), 'onnx', 'birefnet-general', (Join-Path $ModelData 'u2net'))
    }
    # Tolerated: the install is complete, and the app downloads the model on first use.
    try {
        $code = Invoke-WorkerPython -WorkerDir $WorkerDir -AppDir $AppDir -Arguments $fetch
    } catch {
        Write-Warning "The model download couldn't start: $_"
        $code = 1
    }
    if ($code -ne 0) { Write-Warning "The model download failed; the app will download it on first use." }
}
