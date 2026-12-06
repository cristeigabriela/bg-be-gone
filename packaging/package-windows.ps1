<#
.SYNOPSIS
  Package the assembled dist\BgBeGone bundle into an Inno Setup installer.
  Used by the release job.

.DESCRIPTION
  Before packing, the bundle gets what makes it a release:

  - versions.json at its top: the app version, the variant, and the GTK,
    Python, onnxruntime and torch versions inside, so every artifact says
    what it was built from, and a test build's -TestName (the app then
    offers no update: the release's Setup would install beside it), and
    Setup's AppId, which names the install's uninstall registration;
  - the launch module the shortcuts run (-m bg_be_gone_launch);
  - tools\: the scripts Setup runs, the helper that installs the app's own
    update as it closes, and on directml the PyTorch add-on;
  - bytecode for the app from the worker's Python too;
  - parts.json: each part's files and their sha256, so Setup reuses the
    installed parts that didn't change instead of extracting them;
  - last, its inventory, so Setup and uninstall know every file it holds.

  The script fails if the installer is missing, empty, or 2 GiB or more
  (GitHub's limit for one release asset).

  The directml build is the one for every PC, so its name carries no
  variant: bg-be-gone-<version>-win64-setup.exe. The cuda build's is
  bg-be-gone-<version>-cuda-win64-setup.exe.

.PARAMETER Version
  Version string for artifact names (e.g. 1.1.0).

.PARAMETER Variant
  directml | cuda. Must match the worker in the bundle.

.PARAMETER Msys2Root
  The MSYS2 the GTK half was collected from, to record its versions.

.PARAMETER Iscc
  Inno Setup's compiler. Default: ISCC.exe on PATH.

.PARAMETER TestName
  Build a test installer that installs beside the real one, under its own
  AppId, Start Menu entry and Open with entry (see bgbegone.iss).

.PARAMETER IsolatedName
  Build a release under its own name, for testing upgrades end to end: its
  own AppId, Start Menu entry, Open with entry and folder, and a data folder
  that follows %LOCALAPPDATA% (see bgbegone.iss). Not with -TestName.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Version,
    [Parameter(Mandatory = $true)][ValidateSet('directml', 'cuda')][string]$Variant,
    [Parameter(Mandatory = $true)][string]$Msys2Root,
    [string]$Iscc,
    [ValidatePattern('^[A-Za-z0-9]+$')][string]$TestName,
    [ValidatePattern('^[A-Za-z0-9]+$')][string]$IsolatedName
)
if ($TestName -and $IsolatedName) { throw '-TestName and -IsolatedName are two kinds of build; pass one' }

# 'Continue' + explicit checks: ISCC writes to stderr (see build-windows-worker.ps1).
$ErrorActionPreference = 'Continue'

$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Root = Split-Path -Parent $Here
Import-Module (Join-Path $Here 'BgBeGone.Windows.psm1') -Force -ErrorAction Stop

$Bundle = Join-Path $Root 'dist\BgBeGone'
$OutDir = Join-Path $Root 'dist-out'
$Name = if ($Variant -eq 'directml') { "bg-be-gone-$Version-win64" } else { "bg-be-gone-$Version-$Variant-win64" }
$MaxAssetBytes = 2GB   # GitHub rejects release assets of 2 GiB and up

$workerDir = Join-Path $Bundle 'worker'
if (-not (Test-Path -LiteralPath (Join-Path $Bundle 'bin\pythonw.exe')) -or
    -not (Test-Path -LiteralPath (Get-WorkerPython $workerDir))) {
    throw "Bundle not found at $Bundle (run build-windows-gtk.sh and build-windows-worker.ps1 first)"
}
$workerProfile = Get-Content -LiteralPath (Join-Path $workerDir 'profile.json') -Raw | ConvertFrom-Json
if ($workerProfile.variant -ne $Variant) {
    throw "The bundle's worker is '$($workerProfile.variant)', not '$Variant'"
}
New-Item -ItemType Directory -Force $OutDir -ErrorAction Stop | Out-Null

# --- What is inside -------------------------------------------------------------
# install-windows-gtk.ps1 -Mode Check also refuses a GTK off the tested series.
$gtkRecord = Join-Path $OutDir "$Name.gtk.json"
& (Join-Path $Here 'install-windows-gtk.ps1') -Msys2Root $Msys2Root -Mode Check -BuildTools -RecordFile $gtkRecord
$versions = [ordered]@{
    app     = $Version
    variant = $Variant
    gtk     = Get-Content -LiteralPath $gtkRecord -Raw | ConvertFrom-Json
    worker  = Get-Content -LiteralPath (Join-Path $workerDir 'versions.json') -Raw | ConvertFrom-Json
}
# plat\winlaunch.py reads it: a test build shows the update marker only.
if ($TestName) { $versions.test_name = $TestName }
# Setup's AppId, as bgbegone.iss names it: the app's update reads this
# install's uninstall registration by it, for its scope (src\bgbg\winupdate.py).
$setupId = 'io.github.cristeigabriela.BgBeGone'
if ($TestName) { $setupId += ".$TestName" } elseif ($IsolatedName) { $setupId += ".$IsolatedName" }
$versions.setup_id = $setupId
Remove-Item -LiteralPath $gtkRecord
Write-Utf8File (Join-Path $Bundle 'versions.json') ($versions | ConvertTo-Json -Depth 5)

# --- Launch module, tools, icon -----------------------------------------------------
# The bundle's copy finds the app from its own place, so Setup can install anywhere.
$null = Install-LaunchModule -GtkRoot $Bundle

$tools = Join-Path $Bundle 'tools'
if (Test-Path -LiteralPath $tools) { Remove-Item -LiteralPath $tools -Recurse -Force -ErrorAction Stop }
New-Item -ItemType Directory -Force $tools -ErrorAction Stop | Out-Null
# Apply-Update.ps1: the app runs it as it closes, to install a downloaded update.
# RestartManager.cs: setup-runtime.ps1 names what holds the runtime with it.
Copy-Item -LiteralPath (Join-Path $Here 'setup-runtime.ps1'), (Join-Path $Here 'BgBeGone.Windows.psm1'),
    (Join-Path $Here 'ShellLink.cs'), (Join-Path $Here 'RestartManager.cs'), (Join-Path $Here 'Apply-Update.ps1') -Destination $tools -ErrorAction Stop
# The directml build carries the script and the pinned lists that add PyTorch
# for the user's GPU on their PC, so no multi-GB variant has to ship.
if ($Variant -eq 'directml') {
    New-Item -ItemType Directory -Force (Join-Path $tools 'locks') -ErrorAction Stop | Out-Null
    Copy-Item -LiteralPath (Join-Path $Here 'Enable-PyTorch.ps1'), (Join-Path $Here 'DxgiAdapters.cs') -Destination $tools -ErrorAction Stop
    Copy-Item -Path (Join-Path $Here 'locks\windows-torch-*.txt') -Destination (Join-Path $tools 'locks') -ErrorAction Stop
    # Setup runs it before it installs anything, to offer PyTorch.
    Copy-Item -LiteralPath (Join-Path $Here 'Find-PyTorchGpu.ps1') -Destination $tools -ErrorAction Stop
}

$Ico = Join-Path $Bundle 'bg-be-gone.ico'
New-AppIcon -Png (Join-Path $Root 'data\io.github.cristeigabriela.BgBeGone.png') -Ico $Ico

# --- Bytecode and inventory ---------------------------------------------------------
# build-windows-gtk.sh compiled the app with the frontend's Python; the worker
# runs the same files on its own Python, which may tag its .pyc differently.
& (Get-WorkerPython $workerDir) -I -m compileall -q (Join-Path $Bundle 'app\src') | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Compiling the app with the worker's Python failed" }
Write-PartsManifest -Root $Bundle -App $Version -Variant $Variant
Write-Inventory $Bundle
# The longest path inside the bundle: Setup refuses a folder that would put
# it past Windows' 260-character limit.
$longest = (Read-Inventory $Bundle | Measure-Object -Property Length -Maximum).Maximum

# --- Installer --------------------------------------------------------------------
if (-not $Iscc) { $Iscc = Get-Command iscc.exe -ErrorAction SilentlyContinue | ForEach-Object Source }
if (-not $Iscc -or -not (Test-Path -LiteralPath $Iscc)) {
    throw 'Inno Setup 6 (ISCC.exe) not found; pass -Iscc or put it on PATH'
}
$defines = @("/DAppVer=$Version", "/DVariant=$Variant", "/DBundle=$Bundle",
             "/DIcon=$Ico", "/DOutDir=$OutDir", "/DOutName=$Name-setup", "/DLongestPath=$longest")
if ($TestName) { $defines += "/DTestName=$TestName" }
if ($IsolatedName) { $defines += "/DIsolatedName=$IsolatedName" }
& $Iscc /Q @defines (Join-Path $Here 'bgbegone.iss')
if ($LASTEXITCODE -ne 0) { throw "ISCC failed ($LASTEXITCODE)" }
$Setup = Join-Path $OutDir "$Name-setup.exe"
Write-Host "==> $Setup"

# --- Size check -------------------------------------------------------------------
$size = (Get-Item -LiteralPath $Setup -ErrorAction Stop).Length
Write-Host ("{0}: {1:N0} MiB" -f (Split-Path -Leaf $Setup), ($size / 1MB))
if ($size -eq 0) { throw "$Setup is empty" }
if ($size -ge $MaxAssetBytes) { throw "$Setup is $size bytes; GitHub's limit is under 2 GiB" }
