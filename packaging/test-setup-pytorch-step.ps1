<#
.SYNOPSIS
  Build a test-named directml Setup around a stand-in release and check its
  PyTorch step: it builds PyTorch's worker inside the new copy before the
  swap, in a console that can stay open, and a failure reaches Setup's log
  with its reason. For CI.

.DESCRIPTION
  This builds Setup with stand-ins from testdata\setup-step for the GPU
  check (always "Supported"), setup-runtime.ps1 (a plain move, recording its
  arguments) and Enable-PyTorch.ps1 (records how it was run, then fails), so
  nothing downloads and any PC offers the task.

  Setup runs silently with the PyTorch task alone, into a folder of its own;
  the test name gives it its own AppId, Start Menu entries and Open with
  ProgId, so it can't change a real install's. It is uninstalled again.

  Not for a PC someone uses: Setup's console window opens on the desktop
  it runs on.

.PARAMETER Iscc
  Inno Setup's compiler.

.PARAMETER TestName
  The test install's name (see bgbegone.iss).
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Iscc,
    [ValidatePattern('^[A-Za-z0-9]+$')][string]$TestName = 'PyTorchStep'
)

$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'BgBeGone.Windows.psm1') -Force
$Root = Split-Path -Parent $PSScriptRoot
$StandIns = Join-Path $PSScriptRoot 'testdata\setup-step'
$work = New-PrivateTempDir 'bgbg-setup-step'
$bundle = Join-Path $work 'BgBeGone'
$app = Join-Path $work 'app'
$log = Join-Path $work 'setup.log'
$appKey = "bg-be-gone-$TestName"
$retryEntry = Join-Path ([Environment]::GetFolderPath('Programs')) "$appKey\Add PyTorch to $appKey.lnk"
$failures = New-Object System.Collections.Generic.List[string]

try {
    # --- A stand-in release: tools\ as package-windows.ps1 lays it out ------------
    $tools = Join-Path $bundle 'tools'
    New-Item -ItemType Directory -Force (Join-Path $tools 'locks') | Out-Null
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'BgBeGone.Windows.psm1'), (Join-Path $PSScriptRoot 'DxgiAdapters.cs') -Destination $tools
    Copy-Item -Path (Join-Path $PSScriptRoot 'locks\windows-torch-*.txt') -Destination (Join-Path $tools 'locks')
    Copy-Item -Path (Join-Path $StandIns '*.ps1') -Destination $tools
    $ico = Join-Path $bundle 'bg-be-gone.ico'
    New-AppIcon -Png (Join-Path $Root 'data\io.github.cristeigabriela.BgBeGone.png') -Ico $ico
    & (Join-Path $PSScriptRoot 'testdata\Add-StandInParts.ps1') -Bundle $bundle

    # --- Build it -------------------------------------------------------------------
    $name = "$appKey-setup"
    $defines = @('/DAppVer=0.0.0', '/DVariant=directml', "/DBundle=$bundle", "/DIcon=$ico",
                 "/DOutDir=$work", "/DOutName=$name", '/DLongestPath=100', "/DTestName=$TestName")
    & { $ErrorActionPreference = 'Continue'; & $Iscc /Q @defines (Join-Path $PSScriptRoot 'bgbegone.iss') 2>&1 | ForEach-Object { "$_" } | Out-Host }
    if ($LASTEXITCODE -ne 0) { throw "ISCC failed ($LASTEXITCODE)" }
    Write-Host "==> Built $name.exe"

    # --- Run it with the PyTorch task alone --------------------------------------------
    $p = Start-Process -FilePath (Join-Path $work "$name.exe") -Wait -PassThru -ArgumentList (
        "/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /CURRENTUSER /TASKS=`"pytorch`" /DIR=`"$app`" /LOG=`"$log`"")
    Write-Host "Setup exited $($p.ExitCode)"
    $lines = @(Get-Content -LiteralPath $log)
    $lines | Where-Object { $_ -match 'PyTorch|enable-pytorch:|setup-runtime:' } | ForEach-Object { Write-Host "  log: $_" }

    if ($p.ExitCode -ne 0) { $failures.Add("Setup exited $($p.ExitCode): the stand-in runtime swap should succeed") }
    $prepare = Get-Content -LiteralPath (Join-Path $app 'setup-step-prepare.json') -Raw -ErrorAction SilentlyContinue | ConvertFrom-Json
    $install = Get-Content -LiteralPath (Join-Path $app 'setup-step-install.json') -Raw -ErrorAction SilentlyContinue | ConvertFrom-Json
    if (-not $prepare) { $failures.Add('Setup never ran setup-runtime.ps1 -Action Prepare') }
    elseif ($prepare.pytorch_lock -ne 'windows-torch-rocm-gfx1031.txt') {
        $failures.Add("Prepare was told PyTorch lock '$($prepare.pytorch_lock)', not the one the GPU check found")
    }
    if ($install -and $install.pytorch) { $failures.Add("the swap was handed a PyTorch worker ($($install.pytorch)) though staging it failed") }
    $marker = Join-Path $app 'pytorch-step.json'
    if (-not (Test-Path -LiteralPath $marker)) {
        $failures.Add("Setup never ran Enable-PyTorch.ps1, though the PyTorch task was ticked")
    } elseif ($prepare) {
        $step = Get-Content -LiteralPath $marker -Raw | ConvertFrom-Json
        Write-Host "  step: $($step.command_line)"
        # From the new copy, into a worker beside its own, before the swap.
        $expected = Join-Path $prepare.staged 'tools\Enable-PyTorch.ps1'
        if ($step.script -ne $expected) { $failures.Add("Enable-PyTorch.ps1 ran from $($step.script), not the new copy's $expected") }
        if ($step.stage -notlike (Join-Path $prepare.staged 'worker.new-*')) {
            $failures.Add("Enable-PyTorch.ps1 staged into '$($step.stage)', not a worker.new-* in the new copy")
        }
        if ($step.runtime_in_place) { $failures.Add('Enable-PyTorch.ps1 ran after the swap; the old version must keep running meanwhile') }
        if ($step.command_line -match '-NonInteractive') {
            $failures.Add('Enable-PyTorch.ps1 ran -NonInteractive: its wait for Enter throws, and the console closes on a failure')
        }
        if ($step.wait_on_exit) { $failures.Add('a silent Setup asked Enable-PyTorch.ps1 to wait for Enter, which no one presses') }
    }
    if (-not ($lines -match 'PyTorch not installed \(exit 1\): The stand-in has no PyTorch to install\.')) {
        $failures.Add("Setup's log doesn't say PyTorch wasn't installed, and why")
    }
    if (-not ($lines -match 'enable-pytorch: !! The stand-in')) { $failures.Add("Enable-PyTorch.ps1's output isn't in Setup's log") }
    if (-not (Test-Path -LiteralPath $retryEntry)) { $failures.Add("Setup made no Start Menu entry to retry: $retryEntry") }

    # The install asked for PyTorch but ended up with DirectML. A silent
    # update must not retry that download on the strength of the old tick.
    Remove-Item -LiteralPath $marker
    $update = "/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /CURRENTUSER /APPUPDATE /DIR=`"$app`" /LOG=`"$log`""
    $p = Start-Process -FilePath (Join-Path $work "$name.exe") -Wait -PassThru -ArgumentList $update
    if ($p.ExitCode -ne 0) { throw "DirectML update exited $($p.ExitCode)" }
    if (Test-Path -LiteralPath $marker) {
        $failures.Add('an update tried adding PyTorch to a DirectML-only worker')
        Remove-Item -LiteralPath $marker
    }

    # Add PyTorch outside Setup, as the app can. The saved choice is still off.
    $profile = Join-Path $PSScriptRoot 'testdata\setup-parts\profile-torch-amd.json'
    Copy-Item -LiteralPath $profile -Destination (Join-Path $app 'runtime\worker\profile.json') -Force
    $p = Start-Process -FilePath (Join-Path $work "$name.exe") -Wait -PassThru -ArgumentList "$update /TASKS=`"`""
    if ($p.ExitCode -ne 0) { throw "PyTorch update exited $($p.ExitCode)" }
    if (-not (Test-Path -LiteralPath $marker)) { $failures.Add('an update dropped PyTorch added outside Setup') }
} finally {
    $uninstaller = Join-Path $app 'unins000.exe'
    if (Test-Path -LiteralPath $uninstaller) {
        $u = Start-Process -FilePath $uninstaller -Wait -PassThru -ArgumentList '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART'
        Write-Host "Uninstall exited $($u.ExitCode)"
    }
}

if (Test-Path -LiteralPath $retryEntry) { $failures.Add("uninstall left $retryEntry") }
if ($failures.Count) {
    Get-Content -LiteralPath $log -Tail 40 | ForEach-Object { Write-Host "  $_" }
    $failures | ForEach-Object { Write-Host "FAIL: $_" -ForegroundColor Red }
    throw "$($failures.Count) Setup PyTorch step check(s) failed"
}
Remove-Item -LiteralPath $work -Recurse -Force
Write-Host "Setup's PyTorch step: runs in the new copy before the swap, in a console that can wait, and reports its failure."
