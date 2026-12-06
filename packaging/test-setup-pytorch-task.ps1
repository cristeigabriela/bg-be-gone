<#
.SYNOPSIS
  Build a test-named directml Setup around a stand-in release and check its
  PyTorch task: the GPU check runs before the wizard, and the task is ticked
  by default exactly when the GPU has a PyTorch build. For CI and local runs.

.DESCRIPTION
  The stand-in release holds tools\ as package-windows.ps1 lays it out, and
  no worker or frontend to start, so Setup's probe fails on purpose after the tasks are
  settled: nothing downloads, and nothing of the real install is touched (the
  test name gives Setup its own AppId, Start Menu entry and Open with entry).
  Setup runs silently with its default tasks, its log is checked, and the
  test install is uninstalled again.

.PARAMETER Iscc
  Inno Setup's compiler.

.PARAMETER Expect
  Offered when this PC's GPU has a PyTorch build (Setup ticks the task),
  NotOffered when it hasn't (a CI runner: no GPU).

.PARAMETER TestName
  The test install's name (see bgbegone.iss).
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Iscc,
    [Parameter(Mandatory)][ValidateSet('Offered', 'NotOffered')][string]$Expect,
    [ValidatePattern('^[A-Za-z0-9]+$')][string]$TestName = 'PyTorchTask'
)

$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'BgBeGone.Windows.psm1') -Force
$Root = Split-Path -Parent $PSScriptRoot
$work = New-PrivateTempDir 'bgbg-setup-task'
$bundle = Join-Path $work 'BgBeGone'
$app = Join-Path $work 'app'
$log = Join-Path $work 'setup.log'

try {
    # --- A stand-in release: tools\ as package-windows.ps1 lays it out ------------
    $tools = Join-Path $bundle 'tools'
    New-Item -ItemType Directory -Force (Join-Path $tools 'locks') | Out-Null
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'setup-runtime.ps1'), (Join-Path $PSScriptRoot 'BgBeGone.Windows.psm1'),
        (Join-Path $PSScriptRoot 'ShellLink.cs'), (Join-Path $PSScriptRoot 'RestartManager.cs'), (Join-Path $PSScriptRoot 'Enable-PyTorch.ps1'),
        (Join-Path $PSScriptRoot 'Find-PyTorchGpu.ps1'), (Join-Path $PSScriptRoot 'DxgiAdapters.cs') -Destination $tools
    Copy-Item -Path (Join-Path $PSScriptRoot 'locks\windows-torch-*.txt') -Destination (Join-Path $tools 'locks')
    $ico = Join-Path $bundle 'bg-be-gone.ico'
    New-AppIcon -Png (Join-Path $Root 'data\io.github.cristeigabriela.BgBeGone.png') -Ico $ico
    & (Join-Path $PSScriptRoot 'testdata\Add-StandInParts.ps1') -Bundle $bundle

    # --- Build it -------------------------------------------------------------------
    $name = "bg-be-gone-test-$TestName-setup"
    $defines = @('/DAppVer=0.0.0', '/DVariant=directml', "/DBundle=$bundle", "/DIcon=$ico",
                 "/DOutDir=$work", "/DOutName=$name", '/DLongestPath=100', "/DTestName=$TestName")
    & { $ErrorActionPreference = 'Continue'; & $Iscc /Q @defines (Join-Path $PSScriptRoot 'bgbegone.iss') 2>&1 | ForEach-Object { "$_" } | Out-Host }
    if ($LASTEXITCODE -ne 0) { throw "ISCC failed ($LASTEXITCODE)" }
    Write-Host "==> Built $name.exe"

    # --- Run it with its default tasks -------------------------------------------------
    $p = Start-Process -FilePath (Join-Path $work "$name.exe") -Wait -PassThru -ArgumentList (
        "/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /CURRENTUSER /DIR=`"$app`" /LOG=`"$log`"")
    # The stand-in has no worker to start, so Setup reports the failed probe; that's the point.
    Write-Host "Setup exited $($p.ExitCode) (1 expected: the stand-in has no worker to start)"
    $lines = @(Get-Content -LiteralPath $log)
    $check = @($lines | Where-Object { $_ -match 'GPU check' })
    $task = @($lines | Where-Object { $_ -match 'PyTorch task selected: (\d)' })
    $check + $task | ForEach-Object { Write-Host "  log: $_" }
} finally {
    $uninstaller = Join-Path $app 'unins000.exe'
    if (Test-Path -LiteralPath $uninstaller) {
        $u = Start-Process -FilePath $uninstaller -Wait -PassThru -ArgumentList '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART'
        Write-Host "Uninstall exited $($u.ExitCode)"
    }
}

$failures = @()
if (-not $check) { $failures += 'Setup ran no GPU check' }
$wantCheck = if ($Expect -eq 'Offered') { 'PyTorch offered for' } else { 'no PyTorch for' }
if (-not ($check -match $wantCheck)) { $failures += "the GPU check didn't say '$wantCheck'" }
$wantTask = if ($Expect -eq 'Offered') { 'selected: 1' } else { 'selected: 0' }
if (-not ($task -match $wantTask)) { $failures += "the PyTorch task wasn't '$wantTask' by default" }
if ($p.ExitCode -ne 1) { $failures += "Setup exited $($p.ExitCode), not 1 for the stand-in's failed swap" }
$progId = "HKCU:\Software\Classes\bg-be-gone-$TestName.Image"
if (Test-Path -LiteralPath $progId) { $failures += "uninstall left $progId" }
if ($failures) {
    Get-Content -LiteralPath $log -Tail 40 | ForEach-Object { Write-Host "  $_" }
    throw ($failures -join '; ')
}
Remove-Item -LiteralPath $work -Recurse -Force
Write-Host "Setup's PyTorch task: $Expect, as expected."
