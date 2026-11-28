<#
.SYNOPSIS
  Check how Enable-PyTorch.ps1 stages a worker: only the files its inventory
  lists go into the copy, and a copy that fails leaves nothing behind. For
  CI (no GPU) and local runs.

.DESCRIPTION
  Works on stand-in workers in a temporary folder: no download, no GPU. The
  failing copy is a worker whose inventory names a path outside it, which
  Copy-InventoriedTree refuses after the staging folder exists.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'BgBeGone.Windows.psm1') -Force
$failures = New-Object System.Collections.Generic.List[string]
$work = New-PrivateTempDir 'bgbg-stage-test'

function New-StandInWorker([string]$Dir) {
    New-Item -ItemType Directory -Force (Join-Path $Dir 'Lib\site-packages') | Out-Null
    Set-Content -LiteralPath (Join-Path $Dir 'python.exe') -Value 'stand-in'
    Set-Content -LiteralPath (Join-Path $Dir 'Lib\site-packages\ours.py') -Value 'x = 1'
    Set-Content -LiteralPath (Join-Path $Dir 'profile.json') -Value '{"engines": ["ort"], "variant": "directml"}'
    Write-Inventory $Dir
}

try {
    # --- Only listed files are copied ---------------------------------------
    $worker = Join-Path $work 'worker'
    New-StandInWorker $worker
    Set-Content -LiteralPath (Join-Path $worker 'notes.txt') -Value "the user's, added after the build"
    $staged = Join-Path $work 'worker.new-test'
    Copy-InventoriedTree -Source $worker -Dest $staged
    foreach ($rel in 'python.exe', 'Lib\site-packages\ours.py', 'profile.json', 'bg-be-gone-files.txt') {
        if (-not (Test-Path -LiteralPath (Join-Path $staged $rel))) { $failures.Add("the copy lacks $rel, which the inventory lists") }
    }
    if (Test-Path -LiteralPath (Join-Path $staged 'notes.txt')) {
        $failures.Add("the copy took notes.txt, which the inventory doesn't list, so a later uninstall would delete it")
    }
    if (-not (Test-Path -LiteralPath (Join-Path $worker 'notes.txt'))) { $failures.Add('the source lost notes.txt') }

    # --- A copy that fails goes, and the worker stays -----------------------
    $broken = Join-Path $work 'broken\worker'
    New-StandInWorker $broken
    Add-Content -LiteralPath (Join-Path $broken 'bg-be-gone-files.txt') -Value '..\outside.txt'
    $out = & { $ErrorActionPreference = 'Continue'
               powershell -NoProfile -File (Join-Path $PSScriptRoot 'Enable-PyTorch.ps1') -WorkerDir $broken -GfxArch gfx1031 2>&1 |
                   ForEach-Object { "$_" } }
    $code = $LASTEXITCODE
    $left = @(Get-ChildItem -LiteralPath (Split-Path -Parent $broken) -Directory -Filter 'worker.new-*')
    Write-Host "Enable-PyTorch.ps1 on a worker that can't be copied: exit $code"
    $out | Select-Object -Last 3 | ForEach-Object { Write-Host "  $_" }
    if ($code -eq 0) { $failures.Add('Enable-PyTorch.ps1 succeeded on a worker it could not copy') }
    if (-not ($out -match 'not a path inside the folder')) { $failures.Add('the failure was not the copy refusing the bad path') }
    if ($left.Count) { $failures.Add("the failed copy left $($left.Name -join ', ')") }
    if (-not (Test-Path -LiteralPath (Join-Path $broken 'Lib\site-packages\ours.py'))) { $failures.Add('the worker itself was touched') }
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force
}

if ($failures.Count) {
    $failures | ForEach-Object { Write-Host "FAIL: $_" -ForegroundColor Red }
    throw "$($failures.Count) staging check(s) failed"
}
Write-Host 'Every staging check passed.'
# Enable-PyTorch.ps1 exits 1 on purpose above, and CI's PowerShell step exits
# with the last native exit code; this script's result is the checks'.
exit 0
