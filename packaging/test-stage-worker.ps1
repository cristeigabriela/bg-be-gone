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

    # --- The failure is recorded where the window reads it --------------------
    $record = [IO.File]::ReadAllText((Join-Path $broken 'profile.json')) | ConvertFrom-Json
    Write-Host "profile.json after the failure: torch_failed = $($record.torch_failed)"
    if ($record.torch_failed -notmatch 'not a path inside the folder') {
        $failures.Add("profile.json doesn't say why adding PyTorch failed (torch_failed: '$($record.torch_failed)')")
    }
    if ($record.variant -ne 'directml' -or (@($record.engines) -join ',') -ne 'ort') {
        $failures.Add("recording the failure changed the rest of profile.json: $($record | ConvertTo-Json -Compress)")
    }

    # --- As Setup runs it: a console that waits, and the reason in its log ---
    # Setup's arguments for this step (bgbegone.iss, PsConsoleArgs): not
    # -NonInteractive, under which the wait for Enter throws and the console
    # closes before anyone can read why.
    $setupRun = Join-Path $work 'setup\worker'
    New-StandInWorker $setupRun
    Add-Content -LiteralPath (Join-Path $setupRun 'bg-be-gone-files.txt') -Value '..\outside.txt'
    $log = Join-Path $work 'enable-pytorch.log'
    # What a user would type before Enter. With stdin redirected, Read-Host
    # reads it from there and echoes it, without printing its prompt.
    $typed = 'enter-pressed'
    $out = & { $ErrorActionPreference = 'Continue'
               $typed | powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'Enable-PyTorch.ps1') `
                   -WorkerDir $setupRun -GfxArch gfx1031 -WaitOnExit -LogFile $log 2>&1 | ForEach-Object { "$_" } }
    $code = $LASTEXITCODE
    Write-Host "Enable-PyTorch.ps1 as Setup runs it: exit $code"
    $out | Select-Object -Last 3 | ForEach-Object { Write-Host "  $_" }
    if ($code -ne 1) { $failures.Add("a failure under -WaitOnExit exited $code, not 1") }
    if (-not ($out -contains $typed)) { $failures.Add('the console did not wait for Enter') }
    if ($out -match 'NonInteractive') { $failures.Add('the wait for Enter failed: the console would close at once') }
    $why = @(Get-Content -LiteralPath $log -ErrorAction SilentlyContinue | Where-Object { $_ -like '!! *' })
    if (-not ($why -match 'not a path inside the folder')) { $failures.Add("-LogFile has no '!! <why>' line for Setup to show") }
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
