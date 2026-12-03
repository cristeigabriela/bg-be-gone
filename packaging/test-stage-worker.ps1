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

    # --- As the window runs it (-Stage): the reason on stdout, nothing left --
    # The window's GPU support reads the "!! <why>" line from the output.
    # The window names the folder (-Stage <folder>): a profile folder's name can
    # have letters the console's code page can't print back. Spelled by code
    # point: Windows PowerShell reads this file as ANSI.
    $profileName = "Jo$([char]0xE3)o Gon$([char]0xE7)alves"
    $windowRun = Join-Path $work "$profileName\worker"
    New-StandInWorker $windowRun
    Add-Content -LiteralPath (Join-Path $windowRun 'bg-be-gone-files.txt') -Value '..\outside.txt'
    $out = & { $ErrorActionPreference = 'Continue'
               powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'Enable-PyTorch.ps1') `
                   -WorkerDir $windowRun -GfxArch gfx1031 -FindLinks (Join-Path $work 'downloads') `
                   -Stage "$windowRun.new-1234abcd" 2>&1 |
                   ForEach-Object { "$_" } }
    $code = $LASTEXITCODE
    $left = @(Get-ChildItem -LiteralPath (Split-Path -Parent $windowRun) -Directory -Filter 'worker.new-*')
    Write-Host "Enable-PyTorch.ps1 -Stage on a worker that can't be copied: exit $code"
    if ($code -ne 1) { $failures.Add("a failure under -Stage exited $code, not 1") }
    if (-not ($out -match '^!! .*not a path inside the folder')) { $failures.Add("-Stage printed no '!! <why>' line for the window") }
    if ($left.Count) { $failures.Add("the failed -Stage left $($left.Name -join ', ')") }

    # --- -Stage builds only a new copy of the worker, beside it --------------
    foreach ($bad in (Join-Path $work 'elsewhere'), $windowRun) {
        $out = & { $ErrorActionPreference = 'Continue'
                   powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'Enable-PyTorch.ps1') `
                       -WorkerDir $windowRun -GfxArch gfx1031 -Stage $bad 2>&1 | ForEach-Object { "$_" } }
        $code = $LASTEXITCODE
        Write-Host "Enable-PyTorch.ps1 -Stage $(Split-Path -Leaf $bad): exit $code"
        if ($code -ne 1) { $failures.Add("-Stage $bad exited $code, not 1") }
        if (-not ($out -match "isn't a new copy of")) { $failures.Add("-Stage $bad did not say why it refused") }
    }
    if (-not (Test-Path -LiteralPath (Join-Path $windowRun 'Lib\site-packages\ours.py'))) { $failures.Add('a refused -Stage touched the worker') }

    # --- -RemoveOld: the copy the window renamed aside, by its inventory ------
    $live = Join-Path $work 'swap\worker'
    New-StandInWorker $live
    $old = Join-Path $work 'swap\worker.old-1234abcd'
    New-StandInWorker $old
    Set-Content -LiteralPath (Join-Path $old 'notes.txt') -Value "the user's, added after the build"
    $out = & { $ErrorActionPreference = 'Continue'
               powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'Enable-PyTorch.ps1') `
                   -WorkerDir $live -RemoveOld $old 2>&1 | ForEach-Object { "$_" } }
    $code = $LASTEXITCODE
    Write-Host "Enable-PyTorch.ps1 -RemoveOld: exit $code"
    $out | Select-Object -Last 2 | ForEach-Object { Write-Host "  $_" }
    if ($code -ne 0) { $failures.Add("-RemoveOld exited $code") }
    if (Test-Path -LiteralPath (Join-Path $old 'Lib\site-packages\ours.py')) { $failures.Add('-RemoveOld left a file the old inventory lists') }
    if (-not (Test-Path -LiteralPath (Join-Path $old 'notes.txt'))) { $failures.Add("-RemoveOld deleted notes.txt, which the inventory doesn't list") }
    if (-not (Test-Path -LiteralPath (Join-Path $live 'Lib\site-packages\ours.py'))) { $failures.Add('-RemoveOld touched the live worker') }

    # --- -RemoveOld refuses anything but an old copy of the worker ------------
    $other = Join-Path $work 'swap\something-else'
    New-StandInWorker $other
    $out = & { $ErrorActionPreference = 'Continue'
               powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'Enable-PyTorch.ps1') `
                   -WorkerDir $live -RemoveOld $other 2>&1 | ForEach-Object { "$_" } }
    $code = $LASTEXITCODE
    Write-Host "Enable-PyTorch.ps1 -RemoveOld on another folder: exit $code"
    if ($code -ne 1) { $failures.Add("-RemoveOld on another folder exited $code, not 1") }
    if (-not ($out -match "isn't an old copy of")) { $failures.Add('-RemoveOld on another folder did not say why it refused') }
    if (-not (Test-Path -LiteralPath (Join-Path $other 'Lib\site-packages\ours.py'))) { $failures.Add('-RemoveOld removed a folder that is not an old copy') }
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
