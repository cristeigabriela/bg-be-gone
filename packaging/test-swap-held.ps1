<#
.SYNOPSIS
  Check setup-runtime.ps1's runtime swap when something holds the install's
  folder. For CI and local runs.

.DESCRIPTION
  Works on stand-in installs in a temporary folder: a runtime and a copy
  Setup left ready, each with an inventory and a versions.json. Programs
  are copies of ping.exe, which runs as long as it's told to. Other
  processes hold real Windows handles: a file open, or their current
  folder inside the runtime.

  Setup's swap:
  - a file held for 3 s: the swap tries again and goes through;
  - a file held for good: the copy waits, ready, and the holder is named;
  - a process's current folder there: "something has the folder open";
  - a file in the ready copy held: that holder is named;
  - bg-be-gone itself running: it says so at once, without retrying.

  The launcher's swap:
  - a ready copy built from this install for its release goes in, while
    the launcher itself runs from the runtime;
  - one built from another install, or holding another release than its
    record says, stays where it is;
  - a refused swap leaves the installed runtime as it was;
  - while Setup holds its lock, nothing happens.

  Every process the test starts is ended at the end. The file holder is
  testdata\swap-held\Hold-File.ps1.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'BgBeGone.Windows.psm1') -Force
$setupRuntime = Join-Path $PSScriptRoot 'setup-runtime.ps1'
$shell = (Get-Process -Id $PID).Path
$shellName = Split-Path -Leaf $shell
$ping = Join-Path $env:SystemRoot 'System32\PING.EXE'
$work = New-PrivateTempDir 'bgbg-swap-held'
$started = New-Object System.Collections.Generic.List[Diagnostics.Process]
$failures = New-Object System.Collections.Generic.List[string]

# setup-runtime.ps1's exit codes, as the checks below expect them.
$ExitSwapped = 0
$ExitWaiting = 2
$ExitNothing = 3

# Setup gives up once its next wait would pass its 10 s ($SetupRetrySeconds),
# and a wait is at most 2 s ($LongestRetryMs): a held folder fails no sooner
# than 8 s. The exact moment depends on how long each try takes.
$SoonestGiveUpSeconds = 8

function Assert-That([bool]$Condition, [string]$Promise) {
    Write-Host ("  {0} {1}" -f $(if ($Condition) { 'ok  ' } else { 'FAIL' }), $Promise)
    if (-not $Condition) { $failures.Add($Promise) }
}

function New-StandInRuntime {
    <# A runtime at $Dir, as a release lays it out where it matters here. #>
    param([Parameter(Mandatory)][string]$Dir, [Parameter(Mandatory)][string]$App)
    New-Item -ItemType Directory -Force (Join-Path $Dir 'bin'), (Join-Path $Dir 'tools') | Out-Null
    Copy-Item -LiteralPath $ping (Join-Path $Dir 'bin\pythonw.exe')
    Set-Content -LiteralPath (Join-Path $Dir 'bin\held.txt') -Value 'a file a scan could hold' -Encoding ASCII
    Write-Utf8File (Join-Path $Dir 'versions.json') "{`"app`": `"$App`", `"variant`": `"directml`"}"
    Write-Inventory $Dir
}

function New-StandInInstall {
    <#
    .SYNOPSIS
      Setup's folder: runtime at 1.5.0, and runtime.new-0000aaaa at $Ready,
      which Setup left ready. Returns the folder.
    #>
    param(
        [Parameter(Mandatory)][string]$Name,
        [string]$Ready = '1.5.1',
        # The release the record says the copy is for; its app by default.
        [string]$TargetApp = $Ready,
        # The install the record says it was built from; this one by default.
        [string]$Source
    )
    $app = Join-Path $work $Name
    New-StandInRuntime (Join-Path $app 'runtime') -App '1.5.0'
    New-StandInRuntime (Join-Path $app 'runtime.new-0000aaaa') -App $Ready
    if (-not $Source) { $Source = Get-RuntimeIdentity (Join-Path $app 'runtime') }
    Write-StagingRecord $app ([ordered]@{
        staging = 'runtime.new-0000aaaa'; state = 'ready'; source = $Source
        target = "app=$TargetApp;variant=directml;parts=0000;pytorch=none"
    })
    $app
}

function Get-InstalledApp {
    param([Parameter(Mandatory)][string]$App)
    ([IO.File]::ReadAllText((Join-Path $App 'runtime\versions.json')) | ConvertFrom-Json).app
}

function Start-Hidden {
    <# A program with no window, from $work; added to the processes ended at the end. #>
    param([Parameter(Mandatory)][string]$Program, [string]$Arguments, [string]$Folder = $work)
    $psi = New-Object Diagnostics.ProcessStartInfo
    $psi.FileName = $Program
    $psi.Arguments = $Arguments
    $psi.WorkingDirectory = $Folder
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true
    $p = [Diagnostics.Process]::Start($psi)
    $started.Add($p)
    $p
}

function Start-FileHolder {
    <# Another process with $Path open, sharing reading and writing as an antivirus scan does, for $Seconds. #>
    param([Parameter(Mandatory)][string]$Path, [Parameter(Mandatory)][int]$Seconds)
    $holder = Join-Path $PSScriptRoot 'testdata\swap-held\Hold-File.ps1'
    $p = Start-Hidden $shell "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$holder`" -Path `"$Path`" -Seconds $Seconds"
    if ($p.StandardOutput.ReadLine() -ne 'held') { throw "the stand-in holder of $Path didn't start" }
    $p
}

function Start-Lingering {
    <# A copy of ping.exe that runs for ten minutes, from $Folder as its current folder. #>
    param([Parameter(Mandatory)][string]$Exe, [string]$Folder = $work)
    Start-Hidden $Exe '-n 600 127.0.0.1' $Folder
}

function Invoke-SetupRuntime {
    <# setup-runtime.ps1 in a PowerShell of its own, timed. #>
    param([Parameter(Mandatory)][string[]]$Arguments)
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $out = & { $ErrorActionPreference = 'Continue'
               & $shell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $setupRuntime @Arguments 2>&1 |
                   ForEach-Object { "$_" } }
    $run = @{ Code = $LASTEXITCODE; Output = @($out); Seconds = $clock.Elapsed.TotalSeconds }
    $run.Reason = @($run.Output | Where-Object { $_ -like '!! *' } | Select-Object -Last 1)
    Write-Host ("  exit {0} in {1:N1} s{2}" -f $run.Code, $run.Seconds, $(if ($run.Reason) { ": $($run.Reason)" } else { '' }))
    $run
}

function Invoke-Install {
    <# The swap Setup runs after the probe, for a copy already ready. #>
    param([Parameter(Mandatory)][string]$App)
    Invoke-SetupRuntime @('-Action', 'Install', '-App', $App, '-Staged', (Join-Path $App 'runtime.new-0000aaaa'))
}

function Invoke-LaunchSwap {
    <# The swap the launcher runs at start, as process $LauncherPid. #>
    param([Parameter(Mandatory)][string]$App, [Parameter(Mandatory)][int]$LauncherPid)
    Invoke-SetupRuntime @('-Action', 'Swap', '-App', $App, '-Staged', (Join-Path $App 'runtime.new-0000aaaa'),
                          '-LauncherPid', $LauncherPid)
}

function Test-StillReady {
    <# The copy waits, ready, and the installed runtime is the one it was. #>
    param([Parameter(Mandatory)][string]$App, [Parameter(Mandatory)][string]$Case)
    $record = Read-StagingRecord $App
    Assert-That ($record -and $record.state -eq 'ready' -and -not $record.Contains('old')) "$($Case): the copy is still recorded as ready"
    Assert-That (Test-Path -LiteralPath (Join-Path $App 'runtime.new-0000aaaa\versions.json')) "$($Case): the copy is still there"
    Assert-That ((Get-InstalledApp $app) -eq '1.5.0') "$($Case): the installed runtime is still 1.5.0"
}

$savedLocal = $env:LOCALAPPDATA
try {
    # The swap registers the install with the data folder: a scratch one.
    $env:LOCALAPPDATA = Join-Path $work 'local'
    New-Item -ItemType Directory -Force $env:LOCALAPPDATA | Out-Null

    Write-Host '-- Setup: a file in the runtime held for 3 s'
    $app = New-StandInInstall 'brief'
    $holder = Start-FileHolder (Join-Path $app 'runtime\bin\held.txt') 3
    $run = Invoke-Install $app
    Assert-That ($run.Code -eq $ExitSwapped) "the swap went through once the hold ended (exit $($run.Code))"
    Assert-That ([bool]($run.Output -match 'Refused, trying again')) 'it tried again'
    Assert-That ($run.Seconds -lt 10) ("it took {0:N1} s, inside the 10 s it tries for" -f $run.Seconds)
    Assert-That ((Get-InstalledApp $app) -eq '1.5.1') 'the new runtime is in place'
    Assert-That (-not (Read-StagingRecord $app)) 'the staging record is gone'
    $null = $holder.WaitForExit(10000)

    Write-Host '-- Setup: a file in the runtime held for good'
    $app = New-StandInInstall 'held'
    $holder = Start-FileHolder (Join-Path $app 'runtime\bin\held.txt') 600
    $run = Invoke-Install $app
    Assert-That ($run.Code -eq $ExitWaiting) "the copy waits (exit $($run.Code))"
    Assert-That ("$($run.Reason)" -like "*open in $shellName (pid $($holder.Id))*") "the holder is named: $shellName, pid $($holder.Id)"
    Assert-That ("$($run.Reason)" -notmatch 'bg-be-gone is open') "it doesn't say bg-be-gone is open"
    Assert-That ($run.Seconds -ge $SoonestGiveUpSeconds) ("it tried for the whole window first ({0:N1} s)" -f $run.Seconds)
    Test-StillReady $app 'held for good'
    $holder.Kill(); $null = $holder.WaitForExit(5000)

    Write-Host '-- Setup: a process whose current folder is in the runtime'
    $app = New-StandInInstall 'cwd'
    $directoryHolder = Start-Lingering $ping (Join-Path $app 'runtime\bin')
    $run = Invoke-Install $app
    Assert-That ($run.Code -eq $ExitWaiting) "the copy waits (exit $($run.Code))"
    Assert-That ("$($run.Reason)" -like "*Something has bg-be-gone's folder $app\runtime open*") 'it says something has the folder open, with its path'
    Assert-That ("$($run.Reason)" -notmatch 'bg-be-gone is open') "it doesn't say bg-be-gone is open"
    Test-StillReady $app 'current folder'

    # A silent restart has no one to read the interactive holder diagnostic.
    # After the hold ends, the launcher can put the ready copy in at once.
    $run = Invoke-SetupRuntime @('-Action', 'Install', '-App', $app, '-InstallMode', 'AppUpdate',
                                 '-Staged', (Join-Path $app 'runtime.new-0000aaaa'))
    Assert-That ($run.Code -eq $ExitWaiting) 'a silent update also leaves the held runtime intact'
    Assert-That ("$($run.Reason)" -like "*Something holds $app\runtime,*") 'a silent restart reports the held folder'
    Test-StillReady $app 'silent update'
    $directoryHolder.Kill()
    $null = $directoryHolder.WaitForExit(5000)
    $run = Invoke-LaunchSwap $app $PID
    Assert-That ($run.Code -eq $ExitSwapped) 'the restart finished the swap once the folder was free'
    Assert-That ((Get-InstalledApp $app) -eq '1.5.1') 'the restart runs the ready version'

    Write-Host '-- Setup: a file in the ready copy held for good'
    $app = New-StandInInstall 'copyheld'
    $holder = Start-FileHolder (Join-Path $app 'runtime.new-0000aaaa\bin\held.txt') 600
    $run = Invoke-Install $app
    Assert-That ($run.Code -eq $ExitWaiting) "the copy waits (exit $($run.Code))"
    Assert-That ("$($run.Reason)" -like "*open in $shellName (pid $($holder.Id))*") 'the holder of the copy is named'
    Test-StillReady $app 'copy held'

    Write-Host '-- Setup: bg-be-gone itself running'
    $app = New-StandInInstall 'running'
    $running = Start-Lingering (Join-Path $app 'runtime\bin\pythonw.exe')
    $run = Invoke-Install $app
    Assert-That ($run.Code -eq $ExitWaiting) "the copy waits (exit $($run.Code))"
    Assert-That ("$($run.Reason)" -like "*bg-be-gone is open as pythonw.exe (pid $($running.Id))*") 'it says bg-be-gone is open, naming it'
    Assert-That ($run.Seconds -lt 9) ("it doesn't retry for bg-be-gone itself ({0:N1} s)" -f $run.Seconds)
    Test-StillReady $app 'bg-be-gone running'

    Write-Host "-- Launcher: a ready copy for this install, while the launcher runs from the runtime"
    $app = New-StandInInstall 'launch'
    $launcher = Start-Lingering (Join-Path $app 'runtime\bin\pythonw.exe')
    $run = Invoke-LaunchSwap $app $launcher.Id
    Assert-That ($run.Code -eq $ExitSwapped) "the copy went in (exit $($run.Code))"
    Assert-That ((Get-InstalledApp $app) -eq '1.5.1') 'the new runtime is in place'
    Assert-That (-not (Read-StagingRecord $app)) 'the staging record is gone'
    Assert-That (@(Get-ChildItem -LiteralPath $app -Directory -Filter 'runtime.old-*').Count -eq 1) 'the old runtime stays for the app to remove'

    Write-Host '-- Launcher: a ready copy built from another install'
    $app = New-StandInInstall 'stale' -Source ('0' * 64)
    $launcher = Start-Lingering (Join-Path $app 'runtime\bin\pythonw.exe')
    $run = Invoke-LaunchSwap $app $launcher.Id
    Assert-That ($run.Code -eq $ExitNothing) "nothing was swapped (exit $($run.Code))"
    Assert-That ([bool]($run.Output -match 'built from another install')) 'it says why'
    Test-StillReady $app 'stale source'

    # A leftover from another Setup: the copy holds 1.5.2, its record says another release.
    Write-Host "-- Launcher: a ready copy that isn't the release its record names"
    $app = New-StandInInstall 'other' -Ready '1.5.2' -TargetApp '1.5.0'
    $launcher = Start-Lingering (Join-Path $app 'runtime\bin\pythonw.exe')
    $run = Invoke-LaunchSwap $app $launcher.Id
    Assert-That ($run.Code -eq $ExitNothing) "nothing was swapped (exit $($run.Code))"
    Assert-That ([bool]($run.Output -match "holds '1\.5\.2', not the '1\.5\.0'")) 'it says why'
    Test-StillReady $app 'another release'

    Write-Host '-- Launcher: a file in the runtime held for good'
    $app = New-StandInInstall 'launchheld'
    $launcher = Start-Lingering (Join-Path $app 'runtime\bin\pythonw.exe')
    $holder = Start-FileHolder (Join-Path $app 'runtime\bin\held.txt') 600
    $run = Invoke-LaunchSwap $app $launcher.Id
    Assert-That ($run.Code -eq $ExitWaiting) "the copy waits (exit $($run.Code))"
    Assert-That ($run.Seconds -lt 9) ("the start isn't held up for long ({0:N1} s)" -f $run.Seconds)
    Assert-That ("$($run.Reason)" -notmatch 'bg-be-gone is open') "it doesn't take the launcher for another bg-be-gone"
    Test-StillReady $app 'launcher refused'

    Write-Host '-- Launcher: another bg-be-gone running'
    $app = New-StandInInstall 'other-app'
    $launcher = Start-Lingering (Join-Path $app 'runtime\bin\pythonw.exe')
    $other = Start-Lingering (Join-Path $app 'runtime\bin\pythonw.exe')
    $run = Invoke-LaunchSwap $app $launcher.Id
    Assert-That ($run.Code -eq $ExitWaiting) "the copy waits (exit $($run.Code))"
    Assert-That ("$($run.Reason)" -like "*pythonw.exe (pid $($other.Id))*" -and "$($run.Reason)" -notlike "*pid $($launcher.Id))*") 'it names the other one, not the launcher'
    Test-StillReady $app 'another bg-be-gone'

    Write-Host '-- Launcher: while Setup holds its lock'
    $app = New-StandInInstall 'locked'
    $lock = Enter-StagingLock $app
    try {
        $run = Invoke-LaunchSwap $app $PID
        Assert-That ($run.Code -eq $ExitNothing) "nothing was swapped (exit $($run.Code))"
        Test-StillReady $app 'Setup running'
    } finally {
        $lock.Dispose()
    }
} finally {
    $env:LOCALAPPDATA = $savedLocal
    foreach ($p in $started) { if (-not $p.HasExited) { $p.Kill(); $null = $p.WaitForExit(5000) } }
    # Tolerated, but said: our own scratch folder; a leftover there must not hide a result.
    try { Remove-Item -LiteralPath $work -Recurse -Force } catch { Write-Warning "Could not remove $($work): $_" }
}
if ($failures.Count) { throw "$($failures.Count) swap check(s) failed: $($failures -join '; ')" }
Write-Host 'Every swap check passed.'
exit 0
