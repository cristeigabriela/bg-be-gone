<#
.SYNOPSIS
  Check Apply-Update.ps1, the helper that installs an update once the app has
  closed: it waits for the app's processes, checks the Setup, passes the
  install's scope and folder to it, and records its exit code. For CI and
  local runs.

.DESCRIPTION
  Setup is a stand-in batch file that records its arguments and exits with
  the code a case asks for; the app is a stand-in process that runs until
  the test lets it end. Both are in testdata\apply-update.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'BgBeGone.Windows.psm1') -Force
$failures = New-Object System.Collections.Generic.List[string]
$testdata = Join-Path $PSScriptRoot 'testdata\apply-update'
$helper = Join-Path $PSScriptRoot 'Apply-Update.ps1'
$powershell = (Get-Process -Id $PID).Path
$work = New-PrivateTempDir 'bgbg-apply-update-test'
$DeadlineSeconds = 60

function Add-Failure([string]$Text) { $failures.Add($Text) }

function New-Case {
    <#
      A folder for one case: an install folder with a space in its name, with
      a runtime at -Installed, and a copy of the stand-in Setup.
    #>
    param([string]$Name, [string]$Installed = '1.5.0')
    $root = Join-Path $work $Name
    $app = Join-Path $root 'bg be gone'
    New-Item -ItemType Directory -Force (Join-Path $app 'runtime') | Out-Null
    Write-Utf8File (Join-Path $app 'runtime\versions.json') (@{ app = $Installed } | ConvertTo-Json)
    $setup = Join-Path $root 'bg-be-gone-1.6.0-win64-setup.cmd'
    Copy-Item -LiteralPath (Join-Path $testdata 'stand-in-setup.cmd') $setup
    return [pscustomobject]@{
        Root   = $root
        App    = $app
        Setup  = $setup
        Sha256 = (Get-FileHash -LiteralPath $setup -Algorithm SHA256).Hash.ToLowerInvariant()
        Args   = Join-Path $root 'setup-args.txt'
        Result = Join-Path $root 'result.json'
        Log    = Join-Path $root 'setup.log'
    }
}

function Start-Helper {
    <# The helper, as the app starts it; returns its process. #>
    param($Case, [string]$Scope = 'CurrentUser', [string]$WaitPid = '', [int]$SetupExit = 0, [string]$Sha256 = $Case.Sha256)
    $env:BGBG_TEST_ARGS = $Case.Args
    $env:BGBG_TEST_EXIT = "$SetupExit"
    $arguments = @(
        '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', "`"$helper`"",
        '-Setup', "`"$($Case.Setup)`"", '-Sha256', $Sha256, '-Version', '1.6.0', '-Scope', $Scope,
        '-App', "`"$($Case.App)`"", '-SetupLog', "`"$($Case.Log)`"", '-ResultFile', "`"$($Case.Result)`""
    )
    if ($WaitPid) { $arguments += @('-WaitPid', $WaitPid) }
    $process = Start-Process -FilePath $powershell -ArgumentList $arguments -WindowStyle Hidden -PassThru
    $null = $process.Handle
    return $process
}

function Wait-Exit($Process, [string]$What) {
    if (-not $Process.WaitForExit($DeadlineSeconds * 1000)) {
        $Process.Kill()
        throw "$What didn't end within $DeadlineSeconds s"
    }
}

function Read-Result($Case) {
    if (-not (Test-Path -LiteralPath $Case.Result)) { return $null }
    return [IO.File]::ReadAllText($Case.Result) | ConvertFrom-Json
}

function Read-SetupCommandLine($Case) {
    <# The command line each run of the stand-in Setup got, one line per run. #>
    if (-not (Test-Path -LiteralPath $Case.Args)) { return @() }
    return @(Get-Content -LiteralPath $Case.Args)
}

try {
    # --- It waits for the app's processes before Setup runs ---------------------
    $case = New-Case 'waits'
    $release = Join-Path $case.Root 'app-closed'
    $app = Start-Process -FilePath $powershell -WindowStyle Hidden -PassThru -ArgumentList @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$(Join-Path $testdata 'stand-in-app.ps1')`"", '-Until', "`"$release`"")
    $null = $app.Handle
    # A process id that's already gone is skipped, not waited for.
    $gone = Start-Process -FilePath $powershell -ArgumentList '-NoProfile', '-Command', 'exit' -WindowStyle Hidden -PassThru
    $gone.WaitForExit()
    $helperProcess = Start-Helper $case -WaitPid "$($app.Id),$($gone.Id)"
    # The helper must still be waiting while the app runs: it never got to Setup.
    $watch = [Diagnostics.Stopwatch]::StartNew()
    while ($watch.Elapsed.TotalSeconds -lt 3) {
        if ((Read-SetupCommandLine $case).Count -or $helperProcess.HasExited) { break }
        Start-Sleep -Milliseconds 100
    }
    if ((Read-SetupCommandLine $case).Count) { Add-Failure 'Setup ran while the app was still running' }
    if ($helperProcess.HasExited) { Add-Failure "the helper ended while the app was still running: $((Read-Result $case) | ConvertTo-Json -Compress)" }
    Set-Content -LiteralPath $release -Value 'closed'
    Wait-Exit $app 'the stand-in app'
    Wait-Exit $helperProcess 'the helper, once the app closed'
    $result = Read-Result $case
    Write-Host "waited for the app: setup ran with $((Read-SetupCommandLine $case) -join ' '); result $($result | ConvertTo-Json -Compress)"
    if (-not (Read-SetupCommandLine $case).Count) { Add-Failure 'Setup never ran once the app had closed' }
    if (-not $result -or $result.exit_code -ne 0) { Add-Failure "the result after Setup exited 0 isn't 0: $($result | ConvertTo-Json -Compress)" }

    # --- It passes the scope, the folder, the log and /APPUPDATE through -------
    foreach ($scope in @(
            # An all-users install: Setup asks for an administrator through UAC as it runs.
            @{ Name = 'AllUsers'; Switch = '/ALLUSERS'; Other = '/CURRENTUSER' },
            # A per-user install: no UAC.
            @{ Name = 'CurrentUser'; Switch = '/CURRENTUSER'; Other = '/ALLUSERS' })) {
        $case = New-Case "scope-$($scope.Name)"
        Wait-Exit (Start-Helper $case -Scope $scope.Name) "the helper for $($scope.Name)"
        # Its command line, as Setup reads it: one argument per space outside quotes.
        $given = " $((Read-SetupCommandLine $case) -join ' ') "
        Write-Host "$($scope.Name):$given"
        foreach ($expected in @('/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', $scope.Switch, "/DIR=`"$($case.App)`"", "/LOG=`"$($case.Log)`"", '/APPUPDATE')) {
            if (-not $given.Contains(" $expected ")) { Add-Failure "$($scope.Name): Setup wasn't given $expected; it got:$given" }
        }
        if ($given.Contains(" $($scope.Other) ")) { Add-Failure "$($scope.Name): Setup was also given $($scope.Other)" }
    }

    # --- Setup's exit code is the result, whatever it is ----------------------
    foreach ($exit in @(
            # bg-be-gone was open again at the swap: the ready copy waits.
            10,
            # Inno Setup's PrepareToInstall refusal: the scope or folder didn't match.
            7)) {
        $case = New-Case "exit-$exit"
        Wait-Exit (Start-Helper $case -SetupExit $exit) "the helper with Setup exiting $exit"
        $result = Read-Result $case
        if (-not $result -or $result.exit_code -ne $exit -or $result.reason) {
            Add-Failure "Setup exited $exit, but the result reads $($result | ConvertTo-Json -Compress)"
        }
        if ($result -and $result.setup_log -ne $case.Log) { Add-Failure "the result names the log $($result.setup_log), not $($case.Log)" }
        if ($result -and $result.version -ne '1.6.0') { Add-Failure "the result names version $($result.version)" }
    }

    # --- A Setup whose hash changed since its check never runs ----------------
    $case = New-Case 'wrong-hash'
    Wait-Exit (Start-Helper $case -Sha256 ('0' * 64)) 'the helper with a wrong hash'
    $result = Read-Result $case
    Write-Host "wrong hash: $($result | ConvertTo-Json -Compress)"
    if ((Read-SetupCommandLine $case).Count) { Add-Failure 'a Setup whose hash changed was run' }
    if (-not $result -or $result.exit_code -ne -1 -or $result.reason -notlike '*sha256*') {
        Add-Failure "a wrong hash isn't reported as such: $($result | ConvertTo-Json -Compress)"
    }

    # --- An install already at the version isn't run again ---------------------
    $case = New-Case 'already' -Installed '1.6.0'
    Wait-Exit (Start-Helper $case) 'the helper on an install already updated'
    $result = Read-Result $case
    if ((Read-SetupCommandLine $case).Count) { Add-Failure 'Setup ran again over an install already at its version' }
    if (-not $result -or $result.exit_code -ne 0) { Add-Failure "an install already at the version isn't reported installed: $($result | ConvertTo-Json -Compress)" }
} finally {
    Remove-Item Env:BGBG_TEST_ARGS, Env:BGBG_TEST_EXIT -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}

if ($failures.Count) {
    $failures | ForEach-Object { Write-Host "FAIL: $_" }
    throw "$($failures.Count) check(s) failed"
}
Write-Host 'Apply-Update.ps1: all checks passed'
