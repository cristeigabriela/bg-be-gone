<#
.SYNOPSIS
  Install a downloaded bg-be-gone update once the app has closed.

.DESCRIPTION
  The app starts this, hidden, as its window closes (src\bgbg\winupdate.py).
  It waits for the app's processes to exit, checks the Setup it downloaded,
  then runs that Setup silently, with the install's own scope and folder.

  Setup's /APPUPDATE makes it check, before it extracts anything, that this
  scope's uninstall registration names this folder (bgbegone.iss).

  It writes what happened to -ResultFile, which the app reads at its next
  launch: Setup's exit code (0 installed, 10 bg-be-gone was open again so
  the update waits ready, anything else failed), Setup's log, and its own
  reason when Setup never ran.

  With -Restart (Restart to Update), it starts bg-be-gone again afterwards,
  whatever Setup did: the old version runs on a failure, and says why.

.PARAMETER Setup
  The downloaded Setup.

.PARAMETER Sha256
  Its sha256, as the release's SHA256SUMS lists it. Checked again here: the
  file waited in a folder this user's other installs share.

.PARAMETER Version
  The version it installs. An install already at it isn't run again.

.PARAMETER Scope
  AllUsers or CurrentUser: the install's scope, from its uninstall registration.

.PARAMETER App
  The install folder Setup updates, {app}.

.PARAMETER WaitPid
  The process ids to wait for, comma-separated: the app, its worker, and an
  earlier helper that may still run.

.PARAMETER SetupLog
  Where Setup writes its log (/LOG), kept for a bug report.

.PARAMETER ResultFile
  Where to write the result, as JSON.

.PARAMETER Restart
  Start bg-be-gone again once Setup has exited.

.PARAMETER WaitSeconds
  How long to wait for the processes to exit.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Setup,
    [Parameter(Mandatory = $true)][string]$Sha256,
    [Parameter(Mandatory = $true)][string]$Version,
    [Parameter(Mandatory = $true)][ValidateSet('AllUsers', 'CurrentUser')][string]$Scope,
    [Parameter(Mandatory = $true)][string]$App,
    [string]$WaitPid = '',
    [Parameter(Mandatory = $true)][string]$SetupLog,
    [Parameter(Mandatory = $true)][string]$ResultFile,
    [switch]$Restart,
    [int]$WaitSeconds = 1800
)

$ErrorActionPreference = 'Stop'

# Inno Setup's command-line override for each scope (PrivilegesRequiredOverridesAllowed=commandline).
$ScopeSwitch = @{ AllUsers = '/ALLUSERS'; CurrentUser = '/CURRENTUSER' }

function Write-Result {
    <# The result file, in one step: the app may read it at any time. #>
    param([int]$ExitCode, [string]$Reason)
    $record = [ordered]@{
        version   = $Version
        exit_code = $ExitCode
        setup_log = $SetupLog
        reason    = $Reason
    }
    $folder = Split-Path -Parent $ResultFile
    if (-not (Test-Path -LiteralPath $folder)) { New-Item -ItemType Directory -Force $folder | Out-Null }
    $tmp = "$ResultFile.tmp"
    [IO.File]::WriteAllText($tmp, ($record | ConvertTo-Json), (New-Object Text.UTF8Encoding($false)))
    Move-Item -LiteralPath $tmp -Destination $ResultFile -Force
}

function Wait-AppExit {
    <#
      Wait for each process to exit; throws if one outlives the deadline.
      Each is taken by its handle at once, so a later process reusing its id
      isn't waited for.
    #>
    param([string]$Ids, [int]$Seconds)
    $processes = @()
    foreach ($id in ($Ids -split ',' | Where-Object { $_.Trim() })) {
        try {
            $p = Get-Process -Id ([int]$id) -ErrorAction Stop
            $null = $p.Handle  # held from here, so its exit is seen even once the id is reused
            $processes += $p
        } catch [Microsoft.PowerShell.Commands.ProcessCommandException] {
            continue  # already gone
        }
    }
    $deadline = [DateTime]::UtcNow.AddSeconds($Seconds)
    foreach ($p in $processes) {
        $left = [int][Math]::Max(0, ($deadline - [DateTime]::UtcNow).TotalMilliseconds)
        if (-not $p.WaitForExit($left)) { throw "bg-be-gone was still running after $Seconds s" }
    }
}

function Get-InstalledVersion {
    <# The version in the install's runtime now; '' if it can't be read. #>
    $path = Join-Path $App 'runtime\versions.json'
    try {
        return [string](Get-Content -LiteralPath $path -Raw -Encoding UTF8 | ConvertFrom-Json).app
    } catch {
        return ''
    }
}

function Start-App {
    <# bg-be-gone as its shortcuts start it, from {app}: not inside the runtime a later Setup renames. #>
    $launcher = Join-Path $App 'runtime\bin\pythonw.exe'
    if (Test-Path -LiteralPath $launcher -PathType Leaf) {
        Start-Process -FilePath $launcher -ArgumentList '-m', 'bg_be_gone_launch' -WorkingDirectory $App
    }
}

function Invoke-Update {
    <# Wait, check, run Setup; returns Setup's exit code, or throws with the reason Setup never ran. #>
    Wait-AppExit -Ids $WaitPid -Seconds $WaitSeconds
    if (-not (Test-Path -LiteralPath $Setup -PathType Leaf)) { throw "the downloaded Setup is gone: $Setup" }
    # Windows PowerShell can inherit a module path without Get-FileHash.
    Import-Module (Join-Path $PSScriptRoot 'BgBeGone.Windows.psm1')
    $sha = [Security.Cryptography.SHA256]::Create()
    try {
        $actual = Get-FileSha256 -Path $Setup -Sha $sha
    } finally {
        $sha.Dispose()
    }
    if ($actual -ne $Sha256.ToLowerInvariant()) {
        throw "the downloaded Setup changed since its check: its sha256 is $actual, not $Sha256"
    }
    if ((Get-InstalledVersion) -eq $Version) {
        # An earlier helper put it in while this one waited for it.
        return 0
    }
    $arguments = @(
        '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', $ScopeSwitch[$Scope],
        "/DIR=`"$App`"", "/LOG=`"$SetupLog`"", '/APPUPDATE'
    )
    $process = Start-Process -FilePath $Setup -ArgumentList $arguments -WindowStyle Hidden -PassThru
    $null = $process.Handle  # without a handle taken before it exits, ExitCode reads empty
    $process.WaitForExit()
    return $process.ExitCode
}

# A second shortcut click mustn't start the old app while Restart to Update
# is waiting for it to exit. Windows drops the marker even if this helper dies.
$marker = $null
try {
    if ($Restart) {
        $folder = [IO.Path]::GetFullPath($App).TrimEnd('\').Replace('\', '/').ToLowerInvariant()
        $marker = [Threading.Mutex]::new($false, "Local\bg-be-gone.restart.$folder")
    }
    $code = Invoke-Update
    Write-Result -ExitCode $code -Reason ''
} catch {
    # -1: no Setup exit code, since Setup never ran.
    Write-Result -ExitCode -1 -Reason "$_"
} finally {
    if ($marker) { $marker.Dispose() }
}
if ($Restart) { Start-App }
