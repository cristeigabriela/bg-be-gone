<#
.SYNOPSIS
  Check what Setup records for the app's "What's new" dialog: the version an
  upgrade replaces, in the new runtime's versions.json (Set-UpdatedFrom). For
  CI and local runs.

.DESCRIPTION
  Works on stand-in runtimes in a temporary folder, from the versions.json
  files in testdata\updated-from.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'BgBeGone.Windows.psm1') -Force
$failures = New-Object System.Collections.Generic.List[string]
$testdata = Join-Path $PSScriptRoot 'testdata\updated-from'
$work = New-PrivateTempDir 'bgbg-updated-from-test'

function New-StandInRuntime([string]$Dir, [string]$Versions) {
    New-Item -ItemType Directory -Force $Dir | Out-Null
    if ($Versions) { Copy-Item -LiteralPath (Join-Path $testdata $Versions) (Join-Path $Dir 'versions.json') }
}

function Read-Record([string]$Dir) {
    return [IO.File]::ReadAllText((Join-Path $Dir 'versions.json')) | ConvertFrom-Json
}

try {
    # --- An upgrade records the installed version, and keeps the rest ------------
    $installed = Join-Path $work 'upgrade\runtime'
    $staged = Join-Path $work 'upgrade\runtime.new-test'
    New-StandInRuntime $installed 'installed-versions.json'
    New-StandInRuntime $staged 'staged-versions.json'
    Set-UpdatedFrom -Staged $staged -Installed $installed
    $record = Read-Record $staged
    if ($record.updated_from -ne '1.4.0') { $failures.Add("an upgrade from 1.4.0 recorded updated_from '$($record.updated_from)'") }
    if ($record.app -ne '1.5.0') { $failures.Add("the new runtime's own version changed to '$($record.app)'") }
    if ($record.worker.packages.'onnxruntime-directml' -ne '1.23.0') {
        $failures.Add("the worker's nested record was cut short: the app and bug reports read it")
    }
    if ((Read-Record $installed).updated_from) { $failures.Add('the installed runtime was changed') }

    # --- A fresh install records nothing ------------------------------------
    $fresh = Join-Path $work 'fresh\runtime.new-test'
    New-StandInRuntime $fresh 'staged-versions.json'
    Set-UpdatedFrom -Staged $fresh -Installed (Join-Path $work 'fresh\runtime')
    if ((Read-Record $fresh).updated_from) { $failures.Add('a fresh install recorded an updated_from: the app would show "What''s new"') }

    # --- An installed runtime that names no version records nothing ---------
    $unnamed = Join-Path $work 'unnamed\runtime'
    $unnamedStaged = Join-Path $work 'unnamed\runtime.new-test'
    New-StandInRuntime $unnamed 'no-app-versions.json'
    New-StandInRuntime $unnamedStaged 'staged-versions.json'
    Set-UpdatedFrom -Staged $unnamedStaged -Installed $unnamed
    if ((Read-Record $unnamedStaged).updated_from) { $failures.Add('an installed runtime with no version recorded one') }

    # --- A staged record linked to the installed one leaves it alone --------
    $linked = Join-Path $work 'linked\runtime'
    $linkedStaged = Join-Path $work 'linked\runtime.new-test'
    New-StandInRuntime $linked 'installed-versions.json'
    New-StandInRuntime $linkedStaged ''
    New-Item -ItemType HardLink -Path (Join-Path $linkedStaged 'versions.json') -Target (Join-Path $linked 'versions.json') | Out-Null
    Set-UpdatedFrom -Staged $linkedStaged -Installed $linked
    if ((Read-Record $linked).updated_from) { $failures.Add('the write went through a hard link into the installed runtime') }
    if ((Read-Record $linkedStaged).updated_from -ne '1.4.0') { $failures.Add('a linked staged record got no updated_from') }
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}

if ($failures.Count) {
    $failures | ForEach-Object { Write-Host "FAIL: $_" }
    throw "$($failures.Count) check(s) failed"
}
Write-Host 'Set-UpdatedFrom: all checks passed'
