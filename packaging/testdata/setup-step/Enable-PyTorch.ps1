<#
  A stand-in for Enable-PyTorch.ps1 (test-setup-pytorch-step.ps1). It records
  how Setup ran it, in pytorch-step.json in Setup's {app} folder, then fails
  the way the real one does: "!! <why>" in -LogFile, and exit 1.
#>
[CmdletBinding()]
param(
    [switch]$WaitOnExit,
    [string]$LogFile,
    [string]$Stage
)

$ErrorActionPreference = 'Stop'
# tools\ in the staging folder, in {app}.
$app = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$record = [ordered]@{
    script = $PSCommandPath
    command_line = [Environment]::CommandLine
    wait_on_exit = [bool]$WaitOnExit
    stage = $Stage
    # Whether the swap already ran: it must not have.
    runtime_in_place = Test-Path -LiteralPath (Join-Path $app 'runtime')
}
Set-Content -LiteralPath (Join-Path $app 'pytorch-step.json') -Value ($record | ConvertTo-Json) -Encoding UTF8

if ($LogFile) { $null = Start-Transcript -LiteralPath $LogFile -Force }
Write-Host '!! The stand-in has no PyTorch to install.'
if ($LogFile) { $null = Stop-Transcript }
exit 1
