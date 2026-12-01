<#
  A stand-in for setup-runtime.ps1 (test-setup-pytorch-step.ps1): the stand-in
  release has no worker or frontend to probe, so Install just moves it into
  place, and Uninstall removes it. Both work only inside the test's own
  install folder, which Setup passes as -App.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('Install', 'Uninstall')][string]$Action,
    [Parameter(Mandatory)][string]$App,
    [string]$Staged,
    [string]$LogFile
)

$ErrorActionPreference = 'Stop'
$runtime = Join-Path $App 'runtime'
if ($LogFile) { $null = Start-Transcript -LiteralPath $LogFile -Force }
try {
    if ($Action -eq 'Install') {
        Rename-Item -LiteralPath $Staged 'runtime'
        Write-Host "Stand-in runtime in place at $runtime"
    } elseif (Test-Path -LiteralPath $runtime) {
        Remove-Item -LiteralPath $runtime -Recurse -Force
    }
} catch {
    Write-Host "!! $_"
    exit 1
} finally {
    if ($LogFile) { $null = Stop-Transcript }
}
