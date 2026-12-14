<#
  A stand-in for setup-runtime.ps1 (test-setup-pytorch-step.ps1): the stand-in
  release has no worker or frontend to probe. Prepare makes the staging folder
  and plans PyTorch, Install just moves the folder into place, and Uninstall
  removes it. Each records its arguments in setup-step-<action>.json in -App,
  and works only inside the test's own install folder, which Setup passes.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('Prepare', 'Install', 'Uninstall')][string]$Action,
    [Parameter(Mandatory)][string]$App,
    [string]$Staged,
    [string]$Manifest,
    [string]$PyTorchLock,
    [string]$ResultFile,
    [string]$PyTorch,
    [string]$InstallMode,
    [string]$LogFile
)

$ErrorActionPreference = 'Stop'
$runtime = Join-Path $App 'runtime'
if ($LogFile) { $null = Start-Transcript -LiteralPath $LogFile -Force }
try {
    $record = [ordered]@{ staged = $Staged; manifest = $Manifest; pytorch_lock = $PyTorchLock; pytorch = $PyTorch }
    Set-Content -LiteralPath (Join-Path $App "setup-step-$($Action.ToLowerInvariant()).json") -Value ($record | ConvertTo-Json) -Encoding UTF8
    if ($Action -eq 'Prepare') {
        New-Item -ItemType Directory -Force $Staged | Out-Null
        $plan = if ($PyTorchLock) { 'stage' } else { 'none' }
        Set-Content -LiteralPath $ResultFile -Encoding ASCII -Value @(
            "staging=$(Split-Path -Leaf $Staged)", 'mode=stage', "pytorch=$plan")
    } elseif ($Action -eq 'Install') {
        if (Test-Path -LiteralPath $runtime) {
            Rename-Item -LiteralPath $runtime "previous-$([guid]::NewGuid())"
        }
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
