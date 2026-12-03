<#
  A stand-in for Enable-PyTorch.ps1, for the window's GPU support on Windows
  (tests/ui/test_gpu_support_ui.py). It runs no pip and no GPU test:

  - -Stage <folder>: checks the window downloaded the wheel into -FindLinks,
    copies the stand-in worker to <folder> with the wheel's name in
    installed.txt, and prints the real script's "==> " lines.
  - -RemoveOld: removes the folder the window renamed aside.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$WorkerDir,
    [string]$FindLinks,
    [string]$Stage,
    [string]$RemoveOld
)
$ErrorActionPreference = 'Stop'
if ($RemoveOld) {
    Remove-Item -LiteralPath $RemoveOld -Recurse -Force
    Write-Host "==> Removed $RemoveOld"
    exit 0
}
$wheel = Get-ChildItem -LiteralPath $FindLinks -Filter 'torch-*.whl' | Select-Object -First 1
if (-not $wheel) {
    Write-Host "!! the window left no torch wheel in $FindLinks"
    exit 1
}
$staged = $Stage
Write-Host "==> Copying the worker to $staged"
Copy-Item -LiteralPath $WorkerDir -Destination $staged -Recurse
Write-Host "==> Installing PyTorch from $FindLinks"
Set-Content -LiteralPath (Join-Path $staged 'installed.txt') -Value $wheel.Name
# The records the real script writes once PyTorch runs (Write-WorkerRecord).
$version = $wheel.Name.Split('-')[1]
Set-Content -LiteralPath (Join-Path $staged 'profile.json') -Encoding ASCII `
    -Value '{"engines": ["torch", "ort"], "variant": "directml"}'
Set-Content -LiteralPath (Join-Path $staged 'versions.json') -Encoding ASCII `
    -Value "{`"packages`": {`"torch`": `"$version`"}}"
Write-Host "==> Starting the new worker's PyTorch engine"
Write-Host '==> PyTorch runs on Stand-in GPU'
Write-Host "==> Staged: $staged"
