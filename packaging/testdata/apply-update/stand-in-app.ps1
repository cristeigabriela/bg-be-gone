<#
  A stand-in for the running app, for test-apply-update.ps1: it runs until
  the file -Until names exists, as the app runs until its window closes.
#>
param([Parameter(Mandatory = $true)][string]$Until)
while (-not (Test-Path -LiteralPath $Until)) { Start-Sleep -Milliseconds 50 }
