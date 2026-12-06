<#
.SYNOPSIS
  Hold a file open for a while, as an antivirus scan or the search indexer
  does: test-swap-held.ps1's stand-in for a program that isn't bg-be-gone.

.DESCRIPTION
  Opens $Path for reading, sharing reading and writing but not deleting,
  prints "held", waits $Seconds, then lets go and prints "let go".
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Path,
    [Parameter(Mandatory)][int]$Seconds
)
$ErrorActionPreference = 'Stop'
$file = [IO.File]::Open($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
try {
    Write-Output 'held'
    Start-Sleep -Seconds $Seconds
} finally {
    $file.Dispose()
}
Write-Output 'let go'
