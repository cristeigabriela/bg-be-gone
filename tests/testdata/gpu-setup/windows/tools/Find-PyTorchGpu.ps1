<#
  A stand-in for Setup's GPU check, for the window's GPU support on Windows
  (tests/ui/test_gpu_support_ui.py): an RX 9070 XT, whatever the PC has.
  Writes what the real Find-PyTorchGpu.ps1 writes.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$OutFile,
    [string]$LockDir
)
Set-Content -LiteralPath $OutFile -Encoding ASCII -Value @(
    'status=Supported', 'name=AMD Radeon RX 9070 XT', 'bytes=3145728', 'reason=',
    'vendor=amd', 'gfx=gfx1201', 'lock=windows-torch-rocm-gfx1201.txt'
)
