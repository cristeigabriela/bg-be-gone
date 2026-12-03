<#
  A stand-in for Setup's GPU check (test-setup-pytorch-step.ps1): every PC
  "has" a supported GPU, so Setup offers the PyTorch task on a CI runner too.
  Writes what the real Find-PyTorchGpu.ps1 writes.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$OutFile,
    [string]$LockDir
)
Set-Content -LiteralPath $OutFile -Encoding ASCII -Value @(
    'status=Supported', 'name=Stand-in GPU', 'bytes=1073741824', 'reason=',
    'vendor=amd', 'gfx=gfx1031', 'lock=windows-torch-rocm-gfx1031.txt'
)
