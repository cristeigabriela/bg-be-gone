<#
.SYNOPSIS
  Setup's GPU check: which PyTorch build, if any, runs BiRefNet on this PC,
  written where Setup reads it.

.DESCRIPTION
  Setup (bgbegone.iss) runs this from its temporary folder before it installs
  anything, to offer PyTorch on its tasks page. It asks the module the same
  question install.ps1 and Enable-PyTorch.ps1 ask (Find-PyTorchBuild), and
  writes the answer to -OutFile as key=value lines:

    status=Supported      Supported when bg-be-gone has a PyTorch build for the
                          GPU, else Unsupported
    name=<GPU name>       as the driver names it
    bytes=<count>         what installing it downloads
    reason=<text>         why not, when not
    vendor=<vendor>       amd, nvidia, intel, other or none
    gfx=<target>          an AMD GPU's gfx target
    lock=<file name>      the lock to install, in LockDir, when Supported

  Setup reads the first four; the window's GPU support reads them all
  (gpupanel.py), with the same answer as Setup.

  It never fails Setup: an error is written as status=Unsupported, with the
  error as the reason.

.PARAMETER OutFile
  Where to write the answer.

.PARAMETER LockDir
  The PyTorch locks. Default: locks\ beside this script.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$OutFile,
    [string]$LockDir
)

$ErrorActionPreference = 'Stop'
# Windows PowerShell 5.1 has no $PSScriptRoot yet in a parameter's default.
if (-not $LockDir) { $LockDir = Join-Path $PSScriptRoot 'locks' }

function ConvertTo-Line([string]$Text) { ($Text -replace '[\r\n]+', ' ').Trim() }

try {
    Import-Module (Join-Path $PSScriptRoot 'BgBeGone.Windows.psm1') -Force
    $build = Find-PyTorchBuild -LockDir $LockDir
    $lines = @(
        "status=$($build.Status)"
        "name=$(ConvertTo-Line $build.Name)"
        "bytes=$($build.DownloadBytes)"
        "reason=$(ConvertTo-Line $build.Reason)"
        "vendor=$($build.Vendor)"
        "gfx=$($build.Gfx)"
        "lock=$(if ($build.Lock) { Split-Path -Leaf $build.Lock })"
    )
} catch {
    $lines = @('status=Unsupported', 'name=', 'bytes=0', "reason=$(ConvertTo-Line "the GPU check failed: $_")")
}
# ASCII, which Setup's LoadStringsFromFile reads as is; a GPU name is ASCII.
Set-Content -LiteralPath $OutFile -Value $lines -Encoding ASCII
