<#
.SYNOPSIS
  Run BiRefNet on PyTorch: add the PyTorch build for this PC's GPU to a
  directml worker. AMD gets TheRock's ROCm wheels, NVIDIA PyTorch's CUDA ones.

.DESCRIPTION
  The directml build already uses any DirectX 12 GPU, but DirectML cannot fit
  BiRefNet's ONNX exports in 12 GB of VRAM. PyTorch runs the same checkpoints
  natively, faster and in less memory. Its wheels are 1 to 2 GB and differ per
  GPU, so they are downloaded here instead of shipping in every release.

  The GPU is the one the app runs on (BgBeGone.Windows.psm1,
  Find-PyTorchBuild). The wheels come pinned and hash-checked from
  locks\windows-torch-rocm-<gfx>.txt or locks\windows-torch-cuda.txt, which
  also name their index.

  The new worker is built in a new folder of its own. It replaces the old
  one only after its PyTorch engine starts: the GPU runtime, torchvision's
  compiled ops and BiRefNet's code, checked by the worker itself. Then its
  profile lists PyTorch.

  On any failure the directml worker stays as it was, and DirectML keeps
  running BiRefNet. Its profile records why ("torch_failed"), so the window
  can say so and how to retry. Close bg-be-gone first.

  Ships in the directml release (tools\), and runs from Setup, from its
  Start menu entry "Add PyTorch to bg-be-gone", and from install.ps1. Undo
  it by reinstalling without PyTorch.

.PARAMETER WorkerDir
  The directml worker to extend. Default: the bundle's worker folder.

.PARAMETER GfxArch
  An AMD GPU's gfx target, instead of detecting the GPU.

.PARAMETER WaitOnExit
  Keep the console open at the end, success or not (Setup runs it this way).
  It waits for Enter, so the console must not be -NonInteractive.

.PARAMETER LogFile
  Where to keep what this run prints, for Setup's log. A failure's last
  line is "!! <why>".

.EXAMPLE
  .\Enable-PyTorch.ps1 -WhatIf
  Says which GPU it found and what it would download, and changes nothing.
#>
[CmdletBinding(SupportsShouldProcess)]
param(
    [string]$WorkerDir,
    [ValidatePattern('^gfx[0-9a-f]+$')]
    [string]$GfxArch,
    [switch]$WaitOnExit,
    [string]$LogFile
)

# Any failure stops it, and the directml worker stays. pip runs through
# Invoke-NativeShown and robocopy in a scope of its own, with their exit
# codes checked.
$ErrorActionPreference = 'Stop'

$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
Import-Module (Join-Path $Here 'BgBeGone.Windows.psm1') -Force -ErrorAction Stop
$LockDir = Join-Path $Here 'locks'

# The bundle keeps this script in tools\ and the app in app\; a checkout keeps
# it in packaging\ and the app in src\.
$appRoot = Split-Path -Parent $Here
$AppDir = @((Join-Path $appRoot 'app\src\bgbg'), (Join-Path $appRoot 'src\bgbg')) |
    Where-Object { Test-Path -LiteralPath (Join-Path $_ 'worker.py') } | Select-Object -First 1
if (-not $WorkerDir) { $WorkerDir = Join-Path $appRoot 'worker' }
$WorkerDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($WorkerDir).TrimEnd('\')

function Assert-DirectmlWorker {
    <# Throw unless $WorkerDir is a bg-be-gone directml worker PyTorch can go on. #>
    if (-not (Test-Path -LiteralPath (Get-WorkerPython $WorkerDir))) { throw "No worker at $WorkerDir" }
    if (-not (Test-Inventory $WorkerDir)) { throw "$WorkerDir has no inventory, so it may not be bg-be-gone's" }
    $current = Get-Content -LiteralPath (Join-Path $WorkerDir 'profile.json') -Raw -ErrorAction SilentlyContinue | ConvertFrom-Json
    # rocm: a worker earlier versions gave AMD's PyTorch.
    if ($current -and $current.variant -notin @('directml', 'rocm')) {
        throw "PyTorch goes on top of the directml build; this worker is '$($current.variant)'."
    }
}

function Enable-PyTorch {
    $build = Find-PyTorchBuild -LockDir $LockDir -GfxArch $GfxArch
    if ($build.Status -ne 'Supported') {
        throw "No PyTorch for $(if ($build.Name) { $build.Name } else { 'this PC' }): $($build.Reason). DirectML keeps running BiRefNet."
    }
    $what = if ($build.Vendor -eq 'amd') { "AMD's ROCm build for $($build.Gfx)" } else { "the CUDA $($build.Cuda) build" }
    Write-Host "==> $($build.Name): PyTorch, $what"

    $size = Format-DownloadSize $build.DownloadBytes
    $source = ([Uri]$build.IndexUrl).Host
    if (-not $PSCmdlet.ShouldProcess($WorkerDir, "Download PyTorch ($size from $source) into a copy of the worker, start it, and swap it in")) {
        return
    }

    $staged = New-UniqueName $WorkerDir '.new'
    try {
        # Inside the try, so a copy that fails halfway (a full disk) goes too.
        Write-Host "==> Copying the worker to $staged"
        Copy-InventoriedTree -Source $WorkerDir -Dest $staged

        Write-Host "==> Downloading PyTorch ($size from $source)"
        Install-LockedPackage -WorkerDir $staged -Lock $build.Lock -IndexUrl $build.IndexUrl

        Write-Host "==> Starting the new worker's PyTorch engine"
        $probe = Test-Worker -WorkerDir $staged -AppDir $AppDir -Engine Torch -TimeoutSeconds 600
        $status = $probe.EngineStatus
        # PyTorch's own answer: a saved choice of ONNX Runtime would be "ready" too.
        if ($status.engine -ne 'torch' -or $status.state -ne 'ready') {
            throw ("PyTorch can't run BiRefNet on this GPU: $($status.reason). Update the graphics " +
                   "driver and retry; DirectML keeps running BiRefNet meanwhile.")
        }
        Write-Host "==> PyTorch runs on $($status.device)"
        # Only now: the profile is what tells the worker PyTorch is there.
        Write-WorkerRecord -WorkerDir $staged -Variant directml -Torch $build
        Complete-Worker $staged
    } catch {
        # The staging folder is this run's own, so it goes whole.
        # Tolerated, but said: a leftover must not hide the error that brought us here.
        try {
            if (Test-Path -LiteralPath $staged) { Remove-Item -LiteralPath $staged -Recurse -Force }
        } catch {
            Write-Warning "Could not remove $($staged): $_"
        }
        throw
    }

    Switch-OwnedFolder -Path $WorkerDir -Staged $staged
    $torch = (Get-Content -LiteralPath (Join-Path $WorkerDir 'versions.json') -Raw | ConvertFrom-Json).packages.torch
    Write-Host "==> PyTorch installed (torch $torch). BiRefNet runs on it, with DirectML as the fallback."
}

function Invoke-EnablePyTorch {
    # Checked first: a folder that may not be bg-be-gone's gets nothing written into it.
    Assert-DirectmlWorker
    try {
        Enable-PyTorch
    } catch {
        if (-not $WhatIfPreference) {
            # Tolerated, but said: the failure itself must still reach the user.
            try { Write-PyTorchFailure -WorkerDir $WorkerDir -Reason "$_" } catch { Write-Warning "Could not record the failure in $($WorkerDir): $_" }
        }
        throw
    }
}

# Run on its own (Setup, its Start menu entry), it says why it failed and
# exits 1; called from install.ps1, the error propagates instead.
$ownProcess = $WaitOnExit -or $LogFile
$failure = $null
if ($LogFile) { $null = Start-Transcript -LiteralPath $LogFile -Force }
try {
    Invoke-EnablePyTorch
} catch {
    $failure = $_
    if ($ownProcess) { Write-Host "!! $_" -ForegroundColor Red }
} finally {
    if ($LogFile) { $null = Stop-Transcript }
}
# Setup runs this in its own console window, which would close on the error.
if ($WaitOnExit) { Read-Host 'Press Enter to close this window' }
if ($failure) {
    if ($ownProcess) { exit 1 }
    throw $failure
}
