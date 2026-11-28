<#
.SYNOPSIS
  Check which PyTorch build the installers pick for a GPU, on stand-in
  adapter lists, and the profile they write. For CI (no GPU) and local runs.

.DESCRIPTION
  Feeds Select-MainAdapter and Get-PyTorchBuild the stand-in GPUs in
  testdata\pytorch-gpus.json, as DXGI and nvidia-smi would report them, so
  every vendor's path runs on a PC with none of these GPUs. The real
  enumeration runs once too, to show it works wherever this runs. Exits
  non-zero when any answer is wrong.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'BgBeGone.Windows.psm1') -Force
$LockDir = Join-Path $PSScriptRoot 'locks'
$data = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'testdata\pytorch-gpus.json') -Raw | ConvertFrom-Json
$failures = New-Object System.Collections.Generic.List[string]

function Assert-Equal($Actual, $Expected, [string]$What) {
    if ("$Actual" -ne "$Expected") { $failures.Add("$($What): expected '$Expected', got '$Actual'") }
}

function Get-StandInAdapter([string]$Key) {
    # As Get-GpuAdapter returns them.
    if (-not $Key) { return $null }
    $a = $data.adapters.$Key
    [pscustomobject]@{
        Name = $a.name; VendorId = [Convert]::ToUInt32($a.vendor, 16); DeviceId = [Convert]::ToUInt32($a.device, 16)
        DedicatedVideoMemory = [uint64]$a.mib * 1MB; Software = $a.kind -eq 'Software'
    }
}

function Get-StandInSmi([string]$Key) {
    if (-not $Key) { return @() }
    @(ConvertFrom-NvidiaSmi @($data.nvidiaSmi.$Key))
}

# --- nvidia-smi's rows ------------------------------------------------------------
$smi = Get-StandInSmi rtx4070
Assert-Equal $smi.Capability '8.9' 'nvidia-smi: compute capability'
Assert-Equal $smi.Driver 591 'nvidia-smi: driver branch'
Assert-Equal ('{0:X4}' -f $smi.DeviceId) '2786' 'nvidia-smi: device id, from pci.device_id'
Assert-Equal @(Get-StandInSmi noGpu).Count 0 'nvidia-smi: an error line is no GPU'

# --- Which adapter the app runs on ------------------------------------------------
foreach ($c in $data.mainAdapter) {
    $main = Select-MainAdapter @($c.adapters | ForEach-Object { Get-StandInAdapter $_ })
    $want = if ($c.main) { $data.adapters.($c.main).name } else { '' }
    Assert-Equal $main.Name $want "main adapter, $($c.what)"
}

# --- Which PyTorch, from a whole adapter list (as Find-PyTorchBuild sees it) ------
foreach ($c in $data.fromAdapterLists) {
    $main = Select-MainAdapter @($c.adapters | ForEach-Object { Get-StandInAdapter $_ })
    $b = Get-PyTorchBuild -Adapter $main -LockDir $LockDir
    Assert-Equal $b.Status $c.status "$($c.what): status"
    if ($c.gfx) { Assert-Equal $b.Gfx $c.gfx "$($c.what): gfx target" }
    if ($c.reason -and $b.Reason -notlike "*$($c.reason)*") { $failures.Add("$($c.what): reason '$($b.Reason)' doesn't say '$($c.reason)'") }
}

# --- Which PyTorch, per GPU ---------------------------------------------------------
foreach ($c in $data.builds) {
    $b = Get-PyTorchBuild -Adapter (Get-StandInAdapter $c.adapter) -LockDir $LockDir -NvidiaInfo (Get-StandInSmi $c.smi)
    Assert-Equal $b.Status $c.status "$($c.what): status"
    Assert-Equal $b.Vendor $c.vendor "$($c.what): vendor"
    if ($c.gfx) { Assert-Equal $b.Gfx $c.gfx "$($c.what): gfx target" }
    if ($c.cuda) { Assert-Equal $b.Cuda $c.cuda "$($c.what): CUDA version" }
    if ($c.lock) { Assert-Equal (Split-Path -Leaf $b.Lock) $c.lock "$($c.what): lock" }
    if ($b.Status -eq 'Supported' -and $b.DownloadBytes -le 0) { $failures.Add("$($c.what): no download size") }
    if ($c.reason -and $b.Reason -notlike "*$($c.reason)*") { $failures.Add("$($c.what): reason '$($b.Reason)' doesn't say '$($c.reason)'") }
    $target = if ($b.Gfx) { $b.Gfx } elseif ($b.Cuda) { "CUDA $($b.Cuda)" } else { '' }
    Write-Host ("{0,-28} {1,-11} {2,-9} {3}" -f $c.what, $b.Status, $target, $b.Reason)
}

# A target the table knows but no lock covers: never offered.
$empty = New-PrivateTempDir 'bgbg-nolocks'
try {
    $b = Get-PyTorchBuild -Adapter (Get-StandInAdapter rx6750) -LockDir $empty
    Assert-Equal $b.Status 'Unsupported' 'a gfx target without a lock: status'
    if ($b.Reason -notlike '*gfx1031 yet*') { $failures.Add("a gfx target without a lock: reason '$($b.Reason)'") }
} finally {
    Remove-Item -LiteralPath $empty -Recurse -Force
}
# -GfxArch names the target without an adapter.
Assert-Equal (Get-PyTorchBuild -Adapter $null -LockDir $LockDir -GfxArch gfx1031).Status 'Supported' '-GfxArch gfx1031 without an adapter'

# --- The profile written after PyTorch goes in ------------------------------------
$amd = Get-PyTorchBuild -Adapter (Get-StandInAdapter rx6750) -LockDir $LockDir
$nvidia = Get-PyTorchBuild -Adapter (Get-StandInAdapter rtx4070) -LockDir $LockDir -NvidiaInfo (Get-StandInSmi rtx4070)
$p = ConvertTo-WorkerProfile -Variant directml -Torch $amd | ConvertFrom-Json
Assert-Equal ($p.engines -join ',') 'torch,ort' 'AMD profile: engines'
Assert-Equal "$($p.torch.vendor) $($p.torch.gfx)" 'amd gfx1031' 'AMD profile: torch'
$p = ConvertTo-WorkerProfile -Variant directml -Torch $nvidia | ConvertFrom-Json
Assert-Equal "$($p.torch.vendor) $($p.torch.cuda)" 'nvidia 13.2' 'NVIDIA profile: torch'
$text = ConvertTo-WorkerProfile -Variant directml
# One engine must still be a JSON list, which Windows PowerShell's ConvertTo-Json can unroll.
if ($text -notmatch '"engines":\s*\[\s*"ort"\s*\]') { $failures.Add("ONNX Runtime profile: engines isn't a list: $text") }

# --- This PC, for real --------------------------------------------------------------
$adapters = @(Get-GpuAdapter)
Write-Host "DXGI lists $($adapters.Count) adapter(s): $(($adapters | ForEach-Object { '{0} (0x{1:X4}:0x{2:X4})' -f $_.Name, $_.VendorId, $_.DeviceId }) -join '; ')"
$here = Find-PyTorchBuild -LockDir $LockDir
Write-Host "This PC: $($here.Status) $($here.Name) $($here.Reason)"

if ($failures.Count) {
    $failures | ForEach-Object { Write-Host "FAIL: $_" -ForegroundColor Red }
    throw "$($failures.Count) detection check(s) failed"
}
Write-Host 'Every detection check passed.'
