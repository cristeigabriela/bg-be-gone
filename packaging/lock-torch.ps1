<#
.SYNOPSIS
  Regenerate the pinned, hash-checked PyTorch lists the installers add on top
  of the ONNX Runtime worker, for Windows and Linux.

.DESCRIPTION
  Writes, in packaging\locks:

  - <os>-torch-rocm-<gfx>.txt: AMD's PyTorch (TheRock) for one gfx target,
    from AMD's index. A plain re-run refreshes the targets that already have
    a lock; -RocmTarget adds others.
  - <os>-torch-cuda.txt: PyTorch's CUDA build, from PyTorch's index.

  <os> is windows or linux. Enable-PyTorch.ps1 and install.sh install from
  these files with --no-deps and --require-hashes, from the index each one
  names in its "# Index-Url:" line. "# Download-Bytes:" is what installing it
  downloads, which the installers' prompts quote.

  The Windows locks leave out what locks\windows-worker-directml.txt already
  installs, so run lock-windows-worker.ps1 first. The Linux worker is not
  locked, so its PyTorch locks list everything PyTorch needs.

  PyTorch's index publishes each file's hash, so the CUDA locks download
  nothing. AMD's index publishes none, so the AMD locks are made in three
  steps:

  1. uv resolves the target against AMD's index, reading each wheel's
     metadata without downloading it.
  2. Every pinned file is downloaded into -WheelDir, once, and hashed here.
     That is 100 to 450 MB per target, and about 1 GB more for the first
     Linux one.
  3. uv writes the lock from those files alone (--no-index), and each hash
     it writes must equal the one step 2 computed.

.PARAMETER Platform
  Which OS's locks to write. Default: both.

.PARAMETER RocmTarget
  The gfx targets to lock. Default: the ones that already have a lock.

.PARAMETER WheelDir
  Where AMD's wheels are kept between runs, outside the repo. Default: a
  bg-be-gone-lab\torch-lock-wheels folder beside the checkout.

.PARAMETER Upgrade
  Let every package move to its newest release instead of keeping its pin.
#>
[CmdletBinding()]
param(
    [ValidateSet('windows', 'linux')][string[]]$Platform = @('windows', 'linux'),
    [ValidatePattern('^gfx[0-9a-f]+$')][string[]]$RocmTarget,
    [string]$WheelDir,
    [switch]$Upgrade
)

$ErrorActionPreference = 'Continue'   # uv writes progress to stderr; exit codes are checked

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Locks = 'packaging\locks'
if (-not $WheelDir) { $WheelDir = Join-Path (Split-Path -Parent $Root) 'bg-be-gone-lab\torch-lock-wheels' }
$PythonVersion = '3.12'

# One torch release everywhere, so the two vendors run the same PyTorch.
$AmdIndex = 'https://stable.repo.amd.com/rocm/whl-next/'
$Rocm = @{ torch = '2.15.0+rocm10.2.0'; torchvision = '0.29.2+rocm10.2.0' }
# CUDA 13.2 is PyTorch 2.15's stable CUDA (RELEASE.md).
$CudaIndex = 'https://download.pytorch.org/whl/cu132/'
$Cuda = @{ torch = '2.15.0+cu132'; torchvision = '0.29.1+cu132' }

$Targets = @{
    # Tags: the wheel platform tags of that OS, as a pattern. uv resolves for
    # glibc 2.28, so a manylinux_2_N tag it pins has N of 28 or less.
    windows = @{ UvPlatform = 'x86_64-pc-windows-msvc'; Tags = '^win_amd64$' }
    linux   = @{ UvPlatform = 'x86_64-manylinux_2_28'; Tags = '^(linux_x86_64|manylinux(1|2010|2014)_x86_64|manylinux_2_\d+_x86_64)$' }
}

function Invoke-Compile {
    param([string[]]$Requirements, [string]$Out, [string]$UvPlatform, [string[]]$Extra, [switch]$NoHashes)
    # Requirements go in on stdin and every path is relative to the repo, so
    # the "# via" notes in the lock name no file on this machine.
    $uvArgs = @('pip', 'compile', '-', '-o', $Out,
                '--python-platform', $UvPlatform,
                '--python-version', $PythonVersion,
                '--quiet',
                '--custom-compile-command', 'packaging\lock-torch.ps1')
    if (-not $NoHashes) { $uvArgs += '--generate-hashes' }
    if ($Upgrade) { $uvArgs += '--upgrade' }
    $Requirements | & uv @uvArgs @Extra
    if ($LASTEXITCODE -ne 0) { throw "uv pip compile failed for $Out" }
}

# Package name of each `name==version \` line in a lock.
function Get-LockedName {
    param([string]$Path)
    Get-Content $Path | Where-Object { $_ -match '^([A-Za-z0-9_.-]+)==' } | ForEach-Object { $Matches[1] }
}

# Drop the entries `$Base` already installs, so the lock lists only what
# Enable-PyTorch.ps1 downloads on top of the directml worker.
function Remove-BaseEntry {
    param([string]$Path, [string]$Base)
    $skip = @(Get-LockedName $Base)
    $keep = $true
    $out = foreach ($line in Get-Content $Path) {
        if ($line -match '^([A-Za-z0-9_.-]+)==') { $keep = $skip -notcontains $Matches[1] }
        elseif ($line -notmatch '^\s') { $keep = $true }   # header comments
        if ($keep) { $line }
    }
    Set-Content -Path $Path -Value $out -Encoding ASCII
}

function ConvertTo-ProjectName([string]$Name) { ($Name -replace '[-_.]+', '-').ToLowerInvariant() }

$script:IndexPages = @{}
function Get-IndexLink {
    <# The files a simple index lists for one project: @{ File; Url; Sha256 }. #>
    param([string]$IndexUrl, [string]$Project)
    $page = [Uri]::new([Uri]$IndexUrl, "$Project/")
    if (-not $script:IndexPages.ContainsKey($page.AbsoluteUri)) {
        $html = (Invoke-WebRequest -UseBasicParsing -Uri $page.AbsoluteUri -ErrorAction Stop).Content
        $links = foreach ($m in [regex]::Matches($html, '<a\s+href="([^"]+)"')) {
            $href = [Net.WebUtility]::HtmlDecode($m.Groups[1].Value)
            $url = [Uri]::new($page, $href)
            $sha = if ($url.Fragment -match '^#sha256=([0-9a-f]{64})$') { $Matches[1] } else { $null }
            [pscustomobject]@{
                File = [Uri]::UnescapeDataString(($url.AbsolutePath -split '/')[-1])
                Url = $url.GetLeftPart([UriPartial]::Path)
                Sha256 = $sha
            }
        }
        $script:IndexPages[$page.AbsoluteUri] = @($links)
    }
    $script:IndexPages[$page.AbsoluteUri]
}

function Read-LockEntry {
    <# Each `name==version` of a lock, with the sha256 hashes it pins: @{ Name; Version; Hashes }. #>
    param([string]$Lock)
    $entry = $null
    foreach ($line in Get-Content $Lock) {
        if ($line -match '^([A-Za-z0-9_.-]+)==([^\s;]+)') {
            if ($entry) { [pscustomobject]$entry }
            $entry = @{ Name = $Matches[1]; Version = $Matches[2]; Hashes = @() }
        } elseif ($entry -and $line -match '--hash=sha256:([0-9a-f]{64})') {
            $entry.Hashes += $Matches[1]
        }
    }
    if ($entry) { [pscustomobject]$entry }
}

function Find-IndexFile {
    <#
    .SYNOPSIS
      The file the index serves for one lock entry on this platform:
      @{ File; Url; Sha256 }.

    .DESCRIPTION
      name-version-python-abi-platform.whl for this platform, or else the
      sdist. A lock pins every platform's hash, so the hash alone doesn't
      pick the file, but it picks between two of this platform.
    #>
    param([string]$IndexUrl, $Entry, [string]$Tags)
    $links = @(Get-IndexLink -IndexUrl $IndexUrl -Project (ConvertTo-ProjectName $Entry.Name))
    $stem = ($Entry.Name -replace '[-.]+', '_') + '-' + $Entry.Version
    # A platform tag can be compound: manylinux_2_17_x86_64.manylinux2014_x86_64.
    $wheels = @($links | Where-Object {
        $_.File.StartsWith("$stem-", [StringComparison]::OrdinalIgnoreCase) -and
        $_.File -match '-(cp312|py3|py2\.py3)-[^-]+-([^-]+)\.whl$' -and
        @($Matches[2] -split '\.' | Where-Object { $_ -eq 'any' -or $_ -match $Tags }).Count
    })
    $pick = $wheels | Where-Object { $_.Sha256 -and $Entry.Hashes -contains $_.Sha256 } | Select-Object -First 1
    if (-not $pick) { $pick = $wheels | Select-Object -First 1 }
    if (-not $pick) { $pick = $links | Where-Object { $_.File -ieq "$stem.tar.gz" } | Select-Object -First 1 }
    if (-not $pick) { throw "No file on $IndexUrl for $($Entry.Name)==$($Entry.Version) matching $Tags" }
    $pick
}

function Save-IndexFile {
    <#
    .SYNOPSIS
      Download one file into $WheelDir, unless it is there already; return
      its path and its sha256.
    #>
    param($Link)
    New-Item -ItemType Directory -Force -Path $WheelDir -ErrorAction Stop | Out-Null
    $path = Join-Path $WheelDir $Link.File
    if (-not (Test-Path -LiteralPath $path)) {
        $part = "$path.part"
        Write-Host ("    downloading {0}" -f $Link.File)
        # curl.exe ships with Windows 10 and later, and streams a multi-GB
        # file to disk; Invoke-WebRequest buffers it in memory first.
        & curl.exe --fail --location --silent --show-error --output $part $Link.Url
        if ($LASTEXITCODE -ne 0) { throw "Downloading $($Link.Url) failed (curl $LASTEXITCODE)" }
        Move-Item -LiteralPath $part $path -ErrorAction Stop
    }
    [pscustomobject]@{ Path = $path; Sha256 = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() }
}

function Measure-LockDownload {
    <# The bytes installing $Lock downloads: each pinned file's size, as the index serves it. #>
    param([string]$Lock, [string]$IndexUrl, [string]$Tags)
    $total = [long]0
    foreach ($e in Read-LockEntry $Lock) {
        $file = Find-IndexFile -IndexUrl $IndexUrl -Entry $e -Tags $Tags
        $head = Invoke-WebRequest -UseBasicParsing -Method Head -Uri $file.Url -ErrorAction Stop
        $total += [long]$head.Headers['Content-Length']
    }
    $total
}

function Add-LockHeader {
    <# Put the index and the download size under uv's header, where the installers read them. #>
    param([string]$Path, [string]$IndexUrl, [long]$Bytes)
    $lines = @(Get-Content $Path)
    $at = 0
    while ($at -lt $lines.Count -and $lines[$at].StartsWith('#')) { $at++ }
    $out = @($lines[0..($at - 1)]) + "# Index-Url: $IndexUrl" + "# Download-Bytes: $Bytes" + @($lines[$at..($lines.Count - 1)])
    Set-Content -Path $Path -Value $out -Encoding ASCII
}

function Write-TorchLock {
    <#
    .SYNOPSIS
      Write one PyTorch lock. With -HashLocally, the index publishes no hashes:
      resolve, download, then lock from the downloaded files (see DESCRIPTION).
    #>
    param([string]$Os, [string]$Out, [string[]]$Requirements, [string]$IndexUrl, [switch]$HashLocally)
    Write-Host "==> $Out"
    $t = $Targets[$Os]
    $base = if ($Os -eq 'windows') { Join-Path $Locks 'windows-worker-directml.txt' } else { $null }
    $constraints = if ($base) { @('-c', $base) } else { @() }

    if (-not $HashLocally) {
        Invoke-Compile -Requirements $Requirements -Out $Out -UvPlatform $t.UvPlatform -Extra (@('--index-url', $IndexUrl) + $constraints)
        if ($base) { Remove-BaseEntry -Path $Out -Base $base }
        $bytes = Measure-LockDownload -Lock $Out -IndexUrl $IndexUrl -Tags $t.Tags
    } else {
        # 1. Resolve without hashes; uv keeps the pins of a lock already there.
        $pins = Join-Path ([IO.Path]::GetTempPath()) ("bgbg-pins-" + [guid]::NewGuid().ToString('N') + '.txt')
        if (Test-Path -LiteralPath $Out) { Copy-Item -LiteralPath $Out $pins }
        try {
            Invoke-Compile -Requirements $Requirements -Out $pins -UvPlatform $t.UvPlatform -NoHashes -Extra (@('--index-url', $IndexUrl) + $constraints)
            # 2. Every pinned file, downloaded once and hashed here.
            $local = @{}
            foreach ($e in Read-LockEntry $pins) {
                $saved = Save-IndexFile (Find-IndexFile -IndexUrl $IndexUrl -Entry $e -Tags $t.Tags)
                $local[(ConvertTo-ProjectName $e.Name)] = $saved
            }
        } finally {
            Remove-Item -LiteralPath $pins -ErrorAction SilentlyContinue
        }
        # 3. The lock from those files alone, its hashes checked against step 2's.
        Invoke-Compile -Requirements $Requirements -Out $Out -UvPlatform $t.UvPlatform -Extra (@('--no-index', '--find-links', $WheelDir) + $constraints)
        if ($base) { Remove-BaseEntry -Path $Out -Base $base }
        $bytes = [long]0
        foreach ($e in Read-LockEntry $Out) {
            $saved = $local[(ConvertTo-ProjectName $e.Name)]
            if (-not $saved) { throw "$Out pins $($e.Name), which step 1 didn't resolve" }
            if (@($e.Hashes) -notcontains $saved.Sha256) {
                throw "$Out pins $($e.Name) with $($e.Hashes -join ', '), but the file AMD served hashes to $($saved.Sha256)"
            }
            $bytes += (Get-Item -LiteralPath $saved.Path).Length
        }
        Write-Host '    every hash matches the downloaded files'
    }
    Add-LockHeader -Path $Out -IndexUrl $IndexUrl -Bytes $bytes
    Write-Host ("    {0:N0} MB to download" -f ($bytes / 1MB))
}

Push-Location $Root
try {
    foreach ($os in $Platform) {
        $gfxs = if ($RocmTarget) { $RocmTarget } else {
            Get-ChildItem $Locks -Filter "$os-torch-rocm-gfx*.txt" | ForEach-Object { $_.BaseName -replace "^$os-torch-rocm-", '' }
        }
        foreach ($gfx in $gfxs) {
            # AMD's index alone: TheRock's torch and ROCm runtime exist nowhere
            # else, and a PyPI torch of the same version would be a CPU build.
            Write-TorchLock -Os $os -Out (Join-Path $Locks "$os-torch-rocm-$gfx.txt") -IndexUrl $AmdIndex -HashLocally -Requirements @(
                "torch[device-$gfx]==$($Rocm.torch)", "torchvision[device-$gfx]==$($Rocm.torchvision)")
        }
        Write-TorchLock -Os $os -Out (Join-Path $Locks "$os-torch-cuda.txt") -IndexUrl $CudaIndex -Requirements @(
            "torch==$($Cuda.torch)", "torchvision==$($Cuda.torchvision)")
    }
} finally {
    Pop-Location
}
