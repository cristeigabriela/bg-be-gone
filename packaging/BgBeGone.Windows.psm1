<#
.SYNOPSIS
  Windows install and packaging helpers: build, probe and swap the worker,
  remove only what an install recorded, write the launcher, make the icon.

.DESCRIPTION
  The worker is a standalone CPython (python-build-standalone, the build
  `uv python install` fetches) with the ML packages installed into its own
  Lib\site-packages. Unlike a venv it has no pyvenv.cfg pointing back at the
  machine that built it, so a release bundle starts on any PC.

  Deletion rules, the same for every script that uses this module:
  - A folder bg-be-gone builds carries an inventory, bg-be-gone-files.txt,
    listing every file in it. Removing the folder removes exactly those
    files, then the folders they leave empty. Anything else stays.
  - Nothing is removed through a reparse point (junction or symlink): each
    path is checked from the install root down before anything is deleted.
  - New folders get a name no one else has (worker.new-<random>), so a build
    never collides with a folder it didn't create.

  Used by install.ps1, uninstall.ps1, build-windows-worker.ps1,
  Enable-PyTorch.ps1, Setup and the release packaging.
#>

# The CPython the worker runs on. 3.12 has wheels for onnxruntime, numba,
# llvmlite and TheRock's torch; the patch release is pinned so every build
# ships the same interpreter.
$script:PythonVersion = '3.12.14'

# The inventory a bg-be-gone folder carries at its top.
$script:InventoryName = 'bg-be-gone-files.txt'

$script:Utf8NoBom = New-Object Text.UTF8Encoding($false)

# Every function here fails loudly: module code reads this, not its caller's
# preference. Programs run through Invoke-NativeShown or in a scope of their
# own with 'Continue', since under 'Stop' Windows PowerShell 5.1 throws at a
# program's first captured stderr line even when it succeeds; their exit
# codes are checked instead.
$ErrorActionPreference = 'Stop'

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
function Write-Utf8File {
    <# Write text as UTF-8 without a BOM, which Python's json.load accepts. #>
    param([string]$Path, [string]$Text)
    [IO.File]::WriteAllText($Path, $Text, $script:Utf8NoBom)
}

function Invoke-NativeShown {
    <#
    .SYNOPSIS
      Run a program whose output is for the user to read, with its stderr
      shown as plain text. The exit code is in $LASTEXITCODE, as for a plain
      call.

    .DESCRIPTION
      uv, pip and pacman write their progress to stderr. When the install's
      output is redirected (into a log, say), Windows PowerShell 5.1 turns
      each of those lines into an error record and prints a red
      NativeCommandError block, so a working install reads as a failed one.

      Not for a call whose output is parsed: everything goes to the host.
    #>
    param([Parameter(Mandatory)][string]$FilePath, [string[]]$ArgumentList = @())
    # Under 'Stop', 2>&1 on a program would throw at its first stderr line.
    $ErrorActionPreference = 'Continue'
    & $FilePath @ArgumentList 2>&1 | ForEach-Object { "$_" } | Out-Host
}

function New-UniqueName {
    <# A sibling name for $Path no other program uses: <Path><Suffix>-<8 hex>. #>
    param([Parameter(Mandatory)][string]$Path, [Parameter(Mandatory)][string]$Suffix)
    "$Path$Suffix-" + [guid]::NewGuid().ToString('N').Substring(0, 8)
}

function New-PrivateTempDir {
    <# A new, empty folder under %TEMP% that this run alone uses. #>
    param([Parameter(Mandatory)][string]$Prefix)
    $dir = Join-Path ([IO.Path]::GetTempPath()) ("$Prefix-" + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $dir -ErrorAction Stop | Out-Null
    $dir
}

# ---------------------------------------------------------------------------
# Reparse points and inventories
# ---------------------------------------------------------------------------
function Test-ReparsePoint {
    <# True when $Path is a junction, symlink or other reparse point. #>
    param([Parameter(Mandatory)][string]$Path)
    [bool]([IO.File]::GetAttributes($Path) -band [IO.FileAttributes]::ReparsePoint)
}

function Assert-NoReparseBelow {
    <#
    .SYNOPSIS
      Throw unless $Path is inside $Root and no folder from $Root down to
      $Path (both included) is a reparse point.

    .DESCRIPTION
      $Cache remembers folders already checked, so an inventory of thousands
      of files checks each folder once. Parts of the chain that don't exist
      are fine: there is nothing there to delete through.
    #>
    param(
        [Parameter(Mandatory)][string]$Root,
        [Parameter(Mandatory)][string]$Path,
        [hashtable]$Cache = @{}
    )
    $rootFull = [IO.Path]::GetFullPath($Root).TrimEnd('\')
    $full = [IO.Path]::GetFullPath($Path)
    if (-not $full.StartsWith($rootFull + '\', [StringComparison]::OrdinalIgnoreCase) -and $full -ne $rootFull) {
        throw "$Path is not inside $Root"
    }
    $step = $full
    while ($step.Length -ge $rootFull.Length) {
        if (-not $Cache.ContainsKey($step)) {
            $exists = [IO.Directory]::Exists($step) -or [IO.File]::Exists($step)
            $Cache[$step] = $exists -and (Test-ReparsePoint $step)
        }
        if ($Cache[$step]) { throw "$step is a junction or symbolic link; not removing anything through it" }
        if ($step -eq $rootFull) { break }
        $step = [IO.Path]::GetDirectoryName($step)
    }
}

function Get-TreeFiles {
    <#
    .SYNOPSIS
      Every file under $Root, relative to it, without following reparse points.

    .DESCRIPTION
      With -Include FilesAndFolders, folders are listed too, each with a
      trailing backslash. Throws on a reparse point anywhere in the tree:
      bg-be-gone never makes one, so one there means the tree is not what
      was built.
    #>
    param(
        [Parameter(Mandatory)][string]$Root,
        [ValidateSet('Files', 'FilesAndFolders')][string]$Include = 'Files'
    )
    $rootFull = [IO.Path]::GetFullPath($Root).TrimEnd('\')
    $pending = New-Object System.Collections.Generic.Stack[IO.DirectoryInfo]
    $pending.Push((New-Object IO.DirectoryInfo $rootFull))
    $entries = New-Object System.Collections.Generic.List[string]
    while ($pending.Count) {
        $dir = $pending.Pop()
        foreach ($entry in $dir.EnumerateFileSystemInfos()) {
            if ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint) {
                throw "$($entry.FullName) is a junction or symbolic link"
            }
            $rel = $entry.FullName.Substring($rootFull.Length + 1)
            if ($entry -is [IO.DirectoryInfo]) {
                $pending.Push($entry)
                if ($Include -eq 'FilesAndFolders') { $entries.Add($rel + '\') }
            } else {
                $entries.Add($rel)
            }
        }
    }
    $entries.Sort([StringComparer]::OrdinalIgnoreCase)
    $entries
}

function Write-Inventory {
    <#
    .SYNOPSIS
      Record every file and folder under $Root in $Root\bg-be-gone-files.txt,
      itself included. Folders end in a backslash.
    #>
    param([Parameter(Mandatory)][string]$Root)
    $list = @(Get-TreeFiles $Root -Include FilesAndFolders | Where-Object { $_ -ne $script:InventoryName }) +
        $script:InventoryName
    Write-Utf8File (Join-Path $Root $script:InventoryName) (($list -join "`r`n") + "`r`n")
}

function Test-Inventory {
    <# True when $Root carries an inventory. #>
    param([Parameter(Mandatory)][string]$Root)
    Test-Path -LiteralPath (Join-Path $Root $script:InventoryName) -PathType Leaf
}

function Read-Inventory {
    <# The relative paths $Root's inventory lists, or none. #>
    param([Parameter(Mandatory)][string]$Root)
    $path = Join-Path $Root $script:InventoryName
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { return @() }
    @([IO.File]::ReadAllLines($path, $script:Utf8NoBom) | Where-Object { $_ })
}

function Update-Inventory {
    <#
    .SYNOPSIS
      Re-record $Root's inventory after a run that changed the tree.

    .DESCRIPTION
      The new inventory keeps what the old one listed and still exists, and
      adds what this run created: entries present now that weren't in
      $Before, the tree as Get-TreeFiles -Include FilesAndFolders saw it when
      the run started. A file someone else put there in between stays
      unlisted, so it is never removed.
    #>
    param([Parameter(Mandatory)][string]$Root, [string[]]$Before = @())
    $had = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    foreach ($rel in $Before) { [void]$had.Add($rel) }
    $listed = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    foreach ($rel in Read-Inventory $Root) { [void]$listed.Add($rel) }
    $keep = foreach ($rel in Get-TreeFiles $Root -Include FilesAndFolders) {
        if ($rel -eq $script:InventoryName) { continue }
        if ($listed.Contains($rel) -or -not $had.Contains($rel)) { $rel }
    }
    $list = @($keep) + $script:InventoryName
    Write-Utf8File (Join-Path $Root $script:InventoryName) (($list -join "`r`n") + "`r`n")
}

function Test-LegacyInstall {
    <#
    .SYNOPSIS
      True when $Prefix holds an install made by install.ps1 before it kept a
      manifest, judged from evidence only that version leaves.

    .DESCRIPTION
      That version wrote BgBeGone.cmd with the worker venv's own path in it,
      and a worker venv with onnxruntime. A folder that merely has a
      pyvenv.cfg, or a .cmd of the same name, is not enough.
    #>
    param([Parameter(Mandatory)][string]$Prefix)
    $cmd = Join-Path $Prefix 'BgBeGone.cmd'
    $worker = Join-Path $Prefix 'worker'
    if (-not (Test-Path -LiteralPath $cmd -PathType Leaf)) { return $false }
    $text = [IO.File]::ReadAllText($cmd)
    $venvLine = 'set "BGBG_VENV_PYTHON=' + (Join-Path $worker 'Scripts\python.exe') + '"'
    if (-not $text.StartsWith('@echo off') -or
        $text.IndexOf($venvLine, [StringComparison]::OrdinalIgnoreCase) -lt 0 -or
        $text -notmatch 'set "BGBG_WORKER=[^"]*\\src\\bgbg\\worker\.py"') { return $false }
    if (-not (Test-Path -LiteralPath (Join-Path $worker 'pyvenv.cfg') -PathType Leaf)) { return $false }
    [bool](Get-ChildItem -LiteralPath (Join-Path $worker 'Lib\site-packages') -Filter 'onnxruntime*.dist-info' -Directory -ErrorAction SilentlyContinue)
}

function Write-LegacyInventory {
    <#
    .SYNOPSIS
      Give a pre-manifest install's worker venv an inventory of only the
      files bg-be-gone provably put there.

    .DESCRIPTION
      Proof is a package's own record: the RECORD file in each
      site-packages\*.dist-info of a package bg-be-gone's locks name, plus
      the bytecode Python compiled next to a recorded .py, plus the files
      python -m venv writes. Anything else (a file the user added, a package
      they installed into the venv) stays.
    #>
    param([Parameter(Mandatory)][string]$WorkerDir, [Parameter(Mandatory)][string]$LockDir)
    function ConvertTo-PackageKey([string]$Name) { ($Name -replace '[-_.]+', '_').ToLowerInvariant() }
    $ours = @{}
    foreach ($lock in Get-ChildItem -LiteralPath $LockDir -Filter 'windows-*.txt' -File) {
        foreach ($line in [IO.File]::ReadAllLines($lock.FullName)) {
            if ($line -match '^([A-Za-z0-9_.-]+)==') { $ours[(ConvertTo-PackageKey $Matches[1])] = $true }
        }
    }
    $root = [IO.Path]::GetFullPath($WorkerDir).TrimEnd('\')
    $site = Join-Path $root 'Lib\site-packages'
    $files = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    # What python -m venv itself writes.
    foreach ($rel in 'pyvenv.cfg', 'Scripts\python.exe', 'Scripts\pythonw.exe', 'Scripts\activate',
                     'Scripts\activate.bat', 'Scripts\Activate.ps1', 'Scripts\deactivate.bat', '.gitignore') {
        if ([IO.File]::Exists((Join-Path $root $rel))) { [void]$files.Add($rel) }
    }
    foreach ($info in Get-ChildItem -LiteralPath $site -Directory -Filter '*.dist-info' -ErrorAction SilentlyContinue) {
        if ($info.Name -notmatch '^(.+?)-[^-]+\.dist-info$' -or -not $ours.ContainsKey((ConvertTo-PackageKey $Matches[1]))) { continue }
        $record = Join-Path $info.FullName 'RECORD'
        if (-not [IO.File]::Exists($record)) { continue }
        foreach ($line in [IO.File]::ReadAllLines($record)) {
            # path,hash,size: a path holding a comma is quoted.
            $rel = if ($line.StartsWith('"')) { $line.Substring(1, $line.IndexOf('"', 1) - 1) } else { ($line -split ',', 2)[0] }
            if (-not $rel) { continue }
            $full = [IO.Path]::GetFullPath((Join-Path $site $rel))
            if (-not $full.StartsWith($root + '\', [StringComparison]::OrdinalIgnoreCase)) { continue }
            if (-not [IO.File]::Exists($full)) { continue }
            [void]$files.Add($full.Substring($root.Length + 1))
            if ($full.EndsWith('.py', [StringComparison]::OrdinalIgnoreCase)) {
                $cache = Join-Path ([IO.Path]::GetDirectoryName($full)) '__pycache__'
                $stem = [IO.Path]::GetFileNameWithoutExtension($full)
                if ([IO.Directory]::Exists($cache)) {
                    foreach ($pyc in [IO.Directory]::GetFiles($cache, "$stem.*.pyc")) { [void]$files.Add($pyc.Substring($root.Length + 1)) }
                }
            }
        }
    }
    $list = @($files | Sort-Object) + $script:InventoryName
    Write-Utf8File (Join-Path $root $script:InventoryName) (($list -join "`r`n") + "`r`n")
}

function Remove-Inventory {
    <#
    .SYNOPSIS
      Remove the files $Root's inventory lists, then the folders it lists or
      that are left empty.

    .DESCRIPTION
      Every path is checked first (inside $Root, no reparse point on the way);
      one bad path stops the removal before anything is deleted. Files the
      inventory doesn't list stay where they are, and so do the folders that
      hold them.

      A listed folder with an inventory of its own goes by that one first:
      the release's runtime lists its worker, and Enable-PyTorch.ps1 adds
      files only the worker's inventory knows.

      numba's cache files go too (Get-NumbaCacheFile): the worker writes
      them beside its own code, so they are part of it.

    .OUTPUTS
      The paths of what is left under $Root, relative; empty when $Root is gone.
    #>
    param([Parameter(Mandatory)][string]$Root)
    if (-not (Test-Path -LiteralPath $Root)) { return @() }
    $rootFull = [IO.Path]::GetFullPath($Root).TrimEnd('\')
    if (Test-ReparsePoint $rootFull) { throw "$rootFull is a junction or symbolic link; not removing it" }
    $inventory = Join-Path $rootFull $script:InventoryName
    if (-not (Test-Path -LiteralPath $inventory -PathType Leaf)) {
        throw "$rootFull has no $($script:InventoryName); bg-be-gone can't tell which of its files are its own"
    }

    $cache = @{}
    $targets = New-Object System.Collections.Generic.List[string]
    $nested = New-Object System.Collections.Generic.List[string]
    foreach ($rel in [IO.File]::ReadAllLines($inventory, $script:Utf8NoBom)) {
        if (-not $rel) { continue }
        if ([IO.Path]::IsPathRooted($rel) -or ($rel -split '[\\/]') -contains '..') {
            throw "$inventory lists '$rel', which is not a path inside the folder"
        }
        $full = [IO.Path]::Combine($rootFull, $rel)
        # Each folder once: an MSYS2 tree lists ~50,000 files in ~5,000 folders.
        $dir = [IO.Path]::GetDirectoryName($full)
        if (-not $cache.ContainsKey($dir)) { Assert-NoReparseBelow -Root $rootFull -Path $dir -Cache $cache }
        $targets.Add($full)
        if ($rel.EndsWith('\') -and [IO.File]::Exists([IO.Path]::Combine($full, $script:InventoryName))) {
            $nested.Add($full.TrimEnd('\'))
        }
    }
    foreach ($rel in Get-NumbaCacheFile $rootFull) {
        $full = [IO.Path]::Combine($rootFull, $rel)
        Assert-NoReparseBelow -Root $rootFull -Path ([IO.Path]::GetDirectoryName($full)) -Cache $cache
        $targets.Add($full)
    }
    foreach ($folder in $nested) { $null = Remove-Inventory $folder }

    # .NET calls rather than cmdlets in these loops: per file, Test-Path and
    # Remove-Item take minutes on a tree that size.
    $dirs = @{}
    foreach ($full in $targets) {
        if ([IO.File]::Exists($full)) {
            $attributes = [IO.File]::GetAttributes($full)
            if ($attributes -band [IO.FileAttributes]::ReadOnly) {
                [IO.File]::SetAttributes($full, $attributes -bxor [IO.FileAttributes]::ReadOnly)
            }
            [IO.File]::Delete($full)
        }
        for ($d = [IO.Path]::GetDirectoryName($full); $d.Length -gt $rootFull.Length -and -not $dirs.ContainsKey($d);
             $d = [IO.Path]::GetDirectoryName($d)) {
            $dirs[$d] = $true
        }
    }
    # Deepest first, so a parent is only looked at once its children are done.
    foreach ($d in ($dirs.Keys | Sort-Object Length -Descending)) {
        if ([IO.Directory]::Exists($d) -and -not [IO.Directory]::EnumerateFileSystemEntries($d).GetEnumerator().MoveNext()) {
            [IO.Directory]::Delete($d)
        }
    }
    if (-not [IO.Directory]::EnumerateFileSystemEntries($rootFull).GetEnumerator().MoveNext()) {
        [IO.Directory]::Delete($rootFull)
        return @()
    }
    @(Get-TreeFiles $rootFull)
}

function Get-DataUserRecord {
    <# The record file that says $Prefix uses $DataDir. #>
    param([Parameter(Mandatory)][string]$DataDir, [Parameter(Mandatory)][string]$Prefix)
    $sha = [Security.Cryptography.SHA256]::Create()
    try {
        $bytes = $sha.ComputeHash($script:Utf8NoBom.GetBytes($Prefix.TrimEnd('\').ToLowerInvariant()))
    } finally {
        $sha.Dispose()
    }
    $id = -join ($bytes[0..7] | ForEach-Object { $_.ToString('x2') })
    Join-Path $DataDir "installs\$id.json"
}

function Register-DataUser {
    <#
    .SYNOPSIS
      Record that the install at $Prefix keeps its models and settings in
      $DataDir, which every install of this user shares.
    #>
    param([Parameter(Mandatory)][string]$DataDir, [Parameter(Mandatory)][string]$Prefix)
    $record = Get-DataUserRecord $DataDir $Prefix
    Assert-NoReparseBelow -Root $DataDir -Path $record
    New-Item -ItemType Directory -Force (Split-Path -Parent $record) -ErrorAction Stop | Out-Null
    Write-Utf8File $record (@{ root = $Prefix.TrimEnd('\') } | ConvertTo-Json)
}

function Unregister-DataUser {
    <# Drop $Prefix's record from $DataDir, and the records folder once empty. #>
    param([Parameter(Mandatory)][string]$DataDir, [Parameter(Mandatory)][string]$Prefix)
    $record = Get-DataUserRecord $DataDir $Prefix
    # From the data folder down to the record, so neither the record nor its
    # folder is deleted through a junction.
    Assert-NoReparseBelow -Root $DataDir -Path $record
    if (Test-Path -LiteralPath $record -PathType Leaf) { Remove-Item -LiteralPath $record -Force }
    $dir = Split-Path -Parent $record
    if ((Test-Path -LiteralPath $dir) -and -not (Get-ChildItem -LiteralPath $dir -Force | Select-Object -First 1)) {
        Remove-Item -LiteralPath $dir -Force
    }
}

function Test-InstallAt {
    <#
    True when $Path holds a bg-be-gone install: a manifest, or the files an
    install made before there were manifests. Generous on purpose: it decides
    whether shared data is kept.
    #>
    param([Parameter(Mandatory)][string]$Path)
    # The last is a Setup install's runtime (setup-runtime.ps1).
    foreach ($marker in 'bg-be-gone-install.json', 'BgBeGone.cmd', 'BgBeGone.vbs',
                        'worker\python.exe', 'worker\pyvenv.cfg', 'runtime\bg-be-gone-files.txt') {
        if (Test-Path -LiteralPath (Join-Path $Path $marker) -PathType Leaf) { return $true }
    }
    $false
}

function Get-OtherDataUser {
    <#
    .SYNOPSIS
      The other installs that still keep their models and settings in
      $DataDir: recorded ones whose folder still holds an install, and an
      install inside $DataDir itself (the default prefix), which may predate
      the records.
    #>
    param([Parameter(Mandatory)][string]$DataDir, [Parameter(Mandatory)][string]$Prefix)
    $me = $Prefix.TrimEnd('\')
    $roots = @()
    $records = Join-Path $DataDir 'installs'
    if (Test-Path -LiteralPath $records) {
        foreach ($file in Get-ChildItem -LiteralPath $records -Filter '*.json' -File) {
            try { $roots += (Get-Content -LiteralPath $file.FullName -Raw -Encoding UTF8 | ConvertFrom-Json).root } catch {
                Write-Warning "Unreadable install record $($file.FullName): $_"
            }
        }
    }
    $roots += $DataDir.TrimEnd('\')
    @($roots | Where-Object { $_ -and -not [string]::Equals($_.TrimEnd('\'), $me, [StringComparison]::OrdinalIgnoreCase) } |
        Select-Object -Unique | Where-Object { Test-InstallAt $_ })
}

function Get-OwnedDataFile {
    <#
    .SYNOPSIS
      The files under $DataDir that bg-be-gone downloads or generates, for
      uninstall -Purge. Anything else there (a model the user put in
      models\) is not listed.

    .DESCRIPTION
      Each pattern names the code that writes it.
    #>
    param([Parameter(Mandatory)][string]$DataDir)
    $patterns = @(
        # rembg's downloads: U2NET_HOME is this folder, its files <model>.onnx (plat/windows.py).
        @{ Dir = 'u2net'; Filter = '*.onnx' }
        # engines/torch_birefnet.py: BiRefNet checkpoints, their check records, partial downloads.
        @{ Dir = 'models\birefnet'; Filter = 'BiRefNet-*.pth' }
        @{ Dir = 'models\birefnet'; Filter = 'BiRefNet-*.pth.verified' }
        @{ Dir = 'models\birefnet'; Filter = '*.part' }
        # segmentation.py: MobileSAM's two files, SAM 2.1's zips and their extracted pairs.
        @{ Dir = 'models'; Filter = 'mobile_sam_image_encoder.onnx*' }
        @{ Dir = 'models'; Filter = 'sam_mask_decoder_single.onnx*' }
        @{ Dir = 'models'; Filter = 'sam2.1_hiera_*.zip*' }
        @{ Dir = 'models\sam2.1_hiera_*'; Filter = 'sam2.1_hiera_*.*coder.onnx' }
        # Settings the app writes (engines/selection.py, segmentation.py).
        @{ Dir = 'config'; Filter = 'settings.json*' }
        @{ Dir = 'config'; Filter = 'seg.json' }
        # The frontend's and worker's log (plat/windows.py).
        @{ Dir = '.'; Filter = 'bg-be-gone-worker.log' }
        # Install records (Register-DataUser).
        @{ Dir = 'installs'; Filter = '*.json' }
    )
    foreach ($p in $patterns) {
        foreach ($dir in @(Get-Item -Path (Join-Path $DataDir $p.Dir) -ErrorAction SilentlyContinue | Where-Object PSIsContainer)) {
            Get-ChildItem -LiteralPath $dir.FullName -Filter $p.Filter -File -Force | ForEach-Object FullName
        }
    }
    # MIOpen's kernel cache (plat.kernel_cache_dir()): everything in it is generated.
    $miopen = Join-Path $DataDir 'miopen'
    if (Test-Path -LiteralPath $miopen -PathType Container) {
        Get-ChildItem -LiteralPath $miopen -Recurse -File -Force | ForEach-Object FullName
    }
}

function Remove-OwnedData {
    <#
    .SYNOPSIS
      Delete what Get-OwnedDataFile lists, then the folders that leaves
      empty, down from $DataDir. Nothing is deleted through a reparse point.

    .OUTPUTS
      How many files were removed.
    #>
    param([Parameter(Mandatory)][string]$DataDir)
    $root = [IO.Path]::GetFullPath($DataDir).TrimEnd('\')
    $cache = @{}
    $files = @(Get-OwnedDataFile $root)
    foreach ($f in $files) { Assert-NoReparseBelow -Root $root -Path $f -Cache $cache }
    $dirs = @{}
    foreach ($f in $files) {
        [IO.File]::SetAttributes($f, [IO.FileAttributes]::Normal)
        [IO.File]::Delete($f)
        for ($d = [IO.Path]::GetDirectoryName($f); $d.Length -gt $root.Length; $d = [IO.Path]::GetDirectoryName($d)) { $dirs[$d] = $true }
    }
    foreach ($d in ($dirs.Keys | Sort-Object Length -Descending)) {
        if ([IO.Directory]::Exists($d) -and -not [IO.Directory]::EnumerateFileSystemEntries($d).GetEnumerator().MoveNext()) {
            [IO.Directory]::Delete($d)
        }
    }
    $files.Count
}

# How long a helper program of ours may take to exit on its own once the app
# has closed (GLib's gdbus.exe lingers for a moment), before it is ended.
$script:HelperGraceSeconds = 10

function Get-InventoryProcess {
    <# Running processes whose program is a file listed in one of $Roots' inventories. #>
    param([Parameter(Mandatory)][string[]]$Roots)
    $owned = @{}
    foreach ($root in $Roots) {
        if (-not (Test-Inventory $root)) { continue }
        $full = [IO.Path]::GetFullPath($root).TrimEnd('\')
        foreach ($rel in Read-Inventory $root) {
            if ($rel -match '\.exe$') { $owned[[IO.Path]::Combine($full, $rel).ToLowerInvariant()] = $true }
        }
    }
    @(Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and $owned.ContainsKey($_.ExecutablePath.ToLowerInvariant()) })
}

function Wait-InstallExit {
    <#
    .SYNOPSIS
      Refuse a running app and give its helpers time to exit.

    .DESCRIPTION
      Only processes whose program is listed in one of $Roots' inventories
      are looked at; no other process is ever touched.

      - python.exe or pythonw.exe from there is bg-be-gone itself (its
        frontend or its worker): that throws, asking to close it.
      - Any other program of ours, like gdbus.exe, which GLib starts and
        which outlives the app for a moment, gets $HelperGraceSeconds to
        exit, then is ended, with a warning.
    #>
    param([Parameter(Mandatory)][string[]]$Roots)
    $running = @(Get-InventoryProcess $Roots)
    $app = @($running | Where-Object { $_.Name -match '^pythonw?\.exe$' })
    if ($app.Count) {
        throw ("bg-be-gone is still running; close it first, then run this again:`n  " +
               (($app | ForEach-Object { "$($_.Name) (pid $($_.ProcessId)): $($_.ExecutablePath)" }) -join "`n  "))
    }
    foreach ($p in $running) {
        $proc = Get-Process -Id $p.ProcessId -ErrorAction SilentlyContinue   # it may have exited already
        if ($proc -and -not $proc.WaitForExit($script:HelperGraceSeconds * 1000)) {
            Write-Warning "Ending $($p.Name) (pid $($p.ProcessId)), which bg-be-gone left running: $($p.ExecutablePath)"
            Stop-Process -Id $p.ProcessId -Force
            $null = $proc.WaitForExit(5000)
        }
    }
}

function Assert-InstallIdle {
    <#
    Before deleting files one by one, refuse any open program or library
    so removal doesn't stop halfway. A folder swap needs only Wait-InstallExit:
    the rename itself refuses an open file without removing anything.
    #>
    param([Parameter(Mandatory)][string[]]$Roots)
    Wait-InstallExit -Roots $Roots
    $busy = New-Object System.Collections.Generic.List[string]
    foreach ($root in $Roots) {
        if (-not (Test-Inventory $root)) { continue }
        $full = [IO.Path]::GetFullPath($root).TrimEnd('\')
        foreach ($rel in Read-Inventory $root) {
            if ($rel -notmatch '\.(exe|dll|pyd)$') { continue }
            $path = [IO.Path]::Combine($full, $rel)
            if (-not [IO.File]::Exists($path)) { continue }
            try {
                [IO.File]::Open($path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::None).Dispose()
            } catch [IO.IOException] {
                $busy.Add($path)
            }
        }
    }
    if ($busy.Count) {
        throw ("$($busy.Count) of bg-be-gone's files are open in another program, so nothing was removed. " +
               "Close it, then run this again:`n  " + (($busy | Select-Object -First 5) -join "`n  "))
    }
}

function Import-RestartManager {
    <# Compile RestartManager.cs once per session. #>
    if (-not ('BgBeGone.RestartManager' -as [type])) {
        Add-Type -Path (Join-Path $PSScriptRoot 'RestartManager.cs') -ErrorAction Stop
    }
}

function Get-FolderHolder {
    <#
    .SYNOPSIS
      The programs that have a file under $Path open, as Windows' Restart
      Manager finds them. None when nothing holds a file there.

    .DESCRIPTION
      Only files: Restart Manager refuses a folder, so a process whose
      current folder is under $Path, or that holds the folder itself, isn't
      found. This process is left out. Measured: 5 s for 40,000 small files,
      5 to 22 s for a release's 22,000.

    .OUTPUTS
      @{ ProcessId; Name; Path; Service; Kind } each. Name is the program's
      file name, or Restart Manager's name for it when the process is gone or
      protected. Path is $null when Windows won't say. Kind is App for
      bg-be-gone itself (python.exe or pythonw.exe from under $AppDir), and
      Other for any other program.
    #>
    param([Parameter(Mandatory)][string]$Path, [string]$AppDir)
    Import-RestartManager
    $root = [IO.Path]::GetFullPath($Path).TrimEnd('\')
    $files = [string[]]@(Get-TreeFiles $root | ForEach-Object { [IO.Path]::Combine($root, $_) })
    if (-not $files.Count) { return }
    $appPrefix = if ($AppDir) { [IO.Path]::GetFullPath($AppDir).TrimEnd('\') + '\' } else { $null }
    foreach ($holder in [BgBeGone.RestartManager]::Find($files)) {
        if ($holder.ProcessId -eq $PID) { continue }
        $proc = Get-Process -Id $holder.ProcessId -ErrorAction SilentlyContinue
        $exe = if ($proc) { $proc.Path } else { $null }
        $name = if ($exe) { Split-Path -Leaf $exe } elseif ($proc) { "$($proc.ProcessName).exe" } else { $holder.AppName }
        $ours = $exe -and $appPrefix -and $name -match '^pythonw?\.exe$' -and
            $exe.StartsWith($appPrefix, [StringComparison]::OrdinalIgnoreCase)
        @{
            ProcessId = $holder.ProcessId
            Name      = $name
            Path      = $exe
            Service   = $holder.ServiceName
            Kind      = if ($ours) { 'App' } else { 'Other' }
        }
    }
}

function Format-FolderHolder {
    <# A holder Get-FolderHolder found, in words: "MsMpEng.exe (pid 4242, the WinDefend service)". #>
    param([Parameter(Mandatory)][hashtable]$Holder)
    $service = if ($Holder.Service) { ", the $($Holder.Service) service" } else { '' }
    "$($Holder.Name) (pid $($Holder.ProcessId)$service)"
}

function Get-WorkerPython {
    <# The interpreter inside a worker folder. #>
    param([Parameter(Mandatory)][string]$WorkerDir)
    Join-Path $WorkerDir 'python.exe'
}

function New-WorkerPython {
    <#
    .SYNOPSIS
      Put a fresh standalone CPython at $Dest (which must not exist yet).
    #>
    param([Parameter(Mandatory)][string]$Dest)
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        throw "uv not found on PATH. Install it (winget install astral-sh.uv) and retry."
    }
    if (Test-Path -LiteralPath $Dest) { throw "$Dest already exists" }

    # Unpacked in a folder of its own next to $Dest, so the move below stays
    # on one volume. No registry entry and no python.exe shim: this copy is
    # the worker's alone.
    $unpack = New-UniqueName $Dest '.python'
    Invoke-NativeShown uv @('python', 'install', $script:PythonVersion, '--install-dir', $unpack, '--no-registry', '--no-bin')
    if ($LASTEXITCODE -ne 0) { throw "uv python install $($script:PythonVersion) failed" }
    try {
        $tree = Get-ChildItem -LiteralPath $unpack -Directory |
            Where-Object { $_.Name -like "cpython-$($script:PythonVersion)-*" -and -not $_.LinkType } |
            Select-Object -First 1
        if (-not $tree) { throw "uv put no cpython-$($script:PythonVersion) folder in $unpack" }
        Move-Item -LiteralPath $tree.FullName $Dest -ErrorAction Stop
    } finally {
        # Left: uv's lock file and a cpython-3.12-... junction to the folder
        # just moved. Each entry goes on its own, so the junction is unlinked,
        # never followed.
        foreach ($entry in Get-ChildItem -LiteralPath $unpack -Force) {
            if ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint) { $entry.Delete() }
            else { Remove-Item -LiteralPath $entry.FullName -Recurse -Force }
        }
        Remove-Item -LiteralPath $unpack -Force
    }

    # python-build-standalone marks itself as managed by the tool that
    # installed it. This copy belongs to the worker, which installs into it.
    $managed = Join-Path $Dest 'Lib\EXTERNALLY-MANAGED'
    if (Test-Path -LiteralPath $managed) { Remove-Item -LiteralPath $managed -Force }
}

function Install-LockedPackage {
    <#
    .SYNOPSIS
      Install a lock file's exact files into a worker, nothing more.

    .DESCRIPTION
      --no-deps with --require-hashes: every package and its hash comes from
      the lock, so nothing resolves at install time. uv is used where it
      exists (builds, source installs); the worker's own pip on a user's PC.

      -FindLinks names a folder that already holds the lock's files: pip
      installs from it alone, with no index. The window downloads them
      there first, so it can show the bytes as they arrive.
    #>
    param(
        [Parameter(Mandatory)][string]$WorkerDir,
        [Parameter(Mandatory)][string]$Lock,
        [string]$IndexUrl,
        [string]$FindLinks
    )
    $py = Get-WorkerPython $WorkerDir
    $source = if ($FindLinks) { @('--no-index', '--find-links', $FindLinks) }
              elseif ($IndexUrl) { @('--index-url', $IndexUrl) }
              else { @() }
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        $pipArgs = @('pip', 'install', '--python', $py, '--no-deps', '--require-hashes', '-r', $Lock) + $source
        Invoke-NativeShown uv $pipArgs
    } else {
        $pipArgs = @('-I', '-m', 'pip', 'install', '--no-deps', '--require-hashes',
                     '--disable-pip-version-check', '--no-warn-script-location', '-r', $Lock) + $source
        Invoke-NativeShown $py $pipArgs
    }
    # The lock by name: the worker is a copy, gone once it failed, and the
    # reason is kept in the profile (Write-PyTorchFailure) after both moved.
    if ($LASTEXITCODE -ne 0) { throw "Installing $(Split-Path -Leaf $Lock) failed" }
}

function New-WorkerStartInfo {
    <#
    .SYNOPSIS
      A ProcessStartInfo that runs $Arguments on the worker's interpreter with
      the environment the frontend gives the worker.

    .DESCRIPTION
      It goes through `python -I plat\windows.py`, which applies the one
      worker-environment policy (plat/windows.py worker_env) and runs the
      rest. $AppDir is the folder holding plat\ and worker.py.
    #>
    param(
        [Parameter(Mandatory)][string]$WorkerDir,
        [Parameter(Mandatory)][string]$AppDir,
        [string[]]$Arguments
    )
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = Get-WorkerPython $WorkerDir
    $all = @('-I', (Join-Path $AppDir 'plat\windows.py')) + $Arguments
    # Windows paths hold no double quote, so quoting each argument is enough,
    # once a trailing backslash is doubled (else it escapes the closing quote).
    $psi.Arguments = ($all | ForEach-Object { '"' + ($_ -replace '(\\+)$', '$1$1') + '"' }) -join ' '
    $psi.UseShellExecute = $false
    $psi
}

function Invoke-WorkerPython {
    <# Run a script on the worker's interpreter in this console; return its exit code. #>
    param(
        [Parameter(Mandatory)][string]$WorkerDir,
        [Parameter(Mandatory)][string]$AppDir,
        [string[]]$Arguments
    )
    $proc = [Diagnostics.Process]::Start((New-WorkerStartInfo -WorkerDir $WorkerDir -AppDir $AppDir -Arguments $Arguments))
    try {
        $proc.WaitForExit()
        $proc.ExitCode
    } finally {
        $proc.Dispose()
    }
}

function Stop-ProcessTree {
    <# The runner's child outlives a plain Kill, so end the whole tree. #>
    param([Parameter(Mandatory)][Diagnostics.Process]$Process)
    if ($Process.HasExited) { return }
    # Tolerated: the tree may end on its own meanwhile, and taskkill's
    # complaint about a process already gone is no failure of ours.
    & { $ErrorActionPreference = 'Continue'; & taskkill.exe /F /T /PID $Process.Id 2>&1 | Out-Null }
}

function Test-Worker {
    <#
    .SYNOPSIS
      Start worker.py on a worker's interpreter and return its "ready" message.

    .DESCRIPTION
      Runs with the frontend's environment for the worker. By default with
      BGBG_NO_TORCH too, so the probe never initialises a GPU.

      -Engine Torch instead runs the worker's real PyTorch start-up (the GPU
      runtime, torchvision's compiled ops, BiRefNet's code) and asks for its
      engine_status by name, so a saved choice of ONNX Runtime can't answer
      for it. It returns @{ Ready; EngineStatus }, and the caller keeps a
      worker only when EngineStatus.engine is "torch" and .state "ready".

      Throws when the worker exits or stays silent instead of answering.
    #>
    param(
        [Parameter(Mandatory)][string]$WorkerDir,
        [Parameter(Mandatory)][string]$AppDir,
        [ValidateSet('None', 'Torch')][string]$Engine = 'None',
        [int]$TimeoutSeconds = 300
    )
    $psi = New-WorkerStartInfo -WorkerDir $WorkerDir -AppDir $AppDir -Arguments @((Join-Path $AppDir 'worker.py'))
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $psi.StandardOutputEncoding = [Text.Encoding]::UTF8
    $psi.CreateNoWindow = $true
    if ($Engine -eq 'Torch') {
        $psi.EnvironmentVariables['BGBG_ENGINE'] = 'torch'
        foreach ($switch in 'BGBG_NO_TORCH', 'BGBG_NO_ROCM') { $psi.EnvironmentVariables.Remove($switch) }
    } else {
        $psi.EnvironmentVariables['BGBG_NO_TORCH'] = '1'
    }

    # Windows PowerShell's .NET encodes a child's stdin with the console's
    # input encoding, and its UTF-8 writes a byte order mark into the pipe at
    # start-up. The worker can't parse a first request behind it.
    $consoleEncoding = [Console]::InputEncoding
    [Console]::InputEncoding = New-Object Text.UTF8Encoding $false
    try {
        $proc = [Diagnostics.Process]::Start($psi)
    } finally {
        [Console]::InputEncoding = $consoleEncoding
    }
    try {
        $stdin = $proc.StandardInput
        $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
        function Wait-Reply {
            param([string]$Type)
            while ($true) {
                $left = [int]($deadline - (Get-Date)).TotalMilliseconds
                $read = $proc.StandardOutput.ReadLineAsync()
                if ($left -le 0 -or -not $read.Wait($left)) {
                    throw "The worker in $WorkerDir sent no $Type within $TimeoutSeconds s"
                }
                $line = $read.Result
                if ($null -eq $line) { throw "The worker in $WorkerDir exited before it sent $Type" }
                try { $msg = $line | ConvertFrom-Json } catch { continue }
                if ($msg.type -eq $Type) { return $msg }
            }
        }
        $ready = Wait-Reply 'ready'
        $status = $null
        if ($Engine -eq 'Torch') {
            # By name: PyTorch's own state, whatever a saved setting chose.
            $stdin.WriteLine('{"op":"engine_status","engine":"torch","id":1}')
            $stdin.Flush()
            $status = Wait-Reply 'engine_status'
        }
        $stdin.WriteLine('{"op":"shutdown"}')
        $stdin.Close()
        if (-not $proc.WaitForExit(15000)) { Stop-ProcessTree $proc }
        if ($Engine -eq 'Torch') { return @{ Ready = $ready; EngineStatus = $status } }
        return $ready
    } finally {
        Stop-ProcessTree $proc
        $proc.Dispose()
    }
}

function ConvertTo-WorkerProfile {
    <# profile.json's text for a worker (see Write-WorkerRecord). #>
    param([Parameter(Mandatory)][string]$Variant, [pscustomobject]$Torch)
    $engineProfile = [ordered]@{ engines = @('ort'); variant = $Variant }
    if ($Torch) {
        $engineProfile.engines = @('torch', 'ort')
        $torchRecord = [ordered]@{ vendor = $Torch.Vendor }
        if ($Torch.Gfx) { $torchRecord.gfx = $Torch.Gfx }
        if ($Torch.Cuda) { $torchRecord.cuda = $Torch.Cuda }
        $engineProfile.torch = $torchRecord
    }
    $engineProfile | ConvertTo-Json -Depth 3
}

function Write-WorkerRecord {
    <#
    .SYNOPSIS
      Write profile.json and versions.json into a worker folder.

    .DESCRIPTION
      profile.json records which engines this worker has installed, not a
      preference; engines/selection.py decides from it. It sits in the
      interpreter's sys.prefix:

        {"engines": ["torch", "ort"], "variant": "directml",
         "torch": {"vendor": "amd", "gfx": "gfx1031"}}

      "torch" is there only with PyTorch: {"vendor": "nvidia", "cuda": "13.2"}
      on NVIDIA. Workers from before this shape wrote {"engine": "ort"|"torch",
      "variant": ..., "gfx": ...}; selection.py still reads that one.

      versions.json records what this worker was built from, so a bug report
      or a release asset says which onnxruntime, torch and Python it ran.
    #>
    param(
        [Parameter(Mandatory)][string]$WorkerDir,
        [Parameter(Mandatory)][string]$Variant,
        # What Get-PyTorchBuild found, once PyTorch is installed; none for ONNX Runtime alone.
        [pscustomobject]$Torch
    )
    Write-Utf8File (Join-Path $WorkerDir 'profile.json') (ConvertTo-WorkerProfile -Variant $Variant -Torch $Torch)

    # importlib.metadata reads the installed dist-infos, so this is what is
    # there, not what a lock asked for. Single quotes only: PowerShell 5.1
    # does not escape double quotes inside a native command's argument.
    $query = @'
import json, platform
from importlib import metadata
names = ('onnxruntime', 'onnxruntime-directml', 'onnxruntime-gpu', 'rembg',
         'numpy', 'pi-heif', 'torch', 'torchvision')
pkgs = {}
for n in names:
    try:
        pkgs[n] = metadata.version(n)
    except metadata.PackageNotFoundError:
        pass
print(json.dumps({'python': platform.python_version(), 'packages': pkgs}))
'@
    # Output is data here, so not Invoke-NativeShown: a scope of its own instead.
    $versions = & { $ErrorActionPreference = 'Continue'; & (Get-WorkerPython $WorkerDir) -I -c $query }
    if ($LASTEXITCODE -ne 0) { throw "Could not read the package versions in $WorkerDir" }
    Write-Utf8File (Join-Path $WorkerDir 'versions.json') $versions
}

function Write-PyTorchFailure {
    <#
    .SYNOPSIS
      Record in a worker's profile.json why adding PyTorch to it failed.

    .DESCRIPTION
      As "torch_failed": "<reason>", which the window reads
      (engines/selection.py, install_failure) to say why PyTorch is missing
      and how to retry, instead of just that it isn't there. The rest of the
      profile stays. A later run that succeeds writes the profile anew
      (Write-WorkerRecord), without it.

      A worker with no profile.json gets none: a file its inventory doesn't
      list would outlive an uninstall.
    #>
    param([Parameter(Mandatory)][string]$WorkerDir, [Parameter(Mandatory)][string]$Reason)
    $path = Join-Path $WorkerDir 'profile.json'
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { return }
    $record = [ordered]@{}
    foreach ($field in ([IO.File]::ReadAllText($path, $script:Utf8NoBom) | ConvertFrom-Json).PSObject.Properties) {
        $record[$field.Name] = $field.Value
    }
    $record.torch_failed = $Reason
    Write-Utf8File $path ($record | ConvertTo-Json -Depth 5)
}

function Update-PyTorchFailurePath {
    <#
    .SYNOPSIS
      Make a staged copy's "torch_failed" name its paths as they read once the
      copy is swapped in: $From, the copy, becomes $To, the runtime.

    .DESCRIPTION
      Setup builds the new runtime in runtime.new-<hex>, so a PyTorch failure
      recorded there names that folder. The window shows the reason after the
      swap, when the folder is gone.
    #>
    param(
        [Parameter(Mandatory)][string]$WorkerDir,
        [Parameter(Mandatory)][string]$From,
        [Parameter(Mandatory)][string]$To
    )
    $path = Join-Path $WorkerDir 'profile.json'
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { return }
    $reason = ([IO.File]::ReadAllText($path, $script:Utf8NoBom) | ConvertFrom-Json).torch_failed
    if (-not $reason) { return }
    $final = [regex]::Replace($reason, [regex]::Escape($From.TrimEnd('\')), $To.TrimEnd('\').Replace('$', '$$'), 'IgnoreCase')
    if ($final -ne $reason) { Write-PyTorchFailure -WorkerDir $WorkerDir -Reason $final }
}

function Complete-Worker {
    <#
    .SYNOPSIS
      Compile the worker's bytecode, then write its inventory.

    .DESCRIPTION
      Compiled now, the .pyc files are in the inventory, and the worker never
      writes files of its own beside its code at run time.
    #>
    param([Parameter(Mandatory)][string]$WorkerDir)
    # Lib\ only: the stdlib and site-packages. tcl\ ships a .py data file that
    # isn't valid Python 3 and is never imported.
    Invoke-NativeShown (Get-WorkerPython $WorkerDir) @('-I', '-m', 'compileall', '-q', '-j', '0', (Join-Path $WorkerDir 'Lib'))
    if ($LASTEXITCODE -ne 0) { throw "Compiling the worker's bytecode failed" }
    Write-Inventory $WorkerDir
}

function Copy-InventoriedTree {
    <#
    .SYNOPSIS
      Copy only what $Source's inventory lists into $Dest, a new folder, so
      the copy's own inventory never takes in a file bg-be-gone didn't write.

    .DESCRIPTION
      A file someone added to $Source stays there alone, and Switch-OwnedFolder
      reports it once $Source is swapped out. The checks are Remove-Inventory's:
      every listed path is inside $Source, with no reparse point on the way.
    #>
    param([Parameter(Mandatory)][string]$Source, [Parameter(Mandatory)][string]$Dest)
    $from = [IO.Path]::GetFullPath($Source).TrimEnd('\')
    if (-not (Test-Inventory $from)) { throw "$from has no $($script:InventoryName); bg-be-gone can't tell which of its files are its own" }
    if (Test-Path -LiteralPath $Dest) { throw "$Dest already exists" }
    $to = [IO.Path]::GetFullPath($Dest).TrimEnd('\')
    $cache = @{}
    [void][IO.Directory]::CreateDirectory($to)
    foreach ($rel in Read-Inventory $from) {
        if ([IO.Path]::IsPathRooted($rel) -or ($rel -split '[\\/]') -contains '..') {
            throw "$from's inventory lists '$rel', which is not a path inside the folder"
        }
        $src = [IO.Path]::Combine($from, $rel)
        Assert-NoReparseBelow -Root $from -Path ([IO.Path]::GetDirectoryName($src.TrimEnd('\'))) -Cache $cache
        $dst = [IO.Path]::Combine($to, $rel)
        if ($rel.EndsWith('\')) {
            [void][IO.Directory]::CreateDirectory($dst)
        } elseif ([IO.File]::Exists($src)) {
            [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($dst))
            [IO.File]::Copy($src, $dst)
        }
    }
}

function Switch-OwnedFolder {
    <#
    .SYNOPSIS
      Put the probed folder at $Staged in place of $Path: a worker, or the
      release's runtime.

    .DESCRIPTION
      The old folder is renamed aside first and removed by its inventory only
      once the new one is in place, so at every step one complete copy
      exists. Files someone added to the old folder stay, in the renamed
      folder, and are reported.
    #>
    param(
        [Parameter(Mandatory)][string]$Path,
        [Parameter(Mandatory)][string]$Staged,
        # The name the old folder is renamed to; by default a new one. Setup
        # names it first, so it can record it before the first rename.
        [string]$Old,
        # Remove: the old copy goes by its inventory right after the swap.
        # Keep: the caller removes it, once nothing of it is in use.
        [ValidateSet('Remove', 'Keep')][string]$OldCopy = 'Remove'
    )
    $oldPath = $null
    if (Test-Path -LiteralPath $Path) {
        if (-not (Test-Inventory $Path)) {
            throw "$Path has no $($script:InventoryName), so it may not be bg-be-gone's; not replacing it"
        }
        $oldPath = if ($Old) { $Old } else { New-UniqueName $Path '.old' }
        Rename-Item -LiteralPath $Path (Split-Path -Leaf $oldPath) -ErrorAction Stop
    }
    try {
        Rename-Item -LiteralPath $Staged (Split-Path -Leaf $Path) -ErrorAction Stop
    } catch {
        if ($oldPath) { Rename-Item -LiteralPath $oldPath (Split-Path -Leaf $Path) }
        # The folder that refused, for a caller that names what holds it; the first rename's error names $Path.
        $why = New-Object IO.IOException "Could not move $Staged into place (is bg-be-gone still running?): $_"
        throw (New-Object Management.Automation.ErrorRecord $why, 'StagedFolderHeld', 'ResourceUnavailable', $Staged)
    }
    # The rename above is the commit point: the new copy is live. Removing
    # the old one is cleanup, so a failure there is reported, not thrown, and
    # its inventory stays for the next run to finish the job.
    $old = if ($OldCopy -eq 'Remove') { $oldPath } else { $null }
    if ($old) {
        try {
            $left = @(Remove-Inventory $old)
            if ($left.Count) {
                Write-Warning "Kept $($left.Count) file(s) in $old that its inventory doesn't list"
            }
        } catch {
            Write-Warning "$Path is in place; the old copy at $old is not fully removed yet: $_"
        }
    }
}

# ---------------------------------------------------------------------------
# Upgrades that reuse what didn't change: parts.json, links, the staging record
# ---------------------------------------------------------------------------
# A release's runtime is four parts that change apart. Each runtime-relative
# path belongs to the part of the first rule it starts with; a path no rule
# names is an error, so a new file can't land in GTK's part unseen.
$script:PartRules = @(
    # The app's code, and its release notes: each release changes both. The
    # notes stay where the AppImage keeps them (whatsnew.py, metainfo_path).
    @{ Prefix = 'app\'; Part = 'app' },
    @{ Prefix = 'share\metainfo\'; Part = 'app' },
    @{ Prefix = 'worker\'; Part = 'worker' },
    @{ Prefix = 'tools\'; Part = 'tools' },
    # MSYS2's GTK and Python (build-windows-gtk.sh), and the files packed
    # beside them: the launch module in its site-packages, the app's icons,
    # the console launcher, and the record of what was collected.
    @{ Prefix = 'bin\'; Part = 'gtk' },
    @{ Prefix = 'lib\'; Part = 'gtk' },
    @{ Prefix = 'share\'; Part = 'gtk' },
    @{ Prefix = 'bg-be-gone.ico'; Part = 'gtk' },
    @{ Prefix = 'BgBeGone.cmd'; Part = 'gtk' },
    @{ Prefix = 'gtk-versions.txt'; Part = 'gtk' }
)
$script:PartNames = @('gtk', 'worker', 'app', 'tools')
$script:ManifestName = 'parts.json'
$script:ManifestFormat = 1

# Files each install writes for itself: always copied, never linked or compared.
$script:WorkerRecordFiles = @('profile.json', 'versions.json', $script:InventoryName)
$script:RecordFiles = @('versions.json', $script:ManifestName, $script:InventoryName) +
    @($script:WorkerRecordFiles | ForEach-Object { "worker\$_" })

# A build writes its own bytecode, pip launchers and RECORD files. Numba's
# launcher embeds the build's Python path and its compiled cache varies too.
# A part still needs each file; sources and package libraries compare by hash.
$script:UncomparedFile = '\.pyc$|(^|\\)Scripts\\[^\\]+\.exe$|\.dist-info\\RECORD$' +
    '|^worker\\Scripts\\numba$|^worker\\Lib\\site-packages\\.*\\__pycache__\\[^\\]+\.nb[ic]$'

# In {app}: where Setup records its staging folder, and the lock it holds.
$script:StagingRecordName = 'setup-staging.txt'
$script:StagingLockName = 'update.staging.lock'
$script:StagingPattern = '^runtime\.new-[0-9a-f]{8}$'
$script:OldRuntimePattern = '^runtime\.old-[0-9a-f]{8}$'

function Import-FileLink {
    <#
    Compile the hard-link calls, and the part checks that loop over tens of
    thousands of files, once per session. Matching and linking a worker's
    16,000 files took 19 s as PowerShell loops; compiled, 10 s (both warm).
    #>
    if ('BgBeGone.FileLink' -as [type]) { return }
    Add-Type -ErrorAction Stop -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Microsoft.Win32.SafeHandles;

namespace BgBeGone {
    public static class FileLink {
        [StructLayout(LayoutKind.Sequential)]
        public struct FileInformation {
            public uint Attributes;
            public System.Runtime.InteropServices.ComTypes.FILETIME Created, Accessed, Written;
            public uint VolumeSerial, SizeHigh, SizeLow, Links, IndexHigh, IndexLow;
        }

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        public static extern bool CreateHardLink(string lpFileName, string lpExistingFileName, IntPtr lpSecurityAttributes);

        [DllImport("kernel32.dll", SetLastError = true)]
        public static extern bool GetFileInformationByHandle(SafeFileHandle hFile, out FileInformation info);

        // Each folder from root down to dir, root included, must not be a reparse point.
        static void CheckFolders(string root, string dir, HashSet<string> seen) {
            for (string step = dir; step.Length >= root.Length && seen.Add(step); step = Path.GetDirectoryName(step)) {
                if (Directory.Exists(step) && (File.GetAttributes(step) & FileAttributes.ReparsePoint) != 0) {
                    throw new IOException(step + " is a junction or symbolic link");
                }
            }
        }

        // Why the files under root don't match their sha256 (lowercase hex;
        // empty or null: must exist, not compared), or null when they all do.
        public static string Mismatch(string root, string[] files, string[] hashes) {
            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            using (var sha = SHA256.Create()) {
                for (int i = 0; i < files.Length; i++) {
                    string full = Path.GetFullPath(Path.Combine(root, files[i]));
                    if (!full.StartsWith(root + "\\", StringComparison.OrdinalIgnoreCase)) {
                        throw new IOException(files[i] + " is not inside " + root);
                    }
                    CheckFolders(root, Path.GetDirectoryName(full), seen);
                    if (!File.Exists(full)) return files[i] + " is missing";
                    if (string.IsNullOrEmpty(hashes[i])) continue;
                    byte[] digest;
                    using (var stream = new FileStream(full, FileMode.Open, FileAccess.Read,
                            FileShare.ReadWrite | FileShare.Delete, 1 << 16, FileOptions.SequentialScan)) {
                        digest = sha.ComputeHash(stream);
                    }
                    if (BitConverter.ToString(digest).Replace("-", "").ToLowerInvariant() != hashes[i]) {
                        return files[i] + " differs";
                    }
                }
            }
            return null;
        }

        // Link files from one root into another, after making folders there.
        // All or nothing: on a failure the links made so far go, and it throws.
        public static void LinkAll(string from, string to, string[] files, string[] folders) {
            var made = new List<string>();
            var dirs = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            try {
                foreach (string rel in folders) Directory.CreateDirectory(Path.Combine(to, rel));
                foreach (string rel in files) {
                    string link = Path.Combine(to, rel);
                    string dir = Path.GetDirectoryName(link);
                    if (dirs.Add(dir)) Directory.CreateDirectory(dir);
                    if (!CreateHardLink(link, Path.Combine(from, rel), IntPtr.Zero)) {
                        throw new IOException("Could not link " + link + ": " +
                            new Win32Exception(Marshal.GetLastWin32Error()).Message);
                    }
                    made.Add(link);
                }
            } catch {
                foreach (string link in made) {
                    try { File.Delete(link); } catch (IOException) { } catch (UnauthorizedAccessException) { }
                }
                throw;
            }
        }
    }
}
'@
}

function New-FileLink {
    <# Hard-link $Link to $Target, the same file under a second name; throws with Windows' reason. #>
    param([Parameter(Mandatory)][string]$Link, [Parameter(Mandatory)][string]$Target)
    Import-FileLink
    if (-not [BgBeGone.FileLink]::CreateHardLink($Link, $Target, [IntPtr]::Zero)) {
        $why = New-Object ComponentModel.Win32Exception ([Runtime.InteropServices.Marshal]::GetLastWin32Error())
        throw "Could not link $Link to $($Target): $($why.Message)"
    }
}

function Get-FileLinkCount {
    <# How many names $Path's file has: 1 unless it is hard-linked. #>
    param([Parameter(Mandatory)][string]$Path)
    Import-FileLink
    $stream = [IO.File]::Open($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]'ReadWrite, Delete')
    try {
        $info = New-Object BgBeGone.FileLink+FileInformation
        if (-not [BgBeGone.FileLink]::GetFileInformationByHandle($stream.SafeFileHandle, [ref]$info)) {
            throw (New-Object ComponentModel.Win32Exception ([Runtime.InteropServices.Marshal]::GetLastWin32Error()))
        }
        [int]$info.Links
    } finally {
        $stream.Dispose()
    }
}

function Get-FileSha256 {
    <# A file's sha256, in lowercase hex. $Sha is reused across files. #>
    param([Parameter(Mandatory)][string]$Path, [Parameter(Mandatory)][Security.Cryptography.HashAlgorithm]$Sha)
    $stream = [IO.File]::OpenRead($Path)
    try {
        [BitConverter]::ToString($Sha.ComputeHash($stream)).Replace('-', '').ToLowerInvariant()
    } finally {
        $stream.Dispose()
    }
}

function Get-PartName {
    <#
    .SYNOPSIS
      The part a runtime-relative path belongs to: gtk, worker, app or tools.
      A folder's path ends with '\'. Throws for a path no rule in
      $script:PartRules names: package-windows.ps1 then fails to write parts.json.
    #>
    param([Parameter(Mandatory)][string]$Path)
    foreach ($rule in $script:PartRules) {
        if ($Path.StartsWith($rule.Prefix, [StringComparison]::OrdinalIgnoreCase)) {
            return $rule.Part
        }
    }
    throw "$Path is in no part of the runtime: add it to PartRules in BgBeGone.Windows.psm1"
}

function Get-JsonSerializer {
    <#
    Windows PowerShell's ConvertFrom-Json refuses text over 2 MB, and a
    release's parts.json is bigger. .NET Framework's own serializer takes any
    size; PowerShell 7 (the release job's) has no 2 MB limit, nor this one.
    #>
    Add-Type -AssemblyName System.Web.Extensions -ErrorAction Stop
    $serializer = New-Object Web.Script.Serialization.JavaScriptSerializer
    $serializer.MaxJsonLength = [int]::MaxValue
    $serializer
}

function ConvertTo-ManifestJson {
    <# JSON text for a manifest, in either PowerShell (Get-JsonSerializer). #>
    param([Parameter(Mandatory)][Collections.IDictionary]$Manifest)
    if ($PSVersionTable.PSEdition -eq 'Core') { return ConvertTo-Json -InputObject $Manifest -Depth 6 -Compress }
    (Get-JsonSerializer).Serialize($Manifest)
}

function ConvertFrom-ManifestJson {
    <# A manifest's JSON text as nested dictionaries, in either PowerShell (Get-JsonSerializer). #>
    param([Parameter(Mandatory)][string]$Text)
    if ($PSVersionTable.PSEdition -eq 'Core') { return ConvertFrom-Json -InputObject $Text -AsHashtable }
    (Get-JsonSerializer).DeserializeObject($Text)
}

function Write-PartsManifest {
    <#
    .SYNOPSIS
      Write $Root\parts.json: every file of each part of a release, with its
      sha256, and each part's folders. Setup reads it to reuse the installed
      parts that match (Test-PartMatch).

    .DESCRIPTION
      Its shape, with paths relative to the runtime:

        { "format": 1, "app": "1.5.0", "variant": "directml",
          "records": [ "versions.json", ... ],
          "parts": { "gtk": { "files": { "bin\\python.exe": "<sha256>",
                                         "lib\\...\\x.pyc": null },
                              "folders": [ "bin\\", ... ] },
                     "worker": ..., "app": ..., "tools": ... } }

      A null hash is a file whose bytes differ between two builds of the same
      input ($script:UncomparedFile): it must be there, but isn't compared.
      The record files are in no part: each install writes its own.
    #>
    param(
        [Parameter(Mandatory)][string]$Root,
        [Parameter(Mandatory)][string]$App,
        [Parameter(Mandatory)][string]$Variant
    )
    $rootFull = [IO.Path]::GetFullPath($Root).TrimEnd('\')
    $records = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    foreach ($rel in $script:RecordFiles) { [void]$records.Add($rel) }
    # Plain .NET objects, made with ::new(): the serializer can't walk the
    # wrapper New-Object and @{} put around them.
    $parts = [Collections.Generic.Dictionary[string, object]]::new()
    foreach ($name in $script:PartNames) {
        $entry = [Collections.Generic.Dictionary[string, object]]::new()
        $entry['files'] = [Collections.Generic.Dictionary[string, object]]::new()
        $entry['folders'] = [Collections.Generic.List[string]]::new()
        $parts[$name] = $entry
    }
    $sha = [Security.Cryptography.SHA256]::Create()
    try {
        foreach ($rel in Get-TreeFiles $rootFull -Include FilesAndFolders) {
            if ($records.Contains($rel)) { continue }
            $part = $parts[(Get-PartName $rel)]
            if ($rel.EndsWith('\')) {
                $part['folders'].Add($rel)
            } elseif ($rel -match $script:UncomparedFile) {
                $part['files'][$rel] = $null
            } else {
                $part['files'][$rel] = [string](Get-FileSha256 ([IO.Path]::Combine($rootFull, $rel)) $sha)
            }
        }
    } finally {
        $sha.Dispose()
    }
    $manifest = [Collections.Generic.Dictionary[string, object]]::new()
    $manifest['format'] = [int]$script:ManifestFormat
    $manifest['app'] = [string]$App
    $manifest['variant'] = [string]$Variant
    $manifest['records'] = [string[]]$script:RecordFiles
    $manifest['parts'] = $parts
    Write-Utf8File (Join-Path $rootFull $script:ManifestName) (ConvertTo-ManifestJson $manifest)
}

function Read-PartsManifest {
    <# A parts.json Write-PartsManifest wrote, as nested dictionaries. #>
    param([Parameter(Mandatory)][string]$Path)
    $manifest = ConvertFrom-ManifestJson ([IO.File]::ReadAllText($Path, $script:Utf8NoBom))
    if ($manifest['format'] -ne $script:ManifestFormat) {
        throw "$Path is format $($manifest['format']); this Setup reads format $($script:ManifestFormat)"
    }
    $manifest
}

function Test-PartMatch {
    <#
    .SYNOPSIS
      Whether the runtime at $Runtime holds a part exactly as its manifest
      entry lists it: every file there, and every compared file the same.

    .DESCRIPTION
      Files the runtime has beyond the list don't count against it: PyTorch
      inside the worker, numba's cache. Nothing is read through a reparse point.

    .OUTPUTS
      @{ Matches = $true|$false; Reason = why not }
    #>
    param([Parameter(Mandatory)][string]$Runtime, [Parameter(Mandatory)]$Part)
    Import-FileLink
    $root = [IO.Path]::GetFullPath($Runtime).TrimEnd('\')
    $files = [string[]]@($Part['files'].Keys)
    # '' for an uncompared file: a $null in a [string[]] would become '' anyway.
    $hashes = [string[]]@($files | ForEach-Object { [string]$Part['files'][$_] })
    try {
        $why = [BgBeGone.FileLink]::Mismatch($root, $files, $hashes)
    } catch {
        throw $_.Exception.InnerException
    }
    @{ Matches = $null -eq $why; Reason = $why }
}

function New-PartLink {
    <#
    .SYNOPSIS
      Hard-link $Files from the runtime at $From into the staged copy at $To,
      after making $Folders there. All runtime-relative.

    .DESCRIPTION
      All or nothing: on any failure (a full disk, a FAT32 or exFAT drive,
      which have no hard links) the links made so far are removed, and it
      throws. The folders stay, empty, for Setup to extract the part into.
    #>
    param(
        [Parameter(Mandatory)][string]$From,
        [Parameter(Mandatory)][string]$To,
        [string[]]$Files = @(),
        [string[]]$Folders = @()
    )
    Import-FileLink
    try {
        [BgBeGone.FileLink]::LinkAll($From, $To, [string[]]$Files, [string[]]$Folders)
    } catch {
        throw $_.Exception.InnerException
    }
}

function Get-NumbaCacheFile {
    <#
    .SYNOPSIS
      numba's cache files in a worker, relative to $Root: the *.nbi and
      *.nbc in each __pycache__ under Lib\site-packages.

    .DESCRIPTION
      numba writes them beside the code it compiles, the first time the
      worker runs (E3: 58 files after one import of pymatting). No inventory
      lists them, but they are the worker's: they go and are reused with it.
    #>
    param([Parameter(Mandatory)][string]$Root)
    $rootFull = [IO.Path]::GetFullPath($Root).TrimEnd('\')
    $site = [IO.Path]::Combine($rootFull, 'Lib\site-packages')
    if (-not [IO.Directory]::Exists($site)) { return }
    foreach ($cacheDir in [IO.Directory]::EnumerateDirectories($site, '__pycache__', [IO.SearchOption]::AllDirectories)) {
        foreach ($file in [IO.Directory]::EnumerateFiles($cacheDir)) {
            if ($file -match '\.nb[ic]$') { $file.Substring($rootFull.Length + 1) }
        }
    }
}

function Get-TorchLockName {
    <# The PyTorch lock a GPU's build comes from: windows-torch-rocm-<gfx>.txt for AMD, windows-torch-cuda.txt for NVIDIA. #>
    param([Parameter(Mandatory)][string]$Vendor, [string]$Gfx)
    if ($Vendor -eq 'amd') { "windows-torch-rocm-$Gfx.txt" } else { 'windows-torch-cuda.txt' }
}

function Get-WorkerTorchLock {
    <# The lock the PyTorch in a worker was installed from, by its profile; none without PyTorch. #>
    param([Parameter(Mandatory)][string]$WorkerDir)
    $path = Join-Path $WorkerDir 'profile.json'
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { return $null }
    $workerProfile = [IO.File]::ReadAllText($path, $script:Utf8NoBom) | ConvertFrom-Json
    if (@($workerProfile.engines) -notcontains 'torch' -or -not $workerProfile.torch) { return $null }
    Get-TorchLockName -Vendor $workerProfile.torch.vendor -Gfx $workerProfile.torch.gfx
}

function Get-RuntimeIdentity {
    <#
    .SYNOPSIS
      Which install a staged copy was built from: a sha256 over the
      runtime's and its worker's records, or 'none' with no runtime.

    .DESCRIPTION
      Any change to the installed runtime changes one of them: an upgrade,
      PyTorch added from the window, a failed PyTorch recorded.
    #>
    param([Parameter(Mandatory)][string]$Runtime)
    if (-not (Test-Inventory $Runtime)) { return 'none' }
    $sha = [Security.Cryptography.SHA256]::Create()
    try {
        $lines = foreach ($rel in $script:RecordFiles) {
            $path = [IO.Path]::Combine($Runtime, $rel)
            if ([IO.File]::Exists($path)) { "$rel=$(Get-FileSha256 $path $sha)" } else { "$rel=-" }
        }
        [BitConverter]::ToString($sha.ComputeHash($script:Utf8NoBom.GetBytes(($lines -join "`n")))).Replace('-', '').ToLowerInvariant()
    } finally {
        $sha.Dispose()
    }
}

function Read-StagingRecord {
    <#
    .SYNOPSIS
      {app}\setup-staging.txt as an ordered dictionary, or $null when there
      is none: what Setup's staging folder is, and how far it got.

    .DESCRIPTION
      One key=value a line, which Setup, this module and the app all read:
      - staging: the folder's name, runtime.new-<8 hex>
      - state: staging (being built), ready (probed, waiting to be swapped
        in) or swapping (between the two renames)
      - source: Get-RuntimeIdentity of the install it was built from
      - target: the update it builds (Setup's own words for it)
      - old: while swapping, the name the installed runtime is renamed to
    #>
    param([Parameter(Mandatory)][string]$App)
    $path = Join-Path $App $script:StagingRecordName
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { return $null }
    $record = [ordered]@{}
    foreach ($line in [IO.File]::ReadAllLines($path, $script:Utf8NoBom)) {
        $eq = $line.IndexOf('=')
        if ($eq -gt 0) { $record[$line.Substring(0, $eq)] = $line.Substring($eq + 1) }
    }
    $record
}

function Write-StagingRecord {
    <# Replace {app}\setup-staging.txt with $Record in one step, so a power-off leaves the old one or the new one. #>
    param([Parameter(Mandatory)][string]$App, [Parameter(Mandatory)][Collections.IDictionary]$Record)
    $path = Join-Path $App $script:StagingRecordName
    $next = "$path.new"
    Write-Utf8File $next ((@($Record.Keys | ForEach-Object { "$_=$($Record[$_])" }) -join "`r`n") + "`r`n")
    # No backup: PowerShell would pass $null as '', which Replace refuses.
    if ([IO.File]::Exists($path)) { [IO.File]::Replace($next, $path, [NullString]::Value) } else { [IO.File]::Move($next, $path) }
}

function Remove-StagingRecord {
    <# Drop {app}\setup-staging.txt: no staging folder is left to finish. #>
    param([Parameter(Mandatory)][string]$App)
    $path = Join-Path $App $script:StagingRecordName
    if (Test-Path -LiteralPath $path -PathType Leaf) { Remove-Item -LiteralPath $path -Force }
}

function Enter-StagingLock {
    <#
    .SYNOPSIS
      Hold {app}\update.staging.lock, unshared, so only one Setup, cleanup or
      uninstall works on the staging folders at a time.

    .DESCRIPTION
      Windows drops the lock when its holder exits, killed or not, so a
      crash never leaves it held. Setup holds it itself (bgbegone.iss) and
      runs this module's steps inside it.

    .OUTPUTS
      The open stream: dispose of it to let go. $null when someone holds it.
    #>
    param([Parameter(Mandatory)][string]$App)
    $path = Join-Path $App $script:StagingLockName
    try {
        [IO.File]::Open($path, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
    } catch [IO.IOException] {
        $null
    }
}

function Remove-StagingFolder {
    <#
    .SYNOPSIS
      Remove a staging folder of Setup's in $App, whole.

    .DESCRIPTION
      All of it is Setup's own (links, extracted files, PyTorch's copy), so it
      goes without an inventory, which a half-built copy doesn't have yet.
      Only a folder right in $App named runtime.new-<8 hex>, with no reparse
      point inside.
    #>
    param([Parameter(Mandatory)][string]$App, [Parameter(Mandatory)][string]$Name)
    if ($Name -notmatch $script:StagingPattern) { throw "'$Name' isn't a staging folder's name" }
    $dir = Join-Path ([IO.Path]::GetFullPath($App).TrimEnd('\')) $Name
    if (-not (Test-Path -LiteralPath $dir)) { return }
    if (Test-ReparsePoint $dir) { throw "$dir is a junction or symbolic link; not removing it" }
    $entries = @(Get-TreeFiles $dir -Include FilesAndFolders)
    foreach ($rel in $entries) {
        if ($rel.EndsWith('\')) { continue }
        $full = [IO.Path]::Combine($dir, $rel)
        [IO.File]::SetAttributes($full, [IO.FileAttributes]::Normal)
        [IO.File]::Delete($full)
    }
    foreach ($rel in ($entries | Where-Object { $_.EndsWith('\') } | Sort-Object Length -Descending)) {
        [IO.Directory]::Delete([IO.Path]::Combine($dir, $rel))
    }
    [IO.Directory]::Delete($dir)
}

function Test-FolderInUse {
    <#
    .SYNOPSIS
      Whether a program of $Root's runs, or a library of it is loaded: an
      .exe, .dll or .pyd its inventories list that Windows won't open for
      writing.

    .DESCRIPTION
      A loaded program or library can't be opened for writing, while an
      exclusive read open of it still works (measured). Files with a second
      name are skipped: after an upgrade they are the live runtime's too, and
      the live app loading them says nothing about this folder.
    #>
    param([Parameter(Mandatory)][string]$Root)
    $rootFull = [IO.Path]::GetFullPath($Root).TrimEnd('\')
    $roots = @($rootFull) + @(Read-Inventory $rootFull | Where-Object { $_.EndsWith('\') } |
        ForEach-Object { [IO.Path]::Combine($rootFull, $_.TrimEnd('\')) } | Where-Object { Test-Inventory $_ })
    foreach ($dir in $roots) {
        foreach ($rel in Read-Inventory $dir) {
            if ($rel -notmatch '\.(exe|dll|pyd)$') { continue }
            $path = [IO.Path]::Combine($dir, $rel)
            if (-not [IO.File]::Exists($path) -or (Get-FileLinkCount $path) -gt 1) { continue }
            try {
                [IO.File]::Open($path, [IO.FileMode]::Open, [IO.FileAccess]::Write, [IO.FileShare]'ReadWrite, Delete').Dispose()
            } catch [IO.IOException] {
                return $true
            }
        }
    }
    $false
}

function Remove-OldRuntime {
    <#
    .SYNOPSIS
      Remove each runtime an upgrade renamed aside in $App (runtime.old-<8
      hex>) by its inventory, unless it is still in use: that one stays,
      whole, for the next Setup or app start (choice 14).
    #>
    param([Parameter(Mandatory)][string]$App)
    $dirs = @(Get-ChildItem -LiteralPath $App -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match $script:OldRuntimePattern -and (Test-Inventory $_.FullName) })
    foreach ($dir in $dirs) {
        if (Test-FolderInUse $dir.FullName) {
            Write-Host "==> Kept $($dir.Name) for now: a program of it still runs"
            continue
        }
        try {
            $left = @(Remove-Inventory $dir.FullName)
            if ($left.Count) { Write-Warning "Kept $($left.Count) file(s) in $($dir.FullName) that its inventory doesn't list" }
            else { Write-Host "==> Removed $($dir.Name)" }
        } catch {
            Write-Warning "$($dir.FullName) is not fully removed yet: $_"
        }
    }
}

function Invoke-StagingRecovery {
    <#
    .SYNOPSIS
      Finish what an interrupted Setup left in $App. The caller holds the
      staging lock (Enter-StagingLock).

    .DESCRIPTION
      By the record's state (Read-StagingRecord):
      - staging: power went, or Setup was killed, while it built the copy.
        The copy goes.
      - swapping: power went between the two renames. With no runtime, the
        old one Setup recorded is renamed back, and the probed copy is ready.
      - ready: the probed copy waits for Setup's next run to swap it in.
      Then each old runtime nothing uses any more goes (Remove-OldRuntime).
    #>
    param([Parameter(Mandatory)][string]$App)
    $App = [IO.Path]::GetFullPath($App).TrimEnd('\')
    $runtime = Join-Path $App 'runtime'
    $record = Read-StagingRecord $App
    if ($record) {
        if ($record.staging -notmatch $script:StagingPattern) {
            Write-Warning "$(Join-Path $App $script:StagingRecordName) names no staging folder; dropping it"
            Remove-StagingRecord $App
            $record = $null
        }
    }
    if ($record) {
        $staged = Join-Path $App $record.staging
        if ($record.state -eq 'swapping') {
            if (-not (Test-Path -LiteralPath $runtime)) {
                if ($record.old -notmatch $script:OldRuntimePattern -or -not (Test-Path -LiteralPath (Join-Path $App $record.old))) {
                    throw "$App has no runtime, and the one Setup renamed aside ($($record.old)) is gone too"
                }
                Rename-Item -LiteralPath (Join-Path $App $record.old) 'runtime' -ErrorAction Stop
                Write-Host "==> Restored $runtime from $($record.old), where an interrupted update left it"
            }
            if (Test-Path -LiteralPath $staged) {
                $record.state = 'ready'
                $record.Remove('old')
                Write-StagingRecord $App $record
            } else {
                Remove-StagingRecord $App
            }
        } elseif ($record.state -eq 'ready') {
            if (-not (Test-Path -LiteralPath $staged)) { Remove-StagingRecord $App }
        } else {
            Remove-StagingFolder -App $App -Name $record.staging
            Remove-StagingRecord $App
            Write-Host "==> Removed $($record.staging), which an interrupted Setup left"
        }
    }
    Remove-OldRuntime $App
}

# ---------------------------------------------------------------------------
# GPU detection: which PyTorch build, if any, runs BiRefNet on this PC
# ---------------------------------------------------------------------------
# PCI vendor ids, as PCI-SIG assigns them (pci.ids lists the same values).
$script:PciVendorAmd = 0x1002
$script:PciVendorNvidia = 0x10DE
$script:PciVendorIntel = 0x8086
# The Microsoft Basic Render Driver (WARP, a software renderer) as DXGI names
# it: vendor 0x1414, device 0x8C, from Microsoft's WARP documentation. A VM
# can list it without DXGI_ADAPTER_FLAG_SOFTWARE, so it is matched by id too.
$script:WarpVendor = 0x1414
$script:WarpDevice = 0x008C

# PCI device id -> gfx target, for the discrete AMD GPUs that TheRock lists as
# release-ready on Windows (SUPPORTED_GPUS.md). Device ids and chip names are
# from the PCI ID database (pci-ids.ucw.cz). APUs are left out: they share
# system memory with the CPU, and Enable-PyTorch.ps1 -GfxArch can name one.
$script:AmdChips = @(
    @{ Gfx = 'gfx1010'; Ids = '7310', '7312', '7319', '731B', '731F' }    # Navi 10: RX 5600 XT/5700 (XT), Pro W5700
    @{ Gfx = 'gfx1011'; Ids = '7360', '7362' }                            # Navi 12: Pro 5600M, V520
    @{ Gfx = 'gfx1012'; Ids = '7340', '7341', '7347', '734F' }            # Navi 14: RX 5500, Pro W5500/W5300M
    @{ Gfx = 'gfx1030'; Ids = '73A1', '73A2', '73A3', '73A5', '73AB', '73AE', '73AF', '73BF' }  # Navi 21: RX 6800/6900/6950 XT, Pro W6800
    @{ Gfx = 'gfx1031'; Ids = '73C3', '73DF' }                            # Navi 22: RX 6700/6700 XT/6750 XT
    @{ Gfx = 'gfx1032'; Ids = '73E0', '73E1', '73E3', '73EF', '73FF' }    # Navi 23: RX 6600/6600 XT/6650 XT, Pro W6600
    @{ Gfx = 'gfx1034'; Ids = '7421', '7422', '7423', '7424', '743F' }    # Navi 24: RX 6300/6400/6500 XT, Pro W6400
    @{ Gfx = 'gfx1100'; Ids = '7448', '7449', '744A', '744B', '744C', '745E' }  # Navi 31: RX 7900 GRE/XT/XTX, Pro W7800/W7900
    @{ Gfx = 'gfx1101'; Ids = '7460', '7461', '7470', '747E' }            # Navi 32: RX 7700 XT/7800 XT, Pro W7700
    @{ Gfx = 'gfx1102'; Ids = '73F0', '7480', '7483', '7489', '7499', '749F' }  # Navi 33: RX 7400-7600 XT, Pro W7500/W7600
    @{ Gfx = 'gfx1200'; Ids = '7590' }                                    # Navi 44: RX 9060 XT
    @{ Gfx = 'gfx1201'; Ids = '7550', '7551' }                            # Navi 48: RX 9070 (XT), AI PRO R9700
)

# PyTorch 2.15's CUDA 13.2 wheels carry kernels for compute capability 7.5
# (Turing, RTX 20 and GTX 16) up to 12.0 (Blackwell, RTX 50); RTX 40 runs the
# 8.6 ones. CUDA 13 needs driver branch R580 or later. Both from PyTorch's
# RELEASE.md and NVIDIA's CUDA 13 release notes.
$script:CudaMinCapability = [version]'7.5'
$script:CudaMinDriver = 580

function Get-GpuAdapter {
    <#
    .SYNOPSIS
      Every display adapter DXGI lists, as winvram.py sees them: Index,
      Name, VendorId, DeviceId, DedicatedVideoMemory, Software.
    #>
    if (-not ('BgBeGone.Dxgi' -as [type])) {
        Add-Type -Path (Join-Path $PSScriptRoot 'DxgiAdapters.cs') -ErrorAction Stop
    }
    @([BgBeGone.Dxgi]::List())
}

function Select-MainAdapter {
    <#
    .SYNOPSIS
      The adapter the app runs on: the hardware one with the most dedicated
      memory, the first of equals. The same rule as winvram.main_adapter().
      A software renderer is no GPU, flagged as one or not.
    #>
    param([object[]]$Adapters = @())
    $best = $null
    foreach ($a in $Adapters) {
        if ($a.Software) { continue }
        if ([uint32]$a.VendorId -eq $script:WarpVendor -and [uint32]$a.DeviceId -eq $script:WarpDevice) { continue }
        if (-not $best -or [uint64]$a.DedicatedVideoMemory -gt [uint64]$best.DedicatedVideoMemory) { $best = $a }
    }
    $best
}

function Get-NvidiaGpuInfo {
    <#
    .SYNOPSIS
      What the NVIDIA driver says of each GPU: DeviceId, Name, Capability
      ([version]) and Driver (major branch). None without nvidia-smi.

    .DESCRIPTION
      nvidia-smi ships with every NVIDIA driver. Its pci.device_id is the
      device id in the high 16 bits and the vendor id in the low ones.
    #>
    $smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $smi) { return @() }
    # Output is data here, so not Invoke-NativeShown: a scope of its own instead.
    $rows = & { $ErrorActionPreference = 'Continue'
                & $smi.Source --query-gpu=pci.device_id,name,compute_cap,driver_version --format=csv,noheader 2>$null }
    if ($LASTEXITCODE -ne 0) { return @() }
    ConvertFrom-NvidiaSmi $rows
}

function ConvertFrom-NvidiaSmi {
    <# Parse nvidia-smi's csv rows (pci.device_id, name, compute_cap, driver_version). #>
    param([string[]]$Rows = @())
    foreach ($row in $Rows) {
        $cells = @($row -split ',' | ForEach-Object { $_.Trim() })
        if ($cells.Count -ne 4 -or $cells[0] -notmatch '^0x([0-9A-Fa-f]{4})[0-9A-Fa-f]{4}$') { continue }
        $cap = $null
        if (-not [version]::TryParse($cells[2], [ref]$cap)) { continue }
        [pscustomobject]@{
            DeviceId   = [Convert]::ToUInt32($Matches[1], 16)
            Name       = $cells[1]
            Capability = $cap
            Driver     = [int]($cells[3] -replace '\..*$', '')
        }
    }
}

function Read-LockHeader {
    <#
    .SYNOPSIS
      What lock-torch.ps1 records at the top of a PyTorch lock: IndexUrl,
      DownloadBytes, Torch (the torch version it pins).
    #>
    param([Parameter(Mandatory)][string]$Lock)
    $header = @{ IndexUrl = $null; DownloadBytes = [long]0; Torch = $null }
    foreach ($line in Get-Content -LiteralPath $Lock -ErrorAction Stop) {
        if ($line -match '^# Index-Url: (\S+)$') { $header.IndexUrl = $Matches[1] }
        elseif ($line -match '^# Download-Bytes: (\d+)$') { $header.DownloadBytes = [long]$Matches[1] }
        elseif ($line -match '^torch==(\S+)') { $header.Torch = $Matches[1] }
    }
    [pscustomobject]$header
}

function Get-PyTorchBuild {
    <#
    .SYNOPSIS
      Which PyTorch build runs BiRefNet on $Adapter, decided from what the
      adapter and its driver report. Pure: the caller does the looking.

    .DESCRIPTION
      - AMD: the gfx target from $script:AmdChips, with a
        windows-torch-rocm-<gfx>.txt lock in $LockDir (TheRock's wheels).
      - NVIDIA: compute capability 7.5 or newer and driver R580 or later,
        from $NvidiaInfo (Get-NvidiaGpuInfo), with windows-torch-cuda.txt.
      - Intel, anything else, or no adapter: none. PyTorch's Intel build
        runs on "xpu" devices, and the PyTorch engine only drives "cuda" ones.

      -GfxArch names the AMD target instead of the table.

    .OUTPUTS
      Status (Supported when bg-be-gone has a PyTorch build for the GPU,
      else Unsupported), Vendor (amd, nvidia, intel, other or none), Name,
      Gfx, Cuda, Lock, IndexUrl, DownloadBytes and Reason (why not, when not).
    #>
    param(
        $Adapter,
        [Parameter(Mandatory)][string]$LockDir,
        [object[]]$NvidiaInfo = @(),
        [string]$GfxArch
    )
    $build = [pscustomobject]@{
        Status = 'Unsupported'; Vendor = 'none'; Name = $null; Gfx = $null; Cuda = $null
        Lock = $null; IndexUrl = $null; DownloadBytes = [long]0; Reason = $null
    }
    if ($GfxArch) {
        $build.Vendor = 'amd'; $build.Gfx = $GfxArch
        $build.Name = if ($Adapter) { $Adapter.Name } else { "AMD $GfxArch" }
    } elseif (-not $Adapter) {
        $build.Reason = 'no GPU was found'
        return $build
    } else {
        $build.Name = $Adapter.Name
        $device = '{0:X4}' -f [uint32]$Adapter.DeviceId
        switch ([uint32]$Adapter.VendorId) {
            $script:PciVendorAmd {
                $build.Vendor = 'amd'
                $chip = $script:AmdChips | Where-Object { $_.Ids -contains $device } | Select-Object -First 1
                if (-not $chip) {
                    $build.Reason = "bg-be-gone offers AMD's PyTorch on Radeon RX 5000 to 9000 cards, and this GPU (device $device) isn't one"
                    return $build
                }
                $build.Gfx = $chip.Gfx
            }
            $script:PciVendorNvidia {
                $build.Vendor = 'nvidia'
                $smi = @($NvidiaInfo | Where-Object { $_.DeviceId -eq [uint32]$Adapter.DeviceId }) | Select-Object -First 1
                if (-not $smi) {
                    $build.Reason = "the NVIDIA driver's nvidia-smi didn't report this GPU"
                    return $build
                }
                if ($smi.Capability -lt $script:CudaMinCapability) {
                    $build.Reason = "PyTorch's CUDA build needs an RTX 20 series or newer (compute capability $($script:CudaMinCapability)); this GPU is $($smi.Capability)"
                    return $build
                }
                if ($smi.Driver -lt $script:CudaMinDriver) {
                    $build.Reason = "PyTorch's CUDA build needs NVIDIA driver $($script:CudaMinDriver) or later; this one is $($smi.Driver). Update the driver, then install again"
                    return $build
                }
            }
            $script:PciVendorIntel {
                $build.Vendor = 'intel'
                $build.Reason = "bg-be-gone's PyTorch engine doesn't run on Intel GPUs yet"
                return $build
            }
            default {
                $build.Vendor = 'other'
                $build.Reason = 'bg-be-gone has no PyTorch build for this GPU'
                return $build
            }
        }
    }

    $lockName = Get-TorchLockName -Vendor $build.Vendor -Gfx $build.Gfx
    # Full, since pip and uv get it: programs don't share PowerShell's location.
    $lock = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath((Join-Path $LockDir $lockName))
    if (-not (Test-Path -LiteralPath $lock -PathType Leaf)) {
        $build.Reason = "bg-be-gone has no PyTorch build for $(if ($build.Gfx) { $build.Gfx } else { 'it' }) yet"
        return $build
    }
    $header = Read-LockHeader $lock
    if (-not $header.IndexUrl) { throw "$lock names no Index-Url; regenerate it with packaging\lock-torch.ps1" }
    $build.Lock = $lock
    $build.IndexUrl = $header.IndexUrl
    $build.DownloadBytes = $header.DownloadBytes
    # The CUDA version is in torch's local version, e.g. 2.15.0+cu132 -> 13.2.
    if ($build.Vendor -eq 'nvidia' -and $header.Torch -match '\+cu(\d+)(\d)$') { $build.Cuda = "$($Matches[1]).$($Matches[2])" }
    $build.Status = 'Supported'
    $build
}

function Find-PyTorchBuild {
    <#
    .SYNOPSIS
      Get-PyTorchBuild for this PC's main adapter (Select-MainAdapter).
    #>
    param([Parameter(Mandatory)][string]$LockDir, [string]$GfxArch)
    $adapter = Select-MainAdapter (Get-GpuAdapter)
    $nvidia = if ($adapter -and [uint32]$adapter.VendorId -eq $script:PciVendorNvidia) { @(Get-NvidiaGpuInfo) } else { @() }
    Get-PyTorchBuild -Adapter $adapter -LockDir $LockDir -NvidiaInfo $nvidia -GfxArch $GfxArch
}

function Format-DownloadSize {
    <# "about 1.2 GB" for a byte count, as the prompts word it. #>
    param([long]$Bytes)
    if ($Bytes -le 0) { return 'a few GB' }
    'about {0:N1} GB' -f ($Bytes / 1GB)
}

# ---------------------------------------------------------------------------
# Launcher and icon
# ---------------------------------------------------------------------------
function Get-LaunchCommand {
    <#
    .SYNOPSIS
      The program and arguments that start bg-be-gone: the one place that
      decides how it is launched.

    .DESCRIPTION
      MSYS2's windowless pythonw.exe runs src\bgbg\plat\winlaunch.py, which
      tells the app where its worker is and runs it in the same process.

      The shell expands %VAR% in a shortcut's arguments, so -Mode Module
      passes no path at all: `-m bg_be_gone_launch`, a module in the
      interpreter's own site-packages that holds the paths (see
      Install-LaunchModule). -Mode Paths names them on the command line, for
      an MSYS2 that isn't bg-be-gone's to write into; a path holding a '%'
      then can't be launched from a shortcut.

    .OUTPUTS
      @{ Program = <pythonw.exe>; Arguments = <string[]> }
    #>
    param(
        [Parameter(Mandatory)][string]$GtkRoot,
        [Parameter(Mandatory)][ValidateSet('Module', 'Paths')][string]$Mode,
        [string]$AppDir,
        [string]$Install
    )
    if ($Mode -eq 'Module') {
        $arguments = @('-m', 'bg_be_gone_launch')
    } else {
        $arguments = @(Join-Path $AppDir 'plat\winlaunch.py')
        if ($Install) { $arguments += "--install=$Install" }
    }
    @{ Program = (Join-Path $GtkRoot 'bin\pythonw.exe'); Arguments = $arguments }
}

function Install-LaunchModule {
    <#
    .SYNOPSIS
      Put bg_be_gone_launch.py in the frontend interpreter's site-packages.

    .DESCRIPTION
      Without -AppDir it is the release bundle's copy, which finds the app
      from its own location. A source install passes its checkout's src\bgbg
      and its install folder, written into the file as Python strings.

    .OUTPUTS
      The file written.
    #>
    param(
        [Parameter(Mandatory)][string]$GtkRoot,
        [string]$AppDir,
        [string]$Install
    )
    $site = Get-ChildItem -LiteralPath (Join-Path $GtkRoot 'lib') -Directory -Filter 'python3.*' |
        ForEach-Object { Join-Path $_.FullName 'site-packages' } |
        Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if (-not $site) { throw "No python3.x\site-packages under $GtkRoot\lib" }
    $text = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'bg_be_gone_launch.py') -Raw
    # r"..." holds any Windows path: none ends in a backslash or holds a quote.
    if ($AppDir) { $text = $text.Replace('APP_DIR = None   # @APP_DIR@', "APP_DIR = r`"$AppDir`"") }
    if ($Install) { $text = $text.Replace('INSTALL = None   # @INSTALL@', "INSTALL = r`"$Install`"") }
    $path = Join-Path $site 'bg_be_gone_launch.py'
    Write-Utf8File $path $text
    # Compiled now, so its .pyc is part of the tree's inventory instead of a
    # file the first start leaves behind.
    Invoke-NativeShown (Join-Path $GtkRoot 'bin\python.exe') @('-I', '-m', 'py_compile', $path)
    if ($LASTEXITCODE -ne 0) { throw "Compiling $path failed" }
    $path
}

function ConvertTo-CommandLine {
    <# Quote arguments for CreateProcess: each in quotes, a trailing backslash doubled. #>
    param([string[]]$Arguments)
    ($Arguments | ForEach-Object { '"' + ($_ -replace '(\\+)$', '$1$1') + '"' }) -join ' '
}

function New-AppShortcut {
    <#
    .SYNOPSIS
      A shortcut at $Path that runs the launch command, with the app's icon.

    .DESCRIPTION
      No working folder: the shell expands %VAR% in it too, and the app needs
      none. The icon is shown as stored, without expansion (ShellLink.cs).

      The shortcut's folder is made if missing: a fresh profile has no Start
      Menu\Programs yet. A failure throws, so an install that can't write its
      shortcut stops instead of reporting success.
    #>
    param(
        [Parameter(Mandatory)][string]$Path,
        [Parameter(Mandatory)][hashtable]$Command,
        [Parameter(Mandatory)][string]$Icon
    )
    Import-ShellLink
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Path) -ErrorAction Stop | Out-Null
    try {
        [BgBeGone.ShellLink]::Save($Path, $Command.Program, (ConvertTo-CommandLine $Command.Arguments),
            '', $Icon, 'Local image background remover and object segmenter')
    } catch {
        throw "Could not write the shortcut $($Path): $($_.Exception.Message)"
    }
}

function Read-AppShortcut {
    <# A shortcut's target and arguments as stored: @{ Target; Arguments }. #>
    param([Parameter(Mandatory)][string]$Path)
    Import-ShellLink
    $target, $arguments = [BgBeGone.ShellLink]::Read($Path)
    @{ Target = $target; Arguments = $arguments }
}

function Import-ShellLink {
    <# Compile ShellLink.cs once per session (see its header for why not WScript.Shell). #>
    if (-not ('BgBeGone.ShellLink' -as [type])) {
        Add-Type -Path (Join-Path $PSScriptRoot 'ShellLink.cs') -ErrorAction Stop
    }
}

function New-AppIcon {
    <#
    .SYNOPSIS
      Wrap the app's 512 px PNG in an .ico container for shortcuts and Setup.

    .DESCRIPTION
      Windows Vista and later read PNG-compressed icon entries, so the .ico is
      one ICONDIR header, one entry and the PNG bytes unchanged.
    #>
    param([Parameter(Mandatory)][string]$Png, [Parameter(Mandatory)][string]$Ico)
    $bytes = [IO.File]::ReadAllBytes($Png)
    $ms = New-Object IO.MemoryStream
    $bw = New-Object IO.BinaryWriter($ms)
    # ICONDIR: reserved 0, type 1 (icon), 1 image.
    foreach ($v in @([UInt16]0, [UInt16]1, [UInt16]1)) { $bw.Write($v) }
    # ICONDIRENTRY: width and height 0 mean 256 or more; no palette; reserved.
    $bw.Write([Byte]0); $bw.Write([Byte]0); $bw.Write([Byte]0); $bw.Write([Byte]0)
    $bw.Write([UInt16]1); $bw.Write([UInt16]32)                   # planes, bits per pixel
    $bw.Write([UInt32]$bytes.Length); $bw.Write([UInt32]22)       # image size, offset (6 + 16)
    $bw.Write($bytes); $bw.Flush()
    [IO.File]::WriteAllBytes($Ico, $ms.ToArray())
    $bw.Dispose(); $ms.Dispose()
}

function Set-UpdatedFrom {
    <#
    .SYNOPSIS
      Record in a staged runtime's versions.json the version it replaces.

    .DESCRIPTION
      The app's "What's new" dialog covers every version after this one
      (src\bgbg\whatsnew.py). It's the installed runtime's 'app'. Nothing is
      written for a fresh install, or an installed runtime that names no version.

      The file is written anew, never through its old name: a hard link would
      carry the write into the installed runtime's copy.
    #>
    param([Parameter(Mandatory)][string]$Staged, [Parameter(Mandatory)][string]$Installed)
    $old = Join-Path $Installed 'versions.json'
    if (-not (Test-Path -LiteralPath $old)) { return }
    try {
        $from = ([IO.File]::ReadAllText($old) | ConvertFrom-Json).app
    } catch {
        Write-Warning "Can't read the installed version from ${old}: $_"
        return
    }
    if (-not $from) { return }
    $new = Join-Path $Staged 'versions.json'
    $record = [IO.File]::ReadAllText($new) | ConvertFrom-Json
    $record | Add-Member -NotePropertyName 'updated_from' -NotePropertyValue "$from" -Force
    $text = $record | ConvertTo-Json -Depth 10
    Remove-Item -LiteralPath $new
    Write-Utf8File $new $text
}

Export-ModuleMember -Function Write-Utf8File, Invoke-NativeShown, New-UniqueName, New-PrivateTempDir,
    Test-ReparsePoint, Assert-NoReparseBelow, Get-TreeFiles, Write-Inventory, Test-Inventory,
    Read-Inventory, Update-Inventory, Test-LegacyInstall,
    Remove-Inventory, Assert-InstallIdle, Wait-InstallExit, Get-InventoryProcess, Get-FolderHolder, Format-FolderHolder, Write-LegacyInventory, Get-OwnedDataFile, Remove-OwnedData, Register-DataUser, Unregister-DataUser, Test-InstallAt, Get-OtherDataUser,
    Get-WorkerPython, New-WorkerPython,
    Install-LockedPackage, New-WorkerStartInfo, Invoke-WorkerPython, Test-Worker,
    ConvertTo-WorkerProfile, Write-WorkerRecord, Write-PyTorchFailure, Update-PyTorchFailurePath, Complete-Worker, Copy-InventoriedTree, Switch-OwnedFolder,
    New-FileLink, Get-FileLinkCount, Get-FileSha256, Get-PartName, Write-PartsManifest, Read-PartsManifest,
    Test-PartMatch, New-PartLink, Get-NumbaCacheFile, Get-TorchLockName, Get-WorkerTorchLock, Get-RuntimeIdentity,
    Read-StagingRecord, Write-StagingRecord, Remove-StagingRecord, Enter-StagingLock, Remove-StagingFolder,
    Test-FolderInUse, Remove-OldRuntime, Invoke-StagingRecovery,
    Get-GpuAdapter, Select-MainAdapter, Get-NvidiaGpuInfo, ConvertFrom-NvidiaSmi, Read-LockHeader,
    Get-PyTorchBuild, Find-PyTorchBuild, Format-DownloadSize,
    Get-LaunchCommand, Install-LaunchModule,
    ConvertTo-CommandLine,
    New-AppShortcut, Read-AppShortcut, New-AppIcon,
    Set-UpdatedFrom
