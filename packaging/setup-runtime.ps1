<#
.SYNOPSIS
  Setup's half of installing and removing bg-be-gone's runtime folder.

.DESCRIPTION
  Setup (bgbegone.iss) builds each release in a new folder beside the
  installed one, runtime.new-<8 hex>, and runs this for each step:

  - Prepare, from {tmp} before anything is extracted: finish what an
    interrupted Setup left (Invoke-StagingRecovery), then record the staging
    folder in {app}\setup-staging.txt and hard-link into it every installed
    part that matches the new release's parts.json. Setup extracts only the
    parts that weren't linked. A copy an earlier run probed, built from this
    same install for this same update, is reused whole instead. If reusing
    fails (a bad parts.json, a part it can't read), every part is extracted.
  - Install, from the staging folder's tools\: probe the new runtime (the
    worker answers, and the frontend's Python loads GTK and libadwaita),
    with the PyTorch worker Setup staged in it if any, then swap it in for
    {app}\runtime. If bg-be-gone is open, or another program holds a file in
    either folder for longer than the swap tries again, the probed copy
    stays, ready, and the next Setup only swaps it in (exit 2). Its reason
    names what holds the folder. If the probe fails, the copy goes and the
    old runtime stays (exit 1).
  - Swap, which the launcher runs at start, before it holds the runtime,
    from the installed runtime's tools\: the same swap, for a ready copy
    built from this install (its source) that holds the release Setup
    staged it for (its target's app). Exit 0 when it went in, 2 when it is
    still refused, 3 when there is nothing to swap or Setup runs.
  - Cleanup, which the app runs at start: Prepare's first step, inside the
    staging lock, and nothing else. Quietly nothing while Setup runs.
  - Uninstall: remove {app}\runtime by its inventory, and any folder a
    failed run left beside it. Files bg-be-gone didn't write stay.

  Prepare and Install run inside the staging lock Setup itself holds;
  Swap, Cleanup and Uninstall take it.

.PARAMETER Action
  Prepare, Install, Swap, Cleanup or Uninstall.

.PARAMETER App
  Setup's {app} folder.

.PARAMETER Staged
  Prepare, Install and Swap: the staging folder, runtime.new-<8 hex> in {app}.

.PARAMETER LauncherPid
  Swap: the launcher's own process. It runs from the runtime, so it isn't
  another bg-be-gone the swap must wait for.

.PARAMETER Manifest
  Prepare: the new release's parts.json.

.PARAMETER PyTorchLock
  Prepare: the PyTorch lock the user's GPU wants, when Setup's PyTorch task
  is ticked (e.g. windows-torch-rocm-gfx1031.txt). Without it, PyTorch isn't
  wanted, and an installed one isn't kept.

.PARAMETER ResultFile
  Prepare: where to write what Setup does next, one key=value a line:
  staging=<folder name>, mode=stage|swap, linked=<part> for each part
  linked, pytorch=kept|stage|none.

.PARAMETER PyTorch
  Install: a PyTorch worker Setup staged inside the copy (Enable-PyTorch.ps1
  -Stage <copy>\worker.new-<8 hex>), to put in place of its DirectML one.

.PARAMETER InstallMode
  An app update leaves a blocked swap to the next start without enumerating
  the whole installation for an interactive diagnostic.

.PARAMETER LogFile
  Where to keep what this run prints, for Setup's log.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('Prepare', 'Install', 'Swap', 'Cleanup', 'Uninstall')][string]$Action,
    [Parameter(Mandatory)][string]$App,
    [string]$Staged,
    [int]$LauncherPid,
    [string]$Manifest,
    [string]$PyTorchLock,
    [string]$ResultFile,
    [string]$PyTorch,
    [ValidateSet('Setup', 'AppUpdate')][string]$InstallMode = 'Setup',
    [string]$LogFile
)

$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'BgBeGone.Windows.psm1') -Force

$App = [IO.Path]::GetFullPath($App).TrimEnd('\')
$Runtime = Join-Path $App 'runtime'
# Models and settings, shared with every other install of this user.
$DataDir = Join-Path $env:LOCALAPPDATA 'bg-be-gone'
# Python that imports what the frontend needs at start-up, nothing more.
$FrontendProbe = "import gi; gi.require_version('Gtk', '4.0'); gi.require_version('Adw', '1'); from gi.repository import Gtk, Adw"

# The worker's own records: a kept PyTorch's worker brings them along, copied.
$WorkerRecords = @('profile.json', 'versions.json', 'bg-be-gone-files.txt')

# Install's and Swap's outcomes, as their exit code tells Setup and the launcher.
$Installed = 'Installed'
$Waiting = 'Waiting'
$Nothing = 'Nothing'
$ExitWaiting = 2
$ExitNothing = 3

# How long the swap tries again while another program holds a file in the
# folders it renames: an antivirus scan or the search indexer lets go in
# moments. Setup can wait; the launcher's start shouldn't.
$SetupRetrySeconds = 10
$LaunchRetrySeconds = 2
$FirstRetryMs = 250
$LongestRetryMs = 2000

function Resolve-StagedFolder {
    <# -Staged, checked: a folder right in {app} named runtime.new-<8 hex>. #>
    if (-not $Staged) { throw "-Staged is required for $Action" }
    $full = [IO.Path]::GetFullPath($Staged).TrimEnd('\')
    if ([IO.Path]::GetDirectoryName($full) -ne $App -or (Split-Path -Leaf $full) -notmatch '^runtime\.new-[0-9a-f]{8}$') {
        throw "$full isn't a staging folder in $App"
    }
    $full
}

function Get-UpdateTarget {
    <# The update a staged copy builds, in words a ready copy is compared by: the release, its parts and the PyTorch wanted. #>
    param([Parameter(Mandatory)][string]$ManifestPath, $Parts)
    $sha = [Security.Cryptography.SHA256]::Create()
    try { $digest = Get-FileSha256 $ManifestPath $sha } finally { $sha.Dispose() }
    $torch = if ($PyTorchLock) { $PyTorchLock } else { 'none' }
    "app=$($Parts['app']);variant=$($Parts['variant']);parts=$digest;pytorch=$torch"
}

function Test-Linkable {
    <# Whether {app}'s drive makes hard links (FAT32 and exFAT don't): one link from the runtime into $Dest, then gone. #>
    param([Parameter(Mandatory)][string]$Dest)
    $probe = Join-Path $Dest 'bg-be-gone-link-probe.tmp'
    try {
        New-FileLink -Link $probe -Target (Join-Path $Runtime 'bg-be-gone-files.txt')
        [IO.File]::Delete($probe)
        return $true
    } catch {
        Write-Host "==> No part is reused: $_"
        return $false
    }
}

function Invoke-PartLink {
    <#
    .SYNOPSIS
      Link every installed part that matches the new manifest into $Dest.

    .OUTPUTS
      @{ Linked = <part names>; PyTorch = kept|stage|none }
    #>
    param([Parameter(Mandatory)][string]$Dest, [Parameter(Mandatory)]$Parts)
    $linked = New-Object System.Collections.Generic.List[string]
    $torch = if ($PyTorchLock) { 'stage' } else { 'none' }
    $usable = (Test-Inventory $Runtime) -and -not (Test-ReparsePoint $Runtime) -and (Test-Linkable $Dest)
    foreach ($name in 'gtk', 'worker', 'app', 'tools') {
        if (-not $usable) { break }
        $part = $Parts['parts'][$name]
        $clock = [Diagnostics.Stopwatch]::StartNew()
        try {
            $check = Test-PartMatch -Runtime $Runtime -Part $part
        } catch {
            # A file it can't read, or a junction inside: extracted, as any part that doesn't match.
            $check = @{ Matches = $false; Reason = "it can't be checked: $_" }
        }
        if (-not $check.Matches) {
            Write-Host ("==> {0}: extracted, {1} ({2:N1} s)" -f $name, $check.Reason, $clock.Elapsed.TotalSeconds)
            continue
        }
        $files = @($part['files'].Keys)
        $keepTorch = $false
        if ($name -eq 'worker') {
            $worker = Join-Path $Runtime 'worker'
            # PyTorch stays when the lock it came from is the one wanted, by name and bytes (C4).
            $installedLock = Get-WorkerTorchLock $worker
            if ($PyTorchLock -and $installedLock -eq $PyTorchLock) {
                $mine = Join-Path $Runtime "tools\locks\$installedLock"
                $theirs = $Parts['parts']['tools']['files']["tools\locks\$PyTorchLock"]
                $sha = [Security.Cryptography.SHA256]::Create()
                try { $keepTorch = (Test-Path -LiteralPath $mine) -and (Get-FileSha256 $mine $sha) -eq $theirs } finally { $sha.Dispose() }
            }
            if ($keepTorch) {
                # The installed worker whole: the release's files, and those PyTorch added. Its
                # inventory can list files that aren't there (a release's lists 372), so only
                # those that are. Its records are copied below.
                $listed = [Collections.Generic.HashSet[string]]::new([string[]]$files, [StringComparer]::OrdinalIgnoreCase)
                $added = @(Read-Inventory $worker | Where-Object { -not $_.EndsWith('\') -and $_ -notin $WorkerRecords } |
                    ForEach-Object { "worker\$_" } |
                    Where-Object { -not $listed.Contains($_) -and [IO.File]::Exists([IO.Path]::Combine($Runtime, $_)) })
                $files = @($files) + $added
            }
            # A worker inventoried after it ran (Enable-PyTorch.ps1's) lists some of numba's cache already.
            $files = @(@($files) + @(Get-NumbaCacheFile $worker | ForEach-Object { "worker\$_" }) | Sort-Object -Unique)
        }
        try {
            New-PartLink -From $Runtime -To $Dest -Files $files -Folders @($part['folders'])
        } catch {
            Write-Host "==> $($name): extracted, linking failed: $_"
            continue
        }
        if ($keepTorch) {
            foreach ($rel in $WorkerRecords) { Copy-Item -LiteralPath (Join-Path $worker $rel) (Join-Path $Dest "worker\$rel") -ErrorAction Stop }
            $torch = 'kept'
        }
        $linked.Add($name)
        Write-Host ("==> {0}: reused, {1} files linked ({2:N1} s)" -f $name, $files.Count, $clock.Elapsed.TotalSeconds)
    }
    @{ Linked = $linked; PyTorch = $torch }
}

function Invoke-Prepare {
    $dest = Resolve-StagedFolder
    if (-not $Manifest -or -not $ResultFile) { throw '-Manifest and -ResultFile are required for Prepare' }
    # Its failure stops Setup: going on could leave an interrupted swap half done.
    Invoke-StagingRecovery $App
    try {
        $lines = Invoke-PartReuse $dest
    } catch {
        # Reusing parts only saves time: a failure falls back to extracting
        # every part, which needs nothing from the installed runtime.
        Write-Host "==> Every part is extracted, since reusing the installed ones failed: $_"
        $lines = Initialize-WholeStaging $dest
    }
    Write-Utf8File $ResultFile (($lines -join "`r`n") + "`r`n")
}

function Initialize-WholeStaging {
    <#
    .SYNOPSIS
      The staging folder for a release extracted whole: empty, and recorded.
      Returns Prepare's result lines.

    .DESCRIPTION
      A failure here stops Setup: [Files] must not extract over a link, which
      would write into the installed runtime, nor into a folder no record
      names, which nothing would clean up.
    #>
    param([Parameter(Mandatory)][string]$Dest)
    $name = Split-Path -Leaf $Dest
    $record = Read-StagingRecord $App
    # With reuse failed, a copy an earlier run left ready can't be checked against this update.
    if ($record -and $record.staging -ne $name) { Remove-StagingFolder -App $App -Name $record.staging }
    # Whatever the failed reuse linked.
    Remove-StagingFolder -App $App -Name $name
    # No source or target: a later run never takes this copy for one it can reuse.
    Write-StagingRecord $App ([ordered]@{ staging = $name; state = 'staging'; source = ''; target = '' })
    New-Item -ItemType Directory -Force $Dest -ErrorAction Stop | Out-Null
    $torch = if ($PyTorchLock) { 'stage' } else { 'none' }
    @("staging=$name", 'mode=stage', "pytorch=$torch")
}

function Invoke-PartReuse {
    <#
    .SYNOPSIS
      Record the staging folder and link into it each installed part the new
      release didn't change, or find a ready copy for this update. Returns
      Prepare's result lines.
    #>
    param([Parameter(Mandatory)][string]$Dest)
    $parts = Read-PartsManifest $Manifest
    $source = Get-RuntimeIdentity $Runtime
    $target = Get-UpdateTarget -ManifestPath $Manifest -Parts $parts

    # A copy an earlier run probed but couldn't swap in (bg-be-gone was open):
    # reused whole if it's from this install and for this update, else rebuilt.
    $record = Read-StagingRecord $App
    if ($record -and $record.state -eq 'ready') {
        if ($record.source -eq $source -and $record.target -eq $target) {
            Write-Host "==> $($record.staging) is ready for this update; it only needs swapping in"
            return @("staging=$($record.staging)", 'mode=swap')
        }
        Write-Host "==> Discarding $($record.staging): it was built from another install, or for another update"
        Remove-StagingFolder -App $App -Name $record.staging
        Remove-StagingRecord $App
    }

    $name = Split-Path -Leaf $Dest
    Write-StagingRecord $App ([ordered]@{ staging = $name; state = 'staging'; source = $source; target = $target })
    New-Item -ItemType Directory -Force $Dest -ErrorAction Stop | Out-Null
    $plan = Invoke-PartLink -Dest $Dest -Parts $parts
    @("staging=$name", 'mode=stage', "pytorch=$($plan.PyTorch)") +
        @($plan.Linked | ForEach-Object { "linked=$_" })
}

function Test-Runtime {
    param([string]$Root)
    $ready = Test-Worker -WorkerDir (Join-Path $Root 'worker') -AppDir (Join-Path $Root 'app\src\bgbg')
    Write-Host "Worker ready: $($ready.providers -join ', ')"
    Invoke-NativeShown (Join-Path $Root 'bin\python.exe') @('-I', '-c', $FrontendProbe)
    if ($LASTEXITCODE -ne 0) { throw "The frontend's Python can't load GTK and libadwaita ($LASTEXITCODE)" }
}

function Test-StagedRuntime {
    <#
    .SYNOPSIS
      Probe the copy, with the PyTorch worker Setup staged in it if any.

    .DESCRIPTION
      The DirectML worker moves aside and the PyTorch one takes its name.
      If that or the probe fails, the DirectML worker goes back, the failure
      is recorded in its profile (the next launch says so), and the copy is
      probed again with it: the update goes ahead without PyTorch (C11).
    #>
    param([Parameter(Mandatory)][string]$Dest)
    $worker = Join-Path $Dest 'worker'
    $aside = $null
    if ($PyTorch) {
        $torch = [IO.Path]::GetFullPath($PyTorch).TrimEnd('\')
        if ([IO.Path]::GetDirectoryName($torch) -ne $Dest -or (Split-Path -Leaf $torch) -notlike 'worker.new-*') {
            throw "$torch isn't a PyTorch worker staged in $Dest"
        }
        $aside = New-UniqueName $worker '.old'
        Rename-Item -LiteralPath $worker (Split-Path -Leaf $aside) -ErrorAction Stop
        try {
            Rename-Item -LiteralPath $torch 'worker' -ErrorAction Stop
            Test-Runtime $Dest
        } catch {
            $why = "$_"
            Write-Host "==> The update goes ahead without PyTorch: $why"
            if (Test-Path -LiteralPath $worker) { Rename-Item -LiteralPath $worker (Split-Path -Leaf $torch) -ErrorAction Stop }
            Rename-Item -LiteralPath $aside 'worker' -ErrorAction Stop
            $aside = $null
            Write-PyTorchFailure -WorkerDir $worker -Reason "The new release didn't start with PyTorch: $why"
            if (Test-Path -LiteralPath $torch) { $null = Remove-Inventory $torch }
            Test-Runtime $Dest
        }
    } else {
        Test-Runtime $Dest
    }
    # The DirectML worker PyTorch replaced; mostly links into the installed runtime.
    if ($aside) { $null = Remove-Inventory $aside }
}

function Install-Runtime {
    $dest = Resolve-StagedFolder
    $record = Read-StagingRecord $App
    if (-not $record -or $record.staging -ne (Split-Path -Leaf $dest)) {
        throw "$dest isn't the staging folder Setup recorded in $App"
    }
    if ($record.state -ne 'ready') {
        if (-not (Test-Inventory $dest)) { throw "$dest has no inventory; it isn't a release Setup extracted" }
        try {
            Test-StagedRuntime $dest
        } catch {
            Remove-StagingFolder -App $App -Name $record.staging
            Remove-StagingRecord $App
            throw "The new runtime didn't start, so the installed one stays: $_"
        }
        Update-PyTorchFailurePath -WorkerDir (Join-Path $dest 'worker') -From $dest -To $Runtime
        # The version it replaces, for the app's "What's new": every upgrade
        # comes through here, by hand or from the app. A ready copy keeps it,
        # since it's reused only for the same installed runtime.
        Set-UpdatedFrom -Staged $dest -Installed $Runtime
        $record.state = 'ready'
        Write-StagingRecord $App $record
    }
    Switch-ReadyRuntime -Dest $dest -Record $record -RetrySeconds $SetupRetrySeconds
}

function Get-NextStep {
    <# What the user does about a ready copy that couldn't go in, after the reason. #>
    param([Parameter(Mandatory)][ValidateSet('App', 'Holder', 'Unknown')][string]$Held)
    if ($Action -eq 'Swap') {
        if ($Held -eq 'App') { return 'This start runs the version installed now.' }
        return 'This start runs the version installed now; the next Setup names what holds it.'
    }
    switch ($Held) {
        'App' { 'Close bg-be-gone, then run Setup again: it only swaps the new version in.' }
        'Holder' { 'Run Setup again once it lets go: it only swaps the new version in.' }
        'Unknown' { 'Close it, then run Setup again: it only swaps the new version in.' }
    }
}

function Get-RunningApp {
    <# bg-be-gone itself, python.exe or pythonw.exe from the runtime: not the launcher asking for the swap. #>
    param([int]$IgnorePid)
    @(Get-InventoryProcess @($Runtime) | Where-Object { $_.Name -match '^pythonw?\.exe$' -and $_.ProcessId -ne $IgnorePid })
}

function Get-HeldReason {
    <#
    .SYNOPSIS
      Why the swap was refused, in one sentence for the user: what holds a
      file in $Folder (Get-FolderHolder). It says bg-be-gone is open only
      when the holder is bg-be-gone.
    #>
    param([Parameter(Mandatory)][string]$Folder)
    $ready = 'so the update is ready but not in place yet.'
    # Seconds over a whole runtime (5 to 22 s for 22,000 files, measured): said, so the wait reads as work.
    Write-Host "==> Looking for what holds $Folder"
    $clock = [Diagnostics.Stopwatch]::StartNew()
    try {
        $holders = @(Get-FolderHolder -Path $Folder -AppDir $App)
        Write-Host ("==> Restart Manager found {0} holder(s) in {1:N1} s" -f $holders.Count, $clock.Elapsed.TotalSeconds)
    } catch {
        Write-Host "==> Restart Manager couldn't say what holds $($Folder): $_"
        $holders = @()
    }
    $app = @($holders | Where-Object { $_.Kind -eq 'App' })
    if ($app.Count) {
        return "bg-be-gone is open as $(($app | ForEach-Object { Format-FolderHolder $_ }) -join ' and '), $ready $(Get-NextStep App)"
    }
    if ($holders.Count) {
        return "A file in bg-be-gone's folder is open in $(($holders | ForEach-Object { Format-FolderHolder $_ }) -join ' and '), $ready $(Get-NextStep Holder)"
    }
    # A process whose current folder is in there, or one holding the folder itself: Restart Manager sees files only.
    "Something has bg-be-gone's folder $Folder open, like a window or a console in it, $ready $(Get-NextStep Unknown)"
}

function Switch-ReadyRuntime {
    <#
    .SYNOPSIS
      Swap the probed copy at $Dest in for {app}\runtime: Setup's last step,
      and the launcher's at start. Returns $Installed or $Waiting.

    .DESCRIPTION
      Two renames (Switch-OwnedFolder). Windows refuses them while any file
      under either folder is open, or a process has its current folder
      there, which is the check that bg-be-gone is closed: it holds
      runtime\versions.json while it runs.

      - bg-be-gone running from the runtime: the copy waits at once.
      - Any other refusal is tried again for $RetrySeconds, backing off, so
        a brief hold (an antivirus scan, the search indexer) passes. After
        that the copy waits, and the reason names what holds the folder.
      - Between tries the record says ready, and swapping only across the
        two renames: a power-off there is undone by the next Setup
        (Invoke-StagingRecovery).
    #>
    param(
        [Parameter(Mandatory)][string]$Dest,
        [Parameter(Mandatory)][Collections.IDictionary]$Record,
        [Parameter(Mandatory)][int]$RetrySeconds,
        # The launcher's own process, which runs from the runtime; 0 for Setup.
        [int]$LauncherPid = 0
    )
    $clock = New-Object Diagnostics.Stopwatch
    $delay = $FirstRetryMs
    $tries = 0
    while ($true) {
        $tries++
        # A 1.4.0 launcher holds no handle on the runtime, so its processes are looked for.
        $open = @(if (Test-Path -LiteralPath $Runtime) { Get-RunningApp -IgnorePid $LauncherPid })
        if ($open.Count) {
            $names = ($open | ForEach-Object { "$($_.Name) (pid $($_.ProcessId))" }) -join ' and '
            Write-Host "!! bg-be-gone is open as $names, so the update is ready but not in place yet. $(Get-NextStep App)"
            return $Waiting
        }
        $old = New-UniqueName $Runtime '.old'
        try {
            # Give helpers like gdbus.exe their grace once, outside the
            # rename budget. The launcher's start doesn't wait for them.
            if ($tries -eq 1 -and -not $LauncherPid -and (Test-Path -LiteralPath $Runtime)) {
                Wait-InstallExit -Roots @($Runtime)
            }
            $clock.Start()
            $Record.state = 'swapping'
            $Record.old = Split-Path -Leaf $old
            Write-StagingRecord $App $Record
            Switch-OwnedFolder -Path $Runtime -Staged $Dest -Old $old -OldCopy Keep
            break
        } catch {
            $why = $_
            # Halfway, with the old runtime not renamed back: the record stays
            # "swapping", so the next Setup or app start restores it.
            if (-not (Test-Path -LiteralPath $Runtime)) { throw }
            $Record.state = 'ready'
            $Record.Remove('old')
            Write-StagingRecord $App $Record
            if ($clock.ElapsedMilliseconds + $delay -gt $RetrySeconds * 1000) {
                Write-Host ("==> Still refused after {0} tries in {1:N1} s: {2}" -f $tries, $clock.Elapsed.TotalSeconds, $why)
                $held = if ($why.TargetObject -eq $Dest) { $Dest } else { $Runtime }
                if ($LauncherPid -or $InstallMode -eq 'AppUpdate') {
                    # Restart Manager can spend minutes scanning a PyTorch install.
                    # Only interactive Setup can show the user which file to close.
                    Write-Host "!! Something holds $held, so the update is ready but not in place yet. $(Get-NextStep Unknown)"
                } else {
                    Write-Host "!! $(Get-HeldReason -Folder $held)"
                }
                return $Waiting
            }
            Write-Host "==> Refused, trying again in $delay ms: $why"
            Start-Sleep -Milliseconds $delay
            $delay = [Math]::Min($delay * 2, $LongestRetryMs)
        }
    }
    Write-Host ("==> Swapped in after {0} tr{1} in {2:N1} s" -f $tries, $(if ($tries -eq 1) { 'y' } else { 'ies' }), $clock.Elapsed.TotalSeconds)
    Remove-StagingRecord $App
    # The launcher can still run from the old runtime. Its start-up cleanup
    # also keeps a silent restart from waiting for thousands of file deletions.
    if (-not $LauncherPid -and $InstallMode -eq 'Setup') { Remove-OldRuntime $App }
    # So a source install's uninstall -Purge keeps the models this one uses.
    Register-DataUser -DataDir $DataDir -Prefix $App
    $Installed
}

function Get-TargetApp {
    <# The release a staging record's target names (Get-UpdateTarget's app=), or ''. #>
    param([string]$Target)
    foreach ($field in "$Target".Split(';')) {
        if ($field.StartsWith('app=')) { return $field.Substring(4) }
    }
    ''
}

function Invoke-Swap {
    <#
    .SYNOPSIS
      The launcher's start: swap in a copy Setup left ready, when it was
      built from this install for the release it holds. Returns $Installed,
      $Waiting or $Nothing.
    #>
    $dest = Resolve-StagedFolder
    if (-not $LauncherPid) { throw '-LauncherPid is required for Swap' }
    $lock = Enter-StagingLock $App
    if (-not $lock) {
        Write-Host '==> Setup is running; it swaps its copy in itself'
        return $Nothing
    }
    try {
        $record = Read-StagingRecord $App
        if (-not $record -or $record.staging -ne (Split-Path -Leaf $dest) -or $record.state -ne 'ready' -or
            -not (Test-Inventory $dest)) {
            Write-Host "==> $dest isn't a copy Setup left ready"
            return $Nothing
        }
        # Built from another install (an upgrade since, PyTorch added): only Setup rebuilds it.
        if ($record.source -ne (Get-RuntimeIdentity $Runtime)) {
            Write-Host "==> Leaving $($record.staging) alone: it was built from another install; the next Setup discards it"
            return $Nothing
        }
        # It must hold the release Setup staged it for, read from its own versions.json.
        $want = Get-TargetApp $record.target
        $versions = Join-Path $dest 'versions.json'
        $have = if (Test-Path -LiteralPath $versions) { ([IO.File]::ReadAllText($versions) | ConvertFrom-Json).app } else { $null }
        if (-not $want -or "$have" -ne $want) {
            Write-Host "==> Leaving $($record.staging) alone: it holds '$have', not the '$want' Setup staged it for"
            return $Nothing
        }
        Write-Host "==> Swapping in $($record.staging), bg-be-gone $want, which Setup left ready"
        Switch-ReadyRuntime -Dest $dest -Record $record -RetrySeconds $LaunchRetrySeconds -LauncherPid $LauncherPid
    } finally {
        $lock.Dispose()
    }
}

function Invoke-Cleanup {
    $lock = Enter-StagingLock $App
    if (-not $lock) {
        Write-Host '==> Setup is running; it finishes its own folders'
        return
    }
    try { Invoke-StagingRecovery $App } finally { $lock.Dispose() }
}

function Uninstall-Runtime {
    $lock = Enter-StagingLock $App
    if (-not $lock) { throw "bg-be-gone's Setup is running; let it finish, then uninstall again" }
    try {
        # A staging folder an interrupted Setup left, with or without an inventory.
        $record = Read-StagingRecord $App
        if ($record -and $record.staging -match '^runtime\.new-[0-9a-f]{8}$' -and $record.state -ne 'swapping') {
            Remove-StagingFolder -App $App -Name $record.staging
            Remove-StagingRecord $App
        }
        # A failed or interrupted run can leave a staged or renamed copy beside it.
        $leftovers = Get-ChildItem -LiteralPath $App -Directory -Filter 'runtime.*' -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match '^runtime\.(new|old)-[0-9a-f]{8}$' -and (Test-Inventory $_.FullName) }
        $folders = @(@($Runtime) + @($leftovers | ForEach-Object FullName) | Where-Object { Test-Path -LiteralPath $_ })
        # Nothing is removed while bg-be-gone runs or a file of it is open.
        if ($folders.Count) { Assert-InstallIdle -Roots $folders }
        foreach ($folder in @($Runtime) + @($leftovers | ForEach-Object FullName)) {
            if (-not (Test-Path -LiteralPath $folder)) { continue }
            if (-not (Test-Inventory $folder)) {
                Write-Warning "$folder has no inventory; leaving it alone"
                continue
            }
            $left = @(Remove-Inventory $folder)
            if ($left.Count) { Write-Warning "Kept $($left.Count) file(s) in $folder that bg-be-gone didn't write" }
        }
        if (Test-Path -LiteralPath $DataDir) { Unregister-DataUser -DataDir $DataDir -Prefix $App }
    } finally {
        $lock.Dispose()
    }
}

if ($LogFile) { $null = Start-Transcript -LiteralPath $LogFile -Force }
$code = 0
try {
    switch ($Action) {
        'Prepare' { Invoke-Prepare }
        'Install' { if ((Install-Runtime) -eq $Waiting) { $code = $ExitWaiting } }
        'Swap' {
            $outcome = Invoke-Swap
            if ($outcome -eq $Waiting) { $code = $ExitWaiting } elseif ($outcome -eq $Nothing) { $code = $ExitNothing }
        }
        'Cleanup' { Invoke-Cleanup }
        'Uninstall' { Uninstall-Runtime }
    }
} catch {
    Write-Host "!! $_"
    $code = 1
} finally {
    if ($LogFile) { $null = Stop-Transcript }
}
exit $code
