<#
.SYNOPSIS
  Check how Setup reuses the installed parts that didn't change: parts.json,
  the match, the links, the staging record and its recovery. For CI (no
  GPU, no Setup) and local runs.

.DESCRIPTION
  Works on stand-in releases in a temporary folder: a few small files in
  each part's place, with inventories and a parts.json as
  package-windows.ps1 writes them. setup-runtime.ps1 runs as Setup runs it,
  in a PowerShell of its own.
#>
[CmdletBinding()]
param(
    # A built bundle's inventory (its bg-be-gone-files.txt), checked path by
    # path besides testdata\setup-parts\bundle-paths.txt: every one in a part.
    [string]$Inventory
)

$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'BgBeGone.Windows.psm1') -Force
$failures = New-Object System.Collections.Generic.List[string]
$work = New-PrivateTempDir 'bgbg-parts-test'
$data = Join-Path $PSScriptRoot 'testdata\setup-parts'
$setupRuntime = Join-Path $PSScriptRoot 'setup-runtime.ps1'
$lockName = 'windows-torch-rocm-gfx1031.txt'

function New-StandInRelease {
    <# A release's runtime at $Dir: each part's files, inventories and parts.json. #>
    param(
        [Parameter(Mandatory)][string]$Dir,
        [string]$App = '1.5.0',
        [string]$AppCode = 'x = 1',
        [string]$Bytecode = 'bytecode one',
        [string]$Notes = '<release version="1.5.0"/>',
        [string]$WorkerProfile = (Join-Path $data 'profile-directml.json'),
        [string]$Lock = (Join-Path $data $lockName)
    )
    $files = [ordered]@{
        'bin\python.exe'                                          = 'the frontend Python'
        'lib\python3.14\site-packages\gi\__pycache__\a.cpython-314.pyc' = $Bytecode
        'share\gtk-4.0\settings.ini'                              = '[Settings]'
        'share\metainfo\io.github.cristeigabriela.BgBeGone.metainfo.xml' = $Notes
        'bg-be-gone.ico'                                          = 'icon'
        'worker\python.exe'                                       = 'the worker Python'
        'worker\Lib\site-packages\pymatting\util.py'              = 'def f(): pass'
        'worker\Lib\site-packages\pkg-1.0.dist-info\RECORD'       = "pkg/__init__.py,sha256=$App"
        'worker\Scripts\tool.exe'                                 = "a pip launcher, built $App"
        'worker\Scripts\numba'                                    = "#!build-$App\python.exe"
        'worker\Lib\site-packages\pymatting\__pycache__\alpha.f-1.py312.nbi' = $Bytecode
        'worker\Lib\site-packages\pymatting\__pycache__\alpha.f-1.py312.1.nbc' = $Bytecode
        'worker\versions.json'                                    = '{"python": "3.12.14"}'
        'app\src\bgbg\app.py'                                     = $AppCode
        'tools\setup-runtime.ps1'                                 = 'stand-in'
        'versions.json'                                           = "{`"app`": `"$App`"}"
    }
    foreach ($rel in $files.Keys) {
        $path = Join-Path $Dir $rel
        New-Item -ItemType Directory -Force (Split-Path -Parent $path) | Out-Null
        Set-Content -LiteralPath $path -Value $files[$rel] -Encoding ASCII
    }
    Copy-Item -LiteralPath $WorkerProfile (Join-Path $Dir 'worker\profile.json')
    New-Item -ItemType Directory -Force (Join-Path $Dir 'tools\locks') | Out-Null
    Copy-Item -LiteralPath $Lock (Join-Path $Dir "tools\locks\$lockName")
    Write-Inventory (Join-Path $Dir 'worker')
    Write-PartsManifest -Root $Dir -App $App -Variant directml
    Write-Inventory $Dir
}

function Add-NumbaCache {
    <# What numba writes beside pymatting the first time the worker runs; no inventory lists it. #>
    param([Parameter(Mandatory)][string]$Runtime)
    $cache = Join-Path $Runtime 'worker\Lib\site-packages\pymatting\__pycache__'
    New-Item -ItemType Directory -Force $cache | Out-Null
    Set-Content -LiteralPath (Join-Path $cache 'util.f-1.py312.nbi') -Value 'index'
    Set-Content -LiteralPath (Join-Path $cache 'util.f-1.py312.1.nbc') -Value 'code'
}

function Add-StandInPyTorch {
    <# PyTorch in an installed worker, as Enable-PyTorch.ps1 leaves it: its files, its profile, the inventory. #>
    param([Parameter(Mandatory)][string]$Runtime)
    $worker = Join-Path $Runtime 'worker'
    New-Item -ItemType Directory -Force (Join-Path $worker 'Lib\site-packages\torch') | Out-Null
    Set-Content -LiteralPath (Join-Path $worker 'Lib\site-packages\torch\__init__.py') -Value 'torch'
    Copy-Item -LiteralPath (Join-Path $data 'profile-torch-amd.json') (Join-Path $worker 'profile.json') -Force
    # Listed but not there, as in a release worker's inventory (attrs' type stubs, for one).
    $gone = Join-Path $worker 'Lib\site-packages\torch\gone.pyi'
    Set-Content -LiteralPath $gone -Value 'stub'
    Write-Inventory $worker
    Remove-Item -LiteralPath $gone
}

function Invoke-SetupRuntime {
    <# setup-runtime.ps1 as Setup runs it. Returns its exit code and output. #>
    param([Parameter(Mandatory)][string[]]$Arguments)
    $out = & { $ErrorActionPreference = 'Continue'
               powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $setupRuntime @Arguments 2>&1 |
                   ForEach-Object { "$_" } }
    @{ Code = $LASTEXITCODE; Output = $out }
}

function Invoke-Prepare {
    <# setup-runtime.ps1 -Action Prepare, as Setup's PrepareToInstall runs it. Returns its result lines too. #>
    param(
        [Parameter(Mandatory)][string]$App,
        [Parameter(Mandatory)][string]$Release,
        [string]$Staged = (Join-Path $App 'runtime.new-0000aaaa'),
        [string]$PyTorchLock
    )
    $resultFile = Join-Path $work "prepare-$([guid]::NewGuid().ToString('N')).txt"
    $arguments = @('-Action', 'Prepare', '-App', $App, '-Staged', $Staged,
                   '-Manifest', (Join-Path $Release 'parts.json'), '-ResultFile', $resultFile)
    if ($PyTorchLock) { $arguments += @('-PyTorchLock', $PyTorchLock) }
    $run = Invoke-SetupRuntime $arguments
    $run.Result = @(if (Test-Path -LiteralPath $resultFile) { Get-Content -LiteralPath $resultFile })
    $run.Linked = @($run.Result | Where-Object { $_ -like 'linked=*' } | ForEach-Object { $_.Substring(7) })
    $run
}

function Test-Linked {
    <# Whether $Path is a second name of a file (a hard link), not a copy. #>
    param([Parameter(Mandatory)][string]$Path)
    (Test-Path -LiteralPath $Path) -and (Get-FileLinkCount $Path) -gt 1
}

function Add-Failure([string]$Text) { $failures.Add($Text) }

function Import-FileLinkTest {
    <# LoadLibrary and FreeLibrary, to hold a library of an old runtime loaded as a running app would. #>
    if ('BgBeGoneTest.Native' -as [type]) { return }
    Add-Type -Namespace BgBeGoneTest -Name Native -MemberDefinition @'
[DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
public static extern IntPtr LoadLibrary(string lpLibFileName);
[DllImport("kernel32.dll", SetLastError = true)]
public static extern bool FreeLibrary(IntPtr hLibModule);
'@
}

try {
    # --- parts.json: each part's files, by top folder, records in none --------
    $release = Join-Path $work 'release-1.5.0'
    New-StandInRelease $release
    $manifest = Read-PartsManifest (Join-Path $release 'parts.json')
    Write-Host "parts.json: $(($manifest['parts'].Keys | ForEach-Object { "$_ $($manifest['parts'][$_]['files'].Count)" }) -join ', ') files"
    $expect = @{
        gtk = 'bin\python.exe'; worker = 'worker\python.exe'
        app = 'app\src\bgbg\app.py'; tools = "tools\locks\$lockName"
    }
    foreach ($part in $expect.Keys) {
        if (-not $manifest['parts'][$part]['files'].ContainsKey($expect[$part])) { Add-Failure "parts.json's $part part lacks $($expect[$part])" }
    }
    foreach ($record in 'versions.json', 'worker\profile.json', 'worker\bg-be-gone-files.txt', 'bg-be-gone-files.txt', 'parts.json') {
        foreach ($part in $manifest['parts'].Keys) {
            if ($manifest['parts'][$part]['files'].ContainsKey($record)) { Add-Failure "the record $record is in the $part part; each install writes its own" }
        }
    }
    # Files two builds of one input differ in: listed, not compared.
    foreach ($rel in 'lib\python3.14\site-packages\gi\__pycache__\a.cpython-314.pyc', 'worker\Scripts\tool.exe',
                     'worker\Lib\site-packages\pkg-1.0.dist-info\RECORD') {
        $part = $manifest['parts'][(Get-PartName $rel)]
        if (-not $part['files'].ContainsKey($rel)) { Add-Failure "parts.json doesn't list $rel" }
        elseif ($null -ne $part['files'][$rel]) { Add-Failure "parts.json compares $rel, which differs between two builds of the same lock" }
    }
    if (@($manifest['parts']['worker']['folders']) -notcontains 'worker\Lib\site-packages\pymatting\') {
        Add-Failure "parts.json's worker part doesn't list its folders"
    }

    # --- The match: every listed file there and the same; extras don't count --
    $installed = Join-Path $work 'match\runtime'
    New-StandInRelease $installed -App '1.4.0' -Bytecode 'bytecode two'
    Add-NumbaCache $installed
    foreach ($part in 'gtk', 'worker', 'tools') {
        $check = Test-PartMatch -Runtime $installed -Part $manifest['parts'][$part]
        if (-not $check.Matches) { Add-Failure "the installed $part part didn't match a release with the same files: $($check.Reason)" }
    }
    # Generated code differs across builds, but its source still has to match.
    Set-Content -LiteralPath (Join-Path $installed 'worker\Lib\site-packages\pymatting\util.py') -Value 'changed'
    $check = Test-PartMatch -Runtime $installed -Part $manifest['parts']['worker']
    if ($check.Matches -or $check.Reason -notmatch 'util\.py differs') { Add-Failure 'a changed worker source matched' }
    $changed = Join-Path $work 'match\changed'
    New-StandInRelease $changed -AppCode 'x = 2'
    $check = Test-PartMatch -Runtime $changed -Part $manifest['parts']['app']
    Write-Host "app part with a changed file: matches $($check.Matches), $($check.Reason)"
    if ($check.Matches -or $check.Reason -notmatch 'app\.py differs') { Add-Failure "a changed app file still matched ($($check.Reason))" }
    Remove-Item -LiteralPath (Join-Path $changed 'share\gtk-4.0\settings.ini')
    $check = Test-PartMatch -Runtime $changed -Part $manifest['parts']['gtk']
    if ($check.Matches -or $check.Reason -notmatch 'settings\.ini is missing') { Add-Failure "a GTK part missing a file still matched ($($check.Reason))" }
    # A folder swapped for a junction to the same files: never read through it.
    $tools = Join-Path $changed 'tools'
    Rename-Item -LiteralPath $tools 'tools.real'
    New-Item -ItemType Junction -Path $tools -Target (Join-Path $changed 'tools.real') | Out-Null
    try {
        $check = Test-PartMatch -Runtime $changed -Part $manifest['parts']['tools']
        Add-Failure "a part behind a junction was read: matches $($check.Matches)"
    } catch {
        Write-Host "tools part behind a junction: $_"
        if ("$_" -notmatch 'junction or symbolic link') { Add-Failure "a part behind a junction failed for another reason: $_" }
    } finally {
        [IO.Directory]::Delete($tools)
    }

    # --- The release notes are the app's: GTK matches a release that only adds its own
    # Each release adds its notes; as part of GTK, they made GTK never match.
    $notesOnly = Join-Path $work 'match\notes'
    New-StandInRelease $notesOnly -App '1.4.0' -Bytecode 'bytecode two' -Notes '<release version="1.4.0"/>'
    $gtkCheck = Test-PartMatch -Runtime $notesOnly -Part $manifest['parts']['gtk']
    $appCheck = Test-PartMatch -Runtime $notesOnly -Part $manifest['parts']['app']
    Write-Host "release notes changed alone: gtk matches $($gtkCheck.Matches) ($($gtkCheck.Reason)); app matches $($appCheck.Matches) ($($appCheck.Reason))"
    if (-not $gtkCheck.Matches) { Add-Failure "GTK didn't match a release that differs only in its release notes: $($gtkCheck.Reason)" }
    if ($appCheck.Matches) { Add-Failure "the app part matched a release with other release notes: they'd never be updated" }

    # --- Every path of a real bundle is in a part; one no rule names fails ------
    $records = & (Get-Module BgBeGone.Windows) { $script:RecordFiles }
    $listing = @(Get-Content -LiteralPath (Join-Path $data 'bundle-paths.txt') | Where-Object { $_ -and -not $_.StartsWith('#') })
    if ($Inventory) { $listing += @(Get-Content -LiteralPath $Inventory) }
    $unplaced = @($listing | Where-Object { $records -notcontains $_ } | Where-Object {
            try { $null = Get-PartName $_; $false } catch { $true } })
    Write-Host "bundle paths checked: $($listing.Count), in no part: $($unplaced.Count)"
    foreach ($rel in $unplaced) { Add-Failure "a bundle path is in no part: $rel" }
    foreach ($case in @(
            # The release notes: the app's, which every release changes.
            @{ Path = 'share\metainfo\io.github.cristeigabriela.BgBeGone.metainfo.xml'; Part = 'app' },
            @{ Path = 'share\metainfo\'; Part = 'app' },
            # MSYS2's own, beside them in share\.
            @{ Path = 'share\glib-2.0\schemas\gschemas.compiled'; Part = 'gtk' },
            # Packed into GTK's Python by package-windows.ps1 (Install-LaunchModule).
            @{ Path = 'lib\python3.14\site-packages\bg_be_gone_launch.py'; Part = 'gtk' },
            @{ Path = 'BgBeGone.cmd'; Part = 'gtk' })) {
        $got = try { Get-PartName $case.Path } catch { "none ($_)" }
        if ($got -ne $case.Part) { Add-Failure "$($case.Path) is in the $got part, not $($case.Part)" }
    }
    $stray = $null
    try { $stray = Get-PartName 'stray.txt' } catch { Write-Host "a path no rule names: $_" }
    if ($null -ne $stray) { Add-Failure "a path no rule names fell into the $stray part, as GTK's did before" }
    $strayRelease = Join-Path $work 'stray'
    New-StandInRelease $strayRelease
    Set-Content -LiteralPath (Join-Path $strayRelease 'stray.txt') -Value 'a file no part names'
    try {
        Write-PartsManifest -Root $strayRelease -App '1.5.0' -Variant directml
        Add-Failure 'parts.json was written for a bundle with a file in no part: the release would ship it'
    } catch {
        Write-Host "parts.json for a bundle with a file in no part: $_"
    }

    # --- Prepare: links what matches, records the staging folder ---------------
    # A stock 1.4.0 install: no parts.json of its own, numba's cache beside pymatting.
    $app = Join-Path $work 'install'
    New-StandInRelease (Join-Path $app 'runtime') -App '1.4.0' -Bytecode 'bytecode two'
    Remove-Item -LiteralPath (Join-Path $app 'runtime\parts.json')
    Add-NumbaCache (Join-Path $app 'runtime')
    $next = Join-Path $work 'release-1.5.1'
    New-StandInRelease $next -App '1.5.1' -AppCode 'x = 2'
    $run = Invoke-Prepare -App $app -Release $next
    $staged = Join-Path $app 'runtime.new-0000aaaa'
    Write-Host "Prepare, app code changed: exit $($run.Code); $($run.Result -join ' ')"
    if ($run.Code -ne 0) { Add-Failure "Prepare failed: $($run.Output -join ' | ')" }
    if ((@($run.Linked | Sort-Object) -join ',') -ne 'gtk,tools,worker') { Add-Failure "Prepare linked '$($run.Linked -join ',')', not gtk, tools and worker" }
    if ($run.Result -notcontains 'mode=stage') { Add-Failure 'Prepare did not say mode=stage' }
    if ($run.Result -notcontains 'pytorch=none') { Add-Failure 'Prepare planned PyTorch, which nobody asked for' }
    foreach ($rel in 'bin\python.exe', 'worker\python.exe', 'tools\setup-runtime.ps1', 'worker\Lib\site-packages\pymatting\__pycache__\util.f-1.py312.nbi') {
        if (-not (Test-Linked (Join-Path $staged $rel))) { Add-Failure "$rel isn't linked into the staging folder" }
    }
    if (Test-Path -LiteralPath (Join-Path $staged 'app\src\bgbg\app.py')) { Add-Failure 'the changed app part was linked; Setup must extract it' }
    foreach ($rel in 'versions.json', 'worker\profile.json', 'bg-be-gone-files.txt') {
        if (Test-Path -LiteralPath (Join-Path $staged $rel)) { Add-Failure "the record $rel was linked; writing it would change the installed runtime" }
    }
    $record = Read-StagingRecord $app
    if (-not $record -or $record.staging -ne 'runtime.new-0000aaaa' -or $record.state -ne 'staging') {
        Add-Failure "the staging record doesn't name the folder as staging: $($record | Out-String)"
    }
    if ($record.source -notmatch '^[0-9a-f]{64}$') { Add-Failure "the staging record's source isn't the install's identity: $($record.source)" }

    # --- Power-off while staging: the next run removes the folder -------------
    $run = Invoke-SetupRuntime @('-Action', 'Cleanup', '-App', $app)
    Write-Host "Cleanup after an interrupted staging: exit $($run.Code)"
    if ($run.Code -ne 0) { Add-Failure "Cleanup failed: $($run.Output -join ' | ')" }
    if (Test-Path -LiteralPath $staged) { Add-Failure 'Cleanup left the interrupted staging folder' }
    if (Read-StagingRecord $app) { Add-Failure 'Cleanup left the staging record' }
    if (-not (Test-Path -LiteralPath (Join-Path $app 'runtime\bin\python.exe'))) { Add-Failure 'removing the staging folder took a file of the installed runtime with it' }

    # --- A ready copy: reused for the same install and update, else discarded --
    $run = Invoke-Prepare -App $app -Release $next -Staged (Join-Path $app 'runtime.new-0000bbbb')
    $record = Read-StagingRecord $app
    $record.state = 'ready'
    Write-StagingRecord $app $record
    $run = Invoke-Prepare -App $app -Release $next -Staged (Join-Path $app 'runtime.new-0000cccc')
    Write-Host "Prepare with a ready copy for the same update: $($run.Result -join ' ')"
    if ($run.Result -notcontains 'mode=swap' -or $run.Result -notcontains 'staging=runtime.new-0000bbbb') {
        Add-Failure "a ready copy for the same install and update wasn't reused: $($run.Result -join ' ')"
    }
    if (Test-Path -LiteralPath (Join-Path $app 'runtime.new-0000cccc')) { Add-Failure 'Prepare made a new staging folder while reusing the ready one' }
    $run = Invoke-Prepare -App $app -Release $next -Staged (Join-Path $app 'runtime.new-0000dddd') -PyTorchLock $lockName
    Write-Host "Prepare with a ready copy, now wanting PyTorch: $($run.Result -join ' ')"
    if ($run.Result -notcontains 'mode=stage' -or (Test-Path -LiteralPath (Join-Path $app 'runtime.new-0000bbbb'))) {
        Add-Failure 'a ready copy built for another update (no PyTorch) was kept'
    }
    $null = Invoke-SetupRuntime @('-Action', 'Cleanup', '-App', $app)

    # --- A ready copy of a withdrawn release, then a Setup that reuses its version number
    # Built from this very install, so only the release it holds tells them apart.
    $withdrawn = Join-Path $work 'release-1.5.2-withdrawn'
    New-StandInRelease $withdrawn -App '1.5.2' -AppCode 'x = 152'
    $run = Invoke-Prepare -App $app -Release $withdrawn -Staged (Join-Path $app 'runtime.new-0000152a')
    $record = Read-StagingRecord $app
    $record.state = 'ready'
    Write-StagingRecord $app $record
    $fresh = Join-Path $work 'release-1.5.0-fresh'
    New-StandInRelease $fresh -App '1.5.0' -AppCode 'x = 150'
    $run = Invoke-Prepare -App $app -Release $fresh -Staged (Join-Path $app 'runtime.new-0000150a')
    Write-Host "Prepare over a ready 1.5.2 copy, for a fresh 1.5.0: $($run.Result -join ' ')"
    if ($run.Result -notcontains 'mode=stage' -or $run.Result -notcontains 'staging=runtime.new-0000150a') {
        Add-Failure "the fresh release didn't stage a copy of its own: $($run.Result -join ' ')"
    }
    if (Test-Path -LiteralPath (Join-Path $app 'runtime.new-0000152a')) { Add-Failure 'the ready copy of the withdrawn release was kept' }
    if (-not ($run.Output -match 'Discarding runtime\.new-0000152a')) { Add-Failure "Setup's log doesn't say it discarded the withdrawn copy" }
    $null = Invoke-SetupRuntime @('-Action', 'Cleanup', '-App', $app)

    # --- PyTorch stays when its lock is the same, by name and bytes -----------
    Add-StandInPyTorch (Join-Path $app 'runtime')
    $run = Invoke-Prepare -App $app -Release $next -Staged (Join-Path $app 'runtime.new-0000eeee') -PyTorchLock $lockName
    $staged = Join-Path $app 'runtime.new-0000eeee'
    Write-Host "Prepare, PyTorch installed, same lock: $($run.Result -join ' ')"
    if ($run.Result -notcontains 'pytorch=kept') { Add-Failure "PyTorch wasn't kept with the same lock: $($run.Result -join ' ')" }
    if (-not (Test-Linked (Join-Path $staged 'worker\Lib\site-packages\torch\__init__.py'))) { Add-Failure "the kept PyTorch's files weren't linked" }
    $copied = Join-Path $staged 'worker\profile.json'
    if (-not (Test-Path -LiteralPath $copied) -or (Test-Linked $copied)) { Add-Failure "the kept worker's profile.json wasn't copied as a file of its own" }
    elseif ((Get-Content -LiteralPath $copied -Raw) -notmatch '"torch"') { Add-Failure "the kept worker's profile.json doesn't list PyTorch" }
    $null = Invoke-SetupRuntime @('-Action', 'Cleanup', '-App', $app)

    $newLock = Join-Path $work 'release-1.5.2'
    New-StandInRelease $newLock -App '1.5.2' -Lock (Join-Path $data 'windows-torch-rocm-gfx1031-next.txt')
    $run = Invoke-Prepare -App $app -Release $newLock -Staged (Join-Path $app 'runtime.new-0000ffff') -PyTorchLock $lockName
    Write-Host "Prepare, PyTorch installed, the lock's pins changed: $($run.Result -join ' ')"
    if ($run.Result -notcontains 'pytorch=stage') { Add-Failure "a changed PyTorch lock didn't stage PyTorch again: $($run.Result -join ' ')" }
    if (Test-Path -LiteralPath (Join-Path $app 'runtime.new-0000ffff\worker\Lib\site-packages\torch')) { Add-Failure 'the old PyTorch was linked though its lock changed' }
    $null = Invoke-SetupRuntime @('-Action', 'Cleanup', '-App', $app)

    # --- Reuse that fails: every part is extracted, as before ------------------
    # A corrupt parts.json, with a link a failed reuse left in the staging folder.
    $broken = Join-Path $work 'release-broken'
    New-StandInRelease $broken -App '1.5.3'
    Set-Content -LiteralPath (Join-Path $broken 'parts.json') -Value '{ not json' -Encoding ASCII
    $staged = Join-Path $app 'runtime.new-00001111'
    New-Item -ItemType Directory -Force (Join-Path $staged 'bin') | Out-Null
    New-FileLink -Link (Join-Path $staged 'bin\python.exe') -Target (Join-Path $app 'runtime\bin\python.exe')
    $run = Invoke-Prepare -App $app -Release $broken -Staged $staged
    Write-Host "Prepare with a corrupt parts.json: exit $($run.Code); $($run.Result -join ' ')"
    if ($run.Code -ne 0) { Add-Failure "a corrupt parts.json stopped Setup, which can still extract every part: $($run.Output -join ' | ')" }
    if ($run.Result -notcontains 'mode=stage' -or $run.Linked.Count) { Add-Failure "a corrupt parts.json didn't fall back to extracting every part: $($run.Result -join ' ')" }
    if (-not ($run.Output -match 'Every part is extracted')) { Add-Failure "the fallback isn't said in Setup's log: $($run.Output -join ' | ')" }
    if (-not (Test-Path -LiteralPath $staged) -or @(Get-ChildItem -LiteralPath $staged -Force).Count) {
        Add-Failure "the fallback's staging folder isn't there and empty: extracting over a link would write into the installed runtime"
    }
    $record = Read-StagingRecord $app
    if (-not $record -or $record.staging -ne 'runtime.new-00001111' -or $record.state -ne 'staging') {
        Add-Failure "the fallback's staging folder isn't recorded: $($record | Out-String)"
    }
    if (-not (Test-Path -LiteralPath (Join-Path $app 'runtime\bin\python.exe'))) { Add-Failure 'the fallback took a file of the installed runtime with it' }
    $null = Invoke-SetupRuntime @('-Action', 'Cleanup', '-App', $app)

    # --- An interrupted swap it can't finish stops Setup -----------------------
    # Neither a runtime nor the old one Setup renamed aside: no install to extract beside.
    $stuck = Join-Path $work 'stuck'
    New-Item -ItemType Directory -Force $stuck | Out-Null
    Write-StagingRecord $stuck ([ordered]@{ staging = 'runtime.new-2222aaaa'; state = 'swapping'; source = 'x'; target = 'y'; old = 'runtime.old-2222aaaa' })
    $run = Invoke-Prepare -App $stuck -Release $next -Staged (Join-Path $stuck 'runtime.new-2222bbbb')
    Write-Host "Prepare after a swap it can't recover: exit $($run.Code); $(@($run.Output | Where-Object { $_ -like '!! *' }) -join ' ')"
    if ($run.Code -eq 0 -or $run.Result.Count) { Add-Failure "Prepare went on though it couldn't finish an interrupted swap: $($run.Result -join ' ')" }
    if (Test-Path -LiteralPath (Join-Path $stuck 'runtime.new-2222bbbb')) { Add-Failure 'Prepare made a staging folder though it stopped Setup' }

    # --- A PyTorch failure recorded in the copy names what is there after the swap
    $copy = Join-Path $work 'pt\runtime.new-3333aaaa'
    $final = Join-Path $work 'pt\runtime'
    New-Item -ItemType Directory -Force (Join-Path $copy 'worker') | Out-Null
    Copy-Item -LiteralPath (Join-Path $data 'profile-directml.json') (Join-Path $copy 'worker\profile.json')
    Write-PyTorchFailure -WorkerDir (Join-Path $copy 'worker') -Reason "The new release didn't start with PyTorch: The worker in $copy\worker exited before it sent ready"
    Update-PyTorchFailurePath -WorkerDir (Join-Path $copy 'worker') -From $copy -To $final
    $reason = (Get-Content -LiteralPath (Join-Path $copy 'worker\profile.json') -Raw | ConvertFrom-Json).torch_failed
    Write-Host "torch_failed after the swap: $reason"
    if ($reason -match 'runtime\.new-' -or $reason -notlike "*$final\worker exited*") { Add-Failure "the PyTorch failure names the staging folder, gone after the swap: $reason" }
    # A lock that fails to install is named by its file: the worker it went into is gone.
    $noPip = Join-Path $work 'pt\nopip'
    New-Item -ItemType Directory -Force $noPip | Out-Null
    # A stand-in Python that exits with an error, whichever of uv and pip runs it.
    Copy-Item -LiteralPath (Join-Path $env:SystemRoot 'System32\where.exe') (Join-Path $noPip 'python.exe')
    try {
        & { $ErrorActionPreference = 'Continue'
            Install-LockedPackage -WorkerDir $noPip -Lock (Join-Path $data $lockName) -FindLinks $noPip *>&1 | Out-Null }
        Add-Failure 'installing a lock into a worker without pip succeeded'
    } catch {
        Write-Host "A lock that fails to install: $_"
        if ("$_" -ne "Installing $lockName failed") { Add-Failure "a failed lock isn't named by its file alone: $_" }
    }

    # --- A link that fails takes back the links made before it ----------------
    $from = Join-Path $work 'linkfail\from'
    $to = Join-Path $work 'linkfail\to'
    New-Item -ItemType Directory -Force $from, $to | Out-Null
    Set-Content -LiteralPath (Join-Path $from 'a.txt') -Value 'a'
    try {
        New-PartLink -From $from -To $to -Files @('a.txt', 'missing.txt') -Folders @('sub\')
        Add-Failure 'New-PartLink succeeded with a file missing'
    } catch {
        Write-Host "New-PartLink with a file missing: $_"
    }
    if (Test-Path -LiteralPath (Join-Path $to 'a.txt')) { Add-Failure 'a failed New-PartLink left the links it made' }

    # --- Power-off between the two renames: the old runtime comes back --------
    $swap = Join-Path $work 'swap'
    New-StandInRelease (Join-Path $swap 'runtime.old-1234abcd') -App '1.4.0'
    New-StandInRelease (Join-Path $swap 'runtime.new-1234abcd')
    Write-StagingRecord $swap ([ordered]@{ staging = 'runtime.new-1234abcd'; state = 'swapping'; source = 'x'; target = 'y'; old = 'runtime.old-1234abcd' })
    $run = Invoke-SetupRuntime @('-Action', 'Cleanup', '-App', $swap)
    $record = Read-StagingRecord $swap
    Write-Host "Cleanup between the renames: exit $($run.Code), state $($record.state)"
    if ((Get-Content -LiteralPath (Join-Path $swap 'runtime\versions.json') -Raw -ErrorAction SilentlyContinue) -notmatch '1\.4\.0') {
        Add-Failure 'the old runtime Setup recorded was not renamed back'
    }
    if (-not $record -or $record.state -ne 'ready' -or $record.Contains('old')) { Add-Failure "the probed copy isn't marked ready after the restore: $($record | Out-String)" }

    # --- Swapped, then power-off before the record went: the record goes ------
    Rename-Item -LiteralPath (Join-Path $swap 'runtime') 'runtime.old-5678abcd'
    Rename-Item -LiteralPath (Join-Path $swap 'runtime.new-1234abcd') 'runtime'
    Write-StagingRecord $swap ([ordered]@{ staging = 'runtime.new-1234abcd'; state = 'swapping'; source = 'x'; target = 'y'; old = 'runtime.old-5678abcd' })
    $run = Invoke-SetupRuntime @('-Action', 'Cleanup', '-App', $swap)
    if (Read-StagingRecord $swap) { Add-Failure 'a swap that finished kept its staging record' }
    if (Test-Path -LiteralPath (Join-Path $swap 'runtime.old-5678abcd\bin\python.exe')) { Add-Failure "the old runtime nothing uses wasn't removed" }
    if ((Get-Content -LiteralPath (Join-Path $swap 'runtime\versions.json') -Raw) -notmatch '1\.5\.0') { Add-Failure 'the new runtime is not in place' }

    # --- An old runtime still in use stays, whole, until it isn't -------------
    $busy = Join-Path $swap 'runtime.old-9abcdef0'
    New-StandInRelease $busy -App '1.3.0'
    Copy-Item -LiteralPath (Join-Path $env:SystemRoot 'System32\version.dll') (Join-Path $busy 'bin\probe.dll')
    Write-Inventory $busy
    Import-FileLinkTest
    $module = [BgBeGoneTest.Native]::LoadLibrary((Join-Path $busy 'bin\probe.dll'))
    if ($module -eq [IntPtr]::Zero) { throw 'could not load the stand-in library' }
    try {
        Remove-OldRuntime $swap
        if (-not (Test-Path -LiteralPath (Join-Path $busy 'bin\python.exe'))) { Add-Failure 'an old runtime with a library loaded was removed' }
    } finally {
        $null = [BgBeGoneTest.Native]::FreeLibrary($module)
    }
    Remove-OldRuntime $swap
    if (Test-Path -LiteralPath (Join-Path $busy 'bin\python.exe')) { Add-Failure 'the old runtime stayed once nothing used it' }

    # --- numba's cache goes with the worker -----------------------------------
    $gone = Join-Path $work 'remove\runtime'
    New-StandInRelease $gone
    Add-NumbaCache $gone
    $left = @(Remove-Inventory $gone)
    if (Test-Path -LiteralPath (Join-Path $gone 'worker\Lib\site-packages\pymatting\__pycache__\util.f-1.py312.nbi')) {
        Add-Failure "removing the runtime left numba's cache in the worker"
    }
    if ($left.Count) { Add-Failure "removing the runtime kept $($left -join ', ')" }

    # --- One holder of the staging lock at a time ------------------------------
    $locked = Join-Path $work 'locked'
    New-Item -ItemType Directory -Force $locked | Out-Null
    $lock = Enter-StagingLock $locked
    try {
        if (-not $lock) { Add-Failure 'the staging lock could not be taken while free' }
        if (Enter-StagingLock $locked) { Add-Failure 'a second holder took the staging lock' }
        Write-StagingRecord $locked ([ordered]@{ staging = 'runtime.new-0000abcd'; state = 'staging'; source = 'x'; target = 'y' })
        New-Item -ItemType Directory -Force (Join-Path $locked 'runtime.new-0000abcd') | Out-Null
        $run = Invoke-SetupRuntime @('-Action', 'Cleanup', '-App', $locked)
        Write-Host "Cleanup while Setup holds the lock: exit $($run.Code)"
        if ($run.Code -ne 0) { Add-Failure "Cleanup failed while Setup held the lock: $($run.Output -join ' | ')" }
        if (-not (Test-Path -LiteralPath (Join-Path $locked 'runtime.new-0000abcd'))) { Add-Failure "Cleanup removed a staging folder while Setup held the lock" }
    } finally {
        if ($lock) { $lock.Dispose() }
    }
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force
}

if ($failures.Count) {
    $failures | ForEach-Object { Write-Host "FAIL: $_" -ForegroundColor Red }
    throw "$($failures.Count) parts check(s) failed"
}
Write-Host 'Every parts check passed.'
exit 0
