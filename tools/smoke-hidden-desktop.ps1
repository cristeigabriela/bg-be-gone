<#
.SYNOPSIS
  Start bg-be-gone from this checkout on a hidden desktop, and check it works.

.DESCRIPTION
  The window opens on a desktop of its own (tools\HiddenDesktop.cs), so it
  never takes the focus or covers the screen. It gets its own single-instance
  id, and its settings, models, logs and temp files go to -Scratch, so a
  bg-be-gone already running, and its folders, are left alone. It shares the
  clipboard with the user's desktop: nothing here pastes.

  -Run Ready waits for the worker's "ready" (BGBG_SELFTEST), as
  packaging\test-windows-launch.ps1 does for an install.

  -Run Generate opens -Image, runs Generate once with -Model (BGBG_AUTOGEN),
  copies the result to -Scratch\result.png, then closes the window as its
  close button does. The worker runs under tools\trace_worker.py, so
  -Scratch\trace.jsonl holds every line each way. Two runs, before and after
  a change, compare with: trace_worker.py --compare A B --root A_TMP B_TMP

.PARAMETER Python
  The window's Python: one with GTK 4, libadwaita 1.7 and PyGObject.

.PARAMETER WorkerPython
  The worker's Python: one with the worker's packages (onnxruntime, rembg).

.PARAMETER Scratch
  A folder for this run alone. It is emptied first.

.PARAMETER ModelCache
  Where rembg keeps its models (U2NET_HOME), kept across runs: without it,
  each run downloads -Model again, and two runs' traces differ in that.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Python,
    [Parameter(Mandatory = $true)][string]$WorkerPython,
    [Parameter(Mandatory = $true)][string]$Scratch,
    [ValidateSet('Ready', 'Generate')][string]$Run = 'Ready',
    [string]$Image,
    [string]$Model = 'silueta',
    [string]$ModelCache,
    [int]$TimeoutSeconds = 600
)

$ErrorActionPreference = 'Stop'
if ($Run -eq 'Generate' -and -not $Image) { throw '-Run Generate needs -Image' }
$repo = Split-Path -Parent $PSScriptRoot
Add-Type -Path (Join-Path $PSScriptRoot 'HiddenDesktop.cs')

if (Test-Path -LiteralPath $Scratch) { Remove-Item -LiteralPath $Scratch -Recurse -Force }
$appData = Join-Path $Scratch 'localappdata'
$tmp = Join-Path $Scratch 'tmp'
New-Item -ItemType Directory -Force (Join-Path $appData 'bg-be-gone\config'), $tmp | Out-Null

# This process's environment is what the app inherits. What one -Run sets
# goes first, so a run after another in the same PowerShell isn't the other's.
foreach ($name in 'BGBG_SELFTEST', 'BGBG_AUTOGEN', 'BGBG_WORKER', 'BGBG_TRACE', 'U2NET_HOME') {
    Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
}
$env:LOCALAPPDATA = $appData
$env:XDG_CONFIG_HOME = Join-Path $Scratch 'xdg-config'
$env:XDG_CACHE_HOME = Join-Path $Scratch 'xdg-cache'
$env:BGBG_APP_ID = "io.github.cristeigabriela.BgBeGone.Smoke$PID"
$env:BGBG_TMPDIR = $tmp
$env:BGBG_VENV_PYTHON = $WorkerPython
if ($ModelCache) { $env:U2NET_HOME = $ModelCache }
$log = Join-Path $appData 'bg-be-gone\bg-be-gone-worker.log'
$result = Join-Path $Scratch 'selftest.json'
$trace = Join-Path $Scratch 'trace.jsonl'
if ($Run -eq 'Ready') {
    $env:BGBG_SELFTEST = $result
} else {
    $env:BGBG_AUTOGEN = '1'
    $env:BGBG_WORKER = Join-Path $repo 'tools\trace_worker.py'
    $env:BGBG_TRACE = $trace
    # The Custom subject is what lets the Model row name any model.
    $settings = @{ subject = 'custom'; model = $Model } | ConvertTo-Json
    [IO.File]::WriteAllText((Join-Path $appData 'bg-be-gone\config\settings.json'), $settings)
}

function Show-WorkerLog {
    if (Test-Path -LiteralPath $log) { Write-Host "--- $log"; Get-Content -LiteralPath $log -Tail 40 }
}

# The reply that ends the Generate, once the trace holds one.
function Get-GenerateEnd {
    if (-not (Test-Path -LiteralPath $trace)) { return $null }
    foreach ($entry in Get-Content -LiteralPath $trace -Encoding UTF8) {
        $passed = $entry | ConvertFrom-Json
        if ($passed.to -ne 'window') { continue }
        $reply = try { $passed.line | ConvertFrom-Json } catch { $null }
        if ($reply -and $reply.type -in @('done_single', 'error')) { return $reply }
    }
    return $null
}

$quote = { param($s) '"' + $s + '"' }
$command = @(& $quote $Python; '-X'; 'utf8'; & $quote (Join-Path $repo 'src\bgbg\app.py'))
if ($Image) { $command += & $quote $Image }
$desktop = New-Object BgBeGone.HiddenDesktop "bgbg-smoke-$PID"
try {
    $appPid = $desktop.Start(($command -join ' '), $repo)
    $app = Get-Process -Id $appPid
    $null = $app.Handle      # held from now, so its exit code can be read once it ends
    Write-Host "==> started pid $appPid on desktop $($desktop.Name)"
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    if ($Run -eq 'Ready') {
        while (-not (Test-Path -LiteralPath $result)) {
            if ((Get-Date) -gt $deadline -or $app.HasExited) {
                Show-WorkerLog
                throw "No self-test result within $TimeoutSeconds s (app exited: $($app.HasExited))"
            }
            Start-Sleep -Seconds 1   # polling a file another process writes; no event to wait on
        }
        $outcome = Get-Content -LiteralPath $result -Raw -Encoding UTF8 | ConvertFrom-Json
        if (-not $outcome.ok) { Show-WorkerLog; throw "The worker did not start: $($outcome.error)" }
        Write-Host "==> ready: providers=$($outcome.ready.providers -join ', ') seg=$($outcome.ready.seg)"
    } else {
        while (-not ($end = Get-GenerateEnd)) {
            if ((Get-Date) -gt $deadline -or $app.HasExited) {
                Show-WorkerLog
                throw "No Generate result within $TimeoutSeconds s (app exited: $($app.HasExited))"
            }
            Start-Sleep -Seconds 1   # polling the trace another process writes
        }
        if ($end.type -eq 'error') { Show-WorkerLog; throw "Generate failed: $($end.message)" }
        Copy-Item -LiteralPath $end.output -Destination (Join-Path $Scratch 'result.png')
        Write-Host "==> Generate done in $($end.seconds) s on $($end.device.label)"
        Write-Host "==> closing: asked $($desktop.Close($appPid)) window(s)"
    }
    if (-not $app.WaitForExit(30000)) { throw "The app didn't exit within 30 s of closing" }
    Write-Host "==> exited with code $($app.ExitCode)"
} finally {
    if ($app -and -not $app.HasExited) { Stop-Process -Id $appPid -Force }
    $desktop.Dispose()
}
