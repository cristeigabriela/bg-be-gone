<#
.SYNOPSIS
  Give a stand-in release the parts and records Setup packs besides tools\:
  a worker and app folder, versions.json and parts.json. Then its inventory.

.DESCRIPTION
  bgbegone.iss packs each part from its own folder (the app's release notes
  from share\metainfo too) and each record on its own, and ISCC refuses a
  source that isn't there. The tests that build a
  Setup around tools\ alone (test-setup-pytorch-*.ps1) call this last.
  BgBeGone.Windows.psm1 must be imported.
#>
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Bundle)

$ErrorActionPreference = 'Stop'
$worker = Join-Path $Bundle 'worker'
New-Item -ItemType Directory -Force $worker, (Join-Path $Bundle 'app\src\bgbg') | Out-Null
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'setup-parts\profile-directml.json') (Join-Path $worker 'profile.json')
Set-Content -LiteralPath (Join-Path $worker 'versions.json') -Value '{}' -Encoding ASCII
# The worker part needs a file besides its records.
Set-Content -LiteralPath (Join-Path $worker 'stand-in.txt') -Value 'no worker here' -Encoding ASCII
Set-Content -LiteralPath (Join-Path $Bundle 'app\src\bgbg\stand-in.txt') -Value 'no app here' -Encoding ASCII
# The app's release notes, which Setup packs with the app's part, from share\metainfo.
New-Item -ItemType Directory -Force (Join-Path $Bundle 'share\metainfo') | Out-Null
Set-Content -LiteralPath (Join-Path $Bundle 'share\metainfo\io.github.cristeigabriela.BgBeGone.metainfo.xml') -Value '<component/>' -Encoding ASCII
Set-Content -LiteralPath (Join-Path $Bundle 'versions.json') -Value '{"app": "0.0.0", "variant": "directml"}' -Encoding ASCII
Write-Inventory $worker
Write-PartsManifest -Root $Bundle -App '0.0.0' -Variant directml
Write-Inventory $Bundle
