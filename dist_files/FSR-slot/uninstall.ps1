# Tensorless test build - uninstall: puts the original AMD file back.
#   powershell -ExecutionPolicy Bypass -File uninstall.ps1 [-Game "C:\...\Cyberpunk 2077"]
param([string]$Game = "C:\Program Files (x86)\Steam\steamapps\common\Cyberpunk 2077")
$ErrorActionPreference = "Stop"
$bin = Join-Path $Game "bin\x64"
$orig = Join-Path $bin "amd_fidelityfx_upscaler_dx12.original.dll"
if (Get-Process Cyberpunk2077 -ErrorAction SilentlyContinue) { throw "Close the game first." }
if (-not (Test-Path $orig)) { throw "No amd_fidelityfx_upscaler_dx12.original.dll in $bin - nothing to restore." }
Remove-Item (Join-Path $bin "amd_fidelityfx_upscaler_dx12.dll") -Force
Rename-Item $orig "amd_fidelityfx_upscaler_dx12.dll"
foreach ($x in "Tensorless", "Tensorless.ini", "Tensorless.log") {
    $p = Join-Path $bin $x
    if (Test-Path $p) { Remove-Item $p -Recurse -Force }
}
Write-Host "Restored the original AMD FSR upscaler in $bin."
