# Tensorless test build - install. Usage (PowerShell, in this folder):
#   powershell -ExecutionPolicy Bypass -File install.ps1 [-Game "C:\...\Cyberpunk 2077"]
param([string]$Game = "C:\Program Files (x86)\Steam\steamapps\common\Cyberpunk 2077")
$ErrorActionPreference = "Stop"
$bin = Join-Path $Game "bin\x64"
$dll = Join-Path $bin "amd_fidelityfx_upscaler_dx12.dll"
$orig = Join-Path $bin "amd_fidelityfx_upscaler_dx12.original.dll"
if (-not (Test-Path (Join-Path $bin "Cyberpunk2077.exe"))) { throw "Cyberpunk2077.exe not found in $bin - pass -Game" }
if (Get-Process Cyberpunk2077 -ErrorAction SilentlyContinue) { throw "Close the game first." }
if (-not (Test-Path $orig)) {
    $sig = Get-AuthenticodeSignature $dll
    if ($sig.Status -ne "Valid") { throw "amd_fidelityfx_upscaler_dx12.dll is not the signed AMD original ($($sig.Status)). Verify the game files in Steam first." }
    Rename-Item $dll "amd_fidelityfx_upscaler_dx12.original.dll"
    Write-Host "Original kept as amd_fidelityfx_upscaler_dx12.original.dll"
}
Copy-Item (Join-Path $PSScriptRoot "amd_fidelityfx_upscaler_dx12.dll") $bin -Force
Copy-Item (Join-Path $PSScriptRoot "Tensorless") $bin -Recurse -Force
Write-Host "Installed to $bin. In the game choose AMD FSR (Super Resolution). Insert opens the menu."
