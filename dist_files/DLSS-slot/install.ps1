# Tensorless test build (DLSS slot) - install. Tensorless goes in as a system DLL name the game loads at start-up and
# forwards everything to the real DLL (like HelixSR's file-name choice). Automatic: the first free name of
# winhttp.dll, version.dll, winmm.dll, dxgi.dll (names used by other mods - RED4ext, CET, ... - are skipped).
#   powershell -ExecutionPolicy Bypass -File install.ps1 [-Name winhttp.dll] [-Game "C:\...\Cyberpunk 2077"]
param([string]$Game = "C:\Program Files (x86)\Steam\steamapps\common\Cyberpunk 2077",
      [ValidateSet("Auto", "winhttp.dll", "version.dll", "winmm.dll", "dxgi.dll")][string]$Name = "Auto")
$ErrorActionPreference = "Stop"
$bin = Join-Path $Game "bin\x64"
$order = "winhttp.dll", "version.dll", "winmm.dll", "dxgi.dll"
if (-not (Test-Path (Join-Path $bin "Cyberpunk2077.exe"))) { throw "Cyberpunk2077.exe not found in $bin - pass -Game" }
if (Get-Process Cyberpunk2077 -ErrorAction SilentlyContinue) { throw "Close the game first." }
function Test-Ours($p) { (Test-Path $p) -and (Select-String -Path $p -Pattern "TensorlessHook" -SimpleMatch -Quiet) }

# earlier Tensorless test builds (any file name, and the ASI plugin)
$removedWinmm = $false
foreach ($n in $order) {
    $p = Join-Path $bin $n
    if (Test-Ours $p) { Remove-Item $p -Force; Write-Host "Removed an older Tensorless $n"; if ($n -eq "winmm.dll") { $removedWinmm = $true } }
}
foreach ($x in "plugins\Tensorless.asi", "plugins\Tensorless", "plugins\Tensorless.ini", "plugins\Tensorless.log") {
    $p = Join-Path $bin $x
    if (Test-Path $p) { Remove-Item $p -Recurse -Force }
}

if ($Name -eq "Auto") {
    $Name = $order | Where-Object { -not (Test-Path (Join-Path $bin $_)) } | Select-Object -First 1
    if (-not $Name) { throw "All of $($order -join ', ') are used by other mods - pass -Name after freeing one." }
} elseif (Test-Path (Join-Path $bin $Name)) {
    throw "$Name is already used by another mod in $bin - pick another -Name."
}
Copy-Item (Join-Path $PSScriptRoot "proxy\$Name") $bin -Force
Copy-Item (Join-Path $PSScriptRoot "Tensorless") $bin -Recurse -Force
Set-Content (Join-Path $bin "Tensorless\proxy.txt") $Name -Encoding ascii
Write-Host "Installed as $Name in $bin. In the game choose DLSS Super Resolution. Insert opens the menu."
if ($removedWinmm -and (Test-Path (Join-Path $Game "red4ext\RED4ext.dll"))) {
    Write-Host "NOTE: RED4ext's winmm.dll was replaced by an older Tensorless build - redeploy RED4ext in Vortex." -ForegroundColor Yellow
}
