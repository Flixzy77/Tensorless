# Tensorless test build (DLSS slot) - uninstall: removes the Tensorless DLL (whatever name it was installed under)
# and its files. Other mods' DLLs are left alone.
#   powershell -ExecutionPolicy Bypass -File uninstall.ps1 [-Game "C:\...\Cyberpunk 2077"]
param([string]$Game = "C:\Program Files (x86)\Steam\steamapps\common\Cyberpunk 2077")
$ErrorActionPreference = "Stop"
$bin = Join-Path $Game "bin\x64"
if (Get-Process Cyberpunk2077 -ErrorAction SilentlyContinue) { throw "Close the game first." }
foreach ($n in "winhttp.dll", "version.dll", "winmm.dll", "dxgi.dll") {
    $p = Join-Path $bin $n
    if ((Test-Path $p) -and (Select-String -Path $p -Pattern "TensorlessHook" -SimpleMatch -Quiet)) { Remove-Item $p -Force; Write-Host "Removed $n" }
}
foreach ($x in "Tensorless", "Tensorless.ini", "Tensorless.log") {
    $p = Join-Path $bin $x
    if (Test-Path $p) { Remove-Item $p -Recurse -Force }
}
Write-Host "Tensorless (DLSS slot) removed from $bin."
