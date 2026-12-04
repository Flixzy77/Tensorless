// inject_winhttp.exe: imports sl.interposer.dll (fake) and winhttp.dll like Cyberpunk2077.exe; with the Tensorless
// winhttp.dll next to it, DLSS must be reported supported and WinHTTP must keep working.
#include <windows.h>
#include <winhttp.h>
#include <cstdint>
#include <cstdio>
extern "C" __declspec(dllimport) int slIsFeatureSupported(uint32_t feature, const void*);

int main()
{
    char path[MAX_PATH];
    GetModuleFileNameA(GetModuleHandleA("winhttp.dll"), path, MAX_PATH);
    printf("winhttp loaded from: %s\n", path);
    printf("WinHttpCheckPlatform: %d\n", WinHttpCheckPlatform());
    HINTERNET h = WinHttpOpen(L"test", WINHTTP_ACCESS_TYPE_NO_PROXY, nullptr, nullptr, 0);
    printf("WinHttpOpen: %s\n", h ? "ok" : "FAILED");
    if (h)
        WinHttpCloseHandle(h);
    printf("slIsFeatureSupported(DLSS) = %d (0 = supported)\n", slIsFeatureSupported(0, nullptr));
    return 0;
}
