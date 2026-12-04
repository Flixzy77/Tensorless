// inject_test.exe: imports sl.interposer.dll (fake_sl.dll renamed) and winmm.dll like Cyberpunk2077.exe. With the
// Tensorless winmm.dll next to it, DLSS must be reported supported and winmm functions must still work.
#include <windows.h>
#include <cstdint>
#include <cstdio>
extern "C" __declspec(dllimport) int slIsFeatureSupported(uint32_t feature, const void*);
extern "C" __declspec(dllimport) int slGetFeatureFunction(uint32_t, const char*, void*& fn);
extern "C" __declspec(dllimport) int slGetNativeInterface(void* p, void** out);

int main()
{
    char path[MAX_PATH];
    GetModuleFileNameA(GetModuleHandleA("winmm.dll"), path, MAX_PATH);
    printf("winmm loaded from: %s\n", path);
    DWORD t0 = timeGetTime();
    Sleep(50);
    printf("timeGetTime works: %s (%lu ms)\n", timeGetTime() - t0 >= 40 ? "yes" : "NO", timeGetTime() - t0);
    printf("timeBeginPeriod: %u\n", timeBeginPeriod(1));
    timeEndPeriod(1);
    printf("slIsFeatureSupported(DLSS) = %d (0 = supported)\n", slIsFeatureSupported(0, nullptr));
    printf("slIsFeatureSupported(other) = %d\n", slIsFeatureSupported(5, nullptr));
    void* fn = nullptr;
    printf("slGetFeatureFunction(DLSS, slDLSSSetOptions) = %d, %s\n", slGetFeatureFunction(0, "slDLSSSetOptions", fn),
           fn ? "function" : "null");
    void* n = nullptr;
    slGetNativeInterface(&n, &n);
    return 0;
}
