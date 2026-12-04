// Stand-in for sl.interposer.dll in the injection test: DLSS is never supported here.
#include <cstdint>
#include <cstring>
extern "C" __declspec(dllexport) int slIsFeatureSupported(uint32_t feature, const void*) { return feature == 0 ? 7 : 0; }
extern "C" __declspec(dllexport) int slGetFeatureFunction(uint32_t, const char*, void*& fn) { fn = nullptr; return 31; }
extern "C" __declspec(dllexport) int slGetNativeInterface(void* p, void** out) { *out = p; return 0; }
