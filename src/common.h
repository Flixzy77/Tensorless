// Tensorless - Model E upscaler for Cyberpunk 2077 on GTX 16 cards (test build).
#pragma once
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <cstdint>
#include <string>

namespace gtx {
extern HMODULE g_self;         // this DLL (set in DllMain)
void log(const char* fmt, ...);
std::wstring module_dir();     // folder of this DLL
std::wstring module_path();    // full path of this DLL

struct UiState
{
    bool menu = false;
    int sel = 0;
    bool modelE = true;        // false: the game's original FSR
    float jitterSign = 1.0f;
    float mvSign = 1.0f;
    int outKernel = 0;         // 0 auto, 1 fast, 2 mid, 3 full
    bool hud = true;
    int textLevel = 1;         // panel text brightness step (old compute panel)
    int perf = 1;              // performance overlay: 0 off, 1 compact, 2 detailed
    int mvUnits = 0;           // motion vectors: 0 auto, 1 normalized (x size), 2 normalized (x size/2), 3 pixels
    bool int8 = true;          // int8 encoder layers e2-e4 (DP4A) where the build has their calibration
    bool mvLowRes = true;      // render-size motion vectors through NVIDIA's mvlo input kernel (no nearest upscale)
    bool directOut = true;     // the network writes the game's output texture itself (no copy pass) when possible
    bool ownKernels = true;    // Tensorless' own kernels where there are some (encoder conv3x3), else the translated ones
    float uiScale = 1.0f;
};

// redirects the main executable's import of dll!fn to hook; returns the original (null: not imported)
void* patch_import(const char* dll, const char* fn, void* hook);
}  // namespace gtx
