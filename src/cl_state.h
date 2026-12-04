#pragma once
// Tensorless: the game's command-list state around our upscale call. Streamline restores the state it found after
// slEvaluateFeature (descriptor heaps, root signatures and their arguments, pipeline state); engines rely on that and may
// keep recording without binding them again. We record on the native list, so we track the state ourselves: the
// state-setting methods of the native command list are hooked (all lists share one vtable), each list's last values
// are kept, a snapshot is taken before evaluate and set again after it.
#include <d3d12.h>
#include <cstdint>

namespace clstate {

struct Root
{
    uint8_t type = 0;        // 0 unset, 1 table, 2 CBV, 3 SRV, 4 UAV, 5 32-bit constants
    uint8_t nconst = 0;
    uint64_t v = 0;
    uint32_t c[32] = {};
};

struct State
{
    bool valid = false;      // seen a Reset since the hooks went in, nothing we cannot replay
    UINT nheaps = 0;
    ID3D12DescriptorHeap* heaps[2] = {};
    ID3D12RootSignature* crs = nullptr;
    ID3D12RootSignature* grs = nullptr;
    ID3D12PipelineState* pso = nullptr;
    ID3D12StateObject* so = nullptr;
    bool soLast = false;     // the last pipeline call was SetPipelineState1 (ray tracing state object)
    uint64_t cmask = 0, gmask = 0;
    Root cr[32], gr[32];
};

// hooks the state-setting methods of this command list's vtable (once)
void install(ID3D12GraphicsCommandList* cl);
// copies the tracked state of cl; false if it is not known (list recorded before the hooks, table full)
bool snapshot(ID3D12GraphicsCommandList* cl, State& out);
// sets the snapshot again on cl (heaps, root signatures with their arguments, pipeline state)
void restore(ID3D12GraphicsCommandList* cl, const State& s);

}  // namespace clstate
