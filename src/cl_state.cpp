// Tensorless: tracking and restoring the game's command-list state around our upscale call (see cl_state.h).
#include "cl_state.h"
#include "common.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>


namespace clstate {
namespace {

// one slot per command list, never freed (games create a fixed set of lists); the recording thread of a list is the
// only writer of its slot, so no lock is needed once the slot exists
struct Slot
{
    std::atomic<void*> key{nullptr};
    State st;
};
constexpr uint32_t kSlots = 1024;
Slot g_slots[kSlots];

State* find(void* list, bool create)
{
    uint32_t h = (uint32_t)(((uintptr_t)list >> 4) * 2654435761u) & (kSlots - 1);
    for (uint32_t i = 0; i < kSlots; ++i, h = (h + 1) & (kSlots - 1))
    {
        void* k = g_slots[h].key.load(std::memory_order_acquire);
        if (k == list)
            return &g_slots[h].st;
        if (!k)
        {
            if (!create)
                return nullptr;
            void* expected = nullptr;
            if (g_slots[h].key.compare_exchange_strong(expected, list, std::memory_order_acq_rel))
                return &g_slots[h].st;
            if (expected == list)
                return &g_slots[h].st;
        }
    }
    return nullptr;   // table full: this list is not tracked
}

void clear(State& s, ID3D12PipelineState* pso)
{
    s.nheaps = 0, s.heaps[0] = s.heaps[1] = nullptr;
    s.crs = s.grs = nullptr;
    s.pso = pso, s.so = nullptr, s.soLast = false;
    s.cmask = s.gmask = 0;
}

void set_root(State& s, bool compute, UINT idx, uint8_t type, uint64_t v)
{
    if (idx >= 32)
    {
        s.valid = false;   // more root parameters than we keep: no restore for this list until its next Reset
        return;
    }
    Root& r = (compute ? s.cr : s.gr)[idx];
    r.type = type, r.v = v, r.nconst = 0;
    (compute ? s.cmask : s.gmask) |= 1ull << idx;
}

void set_consts(State& s, bool compute, UINT idx, UINT n, const void* src, UINT off)
{
    if (idx >= 32 || off + n > 32)
    {
        s.valid = false;
        return;
    }
    Root& r = (compute ? s.cr : s.gr)[idx];
    uint64_t& mask = compute ? s.cmask : s.gmask;
    if (r.type != 5 || !(mask & (1ull << idx)))
        r.type = 5, r.nconst = 0;
    memcpy(r.c + off, src, n * 4);
    r.nconst = (uint8_t)std::max<UINT>(r.nconst, off + n);
    mask |= 1ull << idx;
}

using List = ID3D12GraphicsCommandList;
using ResetFn = HRESULT(STDMETHODCALLTYPE*)(List*, ID3D12CommandAllocator*, ID3D12PipelineState*);
using ClearStateFn = void(STDMETHODCALLTYPE*)(List*, ID3D12PipelineState*);
using SetPsoFn = void(STDMETHODCALLTYPE*)(List*, ID3D12PipelineState*);
using SetHeapsFn = void(STDMETHODCALLTYPE*)(List*, UINT, ID3D12DescriptorHeap* const*);
using SetRsFn = void(STDMETHODCALLTYPE*)(List*, ID3D12RootSignature*);
using SetTableFn = void(STDMETHODCALLTYPE*)(List*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE);
using SetConstFn = void(STDMETHODCALLTYPE*)(List*, UINT, UINT, UINT);
using SetConstsFn = void(STDMETHODCALLTYPE*)(List*, UINT, UINT, const void*, UINT);
using SetViewFn = void(STDMETHODCALLTYPE*)(List*, UINT, D3D12_GPU_VIRTUAL_ADDRESS);
using SetSoFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList4*, ID3D12StateObject*);

ResetFn oReset;
ClearStateFn oClearState;
SetPsoFn oSetPso;
SetHeapsFn oSetHeaps;
SetRsFn oSetCRs, oSetGRs;
SetTableFn oSetCTable, oSetGTable;
SetConstFn oSetCConst, oSetGConst;
SetConstsFn oSetCConsts, oSetGConsts;
SetViewFn oSetCCbv, oSetGCbv, oSetCSrv, oSetGSrv, oSetCUav, oSetGUav;
SetSoFn oSetSo;

HRESULT STDMETHODCALLTYPE hkReset(List* l, ID3D12CommandAllocator* a, ID3D12PipelineState* p)
{
    const HRESULT hr = oReset(l, a, p);
    if (State* s = find(l, true))
    {
        clear(*s, p);
        s->valid = SUCCEEDED(hr);
    }
    return hr;
}
void STDMETHODCALLTYPE hkClearState(List* l, ID3D12PipelineState* p)
{
    oClearState(l, p);
    if (State* s = find(l, false))
        clear(*s, p);
}
void STDMETHODCALLTYPE hkSetPso(List* l, ID3D12PipelineState* p)
{
    oSetPso(l, p);
    if (State* s = find(l, false))
        s->pso = p, s->soLast = false;
}
void STDMETHODCALLTYPE hkSetSo(ID3D12GraphicsCommandList4* l, ID3D12StateObject* so)
{
    oSetSo(l, so);
    if (State* s = find((List*)l, false))
        s->so = so, s->soLast = true;
}
void STDMETHODCALLTYPE hkSetHeaps(List* l, UINT n, ID3D12DescriptorHeap* const* h)
{
    oSetHeaps(l, n, h);
    if (State* s = find(l, false))
    {
        if (n > 2)
            s->valid = false;
        s->nheaps = std::min<UINT>(n, 2);
        for (UINT i = 0; i < s->nheaps; ++i)
            s->heaps[i] = h[i];
    }
}
void STDMETHODCALLTYPE hkSetCRs(List* l, ID3D12RootSignature* rs)
{
    oSetCRs(l, rs);
    if (State* s = find(l, false))
    {
        if (rs != s->crs)
            s->cmask = 0;   // a different root signature drops the root arguments
        s->crs = rs;
    }
}
void STDMETHODCALLTYPE hkSetGRs(List* l, ID3D12RootSignature* rs)
{
    oSetGRs(l, rs);
    if (State* s = find(l, false))
    {
        if (rs != s->grs)
            s->gmask = 0;
        s->grs = rs;
    }
}
#define VIEW_HOOK(NAME, ORIG, COMPUTE, TYPE)                                                                          \
    void STDMETHODCALLTYPE NAME(List* l, UINT i, D3D12_GPU_VIRTUAL_ADDRESS va)                                        \
    {                                                                                                                 \
        ORIG(l, i, va);                                                                                               \
        if (State* s = find(l, false))                                                                                \
            set_root(*s, COMPUTE, i, TYPE, va);                                                                       \
    }
VIEW_HOOK(hkSetCCbv, oSetCCbv, true, 2)
VIEW_HOOK(hkSetGCbv, oSetGCbv, false, 2)
VIEW_HOOK(hkSetCSrv, oSetCSrv, true, 3)
VIEW_HOOK(hkSetGSrv, oSetGSrv, false, 3)
VIEW_HOOK(hkSetCUav, oSetCUav, true, 4)
VIEW_HOOK(hkSetGUav, oSetGUav, false, 4)
void STDMETHODCALLTYPE hkSetCTable(List* l, UINT i, D3D12_GPU_DESCRIPTOR_HANDLE h)
{
    oSetCTable(l, i, h);
    if (State* s = find(l, false))
        set_root(*s, true, i, 1, h.ptr);
}
void STDMETHODCALLTYPE hkSetGTable(List* l, UINT i, D3D12_GPU_DESCRIPTOR_HANDLE h)
{
    oSetGTable(l, i, h);
    if (State* s = find(l, false))
        set_root(*s, false, i, 1, h.ptr);
}
void STDMETHODCALLTYPE hkSetCConst(List* l, UINT i, UINT v, UINT off)
{
    oSetCConst(l, i, v, off);
    if (State* s = find(l, false))
        set_consts(*s, true, i, 1, &v, off);
}
void STDMETHODCALLTYPE hkSetGConst(List* l, UINT i, UINT v, UINT off)
{
    oSetGConst(l, i, v, off);
    if (State* s = find(l, false))
        set_consts(*s, false, i, 1, &v, off);
}
void STDMETHODCALLTYPE hkSetCConsts(List* l, UINT i, UINT n, const void* p, UINT off)
{
    oSetCConsts(l, i, n, p, off);
    if (State* s = find(l, false))
        set_consts(*s, true, i, n, p, off);
}
void STDMETHODCALLTYPE hkSetGConsts(List* l, UINT i, UINT n, const void* p, UINT off)
{
    oSetGConsts(l, i, n, p, off);
    if (State* s = find(l, false))
        set_consts(*s, false, i, n, p, off);
}

void* patch(void** vt, int idx, void* fn)
{
    void* old = vt[idx];
    if (old == fn)
        return nullptr;
    DWORD p;
    VirtualProtect(&vt[idx], sizeof(void*), PAGE_READWRITE, &p);
    vt[idx] = fn;
    VirtualProtect(&vt[idx], sizeof(void*), p, &p);
    return old;
}

std::mutex g_installMx;
void** g_vt = nullptr;

void replay(List* cl, const Root* r, uint64_t mask, bool compute)
{
    for (UINT i = 0; i < 32; ++i)
    {
        if (!(mask & (1ull << i)))
            continue;
        const Root& x = r[i];
        switch (x.type)
        {
        case 1:
        {
            D3D12_GPU_DESCRIPTOR_HANDLE h{x.v};
            compute ? cl->SetComputeRootDescriptorTable(i, h) : cl->SetGraphicsRootDescriptorTable(i, h);
            break;
        }
        case 2: compute ? cl->SetComputeRootConstantBufferView(i, x.v) : cl->SetGraphicsRootConstantBufferView(i, x.v); break;
        case 3: compute ? cl->SetComputeRootShaderResourceView(i, x.v) : cl->SetGraphicsRootShaderResourceView(i, x.v); break;
        case 4: compute ? cl->SetComputeRootUnorderedAccessView(i, x.v) : cl->SetGraphicsRootUnorderedAccessView(i, x.v); break;
        case 5:
            if (x.nconst)
                compute ? cl->SetComputeRoot32BitConstants(i, x.nconst, x.c, 0)
                        : cl->SetGraphicsRoot32BitConstants(i, x.nconst, x.c, 0);
            break;
        default: break;
        }
    }
}

}  // namespace

void install(ID3D12GraphicsCommandList* cl)
{
    std::lock_guard<std::mutex> lk(g_installMx);
    void** vt = *(void***)cl;
    if (g_vt == vt)
        return;
    if (g_vt)
    {   // a second vtable (another device or a layer): not tracked
        gtx::log("command list state: second vtable %p ignored", (void*)vt);
        return;
    }
    g_vt = vt;
    oReset = (ResetFn)patch(vt, 10, (void*)&hkReset);
    oClearState = (ClearStateFn)patch(vt, 11, (void*)&hkClearState);
    oSetPso = (SetPsoFn)patch(vt, 25, (void*)&hkSetPso);
    oSetHeaps = (SetHeapsFn)patch(vt, 28, (void*)&hkSetHeaps);
    oSetCRs = (SetRsFn)patch(vt, 29, (void*)&hkSetCRs);
    oSetGRs = (SetRsFn)patch(vt, 30, (void*)&hkSetGRs);
    oSetCTable = (SetTableFn)patch(vt, 31, (void*)&hkSetCTable);
    oSetGTable = (SetTableFn)patch(vt, 32, (void*)&hkSetGTable);
    oSetCConst = (SetConstFn)patch(vt, 33, (void*)&hkSetCConst);
    oSetGConst = (SetConstFn)patch(vt, 34, (void*)&hkSetGConst);
    oSetCConsts = (SetConstsFn)patch(vt, 35, (void*)&hkSetCConsts);
    oSetGConsts = (SetConstsFn)patch(vt, 36, (void*)&hkSetGConsts);
    oSetCCbv = (SetViewFn)patch(vt, 37, (void*)&hkSetCCbv);
    oSetGCbv = (SetViewFn)patch(vt, 38, (void*)&hkSetGCbv);
    oSetCSrv = (SetViewFn)patch(vt, 39, (void*)&hkSetCSrv);
    oSetGSrv = (SetViewFn)patch(vt, 40, (void*)&hkSetGSrv);
    oSetCUav = (SetViewFn)patch(vt, 41, (void*)&hkSetCUav);
    oSetGUav = (SetViewFn)patch(vt, 42, (void*)&hkSetGUav);
    ID3D12GraphicsCommandList4* l4 = nullptr;
    if (SUCCEEDED(cl->QueryInterface(IID_PPV_ARGS(&l4))) && l4)
    {
        if (*(void***)l4 == vt)   // same object layout: SetPipelineState1 sits at 75 of the same vtable
            oSetSo = (SetSoFn)patch(vt, 75, (void*)&hkSetSo);
        l4->Release();
    }
    const bool ok = oReset && oClearState && oSetPso && oSetHeaps && oSetCRs && oSetGRs && oSetCTable && oSetGTable &&
                    oSetCConst && oSetGConst && oSetCConsts && oSetGConsts && oSetCCbv && oSetGCbv && oSetCSrv &&
                    oSetGSrv && oSetCUav && oSetGUav;
    gtx::log("command list state: hooks %s (ray tracing pipeline %s)", ok ? "in" : "INCOMPLETE", oSetSo ? "tracked" : "not tracked");
}

bool snapshot(ID3D12GraphicsCommandList* cl, State& out)
{
    const State* s = find(cl, false);
    if (!s || !s->valid)
        return false;
    out = *s;
    return true;
}

void restore(ID3D12GraphicsCommandList* cl, const State& s)
{
    if (!s.valid)
        return;
    if (s.nheaps)
        cl->SetDescriptorHeaps(s.nheaps, s.heaps);
    if (s.grs)
    {   // we never change the graphics root signature, but new heaps leave its tables undefined: set them again
        replay(cl, s.gr, s.gmask, false);
    }
    if (s.crs)
    {
        cl->SetComputeRootSignature(s.crs);
        replay(cl, s.cr, s.cmask, true);
    }
    if (s.soLast && s.so && oSetSo)
    {
        ID3D12GraphicsCommandList4* l4 = nullptr;
        if (SUCCEEDED(cl->QueryInterface(IID_PPV_ARGS(&l4))) && l4)
        {
            l4->SetPipelineState1(s.so);
            l4->Release();
        }
    }
    else if (s.pso)
        cl->SetPipelineState(s.pso);
}

}  // namespace clstate
