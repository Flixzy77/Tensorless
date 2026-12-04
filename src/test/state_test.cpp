// state_test.exe: checks src/cl_state.cpp. A "game" binds its descriptor heap, compute root signature, pipeline, a
// descriptor table and a root constant; then "our work" binds other ones; cl_state restores the snapshot; the game's
// dispatch must then write its constant through its own table. Prints PASS / FAIL (exit code 0 / 1).
#include "../cl_state.h"
#include <d3dcompiler.h>
#include <cstdarg>
#include <cstdio>

namespace gtx {
void log(const char* fmt, ...)
{
    va_list a;
    va_start(a, fmt);
    vprintf(fmt, a);
    va_end(a);
    printf("\n");
}
}  // namespace gtx

static const char* kSrc = R"HLSL(
RWByteAddressBuffer U : register(u0);
cbuffer C : register(b0) { uint v; };
#define RS "DescriptorTable(UAV(u0)), RootConstants(num32BitConstants = 1, b0)"
[RootSignature(RS)] [numthreads(1, 1, 1)] void main() { U.Store(0, v); }
)HLSL";
static const char* kOther = R"HLSL(
RWByteAddressBuffer U : register(u0);
#define RS "CBV(b0), DescriptorTable(UAV(u0))"
[RootSignature(RS)] [numthreads(1, 1, 1)] void main() { U.Store(0, 7u); }
)HLSL";

template <class T> static void rel(T*& p) { if (p) p->Release(), p = nullptr; }

static bool pipeline(ID3D12Device* d, const char* src, ID3D12RootSignature** rs, ID3D12PipelineState** pso)
{
    ID3DBlob *b = nullptr, *e = nullptr;
    if (FAILED(D3DCompile(src, strlen(src), nullptr, nullptr, nullptr, "main", "cs_5_1", 0, 0, &b, &e)))
    {
        printf("compile: %s\n", e ? (const char*)e->GetBufferPointer() : "?");
        return false;
    }
    if (FAILED(d->CreateRootSignature(0, b->GetBufferPointer(), b->GetBufferSize(), IID_PPV_ARGS(rs))))
        return false;
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = *rs;
    pd.CS = {b->GetBufferPointer(), b->GetBufferSize()};
    const bool ok = SUCCEEDED(d->CreateComputePipelineState(&pd, IID_PPV_ARGS(pso)));
    b->Release();
    return ok;
}

static uint32_t run(bool restore)
{
    ID3D12Device* d = nullptr;
    if (FAILED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d))))
        return 0xFFFFFFFF;
    D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT};
    ID3D12CommandQueue* q = nullptr;
    d->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    ID3D12CommandAllocator* al = nullptr;
    d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al));
    ID3D12GraphicsCommandList* cl = nullptr;
    d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al, nullptr, IID_PPV_ARGS(&cl));
    cl->Close();
    clstate::install(cl);

    ID3D12RootSignature *rsG = nullptr, *rsO = nullptr;
    ID3D12PipelineState *psoG = nullptr, *psoO = nullptr;
    if (!pipeline(d, kSrc, &rsG, &psoG) || !pipeline(d, kOther, &rsO, &psoO))
        return 0xFFFFFFFE;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT}, hr{D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, 256, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0},
                           D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
    ID3D12Resource *buf[2] = {}, *rb = nullptr;
    for (auto& b : buf)
        d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                   IID_PPV_ARGS(&b));
    rd.Flags = D3D12_RESOURCE_FLAG_NONE;
    d->CreateCommittedResource(&hr, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb));
    // game heap: slot 0 = buf[0]; our heap: slot 0 = buf[1]
    ID3D12DescriptorHeap* heap[2] = {};
    for (int i = 0; i < 2; ++i)
    {
        D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
        d->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap[i]));
        D3D12_UNORDERED_ACCESS_VIEW_DESC u{DXGI_FORMAT_R32_TYPELESS, D3D12_UAV_DIMENSION_BUFFER};
        u.Buffer.NumElements = 64, u.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        d->CreateUnorderedAccessView(buf[i], nullptr, &u, heap[i]->GetCPUDescriptorHandleForHeapStart());
    }

    al->Reset();
    cl->Reset(al, nullptr);
    // the game binds its state
    cl->SetDescriptorHeaps(1, &heap[0]);
    cl->SetComputeRootSignature(rsG);
    cl->SetPipelineState(psoG);
    cl->SetComputeRootDescriptorTable(0, heap[0]->GetGPUDescriptorHandleForHeapStart());
    cl->SetComputeRoot32BitConstant(1, 42, 0);
    clstate::State snap;
    const bool known = clstate::snapshot(cl, snap);
    // our work binds other state
    cl->SetDescriptorHeaps(1, &heap[1]);
    cl->SetComputeRootSignature(rsO);
    cl->SetPipelineState(psoO);
    cl->SetComputeRootConstantBufferView(0, buf[1]->GetGPUVirtualAddress());
    cl->SetComputeRootDescriptorTable(1, heap[1]->GetGPUDescriptorHandleForHeapStart());
    cl->Dispatch(1, 1, 1);
    if (restore && known)
        clstate::restore(cl, snap);
    cl->Dispatch(1, 1, 1);   // the game dispatches without binding anything again
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = buf[0];
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    cl->ResourceBarrier(1, &b);
    cl->CopyBufferRegion(rb, 0, buf[0], 0, 256);
    cl->Close();
    ID3D12CommandList* l[] = {cl};
    q->ExecuteCommandLists(1, l);
    ID3D12Fence* f = nullptr;
    d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&f));
    q->Signal(f, 1);
    HANDLE e = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    f->SetEventOnCompletion(1, e);
    WaitForSingleObject(e, 5000);
    uint32_t* p = nullptr;
    rb->Map(0, nullptr, (void**)&p);
    const uint32_t v = p[0];
    rb->Unmap(0, nullptr);
    printf("state known %d, restore %d -> game buffer reads %u, device %s\n", known, restore, v,
           d->GetDeviceRemovedReason() == S_OK ? "ok" : "REMOVED");
    return v;
}

int main()
{
    const uint32_t without = run(false);   // control: without the restore the game's dispatch misses its buffer
    const uint32_t v = run(true);
    const bool pass = v == 42 && without != 42;
    printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
