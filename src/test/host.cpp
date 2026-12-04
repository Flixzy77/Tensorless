// host.exe SEQ_DIR OUT_FILE: plays a game to amd_fidelityfx_upscaler_dx12.dll in its folder (the Tensorless DLL, with
// the game's original next to it as *.original.dll): FSR upscaler context on the NVIDIA adapter, the frames of
// tools/make_seq.py (render-size HDR color, render-size motion vectors in pixels), output of the last frame to OUT_FILE.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include "ffx_api.h"
#include "ffx_upscale.h"
#include "dx12/ffx_api_dx12.h"
#include <cstdio>
#include <string>
#include <vector>

#define CHECK(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) { printf("FAILED %s: 0x%08lx\n", #x, (unsigned long)hr_); return 1; } } while (0)

static std::vector<char> rd(const std::string& p)
{
    std::vector<char> v;
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) return v;
    fseek(f, 0, SEEK_END);
    v.resize(ftell(f));
    fseek(f, 0, SEEK_SET);
    fread(v.data(), 1, v.size(), f);
    fclose(f);
    return v;
}

int main(int argc, char** argv)
{
    if (argc < 3) { printf("usage: host SEQ_DIR OUT_FILE\n"); return 2; }
    const std::string seq = argv[1];
    unsigned wr, hr, wo, ho, frames;
    float mvx, mvy;
    FILE* m = fopen((seq + "/meta.txt").c_str(), "r");
    if (!m || fscanf(m, "%u %u %u %u %u %f %f", &wr, &hr, &wo, &ho, &frames, &mvx, &mvy) != 7) { printf("meta\n"); return 1; }
    std::vector<float> jit(frames * 2);
    for (unsigned i = 0; i < frames; ++i) fscanf(m, "%f %f", &jit[2 * i], &jit[2 * i + 1]);
    fclose(m);

    HMODULE dll = LoadLibraryW(L"amd_fidelityfx_upscaler_dx12.dll");
    if (!dll) { printf("cannot load the DLL (%lu)\n", GetLastError()); return 1; }
    auto create = (PfnFfxCreateContext)GetProcAddress(dll, "ffxCreateContext");
    auto destroy = (PfnFfxDestroyContext)GetProcAddress(dll, "ffxDestroyContext");
    auto dispatch = (PfnFfxDispatch)GetProcAddress(dll, "ffxDispatch");
    auto query = (PfnFfxQuery)GetProcAddress(dll, "ffxQuery");

    IDXGIFactory4* fac = nullptr;
    CHECK(CreateDXGIFactory2(0, IID_PPV_ARGS(&fac)));
    IDXGIAdapter1* ad = nullptr;
    CHECK(fac->EnumAdapters1(0, &ad));
    ID3D12Device* dev = nullptr;
    CHECK(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev)));
    D3D12_COMMAND_QUEUE_DESC qd{};
    ID3D12CommandQueue* q = nullptr;
    CHECK(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)));
    ID3D12CommandAllocator* al = nullptr;
    CHECK(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al)));
    ID3D12GraphicsCommandList* cl = nullptr;
    CHECK(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al, nullptr, IID_PPV_ARGS(&cl)));
    cl->Close();
    ID3D12Fence* fe = nullptr;
    CHECK(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fe)));
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    UINT64 fv = 0;

    auto tex = [&](DXGI_FORMAT f, unsigned w, unsigned h, bool uav, D3D12_RESOURCE_STATES st) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        d.Width = w, d.Height = h, d.DepthOrArraySize = 1, d.MipLevels = 1, d.Format = f, d.SampleDesc.Count = 1;
        d.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
        ID3D12Resource* r = nullptr;
        dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, st, nullptr, IID_PPV_ARGS(&r));
        return r;
    };
    auto buf = [&](UINT64 n, D3D12_HEAP_TYPE t, D3D12_RESOURCE_STATES st) {
        D3D12_HEAP_PROPERTIES hp{t};
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        d.Width = n, d.Height = 1, d.DepthOrArraySize = 1, d.MipLevels = 1, d.SampleDesc.Count = 1;
        d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ID3D12Resource* r = nullptr;
        dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, st, nullptr, IID_PPV_ARGS(&r));
        return r;
    };
    const D3D12_RESOURCE_STATES READ = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    ID3D12Resource* color = tex(DXGI_FORMAT_R16G16B16A16_FLOAT, wr, hr, false, READ);
    ID3D12Resource* mv = tex(DXGI_FORMAT_R16G16_FLOAT, wr, hr, false, READ);
    ID3D12Resource* depth = tex(DXGI_FORMAT_R32_FLOAT, wr, hr, false, READ);
    ID3D12Resource* out = tex(DXGI_FORMAT_R16G16B16A16_FLOAT, wo, ho, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    const UINT pitchC = (wr * 8 + 255) & ~255u, pitchM = (wr * 4 + 255) & ~255u, pitchO = (wo * 8 + 255) & ~255u;
    ID3D12Resource* upC = buf((UINT64)pitchC * hr, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    ID3D12Resource* upM = buf((UINT64)pitchM * hr, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    ID3D12Resource* rb = buf((UINT64)pitchO * ho, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

    auto submit = [&]() {
        cl->Close();
        ID3D12CommandList* l[] = {cl};
        q->ExecuteCommandLists(1, l);
        q->Signal(fe, ++fv);
        fe->SetEventOnCompletion(fv, ev);
        WaitForSingleObject(ev, 30000);
        if (dev->GetDeviceRemovedReason() != S_OK) { printf("DEVICE REMOVED 0x%08lx\n", (unsigned long)dev->GetDeviceRemovedReason()); exit(1); }
        al->Reset();
        cl->Reset(al, nullptr);
    };
    auto barrier = [&](ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
        D3D12_RESOURCE_BARRIER x{};
        x.Transition.pResource = r, x.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        x.Transition.StateBefore = a, x.Transition.StateAfter = b;
        cl->ResourceBarrier(1, &x);
    };
    auto copyTex = [&](ID3D12Resource* t, ID3D12Resource* up, DXGI_FORMAT f, unsigned w, unsigned h, UINT pitch) {
        D3D12_TEXTURE_COPY_LOCATION d{}, s{};
        d.pResource = t, d.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        s.pResource = up, s.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        s.PlacedFootprint.Footprint = {f, w, h, 1, pitch};
        cl->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr);
    };
    al->Reset();
    cl->Reset(al, nullptr);

    // motion vectors: constant, render pixels, previous - current (zero on frame 0 is not needed: reset clears history)
    {
        char* p = nullptr;
        upM->Map(0, nullptr, (void**)&p);
        for (unsigned y = 0; y < hr; ++y)
            for (unsigned x = 0; x < wr; ++x)
            {
                unsigned short* px = (unsigned short*)(p + y * pitchM + x * 4);
                px[0] = _cvtss_sh(mvx, 0), px[1] = _cvtss_sh(mvy, 0);
            }
        upM->Unmap(0, nullptr);
        barrier(mv, READ, D3D12_RESOURCE_STATE_COPY_DEST);
        copyTex(mv, upM, DXGI_FORMAT_R16G16_FLOAT, wr, hr, pitchM);
        barrier(mv, D3D12_RESOURCE_STATE_COPY_DEST, READ);
        submit();
    }

    ffxCreateBackendDX12Desc be{};
    be.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12;
    be.device = dev;
    ffxCreateContextDescUpscale cu{};
    cu.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
    cu.header.pNext = &be.header;
    cu.flags = FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE | FFX_UPSCALE_ENABLE_AUTO_EXPOSURE;
    cu.maxRenderSize = {wr, hr};
    cu.maxUpscaleSize = {wo, ho};
    ffxContext ctx = nullptr;
    ffxReturnCode_t rc = create(&ctx, &cu.header, nullptr);
    printf("create rc %u\n", rc);
    if (rc) return 1;
    int phases = 0;
    ffxQueryDescUpscaleGetJitterPhaseCount qp{};
    qp.header.type = FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTERPHASECOUNT;
    qp.renderWidth = wr, qp.displayWidth = wo, qp.pOutPhaseCount = &phases;
    printf("query rc %u, jitter phases %d\n", query(&ctx, &qp.header), phases);

    LARGE_INTEGER f0, f1, fq;
    QueryPerformanceFrequency(&fq);
    QueryPerformanceCounter(&f0);
    for (unsigned n = 0; n < frames; ++n)
    {
        std::vector<char> c = rd(seq + "/color_" + (n < 10 ? "0" : "") + std::to_string(n) + ".bin");
        if (c.size() != (size_t)wr * hr * 8) { printf("frame %u missing\n", n); return 1; }
        char* p = nullptr;
        upC->Map(0, nullptr, (void**)&p);
        for (unsigned y = 0; y < hr; ++y) memcpy(p + y * pitchC, c.data() + (size_t)y * wr * 8, wr * 8);
        upC->Unmap(0, nullptr);
        barrier(color, READ, D3D12_RESOURCE_STATE_COPY_DEST);
        copyTex(color, upC, DXGI_FORMAT_R16G16B16A16_FLOAT, wr, hr, pitchC);
        barrier(color, D3D12_RESOURCE_STATE_COPY_DEST, READ);
        ffxDispatchDescUpscale d{};
        d.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
        d.commandList = cl;
        d.color = ffxApiGetResourceDX12(color, FFX_API_RESOURCE_STATE_COMPUTE_READ);
        d.depth = ffxApiGetResourceDX12(depth, FFX_API_RESOURCE_STATE_COMPUTE_READ);
        d.motionVectors = ffxApiGetResourceDX12(mv, FFX_API_RESOURCE_STATE_COMPUTE_READ);
        d.output = ffxApiGetResourceDX12(out, FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
        d.jitterOffset = {jit[2 * n], jit[2 * n + 1]};
        d.motionVectorScale = {1.0f, 1.0f};
        d.renderSize = {wr, hr};
        d.upscaleSize = {wo, ho};
        d.frameTimeDelta = 16.7f;
        d.preExposure = 1.0f;
        d.reset = n == 0;
        d.cameraNear = 0.1f, d.cameraFar = 1000.0f, d.cameraFovAngleVertical = 1.0f, d.viewSpaceToMetersFactor = 1.0f;
        rc = dispatch(&ctx, &d.header);
        if (rc) { printf("dispatch rc %u\n", rc); return 1; }
        submit();
    }
    QueryPerformanceCounter(&f1);
    printf("%u frames, %.1f ms per frame (wall, with uploads)\n", frames, (f1.QuadPart - f0.QuadPart) * 1000.0 / fq.QuadPart / frames);
    barrier(out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    {
        D3D12_TEXTURE_COPY_LOCATION d{}, s{};
        d.pResource = rb, d.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        d.PlacedFootprint.Footprint = {DXGI_FORMAT_R16G16B16A16_FLOAT, wo, ho, 1, pitchO};
        s.pResource = out, s.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        cl->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr);
    }
    submit();
    char* p = nullptr;
    rb->Map(0, nullptr, (void**)&p);
    FILE* o = fopen(argv[2], "wb");
    for (unsigned y = 0; y < ho; ++y) fwrite(p + (size_t)y * pitchO, 1, wo * 8, o);
    fclose(o);
    rb->Unmap(0, nullptr);
    printf("destroy rc %u\n", destroy(&ctx, nullptr));
    printf("ok\n");
    return 0;
}
