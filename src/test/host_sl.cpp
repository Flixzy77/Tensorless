// host_sl.exe SEQ_DIR OUT_FILE: plays a Streamline game to Tensorless.asi in its folder: calls the plugin's Streamline
// hooks as the game would (DLSS supported?, slDLSSSetOptions, tags, constants, slEvaluateFeature) with the frames of
// tools/make_seq.py; output of the last frame to OUT_FILE. No Streamline needed: the hooks run without originals.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <d3d11.h>
#include "sl.h"
#include "sl_dlss.h"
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

    HMODULE dll = LoadLibraryW(L"Tensorless.asi");
    if (!dll) { printf("cannot load the plugin (%lu)\n", GetLastError()); return 1; }
    auto hook = (void* (*)(const char*))GetProcAddress(dll, "TensorlessHook");
    auto isSupported = (PFun_slIsFeatureSupported*)hook("slIsFeatureSupported");
    auto getFn = (PFun_slGetFeatureFunction*)hook("slGetFeatureFunction");
    auto setTags = (PFun_slSetTagForFrame*)hook("slSetTagForFrame");
    auto setConsts = (PFun_slSetConstants*)hook("slSetConstants");
    auto evaluate = (PFun_slEvaluateFeature*)hook("slEvaluateFeature");
    auto freeRes = (PFun_slFreeResources*)hook("slFreeResources");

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
    ID3D12Resource* upM2 = buf((UINT64)pitchM * hr, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);   // per-frame MVs
    ID3D12Resource* upD = buf((UINT64)pitchM * hr, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);    // per-frame depth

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

    struct Token : sl::FrameToken { uint32_t v = 0; operator uint32_t() const override { return v; } } token;
    sl::AdapterInfo ai{};
    printf("DLSS supported: %d\n", (int)isSupported(sl::kFeatureDLSS, ai));
    void* fOpt = nullptr;
    void* fSet = nullptr;
    getFn(sl::kFeatureDLSS, "slDLSSGetOptimalSettings", fOpt);
    getFn(sl::kFeatureDLSS, "slDLSSSetOptions", fSet);
    sl::DLSSOptions opt{};
    opt.mode = sl::DLSSMode::eBalanced;
    opt.outputWidth = wo, opt.outputHeight = ho;
    opt.colorBuffersHDR = sl::Boolean::eTrue;
    sl::DLSSOptimalSettings os{};
    ((PFun_slDLSSGetOptimalSettings*)fOpt)(opt, os);
    printf("optimal render %ux%u\n", os.optimalRenderWidth, os.optimalRenderHeight);
    sl::ViewportHandle vp(0);
    ((PFun_slDLSSSetOptions*)fSet)(vp, opt);
    const unsigned READ_STATE = (unsigned)READ, UAV_STATE = (unsigned)D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    sl::Resource rColor(sl::ResourceType::eTex2d, color, READ_STATE), rMv(sl::ResourceType::eTex2d, mv, READ_STATE),
        rDepth(sl::ResourceType::eTex2d, depth, READ_STATE), rOut(sl::ResourceType::eTex2d, out, UAV_STATE);
    sl::Extent eR{0, 0, wr, hr}, eO{0, 0, wo, ho};
    sl::ResourceTag tags[] = {sl::ResourceTag(&rColor, sl::kBufferTypeScalingInputColor, sl::eValidUntilPresent, &eR),
                              sl::ResourceTag(&rMv, sl::kBufferTypeMotionVectors, sl::eValidUntilPresent, &eR),
                              sl::ResourceTag(&rDepth, sl::kBufferTypeDepth, sl::eValidUntilPresent, &eR),
                              sl::ResourceTag(&rOut, sl::kBufferTypeScalingOutputColor, sl::eValidUntilPresent, &eO)};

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
        // optional per-frame motion vectors (R16G16 render pixels) and depth (R32, inverted) of the sequence
        const std::string nn = std::string(n < 10 ? "0" : "") + std::to_string(n);
        for (int kind = 0; kind < 2; ++kind)
        {
            std::vector<char> d = rd(seq + (kind ? "/depth_" : "/mv_") + nn + ".bin");
            if (d.size() != (size_t)wr * hr * 4)
                continue;
            ID3D12Resource* up = kind ? upD : upM2;
            ID3D12Resource* t = kind ? depth : mv;
            char* q2 = nullptr;
            up->Map(0, nullptr, (void**)&q2);
            for (unsigned y = 0; y < hr; ++y) memcpy(q2 + y * pitchM, d.data() + (size_t)y * wr * 4, wr * 4);
            up->Unmap(0, nullptr);
            barrier(t, READ, D3D12_RESOURCE_STATE_COPY_DEST);
            copyTex(t, up, kind ? DXGI_FORMAT_R32_FLOAT : DXGI_FORMAT_R16G16_FLOAT, wr, hr, pitchM);
            barrier(t, D3D12_RESOURCE_STATE_COPY_DEST, READ);
        }
        token.v = n;
        setTags(token, vp, tags, 4, (sl::CommandBuffer*)cl);
        sl::Constants k{};
        k.jitterOffset = sl::float2(jit[2 * n], jit[2 * n + 1]);
        k.mvecScale = sl::float2(1.0f / wr, 1.0f / hr);     // motion in render pixels -> normalized
        k.reset = n == 0 ? sl::Boolean::eTrue : sl::Boolean::eFalse;
        k.depthInverted = sl::Boolean::eTrue;
        k.cameraMotionIncluded = sl::Boolean::eTrue;
        k.motionVectors3D = sl::Boolean::eFalse;
        setConsts(k, token, vp);
        const sl::BaseStructure* inputs[] = {&vp};
        sl::Result r = evaluate(sl::kFeatureDLSS, token, inputs, 1, (sl::CommandBuffer*)cl);
        if (r != sl::Result::eOk) { printf("evaluate %d\n", (int)r); return 1; }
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
    printf("free %d\n", (int)freeRes(sl::kFeatureDLSS, vp));
    printf("ok\n");
    return 0;
}
