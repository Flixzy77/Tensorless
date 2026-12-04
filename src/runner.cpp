// Tensorless: Model E on D3D12, recorded into the game's command list. Launch plan and weight layout: HelixSR 1.8.1
// lib/model (Apache 2.0, compiled in unchanged); kernels: translated locally from the game's own nvngx_dlss.dll.
#include "runner.h"
#include "kernels_gen.h"
#include "i8_gen.h"
#include "shaders_gen.h"
#ifndef DXGI_FORMAT_DEFINED
#define DXGI_FORMAT_DEFINED 1
#endif
#include "model.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace gtx {
namespace {
const uint32_t RING = 6, DESC_PER_FRAME = 1024, CB_PER_FRAME = 256 * 1024, SKBUF_BYTES = 4u << 20;

inline D3D12_RESOURCE_STATES S(uint32_t v) { return (D3D12_RESOURCE_STATES)v; }
inline uint32_t U(D3D12_RESOURCE_STATES v) { return (uint32_t)v; }

std::vector<uint8_t> read_file(const std::wstring& p)
{
    std::vector<uint8_t> v;
    FILE* f = _wfopen(p.c_str(), L"rb");
    if (!f)
        return v;
    fseek(f, 0, SEEK_END);
    v.resize((size_t)ftell(f));
    fseek(f, 0, SEEK_SET);
    if (!v.empty() && fread(v.data(), 1, v.size(), f) != v.size())
        v.clear();
    fclose(f);
    return v;
}

// own: prefer Tensorless' own kernel for this layer when there is one (src/shaders/conv3x3.hlsl); i8: its int8 variant
const gen::Kernel* find_kernel(const char* name, bool own = false, bool i8 = false)
{
    const gen::Kernel *base = nullptr, *mine = nullptr;
    for (const gen::Kernel& k : gen::kKernels)
        if (!strcmp(k.name, name))
        {
            if (k.own && own && i8 && k.i8)
                return &k;
            if (k.own && own && !k.i8 && !mine)
                mine = &k;
            if (!k.own && !base)
                base = &k;
        }
    return mine ? mine : base;
}

float half_to_float(uint16_t h)
{
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t f;
    if (e == 0)
        f = m ? 0 : s;   // subnormals as 0 (weights of this size are far above them)
    else if (e == 31)
        f = s | 0x7f800000u | (m << 13);
    else
        f = s | ((e + 112) << 23) | (m << 13);
    if (e == 0 && m)
    {
        float v = (float)m / 16777216.0f;   // 2^-24 * m
        return s ? -v : v;
    }
    float v;
    memcpy(&v, &f, 4);
    return v;
}

// int8 weights region of an own conv3x3 layer (same as tools/i8quant.py): input channel i is quantized in the kernel
// with scale sx[i]; W' = W * sx folded per input channel, one scale per output channel, q = round(W' / s)
void i8_region(const uint8_t* w16, uint32_t cin, uint32_t cout, const float* sx, std::vector<uint8_t>& out)
{
    const size_t n = (size_t)cin * 9 * cout;
    std::vector<float> s(cout, 0.0f);
    auto at = [&](uint32_t g, uint32_t t, uint32_t o, uint32_t c) {
        uint16_t h;
        memcpy(&h, w16 + ((((size_t)g * 9 + t) * cout + o) * 8 + c) * 2, 2);
        return half_to_float(h) * sx[g * 8 + c];
    };
    for (uint32_t g = 0; g < cin / 8; ++g)
        for (uint32_t t = 0; t < 9; ++t)
            for (uint32_t o = 0; o < cout; ++o)
                for (uint32_t c = 0; c < 8; ++c)
                    s[o] = std::max(s[o], std::fabs(at(g, t, o, c)));
    for (float& v : s)
        v = v > 0 ? v / 127.0f : 1.0f;
    const size_t base = out.size();
    out.resize(base + n + 4 * cout + 4 * cin);
    for (uint32_t g = 0; g < cin / 8; ++g)
        for (uint32_t t = 0; t < 9; ++t)
            for (uint32_t o = 0; o < cout; ++o)
                for (uint32_t c = 0; c < 8; ++c)
                {
                    const float q = std::nearbyint(at(g, t, o, c) / s[o]);
                    out[base + (((size_t)g * 9 + t) * cout + o) * 8 + c] = (uint8_t)(int8_t)std::clamp(q, -127.0f, 127.0f);
                }
    memcpy(out.data() + base + n, s.data(), 4 * cout);
    for (uint32_t i = 0; i < cin; ++i)
    {
        const float inv = 1.0f / sx[i];
        memcpy(out.data() + base + n + 4 * cout + 4 * i, &inv, 4);
    }
}

DXGI_FORMAT srv_format(DXGI_FORMAT f)
{
    switch (f)
    {
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: return DXGI_FORMAT_R32G32B32A32_FLOAT;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case DXGI_FORMAT_R32G32_TYPELESS: return DXGI_FORMAT_R32G32_FLOAT;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: return DXGI_FORMAT_R10G10B10A2_UNORM;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_R16G16_TYPELESS: return DXGI_FORMAT_R16G16_FLOAT;
    case DXGI_FORMAT_R32_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT: return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_R32G8X24_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    case DXGI_FORMAT_R24G8_TYPELESS:
    case DXGI_FORMAT_D24_UNORM_S8_UINT: return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    case DXGI_FORMAT_R16_TYPELESS:
    case DXGI_FORMAT_D16_UNORM: return DXGI_FORMAT_R16_UNORM;
    default: return f;
    }
}

DXGI_FORMAT uav_format(DXGI_FORMAT f)
{
    switch (f)
    {
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: return DXGI_FORMAT_B8G8R8A8_UNORM;
    default: return srv_format(f);
    }
}

std::wstring data_dir() { return module_dir() + L"Tensorless\\"; }
}  // namespace

bool Runner::fail(const char* what, HRESULT hr)
{
    char b[256];
    snprintf(b, sizeof b, "%s (0x%08lx)", what, (unsigned long)hr);
    error_ = b;
    log("init failed: %s", b);
    return false;
}

ID3D12Resource* Runner::buffer(uint64_t size, D3D12_HEAP_TYPE heap, bool uav, D3D12_RESOURCE_STATES st)
{
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = heap;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = std::max<uint64_t>(256, (size + 255) / 256 * 256);
    d.Height = d.DepthOrArraySize = d.MipLevels = 1;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    d.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
    ID3D12Resource* r = nullptr;
    HRESULT hr = dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, st, nullptr, IID_PPV_ARGS(&r));
    if (FAILED(hr))
        return nullptr;
    state_[r] = st;
    return r;
}

ID3D12Resource* Runner::texture(DXGI_FORMAT fmt, uint32_t w, uint32_t h)
{
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = w;
    d.Height = h;
    d.DepthOrArraySize = d.MipLevels = 1;
    d.Format = fmt;
    d.SampleDesc.Count = 1;
    d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ID3D12Resource* r = nullptr;
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                             IID_PPV_ARGS(&r))))
        return nullptr;
    state_[r] = D3D12_RESOURCE_STATE_COMMON;
    return r;
}

bool Runner::pipeline(const void* cso, size_t n, Pso& out)
{
    if (FAILED(dev_->CreateRootSignature(0, cso, n, IID_PPV_ARGS(&out.rs))))
        return false;
    D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
    d.pRootSignature = out.rs;
    d.CS.pShaderBytecode = cso;
    d.CS.BytecodeLength = n;
    return SUCCEEDED(dev_->CreateComputePipelineState(&d, IID_PPV_ARGS(&out.pso)));
}

bool Runner::init(ID3D12Device* dev, bool hdr, bool depthInverted, uint32_t maxRW, uint32_t maxRH, uint32_t ow,
                  uint32_t oh)
{
    dev_ = dev;
    dev_->AddRef();
    hdr_ = hdr;
    depthInv_ = depthInverted;
    renderW = maxRW, renderH = maxRH, outW = ow, outH = oh;
    log("init: render max %ux%u, output %ux%u, hdr %d, depth inverted %d", maxRW, maxRH, ow, oh, hdr_, depthInv_);
    bcm::Params P;
    P.net = bcm::NetNCHW8;
    P.Wo = ow, P.Ho = oh, P.Wr = maxRW, P.Hr = maxRH;
    bcm::finalize(P);
    const bcm::NetTables& nt = bcm::net_tables(bcm::NetNCHW8);
    for (uint32_t i = 0; i < nt.bufferCount; ++i)
    {
        const uint64_t n = nt.buffers[i].bytes(P);
        ID3D12Resource* r = buffer(n, D3D12_HEAP_TYPE_DEFAULT, true, D3D12_RESOURCE_STATE_COMMON);
        if (!r)
            return fail("buffer");
        bufs_.push_back(r);
        bufSize_.push_back(r->GetDesc().Width);
    }
    iGameColor = bcm::image_index(bcm::NetNCHW8, "GAME_COLOR");
    iGameDepth = bcm::image_index(bcm::NetNCHW8, "GAME_DEPTH");
    iGameMv = bcm::image_index(bcm::NetNCHW8, "GAME_MV");
    iMvRead = bcm::image_index(bcm::NetNCHW8, "MV_HIST_READ");
    iMvWrite = bcm::image_index(bcm::NetNCHW8, "MV_HIST_WRITE");
    iOutput = bcm::image_index(bcm::NetNCHW8, "OUTPUT");
    for (uint32_t i = 0; i < nt.imageCount; ++i)
    {
        const bcm::ImageRole& ir = nt.images[i];
        Img im;
        im.fmt = (DXGI_FORMAT)ir.format;
        if ((int)i == iGameMv)
            im.fmt = DXGI_FORMAT_R16G16_FLOAT, im.res = texture(im.fmt, ow, oh);   // filled by prep from the game's MVs
        else if (!ir.game)
        {
            uint32_t w = 1, h = 1;
            if (ir.size == bcm::SizeOutput)
                w = ow, h = oh;
            else if (ir.size == bcm::SizeOutputEvenH)
                w = ow, h = (oh + 1) / 2 * 2;
            else if (ir.size == bcm::SizeRender)
                w = maxRW, h = maxRH;
            im.res = texture(im.fmt, w, h);
        }
        if (!ir.game || (int)i == iGameMv)
            if (!im.res)
                return fail("texture");
        imgs_.push_back(im);
    }
    if (iGameColor < 0 || iGameMv < 0 || iMvRead < 0 || iMvWrite < 0 || iOutput < 0)
        return fail("image roles");

    // weights: the canonical blob extracted from the game's nvngx_dlss.dll -> NGX upload layout
    std::vector<uint8_t> canon = read_file(data_dir() + L"weights.bin"), blob;
    if (canon.size() != bcm::canonical_bytes())
        return fail("Tensorless\\weights.bin missing or wrong size");
    if (!bcm::build_weight_blob(bcm::NetNCHW8, canon.data(), canon.size(), blob))
        return fail("weight blob");
    {   // int8 weight regions of the own conv3x3 layers (scales from the build's calibration), after the blob
        bcm::PlanOptions po;
        po.hdr = hdr, po.displayResMv = true, po.autoExposure = hdr;
        const std::vector<bcm::Launch> pl = bcm::plan(P, 1, po);
        for (uint32_t i = 0; i < gen::kI8Count; ++i)
        {
            const gen::I8Layer& il = gen::kI8Layers[i];
            for (const bcm::Launch& l : pl)
                if (!strcmp(l.name, il.name))
                    for (const bcm::LaunchBinding& b : l.bindings)
                        if (b.argOffset == 8 && b.kind == bcm::BindWeight &&
                            b.offset + (uint64_t)il.cin * 9 * il.cout * 2 <= blob.size())
                        {
                            // a copy: i8_region appends to blob, which may move its data
                            const std::vector<uint8_t> w16(blob.begin() + b.offset,
                                                           blob.begin() + b.offset + (size_t)il.cin * 9 * il.cout * 2);
                            blob.resize((blob.size() + 255) / 256 * 256);
                            i8Off_[il.name] = (uint32_t)blob.size();
                            i8_region(w16.data(), il.cin, il.cout, il.sx, blob);
                        }
        }
        log("int8 layers: %zu of %u ready", i8Off_.size(), gen::kI8Count);
    }
    wsize_ = blob.size();
    wcpu_ = blob;
    wbuf_ = buffer(wsize_, D3D12_HEAP_TYPE_DEFAULT, false, D3D12_RESOURCE_STATE_COPY_DEST);
    ID3D12Resource* up = buffer(wsize_, D3D12_HEAP_TYPE_UPLOAD, false, D3D12_RESOURCE_STATE_GENERIC_READ);
    if (!wbuf_ || !up)
        return fail("weight buffers");
    wsize_ = wbuf_->GetDesc().Width;
    void* p = nullptr;
    up->Map(0, nullptr, &p);
    memcpy(p, blob.data(), blob.size());
    up->Unmap(0, nullptr);
    {
        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        ID3D12CommandQueue* q = nullptr;
        ID3D12CommandAllocator* al = nullptr;
        ID3D12GraphicsCommandList* cl = nullptr;
        ID3D12Fence* fe = nullptr;
        HRESULT hr = dev_->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
        if (SUCCEEDED(hr)) hr = dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al));
        if (SUCCEEDED(hr)) hr = dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al, nullptr, IID_PPV_ARGS(&cl));
        if (SUCCEEDED(hr)) hr = dev_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fe));
        if (FAILED(hr))
            return fail("upload queue", hr);
        cl->CopyBufferRegion(wbuf_, 0, up, 0, blob.size());
        to(cl, wbuf_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        flush(cl);
        cl->Close();
        ID3D12CommandList* lists[] = {cl};
        q->ExecuteCommandLists(1, lists);
        q->Signal(fe, 1);
        HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        fe->SetEventOnCompletion(1, ev);
        const DWORD waited = WaitForSingleObject(ev, 10000);
        CloseHandle(ev);
        uint64_t freq = 0;
        q->GetTimestampFrequency(&freq);
        tsFreq_ = freq ? (double)freq : 1.0;
        if (waited != WAIT_OBJECT_0 || fe->GetCompletedValue() < 1)
        {   // the upload never finished: keep the objects alive (the GPU may still use them) and give up
            up = nullptr;
            return fail("weight upload did not finish in 10 s");
        }
        fe->Release(), cl->Release(), al->Release(), q->Release();
    }
    up->Release();
    state_.erase(up);

    for (const gen::Kernel& k : gen::kKernels)
    {
        std::vector<uint8_t> c = read_file(data_dir() + L"cso\\" + std::wstring(k.cso, k.cso + strlen(k.cso)));
        if (c.empty())
            return fail((std::string("missing Tensorless\\cso\\") + k.cso).c_str());
        Pso ps;
        if (!pipeline(c.data(), c.size(), ps))
            return fail((std::string("pipeline ") + k.cso).c_str());
        psos_[k.cso] = ps;
    }
    if (!pipeline(kPrepCso, sizeof kPrepCso, prep_) || !pipeline(kBlitCso, sizeof kBlitCso, blit_))
        return fail("helper pipelines");

    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = RING * DESC_PER_FRAME;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(dev_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap_))))
        return fail("descriptor heap");
    inc_ = dev_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    cbRing_ = buffer((uint64_t)RING * CB_PER_FRAME, D3D12_HEAP_TYPE_UPLOAD, false, D3D12_RESOURCE_STATE_GENERIC_READ);
    if (!cbRing_)
        return fail("constant ring");
    cbRing_->Map(0, nullptr, (void**)&cbMap_);
    D3D12_QUERY_HEAP_DESC qh{};
    qh.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qh.Count = RING * 2;
    if (FAILED(dev_->CreateQueryHeap(&qh, IID_PPV_ARGS(&qheap_))))
        return fail("query heap");
    qrb_ = buffer(RING * 2 * 8, D3D12_HEAP_TYPE_READBACK, false, D3D12_RESOURCE_STATE_COPY_DEST);
    if (!qrb_)
        return fail("query readback");
    qrb_->Map(0, nullptr, (void**)&qmap_);
    // frame marks: the GPU writes the number of each finished frame here (WriteBufferImmediate), so a ring slot is
    // only reused once the GPU is done with the frame that used it last
    markRb_ = buffer(256, D3D12_HEAP_TYPE_READBACK, false, D3D12_RESOURCE_STATE_COPY_DEST);
    if (markRb_ && SUCCEEDED(markRb_->Map(0, nullptr, (void**)&markMap_)))
        markMap_[0] = 0;
    skbuf_ = buffer(SKBUF_BYTES, D3D12_HEAP_TYPE_DEFAULT, true, D3D12_RESOURCE_STATE_COMMON);
    if (!skbuf_)
        return fail("split-K scratch");

    // every kernel the planner can pick must be in the table
    bcm::PlanOptions o;
    o.hdr = hdr_, o.autoExposure = hdr_;
    for (int disp = 0; disp < 2; ++disp)   // display-size (mvhi) and render-size (mvlo) motion vectors
        for (uint32_t n = 0; n < 2; ++n)
        {
            o.displayResMv = disp != 0;
            for (const bcm::Launch& l : bcm::plan(P, n, o))
                if (!find_kernel(l.name))
                    return fail((std::string("no kernel for ") + l.name).c_str());
        }
    log("init ok: %u buffers, %u images, %zu kernels, weights %llu bytes", nt.bufferCount, nt.imageCount,
        psos_.size(), (unsigned long long)wsize_);
    return true;
}

Runner::~Runner()
{
    auto rel = [](IUnknown* u) { if (u) u->Release(); };
    for (auto* b : bufs_) rel(b);
    for (auto& s : shadow_) rel(s.second);
    for (auto& i : imgs_) rel(i.res);
    for (auto& p : psos_) rel(p.second.pso), rel(p.second.rs);
    rel(prep_.pso), rel(prep_.rs), rel(blit_.pso), rel(blit_.rs);
    rel(wbuf_), rel(skbuf_), rel(heap_), rel(cbRing_), rel(qheap_), rel(qrb_), rel(markRb_), rel(probeRb_), rel(dev_);
}

void Runner::to(ID3D12GraphicsCommandList*, ID3D12Resource* r, D3D12_RESOURCE_STATES st)
{
    auto it = state_.find(r);
    const uint32_t cur = it == state_.end() ? 0u : U(it->second);
    const uint32_t want = U(st);
    if (cur == want || (want != 0 && want != U(D3D12_RESOURCE_STATE_UNORDERED_ACCESS) && (cur & want) == want &&
                        !(cur & U(D3D12_RESOURCE_STATE_UNORDERED_ACCESS))))
        return;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = S(cur);
    b.Transition.StateAfter = st;
    pending_.push_back(b);
    state_[r] = st;
}

void Runner::flush(ID3D12GraphicsCommandList* cl)
{
    if (!pending_.empty())
        cl->ResourceBarrier((UINT)pending_.size(), pending_.data());
    pending_.clear();
}

void Runner::uavBarrier(ID3D12GraphicsCommandList* cl)
{
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    cl->ResourceBarrier(1, &b);
}

D3D12_CPU_DESCRIPTOR_HANDLE Runner::cpuDesc(uint32_t i) const
{
    D3D12_CPU_DESCRIPTOR_HANDLE h = heap_->GetCPUDescriptorHandleForHeapStart();
    h.ptr += (SIZE_T)i * inc_;
    return h;
}

D3D12_GPU_DESCRIPTOR_HANDLE Runner::gpuDesc(uint32_t i) const
{
    D3D12_GPU_DESCRIPTOR_HANDLE h = heap_->GetGPUDescriptorHandleForHeapStart();
    h.ptr += (UINT64)i * inc_;
    return h;
}

void Runner::srvTex(ID3D12Resource* r, DXGI_FORMAT f, uint32_t slot)
{
    D3D12_SHADER_RESOURCE_VIEW_DESC v{};
    v.Format = srv_format(f);
    v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    v.Texture2D.MipLevels = 1;
    dev_->CreateShaderResourceView(r, &v, cpuDesc(slot));
}

void Runner::uavTex(ID3D12Resource* r, DXGI_FORMAT f, uint32_t slot)
{
    D3D12_UNORDERED_ACCESS_VIEW_DESC v{};
    v.Format = uav_format(f);
    v.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    dev_->CreateUnorderedAccessView(r, nullptr, &v, cpuDesc(slot));
}

void Runner::srvBuf(ID3D12Resource* r, uint64_t size, uint32_t slot)
{
    D3D12_SHADER_RESOURCE_VIEW_DESC v{};
    v.Format = DXGI_FORMAT_R32_TYPELESS;
    v.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    v.Buffer.NumElements = (UINT)(size / 4);
    v.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    dev_->CreateShaderResourceView(r, &v, cpuDesc(slot));
}

void Runner::uavBuf(ID3D12Resource* r, uint64_t size, uint32_t slot)
{
    D3D12_UNORDERED_ACCESS_VIEW_DESC v{};
    v.Format = DXGI_FORMAT_R32_TYPELESS;
    v.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    v.Buffer.NumElements = (UINT)(size / 4);
    v.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    dev_->CreateUnorderedAccessView(r, nullptr, &v, cpuDesc(slot));
}

// the slot of frame_ was last used by frame frame_ - RING: wait a little for the GPU to finish it, else skip this frame
bool Runner::ring_free()
{
    if (!markMap_ || frame_ < RING)
        return true;
    const uint32_t need = (uint32_t)(frame_ - RING + 1);   // marks hold "frame index + 1"
    for (int i = 0; i < 200; ++i)
    {
        if ((int32_t)(*(volatile uint32_t*)markMap_ - need) >= 0)
            return true;
        Sleep(0);
        if (i > 20)
            Sleep(1);
    }
    if (++skipped_ <= 5)
        log("ring slot %u still in use by the GPU (frame %llu done up to %u): frame skipped", (unsigned)(frame_ % RING),
            (unsigned long long)frame_, *(volatile uint32_t*)markMap_);
    return false;
}

void Runner::mark(ID3D12GraphicsCommandList* cl)
{
    if (!markRb_ || markBroken_)
        return;
    ID3D12GraphicsCommandList2* cl2 = nullptr;
    if (FAILED(cl->QueryInterface(IID_PPV_ARGS(&cl2))) || !cl2)
    {
        markBroken_ = true, markMap_ = nullptr;   // no WriteBufferImmediate: rings run without the check
        log("frame marks unavailable (no ID3D12GraphicsCommandList2)");
        return;
    }
    const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER p{markRb_->GetGPUVirtualAddress(), (UINT)(frame_ + 1)};
    cl2->WriteBufferImmediate(1, &p, nullptr);
    cl2->Release();
}

// a shader-readable view format for a depth buffer (typeless / depth formats have none of their own)
DXGI_FORMAT depth_srv_format(DXGI_FORMAT f)
{
    switch (f)
    {
    case DXGI_FORMAT_D32_FLOAT: case DXGI_FORMAT_R32_TYPELESS: return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_D24_UNORM_S8_UINT: case DXGI_FORMAT_R24G8_TYPELESS: return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: case DXGI_FORMAT_R32G8X24_TYPELESS: return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    case DXGI_FORMAT_D16_UNORM: case DXGI_FORMAT_R16_TYPELESS: return DXGI_FORMAT_R16_UNORM;
    default: return f;
    }
}

uint64_t Runner::cb(const void* data, size_t n)
{
    const uint32_t r = (uint32_t)(frame_ % RING);
    if (cbOff_ + n > (uint64_t)(r + 1) * CB_PER_FRAME)
    {   // never expected (a frame uses ~40 KB of 256 KB): reuse the last block rather than this frame's earlier ones
        if (!cbOverflow_)
            log("constant ring overflow (frame needs more than %u bytes)", CB_PER_FRAME);
        cbOverflow_ = true;
        cbOff_ = (uint64_t)(r + 1) * CB_PER_FRAME - ((n + 255) / 256 * 256);
    }
    memcpy(cbMap_ + cbOff_, data, n);
    const uint64_t va = cbRing_->GetGPUVirtualAddress() + cbOff_;
    cbOff_ += (n + 255) / 256 * 256;
    return va;
}

bool Runner::evaluate(const Inputs& in, const UiState& ui, const Panel& panel)
{
    auto* cl = in.cl;
    auto* color = in.color;
    auto* mvsrc = in.mv;
    auto* out = in.out;
    if (!cl || !color || !mvsrc || !out)
    {
        error_ = "game passed no color / motion vectors / output";
        return false;
    }
    if (!ring_free())
    {
        error_ = "GPU more than 5 frames behind: frame skipped (ring slot still in use)";
        return false;
    }
    capture_poll();
    const uint32_t r = (uint32_t)(frame_ % RING);
    if (frame_ >= RING && qmap_[r * 2 + 1] > qmap_[r * 2])
        lastMs_ = (float)((qmap_[r * 2 + 1] - qmap_[r * 2]) * 1000.0 / tsFreq_);
    slot_ = r * DESC_PER_FRAME;
    cbOff_ = (uint64_t)r * CB_PER_FRAME;
    if (in.reset)
        n_ = 0, hasPrev_ = false;

    bcm::Params P;
    P.net = bcm::NetNCHW8;
    P.Wo = outW, P.Ho = outH;
    P.Wr = std::min(in.renderW ? in.renderW : renderW, renderW);
    P.Hr = std::min(in.renderH ? in.renderH : renderH, renderH);
    bcm::finalize(P);
    lastRW = P.Wr, lastRH = P.Hr;
    P.jx = in.jitterX * ui.jitterSign;
    P.jy = in.jitterY * ui.jitterSign;
    P.pjx = pjx_, P.pjy = pjy_, P.hasPrev = hasPrev_;
    P.pre = in.preExposure > 0 ? in.preExposure : 1.0;
    P.reset = in.reset ? 1 : 0;
    static const char* outk[] = {"", "fast", "mid", "n"};
    static int outkSet = -1;   // the planner reads it from the environment: set it only when it changes
    if (outkSet != std::clamp(ui.outKernel, 0, 3))
    {
        outkSet = std::clamp(ui.outKernel, 0, 3);
        _putenv_s("HELIXSR_OUTKERNEL", outk[outkSet]);
    }
    bcm::PlanOptions o;
    // render-size motion vectors go to NVIDIA's mvlo input kernel as they are (in render pixels); display-size ones, or
    // MotionLowRes off, through the display-size path (mvhi)
    // (the mvlo kernel also reads the depth: without a depth tag the display-size path stays)
    const bool mvlo = !in.mvDisplayRes && ui.mvLowRes && in.depth && in.depth != in.color && in.depth != mvsrc && in.depth != out;
    o.hdr = hdr_, o.displayResMv = !mvlo, o.depthInverted = depthInv_, o.autoExposure = hdr_, o.reactiveMask = false;
    if ((int)mvlo != lastMvlo_)
    {
        log("motion vectors: %s", mvlo ? "render size, mvlo input kernel" : "display size, mvhi input kernel");
        lastMvlo_ = mvlo;
    }
    const std::vector<bcm::Launch> L = bcm::plan(P, n_, o);
    // own kernels only with the argument words they need, else the translated kernel of the layer
    auto pick = [&](const bcm::Launch& l) -> const gen::Kernel* {
        const gen::Kernel* k = find_kernel(l.name, ui.ownKernels, ui.int8 && i8Off_.count(l.name));
        if (k && ((k->own == 1 && l.args.size() < 112) || (k->own == 2 && l.args.size() < 104)))
            k = find_kernel(l.name, false);
        return k;
    };
    for (const bcm::Launch& l : L)   // every layer has a kernel and its shadow buffers: checked before recording
    {
        const gen::Kernel* k = pick(l);
        if (!k || !psos_.count(k->cso))
        {
            error_ = std::string("no kernel for ") + l.name;
            return false;
        }
        for (int j = 0; j < k->nsrv; ++j)   // a buffer read and written by one launch needs a shadow copy
        {
            if (k->srv[j].kind != 0)
                continue;
            for (const bcm::LaunchBinding& rb : l.bindings)
                if (rb.argOffset == k->srv[j].param && rb.kind == bcm::BindBuffer)
                    for (int u = 0; u < k->nuav; ++u)
                        if (k->uav[u].kind == 0)
                            for (const bcm::LaunchBinding& wb : l.bindings)
                                if (wb.argOffset == k->uav[u].param && wb.role == rb.role && !shadow_[rb.role])
                                {
                                    shadow_[rb.role] = buffer(bufSize_[rb.role], D3D12_HEAP_TYPE_DEFAULT, false,
                                                              D3D12_RESOURCE_STATE_COMMON);
                                    if (!shadow_[rb.role])
                                    {
                                        error_ = "out of memory for a shadow buffer";
                                        return false;
                                    }
                                }
        }
    }

    const D3D12_RESOURCE_STATES colorSt = in.colorState, mvSt = in.mvState, outSt = in.outState;
    state_[color] = colorSt, state_[mvsrc] = mvSt, state_[out] = outSt;
    if (mvlo)
        state_[in.depth] = in.depthState;
    const DXGI_FORMAT colorFmt = color->GetDesc().Format, mvFmt = mvsrc->GetDesc().Format;

    ID3D12DescriptorHeap* heaps[] = {heap_};
    cl->SetDescriptorHeaps(1, heaps);
    cl->EndQuery(qheap_, D3D12_QUERY_TYPE_TIMESTAMP, r * 2);

    // 0. every ~90 frames: read back the game's motion vectors to see their units (log + automatic units)
    probe(cl, mvsrc, in.mvDisplayRes ? P.Wo : P.Wr, in.mvDisplayRes ? P.Ho : P.Hr);

    // 1. game motion vectors -> display-size motion vectors in output pixels
    {
        const bool disp = in.mvDisplayRes;
        struct { float mvScale[2], srcToOut[2]; uint32_t outSize[2], srcSize[2]; float signs[2]; uint32_t pad[2]; } c{};
        c.mvScale[0] = in.mvScaleX, c.mvScale[1] = in.mvScaleY;
        c.srcToOut[0] = disp || mvlo ? 1.0f : (float)P.Wo / P.Wr;   // mvlo: stays in render pixels
        c.srcToOut[1] = disp || mvlo ? 1.0f : (float)P.Ho / P.Hr;
        c.outSize[0] = mvlo ? P.Wr : P.Wo, c.outSize[1] = mvlo ? P.Hr : P.Ho;
        c.srcSize[0] = disp ? P.Wo : P.Wr, c.srcSize[1] = disp ? P.Ho : P.Hr;
        c.signs[0] = c.signs[1] = ui.mvSign;
        ID3D12Resource* mv = imgs_[iGameMv].res;
        srvTex(mvsrc, mvFmt, slot_);
        uavTex(mv, imgs_[iGameMv].fmt, slot_ + 1);
        to(cl, mvsrc, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        to(cl, mv, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        flush(cl);
        cl->SetComputeRootSignature(prep_.rs);
        cl->SetPipelineState(prep_.pso);
        cl->SetComputeRootConstantBufferView(0, cb(&c, sizeof c));
        cl->SetComputeRootDescriptorTable(1, gpuDesc(slot_));
        cl->SetComputeRootDescriptorTable(2, gpuDesc(slot_ + 1));
        cl->Dispatch((c.outSize[0] + 7) / 8, (c.outSize[1] + 7) / 8, 1);
        uavBarrier(cl);
        slot_ += 2;
    }

    // the output kernel writes straight into the game's output texture when it can (same size, UAV, a float format a
    // typed UAV can store): no copy pass afterwards
    const D3D12_RESOURCE_DESC od = out->GetDesc();
    const bool fmtOk = od.Format == DXGI_FORMAT_R16G16B16A16_FLOAT || od.Format == DXGI_FORMAT_R11G11B10_FLOAT ||
                       od.Format == DXGI_FORMAT_R32G32B32A32_FLOAT || od.Format == DXGI_FORMAT_R10G10B10A2_UNORM ||
                       od.Format == DXGI_FORMAT_R8G8B8A8_UNORM;
    const bool direct = ui.directOut && fmtOk && (od.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) &&
                        od.Width == outW && od.Height == outH && od.DepthOrArraySize == 1 && od.MipLevels == 1;
    if (direct != lastDirect_)
    {
        log("output: %s (game output %llux%u format %d)", direct ? "written directly by the network" : "copied",
            (unsigned long long)od.Width, od.Height, (int)od.Format);
        lastDirect_ = direct;
    }
    auto image = [&](int role) -> std::pair<ID3D12Resource*, DXGI_FORMAT> {
        if (role == iGameColor)
            return {color, colorFmt};
        if (role == iOutput && direct)
            return {out, od.Format};
        if (role == iGameDepth && mvlo)
            return {in.depth, depth_srv_format(in.depth->GetDesc().Format)};
        if (role == iMvRead || role == iMvWrite)
            role = (role == iMvRead) != mvSwap_ ? iMvRead : iMvWrite;
        return {imgs_[role].res, imgs_[role].fmt};
    };

    // 2. the network
    for (const bcm::Launch& l : L)
    {
        const gen::Kernel* k = pick(l);
        const Pso& ps = psos_[k->cso];
        uint32_t grid3[3] = {l.grid[0], l.grid[1], l.grid[2]};
        if (k->own == 1 && l.args.size() >= 112)
        {   // conv3x3 tile kernel: 16 x 8 pixels x cot output channels per group; words 20/21 = H/W, 27 = Cout
            uint32_t w[28];
            memcpy(w, l.args.data(), sizeof w);
            grid3[0] = (w[21] + 15) / 16, grid3[1] = (w[20] + 7) / 8, grid3[2] = w[27] / k->cot;
        }
        else if (k->own == 2 && l.args.size() >= 104)
        {   // own e1 (src/shaders/e1.hlsl): 16 x 8 pixels per group; word 24 = W, 25 = H / 2
            uint32_t w[26];
            memcpy(w, l.args.data(), sizeof w);
            grid3[0] = (w[24] + 15) / 16, grid3[1] = (w[25] * 2 + 7) / 8, grid3[2] = 1;
        }
        auto bind_at = [&](uint16_t off) -> const bcm::LaunchBinding* {
            for (const bcm::LaunchBinding& b : l.bindings)
                if (b.argOffset == off)
                    return &b;
            return nullptr;
        };
        // a buffer read and written by one launch: the reads come from a copy made just before it
        std::vector<int> rd, wr, both;
        for (int j = 0; j < k->nsrv; ++j)
            if (k->srv[j].kind == 0)
                if (const bcm::LaunchBinding* b = bind_at(k->srv[j].param))
                    if (b->kind == bcm::BindBuffer)
                        rd.push_back(b->role);
        for (int j = 0; j < k->nuav; ++j)
            if (k->uav[j].kind == 0)
                if (const bcm::LaunchBinding* b = bind_at(k->uav[j].param))
                    wr.push_back(b->role);
        for (int x : rd)
            if (std::find(wr.begin(), wr.end(), x) != wr.end() && std::find(both.begin(), both.end(), x) == both.end())
                both.push_back(x);
        for (int role : both)
        {
            if (!shadow_[role])
                shadow_[role] = buffer(bufSize_[role], D3D12_HEAP_TYPE_DEFAULT, false, D3D12_RESOURCE_STATE_COMMON);
            to(cl, bufs_[role], D3D12_RESOURCE_STATE_COPY_SOURCE);
            to(cl, shadow_[role], D3D12_RESOURCE_STATE_COPY_DEST);
            flush(cl);
            cl->CopyBufferRegion(shadow_[role], 0, bufs_[role], 0, bufSize_[role]);
        }

        std::vector<uint8_t> a(k->paramBytes, 0);
        memcpy(a.data(), l.args.data(), std::min<size_t>(l.args.size(), k->paramBytes));
        for (int j = 0; j < k->nbuf; ++j)
            if (const bcm::LaunchBinding* b = bind_at(k->buf[j].param))
            {
                uint64_t off = b->offset;
                if (k->i8 && k->buf[j].param == 8)   // int8 kernel: its weights region
                    off = i8Off_[l.name];
                const uint64_t v = ((uint64_t)(k->buf[j].slot + 1) << 40) | off;
                memcpy(a.data() + k->buf[j].param, &v, 8);
            }
        a.resize((a.size() + 15) / 16 * 16, 0);
        const uint32_t grid[4] = {grid3[0], grid3[1], grid3[2], 0}, one[4] = {1, 0, 0, 0};
        a.insert(a.end(), (const uint8_t*)grid, (const uint8_t*)grid + 16);
        if (k->split)
            a.insert(a.end(), (const uint8_t*)one, (const uint8_t*)one + 16);
        if (k->own == 2)   // own e1: conv3x3 and conv1x1 weights and both biases follow the grid (cbuffer PxArgs, WCB)
            for (const auto& [arg, n] : {std::pair<uint16_t, size_t>{8, 9216}, {40, 4096}, {88, 64}, {176, 128}})
            {
                const bcm::LaunchBinding* b = bind_at(arg);
                const size_t o = b ? b->offset : 0;
                if (b && b->kind == bcm::BindWeight && o + n <= wcpu_.size())
                    a.insert(a.end(), wcpu_.begin() + o, wcpu_.begin() + o + n);
                else
                    a.insert(a.end(), n, 0);
            }

        const uint32_t s0 = slot_;
        for (int j = 0; j < k->nsrv; ++j)
        {
            const bcm::LaunchBinding* b = bind_at(k->srv[j].param);
            if (k->srv[j].kind == 0)
            {
                ID3D12Resource* res = !b ? wbuf_ : b->kind == bcm::BindWeight ? wbuf_
                                      : std::find(both.begin(), both.end(), (int)b->role) != both.end()
                                          ? shadow_[b->role] : bufs_[b->role];
                srvBuf(res, res->GetDesc().Width, slot_++);
                to(cl, res, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            }
            else
            {
                auto im = image(b ? b->role : iOutput);
                srvTex(im.first, im.second, slot_++);
                to(cl, im.first, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            }
        }
        const uint32_t u0 = slot_;
        for (int j = 0; j < k->nuav; ++j)
        {
            const bcm::LaunchBinding* b = bind_at(k->uav[j].param);
            if (k->uav[j].kind == 0)
            {
                ID3D12Resource* res = bufs_[b ? b->role : 0];
                uavBuf(res, res->GetDesc().Width, slot_++);
                to(cl, res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
            else
            {
                auto im = image(b ? b->role : iOutput);
                uavTex(im.first, im.second, slot_++);
                to(cl, im.first, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
        }
        if (k->split)
        {
            uavBuf(skbuf_, SKBUF_BYTES, slot_++);
            to(cl, skbuf_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }
        flush(cl);
        cl->SetComputeRootSignature(ps.rs);
        cl->SetPipelineState(ps.pso);
        cl->SetComputeRootConstantBufferView(0, cb(a.data(), a.size()));
        UINT ri = 1;
        if (k->nsrv)
            cl->SetComputeRootDescriptorTable(ri++, gpuDesc(s0));
        if (k->nuav || k->split)
            cl->SetComputeRootDescriptorTable(ri, gpuDesc(u0));
        cl->Dispatch(grid3[0], grid3[1], grid3[2]);
        uavBarrier(cl);
    }

    // 3. network output -> the game's output texture (unless written there directly), plus the panel
    blit(in, ui, panel, !direct);
    cl->EndQuery(qheap_, D3D12_QUERY_TYPE_TIMESTAMP, r * 2 + 1);
    cl->ResolveQueryData(qheap_, D3D12_QUERY_TYPE_TIMESTAMP, r * 2, 2, qrb_, (UINT64)r * 16);

    // frame capture: copies of this frame's inputs (and output) into readback buffers, written to disk a few frames later
    if (capReq_ > 0 && capLeft_ == 0 && cap_.empty())
    {
        SYSTEMTIME t;
        GetLocalTime(&t);
        wchar_t name[64];
        swprintf(name, 64, L"%04d%02d%02d_%02d%02d%02d", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond);
        capDir_ = data_dir() + L"capture\\" + name + L"\\";
        capLeft_ = std::clamp((int)capReq_, 1, 64), capIdx_ = 0;
        capReq_ = 0;
        log("capture: %d frames", capLeft_);
    }
    bool depthTouched = mvlo;
    if (capLeft_ > 0)
    {
        CapFrame f;
        f.frame = frame_, f.idx = capIdx_++;
        char m[512];
        snprintf(m, sizeof m,
                 "render %u %u out %u %u jitter %.6f %.6f pjitter %.6f %.6f mvscale %.8f %.8f mvdisplay %d reset %d "
                 "pre %.6f mvlo %d int8 %d own %d hdr %d depthinv %d n %u jsign %.0f mvsign %.0f",
                 P.Wr, P.Hr, P.Wo, P.Ho, in.jitterX, in.jitterY, pjx_, pjy_, in.mvScaleX, in.mvScaleY,
                 (int)in.mvDisplayRes, (int)in.reset, in.preExposure, (int)mvlo, (int)ui.int8, (int)ui.ownKernels,
                 (int)hdr_, (int)depthInv_, n_, ui.jitterSign, ui.mvSign);
        f.meta = m;
        capture_copy(cl, f.r[0], color, P.Wr, P.Hr);
        capture_copy(cl, f.r[1], mvsrc, in.mvDisplayRes ? P.Wo : P.Wr, in.mvDisplayRes ? P.Ho : P.Hr);
        if (in.depth && in.depth != color && in.depth != mvsrc && in.depth != out)
        {
            if (!state_.count(in.depth))
                state_[in.depth] = in.depthState;
            depthTouched = true;
            capture_copy(cl, f.r[2], in.depth, P.Wr, P.Hr);
        }
        if (capLeft_ <= 4)   // the output of the last frames (to see the artifacts as the game showed them)
            capture_copy(cl, f.r[3], out, P.Wo, P.Ho);
        cap_.push_back(f);
        --capLeft_;
    }

    to(cl, color, colorSt);
    to(cl, mvsrc, mvSt);
    to(cl, out, outSt);
    flush(cl);
    if (depthTouched)
    {
        to(cl, in.depth, in.depthState);
        flush(cl);
        state_.erase(in.depth);
    }
    state_.erase(color), state_.erase(mvsrc), state_.erase(out);
    mvSwap_ = !mvSwap_;
    pjx_ = P.jx, pjy_ = P.jy, hasPrev_ = true;
    mark(cl);
    ++n_, ++frame_;
    return true;
}

void Runner::blit(const Inputs& in, const UiState& ui, const Panel& panel, bool copy)
{
    auto* cl = in.cl;
    auto* out = in.out;
    const uint32_t w = in.outW ? in.outW : outW;
    const uint32_t h = in.outH ? in.outH : outH;
    struct { uint32_t outSize[2], doCopy, doPanel, panelPos[2], panelChars[2], selRow, scale; float textLevel;
             uint32_t pad; uint8_t text[1024]; } c{};
    c.outSize[0] = std::min(w, outW), c.outSize[1] = std::min(h, outH);
    c.doCopy = copy ? 1 : 0;
    size_t cols = 0;
    for (const std::string& s : panel.lines)
        cols = std::max(cols, s.size());
    const size_t rows = std::min<size_t>(panel.lines.size(), cols ? 1024 / cols : 0);
    c.doPanel = rows > 0;
    c.panelPos[0] = c.panelPos[1] = 24;
    c.panelChars[0] = (uint32_t)cols, c.panelChars[1] = (uint32_t)rows;
    c.selRow = panel.sel >= 0 ? (uint32_t)panel.sel : 0xffffffffu;
    c.scale = outH >= 1400 ? 3 : outH >= 900 ? 2 : 1;
    static const float levels[] = {0.5f, 1.0f, 2.0f, 4.0f};
    c.textLevel = levels[std::clamp(ui.textLevel, 0, 3)];
    for (size_t y = 0; y < rows; ++y)
        for (size_t x = 0; x < cols; ++x)
            c.text[y * cols + x] = x < panel.lines[y].size() ? (uint8_t)panel.lines[y][x] : ' ';
    if (!copy && !c.doPanel)
        return;
    ID3D12Resource* src = imgs_[iOutput].res;
    srvTex(src, imgs_[iOutput].fmt, slot_);
    uavTex(out, out->GetDesc().Format, slot_ + 1);
    to(cl, src, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    to(cl, out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    flush(cl);
    cl->SetComputeRootSignature(blit_.rs);
    cl->SetPipelineState(blit_.pso);
    cl->SetComputeRootConstantBufferView(0, cb(&c, sizeof c));
    cl->SetComputeRootDescriptorTable(1, gpuDesc(slot_));
    cl->SetComputeRootDescriptorTable(2, gpuDesc(slot_ + 1));
    cl->Dispatch((c.outSize[0] + 7) / 8, (c.outSize[1] + 7) / 8, 1);
    uavBarrier(cl);
    slot_ += 2;
}

void Runner::probe(ID3D12GraphicsCommandList* cl, ID3D12Resource* mv, uint32_t w, uint32_t h)
{
    if (probePending_ && frame_ >= probeFrame_ + RING)   // the copy has executed (same ring assumption as the rest)
    {
        probePending_ = false;
        uint8_t* p = nullptr;
        if (SUCCEEDED(probeRb_->Map(0, nullptr, (void**)&p)))
        {
            std::vector<float> mag;
            mag.reserve((probeW_ / 4 + 1) * (probeH_ / 4 + 1));
            for (uint32_t y = 0; y < probeH_; y += 4)
                for (uint32_t x = 0; x < probeW_; x += 4)
                {
                    const uint8_t* q = p + (size_t)y * probePitch_ + (size_t)x * probeBpp_;
                    float vx, vy;
                    if (probeBpp_ == 4)
                    {
                        uint16_t a, b;
                        memcpy(&a, q, 2), memcpy(&b, q + 2, 2);
                        auto h2f = [](uint16_t v) {
                            const uint32_t s = (v & 0x8000u) << 16, e = (v >> 10) & 31, m = v & 1023;
                            uint32_t f = e == 0 ? (m ? 0 : s) : e == 31 ? (s | 0x7f800000u | (m << 13))
                                                                         : (s | ((e + 112) << 23) | (m << 13));
                            if (e == 0 && m)   // subnormal
                            {
                                float r = m / 16777216.0f;
                                return s ? -r : r;
                            }
                            float r;
                            memcpy(&r, &f, 4);
                            return r;
                        };
                        vx = h2f(a), vy = h2f(b);
                    }
                    else
                        memcpy(&vx, q, 4), memcpy(&vy, q + 4, 4);
                    const float m = std::sqrt(vx * vx + vy * vy);
                    if (std::isfinite(m))
                        mag.push_back(m);
                }
            probeRb_->Unmap(0, nullptr);
            if (!mag.empty())
            {
                std::sort(mag.begin(), mag.end());
                mvMedian = mag[mag.size() / 2];
                mvP99 = mag[std::min(mag.size() - 1, mag.size() * 99 / 100)];
                mvMax = mag.back();
                ++mvProbes;
                if (mvProbes <= 12 || mvProbes % 20 == 0)
                    log("motion vector probe %u: %ux%u format %u, |mv| median %.5f, p99 %.5f, max %.5f (raw units)",
                        mvProbes, probeW_, probeH_, (unsigned)probeFmt_, mvMedian, mvP99, mvMax);
            }
        }
    }
    if (probePending_ || frame_ % 90 != 5)
        return;
    const D3D12_RESOURCE_DESC d = mv->GetDesc();
    const DXGI_FORMAT f = srv_format(d.Format);
    const uint32_t bpp = f == DXGI_FORMAT_R16G16_FLOAT ? 4 : f == DXGI_FORMAT_R32G32_FLOAT ? 8 : 0;
    if (!bpp)
        return;
    w = std::min<uint32_t>(w, (uint32_t)d.Width), h = std::min<uint32_t>(h, d.Height);
    const uint32_t pitch = (w * bpp + 255) / 256 * 256;
    if (!probeRb_ || probeW_ != w || probeH_ != h || probeBpp_ != bpp)
    {
        if (probeRb_)
            probeRb_->Release(), state_.erase(probeRb_);
        probeRb_ = buffer((uint64_t)pitch * h, D3D12_HEAP_TYPE_READBACK, false, D3D12_RESOURCE_STATE_COPY_DEST);
        if (!probeRb_)
            return;
    }
    probeW_ = w, probeH_ = h, probeBpp_ = bpp, probePitch_ = pitch, probeFmt_ = d.Format;
    to(cl, mv, D3D12_RESOURCE_STATE_COPY_SOURCE);
    flush(cl);
    D3D12_TEXTURE_COPY_LOCATION dst{}, src{};
    dst.pResource = probeRb_, dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst.PlacedFootprint.Footprint = {d.Format == DXGI_FORMAT_R16G16_TYPELESS ? DXGI_FORMAT_R16G16_TYPELESS : d.Format,
                                     w, h, 1, pitch};
    src.pResource = mv, src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    const D3D12_BOX box{0, 0, 0, w, h, 1};
    cl->CopyTextureRegion(&dst, 0, 0, 0, &src, &box);
    probePending_ = true;
    probeFrame_ = frame_;
}

void Runner::capture_copy(ID3D12GraphicsCommandList* cl, CapRes& c, ID3D12Resource* r, uint32_t w, uint32_t h)
{
    const D3D12_RESOURCE_DESC d = r->GetDesc();
    UINT64 total = 0;
    dev_->GetCopyableFootprints(&d, 0, 1, 0, &c.fp, &c.rows, &c.rowBytes, &total);
    c.rb = buffer(total, D3D12_HEAP_TYPE_READBACK, false, D3D12_RESOURCE_STATE_COPY_DEST);
    if (!c.rb)
        return;
    c.fmt = d.Format, c.useW = w, c.useH = h;
    to(cl, r, D3D12_RESOURCE_STATE_COPY_SOURCE);
    flush(cl);
    D3D12_TEXTURE_COPY_LOCATION dst{}, src{};
    dst.pResource = c.rb, dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, dst.PlacedFootprint = c.fp;
    src.pResource = r, src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, src.SubresourceIndex = 0;
    cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
}

// writes the captured frames whose copies the GPU has finished (frame marks): <i>_color.bin etc. (rows packed, the
// whole texture) and meta.txt (one line per frame, then one per texture: format, size, row bytes, used region)
void Runner::capture_poll()
{
    if (cap_.empty())
        return;
    static const char* names[] = {"color", "mv", "depth", "out"};
    CreateDirectoryW((data_dir() + L"capture").c_str(), nullptr);
    CreateDirectoryW(capDir_.c_str(), nullptr);
    size_t done = 0;
    for (CapFrame& f : cap_)
    {
        const bool finished = markMap_ ? (int32_t)(*(volatile uint32_t*)markMap_ - (uint32_t)(f.frame + 1)) >= 0
                                       : frame_ >= f.frame + RING;
        if (!finished)
            break;
        FILE* mf = _wfopen((capDir_ + L"meta.txt").c_str(), L"a");
        if (mf)
            fprintf(mf, "frame %d %s\n", f.idx, f.meta.c_str());
        for (int i = 0; i < 4; ++i)
        {
            CapRes& c = f.r[i];
            if (!c.rb)
                continue;
            uint8_t* p = nullptr;
            if (SUCCEEDED(c.rb->Map(0, nullptr, (void**)&p)))
            {
                wchar_t fn[64];
                swprintf(fn, 64, L"%02d_%hs.bin", f.idx, names[i]);
                if (FILE* o = _wfopen((capDir_ + fn).c_str(), L"wb"))
                {
                    for (UINT y = 0; y < c.rows; ++y)
                        fwrite(p + c.fp.Offset + (size_t)y * c.fp.Footprint.RowPitch, 1, (size_t)c.rowBytes, o);
                    fclose(o);
                }
                c.rb->Unmap(0, nullptr);
                if (mf)
                    fprintf(mf, "  %s format %d copyformat %d size %u %u rowbytes %llu rows %u use %u %u\n", names[i],
                            (int)c.fmt, (int)c.fp.Footprint.Format, c.fp.Footprint.Width, c.fp.Footprint.Height,
                            (unsigned long long)c.rowBytes, c.rows, c.useW, c.useH);
            }
            c.rb->Release(), state_.erase(c.rb), c.rb = nullptr;
        }
        if (mf)
            fclose(mf);
        ++done;
    }
    cap_.erase(cap_.begin(), cap_.begin() + done);
    if (done && cap_.empty() && capLeft_ == 0)
    {
        char a[MAX_PATH * 2] = {};
        WideCharToMultiByte(CP_UTF8, 0, capDir_.c_str(), -1, a, sizeof a, nullptr, nullptr);
        lastCapture = a;
        log("capture written: %s", a);
    }
}

void Runner::overlay(const Inputs& in, const UiState& ui, const Panel& panel)
{
    auto* cl = in.cl;
    auto* out = in.out;
    if (!cl || !out || panel.lines.empty() || !ring_free())
        return;
    const uint32_t r = (uint32_t)(frame_ % RING);
    slot_ = r * DESC_PER_FRAME;
    cbOff_ = (uint64_t)r * CB_PER_FRAME;
    const D3D12_RESOURCE_STATES outSt = in.outState;
    state_[out] = outSt;
    ID3D12DescriptorHeap* heaps[] = {heap_};
    cl->SetDescriptorHeaps(1, heaps);
    blit(in, ui, panel, false);
    to(cl, out, outSt);
    flush(cl);
    state_.erase(out);
    mark(cl);
    ++frame_;
}
}  // namespace gtx
