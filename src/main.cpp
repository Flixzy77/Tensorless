// Tensorless (FSR slot): stands in for the game's amd_fidelityfx_upscaler_dx12.dll. The FSR upscaler context runs the
// network (runner.cpp); everything else, and the network switched off in the Insert menu, goes to the original DLL
// (amd_fidelityfx_upscaler_dx12.original.dll next to it).
#include "common.h"
#include "runner.h"
#include "ui.h"
#include "overlay.h"
#include "ffx_api.h"
#include "ffx_upscale.h"
#include "dx12/ffx_api_dx12.h"
#include <mutex>
#include <set>

namespace gtx {
namespace {
std::mutex g_mx;

struct Orig
{
    HMODULE dll = nullptr;
    PfnFfxCreateContext create = nullptr;
    PfnFfxDestroyContext destroy = nullptr;
    PfnFfxConfigure configure = nullptr;
    PfnFfxQuery query = nullptr;
    PfnFfxDispatch dispatch = nullptr;
} g_orig;

struct Ctx
{
    ffxContext orig = nullptr;
    Runner* run = nullptr;
    uint32_t flags = 0;
};
std::set<void*> g_ctx;

bool load_orig()
{
    if (g_orig.dll)
        return true;
    std::wstring p = module_path();
    p = p.substr(0, p.size() - 4) + L".original.dll";
    g_orig.dll = LoadLibraryW(p.c_str());
    if (!g_orig.dll)
    {
        log("cannot load the original DLL (%ls), error %lu", p.c_str(), GetLastError());
        return false;
    }
    g_orig.create = (PfnFfxCreateContext)GetProcAddress(g_orig.dll, "ffxCreateContext");
    g_orig.destroy = (PfnFfxDestroyContext)GetProcAddress(g_orig.dll, "ffxDestroyContext");
    g_orig.configure = (PfnFfxConfigure)GetProcAddress(g_orig.dll, "ffxConfigure");
    g_orig.query = (PfnFfxQuery)GetProcAddress(g_orig.dll, "ffxQuery");
    g_orig.dispatch = (PfnFfxDispatch)GetProcAddress(g_orig.dll, "ffxDispatch");
    log("original DLL loaded: %ls", p.c_str());
    return g_orig.create && g_orig.destroy && g_orig.configure && g_orig.query && g_orig.dispatch;
}

Ctx* ours(ffxContext* c)
{
    if (!c || !*c)
        return nullptr;
    std::lock_guard<std::mutex> lk(g_mx);
    return g_ctx.count(*c) ? (Ctx*)*c : nullptr;
}

template <class T> T* find_desc(ffxApiHeader* h, uint64_t type)
{
    for (; h; h = h->pNext)
        if (h->type == type)
            return (T*)h;
    return nullptr;
}

D3D12_RESOURCE_STATES ffx_state(uint32_t s)
{
    uint32_t r = 0;
    if (s & FFX_API_RESOURCE_STATE_UNORDERED_ACCESS) r |= D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    if (s & FFX_API_RESOURCE_STATE_COMPUTE_READ) r |= D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    if (s & FFX_API_RESOURCE_STATE_PIXEL_READ) r |= D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    if (s & FFX_API_RESOURCE_STATE_COPY_SRC) r |= D3D12_RESOURCE_STATE_COPY_SOURCE;
    if (s & FFX_API_RESOURCE_STATE_COPY_DEST) r |= D3D12_RESOURCE_STATE_COPY_DEST;
    if (s & FFX_API_RESOURCE_STATE_INDIRECT_ARGUMENT) r |= D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
    if (s & FFX_API_RESOURCE_STATE_RENDER_TARGET) r |= D3D12_RESOURCE_STATE_RENDER_TARGET;
    if (s & FFX_API_RESOURCE_STATE_DEPTH_ATTACHMENT) r |= D3D12_RESOURCE_STATE_DEPTH_WRITE;
    return (D3D12_RESOURCE_STATES)r;
}

Inputs inputs(const Ctx* c, const ffxDispatchDescUpscale* d)
{
    Inputs in;
    in.cl = (ID3D12GraphicsCommandList*)d->commandList;
    in.color = (ID3D12Resource*)d->color.resource;
    in.mv = (ID3D12Resource*)d->motionVectors.resource;
    in.out = (ID3D12Resource*)d->output.resource;
    in.colorState = ffx_state(d->color.state);
    in.mvState = ffx_state(d->motionVectors.state);
    in.outState = ffx_state(d->output.state);
    in.renderW = d->renderSize.width, in.renderH = d->renderSize.height;
    in.outW = d->upscaleSize.width, in.outH = d->upscaleSize.height;
    in.jitterX = d->jitterOffset.x, in.jitterY = d->jitterOffset.y;
    in.mvScaleX = d->motionVectorScale.x, in.mvScaleY = d->motionVectorScale.y;
    in.mvDisplayRes = (c->flags & FFX_UPSCALE_ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS) != 0;
    in.reset = d->reset;
    in.preExposure = d->preExposure;
    return in;
}
}  // namespace
}  // namespace gtx

using namespace gtx;

extern "C" {

FFX_API_ENTRY ffxReturnCode_t ffxCreateContext(ffxContext* context, ffxCreateContextDescHeader* desc,
                                               const ffxAllocationCallbacks* memCb)
{
    if (!load_orig())
        return FFX_API_RETURN_NO_PROVIDER;
    auto* up = find_desc<ffxCreateContextDescUpscale>(desc, FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE);
    auto* be = find_desc<ffxCreateBackendDX12Desc>(desc, FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12);
    if (!up || !be)
        return g_orig.create(context, desc, memCb);
    Ctx* c = new Ctx;
    c->flags = up->flags;
    const ffxReturnCode_t rc = g_orig.create(&c->orig, desc, memCb);
    log("create upscale context: render max %ux%u, output %ux%u, flags 0x%x, original FSR rc %u",
        up->maxRenderSize.width, up->maxRenderSize.height, up->maxUpscaleSize.width, up->maxUpscaleSize.height,
        up->flags, rc);
    if (rc != FFX_API_RETURN_OK)
    {
        delete c;
        return rc;
    }
    load_settings();
    c->run = new Runner;
    if (!c->run->init(be->device, (up->flags & FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE) != 0,
                      (up->flags & FFX_UPSCALE_ENABLE_DEPTH_INVERTED) != 0, up->maxRenderSize.width,
                      up->maxRenderSize.height, up->maxUpscaleSize.width, up->maxUpscaleSize.height))
    {
        log("network unavailable: %s - the original FSR runs", c->run->error().c_str());
        overlay::report_error(c->run->error().c_str());
        delete c->run;
        c->run = nullptr;
    }
    {
        std::lock_guard<std::mutex> lk(g_mx);
        g_ctx.insert(c);
    }
    *context = c;
    return FFX_API_RETURN_OK;
}

FFX_API_ENTRY ffxReturnCode_t ffxDestroyContext(ffxContext* context, const ffxAllocationCallbacks* memCb)
{
    if (!load_orig())
        return FFX_API_RETURN_NO_PROVIDER;
    Ctx* c = ours(context);
    if (!c)
        return g_orig.destroy(context, memCb);
    {
        std::lock_guard<std::mutex> lk(g_mx);
        g_ctx.erase(c);
    }
    const ffxReturnCode_t rc = g_orig.destroy(&c->orig, memCb);
    delete c->run;
    delete c;
    *context = nullptr;
    log("upscale context destroyed");
    return rc;
}

FFX_API_ENTRY ffxReturnCode_t ffxConfigure(ffxContext* context, const ffxConfigureDescHeader* desc)
{
    if (!load_orig())
        return FFX_API_RETURN_NO_PROVIDER;
    Ctx* c = ours(context);
    return g_orig.configure(c ? &c->orig : context, desc);
}

FFX_API_ENTRY ffxReturnCode_t ffxQuery(ffxContext* context, ffxQueryDescHeader* desc)
{
    if (!load_orig())
        return FFX_API_RETURN_NO_PROVIDER;
    Ctx* c = ours(context);
    return g_orig.query(c ? &c->orig : context, desc);
}

FFX_API_ENTRY ffxReturnCode_t ffxDispatch(ffxContext* context, const ffxDispatchDescHeader* desc)
{
    if (!load_orig())
        return FFX_API_RETURN_NO_PROVIDER;
    Ctx* c = ours(context);
    if (!c || !desc || desc->type != FFX_API_DISPATCH_DESC_TYPE_UPSCALE)
        return g_orig.dispatch(c ? &c->orig : context, desc);
    const auto* d = (const ffxDispatchDescUpscale*)desc;
    static bool first = true;
    if (first)
    {
        first = false;
        log("first dispatch: render %ux%u, upscale %ux%u, jitter (%.3f %.3f), mv scale (%.1f %.1f), pre %.3f",
            d->renderSize.width, d->renderSize.height, d->upscaleSize.width, d->upscaleSize.height, d->jitterOffset.x,
            d->jitterOffset.y, d->motionVectorScale.x, d->motionVectorScale.y, d->preExposure);
    }
    const Inputs in = inputs(c, d);
    const UiState ui = g_ui;   // one copy per frame (the menu may change g_ui meanwhile)
    if (c->run && ui.modelE && c->run->evaluate(in, ui, Panel{}))
    {
        overlay::report(c->run->gpuMs(), c->run->lastRW, c->run->lastRH, c->run->outW, c->run->outH, "slot FSR",
                        c->run->hdr());
        return FFX_API_RETURN_OK;
    }
    return g_orig.dispatch(&c->orig, desc);
}

}  // extern "C"

BOOL WINAPI DllMain(HINSTANCE h, DWORD reason, LPVOID)
{
    if (reason == DLL_PROCESS_ATTACH)
    {
        g_self = h;
        DisableThreadLibraryCalls(h);
        load_settings();
        overlay::install("slot FSR", true);
    }
    return TRUE;
}
