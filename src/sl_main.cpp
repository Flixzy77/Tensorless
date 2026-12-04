// Tensorless (DLSS slot): ASI plugin (Ultimate ASI Loader). Cyberpunk 2077 imports NVIDIA Streamline
// (sl.interposer.dll); this plugin redirects the game's import table entries of the Streamline functions that decide
// and run DLSS Super Resolution: the game sees DLSS as available, and slEvaluateFeature(DLSS) runs the network
// (runner.cpp) on the tags and constants the game set. Everything else goes to Streamline unchanged.
// API definitions: Streamline SDK headers (MIT, NVIDIA).
#include "common.h"
#include "runner.h"
#include "ui.h"
#include "overlay.h"
#include "cl_state.h"
#include <algorithm>
#include <d3d11.h>
#include "sl.h"
#include "sl_dlss.h"
#include <cmath>
#include <map>
#include <mutex>
#include <vector>

namespace gtx {
namespace {
std::mutex g_mx;

// originals (from the game's import table)
PFun_slIsFeatureSupported* o_IsFeatureSupported = nullptr;
PFun_slIsFeatureLoaded* o_IsFeatureLoaded = nullptr;
PFun_slSetFeatureLoaded* o_SetFeatureLoaded = nullptr;
PFun_slGetFeatureRequirements* o_GetFeatureRequirements = nullptr;
PFun_slGetFeatureVersion* o_GetFeatureVersion = nullptr;
PFun_slGetFeatureFunction* o_GetFeatureFunction = nullptr;
PFun_slSetTag* o_SetTag = nullptr;
PFun_slSetTagForFrame* o_SetTagForFrame = nullptr;
PFun_slSetConstants* o_SetConstants = nullptr;
PFun_slEvaluateFeature* o_EvaluateFeature = nullptr;
PFun_slAllocateResources* o_AllocateResources = nullptr;
PFun_slFreeResources* o_FreeResources = nullptr;
PFun_slGetNativeInterface* o_GetNativeInterface = nullptr;

struct Tag
{
    ID3D12Resource* res = nullptr;
    uint32_t state = 0;
    sl::Extent ext{};
    uint64_t setAt = 0;   // g_evals when the game last set this tag (stale-tag check)
};

struct Viewport
{
    bool hasOptions = false;
    sl::DLSSMode mode = sl::DLSSMode::eOff;
    uint32_t outW = 0, outH = 0;
    float preExposure = 1.0f;
    bool hdr = true;
    Tag color, depth, mv, out;
    bool hasConstants = false;
    float jx = 0, jy = 0, mvsx = 1, mvsy = 1;
    bool reset = false, depthInv = true;
    Runner* run = nullptr;
    bool runFailed = false;
    bool mvPixels = false;   // auto units: the probe saw pixel-sized motion once
};
std::map<uint32_t, Viewport> g_vp;
std::vector<std::pair<Runner*, uint64_t>> g_retired;   // destroyed a few evaluates later (GPU may still use them)
uint64_t g_evals = 0;
int g_logBudget = 300;

#define LOGN(...) do { if (g_logBudget > 0) { --g_logBudget; log(__VA_ARGS__); } } while (0)

bool same(const sl::StructType& a, const sl::StructType& b) { return memcmp(&a, &b, sizeof a) == 0; }

float ratio(sl::DLSSMode m)
{
    switch (m)
    {
    case sl::DLSSMode::eMaxPerformance: return 0.5f;
    case sl::DLSSMode::eBalanced: return 0.58f;
    case sl::DLSSMode::eMaxQuality: return 0.6667f;
    // ratio 3 needs the NHWC network (not built): Ultra Performance renders like Performance for now
    case sl::DLSSMode::eUltraPerformance: return 0.5f;
    case sl::DLSSMode::eUltraQuality: return 0.77f;
    case sl::DLSSMode::eDLAA: return 1.0f;
    default: return 0.58f;
    }
}

void retire(Viewport& v)
{
    if (v.run)
        g_retired.push_back({v.run, g_evals});
    v.run = nullptr;
    v.runFailed = false;
}

void record_tags(uint32_t vp, const sl::ResourceTag* tags, uint32_t n)
{
    std::lock_guard<std::mutex> lk(g_mx);
    Viewport& v = g_vp[vp];
    for (uint32_t i = 0; tags && i < n; ++i)
    {
        Tag* t = nullptr;
        switch (tags[i].type)
        {
        case sl::kBufferTypeScalingInputColor: t = &v.color; break;
        case sl::kBufferTypeDepth: t = &v.depth; break;
        case sl::kBufferTypeMotionVectors: t = &v.mv; break;
        case sl::kBufferTypeScalingOutputColor: t = &v.out; break;
        default: break;
        }
        if (!t)
            continue;
        if (!tags[i].resource || !tags[i].resource->native)
        {
            *t = Tag{};
            continue;
        }
        t->res = (ID3D12Resource*)tags[i].resource->native;
        t->state = tags[i].resource->state;
        t->ext = tags[i].extent;
        t->setAt = g_evals;
    }
}

uint32_t width_of(const Tag& t) { return t.ext.width ? t.ext.width : (uint32_t)t.res->GetDesc().Width; }
uint32_t height_of(const Tag& t) { return t.ext.height ? t.ext.height : t.res->GetDesc().Height; }
}  // namespace

// ---------------------------------------------------------------------------------------------- DLSS functions
sl::Result hk_DLSSGetOptimalSettings(const sl::DLSSOptions& o, sl::DLSSOptimalSettings& s)
{
    const float r = ratio(o.mode);
    const uint32_t w = o.outputWidth == sl::INVALID_UINT ? 1920 : o.outputWidth;
    const uint32_t h = o.outputHeight == sl::INVALID_UINT ? 1080 : o.outputHeight;
    s.optimalRenderWidth = (uint32_t)std::lround(w * r);
    s.optimalRenderHeight = (uint32_t)std::lround(h * r);
    s.optimalSharpness = 0.0f;
    // dynamic resolution may go down to ratio 2.5 (the NCHW8 network's limit)
    s.renderWidthMin = (uint32_t)std::lround(w * 0.4f), s.renderHeightMin = (uint32_t)std::lround(h * 0.4f);
    s.renderWidthMax = w, s.renderHeightMax = h;
    LOGN("slDLSSGetOptimalSettings mode %u output %ux%u -> render %ux%u", (unsigned)o.mode, w, h,
         s.optimalRenderWidth, s.optimalRenderHeight);
    return sl::Result::eOk;
}

sl::Result hk_DLSSGetState(const sl::ViewportHandle&, sl::DLSSState& s)
{
    s.estimatedVRAMUsageInBytes = 64ull << 20;
    return sl::Result::eOk;
}

sl::Result hk_DLSSSetOptions(const sl::ViewportHandle& vp, const sl::DLSSOptions& o)
{
    std::lock_guard<std::mutex> lk(g_mx);
    Viewport& v = g_vp[(uint32_t)vp];
    const bool hdr = o.colorBuffersHDR != sl::Boolean::eFalse;
    if (v.hasOptions && (o.outputWidth != v.outW || o.outputHeight != v.outH || hdr != v.hdr))
        retire(v);
    if (!v.hasOptions || o.mode != v.mode || o.outputWidth != v.outW)
        LOGN("slDLSSSetOptions viewport %u mode %u output %ux%u hdr %d preExposure %.3f autoExposure %d",
             (uint32_t)vp, (unsigned)o.mode, o.outputWidth, o.outputHeight, hdr, o.preExposure, o.useAutoExposure);
    v.hasOptions = true;
    v.mode = o.mode;
    v.outW = o.outputWidth, v.outH = o.outputHeight;
    v.preExposure = o.preExposure > 0 ? o.preExposure : 1.0f;
    v.hdr = hdr;
    return sl::Result::eOk;
}

// ---------------------------------------------------------------------------------------------- Streamline core hooks
sl::Result hk_slIsFeatureSupported(sl::Feature f, const sl::AdapterInfo& a)
{
    const sl::Result r = o_IsFeatureSupported ? o_IsFeatureSupported(f, a) : sl::Result::eErrorFeatureMissing;
    if (f == sl::kFeatureDLSS)
    {
        LOGN("slIsFeatureSupported(DLSS): Streamline says %d, Tensorless says supported", (int)r);
        return sl::Result::eOk;
    }
    LOGN("slIsFeatureSupported(feature %u) -> Streamline %d", f, (int)r);
    return r;
}

sl::Result hk_slIsFeatureLoaded(sl::Feature f, bool& loaded)
{
    if (f == sl::kFeatureDLSS)
    {
        loaded = true;
        LOGN("slIsFeatureLoaded(DLSS) -> loaded");
        return sl::Result::eOk;
    }
    const sl::Result r = o_IsFeatureLoaded ? o_IsFeatureLoaded(f, loaded) : sl::Result::eErrorFeatureMissing;
    LOGN("slIsFeatureLoaded(feature %u) -> Streamline %d, loaded %d", f, (int)r, (int)loaded);
    return r;
}

sl::Result hk_slSetFeatureLoaded(sl::Feature f, bool loaded)
{
    if (f == sl::kFeatureDLSS)
    {
        LOGN("slSetFeatureLoaded(DLSS, %d) -> ok", (int)loaded);
        return sl::Result::eOk;
    }
    return o_SetFeatureLoaded ? o_SetFeatureLoaded(f, loaded) : sl::Result::eErrorFeatureMissing;
}

sl::Result hk_slGetFeatureRequirements(sl::Feature f, sl::FeatureRequirements& req)
{
    const sl::Result r = o_GetFeatureRequirements ? o_GetFeatureRequirements(f, req) : sl::Result::eErrorFeatureMissing;
    if (f != sl::kFeatureDLSS)
        return r;
    req.flags = req.flags | sl::FeatureRequirementFlags::eD3D12Supported;
    if (!req.maxNumViewports)
        req.maxNumViewports = 8;
    LOGN("slGetFeatureRequirements(DLSS): Streamline says %d, reported supported", (int)r);
    return sl::Result::eOk;
}

sl::Result hk_slGetFeatureVersion(sl::Feature f, sl::FeatureVersion& v)
{
    const sl::Result r = o_GetFeatureVersion ? o_GetFeatureVersion(f, v) : sl::Result::eErrorFeatureMissing;
    return f == sl::kFeatureDLSS ? sl::Result::eOk : r;
}

sl::Result hk_slGetFeatureFunction(sl::Feature f, const char* name, void*& fn)
{
    if (f == sl::kFeatureDLSS && name)
    {
        if (!strcmp(name, "slDLSSGetOptimalSettings")) fn = (void*)&hk_DLSSGetOptimalSettings;
        else if (!strcmp(name, "slDLSSGetState")) fn = (void*)&hk_DLSSGetState;
        else if (!strcmp(name, "slDLSSSetOptions")) fn = (void*)&hk_DLSSSetOptions;
        else fn = nullptr;
        LOGN("slGetFeatureFunction(DLSS, %s) -> %s", name, fn ? "Tensorless" : "none");
        return fn ? sl::Result::eOk : sl::Result::eErrorMissingOrInvalidAPI;
    }
    const sl::Result r = o_GetFeatureFunction ? o_GetFeatureFunction(f, name, fn) : sl::Result::eErrorFeatureMissing;
    LOGN("slGetFeatureFunction(feature %u, %s) -> Streamline %d", f, name ? name : "?", (int)r);
    return r;
}

sl::Result hk_slSetTag(const sl::ViewportHandle& vp, const sl::ResourceTag* tags, uint32_t n, sl::CommandBuffer* cmd)
{
    record_tags((uint32_t)vp, tags, n);
    if (o_SetTag)
        o_SetTag(vp, tags, n, cmd);
    return sl::Result::eOk;
}

sl::Result hk_slSetTagForFrame(const sl::FrameToken& fr, const sl::ViewportHandle& vp, const sl::ResourceTag* tags,
                               uint32_t n, sl::CommandBuffer* cmd)
{
    record_tags((uint32_t)vp, tags, n);
    if (o_SetTagForFrame)
        o_SetTagForFrame(fr, vp, tags, n, cmd);
    return sl::Result::eOk;
}

sl::Result hk_slSetConstants(const sl::Constants& c, const sl::FrameToken& fr, const sl::ViewportHandle& vp)
{
    {
        std::lock_guard<std::mutex> lk(g_mx);
        Viewport& v = g_vp[(uint32_t)vp];
        v.hasConstants = true;
        v.jx = c.jitterOffset.x, v.jy = c.jitterOffset.y;
        v.mvsx = c.mvecScale.x, v.mvsy = c.mvecScale.y;
        v.reset = c.reset == sl::Boolean::eTrue;
        v.depthInv = c.depthInverted == sl::Boolean::eTrue;
    }
    if (o_SetConstants)
        o_SetConstants(c, fr, vp);
    return sl::Result::eOk;
}

sl::Result hk_slAllocateResources(sl::CommandBuffer* cmd, sl::Feature f, const sl::ViewportHandle& vp)
{
    if (f == sl::kFeatureDLSS)
        return sl::Result::eOk;
    return o_AllocateResources ? o_AllocateResources(cmd, f, vp) : sl::Result::eErrorFeatureMissing;
}

sl::Result hk_slFreeResources(sl::Feature f, const sl::ViewportHandle& vp)
{
    if (f == sl::kFeatureDLSS)
    {
        std::lock_guard<std::mutex> lk(g_mx);
        retire(g_vp[(uint32_t)vp]);
        LOGN("slFreeResources(DLSS, viewport %u)", (uint32_t)vp);
        return sl::Result::eOk;
    }
    return o_FreeResources ? o_FreeResources(f, vp) : sl::Result::eErrorFeatureMissing;
}

sl::Result hk_slEvaluateFeature(sl::Feature f, const sl::FrameToken& fr, const sl::BaseStructure** inputs, uint32_t n,
                                sl::CommandBuffer* cmd)
{
    if (f != sl::kFeatureDLSS)
    {
        static int other = 0;
        if (other++ < 3)
            LOGN("slEvaluateFeature(feature %u) -> Streamline", f);
        return o_EvaluateFeature ? o_EvaluateFeature(f, fr, inputs, n, cmd) : sl::Result::eErrorFeatureMissing;
    }
    uint32_t vp = 0;
    std::vector<sl::ResourceTag> local;
    for (uint32_t i = 0; inputs && i < n; ++i)
        for (const sl::BaseStructure* s = inputs[i]; s; s = s->next)
        {
            if (same(s->structType, sl::ViewportHandle::s_structType))
                vp = (uint32_t)*(const sl::ViewportHandle*)s;
            else if (same(s->structType, sl::ResourceTag::s_structType))
                local.push_back(*(const sl::ResourceTag*)s);
        }
    if (!local.empty())
        record_tags(vp, local.data(), (uint32_t)local.size());

    std::lock_guard<std::mutex> lk(g_mx);
    ++g_evals;
    for (size_t i = 0; i < g_retired.size();)
        if (g_evals - g_retired[i].second > 8)
        {
            delete g_retired[i].first;
            g_retired.erase(g_retired.begin() + i);
        }
        else
            ++i;
    Viewport& v = g_vp[vp];
    {   // Streamline tags live until Present at most; count evaluates that reuse a tag set before the previous one
        static uint64_t stale = 0, fresh = 0;
        const bool old = v.color.setAt + 1 < g_evals || v.mv.setAt + 1 < g_evals || v.out.setAt + 1 < g_evals;
        ++(old ? stale : fresh);
        if (fresh + stale == 300 || (old && stale == 1))
            log("tags: %llu evaluates with tags set since the previous evaluate, %llu reusing older tags",
                (unsigned long long)fresh, (unsigned long long)stale);
    }
    if (!v.color.res || !v.mv.res || !v.out.res)
    {
        LOGN("slEvaluateFeature(DLSS): missing tags (color %p, mv %p, output %p)", (void*)v.color.res,
             (void*)v.mv.res, (void*)v.out.res);
        return sl::Result::eErrorMissingInputParameter;
    }
    ID3D12GraphicsCommandList* cl = (ID3D12GraphicsCommandList*)cmd;
    if (o_GetNativeInterface)
    {
        void* native = nullptr;
        if (o_GetNativeInterface(cmd, &native) == sl::Result::eOk && native)
            cl = (ID3D12GraphicsCommandList*)native;
    }
    const uint32_t outW = v.outW && v.outW != sl::INVALID_UINT ? v.outW : width_of(v.out);
    const uint32_t outH = v.outH && v.outH != sl::INVALID_UINT ? v.outH : height_of(v.out);
    if (!v.run && !v.runFailed)
    {
        ID3D12Device* dev = nullptr;
        v.color.res->GetDevice(IID_PPV_ARGS(&dev));
        load_settings();
        v.run = new Runner;
        if (!dev || !v.run->init(dev, v.hdr, v.depthInv, outW, outH, outW, outH))
        {
            log("network unavailable: %s", v.run->error().c_str());
            overlay::report_error(v.run->error().c_str());
            delete v.run;
            v.run = nullptr;
            v.runFailed = true;
        }
        if (dev)
            dev->Release();
    }
    if (!v.run)
        return sl::Result::eErrorFeatureFailedToLoad;

    Inputs in;
    in.cl = cl;
    in.color = v.color.res, in.colorState = (D3D12_RESOURCE_STATES)v.color.state;
    in.mv = v.mv.res, in.mvState = (D3D12_RESOURCE_STATES)v.mv.state;
    in.depth = v.depth.res, in.depthState = (D3D12_RESOURCE_STATES)v.depth.state;
    in.out = v.out.res, in.outState = (D3D12_RESOURCE_STATES)v.out.state;
    in.renderW = width_of(v.color), in.renderH = height_of(v.color);
    in.outW = outW, in.outH = outH;
    in.jitterX = v.jx, in.jitterY = v.jy;
    const uint32_t mvw = width_of(v.mv), mvh = height_of(v.mv);
    in.mvDisplayRes = mvw >= outW && outW > in.renderW;
    // Streamline: normalized motion = mv * mvecScale; pixels of the motion vector texture = normalized * its size.
    // Some games pass pixel motion with mvecScale 1: the probe (runner) measures the raw values, and anything beyond
    // 1 screen per frame can only be pixels. The menu can force the units.
    int units = g_ui.mvUnits;
    if (units == 0)
    {
        // raw values after mvecScale: normalized motion never exceeds one screen per frame, so a p99 above 1 means
        // pixels. Sticky: a slow pan in pixels (p99 < 1) must not flip back to normalized and smear the history.
        const float scaled = v.run->mvP99 * std::max(std::fabs(v.mvsx), std::fabs(v.mvsy));
        if (v.run->mvP99 >= 0 && scaled > 1.0f)
            v.mvPixels = true;
        units = v.mvPixels ? 3 : 1;
    }
    const float sw = (float)(in.mvDisplayRes ? outW : std::min(mvw, in.renderW));
    const float sh = (float)(in.mvDisplayRes ? outH : std::min(mvh, in.renderH));
    const float k = units == 3 ? 1.0f : units == 2 ? 0.5f : 1.0f;
    in.mvScaleX = v.mvsx * (units == 3 ? 1.0f : sw * k);
    in.mvScaleY = v.mvsy * (units == 3 ? 1.0f : sh * k);
    {
        static int lastUnits = -1;
        static const char* un[] = {"", "znormalizowane", "znormalizowane x1/2", "piksele"};
        char info[160];
        if (v.run->mvP99 >= 0)
            snprintf(info, sizeof info, "Wektory ruchu: %s%s (typowo %.4f, p99 %.4f)", un[units],
                     g_ui.mvUnits == 0 ? " (auto)" : "", v.run->mvMedian, v.run->mvP99);
        else
            snprintf(info, sizeof info, "Wektory ruchu: %s%s (pomiar za chwilę)", un[units],
                     g_ui.mvUnits == 0 ? " (auto)" : "");
        overlay::report_info(info);
        if (units != lastUnits)
        {
            log("motion vector units: %s (setting %d, probe p99 %.5f)", un[units], g_ui.mvUnits, v.run->mvP99);
            lastUnits = units;
        }
    }
    in.reset = v.reset;
    in.preExposure = v.preExposure;
    static bool first = true;
    if (first)
    {
        first = false;
        log("first evaluate: viewport %u render %ux%u output %ux%u mv %ux%u (display %d) jitter (%.3f %.3f) "
            "mvecScale (%.5f %.5f) states color 0x%x mv 0x%x out 0x%x", vp, in.renderW, in.renderH, outW, outH, mvw,
            mvh, in.mvDisplayRes, v.jx, v.jy, v.mvsx, v.mvsy, v.color.state, v.mv.state, v.out.state);
    }
    const UiState ui = g_ui;   // one copy per frame: the menu (Present thread) may change g_ui meanwhile
    // the game's command-list state goes back after our work, as Streamline does (cl_state.h)
    clstate::install(cl);
    clstate::State snap;
    const bool haveState = clstate::snapshot(cl, snap);
    static int stateLog = 0;
    if (stateLog < 3)
    {
        ++stateLog;
        log("command list state before evaluate: %s (heaps %u, compute root signature %p, pipeline %p)",
            haveState ? "known" : "unknown", snap.nheaps, (void*)snap.crs, (void*)snap.pso);
    }
    if (const int nc = overlay::take_capture_request())
        v.run->request_capture(nc);
    const bool ok = v.run->evaluate(in, ui, Panel{});
    {
        static int lastCap = -1;
        static std::string lastPath;
        const int cs = v.run->capture_state();
        if (cs != lastCap || v.run->lastCapture != lastPath)
        {
            lastCap = cs, lastPath = v.run->lastCapture;
            if (cs > 0)
                overlay::report_capture(("Zapisuję klatki... (" + std::to_string(cs) + ")").c_str());
            else if (!lastPath.empty())
                overlay::report_capture(("Zapisano: " + lastPath).c_str());
        }
    }
    if (haveState)
        clstate::restore(cl, snap);
    if (!ok)
    {
        LOGN("evaluate failed: %s", v.run->error().c_str());
        return sl::Result::eErrorComputeFailed;
    }
    static const char* modes[] = {"wył.", "DLSS Wydajność", "DLSS Zrównoważony", "DLSS Jakość",
                                  "DLSS Ultra wydajność", "DLSS Ultra jakość", "DLAA"};
    overlay::report(v.run->gpuMs(), in.renderW, in.renderH, outW, outH, modes[std::min<uint32_t>((uint32_t)v.mode, 6)],
                    v.hdr);
    v.reset = false;
    return sl::Result::eOk;
}

namespace {
struct Hook
{
    const char* name;
    void* fn;
    void** orig;
};

void patch_imports()
{
    const Hook hooks[] = {
        {"slIsFeatureSupported", (void*)&hk_slIsFeatureSupported, (void**)&o_IsFeatureSupported},
        {"slIsFeatureLoaded", (void*)&hk_slIsFeatureLoaded, (void**)&o_IsFeatureLoaded},
        {"slSetFeatureLoaded", (void*)&hk_slSetFeatureLoaded, (void**)&o_SetFeatureLoaded},
        {"slGetFeatureRequirements", (void*)&hk_slGetFeatureRequirements, (void**)&o_GetFeatureRequirements},
        {"slGetFeatureVersion", (void*)&hk_slGetFeatureVersion, (void**)&o_GetFeatureVersion},
        {"slGetFeatureFunction", (void*)&hk_slGetFeatureFunction, (void**)&o_GetFeatureFunction},
        {"slSetTag", (void*)&hk_slSetTag, (void**)&o_SetTag},
        {"slSetTagForFrame", (void*)&hk_slSetTagForFrame, (void**)&o_SetTagForFrame},
        {"slSetConstants", (void*)&hk_slSetConstants, (void**)&o_SetConstants},
        {"slEvaluateFeature", (void*)&hk_slEvaluateFeature, (void**)&o_EvaluateFeature},
        {"slAllocateResources", (void*)&hk_slAllocateResources, (void**)&o_AllocateResources},
        {"slFreeResources", (void*)&hk_slFreeResources, (void**)&o_FreeResources},
    };
    auto* base = (BYTE*)GetModuleHandleW(nullptr);
    auto* nt = (IMAGE_NT_HEADERS*)(base + ((IMAGE_DOS_HEADER*)base)->e_lfanew);
    const IMAGE_DATA_DIRECTORY& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (!dir.VirtualAddress)
        return;
    int patched = 0;
    for (auto* imp = (IMAGE_IMPORT_DESCRIPTOR*)(base + dir.VirtualAddress); imp->Name; ++imp)
    {
        if (_stricmp((const char*)(base + imp->Name), "sl.interposer.dll"))
            continue;
        auto* thunk = (IMAGE_THUNK_DATA*)(base + imp->FirstThunk);
        auto* names = (IMAGE_THUNK_DATA*)(base + (imp->OriginalFirstThunk ? imp->OriginalFirstThunk : imp->FirstThunk));
        for (; names->u1.AddressOfData; ++names, ++thunk)
        {
            if (IMAGE_SNAP_BY_ORDINAL(names->u1.Ordinal))
                continue;
            const char* nm = (const char*)((IMAGE_IMPORT_BY_NAME*)(base + names->u1.AddressOfData))->Name;
            if (!strcmp(nm, "slGetNativeInterface"))
                o_GetNativeInterface = (PFun_slGetNativeInterface*)thunk->u1.Function;
            for (const Hook& h : hooks)
                if (!strcmp(nm, h.name))
                {
                    *h.orig = (void*)thunk->u1.Function;
                    DWORD old;
                    VirtualProtect(&thunk->u1.Function, sizeof(void*), PAGE_READWRITE, &old);
                    thunk->u1.Function = (ULONGLONG)h.fn;
                    VirtualProtect(&thunk->u1.Function, sizeof(void*), old, &old);
                    ++patched;
                    log("  redirected %s", nm);
                }
        }
    }
    log("Tensorless DLSS slot: %d Streamline imports redirected", patched);
}
}  // namespace
}  // namespace gtx

using namespace gtx;

// test entry points (tools: src/test/host_sl.cpp calls the hooks directly)
extern "C" __declspec(dllexport) void* TensorlessHook(const char* name)
{
    struct { const char* n; void* f; } t[] = {
        {"slIsFeatureSupported", (void*)&hk_slIsFeatureSupported}, {"slGetFeatureFunction", (void*)&hk_slGetFeatureFunction},
        {"slSetTagForFrame", (void*)&hk_slSetTagForFrame}, {"slSetConstants", (void*)&hk_slSetConstants},
        {"slEvaluateFeature", (void*)&hk_slEvaluateFeature}, {"slFreeResources", (void*)&hk_slFreeResources},
    };
    for (auto& x : t)
        if (!strcmp(x.n, name))
            return x.f;
    return nullptr;
}

#ifdef TL_PROXY
void tl_proxy_init();            // build/gen/proxy_<name>.cpp: this DLL stands in for a system DLL and forwards it
const wchar_t* tl_proxy_name();
#endif

BOOL WINAPI DllMain(HINSTANCE h, DWORD reason, LPVOID)
{
    if (reason == DLL_PROCESS_ATTACH)
    {
        g_self = h;
        DisableThreadLibraryCalls(h);
#ifdef TL_PROXY
        tl_proxy_init();
        log("Tensorless loaded as %ls", tl_proxy_name());
#endif
        load_settings();
        patch_imports();
        overlay::install("slot DLSS", false);
    }
    return TRUE;
}
