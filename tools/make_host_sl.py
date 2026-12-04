"""make_host_sl.py: derives src/test/host_sl.cpp (Streamline-path host test) from src/test/host.cpp (FSR-path)."""
from pathlib import Path

T = Path(__file__).resolve().parent.parent / "src" / "test"
s = (T / "host.cpp").read_text(encoding="utf-8")


def cut(s, a_marker, b_marker, new):
    a, b = s.index(a_marker), s.index(b_marker)
    return s[:a] + new + s[b:]


head_old = s[:s.index("#define WIN32_LEAN_AND_MEAN")]
s = s.replace(head_old, """// host_sl.exe SEQ_DIR OUT_FILE: plays a Streamline game to Tensorless.asi in its folder: calls the plugin's Streamline
// hooks as the game would (DLSS supported?, slDLSSSetOptions, tags, constants, slEvaluateFeature) with the frames of
// tools/make_seq.py; output of the last frame to OUT_FILE. No Streamline needed: the hooks run without originals.
""")
s = s.replace('#include "ffx_api.h"\n#include "ffx_upscale.h"\n#include "dx12/ffx_api_dx12.h"\n',
              '#include <d3d11.h>\n#include "sl.h"\n#include "sl_dlss.h"\n')
s = cut(s, '    HMODULE dll = LoadLibraryW(L"amd_fidelityfx_upscaler_dx12.dll");', '    IDXGIFactory4* fac', r'''    HMODULE dll = LoadLibraryW(L"Tensorless.asi");
    if (!dll) { printf("cannot load the plugin (%lu)\n", GetLastError()); return 1; }
    auto hook = (void* (*)(const char*))GetProcAddress(dll, "TensorlessHook");
    auto isSupported = (PFun_slIsFeatureSupported*)hook("slIsFeatureSupported");
    auto getFn = (PFun_slGetFeatureFunction*)hook("slGetFeatureFunction");
    auto setTags = (PFun_slSetTagForFrame*)hook("slSetTagForFrame");
    auto setConsts = (PFun_slSetConstants*)hook("slSetConstants");
    auto evaluate = (PFun_slEvaluateFeature*)hook("slEvaluateFeature");
    auto freeRes = (PFun_slFreeResources*)hook("slFreeResources");

''')
s = cut(s, '    ffxCreateBackendDX12Desc be{};', '    LARGE_INTEGER f0, f1, fq;', r'''    struct Token : sl::FrameToken { uint32_t v = 0; operator uint32_t() const override { return v; } } token;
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

''')
s = cut(s, '        ffxDispatchDescUpscale d{};', '        submit();\n    }\n    QueryPerformanceCounter(&f1);', r'''        token.v = n;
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
''')
s = s.replace('    printf("destroy rc %u\\n", destroy(&ctx, nullptr));', '    printf("free %d\\n", (int)freeRes(sl::kFeatureDLSS, vp));')
assert "ffx" not in s, [l for l in s.splitlines() if "ffx" in l]
(T / "host_sl.cpp").write_text(s, encoding="utf-8")
print("written")
