// Tensorless overlay: Dear ImGui (MIT) on the game's swap chain, drawn in the Present hook so it comes after the
// game's post-processing (no motion blur / depth of field on it). Hooks: the swap chain and factory vtables of
// dxgi.dll and ExecuteCommandLists of the D3D12 command queue (found on a hidden dummy swap chain), plus the game's
// imports of SetCursorPos / ClipCursor while the menu is open (so the mouse can move).
#include "overlay.h"
#include "ui.h"
#include "imgui.h"
#include "imgui_impl_dx12.h"
#include <dxgi1_6.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace gtx::overlay {
namespace {
using PresentFn = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain*, UINT, UINT);
using Present1Fn = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain1*, UINT, UINT, const DXGI_PRESENT_PARAMETERS*);
using ResizeFn = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain*, UINT, UINT, UINT, DXGI_FORMAT, UINT);
using Resize1Fn = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain3*, UINT, UINT, UINT, DXGI_FORMAT, UINT, const UINT*,
                                               IUnknown* const*);
using ExecFn = void(STDMETHODCALLTYPE*)(ID3D12CommandQueue*, UINT, ID3D12CommandList* const*);
using CreateHwndFn = HRESULT(STDMETHODCALLTYPE*)(IDXGIFactory2*, IUnknown*, HWND, const DXGI_SWAP_CHAIN_DESC1*,
                                                  const DXGI_SWAP_CHAIN_FULLSCREEN_DESC*, IDXGIOutput*,
                                                  IDXGISwapChain1**);
using CreateFn = HRESULT(STDMETHODCALLTYPE*)(IDXGIFactory*, IUnknown*, DXGI_SWAP_CHAIN_DESC*, IDXGISwapChain**);
using SetCursorPosFn = BOOL(WINAPI*)(int, int);
using ClipCursorFn = BOOL(WINAPI*)(const RECT*);

PresentFn oPresent = nullptr;
Present1Fn oPresent1 = nullptr;
ResizeFn oResize = nullptr;
Resize1Fn oResize1 = nullptr;
ExecFn oExec = nullptr;
CreateHwndFn oCreateHwnd = nullptr;
CreateFn oCreate = nullptr;
SetCursorPosFn oSetCursorPos = nullptr;
ClipCursorFn oClipCursor = nullptr;

std::string g_slot;
bool g_canSwitch = false;
std::atomic<ID3D12CommandQueue*> g_anyQueue{nullptr};   // first direct queue the game used (fallback)
std::mutex g_mx;                                          // swap chain -> its queue, network stats
std::atomic<int> g_capReq{0};                              // frame capture asked for in the menu (frames)
std::string g_capMsg;                                      // frame capture status (g_mx)
std::map<void*, ID3D12CommandQueue*> g_scQueue;
thread_local bool t_inPresent = false;

// ---------------------------------------------------------------------------------------------- statistics
const int HIST = 600;
struct Stats
{
    float frame[HIST] = {};      // ms between presents
    float net[HIST] = {};        // network GPU ms (0 = not run that frame)
    int pos = 0, count = 0;
    LARGE_INTEGER last{}, freq{};
    float netMs = 0;
    uint32_t rw = 0, rh = 0, ow = 0, oh = 0;
    char mode[32] = "";
    bool hdr = false;
    uint64_t reports = 0, reportsSeen = 0;
    int idleFrames = 1000;
    std::string error, info;
    uint64_t vramUsed = 0, vramBudget = 0;
    std::string gpuName;
} g_st;

// ---------------------------------------------------------------------------------------------- D3D12 state
struct Gfx
{
    IDXGISwapChain3* sc = nullptr;
    ID3D12Device* dev = nullptr;
    ID3D12CommandQueue* q = nullptr;
    HWND hwnd = nullptr;
    UINT nbuf = 0;
    DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
    ID3D12DescriptorHeap* rtvHeap = nullptr;
    ID3D12DescriptorHeap* srvHeap = nullptr;
    UINT rtvInc = 0, srvInc = 0;
    std::vector<bool> srvUsed;
    std::vector<ID3D12CommandAllocator*> alloc;
    std::vector<UINT64> fenceVal;
    ID3D12GraphicsCommandList* cl = nullptr;
    ID3D12Fence* fence = nullptr;
    UINT64 fv = 0;
    HANDLE ev = nullptr;
    WNDPROC oldProc = nullptr;
    bool ok = false, failed = false;
    IDXGIAdapter3* adapter = nullptr;
} g;

bool g_keys[256] = {};
bool key_edge(int vk)
{
    const bool down = (GetAsyncKeyState(vk) & 0x8000) != 0;
    const bool e = down && !g_keys[vk];
    g_keys[vk] = down;
    return e;
}

void* patch_vt(void* obj, int idx, void* fn)
{
    void** vt = *(void***)obj;
    void* old = vt[idx];
    if (old == fn)
        return nullptr;
    DWORD p;
    VirtualProtect(&vt[idx], sizeof(void*), PAGE_READWRITE, &p);
    vt[idx] = fn;
    VirtualProtect(&vt[idx], sizeof(void*), p, &p);
    return old;
}

template <class T> void rel(T*& p)
{
    if (p)
        p->Release();
    p = nullptr;
}

void shutdown_gfx()
{
    if (g.ok)
    {
        if (g.fence && g.fence->GetCompletedValue() < g.fv)
        {
            g.fence->SetEventOnCompletion(g.fv, g.ev);
            WaitForSingleObject(g.ev, 2000);
        }
        ImGui_ImplDX12_Shutdown();
    }
    for (auto*& a : g.alloc)
        rel(a);
    g.alloc.clear();
    rel(g.cl), rel(g.fence), rel(g.rtvHeap), rel(g.srvHeap), rel(g.dev), rel(g.adapter);
    g.ok = false;
    g.sc = nullptr;
}

// ---------------------------------------------------------------------------------------------- input
// wheel and characters arrive on the window thread; ImGui runs on the Present thread and is not thread-safe, so they
// wait here until render() hands them over
std::mutex g_inMx;
std::vector<std::pair<int, float>> g_inQ;   // (0 wheel, delta) / (1 character, code)

LRESULT CALLBACK wndproc(HWND h, UINT m, WPARAM w, LPARAM l)
{
    if (g_ui.menu && ImGui::GetCurrentContext())
    {
        switch (m)
        {
        case WM_MOUSEWHEEL:
        {
            std::lock_guard<std::mutex> lk(g_inMx);
            if (g_inQ.size() < 256)
                g_inQ.push_back({0, (float)GET_WHEEL_DELTA_WPARAM(w) / WHEEL_DELTA});
            return 0;
        }
        case WM_CHAR:
        {
            std::lock_guard<std::mutex> lk(g_inMx);
            if (g_inQ.size() < 256)
                g_inQ.push_back({1, (float)(unsigned short)w});
            return 0;
        }
        case WM_INPUT:   // keep the game from reading the mouse and keyboard while the menu is open
            return DefWindowProcW(h, m, w, l);
        case WM_MOUSEMOVE: case WM_LBUTTONDOWN: case WM_LBUTTONUP: case WM_LBUTTONDBLCLK: case WM_RBUTTONDOWN:
        case WM_RBUTTONUP: case WM_RBUTTONDBLCLK: case WM_MBUTTONDOWN: case WM_MBUTTONUP: case WM_MOUSEHWHEEL:
        case WM_KEYDOWN: case WM_KEYUP:
            return 0;
        default:
            break;
        }
    }
    return CallWindowProcW(g.oldProc, h, m, w, l);
}

BOOL WINAPI hk_SetCursorPos(int x, int y) { return g_ui.menu ? TRUE : oSetCursorPos(x, y); }
BOOL WINAPI hk_ClipCursor(const RECT* r) { return oClipCursor(g_ui.menu ? nullptr : r); }

// ---------------------------------------------------------------------------------------------- look
void style(float scale)
{
    ImGuiStyle& s = ImGui::GetStyle();
    s = ImGuiStyle();
    ImGui::StyleColorsDark(&s);
    s.WindowRounding = 10, s.ChildRounding = 8, s.FrameRounding = 6, s.GrabRounding = 6, s.TabRounding = 6;
    s.PopupRounding = 6, s.ScrollbarRounding = 8;
    s.WindowPadding = ImVec2(14, 12), s.FramePadding = ImVec2(10, 6), s.ItemSpacing = ImVec2(10, 8);
    s.WindowBorderSize = 1, s.FrameBorderSize = 0;
    const ImVec4 accent(0.184f, 0.490f, 1.0f, 1.0f);   // #2f7dff
    ImVec4* c = s.Colors;
    c[ImGuiCol_WindowBg] = ImVec4(0.06f, 0.07f, 0.10f, 0.94f);
    c[ImGuiCol_ChildBg] = ImVec4(0.09f, 0.10f, 0.14f, 1.0f);
    c[ImGuiCol_PopupBg] = ImVec4(0.07f, 0.08f, 0.11f, 0.98f);
    c[ImGuiCol_Border] = ImVec4(0.20f, 0.24f, 0.34f, 0.60f);
    c[ImGuiCol_FrameBg] = ImVec4(0.12f, 0.14f, 0.20f, 1.0f);
    c[ImGuiCol_FrameBgHovered] = ImVec4(0.16f, 0.20f, 0.30f, 1.0f);
    c[ImGuiCol_FrameBgActive] = ImVec4(0.18f, 0.25f, 0.40f, 1.0f);
    c[ImGuiCol_TitleBg] = c[ImGuiCol_TitleBgActive] = c[ImGuiCol_TitleBgCollapsed] = ImVec4(0.06f, 0.07f, 0.10f, 1.0f);
    c[ImGuiCol_CheckMark] = c[ImGuiCol_SliderGrab] = accent;
    c[ImGuiCol_SliderGrabActive] = ImVec4(0.40f, 0.62f, 1.0f, 1.0f);
    c[ImGuiCol_Button] = ImVec4(0.14f, 0.18f, 0.27f, 1.0f);
    c[ImGuiCol_ButtonHovered] = ImVec4(0.18f, 0.32f, 0.60f, 1.0f);
    c[ImGuiCol_ButtonActive] = accent;
    c[ImGuiCol_Header] = ImVec4(0.14f, 0.20f, 0.34f, 1.0f);
    c[ImGuiCol_HeaderHovered] = ImVec4(0.18f, 0.30f, 0.55f, 1.0f);
    c[ImGuiCol_HeaderActive] = accent;
    c[ImGuiCol_Tab] = ImVec4(0.10f, 0.12f, 0.18f, 1.0f);
    c[ImGuiCol_TabHovered] = ImVec4(0.18f, 0.32f, 0.60f, 1.0f);
    c[ImGuiCol_TabSelected] = ImVec4(0.16f, 0.30f, 0.62f, 1.0f);
    c[ImGuiCol_Separator] = ImVec4(0.20f, 0.24f, 0.34f, 0.8f);
    c[ImGuiCol_PlotLines] = accent;
    c[ImGuiCol_PlotHistogram] = accent;
    s.ScaleAllSizes(scale);
}

// ---------------------------------------------------------------------------------------------- UI
float percentile_low(const float* v, int n, float frac)   // FPS of the slowest frac of frames
{
    if (n < 10)
        return 0;
    std::vector<float> t(v, v + n);
    std::sort(t.begin(), t.end(), std::greater<float>());
    const int k = std::max(1, (int)(n * frac));
    double s = 0;
    for (int i = 0; i < k; ++i)
        s += t[i];
    return s > 0 ? (float)(1000.0 * k / s) : 0;
}

void graph(const char* id, const float* ring, int count, int pos, float height, float limit, const char* unit,
           const float* marks, int nmarks)
{
    const float w = ImGui::GetContentRegionAvail().x;
    ImVec2 p0 = ImGui::GetCursorScreenPos(), p1(p0.x + w, p0.y + height);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p0, p1, IM_COL32(16, 19, 28, 230), 6);
    const int n = std::min(count, 300);
    float maxv = limit;
    for (int i = 0; i < n; ++i)
        maxv = std::max(maxv, ring[(pos - 1 - i + HIST) % HIST]);
    maxv *= 1.1f;
    for (int i = 0; i < nmarks; ++i)
    {
        if (marks[i] > maxv)
            continue;
        const float y = p1.y - marks[i] / maxv * height;
        dl->AddLine(ImVec2(p0.x, y), ImVec2(p1.x, y), IM_COL32(90, 100, 130, 120));
        char b[32];
        snprintf(b, sizeof b, "%.0f %s", marks[i], unit);
        dl->AddText(ImVec2(p0.x + 4, y - ImGui::GetFontSize()), IM_COL32(140, 150, 180, 200), b);
    }
    if (n > 1)
    {
        std::vector<ImVec2> pts;
        for (int i = n - 1; i >= 0; --i)
        {
            const float v = ring[(pos - 1 - i + HIST) % HIST];
            pts.push_back(ImVec2(p1.x - (float)i / 299.0f * w, p1.y - std::min(v, maxv) / maxv * height));
        }
        dl->AddPolyline(pts.data(), (int)pts.size(), IM_COL32(47, 125, 255, 255), 0, 1.6f);
    }
    ImGui::Dummy(ImVec2(w, height));
    (void)id;
}

void perf_window(bool interactive)
{
    Stats& s = g_st;
    const int n = std::min(s.count, HIST);
    double sum = 0;
    int k = 0;
    for (int i = 0; i < n && sum < 1000.0; ++i, ++k)
        sum += s.frame[(s.pos - 1 - i + HIST) % HIST];
    const float fps = sum > 0 ? (float)(1000.0 * k / sum) : 0;
    const float ft = n ? s.frame[(s.pos - 1 + HIST) % HIST] : 0;
    const bool active = s.idleFrames < 30;
    ImGui::SetNextWindowPos(ImVec2(14, 14), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowBgAlpha(0.82f);
    ImGuiWindowFlags f = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                         ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav;
    if (!interactive)
        f |= ImGuiWindowFlags_NoInputs;
    if (!ImGui::Begin("##tensorless_perf", nullptr, f))
    {
        ImGui::End();
        return;
    }
    const ImVec4 blue(0.40f, 0.62f, 1.0f, 1.0f), dim(0.62f, 0.66f, 0.76f, 1.0f);
    ImGui::TextColored(blue, "Tensorless");
    ImGui::SameLine();
    ImGui::Text("%.0f FPS", fps);
    ImGui::SameLine();
    ImGui::TextColored(dim, "%.1f ms", ft);
    ImGui::SameLine();
    if (active)
        ImGui::Text("| sieć %.2f ms", s.netMs);
    else
        ImGui::TextColored(dim, "| sieć nieaktywna");
    if (g_ui.perf >= 2)
    {
        ImGui::Separator();
        const float lo1 = percentile_low(s.frame, n, 0.01f), lo01 = percentile_low(s.frame, n, 0.001f);
        float mn = 1e9f, mx = 0;
        for (int i = 0; i < n; ++i)
            mn = std::min(mn, s.frame[i]), mx = std::max(mx, s.frame[i]);
        if (!n)
            mn = 0;
        ImGui::Text("1%% low %.0f FPS   0.1%% low %.0f FPS", lo1, lo01);
        ImGui::TextColored(dim, "czas klatki: min %.1f  max %.1f ms", mn, mx);
        ImGui::Dummy(ImVec2(360 * g_ui.uiScale, 0));
        ImGui::TextColored(dim, "Czas klatki (ostatnie 300)");
        const float fm[] = {16.7f, 33.3f};
        graph("ft", s.frame, s.count, s.pos, 80 * g_ui.uiScale, 20.0f, "ms", fm, 2);
        ImGui::TextColored(dim, "Tensorless na GPU");
        const float nm[] = {5.0f, 10.0f};
        graph("net", s.net, s.count, s.pos, 60 * g_ui.uiScale, 8.0f, "ms", nm, 2);
        if (active)
            ImGui::Text("%ux%u -> %ux%u  %s  %s", s.rw, s.rh, s.ow, s.oh, s.mode, s.hdr ? "HDR" : "SDR");
        if (s.vramBudget)
            ImGui::TextColored(dim, "VRAM %.2f / %.2f GB", s.vramUsed / 1073741824.0, s.vramBudget / 1073741824.0);
    }
    ImGui::End();
}

void menu_window()
{
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(vp->Size.x * 0.5f, vp->Size.y * 0.5f), ImGuiCond_FirstUseEver, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(560 * g_ui.uiScale, 0), ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Tensorless##menu", &g_ui.menu, ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_AlwaysAutoResize))
    {
        ImGui::End();
        return;
    }
    bool changed = false;
    const ImVec4 dim(0.62f, 0.66f, 0.76f, 1.0f), ok(0.45f, 0.85f, 0.55f, 1.0f), bad(1.0f, 0.45f, 0.40f, 1.0f);
    const bool active = g_st.idleFrames < 30;
    std::string err;
    {
        std::lock_guard<std::mutex> lk(g_mx);   // report_error() writes it from the render thread
        err = g_st.error;
    }
    if (!err.empty())
        ImGui::TextColored(bad, "Sieć nie wystartowała: %s", err.c_str());
    else if (active)
        ImGui::TextColored(ok, "Aktywny (%s)  %ux%u -> %ux%u  %.2f ms", g_slot.c_str(), g_st.rw, g_st.rh, g_st.ow,
                           g_st.oh, g_st.netMs);
    else
        ImGui::TextColored(dim, "Czeka na grę (%s): wybierz w grze %s", g_slot.c_str(),
                           g_canSwitch ? "AMD FSR" : "DLSS Super Resolution");
    ImGui::Separator();
    if (ImGui::BeginTabBar("tabs"))
    {
        if (ImGui::BeginTabItem("Upscaler"))
        {
            if (g_canSwitch)
                changed |= ImGui::Checkbox("Używaj Tensorless (wyłączone = oryginalny FSR)", &g_ui.modelE);
            static const char* outk[] = {"Automatycznie", "Szybka (fast)", "Średnia (mid)", "Pełna (3x3 256)"};
            ImGui::SetNextItemWidth(220 * g_ui.uiScale);
            changed |= ImGui::Combo("Warstwa wyjściowa", &g_ui.outKernel, outk, 4);
            int j = g_ui.jitterSign > 0 ? 0 : 1, m = g_ui.mvSign > 0 ? 0 : 1;
            ImGui::TextColored(dim, "Jitter");
            ImGui::SameLine(160 * g_ui.uiScale);
            changed |= ImGui::RadioButton("normalny##j", &j, 0);
            ImGui::SameLine();
            changed |= ImGui::RadioButton("odwrócony##j", &j, 1);
            ImGui::TextColored(dim, "Wektory ruchu");
            ImGui::SameLine(160 * g_ui.uiScale);
            changed |= ImGui::RadioButton("normalne##m", &m, 0);
            ImGui::SameLine();
            changed |= ImGui::RadioButton("odwrócone##m", &m, 1);
            g_ui.jitterSign = j ? -1.0f : 1.0f, g_ui.mvSign = m ? -1.0f : 1.0f;
            if (!g_canSwitch)
            {
                static const char* units[] = {"Automatycznie", "Znormalizowane", "Znormalizowane x1/2", "Piksele"};
                ImGui::SetNextItemWidth(220 * g_ui.uiScale);
                changed |= ImGui::Combo("Jednostki wektorów ruchu", &g_ui.mvUnits, units, 4);
                std::string info;
                {
                    std::lock_guard<std::mutex> lk(g_mx);
                    info = g_st.info;
                }
                if (!info.empty())
                    ImGui::TextColored(dim, "%s", info.c_str());
            }
            ImGui::TextColored(dim, "Obraz drga albo jest miękki: zmień jitter.\nSmugi lub duchy w ruchu: zmień wektory ruchu\n"
                                    "(najpierw jednostki, potem kierunek).");
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Wydajność"))
        {
            ImGui::TextColored(dim, "Nakładka z FPS");
            changed |= ImGui::RadioButton("wyłączona", &g_ui.perf, 0);
            ImGui::SameLine();
            changed |= ImGui::RadioButton("kompaktowa", &g_ui.perf, 1);
            ImGui::SameLine();
            changed |= ImGui::RadioButton("szczegółowa", &g_ui.perf, 2);
            if (ImGui::Button("Wyzeruj statystyki"))
            {
                std::fill(std::begin(g_st.frame), std::end(g_st.frame), 0.0f);
                std::fill(std::begin(g_st.net), std::end(g_st.net), 0.0f);
                g_st.count = g_st.pos = 0;
            }
            if (ImGui::Button("Zapisz 16 klatek (diagnostyka)"))
                g_capReq = 16;
            {
                std::string cm;
                {
                    std::lock_guard<std::mutex> lk(g_mx);
                    cm = g_capMsg;
                }
                if (!cm.empty())
                    ImGui::TextWrapped("%s", cm.c_str());
            }
            ImGui::Separator();
            changed |= ImGui::Checkbox("Własne kernele enkodera (szybsze)", &g_ui.ownKernels);
            changed |= ImGui::Checkbox("Wynik prosto do gry, bez kopii (szybsze)", &g_ui.directOut);
            changed |= ImGui::Checkbox("Warstwy int8 (szybsze, jak HelixSR)", &g_ui.int8);
            changed |= ImGui::Checkbox("Wektory ruchu w rozdzielczości renderu (ścieżka NVIDII)", &g_ui.mvLowRes);
            ImGui::TextColored(dim, "Wyłącz, jeśli obraz się psuje: wraca stara wersja tych warstw.");
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Wygląd"))
        {
            ImGui::SetNextItemWidth(220 * g_ui.uiScale);
            if (ImGui::SliderFloat("Skala menu", &g_ui.uiScale, 0.75f, 2.0f, "%.2f"))
                changed = true;
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Info"))
        {
            ImGui::Text("Tensorless test build");
            ImGui::TextColored(dim, "Karta: %s", g_st.gpuName.c_str());
            if (g_st.vramBudget)
                ImGui::TextColored(dim, "VRAM: %.2f / %.2f GB", g_st.vramUsed / 1073741824.0,
                                   g_st.vramBudget / 1073741824.0);
            ImGui::TextColored(dim, "Tryb: %s, %s", g_st.mode, g_st.hdr ? "HDR" : "SDR");
            ImGui::TextColored(dim, "Log: Tensorless.log obok pliku Tensorless");
            ImGui::TextColored(dim, "Insert: menu   Esc: zamknij");
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    ImGui::End();
    if (changed)
        save_settings();
}

// ---------------------------------------------------------------------------------------------- per frame
void srv_alloc(ImGui_ImplDX12_InitInfo*, D3D12_CPU_DESCRIPTOR_HANDLE* cpu, D3D12_GPU_DESCRIPTOR_HANDLE* gpu)
{
    for (size_t i = 0; i < g.srvUsed.size(); ++i)
        if (!g.srvUsed[i])
        {
            g.srvUsed[i] = true;
            cpu->ptr = g.srvHeap->GetCPUDescriptorHandleForHeapStart().ptr + i * g.srvInc;
            gpu->ptr = g.srvHeap->GetGPUDescriptorHandleForHeapStart().ptr + i * g.srvInc;
            return;
        }
    cpu->ptr = 0, gpu->ptr = 0;
}

void srv_free(ImGui_ImplDX12_InitInfo*, D3D12_CPU_DESCRIPTOR_HANDLE cpu, D3D12_GPU_DESCRIPTOR_HANDLE)
{
    const size_t i = (cpu.ptr - g.srvHeap->GetCPUDescriptorHandleForHeapStart().ptr) / g.srvInc;
    if (i < g.srvUsed.size())
        g.srvUsed[i] = false;
}

bool init_gfx(IDXGISwapChain3* sc)
{
    DXGI_SWAP_CHAIN_DESC1 d{};
    if (FAILED(sc->GetDesc1(&d)) || FAILED(sc->GetHwnd(&g.hwnd)) || FAILED(sc->GetDevice(IID_PPV_ARGS(&g.dev))))
        return false;
    {
        std::lock_guard<std::mutex> lk(g_mx);
        auto it = g_scQueue.find(sc);
        g.q = it != g_scQueue.end() ? it->second : g_anyQueue.load();
    }
    if (!g.q)
        return false;   // no queue seen yet: try again next frame
    g.sc = sc, g.nbuf = d.BufferCount, g.fmt = d.Format;
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV, hd.NumDescriptors = g.nbuf;
    if (FAILED(g.dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&g.rtvHeap))))
        return false;
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, hd.NumDescriptors = 64, hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(g.dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&g.srvHeap))))
        return false;
    g.rtvInc = g.dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    g.srvInc = g.dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    g.srvUsed.assign(64, false);
    g.alloc.assign(g.nbuf, nullptr);
    g.fenceVal.assign(g.nbuf, 0);
    for (auto*& a : g.alloc)
        if (FAILED(g.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a))))
            return false;
    if (FAILED(g.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g.alloc[0], nullptr, IID_PPV_ARGS(&g.cl))))
        return false;
    g.cl->Close();
    if (FAILED(g.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g.fence))))
        return false;
    if (!g.ev)
        g.ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);

    if (!ImGui::GetCurrentContext())
    {
        ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.ConfigFlags |= ImGuiConfigFlags_NoMouseCursorChange;
        io.BackendFlags |= ImGuiBackendFlags_HasMouseCursors;
        if (!io.Fonts->AddFontFromFileTTF("C:\\Windows\\Fonts\\segoeui.ttf", 18.0f))
            io.Fonts->AddFontDefault();
        load_settings();
    }
    style(g_ui.uiScale);
    ImGui::GetStyle().FontSizeBase = 18.0f * g_ui.uiScale;
    ImGui_ImplDX12_InitInfo info;
    info.Device = g.dev;
    info.CommandQueue = g.q;
    info.NumFramesInFlight = (int)g.nbuf;
    info.RTVFormat = g.fmt;
    info.DSVFormat = DXGI_FORMAT_UNKNOWN;
    info.SrvDescriptorHeap = g.srvHeap;
    info.SrvDescriptorAllocFn = srv_alloc;
    info.SrvDescriptorFreeFn = srv_free;
    if (!ImGui_ImplDX12_Init(&info))
        return false;
    g.ok = true;
    if (!g.oldProc && g.hwnd)
        g.oldProc = (WNDPROC)SetWindowLongPtrW(g.hwnd, GWLP_WNDPROC, (LONG_PTR)&wndproc);

    // adapter for the VRAM numbers
    {
        LUID luid = g.dev->GetAdapterLuid();
        wchar_t p[MAX_PATH];
        GetSystemDirectoryW(p, MAX_PATH);
        wcscat(p, L"\\dxgi.dll");
        if (HMODULE m = LoadLibraryW(p))
            if (auto create = (HRESULT(WINAPI*)(UINT, REFIID, void**))GetProcAddress(m, "CreateDXGIFactory2"))
            {
                IDXGIFactory4* f = nullptr;
                if (SUCCEEDED(create(0, IID_PPV_ARGS(&f))))
                {
                    f->EnumAdapterByLuid(luid, IID_PPV_ARGS(&g.adapter));
                    f->Release();
                }
            }
        if (g.adapter)
        {
            DXGI_ADAPTER_DESC ad{};
            g.adapter->GetDesc(&ad);
            char b[128];
            WideCharToMultiByte(CP_UTF8, 0, ad.Description, -1, b, sizeof b, nullptr, nullptr);
            g_st.gpuName = b;
        }
    }
    log("overlay ready: swap chain %ux%u, %u buffers, format %u, queue %p", d.Width, d.Height, g.nbuf, (unsigned)d.Format,
        (void*)g.q);
    return true;
}

void render(IDXGISwapChain* raw)
{
    if (t_inPresent)
        return;
    t_inPresent = true;
    IDXGISwapChain3* sc = nullptr;
    if (FAILED(raw->QueryInterface(IID_PPV_ARGS(&sc))))
    {
        t_inPresent = false;
        return;
    }
    // frame statistics
    Stats& s = g_st;
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    if (!s.freq.QuadPart)
        QueryPerformanceFrequency(&s.freq);
    float netThis = 0;
    {
        std::lock_guard<std::mutex> lk(g_mx);
        if (s.reports != s.reportsSeen)
            s.reportsSeen = s.reports, s.idleFrames = 0, netThis = s.netMs;
        else
            ++s.idleFrames;
    }
    if (s.last.QuadPart)
    {
        s.frame[s.pos] = (float)((now.QuadPart - s.last.QuadPart) * 1000.0 / s.freq.QuadPart);
        s.net[s.pos] = netThis;
        s.pos = (s.pos + 1) % HIST;
        s.count = std::min(s.count + 1, HIST);
        // every 5 s a line in Tensorless.log: tests in the game read FPS and network time from it
        static double logMs = 0, sumNet = 0, worst = 0;
        static int frames = 0, nets = 0;
        const float fms = s.frame[(s.pos - 1 + HIST) % HIST];
        logMs += fms, ++frames, worst = std::max(worst, (double)fms);
        if (netThis > 0)
            sumNet += netThis, ++nets;
        if (logMs >= 5000.0)
        {
            log("perf: %.1f FPS (%.2f ms avg, worst %.1f ms), network %s%.2f ms over %d frames, render %ux%u -> %ux%u %s, "
                "own kernels %d", frames * 1000.0 / logMs, logMs / frames, worst, nets ? "" : "inactive ",
                nets ? sumNet / nets : 0.0, nets, s.rw, s.rh, s.ow, s.oh, s.mode, (int)g_ui.ownKernels);
            logMs = sumNet = worst = 0, frames = nets = 0;
        }
    }
    s.last = now;

    DXGI_SWAP_CHAIN_DESC1 d{};
    sc->GetDesc1(&d);
    if (g.ok && (g.sc != sc || g.fmt != d.Format || g.nbuf != d.BufferCount))
        shutdown_gfx();
    if (!g.ok && !g.failed)
    {
        if (!init_gfx(sc))
        {
            if (g.dev)   // a real failure (not just "no queue yet")
                if (g.q)
                {
                    g.failed = true;
                    log("overlay: init failed");
                }
            if (!g.ok)
                shutdown_gfx();
        }
    }
    if (!g.ok)
    {
        sc->Release();
        t_inPresent = false;
        return;
    }

    // input
    DWORD pid = 0;
    GetWindowThreadProcessId(GetForegroundWindow(), &pid);
    const bool focus = pid == GetCurrentProcessId();
    if (focus && key_edge(VK_INSERT))
        g_ui.menu = !g_ui.menu;
    if (focus && g_ui.menu && key_edge(VK_ESCAPE))
        g_ui.menu = false;
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2((float)d.Width, (float)d.Height);
    io.DeltaTime = s.count ? std::max(0.0001f, s.frame[(s.pos - 1 + HIST) % HIST] / 1000.0f) : 1.0f / 60.0f;
    io.MouseDrawCursor = g_ui.menu;
    if (g_ui.menu && focus)
    {
        if (oClipCursor)
            oClipCursor(nullptr);
        else
            ClipCursor(nullptr);
        POINT p;
        GetCursorPos(&p);
        ScreenToClient(g.hwnd, &p);
        RECT rc;
        GetClientRect(g.hwnd, &rc);
        const float sx = rc.right > 0 ? (float)d.Width / rc.right : 1, sy = rc.bottom > 0 ? (float)d.Height / rc.bottom : 1;
        io.AddMousePosEvent(p.x * sx, p.y * sy);
        io.AddMouseButtonEvent(0, (GetAsyncKeyState(VK_LBUTTON) & 0x8000) != 0);
        io.AddMouseButtonEvent(1, (GetAsyncKeyState(VK_RBUTTON) & 0x8000) != 0);
    }
    else
        io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
    if (s.count % 30 == 0 && g.adapter)
    {
        DXGI_QUERY_VIDEO_MEMORY_INFO mi{};
        if (SUCCEEDED(g.adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mi)))
            s.vramUsed = mi.CurrentUsage, s.vramBudget = mi.Budget;
    }
    static float appliedScale = 0;
    if (appliedScale != g_ui.uiScale)
    {
        appliedScale = g_ui.uiScale;
        style(g_ui.uiScale);
        ImGui::GetStyle().FontSizeBase = 18.0f * g_ui.uiScale;
    }

    {
        std::lock_guard<std::mutex> lk(g_inMx);
        for (const auto& e : g_inQ)
            e.first == 0 ? io.AddMouseWheelEvent(0, e.second) : io.AddInputCharacterUTF16((unsigned short)e.second);
        g_inQ.clear();
    }
    ImGui_ImplDX12_NewFrame();
    ImGui::NewFrame();
    if (g_ui.perf > 0)
        perf_window(g_ui.menu);
    if (g_ui.menu)
        menu_window();
    ImGui::Render();
    ImDrawData* dd = ImGui::GetDrawData();
    if (dd && dd->CmdListsCount > 0)
    {
        const UINT idx = sc->GetCurrentBackBufferIndex();
        if (g.fence->GetCompletedValue() < g.fenceVal[idx])
        {
            g.fence->SetEventOnCompletion(g.fenceVal[idx], g.ev);
            WaitForSingleObject(g.ev, 1000);
        }
        ID3D12Resource* bb = nullptr;
        if (SUCCEEDED(sc->GetBuffer(idx, IID_PPV_ARGS(&bb))))
        {
            g.alloc[idx]->Reset();
            g.cl->Reset(g.alloc[idx], nullptr);
            D3D12_CPU_DESCRIPTOR_HANDLE rtv = g.rtvHeap->GetCPUDescriptorHandleForHeapStart();
            rtv.ptr += (SIZE_T)idx * g.rtvInc;
            g.dev->CreateRenderTargetView(bb, nullptr, rtv);
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition.pResource = bb;
            b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
            b.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
            g.cl->ResourceBarrier(1, &b);
            g.cl->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
            g.cl->SetDescriptorHeaps(1, &g.srvHeap);
            ImGui_ImplDX12_RenderDrawData(dd, g.cl);
            std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
            g.cl->ResourceBarrier(1, &b);
            g.cl->Close();
            ID3D12CommandList* lists[] = {g.cl};
            if (oExec)
                oExec(g.q, 1, lists);   // the original: our own hook only records queues
            else
                g.q->ExecuteCommandLists(1, lists);
            g.q->Signal(g.fence, ++g.fv);
            g.fenceVal[idx] = g.fv;
            bb->Release();
        }
    }
    sc->Release();
    t_inPresent = false;
}

// ---------------------------------------------------------------------------------------------- hooks
HRESULT STDMETHODCALLTYPE hk_Present(IDXGISwapChain* sc, UINT sync, UINT flags)
{
    if (!(flags & DXGI_PRESENT_TEST))
        render(sc);
    return oPresent(sc, sync, flags);
}

HRESULT STDMETHODCALLTYPE hk_Present1(IDXGISwapChain1* sc, UINT sync, UINT flags, const DXGI_PRESENT_PARAMETERS* p)
{
    if (!(flags & DXGI_PRESENT_TEST))
        render(sc);
    return oPresent1(sc, sync, flags, p);
}

HRESULT STDMETHODCALLTYPE hk_Resize(IDXGISwapChain* sc, UINT n, UINT w, UINT h, DXGI_FORMAT f, UINT fl)
{
    if (g.ok && g.sc == (void*)sc)
        shutdown_gfx();
    return oResize(sc, n, w, h, f, fl);
}

HRESULT STDMETHODCALLTYPE hk_Resize1(IDXGISwapChain3* sc, UINT n, UINT w, UINT h, DXGI_FORMAT f, UINT fl,
                                     const UINT* mask, IUnknown* const* qs)
{
    if (g.ok && g.sc == sc)
        shutdown_gfx();
    return oResize1(sc, n, w, h, f, fl, mask, qs);
}

void STDMETHODCALLTYPE hk_Exec(ID3D12CommandQueue* q, UINT n, ID3D12CommandList* const* l)
{
    if (!g_anyQueue.load() && q->GetDesc().Type == D3D12_COMMAND_LIST_TYPE_DIRECT)
        g_anyQueue = q;
    oExec(q, n, l);
}

void remember_queue(IUnknown* dev, void* sc)
{
    ID3D12CommandQueue* q = nullptr;
    if (dev && sc && SUCCEEDED(dev->QueryInterface(IID_PPV_ARGS(&q))))
    {
        std::lock_guard<std::mutex> lk(g_mx);
        g_scQueue[sc] = q;
        q->Release();   // the swap chain keeps it alive
    }
}

HRESULT STDMETHODCALLTYPE hk_CreateHwnd(IDXGIFactory2* f, IUnknown* dev, HWND w, const DXGI_SWAP_CHAIN_DESC1* d,
                                        const DXGI_SWAP_CHAIN_FULLSCREEN_DESC* fd, IDXGIOutput* o, IDXGISwapChain1** out)
{
    const HRESULT hr = oCreateHwnd(f, dev, w, d, fd, o, out);
    if (SUCCEEDED(hr) && out)
        remember_queue(dev, *out);
    return hr;
}

HRESULT STDMETHODCALLTYPE hk_Create(IDXGIFactory* f, IUnknown* dev, DXGI_SWAP_CHAIN_DESC* d, IDXGISwapChain** out)
{
    const HRESULT hr = oCreate(f, dev, d, out);
    if (SUCCEEDED(hr) && out)
        remember_queue(dev, *out);
    return hr;
}

DWORD WINAPI hook_thread(void*)
{
    wchar_t p[MAX_PATH];
    GetSystemDirectoryW(p, MAX_PATH);
    wcscat(p, L"\\dxgi.dll");
    HMODULE dxgi = LoadLibraryW(p);
    auto createFactory = dxgi ? (HRESULT(WINAPI*)(UINT, REFIID, void**))GetProcAddress(dxgi, "CreateDXGIFactory2") : nullptr;
    HMODULE d3d = LoadLibraryW(L"d3d12.dll");
    auto createDevice = d3d ? (PFN_D3D12_CREATE_DEVICE)GetProcAddress(d3d, "D3D12CreateDevice") : nullptr;
    if (!createFactory || !createDevice)
    {
        log("overlay: no dxgi / d3d12");
        return 0;
    }
    WNDCLASSEXW wc{sizeof wc};
    wc.lpfnWndProc = DefWindowProcW;
    wc.hInstance = g_self;
    wc.lpszClassName = L"TensorlessDummy";
    RegisterClassExW(&wc);
    HWND hwnd = CreateWindowExW(0, wc.lpszClassName, L"", WS_OVERLAPPEDWINDOW, 0, 0, 64, 64, nullptr, nullptr, g_self,
                                nullptr);
    IDXGIFactory2* f = nullptr;
    ID3D12Device* dev = nullptr;
    ID3D12CommandQueue* q = nullptr;
    IDXGISwapChain1* sc = nullptr;
    D3D12_COMMAND_QUEUE_DESC qd{};
    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Width = sd.Height = 64;
    sd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = 2;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    HRESULT hr = createFactory(0, IID_PPV_ARGS(&f));
    if (SUCCEEDED(hr)) hr = createDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev));
    if (SUCCEEDED(hr)) hr = dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    if (SUCCEEDED(hr)) hr = f->CreateSwapChainForHwnd(q, hwnd, &sd, nullptr, nullptr, &sc);
    if (SUCCEEDED(hr))
    {
        IDXGISwapChain3* sc3 = nullptr;
        sc->QueryInterface(IID_PPV_ARGS(&sc3));
        oCreate = (CreateFn)patch_vt(f, 10, (void*)&hk_Create);
        oCreateHwnd = (CreateHwndFn)patch_vt(f, 15, (void*)&hk_CreateHwnd);
        oPresent = (PresentFn)patch_vt(sc, 8, (void*)&hk_Present);
        oResize = (ResizeFn)patch_vt(sc, 13, (void*)&hk_Resize);
        oPresent1 = (Present1Fn)patch_vt(sc, 22, (void*)&hk_Present1);
        if (sc3)
        {
            oResize1 = (Resize1Fn)patch_vt(sc3, 39, (void*)&hk_Resize1);
            sc3->Release();
        }
        oExec = (ExecFn)patch_vt(q, 10, (void*)&hk_Exec);
        log("overlay hooks installed (Present %p, ExecuteCommandLists %p)", (void*)oPresent, (void*)oExec);
    }
    else
        log("overlay: dummy swap chain failed 0x%08lx", (unsigned long)hr);
    rel(sc), rel(q), rel(dev), rel(f);
    DestroyWindow(hwnd);
    UnregisterClassW(wc.lpszClassName, g_self);
    return 0;
}
}  // namespace

}  // namespace gtx::overlay

// The ImGui DX12 backend is compiled with CreateDXGIFactory1 renamed to this (tools/build_dll.py): the DLSS-slot DLL
// may itself be dxgi.dll, so it must not import dxgi.dll - the system one is loaded by full path.
extern "C" HRESULT WINAPI tl_CreateDXGIFactory1(REFIID riid, void** out)
{
    static auto fn = []() -> HRESULT(WINAPI*)(REFIID, void**) {
        wchar_t p[MAX_PATH];
        GetSystemDirectoryW(p, MAX_PATH);
        wcscat(p, L"\\dxgi.dll");
        HMODULE m = LoadLibraryW(p);
        return m ? (HRESULT(WINAPI*)(REFIID, void**))GetProcAddress(m, "CreateDXGIFactory1") : nullptr;
    }();
    return fn ? fn(riid, out) : E_FAIL;
}

namespace gtx::overlay {
void install(const char* slot, bool canSwitch)
{
    g_slot = slot;
    g_canSwitch = canSwitch;
    oSetCursorPos = (SetCursorPosFn)patch_import("USER32.dll", "SetCursorPos", (void*)&hk_SetCursorPos);
    oClipCursor = (ClipCursorFn)patch_import("USER32.dll", "ClipCursor", (void*)&hk_ClipCursor);
    if (!oSetCursorPos)
        oSetCursorPos = &SetCursorPos;
    if (!oClipCursor)
        oClipCursor = &ClipCursor;
    if (HANDLE t = CreateThread(nullptr, 0, hook_thread, nullptr, 0, nullptr))
        CloseHandle(t);
}

void report(float gpuMs, uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh, const char* mode, bool hdr)
{
    std::lock_guard<std::mutex> lk(g_mx);
    g_st.netMs = gpuMs, g_st.rw = rw, g_st.rh = rh, g_st.ow = ow, g_st.oh = oh, g_st.hdr = hdr;
    snprintf(g_st.mode, sizeof g_st.mode, "%s", mode ? mode : "");
    ++g_st.reports;
    g_st.error.clear();
}

void report_error(const char* msg)
{
    std::lock_guard<std::mutex> lk(g_mx);
    g_st.error = msg ? msg : "";
}

void report_info(const char* msg)
{
    std::lock_guard<std::mutex> lk(g_mx);
    g_st.info = msg ? msg : "";
}

int take_capture_request() { return g_capReq.exchange(0); }

void report_capture(const char* msg)
{
    std::lock_guard<std::mutex> lk(g_mx);
    g_capMsg = msg ? msg : "";
}
}  // namespace gtx::overlay
