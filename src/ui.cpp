// Tensorless: settings (Tensorless.ini next to the DLL), keyboard and the text of the Insert menu / HUD.
#include "ui.h"
#include <algorithm>
#include <cstdio>

namespace gtx {
UiState g_ui;
namespace {
bool g_keys[256] = {};
const int kItems = 6;

std::wstring ini_path() { return module_dir() + L"Tensorless.ini"; }

bool pressed(int vk)
{
    const bool down = (GetAsyncKeyState(vk) & 0x8000) != 0;
    const bool edge = down && !g_keys[vk];
    g_keys[vk] = down;
    return edge;
}
}  // namespace

void load_settings()
{
    const std::wstring p = ini_path();
    auto get = [&](const wchar_t* k, int def) { return (int)GetPrivateProfileIntW(L"Tensorless", k, def, p.c_str()); };
    g_ui.modelE = get(L"ModelE", 1) != 0;
    g_ui.jitterSign = get(L"JitterSign", 1) < 0 ? -1.0f : 1.0f;
    g_ui.mvSign = get(L"MotionSign", 1) < 0 ? -1.0f : 1.0f;
    g_ui.outKernel = get(L"OutputKernel", 0) & 3;
    g_ui.hud = get(L"Hud", 1) != 0;
    g_ui.textLevel = get(L"TextLevel", 1) & 3;
    g_ui.perf = std::clamp(get(L"Perf", 1), 0, 2);
    g_ui.mvUnits = std::clamp(get(L"MotionUnits", 0), 0, 3);
    g_ui.ownKernels = get(L"OwnKernels", 1) != 0;
    g_ui.directOut = get(L"DirectOutput", 1) != 0;
    g_ui.int8 = get(L"Int8", 1) != 0;
    g_ui.mvLowRes = get(L"MotionLowRes", 1) != 0;
    if (get(L"OpenMenuAtStart", 0))   // tests
        g_ui.menu = true;
    g_ui.uiScale = std::clamp(get(L"UiScalePercent", 100), 75, 200) / 100.0f;
}

void save_settings()
{
    const std::wstring p = ini_path();
    auto put = [&](const wchar_t* k, int v) {
        WritePrivateProfileStringW(L"Tensorless", k, std::to_wstring(v).c_str(), p.c_str());
    };
    put(L"ModelE", g_ui.modelE);
    put(L"JitterSign", g_ui.jitterSign < 0 ? -1 : 1);
    put(L"MotionSign", g_ui.mvSign < 0 ? -1 : 1);
    put(L"OutputKernel", g_ui.outKernel);
    put(L"Hud", g_ui.hud);
    put(L"TextLevel", g_ui.textLevel);
    put(L"Perf", g_ui.perf);
    put(L"MotionUnits", g_ui.mvUnits);
    put(L"OwnKernels", g_ui.ownKernels);
    put(L"DirectOutput", g_ui.directOut);
    put(L"Int8", g_ui.int8);
    put(L"MotionLowRes", g_ui.mvLowRes);
    put(L"UiScalePercent", (int)(g_ui.uiScale * 100 + 0.5f));
}

void poll_keys(bool canSwitch)
{
    DWORD pid = 0;
    GetWindowThreadProcessId(GetForegroundWindow(), &pid);
    if (pid != GetCurrentProcessId())
        return;
    if (pressed(VK_INSERT))
        g_ui.menu = !g_ui.menu;
    const bool up = pressed(VK_UP), down = pressed(VK_DOWN), left = pressed(VK_LEFT), right = pressed(VK_RIGHT);
    if (!g_ui.menu)
        return;
    if (up) g_ui.sel = (g_ui.sel + kItems - 1) % kItems;
    if (down) g_ui.sel = (g_ui.sel + 1) % kItems;
    if (!left && !right)
        return;
    const int dir = right ? 1 : -1;
    switch (g_ui.sel)
    {
    case 0: if (canSwitch) g_ui.modelE = !g_ui.modelE; break;
    case 1: g_ui.jitterSign = -g_ui.jitterSign; break;
    case 2: g_ui.mvSign = -g_ui.mvSign; break;
    case 3: g_ui.outKernel = (g_ui.outKernel + 4 + dir) % 4; break;
    case 4: g_ui.textLevel = (g_ui.textLevel + 4 + dir) % 4; break;
    case 5: g_ui.hud = !g_ui.hud; break;
    }
    save_settings();
}

Panel make_panel(const Runner* r, const char* slot, const char* alt)
{
    Panel p;
    char b[96];
    const bool on = g_ui.modelE || !alt;
    if (g_ui.menu)
    {
        static const char* outk[] = {"auto", "fast", "mid", "full"};
        snprintf(b, sizeof b, "Tensorless test build (%s)  [Insert]", slot);
        p.lines.push_back(b);
        p.lines.push_back("");
        if (alt)
            snprintf(b, sizeof b, "  Upscaler       < %s >", on ? "Tensorless" : alt);
        else
            snprintf(b, sizeof b, "  Upscaler         Tensorless");
        p.lines.push_back(b);
        snprintf(b, sizeof b, "  Jitter         < %s >", g_ui.jitterSign > 0 ? "+1" : "-1");
        p.lines.push_back(b);
        snprintf(b, sizeof b, "  Motion vectors < %s >", g_ui.mvSign > 0 ? "+1" : "-1");
        p.lines.push_back(b);
        snprintf(b, sizeof b, "  Output kernel  < %s >", outk[g_ui.outKernel & 3]);
        p.lines.push_back(b);
        snprintf(b, sizeof b, "  Text level     < %d >", (g_ui.textLevel & 3) + 1);
        p.lines.push_back(b);
        snprintf(b, sizeof b, "  HUD            < %s >", g_ui.hud ? "on" : "off");
        p.lines.push_back(b);
        p.lines.push_back("");
        if (r)
        {
            snprintf(b, sizeof b, "  Render %ux%u -> %ux%u  %s", r->lastRW, r->lastRH, r->outW, r->outH,
                     r->hdr() ? "HDR" : "LDR");
            p.lines.push_back(b);
            snprintf(b, sizeof b, "  GPU time: %.2f ms", r->gpuMs());
            p.lines.push_back(b);
        }
        else
            p.lines.push_back("  Network not available - see Tensorless.log");
        p.lines.push_back("  Up/Down: choose   Left/Right: change");
        p.sel = 2 + g_ui.sel;
    }
    else if (g_ui.hud)
    {
        if (r && on)
            snprintf(b, sizeof b, "Tensorless  %.2f ms  [Insert]", r->gpuMs());
        else
            snprintf(b, sizeof b, "Tensorless off (%s)  [Insert]", alt ? alt : "no network");
        p.lines.push_back(b);
    }
    return p;
}
}  // namespace gtx
