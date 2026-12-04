// Tensorless: log file and module paths, shared by the FSR-slot DLL and the DLSS-slot ASI plugin.
#include "common.h"
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace gtx {
HMODULE g_self = nullptr;
namespace {
std::mutex g_logMx;
FILE* g_log = nullptr;
}

std::wstring module_path()
{
    wchar_t b[MAX_PATH];
    GetModuleFileNameW(g_self, b, MAX_PATH);
    return b;
}

std::wstring module_dir()
{
    std::wstring p = module_path();
    return p.substr(0, p.find_last_of(L"\\/") + 1);
}

void* patch_import(const char* dll, const char* fn, void* hook)
{
    auto* base = (BYTE*)GetModuleHandleW(nullptr);
    auto* nt = (IMAGE_NT_HEADERS*)(base + ((IMAGE_DOS_HEADER*)base)->e_lfanew);
    const IMAGE_DATA_DIRECTORY& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (!dir.VirtualAddress)
        return nullptr;
    for (auto* imp = (IMAGE_IMPORT_DESCRIPTOR*)(base + dir.VirtualAddress); imp->Name; ++imp)
    {
        if (_stricmp((const char*)(base + imp->Name), dll))
            continue;
        auto* thunk = (IMAGE_THUNK_DATA*)(base + imp->FirstThunk);
        auto* names = (IMAGE_THUNK_DATA*)(base + (imp->OriginalFirstThunk ? imp->OriginalFirstThunk : imp->FirstThunk));
        for (; names->u1.AddressOfData; ++names, ++thunk)
        {
            if (IMAGE_SNAP_BY_ORDINAL(names->u1.Ordinal))
                continue;
            if (strcmp((const char*)((IMAGE_IMPORT_BY_NAME*)(base + names->u1.AddressOfData))->Name, fn))
                continue;
            void* orig = (void*)thunk->u1.Function;
            DWORD old;
            VirtualProtect(&thunk->u1.Function, sizeof(void*), PAGE_READWRITE, &old);
            thunk->u1.Function = (ULONGLONG)hook;
            VirtualProtect(&thunk->u1.Function, sizeof(void*), old, &old);
            return orig;
        }
    }
    return nullptr;
}

void log(const char* fmt, ...)
{
    std::lock_guard<std::mutex> lk(g_logMx);
    if (!g_log)
        g_log = _wfopen((module_dir() + L"Tensorless.log").c_str(), L"w");
    if (!g_log)
        return;
    SYSTEMTIME t;
    GetLocalTime(&t);
    fprintf(g_log, "%02d:%02d:%02d.%03d ", t.wHour, t.wMinute, t.wSecond, t.wMilliseconds);
    va_list a;
    va_start(a, fmt);
    vfprintf(g_log, fmt, a);
    va_end(a);
    fputc('\n', g_log);
    fflush(g_log);
}
}  // namespace gtx
