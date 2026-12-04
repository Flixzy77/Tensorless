// overlay_test.exe SECONDS: a D3D12 window that imports dxgi.dll like a game; with the Tensorless dxgi.dll proxy next
// to it the overlay must appear (and dxgi must keep working through the proxy).
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>

int main(int argc, char** argv)
{
    const double seconds = argc > 1 ? atof(argv[1]) : 5.0;
    WNDCLASSEXW wc{sizeof wc};
    wc.lpfnWndProc = DefWindowProcW;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = L"TensorlessOverlayTest";
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    RegisterClassExW(&wc);
    RECT r{0, 0, 1280, 720};
    AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
    HWND hwnd = CreateWindowExW(WS_EX_TOPMOST, wc.lpszClassName, L"Tensorless overlay test", WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                                40, 40, r.right - r.left, r.bottom - r.top, nullptr, nullptr, wc.hInstance, nullptr);
    IDXGIFactory4* f = nullptr;
    ID3D12Device* dev = nullptr;
    ID3D12CommandQueue* q = nullptr;
    IDXGISwapChain1* sc1 = nullptr;
    IDXGISwapChain3* sc = nullptr;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&f))) || FAILED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev))))
        return printf("device failed\n"), 1;
    D3D12_COMMAND_QUEUE_DESC qd{};
    dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&q));
    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Width = 1280, sd.Height = 720, sd.Format = DXGI_FORMAT_R8G8B8A8_UNORM, sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT, sd.BufferCount = 3, sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    if (FAILED(f->CreateSwapChainForHwnd(q, hwnd, &sd, nullptr, nullptr, &sc1)))
        return printf("swap chain failed\n"), 1;
    sc1->QueryInterface(IID_PPV_ARGS(&sc));
    D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 3};
    ID3D12DescriptorHeap* rtvHeap = nullptr;
    dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&rtvHeap));
    const UINT inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    ID3D12CommandAllocator* al[3];
    ID3D12Resource* bb[3];
    for (int i = 0; i < 3; ++i)
    {
        dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al[i]));
        sc->GetBuffer(i, IID_PPV_ARGS(&bb[i]));
        D3D12_CPU_DESCRIPTOR_HANDLE h = rtvHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += i * inc;
        dev->CreateRenderTargetView(bb[i], nullptr, h);
    }
    ID3D12GraphicsCommandList* cl = nullptr;
    dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al[0], nullptr, IID_PPV_ARGS(&cl));
    cl->Close();
    ID3D12Fence* fe = nullptr;
    dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fe));
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    UINT64 fv = 0, fvs[3] = {};
    LARGE_INTEGER t0, t, fq;
    QueryPerformanceFrequency(&fq);
    QueryPerformanceCounter(&t0);
    int frames = 0;
    for (;;)
    {
        MSG m;
        while (PeekMessageW(&m, nullptr, 0, 0, PM_REMOVE))
            TranslateMessage(&m), DispatchMessageW(&m);
        QueryPerformanceCounter(&t);
        const double s = (double)(t.QuadPart - t0.QuadPart) / fq.QuadPart;
        if (s > seconds)
            break;
        const UINT i = sc->GetCurrentBackBufferIndex();
        if (fe->GetCompletedValue() < fvs[i])
            fe->SetEventOnCompletion(fvs[i], ev), WaitForSingleObject(ev, 1000);
        al[i]->Reset();
        cl->Reset(al[i], nullptr);
        D3D12_RESOURCE_BARRIER b{};
        b.Transition.pResource = bb[i], b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT, b.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
        cl->ResourceBarrier(1, &b);
        D3D12_CPU_DESCRIPTOR_HANDLE h = rtvHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += i * inc;
        const float col[4] = {0.55f + 0.25f * (float)sin(s), 0.35f, 0.30f + 0.2f * (float)cos(s * 0.7), 1};
        cl->ClearRenderTargetView(h, col, 0, nullptr);
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
        cl->ResourceBarrier(1, &b);
        cl->Close();
        ID3D12CommandList* l[] = {cl};
        q->ExecuteCommandLists(1, l);
        sc->Present(1, 0);
        q->Signal(fe, ++fv);
        fvs[i] = fv;
        ++frames;
    }
    fe->SetEventOnCompletion(fv, ev), WaitForSingleObject(ev, 2000);
    printf("%d frames presented\n", frames);
    return 0;
}
