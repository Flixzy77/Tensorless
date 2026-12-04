#pragma once
#include "common.h"
#include <map>
#include <vector>

namespace gtx {

// One upscale call, whichever API it came from (FSR's ffxDispatch or Streamline's slEvaluateFeature).
struct Inputs
{
    ID3D12GraphicsCommandList* cl = nullptr;
    ID3D12Resource* color = nullptr;
    ID3D12Resource* mv = nullptr;
    ID3D12Resource* out = nullptr;
    ID3D12Resource* depth = nullptr;     // optional: the mvlo input kernel picks motion vectors by depth
    D3D12_RESOURCE_STATES colorState{}, mvState{}, outState{}, depthState{};
    uint32_t renderW = 0, renderH = 0;   // used region of the color (and render-size motion vector) texture
    uint32_t outW = 0, outH = 0;         // region of the output to write
    float jitterX = 0, jitterY = 0;      // pixel-space jitter as the game passed it
    float mvScaleX = 1, mvScaleY = 1;    // motion vector texture value -> pixels of that texture
    bool mvDisplayRes = false;           // motion vectors at output size
    bool reset = false;
    float preExposure = 1.0f;
};

struct Panel
{
    std::vector<std::string> lines;
    int sel = -1;
};

class Runner
{
public:
    ~Runner();
    bool init(ID3D12Device* dev, bool hdr, bool depthInverted, uint32_t maxRW, uint32_t maxRH, uint32_t outW,
              uint32_t outH);
    // records Model E into the game's command list (and the panel); false: nothing recorded
    bool evaluate(const Inputs& in, const UiState& ui, const Panel& panel);
    // panel only, over an output something else wrote
    void overlay(const Inputs& in, const UiState& ui, const Panel& panel);
    float gpuMs() const { return lastMs_; }
    const std::string& error() const { return error_; }
    uint32_t renderW = 0, renderH = 0, outW = 0, outH = 0;
    uint32_t lastRW = 0, lastRH = 0;     // render size of the last evaluate (menu)
    bool hdr() const { return hdr_; }
    // motion vector probe: magnitudes of the game's raw motion vector values (texture units), measured every few
    // seconds from a readback of the motion vector texture; -1 until the first measurement
    float mvMedian = -1, mvP99 = -1, mvMax = -1;
    uint32_t mvProbes = 0;

    // frame capture (menu "Zapisz klatki"): the game's inputs of `frames` consecutive evaluates and the output of each,
    // written to Tensorless\capture\<time>\ for offline replay (tools/replay_capture.py); 0 = idle
    void request_capture(int frames) { capReq_ = frames; }
    int capture_state() const { return capLeft_ + (int)cap_.size(); }
    std::string lastCapture;

private:
    struct CapRes { ID3D12Resource* rb = nullptr; D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{}; UINT rows = 0;
                    UINT64 rowBytes = 0; DXGI_FORMAT fmt{}; uint32_t useW = 0, useH = 0; };
    struct CapFrame { uint64_t frame = 0; int idx = 0; std::string meta; CapRes r[4]; };   // color, mv, depth, out
    void capture_copy(ID3D12GraphicsCommandList* cl, CapRes& c, ID3D12Resource* r, uint32_t w, uint32_t h);
    void capture_poll();
    volatile int capReq_ = 0;
    int capLeft_ = 0, capIdx_ = 0;
    std::wstring capDir_;
    std::vector<CapFrame> cap_;
    void probe(ID3D12GraphicsCommandList* cl, ID3D12Resource* mv, uint32_t w, uint32_t h);
    ID3D12Resource* probeRb_ = nullptr;
    uint32_t probePitch_ = 0, probeW_ = 0, probeH_ = 0, probeBpp_ = 0;
    DXGI_FORMAT probeFmt_ = DXGI_FORMAT_UNKNOWN;
    uint64_t probeFrame_ = 0;
    bool probePending_ = false;

public:

private:
    struct Pso { ID3D12RootSignature* rs = nullptr; ID3D12PipelineState* pso = nullptr; };
    struct Img { ID3D12Resource* res = nullptr; DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN; };
    bool fail(const char* what, HRESULT hr = S_OK);
    ID3D12Resource* buffer(uint64_t size, D3D12_HEAP_TYPE heap, bool uav, D3D12_RESOURCE_STATES st);
    ID3D12Resource* texture(DXGI_FORMAT fmt, uint32_t w, uint32_t h);
    bool pipeline(const void* cso, size_t n, Pso& out);
    void to(ID3D12GraphicsCommandList* cl, ID3D12Resource* r, D3D12_RESOURCE_STATES st);
    void flush(ID3D12GraphicsCommandList* cl);
    void uavBarrier(ID3D12GraphicsCommandList* cl);
    D3D12_CPU_DESCRIPTOR_HANDLE cpuDesc(uint32_t i) const;
    D3D12_GPU_DESCRIPTOR_HANDLE gpuDesc(uint32_t i) const;
    void srvTex(ID3D12Resource* r, DXGI_FORMAT f, uint32_t slot);
    void uavTex(ID3D12Resource* r, DXGI_FORMAT f, uint32_t slot);
    void srvBuf(ID3D12Resource* r, uint64_t size, uint32_t slot);
    void uavBuf(ID3D12Resource* r, uint64_t size, uint32_t slot);
    uint64_t cb(const void* data, size_t n);   // GPU address in this frame's constant ring
    void blit(const Inputs& in, const UiState& ui, const Panel& panel, bool copy);

    ID3D12Device* dev_ = nullptr;
    std::string error_;
    bool hdr_ = true, depthInv_ = true;
    std::vector<ID3D12Resource*> bufs_;
    std::vector<uint64_t> bufSize_;
    std::map<int, ID3D12Resource*> shadow_;
    ID3D12Resource* wbuf_ = nullptr;
    std::vector<uint8_t> wcpu_;
    std::map<std::string, uint32_t> i8Off_;   // int8 layer -> its weights region in the weight buffer
    bool cbOverflow_ = false;
    int lastDirect_ = -1;
    int lastMvlo_ = -1;     // last motion vector path logged   // last output path logged (direct write / copy)
    ID3D12Resource* markRb_ = nullptr;   // frame marks written by the GPU (ring_free / mark)
    uint32_t* markMap_ = nullptr;
    bool markBroken_ = false;
    uint32_t skipped_ = 0;
    bool ring_free();
    void mark(ID3D12GraphicsCommandList* cl);   // CPU copy of the weight blob (own e1 takes its weights in the argument block)
    uint64_t wsize_ = 0;
    ID3D12Resource* skbuf_ = nullptr;
    std::vector<Img> imgs_;
    int iGameColor = -1, iGameDepth = -1, iGameMv = -1, iMvRead = -1, iMvWrite = -1, iOutput = -1;
    std::map<std::string, Pso> psos_;
    Pso prep_, blit_;
    std::map<ID3D12Resource*, D3D12_RESOURCE_STATES> state_;
    std::vector<D3D12_RESOURCE_BARRIER> pending_;
    ID3D12DescriptorHeap* heap_ = nullptr;
    uint32_t inc_ = 0, slot_ = 0;
    ID3D12Resource* cbRing_ = nullptr;
    uint8_t* cbMap_ = nullptr;
    uint64_t cbOff_ = 0;
    ID3D12QueryHeap* qheap_ = nullptr;
    ID3D12Resource* qrb_ = nullptr;
    uint64_t* qmap_ = nullptr;
    double tsFreq_ = 1.0;
    float lastMs_ = 0;
    uint64_t frame_ = 0;   // dispatch count (rings)
    uint32_t n_ = 0;       // evaluate index since reset (plan)
    bool mvSwap_ = false;
    float pjx_ = 0, pjy_ = 0;
    bool hasPrev_ = false;
};
}  // namespace gtx
