// Tensorless: copies the network output into the game's output texture and draws the text panel (Insert menu / HUD).
#include "font_gen.hlsli"

cbuffer C : register(b0)
{
    uint2 outSize;
    uint  doCopy;      // 1: copy SRC, 0: only the panel (the game's upscaler wrote the output)
    uint  doPanel;
    uint2 panelPos;    // top-left, pixels
    uint2 panelChars;  // columns, rows
    uint  selRow;      // highlighted row (0xffffffff: none)
    uint  scale;       // glyph scale
    float textLevel;   // text brightness (linear)
    uint  pad;
    uint4 text[64];    // panelChars.x * panelChars.y ASCII bytes, row major
};
Texture2D<float4> SRC : register(t0);
RWTexture2D<float4> DST : register(u0);

uint charAt(uint i)
{
    uint w = text[i >> 4][(i >> 2) & 3u];
    return (w >> ((i & 3u) * 8u)) & 0xffu;
}

[RootSignature("CBV(b0), DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0))")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 p = id.xy;
    if (any(p >= outSize))
        return;
    uint cw = 8u * scale, chh = 16u * scale;
    uint2 size = uint2(panelChars.x * cw + 2u * cw, panelChars.y * chh + chh);
    bool inPanel = doPanel != 0u && all(p >= panelPos) && all(p < panelPos + size);
    if (!inPanel)
    {
        if (doCopy != 0u)
            DST[p] = SRC.Load(int3(p, 0));
        return;
    }
    int2 q = int2(p - panelPos) - int2(cw, chh / 2u);
    float4 bg = float4(0.012, 0.016, 0.03, 1.0);
    float4 c = bg;
    if (q.x >= 0 && q.y >= 0)
    {
        uint cx = uint(q.x) / cw, cy = uint(q.y) / chh;
        if (cx < panelChars.x && cy < panelChars.y)
        {
            if (cy == selRow)
                c = float4(0.02, 0.09, 0.30, 1.0);
            uint ch = charAt(cy * panelChars.x + cx);
            uint gx = (uint(q.x) % cw) / scale, gy = (uint(q.y) % chh) / scale;
            if (ch >= 33u && ch <= 126u)
            {
                uint w = FONT[(ch - 32u) * 4u + (gy >> 2)];
                uint row = (w >> ((gy & 3u) * 8u)) & 0xffu;
                if ((row >> gx) & 1u)
                    c = float4(textLevel.xxx, 1.0);
            }
        }
    }
    DST[p] = c;
}
