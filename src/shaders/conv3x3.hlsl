// Tensorless: own kernel for the NCHW8 encoder layers "conv_3x3_pool" (e2, e3, e4 of the network).
// Written from the measured behaviour of the layer (tools/enc_ref.py, checked against the reference):
//   y = relu(conv3x3(x, zero padding 1) + bias)
//   full output   = y as four NCHW8 images, one per 2x2 position: [dy][dx][Cout/8][H/2][W/2][8] fp16
//   pooled output = max over each 2x2 block:                      [Cout/8][H/2][W/2][8] fp16
// Input x: NCHW8 [Cin/8][H][W][8], fp16 or unsigned 8-bit float (E5M3 = 1: fp16 bits >> 7).
// Weights: network weight buffer, layout [Cin/8][3][3][Cout][8] fp16; bias: Cout fp16.
// Bindings and argument block are the ones of the original launch (pointer arguments: (slot + 1) << 40 | byte offset):
//   t0 input (arg 0), t1 weights (arg 8), t2 bias (arg 56), u0 full output (arg 40), u1 pooled output (arg 24);
//   words 20/21 = H/W, 23 = Cin, 25/26 = H/2, W/2, 27 = Cout.
// Work split: a group computes a TX x TY pixel tile for COT output channels; a thread owns one 2x2 block (so the pooling
// is done in registers) and 8 output channels. Products in packed fp16 (half2, 36 per partial sum), sums of the eight
// input-channel groups in fp32. Grid: (ceil(W / TX), ceil(H / TY), Cout / COT).
#ifndef COT
#define COT 32
#endif
#ifndef E5M3
#define E5M3 0
#endif
#define TX 16
#define TY 8
#define QX (TX / 2)
#define QY (TY / 2)
#define NT (QX * QY * (COT / 8))
#define SW (TX + 2)
#define SH (TY + 2)

cbuffer PxArgs : register(b0) { uint4 PXP[25]; uint4 PXGRID; };
#define ARG(o) PXP[(o) >> 4][((o) >> 2) & 3]

ByteAddressBuffer In : register(t0);
ByteAddressBuffer Wt : register(t1);
ByteAddressBuffer Bias : register(t2);
RWByteAddressBuffer Full : register(u0);
RWByteAddressBuffer Pool : register(u1);

#ifdef I8   // int8 activations and weights, DP4A (weights region from tools/i8quant.py: q [Cin/8][9][Cout][8] int8,
            // s [Cout] fp32, 1 / sx [Cin] fp32; arg 8 points at it)
groupshared uint2 sIn[SH * SW];   // 8 input channels (int8, 0..127) per pixel
groupshared uint2 sW[9 * COT];    // [tap][output channel][8 input channels] int8
uint quant8(float v) { return (uint)clamp(round(v), 0.0f, 127.0f); }
#else
groupshared uint4 sIn[SH * SW];   // 8 input channels (fp16) per pixel
groupshared uint4 sW[9 * COT];    // [tap][output channel][8 input channels]
#endif

half2 h2(uint u) { return half2(asfloat16((uint16_t)(u & 0xffffu)), asfloat16((uint16_t)(u >> 16))); }
// two unsigned 8-bit floats (low 16 bits of u) -> two fp16 (packed)
uint e2h(uint u) { return ((u & 0xffu) << 7) | ((u & 0xff00u) << 15); }
uint pack2(float a, float b) { return f32tof16(a) | (f32tof16(b) << 16); }

[RootSignature("CBV(b0), DescriptorTable(SRV(t0, numDescriptors = 3)), DescriptorTable(UAV(u0, numDescriptors = 2))")]
[numthreads(NT, 1, 1)]
void main(uint3 t3 : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    const uint tid = t3.x;
    const uint H = ARG(80), W = ARG(84), Cin = ARG(92), Hp = ARG(100), Wp = ARG(104), Cout = ARG(108);
    const uint inOff = ARG(0), wOff = ARG(8), bOff = ARG(56), fullOff = ARG(40), poolOff = ARG(24);
    const int x0 = (int)(gid.x * TX), y0 = (int)(gid.y * TY);
    const uint co0 = gid.z * COT;
    const uint q = tid % (QX * QY), qx = q % QX, qy = q / QX, cgl = tid / (QX * QY);

    float acc[4][8];
    [unroll] for (uint p = 0; p < 4; ++p)
        [unroll] for (uint c = 0; c < 8; ++c)
            acc[p][c] = 0.0f;

    for (uint g = 0; g < Cin / 8; ++g)
    {
#ifdef I8
        float inv[8];   // 1 / scale of the 8 input channels of this group
        {
            const uint io = wOff + Cin * 9 * Cout + Cout * 4 + g * 32;
            const uint4 i0 = Wt.Load4(io), i1 = Wt.Load4(io + 16);
            inv[0] = asfloat(i0.x), inv[1] = asfloat(i0.y), inv[2] = asfloat(i0.z), inv[3] = asfloat(i0.w);
            inv[4] = asfloat(i1.x), inv[5] = asfloat(i1.y), inv[6] = asfloat(i1.z), inv[7] = asfloat(i1.w);
        }
#endif
        GroupMemoryBarrierWithGroupSync();
        for (uint i = tid; i < SH * SW; i += NT)
        {
            const int y = y0 - 1 + (int)(i / SW), x = x0 - 1 + (int)(i % SW);
            uint4 v = uint4(0, 0, 0, 0);
            if (y >= 0 && y < (int)H && x >= 0 && x < (int)W)
            {
#if E5M3
                const uint2 b = In.Load2(inOff + ((g * H + (uint)y) * W + (uint)x) * 8);
                v = uint4(e2h(b.x), e2h(b.x >> 16), e2h(b.y), e2h(b.y >> 16));
#else
                v = In.Load4(inOff + ((g * H + (uint)y) * W + (uint)x) * 16);
#endif
            }
#ifdef I8
            {
                const half2 a0 = h2(v.x), a1 = h2(v.y), a2 = h2(v.z), a3 = h2(v.w);
                sIn[i] = uint2(quant8(a0.x * inv[0]) | (quant8(a0.y * inv[1]) << 8) | (quant8(a1.x * inv[2]) << 16) | (quant8(a1.y * inv[3]) << 24),
                               quant8(a2.x * inv[4]) | (quant8(a2.y * inv[5]) << 8) | (quant8(a3.x * inv[6]) << 16) | (quant8(a3.y * inv[7]) << 24));
            }
#else
            sIn[i] = v;
#endif
        }
        for (uint j = tid; j < 9 * COT; j += NT)
        {
#ifdef I8
            sW[j] = Wt.Load2(wOff + ((g * 9 + j / COT) * Cout + co0 + j % COT) * 8);
#else
            sW[j] = Wt.Load4(wOff + ((g * 9 + j / COT) * Cout + co0 + j % COT) * 16);
#endif
        }
        GroupMemoryBarrierWithGroupSync();

#ifdef I8
        int ip[4][8];
        [unroll] for (uint p2 = 0; p2 < 4; ++p2)
            [unroll] for (uint c2 = 0; c2 < 8; ++c2)
                ip[p2][c2] = 0;
        [unroll] for (uint ky = 0; ky < 3; ++ky)
            [unroll] for (uint kx = 0; kx < 3; ++kx)
            {
                uint2 xq[4];
                [unroll] for (uint p3 = 0; p3 < 4; ++p3)
                    xq[p3] = sIn[(2 * qy + p3 / 2 + ky) * SW + 2 * qx + p3 % 2 + kx];
                [unroll] for (uint c3 = 0; c3 < 8; ++c3)
                {
                    const uint2 wq = sW[(ky * 3 + kx) * COT + cgl * 8 + c3];
                    [unroll] for (uint p4 = 0; p4 < 4; ++p4)
                        ip[p4][c3] = dot4add_i8packed(xq[p4].y, wq.y, dot4add_i8packed(xq[p4].x, wq.x, ip[p4][c3]));
                }
            }
        [unroll] for (uint p5 = 0; p5 < 4; ++p5)
            [unroll] for (uint c5 = 0; c5 < 8; ++c5)
                acc[p5][c5] += (float)ip[p5][c5];   // times the output channel's scale after the loop
#else
        half2 part[4][8];
        [unroll] for (uint p2 = 0; p2 < 4; ++p2)
            [unroll] for (uint c2 = 0; c2 < 8; ++c2)
                part[p2][c2] = half2(0, 0);
        [unroll] for (uint ky = 0; ky < 3; ++ky)
            [unroll] for (uint kx = 0; kx < 3; ++kx)
            {
                uint4 xv[4];
                [unroll] for (uint p3 = 0; p3 < 4; ++p3)
                    xv[p3] = sIn[(2 * qy + p3 / 2 + ky) * SW + 2 * qx + p3 % 2 + kx];
                [unroll] for (uint c3 = 0; c3 < 8; ++c3)
                {
                    const uint4 wv = sW[(ky * 3 + kx) * COT + cgl * 8 + c3];
                    [unroll] for (uint p4 = 0; p4 < 4; ++p4)
                    {
                        half2 s = part[p4][c3];
                        s = mad(h2(xv[p4].x), h2(wv.x), s);
                        s = mad(h2(xv[p4].y), h2(wv.y), s);
                        s = mad(h2(xv[p4].z), h2(wv.z), s);
                        s = mad(h2(xv[p4].w), h2(wv.w), s);
                        part[p4][c3] = s;
                    }
                }
            }
        [unroll] for (uint p5 = 0; p5 < 4; ++p5)
            [unroll] for (uint c5 = 0; c5 < 8; ++c5)
                acc[p5][c5] += (float)part[p5][c5].x + (float)part[p5][c5].y;
#endif
    }

    const uint QXg = gid.x * QX + qx, QYg = gid.y * QY + qy;
    if (QXg >= Wp || QYg >= Hp)
        return;
    const uint cg = (co0 + cgl * 8) / 8;
    const uint4 bb = Bias.Load4(bOff + cg * 16);
    float b[8];
    [unroll] for (uint k = 0; k < 4; ++k)
    {
        const uint u = k == 0 ? bb.x : k == 1 ? bb.y : k == 2 ? bb.z : bb.w;
        b[2 * k] = f16tof32(u & 0xffffu), b[2 * k + 1] = f16tof32(u >> 16);
    }
#ifdef I8
    float sc[8];   // output channel scales
    [unroll] for (uint k2 = 0; k2 < 8; ++k2)
        sc[k2] = asfloat(Wt.Load(wOff + Cin * 9 * Cout + (cg * 8 + k2) * 4));
#endif
    float m[8];
    [unroll] for (uint c6 = 0; c6 < 8; ++c6)
        m[c6] = 0.0f;
    const uint plane = Hp * Wp * 16, pix = (QYg * Wp + QXg) * 16;
    [unroll] for (uint p6 = 0; p6 < 4; ++p6)
    {
        float v[8];
        [unroll] for (uint c7 = 0; c7 < 8; ++c7)
        {
#ifdef I8
            v[c7] = max(acc[p6][c7] * sc[c7] + b[c7], 0.0f);
#else
            v[c7] = max(acc[p6][c7] + b[c7], 0.0f);
#endif
            m[c7] = max(m[c7], v[c7]);
        }
        Full.Store4(fullOff + (p6 * (Cout / 8) + cg) * plane + pix,
                    uint4(pack2(v[0], v[1]), pack2(v[2], v[3]), pack2(v[4], v[5]), pack2(v[6], v[7])));
    }
    Pool.Store4(poolOff + cg * plane + pix, uint4(pack2(m[0], m[1]), pack2(m[2], m[3]), pack2(m[4], m[5]), pack2(m[6], m[7])));
}
