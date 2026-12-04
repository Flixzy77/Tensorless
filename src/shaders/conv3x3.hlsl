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

#if !E5M3 && !defined(NO_PIPE) && !defined(PIPE)   // e3, e4: faster with double buffering (e2: slower)
#define PIPE
#endif
#ifdef PIPE   // double buffering: the next input-channel group is loaded while the current one is computed
#define NB 2
#else
#define NB 1
#endif
groupshared uint4 sInB[NB][SH * SW];   // 8 input channels (fp16) per pixel
groupshared uint4 sWB[NB][9 * COT];    // [tap][output channel][8 input channels]
#define NIN ((SH * SW + NT - 1) / NT)
#define NWT ((9 * COT + NT - 1) / NT)

half2 h2(uint u) { return half2(asfloat16((uint16_t)(u & 0xffffu)), asfloat16((uint16_t)(u >> 16))); }
// two unsigned 8-bit floats (low 16 bits of u) -> two fp16 (packed)
uint e2h(uint u) { return ((u & 0xffu) << 7) | ((u & 0xff00u) << 15); }
uint pack2(float a, float b) { return f32tof16(a) | (f32tof16(b) << 16); }
uint4 load_in(uint inOff, uint g, uint H, uint W, uint y, uint x)
{
#if E5M3
    const uint2 b = In.Load2(inOff + ((g * H + y) * W + x) * 8);
    return uint4(e2h(b.x), e2h(b.x >> 16), e2h(b.y), e2h(b.y >> 16));
#else
    return In.Load4(inOff + ((g * H + y) * W + x) * 16);
#endif
}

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

    // the tile texels and weights this thread loads for input-channel group g
    uint4 rIn[NIN], rW[NWT];
#define LOAD_REGS(g)                                                                                                    [unroll] for (uint li = 0; li < NIN; ++li)                                                                          {                                                                                                                       const uint i = tid + li * NT;                                                                                       const int y = y0 - 1 + (int)(i / SW), x = x0 - 1 + (int)(i % SW);                                                   rIn[li] = uint4(0, 0, 0, 0);                                                                                        if (i < SH * SW && y >= 0 && y < (int)H && x >= 0 && x < (int)W)                                                        rIn[li] = load_in(inOff, (g), H, W, (uint)y, (uint)x);                                                      }                                                                                                                   [unroll] for (uint lj = 0; lj < NWT; ++lj)                                                                          {                                                                                                                       const uint j = min(tid + lj * NT, 9 * COT - 1);                                                                     rW[lj] = Wt.Load4(wOff + (((g) * 9 + j / COT) * Cout + co0 + j % COT) * 16);                                    }
#define STORE_REGS(bi)                                                                                                  [unroll] for (uint si = 0; si < NIN; ++si)                                                                              if (tid + si * NT < SH * SW)                                                                                            sInB[bi][tid + si * NT] = rIn[si];                                                                          [unroll] for (uint sj = 0; sj < NWT; ++sj)                                                                              if (tid + sj * NT < 9 * COT)                                                                                            sWB[bi][tid + sj * NT] = rW[sj];
#ifdef PIPE
    LOAD_REGS(0)
    STORE_REGS(0)
#endif
    for (uint g = 0; g < Cin / 8; ++g)
    {
#ifdef PIPE
        const uint bi = g & 1;
        GroupMemoryBarrierWithGroupSync();          // buffer bi complete; buffer bi ^ 1 no longer read
        if (g + 1 < Cin / 8)
            LOAD_REGS(g + 1)                        // in flight while group g is computed
#else
        const uint bi = 0;
        GroupMemoryBarrierWithGroupSync();
        LOAD_REGS(g)
        STORE_REGS(0)
        GroupMemoryBarrierWithGroupSync();
#endif

        half2 part[4][8];
        [unroll] for (uint p2 = 0; p2 < 4; ++p2)
            [unroll] for (uint c2 = 0; c2 < 8; ++c2)
                part[p2][c2] = half2(0, 0);
        [unroll] for (uint ky = 0; ky < 3; ++ky)
            [unroll] for (uint kx = 0; kx < 3; ++kx)
            {
                uint4 xv[4];
                [unroll] for (uint p3 = 0; p3 < 4; ++p3)
                    xv[p3] = sInB[bi][(2 * qy + p3 / 2 + ky) * SW + 2 * qx + p3 % 2 + kx];
                [unroll] for (uint c3 = 0; c3 < 8; ++c3)
                {
                    const uint4 wv = sWB[bi][(ky * 3 + kx) * COT + cgl * 8 + c3];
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
#ifdef PIPE
        if (g + 1 < Cin / 8)
            STORE_REGS(bi ^ 1)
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
    float m[8];
    [unroll] for (uint c6 = 0; c6 < 8; ++c6)
        m[c6] = 0.0f;
    const uint plane = Hp * Wp * 16, pix = (QYg * Wp + QXg) * 16;
    [unroll] for (uint p6 = 0; p6 < 4; ++p6)
    {
        float v[8];
        [unroll] for (uint c7 = 0; c7 < 8; ++c7)
        {
            v[c7] = max(acc[p6][c7] + b[c7], 0.0f);
            m[c7] = max(m[c7], v[c7]);
        }
        Full.Store4(fullOff + (p6 * (Cout / 8) + cg) * plane + pix,
                    uint4(pack2(v[0], v[1]), pack2(v[2], v[3]), pack2(v[4], v[5]), pack2(v[6], v[7])));
    }
    Pool.Store4(poolOff + cg * plane + pix, uint4(pack2(m[0], m[1]), pack2(m[2], m[3]), pack2(m[4], m[5]), pack2(m[6], m[7])));
}
