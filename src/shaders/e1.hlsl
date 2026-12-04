// Tensorless: own kernel for the first encoder layer "conv_3x3_pool_conv_1x1_pool_512_032_008_fp16_e5m3" (e1).
// Measured behaviour (checked against the reference, ~99 % identical bytes; tools/my_e1_test.py):
//   A = relu(conv3x3(x, pad 1) + b3)            16 -> 32 channels at W x H (480 x 288 at 1080p)
//   B = maxpool2x2(A)  (kept in fp16)
//   C = relu(conv1x1(B) + b1)                   32 -> 64 channels at W/2 x H/2
//   D = maxpool2x2(C)
// Outputs, unsigned 8-bit floats (fp16 bits >> 7, rounded to nearest):
//   arg 80:  A as quadrant images [dy][dx][32/8][H/2][W/2][8]
//   arg 168: C as quadrant images [dy][dx][64/8][H/4][W/4][8]
//   arg 160: D plain NCHW8        [64/8][H/4][W/4][8]
// Input x: fp16 NCHW8 [16/8][H][W][8]. Weights (network weight buffer): conv3x3 [Cin/8][3][3][32][8] (arg 8),
// conv1x1 [32/8][64][8] (arg 40), biases fp16 (args 88, 176).
// Bindings: t0 input (arg 0), t1 weight buffer (args 8, 40, 88, 176), u0 arg 80, u1 = buffer of args 168 and 160.
// Words: 24 = W, 25 = H/2. Grid: (W / 16, H / 8, 1); a group computes 16 x 8 pixels, all 32 + 64 channels.
// Both input-channel groups are loaded in one stage; products in packed fp16, sums per 8-channel group in fp32.
// WCB (used by the DLL): the weights come in the argument block after the grid, read through the constant cache, so a
// group needs 8 KB of shared memory instead of 21 KB and more groups fit on an SM (0.70 -> 0.38 ms at 480 x 288).
#define TX 16
#define TY 8
#define QX 8
#define QY 4
#define NT 128
#define SW (TX + 2)
#define SH (TY + 2)
#define CG 2   // input channel groups of 8
#ifdef SPLIT   // even and odd columns apart: 8 threads reading columns 2qx + k hit consecutive uint4 (no bank conflicts)
#define SIDX(r, c) ((r) * SW + ((c) & 1) * (SW / 2) + ((c) >> 1))
#else
#define SIDX(r, c) ((r) * SW + (c))
#endif

#ifdef WCB   // weights appended to the argument block: conv3x3 [2][9][32] (uint4 = 8 fp16), conv1x1 [4][64], biases
cbuffer PxArgs : register(b0) { uint4 PXP[25]; uint4 PXGRID; uint4 CW3[CG * 9 * 32]; uint4 CW1[4 * 64]; uint4 CB3[4]; uint4 CB1[8]; };
#define W3(g, i) CW3[(g) * 288 + (i)]
#define W1(g, o) CW1[(g) * 64 + (o)]
float cbias(uint4 v, uint i) { const uint u = v[(i >> 1) & 3]; return f16tof32((i & 1u) ? (u >> 16) : (u & 0xffffu)); }
#define BIAS3(i) cbias(CB3[(i) >> 3], (i))
#define BIAS1(i) cbias(CB1[(i) >> 3], (i))
#else
cbuffer PxArgs : register(b0) { uint4 PXP[25]; uint4 PXGRID; };
#define W3(g, i) sW[g][i]
#define W1(g, o) sW1[g][o]
#define BIAS3(i) bias(b3Off, (i))
#define BIAS1(i) bias(b1Off, (i))
#endif
#define ARG(o) PXP[(o) >> 4][((o) >> 2) & 3]

ByteAddressBuffer In : register(t0);
ByteAddressBuffer Wt : register(t1);
RWByteAddressBuffer OutA : register(u0);
RWByteAddressBuffer OutCD : register(u1);

groupshared uint4 sIn[CG][SH * SW];
#ifndef WCB
groupshared uint4 sW[CG][9 * 32];
groupshared uint4 sW1[4][64];       // conv1x1 weights [in/8][out] (8 fp16 each)
#endif
groupshared uint4 sB[QX * QY][4];   // pooled A (fp16), 4 x 8 channels per pooled pixel

half2 h2(uint u) { return half2(asfloat16((uint16_t)(u & 0xffffu)), asfloat16((uint16_t)(u >> 16))); }
uint e5(float v) { return min((f32tof16(v) + 64u) >> 7, 0xffu); }   // v >= 0
uint pack4(float a, float b, float c, float d) { return e5(a) | (e5(b) << 8) | (e5(c) << 16) | (e5(d) << 24); }
uint pack2h(float a, float b) { return f32tof16(a) | (f32tof16(b) << 16); }
float bias(uint off, uint i)
{
    const uint u = Wt.Load(off + (i & ~1u) * 2);
    return f16tof32((i & 1u) ? (u >> 16) : (u & 0xffffu));
}
half2 dot8(uint4 a, uint4 b, half2 s)
{
    s = mad(h2(a.x), h2(b.x), s);
    s = mad(h2(a.y), h2(b.y), s);
    s = mad(h2(a.z), h2(b.z), s);
    return mad(h2(a.w), h2(b.w), s);
}

[RootSignature("CBV(b0), DescriptorTable(SRV(t0, numDescriptors = 2)), DescriptorTable(UAV(u0, numDescriptors = 2))")]
[numthreads(NT, 1, 1)]
void main(uint3 t3 : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    const uint tid = t3.x;
    const uint W = ARG(96), H2 = ARG(100), H = H2 * 2, W2 = W / 2, H4 = H / 4, W4 = W / 4;
    const uint inOff = ARG(0), w3Off = ARG(8), w1Off = ARG(40), b3Off = ARG(88), b1Off = ARG(176);
    const uint aOff = ARG(80), cOff = ARG(168), dOff = ARG(160);
    const int x0 = (int)(gid.x * TX), y0 = (int)(gid.y * TY);
    const uint q = tid % (QX * QY), qx = q % QX, qy = q / QX, cgl = tid / (QX * QY);

    // ---- loads: input tile and conv3x3 weights of both channel groups, conv1x1 weights
    for (uint i = tid; i < CG * SH * SW; i += NT)
    {
        const uint g = i / (SH * SW), r = i % (SH * SW);
        const int y = y0 - 1 + (int)(r / SW), x = x0 - 1 + (int)(r % SW);
        uint4 v = uint4(0, 0, 0, 0);
        if (y >= 0 && y < (int)H && x >= 0 && x < (int)W)
            v = In.Load4(inOff + ((g * H + (uint)y) * W + (uint)x) * 16);
        sIn[g][SIDX(r / SW, r % SW)] = v;
    }
#ifndef WCB
    for (uint k = tid; k < CG * 9 * 32; k += NT)
        sW[k / 288][k % 288] = Wt.Load4(w3Off + k * 16);
    for (uint j = tid; j < 4 * 64; j += NT)
        sW1[j / 64][j % 64] = Wt.Load4(w1Off + j * 16);
#endif
    GroupMemoryBarrierWithGroupSync();

    // ---- conv3x3, 16 -> 32
    float acc[4][8];
    [unroll] for (uint p = 0; p < 4; ++p)
        [unroll] for (uint c = 0; c < 8; ++c)
            acc[p][c] = 0.0f;
    [unroll] for (uint g = 0; g < CG; ++g)
    {
        half2 part[4][8];
        [unroll] for (uint p2 = 0; p2 < 4; ++p2)
            [unroll] for (uint c2 = 0; c2 < 8; ++c2)
                part[p2][c2] = half2(0, 0);
        [unroll] for (uint ky = 0; ky < 3; ++ky)
            [unroll] for (uint kx = 0; kx < 3; ++kx)
            {
                uint4 xv[4];
                [unroll] for (uint p3 = 0; p3 < 4; ++p3)
                    xv[p3] = sIn[g][SIDX(2 * qy + p3 / 2 + ky, 2 * qx + p3 % 2 + kx)];
                [unroll] for (uint c3 = 0; c3 < 8; ++c3)
                {
                    const uint4 wv = W3(g, (ky * 3 + kx) * 32 + cgl * 8 + c3);
                    [unroll] for (uint p4 = 0; p4 < 4; ++p4)
                        part[p4][c3] = dot8(xv[p4], wv, part[p4][c3]);
                }
            }
        [unroll] for (uint p5 = 0; p5 < 4; ++p5)
            [unroll] for (uint c5 = 0; c5 < 8; ++c5)
                acc[p5][c5] += (float)part[p5][c5].x + (float)part[p5][c5].y;
    }

    // A: relu, store as quadrant images, pool into shared memory (fp16)
    const uint QXg = gid.x * QX + qx, QYg = gid.y * QY + qy;
    float b[8], m[8];
    [unroll] for (uint c6 = 0; c6 < 8; ++c6)
        b[c6] = BIAS3(cgl * 8 + c6), m[c6] = 0.0f;
    [unroll] for (uint p6 = 0; p6 < 4; ++p6)
    {
        float v[8];
        [unroll] for (uint c7 = 0; c7 < 8; ++c7)
        {
            v[c7] = max(acc[p6][c7] + b[c7], 0.0f);
            m[c7] = max(m[c7], v[c7]);
        }
        if (QXg < W2 && QYg < H2)
            OutA.Store2(aOff + ((p6 * 4 + cgl) * H2 * W2 + QYg * W2 + QXg) * 8,
                        uint2(pack4(v[0], v[1], v[2], v[3]), pack4(v[4], v[5], v[6], v[7])));
    }
    sB[q][cgl] = uint4(pack2h(m[0], m[1]), pack2h(m[2], m[3]), pack2h(m[4], m[5]), pack2h(m[6], m[7]));
    GroupMemoryBarrierWithGroupSync();

    // ---- conv1x1, 32 -> 64 on the 8 x 4 pooled pixels; a thread: one 2x2 block x 4 outputs
    const uint blk = tid % 8, bx = blk % 4, by = blk / 4, og = tid / 8;
    uint4 wv1[4][4];
    float b1[4];
    [unroll] for (uint o0 = 0; o0 < 4; ++o0)
    {
        b1[o0] = BIAS1(og * 4 + o0);
        [unroll] for (uint g0 = 0; g0 < 4; ++g0)
            wv1[o0][g0] = W1(g0, og * 4 + o0);
    }
    float c1[4][4];
    [unroll] for (uint pp = 0; pp < 4; ++pp)
    {
        const uint pq = (2 * by + pp / 2) * QX + 2 * bx + pp % 2;
        uint4 xb[4];
        [unroll] for (uint g1 = 0; g1 < 4; ++g1)
            xb[g1] = sB[pq][g1];
        [unroll] for (uint oo = 0; oo < 4; ++oo)
        {
            float s = b1[oo];
            [unroll] for (uint g2 = 0; g2 < 4; ++g2)
            {
                const half2 h = dot8(xb[g2], wv1[oo][g2], half2(0, 0));
                s += (float)h.x + (float)h.y;
            }
            c1[pp][oo] = max(s, 0.0f);
        }
    }
    const uint BX = gid.x * 4 + bx, BY = gid.y * 2 + by;
    if (BX >= W4 || BY >= H4)
        return;
    const uint plane4 = H4 * W4 * 8, pix4 = (BY * W4 + BX) * 8 + (og % 2) * 4;
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    [unroll] for (uint p7 = 0; p7 < 4; ++p7)
    {
        OutCD.Store(cOff + (p7 * 8 + og / 2) * plane4 + pix4, pack4(c1[p7][0], c1[p7][1], c1[p7][2], c1[p7][3]));
        [unroll] for (uint o7 = 0; o7 < 4; ++o7)
            d[o7] = max(d[o7], c1[p7][o7]);
    }
    OutCD.Store(dOff + (og / 2) * plane4 + pix4, pack4(d[0], d[1], d[2], d[3]));
}
