// Tensorless: the game's motion vectors -> display-size motion vectors in output pixels (previous position - current),
// the layout the Model E input kernel (mvhi variant) was verified with.
cbuffer C : register(b0)
{
    float2 mvScale;    // FSR motionVectorScale (to pixels of the motion vector texture)
    float2 srcToOut;   // pixels of the motion vector texture -> output pixels
    uint2  outSize;
    uint2  srcSize;    // used region of the game's motion vector texture
    float2 signs;
    uint2  pad;
};
Texture2D<float4> MV : register(t0);
RWTexture2D<float4> OUTMV : register(u0);

[RootSignature("CBV(b0), DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0))")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= outSize))
        return;
    uint2 s = min(uint2((float2(id.xy) + 0.5) * float2(srcSize) / float2(outSize)), srcSize - 1);
    float2 mv = MV.Load(int3(s, 0)).xy * mvScale * srcToOut * signs;
    OUTMV[id.xy] = float4(mv, 0, 0);
}
