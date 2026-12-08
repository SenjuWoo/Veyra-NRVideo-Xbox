// Face-swap engine, step 2: the aligned target crop -> the network's input
// tensor (NCHW float RGB, (srgb - mean) / std), straight from the frame's
// working texture on the GPU. Each crop pixel samples the source through the
// align pass's inverse transform; faces larger than the crop are supersampled
// (2 x 2) so the network does not see aliasing.
#include "BeautySwapCommon.hlsli"

cbuffer Params : register(b0) {
    uint pSize; uint pSrcWidth; uint pSrcHeight; uint pHdr;
    float pWorkingToWhite; float pMean0; float pMean1; float pMean2;
    float pStd0; float pStd1; float pStd2; float pPad0;
};

Texture2D<float4> Source : register(t0);     // linear working colour (white = 1 / pWorkingToWhite)
RWByteAddressBuffer Tensor : register(u0);
RWByteAddressBuffer State : register(u1);
SamplerState LinearClamp : register(s1);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= pSize || id.y >= pSize) return;
    const uint plane = pSize * pSize;
    const uint index = id.y * pSize + id.x;
    const float3 mean = float3(pMean0, pMean1, pMean2), stddev = float3(pStd0, pStd1, pStd2);
    float3 crop = 0.0;
    if (State.Load(kSwapValid * 4) != 0u) {
        float inv[6];
        [unroll] for (uint i = 0; i < 6; ++i) inv[i] = SwapLoadF(State, kSwapInv + i);
        // Source pixels covered by one crop pixel along each crop axis.
        const float2 size = float2(pSrcWidth, pSrcHeight);
        const float footprint = max(length(float2(inv[0], inv[2]) * size), length(float2(inv[1], inv[3]) * size)) / float(pSize);
        const float2 uv = (float2(id.xy) + 0.5) / float(pSize);
        float3 sum = 0.0;
        if (footprint > 1.25) {
            const float d = 0.25 / float(pSize);
            [unroll] for (uint s = 0; s < 4; ++s) {
                const float2 o = float2((s & 1u) ? d : -d, (s & 2u) ? d : -d);
                sum += Source.SampleLevel(LinearClamp, SwapApply(inv, uv + o), 0.0).rgb;
            }
            sum *= 0.25;
        } else {
            sum = Source.SampleLevel(LinearClamp, SwapApply(inv, uv), 0.0).rgb;
        }
        crop = SwapToCrop(sum * pWorkingToWhite, pHdr != 0u);
    }
    const float3 v = (crop - mean) / stddev;
    Tensor.Store((0 * plane + index) * 4, asuint(v.r));
    Tensor.Store((1 * plane + index) * 4, asuint(v.g));
    Tensor.Store((2 * plane + index) * 4, asuint(v.b));
}
