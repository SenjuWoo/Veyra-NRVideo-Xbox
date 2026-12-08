// Face-swap gate: one identity crop for the recognizer (ArcFace 112 x 112,
// NCHW float RGB) straight from the frame's working texture. The values match
// the CPU scorer it replaces bit for bit in intent: display-referred linear,
// clamped to [0, 1] (no HDR knee), sRGB-encoded, rounded to 8 bits, then
// (v - 127.5) / 128 - the normalisation the packs' embeddings were made with.
// The transform maps crop pixel centres to source pixel coordinates in which
// pixel i sits at coordinate i (the CPU sampler's convention).
#include "BeautySwapCommon.hlsli"

cbuffer Params : register(b0) {
    float pInv0; float pInv1; float pInv2; float pInv3;
    float pInv4; float pInv5; uint pSrcWidth; uint pSrcHeight;
    float pWorkingToWhite; uint pSlotOffset; uint pPad0; uint pPad1;
};

Texture2D<float4> Source : register(t0);
RWByteAddressBuffer Tensor : register(u0);
SamplerState LinearClamp : register(s1);

static const uint kSide = 112;

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= kSide || id.y >= kSide) return;
    const float2 p = float2(id.xy) + 0.5;
    const float2 src = float2(pInv0 * p.x + pInv1 * p.y + pInv4, pInv2 * p.x + pInv3 * p.y + pInv5);
    const float2 uv = (src + 0.5) / float2(pSrcWidth, pSrcHeight);
    const float3 lin = Source.SampleLevel(LinearClamp, uv, 0.0).rgb;
    const float3 disp = saturate(lin * pWorkingToWhite);
    const float3 srgb = float3(SwapSrgbEncode(disp.r), SwapSrgbEncode(disp.g), SwapSrgbEncode(disp.b));
    const float3 v = (round(saturate(srgb) * 255.0) - 127.5) / 128.0;
    const uint plane = kSide * kSide;
    const uint index = id.y * kSide + id.x;
    Tensor.Store(pSlotOffset + (0 * plane + index) * 4, asuint(v.r));
    Tensor.Store(pSlotOffset + (1 * plane + index) * 4, asuint(v.g));
    Tensor.Store(pSlotOffset + (2 * plane + index) * 4, asuint(v.b));
}
