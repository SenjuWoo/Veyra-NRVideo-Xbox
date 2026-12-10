// Face-swap gate: one identity crop for the recognizer (ArcFace 112 x 112,
// NCHW float RGB) straight from the frame's working texture. The values match
// the CPU scorer it replaces bit for bit in intent: display-referred linear,
// clamped to [0, 1] (no HDR knee), sRGB-encoded, rounded to 8 bits, then
// (v - 127.5) / 128 - the normalisation the packs' embeddings were made with.
// The transform maps crop pixels to source pixel coordinates in which pixel i
// sits at coordinate i (the CPU sampler's convention).
//
// Two sources for the transform:
//   constants (pUseMeta 0)  the CPU fit of the legacy gate; crop pixel centres
//                           (i + 0.5) are mapped, as its CPU sampler did
//   Meta row (pUseMeta 1)   written this frame by BeautySwapSelect.hlsl from the
//                           detector's own points; crop pixel i maps from
//                           coordinate i, the convention of cv2.warpAffine the
//                           target profiles were measured with. A row without a
//                           track (id 0) yields zeros.
#include "BeautySwapCommon.hlsli"

cbuffer Params : register(b0) {
    float pInv0; float pInv1; float pInv2; float pInv3;
    float pInv4; float pInv5; uint pSrcWidth; uint pSrcHeight;
    float pWorkingToWhite; uint pSlotOffset; uint pMetaRow; uint pUseMeta;
};

Texture2D<float4> Source : register(t0);
RWByteAddressBuffer Tensor : register(u0);
RWByteAddressBuffer Meta : register(u1);   // BeautySwapSelect.hlsl rows (64 B each)
SamplerState LinearClamp : register(s1);

static const uint kSide = 112;
static const uint kMetaRowBytes = 64;

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= kSide || id.y >= kSide) return;
    float inv[6] = {pInv0, pInv1, pInv2, pInv3, pInv4, pInv5};
    float2 p = float2(id.xy) + 0.5;
    bool empty = false;
    if (pUseMeta != 0u) {
        const uint row = pMetaRow * kMetaRowBytes;
        empty = Meta.Load(row) == 0u;
        [unroll] for (uint k = 0; k < 6; ++k) inv[k] = asfloat(Meta.Load(row + 16u + k * 4u));
        p = float2(id.xy);
    }
    float3 v = 0.0;
    if (!empty) {
        const float2 src = float2(inv[0] * p.x + inv[1] * p.y + inv[4], inv[2] * p.x + inv[3] * p.y + inv[5]);
        const float2 uv = (src + 0.5) / float2(pSrcWidth, pSrcHeight);
        const float3 lin = Source.SampleLevel(LinearClamp, uv, 0.0).rgb;
        const float3 disp = saturate(lin * pWorkingToWhite);
        const float3 srgb = float3(SwapSrgbEncode(disp.r), SwapSrgbEncode(disp.g), SwapSrgbEncode(disp.b));
        v = (round(saturate(srgb) * 255.0) - 127.5) / 128.0;
    }
    const uint plane = kSide * kSide;
    const uint index = id.y * kSide + id.x;
    Tensor.Store(pSlotOffset + (0 * plane + index) * 4, asuint(v.r));
    Tensor.Store(pSlotOffset + (1 * plane + index) * 4, asuint(v.g));
    Tensor.Store(pSlotOffset + (2 * plane + index) * 4, asuint(v.b));
}
