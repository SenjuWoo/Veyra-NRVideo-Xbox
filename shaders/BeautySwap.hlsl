// Beauty node, targeted face swap (opt-in): blends the swap engine's face
// texture over the locked target face. Runs after the restore/smooth apply on
// the node's output texture, inside the face region dispatch.
//
// Everything comes from this frame's GPU state (FaceSwapEngine, the
// BeautySwap* passes): the slot of the locked face, the transform from source
// fractions to template uv fitted to the live mesh, and the fade. The face
// texture holds the swapped face in template space (display-linear RGB, white
// = 1, alpha = the crop's edge mask), already relit to the target's light; it
// is converted to the working space here (/ bWorkingToWhite).
//
// The blend mask: the target's mesh contour (BeautyFaceRegion, slightly
// eroded, soft edge), times the texture alpha, the fade and the node's swap
// strength.
#include "Beauty.hlsli"
#include "BeautySwapCommon.hlsli"

ByteAddressBuffer SwapState : register(t0);
Texture2D<float4> SwapFace : register(t7);
StructuredBuffer<BeautyFace> Faces : register(t2);
ByteAddressBuffer Roi : register(t3);
RWTexture2D<float4> Output : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    const uint2 extent = Roi.Load2(kRoiSize);
    if (any(id.xy >= extent)) return;
    if ((bFlags & kBeautySwap) == 0) return;
    if (SwapState.Load(kSwapValid * 4) == 0u) return;
    const float fade = SwapLoadF(SwapState, kSwapFade);
    if (fade <= 0.002) return;
    const uint slot = SwapState.Load(kSwapSlot * 4);
    const int2 p = int2(Roi.Load2(kRoiOrigin) + id.xy);
    const BeautyFace f = Faces[1 + slot];
    if (f.shape.w <= 0.0) return;
    const float2 pixel = float2(p) + 0.5;
    float mask = bSwapStrength * fade * BeautyFaceRegion(slot, f, pixel, bRegionExpand - 0.03 + bSwapExpand, bFeather * 1.6);
    if (mask <= 0.0) return;
    float fwd[6];
    [unroll] for (uint i = 0; i < 6; ++i) fwd[i] = SwapLoadF(SwapState, kSwapFwd + i);
    const float2 uv = SwapApply(fwd, pixel / float2(bWidth, bHeight));
    if (any(uv <= 0.0) || any(uv >= 1.0)) return;
    const float4 face = SwapFace.SampleLevel(bLinearSampler, uv, 0.0);
    mask *= face.a;
    if (mask <= 0.0) return;
    const float4 current = Output[p];
    Output[p] = float4(lerp(current.rgb, face.rgb / bWorkingToWhite, saturate(mask)), current.a);
}
