// Face-swap engine, step 3: the network output -> the face texture the paste
// reads (256 x 256 RGBA16F in template space, display-linear RGB, alpha = blend
// mask), with the target's lighting transferred and temporal smoothing.
//
// Relight: a per-channel gain (target mean / swapped mean: the scene's colour
// and exposure) and a low-frequency luma ratio from the two 8 x 8 grids (the
// directional shading - a lit cheek, a shadowed side, night vs day), clamped
// to [0.5, 2] and faded where either grid has little face coverage. Both come
// from the same frame's crops, so they follow light changes as they happen.
//
// Layout: the network keeps the target's feature layout; the face is read
// through the calibrated feature-layout warp (uv - pLayout x D(uv), Gaussian
// RBF anchors in State at kSwapLayout) so eyes, brows, nose and mouth sit
// where the donor's would. The masks and the light stay on the target's
// layout (they describe the target picture).
//
// Temporal: the face texture lives in template space, so a still expression is
// still there whatever the head does; an exponential average (pEma of the old
// value) settles the network's frame-to-frame shimmer, reset on a new lock or
// a jump of the crop. Per texel the history only counts while the new value is
// close to it: where the face really changed (a turn, the mouth opening, an
// eye closing) the old value would smear over the new one, so its weight falls
// to zero between a 4 % and a 15 % difference.
#include "BeautySwapCommon.hlsli"

cbuffer Params : register(b0) {
    uint pSize; uint pFaceSize; uint pHdr; uint pHasMask;
    float pScale0; float pScale1; float pScale2; float pBias0;
    float pBias1; float pBias2; float pRelight; float pEma;
    float pEdge; uint pRelightOff; uint pHasOcc; float pLayout;
};

// All engine buffers stay in the UAV state (ONNX Runtime needs its tensors there).
RWByteAddressBuffer Tensor : register(u0);   // network output, NCHW
RWByteAddressBuffer Mask : register(u1);     // optional [1, 1, S, S]
RWTexture2D<float4> Face : register(u2);
RWByteAddressBuffer State : register(u3);
RWByteAddressBuffer Occ : register(u4);      // occlusion / region paste mask, 256 x 256 (pHasOcc)

float3 Texel(int2 p) {
    p = clamp(p, 0, int(pSize) - 1);
    const uint plane = pSize * pSize, index = uint(p.y) * pSize + uint(p.x);
    return float3(asfloat(Tensor.Load((0 * plane + index) * 4)), asfloat(Tensor.Load((1 * plane + index) * 4)),
                  asfloat(Tensor.Load((2 * plane + index) * 4)));
}
float MaskTexel(int2 p) {
    p = clamp(p, 0, int(pSize) - 1);
    return asfloat(Mask.Load((uint(p.y) * pSize + uint(p.x)) * 4));
}

float OccTexel(int2 p) {
    p = clamp(p, 0, 255);
    return asfloat(Occ.Load((uint(p.y) * 256u + uint(p.x)) * 4));
}

float GridRatio(float2 uv, float lumaGain) {
    // Cell centres at (i + 0.5) / 8; bilinear between the four nearest.
    const float2 g = clamp(uv * 8.0 - 0.5, 0.0, 7.0);
    const int2 g0 = int2(floor(g));
    const int2 g1 = min(g0 + 1, 7);
    const float2 t = g - float2(g0);
    float wMax = 1e-6;
    [loop] for (uint i = 0; i < 64; ++i)
        wMax = max(wMax, min(SwapLoadF(State, kSwapStatsTarget + kStatGridWeight + i), SwapLoadF(State, kSwapStatsSwapped + kStatGridWeight + i)));
    float r[4];
    const int2 cells[4] = {int2(g0.x, g0.y), int2(g1.x, g0.y), int2(g0.x, g1.y), int2(g1.x, g1.y)};
    [unroll] for (uint k = 0; k < 4; ++k) {
        const uint c = uint(cells[k].y * 8 + cells[k].x);
        const float lt = SwapLoadF(State, kSwapStatsTarget + kStatGrid + c);
        const float ls = SwapLoadF(State, kSwapStatsSwapped + kStatGrid + c) * lumaGain;
        const float conf = saturate(min(SwapLoadF(State, kSwapStatsTarget + kStatGridWeight + c),
                                        SwapLoadF(State, kSwapStatsSwapped + kStatGridWeight + c)) / wMax * 2.0);
        r[k] = lerp(1.0, clamp((lt + 1e-3) / (ls + 1e-3), 0.5, 2.0), conf);
    }
    return lerp(lerp(r[0], r[1], t.x), lerp(r[2], r[3], t.x), t.y);
}

float2 LayoutShift(float2 uv) {
    const uint n = min(State.Load(kSwapLayout * 4), kSwapLayoutMax);
    if (n == 0u || pLayout <= 0.0) return 0.0;
    const float sigma = SwapLoadF(State, kSwapLayout + 1);
    const float inv2s2 = 1.0 / max(2.0 * sigma * sigma, 1e-8);
    float2 d = 0.0;
    for (uint i = 0; i < n; ++i) {
        const uint b = kSwapLayout + 4 + i * 4;
        const float2 c = float2(SwapLoadF(State, b), SwapLoadF(State, b + 1));
        const float2 e = uv - c;
        d += float2(SwapLoadF(State, b + 2), SwapLoadF(State, b + 3)) * exp(-dot(e, e) * inv2s2);
    }
    // Measured on frontal faces: it fades out as the head turns (25 to 60 degrees,
    // the yaw proxy is ~0.45 tan(turn), BeautySwapAlign.hlsl).
    const float turn = degrees(atan(abs(SwapLoadF(State, kSwapYaw)) / 0.45));
    return d * pLayout * (1.0 - smoothstep(25.0, 60.0, turn));
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= pFaceSize || id.y >= pFaceSize) return;
    if (State.Load(kSwapValid * 4) == 0u) return;   // keep the last face; the paste fades it out
    const float2 uv = (float2(id.xy) + 0.5) / float(pFaceSize);
    // Bilinear read of the network output at this template point.
    const float2 netUv = uv - LayoutShift(uv);
    const float2 q = netUv * float(pSize) - 0.5;
    const int2 q0 = int2(floor(q));
    const float2 t = q - float2(q0);
    const float3 raw = lerp(lerp(Texel(q0), Texel(q0 + int2(1, 0)), t.x), lerp(Texel(q0 + int2(0, 1)), Texel(q0 + int2(1, 1)), t.x), t.y);
    float3 c = SwapFromCrop(raw * float3(pScale0, pScale1, pScale2) + float3(pBias0, pBias1, pBias2), pHdr != 0u);

    if (pRelightOff == 0u && pRelight > 0.0) {
        const float3 meanT = float3(SwapLoadF(State, kSwapStatsTarget + 0), SwapLoadF(State, kSwapStatsTarget + 1), SwapLoadF(State, kSwapStatsTarget + 2));
        const float3 meanS = float3(SwapLoadF(State, kSwapStatsSwapped + 0), SwapLoadF(State, kSwapStatsSwapped + 1), SwapLoadF(State, kSwapStatsSwapped + 2));
        const float3 gain = clamp((meanT + 1e-3) / (meanS + 1e-3), 0.33, 3.0);
        c *= lerp(1.0, gain, pRelight);
        const float lumaGain = lerp(1.0, SwapLuma(meanT + 1e-3) / SwapLuma(meanS + 1e-3), pRelight);
        c *= pow(GridRatio(uv, lumaGain), pRelight);
    }

    // Crop-edge falloff (FaceFusion's box mask: blurred border) times the
    // network's own mask when it has one.
    const float edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    float alpha = smoothstep(0.0, pEdge, edge);
    if (pHasMask != 0u) {
        const float2 qm = uv * float(pSize) - 0.5;
        const int2 m0 = int2(floor(qm));
        const float2 tm = qm - float2(m0);
        const float m = lerp(lerp(MaskTexel(m0), MaskTexel(m0 + int2(1, 0)), tm.x), lerp(MaskTexel(m0 + int2(0, 1)), MaskTexel(m0 + int2(1, 1)), tm.x), tm.y);
        alpha *= saturate(m);
    }
    if (pHasOcc != 0u) {
        // Hair, bangs, glasses, masks, hats, hands: the game's pixels stay where
        // the occluder / parser say the face is covered or is not face.
        const float2 o = uv * 256.0 - 0.5;
        const int2 o0 = int2(floor(o));
        const float2 to = o - float2(o0);
        alpha *= saturate(lerp(lerp(OccTexel(o0), OccTexel(o0 + int2(1, 0)), to.x), lerp(OccTexel(o0 + int2(0, 1)), OccTexel(o0 + int2(1, 1)), to.x), to.y));
    }
    float4 result = float4(max(c, 0.0), alpha);
    if (State.Load(kSwapReset * 4) == 0u && State.Load(kSwapFrames * 4) > 0u) {
        const float4 history = Face[id.xy];
        const float3 d = abs(result.rgb - history.rgb) / max(max(result.rgb, history.rgb), 0.05);
        const float change = max(max(d.r, d.g), max(d.b, abs(result.a - history.a)));
        result = lerp(result, history, pEma * (1.0 - smoothstep(0.04, 0.15, change)));
    }
    Face[id.xy] = result;
}
