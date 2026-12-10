// Face-swap engine (FaceSwapEngine.cpp): the shared state buffer layout and the
// colour transforms between the working texture and the GAN's sRGB crop.
//
// The state buffer (raw, kSwapStateDwords) is written on the GPU every frame
// the engine runs and read by the pack / post / paste passes of the same frame:
// the landmarks never round-trip through the CPU.
#ifndef VEYRA_BEAUTY_SWAP_COMMON_HLSLI
#define VEYRA_BEAUTY_SWAP_COMMON_HLSLI

static const uint kSwapValid = 0;      // uint: 1 when the locked face was found this frame
static const uint kSwapSlot = 1;       // uint: face slot (Faces[1 + slot], landmarks block)
static const uint kSwapFade = 2;       // float: blend weight (pose, size, presence, temporal ramp)
static const uint kSwapReset = 3;      // uint: 1 on the first frame of a lock / after a jump
static const uint kSwapFwd = 4;        // 6 floats: source fraction -> template uv (m00 m01 m10 m11 tx ty)
static const uint kSwapInv = 10;       // 6 floats: template uv -> source fraction
static const uint kSwapPrevFwd = 16;   // 6 floats: last frame's kSwapFwd (jump test)
static const uint kSwapYaw = 22;       // float: nose offset along the eye line / eye distance
static const uint kSwapPitch = 23;     // float: nose offset across the eye line / eye distance
static const uint kSwapEyePx = 24;     // float: eye distance in source pixels
static const uint kSwapLockedId = 25;  // uint: track id of the last frame
static const uint kSwapFrames = 26;    // uint: frames since the last reset
static const uint kSwapTargetFade = 27;// float: this frame's fade before the temporal ramp
static const uint kSwapPoints = 28;    // 10 floats: the five fitted points, source pixels (diagnostics)
// Side-view fade (BeautySwapAlign.hlsl), read back with the state of each network run
// (FaceSwapEngine::swapState).
static const uint kSwapEyeRatio = 38;  // float: the detector's eye distance / detection box width of the locked face (kSwapNone: no usable points this frame)
static const uint kSwapSideFade = 39;  // float: the side-view fade of this frame (smoothed; held while the points are stale)
static const uint kSwapDetScore = 40;  // float: detector score of those points (-1: none)
static const uint kSwapBaseFade = 41;  // float: the ramped fade of pose, size and presence (kSwapFade = this x kSwapSideFade)
static const uint kSwapBox = 42;      // 4 floats: the locked track's box (centre, half size; fractions)
static const uint kSwapMeshScore = 46; // float: the mesh network's face score of the locked face
static const uint kSwapEyeMouth = 47;  // float: the detector's eye distance / eye-to-mouth distance (kSwapNone: no usable points)
static const uint kSwapDetPoints = 48; // 10 floats: the detector's five points, source pixels (kSwapNone: no usable points; diagnostics)
static const float kSwapNone = -1000.0;
// Feature layout warp (FaceSwapLooks.h FaceSwapLayoutWarp), written by the CPU
// when the calibration changes: anchor count (uint), sigma, then per anchor
// x, y, weight x, weight y from kSwapLayout + 4 (up to 24 anchors).
static const uint kSwapLayout = 1400;
static const uint kSwapLayoutMax = 24;

// Statistics blocks (BeautySwapStats.hlsl): the target crop before the network
// and the swapped crop after it. Values are display-linear (white = 1).
static const uint kSwapStatsTarget = 64;
static const uint kSwapStatsSwapped = 64 + 648;
static const uint kStatMean = 0;       // 3 floats
static const uint kStatStd = 3;        // 3 floats
static const uint kStatWeight = 6;     // float: total mask weight
static const uint kStatGrid = 8;       // 64 floats: mean luma per 8x8 cell
static const uint kStatGridWeight = 72;// 64 floats: mask weight per cell
static const uint kStatCells = 136;    // 64 x 8 floats: per-cell partial sums (w, wr, wg, wb, wr2, wg2, wb2, wl)
static const uint kSwapStateDwords = 2048;

float SwapLoadF(ByteAddressBuffer b, uint i) { return asfloat(b.Load(i * 4)); }
float SwapLoadF(RWByteAddressBuffer b, uint i) { return asfloat(b.Load(i * 4)); }
void SwapStoreF(RWByteAddressBuffer b, uint i, float v) { b.Store(i * 4, asuint(v)); }

// Affine (m00 m01 m10 m11 tx ty) applied to a point.
float2 SwapApply(float m[6], float2 p) { return float2(m[0] * p.x + m[1] * p.y + m[4], m[2] * p.x + m[3] * p.y + m[5]); }

// HDR highlights above white go through an invertible soft knee before the
// network (which only knows [0, 1] sRGB); the post pass inverts it, so face
// highlights keep their HDR level. SDR input is clamped instead.
static const float kSwapKnee = 0.8;
float SwapKnee(float x) {
    if (x <= kSwapKnee) return x;
    const float r = 1.0 - kSwapKnee;
    return kSwapKnee + r * (1.0 - exp(-(x - kSwapKnee) / r));
}
float SwapKneeInv(float y) {
    if (y <= kSwapKnee) return y;
    const float r = 1.0 - kSwapKnee;
    return kSwapKnee - r * log(max(1.0 - (min(y, 0.9995) - kSwapKnee) / r, 1e-6));
}
float SwapSrgbEncode(float x) { x = saturate(x); return x <= 0.0031308 ? 12.92 * x : 1.055 * pow(x, 1.0 / 2.4) - 0.055; }
float SwapSrgbDecode(float y) { y = saturate(y); return y <= 0.04045 ? y / 12.92 : pow((y + 0.055) / 1.055, 2.4); }
float3 SwapToCrop(float3 displayLinear, bool hdr) {
    float3 c = max(displayLinear, 0.0);
    if (hdr) c = float3(SwapKnee(c.r), SwapKnee(c.g), SwapKnee(c.b));
    return float3(SwapSrgbEncode(c.r), SwapSrgbEncode(c.g), SwapSrgbEncode(c.b));
}
float3 SwapFromCrop(float3 srgb, bool hdr) {
    float3 c = float3(SwapSrgbDecode(srgb.r), SwapSrgbDecode(srgb.g), SwapSrgbDecode(srgb.b));
    if (hdr) c = float3(SwapKneeInv(c.r), SwapKneeInv(c.g), SwapKneeInv(c.b));
    return c;
}
float SwapLuma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }
#endif
