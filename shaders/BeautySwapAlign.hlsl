// Face-swap engine, step 1 (one thread): finds the locked face in this frame's
// tracker output, fits the five-point similarity to the model's alignment
// template from the live face mesh, and writes the transform, pose and fade
// into the state buffer. Same frame as the landmarks - no CPU readback lag, so
// the swap follows head turns and camera moves exactly.
//
// Five points (insightface order, image-left first): the eye centres (centre of
// each 16-point eye ring's box), the nose tip (mesh point 1) and the mouth
// corners (61, 291) - the same definition FaceSwapGate.cpp faceSwapLiveFive uses.
#include "BeautyFaces.hlsli"
#include "BeautySwapCommon.hlsli"

cbuffer Params : register(b0) {
    uint aLockedId; uint aSrcWidth; uint aSrcHeight; uint aReset;
    float aMaxPose; float aMinConfidence; float aMinEyePx; float aRamp;
    float2 aTpl0; float2 aTpl1; float2 aTpl2; float2 aTpl3; float2 aTpl4;   // template, uv units
    float aJump; uint aSideFade; float aSideMaxAgeMs; float aSideMeshLo;
    float aSideMeshHi; float aSideWideLo; float aSideWideHi; float aSideOffLo;
    float aSideOffHi; float aPad0; float aPad1; float aPad2;
};

StructuredBuffer<BeautyFace> Faces : register(t0);
StructuredBuffer<float2> Landmarks : register(t1);   // 8 slots x 468, source fractions
StructuredBuffer<float2> Shapes : register(t2);      // 8 slots x kShapeEntries
StructuredBuffer<BeautyKeypoints> Keypoints : register(t3);   // 8 slots, parallel to Faces[1..8]
RWByteAddressBuffer State : register(u0);

static const uint kRightRing[16] = {33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246};   // image-left eye
static const uint kLeftRing[16] = {263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466}; // image-right eye

float2 RingCentre(uint base, bool imageLeft, float2 size) {
    float2 lo = 1e30, hi = -1e30;
    [unroll] for (uint i = 0; i < 16; ++i) {
        const float2 p = Landmarks[base + (imageLeft ? kRightRing[i] : kLeftRing[i])] * size;
        lo = min(lo, p); hi = max(hi, p);
    }
    return (lo + hi) * 0.5;
}

void Invalidate() {
    State.Store(kSwapValid * 4, 0u);
    // The temporal fade decays so a re-found face ramps in again.
    SwapStoreF(State, kSwapFade, 0.0);
    SwapStoreF(State, kSwapBaseFade, 0.0);
    State.Store(kSwapFrames * 4, 0u);
}

[numthreads(1, 1, 1)]
void main() {
    const uint count = min(Faces[0].meta.x, kBeautyMaxFaces);   // compacted list
    int slot = -1;
    for (uint i = 0; i < count; ++i) {
        if (aLockedId != 0 && Faces[1 + i].meta.x == aLockedId && Faces[1 + i].shape.w > 0.0) { slot = int(i); break; }
    }
    if (slot < 0) { Invalidate(); return; }
    const BeautyFace f = Faces[1 + uint(slot)];
    const uint shapeBase = uint(slot) * kShapeEntries;
    if (f.shape.w <= 0.0 || f.shape.z < aMinConfidence || Shapes[shapeBase].x < 0.5) { Invalidate(); return; }

    const float2 size = float2(aSrcWidth, aSrcHeight);
    const uint lm = uint(slot) * 468u;
    float2 src[5];
    src[0] = RingCentre(lm, true, size);
    src[1] = RingCentre(lm, false, size);
    src[2] = Landmarks[lm + 1u] * size;
    src[3] = Landmarks[lm + 61u] * size;
    src[4] = Landmarks[lm + 291u] * size;
    float2 dst[5] = {aTpl0, aTpl1, aTpl2, aTpl3, aTpl4};
    [unroll] for (uint k = 0; k < 5; ++k) if (any(!isfinite(src[k]))) { Invalidate(); return; }

    // Least-squares similarity src -> dst (Umeyama without reflection).
    float2 ms = 0, md = 0;
    [unroll] for (uint a = 0; a < 5; ++a) { ms += src[a]; md += dst[a]; }
    ms /= 5.0; md /= 5.0;
    float sa = 0, sb = 0, sn = 0;
    [unroll] for (uint b = 0; b < 5; ++b) {
        const float2 s = src[b] - ms, d = dst[b] - md;
        sa += s.x * d.x + s.y * d.y;
        sb += s.x * d.y - s.y * d.x;
        sn += dot(s, s);
    }
    if (sn < 1e-6) { Invalidate(); return; }
    const float c = sa / sn, s = sb / sn;               // dst = [c -s; s c] src + t
    const float2 t = md - float2(c * ms.x - s * ms.y, s * ms.x + c * ms.y);
    const float k2 = c * c + s * s;
    if (k2 < 1e-12) { Invalidate(); return; }
    // In source fractions: src = frac * size.
    float fwd[6] = {c * size.x, -s * size.y, s * size.x, c * size.y, t.x, t.y};
    const float i00 = c / (k2 * size.x), i01 = s / (k2 * size.x), i10 = -s / (k2 * size.y), i11 = c / (k2 * size.y);
    float inv[6] = {i00, i01, i10, i11, -(i00 * t.x + i01 * t.y), -(i10 * t.x + i11 * t.y)};

    // Pose from the five points: nose offset from the eye midpoint, along and
    // across the eye line, in eye distances (0 / ~0.6 for a frontal face).
    const float2 eyeVec = src[1] - src[0];
    const float eyePx = length(eyeVec);
    const float2 ex = eyeVec / max(eyePx, 1e-4), ey = float2(-ex.y, ex.x);
    const float2 nose = src[2] - (src[0] + src[1]) * 0.5;
    const float yaw = dot(nose, ex) / max(eyePx, 1e-4);
    const float pitch = dot(nose, ey) / max(eyePx, 1e-4);

    // Fade by head turn. The yaw proxy is (nose depth / eye distance) x tan(turn),
    // ~0.45 tan(turn) on real and game faces, so it is turned into degrees: the
    // node's pose tolerance (0.05 .. 1.5, default 0.6) starts the fade at
    // 45 + 50 x tolerance degrees (default 75) and ends it 15 degrees later.
    // HyperSwap holds up to near profile; the far eye's mesh points go first.
    const float turnDeg = degrees(atan(abs(yaw) / 0.45));
    const float fadeStart = 45.0 + 50.0 * aMaxPose;
    const float poseFade = 1.0 - smoothstep(fadeStart, fadeStart + 15.0, turnDeg);
    // Small faces fade out. The size is the fitted similarity's scale (all five
    // points) expressed as a frontal eye distance, so it does not shrink when the
    // eyes foreshorten on a turned head; tracker presence scales it.
    const float facePx = length(aTpl1 - aTpl0) / sqrt(k2);
    const float sizeFade = smoothstep(aMinEyePx * 0.6, aMinEyePx, facePx);

    // Reset on a new lock, a lost frame or a jump of the crop (cut / seek).
    const bool wasValid = State.Load(kSwapValid * 4) != 0u;
    const uint lastId = State.Load(kSwapLockedId * 4);
    bool reset = aReset != 0u || !wasValid || lastId != aLockedId;

    // Side views. On a head in profile the mesh guesses the far eye: its yaw
    // proxy then reads a milder turn than the real one, the fade above stays
    // open, and a swap aligned on those points smears the cheek or draws an eye
    // and a brow on the temple. On a side view by the detector's own five
    // points of this face (eye distance / eye-to-mouth distance under
    // aSideWideHi, fully under aSideWideLo; head roll and pitch do not lower
    // it) two signals tell:
    //  - the mesh network's face score: near 1 on frontal faces (covered ones
    //    included), collapsing on a profile while the validity flag holds on by
    //    hysteresis. The swap fades as it falls from aSideMeshHi to aSideMeshLo;
    //  - the distance between the mesh's and the detector's eye midpoints in
    //    box widths: a confident mesh sitting beside the face. The swap fades
    //    from aSideOffLo to aSideOffHi.
    // Off a side view neither applies (small or tilted frontal faces show
    // offsets of that size with a correct mesh).
    // It closes faster than it reopens, so a face hovering at a limit does not
    // flicker; with points older than aSideMaxAgeMs the last value holds (1 on
    // a new lock).
    const float meshScore = Shapes[shapeBase].y;
    float sideFade = 1.0, eyeRatio = kSwapNone, eyeMouth = kSwapNone, detScore = -1.0;
    float2 det[5] = {float2(kSwapNone, kSwapNone), float2(kSwapNone, kSwapNone), float2(kSwapNone, kSwapNone), float2(kSwapNone, kSwapNone), float2(kSwapNone, kSwapNone)};
    {
        const BeautyKeypoints kp = Keypoints[uint(slot)];
        const float2 eyes = (kp.p01.zw - kp.p01.xy) * size;
        const float width = (kp.box.x > 0.0 ? kp.box.x : 2.0 * f.box.z) * size.x;
        const float2 down = ((kp.p23.zw + kp.p4.xy) - (kp.p01.xy + kp.p01.zw)) * 0.5 * size;   // eye midpoint -> mouth midpoint
        const bool usable = all(isfinite(eyes)) && all(isfinite(down)) && isfinite(width) && width >= 1.0 && kp.p4.w > 0.0 && kp.p4.z <= aSideMaxAgeMs;
        const float held = SwapLoadF(State, kSwapSideFade);
        const bool continuing = wasValid && lastId == aLockedId && aReset == 0u && isfinite(held);
        if (usable) {
            eyeRatio = length(eyes) / width;
            eyeMouth = length(eyes) / max(length(down), 1e-3);
            detScore = kp.p4.w;
            det[0] = kp.p01.xy * size; det[1] = kp.p01.zw * size; det[2] = kp.p23.xy * size; det[3] = kp.p23.zw * size; det[4] = kp.p4.xy * size;
            const float sideView = 1.0 - smoothstep(aSideWideLo, aSideWideHi, eyeMouth);
            const float offset = length((src[0] + src[1]) * 0.5 - (det[0] + det[1]) * 0.5) / max(2.0 * f.box.z * size.x, 1.0);
            const float trust = smoothstep(aSideMeshLo, aSideMeshHi, meshScore) * (1.0 - smoothstep(aSideOffLo, aSideOffHi, offset));
            const float now = lerp(1.0, trust, sideView);
            sideFade = continuing ? lerp(saturate(held), now, now < held ? 0.85 : 0.35) : now;
        } else if (continuing) {
            sideFade = saturate(held);
        }
        if (aSideFade == 0u) sideFade = 1.0;   // measured, not applied
    }
    const float base = saturate(poseFade * sizeFade * saturate(f.shape.w));
    const float target = base * sideFade;

    if (!reset) {
        float prev[6];
        [unroll] for (uint p = 0; p < 6; ++p) prev[p] = SwapLoadF(State, kSwapFwd + p);
        const float2 centre = SwapApply(inv, float2(0.5, 0.5));
        const float2 moved = SwapApply(prev, centre) - 0.5;
        const float scalePrev = length(float2(prev[0], prev[2])), scaleNow = length(float2(fwd[0], fwd[2]));
        const float ratio = scaleNow / max(scalePrev, 1e-9);
        reset = length(moved) > aJump || ratio > 1.0 + aJump * 2.0 || ratio < 1.0 / (1.0 + aJump * 2.0);
        [unroll] for (uint q = 0; q < 6; ++q) SwapStoreF(State, kSwapPrevFwd + q, prev[q]);
    }
    // The temporal ramp runs on pose, size and presence; the side-view fade has
    // its own smoothing above and multiplies the result, so a misplaced swap is
    // gone within three frames instead of trailing through the ramp.
    const float lastBase = reset ? 0.0 : SwapLoadF(State, kSwapBaseFade);
    const float baseFade = lerp(lastBase, base, aRamp);
    const float fade = baseFade * sideFade;
    const uint frames = reset ? 0u : State.Load(kSwapFrames * 4) + 1u;

    State.Store(kSwapValid * 4, 1u);
    State.Store(kSwapSlot * 4, uint(slot));
    SwapStoreF(State, kSwapFade, fade);
    SwapStoreF(State, kSwapBaseFade, baseFade);
    State.Store(kSwapReset * 4, reset ? 1u : 0u);
    [unroll] for (uint w = 0; w < 6; ++w) { SwapStoreF(State, kSwapFwd + w, fwd[w]); SwapStoreF(State, kSwapInv + w, inv[w]); }
    SwapStoreF(State, kSwapYaw, yaw);
    SwapStoreF(State, kSwapPitch, pitch);
    SwapStoreF(State, kSwapEyePx, eyePx);
    State.Store(kSwapLockedId * 4, aLockedId);
    State.Store(kSwapFrames * 4, frames);
    SwapStoreF(State, kSwapTargetFade, target);
    SwapStoreF(State, kSwapEyeRatio, eyeRatio);
    SwapStoreF(State, kSwapSideFade, sideFade);
    SwapStoreF(State, kSwapDetScore, detScore);
    SwapStoreF(State, kSwapMeshScore, meshScore);
    SwapStoreF(State, kSwapEyeMouth, eyeMouth);
    [unroll] for (uint dp = 0; dp < 5; ++dp) { SwapStoreF(State, kSwapDetPoints + dp * 2, det[dp].x); SwapStoreF(State, kSwapDetPoints + dp * 2 + 1, det[dp].y); }
    SwapStoreF(State, kSwapBox, f.box.x); SwapStoreF(State, kSwapBox + 1, f.box.y);
    SwapStoreF(State, kSwapBox + 2, f.box.z); SwapStoreF(State, kSwapBox + 3, f.box.w);
    [unroll] for (uint e = 0; e < 5; ++e) { SwapStoreF(State, kSwapPoints + e * 2, src[e].x); SwapStoreF(State, kSwapPoints + e * 2 + 1, src[e].y); }
}
