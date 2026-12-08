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
//
// Head-shape transfer (bShapeStrength > 0): the swap network keeps the
// target's jaw, chin and cheek outline, so the whole composite is warped so
// that outline lands where the donor's would be. Each output pixel reads the
// pre-swap picture (Warp, a copy of the node output) and the swapped face at
// a displaced position. In template space the warp is radial around the
// mid-face (mouth-mid x, halfway between the eye and mouth rows): along each
// ray the live mesh outline's crossing (the target's edge E) moves to the
// donor's edge, E with its x distance from the centre column scaled by the
// row's donor / target width ratio and, below the mouth, its distance under
// the mouth row scaled by the chin ratio (FaceSwapLooks.h). The displacement
// rises smoothly from 45 % of the edge radius (nose, mouth and eyes stay put)
// to the edge and falls back to zero at 160 %, where the background, hair and
// neck absorb it. Radial, so the underside of the jaw moves with its sides
// (a sideways-only warp leaves the old jaw's lower edge behind as a second
// jawline). Edges above the eyes are untouched; the warp fades with the swap.
#include "Beauty.hlsli"
#include "BeautySwapCommon.hlsli"

ByteAddressBuffer SwapState : register(t0);
Texture2D<float4> Warp : register(t1);      // the node output before the swap (only read when bShapeStrength > 0)
Texture2D<float4> SwapFace : register(t7);
StructuredBuffer<BeautyFace> Faces : register(t2);
ByteAddressBuffer Roi : register(t3);
RWTexture2D<float4> Output : register(u0);

groupshared float2 gsContour[kShapeContourCount];   // the locked face's mesh outline in template uv

float ShapeBin(uint i) {
    const uint pair[8] = {bShapeK01, bShapeK23, bShapeK45, bShapeK67, bShapeK89, bShapeK1011, bShapeK1213, bShapeK1415};
    const uint word = pair[i >> 1];
    return f16tof32((i & 1u) != 0u ? (word >> 16) : (word & 0xffffu));
}
// Donor / target width ratio at template row y (bins centred, linear between).
float ShapeRatio(float y) {
    const float t = clamp((y - bShapeY0) / max(bShapeY1 - bShapeY0, 1e-4) * 16.0 - 0.5, 0.0, 15.0);
    const uint i0 = uint(floor(t));
    const uint i1 = min(i0 + 1u, 15u);
    return lerp(ShapeBin(i0), ShapeBin(i1), t - float(i0));
}
// Distance from c along the unit direction dir to the outline (its farthest
// crossing); -1 when the ray misses it.
float ContourRadius(float2 c, float2 dir) {
    float best = -1.0;
    [loop] for (uint i = 0; i < kShapeContourCount; ++i) {
        const float2 a = gsContour[i] - c, e = gsContour[(i + 1u) % kShapeContourCount] - gsContour[i];
        const float den = dir.x * e.y - dir.y * e.x;              // cross(dir, e)
        if (abs(den) < 1e-7) continue;
        const float t = (a.x * e.y - a.y * e.x) / den;           // cross(a, e) / cross(dir, e)
        const float u = (a.x * dir.y - a.y * dir.x) / den;       // cross(a, dir) / cross(dir, e)
        if (t > 0.0 && u >= 0.0 && u <= 1.0) best = max(best, t);
    }
    return best;
}
// Displacement along a ray: the target edge (radius `edge`) shows at
// `edgeOut`; zero at `inner` and at `outer`, smooth in between.
float RadialShift(float r, float inner, float edgeOut, float edge, float outer) {
    const float d = edge - edgeOut;
    if (r <= edgeOut) return d * smoothstep(inner, edgeOut, r);
    return d * (1.0 - smoothstep(edgeOut, outer, r));
}
// Output template uv -> the template uv to read (target outline -> donor outline).
float2 ShapeWarp(float2 uv, float weight) {
    const float2 c = float2(bShapeCx, lerp(bShapeEyeY, bShapeMouthY, 0.5));
    const float2 v = uv - c;
    const float r = length(v);
    if (r < 1e-4) return uv;
    const float2 dir = v / r;
    const float rt = ContourRadius(c, dir);
    if (rt < 0.02) return uv;
    // The target edge on this ray and where the donor's would be.
    const float2 e = c + dir * rt;
    const float kw = lerp(1.0, ShapeRatio(e.y), weight * smoothstep(bShapeEyeY - 0.02, bShapeEyeY + 0.10, e.y));
    const float below = max(e.y - bShapeMouthY, 0.0);
    const float2 ed = float2(bShapeCx + (e.x - bShapeCx) * kw, e.y + below * (lerp(1.0, bShapeChin, weight) - 1.0));
    const float rd = clamp(length(ed - c), 0.5 * rt, 1.5 * rt);
    const float2 src = c + dir * (r + RadialShift(r, 0.45 * rt, rd, rt, 1.6 * rt));
    // Nothing moves at the template border.
    const float border = smoothstep(0.0, 0.06, min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)));
    return lerp(uv, src, border);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    const uint2 extent = Roi.Load2(kRoiSize);
    const bool on = (bFlags & kBeautySwap) != 0 && SwapState.Load(kSwapValid * 4) != 0u;
    const float fade = on ? SwapLoadF(SwapState, kSwapFade) : 0.0;
    const uint slot = SwapState.Load(kSwapSlot * 4);
    float fwd[6], inv[6];
    [unroll] for (uint i = 0; i < 6; ++i) { fwd[i] = SwapLoadF(SwapState, kSwapFwd + i); inv[i] = SwapLoadF(SwapState, kSwapInv + i); }
    const float shapeWeight = bShapeStrength * fade;
    const bool shape = on && shapeWeight > 0.001 && Shapes[slot * kShapeEntries].x >= 0.5;
    // The outline in template uv, once per group (every thread reaches the barrier).
    if (shape && gi < kShapeContourCount) gsContour[gi] = SwapApply(fwd, Shapes[slot * kShapeEntries + kShapeContour + gi]);
    GroupMemoryBarrierWithGroupSync();

    if (any(id.xy >= extent)) return;
    if (!on || fade <= 0.002) return;
    const int2 p = int2(Roi.Load2(kRoiOrigin) + id.xy);
    const BeautyFace f = Faces[1 + slot];
    if (f.shape.w <= 0.0) return;
    const float2 size = float2(bWidth, bHeight);
    const float2 pixel = float2(p) + 0.5;
    const float2 uv = SwapApply(fwd, pixel / size);

    // Where this output pixel reads from.
    float2 srcUv = uv, srcPixel = pixel;
    bool moved = false;
    if (shape && all(uv > -0.25) && all(uv < 1.25)) {
        srcUv = ShapeWarp(uv, shapeWeight);
        if (any(abs(srcUv - uv) > 1e-5)) {
            srcPixel = SwapApply(inv, srcUv) * size;
            moved = length(srcPixel - pixel) > 0.01;
        }
        if (!moved) srcUv = uv;
    }
    float mask = bSwapStrength * fade * BeautyFaceRegion(slot, f, srcPixel, bRegionExpand - 0.03 + bSwapExpand, bFeather * 1.6);
    float4 face = 0.0;
    if (mask > 0.0 && all(srcUv > 0.0) && all(srcUv < 1.0)) {
        face = SwapFace.SampleLevel(bLinearSampler, srcUv, 0.0);
        mask *= face.a;
    } else {
        mask = 0.0;
    }
    if (!moved && mask <= 0.0) return;
    const float4 base = moved ? Warp.SampleLevel(bLinearSampler, srcPixel / size, 0.0) : Output[p];
    Output[p] = float4(lerp(base.rgb, face.rgb / bWorkingToWhite, saturate(mask)), base.a);
}
