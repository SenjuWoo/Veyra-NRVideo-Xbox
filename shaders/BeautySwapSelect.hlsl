// Face-swap identity request, step 1 (one thread): picks the tracks the
// recognizer scores this frame and aligns each on the detector's own five
// points of this very frame. The CPU only names track ids; their faces and
// points are read here, in the frame they belong to, so a moving face is cut
// where it is now (a CPU fit from a readback several frames old cut beside it).
//
// Rows, in order, no duplicates, at most sRows:
//   1. every track of the tracker state (fading-in faces included) whose id is
//      above sKnownMaxId, highest id first: faces the CPU has not heard of yet
//   2. the requested ids, in the caller's priority order
// With sFirst set, the first requested id goes ahead of the unknown tracks (a
// lock re-check after a discontinuous track step must not wait for a row).
// A track is only taken when its points were measured this frame (age 0). Each
// row gets the least-squares similarity (Umeyama without reflection, as in
// BeautySwapAlign.hlsl) from the five points in source pixels to the ArcFace
// 112 x 112 template, stored inverted for sampling (BeautySwapEmbed.hlsl), plus
// what the decision needs to know how far to trust the result. Unused rows: id 0.
//
// The five points: with sMesh set and a valid mesh for the slot in this frame
// (Shapes flag; the mesh ran on this frame's tracks earlier in the same list),
// the mesh's points BeautySwapAlign.hlsl fits the swap on (eye ring centres,
// landmarks 1, 61, 291), moved into the detector's pixel convention (mesh
// fractions x size put pixel centres at i + 0.5, the detector's at i); else the
// detector's own points. The eye ratio and face px always come from the detector
// points and the track box: the trust thresholds are calibrated on them.
//
// Meta row (64 B): 0 track id | 1 eye ratio (eye distance / track box width) |
// 2 face px (track box width, source pixels) | 3 sharpness (BeautySwapSharp.hlsl) |
// 4..9 crop px -> source px | 10 tracker slot | 11 points (1 mesh, 0 detector) | 12..15 0
#include "BeautyFaces.hlsli"

cbuffer Params : register(b0) {
    uint sId0; uint sId1; uint sId2; uint sId3;            // requested ids, priority order (0: none)
    uint sKnownMaxId; uint sRows; uint sSrcWidth; uint sSrcHeight;
    float2 sTpl0; float2 sTpl1; float2 sTpl2; float2 sTpl3; float2 sTpl4;   // template, 112 x 112 pixels
    uint sMesh; uint sFirst;
};

StructuredBuffer<BeautyFace> Faces : register(t0);
StructuredBuffer<BeautyKeypoints> Keypoints : register(t1);
StructuredBuffer<float2> Landmarks : register(t2);   // 8 slots x 468, source fractions (FaceMeshGpu)
StructuredBuffer<float2> Shapes : register(t3);      // 8 slots x kShapeEntries (x of entry 0: usable mesh)
RWByteAddressBuffer Meta : register(u0);

static const uint kRows = 4;          // FaceSwapEngine::kIdentityBatch
static const uint kRowBytes = 64;

static const uint kRightRing[16] = {33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246};   // image-left eye
static const uint kLeftRing[16] = {263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466}; // image-right eye

void StoreEmpty(uint row) {
    [unroll] for (uint k = 0; k < 16; ++k) Meta.Store(row * kRowBytes + k * 4u, 0u);
}

// Centre of an eye ring's box in source pixels (as BeautySwapAlign.hlsl).
float2 RingCentre(uint base, bool imageLeft, float2 size) {
    float2 lo = 1e30, hi = -1e30;
    [unroll] for (uint i = 0; i < 16; ++i) {
        const float2 p = Landmarks[base + (imageLeft ? kRightRing[i] : kLeftRing[i])] * size;
        lo = min(lo, p); hi = max(hi, p);
    }
    return (lo + hi) * 0.5;
}

[numthreads(1, 1, 1)]
void main() {
    const uint total = min(asuint(Faces[0].motion.x), kBeautyMaxFaces);   // whole state, not only the present faces
    const uint rows = min(sRows, kRows);
    uint chosen[kRows] = {0u, 0u, 0u, 0u};   // tracker slot + 1 per row (0: free)
    uint n = 0;
    const uint requested[kRows] = {sId0, sId1, sId2, sId3};

    // 0. The re-check, ahead of everything else.
    if (sFirst != 0u && sId0 != 0u && rows > 0u) {
        for (uint i = 0; i < total; ++i)
            if (Faces[1 + i].meta.x == sId0 && Keypoints[i].p4.z <= 0.0) { chosen[n++] = i + 1u; break; }
    }
    // 1. Unknown tracks, highest id first.
    for (uint pass = 0; pass < kRows; ++pass) {
        if (n >= rows) break;
        int best = -1;
        uint bestId = sKnownMaxId;
        for (uint i = 0; i < total; ++i) {
            const uint id = Faces[1 + i].meta.x;
            if (id <= bestId || Keypoints[i].p4.z > 0.0) continue;
            bool taken = false;
            for (uint c = 0; c < n; ++c) taken = taken || chosen[c] == i + 1u;
            if (taken) continue;
            best = int(i);
            bestId = id;
        }
        if (best < 0) break;
        chosen[n++] = uint(best) + 1u;
    }
    // 2. The requested ids.
    for (uint r = 0; r < kRows; ++r) {
        if (n >= rows || requested[r] == 0u) continue;
        for (uint i = 0; i < total; ++i) {
            if (Faces[1 + i].meta.x != requested[r] || Keypoints[i].p4.z > 0.0) continue;
            bool taken = false;
            for (uint c = 0; c < n; ++c) taken = taken || chosen[c] == i + 1u;
            if (!taken) chosen[n++] = i + 1u;
            break;
        }
    }

    const float2 size = float2(sSrcWidth, sSrcHeight);
    const float2 dst[5] = {sTpl0, sTpl1, sTpl2, sTpl3, sTpl4};
    for (uint row = 0; row < kRows; ++row) {
        if (row >= n) { StoreEmpty(row); continue; }
        const uint slot = chosen[row] - 1u;
        const BeautyFace f = Faces[1 + slot];
        const BeautyKeypoints k = Keypoints[slot];
        // Source pixels in which pixel i sits at coordinate i, like the detector's
        // own coordinates scaled up (what the profile's crops were cut with).
        float2 src[5];
        src[0] = k.p01.xy * size; src[1] = k.p01.zw * size;
        src[2] = k.p23.xy * size; src[3] = k.p23.zw * size;
        src[4] = k.p4.xy * size;
        bool valid = f.meta.x != 0u;
        [unroll] for (uint q = 0; q < 5; ++q) valid = valid && all(isfinite(src[q]));
        const float facePx = 2.0 * f.box.z * size.x;
        const float eyeRatio = length(src[1] - src[0]) / max(facePx, 1e-3);
        bool mesh = false;
        if (sMesh != 0u && slot < kBeautyMaxFaces && Shapes[slot * kShapeEntries].x >= 0.5) {
            const uint lm = slot * 468u;
            float2 m[5];
            m[0] = RingCentre(lm, true, size) - 0.5;
            m[1] = RingCentre(lm, false, size) - 0.5;
            m[2] = Landmarks[lm + 1u] * size - 0.5;
            m[3] = Landmarks[lm + 61u] * size - 0.5;
            m[4] = Landmarks[lm + 291u] * size - 0.5;
            mesh = true;
            [unroll] for (uint e = 0; e < 5; ++e) mesh = mesh && all(isfinite(m[e]));
            if (mesh) { [unroll] for (uint g = 0; g < 5; ++g) src[g] = m[g]; }
        }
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
        valid = valid && sn >= 1e-6;
        const float c = valid ? sa / sn : 0.0, s = valid ? sb / sn : 0.0;   // dst = [c -s; s c] src + t
        const float k2 = c * c + s * s;
        valid = valid && k2 >= 1e-12;
        if (!valid) { StoreEmpty(row); continue; }
        const float2 t = md - float2(c * ms.x - s * ms.y, s * ms.x + c * ms.y);
        const float i00 = c / k2, i01 = s / k2, i10 = -s / k2, i11 = c / k2;
        const float inv[6] = {i00, i01, i10, i11, -(i00 * t.x + i01 * t.y), -(i10 * t.x + i11 * t.y)};
        const uint o = row * kRowBytes;
        Meta.Store(o, f.meta.x);
        Meta.Store(o + 4u, asuint(eyeRatio));
        Meta.Store(o + 8u, asuint(facePx));
        Meta.Store(o + 12u, 0u);
        [unroll] for (uint w = 0; w < 6; ++w) Meta.Store(o + 16u + w * 4u, asuint(inv[w]));
        Meta.Store(o + 40u, slot);
        Meta.Store(o + 44u, mesh ? 1u : 0u);
        [unroll] for (uint z = 12; z < 16; ++z) Meta.Store(o + z * 4u, 0u);
    }
}
