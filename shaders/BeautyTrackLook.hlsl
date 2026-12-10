// Beauty node: appearance continuity of the tracks, right after BeautyTrack.hlsl and
// before anything reads track ids (only while a face swap is on).
//
// The tracker matches a detection to a track by overlap, so a hard cut or two
// crossing people can put another face under a track and keep its id. Here every
// track's picture is compared with the same id's picture of the previous frame:
// two 12 x 12 luma thumbnails of the square centred on the track's box with half
// size k x max(half width, half height), k = 1.0 (the face) and k = 1.6 (the face
// with hair and surroundings), each cell the average of the detector's input
// image (the frame resampled to the detector size, sRGB-coded BGR 0..255; 640 px
// long side while swapping), borders replicated. Zero-mean normalised
// cross-correlation of each pair; both below their limits (lBreakInner,
// lBreakOuter) is another face: the track takes the next fresh id. Everything
// else of the track (box, smoothing, presence, keypoints, the mesh's smoothing
// and validity, which are carried over to the new id) continues, so the beauty
// effects see no change; the swap, which keys on the id, drops the face until the
// new id has its own identity result. An accessory change on the same face
// (sunglasses) changes the inner thumbnail but not the outer one.
//
// No comparison in a track's first frame, after a reset (lFlags bit 0: tracker
// reset, picture, first frame after the pass was off), or for a face whose inner
// square is narrower than lMinPx pixels at 640 px scale; the thumbnails are
// stored either way. Diagnostics per track slot, read back with the faces: both
// correlations, the id before a break (0 otherwise) and the id now with bit 31
// set when the correlations were measured.
#include "BeautyFaces.hlsli"

cbuffer LookParams : register(b0) {
    uint lDetWidth; uint lDetHeight;   // detector content size, pixels
    uint lStride;                      // detector input row length (padded width), pixels
    uint lFlags;                       // bit 0 no comparison this frame, bit 1 mesh state bound
    float lBreakInner;                 // correlation limit of the k = 1.0 thumbnail
    float lBreakOuter;                 // correlation limit of the k = 1.6 thumbnail
    float lMinPx;                      // smallest compared inner square, pixels at 640 px scale
    uint lMeshPrevious;                // float4 index of the mesh state half the next mesh run reads
    uint lReserved[8];
};
RWStructuredBuffer<BeautyFace> Faces : register(u0);
RWByteAddressBuffer Detector : register(u1);   // float4 (B, G, R, 0) per pixel, lStride per row
// Look state: 8 diagnostics of 16 bytes (correlation inner, outer, previous id,
// id | measured << 31), then 8 entries of kEntryBytes: id, 3 unused dwords, the
// k = 1.0 thumbnail (144 floats), the k = 1.6 thumbnail (144 floats).
RWByteAddressBuffer Look : register(u2);
RWByteAddressBuffer MeshState : register(u3);  // FaceMeshGpu state (float4 entries), header .x = track id

static const uint kGroup = 576u;
static const uint kSide = 12u, kCells = kSide * kSide, kTrackCells = 2u * kCells;
static const uint kDiagBytes = 16u * kBeautyMaxFaces;
static const uint kEntryBytes = 16u + kTrackCells * 4u;
static const uint kMaxTaps = 16u;                      // per cell axis: a true average up to 16 px cells
static const uint kMeshStateFace = 469u;               // header + 468 points (BeautyMeshDecode.hlsl kStateFace)
static const float kScales[2] = {1.0, 1.6};
static const float kNone = 2.0;                        // "not measured"

groupshared float gThumb[kBeautyMaxFaces * kTrackCells];
groupshared float4 gGeom[kBeautyMaxFaces];             // centre x, y (pixels), inner half size, compare (1 / 0)
groupshared int gPrevious[kBeautyMaxFaces];            // look entry holding the same id last frame, -1 none
groupshared float gNcc[kBeautyMaxFaces * 2u];
groupshared uint gId[kBeautyMaxFaces];
groupshared uint gCount;

uint entryAt(uint e) { return kDiagBytes + e * kEntryBytes; }

float lumaAt(int2 p) {
    const int2 q = clamp(p, int2(0, 0), int2(int(lDetWidth) - 1, int(lDetHeight) - 1));
    const float3 bgr = asfloat(Detector.Load3((uint(q.y) * lStride + uint(q.x)) * 16u));
    return dot(bgr, float3(0.114, 0.587, 0.299));
}

[numthreads(576, 1, 1)]
void main(uint t : SV_GroupIndex) {
    const bool fresh = (lFlags & 1u) != 0u;
    const float2 det = float2(max(lDetWidth, 1u), max(lDetHeight, 1u));
    if (t == 0u) {
        const BeautyFace header = Faces[0];
        const uint count = min(asuint(header.motion.x), kBeautyMaxFaces);
        gCount = count;
        const float to640 = 640.0 / max(det.x, det.y);
        for (uint i = 0; i < kBeautyMaxFaces; ++i) {
            const BeautyFace f = Faces[1 + i];
            const float r = max(f.box.z * det.x, f.box.w * det.y);
            gId[i] = i < count ? f.meta.x : 0u;
            int previous = -1;
            if (!fresh && i < count && f.meta.x != 0u)
                for (uint e = 0; e < kBeautyMaxFaces; ++e)
                    if (Look.Load(entryAt(e)) == f.meta.x) previous = int(e);
            gPrevious[i] = previous;
            const bool compare = previous >= 0 && 2.0 * r * to640 >= lMinPx && all(isfinite(f.box));
            gGeom[i] = float4(f.box.xy * det, r, compare ? 1.0 : 0.0);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // 1. This frame's thumbnails: one cell per thread and round.
    const uint count = gCount;
    for (uint c = t; c < kBeautyMaxFaces * kTrackCells; c += kGroup) {
        const uint track = c / kTrackCells;
        if (track >= count) continue;
        const uint scale = (c / kCells) & 1u, cell = c % kCells;
        const float4 g = gGeom[track];
        const float extent = kScales[scale] * g.z;
        const float side = 2.0 * extent / float(kSide);                       // cell size, pixels
        const float2 origin = g.xy - extent + float2(cell % kSide, cell / kSide) * side;
        const uint taps = clamp(uint(ceil(side)), 1u, kMaxTaps);
        float sum = 0.0;
        for (uint j = 0; j < taps; ++j)
            for (uint i = 0; i < taps; ++i)
                sum += lumaAt(int2(floor(origin + (float2(i, j) + 0.5) * (side / float(taps)))));
        gThumb[c] = isfinite(extent) ? sum / float(taps * taps) : 0.0;
    }
    GroupMemoryBarrierWithGroupSync();

    // 2. Correlation with the same id's thumbnails of the previous frame.
    if (t < kBeautyMaxFaces * 2u) {
        const uint track = t >> 1, scale = t & 1u;
        float result = kNone;
        if (track < count && gGeom[track].w > 0.5) {
            const uint at = entryAt(uint(gPrevious[track])) + 16u + scale * kCells * 4u;
            const uint base = track * kTrackCells + scale * kCells;
            float meanA = 0.0, meanB = 0.0;
            for (uint k = 0; k < kCells; ++k) { meanA += asfloat(Look.Load(at + k * 4u)); meanB += gThumb[base + k]; }
            meanA /= float(kCells); meanB /= float(kCells);
            float ab = 0.0, aa = 0.0, bb = 0.0;
            for (uint m = 0; m < kCells; ++m) {
                const float a = asfloat(Look.Load(at + m * 4u)) - meanA, b = gThumb[base + m] - meanB;
                ab += a * b; aa += a * a; bb += b * b;
            }
            result = ab / (sqrt(aa * bb) + 1e-6);
        }
        gNcc[t] = result;
    }
    AllMemoryBarrierWithGroupSync();

    // 3. Breaks: a fresh id, the mesh state follows it.
    if (t == 0u) {
        BeautyFace header = Faces[0];
        uint nextId = max(header.meta.y, 1u);
        for (uint i = 0; i < kBeautyMaxFaces; ++i) {
            const float inner = gNcc[i * 2u], outer = gNcc[i * 2u + 1u];
            const bool measured = i < count && inner < kNone && outer < kNone;
            uint from = 0u, id = gId[i];
            if (measured && inner < lBreakInner && outer < lBreakOuter) {
                from = id;
                id = nextId++;
                Faces[1 + i].meta.x = id;
                if ((lFlags & 2u) != 0u)
                    for (uint s = 0; s < kBeautyMaxFaces; ++s) {
                        const uint at = (lMeshPrevious + s * kMeshStateFace) * 16u;
                        if (MeshState.Load(at) == from) MeshState.Store(at, id);
                    }
            }
            gId[i] = id;
            Look.Store4(i * 16u, measured ? uint4(asuint(inner), asuint(outer), from, id | 0x80000000u) : uint4(0u, 0u, 0u, id));
        }
        if (nextId != header.meta.y) { header.meta.y = nextId; Faces[0] = header; }
    }
    AllMemoryBarrierWithGroupSync();

    // 4. Store this frame's thumbnails under the ids they carry now.
    for (uint s = t; s < kBeautyMaxFaces * kTrackCells; s += kGroup) {
        const uint track = s / kTrackCells;
        Look.Store(entryAt(track) + 16u + (s % kTrackCells) * 4u, asuint(track < count ? gThumb[s] : 0.0));
    }
    if (t < kBeautyMaxFaces) Look.Store4(entryAt(t), uint4(t < count ? gId[t] : 0u, 0u, 0u, 0u));
}
