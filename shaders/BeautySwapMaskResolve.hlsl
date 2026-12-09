// Face-swap masks, step 2 (network queue): occluder + parser outputs -> the
// paste mask for one swap output slot, 256 x 256 float in template space
// (1 = the swapped face shows, 0 = the game's pixels stay: hair and bangs,
// glasses, masks, hats, hands, anything in front of the face).
//   mode 0: raw = min(XSeg visibility, parser face regions); either input may
//           be absent (1).
//   mode 1: horizontal Gaussian (sigma 5 texels), raw -> tmp
//   mode 2: vertical Gaussian, tmp -> slot, then FaceFusion's
//           (clamp(m, 0.5, 1) - 0.5) * 2, which pulls the edge inside the
//           region and leaves a soft rim instead of a hard cut.
//   mode 3: one group: the visible share of the inner face (raw inside the
//           eyes-to-mouth ellipse) -> tmp[0] (sum of raw x weight), tmp[1]
//           (sum of weight), copied out for the gate (a covered face is
//           not "someone else").
//   mode 4: one group: the face outline profile for the head-shape transfer
//           (FaceSwapLooks.h faceSwapShapeProfile, same rules): per template
//           row the parser's face run through the centre column -> tmp[64 +
//           row] (left uv, -1 none), tmp[128 + row] (right uv); the chin
//           (template y, -1 none) -> tmp[192]; the feature layout sums
//           (FaceSwapLooks.h faceSwapLayoutSums: per brow, eye, nose and
//           mouth the texel count, sum x, sum y, sum x^2, sum y^2 on a 256
//           grid) -> tmp[200 .. 229]. Read back with the visibility.
// Parser regions kept (CelebAMask-HQ / BiSeNet ids, FaceFusion's set minus
// glasses): skin 1, brows 2-3, eyes 4-5, nose 10, mouth 11, lips 12-13.
// Everything else - glasses 6, ears, hair 17, hat 18, neck, cloth,
// background - keeps the game's pixels. The parser's face outline follows
// the actual jaw and cheeks, so a fuller or thinner face is covered exactly.
cbuffer Params : register(b0) {
    uint pMode; uint pHasOcc; uint pHasParser; uint pParserSize;
    uint pParserClasses; uint pPad0; uint pPad1; uint pPad2;
    float pEllipseX; float pEllipseY; float pEllipseRx; float pEllipseRy;   // inner face, template uv
    float pShapeCx; float pShapeMouthY; float pShapePad0; float pShapePad1;  // mode 4: centre column, mouth row (uv)
};

RWByteAddressBuffer Occ : register(u0);      // XSeg output, 256 x 256 (x 1), [0, 1]
RWByteAddressBuffer Parser : register(u1);   // BiSeNet logits, classes x size x size
RWByteAddressBuffer Raw : register(u2);
RWByteAddressBuffer Tmp : register(u3);
RWByteAddressBuffer Slot : register(u4);

static const uint kSide = 256;
static const int kRadius = 15;

bool FaceClass(uint c) { return c == 1u || c == 2u || c == 3u || c == 4u || c == 5u || (c >= 10u && c <= 13u); }

uint ParserClass(uint2 p) {
    const uint plane = pParserSize * pParserSize, index = p.y * pParserSize + p.x;
    uint best = 0;
    float bestValue = asfloat(Parser.Load(index * 4));
    for (uint c = 1; c < pParserClasses; ++c) {
        const float v = asfloat(Parser.Load((c * plane + index) * 4));
        if (v > bestValue) { bestValue = v; best = c; }
    }
    return best;
}
// FaceSwapLooks.cpp faceSwapLayoutFeature.
int LayoutFeature(uint c, float x) {
    const int side = x < pShapeCx ? 0 : 1;
    if (c == 2u || c == 3u) return side;
    if (c == 4u || c == 5u) return 2 + side;
    if (c == 10u) return 4;
    if (c >= 11u && c <= 13u) return 5;
    return -1;
}
float ParserFace(uint2 p) {
    const uint plane = pParserSize * pParserSize, index = p.y * pParserSize + p.x;
    uint best = 0;
    float bestValue = asfloat(Parser.Load(index * 4));
    for (uint c = 1; c < pParserClasses; ++c) {
        const float v = asfloat(Parser.Load((c * plane + index) * 4));
        if (v > bestValue) { bestValue = v; best = c; }
    }
    return FaceClass(best) ? 1.0 : 0.0;
}

float Gauss(int d) { return exp(-float(d * d) / (2.0 * 25.0)); }

groupshared float gsSum[64];
groupshared float gsWeight[64];
groupshared uint gsBand[512];
groupshared float gsLayout[64 * 30];

static const int kShapeRows = 64;
static const float kShapeY0 = 0.30, kShapeY1 = 1.0;

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    if (pMode == 4u) {
        const int side = int(pParserSize);
        const int gap = max(2, side * 3 / 100);
        const int cxp = clamp(int(floor(pShapeCx * float(side))), 0, side - 1);
        if (pHasParser == 0u || side > 512) {
            if (gi < 64u) { Tmp.Store((64u + gi) * 4, asuint(-1.0)); Tmp.Store((128u + gi) * 4, asuint(-1.0)); }
            if (gi == 0u) Tmp.Store(192u * 4, asuint(-1.0));
            if (gi < 30u) Tmp.Store((200u + gi) * 4, asuint(0.0));
            return;
        }
        // Row gi of the profile.
        {
            const float y = kShapeY0 + (float(gi) + 0.5) * (kShapeY1 - kShapeY0) / float(kShapeRows);
            const int py = clamp(int(floor(y * float(side))), 0, side - 1);
            bool centre = false;
            for (int x = max(0, cxp - gap); x <= min(side - 1, cxp + gap) && !centre; ++x) centre = ParserFace(uint2(x, py)) > 0.5;
            float left = -1.0, right = -1.0;
            if (centre) {
                int r = -1, l = -1, miss = 0;
                for (int xr = cxp; xr < side && miss <= gap; ++xr) { if (ParserFace(uint2(xr, py)) > 0.5) { r = xr; miss = 0; } else ++miss; }
                miss = 0;
                for (int xl = cxp; xl >= 0 && miss <= gap; --xl) { if (ParserFace(uint2(xl, py)) > 0.5) { l = xl; miss = 0; } else ++miss; }
                if (l >= 0 && r >= 0) { left = (float(l) + 0.5) / float(side); right = (float(r) + 0.5) / float(side); }
            }
            Tmp.Store((64u + gi) * 4, asuint(left));
            Tmp.Store((128u + gi) * 4, asuint(right));
        }
        // Chin: which rows have face in the centre band (8 rows per thread), then
        // one thread follows the band down from the mouth.
        for (int k = 0; k < 8; ++k) {
            const int y = int(gi) * 8 + k;
            bool any = false;
            if (y < side)
                for (int x = max(0, cxp - gap); x <= min(side - 1, cxp + gap) && !any; ++x) any = ParserFace(uint2(x, y)) > 0.5;
            gsBand[y] = any ? 1u : 0u;
        }
        GroupMemoryBarrierWithGroupSync();
        if (gi == 0u) {
            int last = -1, miss = 0;
            for (int y = clamp(int(floor(pShapeMouthY * float(side))), 0, side - 1); y < side && miss <= gap; ++y) {
                if (gsBand[y] != 0u) { last = y; miss = 0; } else ++miss;
            }
            Tmp.Store(192u * 4, asuint(last >= 0 ? (float(last) + 0.5) / float(side) : -1.0));
        }
        // Feature layout: four grid rows per thread, then 30 threads add up one sum each.
        float sums[30];
        [unroll] for (uint k = 0; k < 30u; ++k) sums[k] = 0.0;
        for (uint gy = gi * 4u; gy < gi * 4u + 4u; ++gy)
            for (uint gx = 0; gx < 256u; ++gx) {
                const float x = (float(gx) + 0.5) / 256.0, y = (float(gy) + 0.5) / 256.0;
                const uint2 pp = min(uint2(gx, gy) * uint(side) / 256u, uint(side) - 1u);
                const int f = LayoutFeature(ParserClass(pp), x);
                if (f < 0) continue;
                [unroll] for (int q = 0; q < 6; ++q) {
                    if (q != f) continue;
                    sums[q * 5 + 0] += 1.0; sums[q * 5 + 1] += x; sums[q * 5 + 2] += y; sums[q * 5 + 3] += x * x; sums[q * 5 + 4] += y * y;
                }
            }
        [unroll] for (uint k2 = 0; k2 < 30u; ++k2) gsLayout[gi * 30u + k2] = sums[k2];
        GroupMemoryBarrierWithGroupSync();
        if (gi < 30u) {
            float total = 0.0;
            for (uint t2 = 0; t2 < 64u; ++t2) total += gsLayout[t2 * 30u + gi];
            Tmp.Store((200u + gi) * 4, asuint(total));
        }
        return;
    }
    if (pMode == 3u) {
        // 64 threads, four rows each.
        float sum = 0.0, weight = 0.0;
        for (uint row = gi * 4u; row < gi * 4u + 4u; ++row)
            for (uint x = 0; x < kSide; ++x) {
                const float2 uv = (float2(x, row) + 0.5) / float(kSide);
                const float2 d = (uv - float2(pEllipseX, pEllipseY)) / max(float2(pEllipseRx, pEllipseRy), 1e-4);
                if (dot(d, d) > 1.0) continue;
                sum += saturate(asfloat(Raw.Load((row * kSide + x) * 4)));
                weight += 1.0;
            }
        gsSum[gi] = sum;
        gsWeight[gi] = weight;
        GroupMemoryBarrierWithGroupSync();
        for (uint step = 32u; step > 0u; step >>= 1) {
            if (gi < step) { gsSum[gi] += gsSum[gi + step]; gsWeight[gi] += gsWeight[gi + step]; }
            GroupMemoryBarrierWithGroupSync();
        }
        if (gi == 0u) { Tmp.Store(0, asuint(gsSum[0])); Tmp.Store(4, asuint(gsWeight[0])); }
        return;
    }
    if (id.x >= kSide || id.y >= kSide) return;
    const uint index = id.y * kSide + id.x;
    if (pMode == 0u) {
        float m = 1.0;
        if (pHasOcc != 0u) m = saturate(asfloat(Occ.Load(index * 4)));
        if (pHasParser != 0u) {
            // Area-average of the parser texels this mask texel covers.
            const uint ratio = max(pParserSize / kSide, 1u);
            float sum = 0.0;
            for (uint y = 0; y < ratio; ++y)
                for (uint x = 0; x < ratio; ++x) sum += ParserFace(min(id.xy * ratio + uint2(x, y), pParserSize - 1));
            m = min(m, sum / float(ratio * ratio));
        }
        Raw.Store(index * 4, asuint(m));
        return;
    }
    const bool horizontal = pMode == 1u;
    float sum = 0.0, weight = 0.0;
    for (int d = -kRadius; d <= kRadius; ++d) {
        const int2 p = clamp(int2(id.xy) + (horizontal ? int2(d, 0) : int2(0, d)), 0, int(kSide) - 1);
        const uint at = uint(p.y) * kSide + uint(p.x);
        const float w = Gauss(d);
        sum += w * asfloat((horizontal ? Raw.Load(at * 4) : Tmp.Load(at * 4)));
        weight += w;
    }
    const float v = sum / weight;
    if (horizontal) Tmp.Store(index * 4, asuint(v));
    else Slot.Store(index * 4, asuint((clamp(v, 0.5, 1.0) - 0.5) * 2.0));
}
