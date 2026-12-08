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
// Parser regions kept (CelebAMask-HQ / BiSeNet ids, FaceFusion's set minus
// glasses): skin 1, brows 2-3, eyes 4-5, nose 10, mouth 11, lips 12-13.
// Everything else - glasses 6, ears, hair 17, hat 18, neck, cloth,
// background - keeps the game's pixels. The parser's face outline follows
// the actual jaw and cheeks, so a fuller or thinner face is covered exactly.
cbuffer Params : register(b0) {
    uint pMode; uint pHasOcc; uint pHasParser; uint pParserSize;
    uint pParserClasses; uint pPad0; uint pPad1; uint pPad2;
    float pEllipseX; float pEllipseY; float pEllipseRx; float pEllipseRy;   // inner face, template uv
};

RWByteAddressBuffer Occ : register(u0);      // XSeg output, 256 x 256 (x 1), [0, 1]
RWByteAddressBuffer Parser : register(u1);   // BiSeNet logits, classes x size x size
RWByteAddressBuffer Raw : register(u2);
RWByteAddressBuffer Tmp : register(u3);
RWByteAddressBuffer Slot : register(u4);

static const uint kSide = 256;
static const int kRadius = 15;

bool FaceClass(uint c) { return c == 1u || c == 2u || c == 3u || c == 4u || c == 5u || (c >= 10u && c <= 13u); }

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

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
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
