// Face-swap engine, lighting statistics of one crop tensor (NCHW float, value =
// tensor * scale + bias in sRGB), over a soft face ellipse in template space:
// global per-channel mean / deviation and an 8 x 8 grid of mean luma, all
// display-linear. Run on the target crop (before the network) and on the
// swapped crop (after it); the post pass transfers the target's light onto
// the swap from the difference - so the swapped face takes the scene's
// time-of-day colour and its directional shading.
//
// sMode 0: one 64-thread group per grid cell writes that cell's partial sums.
// sMode 1: one group of 64 threads folds the cells into the final block.
#include "BeautySwapCommon.hlsli"

cbuffer Params : register(b0) {
    uint sSize; uint sMode; uint sBlock; uint sHdr;
    float sScale0; float sScale1; float sScale2; float sBias0;
    float sBias1; float sBias2; float2 sEllipseC;
    float2 sEllipseR; float sPad0; float sPad1;
};

// All engine buffers stay in the UAV state (ONNX Runtime needs its tensors there).
RWByteAddressBuffer Tensor : register(u0);
RWByteAddressBuffer State : register(u1);

groupshared float gSums[64][8];

float3 Fetch(uint x, uint y) {
    const uint plane = sSize * sSize, index = y * sSize + x;
    const float3 v = float3(asfloat(Tensor.Load((0 * plane + index) * 4)), asfloat(Tensor.Load((1 * plane + index) * 4)),
                            asfloat(Tensor.Load((2 * plane + index) * 4)));
    return SwapFromCrop(v * float3(sScale0, sScale1, sScale2) + float3(sBias0, sBias1, sBias2), sHdr != 0u);
}

[numthreads(8, 8, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID, uint flat : SV_GroupIndex) {
    float sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (sMode == 0) {
        // Cell (group.x, group.y) covers sSize / 8 pixels per axis; each thread a sub-block.
        const uint cell = sSize / 8u, sub = max(cell / 8u, 1u);
        const uint2 origin = group.xy * cell + local.xy * sub;
        for (uint y = 0; y < sub; ++y)
            for (uint x = 0; x < sub; ++x) {
                const uint2 p = origin + uint2(x, y);
                if (any(p >= sSize) || (local.x * sub + x) >= cell || (local.y * sub + y) >= cell) continue;
                const float2 uv = (float2(p) + 0.5) / float(sSize);
                const float r = length((uv - sEllipseC) / sEllipseR);
                const float w = 1.0 - smoothstep(0.8, 1.0, r);
                if (w <= 0.0) continue;
                const float3 c = Fetch(p.x, p.y);
                sums[0] += w;
                sums[1] += w * c.r; sums[2] += w * c.g; sums[3] += w * c.b;
                sums[4] += w * c.r * c.r; sums[5] += w * c.g * c.g; sums[6] += w * c.b * c.b;
                sums[7] += w * SwapLuma(c);
            }
    } else {
        const uint cellBase = sBlock + kStatCells + flat * 8u;
        [unroll] for (uint k = 0; k < 8; ++k) sums[k] = SwapLoadF(State, cellBase + k);
        // Per-cell outputs before the fold.
        SwapStoreF(State, sBlock + kStatGrid + flat, sums[0] > 1e-4 ? sums[7] / sums[0] : 0.0);
        SwapStoreF(State, sBlock + kStatGridWeight + flat, sums[0]);
    }
    [unroll] for (uint a = 0; a < 8; ++a) gSums[flat][a] = sums[a];
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 32; stride > 0; stride >>= 1) {
        if (flat < stride) {
            [unroll] for (uint b = 0; b < 8; ++b) gSums[flat][b] += gSums[flat + stride][b];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (flat != 0) return;
    if (sMode == 0) {
        const uint cellBase = sBlock + kStatCells + (group.y * 8u + group.x) * 8u;
        [unroll] for (uint c = 0; c < 8; ++c) SwapStoreF(State, cellBase + c, gSums[0][c]);
        return;
    }
    const float w = max(gSums[0][0], 1e-6);
    float3 mean = float3(gSums[0][1], gSums[0][2], gSums[0][3]) / w;
    float3 sq = float3(gSums[0][4], gSums[0][5], gSums[0][6]) / w;
    float3 dev = sqrt(max(sq - mean * mean, 0.0));
    SwapStoreF(State, sBlock + kStatMean + 0, mean.r);
    SwapStoreF(State, sBlock + kStatMean + 1, mean.g);
    SwapStoreF(State, sBlock + kStatMean + 2, mean.b);
    SwapStoreF(State, sBlock + kStatStd + 0, dev.r);
    SwapStoreF(State, sBlock + kStatStd + 1, dev.g);
    SwapStoreF(State, sBlock + kStatStd + 2, dev.b);
    SwapStoreF(State, sBlock + kStatWeight, gSums[0][0]);
}
