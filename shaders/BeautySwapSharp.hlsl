// Face-swap identity request, step 3 (one group per row): how sharp each
// recognizer crop is, so a motion-blurred face (which scores low for anyone,
// the target included) is not taken as evidence against its track. Measured on
// the crop the recognizer sees: gray = 0.299 R + 0.587 G + 0.114 B with R, G, B
// back in [0, 1] (the crop stores (v * 255 - 127.5) / 128), the 4-neighbour
// Laplacian over the central 80 x 80 pixels (rows and columns 16..95), and the
// sharpness is its variance x 1000 - the definition the decision's thresholds
// were calibrated with (motion-blurred faces about 0.1-0.7, sharp ones 2-40).
// Written into the row's meta (BeautySwapSelect.hlsl layout, dword 3).

cbuffer Params : register(b0) {
    uint hRows; uint hPad0; uint hPad1; uint hPad2;
};

RWByteAddressBuffer Tensor : register(u0);   // rows of 3 x 112 x 112 floats (BeautySwapEmbed.hlsl)
RWByteAddressBuffer Meta : register(u1);

static const uint kSide = 112, kFirst = 16, kSpan = 80, kGroup = 256;
static const uint kRowBytes = 64;

groupshared float gSum[kGroup];
groupshared float gSquares[kGroup];

float Gray(uint base, uint x, uint y) {
    const uint plane = kSide * kSide, index = y * kSide + x;
    const float3 v = float3(asfloat(Tensor.Load(base + (0 * plane + index) * 4)), asfloat(Tensor.Load(base + (1 * plane + index) * 4)),
                            asfloat(Tensor.Load(base + (2 * plane + index) * 4)));
    const float3 rgb = (v * 128.0 + 127.5) / 255.0;
    return dot(rgb, float3(0.299, 0.587, 0.114));
}

[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    const uint row = group.x;
    if (row >= hRows) return;                       // uniform across the group
    const bool used = Meta.Load(row * kRowBytes) != 0u;
    const uint base = row * 3u * kSide * kSide * 4u;
    float sum = 0.0, squares = 0.0;
    if (used) {
        for (uint i = t; i < kSpan * kSpan; i += kGroup) {
            const uint x = kFirst + i % kSpan, y = kFirst + i / kSpan;
            const float lap = Gray(base, x, y - 1) + Gray(base, x, y + 1) + Gray(base, x - 1, y) + Gray(base, x + 1, y) - 4.0 * Gray(base, x, y);
            sum += lap;
            squares += lap * lap;
        }
    }
    gSum[t] = sum;
    gSquares[t] = squares;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = kGroup / 2; stride > 0; stride >>= 1) {
        if (t < stride) { gSum[t] += gSum[t + stride]; gSquares[t] += gSquares[t + stride]; }
        GroupMemoryBarrierWithGroupSync();
    }
    if (t == 0) {
        const float count = float(kSpan * kSpan);
        const float mean = gSum[0] / count;
        const float variance = max(gSquares[0] / count - mean * mean, 0.0);
        Meta.Store(row * kRowBytes + 12u, asuint(used ? variance * 1000.0 : 0.0));
    }
}
