// Face-swap masks, step 1 (network queue): the swap network's own input tensor
// (NCHW, (srgb - mean) / std, the target crop in the swap template) -> the
// occluder and face-parser inputs, in FaceFusion's contract:
//   mode 0: XSeg, 256 x 256 NHWC, BGR, [0, 1]
//   mode 1: BiSeNet, 512 x 512 NCHW, RGB, (v - ImageNet mean) / ImageNet std
// Both are bilinear resamples of the same crop, so every mask lands in the
// swap template space the paste already uses.
cbuffer Params : register(b0) {
    uint pSwapSize; uint pMode; uint pOutSize; uint pPad0;
    float pMean0; float pMean1; float pMean2; float pPad1;
    float pStd0; float pStd1; float pStd2; float pPad2;
};

RWByteAddressBuffer SwapInput : register(u0);
RWByteAddressBuffer Dest : register(u1);

float3 Crop(int2 p) {
    p = clamp(p, 0, int(pSwapSize) - 1);
    const uint plane = pSwapSize * pSwapSize, index = uint(p.y) * pSwapSize + uint(p.x);
    const float3 v = float3(asfloat(SwapInput.Load((0 * plane + index) * 4)), asfloat(SwapInput.Load((1 * plane + index) * 4)),
                            asfloat(SwapInput.Load((2 * plane + index) * 4)));
    return saturate(v * float3(pStd0, pStd1, pStd2) + float3(pMean0, pMean1, pMean2));
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= pOutSize || id.y >= pOutSize) return;
    const float2 q = (float2(id.xy) + 0.5) / float(pOutSize) * float(pSwapSize) - 0.5;
    const int2 q0 = int2(floor(q));
    const float2 t = q - float2(q0);
    const float3 rgb = lerp(lerp(Crop(q0), Crop(q0 + int2(1, 0)), t.x), lerp(Crop(q0 + int2(0, 1)), Crop(q0 + int2(1, 1)), t.x), t.y);
    const uint index = id.y * pOutSize + id.x;
    if (pMode == 0u) {
        Dest.Store3(index * 12, asuint(float3(rgb.b, rgb.g, rgb.r)));
    } else {
        const float3 v = (rgb - float3(0.485, 0.456, 0.406)) / float3(0.229, 0.224, 0.225);
        const uint plane = pOutSize * pOutSize;
        Dest.Store((0 * plane + index) * 4, asuint(v.r));
        Dest.Store((1 * plane + index) * 4, asuint(v.g));
        Dest.Store((2 * plane + index) * 4, asuint(v.b));
    }
}
