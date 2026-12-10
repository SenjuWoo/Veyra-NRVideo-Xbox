#include "veyra/beauty/FaceSwapEngine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>

#include "veyra/Log.h"
#include "veyra/RuntimePaths.h"
#include "veyra/beauty/FaceSwapGate.h"
#include "veyra/beauty/OrtRuntime.h"

namespace veyra::beauty {
using Microsoft::WRL::ComPtr;

namespace {
using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }

float envFloat(const char* name, float fallback, float lo, float hi) {
    const auto v = faceSwapEnv(name);
    if (v.empty()) return fallback;
    char* end = nullptr;
    const float f = std::strtof(v.c_str(), &end);
    return end != v.c_str() && std::isfinite(f) ? std::clamp(f, lo, hi) : fallback;
}

uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

ComPtr<ID3D12Resource> makeBuffer(ID3D12Device* device, uint64_t bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_STATES state,
                                  bool uav) {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = heap;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = std::max<uint64_t>(bytes, 256);
    rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1; rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
    ComPtr<ID3D12Resource> r;
    if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&r)))) return nullptr;
    return r;
}

void rawUav(ID3D12Device* device, ID3D12Resource* buffer, D3D12_CPU_DESCRIPTOR_HANDLE handle) {
    D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
    u.Format = DXGI_FORMAT_R32_TYPELESS;
    u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    u.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    u.Buffer.NumElements = buffer ? UINT(buffer->GetDesc().Width / 4) : 1;
    if (!buffer) {
        // Null raw views still need a valid description.
        u.Buffer.NumElements = 1;
    }
    device->CreateUnorderedAccessView(buffer, nullptr, &u, handle);
}

// A pass sharing `shape`'s root signature and pipeline with its own heap.
bool clonePass(ID3D12Device* device, const pipeline::ComputePass& shape, UINT slots, pipeline::ComputePass& out) {
    out = shape;
    out.heap.Reset();
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = slots;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    return SUCCEEDED(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&out.heap)));
}

D3D12_CPU_DESCRIPTOR_HANDLE cpuAt(const pipeline::ComputePass& p, UINT slot) {
    return {p.heap->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T(slot) * p.increment};
}
uint64_t gpuAt(const pipeline::ComputePass& p, UINT slot) {
    return p.heap->GetGPUDescriptorHandleForHeapStart().ptr + uint64_t(slot) * p.increment;
}

std::array<float, 10> templateUv(SwapTemplate alignment) {
    const auto t = faceSwapTemplatePoints(alignment, 1.0f);
    std::array<float, 10> out{};
    for (size_t i = 0; i < 5; ++i) { out[i * 2] = t[i][0]; out[i * 2 + 1] = t[i][1]; }
    return out;
}

// The stats ellipse (centre, radii in uv) from a template: eyes to mouth.
std::array<float, 4> statsEllipse(SwapTemplate alignment) {
    const auto t = faceSwapTemplatePoints(alignment, 1.0f);
    const float eyeY = (t[0][1] + t[1][1]) * 0.5f, mouthY = (t[3][1] + t[4][1]) * 0.5f;
    const float eyeDist = t[1][0] - t[0][0];
    return {(t[0][0] + t[1][0]) * 0.5f, (eyeY + mouthY) * 0.5f, eyeDist * 1.05f, (mouthY - eyeY) * 1.15f};
}
#if VEYRA_BEAUTY_HAS_ORT
// Largest accepted mean |DirectML - CPU| output difference, in [0, 1] colour
// units (fp16 accumulation differences stay well below 0.01).
constexpr double kSelfCheckTolerance = 0.03;

// One Run on CPU tensors (target NCHW float, source embedding or frame);
// `output` receives the first output.
bool runSwapOnce(OrtSession* session, const SwapModelContract& contract, std::vector<float> target, std::vector<float> source,
                 std::vector<float>& output, std::string& error) {
    const auto& rt = ort::runtime();
    OrtMemoryInfo* mem = nullptr;
    OrtValue* values[2] = {};
    OrtValue* outputs[2] = {};
    const int64_t targetShape[4] = {1, 3, int64_t(contract.size), int64_t(contract.size)};
    const int64_t embShape[2] = {1, 512};
    const int64_t frameShape[4] = {1, 3, 256, 256};
    const bool frame = contract.conditioning == SwapConditioning::SourceFrame;
    const char* inNames[] = {"target", "source"};
    const char* outNames[] = {"output", "mask"};
    bool ok = ort::check(rt.api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem), "cpu memory", &error) &&
              ort::check(rt.api->CreateTensorWithDataAsOrtValue(mem, target.data(), target.size() * 4, targetShape, 4,
                                                                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &values[0]), "target", &error) &&
              ort::check(rt.api->CreateTensorWithDataAsOrtValue(mem, source.data(), source.size() * 4, frame ? frameShape : embShape,
                                                                frame ? 4 : 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &values[1]), "source", &error) &&
              ort::check(rt.api->Run(session, nullptr, inNames, values, 2, outNames, contract.hasMask ? 2 : 1, outputs), "run", &error);
    if (ok) {
        float* data = nullptr;
        ok = ort::check(rt.api->GetTensorMutableData(outputs[0], reinterpret_cast<void**>(&data)), "output data", &error) && data;
        if (ok) output.assign(data, data + target.size());
    }
    for (auto* v : outputs) if (v) rt.api->ReleaseValue(v);
    for (auto* v : values) if (v) rt.api->ReleaseValue(v);
    if (mem) rt.api->ReleaseMemoryInfo(mem);
    return ok;
}

// The same Run the render thread does - D3D12 buffers bound through IoBinding,
// executed on the graph queue - on private buffers from the worker thread, with
// the output read back once. This is the path the self-check must cover: a
// fused DirectML graph has been seen to compute correctly from CPU tensors yet
// garble its output when the tensors are bound GPU buffers (HyperSwap, ORT 1.24).
// One-time at model load on a synthetic probe; never per frame.
bool runSwapBound(ID3D12Device* device, ID3D12CommandQueue* queue, OrtSession* session, const SwapModelContract& contract,
                  const std::vector<float>& target, const std::vector<float>& source, std::vector<float>& output, std::string& error) {
    const auto& rt = ort::runtime();
    const uint64_t targetBytes = target.size() * 4, sourceBytes = source.size() * 4;
    const uint64_t maskBytes = uint64_t(contract.size) * contract.size * 4;
    auto in = makeBuffer(device, targetBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    auto src = makeBuffer(device, sourceBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    auto out = makeBuffer(device, targetBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    auto mask = makeBuffer(device, maskBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    auto upload = makeBuffer(device, targetBytes + sourceBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
    auto readback = makeBuffer(device, targetBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    const auto type = queue->GetDesc().Type;
    if (!in || !src || !out || !mask || !upload || !readback || FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))) ||
        FAILED(device->CreateCommandAllocator(type, IID_PPV_ARGS(&allocator))) ||
        FAILED(device->CreateCommandList(0, type, allocator.Get(), nullptr, IID_PPV_ARGS(&list)))) {
        error = "self-check resources";
        return false;
    }
    uint64_t fenceValue = 0;
    HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    const auto waitQueue = [&] {
        if (FAILED(queue->Signal(fence.Get(), ++fenceValue))) return false;
        if (fence->GetCompletedValue() < fenceValue) {
            fence->SetEventOnCompletion(fenceValue, event);
            if (WaitForSingleObject(event, 10000) != WAIT_OBJECT_0) return false;
        }
        return true;
    };
    void* mapped = nullptr;
    D3D12_RANGE none{0, 0};
    bool ok = event && SUCCEEDED(upload->Map(0, &none, &mapped)) && mapped;
    if (ok) {
        std::memcpy(mapped, target.data(), size_t(targetBytes));
        std::memcpy(static_cast<uint8_t*>(mapped) + targetBytes, source.data(), size_t(sourceBytes));
        upload->Unmap(0, nullptr);
        list->CopyBufferRegion(in.Get(), 0, upload.Get(), 0, targetBytes);
        list->CopyBufferRegion(src.Get(), 0, upload.Get(), targetBytes, sourceBytes);
        D3D12_RESOURCE_BARRIER b[4]{};
        ID3D12Resource* all[4] = {in.Get(), src.Get(), out.Get(), mask.Get()};
        for (int i = 0; i < 4; ++i) {
            b[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b[i].Transition = {all[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, i < 2 ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COMMON,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
        }
        list->ResourceBarrier(4, b);
        ok = SUCCEEDED(list->Close());
        ID3D12CommandList* lists[] = {list.Get()};
        if (ok) queue->ExecuteCommandLists(1, lists);
        ok = ok && waitQueue();
    }
    OrtMemoryInfo* memory = nullptr;
    OrtIoBinding* binding = nullptr;
    void* allocations[4] = {};
    OrtValue* values[4] = {};
    const int64_t s = contract.size;
    const int64_t image[4] = {1, 3, s, s}, maskShape[4] = {1, 1, s, s}, emb[2] = {1, 512}, frame[4] = {1, 3, 256, 256};
    const bool sourceFrame = contract.conditioning == SwapConditioning::SourceFrame;
    const auto bind = [&](int i, ID3D12Resource* r, const int64_t* shape, size_t dims, uint64_t bytes) {
        return ort::check(rt.dml->CreateGPUAllocationFromD3DResource(r, &allocations[i]), "GPU allocation", &error) &&
               ort::check(rt.api->CreateTensorWithDataAsOrtValue(memory, allocations[i], size_t(bytes), shape, dims,
                                                                 ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &values[i]), "tensor", &error);
    };
    ok = ok && ort::check(rt.api->CreateMemoryInfo("DML", OrtDeviceAllocator, 0, OrtMemTypeDefault, &memory), "memory info", &error) &&
         bind(0, in.Get(), image, 4, targetBytes) && bind(1, src.Get(), sourceFrame ? frame : emb, sourceFrame ? 4 : 2, sourceBytes) &&
         bind(2, out.Get(), image, 4, targetBytes) && (!contract.hasMask || bind(3, mask.Get(), maskShape, 4, maskBytes)) &&
         ort::check(rt.api->CreateIoBinding(session, &binding), "IoBinding", &error) &&
         ort::check(rt.api->BindInput(binding, "target", values[0]), "bind target", &error) &&
         ort::check(rt.api->BindInput(binding, "source", values[1]), "bind source", &error) &&
         ort::check(rt.api->BindOutput(binding, "output", values[2]), "bind output", &error) &&
         (!contract.hasMask || ort::check(rt.api->BindOutput(binding, "mask", values[3]), "bind mask", &error)) &&
         ort::check(rt.api->RunWithBinding(session, nullptr, binding), "bound run", &error) && waitQueue();
    // The render thread reuses one binding for every frame: so does the check.
    for (int repeat = 1; ok && repeat < 4; ++repeat)
        ok = ort::check(rt.api->RunWithBinding(session, nullptr, binding), "bound run", &error) && waitQueue();
    if (ok) {
        ok = SUCCEEDED(allocator->Reset()) && SUCCEEDED(list->Reset(allocator.Get(), nullptr));
        if (ok) {
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition = {out.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE};
            list->ResourceBarrier(1, &b);
            list->CopyBufferRegion(readback.Get(), 0, out.Get(), 0, targetBytes);
            ok = SUCCEEDED(list->Close());
            ID3D12CommandList* lists[] = {list.Get()};
            if (ok) queue->ExecuteCommandLists(1, lists);
            ok = ok && waitQueue();
        }
        float* data = nullptr;
        D3D12_RANGE range{0, SIZE_T(targetBytes)};
        if (ok && SUCCEEDED(readback->Map(0, &range, reinterpret_cast<void**>(&data))) && data) {
            output.assign(data, data + target.size());
            readback->Unmap(0, &none);
        } else {
            ok = false;
            if (error.empty()) error = "self-check readback";
        }
    }
    if (binding) rt.api->ReleaseIoBinding(binding);
    for (auto* v : values) if (v) rt.api->ReleaseValue(v);
    for (auto* a : allocations) if (a) rt.dml->FreeGPUAllocation(a);
    if (memory) rt.api->ReleaseMemoryInfo(memory);
    if (event) CloseHandle(event);
    return ok;
}

// Mean absolute difference of two network outputs in display units (clamped
// sRGB [0, 1]); 1 when the sizes differ or a value is not finite.
double swapOutputDifference(const SwapModelContract& contract, const std::vector<float>& a, const std::vector<float>& b) {
    if (a.empty() || a.size() != b.size()) return 1.0;
    const size_t plane = a.size() / 3;
    double sum = 0.0;
    for (size_t k = 0; k < a.size(); ++k) {
        if (!std::isfinite(a[k]) || !std::isfinite(b[k])) return 1.0;
        const size_t c = std::min<size_t>(k / plane, 2);
        const float scale = contract.denormalizeOutput ? contract.stddev[c] : 1.0f;
        const float bias = contract.denormalizeOutput ? contract.mean[c] : 0.0f;
        sum += std::fabs(std::clamp(a[k] * scale + bias, 0.0f, 1.0f) - std::clamp(b[k] * scale + bias, 0.0f, 1.0f));
    }
    return sum / double(a.size());
}
#endif
} // namespace

// ---- CPU warps ---------------------------------------------------------------

std::vector<float> faceSwapWarpPoints(const uint8_t* rgba, uint32_t width, uint32_t height, uint32_t stride,
                                      const std::array<std::array<float, 2>, 5>& points,
                                      const std::array<std::array<float, 2>, 5>& dst, uint32_t outSize) {
    std::vector<float> out(size_t(outSize) * outSize * 3, 0.0f);
    std::array<float, 6> fwd{};
    if (!faceSwapFitSimilarity({points.begin(), points.end()}, {dst.begin(), dst.end()}, fwd)) return {};
    const float det = fwd[0] * fwd[3] - fwd[1] * fwd[2];
    if (std::fabs(det) < 1e-12f) return {};
    const float i00 = fwd[3] / det, i01 = -fwd[1] / det, i10 = -fwd[2] / det, i11 = fwd[0] / det;
    const float itx = -(i00 * fwd[4] + i01 * fwd[5]), ity = -(i10 * fwd[4] + i11 * fwd[5]);
    const float footprint = std::max(std::hypot(i00, i10), std::hypot(i01, i11));
    const int taps = footprint > 1.5f ? 2 : 1;
    const auto sample = [&](float x, float y, float rgb[3]) {
        x -= 0.5f; y -= 0.5f;
        const float fx = std::clamp(x, 0.0f, float(width - 1)), fy = std::clamp(y, 0.0f, float(height - 1));
        const int x0 = int(fx), y0 = int(fy);
        const int x1 = std::min(x0 + 1, int(width) - 1), y1 = std::min(y0 + 1, int(height) - 1);
        const float tx = fx - float(x0), ty = fy - float(y0);
        for (int c = 0; c < 3; ++c) {
            const auto at = [&](int xx, int yy) { return float(rgba[size_t(yy) * stride + size_t(xx) * 4 + c]) / 255.0f; };
            rgb[c] = (at(x0, y0) * (1 - tx) + at(x1, y0) * tx) * (1 - ty) + (at(x0, y1) * (1 - tx) + at(x1, y1) * tx) * ty;
        }
    };
    const size_t plane = size_t(outSize) * outSize;
    for (uint32_t y = 0; y < outSize; ++y)
        for (uint32_t x = 0; x < outSize; ++x) {
            float acc[3] = {};
            for (int sy = 0; sy < taps; ++sy)
                for (int sx = 0; sx < taps; ++sx) {
                    const float px = float(x) + (float(sx) + 0.5f) / float(taps), py = float(y) + (float(sy) + 0.5f) / float(taps);
                    float rgb[3];
                    sample(i00 * px + i01 * py + itx, i10 * px + i11 * py + ity, rgb);
                    for (int c = 0; c < 3; ++c) acc[c] += rgb[c];
                }
            const size_t index = size_t(y) * outSize + x;
            for (int c = 0; c < 3; ++c) out[size_t(c) * plane + index] = acc[c] / float(taps * taps);
        }
    return out;
}

std::vector<float> faceSwapWarpToTemplate(const std::vector<uint8_t>& rgba, uint32_t size,
                                          const std::array<float, 10>& landmarksUv, SwapTemplate alignment,
                                          uint32_t outSize) {
    if (rgba.size() < size_t(size) * size * 4) return {};
    std::array<std::array<float, 2>, 5> points{};
    for (size_t i = 0; i < 5; ++i) points[i] = {landmarksUv[i * 2] * float(size), landmarksUv[i * 2 + 1] * float(size)};
    return faceSwapWarpPoints(rgba.data(), size, size, size * 4, points, faceSwapTemplatePoints(alignment, float(outSize)), outSize);
}

namespace {
// ---- occlusion / region masks -------------------------------------------------
// FaceFusion's masker contract, run on the network queue after each swap run:
// XSeg (occluders: hair, glasses, masks, hands) and BiSeNet (face regions:
// skin, brows, eyes, nose, mouth, lips) on the swap's own target crop, min-
// combined, blurred and written per output slot. Optional: without the model
// files the paste keeps its box mask.

#if VEYRA_BEAUTY_HAS_ORT
// One Run, one input and one output, CPU tensors.
bool runSingleCpu(OrtSession* session, const std::string& inName, const std::vector<int64_t>& inShape, std::vector<float> input,
                  const std::string& outName, std::vector<float>& output, std::string& error) {
    const auto& rt = ort::runtime();
    OrtMemoryInfo* mem = nullptr;
    OrtValue* in = nullptr;
    OrtValue* out = nullptr;
    const char* inNames[] = {inName.c_str()};
    const char* outNames[] = {outName.c_str()};
    bool ok = ort::check(rt.api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem), "cpu memory", &error) &&
              ort::check(rt.api->CreateTensorWithDataAsOrtValue(mem, input.data(), input.size() * 4, inShape.data(), inShape.size(),
                                                                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in), "input", &error) &&
              ort::check(rt.api->Run(session, nullptr, inNames, &in, 1, outNames, 1, &out), "run", &error);
    if (ok) {
        float* data = nullptr;
        OrtTensorTypeAndShapeInfo* info = nullptr;
        size_t count = 0;
        ok = ort::check(rt.api->GetTensorMutableData(out, reinterpret_cast<void**>(&data)), "output", &error) && data &&
             ort::check(rt.api->GetTensorTypeAndShape(out, &info), "output shape", &error) &&
             ort::check(rt.api->GetTensorShapeElementCount(info, &count), "output count", &error);
        if (info) rt.api->ReleaseTensorTypeAndShapeInfo(info);
        if (ok) output.assign(data, data + count);
    }
    if (out) rt.api->ReleaseValue(out);
    if (in) rt.api->ReleaseValue(in);
    if (mem) rt.api->ReleaseMemoryInfo(mem);
    return ok;
}

// The same Run through D3D12 buffers bound with IoBinding on the network queue,
// read back once (load-time self-check only; the HyperSwap lesson: a fused
// DirectML graph can be right on CPU tensors and wrong on bound buffers).
bool runSingleBound(ID3D12Device* device, ID3D12CommandQueue* queue, OrtSession* session, const std::string& inName,
                    const std::vector<int64_t>& inShape, const std::vector<float>& input, const std::string& outName,
                    const std::vector<int64_t>& outShape, std::vector<float>& output, std::string& error) {
    const auto& rt = ort::runtime();
    size_t outCount = 1;
    for (auto d : outShape) outCount *= size_t(std::max<int64_t>(d, 1));
    const uint64_t inBytes = input.size() * 4, outBytes = outCount * 4;
    auto in = makeBuffer(device, inBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    auto out = makeBuffer(device, outBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    auto upload = makeBuffer(device, inBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
    auto readback = makeBuffer(device, outBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    const auto type = queue->GetDesc().Type;
    if (!in || !out || !upload || !readback || FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))) ||
        FAILED(device->CreateCommandAllocator(type, IID_PPV_ARGS(&allocator))) ||
        FAILED(device->CreateCommandList(0, type, allocator.Get(), nullptr, IID_PPV_ARGS(&list)))) {
        error = "mask self-check resources";
        return false;
    }
    uint64_t fenceValue = 0;
    HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    const auto waitQueue = [&] {
        if (FAILED(queue->Signal(fence.Get(), ++fenceValue))) return false;
        if (fence->GetCompletedValue() < fenceValue) {
            fence->SetEventOnCompletion(fenceValue, event);
            if (WaitForSingleObject(event, 10000) != WAIT_OBJECT_0) return false;
        }
        return true;
    };
    const auto barrier = [&](ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
        D3D12_RESOURCE_BARRIER x{};
        x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        x.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b};
        list->ResourceBarrier(1, &x);
    };
    void* mapped = nullptr;
    D3D12_RANGE none{0, 0};
    bool ok = event && SUCCEEDED(upload->Map(0, &none, &mapped)) && mapped;
    if (ok) {
        std::memcpy(mapped, input.data(), size_t(inBytes));
        upload->Unmap(0, nullptr);
        list->CopyBufferRegion(in.Get(), 0, upload.Get(), 0, inBytes);
        barrier(in.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        barrier(out.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        ok = SUCCEEDED(list->Close());
        ID3D12CommandList* lists[] = {list.Get()};
        if (ok) queue->ExecuteCommandLists(1, lists);
        ok = ok && waitQueue();
    }
    OrtMemoryInfo* memory = nullptr;
    OrtIoBinding* binding = nullptr;
    void* allocations[2] = {};
    OrtValue* values[2] = {};
    const auto bind = [&](int i, ID3D12Resource* r, const std::vector<int64_t>& shape, uint64_t bytes) {
        return ort::check(rt.dml->CreateGPUAllocationFromD3DResource(r, &allocations[i]), "GPU allocation", &error) &&
               ort::check(rt.api->CreateTensorWithDataAsOrtValue(memory, allocations[i], size_t(bytes), shape.data(), shape.size(),
                                                                 ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &values[i]), "tensor", &error);
    };
    ok = ok && ort::check(rt.api->CreateMemoryInfo("DML", OrtDeviceAllocator, 0, OrtMemTypeDefault, &memory), "memory info", &error) &&
         bind(0, in.Get(), inShape, inBytes) && bind(1, out.Get(), outShape, outBytes) &&
         ort::check(rt.api->CreateIoBinding(session, &binding), "IoBinding", &error) &&
         ort::check(rt.api->BindInput(binding, inName.c_str(), values[0]), "bind input", &error) &&
         ort::check(rt.api->BindOutput(binding, outName.c_str(), values[1]), "bind output", &error);
    for (int repeat = 0; ok && repeat < 3; ++repeat)
        ok = ort::check(rt.api->RunWithBinding(session, nullptr, binding), "bound run", &error) && waitQueue();
    if (ok) {
        ok = SUCCEEDED(allocator->Reset()) && SUCCEEDED(list->Reset(allocator.Get(), nullptr));
        if (ok) {
            barrier(out.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            list->CopyBufferRegion(readback.Get(), 0, out.Get(), 0, outBytes);
            ok = SUCCEEDED(list->Close());
            ID3D12CommandList* lists[] = {list.Get()};
            if (ok) queue->ExecuteCommandLists(1, lists);
            ok = ok && waitQueue();
        }
        float* data = nullptr;
        D3D12_RANGE range{0, SIZE_T(outBytes)};
        if (ok && SUCCEEDED(readback->Map(0, &range, reinterpret_cast<void**>(&data))) && data) {
            output.assign(data, data + outCount);
            readback->Unmap(0, &none);
        } else {
            ok = false;
        }
    }
    if (binding) rt.api->ReleaseIoBinding(binding);
    for (auto* v : values) if (v) rt.api->ReleaseValue(v);
    for (auto* a : allocations) if (a) rt.dml->FreeGPUAllocation(a);
    if (memory) rt.api->ReleaseMemoryInfo(memory);
    if (event) CloseHandle(event);
    return ok;
}
#endif

} // namespace

// Mask models prepared on the load worker (sessions on the network queue).
struct FaceSwapEngine::MaskModels {
    struct Model {
        std::string label, inName, outName;
        std::vector<int64_t> inShape, outShape;
#if VEYRA_BEAUTY_HAS_ORT
        OrtSession* session = nullptr;
#endif
        bool ready() const {
#if VEYRA_BEAUTY_HAS_ORT
            return session != nullptr;
#else
            return false;
#endif
        }
    };
    Model occluder, parser;
    uint32_t parserClasses = 19, parserSize = 512;
    std::string notes;
    ~MaskModels() {
#if VEYRA_BEAUTY_HAS_ORT
        const auto& rt = ort::runtime();
        if (!rt.api) return;
        if (occluder.session) rt.api->ReleaseSession(occluder.session);
        if (parser.session) rt.api->ReleaseSession(parser.session);
#endif
    }
};

namespace {
#if VEYRA_BEAUTY_HAS_ORT
// Loads one mask model on DirectML (batch pinned to 1, float32 IO checked)
// and compares it with the CPU on the probes; a mismatch retries without graph
// fusion, then gives the model up (the paste works without it).
bool loadMaskModel(IDMLDevice* dml, ID3D12Device* device, ID3D12CommandQueue* queue, const std::filesystem::path& path,
                   const std::vector<std::vector<float>>& probes, bool parser, bool selfCheck, FaceSwapEngine::MaskModels::Model& model,
                   std::string& notes, std::vector<float>* firstReference = nullptr) {
    const auto& rt = ort::runtime();
    std::string error;
    model.label = runtime::pathUtf8(path.filename());
    OrtSession* cpu = ort::createCpuSession(path, 0, error);
    if (!cpu) { notes += std::format(", {} unusable ({})", model.label, error); return false; }
    const auto ins = ort::sessionShapes(cpu, true, error);
    const auto outs = ort::sessionShapes(cpu, false, error);
    const int64_t side = parser ? 512 : 256;
    std::vector<std::pair<std::string, int64_t>> pins;
    bool shapeOk = ins.size() == 1 && !outs.empty() && ins[0].dims.size() == 4 && ins[0].type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
                   outs[0].type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    if (shapeOk) {
        model.inName = ins[0].name;
        model.outName = outs[0].name;
        // Expected: parser NCHW [1, 3, 512, 512]; occluder NHWC [1, 256, 256, 3].
        const int64_t want[4] = {1, parser ? 3 : side, side, parser ? side : 3};
        for (size_t d = 0; d < 4; ++d) {
            if (ins[0].dims[d] < 0 && d < ins[0].symbolic.size() && !ins[0].symbolic[d].empty()) pins.emplace_back(ins[0].symbolic[d], want[d]);
            else if (ins[0].dims[d] >= 0 && ins[0].dims[d] != want[d]) shapeOk = false;
        }
        model.inShape.assign(want, want + 4);
    }
    if (!shapeOk) {
        notes += std::format(", {} has an unexpected input ({})", model.label, ort::formatShapes(ins));
        rt.api->ReleaseSession(cpu);
        return false;
    }
    std::vector<std::vector<float>> reference;
    std::vector<int64_t> outShape;
    for (const auto& probe : probes) {
        std::vector<float> out;
        if (!runSingleCpu(cpu, model.inName, model.inShape, probe, model.outName, out, error)) break;
        reference.push_back(std::move(out));
    }
    rt.api->ReleaseSession(cpu);
    if (reference.size() != probes.size() || reference.empty()) { notes += std::format(", {} CPU run failed ({})", model.label, error); return false; }
    if (firstReference) *firstReference = reference[0];
    const size_t outCount = reference[0].size();
    if (parser) {
        model.outShape = {1, int64_t(outCount / size_t(side * side)), side, side};
        if (outCount % size_t(side * side) != 0 || model.outShape[1] < 14) { notes += std::format(", {} output size {} unexpected", model.label, outCount); return false; }
    } else {
        model.outShape = {1, side, side, 1};
        if (outCount != size_t(side * side)) { notes += std::format(", {} output size {} unexpected", model.label, outCount); return false; }
    }
    using Config = std::vector<std::pair<const char*, const char*>>;
    const Config configs[] = {{}, {{"ep.dml.disable_graph_fusion", "1"}}};
    for (const auto& config : configs) {
        OrtSessionOptions* options = nullptr;
        bool made = ort::check(rt.api->CreateSessionOptions(&options), "options", &error) &&
                    ort::check(rt.api->DisableMemPattern(options), "mem pattern", &error) &&
                    ort::check(rt.api->SetSessionExecutionMode(options, ORT_SEQUENTIAL), "mode", &error) &&
                    ort::check(rt.api->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_ALL), "optimization", &error);
        for (const auto& [name, value] : pins) made = made && ort::check(rt.api->AddFreeDimensionOverrideByName(options, name.c_str(), value), "pin", &error);
        for (const auto& [k, v] : config) made = made && ort::check(rt.api->AddSessionConfigEntry(options, k, v), "config", &error);
        made = made && ort::check(rt.dml->SessionOptionsAppendExecutionProvider_DML1(options, dml, queue), "DML EP", &error) &&
               ort::check(rt.api->CreateSession(rt.env, path.c_str(), options, &model.session), "CreateSession", &error);
        if (options) rt.api->ReleaseSessionOptions(options);
        if (!made) { if (model.session) { rt.api->ReleaseSession(model.session); model.session = nullptr; } continue; }
        // Bound DirectML vs CPU on every probe: occluder mean |diff|, parser
        // argmax agreement.
        double worst = 0.0;
        for (size_t p = 0; p < probes.size() && worst < 1.0; ++p) {
            std::vector<float> gpu;
            if (!runSingleBound(device, queue, model.session, model.inName, model.inShape, probes[p], model.outName, model.outShape, gpu, error) ||
                gpu.size() != reference[p].size()) { worst = 1.0; break; }
            if (!selfCheck) break;
            if (parser) {
                const size_t plane = size_t(side * side), classes = gpu.size() / plane;
                size_t disagree = 0;
                for (size_t i = 0; i < plane; ++i) {
                    size_t a = 0, b = 0;
                    for (size_t c = 1; c < classes; ++c) {
                        if (gpu[c * plane + i] > gpu[a * plane + i]) a = c;
                        if (reference[p][c * plane + i] > reference[p][b * plane + i]) b = c;
                    }
                    disagree += a != b;
                }
                worst = std::max(worst, double(disagree) / double(plane));
            } else {
                double sum = 0.0;
                for (size_t i = 0; i < gpu.size(); ++i)
                    sum += std::isfinite(gpu[i]) ? std::fabs(std::clamp(gpu[i], 0.0f, 1.0f) - std::clamp(reference[p][i], 0.0f, 1.0f)) : 1.0;
                worst = std::max(worst, sum / double(gpu.size()));
            }
        }
        log::info("beauty-swap", std::format("{}: DirectML vs CPU {} {:.4f}{}", model.label, parser ? "label disagreement" : "mean difference", worst,
                                             config.empty() ? "" : " (graph fusion off)"));
        if (worst <= 0.02) {
            notes += std::format(", {}{}", model.label, config.empty() ? "" : " (fusion off)");
            return true;
        }
        rt.api->ReleaseSession(model.session);
        model.session = nullptr;
    }
    notes += std::format(", {} rejected (DirectML mismatch or load failure: {})", model.label, error);
    return false;
}
#endif
} // namespace

// Recognizer for the gate on DirectML (prepared on the load worker, run on the
// network queue). Batch pinned to kIdentityBatch when the model's batch is
// symbolic, else 1.
struct FaceSwapEngine::IdentityModel {
    std::string label, inName, outName;
    uint32_t batch = 1;
#if VEYRA_BEAUTY_HAS_ORT
    OrtSession* session = nullptr;
#endif
    bool ready() const {
#if VEYRA_BEAUTY_HAS_ORT
        return session != nullptr;
#else
        return false;
#endif
    }
    ~IdentityModel() {
#if VEYRA_BEAUTY_HAS_ORT
        const auto& rt = ort::runtime();
        if (rt.api && session) rt.api->ReleaseSession(session);
#endif
    }
};

namespace {
#if VEYRA_BEAUTY_HAS_ORT
// `probes`: 112 x 112 NCHW crops in the gate's normalisation. The DirectML
// embeddings must match the CPU ones (cosine >= 0.999 per crop); a mismatch
// retries without graph fusion, then leaves the gate on its CPU scorer.
bool loadIdentityModel(IDMLDevice* dml, ID3D12Device* device, ID3D12CommandQueue* queue, const std::filesystem::path& path,
                       const std::vector<std::vector<float>>& probes, bool selfCheck, FaceSwapEngine::IdentityModel& model, std::string& notes) {
    const auto& rt = ort::runtime();
    std::string error;
    model.label = runtime::pathUtf8(path.filename());
    if (probes.empty()) { notes += ", identity scorer: no probe crops"; return false; }
    OrtSession* cpu = ort::createCpuSession(path, 0, error);
    if (!cpu) { notes += std::format(", identity scorer: {} unusable ({})", model.label, error); return false; }
    const auto ins = ort::sessionShapes(cpu, true, error);
    const auto outs = ort::sessionShapes(cpu, false, error);
    std::vector<std::pair<std::string, int64_t>> pins;
    bool shapeOk = ins.size() == 1 && !outs.empty() && ins[0].dims.size() == 4 && ins[0].type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
                   outs[0].type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && (ins[0].dims[1] == 3 || ins[0].dims[1] < 0) &&
                   (ins[0].dims[2] == 112 || ins[0].dims[2] < 0) && (ins[0].dims[3] == 112 || ins[0].dims[3] < 0);
    if (shapeOk) {
        model.inName = ins[0].name;
        model.outName = outs[0].name;
        const int64_t want[4] = {int64_t(FaceSwapEngine::kIdentityBatch), 3, 112, 112};
        model.batch = 1;
        for (size_t d = 0; d < 4; ++d) {
            if (ins[0].dims[d] >= 0) continue;
            if (d < ins[0].symbolic.size() && !ins[0].symbolic[d].empty()) {
                pins.emplace_back(ins[0].symbolic[d], want[d]);
                if (d == 0) model.batch = FaceSwapEngine::kIdentityBatch;
            } else if (d != 0) {
                shapeOk = false;   // an unnamed spatial dimension cannot be pinned
            }
        }
        if (ins[0].dims[0] > 1) shapeOk = false;
    }
    if (!shapeOk) {
        notes += std::format(", identity scorer: {} has an unexpected input ({})", model.label, ort::formatShapes(ins));
        rt.api->ReleaseSession(cpu);
        return false;
    }
    const size_t crop = size_t(3) * 112 * 112;
    // Probe batches of model.batch crops (repeating the probes to fill).
    std::vector<std::vector<float>> batches;
    for (size_t first = 0; first < probes.size() && batches.size() < 2; first += model.batch) {
        std::vector<float> b(crop * model.batch);
        for (uint32_t r = 0; r < model.batch; ++r)
            std::copy(probes[(first + r) % probes.size()].begin(), probes[(first + r) % probes.size()].end(), b.begin() + r * crop);
        batches.push_back(std::move(b));
    }
    const std::vector<int64_t> inShape = {int64_t(model.batch), 3, 112, 112};
    std::vector<std::vector<float>> reference;
    for (const auto& b : batches) {
        std::vector<float> out;
        if (!runSingleCpu(cpu, model.inName, inShape, b, model.outName, out, error) || out.size() != size_t(512) * model.batch) break;
        reference.push_back(std::move(out));
    }
    rt.api->ReleaseSession(cpu);
    if (reference.size() != batches.size() || reference.empty()) {
        notes += std::format(", identity scorer: {} CPU run failed ({})", model.label, error);
        return false;
    }
    const std::vector<int64_t> outShape = {int64_t(model.batch), 512};
    using Config = std::vector<std::pair<const char*, const char*>>;
    const Config configs[] = {{}, {{"ep.dml.disable_graph_fusion", "1"}}};
    for (const auto& config : configs) {
        OrtSessionOptions* options = nullptr;
        bool made = ort::check(rt.api->CreateSessionOptions(&options), "options", &error) &&
                    ort::check(rt.api->DisableMemPattern(options), "mem pattern", &error) &&
                    ort::check(rt.api->SetSessionExecutionMode(options, ORT_SEQUENTIAL), "mode", &error) &&
                    ort::check(rt.api->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_ALL), "optimization", &error);
        for (const auto& [name, value] : pins) made = made && ort::check(rt.api->AddFreeDimensionOverrideByName(options, name.c_str(), value), "pin", &error);
        for (const auto& [k, v] : config) made = made && ort::check(rt.api->AddSessionConfigEntry(options, k, v), "config", &error);
        made = made && ort::check(rt.dml->SessionOptionsAppendExecutionProvider_DML1(options, dml, queue), "DML EP", &error) &&
               ort::check(rt.api->CreateSession(rt.env, path.c_str(), options, &model.session), "CreateSession", &error);
        if (options) rt.api->ReleaseSessionOptions(options);
        if (!made) { if (model.session) { rt.api->ReleaseSession(model.session); model.session = nullptr; } continue; }
        double worst = 1.0;
        for (size_t p = 0; p < batches.size(); ++p) {
            std::vector<float> gpu;
            if (!runSingleBound(device, queue, model.session, model.inName, inShape, batches[p], model.outName, outShape, gpu, error) ||
                gpu.size() != reference[p].size()) { worst = -1.0; break; }
            if (!selfCheck) continue;
            for (uint32_t r = 0; r < model.batch; ++r) {
                const float* a = gpu.data() + r * 512;
                const float* b = reference[p].data() + r * 512;
                double ab = 0, aa = 0, bb = 0;
                for (int i = 0; i < 512; ++i) {
                    if (!std::isfinite(a[i])) { aa = 0; break; }
                    ab += double(a[i]) * b[i]; aa += double(a[i]) * a[i]; bb += double(b[i]) * b[i];
                }
                worst = std::min(worst, aa > 0 && bb > 0 ? ab / std::sqrt(aa * bb) : -1.0);
            }
        }
        log::info("beauty-swap", std::format("identity scorer {}: DirectML vs CPU cosine {:.5f} (batch {}){}", model.label, worst, model.batch,
                                             config.empty() ? "" : " (graph fusion off)"));
        if (worst >= 0.999) {
            notes += std::format(", identity scorer on the GPU ({}{})", model.label, config.empty() ? "" : ", fusion off");
            return true;
        }
        rt.api->ReleaseSession(model.session);
        model.session = nullptr;
    }
    notes += std::format(", identity scorer: {} rejected on DirectML ({}); CPU scorer kept", model.label, error);
    return false;
}
#endif
} // namespace

// ---- model instance ----------------------------------------------------------

struct FaceSwapEngine::Prepared {
    std::string key;
    const SwapModelContract* contract = nullptr;   // null: fallback (static source face)
    std::filesystem::path modelPath;
    std::vector<float> source;     // the "source" input (512 or 3 x 256 x 256)
    std::vector<float> fallback;   // 3 x 256 x 256 source face, arcface_128 template, [0, 1]
#if VEYRA_BEAUTY_HAS_ORT
    ComPtr<IDMLDevice> dmlDevice;
    OrtSession* session = nullptr;
#endif
    std::shared_ptr<MaskModels> masks;   // occluder / parser (optional)
    std::shared_ptr<IdentityModel> identity;   // gate recognizer on DirectML (optional)
    std::shared_ptr<FaceSwapShapeProfile> donorShape;   // donor outline in the swap template (parser, CPU)
    FaceSwapLayout donorLayout;                         // donor feature layout in the swap template (parser, CPU)
    std::string notes;
    std::string error;
    ~Prepared() {
#if VEYRA_BEAUTY_HAS_ORT
        if (session) ort::runtime().api->ReleaseSession(session);
#endif
    }
};

struct FaceSwapEngine::Instance {
    SwapModelContract contract{};
    bool model = false;            // false: the static source face stands in for the network output
    uint32_t size = kFaceSize;     // network crop side
    std::string label;
#if VEYRA_BEAUTY_HAS_ORT
    ComPtr<IDMLDevice> dmlDevice;
    OrtSession* session = nullptr;
    OrtMemoryInfo* memory = nullptr;
    OrtIoBinding* binding[2] = {};   // one per output buffer
    struct Tensor { ComPtr<ID3D12Resource> buffer; void* allocation = nullptr; OrtValue* value = nullptr; };
    Tensor input, source, output[2], mask[2];
    OrtIoBinding* occBinding = nullptr;
    OrtIoBinding* parserBinding = nullptr;
    Tensor occIn, occOut, parserIn, parserOut;   // mask networks (network queue only)
#else
    struct Tensor { ComPtr<ID3D12Resource> buffer; };
    Tensor input, source, output[2], mask[2];
    Tensor occIn, occOut, parserIn, parserOut;
#endif
    // Occlusion / region masks: prepared and resolved on the network queue by
    // the launch thread, one paste mask per output slot.
    std::shared_ptr<MaskModels> masks;
    bool masksReady = false;
    ComPtr<ID3D12Resource> maskRaw, maskTmp, maskSlot[2];
    pipeline::ComputePass maskPrep, maskResolve;
    ComPtr<ID3D12CommandAllocator> maskAllocators[2][2];
    ComPtr<ID3D12GraphicsCommandList> maskLists[2][2];
    uint64_t maskUse[2] = {};   // done value of the last job that recorded slot o's lists
    // Visible inner-face share per output slot (written by the mask resolve,
    // copied here on the network queue; persistently mapped).
    ComPtr<ID3D12Resource> visReadback;   // per output slot (kVisStride bytes): visibility, then the outline profile
    // Swap state of each launch frame (state dwords 0..15 per output slot, copied
    // on the graph queue when the run starts, into the visibility readback by
    // the mask job). Default heap, COMMON (implicit promotion on both queues).
    ComPtr<ID3D12Resource> stateCopy;
    const float* visMapped = nullptr;
    std::shared_ptr<FaceSwapShapeProfile> donorShape;   // head-shape transfer (null: no parser / no donor outline)
    FaceSwapLayout donorLayout;                         // feature layout transfer (invalid: no parser / features not found)
    float shapeCx = 0.5f, shapeMouthY = 0.7f, shapeEyeY = 0.45f;   // template uv of the centre column, mouth and eye rows
    // Gate recognizer: crops written on the graph queue, embeddings copied to
    // the readback on the network queue (one request at a time).
    std::shared_ptr<IdentityModel> identity;
    bool identityReady = false;
#if VEYRA_BEAUTY_HAS_ORT
    OrtIoBinding* idBinding = nullptr;
#endif
    Tensor idIn, idOut;
    ComPtr<ID3D12Resource> idReadback;   // embeddings, then the request's row descriptions (kIdMetaOffset)
    ComPtr<ID3D12Resource> idMeta;       // row descriptions (BeautySwapSelect.hlsl), UAV between uses
    pipeline::ComputePass embed;   // sets_ x [t0 source, u0 idIn, u1 idMeta]
    pipeline::ComputePass select;  // [t0 tracker faces, t1 tracker keypoints, t2 mesh landmarks, t3 mesh shapes, u0 idMeta]
    pipeline::ComputePass sharp;   // [t0 unused, u0 idIn, u1 idMeta]
    ID3D12Resource* selectFaces = nullptr;       // tracker buffers the select views point at
    ID3D12Resource* selectKeypoints = nullptr;
    bool tracksReady = false;                    // the track request can run
    ComPtr<ID3D12CommandAllocator> idAllocator;
    ComPtr<ID3D12GraphicsCommandList> idList;
    ComPtr<ID3D12Resource> crop;     // this frame's target crop (statistics; copied to input when a run starts)
    ComPtr<ID3D12Resource> upload;
    uint64_t sourceBytes = 0, fallbackBytes = 0;
    bool uploadPending = true;
    uint64_t lastDone = 0;           // network fence value of its last run (retire safety)
    pipeline::ComputePass pack, statsTarget, statsSwapped, post;   // statsSwapped / post: one set per output
    std::array<float, 10> tpl{};
    std::array<float, 4> ellipse{};

    ~Instance() {
#if VEYRA_BEAUTY_HAS_ORT
        const auto& r = ort::runtime();
        if (!r.api) return;
        for (auto* b : binding) if (b) r.api->ReleaseIoBinding(b);
        if (occBinding) r.api->ReleaseIoBinding(occBinding);
        if (parserBinding) r.api->ReleaseIoBinding(parserBinding);
        if (idBinding) r.api->ReleaseIoBinding(idBinding);
        for (auto* t : {&input, &source, &output[0], &output[1], &mask[0], &mask[1], &occIn, &occOut, &parserIn, &parserOut, &idIn, &idOut}) {
            if (t->value) r.api->ReleaseValue(t->value);
            if (t->allocation && r.dml) r.dml->FreeGPUAllocation(t->allocation);
        }
        if (session) r.api->ReleaseSession(session);
        if (memory) r.api->ReleaseMemoryInfo(memory);
#endif
    }
};

FaceSwapEngine::FaceSwapEngine() = default;
FaceSwapEngine::~FaceSwapEngine() { shutdown(); }

void FaceSwapEngine::shutdown() {
    if (worker_.joinable()) worker_.join();
    if (netThread_.joinable()) {
        // Queued launches still run (their fence values are already promised
        // to the graph queue), then the thread exits.
        {
            std::lock_guard lock(netMutex_);
            netStop_ = true;
        }
        netCv_.notify_all();
        netThread_.join();
    }
    netStop_ = false;
    netJobs_.clear();
    // The network queue may still run the last launch on this engine's buffers.
    if (doneFence_ && doneFence_->GetCompletedValue() < doneValue_) {
        HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (event && SUCCEEDED(doneFence_->SetEventOnCompletion(doneValue_, event))) WaitForSingleObject(event, 5000);
        if (event) CloseHandle(event);
    }
    if (idDoneFence_ && idDoneFence_->GetCompletedValue() < idDoneValue_) {
        HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (event && SUCCEEDED(idDoneFence_->SetEventOnCompletion(idDoneValue_, event))) WaitForSingleObject(event, 5000);
        if (event) CloseHandle(event);
    }
    shapeRef_.clear();
    shapeRatios_ = {};
    layoutRef_.clear();
    layoutWarp_ = {};
    layoutDirty_ = true;
    shapeSeenDone_ = 0;
    shapeFrozen_ = false;
    shapeLogged_ = false;
    shapeRejects_ = 0;
    idInstance_.reset();
    idTracks_.clear();
    idRecorded_ = idInflight_ = idSelfDescribing_ = false;
    workerDone_ = false;
    {
        std::lock_guard lock(preparedMutex_);
        prepared_.reset();
    }
    current_.reset();
    retired_.clear();
    face_.Reset();
    state_.Reset();
    align_ = {}; pack_ = {}; stats_ = {}; post_ = {}; maskPrep_ = {}; maskResolve_ = {}; embed_ = {}; select_ = {}; sharp_ = {};
    idSources_.clear();
    packSources_.clear();
    configKey_.clear();
    for (auto& l : netLists_) l.Reset();
    for (auto& a : netAllocators_) a.Reset();
    netQueries_.Reset(); netQueryReadback_.Reset();
    launchFence_.Reset(); doneFence_.Reset(); delayFence_.Reset(); idDoneFence_.Reset();
    // The fences are recreated at 0: every value compared with them restarts too,
    // or the next shutdown waits out the timeout on a value never signalled.
    idDoneValue_ = idInflightDone_ = 0;
    launchValue_ = doneValue_ = delayValue_ = inflightDone_ = 0;
    outputDone_[0] = outputDone_[1] = 0;
    outputGen_[0] = outputGen_[1] = 0;
    outputTag_[0] = outputTag_[1] = 0;
    idFailed_ = false;
    netQueue_.Reset();
    inflight_ = launchPending_ = faceReady_ = false;
    timedDone_ = 0;
    latestOutput_ = -1;
    device_ = nullptr; queue_ = nullptr;
}

bool FaceSwapEngine::createResources(ID3D12Device* device, ID3D12CommandQueue* queue, uint32_t sets, ID3D12Resource* faces,
                                     ID3D12Resource* landmarks, ID3D12Resource* shapes, ID3D12Resource* keypoints, std::string& error) {
    device_ = device;
    queue_ = queue;
    sets_ = std::max(1u, sets);
    runEvery_ = uint32_t(envFloat("VEYRA_SWAP_EVERY", 1.0f, 1.0f, 8.0f));
    ema_ = envFloat("VEYRA_SWAP_EMA", 0.25f, 0.0f, 0.95f);
    relight_ = envFloat("VEYRA_SWAP_RELIGHT", 1.0f, 0.0f, 1.0f);
    edge_ = envFloat("VEYRA_SWAP_EDGE", 0.12f, 0.01f, 0.5f);
    // Off by default: in play the feature-layout warp read as the face wrapping
    // (user test, 2.3.1); VEYRA_SWAP_LAYOUT=1 turns it on for comparison.
    layoutEnv_ = envFloat("VEYRA_SWAP_LAYOUT", 0.0f, 0.0f, 2.0f);
    useMask_ = envFloat("VEYRA_SWAP_MASK", 0.0f, 0.0f, 1.0f) > 0.5f;
    selfCheck_ = envFloat("VEYRA_SWAP_SELFCHECK", 1.0f, 0.0f, 1.0f) > 0.5f;
    maxDuty_ = envFloat("VEYRA_SWAP_DUTY", 0.6f, 0.05f, 1.0f);
    testDelayMs_ = uint32_t(envFloat("VEYRA_SWAP_TEST_DELAY_MS", 0.0f, 0.0f, 2000.0f));
    forceAsync_ = faceSwapEnv("VEYRA_SWAP_ASYNC") == "1";
    forceSync_ = faceSwapEnv("VEYRA_SWAP_SYNC") == "1";
    // Identity crops on the mesh's five points (default) or the detector's.
    idMeshPoints_ = faceSwapEnv("VEYRA_SWAP_ID_POINTS") != "det";
    meshLandmarks_ = landmarks;
    meshShapes_ = shapes;
    alignFaces_ = faces;
    alignKeypoints_ = keypoints;
    // Side-view fade against the detector's points (default on; =0 turns it off).
    sideFadeEnv_ = faceSwapEnv("VEYRA_SWAP_SIDE_FADE") != "0";
    // The network's own compute queue (normal priority): its work overlaps the
    // graph's instead of sitting in the frame's queue order. Without it the
    // network records on the graph queue (same-frame, as offline).
    {
        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
        D3D12_QUERY_HEAP_DESC hd{};
        hd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        hd.Count = 2;
        bool ok = SUCCEEDED(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&netQueue_))) &&
                  SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&launchFence_))) &&
                  SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&doneFence_))) &&
                  SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&delayFence_))) &&
                  SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&idDoneFence_)));
        if (ok) {
            netQueue_->SetName(L"Veyra face swap network");
            netThread_ = std::thread([this] { launchLoop(); });
            // GPU time of each run (two timestamps, read back after its fence).
            netQueryReadback_ = makeBuffer(device, 16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
            bool timed = netQueryReadback_ && SUCCEEDED(device->CreateQueryHeap(&hd, IID_PPV_ARGS(&netQueries_))) &&
                         SUCCEEDED(netQueue_->GetTimestampFrequency(&netFrequency_));
            for (int i = 0; timed && i < 2; ++i)
                timed = SUCCEEDED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&netAllocators_[i]))) &&
                        SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, netAllocators_[i].Get(), nullptr,
                                                            IID_PPV_ARGS(&netLists_[i]))) &&
                        SUCCEEDED(netLists_[i]->Close());
            if (!timed) { netQueries_.Reset(); for (auto& l : netLists_) l.Reset(); }
        } else {
            netQueue_.Reset();
            log::warn("beauty-swap", "no separate network queue; the swap network runs in the frame (same-frame mode)");
        }
    }
    face_ = pipeline::makeTexture(device, kFaceSize, kFaceSize, DXGI_FORMAT_R16G16B16A16_FLOAT, true);
    state_ = makeBuffer(device, kStateBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    faceState_ = stateState_ = D3D12_RESOURCE_STATE_COMMON;
    if (!face_ || !state_) { error = "face swap texture / state allocation failed"; return false; }
    std::vector<uint8_t> cs;
    // Align: t0 faces, t1 landmarks, t2 shapes, t3 keypoints | u0 state.
    // Pack: t0 source | u0 tensor, u1 state (bilinear sampler s1), one set per ring slot.
    // Stats: t0 unused | u0 tensor, u1 state. Post: t0 unused | u0 output, u1 mask, u2 face, u3 state.
    if (!align_.loadShader("BeautySwapAlign.dxil", cs) || !align_.create(device, cs, 5, 4, 1, 28) ||
        !pack_.loadShader("BeautySwapPack.dxil", cs) || !pack_.create(device, cs, 3, 1, 2, 12, 0, true) ||
        !stats_.loadShader("BeautySwapStats.dxil", cs) || !stats_.create(device, cs, 3, 1, 2, 16) ||
        !post_.loadShader("BeautySwapPost.dxil", cs) || !post_.create(device, cs, 6, 1, 5, 16)) {
        error = "face swap shaders failed to load";
        return false;
    }
    if (!stager_.initialize(device, 16)) { error = "face swap descriptor staging failed"; return false; }
    // Occlusion masks (network queue): optional, the swap runs without them.
    masksEnabled_ = faceSwapEnv("VEYRA_SWAP_OCCLUSION") != "0";
    if (masksEnabled_ && (!netQueue_ || !maskPrep_.loadShader("BeautySwapMaskPrep.dxil", cs) || !maskPrep_.create(device, cs, 3, 1, 2, 12) ||
                          !maskResolve_.loadShader("BeautySwapMaskResolve.dxil", cs) || !maskResolve_.create(device, cs, 6, 1, 5, 16))) {
        log::warn("beauty-swap", netQueue_ ? "occlusion mask shaders failed to load; box mask only" : "occlusion masks need the network queue; box mask only");
        masksEnabled_ = false;
        maskPrep_ = {}; maskResolve_ = {};
    }
    // Identity crops for the gate's recognizer (network queue): t0 source | u0
    // tensor, u1 row descriptions, bilinear s1; without it the gate keeps its CPU scorer.
    if (!netQueue_ || !embed_.loadShader("BeautySwapEmbed.dxil", cs) || !embed_.create(device, cs, 3, 1, 2, 12, 0, true)) {
        if (netQueue_) log::warn("beauty-swap", "identity crop shader failed to load; the gate scores on the CPU");
        embed_ = {};
    }
    // Track requests (rows picked and aligned on the GPU): select t0 faces, t1
    // keypoints, t2 mesh landmarks, t3 mesh shapes | u0 rows; sharpness t0
    // unused | u0 tensor, u1 rows. Without them only the legacy CPU-aligned
    // crops can be scored.
    if (embed_.pso && (!select_.loadShader("BeautySwapSelect.dxil", cs) || !select_.create(device, cs, 5, 4, 1, 20) ||
                       !sharp_.loadShader("BeautySwapSharp.dxil", cs) || !sharp_.create(device, cs, 3, 1, 2, 4))) {
        log::warn("beauty-swap", "identity request shaders failed to load; track requests unavailable");
        select_ = {}; sharp_ = {};
    }
    idSources_.assign(sets_, nullptr);
    D3D12_SHADER_RESOURCE_VIEW_DESC structured{};
    structured.Format = DXGI_FORMAT_UNKNOWN;
    structured.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    structured.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    structured.Buffer.NumElements = 9;
    structured.Buffer.StructureByteStride = 64;
    stager_.stageSrv(faces, &structured, align_.heap.Get(), 0);
    structured.Buffer.StructureByteStride = 8;
    structured.Buffer.NumElements = landmarks ? UINT(landmarks->GetDesc().Width / 8) : 1;
    stager_.stageSrv(landmarks, &structured, align_.heap.Get(), 1);
    structured.Buffer.NumElements = shapes ? UINT(shapes->GetDesc().Width / 8) : 1;
    stager_.stageSrv(shapes, &structured, align_.heap.Get(), 2);
    structured.Buffer.StructureByteStride = 64;
    structured.Buffer.NumElements = keypoints ? UINT(keypoints->GetDesc().Width / 64) : 1;
    stager_.stageSrv(keypoints, &structured, align_.heap.Get(), 3);
    rawUav(device, state_.Get(), cpuAt(align_, 4));
    packSources_.assign(sets_, nullptr);
    return true;
}

void FaceSwapEngine::configure(const std::string& key, const FaceSwapPack& pack, const std::string& preferredModel) {
    const std::string fullKey = key + "|" + preferredModel;
    if (fullKey == configKey_ || !device_) return;
    if (worker_.joinable()) {
        if (!workerDone_.load()) return;   // one load at a time; the next frame retries
        worker_.join();
    }
    configKey_ = fullKey;
    workerDone_ = false;
    // The worker owns copies: the pack can be replaced while it runs.
    struct SourceCrop { std::vector<uint8_t> rgba; std::array<float, 10> landmarks; float yaw; std::vector<uint8_t> ffhq; };
    std::vector<SourceCrop> crops;
    for (const auto& e : pack.entries)
        if (!e.sourceRgba.empty() && e.hasLandmarks)
            crops.push_back({e.sourceRgba, e.sourceLandmarks, e.yaw, e.hasSourceFfhq ? e.sourceFfhqRgba : std::vector<uint8_t>{}});
    const uint32_t packSize = pack.size;
    ID3D12Device* device = device_;
    ID3D12CommandQueue* queue = netQueue_ ? netQueue_.Get() : queue_;
    worker_ = std::thread([this, fullKey, crops = std::move(crops), packSize, preferredModel, device, queue]() mutable {
        auto prepared = std::make_unique<Prepared>();
        prepared->key = fullKey;
        const auto started = Clock::now();
        // The frontal-most crop drives the static fallback and UniFace's source frame.
        size_t best = 0;
        for (size_t i = 1; i < crops.size(); ++i)
            if (std::fabs(crops[i].yaw) < std::fabs(crops[best].yaw)) best = i;
        if (crops.empty()) prepared->error = "the pack has no source crops with landmarks";
        else prepared->fallback = faceSwapWarpToTemplate(crops[best].rgba, packSize, crops[best].landmarks, SwapTemplate::Arcface128, kFaceSize);
#if VEYRA_BEAUTY_HAS_ORT
        const auto& rt = ort::runtime();
        std::filesystem::path modelPath;
        const SwapModelContract* contract = nullptr;
        std::vector<const SwapModelContract*> rejected;
        // A model rejected by the self-check falls through to the next one.
        for (int attempt = 0; attempt < 8; ++attempt) {
            bool retry = false;
            contract = crops.empty() ? nullptr : pickFaceSwapModel(preferredModel, modelPath, rejected);
            if (!rt.ok()) { prepared->notes = "ONNX Runtime unavailable (" + rt.error + ")"; contract = nullptr; }
            else if (!rt.dml || !rt.createDevice) { prepared->notes = "DirectML execution provider unavailable"; contract = nullptr; }
            else if (!contract && !crops.empty()) prepared->notes = "no swap model in the model folders";
            // Source identity.
            if (contract && contract->conditioning != SwapConditioning::SourceFrame) {
                const auto recognizer = findFaceRecognitionModel();
                std::string error;
                OrtSession* rec = recognizer.empty() ? nullptr : ort::createCpuSession(recognizer, 4, error);
                if (!rec) {
                    prepared->notes = "face recognizer unavailable (" + (recognizer.empty() ? std::string("missing") : error) + ")";
                    contract = nullptr;
                } else {
                    // ArcFace on each source crop (arcface_112_v2 = insightface's template, (x - 0.5) / 0.5).
                    std::array<double, 512> rawSum{}, normSum{};
                    int count = 0;
                    OrtMemoryInfo* cpu = nullptr;
                    ort::check(rt.api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &cpu), "cpu memory");
                    // I/O names from the session (w600k_r50 uses input.1/683, other ArcFace exports differ).
                    std::string recIn, recOut;
                    {
                        std::string shapeError;
                        const auto ins = ort::sessionShapes(rec, true, shapeError);
                        const auto outs = ort::sessionShapes(rec, false, shapeError);
                        if (!ins.empty()) recIn = ins[0].name;
                        if (!outs.empty()) recOut = outs[0].name;
                    }
                    if (recIn.empty() || recOut.empty()) { if (cpu) rt.api->ReleaseMemoryInfo(cpu); cpu = nullptr; error = "recognizer has no named input/output"; }
                    const auto tpl112 = faceSwapTemplate(112.0f);
                    for (const auto& crop : crops) {
                        std::array<std::array<float, 2>, 5> pts{};
                        for (size_t i = 0; i < 5; ++i) pts[i] = {crop.landmarks[i * 2] * float(packSize), crop.landmarks[i * 2 + 1] * float(packSize)};
                        auto in = faceSwapWarpPoints(crop.rgba.data(), packSize, packSize, packSize * 4, pts, tpl112, 112);
                        if (in.empty()) continue;
                        for (float& v : in) v = (v - 0.5f) / 0.5f;
                        const int64_t shape[4] = {1, 3, 112, 112};
                        OrtValue* inValue = nullptr;
                        OrtValue* outValue = nullptr;
                        const char* inNames[] = {recIn.c_str()};
                        const char* outNames[] = {recOut.c_str()};
                        if (cpu && ort::check(rt.api->CreateTensorWithDataAsOrtValue(cpu, in.data(), in.size() * 4, shape, 4,
                                                                                     ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inValue), "tensor") &&
                            ort::check(rt.api->Run(rec, nullptr, inNames, &inValue, 1, outNames, 1, &outValue), "recognizer run", &error)) {
                            float* data = nullptr;
                            if (ort::check(rt.api->GetTensorMutableData(outValue, reinterpret_cast<void**>(&data)), "output") && data) {
                                double norm = 0;
                                for (int i = 0; i < 512; ++i) norm += double(data[i]) * data[i];
                                norm = std::sqrt(norm);
                                if (norm > 1e-6) {
                                    for (int i = 0; i < 512; ++i) { rawSum[i] += data[i]; normSum[i] += data[i] / norm; }
                                    ++count;
                                }
                            }
                        }
                        if (outValue) rt.api->ReleaseValue(outValue);
                        if (inValue) rt.api->ReleaseValue(inValue);
                    }
                    if (cpu) rt.api->ReleaseMemoryInfo(cpu);
                    rt.api->ReleaseSession(rec);
                    if (!count) { prepared->notes = "source identity embedding failed (" + error + ")"; contract = nullptr; }
                    else {
                        // Mean of the normalized embeddings, renormalized (and the raw mean for SimSwap's converter).
                        std::array<float, 512> normed{}, raw{};
                        double n = 0;
                        for (int i = 0; i < 512; ++i) n += normSum[i] * normSum[i];
                        n = std::sqrt(std::max(n, 1e-24));
                        for (int i = 0; i < 512; ++i) { normed[i] = float(normSum[i] / n); raw[i] = float(rawSum[i] / count); }
                        prepared->notes = std::format("identity from {} source crop(s)", count);
                        if (contract->conditioning == SwapConditioning::NormedEmbedding) {
                            prepared->source.assign(normed.begin(), normed.end());
                        } else if (contract->conditioning == SwapConditioning::EmapEmbedding) {
                            std::vector<float> emap;
                            std::array<float, 512> latent{};
                            if (loadInSwapperEmap(modelPath, emap) && projectInSwapperEmbedding(normed, emap, latent))
                                prepared->source.assign(latent.begin(), latent.end());
                            else { prepared->notes = "InSwapper embedding map unreadable"; contract = nullptr; }
                        } else if (contract->conditioning == SwapConditioning::ConvertedEmbedding) {
                            const auto converterPath = findSimSwapConverterModel();
                            OrtSession* converter = converterPath.empty() ? nullptr : ort::createCpuSession(converterPath, 2, error);
                            bool ok = false;
                            if (converter) {
                                OrtMemoryInfo* mem = nullptr;
                                OrtValue* inValue = nullptr;
                                OrtValue* outValue = nullptr;
                                const int64_t shape[2] = {1, 512};
                                const char* inNames[] = {"input"};
                                const char* outNames[] = {"output"};
                                if (ort::check(rt.api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem), "cpu memory") &&
                                    ort::check(rt.api->CreateTensorWithDataAsOrtValue(mem, raw.data(), 512 * 4, shape, 2,
                                                                                      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inValue), "tensor") &&
                                    ort::check(rt.api->Run(converter, nullptr, inNames, &inValue, 1, outNames, 1, &outValue), "converter run", &error)) {
                                    float* data = nullptr;
                                    if (ort::check(rt.api->GetTensorMutableData(outValue, reinterpret_cast<void**>(&data)), "output") && data) {
                                        double cn = 0;
                                        for (int i = 0; i < 512; ++i) cn += double(data[i]) * data[i];
                                        cn = std::sqrt(std::max(cn, 1e-24));
                                        prepared->source.resize(512);
                                        for (int i = 0; i < 512; ++i) prepared->source[size_t(i)] = float(data[i] / cn);
                                        ok = true;
                                    }
                                }
                                if (outValue) rt.api->ReleaseValue(outValue);
                                if (inValue) rt.api->ReleaseValue(inValue);
                                if (mem) rt.api->ReleaseMemoryInfo(mem);
                                rt.api->ReleaseSession(converter);
                            }
                            if (!ok) { prepared->notes = "SimSwap embedding converter unavailable"; contract = nullptr; }
                        }
                    }
                }
            } else if (contract) {
                // UniFace: the FFHQ-aligned source frame, [0, 1] RGB planar.
                const auto& crop = crops[best];
                if (crop.ffhq.size() == size_t(256) * 256 * 4) {
                    prepared->source.resize(size_t(3) * 256 * 256);
                    for (size_t i = 0; i < size_t(256) * 256; ++i)
                        for (size_t c = 0; c < 3; ++c) prepared->source[c * 256 * 256 + i] = float(crop.ffhq[i * 4 + c]) / 255.0f;
                } else {
                    prepared->source = faceSwapWarpToTemplate(crop.rgba, packSize, crop.landmarks, SwapTemplate::Ffhq512, 256);
                }
                if (prepared->source.empty()) { prepared->notes = "UniFace source frame failed"; contract = nullptr; }
                else prepared->notes = "UniFace source frame from the frontal crop";
            }
            // DirectML session on the graph's queue: Run records there, so queue
            // order places it between the pack and post command lists.
            if (contract) {
                std::string error;
                const auto sessionStart = Clock::now();
                // A realistic input for the warm-up and the self-check: the frontal
                // source crop aligned to this model's template.
                std::vector<float> probe = faceSwapWarpToTemplate(crops[best].rgba, packSize, crops[best].landmarks, contract->alignment, contract->size);
                if (probe.empty()) probe.assign(size_t(3) * contract->size * contract->size, 0.5f);
                // A second probe in game-like light: darker, harder contrast, warm
                // tint (the conditions that broke HyperSwap's fused graph).
                std::vector<float> hardProbe = probe;
                const size_t planeSize = size_t(contract->size) * contract->size;
                for (size_t k = 0; k < hardProbe.size(); ++k) {
                    const size_t c = k / planeSize;
                    const float tint = c == 0 ? 1.12f : c == 1 ? 0.94f : 0.72f;
                    const float v = std::pow(std::clamp(hardProbe[k], 0.0f, 1.0f), 1.8f);
                    hardProbe[k] = std::clamp((v - 0.5f) * 1.35f + 0.5f, 0.0f, 1.0f) * tint;
                }
                for (auto* p : {&probe, &hardProbe})
                    for (size_t k = 0; k < p->size(); ++k) {
                        const size_t c = k / planeSize;
                        (*p)[k] = ((*p)[k] - contract->mean[c]) / contract->stddev[c];
                    }
                // The probe's identity must differ from the probe face, or a network
            // that garbles real swaps still reproduces its input: a cyclic shift
            // of the embedding (same statistics, another identity), or the
            // mirrored source frame for UniFace.
            std::vector<float> probeSource = prepared->source;
            if (contract->conditioning == SwapConditioning::SourceFrame) {
                const size_t n = 256;
                for (size_t c = 0; c < 3; ++c)
                    for (size_t y = 0; y < n; ++y)
                        std::reverse(probeSource.begin() + std::ptrdiff_t((c * n + y) * n), probeSource.begin() + std::ptrdiff_t((c * n + y + 1) * n));
            } else if (probeSource.size() == 512) {
                std::rotate(probeSource.begin(), probeSource.begin() + 173, probeSource.end());
            }
            // DirectML fuses the whole graph into one compiled operator only when
                // every dimension is known: free (symbolic) dimensions are pinned to
                // the values this engine binds (batch 1, the contract's sizes).
                std::vector<std::pair<std::string, int64_t>> pins;
                const auto makeSession = [&](const std::vector<std::pair<std::string, int64_t>>& pinned,
                                             const std::vector<std::pair<const char*, const char*>>& config) {
                    OrtSessionOptions* options = nullptr;
                    bool made = ort::check(rt.api->CreateSessionOptions(&options), "CreateSessionOptions", &error) &&
                                ort::check(rt.api->DisableMemPattern(options), "DisableMemPattern", &error) &&
                                ort::check(rt.api->SetSessionExecutionMode(options, ORT_SEQUENTIAL), "execution mode", &error) &&
                                ort::check(rt.api->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_ALL), "optimization", &error);
                    for (const auto& [name, value] : pinned)
                        made = made && ort::check(rt.api->AddFreeDimensionOverrideByName(options, name.c_str(), value), "free dimension", &error);
                    for (const auto& [k, v] : config) made = made && ort::check(rt.api->AddSessionConfigEntry(options, k, v), "config entry", &error);
                    made = made &&
                           ort::check(rt.dml->SessionOptionsAppendExecutionProvider_DML1(options, prepared->dmlDevice.Get(), queue), "DML EP", &error) &&
                           ort::check(rt.api->CreateSession(rt.env, modelPath.c_str(), options, &prepared->session), "CreateSession", &error);
                    if (options) rt.api->ReleaseSessionOptions(options);
                    if (!made && prepared->session) { rt.api->ReleaseSession(prepared->session); prepared->session = nullptr; }
                    return made;
                };
                using Config = std::vector<std::pair<const char*, const char*>>;
                const Config baseConfig = contract->dmlGraphFusion ? Config{} : Config{{"ep.dml.disable_graph_fusion", "1"}};
                bool ok = SUCCEEDED(rt.createDevice(device, DML_CREATE_DEVICE_FLAG_NONE, IID_PPV_ARGS(&prepared->dmlDevice))) && makeSession({}, baseConfig);
                if (ok) {
                    const auto inputs = ort::sessionShapes(prepared->session, true, error);
                    const auto outputs = ort::sessionShapes(prepared->session, false, error);
                    bool floatIo = true;
                    for (const auto& shape : inputs) {
                        floatIo = floatIo && shape.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
                        const bool isTarget = shape.name == "target";
                        const bool isFrame = contract->conditioning == SwapConditioning::SourceFrame;
                        for (size_t d = 0; d < shape.symbolic.size(); ++d) {
                            if (shape.dims[d] < 0 && shape.symbolic[d].empty())
                                log::warn("beauty-swap", std::format("{}: input {} dimension {} is dynamic and unnamed (cannot be pinned)",
                                                                     contract->label, shape.name, d));
                            if (shape.symbolic[d].empty()) continue;
                            // Index-based: 0 batch, 1 channels (3) or embedding (512), 2/3 spatial.
                            int64_t value = 1;
                            if (d == 1) value = isTarget || isFrame ? 3 : 512;
                            else if (d >= 2) value = isTarget ? int64_t(contract->size) : 256;
                            if (std::ranges::find(pins, shape.symbolic[d], &std::pair<std::string, int64_t>::first) == pins.end())
                                pins.emplace_back(shape.symbolic[d], value);
                        }
                    }
                    for (const auto& shape : outputs) floatIo = floatIo && shape.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
                    log::info("beauty-swap", std::format("{} io: {} -> {}", contract->label, ort::formatShapes(inputs), ort::formatShapes(outputs)));
                    if (!floatIo) {
                        error = "the engine binds float32 tensors; this model's inputs/outputs are not float32";
                        ok = false;
                    } else if (!pins.empty()) {
                        std::string pinned;
                        for (const auto& [name, value] : pins) pinned += std::format("{}{}={}", pinned.empty() ? "" : ", ", name, value);
                        log::info("beauty-swap", std::format("{}: pinning free dimensions ({}) for a fused DirectML graph", contract->label, pinned));
                        rt.api->ReleaseSession(prepared->session);
                        prepared->session = nullptr;
                        if (!makeSession(pins, baseConfig)) {
                            log::warn("beauty-swap", std::format("{}: pinned session failed ({}); using the unpinned graph", contract->label, error));
                            error.clear();
                            pins.clear();
                            ok = makeSession({}, baseConfig);
                        }
                    }
                }
                // Warm-up (DirectML compiles its operators on the first Run - kept off
                // the render thread) through the real bound-buffer path, and the
                // self-check: the same input through the CPU provider must give the
                // same picture. A fused DirectML graph fed bound GPU buffers garbles
                // HyperSwap's output (ORT 1.24 DirectML) while CPU tensors work; the
                // next execution settings, then the next model, are tried.
                if (ok) {
                    const auto warmStart = Clock::now();
                    std::vector<float> dmlOut;
                    ok = runSwapBound(device, queue, prepared->session, *contract, probe, probeSource, dmlOut, error);
                    if (ok) prepared->notes += std::format(", warm-up {:.0f} ms", msSince(warmStart));
                    else log::warn("beauty-swap", "model warm-up failed: " + error);
                    if (ok && selfCheck_) {
                        const auto checkStart = Clock::now();
                        std::vector<float> cpuOut, cpuHard;
                        std::string cpuError;
                        OrtSession* cpu = ort::createCpuSession(modelPath, 0, cpuError);
                        const bool reference = cpu && runSwapOnce(cpu, *contract, probe, probeSource, cpuOut, cpuError) &&
                                               runSwapOnce(cpu, *contract, hardProbe, probeSource, cpuHard, cpuError);
                        if (cpu) rt.api->ReleaseSession(cpu);
                        // Worst of both probes through the bound DirectML path (dmlOut holds probe 1).
                        const auto worst = [&]() {
                            std::vector<float> hardOut;
                            if (!runSwapBound(device, queue, prepared->session, *contract, hardProbe, probeSource, hardOut, error)) return 1.0;
                            return std::max(swapOutputDifference(*contract, dmlOut, cpuOut), swapOutputDifference(*contract, hardOut, cpuHard));
                        };
                        if (!reference) {
                            log::warn("beauty-swap", std::format("{}: CPU reference unavailable ({}); self-check skipped", contract->label, cpuError));
                        } else {
                            static const Config kFallbacks[] = {
                                {{"ep.dml.disable_graph_fusion", "1"}},
                                {{"ep.dml.disable_graph_fusion", "1"}, {"ep.dml.disable_metacommands", "1"}}};
                            double diff = worst();
                            log::info("beauty-swap", std::format("{}: DirectML vs CPU self-check, mean difference {:.4f} ({:.0f} ms)",
                                                                 contract->label, diff, msSince(checkStart)));
                            for (size_t f = 0; diff > kSelfCheckTolerance && f < std::size(kFallbacks); ++f) {
                                rt.api->ReleaseSession(prepared->session);
                                prepared->session = nullptr;
                                std::string settings;
                                for (const auto& [k, v] : kFallbacks[f]) settings += std::format("{}{}={}", settings.empty() ? "" : " ", k, v);
                                if (!makeSession(pins, kFallbacks[f]) ||
                                    !runSwapBound(device, queue, prepared->session, *contract, probe, probeSource, dmlOut, error)) {
                                    diff = 1.0;
                                    continue;
                                }
                                diff = worst();
                                log::info("beauty-swap", std::format("{}: self-check with {}: mean difference {:.4f}", contract->label, settings, diff));
                                if (diff <= kSelfCheckTolerance) prepared->notes += ", DirectML " + settings;
                            }
                            if (diff > kSelfCheckTolerance) {
                                log::error("beauty-swap", std::format("{}: DirectML output does not match the CPU reference (mean difference {:.3f}); "
                                                                      "model rejected on this GPU/driver", contract->label, diff));
                                error = "DirectML output mismatch";
                                ok = false;
                                retry = true;
                            } else {
                                prepared->notes += std::format(", self-check {:.3f}", diff);
                            }
                        }
                    }
                }
                if (!ok) {
                    prepared->notes = std::string(contract->label) + " failed to load (" + error + ")";
                    if (retry) rejected.push_back(contract);
                    contract = nullptr;
                    if (prepared->session) { rt.api->ReleaseSession(prepared->session); prepared->session = nullptr; }
                    prepared->dmlDevice.Reset();
                } else {
                    prepared->notes = std::format("{}, session {:.0f} ms", prepared->notes, msSince(sessionStart));
                }
            }
        if (!retry) break;
        log::warn("beauty-swap", "trying the next swap model");
        }
        prepared->contract = contract;
        prepared->modelPath = contract ? modelPath : std::filesystem::path{};
        // Occluder + face parser (FaceFusion's masker models) on the network queue.
        if (contract && prepared->session && prepared->dmlDevice && masksEnabled_) {
            std::filesystem::path occPath, parserPath;
            for (const wchar_t* f : {L"xseg_3.onnx", L"xseg_2.onnx", L"xseg_1.onnx"}) if (occPath.empty()) occPath = findFaceSwapModelFile(f);
            for (const wchar_t* f : {L"bisenet_resnet_34.onnx", L"bisenet_resnet_18.onnx"}) if (parserPath.empty()) parserPath = findFaceSwapModelFile(f);
            const auto maskStart = Clock::now();
            auto masks = std::make_shared<MaskModels>();
            // Probes in the swap template at 256: the frontal donor crop and the
            // same crop in hard, warm, dark light.
            std::vector<float> base = faceSwapWarpToTemplate(crops[best].rgba, packSize, crops[best].landmarks, contract->alignment, 256);
            if (base.size() == size_t(3) * 256 * 256 && (!occPath.empty() || !parserPath.empty())) {
                std::vector<float> hard = base;
                const size_t plane = size_t(256) * 256;
                for (size_t k = 0; k < hard.size(); ++k) {
                    const float tint = k / plane == 0 ? 1.12f : k / plane == 1 ? 0.94f : 0.72f;
                    hard[k] = std::clamp((std::pow(std::clamp(hard[k], 0.0f, 1.0f), 1.8f) - 0.5f) * 1.35f + 0.5f, 0.0f, 1.0f) * tint;
                }
                std::vector<std::vector<float>> occProbes, parserProbes;
                for (const auto* rgb : {&base, &hard}) {
                    std::vector<float> nhwc(plane * 3), nchw(size_t(3) * 512 * 512);
                    for (size_t i = 0; i < plane; ++i)
                        for (size_t c = 0; c < 3; ++c) nhwc[i * 3 + c] = std::clamp((*rgb)[(2 - c) * plane + i], 0.0f, 1.0f);   // BGR
                    static const float kMean[3] = {0.485f, 0.456f, 0.406f}, kStd[3] = {0.229f, 0.224f, 0.225f};
                    for (size_t y = 0; y < 512; ++y)
                        for (size_t x = 0; x < 512; ++x) {
                            const float fx = std::clamp((float(x) + 0.5f) * 0.5f - 0.5f, 0.0f, 255.0f), fy = std::clamp((float(y) + 0.5f) * 0.5f - 0.5f, 0.0f, 255.0f);
                            const size_t x0 = size_t(fx), y0 = size_t(fy), x1 = std::min<size_t>(x0 + 1, 255), y1 = std::min<size_t>(y0 + 1, 255);
                            const float tx = fx - float(x0), ty = fy - float(y0);
                            for (size_t c = 0; c < 3; ++c) {
                                const float* pl = rgb->data() + c * plane;
                                const float v = (pl[y0 * 256 + x0] * (1 - tx) + pl[y0 * 256 + x1] * tx) * (1 - ty) + (pl[y1 * 256 + x0] * (1 - tx) + pl[y1 * 256 + x1] * tx) * ty;
                                nchw[c * 512 * 512 + y * 512 + x] = (std::clamp(v, 0.0f, 1.0f) - kMean[c]) / kStd[c];
                            }
                        }
                    occProbes.push_back(std::move(nhwc));
                    parserProbes.push_back(std::move(nchw));
                }
                if (!occPath.empty()) loadMaskModel(prepared->dmlDevice.Get(), device, queue, occPath, occProbes, false, selfCheck_, masks->occluder, masks->notes);
                std::vector<float> donorLogits;
                if (!parserPath.empty() && loadMaskModel(prepared->dmlDevice.Get(), device, queue, parserPath, parserProbes, true, selfCheck_, masks->parser,
                                                         masks->notes, &donorLogits)) {
                    masks->parserClasses = uint32_t(masks->parser.outShape[1]);
                    // The donor's outline for the head-shape transfer: probe 0 is
                    // the frontal donor crop in the swap template.
                    const size_t side = 512, parserPlane = side * side, classes = masks->parserClasses;
                    if (donorLogits.size() == parserPlane * classes) {
                        const auto tpl = templateUv(contract->alignment);
                        const auto isFace = [&](int x, int y) {
                            const size_t i = size_t(y) * side + size_t(x);
                            size_t best = 0;
                            for (size_t c = 1; c < classes; ++c) if (donorLogits[c * parserPlane + i] > donorLogits[best * parserPlane + i]) best = c;
                            return best == 1 || best == 2 || best == 3 || best == 4 || best == 5 || (best >= 10 && best <= 13);
                        };
                        auto shape = std::make_shared<FaceSwapShapeProfile>(
                            faceSwapShapeProfile(isFace, int(side), 0.5f * (tpl[6] + tpl[8]), 0.5f * (tpl[7] + tpl[9])));
                        int rows = 0;
                        for (auto v : shape->valid) rows += v;
                        if (rows >= kShapeRows / 4) prepared->donorShape = std::move(shape);
                        masks->notes += std::format(", donor outline {} rows chin {:.3f}", rows, prepared->donorShape ? prepared->donorShape->chin : -1.0f);
                        // The donor's feature layout, on the same grid the GPU pass uses.
                        const auto classAt = [&](int x, int y) {
                            const size_t i = size_t(y) * side + size_t(x);
                            size_t best = 0;
                            for (size_t c = 1; c < classes; ++c) if (donorLogits[c * parserPlane + i] > donorLogits[best * parserPlane + i]) best = c;
                            return int(best);
                        };
                        const auto sums = faceSwapLayoutSums(classAt, int(side), 0.5f * (tpl[6] + tpl[8]));
                        prepared->donorLayout = faceSwapLayoutFromSums(sums.data());
                        const auto& dl = prepared->donorLayout;
                        masks->notes += dl.valid() ? std::format(", donor layout eyes {:.3f}/{:.3f} {:.3f} nose {:.3f},{:.3f} mouth {:.3f},{:.3f} w {:.3f}",
                                                                 dl.f[2].mx, dl.f[3].mx, 0.5f * (dl.f[2].my + dl.f[3].my), dl.f[4].mx, dl.f[4].my,
                                                                 dl.f[5].mx, dl.f[5].my, dl.f[5].sx)
                                                   : std::string(", donor layout not found");
                    }
                }
            } else if (occPath.empty() && parserPath.empty()) {
                masks->notes = ", no occlusion models (xseg / bisenet) in the model folders: box mask only";
            }
            prepared->notes += masks->notes;
            if (masks->occluder.ready() || masks->parser.ready()) {
                prepared->notes += std::format(" (masks {:.0f} ms)", msSince(maskStart));
                prepared->masks = std::move(masks);
            }
        }
        // Gate recognizer on the GPU (same recognizer and normalisation as the
        // CPU scorer: sRGB bytes, (v - 127.5) / 128), probed on the source crops.
        if (contract && prepared->session && prepared->dmlDevice && netQueue_) {
            const auto recognizer = findFaceRecognitionModel();
            std::vector<std::vector<float>> probes;
            const auto tpl112 = faceSwapTemplate(112.0f);
            for (size_t c = 0; c < crops.size() && probes.size() < kIdentityBatch * 2; ++c) {
                std::array<std::array<float, 2>, 5> pts{};
                for (size_t i = 0; i < 5; ++i) pts[i] = {crops[c].landmarks[i * 2] * float(packSize), crops[c].landmarks[i * 2 + 1] * float(packSize)};
                auto in = faceSwapWarpPoints(crops[c].rgba.data(), packSize, packSize, packSize * 4, pts, tpl112, 112);
                if (in.empty()) continue;
                for (float& v : in) v = (std::round(std::clamp(v, 0.0f, 1.0f) * 255.0f) - 127.5f) / 128.0f;
                probes.push_back(std::move(in));
            }
            auto identity = std::make_shared<IdentityModel>();
            if (!recognizer.empty() &&
                loadIdentityModel(prepared->dmlDevice.Get(), device, queue, recognizer, probes, selfCheck_, *identity, prepared->notes))
                prepared->identity = std::move(identity);
        }
#else
        (void)preferredModel; (void)device; (void)queue;
        prepared->notes = "built without ONNX Runtime headers";
#endif
        prepared->notes += std::format(", prepared in {:.0f} ms", msSince(started));
        {
            std::lock_guard lock(preparedMutex_);
            prepared_ = std::move(prepared);
        }
        workerDone_ = true;
    });
}

bool FaceSwapEngine::poll() {
    ++frame_;
    const uint64_t done = doneFence_ ? doneFence_->GetCompletedValue() : ~0ull;
    std::erase_if(retired_, [&](const auto& r) { return frame_ - r.first > 16 && done >= r.second->lastDone; });
    std::unique_ptr<Prepared> prepared;
    {
        std::lock_guard lock(preparedMutex_);
        prepared = std::move(prepared_);
    }
    if (prepared) commit(std::move(prepared));
    return current_ != nullptr;
}

void FaceSwapEngine::retire(std::shared_ptr<Instance> instance) {
    if (instance) retired_.emplace_back(frame_, std::move(instance));
}

bool FaceSwapEngine::commit(std::unique_ptr<Prepared> prepared) {
    if (prepared->fallback.empty()) {
        error_ = prepared->error.empty() ? "no usable source face" : prepared->error;
        log::error("beauty-swap", "swap engine not ready: " + error_ + (prepared->notes.empty() ? "" : " (" + prepared->notes + ")"));
        retire(std::move(current_));
        return false;
    }
    auto inst = std::make_shared<Instance>();
    auto* device = device_;
    const SwapModelContract fallbackContract{SwapModelKind::HyperSwap, L"", "source-face", kFaceSize, SwapTemplate::Arcface128,
                                             {0, 0, 0}, {1, 1, 1}, false, SwapConditioning::NormedEmbedding, false};
    inst->model = prepared->contract != nullptr;
    inst->contract = inst->model ? *prepared->contract : fallbackContract;
    inst->size = inst->contract.size;
    inst->label = inst->contract.label;
    inst->tpl = templateUv(inst->contract.alignment);
    inst->ellipse = statsEllipse(inst->contract.alignment);
    inst->shapeCx = 0.5f * (inst->tpl[6] + inst->tpl[8]);
    inst->shapeMouthY = 0.5f * (inst->tpl[7] + inst->tpl[9]);
    inst->shapeEyeY = 0.5f * (inst->tpl[1] + inst->tpl[3]);
    const uint64_t planeBytes = uint64_t(inst->size) * inst->size * 4;
    inst->input.buffer = makeBuffer(device, planeBytes * 3, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
    inst->crop = makeBuffer(device, planeBytes * 3, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
    for (int o = 0; o < 2; ++o) {
        inst->output[o].buffer = makeBuffer(device, planeBytes * 3, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
        inst->mask[o].buffer = makeBuffer(device, inst->model && inst->contract.hasMask ? planeBytes : 256, D3D12_HEAP_TYPE_DEFAULT,
                                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
    }
    inst->sourceBytes = inst->model ? prepared->source.size() * 4 : 0;
    inst->fallbackBytes = inst->model ? 0 : prepared->fallback.size() * 4;
    if (inst->sourceBytes)
        inst->source.buffer = makeBuffer(device, inst->sourceBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
    inst->upload = makeBuffer(device, inst->sourceBytes + inst->fallbackBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
    if (!inst->input.buffer || !inst->crop || !inst->output[0].buffer || !inst->output[1].buffer || !inst->mask[0].buffer ||
        !inst->mask[1].buffer || !inst->upload || (inst->sourceBytes && !inst->source.buffer)) {
        error_ = "swap tensor allocation failed";
        log::error("beauty-swap", error_);
        return false;
    }
    {
        void* mapped = nullptr;
        D3D12_RANGE none{0, 0};
        if (FAILED(inst->upload->Map(0, &none, &mapped)) || !mapped) { error_ = "swap upload map failed"; return false; }
        if (inst->sourceBytes) std::memcpy(mapped, prepared->source.data(), size_t(inst->sourceBytes));
        if (inst->fallbackBytes) std::memcpy(static_cast<uint8_t*>(mapped) + inst->sourceBytes, prepared->fallback.data(), size_t(inst->fallbackBytes));
        inst->upload->Unmap(0, nullptr);
    }
#if VEYRA_BEAUTY_HAS_ORT
    if (inst->model) {
        const auto& rt = ort::runtime();
        std::string error;
        inst->session = prepared->session;
        prepared->session = nullptr;
        inst->dmlDevice = prepared->dmlDevice;
        const auto tensor = [&](Instance::Tensor& t, const int64_t* shape, size_t dims, uint64_t bytes) {
            return ort::check(rt.dml->CreateGPUAllocationFromD3DResource(t.buffer.Get(), &t.allocation), "GPU allocation", &error) &&
                   ort::check(rt.api->CreateTensorWithDataAsOrtValue(inst->memory, t.allocation, size_t(bytes), shape, dims,
                                                                     ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &t.value), "tensor", &error);
        };
        const int64_t s = inst->size;
        const int64_t image[4] = {1, 3, s, s}, maskShape[4] = {1, 1, s, s}, emb[2] = {1, 512}, frame[4] = {1, 3, 256, 256};
        const bool sourceFrame = inst->contract.conditioning == SwapConditioning::SourceFrame;
        bool ok = ort::check(rt.api->CreateMemoryInfo("DML", OrtDeviceAllocator, 0, OrtMemTypeDefault, &inst->memory), "memory info", &error) &&
                  tensor(inst->input, image, 4, planeBytes * 3) &&
                  tensor(inst->source, sourceFrame ? frame : emb, sourceFrame ? 4 : 2, inst->sourceBytes);
        // One binding per output buffer: a run writes the buffer the post pass
        // is not reading.
        for (int o = 0; ok && o < 2; ++o)
            ok = tensor(inst->output[o], image, 4, planeBytes * 3) &&
                 (!inst->contract.hasMask || tensor(inst->mask[o], maskShape, 4, planeBytes)) &&
                 ort::check(rt.api->CreateIoBinding(inst->session, &inst->binding[o]), "IoBinding", &error) &&
                 ort::check(rt.api->BindInput(inst->binding[o], "target", inst->input.value), "bind target", &error) &&
                 ort::check(rt.api->BindInput(inst->binding[o], "source", inst->source.value), "bind source", &error) &&
                 ort::check(rt.api->BindOutput(inst->binding[o], "output", inst->output[o].value), "bind output", &error) &&
                 (!inst->contract.hasMask || ort::check(rt.api->BindOutput(inst->binding[o], "mask", inst->mask[o].value), "bind mask", &error));
        if (!ok) {
            error_ = "swap model binding failed: " + error;
            log::error("beauty-swap", error_);
            return false;
        }
        // Mask networks: their own input / output tensors, read and written on
        // the network queue only (a failure here costs the masks, not the swap).
        if (prepared->masks && maskPrep_.pso && maskResolve_.pso) {
            const auto& m = *prepared->masks;
            const auto buffer = [&](Instance::Tensor& t, const std::vector<int64_t>& shape) {
                uint64_t n = 4;
                for (auto d : shape) n *= uint64_t(d);
                t.buffer = makeBuffer(device, n, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
                return t.buffer && tensor(t, shape.data(), shape.size(), n);
            };
            bool masksOk = true;
            if (m.occluder.ready())
                masksOk = buffer(inst->occIn, m.occluder.inShape) && buffer(inst->occOut, m.occluder.outShape) &&
                          ort::check(rt.api->CreateIoBinding(m.occluder.session, &inst->occBinding), "IoBinding", &error) &&
                          ort::check(rt.api->BindInput(inst->occBinding, m.occluder.inName.c_str(), inst->occIn.value), "bind", &error) &&
                          ort::check(rt.api->BindOutput(inst->occBinding, m.occluder.outName.c_str(), inst->occOut.value), "bind", &error);
            if (masksOk && m.parser.ready())
                masksOk = buffer(inst->parserIn, m.parser.inShape) && buffer(inst->parserOut, m.parser.outShape) &&
                          ort::check(rt.api->CreateIoBinding(m.parser.session, &inst->parserBinding), "IoBinding", &error) &&
                          ort::check(rt.api->BindInput(inst->parserBinding, m.parser.inName.c_str(), inst->parserIn.value), "bind", &error) &&
                          ort::check(rt.api->BindOutput(inst->parserBinding, m.parser.outName.c_str(), inst->parserOut.value), "bind", &error);
            const uint64_t maskBytes = uint64_t(kFaceSize) * kFaceSize * 4;
            inst->maskRaw = makeBuffer(device, maskBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
            inst->maskTmp = makeBuffer(device, maskBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
            for (auto& slot : inst->maskSlot) slot = makeBuffer(device, maskBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
            masksOk = masksOk && inst->maskRaw && inst->maskTmp && inst->maskSlot[0] && inst->maskSlot[1] &&
                      clonePass(device, maskPrep_, 6, inst->maskPrep) && clonePass(device, maskResolve_, 12, inst->maskResolve);
            for (int o = 0; masksOk && o < 2; ++o)
                for (int k = 0; masksOk && k < 2; ++k)
                    masksOk = SUCCEEDED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&inst->maskAllocators[o][k]))) &&
                              SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, inst->maskAllocators[o][k].Get(), nullptr,
                                                                  IID_PPV_ARGS(&inst->maskLists[o][k]))) &&
                              SUCCEEDED(inst->maskLists[o][k]->Close());
            if (masksOk) {
                D3D12_SHADER_RESOURCE_VIEW_DESC none{};
                none.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
                none.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                none.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                none.Texture2D.MipLevels = 1;
                // Prep: set 0 -> occluder input, set 1 -> parser input (a missing
                // model's set is never dispatched).
                for (UINT k = 0; k < 2; ++k) {
                    stager_.stageSrv(nullptr, &none, inst->maskPrep.heap.Get(), k * 3);
                    rawUav(device, inst->input.buffer.Get(), cpuAt(inst->maskPrep, k * 3 + 1));
                    ID3D12Resource* dst = k == 0 ? inst->occIn.buffer.Get() : inst->parserIn.buffer.Get();
                    rawUav(device, dst ? dst : inst->maskRaw.Get(), cpuAt(inst->maskPrep, k * 3 + 2));
                }
                for (UINT o = 0; o < 2; ++o) {
                    stager_.stageSrv(nullptr, &none, inst->maskResolve.heap.Get(), o * 6);
                    rawUav(device, inst->occOut.buffer ? inst->occOut.buffer.Get() : inst->maskRaw.Get(), cpuAt(inst->maskResolve, o * 6 + 1));
                    rawUav(device, inst->parserOut.buffer ? inst->parserOut.buffer.Get() : inst->maskRaw.Get(), cpuAt(inst->maskResolve, o * 6 + 2));
                    rawUav(device, inst->maskRaw.Get(), cpuAt(inst->maskResolve, o * 6 + 3));
                    rawUav(device, inst->maskTmp.Get(), cpuAt(inst->maskResolve, o * 6 + 4));
                    rawUav(device, inst->maskSlot[o].Get(), cpuAt(inst->maskResolve, o * 6 + 5));
                }
                inst->masks = prepared->masks;
                inst->masksReady = true;
                inst->donorShape = prepared->donorShape;
                inst->donorLayout = prepared->donorLayout;
                inst->visReadback = makeBuffer(device, kVisStride * 2, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
                inst->stateCopy = makeBuffer(device, kVisStateBytes * 2, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, false);
                void* mapped = nullptr;
                D3D12_RANGE all{0, kVisStride * 2};
                if (inst->visReadback && SUCCEEDED(inst->visReadback->Map(0, &all, &mapped))) inst->visMapped = static_cast<const float*>(mapped);
            } else {
                log::warn("beauty-swap", "occlusion masks disabled: tensor or descriptor setup failed (" + error + ")");
            }
        }
        // Gate recognizer: crop tensor written by the embed pass on the graph
        // queue, embeddings bound on the network queue and copied to a small
        // readback (a failure keeps the CPU scorer).
        if (prepared->identity && prepared->identity->ready() && embed_.pso) {
            const auto& im = *prepared->identity;
            const uint64_t inBytes = uint64_t(im.batch) * 3 * 112 * 112 * 4, outBytes = uint64_t(im.batch) * 512 * 4;
            const int64_t inShape[4] = {int64_t(im.batch), 3, 112, 112}, outShape[2] = {int64_t(im.batch), 512};
            inst->idIn.buffer = makeBuffer(device, inBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
            inst->idOut.buffer = makeBuffer(device, outBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
            constexpr uint64_t metaBytes = uint64_t(kIdentityBatch) * kIdMetaRowBytes;
            inst->idReadback = makeBuffer(device, kIdMetaOffset + metaBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
            inst->idMeta = makeBuffer(device, metaBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
            bool idOk = inst->idIn.buffer && inst->idOut.buffer && inst->idReadback && inst->idMeta && tensor(inst->idIn, inShape, 4, inBytes) &&
                        tensor(inst->idOut, outShape, 2, outBytes) &&
                        ort::check(rt.api->CreateIoBinding(im.session, &inst->idBinding), "IoBinding", &error) &&
                        ort::check(rt.api->BindInput(inst->idBinding, im.inName.c_str(), inst->idIn.value), "bind", &error) &&
                        ort::check(rt.api->BindOutput(inst->idBinding, im.outName.c_str(), inst->idOut.value), "bind", &error) &&
                        clonePass(device, embed_, sets_ * 3, inst->embed) &&
                        SUCCEEDED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&inst->idAllocator))) &&
                        SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, inst->idAllocator.Get(), nullptr,
                                                            IID_PPV_ARGS(&inst->idList))) &&
                        SUCCEEDED(inst->idList->Close());
            if (idOk) {
                for (uint32_t set = 0; set < sets_; ++set) {
                    rawUav(device, inst->idIn.buffer.Get(), cpuAt(inst->embed, set * 3 + 1));
                    rawUav(device, inst->idMeta.Get(), cpuAt(inst->embed, set * 3 + 2));
                }
                inst->identity = prepared->identity;
                inst->identityReady = true;
                // Track requests: the tracker views are staged on first use (recordIdentity).
                if (select_.pso && sharp_.pso && clonePass(device, select_, 5, inst->select) && clonePass(device, sharp_, 3, inst->sharp)) {
                    rawUav(device, inst->idMeta.Get(), cpuAt(inst->select, 4));
                    // The mesh's points and flags (graph-lifetime tracker buffers, as for align).
                    D3D12_SHADER_RESOURCE_VIEW_DESC points{};
                    points.Format = DXGI_FORMAT_UNKNOWN;
                    points.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
                    points.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                    points.Buffer.StructureByteStride = 8;
                    points.Buffer.NumElements = meshLandmarks_ ? UINT(meshLandmarks_->GetDesc().Width / 8) : 1;
                    stager_.stageSrv(meshLandmarks_, &points, inst->select.heap.Get(), 2);
                    points.Buffer.NumElements = meshShapes_ ? UINT(meshShapes_->GetDesc().Width / 8) : 1;
                    stager_.stageSrv(meshShapes_, &points, inst->select.heap.Get(), 3);
                    D3D12_SHADER_RESOURCE_VIEW_DESC none{};
                    none.Format = DXGI_FORMAT_R32_TYPELESS;
                    none.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
                    none.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                    none.Buffer.NumElements = 1;
                    none.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
                    stager_.stageSrv(nullptr, &none, inst->sharp.heap.Get(), 0);
                    rawUav(device, inst->idIn.buffer.Get(), cpuAt(inst->sharp, 1));
                    rawUav(device, inst->idMeta.Get(), cpuAt(inst->sharp, 2));
                    inst->tracksReady = true;
                }
            } else {
                log::warn("beauty-swap", "GPU identity scorer disabled: tensor or descriptor setup failed (" + error + "); CPU scorer kept");
            }
        }
    }
#endif
    // Descriptor heaps of this instance (the previous instance's stay alive
    // with it until frames that used them are done).
    if (!clonePass(device, pack_, sets_ * 3, inst->pack) || !clonePass(device, stats_, 3, inst->statsTarget) ||
        !clonePass(device, stats_, 6, inst->statsSwapped) || !clonePass(device, post_, 12, inst->post)) {
        error_ = "swap descriptor heaps failed";
        return false;
    }
    for (uint32_t set = 0; set < sets_; ++set) {
        rawUav(device, inst->crop.Get(), cpuAt(inst->pack, set * 3 + 1));
        rawUav(device, state_.Get(), cpuAt(inst->pack, set * 3 + 2));
    }
    std::fill(packSources_.begin(), packSources_.end(), nullptr);
    std::fill(idSources_.begin(), idSources_.end(), nullptr);
    D3D12_SHADER_RESOURCE_VIEW_DESC nullTex{};
    nullTex.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    nullTex.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    nullTex.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    nullTex.Texture2D.MipLevels = 1;
    stager_.stageSrv(nullptr, &nullTex, inst->statsTarget.heap.Get(), 0);
    rawUav(device, inst->crop.Get(), cpuAt(inst->statsTarget, 1));
    rawUav(device, state_.Get(), cpuAt(inst->statsTarget, 2));
    for (UINT o = 0; o < 2; ++o) {
        stager_.stageSrv(nullptr, &nullTex, inst->statsSwapped.heap.Get(), o * 3);
        rawUav(device, inst->output[o].buffer.Get(), cpuAt(inst->statsSwapped, o * 3 + 1));
        rawUav(device, state_.Get(), cpuAt(inst->statsSwapped, o * 3 + 2));
        stager_.stageSrv(nullptr, &nullTex, inst->post.heap.Get(), o * 6);
        rawUav(device, inst->output[o].buffer.Get(), cpuAt(inst->post, o * 6 + 1));
        rawUav(device, inst->mask[o].buffer.Get(), cpuAt(inst->post, o * 6 + 2));
        pipeline::makeUav(device, face_.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, cpuAt(inst->post, o * 6 + 3));
        rawUav(device, state_.Get(), cpuAt(inst->post, o * 6 + 4));
        // Occlusion mask of this output (the network mask buffer stands in, unread, without one).
        rawUav(device, inst->masksReady ? inst->maskSlot[o].Get() : inst->mask[o].buffer.Get(), cpuAt(inst->post, o * 6 + 5));
    }
    retire(std::move(current_));
    current_ = std::move(inst);
    // A new pack or model: the head-shape reference starts over.
    shapeRef_.clear();
    shapeRatios_ = {};
    layoutRef_.clear();
    layoutWarp_ = {};
    layoutDirty_ = true;
    shapeSeenDone_ = 0;
    shapeFrozen_ = false;
    shapeLogged_ = false;
    shapeRejects_ = 0;
    // The previous instance's readback slots are not this instance's.
    outputDone_[0] = outputDone_[1] = 0;
    outputGen_[0] = outputGen_[1] = 0;
    outputTag_[0] = outputTag_[1] = 0;
    // The previous instance's outputs are not this model's: nothing usable
    // until a run of this instance finishes (the static face is ready at once).
    inflight_ = launchPending_ = false;
    latestOutput_ = current_->model ? -1 : 0;
    faceReady_ = false;
    error_.clear();
    log::info("beauty-swap", std::format("swap engine ready: {} ({}{}) {}", current_->label, current_->model ? "network" : "static source face",
                                         current_->model ? std::format(" {}x{}", current_->size, current_->size) : "", prepared->notes));
    return true;
}

void FaceSwapEngine::transition(ID3D12GraphicsCommandList* list, ID3D12Resource* resource, D3D12_RESOURCE_STATES& state,
                                D3D12_RESOURCE_STATES to) {
    if (state == to) return;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = resource;
    b.Transition.StateBefore = state;
    b.Transition.StateAfter = to;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    list->ResourceBarrier(1, &b);
    state = to;
}

void FaceSwapEngine::uavBarrier(ID3D12GraphicsCommandList* list, std::initializer_list<ID3D12Resource*> resources) {
    D3D12_RESOURCE_BARRIER b[6]{};
    UINT n = 0;
    for (auto* r : resources) {
        if (!r || n >= 6) continue;
        b[n].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        b[n].UAV.pResource = r;
        ++n;
    }
    if (n) list->ResourceBarrier(n, b);
}

bool FaceSwapEngine::pollNetwork() {
    readTimestamps();
    if (!inflight_ || !doneFence_ || doneFence_->GetCompletedValue() < inflightDone_) return false;
    inflight_ = false;
    latestOutput_ = int(inflightOutput_);
    latestGen_ = inflightGen_;
    ++netRuns_;
    // Formal cross-queue order for the graph's reads of this output (already
    // complete: a no-op wait on the GPU).
    queue_->Wait(doneFence_.Get(), inflightDone_);
    return true;
}

void FaceSwapEngine::readTimestamps() {
    // The timed run's resolve is complete once the done fence passed it (both
    // modes; never waits).
    if (!timedDone_ || !doneFence_ || doneFence_->GetCompletedValue() < timedDone_) return;
    timedDone_ = 0;
    if (netQueries_ && netQueryReadback_) {
        uint64_t* t = nullptr;
        D3D12_RANGE range{0, 16}, none{0, 0};
        if (SUCCEEDED(netQueryReadback_->Map(0, &range, reinterpret_cast<void**>(&t))) && t) {
            if (t[1] > t[0] && netFrequency_) {
                netGpuMs_ = double(t[1] - t[0]) * 1000.0 / double(netFrequency_);
                netGpuEma_ = netGpuEma_ <= 0.0 ? netGpuMs_ : netGpuEma_ * 0.8 + netGpuMs_ * 0.2;
            }
            netQueryReadback_->Unmap(0, &none);
        }
    }
}

void FaceSwapEngine::launchTimestamps(bool begin) {
    if (!netQueries_) return;
    auto& allocator = netAllocators_[begin ? 0 : 1];
    auto& list = netLists_[begin ? 0 : 1];
    // Only one run is in flight, and a launch waits for the last one to finish.
    if (FAILED(allocator->Reset()) || FAILED(list->Reset(allocator.Get(), nullptr))) return;
    list->EndQuery(netQueries_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, begin ? 0 : 1);
    if (!begin) list->ResolveQueryData(netQueries_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, netQueryReadback_.Get(), 0);
    if (FAILED(list->Close())) return;
    ID3D12CommandList* lists[] = {list.Get()};
    netQueue_->ExecuteCommandLists(1, lists);
}

bool FaceSwapEngine::recordPre(ID3D12GraphicsCommandList* list, pipeline::StateTracker& tracker, const Frame& frame) {
    ranThisFrame_ = false;
    preRecorded_ = false;
    launchPending_ = false;
    auto* inst = current_.get();
    if (!inst || !list || !frame.source || !frame.lockedId) return false;
    pollNetwork();
    // A new lock (or a seek / cut) starts a new generation: outputs of the
    // previous target are never pasted on this one.
    if (frame.reset || frame.lockedId != lastLockedId_) ++gen_;
    lastLockedId_ = frame.lockedId;
    const uint32_t set = frame.slot % sets_;
    if (packSources_[set] != frame.source) {
        // This set's previous frame is fenced by the ring before the slot is reused.
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Format = frame.source->GetDesc().Format;
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Texture2D.MipLevels = 1;
        stager_.stageSrv(frame.source, &srv, inst->pack.heap.Get(), set * 3);
        packSources_[set] = frame.source;
    }
    tracker.transition(list, frame.source, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    if (layoutDirty_) {
        // The feature-layout anchors (kSwapLayout), copied in when the calibration
        // changes. A small ring of upload buffers: a slot is reused only after
        // kLayoutUploads changes, long after the frame that read it finished.
        constexpr UINT64 bytes = (4 + kLayoutMaxAnchors * 4) * 4;
        auto& upload = layoutUploads_[layoutUploadNext_ % kLayoutUploads];
        if (!upload) upload = makeBuffer(device_, bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
        void* mapped = nullptr;
        D3D12_RANGE none{0, 0};
        if (upload && SUCCEEDED(upload->Map(0, &none, &mapped)) && mapped) {
            std::array<float, 4 + kLayoutMaxAnchors * 4> data{};
            const uint32_t count = layoutWarp_.valid ? layoutWarp_.count : 0u;
            std::memcpy(&data[0], &count, 4);
            data[1] = layoutWarp_.sigma;
            for (uint32_t i = 0; i < count; ++i)
                for (int k = 0; k < 4; ++k) data[4 + i * 4 + k] = layoutWarp_.anchor[i][size_t(k)];
            std::memcpy(mapped, data.data(), bytes);
            upload->Unmap(0, nullptr);
            transition(list, state_.Get(), stateState_, D3D12_RESOURCE_STATE_COPY_DEST);
            list->CopyBufferRegion(state_.Get(), uint64_t(kStateLayoutDword) * 4, upload.Get(), 0, bytes);
            ++layoutUploadNext_;
            layoutDirty_ = false;
        }
    }
    transition(list, state_.Get(), stateState_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (inst->uploadPending) {
        // One-time copy of the source conditioning (or the static face).
        ID3D12Resource* dst = inst->model ? inst->source.buffer.Get() : inst->output[0].buffer.Get();
        D3D12_RESOURCE_STATES s = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        transition(list, dst, s, D3D12_RESOURCE_STATE_COPY_DEST);
        list->CopyBufferRegion(dst, 0, inst->upload.Get(), 0, inst->model ? inst->sourceBytes : inst->fallbackBytes);
        transition(list, dst, s, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        inst->uploadPending = false;
    }
    // Align (every frame: the paste follows the face whatever the network does).
    {
        for (ID3D12Resource* r : {alignFaces_, meshLandmarks_, meshShapes_, alignKeypoints_})
            if (r) tracker.transition(list, r, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        uint32_t c[28]{};
        c[0] = frame.lockedId; c[1] = frame.width; c[2] = frame.height; c[3] = frame.reset ? 1u : 0u;
        c[4] = bits(frame.maxPose); c[5] = bits(frame.minConfidence); c[6] = bits(12.0f); c[7] = bits(0.35f);
        for (int i = 0; i < 10; ++i) c[8 + i] = bits(inst->tpl[size_t(i)]);
        c[18] = bits(0.15f);
        // Side-view fade (limits at the default pose tolerance; more tolerance
        // loosens them, less leaves them: the pose fade itself tightens then).
        const float loosen = std::max(frame.maxPose - 0.6f, 0.0f);
        const float meshLo = std::max(kSideMeshLo - kSideMeshTolerance * loosen, 0.02f);
        const float offLo = kSideOffLo + kSideOffTolerance * loosen;
        c[19] = sideFadeEnv_ && alignKeypoints_ ? 1u : 0u;
        c[20] = bits(kSideMaxAgeMs); c[21] = bits(meshLo); c[22] = bits(meshLo + (kSideMeshHi - kSideMeshLo));
        c[23] = bits(kSideWideLo); c[24] = bits(kSideWideHi); c[25] = bits(offLo); c[26] = bits(offLo + (kSideOffHi - kSideOffLo));
        align_.bind(list, reinterpret_cast<const float*>(c), gpuAt(align_, 0), gpuAt(align_, 4));
        list->Dispatch(1, 1, 1);
        uavBarrier(list, {state_.Get()});
    }
    preRecorded_ = true;
    lastHdr_ = frame.hdr;
    // Pack this frame's target crop (network normalisation; the static face
    // only needs it for the light statistics).
    const float mean[3] = {inst->contract.mean[0], inst->contract.mean[1], inst->contract.mean[2]};
    const float stddev[3] = {inst->contract.stddev[0], inst->contract.stddev[1], inst->contract.stddev[2]};
    {
        uint32_t c[12]{};
        c[0] = inst->size; c[1] = frame.width; c[2] = frame.height; c[3] = frame.hdr ? 1u : 0u;
        c[4] = bits(frame.workingToWhite);
        c[5] = bits(inst->model ? mean[0] : 0.0f); c[6] = bits(inst->model ? mean[1] : 0.0f); c[7] = bits(inst->model ? mean[2] : 0.0f);
        c[8] = bits(inst->model ? stddev[0] : 1.0f); c[9] = bits(inst->model ? stddev[1] : 1.0f); c[10] = bits(inst->model ? stddev[2] : 1.0f);
        inst->pack.bind(list, reinterpret_cast<const float*>(c), gpuAt(inst->pack, set * 3), gpuAt(inst->pack, set * 3 + 1));
        list->Dispatch((inst->size + 7) / 8, (inst->size + 7) / 8, 1);
        uavBarrier(list, {inst->crop.Get(), state_.Get()});
    }
    // Target statistics from the crop (value = tensor * std + mean), every frame:
    // the relight follows the scene's light at the frame rate.
    {
        uint32_t c[16]{};
        c[0] = inst->size; c[2] = 64; c[3] = frame.hdr ? 1u : 0u;
        c[4] = bits(stddev[0]); c[5] = bits(stddev[1]); c[6] = bits(stddev[2]);
        c[7] = bits(mean[0]); c[8] = bits(mean[1]); c[9] = bits(mean[2]);
        c[10] = bits(inst->ellipse[0]); c[11] = bits(inst->ellipse[1]); c[12] = bits(inst->ellipse[2]); c[13] = bits(inst->ellipse[3]);
        if (!inst->model) { c[4] = c[5] = c[6] = bits(1.0f); c[7] = c[8] = c[9] = 0; }
        c[1] = 0;
        inst->statsTarget.bind(list, reinterpret_cast<const float*>(c), gpuAt(inst->statsTarget, 0), gpuAt(inst->statsTarget, 1));
        list->Dispatch(8, 8, 1);
        uavBarrier(list, {state_.Get()});
        c[1] = 1;
        inst->statsTarget.bind(list, reinterpret_cast<const float*>(c), gpuAt(inst->statsTarget, 0), gpuAt(inst->statsTarget, 1));
        list->Dispatch(1, 1, 1);
        uavBarrier(list, {state_.Get()});
    }
    ranThisFrame_ = true;
    if (!inst->model) return false;
    // Start a run? Offline: every frame (same-frame result). Realtime: when
    // none is in flight, every runEvery_ frames, and within the duty cap
    // (measured GPU time / maxDuty between starts, so a slow network leaves
    // the frame its GPU share).
    bool async = netQueue_ && !forceSync_ && (frame.async || forceAsync_);
    if (frame.reset) frameCounterSinceRun_ = 0;
    ++frameCounterSinceRun_;
    // The first run of a generation (new lock, seek, cut) is same-frame even
    // in realtime: no frame of the new target goes out without a swap. A run
    // of the previous generation still in flight is taken first (GPU-side).
    const bool fresh = latestOutput_ < 0 || latestGen_ != gen_;
    if (async && fresh) async = false;
    launchAsync_ = async;
    if (async) {
        if (inflight_) return false;
        if (frameCounterSinceRun_ < runEvery_) return false;
        const double sinceMs = std::chrono::duration<double, std::milli>(Clock::now() - lastLaunch_).count();
        if (netGpuEma_ > 0.0 && sinceMs < netGpuEma_ / maxDuty_) return false;
        launchOutput_ = latestOutput_ == 0 ? 1u : 0u;
    } else {
        if (inflight_) {
            // A realtime run still in flight: take it first (GPU-side wait) so
            // the two outputs never overlap.
            queue_->Wait(doneFence_.Get(), inflightDone_);
            inflight_ = false;
            latestOutput_ = int(inflightOutput_);
            latestGen_ = inflightGen_;
            ++netRuns_;
        }
        launchOutput_ = latestOutput_ == 0 ? 1u : 0u;
    }
    // The network reads its own input buffer: the crop goes there only when a
    // run starts (a run in flight keeps reading a stable input).
    D3D12_RESOURCE_STATES inState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS, cropState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    transition(list, inst->input.buffer.Get(), inState, D3D12_RESOURCE_STATE_COPY_DEST);
    transition(list, inst->crop.Get(), cropState, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->CopyBufferRegion(inst->input.buffer.Get(), 0, inst->crop.Get(), 0, uint64_t(inst->size) * inst->size * 12);
    transition(list, inst->input.buffer.Get(), inState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    transition(list, inst->crop.Get(), cropState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (inst->stateCopy) {
        // This frame's align result for the run's mask readback (swapState).
        transition(list, state_.Get(), stateState_, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyBufferRegion(inst->stateCopy.Get(), uint64_t(launchOutput_ & 1u) * kVisStateBytes, state_.Get(), 0, kVisStateBytes);
        transition(list, state_.Get(), stateState_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    launchTag_ = frame.tag;
    frameCounterSinceRun_ = 0;
    launchPending_ = true;
    return true;
}

void FaceSwapEngine::launchLoop() {
#if VEYRA_BEAUTY_HAS_ORT
    for (;;) {
        NetJob job;
        {
            std::unique_lock lock(netMutex_);
            netCv_.wait(lock, [&] { return netStop_ || !netJobs_.empty(); });
            if (netJobs_.empty()) return;   // stop requested and nothing left
            job = std::move(netJobs_.front());
            netJobs_.pop_front();
        }
        if (job.identity) { runIdentityJob(job); continue; }
        const auto started = Clock::now();
        netQueue_->Wait(launchFence_.Get(), job.launchValue);
        if (job.timed) launchTimestamps(true);
        std::string error;
        if (!ort::check(ort::runtime().api->RunWithBinding(job.instance->session, nullptr, job.instance->binding[job.output]),
                        "RunWithBinding", &error)) {
            static int failures = 0;
            if (failures++ < 3) log::error("beauty-swap", "swap network run failed: " + error);
        }
        if (job.instance->masksReady) runMasks(*job.instance, job.output, job.doneValue);
        if (job.timed) launchTimestamps(false);
        if (testDelayMs_) {
            // Test hook: a network this much slower (the frame must not notice).
            const uint64_t v = ++delayValue_;
            netQueue_->Wait(delayFence_.Get(), v);
            std::thread([fence = delayFence_, v, ms = testDelayMs_] {
                std::this_thread::sleep_for(std::chrono::milliseconds(ms));
                fence->Signal(v);
            }).detach();
        }
        // Signalled even after a failed run: the graph queue may wait for it.
        netQueue_->Signal(doneFence_.Get(), job.doneValue);
        const double ms = msSince(started);
        lastRunMs_ = ms;
        if (ms > 30.0) {
            // Recording a DirectML run normally takes about a millisecond; a long
            // one is ONNX Runtime waiting on the GPU (only the network waits).
            static int slowLogs = 0;
            if (slowLogs++ < 4) log::info("beauty-swap", std::format("network launch thread waited {:.1f} ms inside the run ({})", ms, job.realtime ? "realtime" : "same frame"));
        }
    }
#endif
}

// ---- gate identity on the network queue ---------------------------------------

bool FaceSwapEngine::identityReady() const {
    return current_ && current_->identityReady && netQueue_ && idDoneFence_ && launchFence_;
}

bool FaceSwapEngine::identityTracksReady() const {
    return identityReady() && current_->tracksReady;
}

bool FaceSwapEngine::recordIdentity(ID3D12GraphicsCommandList* list, pipeline::StateTracker& tracker, ID3D12Resource* source,
                                    uint32_t width, uint32_t height, float workingToWhite, uint32_t slot,
                                    const std::vector<IdentityCrop>& crops) {
    if (!identityReady() || identityBusy() || !list || !source || crops.empty() || !width || !height) return false;
    auto& inst = *current_;
    const uint32_t set = slot % sets_;
    if (idSources_[set] != source) {
        // This set's previous frame is fenced by the ring before the slot is reused.
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Format = source->GetDesc().Format;
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Texture2D.MipLevels = 1;
        stager_.stageSrv(source, &srv, inst.embed.heap.Get(), set * 3);
        idSources_[set] = source;
    }
    tracker.transition(list, source, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    const uint32_t rows = std::min<uint32_t>(uint32_t(crops.size()), inst.identity->batch);
    idTracks_.assign(rows, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t c[12]{};
        for (int i = 0; i < 6; ++i) c[i] = bits(crops[r].invM[size_t(i)]);
        c[6] = width; c[7] = height; c[8] = bits(workingToWhite); c[9] = r * 3u * 112u * 112u * 4u;
        inst.embed.bind(list, reinterpret_cast<const float*>(c), gpuAt(inst.embed, set * 3), gpuAt(inst.embed, set * 3 + 1));
        list->Dispatch(14, 14, 1);
        idTracks_[r] = crops[r].trackId;
    }
    uavBarrier(list, {inst.idIn.buffer.Get()});
    idInstance_ = current_;
    idSelfDescribing_ = false;
    idRecorded_ = true;
    idRecordedFrame_ = frame_;
    return true;
}

bool FaceSwapEngine::recordIdentity(ID3D12GraphicsCommandList* list, pipeline::StateTracker& tracker, ID3D12Resource* source,
                                    uint32_t width, uint32_t height, float workingToWhite, uint32_t slot, ID3D12Resource* faces,
                                    ID3D12Resource* keypoints, const std::vector<uint32_t>& ids, uint32_t knownMaxId, bool firstAhead) {
    if (!identityTracksReady() || identityBusy() || !list || !source || !faces || !keypoints || !width || !height) return false;
    auto& inst = *current_;
    const uint32_t set = slot % sets_;
    if (idSources_[set] != source) {
        // This set's previous frame is fenced by the ring before the slot is reused.
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Format = source->GetDesc().Format;
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Texture2D.MipLevels = 1;
        stager_.stageSrv(source, &srv, inst.embed.heap.Get(), set * 3);
        idSources_[set] = source;
    }
    if (inst.selectFaces != faces || inst.selectKeypoints != keypoints) {
        // The tracker's buffers live as long as the graph: staged once per instance,
        // before any frame used these views.
        D3D12_SHADER_RESOURCE_VIEW_DESC structured{};
        structured.Format = DXGI_FORMAT_UNKNOWN;
        structured.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        structured.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        structured.Buffer.StructureByteStride = 64;
        structured.Buffer.NumElements = UINT(faces->GetDesc().Width / 64);
        stager_.stageSrv(faces, &structured, inst.select.heap.Get(), 0);
        structured.Buffer.NumElements = UINT(keypoints->GetDesc().Width / 64);
        stager_.stageSrv(keypoints, &structured, inst.select.heap.Get(), 1);
        inst.selectFaces = faces;
        inst.selectKeypoints = keypoints;
    }
    tracker.transition(list, source, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    tracker.transition(list, faces, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    tracker.transition(list, keypoints, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    const uint32_t rows = std::min<uint32_t>(inst.identity->batch, kIdentityBatch);
    // 1. Rows: which tracks, their crop transforms and measurements.
    {
        uint32_t c[20]{};
        for (size_t i = 0; i < ids.size() && i < kIdentityBatch; ++i) c[i] = ids[i];
        c[4] = knownMaxId; c[5] = rows; c[6] = width; c[7] = height;
        const auto tpl = faceSwapTemplate(112.0f);   // image-left eye, image-right eye, nose, mouth corners (YuNet order)
        for (size_t k = 0; k < 5; ++k) { c[8 + k * 2] = bits(tpl[k][0]); c[9 + k * 2] = bits(tpl[k][1]); }
        // Mesh points need the mesh buffers (null views read as no mesh).
        c[18] = idMeshPoints_ && meshLandmarks_ && meshShapes_ ? 1u : 0u;
        c[19] = firstAhead && !ids.empty() && ids[0] != 0 ? 1u : 0u;
        if (c[18]) {
            tracker.transition(list, meshLandmarks_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            tracker.transition(list, meshShapes_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        }
        inst.select.bind(list, reinterpret_cast<const float*>(c), gpuAt(inst.select, 0), gpuAt(inst.select, 4));
        list->Dispatch(1, 1, 1);
        uavBarrier(list, {inst.idMeta.Get()});
    }
    // 2. The crops (a row without a track becomes zeros).
    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t c[12]{};
        c[6] = width; c[7] = height; c[8] = bits(workingToWhite); c[9] = r * 3u * 112u * 112u * 4u;
        c[10] = r; c[11] = 1u;
        inst.embed.bind(list, reinterpret_cast<const float*>(c), gpuAt(inst.embed, set * 3), gpuAt(inst.embed, set * 3 + 1));
        list->Dispatch(14, 14, 1);
    }
    uavBarrier(list, {inst.idIn.buffer.Get()});
    // 3. Sharpness of each crop into its row.
    {
        uint32_t c[4]{rows, 0u, 0u, 0u};
        inst.sharp.bind(list, reinterpret_cast<const float*>(c), gpuAt(inst.sharp, 0), gpuAt(inst.sharp, 1));
        list->Dispatch(rows, 1, 1);
        uavBarrier(list, {inst.idMeta.Get(), inst.idIn.buffer.Get()});
    }
    idTracks_.clear();
    idInstance_ = current_;
    idSelfDescribing_ = true;
    idRecorded_ = true;
    idRecordedFrame_ = frame_;
    return true;
}

void FaceSwapEngine::runIdentity() {
    if (!idRecorded_ || !idInstance_) return;
    idRecorded_ = false;
    queue_->Signal(launchFence_.Get(), ++launchValue_);
    NetJob job;
    job.instance = idInstance_;
    job.launchValue = launchValue_;
    job.doneValue = ++idDoneValue_;
    job.identity = true;
    {
        std::lock_guard lock(netMutex_);
        netJobs_.push_back(std::move(job));
    }
    netCv_.notify_one();
    idInflight_ = true;
    idInflightDone_ = idDoneValue_;
}

void FaceSwapEngine::runIdentityJob(const NetJob& job) {
#if VEYRA_BEAUTY_HAS_ORT
    // Launch thread. One request at a time: the copy list's previous use is
    // fenced (takeIdentity saw it done) before the frame records the next one.
    auto& inst = *job.instance;
    netQueue_->Wait(launchFence_.Get(), job.launchValue);
    std::string error;
    bool ok = ort::check(ort::runtime().api->RunWithBinding(inst.identity->session, nullptr, inst.idBinding), "identity run", &error);
    if (!ok) {
        static int failures = 0;
        if (failures++ < 3) log::error("beauty-swap", "identity scorer run failed: " + error);
    }
    bool copied = false;
    if (ok && SUCCEEDED(inst.idAllocator->Reset()) && SUCCEEDED(inst.idList->Reset(inst.idAllocator.Get(), nullptr))) {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition = {inst.idOut.buffer.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE};
        inst.idList->ResourceBarrier(1, &b);
        inst.idList->CopyBufferRegion(inst.idReadback.Get(), 0, inst.idOut.buffer.Get(), 0, uint64_t(inst.identity->batch) * 512 * 4);
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
        inst.idList->ResourceBarrier(1, &b);
        // The request's row descriptions travel with its embeddings (the graph
        // queue wrote them before the launch fence this queue waited on).
        b.Transition = {inst.idMeta.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE};
        inst.idList->ResourceBarrier(1, &b);
        inst.idList->CopyBufferRegion(inst.idReadback.Get(), kIdMetaOffset, inst.idMeta.Get(), 0, uint64_t(kIdentityBatch) * kIdMetaRowBytes);
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
        inst.idList->ResourceBarrier(1, &b);
        if (SUCCEEDED(inst.idList->Close())) {
            ID3D12CommandList* lists[] = {inst.idList.Get()};
            netQueue_->ExecuteCommandLists(1, lists);
            copied = true;
        }
    }
    // Always signal (the frame never waits on a request that cannot finish), but
    // a failed request yields no results: the readback still holds the last ones.
    if (!copied) idFailed_ = true;
    netQueue_->Signal(idDoneFence_.Get(), job.doneValue);
#else
    (void)job;
#endif
}

bool FaceSwapEngine::takeIdentity(std::vector<IdentityResult>& out) {
    out.clear();
    if (!idInflight_ || !idDoneFence_ || idDoneFence_->GetCompletedValue() < idInflightDone_) return false;
    idInflight_ = false;
    ++idRuns_;
    auto inst = std::move(idInstance_);
    if (idFailed_.exchange(false) || !inst || !inst->idReadback) return false;
    if (idSelfDescribing_) {
        // Track request: every row names its track (0: unused) and carries its
        // own measurements, all from the one readback of this request.
        const uint32_t rows = std::min<uint32_t>(inst->identity->batch, kIdentityBatch);
        const uint8_t* data = nullptr;
        D3D12_RANGE range{0, SIZE_T(kIdMetaOffset + uint64_t(kIdentityBatch) * kIdMetaRowBytes)}, none{0, 0};
        if (FAILED(inst->idReadback->Map(0, &range, reinterpret_cast<void**>(const_cast<uint8_t**>(&data)))) || !data) return false;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t* meta = data + kIdMetaOffset + size_t(r) * kIdMetaRowBytes;
            uint32_t id = 0, points = 0;
            float m[3]{};
            std::memcpy(&id, meta, 4);
            std::memcpy(m, meta + 4, sizeof(m));
            std::memcpy(&points, meta + 44, 4);
            if (id == 0) continue;
            IdentityResult result;
            result.trackId = id;
            std::memcpy(result.embedding.data(), data + size_t(r) * 512 * 4, 512 * 4);
            result.eyeRatio = m[0];
            result.facePx = m[1];
            result.sharpness = m[2];
            result.meshPoints = points == 1u;
            out.push_back(result);
        }
        inst->idReadback->Unmap(0, &none);
        return true;
    }
    const uint32_t rows = std::min<uint32_t>(uint32_t(idTracks_.size()), inst->identity->batch);
    const float* data = nullptr;
    D3D12_RANGE range{0, SIZE_T(rows) * 512 * 4}, none{0, 0};
    if (FAILED(inst->idReadback->Map(0, &range, reinterpret_cast<void**>(const_cast<float**>(&data)))) || !data) return false;
    out.resize(rows);
    for (uint32_t r = 0; r < rows; ++r) {
        out[r].trackId = idTracks_[r];
        std::memcpy(out[r].embedding.data(), data + size_t(r) * 512, 512 * 4);
    }
    inst->idReadback->Unmap(0, &none);
    return true;
}

int FaceSwapEngine::newestReadableOutput(uint64_t after, bool currentGeneration) const {
    // Same-frame runs are only GPU-ordered, and the newest one has usually not
    // finished when the next frame records: the newest slot whose run's done
    // fence passed on the CPU side.
    if (!doneFence_) return -1;
    const uint64_t completed = doneFence_->GetCompletedValue();
    int best = -1;
    for (int o = 0; o < 2; ++o) {
        const uint64_t done = outputDone_[o];
        if (done == 0 || done <= after || done > completed) continue;
        if (currentGeneration && outputGen_[o] != gen_) continue;
        if (best < 0 || done > outputDone_[best]) best = o;
    }
    return best;
}

float FaceSwapEngine::faceVisibility() const {
    const auto* inst = current_.get();
    if (!inst || !inst->masksReady || !inst->visMapped) return -1.0f;
    const int o = newestReadableOutput(0, true);
    if (o < 0) return -1.0f;
    const float* v = inst->visMapped + size_t(o) * (kVisStride / 4);
    return v[1] > 0.0f ? std::clamp(v[0] / v[1], 0.0f, 1.0f) : -1.0f;
}

bool FaceSwapEngine::swapState(SwapState& out) const {
    out = SwapState{};
    const auto* inst = current_.get();
    if (!inst || !inst->masksReady || !inst->visMapped || !inst->stateCopy) return false;
    const int o = newestReadableOutput(0, false);
    if (o < 0 || !outputTag_[o]) return false;
    const float* v = inst->visMapped + size_t(o) * (kVisStride / 4) + kVisStateDword;
    uint32_t valid = 0;
    std::memcpy(&valid, v, 4);   // kSwapValid (uint)
    out.tag = outputTag_[o];
    out.valid = valid != 0u;
    out.fade = std::isfinite(v[2]) ? v[2] : 0.0f;   // kSwapFade
    // BeautySwapCommon.hlsli kSwapYaw (22), kSwapPoints (28), kSwapEyeRatio (38),
    // kSwapSideFade (39), kSwapDetScore (40), kSwapBox (42), kSwapMeshScore (46),
    // kSwapEyeMouth (47), kSwapDetPoints (48).
    out.yaw = std::isfinite(v[22]) ? v[22] : 0.0f;
    out.eyeRatio = v[38] > -999.0f ? v[38] : std::numeric_limits<float>::quiet_NaN();
    out.sideFade = std::isfinite(v[39]) ? v[39] : 1.0f;
    out.detectorScore = v[40];
    out.meshScore = std::isfinite(v[46]) ? v[46] : 0.0f;
    out.eyeMouth = v[47] > -999.0f ? v[47] : std::numeric_limits<float>::quiet_NaN();
    for (int i = 0; i < 4; ++i) out.box[size_t(i)] = v[42 + i];
    for (int i = 0; i < 10; ++i) { out.points[size_t(i)] = v[28 + i]; out.detectorPoints[size_t(i)] = v[48 + i]; }
    return true;
}

bool FaceSwapEngine::shapeTransfer(ShapeTransfer& out) {
    out = ShapeTransfer{};
    const auto* inst = current_.get();
    if (!inst || !inst->donorShape) return false;
    out.cx = inst->shapeCx;
    out.eyeY = inst->shapeEyeY;
    out.mouthY = inst->shapeMouthY;
    const int slot = !shapeFrozen_ && inst->visMapped ? newestReadableOutput(shapeSeenDone_, false) : -1;
    if (slot >= 0) {
        {
            shapeSeenDone_ = outputDone_[slot];
            const float* v = inst->visMapped + size_t(slot) * (kVisStride / 4);
            const float visible = v[1] > 0.0f ? v[0] / v[1] : -1.0f;
            if (visible < 0.85f && shapeRejects_ < 4) {
                ++shapeRejects_;
                log::info("beauty-swap", std::format("head shape sample skipped: visible {:.2f}", visible));
            }
            // Only an uncovered, frontal target calibrates the reference.
            if (visible >= 0.85f) {
                FaceSwapShapeProfile p;
                p.cx = inst->shapeCx;
                for (int r = 0; r < kShapeRows; ++r) {
                    const float l = v[64 + r], rr = v[128 + r];
                    p.left[size_t(r)] = l;
                    p.right[size_t(r)] = rr;
                    p.valid[size_t(r)] = std::isfinite(l) && std::isfinite(rr) && l >= 0.0f && rr - l >= 0.05f && rr <= 1.0f ? 1 : 0;
                }
                p.chin = std::isfinite(v[192]) ? v[192] : -1.0f;
                const bool frontal = faceSwapShapeFrontal(p, inst->shapeCx);
                if (shapeRejects_ < 4 && (!frontal || shapeRef_.samples == 0)) {
                    ++shapeRejects_;
                    int rows = 0;
                    double off = 0.0;
                    for (int r = 0; r < kShapeRows; ++r)
                        if (p.valid[size_t(r)]) { ++rows; off += 0.5 * (p.left[size_t(r)] + p.right[size_t(r)]) - inst->shapeCx; }
                    log::info("beauty-swap", std::format("head shape sample: visible {:.2f}, {} rows, mean centre offset {:.3f}, chin {:.3f}, frontal {}",
                                                         visible, rows, rows ? off / rows : 0.0, p.chin, frontal));
                }
                if (frontal && shapeRef_.samples < FaceSwapShapeReference::kMaxSamples && inst->donorLayout.valid()) {
                    const FaceSwapLayout live = faceSwapLayoutFromSums(v + 200);
                    if (layoutRef_.add(live) && layoutRef_.samples >= FaceSwapShapeReference::kMinSamples) {
                        const FaceSwapLayout mean = layoutRef_.mean();
                        layoutWarp_ = faceSwapLayoutWarp(inst->donorLayout, mean);
                        layoutDirty_ = true;
                        if (layoutWarp_.valid && (layoutRef_.samples == FaceSwapShapeReference::kMinSamples ||
                                                  layoutRef_.samples + 1 >= FaceSwapShapeReference::kMaxSamples)) {
                            const auto& d = inst->donorLayout;
                            log::info("beauty-swap", std::format(
                                "feature layout ({} target samples): {} anchors, largest shift {:.4f}; eye spacing donor {:.3f} target {:.3f}, "
                                "eye row {:.3f}/{:.3f}, nose bottom {:.3f}/{:.3f} width {:.3f}/{:.3f}, mouth row {:.3f}/{:.3f} width {:.3f}/{:.3f}",
                                layoutRef_.samples, layoutWarp_.count, layoutWarp_.maxShift, d.f[3].mx - d.f[2].mx, mean.f[3].mx - mean.f[2].mx,
                                0.5f * (d.f[2].my + d.f[3].my), 0.5f * (mean.f[2].my + mean.f[3].my), d.f[4].my + 1.7f * d.f[4].sy,
                                mean.f[4].my + 1.7f * mean.f[4].sy, d.f[4].sx, mean.f[4].sx, d.f[5].my, mean.f[5].my, d.f[5].sx, mean.f[5].sx));
                        }
                    }
                }
                if (frontal && shapeRef_.add(p)) {
                    shapeRatios_ = faceSwapShapeRatios(*inst->donorShape, shapeRef_, inst->shapeMouthY);
                    if (shapeRef_.samples >= FaceSwapShapeReference::kMaxSamples) shapeFrozen_ = true;
                    if (shapeRatios_.valid && (!shapeLogged_ || shapeFrozen_)) {
                        shapeLogged_ = true;
                        std::string bins;
                        for (float w : shapeRatios_.width) bins += std::format(" {:.2f}", w);
                        // Both outlines per 4th row, relative to their widest row (diagnostics).
                        std::string donorRows, targetRows;
                        float dMax = 0.0f, tMax = 0.0f;
                        const auto& ds = *inst->donorShape;
                        for (int r = 0; r < kShapeRows; ++r) {
                            const auto i = size_t(r);
                            if (ds.valid[i]) dMax = std::max(dMax, faceSwapShapeWidth(ds, r));
                            if (shapeRef_.count[i]) tMax = std::max(tMax, float(shapeRef_.width[i] / shapeRef_.count[i]));
                        }
                        for (int r = 2; r < kShapeRows; r += 4) {
                            const auto i = size_t(r);
                            donorRows += ds.valid[i] && dMax > 0.0f ? std::format(" {:.2f}", faceSwapShapeWidth(ds, r) / dMax) : std::string(" -");
                            targetRows += shapeRef_.count[i] && tMax > 0.0f ? std::format(" {:.2f}", float(shapeRef_.width[i] / shapeRef_.count[i]) / tMax) : std::string(" -");
                        }
                        log::info("beauty-swap", std::format("head shape {} ({} target samples): width ratio per row{}, chin {:.2f}; donor outline{} (chin {:.3f}), target outline{} (chin {:.3f})",
                                                             shapeFrozen_ ? "calibrated" : "measuring", shapeRef_.samples, bins, shapeRatios_.chin,
                                                             donorRows, ds.chin, targetRows,
                                                             shapeRef_.chinCount ? shapeRef_.chin / shapeRef_.chinCount : -1.0));
                    }
                }
            }
        }
    }
    out.width = shapeRatios_.width;
    out.chin = shapeRatios_.chin;
    out.valid = shapeRatios_.valid;
    return out.valid;
}

void FaceSwapEngine::runMasks(Instance& inst, uint32_t o, uint64_t doneValue) {
#if VEYRA_BEAUTY_HAS_ORT
    // Launch thread only. Slot o's lists were last recorded by the job two
    // launches back; in same-frame mode that one may still be queued on the
    // GPU, so wait for it here (the frame never waits on this thread).
    if (inst.maskUse[o] && doneFence_->GetCompletedValue() < inst.maskUse[o]) {
        HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (event && SUCCEEDED(doneFence_->SetEventOnCompletion(inst.maskUse[o], event))) WaitForSingleObject(event, 2000);
        if (event) CloseHandle(event);
        // Still in flight after the timeout: resetting its allocators now would be
        // undefined; this run keeps the slot's previous masks instead.
        if (doneFence_->GetCompletedValue() < inst.maskUse[o]) {
            static int stalls = 0;
            if (stalls++ < 3) log::warn("beauty-swap", "mask slot still in flight after 2 s; masks skipped for this run");
            return;
        }
    }
    inst.maskUse[o] = doneValue;
    const auto& m = *inst.masks;
    const auto& rt = ort::runtime();
    const auto record = [&](int k, const auto& body) {
        auto& allocator = inst.maskAllocators[o][k];
        auto& list = inst.maskLists[o][k];
        if (FAILED(allocator->Reset()) || FAILED(list->Reset(allocator.Get(), nullptr))) return false;
        body(list.Get());
        if (FAILED(list->Close())) return false;
        ID3D12CommandList* lists[] = {list.Get()};
        netQueue_->ExecuteCommandLists(1, lists);
        return true;
    };
    const bool prepared = record(0, [&](ID3D12GraphicsCommandList* list) {
        for (uint32_t k = 0; k < 2; ++k) {
            if (k == 0 ? !m.occluder.ready() : !m.parser.ready()) continue;
            const uint32_t side = k == 0 ? 256u : 512u;
            uint32_t c[12]{};
            c[0] = inst.size; c[1] = k; c[2] = side;
            for (int i = 0; i < 3; ++i) { c[4 + i] = bits(inst.contract.mean[i]); c[8 + i] = bits(inst.contract.stddev[i]); }
            inst.maskPrep.bind(list, reinterpret_cast<const float*>(c), gpuAt(inst.maskPrep, k * 3), gpuAt(inst.maskPrep, k * 3 + 1));
            list->Dispatch((side + 7) / 8, (side + 7) / 8, 1);
        }
    });
    if (!prepared) return;
    std::string error;
    if (m.occluder.ready() && !ort::check(rt.api->RunWithBinding(m.occluder.session, nullptr, inst.occBinding), "occluder run", &error)) {
        static int failures = 0;
        if (failures++ < 3) log::error("beauty-swap", "occluder run failed: " + error);
    }
    if (m.parser.ready() && !ort::check(rt.api->RunWithBinding(m.parser.session, nullptr, inst.parserBinding), "parser run", &error)) {
        static int failures = 0;
        if (failures++ < 3) log::error("beauty-swap", "face parser run failed: " + error);
    }
    record(1, [&](ID3D12GraphicsCommandList* list) {
        // Mode 4 (the outline profile) only while the head-shape reference is
        // still collecting; once it is frozen nothing reads those slots.
        const uint32_t modes = inst.donorShape && m.parser.ready() && !shapeFrozen_.load() ? 5u : 4u;
        for (uint32_t mode = 0; mode < modes; ++mode) {
            uint32_t c[16]{};
            c[0] = mode; c[1] = m.occluder.ready() ? 1u : 0u; c[2] = m.parser.ready() ? 1u : 0u;
            c[3] = m.parserSize; c[4] = m.parserClasses;
            for (int i = 0; i < 4; ++i) c[8 + i] = bits(inst.ellipse[size_t(i)]);
            c[12] = bits(inst.shapeCx); c[13] = bits(inst.shapeMouthY);
            inst.maskResolve.bind(list, reinterpret_cast<const float*>(c), gpuAt(inst.maskResolve, o * 6), gpuAt(inst.maskResolve, o * 6 + 1));
            list->Dispatch(mode >= 3 ? 1 : kFaceSize / 8, mode >= 3 ? 1 : kFaceSize / 8, 1);
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;   // all UAV traffic of this list
            list->ResourceBarrier(1, &b);
        }
        if (inst.visReadback) {
            // The visible share (8 bytes) for this output slot, read by the
            // frame once the done fence passed (persistently mapped).
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition = {inst.maskTmp.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            D3D12_RESOURCE_STATE_COPY_SOURCE};
            list->ResourceBarrier(1, &b);
            // With the swap state riding along, the resolve's data stops short
            // of its dwords (the two copies never overlap).
            list->CopyBufferRegion(inst.visReadback.Get(), uint64_t(o) * kVisStride, inst.maskTmp.Get(), 0,
                                   inst.stateCopy ? kVisStateDword * 4 : kVisStride);
            std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
            list->ResourceBarrier(1, &b);
            // The launch frame's swap state (dwords the resolve leaves unused).
            if (inst.stateCopy)
                list->CopyBufferRegion(inst.visReadback.Get(), uint64_t(o) * kVisStride + kVisStateDword * 4, inst.stateCopy.Get(),
                                       uint64_t(o) * kVisStateBytes, kVisStateBytes);
        }
    });
#else
    (void)inst; (void)o; (void)doneValue;
#endif
}

bool FaceSwapEngine::run() {
#if VEYRA_BEAUTY_HAS_ORT
    auto* inst = current_.get();
    if (!inst || !inst->model || !launchPending_) return false;
    launchPending_ = false;
    const auto started = Clock::now();
    std::string error;
    OrtIoBinding* binding = inst->binding[launchOutput_];
    if (!netQueue_) {
        // Same-frame on the graph queue (no network queue on this device).
        if (!ort::check(ort::runtime().api->RunWithBinding(inst->session, nullptr, binding), "RunWithBinding", &error)) {
            static int failures = 0;
            if (failures++ < 3) log::error("beauty-swap", "swap network run failed: " + error);
            return false;
        }
        latestOutput_ = int(launchOutput_);
        latestGen_ = gen_;
        ++netRuns_;
        lastRunMs_ = msSince(started);
        return true;
    }
    // Graph work so far (the crop -> input copy) before the network starts;
    // the launch thread makes the network queue wait for it.
    queue_->Signal(launchFence_.Get(), ++launchValue_);
    NetJob job;
    job.instance = current_;
    job.output = launchOutput_;
    job.launchValue = launchValue_;
    job.doneValue = ++doneValue_;
    outputDone_[launchOutput_ & 1u] = job.doneValue;
    outputGen_[launchOutput_ & 1u] = gen_;
    outputTag_[launchOutput_ & 1u] = launchTag_;
    job.realtime = launchAsync_;
    // Timestamps only when the previous timed run was read and every earlier
    // run (and its lists) finished.
    job.timed = netQueries_ && !timedDone_ && doneFence_->GetCompletedValue() + 1 >= job.doneValue;
    if (job.timed) timedDone_ = job.doneValue;
    inst->lastDone = job.doneValue;
    lastLaunch_ = Clock::now();
    {
        std::lock_guard lock(netMutex_);
        netJobs_.push_back(std::move(job));
    }
    netCv_.notify_one();
    if (launchAsync_) {
        inflight_ = true;
        inflightOutput_ = launchOutput_;
        inflightDone_ = doneValue_;
        inflightGen_ = gen_;
    } else {
        // Offline: the graph queue waits (GPU-side) for this frame's output.
        queue_->Wait(doneFence_.Get(), doneValue_);
        inflight_ = false;
        latestOutput_ = int(launchOutput_);
        latestGen_ = gen_;
        ++netRuns_;
    }
    return true;
#else
    return false;
#endif
}

bool FaceSwapEngine::recordPost(ID3D12GraphicsCommandList* list) {
    auto* inst = current_.get();
    if (!list) return false;
    faceReady_ = false;
    const bool usable = inst && ranThisFrame_ && latestOutput_ >= 0 && (!inst->model || latestGen_ == gen_);
    if (usable) {
        const UINT o = UINT(latestOutput_);
        const float scale[3] = {inst->contract.denormalizeOutput ? inst->contract.stddev[0] : 1.0f,
                                inst->contract.denormalizeOutput ? inst->contract.stddev[1] : 1.0f,
                                inst->contract.denormalizeOutput ? inst->contract.stddev[2] : 1.0f};
        const float bias[3] = {inst->contract.denormalizeOutput ? inst->contract.mean[0] : 0.0f,
                               inst->contract.denormalizeOutput ? inst->contract.mean[1] : 0.0f,
                               inst->contract.denormalizeOutput ? inst->contract.mean[2] : 0.0f};
        uavBarrier(list, {inst->output[o].buffer.Get(), inst->mask[o].buffer.Get(), state_.Get()});
        {
            // Light of the output being pasted (the static face: sRGB [0, 1] without the knee).
            uint32_t c[16]{};
            c[0] = inst->size; c[2] = 64 + 648; c[3] = inst->model && lastHdr_ ? 1u : 0u;
            c[4] = bits(scale[0]); c[5] = bits(scale[1]); c[6] = bits(scale[2]);
            c[7] = bits(bias[0]); c[8] = bits(bias[1]); c[9] = bits(bias[2]);
            c[10] = bits(inst->ellipse[0]); c[11] = bits(inst->ellipse[1]); c[12] = bits(inst->ellipse[2]); c[13] = bits(inst->ellipse[3]);
            c[1] = 0;
            inst->statsSwapped.bind(list, reinterpret_cast<const float*>(c), gpuAt(inst->statsSwapped, o * 3), gpuAt(inst->statsSwapped, o * 3 + 1));
            list->Dispatch(8, 8, 1);
            uavBarrier(list, {state_.Get()});
            c[1] = 1;
            inst->statsSwapped.bind(list, reinterpret_cast<const float*>(c), gpuAt(inst->statsSwapped, o * 3), gpuAt(inst->statsSwapped, o * 3 + 1));
            list->Dispatch(1, 1, 1);
            uavBarrier(list, {state_.Get()});
        }
        transition(list, face_.Get(), faceState_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        {
            uint32_t c[16]{};
            c[0] = inst->size; c[1] = kFaceSize; c[2] = inst->model && lastHdr_ ? 1u : 0u;
            c[3] = inst->model && inst->contract.hasMask && useMask_ ? 1u : 0u;
            c[4] = bits(scale[0]); c[5] = bits(scale[1]); c[6] = bits(scale[2]);
            c[7] = bits(bias[0]); c[8] = bits(bias[1]); c[9] = bits(bias[2]);
            c[10] = bits(relight_); c[11] = bits(ema_); c[12] = bits(edge_); c[13] = 0;
            c[14] = inst->model && inst->masksReady ? 1u : 0u;
            c[15] = bits(layoutWarp_.valid ? layoutStrength_ * layoutEnv_ : 0.0f);
            inst->post.bind(list, reinterpret_cast<const float*>(c), gpuAt(inst->post, o * 6), gpuAt(inst->post, o * 6 + 1));
            list->Dispatch(kFaceSize / 8, kFaceSize / 8, 1);
        }
        faceReady_ = true;
        if (!loggedFirst_) {
            loggedFirst_ = true;
            log::info("beauty-swap", std::format("first swap frame: {} ({}, cpu-run {:.2f} ms)", inst->label,
                                                 !inst->model ? "static" : launchAsync_ ? "network queue, asynchronous" : netQueue_ ? "network queue, same frame" : "graph queue", lastRunMs_.load()));
        }
    }
    transition(list, face_.Get(), faceState_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(list, state_.Get(), stateState_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    ranThisFrame_ = false;
    return true;
}

FaceSwapEngine::DebugView FaceSwapEngine::debugView() const {
    DebugView v;
    v.state = state_.Get();
    const auto* inst = current_.get();
    if (!inst) return v;
    v.input = inst->input.buffer.Get();
    v.output = inst->output[std::max(latestOutput_, 0)].buffer.Get();
    v.source = inst->model ? inst->source.buffer.Get() : nullptr;
    v.label = inst->model ? inst->label : std::string();
    v.size = inst->size;
    v.occlusion = inst->masksReady ? inst->maskSlot[std::max(latestOutput_, 0)].Get() : nullptr;
    for (size_t c = 0; c < 3; ++c) {
        v.inScale[c] = inst->model ? inst->contract.stddev[c] : 1.0f;
        v.inBias[c] = inst->model ? inst->contract.mean[c] : 0.0f;
        v.outScale[c] = inst->model && inst->contract.denormalizeOutput ? inst->contract.stddev[c] : 1.0f;
        v.outBias[c] = inst->model && inst->contract.denormalizeOutput ? inst->contract.mean[c] : 0.0f;
    }
    return v;
}

std::string FaceSwapEngine::describe() const {
    if (!current_) return loading() ? "loading" : error_.empty() ? "idle" : "error: " + error_;
    return std::format("{} {}x{}{}", current_->label, current_->size, current_->size, current_->model ? "" : " (static source face)");
}

} // namespace veyra::beauty
