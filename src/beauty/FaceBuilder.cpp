#include "veyra/beauty/FaceBuilder.h"

#include <windows.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <memory>
#include <numeric>

#include "veyra/Log.h"
#include "veyra/beauty/FaceMeshGpu.h"
#include "veyra/beauty/FaceSwapGate.h"
#include "veyra/beauty/FaceSwapModels.h"
#include "veyra/beauty/FaceSwapPack.h"
#include "veyra/beauty/FaceSwapTarget.h"
#include "veyra/beauty/OrtRuntime.h"
#include "veyra/beauty/YuNetGpu.h"

namespace veyra::beauty {
namespace {
using Microsoft::WRL::ComPtr;

constexpr uint32_t kPackSize = 256;       // source crop side
constexpr uint32_t kFfhqSize = 256;
constexpr uint32_t kDetectorMax = 1280;   // largest detector input; larger photos are scaled down for detection only

// Crop pixel -> photo pixel affine (a00, a01, a10, a11, tx, ty), OpenCV pixel
// convention (pixel i sits at coordinate i), as cv2.warpAffine with
// WARP_INVERSE_MAP reads it.
using Affine = std::array<double, 6>;

std::array<double, 2> apply(const Affine& m, double x, double y) { return {m[0] * x + m[1] * y + m[4], m[2] * x + m[3] * y + m[5]}; }

bool invert(const Affine& m, Affine& out) {
    const double det = m[0] * m[3] - m[1] * m[2];
    if (!(std::fabs(det) > 1e-12)) return false;
    const double i00 = m[3] / det, i01 = -m[1] / det, i10 = -m[2] / det, i11 = m[0] / det;
    out = {i00, i01, i10, i11, -(i00 * m[4] + i01 * m[5]), -(i10 * m[4] + i11 * m[5])};
    return true;
}

// cv2.warpAffine(INTER_LINEAR, BORDER_REPLICATE) of the photo into a size x
// size RGBA8 crop (alpha 255).
std::vector<uint8_t> warp(const FaceBuilderPhoto& photo, const Affine& cropToPhoto, uint32_t size) {
    std::vector<uint8_t> out(size_t(size) * size * 4, 255);
    const int w = int(photo.width), h = int(photo.height);
    for (uint32_t y = 0; y < size; ++y)
        for (uint32_t x = 0; x < size; ++x) {
            const auto p = apply(cropToPhoto, double(x), double(y));
            const double fx = std::floor(p[0]), fy = std::floor(p[1]);
            const double tx = p[0] - fx, ty = p[1] - fy;
            const int x0 = std::clamp(int(fx), 0, w - 1), x1 = std::clamp(int(fx) + 1, 0, w - 1);
            const int y0 = std::clamp(int(fy), 0, h - 1), y1 = std::clamp(int(fy) + 1, 0, h - 1);
            const auto at = [&](int xx, int yy, int c) { return double(photo.rgba[(size_t(yy) * w + xx) * 4 + c]); };
            uint8_t* o = out.data() + (size_t(y) * size + x) * 4;
            for (int c = 0; c < 3; ++c) {
                const double v = (at(x0, y0, c) * (1 - tx) + at(x1, y0, c) * tx) * (1 - ty) + (at(x0, y1, c) * (1 - tx) + at(x1, y1, c) * tx) * ty;
                o[c] = uint8_t(std::clamp(std::lround(v), 0L, 255L));
            }
        }
    return out;
}

// Template-aligned crop: least-squares similarity of the five points onto the
// template (photo -> crop), inverted for the warp.
bool templateCrop(const FaceBuilderPhoto& photo, const std::array<std::array<float, 2>, 5>& points,
                  const std::array<std::array<float, 2>, 5>& tpl, uint32_t size, std::vector<uint8_t>& out) {
    std::array<float, 6> fwd{};
    if (!faceSwapFitSimilarity({points.begin(), points.end()}, {tpl.begin(), tpl.end()}, fwd)) return false;
    Affine inv{};
    if (!invert({fwd[0], fwd[1], fwd[2], fwd[3], fwd[4], fwd[5]}, inv)) return false;
    out = warp(photo, inv, size);
    return true;
}

double srgbToLinear(double v) { return v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4); }

// The GPU side: detector and face mesh on one queue, synchronous.
struct Gpu {
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    HANDLE event = nullptr;
    uint64_t fenceValue = 0;
    YuNetGpu detector;
    FaceMeshGpu mesh;
    bool meshReady = false;
    ComPtr<ID3D12Resource> meshFaces, meshShapes;
    ~Gpu() { if (event) CloseHandle(event); }

    static ComPtr<ID3D12Resource> buffer(ID3D12Device* device, uint64_t bytes, D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES state,
                                         D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = type;
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        d.Width = bytes;
        d.Height = 1;
        d.DepthOrArraySize = 1;
        d.MipLevels = 1;
        d.SampleDesc.Count = 1;
        d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        d.Flags = flags;
        ComPtr<ID3D12Resource> r;
        if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&r)))) return nullptr;
        return r;
    }

    bool init(ID3D12Device* external, const std::filesystem::path& detectorModel, const std::filesystem::path& meshModel, std::string& error) {
        if (external) device = external;
        else if (FAILED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)))) { error = "no Direct3D 12 device"; return false; }
        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        if (FAILED(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue))) ||
            FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))) ||
            FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr, IID_PPV_ARGS(&list))) ||
            FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)))) {
            error = "command queue creation failed";
            return false;
        }
        list->Close();
        event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!event) { error = "event creation failed"; return false; }
        YuNetConfig config;
        config.maxWidth = kDetectorMax;
        config.maxHeight = kDetectorMax;
        config.ringSlots = 1;
        config.readback = true;
        if (detectorModel.empty()) { error = "face detector model not found"; return false; }
        if (!detector.initialize(device.Get(), detectorModel, config, error)) return false;
        // The mesh binds a faces and an outline buffer it does not read in the
        // network-only run used here.
        if (!meshModel.empty()) {
            meshFaces = buffer(device.Get(), 64 * (FaceMeshGpu::kMaxFaces + 1), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            meshShapes = buffer(device.Get(), FaceMeshGpu::kShapeBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON,
                                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            std::string meshError;
            meshReady = meshFaces && meshShapes && mesh.initialize(device.Get(), meshModel, meshFaces.Get(), meshShapes.Get(), 1, meshError);
            if (!meshReady) log::warn("face-builder", "face mesh unavailable (" + meshError + "); packs get no mesh points");
        }
        return true;
    }

    bool begin() { return SUCCEEDED(allocator->Reset()) && SUCCEEDED(list->Reset(allocator.Get(), nullptr)); }
    bool submit() {
        if (FAILED(list->Close())) return false;
        ID3D12CommandList* lists[] = {list.Get()};
        queue->ExecuteCommandLists(1, lists);
        if (FAILED(queue->Signal(fence.Get(), ++fenceValue))) return false;
        if (fence->GetCompletedValue() < fenceValue) {
            if (FAILED(fence->SetEventOnCompletion(fenceValue, event))) return false;
            if (WaitForSingleObject(event, 20000) != WAIT_OBJECT_0) return false;
        }
        return true;
    }

    // Largest face of the photo, in photo pixels (OpenCV convention).
    bool detect(const FaceBuilderPhoto& photo, std::vector<FaceBox>& faces, std::string& error) {
        faces.clear();
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        d.Width = photo.width;
        d.Height = photo.height;
        d.DepthOrArraySize = 1;
        d.MipLevels = 1;
        d.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
        d.SampleDesc.Count = 1;
        ComPtr<ID3D12Resource> texture;
        if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&texture)))) {
            error = "photo texture allocation failed";
            return false;
        }
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        UINT64 bytes = 0;
        device->GetCopyableFootprints(&d, 0, 1, 0, &fp, nullptr, nullptr, &bytes);
        auto upload = buffer(device.Get(), bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        uint8_t* mapped = nullptr;
        if (!upload || FAILED(upload->Map(0, nullptr, reinterpret_cast<void**>(&mapped)))) { error = "photo upload failed"; return false; }
        float lut[256];
        for (int i = 0; i < 256; ++i) lut[i] = float(srgbToLinear(i / 255.0));
        for (uint32_t y = 0; y < photo.height; ++y) {
            auto* row = reinterpret_cast<float*>(mapped + fp.Offset + size_t(y) * fp.Footprint.RowPitch);
            const uint8_t* src = photo.rgba.data() + size_t(y) * photo.width * 4;
            for (uint32_t x = 0; x < photo.width; ++x) {
                for (int c = 0; c < 3; ++c) row[x * 4 + c] = lut[src[x * 4 + c]];
                row[x * 4 + 3] = 1.0f;
            }
        }
        upload->Unmap(0, nullptr);
        // Detector input: the photo itself up to kDetectorMax on the long side.
        const double scale = std::min(1.0, double(kDetectorMax) / double(std::max(photo.width, photo.height)));
        const uint32_t detW = std::max(32u, uint32_t(std::lround(photo.width * scale)));
        const uint32_t detH = std::max(32u, uint32_t(std::lround(photo.height * scale)));
        if (!begin()) { error = "command list reset failed"; return false; }
        D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
        src.pResource = upload.Get();
        src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        src.PlacedFootprint = fp;
        dst.pResource = texture.Get();
        dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = texture.Get();
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        list->ResourceBarrier(1, &b);
        YuNetGpu::Source source;
        source.texture = texture.Get();
        source.width = photo.width;
        source.height = photo.height;
        if (!detector.record(list.Get(), 0, source, detW, detH)) { list->Close(); error = "detector record failed"; return false; }
        if (!submit()) { error = "detector run failed"; return false; }
        if (!detector.collect(0, faces)) { error = "detector readback failed"; return false; }
        // Detector pixels -> photo pixels (pixel centres stay on integers).
        const double sx = double(photo.width) / detW, sy = double(photo.height) / detH;
        if (sx != 1.0 || sy != 1.0)
            for (auto& f : faces) {
                const auto px = [&](float v, double s) { return float((v + 0.5) * s - 0.5); };
                f.x = px(f.x, sx); f.y = px(f.y, sy);
                f.w = float(f.w * sx); f.h = float(f.h * sy);
                for (size_t i = 0; i < 5; ++i) { f.landmarks[i * 2] = px(f.landmarks[i * 2], sx); f.landmarks[i * 2 + 1] = px(f.landmarks[i * 2 + 1], sy); }
            }
        return true;
    }

    // 468 mesh points in photo pixels (OpenCV convention), or false when the
    // mesh is unavailable or does not see a face. The crop is the beauty
    // node's (BeautyMeshCrop.hlsl): kCropScale x the box's long side around the
    // box centre, the eye line level, display values 0..1, replicated edges.
    bool meshPoints(const FaceBuilderPhoto& photo, const FaceBox& face, std::vector<std::array<double, 2>>& points) {
        points.clear();
        if (!meshReady) return false;
        constexpr uint32_t n = FaceMeshGpu::kInputSize;
        const double cx = face.x + face.w * 0.5 + 0.5, cy = face.y + face.h * 0.5 + 0.5;   // continuous coordinates
        const double side = FaceMeshGpu::kCropScale * std::max(face.w, face.h);
        const double roll = std::atan2(double(face.landmarks[3]) - face.landmarks[1], double(face.landmarks[2]) - face.landmarks[0]);
        const double ax = std::cos(roll), ay = std::sin(roll);
        std::vector<float> input(size_t(n) * n * 3);
        const int w = int(photo.width), h = int(photo.height);
        for (uint32_t v = 0; v < n; ++v)
            for (uint32_t u = 0; u < n; ++u) {
                const double c0 = (u + 0.5 - 0.5 * n) * (side / n), c1 = (v + 0.5 - 0.5 * n) * (side / n);
                const double px = cx + ax * c0 - ay * c1 - 0.5, py = cy + ay * c0 + ax * c1 - 0.5;
                const double fx = std::floor(px), fy = std::floor(py), tx = px - fx, ty = py - fy;
                const int x0 = std::clamp(int(fx), 0, w - 1), x1 = std::clamp(int(fx) + 1, 0, w - 1);
                const int y0 = std::clamp(int(fy), 0, h - 1), y1 = std::clamp(int(fy) + 1, 0, h - 1);
                for (int c = 0; c < 3; ++c) {
                    const auto at = [&](int xx, int yy) { return photo.rgba[(size_t(yy) * w + xx) * 4 + c] / 255.0; };
                    input[(size_t(v) * n + u) * 3 + c] = float((at(x0, y0) * (1 - tx) + at(x1, y0) * tx) * (1 - ty) + (at(x0, y1) * (1 - tx) + at(x1, y1) * tx) * ty);
                }
            }
        std::vector<float> output;
        std::string error;
        if (!mesh.runNetwork(queue.Get(), input, 1, output, error) || output.size() < FaceMeshGpu::kLandmarks * 3 + 1) return false;
        if (!(output[FaceMeshGpu::kLandmarks * 3] > 0.0f)) return false;   // face flag logit: no face in the crop
        points.resize(FaceMeshGpu::kLandmarks);
        for (uint32_t i = 0; i < FaceMeshGpu::kLandmarks; ++i) {
            const double c0 = (output[i * 3] - 0.5 * n) * (side / n), c1 = (output[i * 3 + 1] - 0.5 * n) * (side / n);
            points[i] = {cx + ax * c0 - ay * c1 - 0.5, cy + ay * c0 + ax * c1 - 0.5};
        }
        return true;
    }
};

// The recognizer: ArcFace on the CPU, tensor names and layout from the session.
struct Recognizer {
#if VEYRA_BEAUTY_HAS_ORT
    OrtSession* session = nullptr;
    std::string input, output;
    std::vector<int64_t> shape;
    ~Recognizer() { if (session) ort::runtime().api->ReleaseSession(session); }
#endif
    bool init(const std::filesystem::path& model, std::string& error) {
#if VEYRA_BEAUTY_HAS_ORT
        if (model.empty()) { error = "face recognition model not found"; return false; }
        const auto& rt = ort::runtime();
        if (!rt.ok()) { error = "ONNX Runtime unavailable (" + rt.error + ")"; return false; }
        session = ort::createCpuSession(model, 4, error);
        if (!session) return false;
        const auto inputs = ort::sessionShapes(session, true, error), outputs = ort::sessionShapes(session, false, error);
        if (inputs.size() != 1 || outputs.empty() || inputs[0].dims.size() != 4) { error = "unexpected recognizer inputs / outputs"; return false; }
        input = inputs[0].name;
        output = outputs[0].name;
        shape = {1, 3, 112, 112};
        return true;
#else
        (void)model;
        error = "this build has no ONNX Runtime";
        return false;
#endif
    }
    // rgb112: 112 x 112 RGB8; raw: the unnormalized output.
    bool embed(const std::vector<uint8_t>& rgba112, FaceSwapEmbedding& raw, std::string& error) {
#if VEYRA_BEAUTY_HAS_ORT
        const auto& rt = ort::runtime();
        std::vector<float> tensor(3 * 112 * 112);
        for (size_t i = 0; i < 112u * 112u; ++i)
            for (size_t c = 0; c < 3; ++c) tensor[c * 112 * 112 + i] = (float(rgba112[i * 4 + c]) - 127.5f) / 128.0f;
        OrtMemoryInfo* memory = nullptr;
        OrtValue* in = nullptr;
        OrtValue* out = nullptr;
        const char* inNames[] = {input.c_str()};
        const char* outNames[] = {output.c_str()};
        bool ok = ort::check(rt.api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory), "cpu memory", &error) &&
                  ort::check(rt.api->CreateTensorWithDataAsOrtValue(memory, tensor.data(), tensor.size() * 4, shape.data(), shape.size(),
                                                                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in), "input", &error) &&
                  ort::check(rt.api->Run(session, nullptr, inNames, &in, 1, outNames, 1, &out), "run", &error);
        if (ok) {
            float* data = nullptr;
            OrtTensorTypeAndShapeInfo* info = nullptr;
            size_t count = 0;
            ok = ort::check(rt.api->GetTensorMutableData(out, reinterpret_cast<void**>(&data)), "output", &error) && data &&
                 ort::check(rt.api->GetTensorTypeAndShape(out, &info), "output shape", &error) &&
                 ort::check(rt.api->GetTensorShapeElementCount(info, &count), "output count", &error) && count == 512;
            if (info) rt.api->ReleaseTensorTypeAndShapeInfo(info);
            if (ok) std::memcpy(raw.data(), data, 512 * 4);
            else if (error.empty()) error = "recognizer output is not 512 values";
        }
        if (out) rt.api->ReleaseValue(out);
        if (in) rt.api->ReleaseValue(in);
        if (memory) rt.api->ReleaseMemoryInfo(memory);
        return ok;
#else
        (void)rgba112; (void)raw;
        error = "this build has no ONNX Runtime";
        return false;
#endif
    }
};

// One analysed photo: the report plus what a pack entry needs.
struct Analysis {
    FacePhotoReport report;
    bool candidate = false;      // passed the photo checks (before clustering)
    std::vector<uint8_t> sourceCrop, ffhqCrop;
    std::array<float, 10> landmarksUv{};
    std::vector<std::array<float, 2>> pointsUv;   // 468 or empty
};

std::filesystem::path modelIn(const std::filesystem::path& folder, std::initializer_list<const wchar_t*> names) {
    std::error_code ec;
    if (!folder.empty())
        for (const auto* name : names)
            if (std::filesystem::is_regular_file(folder / name, ec)) return folder / name;
    return {};
}

class Builder {
public:
    explicit Builder(const FaceBuilderOptions& options) : options_(options) {}

    bool init(std::string& error) {
        auto detectorModel = modelIn(options_.modelFolder, {L"face_detection_yunet_2023mar.onnx"});
        if (detectorModel.empty()) detectorModel = findFaceDetectorModel();
        auto meshModel = modelIn(options_.modelFolder, {L"face_landmark.tflite"});
        if (meshModel.empty()) meshModel = locateFaceMeshModel();
        std::filesystem::path recognizerModel;
        for (const auto* name : faceRecognitionModelNames())
            if (recognizerModel.empty()) recognizerModel = modelIn(options_.modelFolder, {name});
        if (recognizerModel.empty()) recognizerModel = findFaceRecognitionModel();
        return recognizer_.init(recognizerModel, error) && gpu_.init(options_.device, detectorModel, meshModel, error);
    }

    // All photos, then the main person's cluster. False only on a hard
    // failure (GPU / recognizer); bad photos are results.
    bool analyse(const std::vector<FaceBuilderPhoto>& photos, std::vector<Analysis>& out, bool& cancelled, std::string& error) {
        out.clear();
        out.reserve(photos.size());
        cancelled = false;
        for (size_t i = 0; i < photos.size(); ++i) {
            if (options_.cancel && options_.cancel->load()) { cancelled = true; return true; }
            Analysis a;
            if (photos[i].load && photos[i].rgba.empty()) {
                FaceBuilderPhoto decoded;
                decoded.name = photos[i].name;
                photos[i].load(decoded);
                decoded.name = photos[i].name;
                if (!analyseOne(decoded, a, error)) return false;
            } else if (!analyseOne(photos[i], a, error)) return false;
            out.push_back(std::move(a));
            if (options_.progress) options_.progress(i + 1, photos.size(), out.back().report);
        }
        std::vector<size_t> candidates;
        std::vector<FaceSwapEmbedding> embeddings;
        for (size_t i = 0; i < out.size(); ++i)
            if (out[i].candidate) { candidates.push_back(i); embeddings.push_back(out[i].report.embedding); }
        const auto cluster = faceBuilderCluster(embeddings, FaceBuilderLimits::kClusterCosine);
        FaceSwapEmbedding sum{};
        for (size_t k : cluster)
            for (size_t j = 0; j < 512; ++j) sum[j] += embeddings[k][j];
        FaceSwapEmbedding mean{};
        const bool haveMean = !cluster.empty() && faceSwapNormalize(sum, mean);
        for (size_t k = 0; k < candidates.size(); ++k) {
            auto& r = out[candidates[k]].report;
            if (haveMean) r.clusterCosine = faceSwapCosine(r.embedding, mean);
            const bool member = std::find(cluster.begin(), cluster.end(), k) != cluster.end();
            r.result = member ? FacePhotoResult::Accepted : FacePhotoResult::OtherPerson;
        }
        identity_ = mean;
        return true;
    }

    const FaceSwapEmbedding& identity() const { return identity_; }

private:
    bool analyseOne(const FaceBuilderPhoto& photo, Analysis& a, std::string& error) {
        FacePhotoReport& r = a.report;
        r.name = photo.name;
        if (!photo.width || !photo.height || photo.width > 16384 || photo.height > 16384 || photo.rgba.size() != size_t(photo.width) * photo.height * 4) {
            r.result = FacePhotoResult::Unreadable;
            return true;
        }
        std::vector<FaceBox> faces;
        if (!gpu_.detect(photo, faces, error)) return false;
        if (faces.empty()) { r.result = FacePhotoResult::NoFace; return true; }
        const FaceBox& f = *std::max_element(faces.begin(), faces.end(), [](const FaceBox& x, const FaceBox& y) { return x.w * x.h < y.w * y.h; });
        std::array<std::array<float, 2>, 5> points{};
        for (size_t i = 0; i < 5; ++i) points[i] = {f.landmarks[i * 2], f.landmarks[i * 2 + 1]};
        // Pose proxies (the older packs' definition) and the turn measure.
        const double eyeMidX = (points[0][0] + points[1][0]) * 0.5, eyeMidY = (points[0][1] + points[1][1]) * 0.5;
        const double mouthMidY = (points[3][1] + points[4][1]) * 0.5;
        r.yaw = f.w > 0 ? float((eyeMidX - (f.x + f.w * 0.5)) / (0.85 * f.w)) : 0.0f;
        r.pitch = f.h > 0 ? float((mouthMidY - eyeMidY) / (0.85 * f.h)) : 0.0f;
        r.facePx = f.w;
        r.eyeRatio = f.w > 0 ? float(std::hypot(points[1][0] - points[0][0], points[1][1] - points[0][1]) / f.w) : 0.0f;
        // Recognizer crop: sharpness and identity.
        std::vector<uint8_t> crop112;
        if (!templateCrop(photo, points, faceSwapTemplate(112.0f), 112, crop112)) { r.result = FacePhotoResult::NoFace; return true; }
        std::vector<uint8_t> rgb112(112 * 112 * 3);
        for (size_t i = 0; i < 112u * 112u; ++i)
            for (size_t c = 0; c < 3; ++c) rgb112[i * 3 + c] = crop112[i * 4 + c];
        r.sharpness = faceBuilderSharpness(rgb112.data());
        FaceSwapEmbedding raw{};
        if (!recognizer_.embed(crop112, raw, error)) return false;
        double squares = 0.0;
        for (float v : raw) squares += double(v) * v;
        r.norm = float(std::sqrt(squares));
        if (!faceSwapNormalize(raw, r.embedding)) r.norm = 0.0f;
        if (r.facePx < options_.minFacePx) r.result = FacePhotoResult::FaceTooSmall;
        else if (r.eyeRatio < FaceBuilderLimits::kMinEyeRatio) r.result = FacePhotoResult::TurnedTooFar;
        else if (r.sharpness < FaceBuilderLimits::kMinSharpness) r.result = FacePhotoResult::TooBlurred;
        else if (r.norm < FaceBuilderLimits::kMinNorm) r.result = FacePhotoResult::WeakRecognition;
        else r.result = FacePhotoResult::Accepted;
        a.candidate = r.result == FacePhotoResult::Accepted;
        if (!a.candidate) return true;
        // Pack crops (aligned crop, landmark UV, FFHQ crop).
        const double centreX = f.x + f.w * 0.5, centreY = f.y + f.h * 0.5;
        const double side = std::max(f.w, f.h) * double(kFaceSwapCropScale);
        const double roll = std::atan2(double(points[1][1]) - points[0][1], double(points[1][0]) - points[0][0]);
        const double s = side / kPackSize, cr = std::cos(roll) * s, sr = std::sin(roll) * s;
        const Affine cropToPhoto{cr, -sr, sr, cr, centreX - (cr - sr) * kPackSize * 0.5, centreY - (sr + cr) * kPackSize * 0.5};
        a.sourceCrop = warp(photo, cropToPhoto, kPackSize);
        Affine photoToCrop{};
        if (!invert(cropToPhoto, photoToCrop)) { r.result = FacePhotoResult::NoFace; a.candidate = false; return true; }
        for (size_t i = 0; i < 5; ++i) {
            const auto q = apply(photoToCrop, points[i][0], points[i][1]);
            a.landmarksUv[i * 2] = float(q[0] / kPackSize);
            a.landmarksUv[i * 2 + 1] = float(q[1] / kPackSize);
        }
        if (!templateCrop(photo, points, faceSwapFfhqTemplate(float(kFfhqSize)), kFfhqSize, a.ffhqCrop)) { r.result = FacePhotoResult::NoFace; a.candidate = false; return true; }
        std::vector<std::array<double, 2>> mesh;
        if (gpu_.meshPoints(photo, f, mesh)) {
            a.pointsUv.resize(mesh.size());
            bool inside = true;
            for (size_t i = 0; i < mesh.size(); ++i) {
                const auto q = apply(photoToCrop, mesh[i][0], mesh[i][1]);
                a.pointsUv[i] = {float(q[0] / kPackSize), float(q[1] / kPackSize)};
                inside = inside && a.pointsUv[i][0] >= -0.5f && a.pointsUv[i][0] <= 1.5f && a.pointsUv[i][1] >= -0.5f && a.pointsUv[i][1] <= 1.5f;
            }
            if (!inside) a.pointsUv.clear();
        }
        r.mesh = !a.pointsUv.empty();
        return true;
    }

    const FaceBuilderOptions& options_;
    Gpu gpu_;
    Recognizer recognizer_;
    FaceSwapEmbedding identity_{};
};

std::string poseLabel(float yaw) { return std::fabs(yaw) < 0.08f ? "front" : yaw < 0.0f ? "left" : "right"; }

// Moves `staged` into place at `destination`; an existing destination only
// with `replace` (kept aside until the rename succeeded).
bool commit(const std::filesystem::path& staged, const std::filesystem::path& destination, bool replace, std::string& error) {
    std::error_code ec;
    const bool exists = std::filesystem::exists(destination, ec);
    if (exists && !replace) { error = destination.filename().string() + " already exists"; return false; }
    std::filesystem::path aside;
    if (exists) {
        aside = destination.parent_path() / ("." + destination.filename().string() + ".old");
        std::filesystem::remove_all(aside, ec);
        std::filesystem::rename(destination, aside, ec);
        if (ec) { error = "cannot replace " + destination.filename().string() + " (" + ec.message() + ")"; return false; }
    }
    std::filesystem::rename(staged, destination, ec);
    if (ec) {
        error = "cannot write " + destination.filename().string() + " (" + ec.message() + ")";
        std::error_code ignored;
        if (!aside.empty()) std::filesystem::rename(aside, destination, ignored);
        return false;
    }
    if (!aside.empty()) std::filesystem::remove_all(aside, ec);
    return true;
}

FaceBuildResult finish(FaceBuildResult result, const std::vector<Analysis>& analysis) {
    result.photos.clear();
    for (const auto& a : analysis) {
        result.photos.push_back(a.report);
        if (a.report.result == FacePhotoResult::Accepted) ++result.accepted;
    }
    return result;
}

bool prepare(const std::vector<FaceBuilderPhoto>& photos, const std::filesystem::path& destination, const FaceBuilderOptions& options,
             FaceBuildResult& result) {
    result.output = destination;
    if (photos.empty()) { result.error = "no photos"; return false; }
    std::error_code ec;
    if (std::filesystem::exists(destination, ec) && !options.replace) {
        result.error = destination.filename().string() + " already exists";
        return false;
    }
    std::filesystem::create_directories(destination.parent_path(), ec);
    if (ec) { result.error = "cannot create the destination folder (" + ec.message() + ")"; return false; }
    return true;
}

} // namespace

const char* facePhotoResultName(FacePhotoResult result) {
    switch (result) {
    case FacePhotoResult::Accepted: return "accepted";
    case FacePhotoResult::NoFace: return "no face";
    case FacePhotoResult::FaceTooSmall: return "face too small";
    case FacePhotoResult::TooBlurred: return "too blurred";
    case FacePhotoResult::TurnedTooFar: return "turned too far";
    case FacePhotoResult::WeakRecognition: return "weak recognition";
    case FacePhotoResult::OtherPerson: return "other person";
    case FacePhotoResult::Unreadable: return "unreadable";
    }
    return "unknown";
}

float faceBuilderSharpness(const uint8_t* rgb112) {
    constexpr int kSide = 112, kFirst = 16, kSpan = 80;
    const auto gray = [&](int x, int y) {
        const uint8_t* p = rgb112 + (size_t(y) * kSide + x) * 3;
        return (p[0] / 255.0) * 0.299 + (p[1] / 255.0) * 0.587 + (p[2] / 255.0) * 0.114;
    };
    double sum = 0.0, squares = 0.0;
    for (int y = kFirst; y < kFirst + kSpan; ++y)
        for (int x = kFirst; x < kFirst + kSpan; ++x) {
            const double lap = gray(x, y - 1) + gray(x, y + 1) + gray(x - 1, y) + gray(x + 1, y) - 4.0 * gray(x, y);
            sum += lap;
            squares += lap * lap;
        }
    const double count = double(kSpan) * kSpan, mean = sum / count;
    return float(std::max(squares / count - mean * mean, 0.0) * 1000.0);
}

std::vector<size_t> faceBuilderCluster(const std::vector<FaceSwapEmbedding>& embeddings, float threshold) {
    const size_t n = embeddings.size();
    if (n == 0) return {};
    size_t seed = 0, seedCount = 0;
    for (size_t i = 0; i < n; ++i) {
        size_t count = 0;
        for (size_t j = 0; j < n; ++j) count += faceSwapCosine(embeddings[i], embeddings[j]) >= threshold;
        if (count > seedCount) { seed = i; seedCount = count; }
    }
    std::vector<size_t> members;
    for (size_t j = 0; j < n; ++j)
        if (faceSwapCosine(embeddings[seed], embeddings[j]) >= threshold) members.push_back(j);
    for (int iteration = 0; iteration < 8; ++iteration) {
        FaceSwapEmbedding sum{}, mean{};
        for (size_t k : members)
            for (size_t j = 0; j < 512; ++j) sum[j] += embeddings[k][j];
        if (!faceSwapNormalize(sum, mean)) break;
        std::vector<size_t> next;
        for (size_t j = 0; j < n; ++j)
            if (faceSwapCosine(mean, embeddings[j]) >= threshold) next.push_back(j);
        if (next.empty()) { next = {seed}; }
        if (next == members) break;
        members = std::move(next);
    }
    return members;
}

std::vector<size_t> faceBuilderPickEntries(const std::vector<float>& yaw, size_t maxEntries) {
    std::vector<size_t> picked;
    const size_t n = yaw.size();
    if (n == 0 || maxEntries == 0) return picked;
    const auto byFrontal = [&](size_t a, size_t b) { return std::fabs(yaw[a]) < std::fabs(yaw[b]) || (std::fabs(yaw[a]) == std::fabs(yaw[b]) && a < b); };
    if (n <= maxEntries) {
        picked.resize(n);
        std::iota(picked.begin(), picked.end(), size_t(0));
    } else {
        std::vector<bool> used(n, false);
        size_t first = 0;
        for (size_t i = 1; i < n; ++i)
            if (byFrontal(i, first)) first = i;
        picked.push_back(first);
        used[first] = true;
        while (picked.size() < maxEntries) {
            size_t best = n;
            float bestGap = -1.0f;
            for (size_t i = 0; i < n; ++i) {
                if (used[i]) continue;
                float gap = 1e30f;
                for (size_t k : picked) gap = std::min(gap, std::fabs(yaw[i] - yaw[k]));
                if (gap > bestGap || (gap == bestGap && byFrontal(i, best))) { best = i; bestGap = gap; }
            }
            picked.push_back(best);
            used[best] = true;
        }
    }
    std::sort(picked.begin(), picked.end(), byFrontal);
    return picked;
}

std::vector<size_t> faceBuilderPickPositives(const std::vector<FaceSwapEmbedding>& embeddings, float duplicate, size_t maxCount) {
    std::vector<size_t> picked;
    const size_t n = embeddings.size();
    if (n == 0 || maxCount == 0) return picked;
    FaceSwapEmbedding sum{}, mean{};
    for (const auto& e : embeddings)
        for (size_t j = 0; j < 512; ++j) sum[j] += e[j];
    size_t first = 0;
    if (faceSwapNormalize(sum, mean))
        for (size_t i = 1; i < n; ++i)
            if (faceSwapCosine(embeddings[i], mean) > faceSwapCosine(embeddings[first], mean)) first = i;
    picked.push_back(first);
    std::vector<float> nearest(n, -2.0f);   // best cosine to a picked one
    std::vector<bool> used(n, false);
    used[first] = true;
    while (picked.size() < maxCount) {
        size_t best = n;
        for (size_t i = 0; i < n; ++i) {
            if (used[i]) continue;
            nearest[i] = std::max(nearest[i], faceSwapCosine(embeddings[i], embeddings[picked.back()]));
            if (best == n || nearest[i] < nearest[best]) best = i;
        }
        if (best == n || nearest[best] > duplicate) break;
        picked.push_back(best);
        used[best] = true;
    }
    return picked;
}

FaceBuildResult buildFaceSwapFacePack(const std::vector<FaceBuilderPhoto>& photos, const std::filesystem::path& packDirectory,
                                      const FaceBuilderOptions& options) {
    FaceBuildResult result;
    if (!faceSwapTargetNameValid(packDirectory.filename().string())) {
        result.error = "the face name may only hold letters, digits, '_' and '-' (up to 64)";
        return result;
    }
    if (faceSwapPackNameReserved(packDirectory.filename().string())) {
        result.error = "the face name '" + packDirectory.filename().string() + "' is reserved";
        return result;
    }
    // Only a face folder is ever replaced: anything else at that place stays.
    {
        std::error_code ec;
        if (std::filesystem::exists(packDirectory, ec) && !std::filesystem::is_regular_file(packDirectory / "pack.txt", ec)) {
            result.output = packDirectory;
            result.error = packDirectory.filename().string() + " exists and is not a face";
            return result;
        }
    }
    if (!prepare(photos, packDirectory, options, result)) return result;
    Builder builder(options);
    if (!builder.init(result.error)) return result;
    std::vector<Analysis> analysis;
    if (!builder.analyse(photos, analysis, result.cancelled, result.error)) return finish(result, analysis);
    if (result.cancelled) { result.error = "cancelled"; return finish(result, analysis); }
    // Accepted photos, the same picture given twice counted once for the entries.
    std::vector<size_t> accepted;
    std::vector<float> yaw;
    for (size_t i = 0; i < analysis.size(); ++i) {
        if (analysis[i].report.result != FacePhotoResult::Accepted) continue;
        bool samePicture = false;
        for (size_t k : accepted)
            samePicture = samePicture || faceSwapCosine(analysis[k].report.embedding, analysis[i].report.embedding) >= FaceBuilderLimits::kSamePhotoCosine;
        if (samePicture) continue;
        accepted.push_back(i);
        yaw.push_back(analysis[i].report.yaw);
    }
    if (accepted.empty()) { result.error = "no usable photo of a face"; return finish(result, analysis); }
    result.identity = builder.identity();
    FaceSwapPack pack;
    pack.size = kPackSize;
    for (size_t k : faceBuilderPickEntries(yaw, FaceBuilderLimits::kMaxEntries)) {
        Analysis& a = analysis[accepted[k]];
        FaceSwapEntry e;
        e.name = std::format("{:02}-{}", pack.entries.size(), poseLabel(a.report.yaw));
        e.yaw = a.report.yaw;
        e.pitch = a.report.pitch;
        e.sourceRgba = a.sourceCrop;
        e.sourceLandmarks = a.landmarksUv;
        e.hasLandmarks = true;
        e.points = a.pointsUv;
        e.sourceEmbedding = result.identity;
        e.hasSourceEmbedding = true;
        e.sourceFfhqRgba = a.ffhqCrop;
        e.hasSourceFfhq = true;
        pack.entries.push_back(std::move(e));
        a.report.stored = true;
    }
    // Staged beside the destination (a name the pack list skips), checked by
    // the strict loader, then renamed into place.
    const auto staged = packDirectory.parent_path() / ("." + packDirectory.filename().string() + ".building");
    std::error_code ec;
    std::filesystem::remove_all(staged, ec);
    std::filesystem::create_directories(staged, ec);
    FaceSwapPack check;
    std::string checkError;
    if (ec || !saveFaceSwapPack(staged, pack, result.error) || !loadFaceSwapPack(staged, check, checkError) || check.entries.size() != pack.entries.size()) {
        if (result.error.empty()) result.error = checkError.empty() ? "pack write failed" : checkError;
        std::filesystem::remove_all(staged, ec);
        return finish(result, analysis);
    }
    if (!commit(staged, packDirectory, options.replace, result.error)) {
        std::filesystem::remove_all(staged, ec);
        return finish(result, analysis);
    }
    result.stored = pack.entries.size();
    result.ok = true;
    faceSwapContentChanged();
    log::info("face-builder", std::format("face built: {} of {} photos usable, {} entries", accepted.size(), photos.size(), pack.entries.size()));
    return finish(result, analysis);
}

FaceBuildResult buildFaceSwapTargetProfile(const std::vector<FaceBuilderPhoto>& photos, const std::filesystem::path& profileFile,
                                           const FaceBuilderOptions& options) {
    FaceBuildResult result;
    if (profileFile.extension() != ".vprof" || !faceSwapTargetNameValid(profileFile.stem().string())) {
        result.error = "the target name may only hold letters, digits, '_' and '-' (up to 64)";
        return result;
    }
    if (!prepare(photos, profileFile, options, result)) return result;
    Builder builder(options);
    if (!builder.init(result.error)) return result;
    std::vector<Analysis> analysis;
    if (!builder.analyse(photos, analysis, result.cancelled, result.error)) return finish(result, analysis);
    if (result.cancelled) { result.error = "cancelled"; return finish(result, analysis); }
    std::vector<size_t> accepted;
    std::vector<FaceSwapEmbedding> embeddings;
    for (size_t i = 0; i < analysis.size(); ++i)
        if (analysis[i].report.result == FacePhotoResult::Accepted) { accepted.push_back(i); embeddings.push_back(analysis[i].report.embedding); }
    if (accepted.empty()) { result.error = "no usable photo of a face"; return finish(result, analysis); }
    result.identity = builder.identity();
    FaceSwapProfile profile;   // default thresholds, no look-alikes
    for (size_t k : faceBuilderPickPositives(embeddings, FaceBuilderLimits::kDuplicateCosine, FaceBuilderLimits::kMaxPositives)) {
        profile.positive.push_back(embeddings[k]);
        analysis[accepted[k]].report.stored = true;
    }
    const auto staged = profileFile.parent_path() / ("." + profileFile.filename().string() + ".building");
    FaceSwapProfile check;
    std::string checkError;
    std::error_code ec;
    if (!saveFaceSwapProfile(staged, profile, result.error) || !loadFaceSwapProfile(staged, check, checkError) || check.positive.size() != profile.positive.size()) {
        if (result.error.empty()) result.error = checkError.empty() ? "profile write failed" : checkError;
        std::filesystem::remove(staged, ec);
        return finish(result, analysis);
    }
    if (!commit(staged, profileFile, options.replace, result.error)) {
        std::filesystem::remove(staged, ec);
        return finish(result, analysis);
    }
    result.stored = profile.positive.size();
    result.ok = true;
    faceSwapContentChanged();
    log::info("face-builder", std::format("target built: {} of {} photos used, {} looks", accepted.size(), photos.size(), profile.positive.size()));
    return finish(result, analysis);
}

} // namespace veyra::beauty
