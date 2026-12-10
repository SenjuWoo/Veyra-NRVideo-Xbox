// GPU checks for the beauty node (face restore + skin smoothing), one case per process
// (like veyra_anti_alias_gpu_tests):
//
//   veyra_beauty_gpu_tests.exe --list
//   veyra_beauty_gpu_tests.exe --case <name> <reference-dir> <output-dir>
//
// <reference-dir> is the YuNet reference folder (scripts/beauty/yunet-reference.py):
// public test pictures in originals/ and OpenCV's faces per detector size, used here
// to know where the faces are. The real graph runs on those pictures; masks are
// judged in the face core (well inside every oval) and far outside every face.
//   off-identity      enabled node with both sub-functions off == no node, bit for bit
//   restore-grade     a fused colour grade, face restore 100%: core == ungraded picture,
//                     far outside == graded picture
//   restore-half      50%: core == the midpoint of graded and ungraded
//   smooth-*          skin texture drops in the face, eyes keep theirs, outside unchanged;
//                     before / after / mask pictures are written for a look
//   two-nodes         smoothing node then a restore node: the second returns to the original
//   hdr               P010 PQ input, scRGB output: finite, a 1000-nit patch and an out-of-709
//                     patch outside the faces bit-identical, the face changed
//   tracking          a moving face (video timing): faces follow it, detections at the rate
//   no-model          a missing model: preview runs (notice, no faces), export refuses
//   swap              targeted face swap: the enrolled Lucia locks and is replaced,
//                     a different woman never locks (env images, see swapCase)
//   timing-*          GPU milliseconds of the node and of the shared detection
//   swap-footage      opt-in harness: a real clip (VEYRA_FOOTAGE_CLIP) through the swap,
//                     one JSON line per frame of what the pipeline decided (see swapFootageCase)
//   face-builder      the native face builder on private photos (see faceBuilderCase)
// VEYRA_BEAUTY_GPU_DEBUG=1 enables the D3D12 debug layer and fails on its errors.
#include "veyra/pipeline/EnhanceGraph.h"
#include "veyra/beauty/OrtRuntime.h"
#include "veyra/beauty/FaceBuilder.h"
#include "veyra/beauty/FaceSwapGate.h"
#include "veyra/beauty/FaceSwapModels.h"
#include "veyra/beauty/FaceSwapPack.h"
#include "veyra/beauty/FaceSwapTarget.h"
#include "veyra/engine/GraphDescription.h"
#include "veyra/engine/EffectChain.h"
#include "veyra/gfx/CommandSlotRing.h"
#include "veyra/gfx/D3D12DeviceContext.h"
#include "veyra/sink/ImageExportSink.h"
#include <d3d12sdklayers.h>
#include <DirectXPackedVector.h>
#include <objbase.h>
#include <fcntl.h>
#include <io.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
extern "C" {
#include <libavutil/frame.h>
#include <libavutil/pixfmt.h>
}

namespace {
using namespace veyra;
using engine::BeautySettings;
using engine::EffectType;
namespace fs = std::filesystem;

fs::path gRefs, gOut;
int failures = 0;
void check(bool ok, const std::string& label) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", label.c_str());
    if (!ok) ++failures;
}
double srgbToLinear(double c) { return c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4); }
double linearToSrgb(double l) {
    l = std::clamp(l, 0.0, 1.0);
    return l <= 0.0031308 ? 12.92 * l : 1.055 * std::pow(l, 1.0 / 2.4) - 0.055;
}

// ---- pictures and faces -------------------------------------------------------------
struct Face { double x = 0, y = 0, w = 0, h = 0; double lm[10]{}; double score = 0; };
struct Picture { sink::RgbaImage image; std::vector<Face> faces; };

bool loadPicture(const std::string& stem, Picture& p) {
    fs::path file;
    std::error_code ec;   // a missing reference folder fails the check, not the process
    for (const auto& f : fs::directory_iterator(gRefs / "originals", ec))
        if (f.path().stem().string() == stem) file = f.path();
    if (file.empty() || !sink::loadImage(file.wstring(), p.image)) return false;
    // OpenCV's faces at the balanced detector size (512 on the long side), scaled to the picture.
    for (const auto& f : fs::directory_iterator(gRefs, ec)) {
        const auto name = f.path().filename().string();
        if (!f.is_directory() || name.rfind(stem + "-", 0) != 0) continue;
        uint32_t w = 0, h = 0, pw = 0, ph = 0;
        std::ifstream meta(f.path() / "meta.txt");
        if (!(meta >> w >> h >> pw >> ph) || std::max(w, h) != 512) continue;
        const double sx = double(p.image.width) / w, sy = double(p.image.height) / h;
        std::ifstream faces(f.path() / "faces.txt");
        std::string line;
        while (std::getline(faces, line)) {
            std::istringstream row(line);
            std::vector<double> v; double x;
            while (row >> x) v.push_back(x);
            if (v.size() != 15) continue;
            Face face;
            face.x = v[0] * sx; face.y = v[1] * sy; face.w = v[2] * sx; face.h = v[3] * sy;
            for (int k = 0; k < 10; ++k) face.lm[k] = v[4 + size_t(k)] * (k % 2 ? sy : sx);
            face.score = v[14];
            p.faces.push_back(face);
        }
    }
    return !p.faces.empty();
}
sink::RgbaImage resized(const sink::RgbaImage& in, unsigned w, unsigned h);
// The picture (and its faces) enlarged so the frame is `rows` tall: the sizes video has.
Picture enlarged(const Picture& p, unsigned rows) {
    Picture out;
    const double k = double(rows) / p.image.height;
    out.image = resized(p.image, unsigned(std::lround(p.image.width * k)), rows);
    out.faces = p.faces;
    for (auto& f : out.faces) {
        f.x *= k; f.y *= k; f.w *= k; f.h *= k;
        for (auto& v : f.lm) v *= k;
    }
    return out;
}
// Normalised distance from a face centre (1 = the box half size).
double faceDistance(const Face& f, double x, double y) {
    const double cx = f.x + f.w / 2, cy = f.y + f.h / 2;
    return std::hypot((x + 0.5 - cx) / (f.w / 2), (y + 0.5 - cy) / (f.h / 2));
}
bool inCore(const Picture& p, unsigned x, unsigned y) {
    for (const auto& f : p.faces) if (faceDistance(f, x, y) < 0.55) return true;
    return false;
}
bool farOutside(const Picture& p, unsigned x, unsigned y) {
    for (const auto& f : p.faces) if (faceDistance(f, x, y) < 2.6) return false;
    return true;
}
sink::RgbaImage resized(const sink::RgbaImage& in, unsigned w, unsigned h) {
    sink::RgbaImage out; out.width = w; out.height = h; out.pixels.resize(size_t(w) * h * 4);
    for (unsigned y = 0; y < h; ++y)
        for (unsigned x = 0; x < w; ++x) {
            const double sx = (x + 0.5) * in.width / w - 0.5, sy = (y + 0.5) * in.height / h - 0.5;
            const int x0 = std::clamp(int(std::floor(sx)), 0, int(in.width) - 1), y0 = std::clamp(int(std::floor(sy)), 0, int(in.height) - 1);
            const int x1 = std::min(x0 + 1, int(in.width) - 1), y1 = std::min(y0 + 1, int(in.height) - 1);
            const double fx = std::clamp(sx - x0, 0.0, 1.0), fy = std::clamp(sy - y0, 0.0, 1.0);
            for (int c = 0; c < 4; ++c) {
                const auto at = [&](int xx, int yy) { return double(in.pixels[(size_t(yy) * in.width + xx) * 4 + c]); };
                const double v = (at(x0, y0) * (1 - fx) + at(x1, y0) * fx) * (1 - fy) + (at(x0, y1) * (1 - fx) + at(x1, y1) * fx) * fy;
                out.pixels[(size_t(y) * w + x) * 4 + c] = uint8_t(std::clamp(std::lround(v), 0l, 255l));
            }
        }
    return out;
}
// The picture shifted by (dx, dy) inside a canvas of its own size, grey around it.
sink::RgbaImage shifted(const sink::RgbaImage& in, int dx, int dy) {
    sink::RgbaImage out = in;
    for (unsigned y = 0; y < in.height; ++y)
        for (unsigned x = 0; x < in.width; ++x) {
            const int sx = int(x) - dx, sy = int(y) - dy;
            uint8_t* d = out.pixels.data() + (size_t(y) * in.width + x) * 4;
            if (sx < 0 || sy < 0 || sx >= int(in.width) || sy >= int(in.height)) { d[0] = d[1] = d[2] = 96; d[3] = 255; continue; }
            std::memcpy(d, in.pixels.data() + (size_t(sy) * in.width + sx) * 4, 4);
        }
    return out;
}

AVFrame* rgbaFrame(const sink::RgbaImage& image) {
    AVFrame* f = av_frame_alloc();
    if (!f) return nullptr;
    f->format = AV_PIX_FMT_RGBA; f->width = int(image.width); f->height = int(image.height);
    f->color_range = AVCOL_RANGE_JPEG; f->color_trc = AVCOL_TRC_IEC61966_2_1; f->colorspace = AVCOL_SPC_RGB;
    if (av_frame_get_buffer(f, 32) < 0) { av_frame_free(&f); return nullptr; }
    for (unsigned y = 0; y < image.height; ++y)
        std::memcpy(f->data[0] + size_t(y) * f->linesize[0], image.pixels.data() + size_t(y) * image.width * 4, size_t(image.width) * 4);
    return f;
}

double pq(double nits) {
    const double y = std::pow(std::clamp(nits / 10000.0, 0.0, 1.0), 2610.0 / 16384.0);
    return std::pow((3424.0 / 4096.0 + 2413.0 / 128.0 * y) / (1 + 2392.0 / 128.0 * y), 2523.0 / 32.0);
}
struct Code10 { uint16_t y, cb, cr; };
Code10 encode2020(double r, double g, double b) {
    const double R = pq(r), G = pq(g), B = pq(b), Y = 0.2627 * R + 0.6780 * G + 0.0593 * B;
    const auto q = [](double v) { return uint16_t(std::clamp(std::lround(v), 0l, 1023l)); };
    return {q(64 + 876 * Y), q(512 + 896 * (B - Y) / 1.8814), q(512 + 896 * (R - Y) / 1.4746)};
}
// The picture as P010 PQ BT.2020 (SDR white at 203 nits), plus two 32x32 patches in
// the top-left corner: 1000-nit white and an out-of-709 green.
constexpr unsigned kPatch = 32;
bool hdrPatch(unsigned x, unsigned y, int& which) {
    which = -1;
    if (y >= 8 && y < 8 + kPatch && x >= 8 && x < 8 + kPatch) which = 0;
    if (y >= 8 && y < 8 + kPatch && x >= 48 && x < 48 + kPatch) which = 1;
    return which >= 0;
}
AVFrame* hdrFrame(const sink::RgbaImage& image) {
    AVFrame* f = av_frame_alloc();
    if (!f) return nullptr;
    f->format = AV_PIX_FMT_P010; f->width = int(image.width); f->height = int(image.height);
    f->color_range = AVCOL_RANGE_MPEG; f->colorspace = AVCOL_SPC_BT2020_NCL; f->color_primaries = AVCOL_PRI_BT2020;
    f->color_trc = AVCOL_TRC_SMPTE2084;
    if (av_frame_get_buffer(f, 32) < 0) { av_frame_free(&f); return nullptr; }
    std::vector<Code10> codes(size_t(image.width) * image.height);
    for (unsigned y = 0; y < image.height; ++y)
        for (unsigned x = 0; x < image.width; ++x) {
            int which = -1;
            Code10 c;
            if (hdrPatch(x, y, which)) c = which == 0 ? encode2020(1000, 1000, 1000) : encode2020(8, 120, 8);
            else {
                const uint8_t* p = image.pixels.data() + (size_t(y) * image.width + x) * 4;
                const double r = srgbToLinear(p[0] / 255.0), g = srgbToLinear(p[1] / 255.0), b = srgbToLinear(p[2] / 255.0);
                const double r2 = 0.6274 * r + 0.3293 * g + 0.0433 * b, g2 = 0.0691 * r + 0.9195 * g + 0.0114 * b, b2 = 0.0164 * r + 0.0880 * g + 0.8956 * b;
                c = encode2020(r2 * 203.0, g2 * 203.0, b2 * 203.0);
            }
            codes[size_t(y) * image.width + x] = c;
            reinterpret_cast<uint16_t*>(f->data[0] + size_t(y) * f->linesize[0])[x] = uint16_t(c.y << 6);
        }
    for (unsigned y = 0; y < image.height / 2; ++y)
        for (unsigned x = 0; x < image.width / 2; ++x) {
            uint32_t cb = 0, cr = 0;
            for (unsigned j = 0; j < 2; ++j) for (unsigned i = 0; i < 2; ++i) {
                const auto& c = codes[size_t(y * 2 + j) * image.width + x * 2 + i]; cb += c.cb; cr += c.cr;
            }
            auto* row = reinterpret_cast<uint16_t*>(f->data[1] + size_t(y) * f->linesize[1]);
            row[x * 2] = uint16_t(((cb + 2) / 4) << 6); row[x * 2 + 1] = uint16_t(((cr + 2) / 4) << 6);
        }
    return f;
}

// ---- graph without NGX ----------------------------------------------------------------
struct Gpu {
    gfx::D3D12DeviceContext ctx; gfx::CommandSlotRing ring;
    std::unique_ptr<pipeline::EnhanceGraph> graph = std::make_unique<pipeline::EnhanceGraph>(ctx, ring);
    pipeline::EnhanceGraphDesc desc;
    bool up = false, debug = std::getenv("VEYRA_BEAUTY_GPU_DEBUG") != nullptr;
    bool realtime = false;   // the next start() builds a realtime-preview graph (async swap network, like the live app)
    uint64_t frameId = 0;
    std::string error;
    bool start(const engine::EnhancementSettings& settings, unsigned w, unsigned h, bool hdr, bool still = true,
               const engine::ChainRuntimeOrder* order = nullptr, const std::wstring& model = {}, bool exportJob = false) {
        if (!up) {
            gfx::DeviceContextDesc device; Status st;
            device.enableDebugLayer = debug;
            if (!ctx.initialize(device, st) || !ring.initialize(ctx.device(), ctx.directQueue(), ctx.fence(), ctx.fenceEvent(), 4, st)) return false;
            up = true;
        } else { ring.drainQueue(); graph->shutdown(); }
        desc = {};
        desc.sourceWidth = desc.workWidth = w; desc.sourceHeight = desc.workHeight = h;
        desc.rgbInput = !hdr; desc.hdrInput = hdr; desc.hdrOutput = hdr;
        desc.stillImage = still; desc.noFeatures = true; desc.noNgx = true;
        desc.enableNr = desc.enableSr = desc.enableFg = false; desc.outputDitherStep = 0;
        engine::StageRequest request; request.width = w; request.height = h; request.stillImage = still;
        request.nodeOrder = order; request.exportJob = exportJob;
        engine::describeStages(request, settings, desc);
        desc.stillImage = still; desc.realtimePreview = realtime;
        if (!model.empty()) desc.beautyModelPath = model;
        if (!desc.fixedExecutionPlanError.empty()) { error = desc.fixedExecutionPlanError; std::cout << "plan error: " << error << std::endl; return false; }
        frameId = 0;
        return graph->initialize(desc) && graph->createViews();
    }
    bool render(AVFrame* frame, bool reset, sink::RgbaImage& out) {
        pipeline::EnhanceGraph::FrameOutputs outputs;
        const auto p0 = std::chrono::steady_clock::now();
        if (!graph->process(frame, double(frameId) * 1000.0 / 60.0, reset, outputs, frameId + 1)) return false;
        lastProcessMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p0).count();
        ++frameId;
        auto* texture = graph->videoFrameResource(outputs.videoSlot);
        if (!texture) return false;
        if (texture->GetDesc().Format == DXGI_FORMAT_R8G8B8A8_UNORM) return sink::readRgba8(ctx, ring, texture, out);
        return readHalf(texture, out);
    }
    double lastProcessMs = 0;   // CPU time inside EnhanceGraph::process for the last render()
    Microsoft::WRL::ComPtr<ID3D12Resource> readbackBuffer(UINT64 bytes) {
        D3D12_HEAP_PROPERTIES heap{}; heap.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC buffer{}; buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; buffer.Width = bytes;
        buffer.Height = 1; buffer.DepthOrArraySize = 1; buffer.MipLevels = 1; buffer.SampleDesc.Count = 1;
        buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        Microsoft::WRL::ComPtr<ID3D12Resource> readback;
        if (FAILED(ctx.device()->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readback)))) return nullptr;
        return readback;
    }
    // Raw copy of a buffer (left in `state` before and after).
    bool readBuffer(ID3D12Resource* buffer, D3D12_RESOURCE_STATES state, std::vector<uint8_t>& out) {
        if (!buffer) return false;
        const UINT64 bytes = buffer->GetDesc().Width;
        auto readback = readbackBuffer(bytes);
        Status st = Status::Ok; const auto slot = ring.slotCount() - 1; auto* list = readback ? ring.acquire(slot, st) : nullptr;
        if (!list) return false;
        D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition = {buffer, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, state, D3D12_RESOURCE_STATE_COPY_SOURCE};
        list->ResourceBarrier(1, &b);
        list->CopyBufferRegion(readback.Get(), 0, buffer, 0, bytes);
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter); list->ResourceBarrier(1, &b);
        if (!ring.submitAndSignal(slot) || !ring.waitIdle()) return false;
        uint8_t* data = nullptr; D3D12_RANGE range{0, SIZE_T(bytes)};
        if (FAILED(readback->Map(0, &range, reinterpret_cast<void**>(&data)))) return false;
        out.assign(data, data + bytes);
        D3D12_RANGE empty{}; readback->Unmap(0, &empty);
        return true;
    }
    // FP16 readback of the scRGB output (8 bytes per pixel in `out.pixels`).
    bool readHalf(ID3D12Resource* texture, sink::RgbaImage& out) {
        const auto d = texture->GetDesc();
        if (d.Format != DXGI_FORMAT_R16G16B16A16_FLOAT) return false;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{}; UINT64 bytes = 0;
        ctx.device()->GetCopyableFootprints(&d, 0, 1, 0, &fp, nullptr, nullptr, &bytes);
        auto readback = readbackBuffer(bytes);
        Status st = Status::Ok; const auto slot = ring.slotCount() - 1; auto* list = readback ? ring.acquire(slot, st) : nullptr;
        if (!list) return false;
        D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition = {texture, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE};
        list->ResourceBarrier(1, &b);
        D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
        src.pResource = texture; src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        dst.pResource = readback.Get(); dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; dst.PlacedFootprint = fp;
        list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter); list->ResourceBarrier(1, &b);
        if (!ring.submitAndSignal(slot) || !ring.waitIdle()) return false;
        uint8_t* data = nullptr; D3D12_RANGE range{0, SIZE_T(bytes)};
        if (FAILED(readback->Map(0, &range, reinterpret_cast<void**>(&data)))) return false;
        out.width = uint32_t(d.Width); out.height = d.Height; out.pixels.resize(size_t(out.width) * out.height * 8);
        for (UINT y = 0; y < out.height; ++y)
            std::memcpy(out.pixels.data() + size_t(y) * out.width * 8, data + fp.Offset + size_t(y) * fp.Footprint.RowPitch, size_t(out.width) * 8);
        D3D12_RANGE empty{}; readback->Unmap(0, &empty);
        return true;
    }
    // The tracked faces after the last frame: header + eight faces, 16 floats each.
    bool readFaces(std::vector<float>& faces) {
        auto* buffer = graph->beautyFacesBuffer();
        auto readback = buffer ? readbackBuffer(9 * 64) : nullptr;
        Status st = Status::Ok; const auto slot = ring.slotCount() - 1; auto* list = readback ? ring.acquire(slot, st) : nullptr;
        if (!list) return false;
        D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition = {buffer, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE};
        list->ResourceBarrier(1, &b);
        list->CopyBufferRegion(readback.Get(), 0, buffer, 0, 9 * 64);
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter); list->ResourceBarrier(1, &b);
        if (!ring.submitAndSignal(slot) || !ring.waitIdle()) return false;
        void* data = nullptr; D3D12_RANGE range{0, 9 * 64};
        if (FAILED(readback->Map(0, &range, &data))) return false;
        faces.resize(9 * 16);
        std::memcpy(faces.data(), data, 9 * 64);
        D3D12_RANGE empty{}; readback->Unmap(0, &empty);
        return true;
    }
    // The face outlines after the last frame: 8 slots x 128 float2 (BeautyFaces.hlsli kShape*).
    bool readShapes(std::vector<float>& shapes) {
        auto* buffer = graph->beautyShapesBuffer();
        constexpr UINT64 bytes = 8 * 128 * 8;
        auto readback = buffer ? readbackBuffer(bytes) : nullptr;
        Status st = Status::Ok; const auto slot = ring.slotCount() - 1; auto* list = readback ? ring.acquire(slot, st) : nullptr;
        if (!list) return false;
        D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition = {buffer, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE};
        list->ResourceBarrier(1, &b);
        list->CopyBufferRegion(readback.Get(), 0, buffer, 0, bytes);
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter); list->ResourceBarrier(1, &b);
        if (!ring.submitAndSignal(slot) || !ring.waitIdle()) return false;
        void* data = nullptr; D3D12_RANGE range{0, SIZE_T(bytes)};
        if (FAILED(readback->Map(0, &range, &data))) return false;
        shapes.resize(bytes / 4);
        std::memcpy(shapes.data(), data, size_t(bytes));
        D3D12_RANGE empty{}; readback->Unmap(0, &empty);
        return true;
    }
    std::optional<double> stageMs(diagnostics::GpuStage stage) {
        const auto m = graph->gpuMetrics();
        const auto& s = m.gpu[size_t(stage)];
        if (s.state != diagnostics::SampleState::Measured) return std::nullopt;
        return s.milliseconds;
    }
    unsigned debugErrors() {
        if (!debug || !up) return 0;
        Microsoft::WRL::ComPtr<ID3D12InfoQueue> info;
        if (FAILED(ctx.device()->QueryInterface(IID_PPV_ARGS(&info)))) { std::printf("D3D12 debug info queue unavailable\n"); return 1; }
        unsigned errors = 0;
        for (UINT64 i = 0; i < info->GetNumStoredMessagesAllowedByRetrievalFilter(); ++i) {
            SIZE_T size = 0; info->GetMessage(i, nullptr, &size); std::vector<uint8_t> storage(size);
            auto* message = reinterpret_cast<D3D12_MESSAGE*>(storage.data());
            if (SUCCEEDED(info->GetMessage(i, message, &size)) && message->Severity <= D3D12_MESSAGE_SEVERITY_ERROR) {
                std::printf("D3D12_ERROR id=%u %s\n", unsigned(message->ID), message->pDescription); ++errors;
            }
        }
        return errors;
    }
    ~Gpu() { if (up) { ring.drainQueue(); graph->shutdown(); ring.shutdown(); } }
};

// Header entry: meta.x (float index 12) is the face count as an integer.
uint32_t trackedCount(const std::vector<float>& faces) {
    uint32_t n = 0;
    if (faces.size() > 12) std::memcpy(&n, &faces[12], 4);
    return n;
}
BeautySettings restoreNode(float strength = 1.0f) { BeautySettings b; b.enabled = true; b.restore = true; b.restoreStrength = strength; return b; }
BeautySettings smoothNode(float amount = 0.6f, float radius = 4.0f) {
    BeautySettings b; b.enabled = true; b.smooth = true; b.smoothAmount = amount; b.radius = radius; b.detail = 0.5f; b.texture = 0.2f;
    return b;
}
// The strong end of the tuned range (amount 0.85, sigma 7, detail 0.4, texture 0.15).
BeautySettings strongNode() { auto b = smoothNode(0.85f, 7.0f); b.detail = 0.4f; b.texture = 0.15f; return b; }
engine::EnhancementSettings withBeauty(const BeautySettings& b) { engine::EnhancementSettings s; s.beauty = b; return s; }
// Mild enough that the face stays below white: the midpoint check needs unclipped values.
engine::EnhancementSettings graded(engine::EnhancementSettings s) {
    s.color.enabled = true; s.color.exposure = 0.3f; s.color.saturation = 25.0f; s.color.temperature = 25.0f;
    return s;
}
void save(const std::string& name, const sink::RgbaImage& image) {
    // saveImage does not replace an existing file: remove the last run's first.
    const auto path = gOut / (name + ".png");
    std::error_code ec;
    fs::remove(path, ec);
    if (image.pixels.size() == size_t(image.width) * image.height * 4 && !sink::saveImage(path.wstring(), image))
        std::printf("WARN could not save %s\n", path.string().c_str());
}

// 8-bit picture statistics.
struct Diff { size_t pixels = 0, differing = 0; int maxDiff = 0; double meanAbs = 0.0; };   // meanAbs: of the per-pixel max channel difference
template <typename Pred> Diff compare(const sink::RgbaImage& a, const sink::RgbaImage& b, Pred where) {
    Diff d;
    for (unsigned y = 0; y < a.height; ++y)
        for (unsigned x = 0; x < a.width; ++x) {
            if (!where(x, y)) continue;
            ++d.pixels;
            int m = 0;
            for (int c = 0; c < 3; ++c) m = std::max(m, std::abs(int(a.pixels[(size_t(y) * a.width + x) * 4 + c]) - int(b.pixels[(size_t(y) * a.width + x) * 4 + c])));
            d.differing += m > 0; d.maxDiff = std::max(d.maxDiff, m);
            d.meanAbs += m;
        }
    if (d.pixels) d.meanAbs /= double(d.pixels);
    return d;
}
// Mean absolute difference of the luma from its 3x3 mean: the fine texture.
template <typename Pred> double texture(const sink::RgbaImage& a, Pred where) {
    const auto luma = [&](int x, int y) {
        x = std::clamp(x, 0, int(a.width) - 1); y = std::clamp(y, 0, int(a.height) - 1);
        const uint8_t* p = a.pixels.data() + (size_t(y) * a.width + x) * 4;
        return 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
    };
    double sum = 0; size_t n = 0;
    for (unsigned y = 0; y < a.height; ++y)
        for (unsigned x = 0; x < a.width; ++x) {
            if (!where(x, y)) continue;
            double mean = 0;
            for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i) mean += luma(int(x) + i, int(y) + j);
            sum += std::abs(luma(int(x), int(y)) - mean / 9.0); ++n;
        }
    return n ? sum / double(n) : 0.0;
}

int finish(Gpu& gpu, const std::string& name) {
    const auto errors = gpu.debugErrors();
    check(errors == 0, name + ": no D3D12 debug-layer errors");
    return failures ? 1 : 0;
}

int offIdentityCase() {
    Picture p;
    check(loadPicture("lena", p), "off-identity: picture and reference faces");
    AVFrame* frame = rgbaFrame(p.image);
    auto gpu = std::make_unique<Gpu>();
    sink::RgbaImage plain, idle;
    BeautySettings idleNode; idleNode.enabled = true;
    bool ok = frame && gpu->start(engine::EnhancementSettings{}, p.image.width, p.image.height, false) && gpu->render(frame, true, plain) &&
              gpu->start(withBeauty(idleNode), p.image.width, p.image.height, false) && gpu->render(frame, true, idle);
    check(ok && gpu->graph->beautyNodesActive(), "off-identity: a graph with an idle beauty node runs");
    const auto d = compare(plain, idle, [](unsigned, unsigned) { return true; });
    std::printf("METRIC case=off-identity pixels=%zu differing=%zu\n", d.pixels, d.differing);
    check(ok && d.pixels > 0 && d.differing == 0, "off-identity: both sub-functions off is bit-identical to no node");
    av_frame_free(&frame);
    return finish(*gpu, "off-identity");
}

int restoreCase(const std::string& name, float strength) {
    Picture p;
    check(loadPicture("lena", p), name + ": picture and reference faces");
    AVFrame* frame = rgbaFrame(p.image);
    auto gpu = std::make_unique<Gpu>();
    sink::RgbaImage original, grade, restored;
    bool ok = frame && gpu->start(engine::EnhancementSettings{}, p.image.width, p.image.height, false) && gpu->render(frame, true, original) &&
              gpu->start(graded({}), p.image.width, p.image.height, false) && gpu->render(frame, true, grade) &&
              gpu->start(graded(withBeauty(restoreNode(strength))), p.image.width, p.image.height, false) && gpu->render(frame, true, restored);
    check(ok, name + ": ungraded, graded and graded + restore graphs run");
    if (ok) {
        std::vector<float> faces;
        ok = gpu->readFaces(faces);
        std::printf("METRIC case=%s trackedFaces=%u score=%.3f\n", name.c_str(), ok ? trackedCount(faces) : 0u, ok ? faces[16 + 6] : 0.0f);
        check(ok && trackedCount(faces) >= 1, name + ": the tracker found the face on the picture's own frame");
        const auto outside = compare(restored, grade, [&](unsigned x, unsigned y) { return farOutside(p, x, y); });
        std::printf("METRIC case=%s outsidePixels=%zu outsideDiffering=%zu\n", name.c_str(), outside.pixels, outside.differing);
        check(outside.pixels > 1000 && outside.differing == 0, name + ": far from the face the graded picture is bit-identical");
        if (strength >= 1.0f) {
            const auto core = compare(restored, original, [&](unsigned x, unsigned y) { return inCore(p, x, y); });
            std::printf("METRIC case=%s corePixels=%zu coreDiffering=%zu coreMax=%d\n", name.c_str(), core.pixels, core.differing, core.maxDiff);
            check(core.pixels > 2000 && core.differing == 0, name + ": the face core is the ungraded picture, bit for bit");
        } else {
            // Expected: the linear midpoint of the graded and ungraded pictures (8-bit inputs, +-2 levels).
            size_t n = 0, bad = 0, clipped = 0; int worst = 0;
            for (unsigned y = 0; y < p.image.height; ++y)
                for (unsigned x = 0; x < p.image.width; ++x) {
                    if (!inCore(p, x, y)) continue;
                    bool edge = false;
                    for (int c = 0; c < 3; ++c) {
                        const size_t i = (size_t(y) * p.image.width + x) * 4 + c;
                        edge |= grade.pixels[i] >= 254 || grade.pixels[i] <= 1 || original.pixels[i] >= 254 || original.pixels[i] <= 1;
                    }
                    if (edge) { ++clipped; continue; }
                    ++n;
                    for (int c = 0; c < 3; ++c) {
                        const size_t i = (size_t(y) * p.image.width + x) * 4 + c;
                        const double mid = linearToSrgb((srgbToLinear(original.pixels[i] / 255.0) + srgbToLinear(grade.pixels[i] / 255.0)) * 0.5) * 255.0;
                        const int e = int(std::abs(std::lround(mid) - long(restored.pixels[i])));
                        worst = std::max(worst, e); bad += e > 2;
                    }
                }
            std::printf("METRIC case=%s corePixels=%zu clippedSkipped=%zu coreWorst=%d coreOver2=%zu\n", name.c_str(), n, clipped, worst, bad);
            check(n > 2000 && bad == 0, name + ": the face core is the linear midpoint (within 2 levels)");
        }
        save(name + "-graded", grade); save(name + "-restored", restored);
    }
    av_frame_free(&frame);
    return finish(*gpu, name);
}

int smoothCase(const std::string& name, const std::string& stem, BeautySettings setting) {
    // Native size: an enlarged picture has lost the skin texture the check measures.
    Picture p;
    check(loadPicture(stem, p), name + ": picture and reference faces");
    AVFrame* frame = rgbaFrame(p.image);
    auto gpu = std::make_unique<Gpu>();
    sink::RgbaImage off, on, mask;
    BeautySettings masked = setting; masked.showMask = true;
    bool ok = frame && gpu->start(engine::EnhancementSettings{}, p.image.width, p.image.height, false) && gpu->render(frame, true, off) &&
              gpu->start(withBeauty(setting), p.image.width, p.image.height, false) && gpu->render(frame, true, on) &&
              gpu->start(withBeauty(masked), p.image.width, p.image.height, false) && gpu->render(frame, true, mask);
    check(ok, name + ": graphs without and with smoothing run");
    if (ok) {
        save(name + "-off", off); save(name + "-on", on); save(name + "-mask", mask);
        const auto outside = compare(on, off, [&](unsigned x, unsigned y) { return farOutside(p, x, y); });
        // Skin texture: the face core minus the eyes; the eyes on their own.
        const auto nearEye = [&](unsigned x, unsigned y) {
            for (const auto& f : p.faces)
                for (int e = 0; e < 2; ++e)
                    if (std::hypot(x + 0.5 - f.lm[e * 2], y + 0.5 - f.lm[e * 2 + 1]) < f.w * 0.09) return true;
            return false;
        };
        const auto skin = [&](unsigned x, unsigned y) { return inCore(p, x, y) && !nearEye(x, y); };
        const double skinBefore = texture(off, skin), skinAfter = texture(on, skin);
        const double eyeBefore = texture(off, nearEye), eyeAfter = texture(on, nearEye);
        const auto changed = compare(on, off, [&](unsigned x, unsigned y) { return inCore(p, x, y); });
        std::printf("METRIC case=%s faces=%zu outsidePixels=%zu outsideDiffering=%zu coreChanged=%zu/%zu skinTexture=%.3f->%.3f (%.1f%%) eyeTexture=%.3f->%.3f (%.1f%%)\n",
                    name.c_str(), p.faces.size(), outside.pixels, outside.differing, changed.differing, changed.pixels, skinBefore, skinAfter,
                    100.0 * (skinAfter / skinBefore - 1.0), eyeBefore, eyeAfter, 100.0 * (eyeAfter / std::max(eyeBefore, 1e-9) - 1.0));
        check(outside.pixels > 1000 && outside.differing == 0, name + ": far from every face nothing changes");
        check(changed.differing * 4 > changed.pixels, name + ": the face is processed");
        const double skinDrop = 1.0 - skinAfter / skinBefore, eyeDrop = 1.0 - eyeAfter / std::max(eyeBefore, 1e-9);
        check(skinDrop > 0.08, name + ": fine skin texture in the face drops by more than 8%");
        check(eyeDrop < skinDrop, name + ": the eyes lose less of their detail than the skin (detail protection)");
    }
    av_frame_free(&frame);
    return finish(*gpu, name);
}

int twoNodeCase() {
    Picture p;
    check(loadPicture("lena", p), "two-nodes: picture and reference faces");
    AVFrame* frame = rgbaFrame(p.image);
    auto gpu = std::make_unique<Gpu>();
    // Node mode: smoothing, then a full restore.
    engine::EffectChain chain; chain.mode = engine::ChainMode::Node;
    auto& a = chain.nodes[chain.nodeCount++]; a.type = EffectType::Beauty; a.enabled = true; a.beauty = smoothNode(1.0f, 6.0f);
    auto& b = chain.nodes[chain.nodeCount++]; b.type = EffectType::Beauty; b.enabled = true; b.beauty = restoreNode(1.0f);
    engine::EnhancementSettings settings; engine::fromChain(chain, settings);
    const auto order = engine::runtimeOrder(chain);
    engine::EffectChain smoothOnly = chain; smoothOnly.nodeCount = 1;
    engine::EnhancementSettings first; engine::fromChain(smoothOnly, first);
    const auto firstOrder = engine::runtimeOrder(smoothOnly);
    sink::RgbaImage original, smoothed, both;
    bool ok = frame && gpu->start(engine::EnhancementSettings{}, p.image.width, p.image.height, false) && gpu->render(frame, true, original) &&
              gpu->start(first, p.image.width, p.image.height, false, true, &*firstOrder) && gpu->render(frame, true, smoothed) &&
              gpu->start(settings, p.image.width, p.image.height, false, true, &*order) && gpu->render(frame, true, both);
    check(ok, "two-nodes: node chains run");
    if (ok) {
        const auto changed = compare(smoothed, original, [&](unsigned x, unsigned y) { return inCore(p, x, y); });
        const auto core = compare(both, original, [&](unsigned x, unsigned y) { return inCore(p, x, y); });
        std::printf("METRIC case=two-nodes smoothedCoreChanged=%zu/%zu restoredCoreDiffering=%zu\n", changed.differing, changed.pixels, core.differing);
        check(changed.differing * 4 > changed.pixels, "two-nodes: the first node changes the face");
        check(core.pixels > 2000 && core.differing == 0, "two-nodes: the second node's restore undoes the first in the face core");
    }
    av_frame_free(&frame);
    return finish(*gpu, "two-nodes");
}

int hdrCase() {
    Picture p;
    check(loadPicture("lena", p), "hdr: picture and reference faces");
    AVFrame* frame = hdrFrame(p.image);
    auto gpu = std::make_unique<Gpu>();
    auto on = withBeauty(smoothNode(0.8f, 4.0f)); on.beauty.restore = true; on.beauty.restoreStrength = 0.5f;
    on.hdrOutputMode = engine::HdrOutputMode::ScRgb;
    engine::EnhancementSettings offSettings; offSettings.hdrOutputMode = engine::HdrOutputMode::ScRgb;
    sink::RgbaImage off, out;
    bool ok = frame && gpu->start(offSettings, p.image.width, p.image.height, true) && gpu->render(frame, true, off) &&
              gpu->start(on, p.image.width, p.image.height, true) && gpu->render(frame, true, out) &&
              out.pixels.size() == size_t(p.image.width) * p.image.height * 8 && off.pixels.size() == out.pixels.size();
    check(ok, "hdr: HDR graphs run (scRGB FP16 output)");
    if (ok) {
        const auto* a = reinterpret_cast<const uint16_t*>(out.pixels.data());
        const auto* b = reinterpret_cast<const uint16_t*>(off.pixels.data());
        bool finite = true; size_t patch = 0, patchDiffering = 0, negative = 0, core = 0, coreChanged = 0; float peak = 0;
        for (unsigned y = 0; y < p.image.height; ++y)
            for (unsigned x = 0; x < p.image.width; ++x) {
                const size_t i = size_t(y) * p.image.width + x;
                bool differs = false;
                for (int c = 0; c < 3; ++c) {
                    const float v = DirectX::PackedVector::XMConvertHalfToFloat(a[i * 4 + c]);
                    finite = finite && std::isfinite(v);
                    differs |= a[i * 4 + c] != b[i * 4 + c];
                }
                int which = -1;
                if (hdrPatch(x, y, which) && x % kPatch > 1 && y % kPatch > 1) {
                    ++patch; patchDiffering += differs;
                    if (which == 0) peak = std::max(peak, DirectX::PackedVector::XMConvertHalfToFloat(a[i * 4]));
                    if (which == 1) negative += DirectX::PackedVector::XMConvertHalfToFloat(a[i * 4]) < 0.0f;
                }
                if (inCore(p, x, y)) { ++core; coreChanged += differs; }
            }
        std::printf("METRIC case=hdr finite=%d patchPixels=%zu patchDiffering=%zu peak=%.3f negativeGreen=%zu coreChanged=%zu/%zu\n",
                    finite, patch, patchDiffering, peak, negative, coreChanged, core);
        check(finite, "hdr: no NaN or infinity");
        check(patch > 1000 && patchDiffering == 0, "hdr: the 1000-nit and out-of-709 patches outside the face are bit-identical");
        check(peak > 10.0f && negative > 400, "hdr: the highlight keeps its level and the green keeps its negative components");
        check(coreChanged * 4 > core, "hdr: the face is processed");
    }
    av_frame_free(&frame);
    return finish(*gpu, "hdr");
}

int trackingCase() {
    Picture p;
    check(loadPicture("lena", p), "tracking: picture and reference faces");
    auto gpu = std::make_unique<Gpu>();
    auto settings = withBeauty(restoreNode(1.0f));
    settings.beautyDetection.stability = 0.5f;
    bool ok = gpu->start(settings, p.image.width, p.image.height, false, false);
    check(ok, "tracking: video-timed graph runs");
    const int frames = 48, step = 3;   // 3 px per frame at 60 fps
    std::vector<float> faces;
    double worst = 0;
    for (int i = 0; ok && i < frames; ++i) {
        const auto moved = shifted(p.image, i * step - frames * step / 2, 0);
        AVFrame* frame = rgbaFrame(moved);
        sink::RgbaImage out;
        ok = frame && gpu->render(frame, i == 0, out) && gpu->readFaces(faces);
        av_frame_free(&frame);
        if (!ok || trackedCount(faces) < 1) { ok = false; break; }
        const double expected = (p.faces[0].x + p.faces[0].w / 2 + (i * step - frames * step / 2)) / p.image.width;
        if (i >= 8) worst = std::max(worst, std::abs(double(faces[16]) - expected) * p.image.width);
    }
    const uint64_t detections = gpu->graph->beautyDetections();
    std::printf("METRIC case=tracking frames=%d detections=%llu worstCentreErrorPx=%.2f faceWidthPx=%.1f\n", frames,
                (unsigned long long)detections, worst, p.faces.empty() ? 0.0 : p.faces[0].w);
    check(ok, "tracking: the face is tracked on every frame");
    check(detections == uint64_t(frames), "tracking: every frame of the video is detected");
    check(ok && worst < 0.03 * p.faces[0].w, "tracking: the tracked centre stays within 3% of the face width of the moving face");
    // A reset (seek) detects on the very next frame.
    AVFrame* frame = rgbaFrame(p.image);
    sink::RgbaImage out;
    const auto before = gpu->graph->beautyDetections();
    ok = frame && gpu->render(frame, true, out);
    check(ok && gpu->graph->beautyDetections() == before + 1, "tracking: a reset frame detects immediately");
    av_frame_free(&frame);
    return finish(*gpu, "tracking");
}

// A face that rests, crosses the picture fast (16 px a frame at 60 fps, about six face
// widths a second) and stops. The tracked centre has to follow within a few percent of
// the face width and must not overshoot where the face stops: the 15 Hz predicting
// filter this replaces trailed by more than half a face and overshot by as much.
int trackingMotionCase() {
    Picture p;
    check(loadPicture("lena", p), "tracking-motion: picture and reference faces");
    const unsigned width = 1280, height = 640, x0 = 64, y0 = 64;
    sink::RgbaImage canvas; canvas.width = width; canvas.height = height; canvas.pixels.assign(size_t(width) * height * 4, 96);
    for (size_t i = 3; i < canvas.pixels.size(); i += 4) canvas.pixels[i] = 255;
    for (unsigned y = 0; y < p.image.height && y0 + y < height; ++y)
        std::memcpy(canvas.pixels.data() + (size_t(y0 + y) * width + x0) * 4, p.image.pixels.data() + size_t(y) * p.image.width * 4,
                    size_t(p.image.width) * 4);
    auto gpu = std::make_unique<Gpu>();
    auto settings = withBeauty(restoreNode(1.0f));
    settings.beautyDetection.quality = 2;
    settings.beautyDetection.stability = 0.5f;
    bool ok = gpu->start(settings, width, height, false, false);
    check(ok, "tracking-motion: video-timed graph runs");
    const int rest = 12, move = 30, after = 30, speed = 16;
    std::vector<double> error;   // tracked centre minus the true one, pixels
    std::vector<float> faces;
    const double reference = p.faces[0].x + p.faces[0].w / 2 + x0;
    for (int i = 0; ok && i < rest + move + after; ++i) {
        const int dx = std::clamp(i - rest, 0, move) * speed;
        AVFrame* frame = rgbaFrame(shifted(canvas, dx, 0));
        sink::RgbaImage out;
        ok = frame && gpu->render(frame, i == 0, out) && gpu->readFaces(faces) && trackedCount(faces) >= 1;
        av_frame_free(&frame);
        if (ok) error.push_back(double(faces[16]) * width - (reference + dx));
    }
    check(ok, "tracking-motion: the face is tracked on every frame");
    if (!ok) return finish(*gpu, "tracking-motion");
    // The detector's own offset at this size, measured at rest, is not tracking error.
    double bias = 0;
    for (int i = 4; i < rest; ++i) bias += error[i];
    bias /= double(rest - 4);
    double lag = 0, overshoot = 0, settled = -1;
    for (int i = rest + 4; i < rest + move; ++i) lag = std::max(lag, -(error[i] - bias));
    for (int i = rest + move; i < rest + move + after; ++i) overshoot = std::max(overshoot, error[i] - bias);
    for (int i = rest + move; i < rest + move + after; ++i) {
        bool calm = true;
        for (int k = i; k < rest + move + after; ++k) calm = calm && std::abs(error[k] - bias) < 0.015 * p.faces[0].w;
        if (calm) { settled = i - (rest + move); break; }
    }
    const double w = p.faces[0].w;
    std::printf("METRIC case=tracking-motion faceWidthPx=%.1f speedPxPerFrame=%d detections=%llu lagFaceWidths=%.4f overshootFaceWidths=%.4f "
                "settleFrames=%.0f\n", w, speed, (unsigned long long)gpu->graph->beautyDetections(), lag / w, overshoot / w, settled);
    check(gpu->graph->beautyDetections() == uint64_t(rest + move + after), "tracking-motion: every frame is detected");
    check(lag < 0.06 * w, "tracking-motion: a fast face is followed within 6% of its width");
    check(overshoot < 0.025 * w, "tracking-motion: the region does not overshoot where the face stops");
    check(settled >= 0 && settled <= 8, "tracking-motion: the region settles within 8 frames of the stop");
    return finish(*gpu, "tracking-motion");
}

// --- face mesh -------------------------------------------------------------------
// MediaPipe face_mesh_connections (v0.8.9) as closed outlines, as BeautyMeshDecode.hlsl:
// contour 36, lips 20, left eye 16, right eye 16, left brow 10, right brow 10.
constexpr int kOutline[108] = {
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
    150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
    276, 283, 282, 295, 285, 336, 296, 334, 293, 300,
    46, 53, 52, 65, 55, 107, 66, 105, 63, 70};
constexpr int kOutlineFirst[6] = {0, 36, 56, 72, 88, 98}, kOutlineCount[6] = {36, 20, 16, 16, 10, 10};
using Point = std::array<double, 2>;
// The reference points of one face (scripts/beauty/facemesh-reference.py), picture pixels.
bool loadMesh(const std::string& stem, int index, std::vector<Point>& points) {
    std::ifstream in(gRefs / "mesh" / (stem + "-" + std::to_string(index)) / "landmarks.txt");
    points.clear();
    Point p;
    while (in >> p[0] >> p[1]) points.push_back(p);
    return points.size() == 468;
}
std::vector<Point> outline(const std::vector<Point>& points, int part) {
    std::vector<Point> out;
    for (int k = 0; k < kOutlineCount[part]; ++k) out.push_back(points[size_t(kOutline[kOutlineFirst[part] + k])]);
    return out;
}
// Signed distance (negative inside) from a pixel centre to a closed outline.
double outlineDistance(const std::vector<Point>& poly, double px, double py) {
    double best = 1e30; bool inside = false;
    for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
        const auto& a = poly[i]; const auto& b = poly[j];
        const double ex = b[0] - a[0], ey = b[1] - a[1], wx = px - a[0], wy = py - a[1];
        const double s = std::clamp((wx * ex + wy * ey) / std::max(ex * ex + ey * ey, 1e-12), 0.0, 1.0);
        best = std::min(best, std::hypot(wx - ex * s, wy - ey * s));
        if ((a[1] > py) != (b[1] > py) && px < ex * (py - a[1]) / (b[1] - a[1]) + a[0]) inside = !inside;
    }
    return inside ? -best : best;
}
double outlineWidth(const std::vector<Point>& poly) {
    double lo = 1e30, hi = -1e30;
    for (const auto& p : poly) { lo = std::min(lo, p[0]); hi = std::max(hi, p[0]); }
    return hi - lo;
}

// The graph's outlines against the reference points: the network in the real
// pipeline (crop from the tracked box, decode, outline gathering).
int meshLandmarksCase() {
    double worstMean = 0, worstMax = 0;
    int pictures = 0;
    for (const char* stem : {"lena", "astronaut", "gta-f040", "gta-f052"}) {
        Picture p;
        std::vector<Point> reference;
        if (!loadPicture(stem, p) || !loadMesh(stem, 0, reference)) { check(false, std::string("mesh-landmarks: references for ") + stem); continue; }
        AVFrame* frame = rgbaFrame(p.image);
        auto gpu = std::make_unique<Gpu>();
        sink::RgbaImage out;
        std::vector<float> shapes;
        const bool ok = frame && gpu->start(withBeauty(restoreNode()), p.image.width, p.image.height, false) && gpu->render(frame, true, out) &&
                        gpu->readShapes(shapes);
        av_frame_free(&frame);
        check(ok && shapes[0] > 0.5f, std::string("mesh-landmarks: ") + stem + " has a usable mesh");
        if (!ok || shapes[0] <= 0.5f) continue;
        const double width = outlineWidth(outline(reference, 0));
        double sum = 0, worst = 0;
        for (int k = 0; k < 108; ++k) {
            const double x = double(shapes[size_t(8 + k) * 2]) * p.image.width, y = double(shapes[size_t(8 + k) * 2 + 1]) * p.image.height;
            const auto& r = reference[size_t(kOutline[k])];
            const double e = std::hypot(x - r[0], y - r[1]) / width;
            sum += e; worst = std::max(worst, e);
        }
        std::printf("METRIC case=mesh-landmarks picture=%s faceWidthPx=%.1f meshScore=%.3f meanError=%.4f maxError=%.4f (face widths)\n", stem,
                    width, shapes[1], sum / 108, worst);
        worstMean = std::max(worstMean, sum / 108); worstMax = std::max(worstMax, worst);
        ++pictures;
        if (!gpu->debug) continue;
        check(gpu->debugErrors() == 0, std::string("mesh-landmarks: D3D12 debug layer for ") + stem);
    }
    check(pictures == 4, "mesh-landmarks: every picture ran");
    check(worstMean < 0.025, "mesh-landmarks: outline points within 2.5% of the face width on average");
    check(worstMax < 0.08, "mesh-landmarks: every outline point within 8% of the face width");
    return failures ? 1 : 0;
}

// Full face restore under a grade follows the face contour: the original inside it,
// the graded picture outside it - also where the old oval reached (hair, hat brim).
int meshContourCase() {
    Picture p;
    std::vector<Point> reference;
    check(loadPicture("lena", p) && loadMesh("lena", 0, reference), "mesh-contour: picture and reference points");
    AVFrame* frame = rgbaFrame(p.image);
    auto gpu = std::make_unique<Gpu>();
    sink::RgbaImage original, grade, restored;
    const BeautySettings node = restoreNode(1.0f);
    bool ok = frame && gpu->start(engine::EnhancementSettings{}, p.image.width, p.image.height, false) && gpu->render(frame, true, original) &&
              gpu->start(graded({}), p.image.width, p.image.height, false) && gpu->render(frame, true, grade) &&
              gpu->start(graded(withBeauty(node)), p.image.width, p.image.height, false) && gpu->render(frame, true, restored);
    av_frame_free(&frame);
    check(ok, "mesh-contour: ungraded, graded and graded + restore graphs run");
    if (!ok) return finish(*gpu, "mesh-contour");
    const auto contour = outline(reference, 0);
    const Face& f = p.faces[0];
    const double width = f.w;      // the node's unit: the detector's box width
    const double grow = node.regionExpand * width, soft = std::max(node.feather * width, 1.5);
    const double tolerance = 0.03 * width + 2.0;   // the graph's points against the reference ones
    const auto inside = compare(restored, original, [&](unsigned x, unsigned y) {
        return outlineDistance(contour, x + 0.5, y + 0.5) < grow - soft / 2 - tolerance;
    });
    const auto outside = compare(restored, grade, [&](unsigned x, unsigned y) {
        return outlineDistance(contour, x + 0.5, y + 0.5) > grow + soft / 2 + tolerance;
    });
    // Where the oval from the box (Beauty.hlsli BeautyFaceOval, the mask before the mesh) restored
    // at least half way, but the contour does not reach.
    const double ex = f.lm[2] - f.lm[0], ey = f.lm[3] - f.lm[1], el = std::max(std::hypot(ex, ey), 1e-9);
    const double rc = (ex < 0 ? -ex : ex) / el, rs = (ex < 0 ? -ey : ey) / el;
    const double ocx = f.x + f.w / 2 + rs * 0.06 * f.h, ocy = f.y + f.h / 2 - rc * 0.06 * f.h;
    const double ax = f.w / 2 * (1.0 + node.regionExpand), ay = f.h / 2 * 1.12 * (1.0 + node.regionExpand);
    const auto oldOval = [&](unsigned x, unsigned y) {
        const double dx = x + 0.5 - ocx, dy = y + 0.5 - ocy;
        const double u = dx * rc + dy * rs, v = -dx * rs + dy * rc;
        return std::hypot(u / ax, v / ay) < 1.0;
    };
    const auto between = compare(restored, grade, [&](unsigned x, unsigned y) {
        return oldOval(x, y) && outlineDistance(contour, x + 0.5, y + 0.5) > grow + soft / 2 + tolerance;
    });
    std::printf("METRIC case=mesh-contour insidePixels=%zu insideDiffering=%zu outsidePixels=%zu outsideDiffering=%zu ovalOnlyPixels=%zu ovalOnlyDiffering=%zu\n",
                inside.pixels, inside.differing, outside.pixels, outside.differing, between.pixels, between.differing);
    check(inside.pixels > 5000 && inside.differing == 0, "mesh-contour: inside the face contour the picture is the ungraded original");
    check(outside.pixels > 5000 && outside.differing == 0, "mesh-contour: outside the contour the graded picture is untouched");
    check(between.pixels > 500 && between.differing == 0, "mesh-contour: hair and background the old oval covered keep the grade");
    save("mesh-contour-restored", restored);
    return finish(*gpu, "mesh-contour");
}

// Smoothing leaves the eyes, brows and lips exactly as they were and still smooths the skin.
int meshFeaturesCase() {
    Picture p;
    std::vector<Point> reference;
    check(loadPicture("lena", p) && loadMesh("lena", 0, reference), "mesh-features: picture and reference points");
    AVFrame* frame = rgbaFrame(p.image);
    auto gpu = std::make_unique<Gpu>();
    sink::RgbaImage plain, smoothed;
    bool ok = frame && gpu->start(engine::EnhancementSettings{}, p.image.width, p.image.height, false) && gpu->render(frame, true, plain) &&
              gpu->start(withBeauty(strongNode()), p.image.width, p.image.height, false) && gpu->render(frame, true, smoothed);
    av_frame_free(&frame);
    check(ok, "mesh-features: plain and smoothing graphs run");
    if (!ok) return finish(*gpu, "mesh-features");
    // The graph's points are within 1% of the face width of the reference ones (mesh-landmarks).
    const double width = p.faces[0].w, tolerance = 0.012 * width + 1.0;
    std::vector<std::vector<Point>> features;
    for (int part = 1; part < 6; ++part) features.push_back(outline(reference, part));
    const auto inFeature = [&](unsigned x, unsigned y) {
        for (const auto& poly : features) if (outlineDistance(poly, x + 0.5, y + 0.5) < -tolerance) return true;
        return false;
    };
    const auto kept = compare(smoothed, plain, inFeature);
    const auto contour = outline(reference, 0);
    const auto skin = [&](unsigned x, unsigned y) {
        if (outlineDistance(contour, x + 0.5, y + 0.5) > -0.08 * width) return false;
        for (const auto& poly : features) if (outlineDistance(poly, x + 0.5, y + 0.5) < 0.06 * width) return false;
        return true;
    };
    const double before = texture(plain, skin), after = texture(smoothed, skin);
    std::printf("METRIC case=mesh-features featurePixels=%zu featureDiffering=%zu skinTexture=%.3f->%.3f (%.1f%%)\n", kept.pixels, kept.differing,
                before, after, 100.0 * (after / std::max(before, 1e-9) - 1.0));
    check(kept.pixels > 400 && kept.differing == 0, "mesh-features: eyes, brows and lips are not smoothed at all");
    check(after < before * 0.92, "mesh-features: the skin between them is still smoothed");
    save("mesh-features-smoothed", smoothed);
    return finish(*gpu, "mesh-features");
}

int noModelCase() {
    Picture p;
    check(loadPicture("lena", p), "no-model: picture");
    AVFrame* frame = rgbaFrame(p.image);
    auto gpu = std::make_unique<Gpu>();
    sink::RgbaImage plain, out;
    const std::wstring missing = (gOut / L"no-such-model.onnx").wstring();
    bool ok = frame && gpu->start(engine::EnhancementSettings{}, p.image.width, p.image.height, false) && gpu->render(frame, true, plain) &&
              gpu->start(withBeauty(restoreNode()), p.image.width, p.image.height, false, true, nullptr, missing) && gpu->render(frame, true, out);
    check(ok && !gpu->graph->beautyDetectorReady() && !gpu->graph->beautyNotice().empty(), "no-model: preview runs and says why beauty is off");
    const auto d = compare(plain, out, [](unsigned, unsigned) { return true; });
    check(ok && d.differing == 0, "no-model: without faces the picture is unchanged");
    const bool exported = gpu->start(withBeauty(restoreNode()), p.image.width, p.image.height, false, false, nullptr, missing, true);
    check(!exported, "no-model: an export with beauty refuses to start without the detector");
    av_frame_free(&frame);
    return finish(*gpu, "no-model");
}

int timingCase(const std::string& name, unsigned width, unsigned height) {
    Picture crowd, portrait;
    check(loadPicture("largest_selfie", crowd) && loadPicture("lena", portrait), name + ": pictures");
    // A crowd (many small faces) and a close-up (one face across half the frame height).
    const auto crowdImage = resized(crowd.image, width, height);
    sink::RgbaImage close; close.width = width; close.height = height; close.pixels.assign(size_t(width) * height * 4, 96);
    const unsigned side = height;   // lena 512 -> the full height
    const auto big = resized(portrait.image, side, side);
    for (unsigned y = 0; y < side; ++y)
        std::memcpy(close.pixels.data() + (size_t(y) * width + (width - side) / 2) * 4, big.pixels.data() + size_t(y) * side * 4, size_t(side) * 4);
    sink::RgbaImage empty; empty.width = width; empty.height = height; empty.pixels.assign(size_t(width) * height * 4, 96);
    for (size_t i = 3; i < empty.pixels.size(); i += 4) { empty.pixels[i] = 255; close.pixels[i] = 255; }
    struct Run { const char* label; const sink::RgbaImage* image; BeautySettings node; };
    BeautySettings both = smoothNode(0.6f, 4.0f); both.restore = true;
    const Run runs[] = {{"close-restore", &close, restoreNode()}, {"close-smooth", &close, smoothNode()}, {"close-both", &close, both},
                        {"crowd-both", &crowdImage, both}, {"no-face-both", &empty, both}};
    for (const auto& run : runs) {
        auto gpu = std::make_unique<Gpu>();
        AVFrame* frame = rgbaFrame(*run.image);
        bool ok = frame && gpu->start(withBeauty(run.node), width, height, false, false);
        std::vector<double> node, detect, detectAll;
        sink::RgbaImage out;
        for (int i = 0; ok && i < 64; ++i) {
            ok = gpu->render(frame, i == 0, out);
            if (i < 8) continue;
            if (const auto ms = gpu->stageMs(diagnostics::beautyNodeStage(0))) node.push_back(*ms);
            if (const auto ms = gpu->stageMs(diagnostics::GpuStage::BeautyDetect)) {
                detectAll.push_back(*ms);
                if (*ms > 0.05) detect.push_back(*ms);
            }
        }
        av_frame_free(&frame);
        const auto median = [](std::vector<double> v) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        const auto p95 = [](std::vector<double> v) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[std::min(v.size() - 1, v.size() * 95 / 100)]; };
        const auto mean = [](const std::vector<double>& v) { double s = 0; for (double x : v) s += x; return v.empty() ? 0.0 : s / double(v.size()); };
        std::printf("TIMING extent=%ux%u content=%s nodeMedianMs=%.3f nodeP95Ms=%.3f detectMeanMs=%.3f detectFrameMedianMs=%.3f detectFrameP95Ms=%.3f samples=%zu detectFrames=%zu faces=%u\n",
                    width, height, run.label, median(node), p95(node), mean(detectAll), median(detect), p95(detect), node.size(), detect.size(),
                    gpu->graph->beautyFaceCount());
        check(ok && node.size() > 40, name + " " + run.label + ": measured");
    }
    return failures ? 1 : 0;
}

// Tuning aid, not a check: VEYRA_BEAUTY_TUNE="tag;stems;amount;radius;detail;texture;rows" runs
// the smoothing on each picture (rows 0 = native size) and writes the largest face
// before | after as <tag>-<stem>.png, with the skin / eye texture change.
int tuneCase() {
    const char* spec = std::getenv("VEYRA_BEAUTY_TUNE");
    if (!spec) { std::printf("VEYRA_BEAUTY_TUNE not set\n"); return 2; }
    std::vector<std::string> f;
    { std::stringstream s(spec); std::string item; while (std::getline(s, item, ';')) f.push_back(item); }
    if (f.size() != 7) { std::printf("bad VEYRA_BEAUTY_TUNE\n"); return 2; }
    BeautySettings b = smoothNode(std::stof(f[2]), std::stof(f[3]));
    b.detail = std::stof(f[4]); b.texture = std::stof(f[5]);
    const unsigned rows = unsigned(std::stoul(f[6]));
    std::stringstream stems(f[1]); std::string stem;
    while (std::getline(stems, stem, ',')) {
        Picture loaded;
        if (!loadPicture(stem, loaded)) { check(false, "tune: picture " + stem); continue; }
        const Picture p = rows ? enlarged(loaded, rows) : loaded;
        AVFrame* frame = rgbaFrame(p.image);
        auto gpu = std::make_unique<Gpu>();
        sink::RgbaImage off, on;
        const bool ok = frame && gpu->start(engine::EnhancementSettings{}, p.image.width, p.image.height, false) && gpu->render(frame, true, off) &&
                        gpu->start(withBeauty(b), p.image.width, p.image.height, false) && gpu->render(frame, true, on);
        av_frame_free(&frame);
        if (!ok) { check(false, "tune: graph " + stem); continue; }
        const auto nearEye = [&](unsigned x, unsigned y) {
            for (const auto& face : p.faces)
                for (int e = 0; e < 2; ++e)
                    if (std::hypot(x + 0.5 - face.lm[e * 2], y + 0.5 - face.lm[e * 2 + 1]) < face.w * 0.09) return true;
            return false;
        };
        const auto skin = [&](unsigned x, unsigned y) { return inCore(p, x, y) && !nearEye(x, y); };
        const double s0 = texture(off, skin), s1 = texture(on, skin), e0 = texture(off, nearEye), e1 = texture(on, nearEye);
        const auto changed = compare(on, off, [&](unsigned x, unsigned y) { return inCore(p, x, y); });
        std::printf("TUNE tag=%s stem=%s size=%ux%u skin=%.3f->%.3f (%.1f%%) eyes=%.3f->%.3f (%.1f%%) coreMaxDiff=%d\n", f[0].c_str(), stem.c_str(),
                    p.image.width, p.image.height, s0, s1, 100.0 * (s1 / std::max(s0, 1e-9) - 1.0), e0, e1, 100.0 * (e1 / std::max(e0, 1e-9) - 1.0), changed.maxDiff);
        // Largest face, 1.4x its box, before | after.
        const auto& face = *std::max_element(p.faces.begin(), p.faces.end(), [](const Face& a, const Face& c) { return a.h < c.h; });
        const int side = int(std::max(face.w, face.h) * 1.4);
        const int x0 = std::clamp(int(face.x + face.w / 2) - side / 2, 0, std::max(0, int(p.image.width) - side));
        const int y0 = std::clamp(int(face.y + face.h / 2) - side / 2, 0, std::max(0, int(p.image.height) - side));
        const int w = std::min(side, int(p.image.width)), h = std::min(side, int(p.image.height));
        sink::RgbaImage pair; pair.width = uint32_t(w * 2 + 4); pair.height = uint32_t(h); pair.pixels.assign(size_t(pair.width) * pair.height * 4, 255);
        for (int y = 0; y < h; ++y) {
            std::memcpy(pair.pixels.data() + (size_t(y) * pair.width) * 4, off.pixels.data() + (size_t(y0 + y) * off.width + x0) * 4, size_t(w) * 4);
            std::memcpy(pair.pixels.data() + (size_t(y) * pair.width + w + 4) * 4, on.pixels.data() + (size_t(y0 + y) * on.width + x0) * 4, size_t(w) * 4);
        }
        save(f[0] + "-" + stem, pair);
    }
    return failures ? 1 : 0;
}

// ---- Targeted face swap ------------------------------------------------------
// Inputs live outside the tree (private pictures): VEYRA_SWAP_TEST_DIR holds
//   lucia/       in-game target pictures (images.jpg: the pack's own target)
//   negative/    a different woman (donor-010.jpg: the pack's source face)
//   face-swap/   the test pack root (lucia-default), used through VEYRA_FACE_SWAP_DIR
// The swap engine loads its network on a worker; the cases render until it is
// ready and the target is locked, then measure.
fs::path swapTestDir() {
    const char* d = std::getenv("VEYRA_SWAP_TEST_DIR");
    return d && *d ? fs::path(d) : fs::path();
}
// The pack the swap cases select: lucia-default, or VEYRA_TEST_SWAP_PACK (a
// pack under VEYRA_FACE_SWAP_DIR, e.g. one the face builder made).
std::string swapTestPack() {
    const char* v = std::getenv("VEYRA_TEST_SWAP_PACK");
    return v && *v ? std::string(v) : std::string("lucia-default");
}
// Looks the gate learned in an earlier case (or run) must not decide this one.
void forgetLearnedLooks() {
    const char* dir = std::getenv("VEYRA_FACE_SWAP_DIR");
    std::error_code ec;
    if (dir && *dir) fs::remove(fs::path(dir) / swapTestPack() / "learned-looks.bin", ec);
}
bool swapInputs(const char* name) {
    if (!swapTestDir().empty() && fs::is_directory(swapTestDir() / "lucia")) {
        // Test packs never touch the user's own runtime_local/face-swap.
        if (!std::getenv("VEYRA_FACE_SWAP_DIR")) _wputenv_s(L"VEYRA_FACE_SWAP_DIR", (swapTestDir() / "face-swap").wstring().c_str());
        forgetLearnedLooks();
        return true;
    }
    std::printf("NOT RUN %s: VEYRA_SWAP_TEST_DIR (lucia/, negative/, face-swap/) not set\n", name);
    check(false, std::string(name) + ": swap inputs (VEYRA_SWAP_TEST_DIR)");
    return false;
}
sink::RgbaImage loadSwapImage(const fs::path& path, unsigned maxHeight = 1080) {
    sink::RgbaImage image;
    sink::loadImage(path.wstring(), image);
    if (image.width && image.height > maxHeight) image = resized(image, unsigned(image.width * maxHeight / image.height), maxHeight);
    if (image.width & 1) image = resized(image, image.width - 1, image.height);
    if (image.height & 1) image = resized(image, image.width, image.height - 1);
    return image;
}
// FP16 readbacks to 8-bit sRGB, so compares and saves measure the same thing.
void to8bit(sink::RgbaImage& image) {
    if (image.pixels.size() != size_t(image.width) * image.height * 8) return;
    const auto* half = reinterpret_cast<const uint16_t*>(image.pixels.data());
    sink::RgbaImage out;
    out.width = image.width; out.height = image.height;
    out.pixels.resize(size_t(image.width) * image.height * 4);
    for (size_t i = 0; i < size_t(image.width) * image.height; ++i) {
        for (int c = 0; c < 3; ++c) {
            const double lin = DirectX::PackedVector::XMConvertHalfToFloat(half[i * 4 + c]);
            out.pixels[i * 4 + c] = uint8_t(std::clamp(std::lround(linearToSrgb(lin) * 255.0), 0l, 255l));
        }
        out.pixels[i * 4 + 3] = 255;
    }
    image = std::move(out);
}
BeautySettings swapNodeSettings(bool on) {
    BeautySettings node;
    node.enabled = true;
    node.swap = on;
    node.swapStrength = 1.0f;
    node.swapMatch = 0.30f;
    // With a pack that carries its own target data the target's strictness is
    // swapMatch - the pack's default match: 0.30 on the test pack (default
    // 0.2325) is +0.0675. With a selected target profile the slider does not act.
    if (const char* v = std::getenv("VEYRA_TEST_SWAP_MATCH"); v && *v) node.swapMatch = float(std::atof(v));
    if (const char* v = std::getenv("VEYRA_TEST_SWAP_POSE")) node.swapMaxPose = float(std::atof(v));
    if (const char* v = std::getenv("VEYRA_TEST_SWAP_SHAPE")) node.swapShape = float(std::atof(v));
    return node;
}
engine::EnhancementSettings swapSettingsFor(bool on) {
    auto s = withBeauty(swapNodeSettings(on));
    s.beautyDetection.setSwapPackName(swapTestPack());
    // The target profile: the built-in "lucia" unless VEYRA_TEST_SWAP_TARGET names another.
    if (const char* v = std::getenv("VEYRA_TEST_SWAP_TARGET")) s.beautyDetection.setSwapTargetName(v);
    if (const char* v = std::getenv("VEYRA_TEST_STABILITY")) s.beautyDetection.stability = float(std::atof(v));
    return s;
}
// Renders `frame` until the engine is ready, the target locked and blended for
// `settle` frames in a row (or `maxFrames`); returns the frames rendered.
int renderUntilSwapped(Gpu& gpu, AVFrame* frame, sink::RgbaImage& out, int settle, int maxFrames, bool firstReset) {
    int applied = 0, i = 0;
    const auto started = std::chrono::steady_clock::now();
    for (; i < maxFrames; ++i) {
        if (!gpu.render(frame, firstReset && i == 0, out)) return -1;
        applied = gpu.graph->beautySwapApplied() ? applied + 1 : 0;
        if (applied >= settle) return i + 1;
        // The network loads in the background: give it wall time, not frames.
        if (gpu.graph->beautySwapLoading()) {
            --i;
            if (std::chrono::steady_clock::now() - started > std::chrono::seconds(90)) return -1;
            Sleep(20);
        }
    }
    return i;
}
struct SwapRegion { double cx = 0, cy = 0, hw = 0, hh = 0; bool ok = false; };
SwapRegion firstFace(Gpu& gpu, unsigned w, unsigned h) {
    std::vector<float> faces;
    SwapRegion r;
    if (!gpu.readFaces(faces) || faces.size() < 20 || trackedCount(faces) < 1) return r;
    r.cx = double(faces[16]) * w; r.cy = double(faces[17]) * h; r.hw = double(faces[18]) * w; r.hh = double(faces[19]) * h;
    r.ok = true;
    return r;
}
struct SwapMeasure { Diff core, outside; double coreLumaPlain = 0, coreLumaSwapped = 0; };
SwapMeasure measureSwap(const sink::RgbaImage& swapped, const sink::RgbaImage& plain, const SwapRegion& f) {
    const auto dist = [&](unsigned x, unsigned y) { return std::hypot((x + 0.5 - f.cx) / std::max(f.hw, 1.0), (y + 0.5 - f.cy) / std::max(f.hh, 1.0)); };
    SwapMeasure m;
    m.core = compare(swapped, plain, [&](unsigned x, unsigned y) { return dist(x, y) < 0.55; });
    m.outside = compare(swapped, plain, [&](unsigned x, unsigned y) { return dist(x, y) > 1.6; });
    size_t n = 0;
    for (unsigned y = 0; y < plain.height; ++y)
        for (unsigned x = 0; x < plain.width; ++x) {
            if (dist(x, y) >= 0.55) continue;
            const size_t at = (size_t(y) * plain.width + x) * 4;
            const auto luma = [&](const sink::RgbaImage& im) { return 0.2126 * im.pixels[at] + 0.7152 * im.pixels[at + 1] + 0.0722 * im.pixels[at + 2]; };
            m.coreLumaPlain += luma(plain); m.coreLumaSwapped += luma(swapped); ++n;
        }
    if (n) { m.coreLumaPlain /= double(n); m.coreLumaSwapped /= double(n); }
    return m;
}

// The swap's own reach: the paste (BeautySwap.hlsl) reads the face texture only
// where a pixel's template uv lies inside the aligned crop square, and the head-
// shape warp is the identity outside it, so no pixel outside that square can
// change. The square comes from the state buffer of the frame just rendered
// (kSwapFwd: source fraction -> template uv); `margin` widens it in uv units.
struct SwapSquare { double fwd[6] = {}; bool ok = false; };
SwapSquare swapSquare(Gpu& gpu) {
    SwapSquare q;
    std::vector<uint8_t> state;
    if (!gpu.readBuffer(gpu.graph->beautySwapDebug().state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, state) || state.size() < 16 * 4) return q;
    const float* f = reinterpret_cast<const float*>(state.data());
    uint32_t valid = 0;
    std::memcpy(&valid, state.data(), 4);
    for (int k = 0; k < 6; ++k) q.fwd[k] = f[4 + k];
    q.ok = valid != 0 && std::isfinite(q.fwd[0]) && std::fabs(q.fwd[0] * q.fwd[3] - q.fwd[1] * q.fwd[2]) > 1e-9;
    return q;
}
bool outsideSquare(const SwapSquare& q, unsigned w, unsigned h, unsigned x, unsigned y, double margin) {
    const double fx = (x + 0.5) / w, fy = (y + 0.5) / h;
    const double u = q.fwd[0] * fx + q.fwd[1] * fy + q.fwd[4], v = q.fwd[2] * fx + q.fwd[3] * fy + q.fwd[5];
    return u < -margin || v < -margin || u > 1.0 + margin || v > 1.0 + margin;
}

// The in-game Lucia picture locks and its face is replaced (face core changes,
// outside the swap's crop square nothing does); every other Lucia picture is reported; the
// pack's own source face (a different woman) never locks and passes through
// bit-identical.
int swapCase() {
    if (!swapInputs("swap")) return finish(*std::make_unique<Gpu>(), "swap");
    auto gpu = std::make_unique<Gpu>();
    const auto lucias = [] {
        std::vector<fs::path> files;
        for (const auto& e : fs::directory_iterator(swapTestDir() / "lucia")) files.push_back(e.path());
        std::sort(files.begin(), files.end());
        return files;
    }();
    const fs::path mainImage = std::getenv("VEYRA_SWAP_TEST_IMAGE") ? fs::path(std::getenv("VEYRA_SWAP_TEST_IMAGE")) : swapTestDir() / "lucia" / "images.jpg";
    int mainLocked = 0;
    for (const auto& path : lucias) {
        const bool isMain = fs::equivalent(path, mainImage);
        sink::RgbaImage image = loadSwapImage(path);
        if (!image.width) { std::printf("METRIC case=swap image=%s unreadable\n", path.filename().string().c_str()); continue; }
        AVFrame* frame = rgbaFrame(image);
        sink::RgbaImage plain, swapped;
        bool ok = frame && gpu->start(engine::EnhancementSettings{}, image.width, image.height, false, false) && gpu->render(frame, true, plain) &&
                  gpu->start(swapSettingsFor(true), image.width, image.height, false, false);
        const int frames = ok ? renderUntilSwapped(*gpu, frame, swapped, 20, 400, true) : -1;
        ok = ok && frames > 0;
        const bool applied = gpu->graph->beautySwapApplied();
        const SwapRegion face = ok ? firstFace(*gpu, image.width, image.height) : SwapRegion{};
        to8bit(plain); to8bit(swapped);
        const auto m = face.ok && applied ? measureSwap(swapped, plain, face) : SwapMeasure{};
        // Outside the swap's own crop square (1 % of the square as margin): it
        // does not depend on the detector's input size, unlike the box ellipse.
        const SwapSquare square = ok && applied ? swapSquare(*gpu) : SwapSquare{};
        const Diff outside = square.ok ? compare(swapped, plain, [&](unsigned x, unsigned y) { return outsideSquare(square, image.width, image.height, x, y, 0.01); })
                                       : Diff{};
        std::printf("METRIC case=swap image=%s %ux%u frames=%d locked=%d score=%.3f applied=%d engine=\"%s\" run=%.2fms corePixels=%zu coreChanged=%zu "
                    "outsideBox=%zu/%zu outsideSquare=%zu/%zu (differing/pixels)\n",
                    path.filename().string().c_str(), image.width, image.height, frames, gpu->graph->beautySwapLocked() ? 1 : 0,
                    gpu->graph->beautySwapScore(), applied ? 1 : 0, gpu->graph->beautySwapEngine().c_str(), gpu->graph->beautySwapRunMs(),
                    m.core.pixels, m.core.differing, m.outside.differing, m.outside.pixels, outside.differing, outside.pixels);
        const std::string stem = "swap-" + std::string(isMain ? "main" : path.stem().string().substr(0, 16));
        save(stem + "-off", plain);
        save(stem + "-on", swapped);
        if (isMain) {
            mainLocked = applied;
            check(ok && gpu->graph->beautySwapReady(), "swap: pack and engine ready");
            check(applied, "swap: the in-game Lucia face is locked and swapped");
            check(m.core.pixels > 500 && m.core.differing * 2 > m.core.pixels, "swap: the face core is replaced");
            check(square.ok && outside.pixels > 1000 && outside.differing == 0, "swap: outside the face nothing changes (the swap's crop square)");
        }
        av_frame_free(&frame);
    }
    check(mainLocked != 0, "swap: main picture measured");
    // Negative: a different woman must never lock.
    sink::RgbaImage other = loadSwapImage(swapTestDir() / "negative" / "donor-010.jpg", 900);
    check(other.width > 0, "swap: negative picture loads");
    if (other.width) {
        AVFrame* otherFrame = rgbaFrame(other);
        sink::RgbaImage otherPlain, otherOut;
        bool okOther = otherFrame && gpu->start(engine::EnhancementSettings{}, other.width, other.height, false, false) &&
                       gpu->render(otherFrame, true, otherPlain) && gpu->start(swapSettingsFor(true), other.width, other.height, false, false);
        okOther = okOther && renderUntilSwapped(*gpu, otherFrame, otherOut, 1000, 200, true) > 0;
        to8bit(otherPlain); to8bit(otherOut);
        const bool otherLocked = gpu->graph->beautySwapLocked();
        std::printf("METRIC case=swap-negative locked=%d score=%.3f applied=%d\n", otherLocked ? 1 : 0, gpu->graph->beautySwapScore(),
                    gpu->graph->beautySwapApplied() ? 1 : 0);
        check(okOther && !otherLocked && !gpu->graph->beautySwapApplied(), "swap: a different face never locks");
        const auto unchanged = otherOut.width ? compare(otherOut, otherPlain, [](unsigned, unsigned) { return true; }) : Diff{};
        check(okOther && unchanged.differing == 0, "swap: the other face's picture is bit-identical");
        av_frame_free(&otherFrame);
    }
    return finish(*gpu, "swap");
}

// Regression (2.2.16 - 2.2.18: "locks but never swaps"): the graph is built with
// the swap off, then the swap and pack are switched on as live settings. The
// passes must blend the face without a graph rebuild.
int swapHotCase() {
    if (!swapInputs("swap-hot")) return finish(*std::make_unique<Gpu>(), "swap-hot");
    sink::RgbaImage image = loadSwapImage(swapTestDir() / "lucia" / "images.jpg");
    check(image.width > 0, "swap-hot: picture loads");
    auto gpu = std::make_unique<Gpu>();
    if (!image.width) return finish(*gpu, "swap-hot");
    AVFrame* frame = rgbaFrame(image);
    sink::RgbaImage plain, out;
    auto off = withBeauty(swapNodeSettings(false));
    bool ok = frame && gpu->start(off, image.width, image.height, false, false);
    for (int i = 0; ok && i < 30; ++i) ok = gpu->render(frame, i == 0, plain);
    check(ok && !gpu->graph->beautySwapApplied(), "swap-hot: swap off at graph creation");
    ok = ok && gpu->graph->applySettings(swapSettingsFor(true));
    check(ok, "swap-hot: live settings accepted without a rebuild");
    const int frames = ok ? renderUntilSwapped(*gpu, frame, out, 20, 400, false) : -1;
    const SwapRegion face = firstFace(*gpu, image.width, image.height);
    to8bit(plain); to8bit(out);
    const auto m = face.ok ? measureSwap(out, plain, face) : SwapMeasure{};
    std::printf("METRIC case=swap-hot frames=%d applied=%d engine=\"%s\" coreChanged=%zu/%zu outsideDiffering=%zu\n", frames,
                gpu->graph->beautySwapApplied() ? 1 : 0, gpu->graph->beautySwapEngine().c_str(), m.core.differing, m.core.pixels, m.outside.differing);
    check(frames > 0 && gpu->graph->beautySwapApplied(), "swap-hot: hot-enabled swap blends the face");
    check(m.core.pixels > 500 && m.core.differing * 2 > m.core.pixels, "swap-hot: the face core is replaced");
    save("swap-hot-on", out);
    av_frame_free(&frame);
    return finish(*gpu, "swap-hot");
}

// The picture moved, turned and scaled, with its light graded from day to dusk
// to night and warm to cool - the camera and time-of-day changes of gameplay.
sink::RgbaImage moved(const sink::RgbaImage& in, double scale, double angleDeg, double dx, double dy, double exposure, double warm) {
    sink::RgbaImage out; out.width = in.width; out.height = in.height; out.pixels.resize(in.pixels.size());
    const double a = angleDeg * 3.14159265358979 / 180.0, c = std::cos(a), s = std::sin(a);
    const double cx = in.width * 0.5, cy = in.height * 0.5;
    const double gain[3] = {exposure * (1.0 + 0.12 * warm), exposure, exposure * (1.0 - 0.12 * warm)};
    for (unsigned y = 0; y < in.height; ++y)
        for (unsigned x = 0; x < in.width; ++x) {
            const double ux = (x + 0.5 - cx - dx) / scale, uy = (y + 0.5 - cy - dy) / scale;
            const double sx = c * ux + s * uy + cx - 0.5, sy = -s * ux + c * uy + cy - 0.5;
            uint8_t* d = out.pixels.data() + (size_t(y) * in.width + x) * 4;
            if (sx < 0 || sy < 0 || sx > in.width - 1.0 || sy > in.height - 1.0) { d[0] = d[1] = d[2] = 40; d[3] = 255; continue; }
            const int x0 = int(sx), y0 = int(sy), x1 = std::min(x0 + 1, int(in.width) - 1), y1 = std::min(y0 + 1, int(in.height) - 1);
            const double fx = sx - x0, fy = sy - y0;
            for (int ch = 0; ch < 3; ++ch) {
                const auto at = [&](int xx, int yy) { return srgbToLinear(in.pixels[(size_t(yy) * in.width + xx) * 4 + ch] / 255.0); };
                const double lin = ((at(x0, y0) * (1 - fx) + at(x1, y0) * fx) * (1 - fy) + (at(x0, y1) * (1 - fx) + at(x1, y1) * fx) * fy) * gain[ch];
                d[ch] = uint8_t(std::clamp(std::lround(linearToSrgb(std::clamp(lin, 0.0, 1.0)) * 255.0), 0l, 255l));
            }
            d[3] = 255;
        }
    return out;
}

// Motion and light: 240 frames of the in-game picture panning, turning
// (+-14 degrees roll), zooming (0.8 - 1.25) and grading day -> night -> day.
// At eight checkpoints the swapped frame is compared with the same frame
// rendered without the swap: the face core must stay replaced (tracking), and
// the swapped core's brightness must follow the scene's (relight) - its ratio
// to the plain core within 25 %.
int swapMotionCase() {
    if (!swapInputs("swap-motion")) return finish(*std::make_unique<Gpu>(), "swap-motion");
    sink::RgbaImage base = loadSwapImage(swapTestDir() / "lucia" / "images.jpg");
    check(base.width > 0, "swap-motion: picture loads");
    auto gpu = std::make_unique<Gpu>();
    auto plainGpu = std::make_unique<Gpu>();
    if (!base.width) return finish(*gpu, "swap-motion");
    AVFrame* first = rgbaFrame(base);
    sink::RgbaImage out, plain;
    bool ok = first && gpu->start(swapSettingsFor(true), base.width, base.height, false, false) &&
              renderUntilSwapped(*gpu, first, out, 20, 400, true) > 0 &&
              plainGpu->start(engine::EnhancementSettings{}, base.width, base.height, false, false);
    av_frame_free(&first);
    check(ok, "swap-motion: locked on the first frame");
    int checkpoints = 0, tracked = 0, relit = 0;
    int resetReturn = -1;   // first frame from the reset (149) on with the swap applied
    std::vector<double> frameMs;
    std::vector<std::string> frameInfo;
    const uint64_t runsBefore = gpu->graph ? gpu->graph->beautySwapRuntime().networkRuns() : 0;
    for (int i = 0; ok && i < 240; ++i) {
        const double t = i / 240.0;
        const double scale = 1.0 + 0.22 * std::sin(t * 6.2832 * 1.5);
        const double angle = 14.0 * std::sin(t * 6.2832);
        const double dx = base.width * 0.10 * std::sin(t * 6.2832 * 0.75), dy = base.height * 0.05 * std::cos(t * 6.2832);
        const double exposure = 1.0 - 0.72 * std::sin(t * 3.14159);   // 1 -> 0.28 -> 1
        const double warm = std::cos(t * 6.2832);                       // warm -> cool -> warm
        const sink::RgbaImage image = moved(base, scale, angle, dx, dy, exposure, warm);
        AVFrame* frame = rgbaFrame(image);
        const auto t0 = std::chrono::steady_clock::now();
        // Frame 149 (a checkpoint) is a reset (seek / cut with the same face).
        // Nothing is carried across a reset: track ids restart and the identity
        // is proven again on the new track (the recognizer result arrives a
        // frame or more after the request), so the swap is back within 3
        // frames, not on the reset frame itself.
        ok = frame && gpu->render(frame, i == 149, out);
        if (ok && i >= 149 && resetReturn < 0 && gpu->graph->beautySwapApplied()) resetReturn = i;
        frameMs.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        if (gpu->graph) {
            const auto& eng = gpu->graph->beautySwapRuntime();
            frameInfo.push_back(std::format("{}:proc={:.1f},same={},lock={}", i, gpu->lastProcessMs, eng.lastLaunchSameFrame() ? 1 : 0, eng.lockedTrack()));
        }
        if (ok && i % 30 == 29) {
            ++checkpoints;
            ok = plainGpu->render(frame, true, plain);
            const SwapRegion face = firstFace(*gpu, image.width, image.height);
            sink::RgbaImage o8 = out, p8 = plain;
            to8bit(o8); to8bit(p8);
            const auto m = face.ok ? measureSwap(o8, p8, face) : SwapMeasure{};
            const bool replaced = gpu->graph->beautySwapApplied() && m.core.pixels > 300 && m.core.differing * 2 > m.core.pixels;
            const double ratio = m.coreLumaPlain > 1.0 ? m.coreLumaSwapped / m.coreLumaPlain : 0.0;
            // The reset frame is judged by resetReturn below.
            if (i != 149) {
                tracked += replaced;
                relit += replaced && ratio > 0.75 && ratio < 1.25;
            }
            std::printf("METRIC case=swap-motion frame=%d scale=%.2f angle=%.1f exposure=%.2f warm=%.2f applied=%d core=%zu/%zu lumaPlain=%.1f lumaSwap=%.1f ratio=%.2f\n",
                        i, scale, angle, exposure, warm, gpu->graph->beautySwapApplied() ? 1 : 0, m.core.differing, m.core.pixels,
                        m.coreLumaPlain, m.coreLumaSwapped, ratio);
            save("swap-motion-" + std::to_string(i), o8);
        }
        av_frame_free(&frame);
    }
    std::printf("METRIC case=swap-motion checkpoints=%d tracked=%d relit=%d (of 7 outside the reset) resetReturn=%d\n", checkpoints, tracked,
                relit, resetReturn);
    // Frame cost (render + readback, wall clock) and finished network runs:
    // with VEYRA_SWAP_TEST_DELAY_MS the network takes that long, so a realtime
    // engine keeps the frame time and runs the network less often, while a
    // same-frame engine pays the delay every frame.
    if (!frameMs.empty() && gpu->graph) {
        std::vector<double> sorted = frameMs;
        std::sort(sorted.begin(), sorted.end());
        const auto pct = [&](double q) { return sorted[std::min(sorted.size() - 1, size_t(q * double(sorted.size() - 1) + 0.5))]; };
        const auto& eng = gpu->graph->beautySwapRuntime();
        const uint64_t runs = eng.networkRuns() - runsBefore;
        std::vector<int> worst(frameMs.size());
        for (size_t k = 0; k < worst.size(); ++k) worst[k] = int(k);
        std::partial_sort(worst.begin(), worst.begin() + std::min<size_t>(5, worst.size()), worst.end(),
                          [&](int a, int b) { return frameMs[size_t(a)] > frameMs[size_t(b)]; });
        std::printf("METRIC case=swap-motion slowest=");
        for (size_t k = 0; k < std::min<size_t>(5, worst.size()); ++k) std::printf("%s%d:%.1f", k ? "," : "", worst[k], frameMs[size_t(worst[k])]);
        std::printf("\n");
        for (size_t k = 0; k < std::min<size_t>(5, worst.size()); ++k)
            if (size_t(worst[k]) < frameInfo.size())
                std::printf("METRIC case=swap-motion slow %s total=%.1f\n", frameInfo[size_t(worst[k])].c_str(), frameMs[size_t(worst[k])]);
        std::printf("METRIC case=swap-motion frameMs p50=%.2f p99=%.2f max=%.2f networkRuns=%llu networkGpuMs=%.2f asyncQueue=%d\n",
                    pct(0.5), pct(0.99), sorted.back(), static_cast<unsigned long long>(runs), eng.networkGpuMs(), eng.asyncQueue() ? 1 : 0);
        char delayText[32] = {};
        const DWORD delayLen = GetEnvironmentVariableA("VEYRA_SWAP_TEST_DELAY_MS", delayText, sizeof(delayText));
        char asyncText[8] = {};
        const bool asyncOn = GetEnvironmentVariableA("VEYRA_SWAP_ASYNC", asyncText, sizeof(asyncText)) > 0 && asyncText[0] == '1';
        const double delay = delayLen > 0 && delayLen < sizeof(delayText) ? std::atof(delayText) : 0.0;
        if (delay > 0.0 && asyncOn) {
            check(pct(0.5) < delay * 0.5, "swap-motion: a slow network does not hold the frame (p50 under half the delay)");
            check(runs > 0 && runs < frameMs.size(), "swap-motion: the slow network ran fewer times than frames");
        }
    }
    check(ok && checkpoints == 8, "swap-motion: 240 frames rendered");
    check(tracked == 7, "swap-motion: the swap follows the moving face (the 7 checkpoints outside the reset)");
    check(relit == 7, "swap-motion: the swapped face follows the scene light (the 7 checkpoints outside the reset)");
    check(resetReturn >= 149 && resetReturn <= 152, "swap-motion: after the reset at frame 149 the swap is back within 3 frames");
    return finish(*gpu, "swap-motion");
}

// Diagnostics: the network's input crop and output as pictures, and the
// fitted points / transform from the state buffer (swap-dump-*.png).
sink::RgbaImage tensorImage(const std::vector<uint8_t>& bytes, uint32_t size, const std::array<float, 3>& scale,
                            const std::array<float, 3>& bias) {
    sink::RgbaImage img;
    img.width = img.height = size;
    img.pixels.assign(size_t(size) * size * 4, 255);
    const size_t plane = size_t(size) * size;
    if (bytes.size() < plane * 12) return img;
    const float* f = reinterpret_cast<const float*>(bytes.data());
    for (size_t i = 0; i < plane; ++i)
        for (size_t c = 0; c < 3; ++c)
            img.pixels[i * 4 + c] = uint8_t(std::clamp(f[c * plane + i] * scale[c] + bias[c], 0.0f, 1.0f) * 255.0f + 0.5f);
    return img;
}

#if VEYRA_BEAUTY_HAS_ORT
// ArcFace (r50, CPU) cosine between the face at five points (source pixels) of
// an RGBA8 picture and a normalized embedding: the identity oracle.
double identityCosine(OrtSession* rec, const sink::RgbaImage& img, const float* points, const float* embedding) {
    if (!rec || img.pixels.size() != size_t(img.width) * img.height * 4) return -2.0;
    std::array<std::array<float, 2>, 5> pts{};
    for (int k = 0; k < 5; ++k) pts[size_t(k)] = {points[k * 2], points[k * 2 + 1]};
    auto in = beauty::faceSwapWarpPoints(img.pixels.data(), img.width, img.height, img.width * 4, pts, beauty::faceSwapTemplate(112.0f), 112);
    if (in.empty()) return -2.0;
    for (float& v : in) v = (v - 0.5f) / 0.5f;
    const auto& rt = beauty::ort::runtime();
    OrtMemoryInfo* mem = nullptr;
    OrtValue* inValue = nullptr;
    OrtValue* outValue = nullptr;
    const int64_t shape[4] = {1, 3, 112, 112};
    std::string shapeError;
    const auto ins = beauty::ort::sessionShapes(rec, true, shapeError);
    const auto outs = beauty::ort::sessionShapes(rec, false, shapeError);
    if (ins.empty() || outs.empty()) return -2.0;
    const char* inNames[] = {ins[0].name.c_str()};
    const char* outNames[] = {outs[0].name.c_str()};
    double cosine = -2.0;
    if (beauty::ort::check(rt.api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem), "rec mem") &&
        beauty::ort::check(rt.api->CreateTensorWithDataAsOrtValue(mem, in.data(), in.size() * 4, shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inValue), "rec in") &&
        beauty::ort::check(rt.api->Run(rec, nullptr, inNames, &inValue, 1, outNames, 1, &outValue), "rec run")) {
        float* e = nullptr;
        if (beauty::ort::check(rt.api->GetTensorMutableData(outValue, reinterpret_cast<void**>(&e)), "rec out") && e) {
            double dot = 0, n = 0;
            for (int k = 0; k < 512; ++k) { dot += double(e[k]) * embedding[k]; n += double(e[k]) * e[k]; }
            cosine = n > 0 ? dot / std::sqrt(n) : -2.0;
        }
    }
    if (outValue) rt.api->ReleaseValue(outValue);
    if (inValue) rt.api->ReleaseValue(inValue);
    if (mem) rt.api->ReleaseMemoryInfo(mem);
    return cosine;
}
#endif

// Robustness: what the game can put on or change about the target face.
// Synthetic overlays drawn from the fitted five points of the base picture:
//   glasses   dark lenses + frame              (game glasses / sunglasses)
//   mask      fabric over the face, eye holes  (masks with eye cut-outs)
//   bangs     hair band over the forehead      (new haircut, fringe)
//   fuller    lower face widened 18 %          (weight gain)
// Each variant is checked twice: the lock carried over from the plain face
// (the face changes while tracked: no reset) and a fresh lock on the variant.
// Occluder pixels must keep the game's picture; uncovered face pixels must
// carry the swap; after a carried run the plain face must get the swap back
// within a bounded number of frames.
struct FivePoints { double x[5] = {}, y[5] = {}; bool ok = false; };
FivePoints swapPoints(Gpu& gpu) {
    FivePoints p;
    std::vector<uint8_t> state;
    const auto view = gpu.graph->beautySwapDebug();
    if (!gpu.readBuffer(view.state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, state) || state.size() < 40 * 4) return p;
    const float* f = reinterpret_cast<const float*>(state.data());
    for (int k = 0; k < 5; ++k) { p.x[k] = f[28 + k * 2]; p.y[k] = f[28 + k * 2 + 1]; }
    p.ok = p.x[1] > p.x[0] && p.y[3] > p.y[0];
    return p;
}
// Draws a variant; `cover` marks the occluder pixels, `face` uncovered skin to check.
sink::RgbaImage occlusionVariant(const sink::RgbaImage& base, const FivePoints& p, const std::string& kind,
                                 std::vector<uint8_t>& cover, std::vector<uint8_t>& face) {
    sink::RgbaImage img = base;
    const unsigned w = img.width, h = img.height;
    cover.assign(size_t(w) * h, 0);
    face.assign(size_t(w) * h, 0);
    const double ex = (p.x[0] + p.x[1]) * 0.5, ey = (p.y[0] + p.y[1]) * 0.5;
    const double eyeDist = std::hypot(p.x[1] - p.x[0], p.y[1] - p.y[0]);
    const double mx = (p.x[3] + p.x[4]) * 0.5, my = (p.y[3] + p.y[4]) * 0.5;
    const auto put = [&](size_t i, int r, int g, int b, double a) {
        img.pixels[i * 4 + 0] = uint8_t(img.pixels[i * 4 + 0] * (1 - a) + r * a);
        img.pixels[i * 4 + 1] = uint8_t(img.pixels[i * 4 + 1] * (1 - a) + g * a);
        img.pixels[i * 4 + 2] = uint8_t(img.pixels[i * 4 + 2] * (1 - a) + b * a);
    };
    if (kind == "fuller") {
        // Lower face wider: below the eye line, x moves away from the face axis,
        // ramping to 18 % at the chin (about 1.6 eye distances below the eyes).
        const sink::RgbaImage src = base;
        for (unsigned y = 0; y < h; ++y) {
            const double t = std::clamp((double(y) - ey) / (1.6 * eyeDist), 0.0, 1.0);
            const double k = 1.0 + 0.18 * t * t;
            for (unsigned x = 0; x < w; ++x) {
                const double sx = std::clamp(ex + (double(x) - ex) / k, 0.0, double(w - 1));
                const unsigned x0 = unsigned(sx), x1 = std::min(x0 + 1, w - 1);
                const double tx = sx - x0;
                for (int c = 0; c < 4; ++c)
                    img.pixels[(size_t(y) * w + x) * 4 + c] = uint8_t(src.pixels[(size_t(y) * w + x0) * 4 + c] * (1 - tx) + src.pixels[(size_t(y) * w + x1) * 4 + c] * tx + 0.5);
                if (std::hypot(double(x) - mx, double(y) - (my - 0.25 * eyeDist)) < 0.45 * eyeDist) face[size_t(y) * w + x] = 1;
            }
        }
        return img;
    }
    for (unsigned y = 0; y < h; ++y)
        for (unsigned x = 0; x < w; ++x) {
            const size_t i = size_t(y) * w + x;
            const double dl = std::hypot(double(x) - p.x[0], double(y) - p.y[0]), dr = std::hypot(double(x) - p.x[1], double(y) - p.y[1]);
            const double dm = std::hypot(double(x) - mx, double(y) - my);
            if (kind == "glasses") {
                const double r = 0.42 * eyeDist;
                const bool lens = dl < r || dr < r;
                const bool frame = (dl >= r && dl < r * 1.18) || (dr >= r && dr < r * 1.18) ||
                                   (std::fabs(double(y) - ey) < 0.05 * eyeDist && std::fabs(double(x) - ex) < 0.5 * eyeDist - r * 0.2);
                if (frame) { put(i, 12, 12, 14, 1.0); cover[i] = 1; }
                else if (lens) { put(i, 20, 24, 30, 0.85); cover[i] = 1; }
                else if (dm < 0.35 * eyeDist) face[i] = 1;
            } else if (kind == "mask") {
                const double cx = ex, cy = (ey + my) * 0.5;
                const double nx = (double(x) - cx) / (1.25 * eyeDist), ny = (double(y) - cy) / (1.55 * eyeDist);
                const bool hole = dl < 0.3 * eyeDist || dr < 0.3 * eyeDist;
                if (nx * nx + ny * ny < 1.0 && !hole) {
                    const int weave = ((x / 3 + y / 3) & 1) ? 8 : 0;   // a little fabric texture
                    put(i, 70 + weave, 18, 24, 1.0);
                    cover[i] = 1;
                } else if (dl < 0.15 * eyeDist || dr < 0.15 * eyeDist) {
                    face[i] = 1;   // the eyes in the holes
                }
            } else if (kind == "bangs") {
                const double top = ey - 0.45 * eyeDist + 0.08 * eyeDist * std::sin(double(x) * 0.35);
                if (double(y) < top && std::fabs(double(x) - ex) < 1.15 * eyeDist && double(y) > ey - 1.6 * eyeDist) {
                    const int strand = int(18.0 * std::sin(double(x) * 0.9));
                    put(i, 62 + strand, 48 + strand, 38 + strand, 1.0);
                    cover[i] = 1;
                } else if (dm < 0.35 * eyeDist) {
                    face[i] = 1;
                }
            }
        }
    return img;
}

std::string what0(const char* tag, const char* kind, bool fresh) {
    return std::string("swap-occlusion: ") + tag + " " + kind + (fresh ? " (fresh lock)" : " (lock carried)");
}
int swapOcclusionCase() {
    if (!swapInputs("swap-occlusion")) return finish(*std::make_unique<Gpu>(), "swap-occlusion");
    auto gpu = std::make_unique<Gpu>();
    auto plainGpu = std::make_unique<Gpu>();
    // Two bases: the enrolled-quality frame (identity ~0.96) and an in-game
    // frame that scores near the pack threshold (~0.41), where a look change
    // can push a fresh lock under it. Fresh locks on the low base are
    // reported with their margin; carried locks are required on both.
    struct Base { const char* file; const char* tag; bool strict; };
    const Base bases[] = {{"images.jpg", "high", true}, {"grand-theft-auto-gta-protagonists-ranked-lucia-caminos.png", "low", false}};
    int failures = 0;
    for (const Base& b : bases) {
    sink::RgbaImage base = loadSwapImage(swapTestDir() / "lucia" / b.file);
    check(base.width > 0, std::string("swap-occlusion: ") + b.tag + " picture loads");
    if (!base.width) continue;
    AVFrame* baseFrame = rgbaFrame(base);
    sink::RgbaImage out, plain;
    bool ok = baseFrame && gpu->start(swapSettingsFor(true), base.width, base.height, false, false) &&
              renderUntilSwapped(*gpu, baseFrame, out, 20, 400, true) > 0 &&
              plainGpu->start(engine::EnhancementSettings{}, base.width, base.height, false, false);
    const FivePoints points = ok ? swapPoints(*gpu) : FivePoints{};
    const float baseScore = ok ? gpu->graph->beautySwapScore() : -1.0f;
    check(ok && points.ok, std::string("swap-occlusion: ") + b.tag + " base locked and five points read");
    for (const char* kind : {"glasses", "mask", "bangs", "fuller"}) {
        if (!points.ok) break;
        std::vector<uint8_t> cover, face;
        const sink::RgbaImage variant = occlusionVariant(base, points, kind, cover, face);
        AVFrame* frame = rgbaFrame(variant);
        size_t learnedCarried = 0;
        for (const bool fresh : {false, true}) {
            bool rendered = frame != nullptr;
            if (fresh) {
                rendered = rendered && gpu->start(swapSettingsFor(true), base.width, base.height, false, false) &&
                           renderUntilSwapped(*gpu, frame, out, 20, 240, true) >= 0;
            } else {
                // Back on the plain face, locked, then the change while tracked
                // (what the gate learns here is what the fresh lock below may use:
                // a look seen in play, then a cut).
                forgetLearnedLooks();
                rendered = rendered && gpu->start(swapSettingsFor(true), base.width, base.height, false, false) &&
                           renderUntilSwapped(*gpu, baseFrame, out, 20, 400, true) > 0;
                for (int i = 0; rendered && i < 90; ++i) rendered = gpu->render(frame, false, out);
            }
            rendered = rendered && plainGpu->render(frame, true, plain);
            const bool applied = rendered && gpu->graph->beautySwapApplied();
            sink::RgbaImage o8 = out, p8 = plain;
            to8bit(o8); to8bit(p8);
            double coverDiff = 0, faceDiff = 0;
            size_t coverN = 0, faceN = 0;
            for (size_t i = 0; rendered && i < cover.size() && i * 4 + 2 < o8.pixels.size() && i * 4 + 2 < p8.pixels.size(); ++i) {
                if (!cover[i] && !face[i]) continue;
                double d = 0;
                for (int c = 0; c < 3; ++c) d += std::abs(int(o8.pixels[i * 4 + c]) - int(p8.pixels[i * 4 + c]));
                d /= 3.0;
                if (cover[i]) { coverDiff += d; ++coverN; } else { faceDiff += d; ++faceN; }
            }
            coverDiff = coverN ? coverDiff / double(coverN) : 0.0;
            faceDiff = faceN ? faceDiff / double(faceN) : 0.0;
            const float score = gpu->graph->beautySwapScore();
            const size_t learned = gpu->graph->beautySwapLearnedLooks();
            if (!fresh) learnedCarried = learned;
            std::printf("METRIC case=swap-occlusion base=%s baseScore=%.3f kind=%s lock=%s applied=%d score=%.3f drop=%.3f coverDiff=%.1f (n=%zu) faceDiff=%.1f (n=%zu) learned=%zu gpuIdentity=%d handoffs=%u results=%llu\n",
                        b.tag, baseScore, kind, fresh ? "fresh" : "carried", applied ? 1 : 0, score, fresh ? baseScore - score : 0.0f, coverDiff, coverN,
                        faceDiff, faceN, learned, gpu->graph->beautySwapIdentityGpu() ? 1 : 0, gpu->graph->beautySwapHandoffs(),
                        static_cast<unsigned long long>(gpu->graph->beautySwapIdentityResults()));
            check(gpu->graph->beautySwapHandoffs() == 0, what0(b.tag, kind, fresh) + ": no handoff unlock on the target");
            save(std::string("swap-occlusion-") + b.tag + "-" + kind + (fresh ? "-fresh" : "-carried"), o8);
            const std::string what = std::string("swap-occlusion: ") + b.tag + " " + kind + (fresh ? " (fresh lock)" : " (lock carried)");
            // What the product guarantees under an occluder: wherever the swap is
            // drawn, the occluder's pixels stay the game's (checked whenever it is
            // applied), and once the occluder is gone the swap is back within
            // kBackFrames frames (checked after every carried run below). Whether
            // the lock is held while a full-face mask hides most identity cues is
            // not asserted: a covered face's misses count like any other (the
            // identity decision has no occlusion exemption), so the mask may
            // release the lock and the plain face takes it again.
            // The low base sits near the threshold: its fresh locks are reported,
            // not required. Glasses, bangs and weight leave the face mostly
            // visible: the carried lock holds, and a look the gate learned during
            // the carried run must make the fresh lock.
            const bool masked = std::string(kind) == "mask";
            const bool lockRequired = !masked && (!fresh || b.strict || learnedCarried > 0);
            if (lockRequired) { check(applied, what + ": swap applied"); failures += !applied; }
            if (applied) {
                if (coverN) check(coverDiff < 12.0, what + ": the occluder keeps the game's pixels");
                // Under ~500 px (eye holes on a small face) the mean difference is
                // noise-dominated: reported above, not asserted.
                if (faceN >= 500) check(faceDiff > 8.0, what + ": the uncovered face carries the swap");
            }
            if (!fresh && rendered) {
                // The occluder goes away (the plain face again, still tracked). A
                // released track is re-scored at the latest after
                // FaceSwapTarget::Config::rejectedMs (1 s = 60 frames of this
                // case's 60 fps timeline; a fresh id from the appearance guard at
                // once), its result arrives 2-3 frames later and one Strong
                // result locks it: 75 frames bound that with a margin.
                constexpr int kBackFrames = 75;
                int back = 0;
                for (int i = 0; i < kBackFrames && back == 0; ++i) {
                    if (!gpu->render(baseFrame, false, out)) break;
                    if (gpu->graph->beautySwapApplied()) back = i + 1;
                }
                std::printf("METRIC case=swap-occlusion base=%s kind=%s back=%d frames (limit %d)\n", b.tag, kind, back, kBackFrames);
                check(back > 0, what + std::format(": swap back within {} frames after the occluder is gone", kBackFrames));
            }
        }
        av_frame_free(&frame);
    }
    av_frame_free(&baseFrame);
    }
    (void)failures;
    return finish(*gpu, "swap-occlusion");
}

// Look robustness: every picture under <test dir>/looks is the same character
// in a different in-game look (hair styles, braids, lighting, outfits). Each is
// rendered from a cold start; the case reports the identity score, lock and
// swap per look, and requires most looks to lock at the pack threshold.
int swapLooksCase() {
    if (!swapInputs("swap-looks")) return finish(*std::make_unique<Gpu>(), "swap-looks");
    std::vector<fs::path> looks;
    std::error_code ec;
    for (fs::directory_iterator it(swapTestDir() / "looks", ec), end; !ec && it != end; it.increment(ec))
        if (it->path().extension() == ".png" || it->path().extension() == ".jpg") looks.push_back(it->path());
    std::sort(looks.begin(), looks.end());
    check(!looks.empty(), "swap-looks: look pictures found");
    auto gpu = std::make_unique<Gpu>();
    int locked = 0, measured = 0;
    float worst = 2.0f;
    for (const auto& path : looks) {
        sink::RgbaImage image = loadSwapImage(path);
        if (!image.width) continue;
        AVFrame* frame = rgbaFrame(image);
        sink::RgbaImage out;
        const bool started = frame && gpu->start(swapSettingsFor(true), image.width, image.height, false, false);
        const int frames = started ? renderUntilSwapped(*gpu, frame, out, 10, 240, true) : -1;
        const bool applied = frames > 0 && gpu->graph->beautySwapApplied();
        const float score = started ? gpu->graph->beautySwapScore() : -1.0f;
        ++measured;
        locked += applied ? 1 : 0;
        if (score >= 0.0f) worst = std::min(worst, score);
        std::printf("METRIC case=swap-looks look=%s %ux%u locked=%d applied=%d score=%.3f\n", path.filename().string().c_str(), image.width,
                    image.height, gpu->graph && gpu->graph->beautySwapLocked() ? 1 : 0, applied ? 1 : 0, score);
        sink::RgbaImage o8 = out;
        to8bit(o8);
        save("swap-looks-" + path.stem().string(), o8);
        av_frame_free(&frame);
    }
    std::printf("METRIC case=swap-looks locked=%d/%d worstScore=%.3f\n", locked, measured, worst);
    check(measured > 0 && locked * 10 >= measured * 8, "swap-looks: at least 80% of the looks lock and swap");
    return finish(*gpu, "swap-looks");
}


// Head-shape transfer: the main Lucia picture with the outline warp off and on.
// On, the target's jaw / cheek outline moves toward the donor's (the parser
// calibrates the target reference from the picture itself); the inner face
// (eyes, nose, mouth) stays where it was, and far outside the face nothing
// changes.
// A face entering a running 60 fps video (no reset) fades in over a few frames
// and must be reported once half present. Before 2.3.1 the tracker dropped
// faces still fading in, so at 60 fps a face was never reported.
int trackingEnterCase() {
    if (!swapInputs("tracking-enter")) return finish(*std::make_unique<Gpu>(), "tracking-enter");
    auto gpu = std::make_unique<Gpu>();
    sink::RgbaImage image = loadSwapImage(swapTestDir() / "lucia" / "images.jpg");
    check(image.width > 0, "tracking-enter: picture loads");
    if (!image.width) return finish(*gpu, "tracking-enter");
    auto settings = withBeauty(restoreNode(1.0f));
    bool ok = gpu->start(settings, image.width, image.height, false, false);
    check(ok, "tracking-enter: video-timed graph runs");
    sink::RgbaImage blank = image;
    for (size_t i = 0; i < blank.pixels.size(); ++i) blank.pixels[i] = (i % 4 == 3) ? 255 : 96;
    std::vector<float> faces;
    sink::RgbaImage out;
    AVFrame* empty = rgbaFrame(blank);
    // The graph treats the frame after a reset as a reset too: a few empty
    // frames first, so the face enters a running video.
    for (int i = 0; ok && i < 4; ++i)
        ok = empty && gpu->render(empty, i == 0, out) && gpu->readFaces(faces) && trackedCount(faces) == 0;
    av_frame_free(&empty);
    check(ok, "tracking-enter: an empty first frame has no face");
    // The face appears gradually (a cross-fade over 12 frames, like walking out
    // of shadow), so the graph sees no cut and the tracker's fade-in applies.
    int reportedAt = -1, kept = 0;
    for (int i = 0; ok && i < 40; ++i) {
        sink::RgbaImage mixed = image;
        const float a = std::min(1.0f, float(i + 1) / 12.0f);
        for (size_t k = 0; k < mixed.pixels.size(); ++k)
            mixed.pixels[k] = uint8_t(std::lround(blank.pixels[k] + (float(image.pixels[k]) - blank.pixels[k]) * a));
        AVFrame* f = rgbaFrame(mixed);
        ok = f && gpu->render(f, false, out) && gpu->readFaces(faces);
        av_frame_free(&f);
        if (!ok) break;
        if (trackedCount(faces) >= 1) { if (reportedAt < 0) reportedAt = i; ++kept; }
    }
    std::printf("METRIC case=tracking-enter framesToReport=%d framesReported=%d/40\n", reportedAt + 1, kept);
    check(ok && reportedAt >= 0 && reportedAt <= 15, "tracking-enter: the face is reported while it fades into a running 60 fps video");
    check(ok && reportedAt >= 0 && kept == 40 - reportedAt, "tracking-enter: once reported it stays reported");
    return finish(*gpu, "tracking-enter");
}

// Temporal smear: the locked face settles, then its mouth and chin change
// (the lower face stretched 8 % down, like the mouth opening) without a cut.
// Each frame after the change is compared with the settled result of the new
// face: the share of the change still missing in the lower face is the smear
// (the old face showing through the temporal smoothing and the network's
// latency). It must be gone within a few frames.
int swapGhostCase() {
    if (!swapInputs("swap-ghost")) return finish(*std::make_unique<Gpu>(), "swap-ghost");
    auto gpu = std::make_unique<Gpu>();
    sink::RgbaImage a = loadSwapImage(swapTestDir() / "lucia" / "images.jpg");
    check(a.width > 0, "swap-ghost: picture loads");
    if (!a.width) return finish(*gpu, "swap-ghost");
    AVFrame* fa = rgbaFrame(a);
    sink::RgbaImage outA, outB, settled;
    bool ok = fa && gpu->start(swapSettingsFor(true), a.width, a.height, false, false) && renderUntilSwapped(*gpu, fa, outA, 30, 400, true) > 0;
    // Past the head-shape / layout calibration (60 frontal samples, then frozen),
    // so only the per-frame path is measured.
    for (int i = 0; ok && i < 90; ++i) ok = gpu->render(fa, false, outA);
    const SwapRegion face = ok ? firstFace(*gpu, a.width, a.height) : SwapRegion{};
    ok = ok && face.ok;
    check(ok, "swap-ghost: the face locks and swaps");
    if (!ok) { av_frame_free(&fa); return finish(*gpu, "swap-ghost"); }
    // B: rows below the nose line stretched 8 % downwards inside the face box.
    sink::RgbaImage b = a;
    const int top = int(face.cy), bottom = std::min(int(a.height) - 1, int(face.cy + face.hh * 1.2));
    const int left = std::max(0, int(face.cx - face.hw)), right = std::min(int(a.width) - 1, int(face.cx + face.hw));
    for (int y = top; y <= bottom; ++y) {
        const float sy = float(top) + float(y - top) / 1.08f;
        const int y0 = int(sy), y1 = std::min(y0 + 1, bottom);
        const float ty = sy - float(y0);
        for (int x = left; x <= right; ++x) {
            // Feather the band's sides so no hard seam appears.
            const float edge = std::min(1.0f, std::min(float(x - left), float(right - x)) / float(std::max(1.0, face.hw * 0.25)));
            for (int c = 0; c < 3; ++c) {
                const size_t at = (size_t(y) * a.width + x) * 4 + c;
                const float v = a.pixels[(size_t(y0) * a.width + x) * 4 + c] * (1 - ty) + a.pixels[(size_t(y1) * a.width + x) * 4 + c] * ty;
                b.pixels[at] = uint8_t(std::lround(a.pixels[at] + (v - a.pixels[at]) * edge));
            }
        }
    }
    // The settled result of B on its own (same graph, after 40 frames of B).
    AVFrame* fb = rgbaFrame(b);
    std::vector<sink::RgbaImage> after;
    for (int i = 0; ok && i < 40; ++i) {
        sink::RgbaImage o;
        ok = gpu->render(fb, false, o);
        if (i < 6 || i % 8 == 7) after.push_back(o);
        if (i == 39) settled = o;
    }
    // The lower face core: where A's and B's settled swaps differ.
    to8bit(outA); to8bit(settled);
    for (auto& o : after) to8bit(o);
    double changeSum = 0.0;
    size_t n = 0;
    std::vector<double> missing(after.size(), 0.0);
    for (int y = top; y <= bottom; ++y)
        for (int x = int(face.cx - face.hw * 0.5); x <= int(face.cx + face.hw * 0.5); ++x) {
            if (x < 0 || x >= int(a.width)) continue;
            const size_t at = (size_t(y) * a.width + x) * 4;
            double dAB = 0;
            for (int c = 0; c < 3; ++c) dAB += std::abs(double(settled.pixels[at + c]) - outA.pixels[at + c]);
            if (dAB < 30.0) continue;   // only pixels the change really moved
            changeSum += dAB; ++n;
            for (size_t k = 0; k < after.size(); ++k) {
                double d = 0;
                for (int c = 0; c < 3; ++c) d += std::abs(double(settled.pixels[at + c]) - after[k].pixels[at + c]);
                missing[k] += d;
            }
        }
    std::string row;
    for (size_t k = 0; k < after.size(); ++k) row += std::format(" {:.2f}", n && changeSum > 0 ? missing[k] / changeSum : -1.0);
    std::printf("METRIC case=swap-ghost changedPixels=%zu missingShareByFrame=%s\n", n, row.c_str());
    check(ok && n > 200, "swap-ghost: the change moves the swapped lower face");
    check(ok && n > 200 && after.size() >= 4 && missing[3] / changeSum < 0.25, "swap-ghost: under a quarter of the change is missing 4 frames later");
    save("swap-ghost-frame1", after.size() > 1 ? after[1] : settled);
    av_frame_free(&fa); av_frame_free(&fb);
    return finish(*gpu, "swap-ghost");
}

// Visual A/B (manual, not part of the default run): every picture in
// VEYRA_SWAP_AB_DIR is swapped from a cold start; the face crop before and
// after is saved side by side (ab-<name>.png) with the engine's fade and pose.
// Knobs: VEYRA_SWAP_RELIGHT / VEYRA_SWAP_EMA (engine), VEYRA_TEST_SWAP_POSE /
// VEYRA_TEST_SWAP_SHAPE (node).
int swapAbCase() {
    const char* dir = std::getenv("VEYRA_SWAP_AB_DIR");
    if (!dir || !swapInputs("swap-ab")) { std::printf("NOT RUN swap-ab: VEYRA_SWAP_AB_DIR not set\n"); return finish(*std::make_unique<Gpu>(), "swap-ab"); }
    auto gpu = std::make_unique<Gpu>();
    std::vector<fs::path> files;
    for (const auto& e : fs::directory_iterator(dir)) if (e.is_regular_file()) files.push_back(e.path());
    std::sort(files.begin(), files.end());
    for (const auto& path : files) {
        sink::RgbaImage image = loadSwapImage(path);
        if (!image.width) continue;
        AVFrame* frame = rgbaFrame(image);
        sink::RgbaImage plain, swapped;
        bool ok = frame && gpu->start(engine::EnhancementSettings{}, image.width, image.height, false, false) && gpu->render(frame, true, plain) &&
                  gpu->start(swapSettingsFor(true), image.width, image.height, false, false);
        const int frames = ok ? renderUntilSwapped(*gpu, frame, swapped, 20, 300, true) : -1;
        av_frame_free(&frame);
        const SwapRegion face = firstFace(*gpu, image.width, image.height);
        std::vector<uint8_t> state;
        float valid = 0, fade = -1, yaw = 0, pitch = 0, eye = 0;
        if (gpu->readBuffer(gpu->graph->beautySwapDebug().state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, state) && state.size() >= 27 * 4) {
            const uint32_t* u = reinterpret_cast<const uint32_t*>(state.data());
            const float* f = reinterpret_cast<const float*>(state.data());
            valid = float(u[0]); fade = f[2]; yaw = f[22]; pitch = f[23]; eye = f[24];
        }
        std::printf("METRIC case=swap-ab image=%s frames=%d locked=%d applied=%d score=%.3f valid=%.0f fade=%.3f yaw=%.3f pitch=%.3f eyePx=%.1f\n",
                    path.filename().string().c_str(), frames, gpu->graph->beautySwapLocked() ? 1 : 0, gpu->graph->beautySwapApplied() ? 1 : 0,
                    gpu->graph->beautySwapScore(), valid, fade, yaw, pitch, eye);
        // Locked faces turned up to ~65 degrees (yaw proxy 0.45 tan(turn)) keep the
        // full swap at the default pose tolerance (fade from 75 degrees).
        if (gpu->graph->beautySwapLocked() && valid > 0.5f && std::fabs(yaw) < 0.96f && !std::getenv("VEYRA_TEST_SWAP_POSE"))
            check(fade > 0.9f, "swap-ab: " + path.filename().string() + " keeps the full swap at its head turn");
        to8bit(plain); to8bit(swapped);
        if (!face.ok || plain.width != swapped.width) continue;
        const int half = int(std::max(face.hw, face.hh) * 1.7);
        const int x0 = std::max(0, int(face.cx) - half), y0 = std::max(0, int(face.cy) - half);
        const int x1 = std::min(int(image.width), int(face.cx) + half), y1 = std::min(int(image.height), int(face.cy) + half);
        sink::RgbaImage sheet;
        sheet.width = unsigned((x1 - x0) * 2); sheet.height = unsigned(y1 - y0);
        sheet.pixels.assign(size_t(sheet.width) * sheet.height * 4, 255);
        for (int y = y0; y < y1; ++y)
            for (int x = x0; x < x1; ++x)
                for (int c = 0; c < 4; ++c) {
                    const size_t src = (size_t(y) * image.width + x) * 4 + c;
                    sheet.pixels[(size_t(y - y0) * sheet.width + (x - x0)) * 4 + c] = plain.pixels[src];
                    sheet.pixels[(size_t(y - y0) * sheet.width + (x - x0) + (x1 - x0)) * 4 + c] = swapped.pixels[src];
                }
        save("ab-" + path.stem().string(), sheet);
    }
    return finish(*gpu, "swap-ab");
}

int swapShapeCase() {
    if (!swapInputs("swap-shape")) return finish(*std::make_unique<Gpu>(), "swap-shape");
    auto gpu = std::make_unique<Gpu>();
    const fs::path mainImage = std::getenv("VEYRA_SWAP_TEST_IMAGE") ? fs::path(std::getenv("VEYRA_SWAP_TEST_IMAGE")) : swapTestDir() / "lucia" / "images.jpg";
    sink::RgbaImage image = loadSwapImage(mainImage);
    check(image.width > 0, "swap-shape: main picture loads");
    if (!image.width) return finish(*gpu, "swap-shape");
    AVFrame* frame = rgbaFrame(image);
    sink::RgbaImage flat, shaped;
    // The outline warp alone first: the feature-layout warp (same slider) is
    // held off here and checked on its own below.
    _wputenv_s(L"VEYRA_SWAP_LAYOUT", L"0");
    bool ok = frame && gpu->start(swapSettingsFor(true), image.width, image.height, false, false);
    if (ok) gpu->graph->setBeautySwapShapeStrength(0.0f);
    ok = ok && renderUntilSwapped(*gpu, frame, flat, 20, 400, true) > 0;
    const SwapRegion face = ok ? firstFace(*gpu, image.width, image.height) : SwapRegion{};
    check(ok && gpu->graph->beautySwapApplied() && !gpu->graph->beautySwapShapeActive(), "swap-shape: swapped with the outline warp off");
    int frames = 0;
    if (ok) {
        // VEYRA_SWAP_SHAPE_TEST_STRENGTH renders the "on" picture at another
        // strength (for comparing looks); the checks hold for any strength > 0.
        const char* s = std::getenv("VEYRA_SWAP_SHAPE_TEST_STRENGTH");
        gpu->graph->setBeautySwapShapeStrength(s ? float(std::atof(s)) : 1.0f);
        int active = 0;
        for (; frames < 300 && active < 10; ++frames) {
            if (!gpu->render(frame, false, shaped)) { ok = false; break; }
            active = gpu->graph->beautySwapShapeActive() ? active + 1 : 0;
        }
    }
    const bool active = ok && gpu->graph->beautySwapShapeActive();
    to8bit(flat); to8bit(shaped);
    const auto dist = [&](unsigned x, unsigned y) { return std::hypot((x + 0.5 - face.cx) / std::max(face.hw, 1.0), (y + 0.5 - face.cy) / std::max(face.hh, 1.0)); };
    const Diff inner = active && face.ok ? compare(shaped, flat, [&](unsigned x, unsigned y) { return dist(x, y) < 0.30; }) : Diff{};
    const Diff ring = active && face.ok ? compare(shaped, flat, [&](unsigned x, unsigned y) { const double d = dist(x, y); return d > 0.75 && d < 1.35; }) : Diff{};
    const Diff outer = active && face.ok ? compare(shaped, flat, [&](unsigned x, unsigned y) { return dist(x, y) > 2.2; }) : Diff{};
    std::printf("METRIC case=swap-shape frames=%d active=%d inner=%zu/%zu (mean %.2f) ring=%zu/%zu (mean %.2f) outer=%zu/%zu\n", frames, active ? 1 : 0,
                inner.differing, inner.pixels, inner.meanAbs, ring.differing, ring.pixels, ring.meanAbs, outer.differing, outer.pixels);
    save("swap-shape-off", flat);
    save("swap-shape-on", shaped);
    check(active, "swap-shape: the donor outline calibrated and the warp runs");
    check(inner.pixels > 300 && inner.meanAbs < 3.0, "swap-shape: eyes, nose and mouth stay put");
    check(ring.pixels > 300 && ring.differing * 10 > ring.pixels, "swap-shape: the jaw and cheek outline moves");
    check(outer.pixels > 1000 && outer.differing == 0, "swap-shape: far outside the face nothing changes");
    // Feature layout: the same graph with the layout warp on, against the
    // outline-only picture. The inner face moves (eyes, nose, mouth toward the
    // donor's layout), a little; far outside the face nothing changes.
    _wputenv_s(L"VEYRA_SWAP_LAYOUT", L"1");
    sink::RgbaImage laid;
    bool lok = ok && gpu->start(swapSettingsFor(true), image.width, image.height, false, false);
    if (lok) gpu->graph->setBeautySwapShapeStrength(1.0f);
    // Past the calibration (60 frontal samples, then frozen).
    lok = lok && renderUntilSwapped(*gpu, frame, laid, 90, 600, true) > 0;
    to8bit(laid);
    const Diff lInner = lok && face.ok ? compare(laid, shaped, [&](unsigned x, unsigned y) { return dist(x, y) < 0.45; }) : Diff{};
    const Diff lOuter = lok && face.ok ? compare(laid, shaped, [&](unsigned x, unsigned y) { return dist(x, y) > 2.2; }) : Diff{};
    std::printf("METRIC case=swap-shape layout inner=%zu/%zu (mean %.2f max %d) outer=%zu/%zu\n", lInner.differing, lInner.pixels, lInner.meanAbs, lInner.maxDiff,
                lOuter.differing, lOuter.pixels);
    save("swap-shape-layout", laid);
    check(lok && lInner.pixels > 300 && lInner.meanAbs > 0.5 && lInner.meanAbs < 25.0, "swap-shape: the feature layout moves the inner face toward the donor's, moderately");
    check(lok && lOuter.pixels > 1000 && lOuter.differing == 0, "swap-shape: the feature layout leaves everything far outside the face alone");
    av_frame_free(&frame);
    return finish(*gpu, "swap-shape");
}

int swapDumpCase() {
    if (!swapInputs("swap-dump")) return finish(*std::make_unique<Gpu>(), "swap-dump");
    auto gpu = std::make_unique<Gpu>();
    int dumped = 0;
    for (const char* name : {"images.jpg", "images (1).jpg"}) {
        sink::RgbaImage image = loadSwapImage(swapTestDir() / "lucia" / name);
        if (!image.width) continue;
        AVFrame* frame = rgbaFrame(image);
        sink::RgbaImage out;
        bool ok = frame && gpu->start(swapSettingsFor(true), image.width, image.height, false, false) &&
                  renderUntilSwapped(*gpu, frame, out, 20, 400, true) > 0;
        const auto view = gpu->graph->beautySwapDebug();
        std::vector<uint8_t> in, outBytes, state;
        ok = ok && gpu->readBuffer(view.input, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, in) &&
             gpu->readBuffer(view.output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, outBytes) &&
             gpu->readBuffer(view.state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, state);
        if (ok) {
            const std::string stem = std::string("swap-dump-") + (name[6] == '.' ? "main" : "second");
            save(stem + "-input", tensorImage(in, view.size, view.inScale, view.inBias));
            save(stem + "-output", tensorImage(outBytes, view.size, view.outScale, view.outBias));
            to8bit(out);
            save(stem + "-frame", out);
            // The paste mask (occluder + parser) of that output: white = swapped.
            std::vector<uint8_t> occ;
            if (view.occlusion && gpu->readBuffer(view.occlusion, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, occ) && occ.size() >= 256u * 256u * 4u) {
                const float* m = reinterpret_cast<const float*>(occ.data());
                sink::RgbaImage maskImage;
                maskImage.width = maskImage.height = 256;
                maskImage.pixels.assign(size_t(256) * 256 * 4, 255);
                double sum = 0.0, centre = 0.0;
                for (size_t i = 0; i < size_t(256) * 256; ++i) {
                    const float v = std::clamp(m[i], 0.0f, 1.0f);
                    sum += v;
                    const size_t x = i % 256, y = i / 256;
                    if (x >= 96 && x < 160 && y >= 96 && y < 160) centre += v;
                    for (int c = 0; c < 3; ++c) maskImage.pixels[i * 4 + size_t(c)] = uint8_t(v * 255.0f + 0.5f);
                }
                std::printf("METRIC case=swap-dump occlusion coverage=%.3f centre=%.3f\n", sum / 65536.0, centre / 4096.0);
                check(centre / 4096.0 > 0.8, std::string("swap-dump: the paste mask covers the face centre (") + name + ")");
                save(stem + "-mask", maskImage);
            } else {
                std::printf("METRIC case=swap-dump occlusion=none\n");
            }
#if VEYRA_BEAUTY_HAS_ORT
            // The same bound tensors through the CPU provider: separates a
            // network/conditioning fault from a GPU binding/ordering fault.
            std::vector<uint8_t> srcBytes;
            const auto* contract = beauty::faceSwapModelByName(view.label);
            std::filesystem::path modelPath = contract ? beauty::findFaceSwapModelFile(contract->file) : std::filesystem::path{};
            if (contract && !modelPath.empty() && gpu->readBuffer(view.source, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, srcBytes)) {
                const auto& rt = beauty::ort::runtime();
                std::string error;
                OrtSession* cpu = beauty::ort::createCpuSession(modelPath, 0, error);
                OrtMemoryInfo* mem = nullptr;
                OrtValue* values[2] = {};
                OrtValue* outputs[2] = {};
                const int64_t targetShape[4] = {1, 3, int64_t(view.size), int64_t(view.size)};
                const bool frameSource = contract->conditioning == beauty::SwapConditioning::SourceFrame;
                const int64_t embShape[2] = {1, 512};
                const int64_t frameShape[4] = {1, 3, 256, 256};
                const char* inNames[] = {"target", "source"};
                const char* outNames[] = {"output", "mask"};
                if (cpu && beauty::ort::check(rt.api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem), "mem", &error) &&
                    beauty::ort::check(rt.api->CreateTensorWithDataAsOrtValue(mem, in.data(), size_t(view.size) * view.size * 12, targetShape, 4,
                                                                              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &values[0]), "t", &error) &&
                    beauty::ort::check(rt.api->CreateTensorWithDataAsOrtValue(mem, srcBytes.data(), frameSource ? size_t(3) * 256 * 256 * 4 : 512 * 4,
                                                                              frameSource ? frameShape : embShape, frameSource ? 4 : 2,
                                                                              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &values[1]), "s", &error) &&
                    beauty::ort::check(rt.api->Run(cpu, nullptr, inNames, values, 2, outNames, contract->hasMask ? 2 : 1, outputs), "run", &error)) {
                    float* data = nullptr;
                    (void)rt.api->GetTensorMutableData(outputs[0], reinterpret_cast<void**>(&data));
                    std::vector<uint8_t> cpuBytes(reinterpret_cast<uint8_t*>(data), reinterpret_cast<uint8_t*>(data) + size_t(view.size) * view.size * 12);
                    save(std::string("swap-dump-") + (name[6] == '.' ? "main" : "second") + "-cpu", tensorImage(cpuBytes, view.size, view.outScale, view.outBias));
                    const float* g = reinterpret_cast<const float*>(outBytes.data());
                    double diff = 0;
                    const size_t n = size_t(view.size) * view.size * 3;
                    for (size_t k = 0; k < n; ++k) diff += std::fabs(g[k] - data[k]);
                    const float* e = reinterpret_cast<const float*>(srcBytes.data());
                    double norm = 0;
                    for (int k = 0; k < 512 && !frameSource; ++k) norm += double(e[k]) * e[k];
                    std::printf("METRIC case=swap-dump model=%s gpuVsCpu=%.4f sourceNorm=%.3f\n", view.label.c_str(), diff / double(n), std::sqrt(norm));
                    // Identity oracle: the swapped face must read as the donor
                    // (normalized source embedding) and much more so than the
                    // original face does.
                    if (contract->conditioning == beauty::SwapConditioning::NormedEmbedding && state.size() >= 38 * 4) {
                        std::string recError;
                        OrtSession* rec = beauty::ort::createCpuSession(beauty::findFaceRecognitionModel(), 2, recError);
                        const float* pts = reinterpret_cast<const float*>(state.data()) + 28;
                        sink::RgbaImage swapped8 = out;
                        to8bit(swapped8);
                        const double cosSwap = identityCosine(rec, swapped8, pts, e);
                        const double cosOrig = identityCosine(rec, image, pts, e);
                        if (rec) rt.api->ReleaseSession(rec);
                        std::printf("METRIC case=swap-dump identity swapped=%.3f original=%.3f\n", cosSwap, cosOrig);
                        check(cosSwap > 0.35 && cosSwap > cosOrig + 0.2, std::string("swap-dump: the swapped face reads as the donor (") + name + ")");
                    }
                } else {
                    std::printf("METRIC case=swap-dump cpu-reference failed: %s\n", error.c_str());
                }
                for (auto* v : outputs) if (v) rt.api->ReleaseValue(v);
                for (auto* v : values) if (v) rt.api->ReleaseValue(v);
                if (mem) rt.api->ReleaseMemoryInfo(mem);
                if (cpu) rt.api->ReleaseSession(cpu);
            }
#endif
            const float* st = reinterpret_cast<const float*>(state.data());
            std::printf("METRIC case=swap-dump image=%s %ux%u size=%u fade=%.2f fwd=[%.4f %.4f %.4f %.4f %.4f %.4f] points=", name, image.width,
                        image.height, view.size, st[2], st[4], st[5], st[6], st[7], st[8], st[9]);
            for (int k = 0; k < 5; ++k) std::printf("(%.1f,%.1f)", st[28 + k * 2], st[29 + k * 2]);
            std::printf(" yaw=%.2f eyePx=%.1f\n", st[22], st[24]);
            ++dumped;
        }
        av_frame_free(&frame);
    }
    check(dumped == 2, "swap-dump: both pictures dumped");
    return finish(*gpu, "swap-dump");
}

#if VEYRA_BEAUTY_HAS_ORT
// Recognizer cost per request size: the ArcFace model on DirectML with its batch
// pinned to 1, 2 and 4 rows (and unpinned, run at 1 and 4), IoBinding on GPU
// buffers on a compute queue like the engine's. GPU time from timestamps around
// each run and the CPU time of the bound run plus its fence, median of 60 runs.
void recognizerBatchBench(Gpu& gpu) {
    using Microsoft::WRL::ComPtr;
    const auto& rt = beauty::ort::runtime();
    const fs::path model = beauty::findFaceRecognitionModel();
    ID3D12Device* device = gpu.ctx.device();
    if (!rt.ok() || !rt.dml || !rt.createDevice || model.empty() || !device) {
        std::printf("METRIC case=swap-bench recognizer unavailable\n");
        return;
    }
    std::string error;
    OrtSession* cpu = beauty::ort::createCpuSession(model, 1, error);
    const auto ins = cpu ? beauty::ort::sessionShapes(cpu, true, error) : std::vector<beauty::ort::TensorShape>{};
    const auto outs = cpu ? beauty::ort::sessionShapes(cpu, false, error) : std::vector<beauty::ort::TensorShape>{};
    if (cpu) rt.api->ReleaseSession(cpu);
    if (ins.size() != 1 || outs.empty() || ins[0].dims.size() != 4) {
        std::printf("METRIC case=swap-bench recognizer shapes unreadable (%s)\n", error.c_str());
        return;
    }
    const std::string batchName = ins[0].dims[0] < 0 && !ins[0].symbolic.empty() ? ins[0].symbolic[0] : std::string();
    std::printf("METRIC case=swap-bench recognizer=%s input=%s batch=%s\n", model.filename().string().c_str(),
                beauty::ort::formatShapes(ins).c_str(), batchName.empty() ? "fixed" : ("symbolic '" + batchName + "'").c_str());
    ComPtr<IDMLDevice> dml;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12QueryHeap> queries;
    ComPtr<ID3D12CommandAllocator> allocators[2];
    ComPtr<ID3D12GraphicsCommandList> lists[2];
    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    D3D12_QUERY_HEAP_DESC hd{};
    hd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    hd.Count = 2;
    UINT64 frequency = 0;
    auto timestamps = gpu.readbackBuffer(16);
    bool ok = timestamps && SUCCEEDED(rt.createDevice(device, DML_CREATE_DEVICE_FLAG_NONE, IID_PPV_ARGS(&dml))) &&
              SUCCEEDED(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue))) &&
              SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))) &&
              SUCCEEDED(device->CreateQueryHeap(&hd, IID_PPV_ARGS(&queries))) && SUCCEEDED(queue->GetTimestampFrequency(&frequency));
    for (int i = 0; ok && i < 2; ++i)
        ok = SUCCEEDED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&allocators[i]))) &&
             SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, allocators[i].Get(), nullptr, IID_PPV_ARGS(&lists[i]))) &&
             SUCCEEDED(lists[i]->Close());
    if (!ok) { std::printf("METRIC case=swap-bench recognizer setup failed\n"); return; }
    HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    uint64_t fenceValue = 0;
    const auto waitQueue = [&] {
        if (FAILED(queue->Signal(fence.Get(), ++fenceValue))) return false;
        if (fence->GetCompletedValue() < fenceValue) {
            fence->SetEventOnCompletion(fenceValue, event);
            if (WaitForSingleObject(event, 10000) != WAIT_OBJECT_0) return false;
        }
        return true;
    };
    const auto mark = [&](int k) {
        if (FAILED(allocators[k]->Reset()) || FAILED(lists[k]->Reset(allocators[k].Get(), nullptr))) return false;
        lists[k]->EndQuery(queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, UINT(k));
        if (k == 1) lists[k]->ResolveQueryData(queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, timestamps.Get(), 0);
        if (FAILED(lists[k]->Close())) return false;
        ID3D12CommandList* l[] = {lists[k].Get()};
        queue->ExecuteCommandLists(1, l);
        return true;
    };
    const auto buffer = [&](UINT64 bytes) {
        D3D12_HEAP_PROPERTIES heap{}; heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC b{}; b.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; b.Width = bytes;
        b.Height = 1; b.DepthOrArraySize = 1; b.MipLevels = 1; b.SampleDesc.Count = 1;
        b.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; b.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        ComPtr<ID3D12Resource> r;
        if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &b, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&r)))) return ComPtr<ID3D12Resource>();
        return r;
    };
    struct Variant { uint32_t pin, rows; };
    const Variant variants[] = {{1, 1}, {2, 2}, {4, 4}, {0, 1}, {0, 4}};
    for (const Variant& v : variants) {
        if (v.pin == 0 && batchName.empty()) continue;
        OrtSessionOptions* options = nullptr;
        OrtSession* session = nullptr;
        OrtMemoryInfo* memory = nullptr;
        OrtIoBinding* binding = nullptr;
        void* allocations[2] = {};
        OrtValue* values[2] = {};
        std::string err;
        bool made = beauty::ort::check(rt.api->CreateSessionOptions(&options), "options", &err) &&
                    beauty::ort::check(rt.api->DisableMemPattern(options), "mem pattern", &err) &&
                    beauty::ort::check(rt.api->SetSessionExecutionMode(options, ORT_SEQUENTIAL), "mode", &err) &&
                    beauty::ort::check(rt.api->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_ALL), "optimization", &err);
        if (made && v.pin && !batchName.empty())
            made = beauty::ort::check(rt.api->AddFreeDimensionOverrideByName(options, batchName.c_str(), int64_t(v.pin)), "pin", &err);
        made = made && beauty::ort::check(rt.dml->SessionOptionsAppendExecutionProvider_DML1(options, dml.Get(), queue.Get()), "DML EP", &err) &&
               beauty::ort::check(rt.api->CreateSession(rt.env, model.c_str(), options, &session), "CreateSession", &err);
        if (options) rt.api->ReleaseSessionOptions(options);
        const uint64_t inBytes = uint64_t(v.rows) * 3 * 112 * 112 * 4, outBytes = uint64_t(v.rows) * 512 * 4;
        const int64_t inShape[4] = {int64_t(v.rows), 3, 112, 112}, outShape[2] = {int64_t(v.rows), 512};
        auto in = buffer(inBytes), out = buffer(outBytes);
        made = made && in && out &&
               beauty::ort::check(rt.api->CreateMemoryInfo("DML", OrtDeviceAllocator, 0, OrtMemTypeDefault, &memory), "memory", &err) &&
               beauty::ort::check(rt.dml->CreateGPUAllocationFromD3DResource(in.Get(), &allocations[0]), "allocation", &err) &&
               beauty::ort::check(rt.dml->CreateGPUAllocationFromD3DResource(out.Get(), &allocations[1]), "allocation", &err) &&
               beauty::ort::check(rt.api->CreateTensorWithDataAsOrtValue(memory, allocations[0], size_t(inBytes), inShape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &values[0]), "tensor", &err) &&
               beauty::ort::check(rt.api->CreateTensorWithDataAsOrtValue(memory, allocations[1], size_t(outBytes), outShape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &values[1]), "tensor", &err) &&
               beauty::ort::check(rt.api->CreateIoBinding(session, &binding), "binding", &err) &&
               beauty::ort::check(rt.api->BindInput(binding, ins[0].name.c_str(), values[0]), "bind", &err) &&
               beauty::ort::check(rt.api->BindOutput(binding, outs[0].name.c_str(), values[1]), "bind", &err);
        std::vector<double> gpuMs, cpuMs;
        for (int i = 0; made && i < 66; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            made = mark(0) && beauty::ort::check(rt.api->RunWithBinding(session, nullptr, binding), "run", &err) && mark(1) && waitQueue();
            const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            uint64_t* t = nullptr;
            D3D12_RANGE range{0, 16}, none{0, 0};
            if (made && i >= 6 && SUCCEEDED(timestamps->Map(0, &range, reinterpret_cast<void**>(&t))) && t) {
                if (t[1] > t[0]) gpuMs.push_back(double(t[1] - t[0]) * 1000.0 / double(frequency));
                timestamps->Unmap(0, &none);
                cpuMs.push_back(wall);
            }
        }
        // A refused run leaves the first timestamp list in flight: let the
        // queue finish before anything it uses is released.
        if (!made) waitQueue();
        const auto median = [](std::vector<double> x) { if (x.empty()) return -1.0; std::sort(x.begin(), x.end()); return x[x.size() / 2]; };
        const double g = median(gpuMs), c = median(cpuMs);
        std::printf("METRIC case=swap-bench recognizer pinned=%s rows=%u gpuMs=%.3f cpuMs=%.3f runs=%zu%s%s\n",
                    v.pin ? std::to_string(v.pin).c_str() : "no", v.rows, g, c, gpuMs.size(), made ? "" : " error=", made ? "" : err.c_str());
        if (binding) rt.api->ReleaseIoBinding(binding);
        for (auto* value : values) if (value) rt.api->ReleaseValue(value);
        for (auto* a : allocations) if (a) rt.dml->FreeGPUAllocation(a);
        if (memory) rt.api->ReleaseMemoryInfo(memory);
        if (session) rt.api->ReleaseSession(session);
    }
    if (event) CloseHandle(event);
}
#endif

// Cost: 1080p frames with the swap off vs on, per available network (process +
// GPU idle per frame, no readback in the timed loop).
int swapBenchCase() {
    if (!swapInputs("swap-bench")) return finish(*std::make_unique<Gpu>(), "swap-bench");
    sink::RgbaImage image = loadSwapImage(swapTestDir() / "lucia" / "images.jpg");
    check(image.width > 0, "swap-bench: picture loads");
    if (!image.width) return finish(*std::make_unique<Gpu>(), "swap-bench");
    // Upscale to a 1080p canvas: the same face, the real frame cost.
    image = resized(image, unsigned(image.width * 1080 / image.height) & ~1u, 1080);
    AVFrame* frame = rgbaFrame(image);
    auto gpu = std::make_unique<Gpu>();
    const auto timed = [&](int frames) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < frames; ++i) {
            pipeline::EnhanceGraph::FrameOutputs outputs;
            if (!gpu->graph->process(frame, double(gpu->frameId) * 1000.0 / 60.0, false, outputs, gpu->frameId + 1) || !gpu->ring.waitIdle()) return -1.0;
            ++gpu->frameId;
        }
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / frames;
    };
    sink::RgbaImage out;
    bool ok = frame && gpu->start(withBeauty(swapNodeSettings(false)), image.width, image.height, false, false) && gpu->render(frame, true, out);
    const double offMs = ok ? timed(120) : -1.0;
    std::printf("METRIC case=swap-bench %ux%u swap=off ms=%.2f\n", image.width, image.height, offMs);
    int measured = 0;
    for (const char* model : {"hyperswap_1a_256", "inswapper_128", "simswap_256", "uniface_256"}) {
        _putenv_s("VEYRA_SWAP_MODEL", model);
        ok = gpu->start(swapSettingsFor(true), image.width, image.height, false, false) && renderUntilSwapped(*gpu, frame, out, 10, 400, true) > 0;
        const std::string engine = gpu->graph->beautySwapEngine();
        if (!ok || engine.rfind(model, 0) != 0) {
            std::printf("METRIC case=swap-bench model=%s unavailable engine=\"%s\"\n", model, engine.c_str());
            continue;
        }
        const double onMs = timed(120);
        std::printf("METRIC case=swap-bench model=%s ms=%.2f added=%.2f cpuRun=%.2f applied=%d\n", model, onMs, onMs - offMs,
                    gpu->graph->beautySwapRunMs(), gpu->graph->beautySwapApplied() ? 1 : 0);
        measured += onMs > 0 && gpu->graph->beautySwapApplied();
        if (std::string(model) == "hyperswap_1a_256") {
            // The tracker's appearance guard: faces stage (detector, tracker, guard,
            // mesh, swap requests) GPU time per frame with and without it, alternating
            // blocks of 30 frames so drift falls on both alike.
            std::vector<double> stage[2];
            double wall[2] = {0.0, 0.0};
            int looked[2] = {0, 0};   // frames whose snapshot carried the guard's correlations
            for (int block = 0; block < 8; ++block) {
                const int on = block & 1 ? 0 : 1;
                gpu->graph->setBeautyLookGuard(on != 0);
                timed(2);
                for (int i = 0; i < 30; ++i) {
                    const double ms = timed(1);
                    wall[on] += ms / 120.0;
                    if (const auto s = gpu->stageMs(diagnostics::GpuStage::BeautyDetect)) stage[on].push_back(*s);
                    const auto d = gpu->graph->swapDebug();
                    looked[on] += std::any_of(d.tracks.begin(), d.tracks.end(), [](const auto& t) { return t.looked; }) ? 1 : 0;
                }
            }
            gpu->graph->setBeautyLookGuard(true);
            const auto median = [](std::vector<double> v) { if (v.empty()) return -1.0; std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
            std::printf("METRIC case=swap-bench model=%s facesStageMs guard=on %.3f off %.3f (n=%zu/%zu) frameMs guard=on %.2f off %.2f looked=%d/%d\n", model,
                        median(stage[1]), median(stage[0]), stage[1].size(), stage[0].size(), wall[1], wall[0], looked[1], looked[0]);
        }
    }
    _putenv_s("VEYRA_SWAP_MODEL", "");
#if VEYRA_BEAUTY_HAS_ORT
    if (gpu->up) { gpu->ring.waitIdle(); recognizerBatchBench(*gpu); }
#endif
    check(offMs > 0 && measured >= 1, "swap-bench: at least one network measured");
    av_frame_free(&frame);
    return finish(*gpu, "swap-bench");
}

// ---- footage harness -------------------------------------------------------------------
// Measurement only (opt-in, never judges quality; fails only when the pipeline
// cannot run): a real clip, decoded by ffmpeg into RGBA frames at the media
// rate, frame by frame through tracker -> identity -> gate -> engine -> node.
// One JSON line per frame (header line first) for an offline scorer.
//   VEYRA_FOOTAGE_CLIP      video (required; NOT RUN without it)
//   VEYRA_FOOTAGE_OUT       JSONL (default <output-dir>\swap-footage.jsonl)
//   VEYRA_FOOTAGE_FPS       30          VEYRA_FOOTAGE_SIZE  2560x1440
//   VEYRA_FOOTAGE_START / VEYRA_FOOTAGE_DURATION   seconds (optional)
//   VEYRA_FOOTAGE_REALTIME  1: realtime-preview graph (async network) paced to the
//                           wall clock; 0 (default): unpaced, same-frame network
//   VEYRA_FOOTAGE_DUMP_EVERY  N > 0: every Nth output at half size, footage-frames\f<i>.jpg
//   VEYRA_FOOTAGE_MATCH     identity threshold (default: the pack's, as the app adopts it)
//   VEYRA_FOOTAGE_NO_CUT_RESET  1: the graph's scene cuts do not reset the face tracker
//                           (live capture of GPU surfaces has no cut detection)
// The first frame is a reset, no later ones: cuts are the pipeline's to find.
// With a target profile the line also carries the decision ("target": state,
// locked evidence and score, best present score), "snapAge" (frames between the
// tracker snapshot used and this frame) and "obs" (recognizer results applied in
// this frame: positive / negative gallery score, norm, sharpness, eye ratio, face
// px, verdict in FaceSwapVerdict order, "pts" the points the crop was aligned on:
// "mesh" or "det");
// per track "e" is its evidence and "identity" its last positive score; "look"
// the tracker's appearance correlations with the previous frame (face, face with
// surroundings; when measured) and "from" the id the track had before the
// appearance guard gave it a fresh id in that frame (only then);
// "target.recheck" 1 when the lock's track jumped and a re-check was requested.
// "gpu" (when a swap output was read back): the swap state BeautySwapAlign left
// for harness frame "f" (valid flag, fade), the GPU's truth about what it drew;
// "bx" the locked track's box (centre, half size; fractions), "ym" the mesh yaw
// proxy, "ms" the mesh network's face score, "sf" the side-view fade; when the
// detector's points were usable that frame also "mp" / "dp" (the mesh's and
// the detector's five points, source pixels), "er" / "em" (detector eye
// distance / detection box width, / eye-to-mouth distance) and "ds" (its score).
// VEYRA_FOOTAGE_DUMP_FRAMES=a-b,c,...: those output frames are saved at full
// resolution (footage-frames/f<N>.jpg), besides VEYRA_FOOTAGE_DUMP_EVERY's
// half-size frames.
// The engine is loaded (warm) before the second frame, so runs are comparable.
std::wstring wideEnv(const wchar_t* name) {
    wchar_t value[32768]{};
    const DWORD n = GetEnvironmentVariableW(name, value, DWORD(std::size(value)));
    return n && n < std::size(value) ? std::wstring(value, n) : std::wstring();
}
std::string utf8(const std::wstring& w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(size_t(std::max(n, 0)), '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}
std::string jsonText(const std::string& s) {
    std::string o = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (uint8_t(c) < 0x20) o += std::format("\\u{:04x}", unsigned(uint8_t(c)));
        else o += c;
    }
    return o + "\"";
}
std::string json4(double v) { return std::isfinite(v) ? std::format("{:.4f}", v) : std::string("null"); }
// First output line of a shell command ("" when it fails).
std::string commandLine(const std::string& cmd) {
    FILE* p = _popen(cmd.c_str(), "r");
    if (!p) return {};
    char buf[256]{};
    std::string out = std::fgets(buf, sizeof(buf), p) ? std::string(buf) : std::string();
    while (std::fgets(buf, sizeof(buf), p)) {}
    _pclose(p);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
    return out;
}
// The source tree's commit (this file's checkout), "+dirty" with tracked edits.
std::string sourceCommit() {
    if (const char* v = std::getenv("VEYRA_FOOTAGE_COMMIT"); v && *v) return v;
    std::error_code ec;
    const fs::path dir = fs::path(__FILE__).parent_path();
    if (!fs::is_directory(dir, ec)) return {};
    const std::string git = "git -C \"" + dir.string() + "\" ";
    std::string sha = commandLine(git + "rev-parse --short HEAD 2>nul");
    if (!sha.empty() && !commandLine(git + "status --porcelain --untracked-files=no 2>nul").empty()) sha += "+dirty";
    return sha;
}

int swapFootageCase() {
    const std::wstring clip = wideEnv(L"VEYRA_FOOTAGE_CLIP");
    if (clip.empty()) { std::printf("NOT RUN swap-footage: VEYRA_FOOTAGE_CLIP not set\n"); return finish(*std::make_unique<Gpu>(), "swap-footage"); }
    if (!swapInputs("swap-footage")) return finish(*std::make_unique<Gpu>(), "swap-footage");
    std::error_code ec;
    const bool clipOk = fs::is_regular_file(clip, ec);
    check(clipOk, "swap-footage: clip exists (" + utf8(clip) + ")");
    const auto num = [](const char* name, double fallback) { const char* v = std::getenv(name); return v && *v ? std::atof(v) : fallback; };
    const double fps = num("VEYRA_FOOTAGE_FPS", 30.0), start = num("VEYRA_FOOTAGE_START", -1.0), duration = num("VEYRA_FOOTAGE_DURATION", -1.0);
    const bool realtime = num("VEYRA_FOOTAGE_REALTIME", 0.0) == 1.0;
    const int dumpEvery = int(num("VEYRA_FOOTAGE_DUMP_EVERY", 0.0));
    // Frame ranges to save at full resolution.
    std::vector<std::pair<uint64_t, uint64_t>> dumpRanges;
    if (const char* v = std::getenv("VEYRA_FOOTAGE_DUMP_FRAMES"); v && *v) {
        std::string list = v;
        for (size_t at = 0; at <= list.size();) {
            const size_t comma = std::min(list.find(',', at), list.size());
            const std::string item = list.substr(at, comma - at);
            unsigned long long a = 0, b = 0;
            if (std::sscanf(item.c_str(), "%llu-%llu", &a, &b) == 2 && b >= a) dumpRanges.emplace_back(a, b);
            else if (std::sscanf(item.c_str(), "%llu", &a) == 1) dumpRanges.emplace_back(a, a);
            at = comma + 1;
        }
    }
    const auto dumpListed = [&](uint64_t f) {
        return std::any_of(dumpRanges.begin(), dumpRanges.end(), [&](const auto& r) { return f >= r.first && f <= r.second; });
    };
    unsigned w = 2560, h = 1440;
    if (const char* v = std::getenv("VEYRA_FOOTAGE_SIZE"); v && *v && std::sscanf(v, "%ux%u", &w, &h) != 2) w = h = 0;
    const bool sizeOk = w >= 64 && h >= 64 && w <= 7680 && h <= 4320 && !(w & 1) && !(h & 1);
    check(sizeOk && fps > 0.0 && fps <= 240.0, std::format("swap-footage: frame size {}x{} and rate {:.3f}", w, h, fps));
    auto gpu = std::make_unique<Gpu>();
    if (!clipOk || !sizeOk || !(fps > 0.0 && fps <= 240.0)) return finish(*gpu, "swap-footage");
    const fs::path outPath = wideEnv(L"VEYRA_FOOTAGE_OUT").empty() ? gOut / "swap-footage.jsonl" : fs::path(wideEnv(L"VEYRA_FOOTAGE_OUT"));
    const fs::path frameDir = gOut / "footage-frames";
    if (dumpEvery > 0 || !dumpRanges.empty()) fs::create_directories(frameDir, ec);
    if (outPath.has_parent_path()) fs::create_directories(outPath.parent_path(), ec);

    // Same swap setup as swapCase, at the threshold the app adopts on a pack pick.
    auto settings = swapSettingsFor(true);
    const std::string packName = settings.beautyDetection.swapPackName();
    if (const char* v = std::getenv("VEYRA_FOOTAGE_MATCH"); v && *v) settings.beauty.swapMatch = float(std::atof(v));
    else {
        beauty::FaceSwapPack pack;
        std::string packError;
        if (beauty::loadFaceSwapPack(beauty::faceSwapPackRoot() / packName, pack, packError))
            settings.beauty.swapMatch = std::clamp(pack.defaultMatch, 0.05f, 0.95f);
        else std::printf("WARN swap-footage: pack '%s' not readable (%s); match stays %.3f\n", packName.c_str(), packError.c_str(), settings.beauty.swapMatch);
    }
    gpu->realtime = realtime;
    const bool started = gpu->start(settings, w, h, false, false);
    check(started, "swap-footage: swap graph starts");
    if (!started) return finish(*gpu, "swap-footage");
    const bool noCutReset = num("VEYRA_FOOTAGE_NO_CUT_RESET", 0.0) == 1.0;
    gpu->graph->setBeautySceneCutReset(!noCutReset);
    if (noCutReset) std::printf("swap-footage: scene cuts do not reset the face tracker\n");

    std::ofstream out(outPath, std::ios::binary | std::ios::trunc);
    check(bool(out), "swap-footage: JSONL opens (" + outPath.string() + ")");
    if (!out) return finish(*gpu, "swap-footage");
    out << std::format("{{\"header\":1,\"clip\":{},\"fps\":{},\"width\":{},\"height\":{},\"realtime\":{},\"pack\":{},\"match\":{},\"commit\":{}}}\n",
                       jsonText(utf8(clip)), json4(fps), w, h, realtime ? 1 : 0, jsonText(packName), json4(settings.beauty.swapMatch),
                       jsonText(sourceCommit()));

    // ffmpeg -> fixed-size RGBA frames on a binary pipe (one frame in memory).
    std::wstring cmd = L"ffmpeg -v error -nostdin";
    if (start >= 0.0) cmd += std::format(L" -ss {:.3f}", start);
    cmd += L" -i \"" + clip + L"\"";
    if (duration > 0.0) cmd += std::format(L" -t {:.3f}", duration);
    cmd += std::format(L" -vf fps={},scale={}:{}:flags=bicubic -f rawvideo -pix_fmt rgba -", fps, w, h);
    std::printf("swap-footage: %s\n", utf8(cmd).c_str());
    FILE* pipe = _wpopen(cmd.c_str(), L"rb");
    check(pipe != nullptr, "swap-footage: ffmpeg starts");
    if (!pipe) return finish(*gpu, "swap-footage");
    _setmode(_fileno(pipe), _O_BINARY);
    AVFrame* frame = av_frame_alloc();
    if (frame) {
        frame->format = AV_PIX_FMT_RGBA; frame->width = int(w); frame->height = int(h);
        frame->color_range = AVCOL_RANGE_JPEG; frame->color_trc = AVCOL_TRC_IEC61966_2_1; frame->colorspace = AVCOL_SPC_RGB;
        if (av_frame_get_buffer(frame, 32) < 0) av_frame_free(&frame);
    }
    const auto readFrame = [&] {
        for (unsigned y = 0; y < h; ++y)
            if (std::fread(frame->data[0] + size_t(y) * frame->linesize[0], 1, size_t(w) * 4, pipe) != size_t(w) * 4) return false;
        return true;
    };

    const double frameMs = 1000.0 / fps;
    uint64_t frames = 0, withTrack = 0, locked = 0, swapped = 0, acquisitions = 0, late = 0;
    std::set<uint32_t> lockedIds;
    uint32_t prevLocked = 0;
    const bool allocated = frame != nullptr;
    bool ok = allocated, warm = true;
    double warmupMs = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    auto paceStart = t0;
    sink::RgbaImage shot;
    while (ok && readFrame()) {
        const uint64_t f = frames;
        if (realtime && f > 0) {
            const auto due = paceStart + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double, std::milli>(double(f - 1) * frameMs));
            if (std::chrono::steady_clock::now() > due + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double, std::milli>(frameMs))) ++late;
            std::this_thread::sleep_until(due);
        }
        const double pts = double(f) * frameMs;
        pipeline::EnhanceGraph::FrameOutputs outputs;
        ok = gpu->graph->process(frame, pts, f == 0, outputs, f + 1);
        // Unpaced: each frame completes before the next (tracker results one frame later, deterministic).
        if (ok && !realtime) ok = gpu->ring.waitIdle();
        if (!ok) { check(false, std::format("swap-footage: frame {} processed", f)); break; }
        ++frames;
        if (f == 0) {
            // The network loads on a worker from the first frame: wait for it once.
            const auto w0 = std::chrono::steady_clock::now();
            while (gpu->graph->beautySwapLoading() && std::chrono::steady_clock::now() - w0 < std::chrono::seconds(90)) Sleep(20);
            warm = !gpu->graph->beautySwapLoading();
            warmupMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
            std::printf("swap-footage: engine %s after %.0f ms\n", warm ? "loaded" : "still loading", warmupMs);
            paceStart = std::chrono::steady_clock::now();
        }
        const auto d = gpu->graph->swapDebug();
        std::string line = std::format("{{\"f\":{},\"pts\":{},\"tracks\":[", f, json4(pts));
        for (size_t k = 0; k < d.tracks.size(); ++k) {
            const auto& t = d.tracks[k];
            line += std::format("{}{{\"id\":{},\"cx\":{},\"cy\":{},\"hw\":{},\"hh\":{},\"score\":{},\"presence\":{},\"yaw\":{},\"pitch\":{},\"mesh\":{},\"meshScore\":{},\"identity\":{},\"e\":{}",
                                k ? "," : "", t.id, json4(t.cx), json4(t.cy), json4(t.hw), json4(t.hh), json4(t.score), json4(t.presence), json4(t.yaw),
                                json4(t.pitch), t.mesh ? 1 : 0, json4(t.meshScore), t.identityKnown ? json4(t.identity) : std::string("null"),
                                json4(t.evidence));
            if (t.looked) line += std::format(",\"look\":[{},{}]", json4(t.lookInner), json4(t.lookOuter));
            if (t.fromId) line += std::format(",\"from\":{}", t.fromId);
            line += "}";
        }
        line += std::format("],\"locked\":{},\"lockedIdentity\":{},\"engineLocked\":{},\"aligned\":{},\"faceReady\":{},\"netRuns\":{},\"idRuns\":{},\"visibility\":{}",
                            d.lockedId, json4(d.lockedIdentity), d.engineLockedId, d.aligned ? "true" : "false", d.faceReady ? "true" : "false",
                            d.networkRuns, d.identityRuns, json4(d.visibility));
        // The GPU's own swap state, for the frame it belongs to (process() got f + 1 as the frame id).
        if (d.gpuKnown && d.gpuFrameId > 0) {
            line += std::format(",\"gpu\":{{\"f\":{},\"valid\":{},\"fade\":{},\"sf\":{},\"ym\":{},\"ms\":{}", d.gpuFrameId - 1, d.gpuValid ? 1 : 0, json4(d.gpuFade),
                                json4(d.gpuSideFade), json4(d.gpuYaw), json4(d.gpuMeshScore));
            line += std::format(",\"bx\":[{},{},{},{}]", json4(d.gpuBox[0]), json4(d.gpuBox[1]), json4(d.gpuBox[2]), json4(d.gpuBox[3]));
            if (std::isfinite(d.gpuEyeRatio)) {
                line += ",\"mp\":[";
                for (size_t i = 0; i < 10; ++i) line += std::format("{}{:.1f}", i ? "," : "", d.gpuPoints[i]);
                line += "],\"dp\":[";
                for (size_t i = 0; i < 10; ++i) line += std::format("{}{:.1f}", i ? "," : "", d.gpuDetectorPoints[i]);
                line += "]";
            }
            if (std::isfinite(d.gpuEyeRatio))
                line += std::format(",\"er\":{},\"em\":{},\"ds\":{}", json4(d.gpuEyeRatio), json4(std::isfinite(d.gpuEyeMouth) ? d.gpuEyeMouth : 0.0f),
                                    json4(d.gpuDetectorScore));
            line += "}";
        }
        line += std::format(",\"target\":{{\"state\":{},\"e\":{},\"score\":{},\"best\":{},\"recheck\":{}}},\"snapAge\":{},\"obs\":[", d.targetState,
                            json4(d.targetEvidence), json4(d.targetScore), json4(d.targetBest), d.recheck ? 1 : 0, d.snapAge);
        for (size_t k = 0; k < d.observations.size(); ++k) {
            const auto& o = d.observations[k];
            line += std::format("{}{{\"id\":{},\"sp\":{},\"sn\":{},\"norm\":{},\"sharp\":{},\"eye\":{},\"px\":{},\"v\":{},\"pts\":\"{}\"}}",
                                k ? "," : "", o.id, json4(o.positive), json4(o.negative), json4(o.norm), json4(o.sharpness), json4(o.eyeRatio),
                                json4(o.facePx), o.verdict, o.meshPoints ? "mesh" : "det");
        }
        line += "]}\n";
        out << line;
        if (frames % 30 == 0) out.flush();
        withTrack += !d.tracks.empty();
        locked += d.lockedId != 0;
        swapped += d.lockedId != 0 && d.aligned && d.faceReady;
        if (d.lockedId) lockedIds.insert(d.lockedId);
        acquisitions += prevLocked == 0 && d.lockedId != 0;
        prevLocked = d.lockedId;
        if (dumpListed(f)) {
            auto* texture = gpu->graph->videoFrameResource(outputs.videoSlot);
            const bool read = texture && (texture->GetDesc().Format == DXGI_FORMAT_R8G8B8A8_UNORM ? sink::readRgba8(gpu->ctx, gpu->ring, texture, shot)
                                                                                                    : gpu->readHalf(texture, shot));
            to8bit(shot);
            const auto path = frameDir / std::format("f{}.jpg", f);
            fs::remove(path, ec);
            if (!read || shot.pixels.size() != size_t(shot.width) * shot.height * 4) std::printf("WARN swap-footage: frame %llu not read back\n", static_cast<unsigned long long>(f));
            else if (!sink::saveImage(path.wstring(), shot, true, sink::ImageAlpha::Opaque)) std::printf("WARN could not save %s\n", path.string().c_str());
        } else if (dumpEvery > 0 && f % uint64_t(dumpEvery) == 0) {
            auto* texture = gpu->graph->videoFrameResource(outputs.videoSlot);
            const bool read = texture && (texture->GetDesc().Format == DXGI_FORMAT_R8G8B8A8_UNORM ? sink::readRgba8(gpu->ctx, gpu->ring, texture, shot)
                                                                                                    : gpu->readHalf(texture, shot));
            to8bit(shot);
            if (read && shot.pixels.size() == size_t(shot.width) * shot.height * 4) {
                sink::RgbaImage half;
                half.width = shot.width / 2; half.height = shot.height / 2; half.pixels.resize(size_t(half.width) * half.height * 4);
                for (unsigned y = 0; y < half.height; ++y)
                    for (unsigned x = 0; x < half.width; ++x)
                        for (int c = 0; c < 4; ++c) {
                            const auto at = [&](unsigned xx, unsigned yy) { return unsigned(shot.pixels[(size_t(yy) * shot.width + xx) * 4 + c]); };
                            half.pixels[(size_t(y) * half.width + x) * 4 + c] = uint8_t((at(2 * x, 2 * y) + at(2 * x + 1, 2 * y) + at(2 * x, 2 * y + 1) + at(2 * x + 1, 2 * y + 1) + 2) / 4);
                        }
                const auto path = frameDir / std::format("f{}.jpg", f);
                fs::remove(path, ec);
                if (!sink::saveImage(path.wstring(), half, true, sink::ImageAlpha::Opaque)) std::printf("WARN could not save %s\n", path.string().c_str());
            } else std::printf("WARN swap-footage: frame %llu not read back\n", static_cast<unsigned long long>(f));
        }
    }
    const double wallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    av_frame_free(&frame);
    const int ffmpegExit = _pclose(pipe);
    out.flush();
    const bool written = bool(out);
    out.close();
    if (gpu->up) gpu->ring.waitIdle();
    const double runMs = std::max(1.0, wallMs - warmupMs);
    std::printf("METRIC case=swap-footage frames=%llu withTrack=%llu locked=%llu lockedSwapped=%llu distinctLocked=%zu acquisitions=%llu "
                "wallMs=%.0f warmupMs=%.0f fps=%.2f realtime=%d late=%llu ffmpegExit=%d match=%.4f engine=\"%s\" out=%s\n",
                static_cast<unsigned long long>(frames), static_cast<unsigned long long>(withTrack), static_cast<unsigned long long>(locked),
                static_cast<unsigned long long>(swapped), lockedIds.size(), static_cast<unsigned long long>(acquisitions), wallMs, warmupMs,
                double(frames) / (runMs / 1000.0), realtime ? 1 : 0, static_cast<unsigned long long>(late), ffmpegExit, settings.beauty.swapMatch,
                gpu->graph->beautySwapEngine().c_str(), outPath.string().c_str());
    check(allocated, "swap-footage: frame buffer allocated");
    check(frames > 0, std::format("swap-footage: ffmpeg decoded frames (exit code {})", ffmpegExit));
    check(ok && warm, "swap-footage: every frame ran through the pipeline with the engine loaded");
    check(written, "swap-footage: JSONL written");
    return finish(*gpu, "swap-footage");
}

// ---- Native face builder -------------------------------------------------------
// The in-process builder (FaceBuilder.h) on the private test pictures:
//   donor/single/  one photo of the replacement face: the pack built from it
//                  must carry the same identity as the enroll.py test pack
//                  (face-swap/lucia-default, cosine >= 0.98)
//   donor/set/     more photos of that face (plus a picture of someone else,
//                  a blurred copy, a tiny copy and a blank picture: each must
//                  get its own result)
//   looks/         target stills: a target profile, each positive reported
//                  against the nearest positive of bench/profile.vprof
// Output stays in the case's output folder (VEYRA_FACE_BUILDER_OUT overrides).
beauty::FaceBuilderPhoto builderPhoto(const sink::RgbaImage& image, const std::string& name) {
    beauty::FaceBuilderPhoto p;
    p.name = name;
    if (image.pixels.size() == size_t(image.width) * image.height * 4) { p.width = image.width; p.height = image.height; p.rgba = image.pixels; }
    return p;
}
std::vector<std::pair<fs::path, beauty::FaceBuilderPhoto>> builderPhotos(const fs::path& dir) {
    std::vector<fs::path> files;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec))
        if (it->is_regular_file()) files.push_back(it->path());
    std::sort(files.begin(), files.end());
    std::vector<std::pair<fs::path, beauty::FaceBuilderPhoto>> out;
    for (const auto& f : files) {
        sink::RgbaImage image;
        sink::loadImage(f.wstring(), image);
        out.emplace_back(f, builderPhoto(image, f.filename().string()));
    }
    return out;
}
// Three box passes of radius r: close to a Gaussian of sigma ~ r.
sink::RgbaImage boxBlurred(sink::RgbaImage image, int r) {
    std::vector<uint8_t> tmp(image.pixels.size());
    const int w = int(image.width), h = int(image.height);
    for (int pass = 0; pass < 6; ++pass) {
        const bool horizontal = pass % 2 == 0;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                for (int c = 0; c < 3; ++c) {
                    int sum = 0;
                    for (int k = -r; k <= r; ++k) {
                        const int xx = horizontal ? std::clamp(x + k, 0, w - 1) : x, yy = horizontal ? y : std::clamp(y + k, 0, h - 1);
                        sum += image.pixels[(size_t(yy) * w + xx) * 4 + c];
                    }
                    tmp[(size_t(y) * w + x) * 4 + c] = uint8_t(sum / (2 * r + 1));
                }
        for (size_t i = 0; i < tmp.size(); i += 4) { tmp[i + 3] = 255; }
        std::swap(image.pixels, tmp);
    }
    return image;
}
void printBuild(const char* what, const beauty::FaceBuildResult& r) {
    for (const auto& p : r.photos)
        std::printf("METRIC case=face-builder build=%s photo=%s result=\"%s\" facePx=%.0f sharpness=%.3f eyeRatio=%.3f yaw=%+.3f pitch=%+.3f norm=%.2f cluster=%.3f mesh=%d stored=%d\n",
                    what, p.name.c_str(), beauty::facePhotoResultName(p.result), p.facePx, p.sharpness, p.eyeRatio, p.yaw, p.pitch, p.norm,
                    p.clusterCosine, p.mesh ? 1 : 0, p.stored ? 1 : 0);
    std::printf("METRIC case=face-builder build=%s ok=%d accepted=%zu stored=%zu error=\"%s\"\n", what, r.ok ? 1 : 0, r.accepted, r.stored, r.error.c_str());
}
const beauty::FacePhotoReport* reportFor(const beauty::FaceBuildResult& r, const std::string& name) {
    for (const auto& p : r.photos)
        if (p.name == name) return &p;
    return nullptr;
}

int faceBuilderCase() {
    const fs::path root = swapTestDir();
    if (root.empty() || !fs::is_directory(root / "donor")) {
        std::printf("SKIP face-builder: VEYRA_SWAP_TEST_DIR (donor/, looks/, face-swap/, bench/) not set\n");
        return 0;
    }
    auto gpu = std::make_unique<Gpu>();
    // The builder records on its own queue of the harness device, so the
    // debug layer (VEYRA_BEAUTY_GPU_DEBUG) sees its work too.
    if (!gpu->start(engine::EnhancementSettings{}, 64, 64, false)) { check(false, "face-builder: device"); return finish(*gpu, "face-builder"); }
    const fs::path out = wideEnv(L"VEYRA_FACE_BUILDER_OUT").empty() ? gOut / "face-builder" : fs::path(wideEnv(L"VEYRA_FACE_BUILDER_OUT"));
    std::error_code ec;
    fs::create_directories(out, ec);
    beauty::FaceBuilderOptions options;
    options.device = gpu->ctx.device();
    options.replace = true;
    size_t progressCalls = 0;
    options.progress = [&](size_t, size_t, const beauty::FacePhotoReport&) { ++progressCalls; };

    // 1. One photo: the identity of the enroll.py pack. That photo's face box
    // is about 92 x 118 px, just over the face-size check.
    const auto single = builderPhotos(root / "donor" / "single");
    check(single.size() == 1 && !single[0].second.rgba.empty(), "face-builder: one donor photo");
    std::vector<beauty::FaceBuilderPhoto> photos;
    for (const auto& [path, photo] : single) photos.push_back(photo);
    const auto t0 = std::chrono::steady_clock::now();
    const auto one = beauty::buildFaceSwapFacePack(photos, out / "single" / "lucia-default", options);
    const double oneMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printBuild("single", one);
    std::printf("METRIC case=face-builder build=single ms=%.0f progressCalls=%zu\n", oneMs, progressCalls);
    check(one.ok && one.stored >= 1, "face-builder: single-photo pack built");
    check(progressCalls == photos.size(), "face-builder: progress after every photo");
    beauty::FaceSwapPack native, enrolled;
    std::string error;
    const bool nativeLoads = beauty::loadFaceSwapPack(out / "single" / "lucia-default", native, error);
    check(nativeLoads, "face-builder: the built pack loads (" + error + ")");
    if (nativeLoads) {
        size_t withMesh = 0;
        for (const auto& e : native.entries) withMesh += e.points.size() == 468;
        std::string magic;
        unsigned version = 0;
        std::ifstream manifest(out / "single" / "lucia-default" / "pack.txt");
        manifest >> magic >> version;
        std::printf("METRIC case=face-builder pack=single version=%u entries=%zu meshEntries=%zu model=\"%s\" defaultMatch=%.4f\n", version,
                    native.entries.size(), withMesh, native.model.c_str(), native.defaultMatch);
        check(version == 8 && !native.entries.empty() && native.entries[0].hasSourceFfhq && native.entries[0].hasSourceEmbedding &&
              native.entries[0].targetRgba.empty() && !native.entries[0].hasEmbedding,
              "face-builder: v8 entries (source crop, FFHQ crop, source embedding, no target data)");
    }
    const bool enrolledLoads = beauty::loadFaceSwapPack(root / "face-swap" / "lucia-default", enrolled, error);
    check(enrolledLoads && !enrolled.entries.empty() && enrolled.entries[0].hasSourceEmbedding, "face-builder: enroll.py pack loads");
    if (one.ok && enrolledLoads && !enrolled.entries.empty()) {
        const float cosine = beauty::faceSwapCosine(one.identity, enrolled.entries[0].sourceEmbedding);
        std::printf("METRIC case=face-builder sourceEmbeddingCosine=%.6f (native vs enroll.py)\n", cosine);
        check(cosine >= 0.98f, std::format("face-builder: source embedding matches enroll.py (cosine {:.4f} >= 0.98)", cosine));
        if (nativeLoads && !native.entries.empty() && native.entries[0].hasLandmarks && enrolled.entries[0].hasLandmarks) {
            float worst = 0.0f;
            for (size_t k = 0; k < 10; ++k) worst = std::max(worst, std::fabs(native.entries[0].sourceLandmarks[k] - enrolled.entries[0].sourceLandmarks[k]));
            std::printf("METRIC case=face-builder landmarkUvMaxDiff=%.6f (native vs enroll.py, first entry)\n", worst);
        }
        // The FFHQ crop has no colour match in either tool: compare it directly.
        if (nativeLoads && !native.entries.empty() && native.entries[0].sourceFfhqRgba.size() == enrolled.entries[0].sourceFfhqRgba.size()) {
            const auto& a = native.entries[0].sourceFfhqRgba;
            const auto& b = enrolled.entries[0].sourceFfhqRgba;
            double sum = 0.0;
            int worst = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                if (i % 4 == 3) continue;
                const int d = std::abs(int(a[i]) - int(b[i]));
                sum += d;
                worst = std::max(worst, d);
            }
            std::printf("METRIC case=face-builder ffhqCropMeanAbs=%.3f ffhqCropMax=%d (8-bit, native vs enroll.py)\n", sum / double(a.size() / 4 * 3), worst);
        }
    }
    // An existing pack is kept unless replacing is asked for.
    options.replace = false;
    const auto again = beauty::buildFaceSwapFacePack(photos, out / "single" / "lucia-default", options);
    check(!again.ok && again.error.find("already exists") != std::string::npos && fs::exists(out / "single" / "lucia-default" / "pack.txt"),
          "face-builder: an existing pack stays without replace");
    options.replace = true;
    // Cancelled before the first photo: nothing written.
    std::atomic<bool> cancel{true};
    options.cancel = &cancel;
    const auto cancelled = beauty::buildFaceSwapFacePack(photos, out / "cancelled" / "face", options);
    check(cancelled.cancelled && !cancelled.ok && !fs::exists(out / "cancelled" / "face"), "face-builder: cancel stops the build");
    options.cancel = nullptr;
    // The targets folder is never a face, and only a face folder is replaced
    // (replace is on): both stay as they were.
    {
        fs::create_directories(out / "guard" / "targets", ec);
        fs::create_directories(out / "guard" / "notes", ec);
        { std::ofstream(out / "guard" / "targets" / "kept.vprof") << "x"; std::ofstream(out / "guard" / "notes" / "kept.txt") << "x"; }
        const auto reserved = beauty::buildFaceSwapFacePack(photos, out / "guard" / "targets", options);
        const auto mixedCase = beauty::buildFaceSwapFacePack(photos, out / "guard" / "Targets", options);
        const auto notFace = beauty::buildFaceSwapFacePack(photos, out / "guard" / "notes", options);
        check(!reserved.ok && !mixedCase.ok && fs::exists(out / "guard" / "targets" / "kept.vprof"), "face-builder: the name 'targets' is refused, its folder stays");
        check(!notFace.ok && fs::exists(out / "guard" / "notes" / "kept.txt"), "face-builder: a folder that is not a face is not replaced");
    }
    // A photo handed over as a loader is decoded when its turn comes and gives
    // the same face; the write count moves with every face written.
    {
        std::vector<beauty::FaceBuilderPhoto> lazy;
        size_t loads = 0;
        for (const auto& p : photos) {
            beauty::FaceBuilderPhoto l;
            l.name = p.name;
            l.load = [&loads, &p](beauty::FaceBuilderPhoto& o) { ++loads; o.width = p.width; o.height = p.height; o.rgba = p.rgba; };
            lazy.push_back(std::move(l));
        }
        const uint64_t before = beauty::faceSwapContentGeneration();
        const auto viaLoader = beauty::buildFaceSwapFacePack(lazy, out / "lazy" / "face", options);
        check(viaLoader.ok && loads == photos.size() && one.ok && beauty::faceSwapCosine(viaLoader.identity, one.identity) > 0.9999f,
              "face-builder: a photo given as a loader builds the same face");
        check(beauty::faceSwapContentGeneration() == before + 1, "face-builder: a written face moves the content generation");
    }

    // 2. The set: every donor photo, someone else, and photos that must be refused.
    photos.clear();
    std::vector<std::string> donorNames;
    for (const auto& [path, photo] : builderPhotos(root / "donor" / "set")) {
        auto p = photo;
        p.name = "set-" + p.name;
        donorNames.push_back(p.name);
        photos.push_back(std::move(p));
    }
    for (const auto& [path, photo] : single) { auto p = photo; p.name = "single-" + p.name; donorNames.push_back(p.name); photos.push_back(std::move(p)); }
    // The blurred and the tiny copy come from the donor photo with the largest
    // face (009, about 282 px wide), so only the blur / the size can refuse them.
    sink::RgbaImage largest;
    sink::loadImage((root / "donor" / "set" / "009.jpg").wstring(), largest);
    const bool haveLargest = largest.width > 0;
    if (haveLargest) {
        photos.push_back(builderPhoto(boxBlurred(largest, std::max(2, int(std::max(largest.width, largest.height) / 120))), "blurred"));
        photos.push_back(builderPhoto(resized(largest, std::max(32u, largest.width / 8), std::max(32u, largest.height / 8)), "tiny"));
    }
    sink::RgbaImage blank;
    blank.width = 640; blank.height = 480; blank.pixels.assign(size_t(640) * 480 * 4, 128);
    photos.push_back(builderPhoto(blank, "blank"));
    sink::RgbaImage other;
    sink::loadImage((root / "lucia" / "images.jpg").wstring(), other);
    photos.push_back(builderPhoto(other, "other-person"));
    beauty::FaceBuilderPhoto broken;
    broken.name = "broken";
    broken.width = 10; broken.height = 10;
    photos.push_back(broken);
    const auto set = beauty::buildFaceSwapFacePack(photos, out / "set" / "lucia-default", options);
    printBuild("set", set);
    check(set.ok && set.photos.size() == photos.size(), "face-builder: set pack built, a result for every photo");
    size_t donorsAccepted = 0;
    for (const auto& name : donorNames)
        if (const auto* r = reportFor(set, name); r && r->result == beauty::FacePhotoResult::Accepted) ++donorsAccepted;
    std::printf("METRIC case=face-builder build=set donorAccepted=%zu/%zu\n", donorsAccepted, donorNames.size());
    check(donorsAccepted >= 1, "face-builder: donor photos accepted");
    // The single photo is also in the set: the same picture twice is one entry.
    if (!single.empty() && set.ok) {
        const auto* a = reportFor(set, "set-" + single[0].second.name);
        const auto* b = reportFor(set, "single-" + single[0].second.name);
        check(a && b && a->result == beauty::FacePhotoResult::Accepted && b->result == beauty::FacePhotoResult::Accepted && a->stored != b->stored,
              "face-builder: the same picture given twice is stored once");
    }
    const auto resultIs = [&](const std::string& name, beauty::FacePhotoResult want) {
        const auto* r = reportFor(set, name);
        check(r && r->result == want, std::format("face-builder: {} -> {} (got {})", name, beauty::facePhotoResultName(want),
                                                  r ? beauty::facePhotoResultName(r->result) : "missing"));
    };
    if (haveLargest) { resultIs("blurred", beauty::FacePhotoResult::TooBlurred); resultIs("tiny", beauty::FacePhotoResult::FaceTooSmall); }
    if (!single.empty()) resultIs("single-" + single[0].second.name, beauty::FacePhotoResult::Accepted);
    resultIs("blank", beauty::FacePhotoResult::NoFace);
    resultIs("broken", beauty::FacePhotoResult::Unreadable);
    if (other.width) resultIs("other-person", beauty::FacePhotoResult::OtherPerson);
    if (set.ok && one.ok)
        std::printf("METRIC case=face-builder setVsSingleIdentityCosine=%.4f\n", beauty::faceSwapCosine(set.identity, one.identity));

    // 3. Target profile from the looks stills.
    photos.clear();
    for (const auto& [path, photo] : builderPhotos(root / "looks")) photos.push_back(photo);
    check(!photos.empty(), "face-builder: target stills (looks/)");
    const fs::path profilePath = out / "targets" / "looks.vprof";
    const auto target = beauty::buildFaceSwapTargetProfile(photos, profilePath, options);
    printBuild("target", target);
    check(target.ok && target.stored >= 1, "face-builder: target profile built");
    beauty::FaceSwapProfile built, bench;
    const bool builtLoads = beauty::loadFaceSwapProfile(profilePath, built, error);
    const bool benchLoads = beauty::loadFaceSwapProfile(root / "bench" / "profile.vprof", bench, error);
    check(builtLoads && built.negative.empty() && built.positive.size() == target.stored && built.positive.size() <= 64, "face-builder: profile loads (positives only)");
    check(benchLoads, "face-builder: bench profile loads");
    if (builtLoads && benchLoads) {
        const beauty::FaceSwapProfile defaults;
        check(built.strong == defaults.strong && built.accept == defaults.accept && built.reject == defaults.reject, "face-builder: default thresholds");
        float lowest = 2.0f;
        for (const auto& p : target.photos) {
            if (!(p.norm > 0.0f)) continue;
            float bestPos = -2.0f, bestNeg = -2.0f;
            for (const auto& b : bench.positive) bestPos = std::max(bestPos, beauty::faceSwapCosine(p.embedding, b));
            for (const auto& b : bench.negative) bestNeg = std::max(bestNeg, beauty::faceSwapCosine(p.embedding, b));
            if (p.stored) lowest = std::min(lowest, bestPos);
            // Refused stills too: how good their embedding would have been.
            std::printf("METRIC case=face-builder %s=%s result=\"%s\" nearestBenchPositive=%.4f nearestBenchNegative=%.4f\n", p.stored ? "positive" : "refused",
                        p.name.c_str(), beauty::facePhotoResultName(p.result), bestPos, bestNeg);
        }
        std::printf("METRIC case=face-builder positives=%zu lowestNearestBenchPositive=%.4f\n", built.positive.size(), lowest);
    }
    return finish(*gpu, "face-builder");
}

struct Case { std::string name; std::function<int()> run; };
std::vector<Case> cases() {
    std::vector<Case> c;
    c.push_back({"off-identity", [] { return offIdentityCase(); }});
    c.push_back({"restore-grade", [] { return restoreCase("restore-grade", 1.0f); }});
    c.push_back({"restore-half", [] { return restoreCase("restore-half", 0.5f); }});
    c.push_back({"smooth-lena", [] { return smoothCase("smooth-lena", "lena", strongNode()); }});
    c.push_back({"smooth-astronaut", [] { return smoothCase("smooth-astronaut", "astronaut", strongNode()); }});
    c.push_back({"smooth-messi", [] { return smoothCase("smooth-messi", "messi5", strongNode()); }});
    c.push_back({"smooth-game-night", [] { return smoothCase("smooth-game-night", "gta-f040", strongNode()); }});
    c.push_back({"two-nodes", [] { return twoNodeCase(); }});
    c.push_back({"hdr", [] { return hdrCase(); }});
    c.push_back({"tracking", [] { return trackingCase(); }});
    c.push_back({"tracking-motion", [] { return trackingMotionCase(); }});
    c.push_back({"mesh-landmarks", [] { return meshLandmarksCase(); }});
    c.push_back({"mesh-contour", [] { return meshContourCase(); }});
    c.push_back({"mesh-features", [] { return meshFeaturesCase(); }});
    c.push_back({"no-model", [] { return noModelCase(); }});
    c.push_back({"swap", [] { return swapCase(); }});
    c.push_back({"swap-hot", [] { return swapHotCase(); }});
    c.push_back({"swap-motion", [] { return swapMotionCase(); }});
    c.push_back({"swap-bench", [] { return swapBenchCase(); }});
    c.push_back({"swap-dump", [] { return swapDumpCase(); }});
    c.push_back({"swap-occlusion", [] { return swapOcclusionCase(); }});
    c.push_back({"swap-looks", [] { return swapLooksCase(); }});
    c.push_back({"swap-shape", [] { return swapShapeCase(); }});
    c.push_back({"tracking-enter", [] { return trackingEnterCase(); }});
    c.push_back({"swap-ab", [] { return swapAbCase(); }});
    c.push_back({"swap-ghost", [] { return swapGhostCase(); }});
    c.push_back({"swap-footage", [] { return swapFootageCase(); }});
    c.push_back({"face-builder", [] { return faceBuilderCase(); }});
    c.push_back({"tune", [] { return tuneCase(); }});
    c.push_back({"timing-1080p", [] { return timingCase("timing-1080p", 1920, 1080); }});
    c.push_back({"timing-2160p", [] { return timingCase("timing-2160p", 3840, 2160); }});
    return c;
}
} // namespace

int wmain(int argc, wchar_t** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const auto all = cases();
    if (argc == 2 && std::wstring_view(argv[1]) == L"--list") {
        for (const auto& c : all) std::cout << c.name << '\n';
        return 0;
    }
    if (argc == 5 && std::wstring_view(argv[1]) == L"--case") {
        gRefs = argv[3]; gOut = argv[4];
        std::error_code ec; fs::create_directories(gOut, ec);
        if (FAILED(CoInitializeEx(nullptr, COINIT_MULTITHREADED))) return 2;   // WIC picture loading
        const std::wstring wanted = argv[2];
        for (const auto& c : all)
            if (std::wstring(c.name.begin(), c.name.end()) == wanted) {
                const int result = c.run();
                std::printf(result ? "beauty gpu: %s FAILED\n" : "beauty gpu: %s passed\n", c.name.c_str());
                return result;
            }
        std::cout << "unknown case" << std::endl;
        return 2;
    }
    std::cout << "usage: veyra_beauty_gpu_tests --list | --case <name> <reference-dir> <output-dir>" << std::endl;
    return 2;
}
