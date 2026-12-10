#include "veyra/beauty/FaceTracker.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>

#include "veyra/Log.h"
#include "veyra/RuntimePaths.h"

namespace veyra::beauty {
namespace {
constexpr const wchar_t* kModelNames[] = {L"face_detection_yunet_2023mar.onnx", L"face_detection_yunet_2026may.onnx"};
constexpr UINT kTrackConstants = 16;
constexpr UINT kDescriptorsPerSlot = 4;     // t0 (unused), u0 faces, u1 candidates, u2 keypoints
constexpr UINT kLookConstants = 16;
constexpr UINT kLookDescriptors = 5;        // t0 (unused), u0 faces, u1 detector input, u2 look state, u3 mesh state
constexpr UINT64 kFaceBytes = 64;
// Smallest face the look pass compares: inner square 12 px across at 640 px scale.
constexpr float kLookMinPx = 12.0f;

pipeline::ComPtr<ID3D12Resource> makeBuffer(ID3D12Device* device, UINT64 bytes, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS flags,
                                             D3D12_RESOURCE_STATES state)
{
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = heap;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = bytes; d.Height = 1; d.DepthOrArraySize = 1; d.MipLevels = 1;
    d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR; d.Flags = flags;
    pipeline::ComPtr<ID3D12Resource> r;
    if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&r)))) return nullptr;
    return r;
}
uint32_t bitsOf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
} // namespace

std::filesystem::path locateFaceModel()
{
    wchar_t exe[32768]{};
    const DWORD length = GetModuleFileNameW(nullptr, exe, DWORD(std::size(exe)));
    const auto exeDirectory = length && length < std::size(exe) ? std::filesystem::path(exe).parent_path() : std::filesystem::current_path();
    const auto root = runtime::applicationRoot();
    const std::filesystem::path folders[] = {root / "runtime" / "models", root / "runtime_local" / "models", exeDirectory / "models"};
    std::error_code ec;
    for (const auto& folder : folders)
        for (const auto* name : kModelNames)
            if (std::filesystem::is_regular_file(folder / name, ec)) return folder / name;
    return {};
}

bool FaceTracker::initialize(ID3D12Device* device, const std::filesystem::path& model, uint32_t ringSlots, std::string& error)
{
    shutdown();
    if (!device || !ringSlots || model.empty()) { error = model.empty() ? "face model file not found" : "invalid face tracker configuration"; return false; }
    YuNetConfig config;
    config.ringSlots = ringSlots;
    config.readback = false;              // the tracking pass consumes the candidates on the GPU
    config.scoreThreshold = keepThreshold_;
    if (!detector_.initialize(device, model, config, error)) { shutdown(); return false; }
    std::vector<uint8_t> cs;
    if (!pipeline::loadShaderBytes("BeautyTrack.dxil", cs) ||
        !track_.create(device, cs, ringSlots * kDescriptorsPerSlot, 1, 3, kTrackConstants)) {
        error = "face tracking pass creation failed"; shutdown(); return false;
    }
    faces_ = makeBuffer(device, kFaceEntries * kFaceBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COMMON);
    keypoints_ = makeBuffer(device, UINT64(kFaceEntries - 1) * kKeypointBytes, D3D12_HEAP_TYPE_DEFAULT,
                            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    shapes_ = makeBuffer(device, FaceMeshGpu::kShapeBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                         D3D12_RESOURCE_STATE_COMMON);
    if (!faces_ || !keypoints_ || !shapes_) { error = "face buffer allocation failed"; shutdown(); return false; }
    D3D12_DESCRIPTOR_HEAP_DESC sd{};
    sd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV; sd.NumDescriptors = 1; sd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
    if (FAILED(device->CreateDescriptorHeap(&sd, IID_PPV_ARGS(&staging_)))) { error = "face tracker descriptor heap failed"; shutdown(); return false; }
    // SRVs go through a non-visible heap (DescriptorStager's driver workaround); UAVs are written directly.
    D3D12_SHADER_RESOURCE_VIEW_DESC none{};
    none.Format = DXGI_FORMAT_R32_TYPELESS;
    none.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    none.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    none.Buffer.NumElements = 1;
    none.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    device->CreateShaderResourceView(nullptr, &none, staging_->GetCPUDescriptorHandleForHeapStart());
    const auto at = [&](UINT index) { auto h = track_.heap->GetCPUDescriptorHandleForHeapStart(); h.ptr += SIZE_T(index) * track_.increment; return h; };
    for (uint32_t s = 0; s < ringSlots; ++s) {
        device->CopyDescriptorsSimple(1, at(s * kDescriptorsPerSlot), staging_->GetCPUDescriptorHandleForHeapStart(),
                                      D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        D3D12_UNORDERED_ACCESS_VIEW_DESC faces{};
        faces.Format = DXGI_FORMAT_UNKNOWN;
        faces.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        faces.Buffer.NumElements = kFaceEntries;
        faces.Buffer.StructureByteStride = UINT(kFaceBytes);
        device->CreateUnorderedAccessView(faces_.Get(), nullptr, &faces, at(s * kDescriptorsPerSlot + 1));
        D3D12_UNORDERED_ACCESS_VIEW_DESC raw{};
        raw.Format = DXGI_FORMAT_R32_TYPELESS;
        raw.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        raw.Buffer.NumElements = UINT(detector_.candidateBufferBytes() / 4);
        raw.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        device->CreateUnorderedAccessView(detector_.candidateBuffer(s), nullptr, &raw, at(s * kDescriptorsPerSlot + 2));
        D3D12_UNORDERED_ACCESS_VIEW_DESC points{};
        points.Format = DXGI_FORMAT_UNKNOWN;
        points.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        points.Buffer.NumElements = kFaceEntries - 1;
        points.Buffer.StructureByteStride = kKeypointBytes;
        device->CreateUnorderedAccessView(keypoints_.Get(), nullptr, &points, at(s * kDescriptorsPerSlot + 3));
        readbacks_.push_back(makeBuffer(device, kFaceEntries * kFaceBytes + kLookDiagBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
                                        D3D12_RESOURCE_STATE_COPY_DEST));
        if (!readbacks_.back()) { error = "face status readback allocation failed"; shutdown(); return false; }
        shapeReadbacks_.push_back(makeBuffer(device, FaceMeshGpu::kShapeBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST));
        if (!shapeReadbacks_.back()) { error = "face outline readback allocation failed"; shutdown(); return false; }
        lmReadbacks_.push_back(makeBuffer(device, FaceMeshGpu::kMaxFaces * FaceMeshGpu::kLandmarks * 8, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST));
        if (!lmReadbacks_.back()) { error = "face landmark readback allocation failed"; shutdown(); return false; }
    }
    pending_.assign(ringSlots, false);
    shapePending_.assign(ringSlots, false);
    lmPending_.assign(ringSlots, false);
    lookPending_.assign(ringSlots, false);
    slotSeq_.assign(ringSlots, 0);
    slotEpoch_.assign(ringSlots, 0);
    slotFence_.assign(ringSlots, 0);
    slots_ = ringSlots;
    ready_ = true;
    // The face mesh is optional: without it every face keeps the oval from its box.
    std::string meshError;
    meshReady_ = mesh_.initialize(device, locateFaceMeshModel(), faces_.Get(), shapes_.Get(), ringSlots, meshError);
    shapesClear_ = makeBuffer(device, FaceMeshGpu::kShapeBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
    meshReady_ = meshReady_ && shapesClear_;
    if (!meshReady_) log::warn("beauty-mesh", "face mesh unavailable (" + meshError + "); faces keep the oval from their box");
    // Appearance continuity (swap only). Optional: without it a face swap relies
    // on its identity re-checks alone. Every view is static (one set): the faces,
    // the detector's input image, the look state and the mesh's smoothing state
    // (the look state stands in for it without a mesh; the pass then leaves it alone).
    std::vector<uint8_t> lookCs;
    lookState_ = makeBuffer(device, kLookBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    ID3D12Resource* detectorInput = detector_.inputBuffer();
    if (lookState_ && detectorInput && pipeline::loadShaderBytes("BeautyTrackLook.dxil", lookCs) &&
        look_.create(device, lookCs, kLookDescriptors, 1, 4, kLookConstants)) {
        const auto lookAt = [&](UINT index) { auto h = look_.heap->GetCPUDescriptorHandleForHeapStart(); h.ptr += SIZE_T(index) * look_.increment; return h; };
        device->CopyDescriptorsSimple(1, lookAt(0), staging_->GetCPUDescriptorHandleForHeapStart(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        D3D12_UNORDERED_ACCESS_VIEW_DESC faces{};
        faces.Format = DXGI_FORMAT_UNKNOWN;
        faces.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        faces.Buffer.NumElements = kFaceEntries;
        faces.Buffer.StructureByteStride = UINT(kFaceBytes);
        device->CreateUnorderedAccessView(faces_.Get(), nullptr, &faces, lookAt(1));
        const auto rawView = [&](ID3D12Resource* buffer, UINT index) {
            D3D12_UNORDERED_ACCESS_VIEW_DESC raw{};
            raw.Format = DXGI_FORMAT_R32_TYPELESS;
            raw.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            raw.Buffer.NumElements = UINT(buffer->GetDesc().Width / 4);
            raw.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
            device->CreateUnorderedAccessView(buffer, nullptr, &raw, lookAt(index));
        };
        rawView(detectorInput, 2);
        rawView(lookState_.Get(), 3);
        rawView(meshReady_ && mesh_.state() ? mesh_.state() : lookState_.Get(), 4);
        lookReady_ = true;
    } else {
        look_ = {};
        lookState_.Reset();
        log::warn("beauty-detect", "track appearance pass unavailable; a face swap relies on its identity re-checks alone");
    }
    log::info("beauty-detect", std::format("face tracker ready: {}; model {}; slots {}", detector_.modelDescription(),
                                           veyra::runtime::pathUtf8(model.filename()), ringSlots));
    return true;
}

void FaceTracker::shutdown()
{
    mesh_.shutdown();
    shapes_.Reset();
    shapesClear_.Reset();
    meshReady_ = meshCleared_ = false;
    detector_.shutdown();
    track_ = {};
    look_ = {};
    staging_.Reset();
    faces_.Reset();
    keypoints_.Reset();
    lookState_.Reset();
    lookReady_ = lookPrimed_ = false;
    lookWidth_ = lookHeight_ = 0;
    readbacks_.clear();
    shapeReadbacks_.clear();
    lmReadbacks_.clear();
    pending_.clear();
    shapePending_.clear();
    lmPending_.clear();
    lookPending_.clear();
    slotSeq_.clear();
    slotEpoch_.clear();
    slotFence_.clear();
    recordSeq_ = epoch_ = snapSeq_ = snapEpoch_ = 0;
    polled_ = false;
    tracks_.clear();
    stateTracks_.clear();
    shapesSnapshot_.clear();
    landmarksSnapshot_.clear();
    swapReadback_ = false;
    slots_ = 0;
    ready_ = haveFrame_ = detectedNow_ = false;
    lastFrameId_ = detections_ = 0;
    lastPts_ = 0.0;
    faceCount_ = candidates_ = 0;
}

void FaceTracker::configure(const engine::BeautyDetection& detection, float minConfidence)
{
    detection_ = detection;
    threshold_ = std::clamp(minConfidence, 0.3f, 0.95f);
    // Hysteresis: a tracked face may dip a little below the score that starts one.
    keepThreshold_ = std::max(0.3f, threshold_ - 0.15f);
    detector_.setScoreThreshold(keepThreshold_);
}

bool FaceTracker::record(ID3D12GraphicsCommandList* list, pipeline::StateTracker& tracker, const Frame& f)
{
    detectedNow_ = false;
    if (!ready_ || !list || f.slot >= slots_ || !f.source || !f.width || !f.height) return false;
    // A repeated frame (paused tuning, a redraw) keeps its faces: no detection, no time.
    const bool sameFrame = haveFrame_ && !f.reset && f.frameId == lastFrameId_;
    double dt = 0.0;
    if (haveFrame_ && !f.reset && !sameFrame) dt = std::clamp(f.ptsMs - lastPts_, 0.0, 250.0);
    // Every new frame is detected (about 0.3 ms at the balanced size on an RTX 5070):
    // the faces are this frame's, so the region never trails the picture.
    const bool detect = !sameFrame;
    // The swap's recognizer crops are aligned on the detector's five points: at
    // 640 px they are as good as a much heavier detector's, at 512 or 320 too
    // coarse for small faces. Without a swap the quality setting decides.
    const uint32_t longSide = f.swapDetail ? 640u : detection_.inputLongSide();
    const double scale = double(longSide) / double(std::max(f.width, f.height));
    const uint32_t width = std::clamp(uint32_t(std::lround(f.width * scale)), 32u, 640u);
    const uint32_t height = std::clamp(uint32_t(std::lround(f.height * scale)), 32u, 640u);
    if (detect) {
        YuNetGpu::Source source;
        source.texture = f.source; source.width = f.width; source.height = f.height; source.hdr = f.hdr;
        if (!detector_.record(list, f.slot, source, width, height)) return false;
        ++detections_;
        detectedNow_ = true;
    }
    uint32_t c[kTrackConstants]{};
    c[0] = width; c[1] = height; c[2] = detector_.candidateCapacity();
    c[3] = (detect ? 1u : 0u) | (f.reset ? 2u : 0u) | (f.still ? 4u : 0u);
    c[4] = bitsOf(float(dt));
    // One Euro smoothing (shaders/BeautyTrack.hlsl): the stability sets the cutoff of a
    // face at rest (3 -> 0.3 Hz) and how fast it rises with speed (20 -> 6 Hz per face
    // width per second); tuned in docs/BEAUTY_IMPLEMENTATION_PLAN_2026-10-17.md.
    const float stability = std::clamp(detection_.stability, 0.0f, 1.0f);
    c[5] = bitsOf(3.0f + (0.3f - 3.0f) * stability);
    c[6] = bitsOf(0.3f);
    c[7] = bitsOf(120.0f);      // a missed face keeps moving this long
    c[8] = bitsOf(120.0f);      // then fades out over this long
    c[9] = detection_.maxFaces;
    c[10] = bitsOf(keepThreshold_);
    c[11] = bitsOf(20.0f + (6.0f - 20.0f) * stability);
    c[12] = bitsOf(4.0f);       // speed estimate cutoff, Hz
    c[13] = bitsOf(80.0f);      // a new face fades in over this long
    c[14] = bitsOf(threshold_);
    tracker.transition(list, faces_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    tracker.transition(list, keypoints_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    const auto gpu = [&](UINT index) { return track_.heap->GetGPUDescriptorHandleForHeapStart().ptr + UINT64(index) * track_.increment; };
    track_.bind(list, reinterpret_cast<const float*>(c), gpu(f.slot * kDescriptorsPerSlot), gpu(f.slot * kDescriptorsPerSlot + 1));
    list->Dispatch(1, 1, 1);
    tracker.uavBarrier(list, faces_.Get());
    tracker.uavBarrier(list, keypoints_.Get());
    // Appearance continuity on every new frame while the swap wants it; a new
    // frame without it leaves the look state behind (the next run starts over).
    const bool look = detect && f.lookGuard && lookReady_;
    if (look) recordLook(list, tracker, f, width, height);
    else if (detect) lookPrimed_ = false;
    tracker.transition(list, keypoints_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    tracker.transition(list, faces_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->CopyBufferRegion(readbacks_[f.slot].Get(), 0, faces_.Get(), 0, swapReadback_ ? kFaceEntries * kFaceBytes : kFaceBytes);
    tracker.transition(list, faces_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    lookPending_[f.slot] = look && swapReadback_;
    if (lookPending_[f.slot]) {
        // The per-slot diagnostics ride behind the faces in the same readback.
        tracker.transition(list, lookState_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyBufferRegion(readbacks_[f.slot].Get(), kFaceEntries * kFaceBytes, lookState_.Get(), 0, kLookDiagBytes);
        tracker.transition(list, lookState_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    pending_[f.slot] = true;
    // Which frame this slot's status belongs to; the fence value follows when the list is submitted.
    if (f.reset) ++epoch_;
    slotSeq_[f.slot] = ++recordSeq_;
    slotEpoch_[f.slot] = epoch_;
    slotFence_[f.slot] = 0;
    // The outlines of this frame's tracks, smoothed like the tracks themselves. While the
    // status of the last frames reports no face, the mesh's ~45 dispatches would find
    // only empty slots: its outlines are cleared once instead, and a face that appears
    // meanwhile keeps the oval from its box until the mesh runs again (a few frames,
    // during its fade-in). Resets and pictures always run it.
    const bool meshWanted = f.reset || f.still || faceCount_ > 0 || detections_ <= slots_;
    if (meshReady_ && detect && !meshWanted && !meshCleared_) {
        tracker.transition(list, shapes_.Get(), D3D12_RESOURCE_STATE_COPY_DEST);
        tracker.transition(list, shapesClear_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyBufferRegion(shapes_.Get(), 0, shapesClear_.Get(), 0, FaceMeshGpu::kShapeBytes);
        tracker.transition(list, shapes_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        meshCleared_ = true;
    }
    if (meshReady_ && detect && meshWanted) {
        meshCleared_ = false;
        FaceMeshGpu::Frame m;
        m.source = f.source; m.width = f.width; m.height = f.height; m.hdr = f.hdr; m.slot = f.slot;
        m.maxFaces = detection_.maxFaces; m.dtMs = float(dt); m.reset = f.reset; m.still = f.still;
        m.restCutoff = 3.0f + (0.3f - 3.0f) * stability;
        m.speedFactor = 20.0f + (6.0f - 20.0f) * stability;
        m.speedCutoff = 4.0f;
        if (!mesh_.record(list, tracker, m)) log::warn("beauty-mesh", "face mesh could not be recorded for this frame");
    }
    if (swapReadback_ && detect) {
        // Outlines for the swap gate's pose estimate; the mesh pass left them in
        // the shader-resource state, hand them back afterwards.
        tracker.transition(list, shapes_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyBufferRegion(shapeReadbacks_[f.slot].Get(), 0, shapes_.Get(), 0, FaceMeshGpu::kShapeBytes);
        tracker.transition(list, shapes_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        shapePending_[f.slot] = true;
        // All 468 mesh points for template alignment (identity scoring / GAN).
        if (ID3D12Resource* lm = mesh_.landmarks()) {
            constexpr UINT64 lmBytes = UINT64(FaceMeshGpu::kMaxFaces) * FaceMeshGpu::kLandmarks * 8;
            tracker.transition(list, lm, D3D12_RESOURCE_STATE_COPY_SOURCE);
            list->CopyBufferRegion(lmReadbacks_[f.slot].Get(), 0, lm, 0, lmBytes);
            tracker.transition(list, lm, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            lmPending_[f.slot] = true;
        }
    }
    if (!sameFrame) { lastPts_ = f.ptsMs; lastFrameId_ = f.frameId; }
    haveFrame_ = true;
    return true;
}

void FaceTracker::recordLook(ID3D12GraphicsCommandList* list, pipeline::StateTracker& tracker, const Frame& f, uint32_t width, uint32_t height)
{
    // No comparison after a reset, in a picture, on the first frame after the pass
    // was off, or when the detector size changed (the stored thumbnails are not
    // this picture's).
    const bool fresh = f.reset || f.still || !lookPrimed_ || width != lookWidth_ || height != lookHeight_;
    ID3D12Resource* meshState = meshReady_ ? mesh_.state() : nullptr;
    uint32_t c[kLookConstants]{};
    c[0] = width; c[1] = height; c[2] = detector_.paddedExtent(width);
    c[3] = (fresh ? 1u : 0u) | (meshState ? 2u : 0u);
    c[4] = bitsOf(f.lookBreakInner);
    c[5] = bitsOf(f.lookBreakOuter);
    c[6] = bitsOf(kLookMinPx);
    c[7] = meshState ? mesh_.statePrevious() : 0u;
    tracker.transition(list, lookState_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    const auto gpu = [&](UINT index) { return look_.heap->GetGPUDescriptorHandleForHeapStart().ptr + UINT64(index) * look_.increment; };
    look_.bind(list, reinterpret_cast<const float*>(c), gpu(0), gpu(1));
    list->Dispatch(1, 1, 1);
    tracker.uavBarrier(list, faces_.Get());
    tracker.uavBarrier(list, lookState_.Get());
    if (meshState) tracker.uavBarrier(list, meshState);
    lookPrimed_ = true;
    lookWidth_ = width;
    lookHeight_ = height;
}

void FaceTracker::collect(uint32_t slot)
{
    if (!ready_ || slot >= slots_) return;
    if (polled_ && pending_[slot] && slotSeq_[slot] < snapSeq_) {
        // collectCompleted() already delivered a newer frame: never step back.
        pending_[slot] = shapePending_[slot] = lmPending_[slot] = false;
        return;
    }
    read(slot);
}

void FaceTracker::submitted(uint32_t slot, uint64_t fenceValue)
{
    if (!ready_ || slot >= slots_ || !pending_[slot] || slotFence_[slot] != 0) return;
    slotFence_[slot] = fenceValue;
}

bool FaceTracker::collectCompleted(ID3D12Fence* fence)
{
    if (!ready_ || !fence) return false;
    const uint64_t completed = fence->GetCompletedValue();
    int newest = -1;
    for (uint32_t s = 0; s < slots_; ++s)
        if (pending_[s] && slotFence_[s] != 0 && slotFence_[s] <= completed && (newest < 0 || slotSeq_[s] > slotSeq_[uint32_t(newest)]))
            newest = int(s);
    if (newest < 0) return false;
    polled_ = true;
    const uint64_t seq = slotSeq_[uint32_t(newest)];
    read(uint32_t(newest));
    // Older statuses would only move the snapshot back in time.
    for (uint32_t s = 0; s < slots_; ++s)
        if (pending_[s] && slotSeq_[s] < seq) pending_[s] = shapePending_[s] = lmPending_[s] = false;
    return true;
}

void FaceTracker::read(uint32_t slot)
{
    if (pending_[slot]) {
        snapSeq_ = slotSeq_[slot];
        snapEpoch_ = slotEpoch_[slot];
        void* mapped = nullptr;
        const bool look = swapReadback_ && lookPending_[slot];
        D3D12_RANGE range{0, SIZE_T(look ? kFaceEntries * kFaceBytes + kLookDiagBytes : swapReadback_ ? kFaceEntries * kFaceBytes : kFaceBytes)};
        if (SUCCEEDED(readbacks_[slot]->Map(0, &range, &mapped)) && mapped) {
            const auto* bytes = static_cast<const uint8_t*>(mapped);
            uint32_t meta[4];
            std::memcpy(meta, bytes + 48, sizeof(meta));
            faceCount_ = std::min(meta[0], 8u);
            candidates_ = meta[3];
            if (swapReadback_) {
                // The whole state: present faces first (meta.x of them), then the faint ones (header.motion.x in all).
                uint32_t stateCount = 0;
                std::memcpy(&stateCount, bytes + 32, sizeof(stateCount));
                stateCount = std::clamp(stateCount, faceCount_, 8u);
                tracks_.clear();
                stateTracks_.clear();
                for (uint32_t i = 0; i < stateCount; ++i) {
                    const auto* entry = bytes + (i + 1) * kFaceBytes;
                    float box[4], shape[4];
                    uint32_t faceMeta[4];
                    std::memcpy(box, entry, sizeof(box));
                    std::memcpy(shape, entry + 16, sizeof(shape));
                    std::memcpy(faceMeta, entry + 48, sizeof(faceMeta));
                    TrackSnapshot track;
                    track.id = faceMeta[0];
                    track.cx = box[0]; track.cy = box[1]; track.hw = box[2]; track.hh = box[3];
                    track.cosRoll = shape[0]; track.sinRoll = shape[1];
                    track.score = shape[2]; track.presence = shape[3];
                    if (look) {
                        // BeautyTrackLook.hlsl diagnostics of this slot: inner, outer, previous id, id | measured << 31.
                        uint32_t diag[4];
                        std::memcpy(diag, bytes + kFaceEntries * kFaceBytes + i * 16, sizeof(diag));
                        if ((diag[3] & 0x7fffffffu) == track.id && (diag[3] & 0x80000000u)) {
                            track.looked = true;
                            std::memcpy(&track.lookInner, &diag[0], 4);
                            std::memcpy(&track.lookOuter, &diag[1], 4);
                            track.fromId = diag[2];
                        }
                    }
                    if (i < faceCount_) tracks_.push_back(track);
                    stateTracks_.push_back(track);
                }
            }
            D3D12_RANGE none{0, 0};
            readbacks_[slot]->Unmap(0, &none);
        }
        pending_[slot] = false;
        lookPending_[slot] = false;
    }
    if (swapReadback_ && slot < shapePending_.size() && shapePending_[slot]) {
        void* mapped = nullptr;
        D3D12_RANGE range{0, SIZE_T(FaceMeshGpu::kShapeBytes)};
        if (SUCCEEDED(shapeReadbacks_[slot]->Map(0, &range, &mapped)) && mapped) {
            shapesSnapshot_.assign(FaceMeshGpu::kMaxFaces * FaceMeshGpu::kShapeEntries, {});
            std::memcpy(shapesSnapshot_.data(), mapped, FaceMeshGpu::kShapeBytes);
            D3D12_RANGE none{0, 0};
            shapeReadbacks_[slot]->Unmap(0, &none);
        }
        shapePending_[slot] = false;
    }
    if (swapReadback_ && slot < lmPending_.size() && lmPending_[slot]) {
        constexpr SIZE_T lmBytes = SIZE_T(FaceMeshGpu::kMaxFaces) * FaceMeshGpu::kLandmarks * 8;
        void* mapped = nullptr;
        D3D12_RANGE range{0, lmBytes};
        if (SUCCEEDED(lmReadbacks_[slot]->Map(0, &range, &mapped)) && mapped) {
            landmarksSnapshot_.assign(FaceMeshGpu::kMaxFaces * FaceMeshGpu::kLandmarks, {});
            std::memcpy(landmarksSnapshot_.data(), mapped, lmBytes);
            D3D12_RANGE none{0, 0};
            lmReadbacks_[slot]->Unmap(0, &none);
        }
        lmPending_[slot] = false;
    }
}
} // namespace veyra::beauty
