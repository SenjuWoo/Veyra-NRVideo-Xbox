#pragma once
#include "veyra/beauty/FaceMeshGpu.h"
#include "veyra/beauty/YuNetGpu.h"
#include "veyra/engine/BeautySettings.h"
#include "veyra/pipeline/GpuPassUtils.h"

#include <array>
#include <filesystem>
#include <string>
#include <vector>

namespace veyra::beauty {
// The shipped YuNet model (OpenCV Zoo 47534e27, MIT). It is never part of the source
// tree: packages carry it in runtime/models, development trees in runtime_local/models,
// staged tests next to the executable in models/. Empty when none is present.
std::filesystem::path locateFaceModel();

// Faces for every beauty node of one graph: the YuNet detector on every new frame,
// before any effect, followed by the GPU tracking pass (shaders/BeautyTrack.hlsl),
// while a face swap is on its appearance continuity pass (BeautyTrackLook.hlsl),
// and the face mesh of every track (FaceMeshGpu: contour, eyes, brows, lips).
// All of it is recorded into the frame's own command list; the node passes read the
// faces buffer later in the same frame, so the faces belong to that frame. Only a
// 64-byte status header is read back, a few frames late, for the UI.
class FaceTracker {
public:
    struct Frame {
        ID3D12Resource* source = nullptr;   // linear RGBA16F / RGBA32F picture before every effect node
        uint32_t width = 0, height = 0;
        bool hdr = false;                   // scRGB working space
        uint32_t slot = 0;                  // command ring slot of `list`
        uint64_t frameId = 0;               // the same source frame is never detected twice
        double ptsMs = 0.0;
        bool reset = false;                 // seek, scene cut, timeline break, new source
        bool still = false;                 // a picture: fresh faces, no smoothing
        // A face swap is active: the detector runs at 640 px long side whatever the
        // quality setting, because its five points align the recognizer's crops and
        // are too coarse for that on small faces at lower sizes.
        bool swapDetail = false;
        // Appearance continuity (shaders/BeautyTrackLook.hlsl, swap only): a track
        // whose 12 x 12 luma thumbnails of the face (k = 1.0) and of the face with
        // its surroundings (k = 1.6) both correlate with the previous frame's
        // below these limits is another face and takes a fresh id. Off: the
        // tracker runs exactly as without it.
        bool lookGuard = false;
        float lookBreakInner = 0.40f, lookBreakOuter = 0.50f;
    };

    bool initialize(ID3D12Device* device, const std::filesystem::path& model, uint32_t ringSlots, std::string& error);
    void shutdown();
    bool ready() const { return ready_; }
    // Live: input size, face count and smoothing, and the lowest confidence any node accepts.
    void configure(const engine::BeautyDetection& detection, float minConfidence);
    // Detection when due, then tracking. Leaves the faces and keypoints buffers in the
    // non-pixel SRV state.
    bool record(ID3D12GraphicsCommandList* list, pipeline::StateTracker& tracker, const Frame& frame);
    ID3D12Resource* faces() const { return faces_.Get(); }
    // Per track slot (same index as the faces buffer's entry 1 + i): the detector's
    // five points of the detection that last updated the track, its age and score
    // (BeautyFaces.hlsli BeautyKeypoints, 64 bytes each).
    ID3D12Resource* keypoints() const { return keypoints_.Get(); }
    static constexpr uint32_t kKeypointBytes = 64;
    // The mesh's smoothed 468 points per slot (swap triangle warp); null without a mesh.
    ID3D12Resource* landmarks() const { return mesh_.landmarks(); }
    // Face outlines (FaceMeshGpu layout); all "no mesh" when the mesh model is missing.
    ID3D12Resource* shapes() const { return shapes_.Get(); }
    bool meshReady() const { return meshReady_; }
    const std::string& meshDescription() const { return mesh_.description(); }
    // Reads the status this slot carried last time (its fence has completed when the ring hands the slot out).
    void collect(uint32_t slot);
    // The graph submitted the list of `slot` with this fence value: a status
    // recorded into that list is complete once the fence reaches it.
    void submitted(uint32_t slot, uint64_t fenceValue);
    // Reads the newest recorded status whose submission `fence` has already
    // reached (polled, never waited on), so the swap decision sees the faces of
    // the last finished frame instead of the slot's previous turn; older
    // pending statuses are dropped. False when nothing newer was ready.
    bool collectCompleted(ID3D12Fence* fence);
    // Snapshot bookkeeping: record() counts frames and resets (track ids restart
    // at 1 after a reset, so a snapshot of an older epoch names other faces).
    uint64_t recordCount() const { return recordSeq_; }
    uint64_t epoch() const { return epoch_; }
    uint64_t snapshotRecord() const { return snapSeq_; }   // recordCount() of the frame the snapshot came from
    uint64_t snapshotEpoch() const { return snapEpoch_; }
    // Targeted face swap: with readback on, record() also copies the full faces
    // buffer and the mesh outlines (9×64 B + 8 KB per frame, collected a few
    // frames late like the header; with Frame::lookGuard the 128 B of look
    // diagnostics in the same readback). Off by default: the beauty node alone
    // only ever reads the 64-byte header.
    struct TrackSnapshot {
        uint32_t id = 0;
        float cx = 0, cy = 0, hw = 0, hh = 0;   // BeautyFace.box (centre, half extents; source fractions)
        float cosRoll = 1, sinRoll = 0;          // BeautyFace.shape.xy (eye line)
        float score = 0;                         // BeautyFace.shape.z (recent peak YuNet score)
        float presence = 0;                      // BeautyFace.shape.w
        // Appearance continuity of that frame (Frame::lookGuard): both thumbnail
        // correlations with the previous frame (looked: they were measured) and
        // the id the track had before a break in that frame (0: none).
        bool looked = false;
        float lookInner = 0, lookOuter = 0;
        uint32_t fromId = 0;
    };
    void setSwapReadback(bool on) { swapReadback_ = on; if (!on) { tracks_.clear(); stateTracks_.clear(); shapesSnapshot_.clear(); landmarksSnapshot_.clear(); } }
    bool swapReadback() const { return swapReadback_; }
    const std::vector<TrackSnapshot>& tracks() const { return tracks_; }
    // Every track of the state in the same snapshot, the faint ones (fading in or
    // out, presence below one half) included: the faces the swap decision may meet.
    const std::vector<TrackSnapshot>& stateTracks() const { return stateTracks_; }
    // Mesh outlines (FaceMeshGpu layout: 128 float2 per face slot); empty until collected.
    const std::vector<std::array<float, 2>>& shapesSnapshot() const { return shapesSnapshot_; }
    // All 468 mesh points per face slot (8 slots), fractions; empty until collected.
    const std::vector<std::array<float, 2>>& landmarksSnapshot() const { return landmarksSnapshot_; }
    uint32_t faceCount() const { return faceCount_; }
    uint32_t rawCandidates() const { return candidates_; }
    uint64_t detections() const { return detections_; }
    bool detectedThisFrame() const { return detectedNow_; }
    const std::string& description() const { return detector_.modelDescription(); }
    static constexpr uint32_t kFaceEntries = 9;   // header + eight faces, 64 bytes each
    // Look state (BeautyTrackLook.hlsl): 8 x 16 bytes of per-slot diagnostics, then
    // per slot the id and both thumbnails (16 + 2 x 144 x 4 bytes). The diagnostics
    // ride in the faces readback, after the faces.
    static constexpr uint64_t kLookDiagBytes = 8 * 16;
    static constexpr uint64_t kLookBytes = kLookDiagBytes + 8 * (16 + 2 * 144 * 4);

private:
    void read(uint32_t slot);
    void recordLook(ID3D12GraphicsCommandList* list, pipeline::StateTracker& tracker, const Frame& frame, uint32_t width, uint32_t height);
    YuNetGpu detector_;
    FaceMeshGpu mesh_;
    pipeline::ComPtr<ID3D12Resource> shapes_, shapesClear_;
    bool meshReady_ = false, meshCleared_ = false;
    pipeline::ComputePass track_, look_;
    pipeline::ComPtr<ID3D12DescriptorHeap> staging_;
    pipeline::ComPtr<ID3D12Resource> faces_, keypoints_, lookState_;
    bool lookReady_ = false;
    bool lookPrimed_ = false;            // the look state holds the last detected frame's thumbnails
    uint32_t lookWidth_ = 0, lookHeight_ = 0;
    std::vector<pipeline::ComPtr<ID3D12Resource>> readbacks_, shapeReadbacks_, lmReadbacks_;
    std::vector<bool> pending_, shapePending_, lmPending_, lookPending_;
    // Per ring slot: the record() it holds, that record's epoch and the fence value
    // of its submission (0: not submitted yet).
    std::vector<uint64_t> slotSeq_, slotEpoch_, slotFence_;
    uint64_t recordSeq_ = 0, epoch_ = 0, snapSeq_ = 0, snapEpoch_ = 0;
    bool polled_ = false;   // collectCompleted() has been used: collect() must not step back behind it
    std::vector<TrackSnapshot> tracks_, stateTracks_;
    std::vector<std::array<float, 2>> shapesSnapshot_, landmarksSnapshot_;
    bool swapReadback_ = false;
    engine::BeautyDetection detection_{};
    float threshold_ = 0.6f;      // a new face needs this score
    float keepThreshold_ = 0.45f; // a tracked face continues down to this one (the detector's own threshold)
    uint32_t slots_ = 0;
    bool ready_ = false, haveFrame_ = false, detectedNow_ = false;
    uint64_t lastFrameId_ = 0, detections_ = 0;
    double lastPts_ = 0.0;
    uint32_t faceCount_ = 0, candidates_ = 0;
};
} // namespace veyra::beauty
