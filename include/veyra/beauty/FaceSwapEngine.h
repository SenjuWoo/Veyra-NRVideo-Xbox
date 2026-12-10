#pragma once
#include <d3d12.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <initializer_list>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "veyra/beauty/FaceSwapModels.h"
#include "veyra/beauty/FaceSwapLooks.h"
#include "veyra/beauty/FaceSwapPack.h"
#include "veyra/pipeline/GpuPassUtils.h"

namespace veyra::beauty {

// Real-time targeted face swap, GPU-resident.
//
// Per frame (while a target is locked), on the graph queue:
//   align  (BeautySwapAlign)  locked face -> 5-point similarity to the model
//                             template from the live mesh, pose, fade
//   pack   (BeautySwapPack)   aligned crop from the working texture -> crop tensor
//   stats  (BeautySwapStats)  target crop lighting (mean, deviation, 8x8 luma)
//   stats                     lighting of the newest finished network output
//   post   (BeautySwapPost)   relight that output to this frame's target light,
//                             edge mask, temporal average -> the face texture
//                             (template space)
// and the beauty node's swap stage (BeautySwap.hlsl) blends the face texture
// through this frame's transform. Geometry and light follow every frame.
//
// The network (ONNX Runtime DirectML, IoBinding on GPU buffers) runs on its
// own compute queue, fenced against the graph queue and never waited on by
// the CPU:
//   realtime (Frame::async)  a run starts when none is in flight (and the duty
//                            cap allows); its output (ping-pong buffers) is
//                            used from the frame its fence is seen complete.
//                            A slow network lowers the face update rate, not
//                            the frame rate.
//   offline / stills         the graph queue waits (GPU-side) for this frame's
//                            run before the post pass: same-frame result.
//
// The model loads on a worker thread (session creation takes seconds); the
// source identity (ArcFace embedding averaged over the pack's source crops,
// or the FFHQ source frame for UniFace) is prepared there too. Without a
// model the engine still runs with the enrolled source face as a static
// "network output", tracked and relit the same way.
class FaceSwapEngine {
public:
    static constexpr uint32_t kFaceSize = 256;          // face texture side (template space)
    static constexpr uint32_t kStateBytes = 2048 * 4;   // BeautySwapCommon.hlsli kSwapStateDwords

    FaceSwapEngine();
    ~FaceSwapEngine();
    FaceSwapEngine(const FaceSwapEngine&) = delete;
    FaceSwapEngine& operator=(const FaceSwapEngine&) = delete;

    // Graph-lifetime resources and passes: the face texture, the state buffer and
    // the align views over the tracker's buffers. `sets`: descriptor sets for the
    // per-frame source view (the ring's slot count).
    // `keypoints`: the tracker's detector points per slot (the align pass's
    // side-view fade; null: no such fade).
    bool createResources(ID3D12Device* device, ID3D12CommandQueue* queue, uint32_t sets, ID3D12Resource* faces,
                         ID3D12Resource* landmarks, ID3D12Resource* shapes, ID3D12Resource* keypoints, std::string& error);
    ID3D12Resource* faceTexture() const { return face_.Get(); }   // non-pixel SRV between frames
    ID3D12Resource* stateBuffer() const { return state_.Get(); }  // non-pixel SRV between frames

    // Identity source for a loaded pack (key = pack name). Starts the model load
    // when the key or the preferred model changed; the swap stays on the previous
    // configuration (or off) until the new one is ready.
    void configure(const std::string& key, const FaceSwapPack& pack, const std::string& preferredModel);
    // Commits a finished load (call once per frame before recordPre); true when
    // the engine can swap this frame.
    bool poll();
    bool ready() const { return current_ != nullptr; }
    bool loading() const { return worker_.joinable() && !workerDone_.load(); }

    struct Frame {
        ID3D12Resource* source = nullptr;   // linear working colour (the tracker's input)
        uint32_t width = 0, height = 0;     // source extent
        bool hdr = false;
        float workingToWhite = 1.0f;        // 80/203 for scRGB HDR working, else 1
        uint32_t lockedId = 0;              // BeautyTrack id of the target (0: none)
        bool reset = false;                 // seek / cut / new lock
        float maxPose = 0.6f;               // yaw (eye distances) where the fade starts
        float minConfidence = 0.5f;
        uint32_t slot = 0;                  // ring slot (descriptor set)
        bool async = false;                 // realtime preview: never wait for the network
        uint64_t tag = 0;                   // caller's frame id, returned with the swap state (swapState)
    };
    // Side-view fade (BeautySwapAlign.hlsl). On a head in profile the face mesh
    // guesses the far eye, its yaw proxy reads a milder turn, the pose fade
    // stays open and a swap aligned on those points smears the cheek or draws
    // an eye and a brow on the temple. On a side view by the detector's own
    // five points of the locked face (eye distance / eye-to-mouth distance
    // under kSideWideHi, fully under kSideWideLo; ~0.9 frontal, not lowered by
    // head roll or pitch) two signals tell:
    //  - the mesh network's face score. It stays at 1 on frontal faces (covered
    //    ones included) and collapses on a profile while the validity flag holds
    //    on by hysteresis: the swap fades as it falls from kSideMeshHi to
    //    kSideMeshLo;
    //  - the distance between the mesh's and the detector's eye midpoints, in
    //    box widths: 0.25 and up where a confident mesh sat beside the face,
    //    under 0.21 on the clean side views measured. The swap fades from
    //    kSideOffLo to kSideOffHi.
    // Off a side view neither applies: small or tilted frontal faces show such
    // offsets with a correct mesh.
    // A pose tolerance above the default 0.6 loosens both (kSideMeshTolerance /
    // kSideOffTolerance per unit). VEYRA_SWAP_SIDE_FADE=0 turns the fade off
    // (measurements).
    static constexpr float kSideMeshLo = 0.35f, kSideMeshHi = 0.75f, kSideWideLo = 0.36f, kSideWideHi = 0.44f;
    static constexpr float kSideOffLo = 0.20f, kSideOffHi = 0.27f;
    static constexpr float kSideMeshTolerance = 0.30f, kSideOffTolerance = 0.10f, kSideMaxAgeMs = 250.0f;
    // Records align, pack and the target statistics (+ the crop -> network
    // input copy when a run starts this frame). Returns true when run() must
    // follow after the graph submits this list (then recordPost on the next
    // list); false when recordPost can follow on the same list.
    bool recordPre(ID3D12GraphicsCommandList* list, pipeline::StateTracker& tracker, const Frame& frame);
    // Starts the network on the network queue after the graph's submitted
    // work (offline: and makes the graph queue wait for it).
    bool run();
    // Records the output statistics and the post pass from the newest usable
    // network output and leaves the face texture and state as non-pixel SRVs.
    bool recordPost(ID3D12GraphicsCommandList* list);
    // recordPre aligned this frame (the state buffer describes this frame's face).
    bool alignedThisFrame() const { return preRecorded_; }
    // The face texture holds a swap of the current target (an output of this
    // lock exists): the paste may blend.
    bool faceReady() const { return faceReady_; }

    // Identity scoring for the gate (ArcFace on DirectML, the recognizer the
    // pack's embeddings were made with). recordIdentity cuts up to
    // kIdentityBatch 112 x 112 crops from the source on the graph list;
    // runIdentity (after that list is submitted) queues the recognizer on the
    // network queue; takeIdentity returns the embeddings of a finished
    // request a frame or more later (2 KB readback per crop, no CPU wait).
    static constexpr uint32_t kIdentityBatch = 4;
    struct IdentityCrop {
        uint32_t trackId = 0;
        std::array<float, 6> invM{};   // crop pixel centre -> source pixel (pixel i at coordinate i)
    };
    struct IdentityResult {
        uint32_t trackId = 0;
        std::array<float, 512> embedding{};   // raw recognizer output (not normalized)
        // Track requests only (zero for IdentityCrop requests): measured on the
        // GPU in the frame the crop was cut from.
        float eyeRatio = 0.0f;    // eye distance / track box width
        float facePx = 0.0f;      // track box width, source pixels
        float sharpness = 0.0f;   // Laplacian variance of the crop's centre x 1000 (BeautySwapSharp.hlsl)
        bool meshPoints = false;  // the crop was aligned on the face mesh's five points (else the detector's)
    };
    bool identityReady() const;
    // The track request below can run (its select and sharpness passes loaded too).
    bool identityTracksReady() const;
    bool identityBusy() const { return idInflight_ || (idRecorded_ && idRecordedFrame_ == frame_); }   // one request at a time
    // Legacy gate: crops aligned on the CPU (FaceSwapGate path).
    bool recordIdentity(ID3D12GraphicsCommandList* list, pipeline::StateTracker& tracker, ID3D12Resource* source, uint32_t width,
                        uint32_t height, float workingToWhite, uint32_t slot, const std::vector<IdentityCrop>& crops);
    // Track request: the GPU picks the rows from this frame's tracker output
    // (`faces` / `keypoints`, FaceTracker buffers, non-pixel SRV) - first every
    // track whose id is above `knownMaxId` (faces the caller has not heard of,
    // highest id first), then `ids` in order (at most kIdentityBatch are read),
    // only tracks detected this frame - and aligns each crop on the face mesh's
    // five points of this frame where the slot has a valid mesh (the points the
    // swap itself is aligned on; VEYRA_SWAP_ID_POINTS=det turns that off), else
    // on the detector's own points (BeautySwapSelect / Embed / Sharp.hlsl).
    // `firstAhead`: ids[0] takes the first row, ahead of the unknown faces (a
    // lock re-check).
    // The results describe themselves: takeIdentity returns each row's track id
    // with its measurements, so nothing of one request mixes with another's.
    bool recordIdentity(ID3D12GraphicsCommandList* list, pipeline::StateTracker& tracker, ID3D12Resource* source, uint32_t width,
                        uint32_t height, float workingToWhite, uint32_t slot, ID3D12Resource* faces, ID3D12Resource* keypoints,
                        const std::vector<uint32_t>& ids, uint32_t knownMaxId, bool firstAhead = false);
    bool identityRecorded() const { return idRecorded_; }
    void runIdentity();
    bool takeIdentity(std::vector<IdentityResult>& out);
    uint64_t identityRuns() const { return idRuns_; }
    // Visible share of the inner face (eyes, nose, mouth) in the paste mask
    // of the newest swap output: 1 = nothing in front of the face, low = a
    // mask, hands or hair cover it. -1 without masks or before an output.
    float faceVisibility() const;
    // The swap state BeautySwapAlign left in the frame of the newest network
    // output whose masks were read back (same readback as the visibility, no
    // wait): the caller's frame tag (Frame::tag), the valid flag and the fade;
    // the mesh yaw proxy and score, the detector's eye ratios (NaN: no usable
    // points that frame) with its score, the side-view fade, the locked
    // track's box and both five-point sets (diagnostics).
    // False before such an output (or without occlusion masks).
    struct SwapState {
        uint64_t tag = 0; bool valid = false; float fade = 0.0f;
        float yaw = 0.0f;             // nose offset along the eye line / eye distance (mesh points)
        float eyeRatio = 0.0f;        // detector eye distance / detection box width (NaN: none)
        float sideFade = 1.0f, detectorScore = -1.0f;
        float meshScore = 0.0f;       // the mesh network's face score
        float eyeMouth = 0.0f;        // detector eye distance / eye-to-mouth distance (NaN: none)
        std::array<float, 10> points{}, detectorPoints{};   // the mesh's and the detector's five points, source pixels
        std::array<float, 4> box{};   // centre x, y, half width, half height (fractions)
    };
    bool swapState(SwapState& out) const;
    // Head-shape transfer for the paste: donor / target outline width per
    // template row bin and the mouth-to-chin ratio (FaceSwapLooks.h), plus the
    // template rows the paste needs. The target reference calibrates from the
    // parser outline of uncovered frontal runs (60 of them, then frozen until
    // the pack or model changes). Call once per frame; false while there is no
    // donor outline or too few target samples.
    struct ShapeTransfer {
        std::array<float, kShapeBins> width{};
        float chin = 1.0f;
        float cx = 0.5f, eyeY = 0.45f, mouthY = 0.7f;
        bool valid = false;
    };
    bool shapeTransfer(ShapeTransfer& out);
    // Feature-layout transfer gain (FaceSwapLooks.h FaceSwapLayoutWarp): 0 off,
    // 1 the measured donor layout. Calibrates with the head-shape samples
    // (shapeTransfer must still be called every frame).
    void setLayoutStrength(float s) { layoutStrength_ = std::clamp(s, 0.0f, 2.0f); }
    bool layoutActive() const { return layoutWarp_.valid && layoutStrength_ * layoutEnv_ > 0.0f; }

    // Diagnostics.
    std::string describe() const;
    const std::string& error() const { return error_; }
    double lastRunMs() const { return lastRunMs_.load(); }
    double networkGpuMs() const { return netGpuMs_; }      // last measured network GPU time
    uint64_t networkRuns() const { return netRuns_; }       // finished runs since the engine was created
    bool asyncQueue() const { return netQueue_ != nullptr; }
    bool lastLaunchSameFrame() const { return !launchAsync_; }  // diagnostics: the last launch ran same-frame
    uint32_t lockedTrack() const { return lastLockedId_; }
    // Test hook: the network tensors (UAV state between frames) and how to
    // decode them (sRGB = value * scale + bias), plus the state buffer.
    struct DebugView {
        ID3D12Resource* input = nullptr;
        ID3D12Resource* output = nullptr;
        ID3D12Resource* state = nullptr;
        ID3D12Resource* source = nullptr;   // the bound "source" tensor (model only)
        ID3D12Resource* occlusion = nullptr;   // paste mask of that output, 256 x 256 float (masks only)
        std::string label;
        uint32_t size = 0;
        std::array<float, 3> inScale{}, inBias{}, outScale{}, outBias{};
    };
    DebugView debugView() const;
    void shutdown();

    // Occluder / face-parser sessions (defined in the .cpp; public so the
    // loader helpers there can fill it).
    struct MaskModels;
    struct IdentityModel;
private:
    struct Instance;
    struct Prepared;
    void retire(std::shared_ptr<Instance> instance);
    bool commit(std::unique_ptr<Prepared> prepared);
    void transition(ID3D12GraphicsCommandList* list, ID3D12Resource* resource, D3D12_RESOURCE_STATES& state,
                    D3D12_RESOURCE_STATES to);
    void uavBarrier(ID3D12GraphicsCommandList* list, std::initializer_list<ID3D12Resource*> resources);

    bool pollNetwork();
    void readTimestamps();
    void launchTimestamps(bool begin);

    ID3D12Device* device_ = nullptr;
    ID3D12CommandQueue* queue_ = nullptr;
    // The network queue (compute) and its fences: graph -> network (input
    // ready) and network -> graph (output finished).
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> netQueue_;
    Microsoft::WRL::ComPtr<ID3D12Fence> launchFence_, doneFence_, delayFence_;
    uint64_t launchValue_ = 0, doneValue_ = 0, delayValue_ = 0;
    Microsoft::WRL::ComPtr<ID3D12QueryHeap> netQueries_;
    Microsoft::WRL::ComPtr<ID3D12Resource> netQueryReadback_;
    Microsoft::WRL::ComPtr<ID3D12CommandAllocator> netAllocators_[2];
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> netLists_[2];
    uint64_t netFrequency_ = 0;
    // In-flight / finished network outputs (ping-pong) and lock generations.
    bool inflight_ = false;
    uint32_t inflightOutput_ = 0;
    uint64_t inflightDone_ = 0, inflightGen_ = 0;
    int latestOutput_ = -1;          // -1: none usable
    uint64_t latestGen_ = 0, gen_ = 1;
    uint32_t launchOutput_ = 0;      // output the pending run() writes
    static constexpr uint32_t kVisStride = 1280;   // visibility readback bytes per output slot (+ outline profile)
    // Dwords of each slot that carry the launch frame's swap state (state dwords
    // 0..63: valid, slot, fade, transforms, pose, side-view fade, ...), after the
    // mask resolve's own data (0..229).
    static constexpr uint32_t kVisStateDword = 240, kVisStateBytes = 256;
    uint64_t outputTag_[2] = {};     // Frame::tag of the run that last wrote each output
    uint64_t launchTag_ = 0;         // Frame::tag of the frame whose run() is pending
    FaceSwapShapeReference shapeRef_;
    FaceSwapLayoutReference layoutRef_;
    FaceSwapLayoutWarp layoutWarp_;
    bool layoutDirty_ = true;
    float layoutStrength_ = 1.0f, layoutEnv_ = 1.0f;   // node gain, VEYRA_SWAP_LAYOUT multiplier
    static constexpr uint32_t kStateLayoutDword = 1400;   // BeautySwapCommon.hlsli kSwapLayout
    static constexpr uint32_t kLayoutUploads = 8;
    Microsoft::WRL::ComPtr<ID3D12Resource> layoutUploads_[kLayoutUploads];
    uint32_t layoutUploadNext_ = 0;
    FaceSwapShapeRatios shapeRatios_;
    uint64_t shapeSeenDone_ = 0;
    std::atomic<bool> shapeFrozen_{false};      // read by the launch thread (mode 4 stops)
    bool shapeLogged_ = false;
    int shapeRejects_ = 0;   // diagnostics: first rejected reference samples
    std::atomic<bool> idFailed_{false};   // the launch thread's identity request failed (no results)
    uint64_t outputDone_[2] = {};    // done value of the run that last wrote each output
    uint64_t outputGen_[2] = {};     // lock generation of the run that last wrote each output
    // Newest output whose run finished on the CPU side (done value > after; of
    // the current lock generation when asked); -1 when none.
    int newestReadableOutput(uint64_t after, bool currentGeneration) const;
    bool launchPending_ = false, launchAsync_ = true;
    bool faceReady_ = false;
    uint32_t lastLockedId_ = 0;
    std::chrono::steady_clock::time_point lastLaunch_{};
    double netGpuMs_ = 0.0, netGpuEma_ = 0.0;
    uint64_t timedDone_ = 0;               // done value of the run whose timestamps are pending
    uint64_t netRuns_ = 0;
    float maxDuty_ = 0.6f;
    uint32_t testDelayMs_ = 0;
    bool forceAsync_ = false, forceSync_ = false;
    uint32_t sets_ = 1;
    Microsoft::WRL::ComPtr<ID3D12Resource> face_, state_;
    D3D12_RESOURCE_STATES faceState_ = D3D12_RESOURCE_STATE_COMMON, stateState_ = D3D12_RESOURCE_STATE_COMMON;
    pipeline::ComputePass align_, pack_, stats_, post_;
    pipeline::DescriptorStager stager_;
    std::vector<ID3D12Resource*> packSources_;   // per set: the source view's resource
    std::shared_ptr<Instance> current_;
    std::vector<std::pair<uint64_t, std::shared_ptr<Instance>>> retired_;
    uint64_t frame_ = 0;
    bool ranThisFrame_ = false;
    bool preRecorded_ = false;
    bool lastHdr_ = false;
    bool loggedFirst_ = false;
    uint32_t frameCounterSinceRun_ = 0;

    std::thread worker_;
    std::atomic<bool> workerDone_{false};
    std::mutex preparedMutex_;
    std::unique_ptr<Prepared> prepared_;
    std::string configKey_;
    std::string error_;
    std::atomic<double> lastRunMs_{0.0};   // CPU time of the last RunWithBinding (launch thread)
    // Launch thread: RunWithBinding can wait on the GPU inside ONNX Runtime's
    // DirectML provider (seen at 40-160 ms under contention), so the network
    // is launched from its own thread; the frame only signals the launch
    // fence and queues the job. Queue order on the network queue comes from
    // the fences, not from the thread.
    struct NetJob {
        std::shared_ptr<Instance> instance;
        uint32_t output = 0;
        uint64_t launchValue = 0, doneValue = 0;
        bool timed = false, realtime = false;
        bool identity = false;   // a recognizer request (doneValue on idDoneFence_)
    };
    void launchLoop();
    void runMasks(Instance& inst, uint32_t output, uint64_t doneValue);
    pipeline::ComputePass maskPrep_, maskResolve_;
    bool masksEnabled_ = true;
    void runIdentityJob(const NetJob& job);
    pipeline::ComputePass embed_, select_, sharp_;
    // Row descriptions of a track request (BeautySwapSelect.hlsl layout), copied
    // after the embeddings into the same readback.
    static constexpr uint32_t kIdMetaRowBytes = 64;
    static constexpr uint64_t kIdMetaOffset = uint64_t(kIdentityBatch) * 512 * 4;
    bool idSelfDescribing_ = false;             // the recorded / in-flight request is a track request
    bool idMeshPoints_ = true;                  // VEYRA_SWAP_ID_POINTS (read once in createResources)
    ID3D12Resource* meshLandmarks_ = nullptr;   // tracker buffers for the select pass's mesh points
    ID3D12Resource* meshShapes_ = nullptr;
    ID3D12Resource* alignFaces_ = nullptr;      // tracker buffers bound to the align pass
    ID3D12Resource* alignKeypoints_ = nullptr;
    bool sideFadeEnv_ = true;                   // VEYRA_SWAP_SIDE_FADE (read once in createResources)
    Microsoft::WRL::ComPtr<ID3D12Fence> idDoneFence_;
    uint64_t idDoneValue_ = 0, idInflightDone_ = 0, idRuns_ = 0;
    bool idRecorded_ = false, idInflight_ = false;
    uint64_t idRecordedFrame_ = 0;              // frame_ of the recorded request (an unsubmitted one goes stale)
    std::shared_ptr<Instance> idInstance_;      // instance of the recorded / in-flight request
    std::vector<uint32_t> idTracks_;            // track id per batch row of that request
    std::vector<ID3D12Resource*> idSources_;    // per set: the embed source view's resource
    std::thread netThread_;
    std::mutex netMutex_;
    std::condition_variable netCv_;
    std::deque<NetJob> netJobs_;
    bool netStop_ = false;
    uint32_t runEvery_ = 1;
    float ema_ = 0.25f, relight_ = 1.0f, edge_ = 0.12f;
    bool useMask_ = false;
    bool selfCheck_ = true;   // DirectML vs CPU output check at model load
};

// CPU helpers shared with the pack builder and the tests.
// Warps a square RGBA8 crop (`size` px, five landmarks in crop UV, insightface
// order) to `alignment` at `outSize`: planar RGB floats in [0, 1].
std::vector<float> faceSwapWarpToTemplate(const std::vector<uint8_t>& rgba, uint32_t size,
                                          const std::array<float, 10>& landmarksUv, SwapTemplate alignment,
                                          uint32_t outSize);
// Same, with the five points given in crop pixels and an explicit destination
// template (pixels at outSize).
std::vector<float> faceSwapWarpPoints(const uint8_t* rgba, uint32_t width, uint32_t height, uint32_t stride,
                                      const std::array<std::array<float, 2>, 5>& points,
                                      const std::array<std::array<float, 2>, 5>& dst, uint32_t outSize);

} // namespace veyra::beauty
