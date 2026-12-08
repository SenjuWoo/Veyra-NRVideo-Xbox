#pragma once
#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <atomic>
#include <initializer_list>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "veyra/beauty/FaceSwapModels.h"
#include "veyra/beauty/FaceSwapPack.h"
#include "veyra/pipeline/GpuPassUtils.h"

namespace veyra::beauty {

// Real-time targeted face swap, GPU-resident and same-frame.
//
// Per frame (while a target is locked), on the graph's own queue:
//   align  (BeautySwapAlign)  locked face -> 5-point similarity to the model
//                             template from the live mesh, pose, fade
//   pack   (BeautySwapPack)   aligned crop from the working texture -> input tensor
//   stats  (BeautySwapStats)  target crop lighting (mean, deviation, 8x8 luma)
//   -- the graph submits, ONNX Runtime runs the network (DirectML, IoBinding
//      on GPU buffers, recorded on the same queue), the graph resumes --
//   stats                     swapped crop lighting
//   post   (BeautySwapPost)   relight to the target, edge mask, temporal
//                             average -> the face texture (template space)
// and the beauty node's swap stage (BeautySwap.hlsl) blends the face texture
// through this frame's transform. No pixel readback, no CPU wait, no extra
// thread at run time: the only CPU work is recording.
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
    bool createResources(ID3D12Device* device, ID3D12CommandQueue* queue, uint32_t sets, ID3D12Resource* faces,
                         ID3D12Resource* landmarks, ID3D12Resource* shapes, std::string& error);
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
    };
    // Records align (+ pack and target statistics when the network runs this
    // frame). Returns true when a network Run must follow (submit, run(), then
    // recordPost on the next list); false when recordPost can follow directly.
    bool recordPre(ID3D12GraphicsCommandList* list, pipeline::StateTracker& tracker, const Frame& frame);
    // ONNX Runtime Run on the graph queue (between the two command lists).
    bool run();
    // Records the swapped statistics and the post pass (or only the state
    // transition when nothing ran) and leaves both outputs as non-pixel SRVs.
    bool recordPost(ID3D12GraphicsCommandList* list);
    // recordPre aligned this frame (the state buffer describes this frame's face).
    bool alignedThisFrame() const { return preRecorded_; }

    // Diagnostics.
    std::string describe() const;
    const std::string& error() const { return error_; }
    double lastRunMs() const { return lastRunMs_; }
    // Test hook: the network tensors (UAV state between frames) and how to
    // decode them (sRGB = value * scale + bias), plus the state buffer.
    struct DebugView {
        ID3D12Resource* input = nullptr;
        ID3D12Resource* output = nullptr;
        ID3D12Resource* state = nullptr;
        ID3D12Resource* source = nullptr;   // the bound "source" tensor (model only)
        std::string label;
        uint32_t size = 0;
        std::array<float, 3> inScale{}, inBias{}, outScale{}, outBias{};
    };
    DebugView debugView() const;
    void shutdown();

private:
    struct Instance;
    struct Prepared;
    void retire(std::shared_ptr<Instance> instance);
    bool commit(std::unique_ptr<Prepared> prepared);
    void transition(ID3D12GraphicsCommandList* list, ID3D12Resource* resource, D3D12_RESOURCE_STATES& state,
                    D3D12_RESOURCE_STATES to);
    void uavBarrier(ID3D12GraphicsCommandList* list, std::initializer_list<ID3D12Resource*> resources);

    ID3D12Device* device_ = nullptr;
    ID3D12CommandQueue* queue_ = nullptr;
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
    double lastRunMs_ = 0.0;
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
