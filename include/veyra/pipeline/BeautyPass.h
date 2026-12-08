#pragma once
#include "veyra/engine/BeautySettings.h"
#include "veyra/pipeline/GpuPassUtils.h"
#include <array>
#include <string>

namespace veyra::pipeline {
// One beauty node on linear float textures of one size (the node's place in the
// chain). The graph owns the input, the output, the frame's original (the
// picture before every effect node) and the faces buffer of the shared tracker;
// the pass owns a 64-byte region buffer, two statistics-grid textures (about
// 960x540 whatever the node size) and the indirect-dispatch signature.
//
// Each frame the output starts as a copy of the input, so every pixel outside
// this frame's face region is bit-identical; shaders/BeautyRoi.hlsl then sizes
// the remaining dispatches to that region (none without faces). Every setting is
// live (refresh): only the node's existence changes the graph.
class BeautyPass {
public:
    static constexpr UINT kConstantCount = 56;   // 32 node + the swap block (Beauty.hlsli)
    bool initialize(ID3D12Device* device, const engine::BeautySettings& settings, uint32_t width, uint32_t height,
                    uint32_t sourceWidth, uint32_t sourceHeight);
    void refresh(const engine::BeautySettings& settings) { settings_ = settings; }
    // swapState / swapFace: the swap engine's per-frame state buffer and face
    // texture (FaceSwapEngine), graph-lifetime resources kept in the non-pixel
    // SRV state; null without a swap engine.
    void createViews(ID3D12Device* device, DescriptorStager& stager, ID3D12Resource* input, ID3D12Resource* output,
                     ID3D12Resource* original, ID3D12Resource* faces, ID3D12Resource* shapes,
                     ID3D12Resource* swapState = nullptr, ID3D12Resource* swapFace = nullptr);
    // Per frame: whether the swap engine produced this frame's face (`on`) and the
    // locked face's slot as last read back (-1 none; "only the target" masks).
    void setSwapTarget(int slot, bool on) { swapSlot_ = slot; swapOn_ = on; }
    // Per frame: the head-shape transfer for the swap paste (FaceSwapEngine::
    // shapeTransfer); strength 0 or !valid leaves the outline as it is.
    struct SwapShape {
        std::array<float, 16> width{};   // donor / target outline width per template row bin
        float chin = 1.0f;               // donor / target mouth-to-chin length
        float strength = 0.0f;           // 0 .. 1.5
        float cx = 0.5f, eyeY = 0.45f, mouthY = 0.7f, y0 = 0.30f, y1 = 1.0f;   // template uv
        bool valid = false;
    };
    void setSwapShape(const SwapShape& shape) { swapShape_ = shape; }
    uint32_t width() const { return width_; }
    uint32_t height() const { return height_; }
    // `originalValid`: the original texture holds this frame (face restore needs it).
    bool dispatch(ID3D12GraphicsCommandList* list, StateTracker& tracker, bool hdrWorking, bool originalValid);
    const engine::BeautySettings& settings() const { return settings_; }
    std::string describe() const;
    uint32_t statisticsScale() const { return scale_; }
    // Node pixels of the smoothing sigma for a radius setting (1080p equivalent).
    float sigmaPixels() const;
private:
    struct Stage { ComputePass pass; };
    bool createStage(ID3D12Device* device, Stage& stage, const char* shader, UINT sets);
    void constants(uint32_t* c, bool hdrWorking, bool originalValid) const;
    engine::BeautySettings settings_{};
    uint32_t width_ = 0, height_ = 0, sourceWidth_ = 0, sourceHeight_ = 0, lowWidth_ = 0, lowHeight_ = 0, scale_ = 1;
    Stage roi_, stats_, blur_, apply_, swap_;
    ComPtr<ID3D12Resource> region_, lowA_, lowB_;
    ComPtr<ID3D12Resource> warp_;           // copy of the output before the swap (head-shape warp source)
    SwapShape swapShape_{};
    ComPtr<ID3D12CommandSignature> signature_;
    ID3D12Resource* input_ = nullptr;
    ID3D12Resource* output_ = nullptr;
    ID3D12Resource* original_ = nullptr;
    ID3D12Resource* faces_ = nullptr;
    ID3D12Resource* shapes_ = nullptr;
    ID3D12Resource* swapState_ = nullptr;   // FaceSwapEngine state buffer, graph-owned
    bool swapOn_ = false;
    int swapSlot_ = -1;
};
}
