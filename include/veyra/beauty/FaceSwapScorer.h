#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <string>

namespace veyra::beauty {

// Identity scorer over the shipped onnxruntime.dll (runtime/vfg-dml, the same
// copy RIFE and AMD VFG load). Loaded dynamically: no link dependency, and a
// build without the staged ORT headers compiles the scorer out (ready()
// stays false and the legacy gate has no identity: it never locks). The
// recognition model (InsightFace buffalo_l ArcFace, 512-d) comes from the one
// locator, findFaceRecognitionModel() (FaceSwapModels.h).
class FaceSwapScorer {
public:
    FaceSwapScorer() = default;
    ~FaceSwapScorer();
    FaceSwapScorer(const FaceSwapScorer&) = delete;
    FaceSwapScorer& operator=(const FaceSwapScorer&) = delete;

    // Loads the DLL and the model on first use; false (with error()) when either
    // is missing. Retried once: a later call after fixing the files can succeed.
    bool ensure();
    bool ready() const { return session_ != nullptr; }
    const std::string& error() const { return error_; }
    void shutdown();

    // rgb112: 112x112 RGB sRGB bytes. On success out is the L2-normalized
    // 512-d embedding (the w600k_mbf preprocessing is (px - 127.5) / 128).
    bool embed(const uint8_t* rgb112, std::array<float, 512>& out);

private:
    void* module_ = nullptr;
    const void* api_ = nullptr;
    void* env_ = nullptr;
    void* session_ = nullptr;
    std::string inputName_, outputName_, error_;
};

} // namespace veyra::beauty
