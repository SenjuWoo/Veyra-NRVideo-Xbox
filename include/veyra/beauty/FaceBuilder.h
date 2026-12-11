#pragma once
#include "veyra/beauty/FaceSwapLooks.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

struct ID3D12Device;

namespace veyra::beauty {

// Native face builder: turns photos into a donor face (a v8 face-swap pack,
// FaceSwapPack.h) or a target profile (who is replaced, FaceSwapTarget.h).
// Everything runs in the process: the YuNet detector and the face mesh on the
// GPU (still pictures, its own command queue on its own device or the
// caller's), the recognizer through ONNX Runtime on the CPU. Never call it on
// the playback thread: it waits for its GPU work.
//
// Per photo: the largest face; the pack alignment (the one older packs used)
// (a square of kFaceSwapCropScale x the box's long side around the box centre,
// the eye line level; the FFHQ-aligned crop; the yaw / pitch proxies of the
// box and the five points); the recognizer on the ArcFace 112 crop.

// One decoded picture: RGBA8 (sRGB), top-down rows of width * 4 bytes.
struct FaceBuilderPhoto {
    std::string name;     // display name (results, progress)
    uint32_t width = 0, height = 0;
    std::vector<uint8_t> rgba;
    // Optional: fills width / height / rgba when the builder reaches this
    // photo (rgba empty until then), so a large set is never decoded at once.
    // The decoded picture is dropped after its analysis. Leaving the photo
    // empty reports it as unreadable.
    std::function<void(FaceBuilderPhoto&)> load;
};

enum class FacePhotoResult : uint8_t {
    Accepted,        // used (or usable) for the face
    NoFace,          // the detector found no face
    FaceTooSmall,    // face box narrower than FaceBuilderOptions::minFacePx (default kMinFacePx)
    TooBlurred,      // sharpness below FaceBuilderLimits::kMinSharpness
    TurnedTooFar,    // eye distance / box width below FaceBuilderLimits::kMinEyeRatio
    WeakRecognition, // recognizer output norm below FaceBuilderLimits::kMinNorm
    OtherPerson,     // a clear face of someone else than the photos' main person
    Unreadable,      // empty or inconsistent picture data
};
const char* facePhotoResultName(FacePhotoResult result);   // "accepted", "no face", ... (logs, tests)

// The photo checks. Sharpness is the identity path's measure (BeautySwapSharp.hlsl:
// variance x 1000 of the 4-neighbour Laplacian of gray over the centre 80 x 80
// of the ArcFace 112 crop). The eye ratio is the identity path's turn measure
// (eye distance over the face box width; frontal faces about 0.40-0.47). Both
// limits are the runtime's own "trustworthy observation" limits
// (FaceSwapTarget::Config minSharpness / minEyeRatio): a photo the live gate
// would not trust is not used. Measured on the test photos: sharp photos
// 1.1-18.6, motion-blurred stills 0.21, a sigma ~9 px blur 0.08; a face
// turned to yaw 0.24 has eye ratio 0.18, accepted turned faces 0.36-0.39.
// The face-size limit is the size from which the runtime learns a look: a
// donor photo with a 92 px face gives the same identity as the old builder
// did (cosine 1.000) and a swap that holds up in play; larger faces give a
// sharper source crop.
struct FaceBuilderLimits {
    static constexpr float kMinFacePx = 90.0f;
    static constexpr float kMinSharpness = 0.6f;
    static constexpr float kMinEyeRatio = 0.28f;
    static constexpr float kMinNorm = 18.0f;
    static constexpr float kClusterCosine = 0.45f;     // same person as the largest cluster's mean
    static constexpr float kDuplicateCosine = 0.95f;   // target positives closer than this are one look
    static constexpr float kSamePhotoCosine = 0.995f;  // donor photos closer than this are the same picture: one entry
    static constexpr size_t kMaxEntries = 16;          // donor pack entries
    static constexpr size_t kMaxPositives = 64;        // target profile positives
};

struct FacePhotoReport {
    std::string name;
    FacePhotoResult result = FacePhotoResult::Unreadable;
    float facePx = 0.0f;          // face box width, photo pixels
    float sharpness = 0.0f;
    float eyeRatio = 0.0f;
    float yaw = 0.0f, pitch = 0.0f;
    float norm = 0.0f;            // raw recognizer output length
    float clusterCosine = -2.0f;  // cosine to the accepted photos' mean (-2: not measured)
    bool mesh = false;            // the face mesh found the face (pack mesh points)
    bool stored = false;          // became a pack entry / a profile positive
    FaceSwapEmbedding embedding{};   // unit length when norm > 0
};

struct FaceBuilderOptions {
    std::filesystem::path modelFolder;   // where the models are; empty: the standard model folders
    ID3D12Device* device = nullptr;      // the caller's device; null: an own device on the default adapter
    bool replace = false;                // an existing pack / profile of that name is replaced (else an error)
    float minFacePx = FaceBuilderLimits::kMinFacePx;   // the face-size check
    // After every photo (done of total) with its result so far; clustering may
    // still turn an accepted photo into OtherPerson in the final report.
    std::function<void(size_t done, size_t total, const FacePhotoReport& photo)> progress;
    const std::atomic<bool>* cancel = nullptr;   // checked between photos
};

struct FaceBuildResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;
    std::vector<FacePhotoReport> photos;   // input order
    size_t accepted = 0;                   // photos of the face
    size_t stored = 0;                     // pack entries / profile positives written
    FaceSwapEmbedding identity{};          // donor: the source embedding (normalized mean of the accepted photos)
    std::filesystem::path output;
};

// Donor face: up to kMaxEntries entries, frontal first (more photos: the ones
// covering the widest yaw range), the same source embedding in every entry.
// Written to a temporary folder beside `packDirectory`, checked by loading it
// back, then renamed into place.
FaceBuildResult buildFaceSwapFacePack(const std::vector<FaceBuilderPhoto>& photos, const std::filesystem::path& packDirectory,
                                      const FaceBuilderOptions& options);
// Target profile: the accepted photos' embeddings without near-duplicates
// (at most kMaxPositives), no look-alikes, the default FaceSwapProfile
// thresholds. Written beside `profileFile` and renamed into place.
FaceBuildResult buildFaceSwapTargetProfile(const std::vector<FaceBuilderPhoto>& photos, const std::filesystem::path& profileFile,
                                           const FaceBuilderOptions& options);

// The pure steps, exposed for the unit tests.
// Sharpness of a 112 x 112 RGB8 crop (see FaceBuilderLimits).
float faceBuilderSharpness(const uint8_t* rgb112);
// Indices of the photos in the main person's cluster: seeded by the photo with
// the most neighbours at or above `threshold`, then every photo at or above
// `threshold` to the cluster's normalized mean (iterated until stable).
std::vector<size_t> faceBuilderCluster(const std::vector<FaceSwapEmbedding>& embeddings, float threshold);
// Up to `maxEntries` indices, the most frontal first; with more photos the set
// that spreads widest over yaw (farthest-point picks). Sorted by |yaw|.
std::vector<size_t> faceBuilderPickEntries(const std::vector<float>& yaw, size_t maxEntries);
// Up to `maxCount` indices, none closer than `duplicate` to another
// (farthest-point picks from the one nearest the mean).
std::vector<size_t> faceBuilderPickPositives(const std::vector<FaceSwapEmbedding>& embeddings, float duplicate, size_t maxCount);

} // namespace veyra::beauty
