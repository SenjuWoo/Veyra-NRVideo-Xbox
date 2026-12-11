#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace veyra::beauty {

// Face-swap GAN model contracts (what the swap engine feeds each model and how
// it reads the result). Values follow FaceFusion's face_swapper model set
// (facefusion/processors/modules/face_swapper/core.py, 3.9) and the model
// graphs themselves (input/output names and shapes read from the files).
// The models are optional run-time files, never part of the source tree.
enum class SwapModelKind : uint8_t { HyperSwap, InSwapper, SimSwap, UniFace };

// Conditioning the "source" input receives.
enum class SwapConditioning : uint8_t {
    NormedEmbedding,      // L2-normalized ArcFace embedding (HyperSwap)
    EmapEmbedding,        // normalized embedding x the model's emap initializer, renormalized (InSwapper)
    ConvertedEmbedding,   // embedding through arcface_converter_simswap, normalized (SimSwap)
    SourceFrame,          // the FFHQ-aligned source face picture, [0,1] RGB NCHW (UniFace)
};

// Alignment templates (5 points, normalized fractions of the crop):
// image-left eye, image-right eye, nose tip, image-left / image-right mouth corner.
enum class SwapTemplate : uint8_t { Arcface128, Arcface112V1, Ffhq512 };

struct SwapModelContract {
    SwapModelKind kind = SwapModelKind::HyperSwap;
    const wchar_t* file = L"";          // model file name
    const char* label = "";             // UI / log name
    uint32_t size = 256;                // square crop side
    SwapTemplate alignment = SwapTemplate::Arcface128;
    std::array<float, 3> mean{};        // input (x - mean) / std per RGB channel, x in [0,1]
    std::array<float, 3> stddev{1, 1, 1};
    bool denormalizeOutput = false;     // output * std + mean (HyperSwap, UniFace); else output is [0,1]
    SwapConditioning conditioning = SwapConditioning::NormedEmbedding;
    bool hasMask = false;               // second output "mask" [1,1,S,S] (HyperSwap)
    // DirectML partition fusion. HyperSwap's fused graph returns garbled faces
    // for some targets (game renders with dark, high-contrast skin) while the
    // CPU provider and the unfused DirectML graph agree (ORT 1.24.4 DirectML,
    // RTX 4080 SUPER; swap-dump gpuVsCpu 0.048 fused vs 0.006 unfused).
    bool dmlGraphFusion = true;
};

// Every supported model, in automatic-pick priority order (best first).
const std::vector<SwapModelContract>& faceSwapModelContracts();
// Contract by model label or file stem ("hyperswap_1a_256", "inswapper", ...); null when unknown.
const SwapModelContract* faceSwapModelByName(std::string_view name);
// The template points scaled to a square crop of `size` pixels (plain multiply,
// FaceFusion warp_template_norm).
std::array<std::array<float, 2>, 5> faceSwapTemplatePoints(SwapTemplate alignment, float size);

// Model folders searched (user data models first; then the installed runtime,
// the package-root runtime_local, the dev tree and models/ beside the exe).
std::vector<std::filesystem::path> faceSwapModelFolders();
std::filesystem::path findFaceSwapModelFile(const wchar_t* file);
// The swapper to use: `preferred` (a contract label or file stem, "auto"/empty
// for the priority order) when its file exists, else the first present model.
const SwapModelContract* pickFaceSwapModel(std::string_view preferred, std::filesystem::path& fileOut,
                                           const std::vector<const SwapModelContract*>& exclude = {});
// ArcFace recognition model (w600k_r50 preferred under either published name,
// w600k_mbf accepted); faceRecognitionModelNames() is the order tried.
std::filesystem::path findFaceRecognitionModel();
const std::vector<const wchar_t*>& faceRecognitionModelNames();
// Occlusion (XSeg) and face-parser (BiSeNet) models, newest first.
const std::vector<const wchar_t*>& faceOccluderModelNames();
const std::vector<const wchar_t*>& faceParserModelNames();
// Where the one-click model download puts the files: VEYRA_FACE_SWAP_MODELS
// when set (tests), else the user data models folder. Both are searched first
// by faceSwapModelFolders().
std::filesystem::path faceSwapModelDownloadFolder();
// SimSwap's embedding converter (arcface_converter_simswap / crossface_simswap).
std::filesystem::path findSimSwapConverterModel();
// YuNet face detector (the beauty node's model).
std::filesystem::path findFaceDetectorModel();

// Reads InSwapper's 512x512 embedding map (the graph's last initializer) from
// the model file. Minimal protobuf walk; float and float16 payloads.
bool loadInSwapperEmap(const std::filesystem::path& modelPath, std::vector<float>& out);
// latent = normalize(normalize(embedding) . emap) (insightface INSwapper.get()).
bool projectInSwapperEmbedding(const std::array<float, 512>& embedding, const std::vector<float>& emap,
                               std::array<float, 512>& out);

// Face-swap packs root: VEYRA_FACE_SWAP_DIR when set (tests), else
// runtime_local/face-swap under the user data directory.
std::filesystem::path faceSwapPackRoot();
// Target profiles (<name>.vprof): the user's in <pack root>/targets, the
// built-in ones in face-swap/targets beside the executable and under the
// application root. faceSwapTargetFolders() is the search order (user first).
std::filesystem::path faceSwapUserTargetFolder();
std::vector<std::filesystem::path> faceSwapBuiltinTargetFolders();
std::vector<std::filesystem::path> faceSwapTargetFolders();
// Counts every pack or target profile written by this process (the face
// builder). The graph reloads its pack and profile when it changes, so a face
// rebuilt under the name in use takes effect at once.
uint64_t faceSwapContentGeneration();
void faceSwapContentChanged();
// "targets" is the user's target-profile folder inside the pack root: no pack
// may take that name.
bool faceSwapPackNameReserved(const std::string& name);

// An environment variable's value (empty when unset); the swap's test and tuning overrides.
std::string faceSwapEnv(const char* name);
std::filesystem::path faceSwapEnvPath(const wchar_t* name);

} // namespace veyra::beauty
