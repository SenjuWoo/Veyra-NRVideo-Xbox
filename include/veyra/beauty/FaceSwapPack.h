#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace veyra::beauty {

// One pose of a face-swap pack: the source face (who replaces the target) and,
// in the older enroll.py packs (v5 / v6), the target face it was aligned and
// colour-matched to. Pixels are raw RGBA8 (sRGB), size x size, row-major top-down.
struct FaceSwapEntry {
    std::string name;                       // pose label (front, left45, ...)
    float yaw = 0.0f;                       // pose proxies of the crop (see FaceSwapGate.h)
    float pitch = 0.0f;
    std::vector<uint8_t> targetRgba;        // v5 / v6 only (empty in v8)
    std::vector<uint8_t> sourceRgba;
    std::array<float, 3> sourceMeanLinear{};   // mean of the centre face ellipse, sRGB-decoded (gain matching)
    // Source face landmarks in crop UV (right eye, left eye, nose, right mouth
    // corner, left mouth corner - image-left first), the runtime's landmark
    // affine targets. Zero when the pack predates them (box affine fallback).
    std::array<float, 10> sourceLandmarks{};
    bool hasLandmarks = false;
    // Delaunay warp: the 468 mesh points in crop UV and the enrolled triangulation
    // over them (corresponding runtime points come from the mesh landmarks buffer).
    std::vector<std::array<float, 2>> points;
    std::vector<std::array<uint32_t, 3>> triangles;
    bool hasTriangles() const { return !triangles.empty(); }
    std::array<float, 512> embedding{};     // target identity embedding (v5 / v6 only), L2-normalized
    bool hasEmbedding = false;
    std::array<float, 512> sourceEmbedding{};   // replacement-face embedding for the GAN swapper
    bool hasSourceEmbedding = false;
    std::vector<uint8_t> sourceFfhqRgba;        // 256x256 FFHQ-aligned source frame (UniFace conditioning)
    bool hasSourceFfhq = false;
};

// A pack directory (a donor face):
//   pack.txt       token manifest (magic, version, size, entries)
//   <entry files>  raw RGBA crops named in the manifest
// Packs live in the user's face-swap folder (<face-swap root>/<name>/) and never
// enter the source tree.
//
// Version 8 (the native face builder, FaceBuilder.h): the donor face only; who
// is replaced comes from a target profile (FaceSwapTarget.h). Whitespace
// separated tokens:
//   VEYRA_FACE_SWAP_PACK 8 <size> <count>
//   [model <label>]                         preferred swap network, optional
//   then <count> (1..16) entries, each
//   entry <name> <yaw> <pitch> <sourceFile> <ffhqFile>
//         <10 source landmark values, crop UV, image-left first>
//         <936 mesh point values: 468 x (u v), crop UV in -0.5..1.5>
//         <triangle count 0..1024> <3 indices < 468 per triangle>
//         <512 source embedding values>
// sourceFile is a size x size RGBA8 crop, ffhqFile a 256 x 256 RGBA8 FFHQ-aligned
// crop, both plain file names inside the pack folder. The source embedding (the
// donor's identity, the same vector in every entry) is re-normalized on load.
//
// Versions 5 and 6 (scripts/face-swap/enroll.py) also carry a default match
// value after the size and, per entry, the target crop and the target
// embedding (who to swap) before the source data; they keep loading as before.
struct FaceSwapPack {
    uint32_t size = 256;
    float defaultMatch = 0.45f;             // enrollment-measured identity threshold suggestion (v5 / v6; v8 keeps 0.45)
    std::string model;                      // preferred swap network (v8 "model" line; empty = automatic)
    std::vector<FaceSwapEntry> entries;
    bool hasEmbeddings() const {
        return !entries.empty() && entries.front().hasEmbedding;
    }
};

inline constexpr uint32_t kFaceSwapPackMaxEntries = 16;

// Strict load of versions 5, 6 and 8: every malformation is an error naming the
// file. Embeddings are re-normalized; a zero or non-finite embedding rejects
// the whole pack.
bool loadFaceSwapPack(const std::filesystem::path& directory, FaceSwapPack& out, std::string& error);

// Writes `pack` as version 8 into `directory` (which must exist): pack.txt plus
// <nn>-source.rgba and <nn>-ffhq.rgba per entry. Every entry needs a
// size x size source crop, a 256 x 256 FFHQ crop and a source embedding; at
// most kFaceSwapPackMaxEntries entries. Target data is not written.
bool saveFaceSwapPack(const std::filesystem::path& directory, const FaceSwapPack& pack, std::string& error);

// Cosine of two L2-normalized 512-d embeddings (inputs are normalized on load /
// by the scorer; the dot is clamped for display purposes).
float faceSwapCosine(const std::array<float, 512>& a, const std::array<float, 512>& b);

// Crop geometry shared by the enrollment tool and the runtime warp: the aligned
// crop is a square of this fraction of the detector box's long side, centred on
// the box centre and rotated so the eye line is level.
inline constexpr float kFaceSwapCropScale = 1.30f;

} // namespace veyra::beauty
