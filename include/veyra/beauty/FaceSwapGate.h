#pragma once
#include "veyra/beauty/FaceSwapPack.h"

#include <array>
#include <cstdint>
#include <vector>

namespace veyra::beauty {

// Crop geometry shared by the face builder, the swap engine and the tests.
// Who is swapped is decided in FaceSwapTarget.h.

// Nearest enrolled entry to a pose, and its distance (0 = exact pose match).
int pickFaceSwapEntry(const FaceSwapPack& pack, float yaw, float pitch, float& distanceOut);

// 1 at distance 0, fading linearly to 0 at maxPose (and 0 beyond).
float faceSwapPoseFade(float distance, float maxPose);

// Affine (m00, m01, m10, m11, tx, ty) mapping a node pixel to pack-crop UV:
// uv = M * p + t. The crop is the kFaceSwapCropScale square around the box
// centre with the eye line levelled; (cosRoll, sinRoll) is the tracker's eye
// line direction. Pure function, unit tested against the pack crop.
std::array<float, 6> faceSwapAffine(float cx, float cy, float hw, float hh, float cosRoll, float sinRoll,
                                    float nodeWidth, float nodeHeight);

// Landmark-fitted affine: the exact 3-point fit (image-left eye, image-right
// eye, mouth centre) from live node pixels to enrolled crop UV, in the same
// output convention as faceSwapAffine. False when the live points are
// degenerate (collinear); the caller falls back to the box affine.
bool faceSwapLandmarkAffine(const std::array<std::array<float, 2>, 3>& livePx,
                            const std::array<std::array<float, 2>, 3>& srcUv,
                            std::array<float, 6>& out);

// Similarity warp from the two eyes (rotation + uniform scale + translation):
// preserves the source face's proportions instead of stretching it onto the
// target's, at the cost of the mouth landing by proportion rather than exactly.
// Same output convention. False for degenerate eye segments.
bool faceSwapSimilarityAffine(const std::array<float, 2>& liveLeft, const std::array<float, 2>& liveRight,
                              const std::array<float, 2>& srcLeft, const std::array<float, 2>& srcRight,
                              std::array<float, 6>& out);

// Central-face ellipse (centre x/y, radii x/y) in crop UV from the enrolled
// landmarks: eyes and mouth corners plus the nose position.
std::array<float, 4> faceSwapEllipse(const std::array<float, 10>& landmarks);

// MediaPipe 468 outline subset in runtime shapes order (contour, outer lips,
// left eye, right eye, left brow, right brow) - must match kOutline in
// shaders/BeautyMeshDecode.hlsl and K_OUTLINE in the former enrollment script.
inline constexpr std::array<uint16_t, 108> kFaceSwapOutline = {
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
    150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
    276, 283, 282, 295, 285, 336, 296, 334, 293, 300,
    46, 53, 52, 65, 55, 107, 66, 105, 63, 70,
};

// Least-squares affine (same output convention) over corresponding point sets
// (live node pixels -> enrolled crop UV). Robust to per-point detector noise
// and centroid bias, unlike an exact 3-point fit. False when degenerate.
bool faceSwapFitAffine(const std::vector<std::array<float, 2>>& livePx,
                       const std::vector<std::array<float, 2>>& srcUv,
                       std::array<float, 6>& out);

// InsightFace arcface_dst (utils/face_align.py): the canonical alignment
// template both the buffalo_l recognition embeddings and the GAN swapper were
// trained with. Order: image-left eye, image-right eye, nose tip, image-left
// mouth corner, image-right mouth corner. Scaled to `size` (112 or 128; the
// 128 template adds the 8px-ratioshift of estimate_norm).
std::array<std::array<float, 2>, 5> faceSwapTemplate(float size);

// FaceFusion FFHQ template (normalized fractions) scaled to `size` - the
// alignment UniFace was trained with.
std::array<std::array<float, 2>, 5> faceSwapFfhqTemplate(float size);

// Least-squares similarity (rotation + uniform scale + translation, no shear)
// mapping live pixels to destination pixels, Procrustes fit. Same output
// convention. False for degenerate point sets.
bool faceSwapFitSimilarity(const std::vector<std::array<float, 2>>& livePx,
                           const std::vector<std::array<float, 2>>& dstPx,
                           std::array<float, 6>& out);

// The five template landmarks in node pixels from a 468-point snapshot:
// eye centres from the eye-ring extremes (subject-right ring = image-left
// eye), canonical nose tip (1) and mouth corners (61 image-left, 291 image-right).
bool faceSwapLiveFive(const std::vector<std::array<float, 2>>& landmarks468, float nodeWidth, float nodeHeight,
                      std::array<std::array<float, 2>, 5>& out);

} // namespace veyra::beauty
