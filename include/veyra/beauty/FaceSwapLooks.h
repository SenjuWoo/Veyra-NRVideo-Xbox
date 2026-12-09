#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace veyra::beauty {

using FaceSwapEmbedding = std::array<float, 512>;

// L2-normalized copy of a recognizer output; false for a zero / non-finite one.
bool faceSwapNormalize(const FaceSwapEmbedding& raw, FaceSwapEmbedding& out);

// Learned looks of the target: identity embeddings captured while a lock is
// carried through a look change the pack never saw (glasses, a new haircut or
// colour, weight, makeup, scene light), so the same character in that look
// locks again after a cut or a reload. Persisted per pack (learned-looks.bin
// in the pack folder; delete the file to forget them).
class FaceSwapLooks {
public:
    static constexpr size_t kMaxLooks = 24;
    // A capture this close to a known reference adds nothing new.
    static constexpr float kNovelBelow = 0.70f;
    // A learned look counts for a fresh lock only from this cosine (pack
    // references keep the user's threshold): a learned look is one image of
    // one scene, so it must match more tightly than the curated pack.
    static constexpr float kMatchFloor = 0.45f;

    void clear() { looks_.clear(); dirty_ = false; }
    size_t size() const { return looks_.size(); }
    // Best cosine vs the learned looks (normalized input); -1 when empty.
    float best(const FaceSwapEmbedding& normalized) const;
    // Adds a normalized capture when it is novel against `bestReference` (the
    // pack's best cosine for it) and the learned looks; the oldest look goes
    // at capacity. True when added.
    bool learn(const FaceSwapEmbedding& normalized, float bestReference);
    bool load(const std::filesystem::path& file, std::string& error);
    bool save(const std::filesystem::path& file, std::string& error);   // atomic replace
    bool dirty() const { return dirty_; }

private:
    struct Look { FaceSwapEmbedding embedding{}; uint64_t order = 0; };
    std::vector<Look> looks_;
    uint64_t next_ = 0;
    bool dirty_ = false;
};

// Identity evidence for one tracked face, updated per recognizer result.
struct FaceSwapIdentityTrack {
    FaceSwapEmbedding mean{};      // decayed sum of normalized embeddings (template aggregation)
    float meanWeight = 0.0f;
    FaceSwapEmbedding last{};      // last normalized embedding (continuity chain)
    bool hasLast = false;
    float frame = -1.0f;           // reference score of the last embedding
    float aggregate = -1.0f;       // reference score of the aggregated template
    float effective = -1.0f;       // what the gate sees: max(frame, aggregate)
    float bestPack = -1.0f;        // best pack-only score this track ever reached
    int breakStreak = 0, lowStreak = 0;
    bool breakUnknown = false;   // the open break streak saw an unknown visible share
    double ptsMs = 0.0;            // media time of the last result
};

struct FaceSwapIdentityStep {
    float chain = 1.0f;     // cosine to the previous embedding of this track
    bool handoff = false;   // the locked track now shows someone else: unlock
    bool learn = false;     // the locked track shows the target in a new look: learn it
};

// One recognizer result for a track. `referenceScore` scores a normalized
// embedding against the pack and the learned looks (gated), `packScore` the
// pack alone. `visibility`: visible share of the locked face's inner region
// from the occlusion masks (-1 unknown). `lockedForMs`: how long this track
// has been the locked target (< 0 when it is not locked). `sceneChange`: the
// tracker saw what a handoff needs (the locked box jumped or resized like a
// cut, or another face came close) since the last result. Without it the same
// face is being followed continuously, so only sustained evidence unlocks: a
// profile, motion blur or harsh light can drop single scores to ~0.
FaceSwapIdentityStep faceSwapIdentityStep(FaceSwapIdentityTrack& track, const FaceSwapEmbedding& normalized,
                                          const std::function<float(const FaceSwapEmbedding&)>& referenceScore, float packScore,
                                          float learnedBest, float threshold, float visibility, double lockedForMs, double ptsMs,
                                          bool sceneChange = true, bool mayHandOff = true);
// mayHandOff=false (no other face in the picture): the locked face is never
// judged to be someone else; recognition drops on game faces (light, angle)
// must not switch the swap off when there is nobody else it could be.


// ---- Head shape transfer -------------------------------------------------
// A swap network replaces the inner face only: the jaw, chin and cheek outline
// stay the target's (a strong game jaw under someone else's features). The
// paste therefore warps the target's outline toward the donor's proportions.
// Both outlines are measured the same way - the face parser's face classes in
// the swap template - so the comparison has no modality bias: the donor from
// its enrolled crop at load, the target from the network queue's parser runs
// (frontal, unoccluded ones). The ratio per row is applied to the live face
// mesh's outline in the paste, so a heavier or thinner target scales the
// donor's shape with it.
inline constexpr int kShapeRows = 64;              // profile rows over template y in [kShapeY0, kShapeY1]
inline constexpr float kShapeY0 = 0.30f, kShapeY1 = 1.0f;
inline constexpr int kShapeBins = 16;              // ratio bins handed to the paste (4 rows each)

struct FaceSwapShapeProfile {
    std::array<float, kShapeRows> left{}, right{};  // template uv of the outermost face pixel per row
    std::array<uint8_t, kShapeRows> valid{};
    float chin = -1.0f;                             // template y of the chin (lowest face pixel under the mouth)
    float cx = 0.5f;                                // the centre column the rows were scanned from
};
// Width of row r from its wider side (2 x the larger half around cx): hair
// over one cheek or jaw only ever narrows a side, so the uncovered side wins.
inline float faceSwapShapeWidth(const FaceSwapShapeProfile& p, int r) {
    const auto i = size_t(r);
    return 2.0f * std::max(p.right[i] - p.cx, p.cx - p.left[i]);
}
// Template y of profile row r (its centre).
inline float faceSwapShapeRowY(int r) { return kShapeY0 + (float(r) + 0.5f) * (kShapeY1 - kShapeY0) / float(kShapeRows); }
// Profile from a square face map (`isFace(x, y)`, side x side, template space):
// per row the face run through the centre column `cx` (gaps up to 3 % of the
// side bridged), the chin from the column band under `mouthY`. Same rules as
// shaders/BeautySwapMaskResolve.hlsl mode 4.
FaceSwapShapeProfile faceSwapShapeProfile(const std::function<bool(int, int)>& isFace, int side, float cx, float mouthY);
// A frontal, symmetric profile (the reference only takes those): mean centre
// offset over the mid rows below 10 % of the half width.
bool faceSwapShapeFrontal(const FaceSwapShapeProfile& p, float cx);

// The target's reference outline: running means per row over accepted profiles.
struct FaceSwapShapeReference {
    std::array<double, kShapeRows> width{};
    std::array<uint32_t, kShapeRows> count{};
    double chin = 0.0;
    uint32_t chinCount = 0, samples = 0;
    static constexpr uint32_t kMaxSamples = 60;    // then frozen: one calibration per pack and session
    static constexpr uint32_t kMinSamples = 6;
    bool add(const FaceSwapShapeProfile& p);       // false when full or the profile has too few rows
    bool ready() const { return samples >= kMinSamples; }
    void clear() { *this = FaceSwapShapeReference{}; }
};

struct FaceSwapShapeRatios {
    std::array<float, kShapeBins> width{};          // donor / target outline width per bin (1 = unchanged)
    float chin = 1.0f;                              // donor / target mouth-to-chin length
    bool valid = false;
};
// Ratios of the donor's outline shape to the target reference: each profile's
// widths relative to its widest cheek row (above the mouth), jaw rows compared
// at the same fraction of the mouth-to-chin span; smoothed over rows, gaps
// filled from the nearest measured row, clamped to [0.70, 1.03] (width) and
// [0.85, 1.20] (chin length per cheek width) so a hair-covered donor cheek
// cannot collapse a face. Cheeks stay ~1; a tapered donor jaw narrows the
// target's jaw and a pointed donor chin lengthens and narrows its chin.
FaceSwapShapeRatios faceSwapShapeRatios(const FaceSwapShapeProfile& donor, const FaceSwapShapeReference& target, float mouthY);

// Feature layout transfer ("composition"): the swap network keeps the target's
// eye spacing, brow line, nose size and mouth placement, so the swapped face
// still sits on the target's proportions. The face parser (BiSeNet classes)
// measures where those features are, on the donor crop once and on uncovered
// frontal target crops (averaged, then frozen with the head-shape reference);
// the swapped face is then warped (BeautySwapPost.hlsl) so each feature lands
// where the donor's would be. Fixed averages, so the live expression (a smile,
// a blink) still comes through. Template uv throughout.
inline constexpr int kLayoutFeatures = 6;       // brow L, brow R, eye L, eye R, nose, mouth (image sides of the centre column)
inline constexpr int kLayoutSums = 5;           // texels, sum x, sum y, sum x^2, sum y^2 (BeautySwapMaskResolve.hlsl mode 4)
inline constexpr int kLayoutGrid = 256;         // the grid the sums are taken on
inline constexpr int kLayoutMaxAnchors = 24;
// Parser class (CelebAMask-HQ / BiSeNet) at template x -> feature, -1 none.
int faceSwapLayoutFeature(int parserClass, float x, float cx);

struct FaceSwapLayout {
    struct Feature { float mx = 0, my = 0, sx = 0, sy = 0; bool valid = false; };
    std::array<Feature, kLayoutFeatures> f{};
    bool valid() const;                          // eyes, nose and mouth found
};
// From the raw sums (kLayoutFeatures x kLayoutSums, uv units).
FaceSwapLayout faceSwapLayoutFromSums(const float* sums);
// Sums over a square class map (`classAt(x, y)`, side x side, template space),
// sampled on the kLayoutGrid grid exactly as the GPU pass does.
std::array<float, kLayoutFeatures * kLayoutSums> faceSwapLayoutSums(const std::function<int(int, int)>& classAt, int side, float cx);

struct FaceSwapLayoutReference {
    std::array<FaceSwapLayout::Feature, kLayoutFeatures> sum{};
    std::array<uint32_t, kLayoutFeatures> count{};
    uint32_t samples = 0;
    bool add(const FaceSwapLayout& l);           // false when it is not valid
    FaceSwapLayout mean() const;
    void clear() { *this = FaceSwapLayoutReference{}; }
};

// The warp handed to the paste: Gaussian RBF anchors at the donor's feature
// points (centre and extents), each carrying (donor - target), solved so the
// field hits every anchor exactly; it falls to zero away from the features.
// The swapped face is read at uv - strength x D(uv).
struct FaceSwapLayoutWarp {
    uint32_t count = 0;
    std::array<std::array<float, 4>, kLayoutMaxAnchors> anchor{};   // x, y, weight x, weight y
    float sigma = 0.045f;
    float maxShift = 0.0f;                       // largest anchor displacement (diagnostics)
    bool valid = false;
};
// Feature sizes are clamped to 0.7 .. 1.4 x the target's; shifts to 0.030 uv
// across and 0.012 uv down the face, where they also count only a third.
FaceSwapLayoutWarp faceSwapLayoutWarp(const FaceSwapLayout& donor, const FaceSwapLayout& target);
std::array<float, 2> faceSwapLayoutDisplacement(const FaceSwapLayoutWarp& w, float x, float y);

} // namespace veyra::beauty
