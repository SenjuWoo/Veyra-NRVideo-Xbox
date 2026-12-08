#pragma once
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
// has been the locked target (< 0 when it is not locked).
FaceSwapIdentityStep faceSwapIdentityStep(FaceSwapIdentityTrack& track, const FaceSwapEmbedding& normalized,
                                          const std::function<float(const FaceSwapEmbedding&)>& referenceScore, float packScore,
                                          float learnedBest, float threshold, float visibility, double lockedForMs, double ptsMs);

} // namespace veyra::beauty
