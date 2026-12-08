#include "veyra/beauty/FaceSwapLooks.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <system_error>

namespace veyra::beauty {
namespace {

float cosine(const FaceSwapEmbedding& a, const FaceSwapEmbedding& b) {
    float dot = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) dot += a[i] * b[i];
    return std::clamp(dot, -1.0f, 1.0f);
}

constexpr char kMagic[4] = {'V', 'L', 'K', '1'};

// Thresholds of the identity step (see faceSwapIdentityStep).
constexpr float kMeanDecay = 0.7f;          // older embeddings fade: the template follows look changes
constexpr float kChainBreak = 0.25f;        // consecutive embeddings of different people sit below this
constexpr float kChainSame = 0.50f;         // ... of the same person (look changing) above this
constexpr float kLowScore = 0.10f;          // an uncovered face this far from every reference is someone else
constexpr float kVisibleForLow = 0.75f;     // ... judged only when the face is mostly visible
constexpr float kVisibleForBreak = 0.75f;   // a chain break (and each confirmation) counts only on a mostly
                                            // uncovered face: a mask put on in shot reads 0.6-0.7, an NPC 0.8+
constexpr float kVisibleForLearn = 0.60f;   // a look is learned only while mostly visible (not a full mask)
constexpr float kLearnFloor = 0.33f;        // the track must have matched the pack this well at some point
constexpr double kLearnAfterMs = 1000.0;    // and held the lock this long

} // namespace

bool faceSwapNormalize(const FaceSwapEmbedding& raw, FaceSwapEmbedding& out) {
    double n = 0.0;
    for (float v : raw) {
        if (!std::isfinite(v)) return false;
        n += double(v) * v;
    }
    if (n < 1e-12) return false;
    const float inv = float(1.0 / std::sqrt(n));
    for (size_t i = 0; i < raw.size(); ++i) out[i] = raw[i] * inv;
    return true;
}

float FaceSwapLooks::best(const FaceSwapEmbedding& normalized) const {
    float b = -1.0f;
    for (const auto& look : looks_) b = std::max(b, cosine(normalized, look.embedding));
    return b;
}

bool FaceSwapLooks::learn(const FaceSwapEmbedding& normalized, float bestReference) {
    if (std::max(bestReference, best(normalized)) >= kNovelBelow) return false;
    Look look{normalized, ++next_};
    if (looks_.size() < kMaxLooks) {
        looks_.push_back(look);
    } else {
        auto oldest = std::min_element(looks_.begin(), looks_.end(), [](const Look& a, const Look& b) { return a.order < b.order; });
        *oldest = look;
    }
    dirty_ = true;
    return true;
}

bool FaceSwapLooks::load(const std::filesystem::path& file, std::string& error) {
    looks_.clear();
    next_ = 0;
    dirty_ = false;
    std::error_code ec;
    if (!std::filesystem::exists(file, ec)) return true;   // nothing learned yet
    std::ifstream in(file, std::ios::binary);
    char magic[4] = {};
    uint32_t count = 0;
    if (!in.read(magic, 4) || std::memcmp(magic, kMagic, 4) != 0 || !in.read(reinterpret_cast<char*>(&count), 4) || count > kMaxLooks) {
        error = "learned looks file is not a version 1 file";
        return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
        Look look;
        if (!in.read(reinterpret_cast<char*>(look.embedding.data()), sizeof(float) * look.embedding.size())) {
            error = "learned looks file is truncated";
            looks_.clear();
            return false;
        }
        FaceSwapEmbedding n{};
        if (!faceSwapNormalize(look.embedding, n)) continue;
        look.embedding = n;
        look.order = ++next_;
        looks_.push_back(look);
    }
    return true;
}

bool FaceSwapLooks::save(const std::filesystem::path& file, std::string& error) {
    const auto temp = std::filesystem::path(file).concat(".tmp");
    {
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        std::vector<const Look*> ordered;
        for (const auto& look : looks_) ordered.push_back(&look);
        std::sort(ordered.begin(), ordered.end(), [](const Look* a, const Look* b) { return a->order < b->order; });
        const uint32_t count = uint32_t(ordered.size());
        out.write(kMagic, 4);
        out.write(reinterpret_cast<const char*>(&count), 4);
        for (const Look* look : ordered) out.write(reinterpret_cast<const char*>(look->embedding.data()), sizeof(float) * look->embedding.size());
        if (!out) { error = "learned looks could not be written"; return false; }
    }
    std::error_code ec;
    std::filesystem::rename(temp, file, ec);
    if (ec) {
        error = "learned looks could not be replaced: " + ec.message();
        std::filesystem::remove(temp, ec);
        return false;
    }
    dirty_ = false;
    return true;
}

FaceSwapIdentityStep faceSwapIdentityStep(FaceSwapIdentityTrack& track, const FaceSwapEmbedding& normalized,
                                          const std::function<float(const FaceSwapEmbedding&)>& referenceScore, float packScore,
                                          float learnedBest, float threshold, float visibility, double lockedForMs, double ptsMs) {
    FaceSwapIdentityStep step;
    step.chain = track.hasLast ? cosine(normalized, track.last) : 1.0f;
    const bool locked = lockedForMs >= 0.0;
    track.frame = referenceScore(normalized);
    // Template aggregation: the decayed mean of this track's embeddings is a
    // steadier identity than any single frame (pose, blur, expression).
    for (size_t i = 0; i < normalized.size(); ++i) track.mean[i] = track.mean[i] * kMeanDecay + normalized[i];
    track.meanWeight = track.meanWeight * kMeanDecay + 1.0f;
    FaceSwapEmbedding meanN{};
    track.aggregate = track.meanWeight >= 1.5f && faceSwapNormalize(track.mean, meanN) ? referenceScore(meanN) : -1.0f;
    track.effective = std::max(track.frame, track.aggregate);
    track.ptsMs = ptsMs;
    if (locked) {
        // A tracker id handed to another face: the embedding jumps to someone
        // else (chain break) while matching nothing, or an uncovered face
        // matches nothing at all. A covered face (mask, hands) or a gradual
        // look change keeps the lock.
        // The break opens a suspicion that each following result below the
        // threshold confirms; a covered face (visible share known and low)
        // never counts.
        const bool judgeable = visibility < 0.0f || visibility >= kVisibleForBreak;
        if (judgeable && track.frame < threshold && (step.chain < kChainBreak || track.breakStreak > 0)) ++track.breakStreak;
        else track.breakStreak = 0;
        track.lowStreak = track.frame < kLowScore && visibility >= kVisibleForLow ? track.lowStreak + 1 : 0;
        step.handoff = track.breakStreak >= 2 || track.lowStreak >= 3;
        if (!step.handoff) {
            step.learn = visibility >= kVisibleForLearn && step.chain >= kChainSame && track.bestPack >= std::max(threshold, kLearnFloor) &&
                         lockedForMs >= kLearnAfterMs && std::max(packScore, learnedBest) < FaceSwapLooks::kNovelBelow;
        }
    } else {
        track.breakStreak = track.lowStreak = 0;
    }
    if (step.handoff) {
        // The evidence so far belongs to the previous face.
        track.mean = normalized;
        track.meanWeight = 1.0f;
        track.aggregate = -1.0f;
        track.effective = track.frame;
        track.bestPack = packScore;
        track.breakStreak = track.lowStreak = 0;
    } else {
        track.bestPack = std::max(track.bestPack, packScore);
    }
    track.last = normalized;
    track.hasLast = true;
    return step;
}

} // namespace veyra::beauty
