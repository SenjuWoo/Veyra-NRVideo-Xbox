#pragma once
#include "veyra/beauty/FaceSwapLooks.h"
#include "veyra/beauty/FaceSwapPack.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace veyra::beauty {

// Who to swap: galleries of unit-length recognizer embeddings plus calibrated
// thresholds. Scores are the best cosine over a gallery.
struct FaceSwapProfile {
    std::vector<FaceSwapEmbedding> positive;   // looks of the target
    std::vector<FaceSwapEmbedding> negative;   // known look-alikes (never the target)
    float strong = 0.40f;   // positive score: one observation at or above locks
    float accept = 0.30f;   // positive score that counts for the target
    float reject = 0.18f;   // a trustworthy observation at or below counts against
    float margin = 0.05f;   // positive - negative needed for strong / accept
    float alike = 0.45f;    // negative score that marks a known look-alike
};

// Profile file (target.vprof in a pack directory, next to pack.txt), packed
// little-endian: "VPRF", u32 version (1), u32 positives, u32 negatives, f32
// strong, accept, reject, margin, alike, then the positive and the negative
// embeddings, 512 f32 each. Strict load: magic, version, counts (positives
// 1..4096, negatives 0..4096), the exact file size and finite values are
// checked; every embedding is re-normalized to unit length (a zero one rejects
// the file).
bool loadFaceSwapProfile(const std::filesystem::path& path, FaceSwapProfile& out, std::string& error);
bool saveFaceSwapProfile(const std::filesystem::path& path, const FaceSwapProfile& profile, std::string& error);

// One recognizer result for one track.
struct FaceSwapObservation {
    uint32_t trackId = 0;
    FaceSwapEmbedding embedding{};   // unit length
    float norm = 0.0f;       // length of the raw recognizer output (low on non-faces)
    float sharpness = 0.0f;  // Laplacian variance of the crop (x1000)
    float eyeRatio = 0.0f;   // eye distance / face box width (small on profiles)
    float facePx = 0.0f;     // face box width in source pixels
    // Lowest share of the face the swap's occlusion mask saw between the request
    // and this result (FaceSwapEngine::faceVisibility of the locked face); -1:
    // unknown (no masks, no swap output, another track), read as not occluded.
    float visibility = -1.0f;
    double ptsMs = 0.0;
};

// What one observation said about its track (see FaceSwapTarget::observe).
enum class FaceSwapVerdict : uint8_t { Neutral, Strong, Accept, Reject, Break, LookAlike };
enum class FaceSwapTargetState : uint8_t { NoFaces, Searching, Locked };

struct FaceSwapTargetDecision {
    uint32_t lockedId = 0;          // 0: nobody
    FaceSwapTargetState state = FaceSwapTargetState::NoFaces;
    float score = -1.0f;            // locked track's last positive score
    float evidence = 0.0f;          // locked track's evidence
    float bestScore = -1.0f;        // best last positive score among present tracks (status: "why not")
    uint32_t faces = 0;             // present tracks
};

// Decides which tracked face is the swap target from recognizer observations.
// Every observation moves its track's evidence: a clear match adds, a
// trustworthy clear miss subtracts, a known look-alike or a chain break (the
// tracker handed the id to another face) drops it at once. Uncertain results
// (profiles, blur, tiny or non-face crops) change nothing, so a target turning
// away keeps its lock while a stranger never builds one. The track with enough
// evidence holds the lock; another takes it only with a clear lead, which keeps
// two similar faces from trading the lock back and forth. Pure CPU logic, unit
// tested and replayed against recorded traces.
class FaceSwapTarget {
public:
    struct Config {
        float evidenceMax = 4.0f;     // clamp
        float lockAt = 2.0f;          // evidence a track needs to be lockable
        float switchLead = 1.0f;      // another track takes the lock only when this far ahead
        float minNorm = 16.0f, minEyeRatio = 0.28f, minSharpness = 0.6f, minFacePx = 28.0f;   // "trustworthy" observation
        float chainBreak = 0.25f;     // cosine to the track's previous embedding below this = another face
        float alikeMargin = -0.10f;   // positive - negative at or below this (with negative >= alike) = look-alike
        double holdMs = 0.0;          // the lock survives its track missing from `present` this long
        double forgetMs = 30000.0;    // a track not seen this long is dropped
        double verifyLockedMs = 50.0, verifiedMs = 250.0, rejectedMs = 1000.0;   // re-score cadences (schedule)
        // After the k-th negative verdict in a row (Reject, Break, LookAlike) a
        // track decided against waits min(rejectedMs, backoffMs x 2^(k-1)).
        double backoffMs = 125.0;
        // Occlusion is a drop against the lock's own visibility baseline (the
        // running mean of the visibility seen with its Strong / Accept results
        // since it was locked): the locked track's Reject / Break counts as
        // Neutral while the swap's occlusion mask saw less than occludedRatio x
        // that baseline - once it has occludedBaselineMin samples, and only when
        // no re-check (requestRecheck) was raised for the track since its last
        // Strong / Accept. A covered face is not evidence against the lock; a
        // look-alike always is, and unknown visibility is never occluded. 0.75:
        // a masked face reads 0.64 x baseline (high) / 0.12 x (low) in the
        // swap-occlusion case, while turned and restyled faces on footage stay
        // mostly above it.
        float occludedRatio = 0.75f;
        uint32_t occludedBaselineMin = 3;
        size_t maxTracks = 64;
    };
    struct Scores { float positive = -1.0f, negative = 0.0f; };

    void setProfile(std::shared_ptr<const FaceSwapProfile> profile);   // also reset()
    void configure(const Config& config) { config_ = config; }
    const Config& config() const { return config_; }
    void setStrictness(float offset) { strictness_ = offset; }   // added to profile strong and accept (user slider)
    void reset();                          // cut, seek, profile change: all evidence gone
    // Max cosine over each gallery; positive = -1 without positives, negative = 0 without negatives.
    Scores score(const FaceSwapEmbedding& embedding) const;
    FaceSwapVerdict observe(const FaceSwapObservation& observation);
    // `present`: ids of the tracks on screen now (duplicates and 0 ignored).
    const FaceSwapTargetDecision& update(std::span<const uint32_t> present, double ptsMs);
    const FaceSwapTargetDecision& decision() const { return decision_; }
    // Track ids to score next, most urgent first, at most `budget`.
    void schedule(std::span<const uint32_t> present, double ptsMs, size_t budget, std::vector<uint32_t>& out) const;
    // The track jumped (a cut the tracker did not see, an id handed to another
    // face): score it first in the next request, whatever its cadence. Pending
    // until a result of a request made at or after `ptsMs` arrives.
    void requestRecheck(uint32_t trackId, double ptsMs);
    bool recheckPending(uint32_t trackId) const;
    // The verdict of the track's last observation; false when it was never scored.
    bool lastVerdict(uint32_t trackId, FaceSwapVerdict& verdict) const;
    // The occlusion test of the track's last observation: the lock's visibility
    // baseline it was held against (-1: not the lock, or too few samples) and
    // whether it counted as occluded. False when it was never scored.
    bool lastOcclusion(uint32_t trackId, float& baseline, bool& occluded) const;
    // The lock's visibility baseline now (-1 below occludedBaselineMin samples).
    float visibilityBaseline() const;
    // Cosine of `embedding` to the track's chain reference (its previous
    // embedding); -2 without one (diagnostics).
    float chain(uint32_t trackId, const FaceSwapEmbedding& embedding) const;
    uint32_t newestKnownId() const { return newestId_; }   // highest track id seen by observe()/update(); 0 after reset()
    float evidence(uint32_t trackId) const;                // 0 for unknown tracks
    // The track's last positive score; false when it was never scored (diagnostics).
    bool lastScore(uint32_t trackId, float& positive) const;

private:
    struct Track {
        uint32_t id = 0;
        float e = 0.0f;              // evidence, clamped to +-evidenceMax
        float sp = -1.0f;            // last positive score
        bool hasLast = false;
        bool scored = false;
        uint32_t n = 0;              // observations
        uint32_t negatives = 0;      // consecutive negative verdicts (backoff)
        FaceSwapVerdict verdict = FaceSwapVerdict::Neutral;   // last verdict
        double lastSeenMs = 0.0;
        double lastScoredMs = 0.0;
        double recheckMs = -1.0;     // requestRecheck time (pending while lastScoredMs < it)
        bool jumped = false;         // a re-check was raised since the last Strong / Accept
        float lastBase = -1.0f;      // baseline the last observation was held against
        bool lastOccluded = false;   // the last observation counted as occluded
        FaceSwapEmbedding last{};    // previous embedding (chain-break test)
    };
    Track* find(uint32_t id);
    const Track* find(uint32_t id) const;
    Track& touch(uint32_t id, double ptsMs);

    std::shared_ptr<const FaceSwapProfile> profile_;
    Config config_{};
    float strictness_ = 0.0f;
    std::vector<Track> tracks_;
    uint32_t lockedId_ = 0;
    uint32_t newestId_ = 0;
    // Visibility baseline of the lock (reset when the lock changes track).
    double baseSum_ = 0.0;
    uint32_t baseCount_ = 0;
    FaceSwapTargetDecision decision_{};
};

} // namespace veyra::beauty
