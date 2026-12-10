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

// Profile file (<name>.vprof in a targets folder - <face-swap root>/targets/
// for the user's, <application root>/face-swap/targets/ for the built-in ones -
// or target.vprof in an older pack directory, next to pack.txt), packed
// little-endian: "VPRF", u32 version (1), u32 positives, u32 negatives, f32
// strong, accept, reject, margin, alike, then the positive and the negative
// embeddings, 512 f32 each. Strict load: magic, version, counts (positives
// 1..4096, negatives 0..4096), the exact file size and finite values are
// checked; every embedding is re-normalized to unit length (a zero one rejects
// the file).
bool loadFaceSwapProfile(const std::filesystem::path& path, FaceSwapProfile& out, std::string& error);
bool saveFaceSwapProfile(const std::filesystem::path& path, const FaceSwapProfile& profile, std::string& error);

// Target profile names follow the pack name rules: [A-Za-z0-9_-]{1,64}.
bool faceSwapTargetNameValid(const std::string& name);

// Who the graph swaps, resolved in this order:
//   1. the selected profile `<name>.vprof` in the first of `targetFolders` that
//      has one (the user's targets folder, then the built-in one);
//   2. target.vprof inside the donor pack folder (existing packs);
//   3. the pack's own target embeddings (v5 / v6 packs) at the default thresholds;
//   4. none: the swap never locks ("no target").
// A file that exists but fails to load is skipped with a warning.
struct FaceSwapProfileChoice {
    std::shared_ptr<const FaceSwapProfile> profile;   // null: no target
    std::string source;                               // what it came from (log / status)
    bool fromPack = false;                            // the donor pack's own target data (packs made before target profiles)
    std::vector<std::string> warnings;
};
FaceSwapProfileChoice resolveFaceSwapProfile(const std::string& targetName, const std::vector<std::filesystem::path>& targetFolders,
                                             const std::filesystem::path& packDirectory, const FaceSwapPack& pack);

// One recognizer result for one track.
struct FaceSwapObservation {
    uint32_t trackId = 0;
    FaceSwapEmbedding embedding{};   // unit length
    float norm = 0.0f;       // length of the raw recognizer output (low on non-faces)
    float sharpness = 0.0f;  // Laplacian variance of the crop (x1000)
    float eyeRatio = 0.0f;   // eye distance / face box width (small on profiles)
    float facePx = 0.0f;     // face box width in source pixels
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
//
// Session look learning: while a track holds the lock at full evidence, an
// observation that counts for it (Strong or Accept) with a positive score in
// [learnMin, learnNovel) - a look the profile knows only loosely -, a clear
// margin over the look-alikes and a clean, frontal, sharp, large crop joins the
// session's positives (at most learnMax, the oldest replaced). Those looks are
// never saved; they go with the profile (setProfile) and with resetSession(),
// not with reset() (a cut or seek restarts the tracks, the session goes on).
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
        size_t maxTracks = 64;
        // Session look learning (see the class comment); learnMax 0 turns it off.
        size_t learnMax = 16;
        bool learnReplace = true;     // at learnMax the oldest learned look goes (false: learning stops)
        float learnMin = 0.34f, learnNovel = 0.60f, learnMargin = 0.10f;
        float learnNorm = 18.0f, learnSharpness = 2.0f, learnEyeRatio = 0.33f, learnFacePx = 90.0f;
    };
    struct Scores { float positive = -1.0f, negative = 0.0f; };

    void setProfile(std::shared_ptr<const FaceSwapProfile> profile);   // also resetSession()
    void configure(const Config& config) { config_ = config; }
    const Config& config() const { return config_; }
    void setStrictness(float offset) { strictness_ = offset; }   // added to profile strong and accept (user slider)
    void reset();                          // cut, seek, tracker reset: all evidence gone (learned looks stay)
    void resetSession();                   // reset() and the session's learned looks
    // Max cosine over each gallery (the session's learned looks count as
    // positives); positive = -1 without positives, negative = 0 without negatives.
    Scores score(const FaceSwapEmbedding& embedding) const;
    size_t learnedLooks() const { return learned_.size(); }
    uint64_t learnedTotal() const { return learnedTotal_; }   // looks learned since the last resetSession()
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
        FaceSwapEmbedding last{};    // previous embedding (chain-break test)
    };
    Track* find(uint32_t id);
    const Track* find(uint32_t id) const;
    Track& touch(uint32_t id, double ptsMs);

    std::shared_ptr<const FaceSwapProfile> profile_;
    Config config_{};
    float strictness_ = 0.0f;
    std::vector<FaceSwapEmbedding> learned_;   // session looks (bounded by learnMax)
    size_t learnedNext_ = 0;                   // ring position of the oldest look once full
    uint64_t learnedTotal_ = 0;
    std::vector<Track> tracks_;
    uint32_t lockedId_ = 0;
    uint32_t newestId_ = 0;
    FaceSwapTargetDecision decision_{};
};

// Self-limit of the tracker's appearance guard (FaceTracker::Frame::lookGuard),
// which gives a track a fresh id when its picture changes abruptly. Flashing
// light could do that to the target itself; the guard then costs a re-lock each
// time. A false break: the lock ended because its track id vanished, and within
// windowMs a lock is taken by a track the tracker reported as coming from that
// id (the same face). `breaks` of them within spanMs switch the guard off for
// offMs. Pure CPU logic, unit tested.
class FaceSwapLookGuard {
public:
    struct Config {
        double windowMs = 400.0;
        uint32_t breaks = 3;
        double spanMs = 10000.0;
        double offMs = 30000.0;
    };
    enum class Change : uint8_t { None, Off, On };

    void configure(const Config& config) { config_ = config; }
    const Config& config() const { return config_; }
    void reset();                                       // tracker reset: ids restart, nothing pending
    // The tracker snapshot reports `trackId` as the id `fromId` had before a break.
    void handoff(uint32_t trackId, uint32_t fromId, double ptsMs);
    // The lock on `trackId` ended because its track was gone from the snapshot.
    void lockVanished(uint32_t trackId, double ptsMs);
    // A lock was taken on `trackId`; true when that counted as a false break.
    bool locked(uint32_t trackId, double ptsMs);
    // Advances the off period; reports the switch (once) when the state changes.
    Change update(double ptsMs);
    bool enabled() const { return offUntilMs_ < 0.0; }
    uint32_t falseBreaks() const { return total_; }   // since construction (diagnostics)

private:
    struct Handoff { uint32_t to = 0, from = 0; double ms = 0.0; };
    Config config_{};
    std::vector<Handoff> handoffs_;      // recent, bounded
    uint32_t vanishedId_ = 0;
    double vanishedMs_ = -1e300;
    std::vector<double> falseBreaks_;    // times within spanMs
    double offUntilMs_ = -1.0;           // < 0: enabled
    bool switchedOff_ = false;           // the Off change is still to be reported
    uint32_t total_ = 0;
};

} // namespace veyra::beauty
