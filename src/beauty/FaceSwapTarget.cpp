#include "veyra/beauty/FaceSwapTarget.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <utility>

namespace veyra::beauty {
namespace {
// Present ids without zeros and duplicates, in caller order (the order breaks
// candidate ties, so it must be kept).
void uniqueIds(std::span<const uint32_t> present, std::vector<uint32_t>& out) {
    out.clear();
    for (uint32_t id : present)
        if (id != 0 && std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
}

bool contains(const std::vector<uint32_t>& ids, uint32_t id) {
    return std::find(ids.begin(), ids.end(), id) != ids.end();
}
}

void FaceSwapTarget::setProfile(std::shared_ptr<const FaceSwapProfile> profile) {
    profile_ = std::move(profile);
    resetSession();
}

void FaceSwapTarget::reset() {
    tracks_.clear();
    lockedId_ = 0;
    newestId_ = 0;
    decision_ = FaceSwapTargetDecision{};
}

void FaceSwapTarget::resetSession() {
    reset();
    learned_.clear();
    learnedNext_ = 0;
    learnedTotal_ = 0;
}

FaceSwapTarget::Scores FaceSwapTarget::score(const FaceSwapEmbedding& embedding) const {
    Scores scores;
    if (!profile_) return scores;
    for (const FaceSwapEmbedding& p : profile_->positive) scores.positive = std::max(scores.positive, faceSwapCosine(embedding, p));
    for (const FaceSwapEmbedding& p : learned_) scores.positive = std::max(scores.positive, faceSwapCosine(embedding, p));
    if (!profile_->negative.empty()) {
        scores.negative = -1.0f;
        for (const FaceSwapEmbedding& n : profile_->negative) scores.negative = std::max(scores.negative, faceSwapCosine(embedding, n));
    }
    return scores;
}

FaceSwapTarget::Track* FaceSwapTarget::find(uint32_t id) {
    for (Track& track : tracks_)
        if (track.id == id) return &track;
    return nullptr;
}

const FaceSwapTarget::Track* FaceSwapTarget::find(uint32_t id) const {
    for (const Track& track : tracks_)
        if (track.id == id) return &track;
    return nullptr;
}

FaceSwapTarget::Track& FaceSwapTarget::touch(uint32_t id, double ptsMs) {
    newestId_ = std::max(newestId_, id);
    if (Track* existing = find(id)) return *existing;
    if (tracks_.size() >= config_.maxTracks) {
        // Bounded state: the face gone longest makes room; the locked one stays
        // even when it is the oldest (it may be held through an absence).
        auto oldest = tracks_.end();
        for (auto it = tracks_.begin(); it != tracks_.end(); ++it)
            if (it->id != lockedId_ && (oldest == tracks_.end() || it->lastSeenMs < oldest->lastSeenMs)) oldest = it;
        if (oldest != tracks_.end()) tracks_.erase(oldest);
    }
    Track track;
    track.id = id;
    track.lastSeenMs = ptsMs;
    track.lastScoredMs = ptsMs;
    tracks_.push_back(track);
    return tracks_.back();
}

FaceSwapVerdict FaceSwapTarget::observe(const FaceSwapObservation& o) {
    if (!profile_ || o.trackId == 0) return FaceSwapVerdict::Neutral;
    const FaceSwapProfile& profile = *profile_;
    const Scores s = score(o.embedding);
    const float sp = s.positive, sn = s.negative, m = sp - sn;
    const float strong = profile.strong + strictness_, accept = profile.accept + strictness_;
    // Profiles, blur, tiny faces and non-faces (low recognizer norm) score low
    // for anyone, the target included: only a crop the recognizer can read
    // well may count against a track.
    const bool trust = o.norm >= config_.minNorm && o.eyeRatio >= config_.minEyeRatio &&
                       o.sharpness >= config_.minSharpness && o.facePx >= config_.minFacePx;
    Track& track = touch(o.trackId, o.ptsMs);

    FaceSwapVerdict verdict = FaceSwapVerdict::Neutral;
    if (sn >= profile.alike && m <= config_.alikeMargin) {
        // Closer to a known look-alike than to any look of the target.
        verdict = FaceSwapVerdict::LookAlike;
    } else if (sp >= strong && m >= profile.margin) {
        verdict = FaceSwapVerdict::Strong;
    } else if (sp >= accept && m >= profile.margin) {
        verdict = FaceSwapVerdict::Accept;
    } else if (trust && sp <= profile.reject) {
        // A clear miss right after a very different embedding on the same
        // track is the tracker handing the id to another face, not the target
        // looking unlike herself: the old evidence no longer applies.
        const bool broken = track.hasLast && faceSwapCosine(o.embedding, track.last) < config_.chainBreak;
        verdict = broken ? FaceSwapVerdict::Break : FaceSwapVerdict::Reject;
    }

    const float emax = config_.evidenceMax;
    switch (verdict) {
    case FaceSwapVerdict::Strong: track.e = std::min(emax, std::max(track.e, 0.0f) + 2.0f); break;
    case FaceSwapVerdict::Accept: track.e = std::min(emax, track.e + 1.0f); break;
    case FaceSwapVerdict::LookAlike: track.e = -emax; break;
    case FaceSwapVerdict::Break: track.e = std::min(track.e, -1.0f); break;
    case FaceSwapVerdict::Reject: track.e = std::max(-emax, track.e - 2.0f); break;
    case FaceSwapVerdict::Neutral: break;
    }
    // The chain reference skips non-face crops (low norm) that said nothing,
    // so one garbage crop cannot fake a break on the next real one.
    if (verdict != FaceSwapVerdict::Neutral || o.norm >= config_.minNorm) {
        track.last = o.embedding;
        track.hasLast = true;
    }
    // Session look learning: the locked track at full evidence, a result that
    // counts for it yet scores only loosely against the known looks, clearly
    // apart from the look-alikes, on a clean frontal sharp large crop.
    const bool counts = verdict == FaceSwapVerdict::Strong || verdict == FaceSwapVerdict::Accept;
    if (config_.learnMax > 0 && counts && o.trackId == lockedId_ && track.e >= emax && sp >= config_.learnMin && sp < config_.learnNovel &&
        m >= config_.learnMargin && o.norm >= config_.learnNorm && o.sharpness >= config_.learnSharpness &&
        o.eyeRatio >= config_.learnEyeRatio && o.facePx >= config_.learnFacePx) {
        if (learned_.size() < config_.learnMax) {
            learned_.push_back(o.embedding);
            ++learnedTotal_;
        } else if (config_.learnReplace) {
            learned_[learnedNext_ % learned_.size()] = o.embedding;
            learnedNext_ = (learnedNext_ + 1) % learned_.size();
            ++learnedTotal_;
        }
    }
    const bool negative = verdict == FaceSwapVerdict::Reject || verdict == FaceSwapVerdict::Break || verdict == FaceSwapVerdict::LookAlike;
    track.negatives = negative ? track.negatives + 1 : 0;
    track.verdict = verdict;
    track.sp = sp;
    track.scored = true;
    ++track.n;
    track.lastScoredMs = o.ptsMs;
    track.lastSeenMs = o.ptsMs;
    return verdict;
}

const FaceSwapTargetDecision& FaceSwapTarget::update(std::span<const uint32_t> present, double ptsMs) {
    std::vector<uint32_t> ids;
    uniqueIds(present, ids);
    for (uint32_t id : ids) touch(id, ptsMs).lastSeenMs = ptsMs;
    std::erase_if(tracks_, [&](const Track& t) { return t.id != lockedId_ && ptsMs - t.lastSeenMs > config_.forgetMs; });

    if (lockedId_ != 0) {
        const Track* locked = find(lockedId_);
        const bool here = contains(ids, lockedId_);
        if (!locked || locked->e <= 0.0f ||
            (!here && (config_.holdMs <= 0.0 || ptsMs - locked->lastSeenMs > config_.holdMs)))
            lockedId_ = 0;
    }

    const Track* candidate = nullptr;
    for (uint32_t id : ids) {
        const Track* t = find(id);
        if (!t || t->e < config_.lockAt) continue;
        if (!candidate || t->e > candidate->e || (t->e == candidate->e && t->sp > candidate->sp)) candidate = t;
    }
    if (candidate) {
        const Track* locked = lockedId_ ? find(lockedId_) : nullptr;
        // A clear lead is needed to take an existing lock: two faces scoring
        // alike must not trade it every few observations.
        if (!locked || candidate->e > locked->e + config_.switchLead) lockedId_ = candidate->id;
    }

    decision_ = FaceSwapTargetDecision{};
    decision_.lockedId = lockedId_;
    decision_.faces = uint32_t(ids.size());
    decision_.state = lockedId_ ? FaceSwapTargetState::Locked
                    : ids.empty() ? FaceSwapTargetState::NoFaces : FaceSwapTargetState::Searching;
    if (const Track* locked = lockedId_ ? find(lockedId_) : nullptr) {
        decision_.score = locked->sp;
        decision_.evidence = locked->e;
    }
    for (uint32_t id : ids)
        if (const Track* t = find(id)) decision_.bestScore = std::max(decision_.bestScore, t->sp);
    return decision_;
}

void FaceSwapTarget::schedule(std::span<const uint32_t> present, double ptsMs, size_t budget, std::vector<uint32_t>& out) const {
    out.clear();
    std::vector<uint32_t> ids;
    uniqueIds(present, ids);
    // Urgency classes: requested re-checks (a jumped track), unknown faces
    // (nothing is known about them), then the lock (a wrong lock is the visible
    // error), then undecided tracks, then re-checks of decided ones at their
    // slower cadences; a track decided against backs off from backoffMs after
    // its first negative verdict to rejectedMs after several in a row.
    struct Due { int rank; double key; uint32_t id; };
    std::vector<Due> due;
    for (uint32_t id : ids) {
        const Track* t = find(id);
        if (t && t->recheckMs >= 0.0 && t->lastScoredMs < t->recheckMs) {
            due.push_back({-1, t->recheckMs, id});
            continue;
        }
        if (!t || !t->scored) {
            due.push_back({0, -double(id), id});
            continue;
        }
        if (id == lockedId_) {
            if (t->lastScoredMs + config_.verifyLockedMs <= ptsMs) due.push_back({1, 0.0, id});
        } else if (std::fabs(t->e) < config_.lockAt) {
            due.push_back({2, t->lastScoredMs, id});
        } else {
            double wait = config_.verifiedMs;
            if (t->e < 0.0f) {
                const uint32_t k = std::clamp<uint32_t>(t->negatives, 1u, 16u);
                wait = std::min(config_.rejectedMs, config_.backoffMs * double(1u << (k - 1)));
            }
            const double at = t->lastScoredMs + wait;
            if (at <= ptsMs) due.push_back({3, at - ptsMs, id});   // most overdue first
        }
    }
    std::stable_sort(due.begin(), due.end(), [](const Due& a, const Due& b) {
        return a.rank != b.rank ? a.rank < b.rank : a.key < b.key;
    });
    for (size_t i = 0; i < due.size() && out.size() < budget; ++i) out.push_back(due[i].id);
}

void FaceSwapTarget::requestRecheck(uint32_t trackId, double ptsMs) {
    if (Track* t = find(trackId)) t->recheckMs = ptsMs;
}

bool FaceSwapTarget::recheckPending(uint32_t trackId) const {
    const Track* t = find(trackId);
    return t && t->recheckMs >= 0.0 && t->lastScoredMs < t->recheckMs;
}

bool FaceSwapTarget::lastVerdict(uint32_t trackId, FaceSwapVerdict& verdict) const {
    const Track* t = find(trackId);
    if (!t || !t->scored) return false;
    verdict = t->verdict;
    return true;
}

float FaceSwapTarget::evidence(uint32_t trackId) const {
    const Track* t = find(trackId);
    return t ? t->e : 0.0f;
}

bool FaceSwapTarget::lastScore(uint32_t trackId, float& positive) const {
    const Track* t = find(trackId);
    if (!t || !t->scored) return false;
    positive = t->sp;
    return true;
}

void FaceSwapLookGuard::reset() {
    handoffs_.clear();
    falseBreaks_.clear();
    vanishedId_ = 0;
    vanishedMs_ = -1e300;
}

void FaceSwapLookGuard::handoff(uint32_t trackId, uint32_t fromId, double ptsMs) {
    if (trackId == 0 || fromId == 0 || trackId == fromId) return;
    std::erase_if(handoffs_, [&](const Handoff& h) { return std::fabs(ptsMs - h.ms) > 2.0 * config_.windowMs || h.to == trackId; });
    if (handoffs_.size() >= 16) handoffs_.erase(handoffs_.begin());
    handoffs_.push_back({trackId, fromId, ptsMs});
}

void FaceSwapLookGuard::lockVanished(uint32_t trackId, double ptsMs) {
    vanishedId_ = trackId;
    vanishedMs_ = ptsMs;
}

bool FaceSwapLookGuard::locked(uint32_t trackId, double ptsMs) {
    if (vanishedId_ == 0 || trackId == 0 || ptsMs - vanishedMs_ > config_.windowMs || ptsMs < vanishedMs_) return false;
    // The new lock's track descends from the vanished one (a break may follow a break).
    uint32_t id = trackId;
    bool descends = false;
    for (size_t step = 0; step <= handoffs_.size() && !descends; ++step) {
        const auto it = std::find_if(handoffs_.begin(), handoffs_.end(), [&](const Handoff& h) { return h.to == id; });
        if (it == handoffs_.end()) break;
        id = it->from;
        descends = id == vanishedId_;
    }
    if (!descends) return false;
    vanishedId_ = 0;
    ++total_;
    std::erase_if(falseBreaks_, [&](double ms) { return ptsMs - ms > config_.spanMs || ms > ptsMs; });
    falseBreaks_.push_back(ptsMs);
    if (enabled() && falseBreaks_.size() >= std::max(config_.breaks, 1u)) {
        offUntilMs_ = ptsMs + config_.offMs;
        switchedOff_ = true;
        falseBreaks_.clear();
    }
    return true;
}

FaceSwapLookGuard::Change FaceSwapLookGuard::update(double ptsMs) {
    if (switchedOff_) {
        switchedOff_ = false;
        return Change::Off;
    }
    // Back after offMs (or when the timeline went back before the switch).
    if (!enabled() && (ptsMs >= offUntilMs_ || ptsMs < offUntilMs_ - config_.offMs)) {
        offUntilMs_ = -1.0;
        return Change::On;
    }
    return Change::None;
}

namespace {
constexpr char kProfileMagic[4] = {'V', 'P', 'R', 'F'};
constexpr uint32_t kProfileVersion = 1;
constexpr uint32_t kProfileMaxCount = 4096;
constexpr size_t kProfileHeader = 36;
constexpr size_t kEmbeddingBytes = 512 * sizeof(float);

template <typename T> T readLe(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof(T));   // x64 is little-endian like the file
    return v;
}
template <typename T> void writeLe(std::vector<uint8_t>& out, T v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}
} // namespace

bool loadFaceSwapProfile(const std::filesystem::path& path, FaceSwapProfile& out, std::string& error) {
    const std::string name = path.filename().string();
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec) { error = name + ": cannot read (" + ec.message() + ")"; return false; }
    // The largest valid file: both galleries at their cap.
    if (size < kProfileHeader || size > kProfileHeader + size_t(2) * kProfileMaxCount * kEmbeddingBytes) {
        error = name + ": size " + std::to_string(size) + " is not a profile";
        return false;
    }
    std::vector<uint8_t> data(static_cast<size_t>(size));
    {
        std::ifstream in(path, std::ios::binary);
        if (!in || !in.read(reinterpret_cast<char*>(data.data()), std::streamsize(data.size()))) {
            error = name + ": read failed";
            return false;
        }
    }
    if (std::memcmp(data.data(), kProfileMagic, 4) != 0) { error = name + ": not a VPRF profile"; return false; }
    const uint32_t version = readLe<uint32_t>(&data[4]);
    if (version != kProfileVersion) { error = name + ": unsupported version " + std::to_string(version); return false; }
    const uint32_t nP = readLe<uint32_t>(&data[8]), nN = readLe<uint32_t>(&data[12]);
    if (nP == 0 || nP > kProfileMaxCount || nN > kProfileMaxCount) {
        error = name + ": gallery sizes " + std::to_string(nP) + " / " + std::to_string(nN) + " out of range";
        return false;
    }
    if (data.size() != kProfileHeader + (size_t(nP) + nN) * kEmbeddingBytes) {
        error = name + ": size " + std::to_string(data.size()) + " does not match " + std::to_string(nP) + " + " + std::to_string(nN) + " embeddings";
        return false;
    }
    FaceSwapProfile profile;
    float* thresholds[] = {&profile.strong, &profile.accept, &profile.reject, &profile.margin, &profile.alike};
    for (size_t i = 0; i < 5; ++i) {
        *thresholds[i] = readLe<float>(&data[16 + i * 4]);
        if (!std::isfinite(*thresholds[i])) { error = name + ": non-finite threshold"; return false; }
    }
    const uint8_t* p = &data[kProfileHeader];
    const auto readGallery = [&](uint32_t count, std::vector<FaceSwapEmbedding>& gallery) {
        gallery.resize(count);
        for (auto& e : gallery) {
            FaceSwapEmbedding raw;
            std::memcpy(raw.data(), p, kEmbeddingBytes);
            p += kEmbeddingBytes;
            if (!faceSwapNormalize(raw, e)) return false;   // non-finite or zero
        }
        return true;
    };
    if (!readGallery(nP, profile.positive) || !readGallery(nN, profile.negative)) {
        error = name + ": an embedding is zero or not finite";
        return false;
    }
    out = std::move(profile);
    return true;
}

bool saveFaceSwapProfile(const std::filesystem::path& path, const FaceSwapProfile& profile, std::string& error) {
    if (profile.positive.empty() || profile.positive.size() > kProfileMaxCount || profile.negative.size() > kProfileMaxCount) {
        error = "profile gallery sizes out of range";
        return false;
    }
    std::vector<uint8_t> data;
    data.reserve(kProfileHeader + (profile.positive.size() + profile.negative.size()) * kEmbeddingBytes);
    data.insert(data.end(), kProfileMagic, kProfileMagic + 4);
    writeLe(data, kProfileVersion);
    writeLe(data, uint32_t(profile.positive.size()));
    writeLe(data, uint32_t(profile.negative.size()));
    for (float v : {profile.strong, profile.accept, profile.reject, profile.margin, profile.alike}) {
        if (!std::isfinite(v)) { error = "profile threshold not finite"; return false; }
        writeLe(data, v);
    }
    for (const auto* gallery : {&profile.positive, &profile.negative})
        for (const FaceSwapEmbedding& e : *gallery) {
            FaceSwapEmbedding unit;
            if (!faceSwapNormalize(e, unit)) { error = "profile embedding zero or not finite"; return false; }
            for (float v : unit) writeLe(data, v);
        }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out || !out.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()))) {
        error = path.filename().string() + ": write failed";
        return false;
    }
    return true;
}

bool faceSwapTargetNameValid(const std::string& name) {
    if (name.empty() || name.size() > 64) return false;
    return std::all_of(name.begin(), name.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
    });
}

FaceSwapProfileChoice resolveFaceSwapProfile(const std::string& targetName, const std::vector<std::filesystem::path>& targetFolders,
                                             const std::filesystem::path& packDirectory, const FaceSwapPack& pack) {
    FaceSwapProfileChoice choice;
    const auto tryFile = [&](const std::filesystem::path& file, const std::string& source) {
        std::error_code ec;
        if (file.empty() || !std::filesystem::is_regular_file(file, ec)) return false;
        auto profile = std::make_shared<FaceSwapProfile>();
        std::string error;
        if (!loadFaceSwapProfile(file, *profile, error)) {
            choice.warnings.push_back(source + " ignored (" + error + ")");
            return false;
        }
        choice.profile = std::move(profile);
        choice.source = source;
        return true;
    };
    if (!targetName.empty()) {
        if (!faceSwapTargetNameValid(targetName)) {
            choice.warnings.push_back("target name '" + targetName + "' is not valid");
        } else {
            bool found = false;
            for (const auto& folder : targetFolders) {
                if (folder.empty()) continue;
                const auto file = folder / (targetName + ".vprof");
                std::error_code ec;
                if (!std::filesystem::is_regular_file(file, ec)) continue;
                found = true;
                if (tryFile(file, "target '" + targetName + "'")) return choice;
            }
            if (!found) choice.warnings.push_back("target '" + targetName + "' not found");
        }
    }
    if (!packDirectory.empty() && tryFile(packDirectory / "target.vprof", "pack target.vprof")) {
        choice.fromPack = true;
        return choice;
    }
    if (pack.hasEmbeddings()) {
        auto profile = std::make_shared<FaceSwapProfile>();
        for (const auto& entry : pack.entries)
            if (entry.hasEmbedding) profile->positive.push_back(entry.embedding);
        if (!profile->positive.empty()) {
            choice.profile = std::move(profile);
            choice.source = "pack embeddings";
            choice.fromPack = true;
            return choice;
        }
    }
    choice.source = "no target";
    return choice;
}

} // namespace veyra::beauty
