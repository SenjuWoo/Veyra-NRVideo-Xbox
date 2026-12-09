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
constexpr int kSteadyBreaks = 6;            // break confirmations without a scene change (~1.5 s)
constexpr int kSteadyLows = 12;             // near-zero scores without a scene change (~3 s)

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
        out.flush();
        out.close();   // the last buffer reaches the disk here: check after it
        if (out.fail()) {
            error = "learned looks could not be written";
            std::error_code ignored;
            std::filesystem::remove(temp, ignored);
            return false;
        }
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
                                          float learnedBest, float threshold, float visibility, double lockedForMs, double ptsMs,
                                          bool sceneChange, bool mayHandOff) {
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
        // Unknown visibility (no occlusion models, or the mask slot not readable
        // yet) still counts, but a streak that saw it needs one more confirmation.
        const bool unknown = visibility < 0.0f;
        const bool judgeable = unknown || visibility >= kVisibleForBreak;
        if (judgeable && track.frame < threshold && (step.chain < kChainBreak || track.breakStreak > 0)) {
            if (track.breakStreak == 0) track.breakUnknown = false;
            ++track.breakStreak;
            track.breakUnknown = track.breakUnknown || unknown;
        } else {
            track.breakStreak = 0;
            track.breakUnknown = false;
        }
        track.lowStreak = track.frame < kLowScore && visibility >= kVisibleForLow ? track.lowStreak + 1 : 0;
        // Followed continuously (no scene change), only a sustained run
        // unlocks: single results drop to ~0 on blur, harsh light or a turn.
        step.handoff = sceneChange ? track.breakStreak >= (track.breakUnknown ? 3 : 2) || track.lowStreak >= 3
                                   : track.breakStreak >= kSteadyBreaks || track.lowStreak >= kSteadyLows;
        if (!mayHandOff) step.handoff = false;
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


FaceSwapShapeProfile faceSwapShapeProfile(const std::function<bool(int, int)>& isFace, int side, float cx, float mouthY) {
    FaceSwapShapeProfile p;
    p.left.fill(-1.0f);
    p.right.fill(-1.0f);
    p.cx = cx;
    if (side < 16) return p;
    const int gap = std::max(2, side * 3 / 100);
    const int cxp = std::clamp(int(std::floor(cx * float(side))), 0, side - 1);
    for (int r = 0; r < kShapeRows; ++r) {
        const int py = std::clamp(int(std::floor(faceSwapShapeRowY(r) * float(side))), 0, side - 1);
        bool centre = false;
        for (int x = std::max(0, cxp - gap); x <= std::min(side - 1, cxp + gap) && !centre; ++x) centre = isFace(x, py);
        if (!centre) continue;
        int right = -1, left = -1;
        for (int x = cxp, miss = 0; x < side && miss <= gap; ++x) {
            if (isFace(x, py)) { right = x; miss = 0; } else ++miss;
        }
        for (int x = cxp, miss = 0; x >= 0 && miss <= gap; --x) {
            if (isFace(x, py)) { left = x; miss = 0; } else ++miss;
        }
        if (left < 0 || right < 0) continue;
        p.left[size_t(r)] = (float(left) + 0.5f) / float(side);
        p.right[size_t(r)] = (float(right) + 0.5f) / float(side);
        p.valid[size_t(r)] = p.right[size_t(r)] - p.left[size_t(r)] >= 0.05f ? 1 : 0;
    }
    // Chin: follow the centre band down from the mouth while it stays face
    // (gaps up to `gap` rows bridged).
    int last = -1;
    for (int y = std::clamp(int(std::floor(mouthY * float(side))), 0, side - 1), miss = 0; y < side && miss <= gap; ++y) {
        bool any = false;
        for (int x = std::max(0, cxp - gap); x <= std::min(side - 1, cxp + gap) && !any; ++x) any = isFace(x, y);
        if (any) { last = y; miss = 0; } else ++miss;
    }
    if (last >= 0) p.chin = (float(last) + 0.5f) / float(side);
    return p;
}

bool faceSwapShapeFrontal(const FaceSwapShapeProfile& p, float cx) {
    double sum = 0.0;
    int n = 0;
    for (int r = kShapeRows / 4; r < kShapeRows * 3 / 4; ++r) {
        if (!p.valid[size_t(r)]) continue;
        const float half = 0.5f * (p.right[size_t(r)] - p.left[size_t(r)]);
        sum += std::fabs(0.5f * (p.left[size_t(r)] + p.right[size_t(r)]) - cx) / std::max(half, 1e-3f);
        ++n;
    }
    return n >= kShapeRows / 4 && sum / n < 0.10;
}

bool FaceSwapShapeReference::add(const FaceSwapShapeProfile& p) {
    if (samples >= kMaxSamples) return false;
    int rows = 0;
    for (int r = 0; r < kShapeRows; ++r) rows += p.valid[size_t(r)];
    if (rows < kShapeRows / 3) return false;
    for (int r = 0; r < kShapeRows; ++r) {
        if (!p.valid[size_t(r)]) continue;
        width[size_t(r)] += faceSwapShapeWidth(p, r);
        ++count[size_t(r)];
    }
    if (p.chin > 0.0f) { chin += p.chin; ++chinCount; }
    ++samples;
    return true;
}

FaceSwapShapeRatios faceSwapShapeRatios(const FaceSwapShapeProfile& donor, const FaceSwapShapeReference& target, float mouthY) {
    FaceSwapShapeRatios out;
    out.width.fill(1.0f);
    if (!target.ready()) return out;
    // Rows step in template y; mouthY's row splits the cheeks from the jaw.
    const float step = (kShapeY1 - kShapeY0) / float(kShapeRows);
    auto rowOf = [&](float y) { return (y - kShapeY0) / step - 0.5f; };
    std::array<float, kShapeRows> dw{}, tw{};
    std::array<bool, kShapeRows> dHave{}, tHave{};
    for (int r = 0; r < kShapeRows; ++r) {
        const auto i = size_t(r);
        if (donor.valid[i]) { dw[i] = faceSwapShapeWidth(donor, r); dHave[i] = true; }
        if (target.count[i] >= std::max(2u, target.samples / 3)) { tw[i] = float(target.width[i] / double(target.count[i])); tHave[i] = tw[i] > 0.05f; }
    }
    // Chins: the jaw rows are compared at the same fraction of the
    // mouth-to-chin span, so a longer donor chin does not read as a wider jaw.
    const float dChin = donor.chin;
    const float tChin = target.chinCount > 0 && target.chinCount >= target.samples / 2 ? float(target.chin / double(target.chinCount)) : -1.0f;
    const bool spans = dChin > mouthY + 0.02f && tChin > mouthY + 0.02f;
    // Reference width: the widest cheek row between the profile top and the
    // mouth. The ratios carry the outline's shape (taper of the jaw, point of
    // the chin) relative to the cheekbones, not the absolute face width: in
    // the 5-point template a wide-set pair of eyes already shrinks a face, so
    // the absolute width would puff a face instead of reshaping its jaw.
    const int mouthRow = std::clamp(int(std::floor(rowOf(mouthY))), 0, kShapeRows - 1);
    float dRef = 0.0f, tRef = 0.0f;
    for (int r = 0; r <= mouthRow; ++r) {
        if (dHave[size_t(r)]) dRef = std::max(dRef, dw[size_t(r)]);
        if (tHave[size_t(r)]) tRef = std::max(tRef, tw[size_t(r)]);
    }
    if (dRef < 0.15f || tRef < 0.15f) return out;
    auto donorAt = [&](float y, float& w) {
        // Donor width at template y, linear between valid rows.
        const float f = rowOf(y);
        const int r0 = int(std::floor(f));
        if (r0 < 0 || r0 + 1 >= kShapeRows) return false;
        const float k = f - float(r0);
        const bool h0 = dHave[size_t(r0)], h1 = dHave[size_t(r0 + 1)];
        if (!h0 && !h1) return false;
        w = h0 && h1 ? dw[size_t(r0)] * (1.0f - k) + dw[size_t(r0 + 1)] * k : (h0 ? dw[size_t(r0)] : dw[size_t(r0 + 1)]);
        return true;
    };
    std::array<float, kShapeRows> ratio{};
    std::array<bool, kShapeRows> have{};
    int measured = 0;
    for (int r = 0; r < kShapeRows; ++r) {
        const auto i = size_t(r);
        if (!tHave[i]) continue;
        const float y = faceSwapShapeRowY(r);
        float yd = y;
        if (y > mouthY) {
            if (!spans) continue;
            const float frac = (y - mouthY) / (tChin - mouthY);
            if (frac > 0.92f) continue;   // the chin tip: widths near zero, the ratio is noise
            yd = mouthY + frac * (dChin - mouthY);
        }
        float wd = 0.0f;
        if (!donorAt(yd, wd)) continue;
        ratio[i] = (wd / dRef) / (tw[i] / tRef);
        have[i] = true;
        ++measured;
    }
    if (measured < kShapeRows / 4) return out;
    // Gaps take the nearest measured row.
    for (int r = 0; r < kShapeRows; ++r) {
        if (have[size_t(r)]) continue;
        for (int d = 1; d < kShapeRows; ++d) {
            if (r - d >= 0 && have[size_t(r - d)]) { ratio[size_t(r)] = ratio[size_t(r - d)]; break; }
            if (r + d < kShapeRows && have[size_t(r + d)]) { ratio[size_t(r)] = ratio[size_t(r + d)]; break; }
        }
    }
    // Gaussian over rows (sigma 3: a steep step between the cheek and jaw
    // rows would kink the outline), then the bins. Widening stays small: a
    // narrower target temple (hairline) must not puff the cheeks out.
    std::array<float, kShapeRows> smooth{};
    for (int r = 0; r < kShapeRows; ++r) {
        double sum = 0.0, weight = 0.0;
        for (int d = -9; d <= 9; ++d) {
            const int q = std::clamp(r + d, 0, kShapeRows - 1);
            const double w = std::exp(-double(d * d) / 18.0);
            sum += w * ratio[size_t(q)];
            weight += w;
        }
        smooth[size_t(r)] = std::clamp(float(sum / weight), 0.70f, 1.03f);
    }
    constexpr int per = kShapeRows / kShapeBins;
    for (int b = 0; b < kShapeBins; ++b) {
        float sum = 0.0f;
        for (int k = 0; k < per; ++k) sum += smooth[size_t(b * per + k)];
        out.width[size_t(b)] = sum / float(per);
    }
    // Chin length relative to the cheek width (same normalisation as the rows).
    if (spans) out.chin = std::clamp(((dChin - mouthY) / dRef) / ((tChin - mouthY) / tRef), 0.85f, 1.20f);
    out.valid = true;
    return out;
}

int faceSwapLayoutFeature(int c, float x, float cx) {
    const int side = x < cx ? 0 : 1;
    if (c == 2 || c == 3) return 0 + side;      // brows
    if (c == 4 || c == 5) return 2 + side;      // eyes
    if (c == 10) return 4;                      // nose
    if (c >= 11 && c <= 13) return 5;           // mouth, upper and lower lip
    return -1;
}

bool FaceSwapLayout::valid() const { return f[2].valid && f[3].valid && f[4].valid && f[5].valid; }

FaceSwapLayout faceSwapLayoutFromSums(const float* s) {
    FaceSwapLayout l;
    // A feature needs a dozen grid texels (an eye is ~100 on a frontal face).
    constexpr float kMinTexels = 12.0f;
    for (int i = 0; i < kLayoutFeatures; ++i) {
        const float* v = s + i * kLayoutSums;
        auto& f = l.f[size_t(i)];
        if (!(v[0] >= kMinTexels) || !std::isfinite(v[1] + v[2] + v[3] + v[4])) continue;
        f.mx = v[1] / v[0];
        f.my = v[2] / v[0];
        f.sx = std::sqrt(std::max(v[3] / v[0] - f.mx * f.mx, 0.0f));
        f.sy = std::sqrt(std::max(v[4] / v[0] - f.my * f.my, 0.0f));
        f.valid = f.sx > 1e-3f && f.sy > 1e-3f;
    }
    return l;
}

std::array<float, kLayoutFeatures * kLayoutSums> faceSwapLayoutSums(const std::function<int(int, int)>& classAt, int side, float cx) {
    std::array<float, kLayoutFeatures * kLayoutSums> s{};
    if (side < 16) return s;
    for (int gy = 0; gy < kLayoutGrid; ++gy)
        for (int gx = 0; gx < kLayoutGrid; ++gx) {
            const float x = (float(gx) + 0.5f) / float(kLayoutGrid), y = (float(gy) + 0.5f) / float(kLayoutGrid);
            const int px = std::min(gx * side / kLayoutGrid, side - 1), py = std::min(gy * side / kLayoutGrid, side - 1);
            const int f = faceSwapLayoutFeature(classAt(px, py), x, cx);
            if (f < 0) continue;
            float* v = s.data() + f * kLayoutSums;
            v[0] += 1.0f; v[1] += x; v[2] += y; v[3] += x * x; v[4] += y * y;
        }
    return s;
}

bool FaceSwapLayoutReference::add(const FaceSwapLayout& l) {
    if (!l.valid()) return false;
    for (size_t i = 0; i < size_t(kLayoutFeatures); ++i) {
        if (!l.f[i].valid) continue;
        sum[i].mx += l.f[i].mx; sum[i].my += l.f[i].my; sum[i].sx += l.f[i].sx; sum[i].sy += l.f[i].sy;
        ++count[i];
    }
    ++samples;
    return true;
}

FaceSwapLayout FaceSwapLayoutReference::mean() const {
    FaceSwapLayout l;
    for (size_t i = 0; i < size_t(kLayoutFeatures); ++i) {
        // A feature seen in under half the samples (a brow under the hair) is left out.
        if (!count[i] || count[i] * 2 < samples) continue;
        const float n = float(count[i]);
        l.f[i] = {sum[i].mx / n, sum[i].my / n, sum[i].sx / n, sum[i].sy / n, true};
    }
    return l;
}

FaceSwapLayoutWarp faceSwapLayoutWarp(const FaceSwapLayout& donor, const FaceSwapLayout& target) {
    FaceSwapLayoutWarp w;
    if (!donor.valid() || !target.valid()) return w;
    // Across the face the parser's positions are reliable (eye spacing, nose and
    // mouth width). Down the face they mix the layout with the head's pitch in
    // the photo (a selfie from above lengthens the nose in the crop), so
    // vertical shifts count a third and are capped tighter.
    constexpr float kMaxShiftX = 0.030f, kMaxShiftY = 0.012f, kVertical = 0.35f;
    constexpr float kSpan = 1.7f;   // a uniform run of half-length L has std L / sqrt(3)
    struct Pt { float tx, ty, dx, dy; };
    std::vector<Pt> pts;
    const auto add = [&](int i, std::initializer_list<std::array<float, 2>> offsets) {
        const auto& d = donor.f[size_t(i)];
        const auto& t = target.f[size_t(i)];
        if (!d.valid || !t.valid) return;
        const float kx = std::clamp(d.sx / t.sx, 0.7f, 1.4f), ky = 1.0f + (std::clamp(d.sy / t.sy, 0.7f, 1.4f) - 1.0f) * kVertical;
        for (const auto& o : offsets) {
            const float tx = t.mx + o[0] * kSpan * t.sx, ty = t.my + o[1] * kSpan * t.sy;
            const float dx = d.mx + o[0] * kSpan * t.sx * kx, dy = t.my + (d.my - t.my) * kVertical + o[1] * kSpan * t.sy * ky;
            pts.push_back({tx, ty, std::clamp(dx - tx, -kMaxShiftX, kMaxShiftX), std::clamp(dy - ty, -kMaxShiftY, kMaxShiftY)});
        }
    };
    add(0, {{-1, 0}, {1, 0}});
    add(1, {{-1, 0}, {1, 0}});
    add(2, {{0, 0}, {-1, 0}, {1, 0}});
    add(3, {{0, 0}, {-1, 0}, {1, 0}});
    add(4, {{0, 0}, {-1, 0}, {1, 0}, {0, 1}});
    add(5, {{0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1}});
    const size_t n = std::min(pts.size(), size_t(kLayoutMaxAnchors));
    if (n < 4) return w;
    // Anchors at the donor's points (target + shift): reading the swapped face at
    // anchor - shift fetches the target's feature there.
    std::vector<double> a(n * n), bx(n), by(n);
    const double inv2s2 = 1.0 / (2.0 * double(w.sigma) * w.sigma);
    for (size_t i = 0; i < n; ++i) {
        const double xi = pts[i].tx + pts[i].dx, yi = pts[i].ty + pts[i].dy;
        for (size_t j = 0; j < n; ++j) {
            const double xj = pts[j].tx + pts[j].dx, yj = pts[j].ty + pts[j].dy;
            a[i * n + j] = std::exp(-((xi - xj) * (xi - xj) + (yi - yj) * (yi - yj)) * inv2s2) + (i == j ? 1e-4 : 0.0);
        }
        bx[i] = pts[i].dx; by[i] = pts[i].dy;
        w.maxShift = std::max(w.maxShift, std::hypot(pts[i].dx, pts[i].dy));
    }
    // Gaussian elimination, partial pivoting (symmetric positive definite + ridge).
    for (size_t c = 0; c < n; ++c) {
        size_t piv = c;
        for (size_t r = c + 1; r < n; ++r) if (std::fabs(a[r * n + c]) > std::fabs(a[piv * n + c])) piv = r;
        if (std::fabs(a[piv * n + c]) < 1e-12) return FaceSwapLayoutWarp{};
        if (piv != c) {
            for (size_t k = 0; k < n; ++k) std::swap(a[c * n + k], a[piv * n + k]);
            std::swap(bx[c], bx[piv]); std::swap(by[c], by[piv]);
        }
        for (size_t r = c + 1; r < n; ++r) {
            const double m = a[r * n + c] / a[c * n + c];
            if (m == 0.0) continue;
            for (size_t k = c; k < n; ++k) a[r * n + k] -= m * a[c * n + k];
            bx[r] -= m * bx[c]; by[r] -= m * by[c];
        }
    }
    for (size_t c = n; c-- > 0;) {
        for (size_t k = c + 1; k < n; ++k) { bx[c] -= a[c * n + k] * bx[k]; by[c] -= a[c * n + k] * by[k]; }
        bx[c] /= a[c * n + c]; by[c] /= a[c * n + c];
    }
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(bx[i]) || !std::isfinite(by[i])) return FaceSwapLayoutWarp{};
        w.anchor[i] = {pts[i].tx + pts[i].dx, pts[i].ty + pts[i].dy, float(bx[i]), float(by[i])};
    }
    w.count = uint32_t(n);
    w.valid = true;
    return w;
}

std::array<float, 2> faceSwapLayoutDisplacement(const FaceSwapLayoutWarp& w, float x, float y) {
    float dx = 0.0f, dy = 0.0f;
    const float inv2s2 = 1.0f / (2.0f * w.sigma * w.sigma);
    for (uint32_t i = 0; i < w.count; ++i) {
        const auto& a = w.anchor[i];
        const float g = std::exp(-((x - a[0]) * (x - a[0]) + (y - a[1]) * (y - a[1])) * inv2s2);
        dx += a[2] * g; dy += a[3] * g;
    }
    return {dx, dy};
}

} // namespace veyra::beauty
