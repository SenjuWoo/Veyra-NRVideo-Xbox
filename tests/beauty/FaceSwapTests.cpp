// Targeted face swap, pure CPU pieces: pack loading, identity gate, pose
// picking, the crop affine, and the beauty settings v35 round-trip.
#include "veyra/beauty/FaceSwapGate.h"
#include "veyra/beauty/FaceSwapLooks.h"
#include "veyra/beauty/FaceSwapPack.h"
#include "veyra/beauty/FaceSwapTarget.h"
#include "veyra/engine/BeautySettings.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace veyra::beauty;

static int failures = 0;
static int checks = 0;
#define CHECK(cond) do { ++checks; if (!(cond)) { ++failures; std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); } } while (0)

static bool near(float a, float b, float eps = 1e-4f) { return std::fabs(a - b) <= eps; }

static void writeBytes(const fs::path& path, const std::vector<uint8_t>& data) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
}

static fs::path makePack(const fs::path& dir, const std::string& manifest, uint32_t cropSize = 128,
                         bool shortCrop = false) {
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    const std::vector<uint8_t> crop(shortCrop ? 16 : size_t(cropSize) * cropSize * 4, 200);
    writeBytes(dir / "e0_target.rgba", crop);
    writeBytes(dir / "e0_source.rgba", crop);
    std::ofstream out(dir / "pack.txt");
    out << manifest;
    return dir;
}

static std::string embeddingText(float first) {
    std::ostringstream out;
    out << first;
    for (int i = 1; i < 512; ++i) out << " 0";
    return out.str();
}

static void testPackLoad() {
    const fs::path root = fs::temp_directory_path() / "veyra-face-swap-tests";
    FaceSwapPack pack;
    std::string error;
    const std::string lm = "0.35 0.40 0.65 0.40 0.50 0.55 0.40 0.75 0.60 0.75";
    std::string pts;
    for (int i = 0; i < 936; ++i) pts += (i ? " 0.25" : "0.25");
    const std::string tris = " 1 0 1 2";
    const std::string good = "VEYRA_FACE_SWAP_PACK 6 128 0.5 1\nfront 0.01 -0.02 1 0 e0_target.rgba e0_source.rgba " + lm + " " + pts + tris + " " +
                             embeddingText(1.0f) + " -\n";
    CHECK(loadFaceSwapPack(makePack(root / "good", good), pack, error));
    CHECK(pack.size == 128 && pack.entries.size() == 1 && pack.hasEmbeddings());
    CHECK(pack.entries[0].hasLandmarks && near(pack.entries[0].sourceLandmarks[4], 0.50f));
    CHECK(pack.entries[0].points.size() == 468 && pack.entries[0].triangles.size() == 1 &&
          pack.entries[0].triangles[0][2] == 2);
    CHECK(near(pack.entries[0].embedding[0], 1.0f, 1e-5f));
    CHECK(pack.entries[0].targetRgba.size() == 128u * 128u * 4u);

    FaceSwapPack bad;
    CHECK(!loadFaceSwapPack(makePack(root / "badmagic", "NOPE 3 128 0.5 1\n"), bad, error));
    CHECK(!loadFaceSwapPack(makePack(root / "short", good, 128, true), bad, error));
    const std::string escape = "VEYRA_FACE_SWAP_PACK 6 128 0.5 1\nfront 0 0 0 0 ../e0_target.rgba e0_source.rgba 0 0 0 0 0 0 0 0 0 0 " + pts + tris + " -\n";
    CHECK(!loadFaceSwapPack(makePack(root / "escape", escape), bad, error));
    const std::string zeroEmb = "VEYRA_FACE_SWAP_PACK 6 128 0.5 1\nfront 0 0 1 0 e0_target.rgba e0_source.rgba 0 0 0 0 0 0 0 0 0 0 " + pts + tris + " " +
                                embeddingText(0.0f) + " -\n";
    CHECK(!loadFaceSwapPack(makePack(root / "zeroemb", zeroEmb), bad, error));
    const std::string noEmb = "VEYRA_FACE_SWAP_PACK 6 128 0.5 1\nfront 0.1 0.2 0 0 e0_target.rgba e0_source.rgba 0 0 0 0 0 0 0 0 0 0 " + pts + tris + " -\n";
    CHECK(loadFaceSwapPack(makePack(root / "noemb", noEmb), pack, error));
    CHECK(!pack.hasEmbeddings());
    std::error_code ec;
    fs::remove_all(root, ec);
}

static FaceSwapTrack track(uint32_t id, float identity = -1.0f, float area = 0.01f) {
    FaceSwapTrack t;
    t.id = id;
    t.cx = 0.5f; t.cy = 0.5f;
    t.hw = std::sqrt(area) / 2.0f; t.hh = t.hw;
    t.score = 0.9f;
    t.presence = 1.0f;
    t.identity = identity;
    t.identityKnown = identity >= 0.0f;
    return t;
}

static void testGate() {
    FaceSwapGate gate;
    gate.configure(0.5f, true);
    const std::vector<FaceSwapTrack> lucia{track(7, 0.8f)};
    CHECK(gate.update(lucia, 0.6f).slot == -1);            // first hit only counts
    const auto locked = gate.update(lucia, 0.6f);
    CHECK(locked.slot == 0 && locked.id == 7);             // second consecutive hit locks
    CHECK(gate.update({track(7, 0.45f)}, 0.6f).slot == 0); // hysteresis dip (0.5 - 0.12) keeps the lock
    CHECK(gate.update({track(7, 0.2f)}, 0.6f).slot == -1); // contradiction drops it this evaluation
    CHECK(gate.update({track(7, 0.2f)}, 0.6f).slot == -1);
    CHECK(gate.update({track(7, 0.2f)}, 0.6f).slot == -1); // third miss unlocks
    CHECK(!gate.locked());
    // A different face never locks in embedding mode, however large.
    FaceSwapGate other;
    other.configure(0.5f, true);
    for (int i = 0; i < 4; ++i) CHECK(other.update({track(9, 0.1f, 0.2f)}, 0.6f).slot == -1);
    // Delayed identity (the ROI scores a few evaluations late) still locks:
    // unknown evaluations while searching must not reset the hit count.
    FaceSwapGate delayed;
    delayed.configure(0.5f, true);
    CHECK(delayed.update({track(4)}, 0.6f).slot == -1);
    CHECK(delayed.update({track(4)}, 0.6f).slot == -1);
    CHECK(delayed.update({track(4)}, 0.6f).slot == -1);
    CHECK(delayed.update({track(4, 0.9f)}, 0.6f).slot == -1);
    CHECK(delayed.update({track(4, 0.9f)}, 0.6f).slot == 0);
    // Low presence never locks.
    FaceSwapGate faint;
    faint.configure(0.5f, true);
    auto ghost = track(3, 0.9f);
    ghost.presence = 0.2f;
    for (int i = 0; i < 3; ++i) CHECK(faint.update({ghost}, 0.6f).slot == -1);
    // One frame where the locked face dips below eligibility keeps the lock.
    FaceSwapGate dip;
    dip.configure(0.5f, true);
    dip.update({track(7, 0.9f)}, 0.6f);
    CHECK(dip.update({track(7, 0.9f)}, 0.6f).slot == 0);
    auto dipped = track(7, 0.9f);
    dipped.presence = 0.3f;
    CHECK(dip.update({dipped}, 0.6f).slot == -1);
    CHECK(dip.update({track(7)}, 0.6f).slot == 0 && dip.locked());
    // The tracker loses the target and restarts it with a new id at the same
    // spot: the new track inherits the lock at once, without an identity.
    FaceSwapGate lost;
    lost.configure(0.5f, true);
    lost.update({track(7, 0.9f)}, 0.6f);
    CHECK(lost.update({track(7, 0.9f)}, 0.6f).slot == 0);
    for (int i = 0; i < 3; ++i) lost.update({}, 0.6f);
    CHECK(!lost.locked());
    auto far = track(9); far.cx = 0.1f;
    auto far2 = track(10); far2.cx = 0.9f;
    CHECK(lost.update({far, far2}, 0.6f).slot == -1);                   // two faces, neither at the spot: no
    CHECK(lost.update({far, track(8, 0.1f)}, 0.6f).slot == -1);         // same spot but someone else: no
    const auto inherited = lost.update({far, track(8)}, 0.6f);
    CHECK(inherited.slot == 1 && inherited.id == 8u);
    // The only face in the picture inherits a lost lock anywhere, for ~15 s,
    // whatever its (unsteady) recognition score.
    FaceSwapGate sole;
    sole.configure(0.5f, true);
    sole.update({track(7, 0.9f)}, 0.6f);
    CHECK(sole.update({track(7, 0.9f)}, 0.6f).slot == 0);
    for (int i = 0; i < 3; ++i) sole.update({}, 0.6f);
    for (int i = 0; i < 300; ++i) sole.update({}, 0.6f);
    auto alone = track(11, 0.05f); alone.cx = 0.2f;
    const auto back = sole.update({alone}, 0.6f);
    CHECK(back.slot == 0 && back.id == 11u && sole.locked());
    FaceSwapGate stale;
    stale.configure(0.5f, true);
    stale.update({track(7, 0.9f)}, 0.6f);
    stale.update({track(7, 0.9f)}, 0.6f);
    for (int i = 0; i < 1000; ++i) stale.update({}, 0.6f);
    CHECK(stale.update({alone}, 0.6f).slot == -1);                      // long gone: a new face needs a match
    // A lock dropped for showing someone else is not inherited.
    FaceSwapGate shown;
    shown.configure(0.5f, true);
    shown.update({track(7, 0.9f)}, 0.6f);
    shown.update({track(7, 0.9f)}, 0.6f);
    for (int i = 0; i < 3; ++i) shown.update({track(7, 0.1f)}, 0.6f);
    CHECK(!shown.locked());
    CHECK(shown.update({track(8)}, 0.6f).slot == -1);
}

static void testNoHandoffAlone() {
    // Nobody else in the picture: a run of non-matching results never hands off.
    const float threshold = 0.5f;
    const auto pack = [&](const FaceSwapEmbedding& e) { return e[0]; };
    FaceSwapIdentityTrack t;
    auto e = FaceSwapEmbedding{}; e[0] = 1.0f;
    for (int i = 0; i < 6; ++i) faceSwapIdentityStep(t, e, pack, 1.0f, -1.0f, threshold, 1.0f, 1000.0 + i * 250.0, i * 250.0, false, false);
    bool handed = false;
    for (int i = 0; i < 12; ++i) {
        auto other = FaceSwapEmbedding{}; other[1 + (i % 3)] = 1.0f;
        handed = handed || faceSwapIdentityStep(t, other, pack, 0.0f, -1.0f, threshold, 1.0f, 3000.0 + i * 250.0, 3000.0 + i * 250.0, true, false).handoff;
    }
    CHECK(!handed);
    bool handedWithOthers = false;
    for (int i = 0; i < 12; ++i) {
        auto other = FaceSwapEmbedding{}; other[1 + (i % 3)] = 1.0f;
        handedWithOthers = handedWithOthers || faceSwapIdentityStep(t, other, pack, 0.0f, -1.0f, threshold, 1.0f, 6000.0 + i * 250.0, 6000.0 + i * 250.0, true, true).handoff;
    }
    CHECK(handedWithOthers);
}

static void testGateFallback() {
    FaceSwapGate gate;
    gate.configure(0.5f, false);
    const std::vector<FaceSwapTrack> two{track(1, -1, 0.01f), track(2, -1, 0.09f)};
    CHECK(gate.update(two, 0.6f).slot == -1);
    const auto decision = gate.update(two, 0.6f);
    CHECK(decision.slot == 1 && decision.id == 2);   // the largest face
}

static void testPosePick() {
    FaceSwapPack pack;
    pack.entries.resize(3);
    pack.entries[0].yaw = 0.0f; pack.entries[0].pitch = 0.0f;
    pack.entries[1].yaw = 0.3f; pack.entries[1].pitch = 0.1f;
    pack.entries[2].yaw = -0.3f; pack.entries[2].pitch = -0.2f;
    float distance = -1;
    CHECK(pickFaceSwapEntry(pack, 0.28f, 0.09f, distance) == 1);
    CHECK(near(distance, std::sqrt(0.02f * 0.02f + 0.01f * 0.01f), 1e-5f));
    CHECK(pickFaceSwapEntry(pack, -0.29f, -0.19f, distance) == 2);
    CHECK(near(faceSwapPoseFade(0.0f, 0.6f), 1.0f));
    CHECK(near(faceSwapPoseFade(0.3f, 0.6f), 0.5f));
    CHECK(near(faceSwapPoseFade(0.9f, 0.6f), 0.0f));
    CHECK(near(faceSwapPoseFade(0.1f, 0.0f), 0.0f));
}

static void testAffine() {
    // Level face, square node: centre maps to the crop centre, a point one crop
    // side to the right of centre maps one full crop width right in UV.
    const auto m = faceSwapAffine(0.5f, 0.5f, 0.1f, 0.1f, 1.0f, 0.0f, 1920.0f, 1080.0f);
    const auto uv = [&](float x, float y) { return std::pair{m[0] * x + m[1] * y + m[4], m[2] * x + m[3] * y + m[5]}; };
    const auto centre = uv(0.5f * 1920.0f, 0.5f * 1080.0f);
    CHECK(near(centre.first, 0.5f, 1e-5f) && near(centre.second, 0.5f, 1e-5f));
    const float side = 2.0f * 0.1f * 1920.0f * kFaceSwapCropScale;   // long side is the width in pixels
    const auto right = uv(0.5f * 1920.0f + side, 0.5f * 1080.0f);
    CHECK(near(right.first, 1.5f, 1e-5f) && near(right.second, 0.5f, 1e-5f));
    // Rolled 90 degrees: the face's right direction is image-down.
    const auto r = faceSwapAffine(0.5f, 0.5f, 0.1f, 0.1f, 0.0f, 1.0f, 1000.0f, 1000.0f);
    const auto mapped = std::pair{r[0] * 500.0f + r[1] * 600.0f + r[4], r[2] * 500.0f + r[3] * 600.0f + r[5]};
    CHECK(near(mapped.first, 0.5f + 100.0f / (200.0f * kFaceSwapCropScale), 1e-5f));
    CHECK(near(mapped.second, 0.5f, 1e-5f));
    // Cosine helper.
    std::array<float, 512> a{}, b{};
    a[0] = 1.0f; b[1] = 1.0f;
    CHECK(near(faceSwapCosine(a, b), 0.0f, 1e-6f));
    CHECK(near(faceSwapCosine(a, a), 1.0f, 1e-6f));
    // Landmark affine recovers a known transform (scale 0.002, shear, offset).
    const std::array<std::array<float, 2>, 3> src{{{0.35f, 0.40f}, {0.65f, 0.40f}, {0.50f, 0.75f}}};
    const float km[6] = {0.002f, 0.0003f, -0.0002f, 0.0021f, 0.12f, 0.05f};
    std::array<std::array<float, 2>, 3> live;
    for (int i = 0; i < 3; ++i) {
        // Invert uv = M*p + t for the live points (the solver maps live -> uv).
        const float u = src[size_t(i)][0] - km[4], v = src[size_t(i)][1] - km[5];
        const float det = km[0] * km[3] - km[1] * km[2];
        live[size_t(i)] = {(km[3] * u - km[1] * v) / det, (-km[2] * u + km[0] * v) / det};
    }
    std::array<float, 6> fitted{};
    CHECK(faceSwapLandmarkAffine(live, src, fitted));
    for (int i = 0; i < 3; ++i) {
        const float u = fitted[0] * live[size_t(i)][0] + fitted[1] * live[size_t(i)][1] + fitted[4];
        const float v = fitted[2] * live[size_t(i)][0] + fitted[3] * live[size_t(i)][1] + fitted[5];
        CHECK(near(u, src[size_t(i)][0], 1e-4f) && near(v, src[size_t(i)][1], 1e-4f));
    }
    // Collinear live points are rejected.
    const std::array<std::array<float, 2>, 3> flat{{{0.0f, 0.0f}, {1.0f, 1.0f}, {2.0f, 2.0f}}};
    std::array<float, 6> unused{};
    CHECK(!faceSwapLandmarkAffine(flat, src, unused));
    // Least-squares fit over many noisy correspondences recovers the transform.
    {
        std::vector<std::array<float, 2>> livePts, dstPts;
        for (int i = 0; i < 40; ++i) {
            const float x = 80.0f + float((i * 37) % 200), y = 60.0f + float((i * 53) % 180);
            livePts.push_back({x, y});
            dstPts.push_back({km[0] * x + km[1] * y + km[4], km[2] * x + km[3] * y + km[5]});
        }
        std::array<float, 6> lsq{};
        CHECK(faceSwapFitAffine(livePts, dstPts, lsq));
        for (int i = 0; i < 3; ++i) {
            const float u = lsq[0] * livePts[size_t(i)][0] + lsq[1] * livePts[size_t(i)][1] + lsq[4];
            const float v = lsq[2] * livePts[size_t(i)][0] + lsq[3] * livePts[size_t(i)][1] + lsq[5];
            CHECK(near(u, dstPts[size_t(i)][0], 1e-3f) && near(v, dstPts[size_t(i)][1], 1e-3f));
        }
        std::vector<std::array<float, 2>> few{{0.0f, 0.0f}, {1.0f, 1.0f}};
        CHECK(!faceSwapFitAffine(few, few, lsq));
    }
    // Similarity from the eyes: a pure scale+rotate maps both eyes exactly.
    std::array<float, 6> sim{};
    CHECK(faceSwapSimilarityAffine({100.0f, 200.0f}, {300.0f, 210.0f}, {0.35f, 0.40f}, {0.65f, 0.40f}, sim));
    const float su = sim[0] * 100.0f + sim[1] * 200.0f + sim[4];
    const float sv = sim[2] * 100.0f + sim[3] * 200.0f + sim[5];
    const float su2 = sim[0] * 300.0f + sim[1] * 210.0f + sim[4];
    const float sv2 = sim[2] * 300.0f + sim[3] * 210.0f + sim[5];
    CHECK(near(su, 0.35f, 1e-4f) && near(sv, 0.40f, 1e-4f));
    CHECK(near(su2, 0.65f, 1e-4f) && near(sv2, 0.40f, 1e-4f));
    // Uniform scale: |m00| == |m11| and no shear (m01 == -m10 for a rotation).
    CHECK(near(std::fabs(sim[0]), std::fabs(sim[3]), 1e-6f));
    CHECK(near(sim[1], -sim[2], 1e-6f));
    // Ellipse from the same landmarks: centred between eyes and mouth, wider than tall-ish.
    const std::array<float, 10> lmArr{0.35f, 0.40f, 0.65f, 0.40f, 0.50f, 0.55f, 0.40f, 0.75f, 0.60f, 0.75f};
    const auto ellipse = faceSwapEllipse(lmArr);
    CHECK(near(ellipse[0], 0.50f) && ellipse[2] > 0.15f && ellipse[3] > 0.25f);
    // Template scaling: 128 keeps the 112 pixel size, x shifted by +8 (InsightFace estimate_norm).
    const auto tpl128 = faceSwapTemplate(128.0f);
    CHECK(near(tpl128[0][0], 38.2946f + 8.0f, 1e-3f));
    CHECK(near(tpl128[2][1], 71.7366f, 1e-3f));
    // Similarity fit recovers a known rotation+scale+translation exactly.
    {
        const float c = std::cos(0.2f), s = std::sin(0.2f), sc = 1.7f;
        const float mm[6] = {sc * c, -sc * s, sc * s, sc * c, 13.0f, -7.0f};
        std::vector<std::array<float, 2>> live5, dst5;
        for (int i = 0; i < 5; ++i) {
            const float x = 50.0f + 37.0f * float(i), y = 80.0f + 29.0f * float(i * i % 7);
            live5.push_back({x, y});
            dst5.push_back({mm[0] * x + mm[1] * y + mm[4], mm[2] * x + mm[3] * y + mm[5]});
        }
        std::array<float, 6> fit{};
        CHECK(faceSwapFitSimilarity(live5, dst5, fit));
        for (int i = 0; i < 6; ++i) CHECK(near(fit[size_t(i)], mm[i], 1e-4f));
    }
}

static void testSettingsRoundTrip() {
    using namespace veyra::engine;
    BeautySettings in;
    in.enabled = true;
    in.swap = true;
    in.swapStrength = 0.75f;
    in.swapMatch = 0.55f;
    in.swapMaxPose = 0.8f;
    in.onlyTarget = true;
    std::ostringstream out;
    writeBeauty(out, in, true);
    std::istringstream back(out.str());
    BeautySettings restored;
    CHECK(readBeauty(back, restored, true));
    CHECK(restored == in);
    CHECK(restored.swapActive());
    // Without the v35 tokens the swap fields stay at their defaults.
    std::ostringstream plain;
    writeBeauty(plain, in, false);
    std::istringstream backPlain(plain.str());
    BeautySettings legacy;
    CHECK(readBeauty(backPlain, legacy, false));
    CHECK(!legacy.swap && near(legacy.swapMatch, 0.45f));
    // v36 adds the head-shape gain after the swap fields; a v35 block keeps the default.
    in.swapShape = 0.6f;
    std::ostringstream shaped;
    writeBeauty(shaped, in, true, true);
    std::istringstream backShaped(shaped.str());
    BeautySettings withShape;
    CHECK(readBeauty(backShaped, withShape, true, true) && withShape == in);
    std::ostringstream v35;
    writeBeauty(v35, in, true, false);
    std::istringstream backV35(v35.str());
    BeautySettings noShape;
    CHECK(readBeauty(backV35, noShape, true, false) && noShape.swapShape == BeautySettings::kDefaultSwapShape);
    // Detection pack name round-trips; an invalid name fails validation.
    BeautyDetection detection;
    detection.setSwapPackName("lucia-default");
    std::ostringstream dout;
    writeBeautyDetection(dout, detection, true);
    std::istringstream dback(dout.str());
    BeautyDetection drestored;
    CHECK(readBeautyDetection(dback, drestored, true));
    CHECK(drestored.swapPackName() == "lucia-default");
    BeautyDetection invalid;
    invalid.setSwapPackName("bad/name");
    CHECK(!invalid.validate().empty());
    BeautySettings outOfRange;
    outOfRange.swapMatch = 1.5f;
    CHECK(!outOfRange.validate().empty());
}

// Synthetic identities: unit vectors along mixed axes; `mix` of 0 is the
// person, rising mix moves toward another identity (a look change or a
// different face).
static FaceSwapEmbedding identity(int axis, int other = -1, float mix = 0.0f) {
    FaceSwapEmbedding raw{};
    raw[size_t(axis)] = 1.0f - mix;
    if (other >= 0) raw[size_t(other)] = mix;
    FaceSwapEmbedding n{};
    faceSwapNormalize(raw, n);
    return n;
}

static void testLooks() {
    FaceSwapLooks looks;
    CHECK(looks.best(identity(0)) == -1.0f);
    CHECK(looks.learn(identity(0, 1, 0.5f), 0.4f));          // novel vs the pack (0.4): learned
    CHECK(!looks.learn(identity(0, 1, 0.52f), 0.4f));        // the same look again: not novel
    CHECK(!looks.learn(identity(2), 0.8f));                  // already close to a pack reference
    CHECK(looks.size() == 1);
    for (int i = 0; i < int(FaceSwapLooks::kMaxLooks) + 4; ++i) looks.learn(identity(10 + i), 0.0f);
    CHECK(looks.size() == FaceSwapLooks::kMaxLooks);         // bounded, oldest replaced
    CHECK(looks.best(identity(0, 1, 0.5f)) < 0.5f);          // the first look was the oldest
    CHECK(near(looks.best(identity(10 + int(FaceSwapLooks::kMaxLooks) + 3)), 1.0f));
    const auto dir = fs::temp_directory_path() / "veyra-face-swap-looks-test";
    fs::create_directories(dir);
    const auto file = dir / "learned-looks.bin";
    std::string error;
    CHECK(looks.save(file, error) && !looks.dirty());
    FaceSwapLooks loaded;
    CHECK(loaded.load(file, error) && loaded.size() == looks.size());
    CHECK(near(loaded.best(identity(10 + int(FaceSwapLooks::kMaxLooks) + 3)), 1.0f));
    writeBytes(file, {'b', 'a', 'd'});
    CHECK(!loaded.load(file, error) && loaded.size() == 0);   // a damaged file is ignored, not trusted
    std::error_code ec;
    fs::remove_all(dir, ec);
    CHECK(loaded.load(dir / "missing.bin", error));            // nothing learned yet is fine
}


// Head-shape transfer: outline profiles of synthetic faces (ellipses in the
// template) and the donor / target ratios.
static void testShape() {
    const float cx = 0.5f, mouthY = 0.72f;
    const auto ellipse = [](float halfW, float top, float chin) {
        return [=](int x, int y) {
            const float u = (float(x) + 0.5f) / 512.0f - 0.5f, v = (float(y) + 0.5f) / 512.0f;
            const float centre = 0.5f * (top + chin), ry = 0.5f * (chin - top);
            const float d = (u * u) / (halfW * halfW) + (v - centre) * (v - centre) / (ry * ry);
            return d <= 1.0f;
        };
    };
    const auto target = faceSwapShapeProfile(ellipse(0.32f, 0.20f, 0.95f), 512, cx, mouthY);
    const auto donor = faceSwapShapeProfile(ellipse(0.26f, 0.20f, 0.90f), 512, cx, mouthY);
    int rows = 0;
    for (auto v : target.valid) rows += v;
    CHECK(rows > 40);
    // Row through the ellipse centre: the full width.
    const int mid = int((0.575f - kShapeY0) / (kShapeY1 - kShapeY0) * kShapeRows);
    CHECK(target.valid[size_t(mid)] && std::fabs((target.right[size_t(mid)] - target.left[size_t(mid)]) - 0.64f) < 0.02f);
    CHECK(std::fabs(target.chin - 0.95f) < 0.01f && std::fabs(donor.chin - 0.90f) < 0.01f);
    CHECK(faceSwapShapeFrontal(target, cx));
    // An off-centre face is not frontal (no reference sample).
    const auto shifted = faceSwapShapeProfile([&](int x, int y) { return ellipse(0.32f, 0.20f, 0.95f)(x - 40, y); }, 512, cx, mouthY);
    CHECK(!faceSwapShapeFrontal(shifted, cx));
    FaceSwapShapeReference ref;
    CHECK(!faceSwapShapeRatios(donor, ref, mouthY).valid);   // no reference yet
    for (int i = 0; i < 6; ++i) CHECK(ref.add(target));
    CHECK(ref.ready());
    // A narrower donor face of the same outline: the ratios carry the outline
    // relative to the cheekbones, so the rows stay ~1; the same chin length on
    // a narrower face reads as a longer chin (0.26 vs 0.32: 1.23, clamped).
    const auto ratios = faceSwapShapeRatios(faceSwapShapeProfile(ellipse(0.26f, 0.20f, 0.95f), 512, cx, mouthY), ref, mouthY);
    CHECK(ratios.valid);
    for (int b = 2; b < 14; ++b) CHECK(std::fabs(ratios.width[size_t(b)] - 1.0f) < 0.04f);
    CHECK(std::fabs(ratios.chin - 1.20f) < 1e-4f);
    // Every bin stays in [0.70, 1.03], also for a differently shaped donor.
    const auto other = faceSwapShapeRatios(donor, ref, mouthY);
    CHECK(other.valid);
    for (float w : other.width) CHECK(w >= 0.70f && w <= 1.03f);
    // A tapered donor jaw (same cheeks, lower half 0.24 wide instead of
    // 0.32): the jaw rows narrow to ~0.75, the cheek rows stay.
    const auto vJaw = [&](int x, int y) {
        const float v = (float(y) + 0.5f) / 512.0f;
        return v <= 0.575f ? ellipse(0.32f, 0.20f, 0.95f)(x, y) : ellipse(0.24f, 0.20f, 0.95f)(x, y);
    };
    const auto tapered = faceSwapShapeRatios(faceSwapShapeProfile(vJaw, 512, cx, mouthY), ref, mouthY);
    CHECK(tapered.valid);
    CHECK(std::fabs(tapered.width[4] - 1.0f) < 0.05f);    // y ~0.49: cheeks
    CHECK(std::fabs(tapered.width[11] - 0.75f) < 0.05f);  // y ~0.80: jaw
    CHECK(std::fabs(tapered.chin - 1.0f) < 0.03f);
    // A longer donor chin (relative to its cheeks) lengthens the target's.
    const auto longChin = faceSwapShapeRatios(faceSwapShapeProfile(ellipse(0.30f, 0.20f, 0.98f), 512, cx, mouthY), ref, mouthY);
    CHECK(longChin.valid && longChin.chin > 1.05f);
    // Same face both sides: no change.
    const auto same = faceSwapShapeRatios(target, ref, mouthY);
    for (float w : same.width) CHECK(std::fabs(w - 1.0f) < 0.01f);
    CHECK(std::fabs(same.chin - 1.0f) < 0.01f);
    // The reference freezes after kMaxSamples.
    while (ref.add(target)) {}
    CHECK(ref.samples == FaceSwapShapeReference::kMaxSamples);
    ref.clear();
    CHECK(!ref.ready());
}

static void testIdentityStep() {
    // References: the pack knows person 0 (one look).
    const auto pack = [](const FaceSwapEmbedding& e) { return e[0] > 0 ? e[0] : 0.0f; };
    const float threshold = 0.23f;
    FaceSwapIdentityTrack t;
    // Not locked: plain scoring and aggregation.
    auto s = faceSwapIdentityStep(t, identity(0, 1, 0.55f), pack, pack(identity(0, 1, 0.55f)), -1.0f, threshold, -1.0f, -1.0, 0.0);
    CHECK(!s.handoff && !s.learn && t.frame > 0.6f);
    s = faceSwapIdentityStep(t, identity(0, 1, 0.6f), pack, pack(identity(0, 1, 0.6f)), -1.0f, threshold, -1.0f, -1.0, 250.0);
    CHECK(t.aggregate > 0.0f && t.effective >= t.frame);
    // Locked, the look drifts (glasses / new hair): same person, visible face,
    // well past the learn delay -> learned once it is novel.
    FaceSwapIdentityTrack lk;
    for (int i = 0; i < 4; ++i) {
        const float mix = 0.3f + 0.08f * float(i);
        faceSwapIdentityStep(lk, identity(0, 3, mix), pack, pack(identity(0, 3, mix)), -1.0f, threshold, 0.9f, 2000.0 + 250.0 * i, 250.0 * i);
    }
    s = faceSwapIdentityStep(lk, identity(0, 3, 0.62f), pack, pack(identity(0, 3, 0.62f)), -1.0f, threshold, 0.9f, 3500.0, 1250.0);
    CHECK(!s.handoff && s.learn);
    // ... but not under a mask (low visibility) or right after the lock.
    FaceSwapIdentityTrack masked = lk;
    s = faceSwapIdentityStep(masked, identity(0, 3, 0.64f), pack, pack(identity(0, 3, 0.64f)), -1.0f, threshold, 0.3f, 3750.0, 1500.0);
    CHECK(!s.learn && !s.handoff);
    FaceSwapIdentityTrack early = lk;
    s = faceSwapIdentityStep(early, identity(0, 3, 0.64f), pack, pack(identity(0, 3, 0.64f)), -1.0f, threshold, 0.9f, 400.0, 1500.0);
    CHECK(!s.learn);
    // A full mask: every score near zero, the face mostly hidden -> the lock stays.
    FaceSwapIdentityTrack covered = lk;
    for (int i = 0; i < 6; ++i) {
        s = faceSwapIdentityStep(covered, identity(0, 5, 0.97f), pack, pack(identity(0, 5, 0.97f)), -1.0f, threshold, 0.2f, 4000.0 + 250.0 * i, 2000.0 + 250.0 * i);
        CHECK(!s.handoff);
    }
    // The tracker hands the id to someone else (an NPC walks through): the
    // embedding jumps and matches nothing. Visible share unknown (no occlusion
    // models): it takes a third result, since an unseen mask looks the same.
    FaceSwapIdentityTrack handed = lk;
    s = faceSwapIdentityStep(handed, identity(7), pack, 0.0f, -1.0f, threshold, -1.0f, 4000.0, 2000.0);
    CHECK(!s.handoff);
    s = faceSwapIdentityStep(handed, identity(7, 8, 0.1f), pack, 0.0f, -1.0f, threshold, -1.0f, 4250.0, 2250.0);
    CHECK(!s.handoff);
    s = faceSwapIdentityStep(handed, identity(7, 8, 0.12f), pack, 0.0f, -1.0f, threshold, -1.0f, 4500.0, 2500.0);
    CHECK(s.handoff);    // the break, confirmed twice by results matching nothing
    CHECK(handed.bestPack <= 0.01f && handed.effective < threshold);   // the old face's evidence is dropped
    // Same NPC seen uncovered (visible share known): the same two results.
    FaceSwapIdentityTrack handed2 = lk;
    s = faceSwapIdentityStep(handed2, identity(7), pack, 0.0f, -1.0f, threshold, 0.9f, 4000.0, 2000.0);
    CHECK(!s.handoff);
    s = faceSwapIdentityStep(handed2, identity(7, 8, 0.1f), pack, 0.0f, -1.0f, threshold, 0.9f, 4250.0, 2250.0);
    CHECK(s.handoff);
    // A mask the occluder only half sees (visible 0.64, measured on a drawn
    // eye-hole mask); the first result still carries the unmasked visibility.
    FaceSwapIdentityTrack halfSeen = lk;
    s = faceSwapIdentityStep(halfSeen, identity(9, 0, 0.14f), pack, 0.14f, -1.0f, threshold, 0.95f, 4000.0, 2000.0);
    CHECK(!s.handoff);
    for (int i = 1; i < 6; ++i) {
        s = faceSwapIdentityStep(halfSeen, identity(9, 0, 0.14f), pack, 0.14f, -1.0f, threshold, 0.64f, 4000.0 + 250.0 * i, 2000.0 + 250.0 * i);
        CHECK(!s.handoff);
    }
    // The target puts on a mask in shot: the embedding jumps too, but the
    // face is covered -> no handoff however long it lasts.
    FaceSwapIdentityTrack maskOn = lk;
    for (int i = 0; i < 6; ++i) {
        s = faceSwapIdentityStep(maskOn, identity(9, 0, 0.05f), pack, pack(identity(9, 0, 0.05f)), -1.0f, threshold, 0.25f, 4000.0 + 250.0 * i, 2000.0 + 250.0 * i);
        CHECK(!s.handoff && !s.learn);
    }
    // Followed continuously (no scene change): results matching nothing unlock
    // only after a sustained run, not after the 2-3 a cut needs.
    FaceSwapIdentityTrack profile = lk;
    int lowHandoff = -1;
    for (int i = 0; i < 20 && lowHandoff < 0; ++i)
        if (faceSwapIdentityStep(profile, identity(5), pack, 0.0f, -1.0f, threshold, 0.9f, 4000.0 + 250.0 * i, 2000.0 + 250.0 * i, false).handoff)
            lowHandoff = i;
    CHECK(lowHandoff == 5);    // the jump away opened a break streak: 6 confirmations (~1.5 s)
    // Unstable embeddings matching nothing without a scene change: only a
    // sustained run unlocks (6 confirmed breaks), not the 2 a cut needs.
    FaceSwapIdentityTrack steady = lk;
    int firstHandoff = -1;
    for (int i = 0; i < 12 && firstHandoff < 0; ++i)
        if (faceSwapIdentityStep(steady, identity(i % 2 ? 5 : 6), pack, 0.0f, -1.0f, threshold, 0.9f, 4000.0 + 250.0 * i, 2000.0 + 250.0 * i, false).handoff)
            firstHandoff = i;
    CHECK(firstHandoff >= 5);
}

// Feature layout: a synthetic class map (rectangles for brows, eyes, nose,
// mouth) measured on the GPU's grid gives the right centres and spreads; a
// donor with narrower-set eyes and a narrower nose yields a warp that moves
// each target feature to the donor's spot exactly, is zero away from the
// face's features and respects the caps.
void testLayout() {
    struct Box { int cls; float x0, y0, x1, y1; };
    const auto mapOf = [](std::vector<Box> boxes) {
        return [boxes](int x, int y) {
            const float u = (float(x) + 0.5f) / 512.0f, v = (float(y) + 0.5f) / 512.0f;
            for (const auto& b : boxes) if (u >= b.x0 && u < b.x1 && v >= b.y0 && v < b.y1) return b.cls;
            return 1;   // skin
        };
    };
    const float cx = 0.5f;
    const std::vector<Box> target = {{2, 0.30f, 0.33f, 0.42f, 0.35f}, {3, 0.58f, 0.33f, 0.70f, 0.35f},
                                     {4, 0.31f, 0.40f, 0.41f, 0.43f}, {5, 0.59f, 0.40f, 0.69f, 0.43f},
                                     {10, 0.46f, 0.50f, 0.54f, 0.60f}, {12, 0.42f, 0.70f, 0.58f, 0.72f}, {13, 0.42f, 0.72f, 0.58f, 0.75f}};
    const auto sums = faceSwapLayoutSums(mapOf(target), 512, cx);
    const auto t = faceSwapLayoutFromSums(sums.data());
    CHECK(t.valid());
    CHECK(std::fabs(t.f[2].mx - 0.36f) < 0.004f && std::fabs(t.f[3].mx - 0.64f) < 0.004f);
    CHECK(std::fabs(t.f[4].my - 0.55f) < 0.004f);
    CHECK(std::fabs(t.f[5].mx - 0.50f) < 0.004f && std::fabs(t.f[5].my - 0.725f) < 0.004f);
    // Uniform run of width 0.10 -> std 0.10 / sqrt(12).
    CHECK(std::fabs(t.f[2].sx - 0.10f / std::sqrt(12.0f)) < 0.003f);
    // Class labels for the two sides do not matter (mirrored parser labels).
    std::vector<Box> mirrored = target;
    std::swap(mirrored[2].cls, mirrored[3].cls);
    const auto tm = faceSwapLayoutFromSums(faceSwapLayoutSums(mapOf(mirrored), 512, cx).data());
    CHECK(std::fabs(tm.f[2].mx - t.f[2].mx) < 1e-5f);
    // Nothing found: not valid, no warp.
    const auto none = faceSwapLayoutFromSums(faceSwapLayoutSums([](int, int) { return 1; }, 512, cx).data());
    CHECK(!none.valid());
    CHECK(!faceSwapLayoutWarp(none, t).valid);

    // Donor: eyes 0.02 closer each, nose 25 % narrower.
    std::vector<Box> donor = target;
    donor[2].x0 += 0.02f; donor[2].x1 += 0.02f; donor[3].x0 -= 0.02f; donor[3].x1 -= 0.02f;
    donor[4].x0 = 0.47f; donor[4].x1 = 0.53f;
    const auto d = faceSwapLayoutFromSums(faceSwapLayoutSums(mapOf(donor), 512, cx).data());
    const auto w = faceSwapLayoutWarp(d, t);
    CHECK(w.valid && w.count == 19);
    // At the donor's left eye centre the face is read from the target's eye centre.
    const auto at = [&](float x, float y) { return faceSwapLayoutDisplacement(w, x, y); };
    const auto e = at(d.f[2].mx, d.f[2].my);
    CHECK(std::fabs((d.f[2].mx - e[0]) - t.f[2].mx) < 0.002f);
    CHECK(std::fabs(e[1]) < 0.002f);
    const auto e2 = at(d.f[3].mx, d.f[3].my);
    CHECK(std::fabs((d.f[3].mx - e2[0]) - t.f[3].mx) < 0.002f);
    // The nose's side anchors move inwards (narrower nose).
    const float span = 1.7f * t.f[4].sx;
    const auto ns = at(t.f[4].mx + span * (d.f[4].sx / t.f[4].sx), t.f[4].my);
    CHECK(ns[0] < -0.004f);
    // Far from every feature (the forehead corner, the jaw) nothing moves.
    for (const auto& p : {std::array<float, 2>{0.10f, 0.10f}, std::array<float, 2>{0.15f, 0.85f}, std::array<float, 2>{0.85f, 0.60f}}) {
        const auto z = at(p[0], p[1]);
        CHECK(std::fabs(z[0]) < 1e-3f && std::fabs(z[1]) < 1e-3f);
    }
    CHECK(w.maxShift <= std::hypot(0.030f, 0.012f) + 1e-5f);
    // A wildly different parse (eyes 0.1 apart) is capped at 0.030 across.
    std::vector<Box> wild = target;
    wild[2].x0 += 0.10f; wild[2].x1 += 0.10f;
    const auto ww = faceSwapLayoutWarp(faceSwapLayoutFromSums(faceSwapLayoutSums(mapOf(wild), 512, cx).data()), t);
    CHECK(ww.valid && ww.maxShift <= std::hypot(0.030f, 0.012f) + 1e-5f);
    // The reference averages valid samples only and drops a feature seen in
    // under half of them.
    FaceSwapLayoutReference ref;
    CHECK(!ref.add(none));
    CHECK(ref.add(t) && ref.add(t));
    FaceSwapLayout noBrow = t;
    noBrow.f[0].valid = false;
    CHECK(ref.add(noBrow) && ref.add(noBrow) && ref.add(noBrow));
    const auto mean = ref.mean();
    CHECK(mean.valid() && !mean.f[0].valid && mean.f[1].valid);
    CHECK(std::fabs(mean.f[2].mx - t.f[2].mx) < 1e-6f);
}

// Target choice ("who to swap"). Synthetic embeddings with exact cosines:
// axis 0 is the target's look (the positive gallery), axis 1 a known
// look-alike (the negative gallery); the remainder goes to a filler axis so
// the vector stays unit length (different fillers = unrelated faces).
static FaceSwapEmbedding targetFace(float positive, float negative, int filler = 2) {
    FaceSwapEmbedding e{};
    e[0] = positive;
    e[1] = negative;
    e[size_t(filler)] = std::sqrt(std::max(0.0f, 1.0f - positive * positive - negative * negative));
    return e;
}

// Defaults: a clear, frontal, sharp, large face (trustworthy).
static FaceSwapObservation sighting(uint32_t id, const FaceSwapEmbedding& e, double ptsMs, float norm = 22.0f,
                                    float eye = 0.40f, float sharp = 2.0f, float px = 120.0f) {
    FaceSwapObservation o;
    o.trackId = id;
    o.embedding = e;
    o.norm = norm;
    o.eyeRatio = eye;
    o.sharpness = sharp;
    o.facePx = px;
    o.ptsMs = ptsMs;
    return o;
}

static FaceSwapTarget makeTarget(const FaceSwapTarget::Config& config = {}) {
    auto profile = std::make_shared<FaceSwapProfile>();
    profile->positive.push_back(targetFace(1.0f, 0.0f));
    profile->negative.push_back(targetFace(0.0f, 1.0f));
    FaceSwapTarget target;
    target.configure(config);
    target.setProfile(profile);
    return target;
}

static const FaceSwapTargetDecision& step(FaceSwapTarget& target, std::vector<uint32_t> present, double ptsMs) {
    return target.update(present, ptsMs);
}

static void testTarget() {
    const auto strongLook = targetFace(0.60f, 0.0f);
    const auto acceptLook = targetFace(0.35f, 0.0f);
    const auto lowLook = targetFace(0.05f, 0.0f);    // same filler as strongLook: chain cosine ~0.83
    {   // Scores and the empty-gallery conventions.
        auto t = makeTarget();
        const auto s = t.score(targetFace(0.6f, 0.2f));
        CHECK(near(s.positive, 0.6f, 1e-5f) && near(s.negative, 0.2f, 1e-5f));
        auto onlyPositive = std::make_shared<FaceSwapProfile>();
        onlyPositive->positive.push_back(targetFace(1.0f, 0.0f));
        FaceSwapTarget p;
        p.setProfile(onlyPositive);
        CHECK(p.score(targetFace(0.6f, 0.2f)).negative == 0.0f);
        FaceSwapTarget none;
        CHECK(none.score(strongLook).positive == -1.0f);
        CHECK(none.observe(sighting(1, strongLook, 0.0)) == FaceSwapVerdict::Neutral);
        CHECK(step(none, {1}, 0.0).lockedId == 0);
        CHECK(t.observe(sighting(0, strongLook, 0.0)) == FaceSwapVerdict::Neutral);   // id 0 is ignored
        CHECK(t.newestKnownId() == 0);
        CHECK(step(t, {}, 0.0).state == FaceSwapTargetState::NoFaces);
    }
    {   // One strong observation locks; leaving the picture unlocks (holdMs 0).
        auto t = makeTarget();
        CHECK(t.observe(sighting(1, strongLook, 0.0)) == FaceSwapVerdict::Strong);
        const auto& d = step(t, {1, 1, 0}, 0.0);
        CHECK(d.lockedId == 1 && d.state == FaceSwapTargetState::Locked && near(d.evidence, 2.0f) &&
              near(d.score, 0.60f, 1e-5f) && d.faces == 1);
        CHECK(step(t, {}, 100.0).lockedId == 0);
    }
    {   // One accept does not lock, two do.
        auto t = makeTarget();
        CHECK(t.observe(sighting(1, acceptLook, 0.0)) == FaceSwapVerdict::Accept);
        const auto& d = step(t, {1}, 0.0);
        CHECK(d.lockedId == 0 && d.state == FaceSwapTargetState::Searching && near(d.bestScore, 0.35f, 1e-5f));
        CHECK(t.observe(sighting(1, acceptLook, 100.0)) == FaceSwapVerdict::Accept);
        CHECK(step(t, {1}, 100.0).lockedId == 1);
    }
    {   // A known look-alike never locks, even at a strong positive score, and
        // unlocks a locked track at once.
        auto t = makeTarget();
        const auto alike = targetFace(0.42f, 0.80f);
        for (int i = 0; i < 4; ++i) {
            CHECK(t.observe(sighting(2, alike, 100.0 * i)) == FaceSwapVerdict::LookAlike);
            CHECK(step(t, {2}, 100.0 * i).lockedId == 0);
        }
        CHECK(near(t.evidence(2), -4.0f));
        t.observe(sighting(1, strongLook, 400.0));
        t.observe(sighting(1, strongLook, 500.0));
        CHECK(step(t, {1, 2}, 500.0).lockedId == 1 && near(t.evidence(1), 4.0f));
        CHECK(t.observe(sighting(1, alike, 600.0)) == FaceSwapVerdict::LookAlike);
        CHECK(step(t, {1, 2}, 600.0).lockedId == 0 && near(t.evidence(1), -4.0f));
    }
    {   // Untrustworthy low scores (non-face, profile, blur, tiny) say nothing.
        auto t = makeTarget();
        t.observe(sighting(1, strongLook, 0.0));
        t.observe(sighting(1, strongLook, 100.0));
        CHECK(step(t, {1}, 100.0).lockedId == 1);
        CHECK(t.observe(sighting(1, lowLook, 200.0, 10.0f)) == FaceSwapVerdict::Neutral);
        CHECK(t.observe(sighting(1, lowLook, 300.0, 22.0f, 0.20f)) == FaceSwapVerdict::Neutral);
        CHECK(t.observe(sighting(1, lowLook, 400.0, 22.0f, 0.40f, 0.3f)) == FaceSwapVerdict::Neutral);
        CHECK(t.observe(sighting(1, lowLook, 500.0, 22.0f, 0.40f, 2.0f, 20.0f)) == FaceSwapVerdict::Neutral);
        const auto& d = step(t, {1}, 500.0);
        CHECK(d.lockedId == 1 && near(d.evidence, 4.0f));
    }
    {   // Two trustworthy rejects take a full lock 4 -> 2 -> 0 and unlock it; one does not.
        auto t = makeTarget();
        t.observe(sighting(1, strongLook, 0.0));
        t.observe(sighting(1, strongLook, 100.0));
        CHECK(step(t, {1}, 100.0).lockedId == 1);
        CHECK(t.observe(sighting(1, lowLook, 200.0)) == FaceSwapVerdict::Reject);
        CHECK(step(t, {1}, 200.0).lockedId == 1 && near(t.evidence(1), 2.0f));
        CHECK(t.observe(sighting(1, lowLook, 300.0)) == FaceSwapVerdict::Reject);
        CHECK(step(t, {1}, 300.0).lockedId == 0 && near(t.evidence(1), 0.0f));
    }
    {   // Chain break: a trustworthy miss unlike the previous embedding is
        // another face on the same id - evidence to -1, unlocked at once.
        auto t = makeTarget();
        t.observe(sighting(1, strongLook, 0.0));
        t.observe(sighting(1, strongLook, 100.0));
        CHECK(step(t, {1}, 100.0).lockedId == 1);
        CHECK(t.observe(sighting(1, targetFace(0.05f, 0.0f, 3), 200.0)) == FaceSwapVerdict::Break);
        CHECK(near(t.evidence(1), -1.0f));
        CHECK(step(t, {1}, 200.0).lockedId == 0);
    }
    {   // A second verified track takes the lock only with a lead above switchLead.
        auto t = makeTarget();
        t.observe(sighting(1, acceptLook, 0.0));
        t.observe(sighting(1, acceptLook, 0.0));
        CHECK(step(t, {1, 2}, 0.0).lockedId == 1);
        for (int i = 1; i <= 3; ++i) {
            t.observe(sighting(2, acceptLook, 100.0 * i));
            CHECK(step(t, {1, 2}, 100.0 * i).lockedId == 1);   // 1, 2, 3 vs 2: no clear lead
        }
        t.observe(sighting(2, acceptLook, 400.0));
        CHECK(step(t, {1, 2}, 400.0).lockedId == 2);           // 4 > 2 + 1
    }
    {   // holdMs keeps the lock through a short absence and drops it after.
        FaceSwapTarget::Config config;
        config.holdMs = 500.0;
        auto t = makeTarget(config);
        t.observe(sighting(1, strongLook, 0.0));
        CHECK(step(t, {1}, 0.0).lockedId == 1);
        const auto& held = step(t, {}, 300.0);
        CHECK(held.lockedId == 1 && held.state == FaceSwapTargetState::Locked && held.faces == 0);
        CHECK(step(t, {2}, 400.0).lockedId == 1);
        const auto& dropped = step(t, {}, 600.0);
        CHECK(dropped.lockedId == 0 && dropped.state == FaceSwapTargetState::NoFaces);
    }
    {   // reset() clears evidence, lock and the newest id.
        auto t = makeTarget();
        t.observe(sighting(7, strongLook, 0.0));
        CHECK(step(t, {3, 7}, 0.0).lockedId == 7 && t.newestKnownId() == 7);
        step(t, {9}, 100.0);
        CHECK(t.newestKnownId() == 9);
        t.reset();
        CHECK(t.decision().lockedId == 0 && t.decision().state == FaceSwapTargetState::NoFaces);
        CHECK(t.evidence(7) == 0.0f && t.newestKnownId() == 0);
        CHECK(step(t, {7}, 200.0).lockedId == 0);
    }
    {   // Strictness raises strong and accept.
        auto t = makeTarget();
        t.setStrictness(0.10f);
        CHECK(t.observe(sighting(1, acceptLook, 0.0)) == FaceSwapVerdict::Neutral);
        CHECK(t.observe(sighting(1, targetFace(0.45f, 0.0f), 100.0)) == FaceSwapVerdict::Accept);
        t.setStrictness(0.0f);
        CHECK(t.observe(sighting(1, acceptLook, 200.0)) == FaceSwapVerdict::Accept);
    }
    {   // Schedule: unknown faces first (newest first), then the lock every
        // 50 ms, undecided tracks by age, verified (250 ms) and rejected
        // (125 ms after a first negative verdict) re-checks by how overdue they
        // are; truncated to the budget.
        auto t = makeTarget();
        t.observe(sighting(1, strongLook, 0.0));    // locked
        t.observe(sighting(6, strongLook, 0.0));    // verified, no lead over 1
        t.observe(sighting(3, lowLook, 0.0));       // rejected (-2)
        t.observe(sighting(4, acceptLook, 0.0));    // undecided (1)
        t.observe(sighting(7, acceptLook, 5.0));    // undecided, scored later
        const std::vector<uint32_t> present{1, 2, 3, 7, 4, 5, 6};
        CHECK(t.update(present, 10.0).lockedId == 1);
        std::vector<uint32_t> order;
        t.schedule(present, 20.0, 16, order);
        CHECK((order == std::vector<uint32_t>{5, 2, 4, 7}));
        t.schedule(present, 60.0, 16, order);
        CHECK((order == std::vector<uint32_t>{5, 2, 1, 4, 7}));
        t.schedule(present, 60.0, 2, order);
        CHECK((order == std::vector<uint32_t>{5, 2}));
        t.schedule(present, 124.0, 16, order);
        CHECK((order == std::vector<uint32_t>{5, 2, 1, 4, 7}));
        t.schedule(present, 125.0, 16, order);
        CHECK((order == std::vector<uint32_t>{5, 2, 1, 4, 7, 3}));
        t.schedule(present, 250.0, 16, order);
        CHECK((order == std::vector<uint32_t>{5, 2, 1, 4, 7, 3, 6}));
        t.schedule({}, 1000.0, 16, order);
        CHECK(order.empty());
    }
    {   // Backoff after negative verdicts (the fz4s case): one Reject on a
        // transition frame no longer parks the target for a second - she is
        // re-scored after 125 ms and a Strong then locks her.
        auto t = makeTarget();
        CHECK(t.observe(sighting(1, lowLook, 0.0)) == FaceSwapVerdict::Reject);
        CHECK(step(t, {1}, 0.0).lockedId == 0 && near(t.evidence(1), -2.0f));
        std::vector<uint32_t> order;
        t.schedule(std::vector<uint32_t>{1}, 100.0, 4, order);
        CHECK(order.empty());
        t.schedule(std::vector<uint32_t>{1}, 125.0, 4, order);
        CHECK((order == std::vector<uint32_t>{1}));
        CHECK(t.observe(sighting(1, strongLook, 125.0)) == FaceSwapVerdict::Strong);
        CHECK(step(t, {1}, 150.0).lockedId == 1);
    }
    {   // The wait doubles per negative verdict in a row up to rejectedMs; any
        // other verdict starts it over.
        auto t = makeTarget();
        const auto alike = targetFace(0.42f, 0.80f);
        std::vector<uint32_t> order;
        const std::vector<uint32_t> one{1};
        double at = 0.0;
        const double waits[] = {125.0, 250.0, 500.0, 1000.0, 1000.0};
        bool doubling = true;
        for (int k = 0; k < 5; ++k) {
            CHECK(t.observe(sighting(1, k % 2 ? alike : lowLook, at)) != FaceSwapVerdict::Neutral);
            step(t, one, at);
            t.schedule(one, at + waits[k] - 1.0, 4, order);
            doubling = doubling && order.empty();
            t.schedule(one, at + waits[k], 4, order);
            doubling = doubling && order == one;
            at += waits[k];
        }
        CHECK(doubling);
        CHECK(t.observe(sighting(1, lowLook, at, 10.0f)) == FaceSwapVerdict::Neutral);   // a non-face crop says nothing
        t.schedule(one, at + 124.0, 4, order);
        CHECK(order.empty());
        t.schedule(one, at + 125.0, 4, order);
        CHECK(order == one);
    }
    {   // A re-check request puts the lock first, ahead of unknown faces and its
        // cadence, until a result of a request made at or after it arrives.
        auto t = makeTarget();
        t.observe(sighting(1, strongLook, 0.0));
        CHECK(step(t, {1, 5}, 0.0).lockedId == 1);
        std::vector<uint32_t> order;
        t.schedule(std::vector<uint32_t>{1, 5}, 10.0, 4, order);
        CHECK((order == std::vector<uint32_t>{5}));
        t.requestRecheck(1, 10.0);
        CHECK(t.recheckPending(1));
        t.schedule(std::vector<uint32_t>{1, 5}, 10.0, 4, order);
        CHECK((order == std::vector<uint32_t>{1, 5}));
        t.observe(sighting(1, strongLook, 5.0));    // requested before the jump: still pending
        CHECK(t.recheckPending(1));
        t.observe(sighting(1, strongLook, 10.0));   // requested with the re-check
        CHECK(!t.recheckPending(1));
        t.schedule(std::vector<uint32_t>{1, 5}, 20.0, 4, order);
        CHECK((order == std::vector<uint32_t>{5}));
        t.reset();
        CHECK(!t.recheckPending(1));
    }
    {   // An occluded face is not evidence against the lock - judged against the
        // lock's own visibility baseline (mean visibility of its Strong / Accept
        // results since it was locked, at least occludedBaselineMin of them): a
        // reading under occludedRatio x baseline leaves the lock alone, unless
        // the track jumped since its last positive result; a look-alike always
        // releases; an ordinary uncovered reading counts as usual.
        const FaceSwapTarget::Config config;
        CHECK(near(config.occludedRatio, 0.75f) && config.occludedBaselineMin == 3);
        const auto seen = [](FaceSwapObservation o, float visibility) { o.visibility = visibility; return o; };
        // Locked at 100 ms, then `samples` Strong results seen at `baseline`.
        const auto locked = [&](float baseline, int samples) {
            auto t = makeTarget(config);
            t.observe(sighting(1, strongLook, 0.0));
            t.observe(sighting(1, strongLook, 100.0));
            CHECK(step(t, {1}, 100.0).lockedId == 1 && near(t.evidence(1), 4.0f));
            for (int i = 0; i < samples; ++i) {
                CHECK(t.observe(seen(sighting(1, strongLook, 200.0 + 100.0 * i), baseline)) == FaceSwapVerdict::Strong);
                CHECK(step(t, {1}, 200.0 + 100.0 * i).lockedId == 1);
            }
            return t;
        };
        const auto maskLook = targetFace(0.05f, 0.0f, 3);   // the mask's own embedding: unlike every look of her (chain break)
        float base = 0.0f;
        bool occluded = true;
        {   // (a) baseline 0.75, reading 0.72: an ordinary uncovered reading, the miss counts.
            auto t = locked(0.75f, 3);
            CHECK(near(t.visibilityBaseline(), 0.75f));
            CHECK(t.observe(seen(sighting(1, lowLook, 600.0), 0.72f)) == FaceSwapVerdict::Reject);
            CHECK(t.lastOcclusion(1, base, occluded) && near(base, 0.75f) && !occluded);
            CHECK(t.observe(seen(sighting(1, lowLook, 700.0), 0.72f)) == FaceSwapVerdict::Reject);
            CHECK(step(t, {1}, 700.0).lockedId == 0);
        }
        {   // (b) baseline 0.85, reading 0.60: covered, ignored, the lock kept.
            auto t = locked(0.85f, 3);
            for (int i = 0; i < 4; ++i) {
                CHECK(t.observe(seen(sighting(1, i % 2 ? lowLook : maskLook, 600.0 + 100.0 * i), 0.60f)) == FaceSwapVerdict::Neutral);
                CHECK(step(t, {1}, 600.0 + 100.0 * i).lockedId == 1);
            }
            CHECK(t.lastOcclusion(1, base, occluded) && near(base, 0.85f) && occluded);
            CHECK(near(t.evidence(1), 4.0f));
            // Covered results neither move the baseline nor become the chain
            // reference: uncovered again, a miss is a plain Reject.
            CHECK(near(t.visibilityBaseline(), 0.85f));
            CHECK(t.observe(seen(sighting(1, lowLook, 1000.0), 0.85f)) == FaceSwapVerdict::Reject);
        }
        {   // (c) as (b), but the track jumped since its last positive result.
            auto t = locked(0.85f, 3);
            t.requestRecheck(1, 550.0);
            CHECK(t.observe(seen(sighting(1, lowLook, 600.0), 0.60f)) == FaceSwapVerdict::Reject);
            CHECK(t.lastOcclusion(1, base, occluded) && !occluded);
            CHECK(t.observe(seen(sighting(1, lowLook, 700.0), 0.60f)) == FaceSwapVerdict::Reject);
            CHECK(step(t, {1}, 700.0).lockedId == 0);
            // A positive result after the jump restores the rule.
            auto u = locked(0.85f, 3);
            u.requestRecheck(1, 550.0);
            CHECK(u.observe(seen(sighting(1, strongLook, 600.0), 0.85f)) == FaceSwapVerdict::Strong);
            CHECK(u.observe(seen(sighting(1, lowLook, 700.0), 0.60f)) == FaceSwapVerdict::Neutral);
        }
        {   // (d) a covered look-alike releases.
            auto t = locked(0.85f, 3);
            CHECK(t.observe(seen(sighting(1, targetFace(0.42f, 0.80f), 600.0), 0.30f)) == FaceSwapVerdict::LookAlike);
            CHECK(step(t, {1}, 600.0).lockedId == 0);
        }
        {   // (e) fewer than 3 baseline samples: nothing counts as occluded.
            auto t = locked(0.85f, 2);
            CHECK(t.visibilityBaseline() < 0.0f);
            CHECK(t.observe(seen(sighting(1, lowLook, 600.0), 0.30f)) == FaceSwapVerdict::Reject);
            CHECK(t.lastOcclusion(1, base, occluded) && base < 0.0f && !occluded);
        }
        {   // Unknown visibility is never occluded; the rule is for the lock only;
            // a new lock builds its own baseline.
            auto t = locked(0.85f, 3);
            CHECK(t.observe(sighting(1, lowLook, 600.0)) == FaceSwapVerdict::Reject);
            CHECK(t.observe(seen(sighting(2, lowLook, 600.0), 0.30f)) == FaceSwapVerdict::Reject);
            CHECK(t.lastOcclusion(2, base, occluded) && base < 0.0f && !occluded);
            t.reset();
            CHECK(t.visibilityBaseline() < 0.0f);
        }
    }
}

// Replay of recognizer traces recorded on real footage; the expected counts
// come from the reference prototype of the same logic.
static std::vector<uint8_t> readAll(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

template <typename T> static T readLe(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof(T));   // x64 is little-endian like the files
    return v;
}

// target.vprof: a save / load round trip keeps galleries and thresholds; a
// truncated file and a wrong magic are refused.
static void testProfileFile() {
    const fs::path dir = fs::temp_directory_path() / "veyra-face-swap-tests";
    std::error_code ec;
    fs::create_directories(dir, ec);
    const fs::path path = dir / "target.vprof";
    FaceSwapProfile profile;
    profile.strong = 0.45f; profile.accept = 0.34f; profile.reject = 0.18f; profile.margin = 0.05f; profile.alike = 0.45f;
    for (int g = 0; g < 5; ++g) {
        FaceSwapEmbedding e{};
        for (int i = 0; i < 512; ++i) e[size_t(i)] = std::sin(float(i * (g + 1)) * 0.37f) + (i == g ? 3.0f : 0.0f);
        FaceSwapEmbedding unit{};
        CHECK(faceSwapNormalize(e, unit));
        (g < 3 ? profile.positive : profile.negative).push_back(unit);
    }
    std::string error;
    CHECK(saveFaceSwapProfile(path, profile, error));
    FaceSwapProfile loaded;
    CHECK(loadFaceSwapProfile(path, loaded, error));
    CHECK(loaded.positive.size() == 3 && loaded.negative.size() == 2);
    CHECK(loaded.strong == profile.strong && loaded.accept == profile.accept && loaded.reject == profile.reject &&
          loaded.margin == profile.margin && loaded.alike == profile.alike);
    bool same = loaded.positive.size() == 3 && loaded.negative.size() == 2;
    for (size_t i = 0; same && i < 3; ++i) same = faceSwapCosine(loaded.positive[i], profile.positive[i]) > 0.99999f;
    for (size_t i = 0; same && i < 2; ++i) same = faceSwapCosine(loaded.negative[i], profile.negative[i]) > 0.99999f;
    CHECK(same);

    auto bytes = readAll(path);
    CHECK(bytes.size() == 36 + 5 * 512 * 4);
    FaceSwapProfile rejected;
    std::vector<uint8_t> truncated(bytes.begin(), bytes.end() - 4);
    writeBytes(path, truncated);
    CHECK(!loadFaceSwapProfile(path, rejected, error));
    bytes[0] = 'X';
    writeBytes(path, bytes);
    CHECK(!loadFaceSwapProfile(path, rejected, error));
    fs::remove(path, ec);
}

static void testTargetReplay() {
    wchar_t* env = nullptr;
    size_t envLength = 0;
    fs::path root;
    if (_wdupenv_s(&env, &envLength, L"VEYRA_SWAP_TEST_DIR") == 0 && env) root = env;
    std::free(env);
    if (root.empty()) { std::printf("NOT RUN target-replay: VEYRA_SWAP_TEST_DIR is not set\n"); return; }
    struct Expected { const char* clip; int wrongOther, wrongAlike, lockedUnknown, covered, lucia, luciaTracks, neverLocked; };
    const Expected expected[] = {
        {"eZsu", 0, 0, 50, 1590, 1604, 61, 0},
        {"fz4s", 0, 0, 0, 219, 225, 10, 0},
        {"7yL8", 0, 0, 4, 35, 47, 10, 4},
        {"YOxD", 0, 0, 35, 394, 417, 22, 0},
    };
    const fs::path bench = root / "bench";
    std::error_code ec;
    for (const char* name : {"profile.vprof", "eZsu.vobs", "fz4s.vobs", "7yL8.vobs", "YOxD.vobs"}) {
        if (!fs::is_regular_file(bench / name, ec)) {
            std::printf("NOT RUN target-replay: %s missing in %s\n", name, bench.string().c_str());
            return;
        }
    }
    auto profile = std::make_shared<FaceSwapProfile>();
    std::string profileError;
    CHECK(loadFaceSwapProfile(bench / "profile.vprof", *profile, profileError));
    if (!profileError.empty()) std::printf("target-replay: %s\n", profileError.c_str());
    if (profile->positive.empty()) return;

    constexpr size_t kRecord = 2076;
    struct Record { uint32_t frame, track; int32_t who; float norm, sharp, eye, px; const uint8_t* emb; };
    for (const Expected& ex : expected) {
        const auto data = readAll(bench / (std::string(ex.clip) + ".vobs"));
        const bool header = data.size() >= 12 && std::memcmp(data.data(), "VOBS", 4) == 0 && readLe<uint32_t>(&data[4]) == 1;
        const size_t count = header ? readLe<uint32_t>(&data[8]) : 0;
        CHECK(header && data.size() == 12 + count * kRecord);
        if (!header || data.size() != 12 + count * kRecord) continue;
        const auto record = [&](size_t i) {
            const uint8_t* p = &data[12 + i * kRecord];
            return Record{readLe<uint32_t>(p), readLe<uint32_t>(p + 4), readLe<int32_t>(p + 8), readLe<float>(p + 12),
                          readLe<float>(p + 16), readLe<float>(p + 20), readLe<float>(p + 24), p + 28};
        };

        FaceSwapTarget target;
        target.setProfile(profile);   // default Config: holdMs 0
        int wrongOther = 0, wrongAlike = 0, lockedUnknown = 0, covered = 0, lucia = 0;
        std::map<uint32_t, uint32_t> observations;   // track -> records so far
        std::map<uint32_t, uint32_t> firstLock;      // target track -> observations when first locked (0: never)
        std::vector<Record> frame;
        std::vector<uint32_t> present;
        FaceSwapObservation o;
        for (size_t i = 0; i < count;) {
            frame.clear();
            present.clear();
            const uint32_t f = record(i).frame;
            for (; i < count && record(i).frame == f; ++i) frame.push_back(record(i));
            const double ptsMs = double(f) * 100.0;
            for (const Record& r : frame) {
                o.trackId = r.track;
                std::memcpy(o.embedding.data(), r.emb, 512 * 4);
                o.norm = r.norm;
                o.sharpness = r.sharp;
                o.eyeRatio = r.eye;
                o.facePx = r.px;
                o.ptsMs = ptsMs;
                target.observe(o);
                present.push_back(r.track);
                ++observations[r.track];
            }
            const uint32_t locked = target.update(present, ptsMs).lockedId;
            for (const Record& r : frame) {
                if (r.who == 1) {
                    uint32_t& first = firstLock[r.track];
                    if (first == 0 && locked == r.track) first = observations[r.track];
                    if (r.eye >= 0.25f && r.px >= 40.0f) {
                        ++lucia;
                        if (locked == r.track) ++covered;
                    }
                }
                if (locked == r.track) {
                    if (r.who == -1) ++wrongOther;
                    else if (r.who == 2) ++wrongAlike;
                    else if (r.who == 0) ++lockedUnknown;
                }
            }
        }
        int neverLocked = 0;
        for (const auto& [track, first] : firstLock)
            if (first == 0) ++neverLocked;
        const int luciaTracks = int(firstLock.size());
        std::printf("METRIC target-replay clip=%s wrongOther=%d wrongAlike=%d lockedUnknown=%d covered=%d lucia=%d luciaTracks=%d neverLocked=%d\n",
                    ex.clip, wrongOther, wrongAlike, lockedUnknown, covered, lucia, luciaTracks, neverLocked);
        CHECK(wrongOther == ex.wrongOther);
        CHECK(wrongAlike == ex.wrongAlike);
        CHECK(lockedUnknown == ex.lockedUnknown);
        CHECK(covered == ex.covered);
        CHECK(lucia == ex.lucia);
        CHECK(luciaTracks == ex.luciaTracks);
        CHECK(neverLocked == ex.neverLocked);
    }
}

int main() {
    testPackLoad();
    testGate();
    testNoHandoffAlone();
    testGateFallback();
    testPosePick();
    testAffine();
    testSettingsRoundTrip();
    testLooks();
    testIdentityStep();
    testShape();
    testLayout();
    testTarget();
    testProfileFile();
    testTargetReplay();
    std::printf("face swap: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
