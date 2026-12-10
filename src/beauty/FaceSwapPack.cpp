#include "veyra/beauty/FaceSwapPack.h"

#include <cmath>
#include <format>
#include <fstream>
#include <sstream>

namespace veyra::beauty {
namespace {

bool readFileBytes(const std::filesystem::path& path, std::vector<uint8_t>& out) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return false;
    const std::streamoff size = file.tellg();
    if (size <= 0) return false;
    out.resize(size_t(size));
    file.seekg(0);
    return bool(file.read(reinterpret_cast<char*>(out.data()), size));
}

bool writeFileBytes(const std::filesystem::path& path, const std::vector<uint8_t>& bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    return file && file.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
}

// Entry files must stay inside the pack directory.
bool insidePack(const std::string& name) {
    return !name.empty() && name.find('/') == std::string::npos && name.find('\\') == std::string::npos && name.find(':') == std::string::npos &&
           name != "." && name != "..";
}

bool modelLabelValid(const std::string& label) {
    if (label.empty() || label.size() > 64) return false;
    for (char c : label)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.')) return false;
    return true;
}

// Centre-ellipse mean of the source crop in linear light; the runtime divides
// the live face mean by this.
std::array<float, 3> centreMeanLinear(const std::vector<uint8_t>& rgba, uint32_t size) {
    std::array<float, 3> mean{};
    double sum[3] = {}, count = 0;
    for (uint32_t yy = 0; yy < size; ++yy) {
        for (uint32_t xx = 0; xx < size; ++xx) {
            const double ex = (double(xx) - size * 0.5) / (0.36 * size);
            const double ey = (double(yy) - size * 0.5) / (0.38 * size);
            if (ex * ex + ey * ey > 1.0) continue;
            const uint8_t* px = rgba.data() + (size_t(yy) * size + xx) * 4;
            for (int c = 0; c < 3; ++c) {
                const double s = px[c] / 255.0;
                sum[c] += s <= 0.04045 ? s / 12.92 : std::pow((s + 0.055) / 1.055, 2.4);
            }
            ++count;
        }
    }
    if (count > 0)
        for (int c = 0; c < 3; ++c) mean[size_t(c)] = float(sum[c] / count);
    return mean;
}

} // namespace

float faceSwapCosine(const std::array<float, 512>& a, const std::array<float, 512>& b) {
    float dot = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) dot += a[i] * b[i];
    return dot < -1.0f ? -1.0f : dot > 1.0f ? 1.0f : dot;
}

bool loadFaceSwapPack(const std::filesystem::path& directory, FaceSwapPack& out, std::string& error) {
    out = {};
    const auto manifestPath = directory / "pack.txt";
    // Messages name the pack's own files (pack folder / file), never a full path.
    const std::string packLabel = directory.filename().string();
    const auto fileLabel = [&](const std::string& file) { return packLabel + "/" + file; };
    const std::string manifest = fileLabel("pack.txt");
    const auto fail = [&](const std::string& what) {
        error = manifest + ": " + what;
        return false;
    };
    std::vector<uint8_t> manifestBytes;
    if (!readFileBytes(manifestPath, manifestBytes)) {
        error = "face-swap pack not found: " + manifest;
        return false;
    }
    std::istringstream in(std::string(manifestBytes.begin(), manifestBytes.end()));
    std::string magic;
    int version = 0;
    if (!(in >> magic >> version) || magic != "VEYRA_FACE_SWAP_PACK") return fail("not a face-swap pack manifest");
    if (version != 5 && version != 6 && version != 8) return fail("unsupported pack version " + std::to_string(version));
    const bool v8 = version == 8;
    uint32_t size = 0, count = 0;
    float defaultMatch = 0.45f;
    if (!(in >> size) || (!v8 && !(in >> defaultMatch)) || !(in >> count)) return fail("header incomplete");
    if (size != 128 && size != 256 && size != 512) return fail("crop size " + std::to_string(size) + " is not 128, 256 or 512");
    if (!(defaultMatch >= 0.05f && defaultMatch <= 0.95f)) return fail("default match out of range");
    if (count < 1) return fail("no entries");
    if (count > kFaceSwapPackMaxEntries)
        return fail(std::format("{} entries listed; a pack holds at most {}", count, kFaceSwapPackMaxEntries));
    out.size = size;
    out.defaultMatch = defaultMatch;
    std::string token;
    if (v8) {
        if (!(in >> token)) return fail("entries missing");
        if (token == "model") {
            if (!(in >> out.model) || !modelLabelValid(out.model)) return fail("model label invalid");
            if (!(in >> token)) return fail("entries missing");
        }
    }
    const size_t cropBytes = size_t(size) * size * 4;
    const auto readEmbedding = [&](std::array<float, 512>& emb) {
        float norm = 0.0f;
        for (float& v : emb) {
            if (!(in >> v) || !std::isfinite(v)) return false;
            norm += v * v;
        }
        if (!(norm > 0.25f && norm < 4.0f)) return false;
        const float scale = 1.0f / std::sqrt(norm);
        for (float& v : emb) v *= scale;
        return true;
    };
    for (uint32_t i = 0; i < count; ++i) {
        const std::string at = "entry " + std::to_string(i + 1) + ": ";
        FaceSwapEntry entry;
        std::string targetFile, sourceFile, ffhqFile = "-";
        if (v8) {
            if (i > 0 && !(in >> token)) return fail(at + "missing (" + std::to_string(count) + " listed)");
            if (token != "entry") return fail(at + "expected 'entry', found '" + token + "'");
            if (!(in >> entry.name >> entry.yaw >> entry.pitch >> sourceFile >> ffhqFile) || !std::isfinite(entry.yaw) ||
                !std::isfinite(entry.pitch))
                return fail(at + "header invalid");
            entry.hasSourceEmbedding = true;
        } else {
            int hasEmbedding = 0, hasSourceEmbedding = 0;
            if (!(in >> entry.name >> entry.yaw >> entry.pitch >> hasEmbedding >> hasSourceEmbedding >> targetFile >> sourceFile) ||
                (hasEmbedding != 0 && hasEmbedding != 1) || (hasSourceEmbedding != 0 && hasSourceEmbedding != 1) || entry.name.empty() ||
                !std::isfinite(entry.yaw) || !std::isfinite(entry.pitch) || targetFile.empty() || sourceFile.empty())
                return fail(at + "header invalid");
            entry.hasEmbedding = hasEmbedding != 0;
            entry.hasSourceEmbedding = hasSourceEmbedding != 0;
        }
        for (float& v : entry.sourceLandmarks)
            if (!(in >> v) || !std::isfinite(v)) return fail(at + "landmarks invalid");
        entry.hasLandmarks = entry.sourceLandmarks[0] != 0.0f || entry.sourceLandmarks[2] != 0.0f;
        entry.points.resize(468);
        for (auto& pt : entry.points) {
            if (!(in >> pt[0] >> pt[1]) || !std::isfinite(pt[0]) || !std::isfinite(pt[1]) || pt[0] < -0.5f || pt[0] > 1.5f || pt[1] < -0.5f ||
                pt[1] > 1.5f)
                return fail(at + "mesh points invalid");
        }
        uint32_t triCount = 0;
        if (!(in >> triCount) || triCount > 1024) return fail(at + "triangle count invalid");
        entry.triangles.resize(triCount);
        for (auto& tri : entry.triangles)
            if (!(in >> tri[0] >> tri[1] >> tri[2]) || tri[0] >= 468 || tri[1] >= 468 || tri[2] >= 468) return fail(at + "triangle index invalid");
        if (entry.hasEmbedding && !readEmbedding(entry.embedding)) return fail(at + "target embedding invalid");
        if (entry.hasSourceEmbedding && !readEmbedding(entry.sourceEmbedding)) return fail(at + "source embedding invalid");
        // v6 appends the FFHQ-aligned source frame file (or "-" when absent).
        if (version == 6 && !(in >> ffhqFile)) return fail(at + "ffhq file missing");
        if ((!v8 && !insidePack(targetFile)) || !insidePack(sourceFile) || (ffhqFile != "-" && !insidePack(ffhqFile)) || (v8 && ffhqFile == "-"))
            return fail(at + "entry file name invalid or outside the pack");
        if (!v8 && (!readFileBytes(directory / targetFile, entry.targetRgba) || entry.targetRgba.size() != cropBytes)) {
            error = fileLabel(targetFile) + ": crop missing or wrong size";
            return false;
        }
        if (!readFileBytes(directory / sourceFile, entry.sourceRgba) || entry.sourceRgba.size() != cropBytes) {
            error = fileLabel(sourceFile) + ": crop missing or wrong size";
            return false;
        }
        if (ffhqFile != "-") {
            if (!readFileBytes(directory / ffhqFile, entry.sourceFfhqRgba) || entry.sourceFfhqRgba.size() != size_t(256) * 256 * 4) {
                error = fileLabel(ffhqFile) + ": ffhq crop missing or wrong size";
                return false;
            }
            entry.hasSourceFfhq = true;
        }
        entry.sourceMeanLinear = centreMeanLinear(entry.sourceRgba, size);
        out.entries.push_back(std::move(entry));
    }
    if (v8 && in >> token) return fail("unexpected data after " + std::to_string(count) + " entries");
    return true;
}

bool saveFaceSwapPack(const std::filesystem::path& directory, const FaceSwapPack& pack, std::string& error) {
    if (pack.size != 128 && pack.size != 256 && pack.size != 512) { error = "pack crop size invalid"; return false; }
    if (pack.entries.empty() || pack.entries.size() > kFaceSwapPackMaxEntries) {
        error = std::format("a pack holds 1 to {} entries ({} given)", kFaceSwapPackMaxEntries, pack.entries.size());
        return false;
    }
    if (!pack.model.empty() && !modelLabelValid(pack.model)) { error = "pack model label invalid"; return false; }
    const size_t cropBytes = size_t(pack.size) * pack.size * 4;
    std::string text = std::format("VEYRA_FACE_SWAP_PACK 8 {} {}\n", pack.size, pack.entries.size());
    if (!pack.model.empty()) text += "model " + pack.model + "\n";
    const auto finite = [](float v) { return std::isfinite(v); };
    for (size_t i = 0; i < pack.entries.size(); ++i) {
        const FaceSwapEntry& e = pack.entries[i];
        const std::string at = "entry " + std::to_string(i + 1) + ": ";
        if (e.name.empty() || e.name.size() > 64 || e.name.find_first_of(" \t\r\n") != std::string::npos) { error = at + "name invalid"; return false; }
        if (e.sourceRgba.size() != cropBytes) { error = at + "source crop size wrong"; return false; }
        if (!e.hasSourceFfhq || e.sourceFfhqRgba.size() != size_t(256) * 256 * 4) { error = at + "ffhq crop missing"; return false; }
        if (!e.hasSourceEmbedding) { error = at + "source embedding missing"; return false; }
        if (!finite(e.yaw) || !finite(e.pitch)) { error = at + "pose not finite"; return false; }
        if (e.points.size() != 468 && !e.points.empty()) { error = at + "mesh needs 468 points"; return false; }
        if (e.triangles.size() > 1024) { error = at + "too many triangles"; return false; }
        double norm = 0.0;
        for (float v : e.sourceEmbedding) norm += double(v) * v;
        if (!(norm > 0.25 && norm < 4.0)) { error = at + "source embedding not unit length"; return false; }
        const std::string source = std::format("{:02}-source.rgba", i), ffhq = std::format("{:02}-ffhq.rgba", i);
        text += std::format("entry {} {} {} {} {}\n", e.name, e.yaw, e.pitch, source, ffhq);
        for (float v : e.sourceLandmarks) {
            if (!finite(v)) { error = at + "landmarks not finite"; return false; }
            text += std::format("{} ", v);
        }
        text += "\n";
        for (size_t p = 0; p < 468; ++p) {
            const float u = e.points.empty() ? 0.0f : e.points[p][0], v = e.points.empty() ? 0.0f : e.points[p][1];
            if (!finite(u) || !finite(v) || u < -0.5f || u > 1.5f || v < -0.5f || v > 1.5f) { error = at + "mesh point out of range"; return false; }
            text += std::format("{} {} ", u, v);
        }
        text += std::format("\n{}", e.triangles.size());
        for (const auto& t : e.triangles) {
            if (t[0] >= 468 || t[1] >= 468 || t[2] >= 468) { error = at + "triangle index out of range"; return false; }
            text += std::format(" {} {} {}", t[0], t[1], t[2]);
        }
        text += "\n";
        for (float v : e.sourceEmbedding) text += std::format("{} ", v);
        text += "\n";
        if (!writeFileBytes(directory / source, e.sourceRgba) || !writeFileBytes(directory / ffhq, e.sourceFfhqRgba)) {
            error = at + "crop write failed";
            return false;
        }
    }
    std::ofstream file(directory / "pack.txt", std::ios::binary | std::ios::trunc);
    if (!file || !file.write(text.data(), std::streamsize(text.size()))) {
        error = "pack.txt write failed";
        return false;
    }
    return true;
}

} // namespace veyra::beauty
