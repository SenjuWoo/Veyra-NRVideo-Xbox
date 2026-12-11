#include "veyra/beauty/FaceSwapModels.h"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cwctype>
#include <fstream>

#include "veyra/RuntimePaths.h"

namespace veyra::beauty {
namespace {
bool isFile(const std::filesystem::path& path) {
    std::error_code ec;
    return std::filesystem::is_regular_file(path, ec);
}

std::filesystem::path exeDirectory() {
    wchar_t exe[32768]{};
    const DWORD length = GetModuleFileNameW(nullptr, exe, DWORD(std::size(exe)));
    return length && length < std::size(exe) ? std::filesystem::path(exe).parent_path() : std::filesystem::current_path();
}

std::string lower(std::string_view text) {
    std::string out(text);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return out;
}

std::string narrowStem(const wchar_t* file) {
    std::string out;
    for (const wchar_t* p = file; *p && *p != L'.'; ++p) out.push_back(char(std::towlower(*p)));
    return out;
}

std::filesystem::path firstPresent(std::initializer_list<const wchar_t*> names) {
    for (const auto& folder : faceSwapModelFolders())
        for (const auto* name : names)
            if (isFile(folder / name)) return folder / name;
    return {};
}

bool readVarint(const uint8_t*& p, const uint8_t* end, uint64_t& value) {
    value = 0;
    for (int shift = 0; p < end && shift < 64; shift += 7) {
        const uint8_t byte = *p++;
        value |= uint64_t(byte & 0x7f) << shift;
        if (!(byte & 0x80)) return true;
    }
    return false;
}

// Skips one protobuf field of wire type `wire`; false on malformed input.
bool skipField(const uint8_t*& p, const uint8_t* end, uint32_t wire, const uint8_t** lenBegin = nullptr, uint64_t* lenSize = nullptr) {
    uint64_t v = 0;
    switch (wire) {
    case 0: return readVarint(p, end, v);
    case 1: if (end - p < 8) return false; p += 8; return true;
    case 5: if (end - p < 4) return false; p += 4; return true;
    case 2:
        if (!readVarint(p, end, v) || uint64_t(end - p) < v) return false;
        if (lenBegin) *lenBegin = p;
        if (lenSize) *lenSize = v;
        p += v;
        return true;
    default: return false;
    }
}

float halfToFloat(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t frac = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (!frac) bits = sign;
        else {
            int e = -1;
            do { frac <<= 1; --e; } while (!(frac & 0x400u));
            bits = sign | (uint32_t(127 - 15 - e) << 23) | ((frac & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (frac << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (frac << 13);
    }
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}
} // namespace

const std::vector<SwapModelContract>& faceSwapModelContracts() {
    // Priority: HyperSwap (best identity transfer and the only one with a
    // learned mask), InSwapper (fast, 128 px), SimSwap, UniFace.
    static const std::vector<SwapModelContract> contracts = [] {
        std::vector<SwapModelContract> c;
        const std::array<float, 3> half{0.5f, 0.5f, 0.5f};
        for (const auto* file : {L"hyperswap_1a_256.onnx", L"hyperswap_1b_256.onnx", L"hyperswap_1c_256.onnx"}) {
            SwapModelContract m;
            m.kind = SwapModelKind::HyperSwap;
            m.file = file;
            m.label = file[11] == L'a' ? "hyperswap_1a_256" : file[11] == L'b' ? "hyperswap_1b_256" : "hyperswap_1c_256";
            m.size = 256;
            m.alignment = SwapTemplate::Arcface128;
            m.mean = half; m.stddev = half;
            m.denormalizeOutput = true;
            m.conditioning = SwapConditioning::NormedEmbedding;
            m.hasMask = true;
            m.dmlGraphFusion = false;
            c.push_back(m);
        }
        {
            SwapModelContract m;
            m.kind = SwapModelKind::InSwapper;
            m.file = L"inswapper_128.onnx";
            m.label = "inswapper_128";
            m.size = 128;
            m.alignment = SwapTemplate::Arcface128;
            m.conditioning = SwapConditioning::EmapEmbedding;
            c.push_back(m);
        }
        {
            SwapModelContract m;
            m.kind = SwapModelKind::SimSwap;
            m.file = L"simswap_256.onnx";
            m.label = "simswap_256";
            m.size = 256;
            m.alignment = SwapTemplate::Arcface112V1;
            m.mean = {0.485f, 0.456f, 0.406f};
            m.stddev = {0.229f, 0.224f, 0.225f};
            m.conditioning = SwapConditioning::ConvertedEmbedding;
            c.push_back(m);
        }
        {
            SwapModelContract m;
            m.kind = SwapModelKind::UniFace;
            m.file = L"uniface_256.onnx";
            m.label = "uniface_256";
            m.size = 256;
            m.alignment = SwapTemplate::Ffhq512;
            m.mean = half; m.stddev = half;
            m.denormalizeOutput = true;
            m.conditioning = SwapConditioning::SourceFrame;
            c.push_back(m);
        }
        return c;
    }();
    return contracts;
}

const SwapModelContract* faceSwapModelByName(std::string_view name) {
    const std::string wanted = lower(name);
    if (wanted.empty()) return nullptr;
    for (const auto& m : faceSwapModelContracts())
        if (wanted == m.label || wanted == narrowStem(m.file)) return &m;
    // Family shorthands.
    const auto family = [&](SwapModelKind kind) -> const SwapModelContract* {
        for (const auto& m : faceSwapModelContracts()) if (m.kind == kind) return &m;
        return nullptr;
    };
    if (wanted == "hyperswap") return family(SwapModelKind::HyperSwap);
    if (wanted == "inswapper") return family(SwapModelKind::InSwapper);
    if (wanted == "simswap") return family(SwapModelKind::SimSwap);
    if (wanted == "uniface") return family(SwapModelKind::UniFace);
    return nullptr;
}

std::array<std::array<float, 2>, 5> faceSwapTemplatePoints(SwapTemplate alignment, float size) {
    // facefusion/face_helper.py WARP_TEMPLATE_SET. arcface_128 equals
    // insightface's arcface_dst at 128 (+8 px x shift), arcface_112_v1 the
    // original 112 template SimSwap was trained with.
    static constexpr std::array<std::array<float, 2>, 5> kArcface128{{
        {0.36167656f, 0.40387734f}, {0.63696719f, 0.40235469f}, {0.50019687f, 0.56044219f},
        {0.38710391f, 0.72160547f}, {0.61507734f, 0.72034453f}}};
    static constexpr std::array<std::array<float, 2>, 5> kArcface112V1{{
        {0.35473214f, 0.45658929f}, {0.64526786f, 0.45658929f}, {0.50000000f, 0.61154464f},
        {0.37913393f, 0.77687500f}, {0.62086607f, 0.77687500f}}};
    static constexpr std::array<std::array<float, 2>, 5> kFfhq512{{
        {0.37691676f, 0.46864664f}, {0.62285697f, 0.46912813f}, {0.50123859f, 0.61331904f},
        {0.39308822f, 0.72541100f}, {0.61150205f, 0.72490465f}}};
    const auto& t = alignment == SwapTemplate::Arcface112V1 ? kArcface112V1 : alignment == SwapTemplate::Ffhq512 ? kFfhq512 : kArcface128;
    std::array<std::array<float, 2>, 5> out{};
    for (size_t i = 0; i < 5; ++i) out[i] = {t[i][0] * size, t[i][1] * size};
    return out;
}

std::vector<std::filesystem::path> faceSwapModelFolders() {
    const auto root = runtime::applicationRoot();
    std::vector<std::filesystem::path> folders;
    if (auto env = faceSwapEnvPath(L"VEYRA_FACE_SWAP_MODELS"); !env.empty()) folders.push_back(std::move(env));
    // Installed (managed) layout: applicationRoot() is app/, runtime_local is
    // its sibling (userDataDirectory()); the dev tree walks up to runtime_local.
    folders.push_back(runtime::userDataDirectory() / "models");
    folders.push_back(root / "runtime" / "models");
    folders.push_back(root.parent_path() / "runtime_local" / "models");
    folders.push_back(root / "runtime_local" / "models");
    folders.push_back(exeDirectory() / "models");
    return folders;
}

std::filesystem::path findFaceSwapModelFile(const wchar_t* file) { return firstPresent({file}); }

const SwapModelContract* pickFaceSwapModel(std::string_view preferred, std::filesystem::path& fileOut,
                                           const std::vector<const SwapModelContract*>& exclude) {
    fileOut.clear();
    const auto excluded = [&](const SwapModelContract& c) { return std::ranges::find(exclude, &c) != exclude.end(); };
    const std::string want = lower(preferred);
    if (!want.empty() && want != "auto") {
        if (const auto* m = faceSwapModelByName(want)) {
            // An exact model name takes only that file; a family shorthand
            // ("hyperswap") any member of the family that is present.
            const bool exact = want == m->label || want == narrowStem(m->file);
            for (const auto& c : faceSwapModelContracts()) {
                if ((exact ? &c != m : c.kind != m->kind) || excluded(c)) continue;
                if (auto path = findFaceSwapModelFile(c.file); !path.empty()) { fileOut = path; return &c; }
            }
        }
    }
    for (const auto& c : faceSwapModelContracts()) {
        if (excluded(c)) continue;
        if (auto path = findFaceSwapModelFile(c.file); !path.empty()) { fileOut = path; return &c; }
    }
    return nullptr;
}

const std::vector<const wchar_t*>& faceRecognitionModelNames() {
    // arcface_w600k_r50.onnx is the publisher's current name of the same network
    // (same embeddings; its input tensor is named differently, the sessions read
    // the names from the model).
    static const std::vector<const wchar_t*> names{L"face_recognition_w600k_r50.onnx", L"arcface_w600k_r50.onnx", L"w600k_r50.onnx",
                                                   L"face_recognition_w600k_mbf.onnx", L"w600k_mbf.onnx"};
    return names;
}

const std::vector<const wchar_t*>& faceOccluderModelNames() {
    static const std::vector<const wchar_t*> names{L"xseg_3.onnx", L"xseg_2.onnx", L"xseg_1.onnx"};
    return names;
}

const std::vector<const wchar_t*>& faceParserModelNames() {
    static const std::vector<const wchar_t*> names{L"bisenet_resnet_34.onnx", L"bisenet_resnet_18.onnx"};
    return names;
}

std::filesystem::path findFaceRecognitionModel() {
    for (const auto& folder : faceSwapModelFolders())
        for (const auto* name : faceRecognitionModelNames())
            if (isFile(folder / name)) return folder / name;
    return {};
}

std::filesystem::path faceSwapModelDownloadFolder() {
    if (auto env = faceSwapEnvPath(L"VEYRA_FACE_SWAP_MODELS"); !env.empty()) return env;
    return runtime::userDataDirectory() / "models";
}

std::filesystem::path findSimSwapConverterModel() {
    return firstPresent({L"arcface_converter_simswap.onnx", L"crossface_simswap.onnx"});
}

std::filesystem::path findFaceDetectorModel() {
    return firstPresent({L"face_detection_yunet_2023mar.onnx"});
}

bool loadInSwapperEmap(const std::filesystem::path& modelPath, std::vector<float>& out) {
    out.clear();
    // Mapped, not read: the model is hundreds of MB and only the tail matters.
    HANDLE file = CreateFileW(modelPath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER fileSize{};
    HANDLE mapping = GetFileSizeEx(file, &fileSize) && fileSize.QuadPart > 0
        ? CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
    const void* view = mapping ? MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) : nullptr;
    struct Unmap {
        HANDLE file, mapping; const void* view;
        ~Unmap() { if (view) UnmapViewOfFile(view); if (mapping) CloseHandle(mapping); CloseHandle(file); }
    } guard{file, mapping, view};
    if (!view) return false;
    const uint8_t* p = static_cast<const uint8_t*>(view);
    const uint8_t* end = p + size_t(fileSize.QuadPart);
    // ModelProto.graph (7) -> GraphProto.initializer (5), keep the last one.
    const uint8_t* graph = nullptr;
    uint64_t graphSize = 0;
    while (p < end) {
        uint64_t tag = 0;
        if (!readVarint(p, end, tag)) return false;
        const uint32_t field = uint32_t(tag >> 3), wire = uint32_t(tag & 7);
        const uint8_t* begin = nullptr;
        uint64_t len = 0;
        if (!skipField(p, end, wire, &begin, &len)) return false;
        if (field == 7 && wire == 2) { graph = begin; graphSize = len; break; }
    }
    if (!graph) return false;
    const uint8_t* lastInit = nullptr;
    uint64_t lastInitSize = 0;
    for (const uint8_t* g = graph, *gend = graph + graphSize; g < gend;) {
        uint64_t tag = 0;
        if (!readVarint(g, gend, tag)) return false;
        const uint32_t field = uint32_t(tag >> 3), wire = uint32_t(tag & 7);
        const uint8_t* begin = nullptr;
        uint64_t len = 0;
        if (!skipField(g, gend, wire, &begin, &len)) return false;
        if (field == 5 && wire == 2) { lastInit = begin; lastInitSize = len; }
    }
    if (!lastInit) return false;
    // TensorProto: data_type (2), float_data (4), raw_data (9).
    uint64_t dataType = 0;
    const uint8_t* raw = nullptr;
    uint64_t rawSize = 0;
    std::vector<float> floats;
    for (const uint8_t* t = lastInit, *tend = lastInit + lastInitSize; t < tend;) {
        uint64_t tag = 0;
        if (!readVarint(t, tend, tag)) return false;
        const uint32_t field = uint32_t(tag >> 3), wire = uint32_t(tag & 7);
        if (field == 2 && wire == 0) {
            if (!readVarint(t, tend, dataType)) return false;
            continue;
        }
        if (field == 4 && wire == 5) {   // unpacked float_data element
            if (tend - t < 4) return false;
            float v;
            std::memcpy(&v, t, 4);
            floats.push_back(v);
            t += 4;
            continue;
        }
        const uint8_t* begin = nullptr;
        uint64_t len = 0;
        if (!skipField(t, tend, wire, &begin, &len)) return false;
        if (field == 9 && wire == 2) { raw = begin; rawSize = len; }
        else if (field == 4 && wire == 2 && len % 4 == 0) {
            floats.resize(size_t(len / 4));
            std::memcpy(floats.data(), begin, size_t(len));
        }
    }
    constexpr size_t kCount = 512 * 512;
    if (raw && dataType == 1 && rawSize == kCount * 4) {
        out.resize(kCount);
        std::memcpy(out.data(), raw, kCount * 4);
    } else if (raw && dataType == 10 && rawSize == kCount * 2) {
        out.resize(kCount);
        for (size_t i = 0; i < kCount; ++i) {
            uint16_t h;
            std::memcpy(&h, raw + i * 2, 2);
            out[i] = halfToFloat(h);
        }
    } else if (floats.size() == kCount) {
        out = std::move(floats);
    } else {
        return false;
    }
    for (float v : out)
        if (!std::isfinite(v)) { out.clear(); return false; }
    return true;
}

bool projectInSwapperEmbedding(const std::array<float, 512>& embedding, const std::vector<float>& emap,
                               std::array<float, 512>& out) {
    if (emap.size() != 512 * 512) return false;
    double inNorm = 0.0;
    for (float v : embedding) inNorm += double(v) * v;
    if (!(inNorm > 1e-24)) return false;
    const double inScale = 1.0 / std::sqrt(inNorm);
    double norm = 0.0;
    for (size_t i = 0; i < 512; ++i) {
        double sum = 0.0;
        for (size_t j = 0; j < 512; ++j) sum += double(embedding[j]) * inScale * double(emap[j * 512 + i]);
        out[i] = float(sum);
        norm += sum * sum;
    }
    if (!(norm > 1e-24)) return false;
    const float scale = float(1.0 / std::sqrt(norm));
    for (float& v : out) v *= scale;
    return true;
}

std::filesystem::path faceSwapPackRoot() {
    if (auto env = faceSwapEnvPath(L"VEYRA_FACE_SWAP_DIR"); !env.empty()) return env;
    return runtime::userDataDirectory() / "face-swap";
}

std::filesystem::path faceSwapUserTargetFolder() { return faceSwapPackRoot() / "targets"; }

std::vector<std::filesystem::path> faceSwapBuiltinTargetFolders() {
    std::vector<std::filesystem::path> folders{exeDirectory() / "face-swap" / "targets"};
    const auto root = runtime::applicationRoot() / "face-swap" / "targets";
    std::error_code ec;
    if (!std::filesystem::equivalent(folders.front(), root, ec)) folders.push_back(root);
    return folders;
}

std::vector<std::filesystem::path> faceSwapTargetFolders() {
    std::vector<std::filesystem::path> folders{faceSwapUserTargetFolder()};
    for (auto& folder : faceSwapBuiltinTargetFolders()) folders.push_back(std::move(folder));
    return folders;
}

namespace {
std::atomic<uint64_t> gFaceSwapContentGeneration{0};
}
uint64_t faceSwapContentGeneration() { return gFaceSwapContentGeneration.load(std::memory_order_relaxed); }
void faceSwapContentChanged() { gFaceSwapContentGeneration.fetch_add(1, std::memory_order_relaxed); }

bool faceSwapPackNameReserved(const std::string& name) {
    static constexpr std::string_view reserved = "targets";
    return name.size() == reserved.size() &&
           std::equal(name.begin(), name.end(), reserved.begin(), [](char a, char b) { return (a >= 'A' && a <= 'Z' ? char(a + 32) : a) == b; });
}

std::string faceSwapEnv(const char* name) {
    char value[1024]{};
    const DWORD n = GetEnvironmentVariableA(name, value, DWORD(std::size(value)));
    return n && n < std::size(value) ? std::string(value, n) : std::string();
}

std::filesystem::path faceSwapEnvPath(const wchar_t* name) {
    wchar_t value[32768]{};
    const DWORD n = GetEnvironmentVariableW(name, value, DWORD(std::size(value)));
    return n && n < std::size(value) ? std::filesystem::path(std::wstring(value, n)) : std::filesystem::path();
}

} // namespace veyra::beauty
