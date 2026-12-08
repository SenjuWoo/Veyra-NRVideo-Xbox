#include "veyra/beauty/OrtRuntime.h"

#include <windows.h>

#include <format>
#include <initializer_list>
#include <mutex>

#include "veyra/Log.h"
#include "veyra/RuntimePaths.h"

namespace veyra::beauty::ort {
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
} // namespace

std::filesystem::path runtimeDll() {
    const auto root = runtime::applicationRoot();
    for (const auto& folder : {exeDirectory() / L"runtime" / L"vfg-dml", root / L"runtime" / L"vfg-dml",
                               root / L"app" / L"runtime" / L"vfg-dml", root.parent_path() / L"app" / L"runtime" / L"vfg-dml"})
        if (isFile(folder / L"onnxruntime.dll")) return folder / L"onnxruntime.dll";
    return {};
}

#if VEYRA_BEAUTY_HAS_ORT
const Runtime& runtime() {
    static Runtime r;
    static std::once_flag once;
    std::call_once(once, [] {
        const auto ortPath = runtimeDll();
        if (ortPath.empty()) { r.error = "onnxruntime.dll not found (runtime/vfg-dml)"; return; }
        // DirectML first by absolute path so onnxruntime binds the shipped copy,
        // never the older System32 DirectML.dll.
        constexpr DWORD kFlags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32;
        const auto dmlPath = ortPath.parent_path() / L"DirectML.dll";
        HMODULE directMl = isFile(dmlPath) ? LoadLibraryExW(dmlPath.c_str(), nullptr, kFlags) : nullptr;
        HMODULE module = LoadLibraryExW(ortPath.c_str(), nullptr, kFlags);
        if (!module) { r.error = std::format("onnxruntime.dll failed to load (error {})", GetLastError()); return; }
        using GetBase = const OrtApiBase*(ORT_API_CALL*)();
        const auto getBase = reinterpret_cast<GetBase>(GetProcAddress(module, "OrtGetApiBase"));
        const OrtApi* api = getBase ? getBase()->GetApi(ORT_API_VERSION) : nullptr;
        if (!api) { r.error = "OrtGetApiBase missing or ONNX Runtime older than the headers"; return; }
        r.version = getBase()->GetVersionString();
        if (directMl) r.createDevice = reinterpret_cast<decltype(&DMLCreateDevice)>(GetProcAddress(directMl, "DMLCreateDevice"));
        if (OrtStatus* s = api->GetExecutionProviderApi("DML", ORT_API_VERSION, reinterpret_cast<const void**>(&r.dml))) {
            api->ReleaseStatus(s);
            r.dml = nullptr;
        }
        OrtEnv* env = nullptr;
        if (OrtStatus* s = api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "veyra-beauty", &env)) {
            r.error = std::string("CreateEnv: ") + api->GetErrorMessage(s);
            api->ReleaseStatus(s);
            return;
        }
        r.env = env;
        r.api = api;
        log::info("beauty-ort", std::format("runtime {} loaded from {} (DirectML EP {})", r.version,
                                            runtime::pathUtf8(ortPath), r.dml && r.createDevice ? "available" : "missing"));
    });
    return r;
}

bool check(OrtStatus* status, const char* what, std::string* error) {
    if (!status) return true;
    const auto& r = runtime();
    if (error) {
        if (!error->empty()) *error += "; ";
        *error += what;
        if (r.api) { *error += ": "; *error += r.api->GetErrorMessage(status); }
    }
    if (r.api) r.api->ReleaseStatus(status);
    return false;
}

OrtSession* createCpuSession(const std::filesystem::path& model, int threads, std::string& error) {
    const auto& r = runtime();
    if (!r.ok()) { error = r.error; return nullptr; }
    OrtSessionOptions* options = nullptr;
    if (!check(r.api->CreateSessionOptions(&options), "CreateSessionOptions", &error)) return nullptr;
    OrtSession* session = nullptr;
    const bool ok = check(r.api->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_ALL), "optimization level", &error) &&
                    check(r.api->SetSessionExecutionMode(options, ORT_SEQUENTIAL), "execution mode", &error) &&
                    (threads <= 0 || check(r.api->SetIntraOpNumThreads(options, threads), "threads", &error)) &&
                    check(r.api->CreateSession(r.env, model.c_str(), options, &session), "CreateSession", &error);
    r.api->ReleaseSessionOptions(options);
    if (!ok && session) { r.api->ReleaseSession(session); session = nullptr; }
    return session;
}
std::vector<TensorShape> sessionShapes(OrtSession* session, bool inputs, std::string& error) {
    std::vector<TensorShape> out;
    const auto& r = runtime();
    if (!r.ok() || !session) return out;
    size_t count = 0;
    if (!check(inputs ? r.api->SessionGetInputCount(session, &count) : r.api->SessionGetOutputCount(session, &count), "io count", &error))
        return out;
    OrtAllocator* allocator = nullptr;
    if (!check(r.api->GetAllocatorWithDefaultOptions(&allocator), "allocator", &error)) return out;
    for (size_t i = 0; i < count; ++i) {
        TensorShape shape;
        char* name = nullptr;
        if (check(inputs ? r.api->SessionGetInputName(session, i, allocator, &name)
                         : r.api->SessionGetOutputName(session, i, allocator, &name), "io name", &error) && name) {
            shape.name = name;
            (void)r.api->AllocatorFree(allocator, name);
        }
        OrtTypeInfo* info = nullptr;
        if (check(inputs ? r.api->SessionGetInputTypeInfo(session, i, &info) : r.api->SessionGetOutputTypeInfo(session, i, &info),
                  "io type", &error)) {
            const OrtTensorTypeAndShapeInfo* tensor = nullptr;
            size_t rank = 0;
            if (check(r.api->CastTypeInfoToTensorInfo(info, &tensor), "tensor info", &error) && tensor &&
                check(r.api->GetTensorElementType(tensor, &shape.type), "element type", &error) &&
                check(r.api->GetDimensionsCount(tensor, &rank), "rank", &error)) {
                shape.dims.resize(rank);
                std::vector<const char*> names(rank, nullptr);
                if (check(r.api->GetDimensions(tensor, shape.dims.data(), rank), "dims", &error) &&
                    check(r.api->GetSymbolicDimensions(tensor, names.data(), rank), "symbolic dims", &error)) {
                    for (size_t d = 0; d < rank; ++d)
                        shape.symbolic.emplace_back(shape.dims[d] < 0 && names[d] ? names[d] : "");
                }
            }
            r.api->ReleaseTypeInfo(info);
        }
        out.push_back(std::move(shape));
    }
    return out;
}

std::string formatShapes(const std::vector<TensorShape>& shapes) {
    std::string s;
    for (const auto& shape : shapes) {
        if (!s.empty()) s += ", ";
        s += shape.name + "[";
        for (size_t d = 0; d < shape.dims.size(); ++d) {
            if (d) s += ",";
            s += shape.dims[d] >= 0 ? std::to_string(shape.dims[d])
                                    : (d < shape.symbolic.size() && !shape.symbolic[d].empty() ? shape.symbolic[d] : std::string("?"));
        }
        s += shape.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ? "]:f16" : shape.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ? "]:f32" : "]:other";
    }
    return s;
}
#endif

} // namespace veyra::beauty::ort
