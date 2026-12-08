#pragma once
// Process-wide ONNX Runtime (DirectML build) for the beauty node's networks:
// the face-swap GAN, the identity recognizer and the enrollment detector.
// The DLLs are optional run-time files (runtime/vfg-dml, shared with the AMD
// VFG backend); the headers come from the ORT DirectML NuGet at build time.
// Loaded once, on first use, from any thread.
#if defined(__has_include) && __has_include("onnxruntime_c_api.h") && __has_include("dml_provider_factory.h")
#include <d3d12.h>
#include <DirectML.h>
#include "dml_provider_factory.h"
#include "onnxruntime_c_api.h"
#define VEYRA_BEAUTY_HAS_ORT 1
#else
#define VEYRA_BEAUTY_HAS_ORT 0
#endif

#include <filesystem>
#include <string>
#include <vector>

namespace veyra::beauty::ort {

#if VEYRA_BEAUTY_HAS_ORT
struct Runtime {
    const OrtApi* api = nullptr;
    const OrtDmlApi* dml = nullptr;       // null when the DLL is not the DirectML build
    OrtEnv* env = nullptr;
    decltype(&DMLCreateDevice) createDevice = nullptr;
    std::string version;
    std::string error;                     // why api is null
    bool ok() const { return api != nullptr && env != nullptr; }
};

// The runtime, loaded on the first call (thread-safe); check ok().
const Runtime& runtime();

// Consumes a status: true when null; otherwise appends "what: message" to
// `error` (when given), releases the status and returns false.
bool check(OrtStatus* status, const char* what, std::string* error = nullptr);

// A CPU session (sequential, all graph optimizations, `threads` intra-op
// threads; 0 = ORT default). Null on failure with `error` set.
OrtSession* createCpuSession(const std::filesystem::path& model, int threads, std::string& error);

// One graph input or output: element type, dimensions (-1 where symbolic) and
// the symbolic dimension names ("" where fixed).
struct TensorShape {
    std::string name;
    ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    std::vector<int64_t> dims;
    std::vector<std::string> symbolic;
};
std::vector<TensorShape> sessionShapes(OrtSession* session, bool inputs, std::string& error);
// "name[1,3,N,256]:f32, ..." for the log.
std::string formatShapes(const std::vector<TensorShape>& shapes);
#endif

// Where onnxruntime.dll was found (empty when missing); for diagnostics.
std::filesystem::path runtimeDll();

} // namespace veyra::beauty::ort
