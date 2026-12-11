# Beauty node (face restore + skin smoothing): face detector, GPU passes, tests.
# Included from the FFmpeg-gated block of CMakeLists.txt, after veyra_pipeline /
# veyra_sinks / veyra_engine exist.
#
# Sources: YuNet (OpenCV Zoo 47534e27, MIT) and the MediaPipe face landmark model
# (v0.8.9, Apache-2.0) - both load from files at run time and never enter the tree -,
# SkinSoft (yasunari01/obs-filters fd5690f,
# GPL-2.0-or-later) and GPUPixel (pixpark/gpupixel ef552bf, Apache-2.0). Details
# per file: THIRD_PARTY_NOTICES.md.
target_sources(veyra_pipeline PRIVATE
  src/beauty/OnnxLite.cpp
  src/beauty/TfliteLite.cpp
  src/beauty/YuNetGpu.cpp
  src/beauty/FaceMeshGpu.cpp
  src/beauty/FaceTracker.cpp
  src/beauty/FaceSwapPack.cpp
  src/beauty/FaceSwapModels.cpp
  src/beauty/FaceSwapGate.cpp
  src/beauty/FaceSwapTarget.cpp
  src/beauty/FaceSwapLooks.cpp
  src/beauty/FaceSwapEngine.cpp
  src/beauty/FaceBuilder.cpp
  src/beauty/OrtRuntime.cpp
  src/pipeline/BeautyPass.cpp)
# The built-in face-swap target profile (who is replaced by default), beside
# the executables as packages ship it: <build>/face-swap/targets/lucia.vprof.
configure_file("${CMAKE_SOURCE_DIR}/assets/face-swap/targets/lucia.vprof" "${CMAKE_BINARY_DIR}/face-swap/targets/lucia.vprof" COPYONLY)
foreach(kernel Prep Stem Pointwise Depthwise Pool UpAdd Decode)
  string(TOLOWER "${kernel}" lower)
  veyra_add_compute_shader(veyra_shader_beauty_yunet_${lower} BeautyYuNet${kernel})
  add_dependencies(veyra_pipeline veyra_shader_beauty_yunet_${lower})
endforeach()
# Face mesh: crop, network layers, outlines.
foreach(kernel Crop Conv Depthwise Pointwise Decode)
  string(TOLOWER "${kernel}" lower)
  veyra_add_compute_shader(veyra_shader_beauty_mesh_${lower} BeautyMesh${kernel})
  add_dependencies(veyra_pipeline veyra_shader_beauty_mesh_${lower})
endforeach()
# Face tracking, the node passes (region, statistics, blur, apply, swap) and the
# swap engine (align, pack, statistics, post, identity request: select, crop, sharpness).
foreach(stage Track TrackLook Roi Stats Blur Apply Swap SwapAlign SwapPack SwapStats SwapPost SwapSelect SwapEmbed SwapSharp SwapMaskPrep SwapMaskResolve)
  string(TOLOWER "${stage}" lower)
  veyra_add_compute_shader(veyra_shader_beauty_${lower} Beauty${stage})
  add_dependencies(veyra_pipeline veyra_shader_beauty_${lower})
endforeach()

# Detector against OpenCV's reference outputs (scripts/beauty/yunet-reference.py).
add_executable(veyra_beauty_detector_tests tests/integration/BeautyDetectorTests.cpp)
target_compile_features(veyra_beauty_detector_tests PRIVATE cxx_std_20)
target_compile_options(veyra_beauty_detector_tests PRIVATE /utf-8)
target_compile_definitions(veyra_beauty_detector_tests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_link_libraries(veyra_beauty_detector_tests PRIVATE veyra_pipeline veyra_sinks)

# The beauty node in the real graph: restore / smoothing / HDR / tracking / timing.
add_executable(veyra_beauty_gpu_tests tests/integration/BeautyGpuTests.cpp)
target_compile_features(veyra_beauty_gpu_tests PRIVATE cxx_std_20)
target_compile_options(veyra_beauty_gpu_tests PRIVATE /utf-8)
target_compile_definitions(veyra_beauty_gpu_tests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_link_libraries(veyra_beauty_gpu_tests PRIVATE veyra_engine)
# The swap diagnostics compare the GPU-bound network run against a CPU run.
if(EXISTS "${VEYRA_ORT_DML_ROOT}/ort/build/native/include/dml_provider_factory.h" AND EXISTS "${VEYRA_ORT_DML_ROOT}/dml/include/DirectML.h")
  target_include_directories(veyra_beauty_gpu_tests PRIVATE "${VEYRA_ORT_DML_ROOT}/ort/build/native/include" "${VEYRA_ORT_DML_ROOT}/dml/include")
endif()

# Targeted face swap: pack loading (v5 / v6 / v8), pose picking, the crop
# affine, the target decision and its session learning, the
# face builder's pure steps and the settings round-trip (pure CPU, no GPU needed).
add_executable(veyra_face_swap_tests tests/beauty/FaceSwapTests.cpp)
target_compile_features(veyra_face_swap_tests PRIVATE cxx_std_20)
target_compile_options(veyra_face_swap_tests PRIVATE /utf-8)
target_compile_definitions(veyra_face_swap_tests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_link_libraries(veyra_face_swap_tests PRIVATE veyra_pipeline)
veyra_apply_warnings(veyra_face_swap_tests)
# CPU only, so CTest runs it; VEYRA_SWAP_TEST_DIR adds the existing-pack case.
# The GPU cases (veyra_beauty_gpu_tests --case ...) stay manual.
add_test(NAME veyra_face_swap_tests COMMAND veyra_face_swap_tests)
set_tests_properties(veyra_face_swap_tests PROPERTIES TIMEOUT 300)
