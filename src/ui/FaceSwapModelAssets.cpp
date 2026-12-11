// SPDX-License-Identifier: GPL-3.0-only
#include "FaceSwapModelAssets.h"

namespace veyra::ui {
namespace {
constexpr ModelSource hyperswapMirror[]{
    {"https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1a_256.onnx"},
};
constexpr ModelSource arcfaceMirror[]{
    {"https://huggingface.co/facefusion/models-3.0.0/resolve/main/arcface_w600k_r50.onnx"},
};
constexpr ModelSource xsegMirror[]{
    {"https://huggingface.co/facefusion/models-3.2.0/resolve/main/xseg_3.onnx"},
};
constexpr ModelSource bisenetMirror[]{
    {"https://huggingface.co/facefusion/models-3.0.0/resolve/main/bisenet_resnet_34.onnx"},
};
constexpr FaceSwapModelFile files[]{
    {FaceSwapModelRole::Swapper,
     {.destination = "hyperswap_1a_256.onnx",
      .url = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.3.0/hyperswap_1a_256.onnx",
      .bytes = 402742682,
      .sha256 = "c0e98a8a03a238f461ed3d2570e426b49f46745ee400854a60dceeb70c246add",
      .verifyExisting = true,
      .fallbacks = hyperswapMirror}},
    {FaceSwapModelRole::Recognizer,
     {.destination = "arcface_w600k_r50.onnx",
      .url = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/arcface_w600k_r50.onnx",
      .bytes = 174388474,
      .sha256 = "f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1",
      .verifyExisting = true,
      .fallbacks = arcfaceMirror}},
    {FaceSwapModelRole::Occluder,
     {.destination = "xseg_3.onnx",
      .url = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.2.0/xseg_3.onnx",
      .bytes = 70327709,
      .sha256 = "48ccd7e8541e159a5a754ec9e62df2f12065f7df8f9af842c1750342c6533559",
      .verifyExisting = true,
      .fallbacks = xsegMirror}},
    {FaceSwapModelRole::Parser,
     {.destination = "bisenet_resnet_34.onnx",
      .url = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/bisenet_resnet_34.onnx",
      .bytes = 93632546,
      .sha256 = "4a0b8c958a3c938913bd06a8365dbb3c8761afba6ecbf0d14b3b1f77eb230c96",
      .verifyExisting = true,
      .fallbacks = bisenetMirror}},
};
} // namespace

std::span<const FaceSwapModelFile> faceSwapModelFiles() { return files; }

} // namespace veyra::ui
