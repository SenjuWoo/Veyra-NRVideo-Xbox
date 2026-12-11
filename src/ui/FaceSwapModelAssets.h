// SPDX-License-Identifier: GPL-3.0-only
#pragma once
// The face swap's model files, fetched on the user's click (never shipped):
// each file pinned by size and SHA-256, from the publisher's release assets
// (FaceFusion assets on GitHub) with the publisher's Hugging Face mirror as
// the fallback source. The detector and the face mesh model ship with the
// package (scripts/package-qml-release.py MODELS) and are not listed here.
#include "TranslationAssets.h"

#include <span>

namespace veyra::ui {

// What a model file does for the swap; a group counts as installed when any
// of the files its locator accepts is present (see FaceSwapModels.h).
enum class FaceSwapModelRole { Swapper, Recognizer, Occluder, Parser };

struct FaceSwapModelFile {
    FaceSwapModelRole role;
    ModelAsset asset;   // destination = the file name in the models folder
};

std::span<const FaceSwapModelFile> faceSwapModelFiles();

} // namespace veyra::ui
