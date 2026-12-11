// SPDX-License-Identifier: GPL-3.0-only
#pragma once
// The targeted face swap's status line: one sentence for the editor, built from
// what the bridge knows (models, a face build, the selection) and the engine
// snapshot's swap state (engine::BeautySwapState and its numbers; the pipeline
// sends no strings). Pure Qt Core, no bridge and no files, so the Qt Quick
// tests word the same states through the same code.
#include <QString>
#include <QVariantMap>
#include <QtGlobal>

namespace veyra::ui {

struct FaceSwapStatusInput {
    // Models: bytes of the files still missing (0: installed), a download in
    // progress (received / total bytes) and the last download's failure.
    qint64 missingBytes = 0;
    bool downloading = false;
    qint64 received = 0, total = 0;
    QString downloadError;
    // A face build: running (`buildDone` of `buildTotal` photos finished), and a
    // finished build's sentence, kept until the next action.
    bool building = false;
    bool buildTarget = false;
    int buildDone = 0, buildTotal = 0;
    QString buildResult;
    bool buildFailed = false;
    // Selection: a face to put on (pack) and someone to replace (a target
    // profile, or a pack that carries its own target data).
    bool faceChosen = false;
    bool targetChosen = false;
    // Engine snapshot of a graph running a swapping beauty node.
    bool graphActive = false;
    int graphState = 0;          // engine::BeautySwapState
    float score = -1.0f;         // the lock's, else the best match on screen (-1: none)
    bool guardOff = false;
    QString targetName;          // display name; empty: "the target"
};

// {state, text, action, progress, licence}. state: "models", "downloading",
// "downloadFailed", "building", "built", "buildFailed", "noFace", "noTarget",
// "noFaces", "searching", "locked", "hidden". action: "download",
// "cancelDownload", "retry", "cancelBuild" or "". progress: 0..1 (downloads
// and builds). licence: the model licence note belongs under the line.
QVariantMap faceSwapStatus(const FaceSwapStatusInput& in);

// The sentence of a finished build (bridge and tests share it).
struct FaceSwapBuildSummary {
    bool target = false;
    bool ok = false;
    bool cancelled = false;
    int used = 0, total = 0;
    int capped = 0;              // > 0: only the first `capped` photos went to the builder
    int skipped = 0;
    QString topReason;           // most frequent skip reason (words); empty when none was skipped
    QString error;               // a failure other than "no usable photo" (words)
};
QString faceSwapBuildSentence(const FaceSwapBuildSummary& summary);

// Whole megabytes (10^6 bytes), rounded up.
qint64 faceSwapMegabytes(qint64 bytes);

} // namespace veyra::ui
