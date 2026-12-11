// SPDX-License-Identifier: GPL-3.0-only
#include "FaceSwapStatus.h"

#include <QCoreApplication>
#include <algorithm>
#include <cmath>

namespace veyra::ui {
namespace {
// engine::BeautySwapState (BeautySettings.h), mirrored so this file needs Qt Core only.
enum : int { kOff = 0, kNoPack, kNoTarget, kNoFaces, kSearching, kLocked, kHidden };

QString tr(const char* source, const char* disambiguation = nullptr) {
    return QCoreApplication::translate("QmlPlayerBridge", source, disambiguation);
}

int percent(float score) { return int(std::lround(std::clamp(score, 0.0f, 1.0f) * 100.0f)); }

// A sentence may start with a slot ("%1 found, ..."): capitalise its first letter.
QString sentence(QString text) {
    if (!text.isEmpty() && text.front().isLower()) text.front() = text.front().toUpper();
    return text;
}

QVariantMap status(const char* state, const QString& text, const char* action = "", double progress = -1.0, bool licence = false) {
    return {{"state", QString::fromLatin1(state)}, {"text", sentence(text)}, {"action", QString::fromLatin1(action)},
            {"progress", progress}, {"licence", licence}};
}
} // namespace

qint64 faceSwapMegabytes(qint64 bytes) { return bytes <= 0 ? 0 : (bytes + 999999) / 1000000; }

QVariantMap faceSwapStatus(const FaceSwapStatusInput& in) {
    // 1. Models (missing, downloading, failed).
    if (in.downloading) {
        const qint64 total = std::max<qint64>(in.total, 1);
        return status("downloading",
                      tr("正在下载换脸模型：%1 / %2 MB").arg(faceSwapMegabytes(in.received)).arg(faceSwapMegabytes(in.total)),
                      "cancelDownload", double(std::clamp<qint64>(in.received, 0, total)) / double(total), true);
    }
    if (in.missingBytes > 0) {
        if (!in.downloadError.isEmpty())
            return status("downloadFailed", tr("换脸模型下载失败：%1").arg(in.downloadError), "retry", -1.0, true);
        return status("models", tr("换脸模型尚未安装（%1 MB）").arg(faceSwapMegabytes(in.missingBytes)), "download", -1.0, true);
    }
    // 2. A face build, then its result until the next action.
    if (in.building) {
        const int total = std::max(in.buildTotal, 1);
        const int current = std::clamp(in.buildDone + 1, 1, total);
        return status("building",
                      (in.buildTarget ? tr("正在准备目标：第 %1 张，共 %2 张") : tr("正在准备人脸：第 %1 张，共 %2 张")).arg(current).arg(total),
                      "cancelBuild", double(std::clamp(in.buildDone, 0, total)) / double(total));
    }
    if (!in.buildResult.isEmpty()) return status(in.buildFailed ? "buildFailed" : "built", in.buildResult);
    // 3. The selection.
    if (!in.faceChosen || (in.graphActive && in.graphState == kNoPack)) return status("noFace", tr("请选择要换上的脸"));
    if (!in.targetChosen || (in.graphActive && in.graphState == kNoTarget)) return status("noTarget", tr("请选择要替换的人"));
    // 4. The engine's state.
    // The face's own target data has no name: "the target" inside the sentence.
    const QString name = in.targetName.isEmpty() ? tr("目标", "swap status") : in.targetName;
    const QString guard = in.guardOff ? tr(" · 画面闪烁，正在重新确认") : QString();
    if (!in.graphActive || in.graphState == kOff || in.graphState == kNoFaces) return status("noFaces", tr("画面中没有人脸") + guard);
    if (in.graphState == kLocked)
        return status("locked", (in.score >= 0.0f ? tr("正在替换%1（匹配 %2%）").arg(name).arg(percent(in.score)) : tr("正在替换%1").arg(name)) + guard);
    if (in.graphState == kHidden) return status("hidden", tr("已找到%1，脸已转开").arg(name) + guard);
    return status("searching", (in.score >= 0.0f ? tr("正在寻找%1：最佳匹配 %2%").arg(name).arg(percent(in.score)) : tr("正在寻找%1").arg(name)) + guard);
}

QString faceSwapBuildSentence(const FaceSwapBuildSummary& s) {
    if (s.cancelled) return tr("已取消准备");
    QString text;
    if (s.ok) {
        text = (s.target ? tr("目标已就绪。%2 张照片中用了 %1 张") : tr("人脸已就绪。%2 张照片中用了 %1 张")).arg(s.used).arg(s.total);
        if (s.skipped > 0 && !s.topReason.isEmpty()) text += tr("（跳过 %1 张：%2）").arg(s.skipped).arg(s.topReason);
    } else if (!s.error.isEmpty()) {
        text = (s.target ? tr("无法准备目标：%1") : tr("无法准备人脸：%1")).arg(s.error);
    } else {
        // Nothing accepted: the check that failed most, and what to try.
        const QString reason = s.topReason.isEmpty() ? tr("没有找到人脸", "reason") : s.topReason;
        text = (s.target ? tr("无法准备目标：%1") : tr("无法准备人脸：%1")).arg(reason) + tr("。请换用更清晰、正面、人脸更大的照片");
    }
    if (s.capped > 0) text += tr("（只用了前 %1 张照片）").arg(s.capped);
    return sentence(text);
}

} // namespace veyra::ui
