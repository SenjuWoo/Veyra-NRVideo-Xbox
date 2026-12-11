// QML bridge: the targeted face swap's status line, its one-click model fetch
// and the face builder's name and file helpers.
#include "../QmlPlayerBridge_p.h"
#include "../FaceSwapModelAssets.h"
#include "../FaceSwapStatus.h"
#include "veyra/beauty/FaceSwapModels.h"
#include "veyra/beauty/FaceSwapPack.h"
#include "veyra/beauty/FaceSwapTarget.h"
#include "veyra/engine/BeautySettings.h"
#include <QRegularExpression>
#include <QUrl>

namespace veyra::ui {
// FaceSwapStatus.cpp mirrors these values (it needs Qt Core only).
static_assert(int(engine::BeautySwapState::Off) == 0 && int(engine::BeautySwapState::NoPack) == 1 &&
              int(engine::BeautySwapState::NoTarget) == 2 && int(engine::BeautySwapState::NoFaces) == 3 &&
              int(engine::BeautySwapState::Searching) == 4 && int(engine::BeautySwapState::Locked) == 5 &&
              int(engine::BeautySwapState::Hidden) == 6);

namespace {
bool anyModel(const std::vector<const wchar_t*>& names) {
    return std::ranges::any_of(names, [](const wchar_t* name) { return !beauty::findFaceSwapModelFile(name).empty(); });
}

// A role counts as installed when any file its locator accepts is present.
bool roleInstalled(FaceSwapModelRole role) {
    switch (role) {
    case FaceSwapModelRole::Swapper: {
        std::filesystem::path file;
        return beauty::pickFaceSwapModel("auto", file) != nullptr;
    }
    case FaceSwapModelRole::Recognizer: return !beauty::findFaceRecognitionModel().empty();
    case FaceSwapModelRole::Occluder: return anyModel(beauty::faceOccluderModelNames());
    case FaceSwapModelRole::Parser: return anyModel(beauty::faceParserModelNames());
    }
    return false;
}

// What the download fetches: the files of the roles no locator finds, and a
// downloaded file whose size is wrong (cut short, damaged), which the locators
// would otherwise take as installed. A full hash check runs in the download.
std::vector<ModelAsset> missingFaceSwapModels() {
    const QString root = QString::fromStdWString(beauty::faceSwapModelDownloadFolder().wstring());
    std::vector<ModelAsset> out;
    for (const auto& file : faceSwapModelFiles()) {
        const bool present = QFileInfo::exists(ModelAssets::path(root, file.asset));
        const bool damaged = present && !ModelAssets::verify(root, file.asset, false);
        if (damaged || (!present && !roleInstalled(file.role))) out.push_back(file.asset);
    }
    return out;
}

qint64 assetBytes(const std::vector<ModelAsset>& assets) {
    qint64 bytes = 0;
    for (const auto& asset : assets) bytes += asset.bytes;
    return bytes;
}

bool pathExists(const std::filesystem::path& path) {
    std::error_code ec;
    return std::filesystem::exists(path, ec);
}

// A face (any entry of that name in the pack root: a pack, an unfinished one,
// a stray file) or a target profile (user or built-in) already has the name.
bool nameTaken(const QString& name, bool target) {
    const std::string n = name.toStdString();
    if (target) {
        if (pathExists(beauty::faceSwapUserTargetFolder() / (n + ".vprof"))) return true;
        for (const auto& folder : beauty::faceSwapBuiltinTargetFolders())
            if (pathExists(folder / (n + ".vprof"))) return true;
        return false;
    }
    return beauty::faceSwapPackNameReserved(n) || pathExists(beauty::faceSwapPackRoot() / n);
}

// The pack-name charset ([A-Za-z0-9_-]{1,64}) from a file or folder name.
QString sanitizedName(const QString& base, bool target) {
    static const QRegularExpression other(QStringLiteral("[^A-Za-z0-9_-]+"));
    QString name = base;
    name.replace(other, QStringLiteral("-"));
    while (name.startsWith(u'-')) name.remove(0, 1);
    while (name.endsWith(u'-')) name.chop(1);
    name = name.left(48);
    while (name.endsWith(u'-')) name.chop(1);
    return name.isEmpty() ? (target ? QStringLiteral("target") : QStringLiteral("face")) : name;
}
} // namespace

QString faceSwapUniqueName(const QString& wanted, bool target) {
    if (!nameTaken(wanted, target)) return wanted;
    for (int n = 2; n < 10000; ++n) {
        const QString suffix = QStringLiteral("-%1").arg(n);
        const QString candidate = wanted.left(64 - suffix.size()) + suffix;
        if (!nameTaken(candidate, target)) return candidate;
    }
    return wanted;   // 10000 faces of one name: the builder refuses to replace it
}

void QmlPlayerBridge::setFaceSwapBuildResult(const QString& text, bool failed) {
    auto& job = impl_->faceSwapBuild;
    if (job.result == text && job.resultFailed == failed) return;
    job.result = text;
    job.resultFailed = failed;
    emit faceSwapStatusChanged();
}

QStringList QmlPlayerBridge::pickFaceSwapPhotos(const QString& title) {
    return QFileDialog::getOpenFileNames(nullptr, title, QString(),
                                         tr("图片") + QStringLiteral(" (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff)"));
}

QString QmlPlayerBridge::pickFaceSwapFolder(const QString& title) {
    return QFileDialog::getExistingDirectory(nullptr, title);
}

QString QmlPlayerBridge::suggestFaceSwapName(const QVariant& photos, bool target) const {
    // A folder gives its own name, files the first one's (in the given order).
    QString base;
    const QVariantList list = photos.typeId() == QMetaType::QVariantList || photos.typeId() == QMetaType::QStringList
                                  ? photos.toList() : QVariantList{photos};
    if (!list.isEmpty()) {
        const QUrl url = list.front().toUrl();
        const QFileInfo info(url.isLocalFile() ? url.toLocalFile() : list.front().toString());
        base = info.isDir() ? info.fileName() : info.completeBaseName();
    }
    return faceSwapUniqueName(sanitizedName(base, target), target);
}

QVariantMap QmlPlayerBridge::faceSwapStatus() const {
    auto& i = *impl_;
    auto* installer = i.faceSwapModelInstaller;
    const bool downloading = installer && installer->downloading();
    // Model files: a few file checks, at most every 3 s (and after a download).
    if (!downloading && (i.faceSwapModelsMissingBytes < 0 || !i.faceSwapModelsChecked.isValid() || i.faceSwapModelsChecked.elapsed() > 3000)) {
        i.faceSwapModelsMissingBytes = assetBytes(missingFaceSwapModels());
        i.faceSwapRecognizerPresent = roleInstalled(FaceSwapModelRole::Recognizer);
        i.faceSwapModelsChecked.start();
    }
    const auto& d = i.chain.beautyDetection;
    const std::string pack = d.swapPackName(), target = d.swapTargetName();
    // Someone to replace: a target profile that exists, or a face that carries
    // its own target data (packs made before target profiles), cached per
    // selection and builder generation.
    const QString key = QStringLiteral("%1|%2|%3").arg(QString::fromStdString(pack), QString::fromStdString(target))
                            .arg(beauty::faceSwapContentGeneration());
    if (key != i.faceSwapOwnTargetKey) {
        i.faceSwapOwnTargetKey = key;
        i.faceSwapOwnTarget = false;
        if (!pack.empty()) {
            beauty::FaceSwapPack probe;
            std::string error;
            const auto directory = beauty::faceSwapPackRoot() / pack;
            if (beauty::loadFaceSwapPack(directory, probe, error))
                i.faceSwapOwnTarget = beauty::resolveFaceSwapProfile(target, beauty::faceSwapTargetFolders(), directory, probe).profile != nullptr;
        }
    }
    QString targetName;
    if (!target.empty()) {
        const QString id = QString::fromStdString(target);
        // Built-in profiles show their file name with a capital first letter (faceSwapTargets).
        targetName = pathExists(beauty::faceSwapUserTargetFolder() / (target + ".vprof")) ? id : id.left(1).toUpper() + id.mid(1);
    }
    const auto& s = i.snapshot;
    const auto& job = i.faceSwapBuild;
    FaceSwapStatusInput in;
    in.missingBytes = std::max<qint64>(i.faceSwapModelsMissingBytes, 0);
    in.downloading = downloading;
    if (downloading) { in.received = installer->received(); in.total = installer->totalBytes(); }
    in.downloadError = i.faceSwapModelError;
    in.building = job.running;
    in.buildTarget = job.target;
    in.buildDone = job.done;
    in.buildTotal = job.total;
    in.buildResult = job.result;
    in.buildFailed = job.resultFailed;
    in.faceChosen = !pack.empty();
    in.targetChosen = i.faceSwapOwnTarget;
    in.graphActive = s.beautyActive && s.beautySwapState != uint8_t(engine::BeautySwapState::Off);
    in.graphState = s.beautySwapState;
    in.score = s.beautySwapStatusScore;
    in.guardOff = s.beautySwapGuardOff;
    // A pack's own target data has no name of its own: "the target".
    in.targetName = in.graphActive && s.beautySwapMatchApplies ? QString() : targetName;
    QVariantMap out = ui::faceSwapStatus(in);
    out.insert(QStringLiteral("matchApplies"), in.graphActive && s.beautySwapMatchApplies);
    out.insert(QStringLiteral("modelsInstalled"), in.missingBytes == 0);
    out.insert(QStringLiteral("modelBytes"), double(in.missingBytes));
    out.insert(QStringLiteral("building"), job.running);
    // The builder needs the recognizer (the detector and the mesh ship with the program).
    out.insert(QStringLiteral("canBuild"), !job.running && !downloading && i.faceSwapRecognizerPresent);
    return out;
}

void QmlPlayerBridge::downloadFaceSwapModels() {
    auto& i = *impl_;
    if (i.faceSwapModelInstaller && i.faceSwapModelInstaller->downloading()) return;
    setFaceSwapBuildResult({}, false);
    i.faceSwapModelError.clear();
    i.faceSwapModelCancelled = false;
    // The installer views the queue: the previous one (idle) goes first.
    delete std::exchange(i.faceSwapModelInstaller, nullptr);
    i.faceSwapModelQueue = missingFaceSwapModels();
    i.faceSwapModelsMissingBytes = assetBytes(i.faceSwapModelQueue);
    i.faceSwapModelsChecked.start();
    if (i.faceSwapModelQueue.empty()) { emit faceSwapStatusChanged(); return; }
    auto* installer = new ModelAssets(QString::fromStdWString(beauty::faceSwapModelDownloadFolder().wstring()),
                                      std::span<const ModelAsset>(i.faceSwapModelQueue));
    installer->setParent(this);
    i.faceSwapModelInstaller = installer;
    connect(installer, &ModelAssets::changed, this, [this, installer] {
        auto& i = *impl_;
        if (installer != i.faceSwapModelInstaller) return;
        if (!installer->downloading()) {
            i.faceSwapModelsMissingBytes = -1;   // check the files again
            if (installer->installed()) {
                i.faceSwapModelError.clear();
                // A running graph picks the new models up with its next pack load.
                beauty::faceSwapContentChanged();
                emit notice(tr("换脸模型已就绪"), false);
            } else {
                i.faceSwapModelError = i.faceSwapModelCancelled ? QString() : installer->status();
            }
            i.faceSwapModelCancelled = false;
        }
        emit faceSwapStatusChanged();
    });
    veyra::log::info("face-swap-models", std::format("download started: {} file(s), {} bytes", i.faceSwapModelQueue.size(),
                                                     assetBytes(i.faceSwapModelQueue)));
    installer->download();
    emit faceSwapStatusChanged();
}

void QmlPlayerBridge::cancelFaceSwapModelDownload() {
    auto* installer = impl_->faceSwapModelInstaller;
    if (!installer || !installer->downloading()) return;
    impl_->faceSwapModelCancelled = true;
    installer->cancel();
}

bool QmlPlayerBridge::openFaceSwapModelGuide() {
    // licenses/face-swap-models.md ships beside the player (app/licenses); a build
    // tree finds it in the source tree above the build folder.
    const auto exe = std::filesystem::path(QCoreApplication::applicationDirPath().toStdWString());
    const auto root = runtime::applicationRoot();
    for (const auto& folder : {exe, root, root / "app", root.parent_path(), root.parent_path().parent_path()}) {
        const auto guide = folder / "licenses" / "face-swap-models.md";
        std::error_code ec;
        if (std::filesystem::is_regular_file(guide, ec))
            return QDesktopServices::openUrl(QUrl::fromLocalFile(QString::fromStdWString(guide.wstring())));
    }
    emit notice(tr("找不到模型说明文件"), true);
    return false;
}

} // namespace veyra::ui
