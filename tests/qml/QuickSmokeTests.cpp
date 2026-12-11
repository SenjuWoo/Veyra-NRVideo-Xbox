// G1.6: component smoke tests through Qt Quick Test (tests/qml/quick/tst_*.qml).
// The test source and Veyra module are resolved from the executable's staging
// directory. This prevents a staging run from silently reading the source tree.
#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QQmlEngine>
#include <QQmlContext>
#include <QQmlComponent>
#include <QtQml/qqml.h>
#include <QtQuickTest/quicktest.h>
#include <QGuiApplication>
#include <QTest>
#include <QWindow>
#include <QScreen>
#include <QPixmap>
#include <QFile>
#include <QHash>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTranslator>
#include "FaceSwapStatus.h"

// Quick Test's keyClick targets its QQuickView host. Multi-window ownership
// tests need events delivered to the actual focused QML Window instead.
class ActiveWindowKeys : public QObject {
    Q_OBJECT
public:
    using QObject::QObject;
    Q_INVOKABLE bool focused(QObject* window) { return QGuiApplication::focusWindow() == window; }
    Q_INVOKABLE bool savePresented(QObject* object,const QString& path) {
        auto* window=qobject_cast<QWindow*>(object);
        if(!window||!window->screen())return false;
        // Read already presented pixels, without triggering a fresh QML render.
        const auto image=window->screen()->grabWindow(window->winId());
        return !image.isNull()&&image.save(path);
    }
    Q_INVOKABLE bool press(int key) {
        auto* window = QGuiApplication::focusWindow();
        if (!window) return false;
        QTest::keyClick(window, Qt::Key(key));
        QCoreApplication::processEvents();
        return true;
    }
};

// The face swap's status line words states through the bridge's own code
// (src/ui/FaceSwapStatus.cpp): a test fills the snapshot's numbers and the
// bridge's state, and hands the result to the stub's faceSwapStatus.
class FaceSwapWording : public QObject {
    Q_OBJECT
public:
    using QObject::QObject;
    Q_INVOKABLE QVariantMap status(const QVariantMap& m) const {
        veyra::ui::FaceSwapStatusInput in;
        in.missingBytes = qint64(m.value(QStringLiteral("missingBytes")).toDouble());
        in.downloading = m.value(QStringLiteral("downloading")).toBool();
        in.received = qint64(m.value(QStringLiteral("received")).toDouble());
        in.total = qint64(m.value(QStringLiteral("total")).toDouble());
        in.downloadError = m.value(QStringLiteral("downloadError")).toString();
        in.building = m.value(QStringLiteral("building")).toBool();
        in.buildTarget = m.value(QStringLiteral("buildTarget")).toBool();
        in.buildDone = m.value(QStringLiteral("buildDone")).toInt();
        in.buildTotal = m.value(QStringLiteral("buildTotal")).toInt();
        in.buildResult = m.value(QStringLiteral("buildResult")).toString();
        in.buildFailed = m.value(QStringLiteral("buildFailed")).toBool();
        in.faceChosen = m.value(QStringLiteral("faceChosen"), true).toBool();
        in.targetChosen = m.value(QStringLiteral("targetChosen"), true).toBool();
        in.graphActive = m.value(QStringLiteral("graphActive"), true).toBool();
        in.graphState = m.value(QStringLiteral("graphState")).toInt();
        in.score = m.value(QStringLiteral("score"), -1.0).toFloat();
        in.guardOff = m.value(QStringLiteral("guardOff")).toBool();
        in.targetName = m.value(QStringLiteral("targetName")).toString();
        QVariantMap out = veyra::ui::faceSwapStatus(in);
        out.insert(QStringLiteral("matchApplies"), m.value(QStringLiteral("matchApplies")).toBool());
        out.insert(QStringLiteral("canBuild"), m.value(QStringLiteral("canBuild"), true).toBool());
        return out;
    }
    Q_INVOKABLE QString buildSentence(const QVariantMap& m) const {
        veyra::ui::FaceSwapBuildSummary s;
        s.target = m.value(QStringLiteral("target")).toBool();
        s.ok = m.value(QStringLiteral("ok")).toBool();
        s.cancelled = m.value(QStringLiteral("cancelled")).toBool();
        s.used = m.value(QStringLiteral("used")).toInt();
        s.total = m.value(QStringLiteral("total")).toInt();
        s.capped = m.value(QStringLiteral("capped")).toInt();
        s.skipped = m.value(QStringLiteral("skipped")).toInt();
        s.topReason = m.value(QStringLiteral("topReason")).toString();
        s.error = m.value(QStringLiteral("error")).toString();
        return veyra::ui::faceSwapBuildSentence(s);
    }
};

// The interface catalog (i18n/catalog.json) as a translator, for screenshots
// in other languages: the same keys as the product's (source text, or source
// U+0004 disambiguation).
class CatalogLanguage : public QTranslator {
public:
    bool load(const QString& catalog, const QString& language) {
        QFile file(catalog);
        if (!file.open(QIODevice::ReadOnly)) return false;
        exact_.clear();
        for (const auto& value : QJsonDocument::fromJson(file.readAll()).object().value(QStringLiteral("entries")).toArray()) {
            const QJsonObject e = value.toObject();
            const QString text = e.value(language).toString();
            if (text.isEmpty()) continue;
            QString key = e.value(QStringLiteral("zh")).toString();
            if (e.contains(QStringLiteral("ctx"))) key += QChar(0x4) + e.value(QStringLiteral("ctx")).toString();
            exact_.insert(key, text);
        }
        return !exact_.isEmpty();
    }
    bool isEmpty() const override { return exact_.isEmpty(); }
    QString translate(const char*, const char* source, const char* disambiguation, int) const override {
        QString key = QString::fromUtf8(source);
        if (disambiguation && *disambiguation) {
            const auto it = exact_.constFind(key + QChar(0x4) + QString::fromUtf8(disambiguation));
            if (it != exact_.cend()) return *it;
        }
        return exact_.value(key);
    }
private:
    QHash<QString, QString> exact_;
};

class TestLanguage : public QObject {
    Q_OBJECT
public:
    TestLanguage(QQmlEngine* engine) : QObject(engine), engine_(engine) {}
    // "" goes back to the source text (Chinese).
    Q_INVOKABLE bool set(const QString& language) {
        QCoreApplication::removeTranslator(&translator_);
        bool ok = true;
        if (!language.isEmpty()) {
            ok = translator_.load(QStringLiteral(VEYRA_I18N_CATALOG), language);
            if (ok) QCoreApplication::installTranslator(&translator_);
        }
        engine_->retranslate();
        return ok;
    }
    // A screenshot run's index file (UTF-8).
    Q_INVOKABLE bool writeText(const QString& path, const QString& text) {
        QFile file(path);
        return file.open(QIODevice::WriteOnly | QIODevice::Truncate) && file.write(text.toUtf8()) >= 0;
    }
private:
    QQmlEngine* engine_;
    CatalogLanguage translator_;
};

class Setup : public QObject {
    Q_OBJECT
public slots:
    void qmlEngineAvailable(QQmlEngine* engine) {
        engine->rootContext()->setContextProperty(QStringLiteral("testWindowKeys"), new ActiveWindowKeys(engine));
        engine->rootContext()->setContextProperty(QStringLiteral("faceSwapWording"), new FaceSwapWording(engine));
        engine->rootContext()->setContextProperty(QStringLiteral("testLanguage"), new TestLanguage(engine));
        // Face swap editor screenshots (tst_face_swap_screens.qml) go here when set.
        engine->rootContext()->setContextProperty(QStringLiteral("faceSwapScreenDirectory"), qEnvironmentVariable("VEYRA_FACE_SWAP_SCREENS"));
        engine->rootContext()->setContextProperty(QStringLiteral("exportTestOutputDirectory"),qEnvironmentVariable("VEYRA_EXPORT_TEST_ARTIFACTS"));
        engine->addImportPath(QDir(QCoreApplication::applicationDirPath()).filePath(QStringLiteral("qml")));
        // The registered inline NR card has the engine's creation context,
        // not the fixture item's lexical context. Supply its explicit UI-only
        // snapshot here. The separate real-player probes test the C++ bridge.
        QQmlComponent snapshot(engine);
        snapshot.setData(R"qml(import QtQml
QtObject {
    property var effectCapabilities: ({nr2:{available:true},nr3:{available:true},nr4:{available:true}})
    property var nrRuntimeChoices: [{id:"2",label:"RTX 20–50 · SF 310.9.16"},{id:"3",label:"RTX 50 · NVIDIA original"},{id:"4",label:"RX 7000 · RedDuke (experimental)"}]
    property var nrLayers: [{index:1}]
    property int nrLabPreviewMode: 0
    property var labEdit: ({})
    property bool paused: false
    property bool isImage: false
    signal nrLabPreviewChanged()
    function nrModelLabStatus(model) { return "Stock " + model }
    // Committed lab values by axis id; the axes read them back like the bridge.
    property var labValues: ({})
    function nrModelLabAxes(index, model) {
        if (index !== 1) return []
        const base = model === 2 ? 437 : 143
        return Array.from({length: model === 2 ? 86 : 168}, (_, i) => ({id:base+i, key:"axis-"+(base+i),
            label:"Fixture axis " + (base+i), group:i%7, minimum:0, maximum:2, neutral:1,
            value:labValues[base+i] ?? 1, supported:true}))
    }
    function storeLabValues(edits) {
        const next = Object.assign({}, labValues)
        for (const e of edits) next[e.id] = e.value
        labValues = next
    }
    // Like the bridge, every committed lab edit (live previews included) announces
    // new NR layers, so the editors refresh while a slider is still held.
    function setNrModelLabAxis(index, model, id, value) {
        labEdit = {index:index, model:model, id:id, value:value}
        storeLabValues([{id:id, value:value}])
        nrLayers = nrLayers.slice()
        return true
    }
    property var labBatches: []
    function setNrModelLabAxesBatch(index, model, edits, preview) {
        labBatches = labBatches.concat([{index:index, model:model, edits:edits, preview:preview === true}])
        storeLabValues(edits)
        nrLayers = nrLayers.slice()
        return true
    }
    property int nrMotionSource: 1
    property string nrAutoStatus: ""
    property var nodeTimings: ({})
    property var preferences: ({exportStopsPlayback:false})
    property bool hasCaptureSession: false
    property string captureSessionSummary: ""
    property string remotePlayHost: ""
    property var ps5: ({available:false, active:false, canEndStream:false, canStandby:false, ending:false, endMessage:"", mic:false, micMuted:false, connection:"local", psnDuid:""})
    property var psn: null
    property var ps5LoginPrompt: ({})
    function ps5EndStream(standby) { return false }
    function ps5CancelLoginPin(requestId) { return false }
    function ps5ToggleMicMute() {}
    property var ps5Control: ({enabled:false})
    property var lastSource: ({})
    property var recentFiles: []
    property string homeOpenAction: ""
    function openCaptureDialog() { homeOpenAction = "capture" }
    function openXboxDialog() { homeOpenAction = "xbox" }
    property QtObject liveTranslation: QtObject {
        property bool supported: true
        property bool screenTextSupported: true
        property int screenRegion: 0
        property rect customRegion: Qt.rect(0.08, 0.70, 0.84, 0.27)
        property string screenReading: ""
        property int screenWords: 0
        property bool windowsCaptionsSupported: true
        property int recognitionSource: 0
        property int recognitionModel: 0
        property int recognitionThreads: 0
        property int recognitionEffectiveThreads: 3
        property string recognitionStatus: ""
        property string recognitionDirectory: "test/live-asr"
        property string recognitionInstallLayout: recognitionModel === 0
            ? "models/parakeet-tdt-0.6b-v2-int8/encoder.int8.onnx"
            : "models/whisper-large-v3-turbo-int8/turbo-tokens.txt"
        property int recognitionOpenCount: 0
        property bool recognitionInstalled: false
        property bool recognitionDownloading: false
        property real recognitionProgress: 0
        property real recognitionBytes: 489155614
        property real recognitionRtf: 0
        property real averageTranslationMs: 0
        property int skippedSentences: 0
        function downloadRecognitionModel() { recognitionDownloading = true }
        function openRecognitionDirectory() { recognitionOpenCount += 1; return true }
        function cancelRecognitionDownload() { recognitionDownloading = false }
        function deleteRecognitionModel() { recognitionInstalled = false }
        function openWindowsCaptions() {}
        property bool enabled: false
        property int provider: 0
        property string sourceLanguage: ""
        property string targetLanguage: "en"
        property bool showOriginal: true
        property bool useGpu: true
        property bool modelInstalled: false
        property bool downloading: false
        property real downloadProgress: 0
        property real downloadBytes: 1155212906
        property string apiBase: ""
        property string apiModel: ""
        property string status: ""
        function downloadModel() { downloading = true }
        function cancelModelDownload() { downloading = false }
    }
    property real playbackRate: 1
    property real volume: 1
    readonly property real maximumVolume: 3
    property bool muted: false
    property var audioTracks: []
    property var audioDevices: []
    property string audioOutputStatus: ""
    property string captureAudioInputStatus: ""
    property int audioSyncMode: 0
    property bool audioSyncLive: false
    property int audioOffsetMs: 0
    property bool audioSkewKnown: false
    function refreshAudioDevices() {}
    property real duration: 100
    property bool hasSource: true
    property bool isCapture: false
    property bool openingSource: false
    property string sourceKind: "screen"
    property int sourceWidth: 1000
    property int sourceHeight: 500
    property string statusText: ""
    property string runStatus: ""
    property string runStatusLevel: "idle"
    property string runStatusDetail: ""
    property string runStatusAction: ""
    property string runStatusHint: ""
    property string fgDowngradeLabel: ""
    property bool fgOverBudget: false
    property var scenarioPresets: []
    property real viewZoom: 1.0
    property real viewPanX: 0.5
    property real viewPanY: 0.5
    property bool srActive: false
    property bool srUnscaled4kNotice: false
    property int videoSrQuality: 2
    property bool dualSrEnabled: false
    property int dualSrQuality: 2
    property int srTargetIndex: 2
    property bool srTargetFollowDisplay: false
    property int srMotionSource: 0
    property int srOutput: 0
    property bool smartSr: false
    property string smartSrStatus: ""
    property int srPrescale: 3
    property int dualSrTargetIndex: 2
    property int fsrSrSharpness: 0
    property int fsrSrVersion: 0
    property string fsrSrProviderText: ""
    property var srBackendChoices: [{id:"rtx",label:"RTX VSR"},{id:"rtx-db",label:"1:1 AI 去模糊"},{id:"5",label:"FSR"}]
    function srAlgorithmOf(q) {
        if (q >= 12 && q <= 15) return "rtx-db"
        if (q >= 1 && q <= 4) return "rtx"
        return String(q)
    }
    function srTierOf(q) {
        if (q >= 12 && q <= 15) return q - 12
        if (q >= 1 && q <= 4) return q - 1
        return 0
    }
    function srTierChoices(q) { return [{id:"0",label:"低"},{id:"1",label:"中"},{id:"2",label:"高"},{id:"3",label:"超高"}] }
    function srQualityFor(alg, tier) {
        if (alg === "rtx-db") return 12 + tier
        if (alg === "rtx") return 1 + tier
        return Number(alg)
    }
    property int vsrStrength: 100
    property int nisSharpness: 25
    property bool nrActive: false
    property bool fgActive: false
    property bool applying: false
    property string backendWarning: ""
    property string flowBackend: ""
    property var dlssSrModelChoices: [{id:"0",label:"DLSS 4 · K"},{id:"1",label:"DLSS 4.5 · M"},{id:"2",label:"DLSS 4.5 · L"}]
    property var appliedCrop: ({})
    // Off by default, as before these existed: only the low latency test turns them on.
    property bool nvidiaLowLatencyAvailable: false
    property int nvidiaLowLatency: 0
    property int iptvHlgMode: 0
    property string fileColorSource: ""
    property bool running: false
    property string presentationStatus: ""
    signal settingsChanged()
    signal chainChanged()
    signal snapshotChanged()
    function nrAutoSelectionReason(index) { return "Auto is unavailable in this four-layer UI fixture" }
    function effectAvailability(id) { return effectCapabilities[id] || {available:true, reason:""} }
    function resetNrLayer(index) {}
    function setPreference(key, value) {
        const copy = Object.assign({}, preferences)
        copy[key] = value
        preferences = copy
        return true
    }
    function logUi(category, text) {}
    function observeHdrCoverage(on) {}
    function applyScreenCrop(left, top, right, bottom) {
        appliedCrop = {left, top, right, bottom}
        return true
    }
    function applyFgDowngrade() { return true }
    function enableSmartSrOneClick() {}
    function enableDeblurSrOneClick() {}
    function applyScenarioPreset(id) { return true }
    function applyQuickCropPreset(id) {}
    function resetPreviewView() {}
    function openAudioDialog() {}
    function openSubtitleDialog() {}
    function playAdjacentTrack(delta) { return false }
    property string fgEffectiveBadge: ""
    property string fgEffectiveDetail: ""
    property var rifeDownload: ({ready: false, downloading: false, progress: 0, status: ""})
    function downloadRife() {}
    function cancelRifeDownload() {}
    // The targeted face swap (bridge/FaceSwap.cpp): lists, status line, builder.
    property var faceSwapTargets: [{id:"", label:"无"}, {id:"lucia", label:"Lucia", builtin:true}, {id:"stage-actor", label:"stage-actor", builtin:false}]
    property var faceSwapPacks: [{id:"", label:"无"}, {id:"donor-a", label:"donor-a"}]
    property var faceSwapStatus: ({})
    property var faceSwapCalls: []
    property var faceSwapPickResult: []
    property string faceSwapFolderResult: ""
    property bool faceSwapBuildAccepts: true
    function faceSwapCall(name, args) { faceSwapCalls = faceSwapCalls.concat([{name:name, args:args}]) }
    function setFaceSwapTarget(id) { faceSwapCall("setFaceSwapTarget", [id]); return true }
    function setFaceSwapPack(id) { faceSwapCall("setFaceSwapPack", [id]); return true }
    function pickFaceSwapPhotos(title) { faceSwapCall("pickFaceSwapPhotos", [title]); return faceSwapPickResult }
    function pickFaceSwapFolder(title) { faceSwapCall("pickFaceSwapFolder", [title]); return faceSwapFolderResult }
    // The bridge's naming: the folder's or first file's base name, cleaned.
    function suggestFaceSwapName(photos, target) {
        const first = String(photos[0] ?? "").replace(/\/+$/, "")
        const leaf = first.substring(first.lastIndexOf("/") + 1)
        const base = leaf.replace(/\.(jpe?g|png|bmp|webp|tiff?)$/i, "")
        return base.replace(/[^A-Za-z0-9_-]+/g, "-").replace(/^-+|-+$/g, "") || (target ? "target" : "face")
    }
    function buildFaceSwapFace(photos, name, replace) { faceSwapCall("buildFaceSwapFace", [photos, name, replace === true]); return faceSwapBuildAccepts }
    function buildFaceSwapTarget(photos, name, replace) { faceSwapCall("buildFaceSwapTarget", [photos, name, replace === true]); return faceSwapBuildAccepts }
    function cancelFaceSwapBuild() { faceSwapCall("cancelFaceSwapBuild", []) }
    function downloadFaceSwapModels() { faceSwapCall("downloadFaceSwapModels", []) }
    function cancelFaceSwapModelDownload() { faceSwapCall("cancelFaceSwapModelDownload", []) }
    function openFaceSwapModelGuide() { faceSwapCall("openFaceSwapModelGuide", []); return true }
})qml", QUrl());
        auto* model = snapshot.create(engine->rootContext());
        if (!model) qFatal("Cannot create explicit component snapshot: %s", qPrintable(snapshot.errorString()));
        model->setParent(engine);
        engine->rootContext()->setContextProperty(QStringLiteral("veyra"), model);
        qmlRegisterType(QUrl::fromLocalFile(QDir(QCoreApplication::applicationDirPath()).filePath(
            QStringLiteral("qml/Veyra/NrLayerEditor.qml"))), "VeyraTest", 1, 0, "NrLayerEditor");
        // ProPage is private to the production shell's directory, not exported
        // by Veyra/qmldir. Register it only here to test its real inline controls.
        qmlRegisterType(QUrl::fromLocalFile(QDir(QCoreApplication::applicationDirPath()).filePath(
            QStringLiteral("qml/Veyra/ProPage.qml"))), "VeyraTest", 1, 0, "ProPage");
        qmlRegisterType(QUrl::fromLocalFile(QDir(QCoreApplication::applicationDirPath()).filePath(
            QStringLiteral("qml/Veyra/HomePage.qml"))), "VeyraTest", 1, 0, "HomePage");
        qmlRegisterType(QUrl::fromLocalFile(QDir(QCoreApplication::applicationDirPath()).filePath(
            QStringLiteral("qml/Veyra/Ps5SourceDialog.qml"))), "VeyraTest", 1, 0, "Ps5SourceDialog");
        qmlRegisterType(QUrl::fromLocalFile(QDir(QCoreApplication::applicationDirPath()).filePath(
            QStringLiteral("qml/Veyra/ExportPage.qml"))), "VeyraTest", 1, 0, "ExportPage");
        qmlRegisterType(QUrl::fromLocalFile(QDir(QCoreApplication::applicationDirPath()).filePath(
            QStringLiteral("qml/Veyra/NvidiaLowLatencyEditor.qml"))), "VeyraTest", 1, 0, "NvidiaLowLatencyEditor");
        qmlRegisterType(QUrl::fromLocalFile(QDir(QCoreApplication::applicationDirPath()).filePath(
            QStringLiteral("qml/Veyra/TopDock.qml"))), "VeyraTest", 1, 0, "TopDock");
        qmlRegisterType(QUrl::fromLocalFile(QDir(QCoreApplication::applicationDirPath()).filePath(
            QStringLiteral("qml/Veyra/SrStageEditor.qml"))), "VeyraTest", 1, 0, "SrStageEditor");
    }
};

int main(int argc, char** argv) {
    const QString applicationDirectory = QFileInfo(QString::fromLocal8Bit(argv[0])).absolutePath();
    const QString sourceDirectory = QDir(applicationDirectory).filePath(QStringLiteral("qml-tests"));
    if (!QFileInfo::exists(QDir(sourceDirectory).filePath(QStringLiteral("tst_components.qml")))) {
        fprintf(stderr, "missing staged Qt Quick Test source directory: %s\n", qPrintable(sourceDirectory));
        return 2;
    }
    const QByteArray sourceDirectoryBytes = sourceDirectory.toLocal8Bit();
    Setup setup;
    return quick_test_main_with_setup(argc, argv, "veyra_qml_quick_tests", sourceDirectoryBytes.constData(), &setup);
}

#include "QuickSmokeTests.moc"
