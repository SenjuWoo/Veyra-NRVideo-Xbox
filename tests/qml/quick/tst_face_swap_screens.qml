import QtQuick
import QtTest
import Veyra

// Screenshots of the face swap rows in every status state, in the source
// language and three translations (long German and Russian lines included),
// at the narrowest inspector width. Only with VEYRA_FACE_SWAP_SCREENS set (the
// output folder); otherwise skipped.
Item {
    id: root
    width: 380; height: 1100
    readonly property real modelBytes: 741091411
    property var detection: ({quality: 1, maxFaces: 4, stability: 0.5, swapPack: "donor-a", swapTarget: "lucia"})
    Rectangle {
        id: frame
        width: 360
        height: editor.implicitHeight + 24
        color: Theme.card
        BeautyEditor {
            id: editor
            x: 12; y: 12; width: 336
            params: ({index: 4, layer: 0, present: true, enabled: true, restore: false, smooth: false, swap: true, swapStrength: 1,
                      swapMatch: 0.45, swapMaxPose: 0.6, swapShape: 1.15, onlyTarget: false, summary: ""})
            namePrefix: "s-swap"
            showDetection: false
            detection: root.detection
        }
    }

    TestCase {
        name: "FaceSwapScreens"
        when: windowShown
        function states() {
            const built = {ok: true, used: 3, total: 5, skipped: 2, topReason: ""}
            return [
                {tag: "models", input: {missingBytes: root.modelBytes, canBuild: false}},
                {tag: "downloading", input: {missingBytes: root.modelBytes, downloading: true, received: 296436564, total: root.modelBytes, canBuild: false}},
                {tag: "download-failed", input: {missingBytes: root.modelBytes, downloadError: "", canBuild: false}, error: true},
                {tag: "building", input: {building: true, buildDone: 1, buildTotal: 5, canBuild: false}},
                {tag: "built", input: {}, sentence: built},
                {tag: "build-failed", input: {buildFailed: true}, sentence: {ok: false, used: 0, total: 4, skipped: 4}, reasonKey: "small"},
                {tag: "no-face", input: {faceChosen: false}},
                {tag: "no-target", input: {targetChosen: false}},
                {tag: "no-faces", input: {graphState: 3, targetName: "Lucia"}},
                {tag: "searching", input: {graphState: 4, score: 0.31, targetName: "Lucia"}},
                {tag: "locked", input: {graphState: 5, score: 0.82, targetName: "Lucia"}},
                {tag: "locked-guard", input: {graphState: 5, score: 0.64, guardOff: true, targetName: "Lucia"}},
                {tag: "hidden", input: {graphState: 6, score: 0.7, targetName: "Lucia"}},
                {tag: "own-target", input: {graphState: 5, score: 0.77, matchApplies: true}},
            ]
        }
        property bool oldMotion: false
        function initTestCase() { oldMotion = Theme.reduced; Theme.reduced = true }   // final colours, no transitions
        function cleanupTestCase() { Theme.reduced = oldMotion; testLanguage.set("") }
        function test_screens() {
            if (!faceSwapScreenDirectory) skip("VEYRA_FACE_SWAP_SCREENS not set")
            const lines = []
            for (const language of ["", "en", "de", "ru"]) {
                verify(testLanguage.set(language), "language " + language)
                for (const s of states()) {
                    const input = Object.assign({}, s.input)
                    // Words the bridge itself translates (a reason, an error) come
                    // through qsTr here so they follow the language too.
                    if (s.sentence) {
                        const summary = Object.assign({}, s.sentence)
                        summary.topReason = s.reasonKey === "small" ? qsTranslate("QmlPlayerBridge", "人脸太小", "reason")
                                                                    : qsTranslate("QmlPlayerBridge", "没有找到人脸", "reason")
                        input.buildResult = faceSwapWording.buildSentence(summary)
                    }
                    if (s.error) input.downloadError = qsTranslate("QmlPlayerBridge", "磁盘可用空间不足，至少需要 %1 MB").arg(742)
                    veyra.faceSwapStatus = faceSwapWording.status(input)
                    wait(450)
                    const text = findChild(editor, "s-swap-swapStatus")
                    verify(text !== null)
                    // Nothing may run past the column: the sentence wraps inside it.
                    verify(text.width <= editor.width && text.contentWidth <= text.width + 1, s.tag + " fits")
                    const name = (language || "zh") + "-" + s.tag + ".png"
                    grabImage(frame).save(faceSwapScreenDirectory + "/" + name)
                    lines.push(name + "\t" + (language || "zh") + "\t" + veyra.faceSwapStatus.state + "\t" + text.text)
                }
            }
            testLanguage.set("")
            verify(testLanguage.writeText(faceSwapScreenDirectory + "/index.txt", lines.join("\n") + "\n"))
        }
    }
}
