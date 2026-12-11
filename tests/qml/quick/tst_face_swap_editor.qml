import QtQuick
import QtTest
import Veyra

// The targeted face swap's rows in the beauty editor: who is replaced, the face
// put on, the one status sentence (worded by the bridge's own FaceSwapStatus
// code from the snapshot's state and numbers), the model download row and the
// add-face / new-target flows against a stub builder.
Item {
    id: root
    width: 520; height: 1700
    readonly property var swapParams: ({index: 4, layer: 0, present: true, enabled: true, restore: false, smooth: false,
                                        swap: true, swapStrength: 1, swapMatch: 0.45, swapMaxPose: 0.6, swapShape: 1.15,
                                        onlyTarget: false, summary: ""})
    property var params: swapParams
    property var detection: ({quality: 1, maxFaces: 4, stability: 0.5, swapPack: "donor-a", swapTarget: "lucia"})
    property var edits: []
    BeautyEditor {
        id: editor
        x: 10; y: 10; width: 480
        params: root.params
        namePrefix: "t-swap"
        detection: root.detection
        onEdited: (key, amount) => { const next = root.edits.slice(); next.push({key: key, amount: amount}); root.edits = next }
    }
    readonly property real modelBytes: 741091411

    TestCase {
        name: "FaceSwapEditor"
        when: windowShown
        function init() {
            root.edits = []
            root.params = root.swapParams
            root.detection = {quality: 1, maxFaces: 4, stability: 0.5, swapPack: "donor-a", swapTarget: "lucia"}
            veyra.faceSwapCalls = []
            veyra.faceSwapPickResult = []
            veyra.faceSwapFolderResult = ""
            veyra.faceSwapBuildAccepts = true
            veyra.faceSwapPacks = [{id: "", label: "无"}, {id: "donor-a", label: "donor-a"}]
            veyra.faceSwapStatus = faceSwapWording.status({graphState: 4, targetName: "Lucia"})
            editor.clearPending()
        }
        function child(name) { const c = findChild(editor, "t-swap-" + name); verify(c !== null, name); return c }
        function calls(name) { return veyra.faceSwapCalls.filter(c => c.name === name) }
        function setStatus(input) { veyra.faceSwapStatus = faceSwapWording.status(input) }
        function statusText() { return child("swapStatus").text }
        function click(item) { mouseClick(item, item.width / 2, item.height / 2) }

        function test_swap_rows_follow_switch() {
            const rows = ["swapReplaceRow", "swapTarget", "swapNewTarget", "swapWithRow", "swapFace", "swapAddFace",
                          "swapStatusBlock", "swapStatus", "swapStrength", "swapMaxPose", "swapShape", "onlyTarget"]
            for (const name of rows) compare(child(name).visible, true, name)
            compare(child("swapNameRow").visible, false)
            root.params = Object.assign({}, root.swapParams, {swap: false})
            for (const name of rows) compare(child(name).visible, false, name)
            compare(child("swap").visible, true)
        }
        function test_old_rows_are_gone() {
            for (const name of ["swapPack", "swapPackName", "swapEnroll", "swapBuildTarget", "swapTargetPick", "swapSourcePick"])
                compare(findChild(editor, "t-swap-" + name), null, name)
        }
        function test_lists_and_selection() {
            const target = child("swapTarget")
            compare(target.options[1].id, "lucia")
            compare(target.value, "Lucia")
            compare(child("swapFace").value, "donor-a")
            target.picked("stage-actor")
            child("swapFace").picked("")
            compare(calls("setFaceSwapTarget")[0].args[0], "stage-actor")
            compare(calls("setFaceSwapPack")[0].args[0], "")
            root.detection = {swapPack: "", swapTarget: ""}
            compare(child("swapTarget").value, "无")
            compare(child("swapFace").value, "无")
        }
        function test_identity_slider_only_for_face_own_target() {
            setStatus({graphState: 5, score: 0.8, targetName: "Lucia", matchApplies: false})
            compare(child("swapMatch").visible, false)
            setStatus({graphState: 5, score: 0.8, matchApplies: true})
            compare(child("swapMatch").visible, true)
        }

        function test_status_sentences_data() {
            return [
                {tag: "noFace", input: {faceChosen: false}, text: "请选择要换上的脸", action: ""},
                {tag: "noFace-graph", input: {graphState: 1}, text: "请选择要换上的脸", action: ""},
                {tag: "noTarget", input: {targetChosen: false}, text: "请选择要替换的人", action: ""},
                {tag: "noTarget-graph", input: {graphState: 2}, text: "请选择要替换的人", action: ""},
                {tag: "noFaces", input: {graphState: 3, targetName: "Lucia"}, text: "画面中没有人脸", action: ""},
                {tag: "inactive", input: {graphActive: false, graphState: 5, score: 0.9, targetName: "Lucia"}, text: "画面中没有人脸", action: ""},
                {tag: "searching-score", input: {graphState: 4, score: 0.314, targetName: "Lucia"}, text: "正在寻找Lucia：最佳匹配 31%", action: ""},
                {tag: "searching", input: {graphState: 4, targetName: "Lucia"}, text: "正在寻找Lucia", action: ""},
                {tag: "locked", input: {graphState: 5, score: 0.82, targetName: "Lucia"}, text: "正在替换Lucia（匹配 82%）", action: ""},
                {tag: "locked-own-target", input: {graphState: 5, score: 0.82}, text: "正在替换目标（匹配 82%）", action: ""},
                {tag: "hidden", input: {graphState: 6, score: 0.7, targetName: "stage-actor"}, text: "已找到stage-actor，脸已转开", action: ""},
                {tag: "guard", input: {graphState: 5, score: 0.6, guardOff: true, targetName: "Lucia"},
                 text: "正在替换Lucia（匹配 60%） · 画面闪烁，正在重新确认", action: ""},
                {tag: "building", input: {building: true, buildDone: 1, buildTotal: 5, graphState: 5}, text: "正在准备人脸：第 2 张，共 5 张", action: "cancelBuild"},
                {tag: "building-target", input: {building: true, buildTarget: true, buildDone: 0, buildTotal: 3}, text: "正在准备目标：第 1 张，共 3 张", action: "cancelBuild"},
                {tag: "models", input: {missingBytes: root.modelBytes}, text: "换脸模型尚未安装（742 MB）", action: "download"},
                {tag: "downloading", input: {missingBytes: root.modelBytes, downloading: true, received: 120000000, total: root.modelBytes},
                 text: "正在下载换脸模型：120 / 742 MB", action: "cancelDownload"},
                {tag: "downloadFailed", input: {missingBytes: root.modelBytes, downloadError: "网络连接中断"}, text: "换脸模型下载失败：网络连接中断", action: "retry"},
            ]
        }
        function test_status_sentences(data) {
            setStatus(data.input)
            compare(veyra.faceSwapStatus.action, data.action)
            compare(statusText(), data.text)
            compare(child("swapStatus").visible, true)
            compare(child("swapStatusAction").visible, data.action.length > 0)
            const model = data.action === "download" || data.action === "cancelDownload" || data.action === "retry"
            compare(child("swapLicence").visible, model, "licence line")
            compare(child("swapProgress").visible, data.action === "cancelDownload" || data.action === "cancelBuild")
        }

        function test_download_row_states() {
            setStatus({missingBytes: root.modelBytes})
            const action = child("swapStatusAction")
            compare(action.text, "下载")
            click(action)
            compare(calls("downloadFaceSwapModels").length, 1)
            setStatus({missingBytes: root.modelBytes, downloading: true, received: 370545705, total: root.modelBytes})
            compare(action.text, "取消")
            fuzzyCompare(Number(veyra.faceSwapStatus.progress), 0.5, 0.001)
            const bar = child("swapProgress")
            tryVerify(() => bar.width > 100, 2000, "progress bar width")
            click(action)
            compare(calls("cancelFaceSwapModelDownload").length, 1)
            setStatus({missingBytes: root.modelBytes, downloadError: "磁盘可用空间不足，至少需要 742 MB"})
            compare(action.text, "重试")
            click(action)
            compare(calls("downloadFaceSwapModels").length, 2)
            // The licence line's link opens the guide.
            child("swapLicence").linkActivated("guide")
            compare(calls("openFaceSwapModelGuide").length, 1)
            // Installed: back to the engine's sentence, no download row.
            setStatus({graphState: 4, score: 0.2, targetName: "Lucia"})
            compare(child("swapStatusAction").visible, false)
            compare(child("swapLicence").visible, false)
            compare(child("swapProgress").visible, false)
        }

        function test_add_face_flow() {
            // A cancelled dialog changes nothing.
            click(child("swapAddFace"))
            compare(calls("pickFaceSwapPhotos").length, 1)
            compare(child("swapNameRow").visible, false)
            // Two photos: the name comes from the first file.
            veyra.faceSwapPickResult = ["file:///photos/My Face 01.jpg", "file:///photos/b.png"]
            click(child("swapAddFace"))
            compare(child("swapNameRow").visible, true)
            compare(child("swapName").text, "My-Face-01")
            click(child("swapBuild"))
            const build = calls("buildFaceSwapFace")
            compare(build.length, 1)
            compare(build[0].args[0], veyra.faceSwapPickResult)
            compare(build[0].args[1], "My-Face-01")
            compare(build[0].args[2], false, "never replaces")
            compare(child("swapNameRow").visible, false)
            // The bridge builds, selects the new face and words the result; the swap stays on.
            setStatus({building: true, buildDone: 1, buildTotal: 2})
            click(child("swapStatusAction"))
            compare(calls("cancelFaceSwapBuild").length, 1)
            veyra.faceSwapPacks = [{id: "", label: "无"}, {id: "donor-a", label: "donor-a"}, {id: "My-Face-01", label: "My-Face-01"}]
            root.detection = Object.assign({}, root.detection, {swapPack: "My-Face-01"})
            const sentence = faceSwapWording.buildSentence({ok: true, used: 1, total: 2, skipped: 1, topReason: "没有找到人脸"})
            compare(sentence, "人脸已就绪。2 张照片中用了 1 张（跳过 1 张：没有找到人脸）")
            setStatus({buildResult: sentence, graphState: 4, targetName: "Lucia"})
            compare(statusText(), sentence)
            compare(veyra.faceSwapStatus.state, "built")
            compare(child("swapFace").value, "My-Face-01")
            compare(root.edits.filter(e => e.key === "swap").length, 0)
            compare(child("swapStatus").visible, true)
        }
        function test_add_face_refused_keeps_name() {
            veyra.faceSwapBuildAccepts = false
            veyra.faceSwapPickResult = ["file:///photos/face.jpg"]
            click(child("swapAddFace"))
            click(child("swapBuild"))
            compare(calls("buildFaceSwapFace").length, 1)
            compare(child("swapNameRow").visible, true, "a refused build keeps the name row")
            click(child("swapNameCancel"))
            compare(child("swapNameRow").visible, false)
        }
        function test_build_sentences() {
            compare(faceSwapWording.buildSentence({ok: false, used: 0, total: 4, skipped: 4, topReason: "人脸太小"}),
                    "无法准备人脸：人脸太小。请换用更清晰、正面、人脸更大的照片")
            compare(faceSwapWording.buildSentence({target: true, ok: false, used: 0, total: 2, skipped: 2}),
                    "无法准备目标：没有找到人脸。请换用更清晰、正面、人脸更大的照片")
            compare(faceSwapWording.buildSentence({target: true, ok: true, used: 200, total: 256, capped: 256}),
                    "目标已就绪。256 张照片中用了 200 张（只用了前 256 张照片）")
            compare(faceSwapWording.buildSentence({cancelled: true}), "已取消准备")
            compare(faceSwapWording.buildSentence({ok: false, error: "换脸模型尚未安装"}), "无法准备人脸：换脸模型尚未安装")
            setStatus({buildResult: "无法准备人脸：人脸太小。请换用更清晰、正面、人脸更大的照片", buildFailed: true})
            compare(veyra.faceSwapStatus.state, "buildFailed")
        }
        function test_new_target_flow() {
            const button = child("swapNewTarget")
            click(button)
            const menu = findChild(editor, "t-swap-swapNewTargetMenu")
            verify(menu !== null, "menu")
            tryCompare(menu, "opened", true)
            menu.close()
            tryCompare(menu, "visible", false)
            // A folder: its name becomes the target's.
            veyra.faceSwapFolderResult = "/photos/Stage Actor"
            menu.picked(1, menu.items[1])
            compare(calls("pickFaceSwapFolder").length, 1)
            compare(child("swapName").text, "Stage-Actor")
            click(child("swapBuild"))
            const build = calls("buildFaceSwapTarget")
            compare(build.length, 1)
            compare(build[0].args[0], ["/photos/Stage Actor"])
            compare(build[0].args[1], "Stage-Actor")
            compare(build[0].args[2], false)
            // Photos: the first file's name.
            veyra.faceSwapPickResult = ["file:///photos/actor_front.jpg"]
            menu.picked(0, menu.items[0])
            compare(child("swapName").text, "actor_front")
        }
        function test_builder_needs_models() {
            setStatus({missingBytes: root.modelBytes, canBuild: false})
            compare(child("swapAddFace").enabled, false)
            compare(child("swapNewTarget").enabled, false)
            setStatus({graphState: 4})
            compare(child("swapAddFace").enabled, true)
        }
    }
}
