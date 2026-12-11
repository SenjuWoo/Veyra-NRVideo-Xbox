// One beauty node's parameters, shared by the list page's 美颜 layers and the
// node page's beauty node, so both edit the same values through the same bridge
// calls (as AntiAliasEditor does for anti-aliasing). Two independent sub-functions:
// 人脸原画保护 blends the frame's original back in inside the faces, 磨皮 smooths
// skin while keeping eyes, lashes and lips. The face detection is the chain's,
// shared by every beauty node.
import QtQuick
import QtQuick.Controls.Basic as Basic
import QtQuick.Layouts

ColumnLayout {
    id: editor
    // veyra.beautyLayers[i] (list) or veyra.beautyParamsAt(index) (node).
    required property var params
    // veyra.beautyDetection and veyra.beautyStatus. The list page draws them once
    // for the whole group (its layers set showDetection false and one editor sets
    // detectionOnly); the node editor shows them in every node.
    property var detection: ({quality: 1, maxFaces: 4, stability: 0.5})
    property string status: ""
    property bool showDetection: true
    property bool detectionOnly: false
    property string namePrefix: "beauty"
    signal edited(string key, double amount)
    signal presetPicked(string preset)
    signal detectionEdited(string key, double amount)
    spacing: 6
    readonly property bool restoreOn: params.restore === true
    readonly property bool smoothOn: params.smooth === true
    readonly property bool swapOn: params.swap === true
    readonly property var presets: [
        {id: "natural", label: qsTr("自然磨皮")}, {id: "light", label: qsTr("轻度磨皮")},
        {id: "restore", label: qsTr("人脸原画保护")}, {id: "restoreNatural", label: qsTr("原画保护 + 自然磨皮")}
    ]
    // The swap's lists and status line (bridge faceSwapStatus: {state, text,
    // action, progress, licence, matchApplies, canBuild}).
    readonly property var swapTargets: veyra.faceSwapTargets ?? []
    readonly property var swapFaces: veyra.faceSwapPacks ?? []
    readonly property var swapStatus: veyra.faceSwapStatus ?? ({})
    // A new face or target waiting for its name: "face" / "target" and the photos.
    property string pendingKind: ""
    property var pendingPhotos: []
    property string pendingName: ""

    function optionLabel(options, id) {
        const key = id ?? ""
        for (const o of options)
            if (o.id === key) return o.label
        return key.length > 0 ? key : qsTr("无")
    }
    function offerName(kind, photos) {
        if (!photos || photos.length === 0) return
        pendingKind = kind
        pendingPhotos = photos
        pendingName = veyra.suggestFaceSwapName(photos, kind === "target")
    }
    function pickFacePhotos() {
        offerName("face", veyra.pickFaceSwapPhotos(qsTr("选择要换上的脸的照片")))
    }
    function pickTargetPhotos(folder) {
        if (folder) {
            const dir = veyra.pickFaceSwapFolder(qsTr("选择目标人物的照片文件夹"))
            if (dir) offerName("target", [dir])
        } else {
            offerName("target", veyra.pickFaceSwapPhotos(qsTr("选择目标人物的照片")))
        }
    }
    function clearPending() {
        pendingKind = ""
        pendingPhotos = []
        pendingName = ""
    }
    function startBuild() {
        const started = pendingKind === "target" ? veyra.buildFaceSwapTarget(pendingPhotos, pendingName)
                                                 : veyra.buildFaceSwapFace(pendingPhotos, pendingName)
        if (started) clearPending()
    }

    // A 0..1 value shown and typed as a percentage.
    component PercentRow: VRow {
        id: row
        required property string key
        property real from: 0
        property real to: 1
        property real defaultValue: 0
        property real step: 0.01
        value: Math.round(Number(editor.params[key] ?? defaultValue) * 100) + "%"
        VSlider {
            objectName: editor.namePrefix + "-" + row.key
            implicitWidth: 110
            valueFromModel: true
            resettable: true; defaultValue: row.defaultValue
            from: row.from; to: row.to; inputScale: 100
            value: editor.params[row.key] ?? row.defaultValue
            onMoved: value => editor.edited(row.key, Math.round(value / row.step) * row.step)
        }
    }

    // Every layer row sits in this column, so the shared panel hides them at once.
    ColumnLayout {
        Layout.fillWidth: true
        visible: !editor.detectionOnly
        spacing: 6
        Text {
            Layout.fillWidth: true
            text: qsTr("人脸原画保护：按人脸轮廓混回本帧原画（没有经过任何效果）。磨皮：柔化皮肤，眼睛、眉毛和嘴唇不参与。两项可分别开关。")
            color: Theme.t3; font.family: Theme.fontUi; font.pixelSize: 11; wrapMode: Text.WordWrap
        }
        VRow {
            label: qsTr("预设")
            hint: qsTr("一键设定开关和数值，肤色范围与人脸识别保持不变")
            VSelect {
                objectName: editor.namePrefix + "-preset"
                title: qsTr("美颜预设")
                options: editor.presets
                value: qsTr("选择…")
                onPicked: id => editor.presetPicked(id)
            }
        }

        // --- 人脸原画保护 ------------------------------------------------
        VRow {
            label: qsTr("人脸原画保护")
            hint: qsTr("例如调色或增强后脸色不自然时，让人脸回到原画")
            VSwitch {
                objectName: editor.namePrefix + "-restore"
                checked: editor.restoreOn
                onToggled: checked => editor.edited("restore", checked ? 1 : 0)
            }
        }
        PercentRow {
            key: "restoreStrength"; label: qsTr("保护强度"); defaultValue: 1
            visible: editor.restoreOn
        }
        VRow {
            label: qsTr("保护范围")
            hint: qsTr("仅皮肤：头发和背景保留效果")
            visible: editor.restoreOn
            VSeg {
                objectName: editor.namePrefix + "-restoreScope"
                options: [{id: "0", label: qsTr("整张脸")}, {id: "1", label: qsTr("仅皮肤")}]
                current: String(editor.params.restoreScope ?? 0)
                onPicked: id => editor.edited("restoreScope", Number(id))
            }
        }
        PercentRow {
            key: "regionExpand"; label: qsTr("区域扩展"); from: -0.10; to: 0.30; defaultValue: 0.05
            hint: qsTr("相对人脸大小；负值向内收")
            visible: editor.restoreOn
        }
        PercentRow {
            key: "feather"; label: qsTr("边缘羽化"); from: 0; to: 0.20; defaultValue: 0.08
            visible: editor.restoreOn
        }

        // --- 磨皮 --------------------------------------------------------
        VRow {
            label: qsTr("磨皮")
            hint: qsTr("在原画保护之后执行")
            VSwitch {
                objectName: editor.namePrefix + "-smooth"
                checked: editor.smoothOn
                onToggled: checked => editor.edited("smooth", checked ? 1 : 0)
            }
        }
        PercentRow { key: "strength"; label: qsTr("整体强度"); defaultValue: 1; visible: editor.smoothOn }
        PercentRow { key: "smoothAmount"; label: qsTr("磨皮程度"); defaultValue: 0.5; visible: editor.smoothOn }
        VRow {
            label: qsTr("磨皮半径")
            hint: qsTr("1080p 像素，随画面尺寸缩放；越大越柔")
            visible: editor.smoothOn
            value: Number(editor.params.radius ?? 4).toFixed(1)
            VSlider {
                objectName: editor.namePrefix + "-radius"
                implicitWidth: 110
                valueFromModel: true
                resettable: true; defaultValue: 4
                from: 0; to: 12
                value: editor.params.radius ?? 4
                onMoved: value => editor.edited("radius", Math.round(value * 2) / 2)
            }
        }
        PercentRow {
            key: "detail"; label: qsTr("细节保护"); defaultValue: 0.65; visible: editor.smoothOn
            hint: qsTr("越高越保留五官和发丝")
        }
        PercentRow {
            key: "texture"; label: qsTr("纹理保留"); defaultValue: 0.3; visible: editor.smoothOn
            hint: qsTr("把一部分皮肤纹理留回来，避免塑料感")
        }
        PercentRow { key: "brighten"; label: qsTr("肤色提亮"); defaultValue: 0; visible: editor.smoothOn }
        VRow {
            label: qsTr("磨皮范围")
            hint: qsTr("全部肤色：不依赖人脸识别，画面中所有肤色区域都会处理")
            visible: editor.smoothOn
            VSeg {
                objectName: editor.namePrefix + "-scope"
                options: [{id: "0", label: qsTr("仅人脸")}, {id: "1", label: qsTr("全部肤色")}]
                current: String(editor.params.scope ?? 0)
                onPicked: id => editor.edited("scope", Number(id))
            }
        }
        // --- 定点换脸 ------------------------------------------------------
        VRow {
            label: qsTr("目标换脸")
            hint: qsTr("只替换选定的目标人物，画面中的其他人保持不变")
            VSwitch {
                objectName: editor.namePrefix + "-swap"
                checked: editor.swapOn
                onToggled: checked => editor.edited("swap", checked ? 1 : 0)
            }
        }
        // 1. Who is replaced: the built-in targets first, then the user's.
        VRow {
            objectName: editor.namePrefix + "-swapReplaceRow"
            label: qsTr("替换")
            hint: qsTr("画面中要被替换的人")
            visible: editor.swapOn
            VSelect {
                objectName: editor.namePrefix + "-swapTarget"
                title: qsTr("要替换的人")
                options: editor.swapTargets
                value: editor.optionLabel(editor.swapTargets, editor.detection.swapTarget)
                onPicked: id => veyra.setFaceSwapTarget(id)
            }
        }
        RowLayout {
            Layout.fillWidth: true
            visible: editor.swapOn
            Item { Layout.fillWidth: true }
            VButton {
                id: newTargetButton
                objectName: editor.namePrefix + "-swapNewTarget"
                text: qsTr("用照片新建目标…")
                ghost: true
                enabled: editor.swapStatus.canBuild === true
                onClicked: newTargetMenu.open()
            }
        }
        VMenu {
            id: newTargetMenu
            objectName: editor.namePrefix + "-swapNewTargetMenu"
            anchorItem: newTargetButton
            placement: "down"
            title: qsTr("用照片新建目标")
            items: [{label: qsTr("选择照片…")}, {label: qsTr("选择文件夹…")}]
            onPicked: index => editor.pickTargetPhotos(index === 1)
        }
        // 2. The face put on.
        VRow {
            objectName: editor.namePrefix + "-swapWithRow"
            label: qsTr("换成")
            hint: qsTr("换上去的脸")
            visible: editor.swapOn
            VSelect {
                objectName: editor.namePrefix + "-swapFace"
                title: qsTr("换上去的脸")
                options: editor.swapFaces
                value: editor.optionLabel(editor.swapFaces, editor.detection.swapPack)
                onPicked: id => veyra.setFaceSwapPack(id)
            }
        }
        RowLayout {
            Layout.fillWidth: true
            visible: editor.swapOn
            Item { Layout.fillWidth: true }
            VButton {
                objectName: editor.namePrefix + "-swapAddFace"
                text: qsTr("从照片添加人脸…")
                primary: true
                enabled: editor.swapStatus.canBuild === true
                onClicked: editor.pickFacePhotos()
            }
        }
        // The new face's or target's name, prefilled from the photos.
        ColumnLayout {
            objectName: editor.namePrefix + "-swapNameRow"
            Layout.fillWidth: true
            visible: editor.swapOn && editor.pendingKind.length > 0
            spacing: 4
            Text {
                Layout.fillWidth: true
                text: editor.pendingKind === "target" ? qsTr("新目标的名称（字母、数字、- 和 _）") : qsTr("新人脸的名称（字母、数字、- 和 _）")
                color: Theme.t2; font.family: Theme.fontUi; font.pixelSize: 11; wrapMode: Text.WordWrap
            }
            RowLayout {
                Layout.fillWidth: true
                spacing: 8
                Basic.TextField {
                    id: swapNameField
                    objectName: editor.namePrefix + "-swapName"
                    Layout.fillWidth: true
                    Layout.minimumWidth: 80
                    text: editor.pendingName
                    onTextEdited: editor.pendingName = text
                    validator: RegularExpressionValidator { regularExpression: /[A-Za-z0-9_-]{0,64}/ }
                    color: Theme.t1
                    font.family: Theme.fontUi; font.pixelSize: 12
                    background: Rectangle { color: Theme.tint(0.05); radius: 8; border.color: Theme.stroke }
                }
                VButton {
                    objectName: editor.namePrefix + "-swapBuild"
                    text: qsTr("开始准备")
                    primary: true
                    enabled: editor.pendingName.length > 0 && editor.swapStatus.canBuild === true
                    onClicked: editor.startBuild()
                }
                VButton {
                    objectName: editor.namePrefix + "-swapNameCancel"
                    text: qsTr("取消")
                    ghost: true
                    onClicked: editor.clearPending()
                }
            }
        }
        // 3. One sentence: what the swap is doing, with the action that fixes it.
        ColumnLayout {
            objectName: editor.namePrefix + "-swapStatusBlock"
            Layout.fillWidth: true
            visible: editor.swapOn
            spacing: 4
            RowLayout {
                Layout.fillWidth: true
                spacing: 8
                Text {
                    objectName: editor.namePrefix + "-swapStatus"
                    Layout.fillWidth: true
                    text: editor.swapStatus.text ?? ""
                    color: editor.swapStatus.state === "downloadFailed" || editor.swapStatus.state === "buildFailed" ? Theme.err
                         : editor.swapStatus.state === "locked" ? Theme.t1 : Theme.t2
                    font.family: Theme.fontUi; font.pixelSize: 12; wrapMode: Text.WordWrap
                }
                VButton {
                    objectName: editor.namePrefix + "-swapStatusAction"
                    visible: (editor.swapStatus.action ?? "").length > 0
                    primary: editor.swapStatus.action === "download" || editor.swapStatus.action === "retry"
                    ghost: !primary
                    text: editor.swapStatus.action === "download" ? qsTr("下载")
                        : editor.swapStatus.action === "retry" ? qsTr("重试") : qsTr("取消")
                    onClicked: {
                        const action = editor.swapStatus.action
                        if (action === "download" || action === "retry") veyra.downloadFaceSwapModels()
                        else if (action === "cancelDownload") veyra.cancelFaceSwapModelDownload()
                        else if (action === "cancelBuild") veyra.cancelFaceSwapBuild()
                    }
                }
            }
            Rectangle {
                objectName: editor.namePrefix + "-swapProgress"
                Layout.fillWidth: true
                visible: Number(editor.swapStatus.progress ?? -1) >= 0
                implicitHeight: 4
                radius: 2
                color: Theme.tint(0.08)
                Rectangle {
                    width: parent.width * Math.max(0, Math.min(1, Number(editor.swapStatus.progress ?? 0)))
                    height: parent.height
                    radius: 2
                    color: Theme.accent
                }
            }
            Text {
                objectName: editor.namePrefix + "-swapLicence"
                Layout.fillWidth: true
                visible: editor.swapStatus.licence === true
                textFormat: Text.StyledText
                text: qsTr("模型由各自的发布者按其研究 / 非商业许可提供。") + " <a href=\"guide\">" + qsTr("详情") + "</a>"
                linkColor: Theme.accent
                color: Theme.t3; font.family: Theme.fontUi; font.pixelSize: 11; wrapMode: Text.WordWrap
                onLinkActivated: veyra.openFaceSwapModelGuide()
                HoverHandler { cursorShape: parent.hoveredLink.length > 0 ? Qt.PointingHandCursor : Qt.ArrowCursor }
            }
        }
        // 4. Sliders.
        PercentRow { key: "swapStrength"; label: qsTr("换脸强度"); defaultValue: 1; visible: editor.swapOn }
        PercentRow {
            // Acts only when the target reference is the face's own data (older
            // faces without a target profile): a target profile is calibrated.
            key: "swapMatch"; label: qsTr("身份匹配"); from: 0.05; to: 0.95; defaultValue: 0.45
            visible: editor.swapOn && editor.swapStatus.matchApplies === true
            hint: qsTr("与目标的相似度低于它不换脸；误锁时调高")
        }
        PercentRow {
            key: "swapMaxPose"; label: qsTr("姿态容忍"); from: 0.05; to: 1.5; defaultValue: 0.6; visible: editor.swapOn
            hint: qsTr("脸转到多大角度开始淡出换脸")
        }
        PercentRow {
            key: "swapShape"; label: qsTr("头型"); from: 0; to: 2; defaultValue: 1.15; visible: editor.swapOn
            hint: qsTr("把替换脸的下颌、下巴和脸颊轮廓套到角色脸上（需要人脸解析模型）；0 关闭，100% 为实测轮廓，脸型变形太重时调低")
        }
        VRow {
            label: qsTr("仅处理目标脸")
            hint: qsTr("原画保护和磨皮只作用于锁定的目标脸")
            visible: editor.swapOn
            VSwitch {
                objectName: editor.namePrefix + "-onlyTarget"
                checked: editor.params.onlyTarget === true
                onToggled: checked => editor.edited("onlyTarget", checked ? 1 : 0)
            }
        }
        VSubGroup {
            objectName: editor.namePrefix + "-skin-group"
            Layout.fillWidth: true
            visible: editor.restoreOn || editor.smoothOn
            label: qsTr("肤色范围 · 高级"); count: 7
            PercentRow { key: "hueCenter"; label: qsTr("色相中心"); defaultValue: 0.08 }
            PercentRow { key: "hueRange"; label: qsTr("色相范围"); from: 0.01; to: 0.5; defaultValue: 0.10 }
            PercentRow { key: "satMin"; label: qsTr("饱和度下限"); defaultValue: 0.08; hint: qsTr("须低于上限") }
            PercentRow { key: "satMax"; label: qsTr("饱和度上限"); defaultValue: 0.80 }
            PercentRow { key: "lumaMin"; label: qsTr("亮度下限"); defaultValue: 0.04; hint: qsTr("夜景或暗部的脸调低") }
            PercentRow { key: "lumaMax"; label: qsTr("亮度上限"); defaultValue: 0.95 }
            PercentRow { key: "softness"; label: qsTr("边界柔和"); defaultValue: 0.35 }
        }
        PercentRow {
            key: "minConfidence"; label: qsTr("人脸置信度"); from: 0.3; to: 0.95; defaultValue: 0.6
            hint: qsTr("低于它的人脸不算；误识别时调高")
            visible: editor.restoreOn || editor.smoothOn
        }
        VRow {
            label: qsTr("显示遮罩")
            hint: qsTr("蓝色为原画保护区域，品红为磨皮区域；导出时自动关闭")
            visible: editor.restoreOn || editor.smoothOn
            VSwitch {
                objectName: editor.namePrefix + "-showMask"
                checked: editor.params.showMask === true
                onToggled: checked => editor.edited("showMask", checked ? 1 : 0)
            }
        }
    }

    // --- 人脸识别（全部美颜节点共用） -----------------------------------------
    VSubGroup {
        objectName: editor.namePrefix + "-detection-group"
        Layout.fillWidth: true
        visible: editor.showDetection
        expanded: editor.detectionOnly
        label: qsTr("人脸识别 · 全部美颜节点共用"); count: 4
        VRow {
            label: qsTr("识别档位")
            hint: editor.detection.quality === 0 ? qsTr("每帧识别 · 320 像素，最省；远处的小脸可能识别不到")
                : editor.detection.quality === 2 ? qsTr("每帧识别 · 640 像素，小脸也能识别")
                : qsTr("每帧识别 · 512 像素")
            VSeg {
                objectName: editor.namePrefix + "-quality"
                options: [{id: "0", label: qsTr("性能")}, {id: "1", label: qsTr("均衡")}, {id: "2", label: qsTr("精细")}]
                current: String(editor.detection.quality ?? 1)
                onPicked: id => editor.detectionEdited("quality", Number(id))
            }
        }
        VRow {
            label: qsTr("最多人脸")
            value: String(editor.detection.maxFaces ?? 4)
            VSlider {
                objectName: editor.namePrefix + "-maxFaces"
                implicitWidth: 110
                valueFromModel: true
                resettable: true; defaultValue: 4
                from: 1; to: 8; inputDecimals: 0
                value: editor.detection.maxFaces ?? 4
                onMoved: value => editor.detectionEdited("maxFaces", Math.round(value))
            }
        }
        VRow {
            label: qsTr("跟踪平滑")
            hint: qsTr("越高静止时越稳；人物移动时都会紧跟")
            value: Math.round(Number(editor.detection.stability ?? 0.5) * 100) + "%"
            VSlider {
                objectName: editor.namePrefix + "-stability"
                implicitWidth: 110
                valueFromModel: true
                resettable: true; defaultValue: 0.5
                from: 0; to: 1; inputScale: 100
                value: editor.detection.stability ?? 0.5
                onMoved: value => editor.detectionEdited("stability", Math.round(value * 100) / 100)
            }
        }
    }
    Text {
        objectName: editor.namePrefix + "-status"
        Layout.fillWidth: true
        visible: editor.showDetection && editor.status.length > 0
        text: editor.status
        color: Theme.t2; font.family: Theme.fontUi; font.pixelSize: 11; wrapMode: Text.WordWrap
    }
}
