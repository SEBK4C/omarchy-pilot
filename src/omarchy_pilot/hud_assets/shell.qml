import QtQuick
import Quickshell
import Quickshell.Io
import Quickshell.Wayland

// Full-screen CLICK-THROUGH live annotation & click-ripple overlay for Omarchy Pilot.
// All persistent UI (host badge, connected agents, Pause/Resume, and redacted screenshot
// history) now lives in the native Omarchy top-bar widget (`k4c.omarchy-pilot`), so this
// overlay stays completely invisible and zero-footprint until highlight boxes or a 420 ms
// click ripple are actively drawn.
ShellRoot {
    id: root

    property string statePath: Quickshell.env("HOME") + "/.local/state/omarchy-pilot-hud/state.json"
    property string cmdPath: Quickshell.env("HOME") + "/.local/state/omarchy-pilot-hud/cmd.json"
    // Packaged installs set OMARCHY_PILOT_HUD_CMD=/usr/bin/omarchy-pilot-hud-cmd in the unit.
    property string hudCmd: Quickshell.env("OMARCHY_PILOT_HUD_CMD")
        ? Quickshell.env("OMARCHY_PILOT_HUD_CMD")
        : (Quickshell.env("HOME") + "/.local/bin/omarchy-pilot-hud-cmd")

    property string lastStateRaw: ""
    property string lastCmdTs: ""
    property string lastRippleTs: ""
    property real rippleX: 0
    property real rippleY: 0
    property string rippleColor: "#3B82F6"
    property bool rippleActive: false
    property real overlayOpacity: 1.0
    property int reloadTick: 0
    property var hudState: ({
        spotlight: false,
        overlays: [],
        expires_at_ms: 0
    })

    readonly property bool hasOverlays: ((hudState && hudState.overlays) ? hudState.overlays.length : 0) > 0

    function parseState(rawText) {
        if (!rawText || rawText.trim().length === 0) return
        if (rawText === root.lastStateRaw) return
        root.lastStateRaw = rawText
        try {
            var parsed = JSON.parse(rawText)
            root.hudState = parsed
            if (parsed.ripple && parsed.ripple.ts && String(parsed.ripple.ts) !== root.lastRippleTs) {
                var isInitRipple = (root.lastRippleTs === "")
                root.lastRippleTs = String(parsed.ripple.ts)
                if (!isInitRipple) {
                    root.rippleX = Number(parsed.ripple.x || 0)
                    root.rippleY = Number(parsed.ripple.y || 0)
                    root.rippleColor = String(parsed.ripple.color || "#3B82F6")
                    root.rippleActive = true
                    rippleAnim.restart()
                }
            }
            if (parsed.overlays && parsed.overlays.length > 0) {
                root.overlayOpacity = 1.0
            }
            root.reloadTick += 1
            scrimCanvas.requestPaint()
            leaderCanvas.requestPaint()
        } catch (e) {
            // Ignore partial writes
        }
    }

    FileView {
        id: stateFile
        path: root.statePath
        watchChanges: true
        printErrors: false
        onFileChanged: reload()
        onLoaded: root.parseState(text())
    }

    FileView {
        id: cmdFile
        path: root.cmdPath
        watchChanges: true
        printErrors: false
        onFileChanged: reload()
        onLoaded: {
            var raw = text().trim()
            if (!raw) return
            try {
                var c = JSON.parse(raw)
                var ts = String(c.ts || "")
                if (ts.length > 0 && ts !== root.lastCmdTs) {
                    var isFirstLoad = (root.lastCmdTs === "")
                    root.lastCmdTs = ts
                    if (!isFirstLoad && c.action === "clear") {
                        root.clearOverlaysLocal()
                    }
                }
            } catch (e) {}
        }
    }

    Process {
        id: clearProc
        command: [root.hudCmd, "clear"]
    }

    function clearOverlaysLocal() {
        root.lastStateRaw = ""
        root.hudState = Object.assign({}, root.hudState, { overlays: [], spotlight: false, expires_at_ms: 0 })
        scrimCanvas.requestPaint()
        leaderCanvas.requestPaint()
    }

    function clearOverlaysNow() {
        clearOverlaysLocal()
        if (!clearProc.running) clearProc.running = true
    }

    Timer {
        interval: root.hasOverlays ? 250 : 500
        running: true
        repeat: true
        onTriggered: {
            stateFile.reload()
            cmdFile.reload()
            var exp = Number((root.hudState && root.hudState.expires_at_ms) ? root.hudState.expires_at_ms : 0)
            if (exp > 0 && root.hasOverlays) {
                var remMs = exp - Date.now()
                if (remMs <= 0) {
                    root.clearOverlaysNow()
                } else {
                    root.overlayOpacity = remMs < 600 ? Math.max(0.0, remMs / 600.0) : 1.0
                }
            } else {
                root.overlayOpacity = 1.0
            }
        }
    }

    // =========================================================================
    // Full-screen CLICK-THROUGH Live Annotation & Click-Ripple Overlay
    //   1. Spotlight scrim with crisp rounded cutouts around highlighted boxes
    //   2. Smooth cubic Bezier leader lines with dark contrast halo + anchor dots
    //   3. Double-halo highlight frames + unified opaque non-overlapping cards
    //   4. 2.5x magnifier loupe + 420ms click ripple trail
    // =========================================================================
    PanelWindow {
        id: overlayWin
        visible: ((root.hudState.overlays || []).length > 0) || root.rippleActive
        anchors { top: true; left: true; bottom: true; right: true }
        color: "transparent"
        exclusionMode: ExclusionMode.Ignore
        WlrLayershell.namespace: "omarchy-pilot-overlay"
        WlrLayershell.layer: WlrLayer.Overlay
        WlrLayershell.keyboardFocus: WlrKeyboardFocus.None
        mask: Region {}   // Completely click-through!

        Item {
            anchors.fill: parent
            opacity: root.overlayOpacity
            Behavior on opacity { NumberAnimation { duration: 180 } }

            // 1. CleanShot-style Spotlight Scrim with rounded cutouts
            Canvas {
                id: scrimCanvas
                anchors.fill: parent
                visible: !!root.hudState.spotlight && (root.hudState.overlays || []).length > 0

                function roundRectPath(ctx, x, y, w, h, r) {
                    var rr = Math.min(r, w / 2, h / 2)
                    ctx.beginPath()
                    ctx.moveTo(x + rr, y)
                    ctx.arcTo(x + w, y, x + w, y + h, rr)
                    ctx.arcTo(x + w, y + h, x, y + h, rr)
                    ctx.arcTo(x, y + h, x, y, rr)
                    ctx.arcTo(x, y, x + w, y, rr)
                    ctx.closePath()
                }

                onPaint: {
                    var ctx = getContext("2d")
                    ctx.clearRect(0, 0, width, height)
                    var ovs = root.hudState.overlays || []
                    if (!root.hudState.spotlight || ovs.length === 0) return

                    ctx.globalCompositeOperation = "source-over"
                    ctx.fillStyle = "rgba(6, 9, 16, 0.34)"
                    ctx.fillRect(0, 0, width, height)

                    ctx.globalCompositeOperation = "destination-out"
                    ctx.fillStyle = "#000000"
                    for (var i = 0; i < ovs.length; i++) {
                        var o = ovs[i]
                        var bx = Number(o.x0 || 0) - 4
                        var by = Number(o.y0 || 0) - 4
                        var bw = Math.max(28, Number(o.x1 || 0) - Number(o.x0 || 0)) + 8
                        var bh = Math.max(28, Number(o.y1 || 0) - Number(o.y0 || 0)) + 8
                        roundRectPath(ctx, bx, by, bw, bh, 10)
                        ctx.fill()
                    }
                    ctx.globalCompositeOperation = "source-over"
                }
            }

            // 2. Smooth Cubic Bezier Leader Lines
            Canvas {
                id: leaderCanvas
                anchors.fill: parent

                onPaint: {
                    var ctx = getContext("2d")
                    ctx.clearRect(0, 0, width, height)
                    var ovs = root.hudState.overlays || []
                    for (var i = 0; i < ovs.length; i++) {
                        var o = ovs[i]
                        if (o.anchor_x === undefined || o.port_x === undefined) continue
                        var ax = Number(o.anchor_x)
                        var ay = Number(o.anchor_y)
                        var px = Number(o.port_x)
                        var py = Number(o.port_y)
                        var side = String(o.side || "left")
                        var accent = String(o.color || "#3B82F6")

                        var dx = px - ax
                        var dy = py - ay
                        var c1x, c1y, c2x, c2y
                        if (side === "left" || side === "right") {
                            var bend = Math.max(28, Math.abs(dx) * 0.48)
                            var dir = dx >= 0 ? 1 : -1
                            c1x = ax + dir * bend
                            c1y = ay
                            c2x = px - dir * bend
                            c2y = py
                        } else {
                            var bendY = Math.max(28, Math.abs(dy) * 0.48)
                            var dirY = dy >= 0 ? 1 : -1
                            c1x = ax
                            c1y = ay + dirY * bendY
                            c2x = px
                            c2y = py - dirY * bendY
                        }

                        ctx.beginPath()
                        ctx.moveTo(ax, ay)
                        ctx.bezierCurveTo(c1x, c1y, c2x, c2y, px, py)
                        ctx.strokeStyle = "rgba(6, 9, 16, 0.78)"
                        ctx.lineWidth = 5.5
                        ctx.lineCap = "round"
                        ctx.stroke()

                        ctx.beginPath()
                        ctx.moveTo(ax, ay)
                        ctx.bezierCurveTo(c1x, c1y, c2x, c2y, px, py)
                        ctx.strokeStyle = accent
                        ctx.lineWidth = 2.4
                        ctx.lineCap = "round"
                        ctx.stroke()

                        ctx.beginPath()
                        ctx.arc(ax, ay, 5.5, 0, Math.PI * 2)
                        ctx.fillStyle = "rgba(6, 9, 16, 0.85)"
                        ctx.fill()
                        ctx.beginPath()
                        ctx.arc(ax, ay, 4.0, 0, Math.PI * 2)
                        ctx.fillStyle = accent
                        ctx.fill()
                        ctx.beginPath()
                        ctx.arc(ax, ay, 1.8, 0, Math.PI * 2)
                        ctx.fillStyle = "#ffffff"
                        ctx.fill()

                        ctx.beginPath()
                        ctx.arc(px, py, 3.2, 0, Math.PI * 2)
                        ctx.fillStyle = accent
                        ctx.fill()
                    }
                }
            }

            // 3. Highlight Target Boxes + Sequence Pin Badges
            Repeater {
                model: root.hudState.overlays || []

                Item {
                    id: boxItem
                    required property var modelData
                    readonly property real bx: Number(modelData.x0 || 0)
                    readonly property real by: Number(modelData.y0 || 0)
                    readonly property real bw: Math.max(24, Number(modelData.x1 || 0) - bx)
                    readonly property real bh: Math.max(24, Number(modelData.y1 || 0) - by)
                    readonly property string accent: modelData.color || "#3B82F6"
                    readonly property int seqIdx: Number(modelData.index || 0)

                    Rectangle {
                        x: boxItem.bx - 2
                        y: boxItem.by - 2
                        width: boxItem.bw + 4
                        height: boxItem.bh + 4
                        radius: 10
                        color: "transparent"
                        border.color: boxItem.modelData.box_is_dark ? "#80e6f0ff" : "#b3060910"
                        border.width: 2
                    }

                    Rectangle {
                        x: boxItem.bx
                        y: boxItem.by
                        width: boxItem.bw
                        height: boxItem.bh
                        radius: 8
                        color: "transparent"
                        border.color: boxItem.accent
                        border.width: 2.5
                    }

                    Rectangle {
                        visible: (root.hudState.overlays || []).length > 1 && boxItem.seqIdx > 0
                        x: Math.max(8, boxItem.bx - 12)
                        y: Math.max(32, boxItem.by - 12)
                        width: 24
                        height: 24
                        radius: 12
                        color: boxItem.accent
                        border.color: "#f4f7fc"
                        border.width: 2

                        Text {
                            anchors.centerIn: parent
                            textFormat: Text.PlainText
                            text: String(boxItem.seqIdx)
                            color: "#090d16"
                            font.pixelSize: 12
                            font.bold: true
                        }
                    }

                    Item {
                        visible: !!boxItem.modelData.show_crosshair
                        x: boxItem.bx + boxItem.bw / 2 - 12
                        y: boxItem.by + boxItem.bh / 2 - 12
                        width: 24; height: 24
                        Rectangle { anchors.centerIn: parent; width: 24; height: 2; color: "#ff5555" }
                        Rectangle { anchors.centerIn: parent; width: 2; height: 24; color: "#ff5555" }
                        Rectangle {
                            anchors.centerIn: parent; width: 10; height: 10; radius: 5
                            color: "transparent"; border.color: "#ffffff"; border.width: 2
                        }
                    }
                }
            }

            // 4. Unified Opaque-Backdrop Non-Overlapping Callout Cards (positioned by layout.py)
            Repeater {
                model: root.hudState.overlays || []

                Item {
                    id: cardItem
                    required property var modelData
                    readonly property string accent: modelData.color || "#3B82F6"
                    readonly property int seqIdx: Number(modelData.index || 0)
                    readonly property bool hasText: ((modelData.title || "").length > 0 || (modelData.explanation || "").length > 0)
                    visible: hasText && modelData.card_x !== undefined

                    x: Number(modelData.card_x || 0)
                    y: Number(modelData.card_y || 0)
                    width: Number(modelData.card_w || 300)
                    height: Math.max(Number(modelData.card_h || 64), cardCol.implicitHeight + 22)

                    Rectangle {
                        anchors.fill: parent
                        anchors.leftMargin: 2
                        anchors.topMargin: 5
                        anchors.rightMargin: -4
                        anchors.bottomMargin: -6
                        radius: 12
                        color: "#7304070e"
                    }

                    Rectangle {
                        id: cardSurface
                        anchors.fill: parent
                        radius: 10
                        color: "#f7111622"
                        border.color: "#33415c"
                        border.width: 1.5
                        clip: true

                        Rectangle {
                            anchors.left: parent.left
                            anchors.top: parent.top
                            anchors.bottom: parent.bottom
                            width: 4
                            color: cardItem.accent
                        }

                        Column {
                            id: cardCol
                            anchors.left: parent.left
                            anchors.right: parent.right
                            anchors.top: parent.top
                            anchors.leftMargin: 15
                            anchors.rightMargin: 13
                            anchors.topMargin: 11
                            spacing: 5

                            Row {
                                width: parent.width
                                spacing: 8
                                visible: (cardItem.modelData.title || "").length > 0

                                Rectangle {
                                    visible: (root.hudState.overlays || []).length > 1 && cardItem.seqIdx > 0
                                    width: 20
                                    height: 20
                                    radius: 10
                                    color: cardItem.accent
                                    anchors.verticalCenter: parent.verticalCenter

                                    Text {
                                        anchors.centerIn: parent
                                        textFormat: Text.PlainText
                                        text: String(cardItem.seqIdx)
                                        color: "#090d16"
                                        font.pixelSize: 11
                                        font.bold: true
                                    }
                                }

                                Text {
                                    width: parent.width - (((root.hudState.overlays || []).length > 1 && cardItem.seqIdx > 0) ? 28 : 0)
                                    textFormat: Text.PlainText
                                    text: cardItem.modelData.title || ""
                                    color: "#f4f7fc"
                                    font.pixelSize: 14
                                    font.bold: true
                                    wrapMode: Text.WordWrap
                                    anchors.verticalCenter: parent.verticalCenter
                                }
                            }

                            Text {
                                visible: (cardItem.modelData.explanation || "").length > 0
                                width: parent.width
                                textFormat: Text.PlainText
                                text: cardItem.modelData.explanation || ""
                                color: "#d2dcf0"
                                font.pixelSize: 13
                                lineHeight: 1.32
                                wrapMode: Text.WordWrap
                            }

                            Rectangle {
                                visible: (cardItem.modelData.loupe_path || "").length > 0
                                width: 96
                                height: 96
                                radius: 10
                                color: "#0b0e16"
                                border.color: cardItem.accent
                                border.width: 2
                                clip: true

                                Image {
                                    anchors.fill: parent
                                    anchors.margins: 2
                                    fillMode: Image.PreserveAspectCrop
                                    cache: false
                                    source: (cardItem.modelData.loupe_path || "").length > 0
                                        ? ("file://" + cardItem.modelData.loupe_path + "?t=" + root.reloadTick)
                                        : ""
                                }

                                Rectangle {
                                    anchors.right: parent.right
                                    anchors.bottom: parent.bottom
                                    anchors.margins: 4
                                    width: 30; height: 15; radius: 4
                                    color: "#cc0a0e18"
                                    Text {
                                        anchors.centerIn: parent
                                        textFormat: Text.PlainText
                                        text: "2.5×"
                                        color: "#f4f7fc"
                                        font.pixelSize: 9
                                        font.bold: true
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // 5. Fast Click Ripple Trail (420ms self-fading expanding ring for non-annotated clicks)
            Item {
                id: rippleItem
                visible: root.rippleActive
                x: root.rippleX
                y: root.rippleY

                Rectangle {
                    id: rippleRing
                    anchors.centerIn: parent
                    width: 18
                    height: 18
                    radius: width / 2
                    color: "transparent"
                    border.color: root.rippleColor
                    border.width: 3
                    opacity: 0.95
                }

                Rectangle {
                    id: rippleDot
                    anchors.centerIn: parent
                    width: 8
                    height: 8
                    radius: 4
                    color: "#ffffff"
                    border.color: root.rippleColor
                    border.width: 2
                    opacity: rippleRing.opacity
                }

                ParallelAnimation {
                    id: rippleAnim
                    onStopped: root.rippleActive = false
                    NumberAnimation { target: rippleRing; property: "width"; from: 14; to: 74; duration: 420; easing.type: Easing.OutCubic }
                    NumberAnimation { target: rippleRing; property: "height"; from: 14; to: 74; duration: 420; easing.type: Easing.OutCubic }
                    NumberAnimation { target: rippleRing; property: "opacity"; from: 0.95; to: 0.0; duration: 420; easing.type: Easing.OutQuad }
                }
            }
        }
    }
}
