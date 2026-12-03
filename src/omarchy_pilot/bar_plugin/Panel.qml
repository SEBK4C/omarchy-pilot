import QtQuick
import QtQuick.Controls
import Quickshell
import Quickshell.Io
import qs.Commons
import qs.Commons as Commons
import qs.Ui

Panel {
  id: root
  moduleName: "k4c.omarchy-pilot"
  ipcTarget: "k4c.omarchy-pilot"
  manageIpc: false

  implicitWidth: button.implicitWidth
  implicitHeight: button.implicitHeight

  // ---- Paths & CLI helper ---------------------------------------------------
  readonly property string homeDir: Quickshell.env("HOME")
  readonly property string statePath: homeDir + "/.local/state/omarchy-pilot-hud/state.json"
  readonly property string cmdPath: homeDir + "/.local/state/omarchy-pilot-hud/cmd.json"
  readonly property string controlPath: homeDir + "/.local/state/omarchy-pilot-hud/control.json"
  readonly property string agentsPath: homeDir + "/.local/state/omarchy-pilot-hud/agents.json"
  readonly property string labelPath: homeDir + "/.config/omarchy-pilot-hud/host_label"
  readonly property string hudCmd: "/usr/bin/omarchy-pilot-hud-cmd"
  readonly property string fallbackHudCmd: homeDir + "/.local/bin/omarchy-pilot-hud-cmd"

  // ---- State ----------------------------------------------------------------
  property var hudState: ({
    headline: "Omarchy Pilot — Ready",
    overlays: [],
    frames: [],
    credential_alerts: 0,
    expires_at_ms: 0
  })
  property var agents: []
  property bool paused: false
  property string pausedBy: ""
  property string hostLabel: ""
  property int selectedIndex: -1
  property int reloadTick: 0
  property int ttlRemainingSec: 0
  property double nowMs: Date.now()

  property string lastStateRaw: ""
  property string lastControlRaw: ""
  property string lastAgentsRaw: ""
  property string lastLabelRaw: ""
  property string lastCmdTs: ""
  property int lastFrameCount: 0

  // ---- Theme & derived properties -------------------------------------------
  readonly property color foreground: bar ? bar.foreground : Commons.Color.foreground
  readonly property color urgent: bar ? bar.urgent : Commons.Color.urgent
  readonly property color accent: Commons.Color.accent
  readonly property color dim: Qt.darker(foreground, 1.48)
  readonly property string fontFamily: bar ? bar.fontFamily : Style.font.family
  readonly property bool verticalBar: bar ? bar.vertical : false
  readonly property bool showHostInBar: root.setting("showHostInBar", true) !== false

  readonly property color readyColor: "#22C55E"
  readonly property color pauseColor: "#F59E0B"
  readonly property color alertColor: "#EF4444"

  readonly property var frames: (hudState && hudState.frames) ? hudState.frames : []
  readonly property int frameCount: frames.length
  readonly property int activeIndex: frameCount === 0
    ? -1
    : (selectedIndex < 0 || selectedIndex >= frameCount ? frameCount - 1 : selectedIndex)
  readonly property var activeFrame: activeIndex >= 0 ? frames[activeIndex] : null
  readonly property int credentialAlerts: Number((hudState && hudState.credential_alerts) ? hudState.credential_alerts : 0)
  readonly property bool hasOverlays: ((hudState && hudState.overlays) ? hudState.overlays.length : 0) > 0
  readonly property bool hasAlert: credentialAlerts > 0 || (activeFrame && activeFrame.credential_flagged)

  readonly property string displayHost: hostLabel !== "" ? hostLabel : (Quickshell.env("HOSTNAME") || "omarchy")
  readonly property string shortHost: {
    var h = displayHost.trim()
    if (h.indexOf("·") !== -1) {
      var parts = h.split("·")
      return parts[parts.length - 1].trim() || h
    }
    return h
  }

  readonly property color statusColor: {
    if (paused) return pauseColor
    if (credentialAlerts > 0) return alertColor
    if (agents.length > 0 && agents[0] && agents[0].color) return agents[0].color
    return readyColor
  }

  readonly property string statusSummary: {
    if (paused) return "PAUSED — HUMAN TAKEOVER"
    if (credentialAlerts > 0) return "CREDENTIAL ALERT · " + credentialAlerts + " FLAGGED"
    if (agents.length === 1) return "CONTROLLED BY " + String(agents[0].name || "AGENT").toUpperCase()
    if (agents.length > 1) return agents.length + " AGENTS CONNECTED"
    if (frameCount > 0) return "READY · " + frameCount + (frameCount === 1 ? " SCREENSHOT" : " SCREENSHOTS")
    return "READY · IDLE"
  }

  readonly property string barLabelText: {
    if (paused) return showHostInBar ? ("PAUSED · " + shortHost) : "PAUSED"
    if (credentialAlerts > 0) return showHostInBar ? ("ALERT · " + shortHost) : "ALERT"
    if (agents.length === 1) {
      var aname = String(agents[0].name || "Agent")
      if (aname.length > 12) aname = aname.slice(0, 11) + "…"
      return showHostInBar ? (aname + " · " + shortHost) : aname
    }
    if (agents.length > 1) return showHostInBar ? (agents.length + " agents · " + shortHost) : (agents.length + " agents")
    return showHostInBar ? shortHost : "Pilot"
  }

  readonly property string barTooltipText: {
    var lines = ["Omarchy Pilot · " + displayHost]
    if (paused) lines.push("Status: PAUSED (human takeover)")
    else if (credentialAlerts > 0) lines.push("Status: Credential alert (" + credentialAlerts + " flagged)")
    else if (agents.length > 0) {
      var names = []
      for (var i = 0; i < agents.length; i++) names.push(String(agents[i].name || "agent"))
      lines.push("Agents: " + names.join(", "))
    } else {
      lines.push("Status: Ready (no agents connected)")
    }
    lines.push("Screenshots: " + frameCount)
    lines.push("Left-click: menu · Right-click: pause/resume")
    return lines.join("\n")
  }

  function alpha(c, a) { return Qt.rgba(c.r, c.g, c.b, a) }

  function runHudCmd(action) {
    // Support both packaged (/usr/bin) and user (~/.local/bin) installs.
    cmdProc.command = [
      "sh", "-c",
      'if [ -x "$1" ]; then exec "$1" "$3"; elif [ -x "$2" ]; then exec "$2" "$3"; fi',
      "sh", root.hudCmd, root.fallbackHudCmd, action
    ]
    cmdProc.running = false
    cmdProc.running = true
  }

  function togglePause() {
    root.paused = !root.paused
    runHudCmd("toggle-pause")
  }

  function clearOverlays() {
    root.lastStateRaw = ""
    root.hudState = Object.assign({}, root.hudState, { overlays: [], spotlight: false, expires_at_ms: 0 })
    root.ttlRemainingSec = 0
    runHudCmd("clear")
  }

  function selectFrame(idx) {
    if (frameCount === 0) return
    selectedIndex = Math.max(0, Math.min(frameCount - 1, idx))
  }

  function stepBack() {
    if (frameCount === 0) return
    if (!root.opened) root.open()
    selectedIndex = Math.max(0, activeIndex - 1)
  }

  function stepForward() {
    if (frameCount === 0) return
    if (!root.opened) root.open()
    selectedIndex = Math.min(frameCount - 1, activeIndex + 1)
  }

  function jumpLatest() {
    if (frameCount === 0) return
    selectedIndex = frameCount - 1
  }

  function parseState(raw) {
    if (!raw || !raw.trim() || raw === root.lastStateRaw) return
    try {
      var parsed = JSON.parse(raw)
      root.lastStateRaw = raw
      var newCount = (parsed.frames || []).length
      var wasFollowingLatest = (root.selectedIndex < 0 || root.selectedIndex >= root.lastFrameCount - 1)
      root.hudState = parsed
      if (newCount !== root.lastFrameCount) {
        if (wasFollowingLatest || root.selectedIndex >= newCount) {
          root.selectedIndex = newCount > 0 ? newCount - 1 : -1
        }
        root.lastFrameCount = newCount
      }
      root.reloadTick += 1
    } catch (e) {
      // Ignore transient partial write
    }
  }

  // ---- Shell IPC (allows `omarchy-shell k4c.omarchy-pilot ...`) -------------
  ShellIpc {
    target: root.ipcTarget
    function open(): void { root.open() }
    function close(): void { root.close() }
    function show(): void { root.open() }
    function hide(): void { root.close() }
    function toggle(): void { root.toggle() }
    function prev(): void { root.stepBack() }
    function next(): void { root.stepForward() }
    function clear(): void { root.clearOverlays() }
    function isOpen(): string { return root.opened ? "open" : "closed" }
    function status(): string { return root.statusSummary }
  }

  // ---- File watchers (zero-parse-when-unchanged) ----------------------------
  FileView {
    id: stateFile
    path: root.statePath
    watchChanges: true
    printErrors: false
    onFileChanged: reload()
    onLoaded: root.parseState(text())
  }

  FileView {
    id: controlFile
    path: root.controlPath
    watchChanges: true
    printErrors: false
    onFileChanged: reload()
    onLoaded: {
      var raw = text()
      if (raw === root.lastControlRaw) return
      root.lastControlRaw = raw
      try {
        var c = JSON.parse(raw)
        root.paused = !!c.paused
        root.pausedBy = String(c.by || "")
      } catch (e) {}
    }
  }

  FileView {
    id: agentsFile
    path: root.agentsPath
    watchChanges: true
    printErrors: false
    onFileChanged: reload()
    onLoaded: {
      var raw = text()
      if (raw === root.lastAgentsRaw) return
      root.lastAgentsRaw = raw
      try {
        var a = JSON.parse(raw)
        root.agents = (a && a.agents) ? a.agents : []
      } catch (e) {}
    }
  }

  FileView {
    id: labelFile
    path: root.labelPath
    watchChanges: true
    printErrors: false
    onFileChanged: reload()
    onLoaded: {
      var raw = text().trim()
      if (raw === root.lastLabelRaw) return
      root.lastLabelRaw = raw
      if (raw.length > 0) root.hostLabel = raw
    }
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
          if (!isFirstLoad) {
            if (c.action === "prev") root.stepBack()
            else if (c.action === "next") root.stepForward()
            else if (c.action === "toggle") root.toggle()
            else if (c.action === "collapse") root.close()
            else if (c.action === "clear") {
              root.lastStateRaw = ""
              root.hudState = Object.assign({}, root.hudState, { overlays: [], spotlight: false, expires_at_ms: 0 })
            }
          }
        }
      } catch (e) {}
    }
  }

  Process {
    id: cmdProc
  }

  // Light poll fallback so atomic os.replace() updates are never missed even if
  // inotify watched the replaced inode. String-equality guards keep idle CPU <0.1%.
  Timer {
    id: syncTimer
    interval: (root.opened || root.hasOverlays || root.agents.length > 0) ? 350 : 1000
    running: true
    repeat: true
    onTriggered: {
      stateFile.reload()
      controlFile.reload()
      agentsFile.reload()
      cmdFile.reload()
      if (root.opened && root.agents.length > 0) root.nowMs = Date.now()
      var exp = Number((root.hudState && root.hudState.expires_at_ms) ? root.hudState.expires_at_ms : 0)
      if (exp > 0 && root.hasOverlays) {
        var rem = Math.max(0, Math.ceil((exp - Date.now()) / 1000))
        root.ttlRemainingSec = rem
      } else {
        root.ttlRemainingSec = 0
      }
    }
  }

  // ---- Bar Widget Button ----------------------------------------------------
  WidgetButton {
    id: button
    anchors.fill: parent
    bar: root.bar
    labelVisible: false
    hasVisualContent: true
    active: root.opened || root.paused || root.credentialAlerts > 0
    activeColor: root.paused ? root.pauseColor : (root.credentialAlerts > 0 ? root.alertColor : root.accent)
    tooltipText: root.barTooltipText
    fixedWidth: root.verticalBar ? -1 : Math.max(Style.bar.iconSlot, Math.ceil(barRow.implicitWidth + Style.space(14)))
    fixedHeight: root.verticalBar ? Style.bar.iconSlot : -1

    onPressed: function(buttonCode) {
      if (buttonCode === Qt.RightButton) root.togglePause()
      else if (buttonCode === Qt.MiddleButton) root.clearOverlays()
      else root.toggle()
    }

    Row {
      id: barRow
      anchors.centerIn: parent
      spacing: Style.space(6)
      scale: button.pressScale

      // Geometric status dot with subtle halo when active or paused
      Item {
        width: Style.space(12)
        height: Style.space(12)
        anchors.verticalCenter: parent.verticalCenter

        Rectangle {
          anchors.centerIn: parent
          width: Style.space(12)
          height: Style.space(12)
          radius: width / 2
          color: root.alpha(root.statusColor, (root.paused || root.agents.length > 0 || root.credentialAlerts > 0) ? 0.28 : 0.16)
        }

        Rectangle {
          anchors.centerIn: parent
          width: Style.space(7)
          height: Style.space(7)
          radius: width / 2
          color: root.statusColor
        }
      }

      Text {
        visible: !root.verticalBar
        textFormat: Text.PlainText
        text: root.barLabelText
        color: root.paused
          ? root.pauseColor
          : (root.credentialAlerts > 0 ? root.alertColor : root.barForeground)
        font.family: root.fontFamily
        font.pixelSize: Style.font.bodySmall
        font.bold: root.paused || root.agents.length > 0 || root.credentialAlerts > 0
        anchors.verticalCenter: parent.verticalCenter
        renderType: Text.NativeRendering
      }
    }
  }

  // ---- Native Omarchy Dropdown Panel ----------------------------------------
  KeyboardPanel {
    id: panel
    anchorItem: button
    owner: root
    bar: root.bar
    open: root.opened
    focusTarget: panel.loadedContent
    contentWidth: panel.fittedContentWidth(Style.space(440))
    contentHeight: panel.fittedContentHeight(panel.loadedContentHeight, Style.space(680))

    content: PanelKeyCatcher {
      id: keyCatcher
      implicitHeight: column.implicitHeight
      anchors.fill: parent

      onCloseRequested: root.close()
      onTabRequested: function(direction) { root.switchPanel(direction) }
      onMoveRequested: function(dx, dy) {
        if (dx < 0) root.stepBack()
        else if (dx > 0) root.stepForward()
        else if (dy < 0) root.stepForward()   // newest is at top of list
        else if (dy > 0) root.stepBack()
      }
      onTextKey: function(t) {
        if (t === "p" || t === "P") root.togglePause()
        else if (t === "c" || t === "C") root.clearOverlays()
        else if (t === "<" || t === ",") root.stepBack()
        else if (t === ">" || t === ".") root.stepForward()
      }

      Flickable {
        id: panelFlick
        anchors.fill: parent
        contentWidth: width
        contentHeight: column.implicitHeight
        clip: true
        boundsBehavior: Flickable.StopAtBounds
        flickableDirection: Flickable.VerticalFlick
        interactive: contentHeight > height
        ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

        Column {
          id: column
          width: panelFlick.width
          spacing: Style.space(12)

          // 1. Header Hero: PC name, live status, and Pause/Resume button
          PanelHero {
            id: hero
            width: parent.width
            title: root.displayHost
            meta: root.statusSummary
            foreground: root.foreground
            fontFamily: root.fontFamily

            iconComponent: Component {
              Item {
                implicitWidth: Style.space(28)
                implicitHeight: Style.space(28)
                width: implicitWidth
                height: implicitHeight

                Rectangle {
                  anchors.centerIn: parent
                  width: Style.space(24)
                  height: Style.space(24)
                  radius: width / 2
                  color: root.alpha(root.statusColor, 0.16)
                  border.color: root.statusColor
                  border.width: 2
                }
                Rectangle {
                  anchors.centerIn: parent
                  width: Style.space(8)
                  height: Style.space(8)
                  radius: width / 2
                  color: root.statusColor
                }
              }
            }

            trailingControl: Component {
              Button {
                text: root.paused ? "Resume" : "Pause"
                iconText: root.paused ? "󰐊" : "󰏤"
                bordered: true
                selected: root.paused
                foreground: root.paused ? root.pauseColor : root.foreground
                accent: root.paused ? root.pauseColor : root.accent
                fontFamily: root.fontFamily
                fontSize: Style.font.bodySmall
                tooltipText: root.paused
                  ? "Resume AI agents on this machine (Super+Shift+Esc)"
                  : "Freeze all AI agents on this machine (Super+Shift+Esc)"
                onClicked: root.togglePause()
              }
            }
          }

          // 2. Human-takeover banner when paused
          BorderSurface {
            visible: root.paused
            width: parent.width
            implicitHeight: pauseText.implicitHeight + Style.space(16)
            radius: Style.cornerRadius
            color: root.alpha(root.pauseColor, 0.14)
            borderSpec: Border.controlSpec("normal", root.pauseColor, root.pauseColor)

            Text {
              id: pauseText
              textFormat: Text.PlainText
              anchors.left: parent.left
              anchors.right: parent.right
              anchors.verticalCenter: parent.verticalCenter
              anchors.margins: Style.space(10)
              text: "Desktop frozen — all screenshots and clicks are blocked until you click Resume or press Super+Shift+Esc."
              color: root.foreground
              font.family: root.fontFamily
              font.pixelSize: Style.font.bodySmall
              wrapMode: Text.WordWrap
            }
          }

          // 3. Active live-overlay banner with Clear button
          BorderSurface {
            visible: root.hasOverlays
            width: parent.width
            implicitHeight: overlayRow.implicitHeight + Style.space(12)
            radius: Style.cornerRadius
            color: root.alpha(root.accent, 0.12)
            borderSpec: Border.controlSpec("normal", root.foreground, root.accent)

            Item {
              id: overlayRow
              anchors.left: parent.left
              anchors.right: parent.right
              anchors.verticalCenter: parent.verticalCenter
              anchors.leftMargin: Style.space(10)
              anchors.rightMargin: Style.space(8)
              implicitHeight: Math.max(overlayLabel.implicitHeight, clearBtn.implicitHeight)

              Text {
                id: overlayLabel
                textFormat: Text.PlainText
                anchors.left: parent.left
                anchors.right: clearBtn.left
                anchors.rightMargin: Style.space(8)
                anchors.verticalCenter: parent.verticalCenter
                text: "Live annotations on screen" + (root.ttlRemainingSec > 0 ? (" · " + root.ttlRemainingSec + "s") : "")
                color: root.foreground
                font.family: root.fontFamily
                font.pixelSize: Style.font.bodySmall
                elide: Text.ElideRight
              }

              Button {
                id: clearBtn
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                text: "Clear"
                iconText: "󰅖"
                bordered: true
                foreground: root.foreground
                fontFamily: root.fontFamily
                fontSize: Style.font.caption
                onClicked: root.clearOverlays()
              }
            }
          }

          PanelSeparator {
            foreground: root.foreground
          }

          // 4. Connected Agents Section
          Column {
            width: parent.width
            spacing: Style.space(8)

            PanelSectionHeader {
              text: "CONNECTED AGENTS (" + root.agents.length + ")"
              foreground: root.foreground
              fontFamily: root.fontFamily
            }

            Text {
              visible: root.agents.length === 0
              textFormat: Text.PlainText
              width: parent.width
              text: "No agents connected right now — waiting for controller."
              color: root.dim
              font.family: root.fontFamily
              font.pixelSize: Style.font.bodySmall
              wrapMode: Text.WordWrap
            }

            Column {
              visible: root.agents.length > 0
              width: parent.width
              spacing: Style.space(6)

              Repeater {
                model: root.agents

                BorderSurface {
                  required property var modelData
                  readonly property color agentCol: String(modelData.color || "#3B82F6")
                  readonly property bool recentlyActive: Number(modelData.last_action_ms || 0) > 0
                    && (root.nowMs - Number(modelData.last_action_ms)) < 4000
                  width: parent.width
                  implicitHeight: agentInner.implicitHeight + Style.space(12)
                  radius: Style.cornerRadius
                  color: root.alpha(agentCol, recentlyActive ? 0.16 : 0.08)
                  borderSpec: Border.controlSpec("normal", root.foreground, agentCol)

                  Item {
                    id: agentInner
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    anchors.leftMargin: Style.space(10)
                    anchors.rightMargin: Style.space(10)
                    implicitHeight: Math.max(agentNameText.implicitHeight, agentStateText.implicitHeight)

                    Row {
                      anchors.left: parent.left
                      anchors.right: agentStateText.left
                      anchors.rightMargin: Style.space(8)
                      anchors.verticalCenter: parent.verticalCenter
                      spacing: Style.space(8)

                      Rectangle {
                        width: Style.space(8)
                        height: Style.space(8)
                        radius: width / 2
                        color: agentCol
                        anchors.verticalCenter: parent.verticalCenter
                      }

                      Text {
                        id: agentNameText
                        textFormat: Text.PlainText
                        text: String(modelData.name || "agent")
                        color: root.foreground
                        font.family: root.fontFamily
                        font.pixelSize: Style.font.body
                        font.bold: true
                        elide: Text.ElideRight
                      }

                      Text {
                        visible: String(modelData.scope || "").length > 0
                        textFormat: Text.PlainText
                        text: "· " + String(modelData.scope || "")
                        color: root.dim
                        font.family: root.fontFamily
                        font.pixelSize: Style.font.bodySmall
                        elide: Text.ElideRight
                      }
                    }

                    Text {
                      id: agentStateText
                      textFormat: Text.PlainText
                      anchors.right: parent.right
                      anchors.verticalCenter: parent.verticalCenter
                      text: recentlyActive ? "acting" : "connected"
                      color: recentlyActive ? agentCol : root.dim
                      font.family: root.fontFamily
                      font.pixelSize: Style.font.caption
                      font.bold: recentlyActive
                    }
                  }
                }
              }
            }
          }

          PanelSeparator {
            foreground: root.foreground
          }

          // 5. Screenshot Preview & Audit Inspector
          Column {
            width: parent.width
            spacing: Style.space(8)

            Item {
              width: parent.width
              implicitHeight: Math.max(shotsHeader.implicitHeight, shotsCounter.implicitHeight)

              PanelSectionHeader {
                id: shotsHeader
                anchors.left: parent.left
                anchors.verticalCenter: parent.verticalCenter
                text: "SCREENSHOTS & AUDIT"
                foreground: root.foreground
                fontFamily: root.fontFamily
              }

              Text {
                id: shotsCounter
                textFormat: Text.PlainText
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                text: root.frameCount > 0 ? ((root.activeIndex + 1) + " / " + root.frameCount) : "0"
                color: root.dim
                font.family: root.fontFamily
                font.pixelSize: Style.font.caption
                font.bold: true
              }
            }

            Text {
              visible: root.frameCount === 0
              textFormat: Text.PlainText
              width: parent.width
              text: "No screenshots captured yet on " + root.displayHost + "."
              color: root.dim
              font.family: root.fontFamily
              font.pixelSize: Style.font.bodySmall
              wrapMode: Text.WordWrap
            }

            // Selected screenshot card
            Column {
              visible: root.activeFrame !== null
              width: parent.width
              spacing: Style.space(8)

              Rectangle {
                id: previewBox
                width: parent.width
                height: Math.round(width * 0.56)
                radius: Style.cornerRadius
                color: "#090c14"
                border.color: (root.activeFrame && root.activeFrame.credential_flagged)
                  ? root.alertColor
                  : root.alpha(root.foreground, 0.18)
                border.width: (root.activeFrame && root.activeFrame.credential_flagged) ? 2 : 1
                clip: true

                Image {
                  anchors.fill: parent
                  anchors.margins: 2
                  fillMode: Image.PreserveAspectFit
                  cache: false
                  asynchronous: true
                  source: (root.activeFrame && root.activeFrame.path)
                    ? ("file://" + root.activeFrame.path + "?t=" + root.reloadTick)
                    : ""
                }

                // Step # badge (top-left)
                Rectangle {
                  anchors.left: parent.left
                  anchors.top: parent.top
                  anchors.margins: Style.space(8)
                  width: stepBadgeText.implicitWidth + Style.space(12)
                  height: stepBadgeText.implicitHeight + Style.space(6)
                  radius: Style.cornerRadius
                  color: "#d90b0f19"

                  Text {
                    id: stepBadgeText
                    textFormat: Text.PlainText
                    anchors.centerIn: parent
                    text: root.activeFrame ? ("#" + root.activeFrame.step_num) : ""
                    color: "#f4f7fc"
                    font.family: root.fontFamily
                    font.pixelSize: Style.font.caption
                    font.bold: true
                  }
                }

                // Redaction / Audit safety badge (top-right)
                Rectangle {
                  anchors.right: parent.right
                  anchors.top: parent.top
                  anchors.margins: Style.space(8)
                  width: auditBadgeText.implicitWidth + Style.space(14)
                  height: auditBadgeText.implicitHeight + Style.space(6)
                  radius: Style.cornerRadius
                  color: (root.activeFrame && root.activeFrame.credential_flagged) ? "#e6991b1b" : "#e6166534"

                  Text {
                    id: auditBadgeText
                    textFormat: Text.PlainText
                    anchors.centerIn: parent
                    text: (root.activeFrame && root.activeFrame.credential_flagged)
                      ? "REDACTED · ROTATE"
                      : "AUDIT SAFE"
                    color: "#ffffff"
                    font.family: root.fontFamily
                    font.pixelSize: Style.font.caption
                    font.bold: true
                  }
                }
              }

              // Frame title & timestamp
              Item {
                width: parent.width
                implicitHeight: Math.max(frameTitle.implicitHeight, frameTime.implicitHeight)

                Text {
                  id: frameTitle
                  textFormat: Text.PlainText
                  anchors.left: parent.left
                  anchors.right: frameTime.left
                  anchors.rightMargin: Style.space(8)
                  anchors.verticalCenter: parent.verticalCenter
                  text: root.activeFrame ? String(root.activeFrame.title || "Screenshot") : ""
                  color: root.foreground
                  font.family: root.fontFamily
                  font.pixelSize: Style.font.body
                  font.bold: true
                  elide: Text.ElideRight
                }

                Text {
                  id: frameTime
                  textFormat: Text.PlainText
                  anchors.right: parent.right
                  anchors.verticalCenter: parent.verticalCenter
                  text: root.activeFrame ? String(root.activeFrame.timestamp || "") : ""
                  color: root.dim
                  font.family: root.fontFamily
                  font.pixelSize: Style.font.caption
                }
              }

              // Frame agent + latency + models row
              Row {
                width: parent.width
                spacing: Style.space(8)

                Row {
                  visible: root.activeFrame && String(root.activeFrame.agent || "").length > 0
                  spacing: Style.space(5)
                  anchors.verticalCenter: parent.verticalCenter

                  Rectangle {
                    width: Style.space(7)
                    height: Style.space(7)
                    radius: width / 2
                    color: (root.activeFrame && root.activeFrame.agent_color) ? String(root.activeFrame.agent_color) : root.accent
                    anchors.verticalCenter: parent.verticalCenter
                  }

                  Text {
                    textFormat: Text.PlainText
                    text: root.activeFrame ? String(root.activeFrame.agent || "") : ""
                    color: root.foreground
                    font.family: root.fontFamily
                    font.pixelSize: Style.font.caption
                    font.bold: true
                  }
                }

                Text {
                  textFormat: Text.PlainText
                  text: {
                    if (!root.activeFrame) return ""
                    var parts = []
                    if (Number(root.activeFrame.latency_ms || 0) > 0) parts.push(Math.round(Number(root.activeFrame.latency_ms)) + " ms")
                    if (String(root.activeFrame.models || "").length > 0) parts.push(String(root.activeFrame.models))
                    return parts.join(" · ")
                  }
                  color: root.dim
                  font.family: root.fontFamily
                  font.pixelSize: Style.font.caption
                  elide: Text.ElideRight
                  width: Math.max(0, parent.width - Style.space(100))
                }
              }

              Text {
                visible: root.activeFrame && String(root.activeFrame.summary || "").length > 0
                textFormat: Text.PlainText
                width: parent.width
                text: root.activeFrame ? String(root.activeFrame.summary || "") : ""
                color: root.dim
                font.family: root.fontFamily
                font.pixelSize: Style.font.bodySmall
                wrapMode: Text.WordWrap
                maximumLineCount: 3
                elide: Text.ElideRight
              }

              // Navigation controls (Back / Next / Latest)
              Row {
                width: parent.width
                spacing: Style.space(6)

                Button {
                  text: "Prev"
                  iconText: "◀"
                  bordered: true
                  opacity: root.activeIndex > 0 ? 1.0 : 0.4
                  foreground: root.foreground
                  fontFamily: root.fontFamily
                  fontSize: Style.font.bodySmall
                  onClicked: root.stepBack()
                }

                Button {
                  text: "Next"
                  iconText: "▶"
                  bordered: true
                  opacity: root.activeIndex < root.frameCount - 1 ? 1.0 : 0.4
                  foreground: root.foreground
                  fontFamily: root.fontFamily
                  fontSize: Style.font.bodySmall
                  onClicked: root.stepForward()
                }

                Button {
                  visible: root.activeIndex >= 0 && root.activeIndex < root.frameCount - 1
                  text: "Latest"
                  bordered: true
                  foreground: root.accent
                  accent: root.accent
                  fontFamily: root.fontFamily
                  fontSize: Style.font.bodySmall
                  onClicked: root.jumpLatest()
                }
              }
            }
          }

          // 6. Scrollable History List (click any step to inspect)
          Column {
            visible: root.frameCount > 1
            width: parent.width
            spacing: Style.space(6)

            PanelSeparator {
              foreground: root.foreground
            }

            PanelSectionHeader {
              text: "HISTORY"
              foreground: root.foreground
              fontFamily: root.fontFamily
            }

            // Newest-first list of all recorded screenshots
            Column {
              width: parent.width
              spacing: Style.space(4)

              Repeater {
                model: root.frameCount

                CursorSurface {
                  id: rowSurface
                  required property int index
                  readonly property int frameIdx: root.frameCount - 1 - index
                  readonly property var itemData: (frameIdx >= 0 && frameIdx < root.frameCount) ? root.frames[frameIdx] : null
                  readonly property bool isSelected: frameIdx === root.activeIndex

                  width: parent.width
                  implicitHeight: rowInner.implicitHeight + Style.space(12)
                  foreground: root.foreground
                  accent: root.accent
                  current: isSelected
                  hasCursor: rowMouse.containsMouse

                  Item {
                    id: rowInner
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    anchors.leftMargin: Style.space(8)
                    anchors.rightMargin: Style.space(8)
                    implicitHeight: rowCol.implicitHeight

                    Rectangle {
                      id: rowDot
                      anchors.left: parent.left
                      anchors.verticalCenter: parent.verticalCenter
                      width: Style.space(7)
                      height: Style.space(7)
                      radius: width / 2
                      color: (itemData && itemData.credential_flagged) ? root.alertColor : root.readyColor
                    }

                    Column {
                      id: rowCol
                      anchors.left: rowDot.right
                      anchors.leftMargin: Style.space(8)
                      anchors.right: rowMeta.left
                      anchors.rightMargin: Style.space(8)
                      spacing: Style.space(1)

                      Text {
                        textFormat: Text.PlainText
                        width: parent.width
                        text: itemData ? ("#" + itemData.step_num + " · " + String(itemData.title || "Screenshot")) : ""
                        color: root.foreground
                        font.family: root.fontFamily
                        font.pixelSize: Style.font.bodySmall
                        font.bold: isSelected
                        elide: Text.ElideRight
                      }

                      Text {
                        textFormat: Text.PlainText
                        width: parent.width
                        text: {
                          if (!itemData) return ""
                          var parts = []
                          if (itemData.agent) parts.push(String(itemData.agent))
                          if (itemData.summary) parts.push(String(itemData.summary))
                          return parts.join(" · ")
                        }
                        color: root.dim
                        font.family: root.fontFamily
                        font.pixelSize: Style.font.caption
                        elide: Text.ElideRight
                      }
                    }

                    Text {
                      id: rowMeta
                      textFormat: Text.PlainText
                      anchors.right: parent.right
                      anchors.verticalCenter: parent.verticalCenter
                      text: itemData ? String(itemData.timestamp || "").replace(" UTC", "") : ""
                      color: root.dim
                      font.family: root.fontFamily
                      font.pixelSize: Style.font.caption
                    }
                  }

                  MouseArea {
                    id: rowMouse
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: root.selectFrame(frameIdx)
                  }
                }
              }
            }
          }

          PanelSeparator {
            foreground: root.foreground
          }

          Text {
            textFormat: Text.PlainText
            width: parent.width
            text: "Super+Shift+< / > scrub · Super+Shift+Esc pause · Right-click bar to pause"
            color: root.dim
            font.family: root.fontFamily
            font.pixelSize: Style.font.caption
            wrapMode: Text.WordWrap
          }
        }
      }
    }
  }
}
