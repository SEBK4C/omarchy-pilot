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
  readonly property string stagePath: homeDir + "/.local/state/omarchy-pilot-hud/stage.json"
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
    expires_at_ms: 0,
    activity: null,
    toast: null
  })
  property var stageState: ({ hidden: false })
  property bool stageHidden: false
  property var agents: []
  property bool paused: false
  property string pausedBy: ""
  property string hostLabel: ""
  property int selectedIndex: -1
  property int reloadTick: 0
  property int ttlRemainingSec: 0
  property double nowMs: Date.now()

  property string lastStateRaw: ""
  property string lastStageRaw: ""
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
  readonly property bool showPhaseInBar: root.setting("showPhaseInBar", true) !== false

  // Calibrated Ulm instrument signals (strokes, fills, pips). Text set in a signal colour goes
  // through tone(), which leans it toward the live theme foreground so it holds contrast on
  // both dark and light Omarchy themes.
  readonly property color readyColor: "#15805B"     // anodized emerald
  readonly property color emeraldColor: "#15805B"   // anodized emerald
  readonly property color cyanColor: "#3B74D4"      // steel cobalt
  readonly property color pauseColor: "#C27803"     // signal ochre
  readonly property color alertColor: "#D9411E"     // international signal vermilion
  readonly property color wellColor: "#132238"      // cobalt-slate frame well
  readonly property color inkColor: "#F2F4F0"       // alabaster ink on signal fills

  readonly property var frames: (hudState && hudState.frames) ? hudState.frames : []
  readonly property int frameCount: frames.length
  readonly property int activeIndex: frameCount === 0
    ? -1
    : (selectedIndex < 0 || selectedIndex >= frameCount ? frameCount - 1 : selectedIndex)
  readonly property var activeFrame: activeIndex >= 0 ? frames[activeIndex] : null
  readonly property int credentialAlerts: Number((hudState && hudState.credential_alerts) ? hudState.credential_alerts : 0)
  readonly property int overlayCount: (hudState && hudState.overlays) ? hudState.overlays.length : 0
  readonly property bool hasOverlays: overlayCount > 0
  readonly property bool hasAlert: credentialAlerts > 0 || (activeFrame && activeFrame.credential_flagged)

  // ---- Live activity & toast derived state ----------------------------------
  readonly property var activity: (hudState && hudState.activity && typeof hudState.activity === "object")
    ? hudState.activity
    : null
  readonly property bool activityLive: !!(activity
    && activity.active === true
    && (!activity.expires_at_ms || root.nowMs <= Number(activity.expires_at_ms)))
  readonly property bool activityBusy: activityLive && activity.busy === true
  readonly property string activityPhase: activity ? String(activity.phase || "").toLowerCase() : ""
  readonly property bool activityIsError: activityPhase === "error" || activityPhase === "failed"
  readonly property bool activityIsDone: activityPhase === "done" || activityPhase === "complete" || activityPhase === "completed" || activityPhase === "success"
  readonly property bool activityDoneOrError: !!(activity && (activityIsDone || activityIsError))

  readonly property string activityPhaseLabel: {
    if (!activity) return ""
    var lbl = String(activity.phase_label || "").trim()
    if (lbl !== "") return lbl
    var ph = String(activity.phase || "").trim()
    if (ph === "") return ""
    return ph.charAt(0).toUpperCase() + ph.slice(1)
  }
  readonly property string activityGoal: activity ? String(activity.goal || "").trim() : ""
  readonly property var activityRoute: (activity && activity.route && typeof activity.route === "object") ? activity.route : null
  readonly property string activityRouteFrom: activityRoute ? String(activityRoute.from || "").trim() : ""
  readonly property string activityRouteTo: activityRoute ? String(activityRoute.to || "").trim() : ""
  readonly property string activityRouteCurrent: activityRoute ? String(activityRoute.current || "").trim() : ""
  readonly property string activityRouteLabel: (activityRouteFrom !== "" && activityRouteTo !== "")
    ? (activityRouteFrom + " → " + activityRouteTo)
    : ""
  readonly property string activityDetail: activity ? String(activity.detail || activity.summary || "").trim() : ""
  readonly property string activityScope: activity ? String(activity.scope || "").trim() : ""
  readonly property int activityStepIndex: activity ? Math.max(0, Math.round(Number(activity.step_index || 0))) : 0
  readonly property int activityStepTotal: activity ? Math.max(0, Math.round(Number(activity.step_total || 0))) : 0
  readonly property real activityProgress: (activity
    && activity.progress !== undefined
    && activity.progress !== null
    && activity.progress !== ""
    && isFinite(Number(activity.progress)))
    ? Number(activity.progress)
    : -1
  readonly property bool activityHasDeterminateProgress: activityProgress >= 0 && activityProgress <= 1.0
  readonly property bool activityIndeterminate: activityBusy && activityProgress < 0
  readonly property string activityConfidenceText: activity ? formatConfidence(activity.confidence) : ""
  readonly property int activityLatencyMs: (activity && isFinite(Number(activity.latency_ms)))
    ? Math.max(0, Math.round(Number(activity.latency_ms)))
    : 0
  readonly property double activityElapsedMs: {
    if (!activity) return 0
    var started = Number(activity.started_at_ms || 0)
    var updated = Number(activity.updated_at_ms || 0)
    var explicitElapsed = Number(activity.elapsed_ms || 0)
    if (activityBusy && started > 0) return Math.max(0, root.nowMs - started)
    if (explicitElapsed > 0) return explicitElapsed
    if (updated > 0 && started > 0) return Math.max(0, updated - started)
    if (started > 0) return Math.max(0, root.nowMs - started)
    return 0
  }
  readonly property string activityElapsedText: (activityLive || activityDoneOrError) ? formatElapsed(activityElapsedMs) : ""
  readonly property var activityBreadcrumbs: {
    if (!activity || !Array.isArray(activity.breadcrumbs)) return []
    var out = []
    for (var i = 0; i < activity.breadcrumbs.length; i++) {
      var b = activity.breadcrumbs[i]
      var txt = ""
      if (typeof b === "string") txt = b.trim()
      else if (b && typeof b === "object") txt = String(b.label || b.title || b.text || "").trim()
      if (txt !== "") out.push(txt)
    }
    return out
  }
  readonly property string activityBreadcrumbTrail: activityBreadcrumbs.join(" › ")
  readonly property var activitySteps: (activity && Array.isArray(activity.steps)) ? activity.steps : []
  readonly property color activityColor: colorForPhase(activityPhase)

  readonly property var rawToast: (hudState && hudState.toast)
    ? hudState.toast
    : ((stageState && stageState.toast) ? stageState.toast : null)
  readonly property var activeToast: {
    if (!rawToast) return null
    if (typeof rawToast === "string") {
      var s = rawToast.trim()
      return s !== "" ? ({ text: s, tone: "info" }) : null
    }
    if (typeof rawToast !== "object") return null
    if (rawToast.active === false) return null
    var exp = Number(rawToast.expires_at_ms || 0)
    if (exp > 0 && root.nowMs > exp) return null
    var msg = String(rawToast.text || rawToast.message || rawToast.title || "").trim()
    if (msg === "") return null
    return rawToast
  }
  readonly property string activeToastText: activeToast
    ? String(activeToast.text || activeToast.message || activeToast.title || "").trim()
    : ""
  readonly property color activeToastColor: {
    if (!activeToast) return accent
    var t = String(activeToast.tone || activeToast.level || activeToast.kind || "").toLowerCase()
    if (t === "error" || t === "danger") return alertColor
    if (t === "warn" || t === "warning") return pauseColor
    if (t === "success" || t === "done" || t === "ok") return emeraldColor
    return accent
  }
  readonly property bool hasExpiringToast: !!(rawToast
    && typeof rawToast === "object"
    && Number(rawToast.expires_at_ms || 0) > 0
    && root.nowMs <= Number(rawToast.expires_at_ms))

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
    if (activityLive) return activityColor
    if (stageHidden) return dim
    if (agents.length > 0 && agents[0] && agents[0].color) return agents[0].color
    return readyColor
  }

  readonly property string heroBadgeText: {
    if (paused) return "Paused"
    if (credentialAlerts > 0) return "Alert"
    if (activityBusy) {
      if (activityStepIndex > 0 && activityStepTotal > 0) return "Step " + activityStepIndex + "/" + activityStepTotal
      return "Live"
    }
    if (activityLive && activityIsError) return "Failed"
    if (activityLive && activityIsDone) return "Done"
    if (stageHidden) return "Stage off"
    return ""
  }

  readonly property string statusSummary: {
    if (paused) return "Paused — you have control"
    if (credentialAlerts > 0) return "Credential alert · " + credentialAlerts + " flagged"
    if (activityBusy) {
      var ph = activityPhaseLabel !== "" ? activityPhaseLabel : "Acting"
      if (activityStepIndex > 0 && activityStepTotal > 0) ph += " · " + activityStepIndex + "/" + activityStepTotal
      if (activityElapsedText !== "") ph += " · " + activityElapsedText
      return ph
    }
    if (activityLive && activityIsError) {
      return "Action failed" + (activityElapsedText !== "" ? (" · " + activityElapsedText) : "")
    }
    if (activityLive && activityIsDone) {
      return "Action complete" + (activityElapsedText !== "" ? (" · " + activityElapsedText) : "")
    }
    if (stageHidden) return "Ready · Stage HUD hidden"
    if (agents.length === 1) return "Controlled by " + String(agents[0].name || "agent")
    if (agents.length > 1) return agents.length + " agents connected"
    if (frameCount > 0) return "Ready · " + frameCount + (frameCount === 1 ? " screenshot" : " screenshots")
    return "Ready"
  }

  readonly property string barLabelText: {
    if (paused) return showHostInBar ? ("Paused · " + shortHost) : "Pilot · Paused"
    if (credentialAlerts > 0) return showHostInBar ? ("Alert · " + shortHost) : "Pilot · Alert"
    if (activityBusy && showPhaseInBar) {
      if (activityRouteLabel !== "" && activityRouteLabel.length <= 24) {
        var rt = activityRouteLabel
        if (activityStepIndex > 0 && activityStepTotal > 0) rt += " " + activityStepIndex + "/" + activityStepTotal
        return "Pilot · " + rt
      }
      var ph = activityPhaseLabel !== "" ? activityPhaseLabel : "Acting"
      if (activityStepIndex > 0 && activityStepTotal > 0) ph += " " + activityStepIndex + "/" + activityStepTotal
      return "Pilot · " + ph
    }
    if (stageHidden && !activityBusy) {
      return showHostInBar ? ("Stage Off · " + shortHost) : "Pilot · Stage Off"
    }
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
    if (paused) lines.push("Status: Paused (human takeover)")
    else if (credentialAlerts > 0) lines.push("Status: Credential alert (" + credentialAlerts + " flagged)")
    else if (agents.length > 0) {
      var names = []
      for (var i = 0; i < agents.length; i++) names.push(String(agents[i].name || "agent"))
      lines.push("Agents: " + names.join(", "))
    } else if (!activityLive) {
      lines.push("Status: Ready (idle)")
    }

    if (activityLive && activity) {
      var phaseText = activityPhaseLabel !== "" ? activityPhaseLabel : (activityBusy ? "Acting" : "Ready")
      if (activityStepIndex > 0 && activityStepTotal > 0) {
        phaseText += " (" + activityStepIndex + "/" + activityStepTotal + ")"
      }
      if (activityElapsedText !== "") phaseText += " · " + activityElapsedText
      lines.push("Phase: " + phaseText)
      if (activityGoal !== "") lines.push("Goal: " + activityGoal)
      if (activityDetail !== "") lines.push("Detail: " + activityDetail)
      if (activityScope !== "") lines.push("Scope: " + activityScope)
    }

    if (stageHidden) lines.push("Stage HUD: Hidden (press s to show)")
    if (activeToastText !== "") lines.push("Notice: " + activeToastText)
    lines.push("Screenshots: " + frameCount + " · Overlays: " + overlayCount)
    lines.push("Left-click: menu · Right-click: pause/resume · Middle-click: clear")
    return lines.join("\n")
  }

  readonly property real maxBarLabelWidth: Style.space(196)
  readonly property real targetBarWidth: root.verticalBar
    ? -1
    : Math.min(Style.space(248), Math.max(Style.bar.iconSlot, Math.ceil(barRow.implicitWidth + Style.space(14))))
  property real barWidth: targetBarWidth
  Behavior on barWidth {
    enabled: !root.verticalBar
    NumberAnimation {
      duration: Style.duration(180)
      easing.type: Easing.Bezier
      easing.bezierCurve: Style.easeOut
    }
  }

  function alpha(c, a) { return Qt.rgba(c.r, c.g, c.b, a) }
  function tone(c) { return Qt.tint(c, root.alpha(root.foreground, 0.38)) }
  function pad2(n) { return n < 10 ? ("0" + n) : String(n) }

  function colorForPhase(phase) {
    var p = String(phase || "").toLowerCase()
    if (p === "error" || p === "failed") return root.alertColor
    if (p === "redact" || p === "redacting" || p === "paused" || p === "waiting") return root.pauseColor
    if (p === "act" || p === "acting" || p === "click" || p === "clicking" || p === "type" || p === "typing"
        || p === "scroll" || p === "scrolling" || p === "verify" || p === "verifying"
        || p === "done" || p === "complete" || p === "completed" || p === "success") {
      return root.emeraldColor
    }
    return root.cyanColor
  }

  function formatElapsed(ms) {
    var v = Number(ms || 0)
    if (!isFinite(v) || v <= 0) return ""
    if (v < 60000) return (v / 1000.0).toFixed(1) + "s"
    var mins = Math.floor(v / 60000)
    var secs = Math.floor((v % 60000) / 1000)
    return mins + "m " + secs + "s"
  }

  function formatConfidence(val) {
    if (val === undefined || val === null || val === "") return ""
    var n = Number(val)
    if (!isFinite(n) || n <= 0) return ""
    var pct = n <= 1.0 ? Math.round(n * 100) : Math.round(n)
    return Math.max(1, Math.min(100, pct)) + "%"
  }

  function stepStatusKind(step) {
    var s = String((step && step.status) ? step.status : "pending").toLowerCase()
    if (s === "done" || s === "completed" || s === "success" || s === "ok") return "done"
    if (s === "active" || s === "running" || s === "in_progress") return "active"
    if (s === "error" || s === "failed" || s === "fail") return "error"
    return "pending"
  }

  function formatStepMetrics(step) {
    if (!step) return ""
    var parts = []
    var rawMs = step.latency_ms !== undefined ? step.latency_ms
      : (step.ms !== undefined ? step.ms
        : (step.elapsed_ms !== undefined ? step.elapsed_ms : step.duration_ms))
    var ms = Number(rawMs)
    if (isFinite(ms) && ms > 0) parts.push(Math.round(ms) + "ms")
    var confStr = formatConfidence(step.confidence)
    if (confStr !== "") parts.push(confStr)
    return parts.join(" · ")
  }

  function runHudCmd(action) {
    // Prefer user override (~/.local/bin) before packaged (/usr/bin) so dev HUD scripts win.
    cmdProc.command = [
      "sh", "-c",
      'if [ -x "$1" ]; then exec "$1" "$3"; elif [ -x "$2" ]; then exec "$2" "$3"; fi',
      "sh", root.fallbackHudCmd, root.hudCmd, action
    ]
    cmdProc.running = false
    cmdProc.running = true
  }

  function togglePause() {
    root.paused = !root.paused
    runHudCmd("toggle-pause")
  }

  function toggleStage() {
    root.stageHidden = !root.stageHidden
    runHudCmd(root.stageHidden ? "stage-off" : "stage-on")
  }

  function clearOverlays() {
    root.lastStateRaw = ""
    root.hudState = Object.assign({}, root.hudState, {
      overlays: [],
      spotlight: false,
      expires_at_ms: 0,
      activity: { active: false, busy: false, phase: "idle" },
      toast: null,
      ripple: null
    })
    root.ttlRemainingSec = 0
    runHudCmd("clear")
  }

  function refreshAll() {
    root.nowMs = Date.now()
    stateFile.reload()
    stageFile.reload()
    controlFile.reload()
    agentsFile.reload()
    labelFile.reload()
    cmdFile.reload()
    root.reloadTick += 1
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
      root.nowMs = Date.now()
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

  function parseStage(raw) {
    var trimmed = String(raw || "").trim()
    if (!trimmed || trimmed === root.lastStageRaw) return
    try {
      var parsed = JSON.parse(trimmed)
      root.lastStageRaw = trimmed
      root.nowMs = Date.now()
      root.stageState = parsed || ({ hidden: false })
      root.stageHidden = !!(parsed && parsed.hidden === true)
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
    function toggleStage(): void { root.toggleStage() }
    function refresh(): void { root.refreshAll() }
    function isOpen(): string { return root.opened ? "open" : "closed" }
    function status(): string { return root.statusSummary }
    function activity(): string {
      return JSON.stringify({
        live: root.activityLive,
        busy: root.activityBusy,
        stageHidden: root.stageHidden,
        stage: root.stageState,
        activity: root.activity,
        toast: root.activeToast
      })
    }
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
    id: stageFile
    path: root.stagePath
    watchChanges: true
    printErrors: false
    onFileChanged: reload()
    onLoaded: root.parseStage(text())
    onLoadFailed: {
      if (root.lastStageRaw !== "") {
        root.lastStageRaw = ""
        root.stageState = ({ hidden: false })
        root.stageHidden = false
      }
    }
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
            else if (c.action === "toggle-stage") stageFile.reload()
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
    onExited: function() {
      stageFile.reload()
      stateFile.reload()
      controlFile.reload()
    }
  }

  // Light poll fallback so atomic os.replace() updates are never missed even if
  // inotify watched the replaced inode. 150ms during active runs, 800ms idle.
  Timer {
    id: syncTimer
    interval: (root.activityLive && (root.opened || root.bar !== null || root.visible))
      ? 150
      : ((root.opened || root.hasOverlays) ? 350 : 800)
    running: true
    repeat: true
    onTriggered: {
      stateFile.reload()
      stageFile.reload()
      controlFile.reload()
      agentsFile.reload()
      cmdFile.reload()
      if (root.activityLive || root.hasExpiringToast || (root.opened && root.agents.length > 0) || root.hasOverlays) {
        root.nowMs = Date.now()
      }
      var exp = Number((root.hudState && root.hudState.expires_at_ms) ? root.hudState.expires_at_ms : 0)
      if (exp > 0 && root.hasOverlays) {
        var rem = Math.max(0, Math.ceil((exp - root.nowMs) / 1000))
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
    active: root.opened || root.paused || root.credentialAlerts > 0 || root.activityBusy
    activeColor: root.paused
      ? root.pauseColor
      : (root.credentialAlerts > 0
        ? root.alertColor
        : (root.activityBusy ? root.activityColor : root.accent))
    tooltipText: root.barTooltipText
    fixedWidth: root.verticalBar ? -1 : root.barWidth
    fixedHeight: root.verticalBar ? Style.bar.iconSlot : -1

    onPressed: function(buttonCode) {
      if (buttonCode === Qt.RightButton) root.togglePause()
      else if (buttonCode === Qt.MiddleButton) root.clearOverlays()
      else root.toggle()
    }

    Item {
      anchors.fill: parent
      clip: true

      Row {
        id: barRow
        anchors.centerIn: parent
        spacing: Style.space(6)
        scale: button.pressScale
        opacity: (root.stageHidden && !root.paused && !root.activityBusy && root.credentialAlerts === 0) ? 0.78 : 1.0

        // Status pip inside viewfinder registration brackets. While an agent acts, the
        // brackets close in on the pip and release (a focus hunt), so "live" reads in the bar
        // without colour alone.
        Item {
          id: barMark
          width: Style.space(14)
          height: Style.space(14)
          anchors.verticalCenter: parent.verticalCenter

          property real hunt: 0.0
          readonly property real inset: Math.round(hunt * Style.space(2))
          readonly property real arm: Style.space(4)
          readonly property color markColor: root.activityBusy || root.paused || root.credentialAlerts > 0
            ? root.statusColor
            : root.alpha(root.barForeground, 0.55)

          SequentialAnimation on hunt {
            running: root.activityBusy && !Style.reduceMotion
            loops: Animation.Infinite
            NumberAnimation { from: 0.0; to: 1.0; duration: Style.duration(520); easing.type: Easing.OutCubic }
            NumberAnimation { from: 1.0; to: 0.0; duration: Style.duration(520); easing.type: Easing.InOutSine }
          }

          Item {
            anchors.fill: parent
            anchors.margins: barMark.inset
            Rectangle { x: 0; y: 0; width: barMark.arm; height: 1; color: barMark.markColor }
            Rectangle { x: 0; y: 0; width: 1; height: barMark.arm; color: barMark.markColor }
            Rectangle { x: parent.width - barMark.arm; y: 0; width: barMark.arm; height: 1; color: barMark.markColor }
            Rectangle { x: parent.width - 1; y: 0; width: 1; height: barMark.arm; color: barMark.markColor }
            Rectangle { x: 0; y: parent.height - 1; width: barMark.arm; height: 1; color: barMark.markColor }
            Rectangle { x: 0; y: parent.height - barMark.arm; width: 1; height: barMark.arm; color: barMark.markColor }
            Rectangle { x: parent.width - barMark.arm; y: parent.height - 1; width: barMark.arm; height: 1; color: barMark.markColor }
            Rectangle { x: parent.width - 1; y: parent.height - barMark.arm; width: 1; height: barMark.arm; color: barMark.markColor }
          }

          Rectangle {
            anchors.centerIn: parent
            width: Style.space(6)
            height: Style.space(6)
            radius: 1
            color: root.statusColor
            Behavior on color { ColorAnimation { duration: Style.duration(160) } }
          }
        }

        Text {
          id: barLabel
          visible: !root.verticalBar
          textFormat: Text.PlainText
          text: root.barLabelText
          width: Math.min(implicitWidth, root.maxBarLabelWidth)
          maximumLineCount: 1
          elide: Text.ElideRight
          color: root.paused
            ? root.tone(root.pauseColor)
            : (root.credentialAlerts > 0
              ? root.tone(root.alertColor)
              : (root.stageHidden && !root.activityBusy ? Qt.darker(root.barForeground, 1.28) : root.barForeground))
          font.family: root.fontFamily
          font.pixelSize: Style.font.bodySmall
          font.bold: root.paused || root.activityBusy || root.agents.length > 0 || root.credentialAlerts > 0
          anchors.verticalCenter: parent.verticalCenter
          renderType: Text.NativeRendering
        }

        Text {
          visible: !root.verticalBar && root.stageHidden && (root.activityBusy || root.paused || root.credentialAlerts > 0)
          textFormat: Text.PlainText
          text: "󰈉"
          color: Qt.darker(root.barForeground, 1.35)
          font.family: root.fontFamily
          font.pixelSize: Style.font.caption
          anchors.verticalCenter: parent.verticalCenter
          renderType: Text.NativeRendering
        }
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
    contentWidth: panel.fittedContentWidth(Style.space(448))
    contentHeight: panel.fittedContentHeight(panel.loadedContentHeight, Style.space(700))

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
      onTextKey: function(t, modifiers) {
        if (modifiers & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier)) return
        var k = String(t || "").toLowerCase()
        if (k === "p") root.togglePause()
        else if (k === "s") root.toggleStage()
        else if (k === "c") root.clearOverlays()
        else if (k === "r") root.refreshAll()
        else if (k === "o") {
          if (root.frameCount > 0) root.jumpLatest()
          else root.refreshAll()
        }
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

          // 1. Header Hero: PC name, live status badge, and Pause/Resume button
          PanelHero {
            id: hero
            width: parent.width
            title: root.displayHost
            detail: root.heroBadgeText
            meta: root.statusSummary
            foreground: root.foreground
            fontFamily: root.fontFamily

            iconComponent: Component {
              Item {
                implicitWidth: Style.space(28)
                implicitHeight: Style.space(28)
                width: implicitWidth
                height: implicitHeight

                Item {
                  id: heroMark
                  anchors.fill: parent
                  property real hunt: 0.0
                  readonly property real inset: Math.round(hunt * Style.space(3))
                  readonly property real arm: Style.space(7)

                  SequentialAnimation on hunt {
                    running: root.activityBusy && root.opened && !Style.reduceMotion
                    loops: Animation.Infinite
                    NumberAnimation { from: 0.0; to: 1.0; duration: Style.duration(560); easing.type: Easing.OutCubic }
                    NumberAnimation { from: 1.0; to: 0.0; duration: Style.duration(560); easing.type: Easing.InOutSine }
                  }

                  Rectangle {
                    anchors.fill: parent
                    anchors.margins: Style.space(3)
                    color: root.alpha(root.statusColor, root.activityBusy ? 0.16 : 0.10)
                  }

                  Item {
                    anchors.fill: parent
                    anchors.margins: heroMark.inset
                    Rectangle { x: 0; y: 0; width: heroMark.arm; height: 2; color: root.statusColor }
                    Rectangle { x: 0; y: 0; width: 2; height: heroMark.arm; color: root.statusColor }
                    Rectangle { x: parent.width - heroMark.arm; y: 0; width: heroMark.arm; height: 2; color: root.statusColor }
                    Rectangle { x: parent.width - 2; y: 0; width: 2; height: heroMark.arm; color: root.statusColor }
                    Rectangle { x: 0; y: parent.height - 2; width: heroMark.arm; height: 2; color: root.statusColor }
                    Rectangle { x: 0; y: parent.height - heroMark.arm; width: 2; height: heroMark.arm; color: root.statusColor }
                    Rectangle { x: parent.width - heroMark.arm; y: parent.height - 2; width: heroMark.arm; height: 2; color: root.statusColor }
                    Rectangle { x: parent.width - 2; y: parent.height - heroMark.arm; width: 2; height: heroMark.arm; color: root.statusColor }
                  }

                  Rectangle {
                    anchors.centerIn: parent
                    width: Style.space(8)
                    height: Style.space(8)
                    radius: 1
                    color: root.statusColor
                  }
                }
              }
            }

            trailingControl: Component {
              Button {
                text: root.paused ? "Resume" : "Pause"
                iconText: root.paused ? "󰐊" : "󰏤"
                bordered: true
                selected: root.paused
                foreground: root.paused ? root.tone(root.pauseColor) : root.foreground
                accent: root.paused ? root.pauseColor : root.accent
                fontFamily: root.fontFamily
                fontSize: Style.font.bodySmall
                tooltipText: root.paused
                  ? "Resume AI agents on this machine (Super+Shift+Esc / p)"
                  : "Freeze all AI agents on this machine (Super+Shift+Esc / p)"
                onClicked: root.togglePause()
              }
            }
          }

          // Quick Actions Row: Stage HUD toggle, Clear overlays, Refresh
          Flow {
            width: parent.width
            spacing: Style.space(6)

            Button {
              text: root.stageHidden ? "Show Stage HUD" : "Hide Stage HUD"
              iconText: root.stageHidden ? "󰈉" : "󰈈"
              bordered: true
              selected: root.stageHidden
              foreground: root.stageHidden ? root.tone(root.pauseColor) : root.foreground
              accent: root.stageHidden ? root.pauseColor : root.accent
              fontFamily: root.fontFamily
              fontSize: Style.font.bodySmall
              tooltipText: (root.stageHidden ? "Show" : "Hide") + " floating Stage HUD overlay (s)"
              onClicked: root.toggleStage()
            }

            Button {
              text: "Clear annotations"
              iconText: "󰅖"
              bordered: true
              opacity: root.hasOverlays ? 1.0 : 0.55
              foreground: root.foreground
              fontFamily: root.fontFamily
              fontSize: Style.font.bodySmall
              tooltipText: "Clear live screen annotations (c)"
              onClicked: root.clearOverlays()
            }

            Button {
              text: "Refresh"
              iconText: "󰑐"
              bordered: true
              foreground: root.foreground
              fontFamily: root.fontFamily
              fontSize: Style.font.bodySmall
              tooltipText: "Reload state, stage status, and screenshots (r)"
              onClicked: root.refreshAll()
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
              text: "Desktop frozen. Agents cannot take screenshots or click until you press Resume or Super+Shift+Esc."
              color: root.foreground
              font.family: root.fontFamily
              font.pixelSize: Style.font.bodySmall
              wrapMode: Text.WordWrap
            }
          }

          // 2b. Optional HUD toast notice when present and unexpired
          BorderSurface {
            visible: root.activeToast !== null
            width: parent.width
            implicitHeight: toastText.implicitHeight + Style.space(14)
            radius: Style.cornerRadius
            color: root.alpha(root.activeToastColor, 0.12)
            borderSpec: Border.controlSpec("normal", root.foreground, root.activeToastColor)

            Text {
              id: toastText
              textFormat: Text.PlainText
              anchors.left: parent.left
              anchors.right: parent.right
              anchors.verticalCenter: parent.verticalCenter
              anchors.margins: Style.space(10)
              text: root.activeToastText
              color: root.foreground
              font.family: root.fontFamily
              font.pixelSize: Style.font.bodySmall
              wrapMode: Text.WordWrap
              maximumLineCount: 3
              elide: Text.ElideRight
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

          // 4. Live Activity & Step Timeline Section
          Column {
            width: parent.width
            spacing: Style.space(8)

            Item {
              width: parent.width
              implicitHeight: Math.max(activityHeader.implicitHeight, activityHeaderMeta.implicitHeight)

              PanelSectionHeader {
                id: activityHeader
                anchors.left: parent.left
                anchors.verticalCenter: parent.verticalCenter
                text: "Live activity"
                foreground: root.foreground
                fontFamily: root.fontFamily
              }

              Text {
                id: activityHeaderMeta
                textFormat: Text.PlainText
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                text: {
                  if (root.activityLive) {
                    var parts = []
                    if (root.activityStepIndex > 0 && root.activityStepTotal > 0) {
                      parts.push(root.activityStepIndex + "/" + root.activityStepTotal)
                    }
                    if (root.activityElapsedText !== "") parts.push(root.activityElapsedText)
                    return parts.length > 0 ? parts.join(" · ") : (root.activityBusy ? "Active" : "Ready")
                  }
                  if (root.activityDoneOrError) {
                    return "Last run" + (root.activityElapsedText !== "" ? (" · " + root.activityElapsedText) : "")
                  }
                  return "Idle"
                }
                color: root.activityLive ? root.tone(root.activityColor) : root.dim
                font.family: root.fontFamily
                font.pixelSize: Style.font.caption
                font.bold: true
                font.features: { "tnum": 1 }
              }
            }

            BorderSurface {
              width: parent.width
              implicitHeight: activityCardCol.implicitHeight + Style.space(20)
              radius: Style.cornerRadius
              color: root.activityLive
                ? root.alpha(root.activityColor, root.activityBusy ? 0.11 : 0.07)
                : Style.normalFillFor(root.foreground, root.accent)
              borderSpec: Border.controlSpec(
                "normal",
                root.foreground,
                root.activityLive ? root.activityColor : (root.activityIsError ? root.alertColor : root.accent)
              )

              Column {
                id: activityCardCol
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.margins: Style.space(10)
                spacing: Style.space(8)

                // Idle banner (shown whenever activityLive is false)
                Item {
                  visible: !root.activityLive
                  width: parent.width
                  implicitHeight: Math.max(idleRow.implicitHeight, idleOutcomeText.implicitHeight)

                  Row {
                    id: idleRow
                    anchors.left: parent.left
                    anchors.right: idleOutcomeText.visible ? idleOutcomeText.left : parent.right
                    anchors.rightMargin: Style.space(8)
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: Style.space(8)

                    Rectangle {
                      width: Style.space(6)
                      height: Style.space(6)
                      radius: 1
                      color: root.stageHidden ? root.dim : root.readyColor
                      anchors.verticalCenter: parent.verticalCenter
                    }

                    Text {
                      textFormat: Text.PlainText
                      width: Math.max(0, parent.width - Style.space(15))
                      text: "Ready for the next command"
                      color: root.dim
                      font.family: root.fontFamily
                      font.pixelSize: Style.font.bodySmall
                      elide: Text.ElideRight
                      anchors.verticalCenter: parent.verticalCenter
                    }
                  }

                  Text {
                    id: idleOutcomeText
                    visible: root.activityDoneOrError
                    textFormat: Text.PlainText
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    text: root.activityIsError ? "✕ Last run failed" : "✓ Last run completed"
                    color: root.tone(root.activityIsError ? root.alertColor : root.emeraldColor)
                    font.family: root.fontFamily
                    font.pixelSize: Style.font.caption
                    font.bold: true
                  }
                }

                // Active header row (shown when activityLive is true)
                Item {
                  visible: root.activityLive
                  width: parent.width
                  implicitHeight: Math.max(livePhaseRow.implicitHeight, liveRightRow.implicitHeight)

                  Row {
                    id: livePhaseRow
                    anchors.left: parent.left
                    anchors.right: liveRightRow.left
                    anchors.rightMargin: Style.space(8)
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: Style.space(6)

                    // Live phase indicator glyph / pulsing dot
                    Item {
                      width: Style.space(12)
                      height: Style.space(12)
                      anchors.verticalCenter: parent.verticalCenter

                      Text {
                        visible: !root.activityBusy && root.activityIsDone
                        textFormat: Text.PlainText
                        anchors.centerIn: parent
                        text: "✓"
                        color: root.tone(root.emeraldColor)
                        font.family: root.fontFamily
                        font.pixelSize: Style.font.bodySmall
                        font.bold: true
                      }

                      Text {
                        visible: !root.activityBusy && root.activityIsError
                        textFormat: Text.PlainText
                        anchors.centerIn: parent
                        text: "✕"
                        color: root.tone(root.alertColor)
                        font.family: root.fontFamily
                        font.pixelSize: Style.font.bodySmall
                        font.bold: true
                      }

                      Rectangle {
                        id: cardPulseDot
                        visible: root.activityBusy || (!root.activityIsDone && !root.activityIsError)
                        anchors.centerIn: parent
                        width: Style.space(7)
                        height: Style.space(7)
                        radius: 1
                        color: root.activityColor

                        SequentialAnimation {
                          running: root.activityBusy && root.opened && !Style.reduceMotion
                          loops: Animation.Infinite
                          NumberAnimation { target: cardPulseDot; property: "opacity"; from: 1.0; to: 0.45; duration: Style.duration(550); easing.type: Easing.InOutSine }
                          NumberAnimation { target: cardPulseDot; property: "opacity"; from: 0.45; to: 1.0; duration: Style.duration(550); easing.type: Easing.InOutSine }
                        }
                      }
                    }

                    Text {
                      textFormat: Text.PlainText
                      width: Math.max(0, Math.min(implicitWidth, livePhaseRow.width - Style.space(18)))
                      text: {
                        var ph = root.activityPhaseLabel !== "" ? root.activityPhaseLabel : (root.activityBusy ? "Acting" : "Ready")
                        if (root.activityStepIndex > 0 && root.activityStepTotal > 0) {
                          ph += " · " + root.activityStepIndex + "/" + root.activityStepTotal
                        }
                        return ph
                      }
                      color: root.tone(root.activityColor)
                      font.family: root.fontFamily
                      font.pixelSize: Style.font.body
                      font.bold: true
                      font.features: { "tnum": 1 }
                      elide: Text.ElideRight
                      anchors.verticalCenter: parent.verticalCenter
                    }
                  }

                  Row {
                    id: liveRightRow
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: Style.space(6)

                    BorderSurface {
                      visible: root.activityScope !== ""
                      implicitWidth: Math.min(Style.space(132), scopeBadgeText.implicitWidth + Style.space(10))
                      implicitHeight: scopeBadgeText.implicitHeight + Style.space(4)
                      radius: Style.cornerRadius
                      color: root.alpha(root.activityColor, 0.14)
                      borderSpec: Border.controlSpec("normal", root.foreground, root.activityColor)
                      anchors.verticalCenter: parent.verticalCenter

                      Text {
                        id: scopeBadgeText
                        textFormat: Text.PlainText
                        anchors.centerIn: parent
                        width: Math.min(implicitWidth, Style.space(122))
                        text: root.activityScope
                        color: root.foreground
                        font.family: root.fontFamily
                        font.pixelSize: Style.font.caption
                        font.bold: true
                        elide: Text.ElideRight
                      }
                    }

                    Text {
                      visible: root.activityElapsedText !== ""
                      textFormat: Text.PlainText
                      text: root.activityElapsedText
                      color: root.dim
                      font.family: root.fontFamily
                      font.pixelSize: Style.font.caption
                      font.bold: true
                      font.features: { "tnum": 1 }
                      anchors.verticalCenter: parent.verticalCenter
                    }
                  }
                }

                // Hairline separator before last-run summary when idle
                Rectangle {
                  visible: !root.activityLive && root.activityDoneOrError
                  width: parent.width
                  height: 1
                  color: root.alpha(root.foreground, 0.08)
                }

                // Shared details / progress / breadcrumbs / steps column (live OR recent done/error summary)
                Column {
                  visible: root.activityLive || root.activityDoneOrError
                  width: parent.width
                  spacing: Style.space(7)
                  opacity: root.activityLive ? 1.0 : 0.88

                  // Route Strip (From → Current → To)
                  BorderSurface {
                    visible: root.activityRouteLabel !== ""
                    width: parent.width
                    implicitHeight: routeBarText.implicitHeight + Style.space(8)
                    radius: Style.cornerRadius
                    color: root.alpha(root.cyanColor, 0.12)
                    borderSpec: Border.controlSpec("normal", root.foreground, root.cyanColor)

                    Text {
                      id: routeBarText
                      textFormat: Text.PlainText
                      anchors.left: parent.left
                      anchors.right: parent.right
                      anchors.verticalCenter: parent.verticalCenter
                      anchors.margins: Style.space(8)
                      text: (root.activityRouteCurrent !== ""
                        && root.activityRouteCurrent.toLowerCase() !== root.activityRouteFrom.toLowerCase()
                        && root.activityRouteCurrent.toLowerCase() !== root.activityRouteTo.toLowerCase())
                        ? (root.activityRouteFrom + " › " + root.activityRouteCurrent + " → " + root.activityRouteTo)
                        : root.activityRouteLabel
                      color: root.foreground
                      font.family: root.fontFamily
                      font.pixelSize: Style.font.caption
                      font.bold: true
                      elide: Text.ElideMiddle
                    }
                  }

                  // Goal
                  Text {
                    visible: root.activityGoal !== ""
                    textFormat: Text.PlainText
                    width: parent.width
                    text: root.activityGoal
                    color: root.foreground
                    font.family: root.fontFamily
                    font.pixelSize: Style.font.bodySmall
                    font.bold: true
                    wrapMode: Text.WordWrap
                    maximumLineCount: 2
                    elide: Text.ElideRight
                  }

                  // Detail / last summary
                  Text {
                    visible: root.activityDetail !== ""
                    textFormat: Text.PlainText
                    width: parent.width
                    text: root.activityDetail
                    color: root.dim
                    font.family: root.fontFamily
                    font.pixelSize: Style.font.bodySmall
                    wrapMode: Text.WordWrap
                    maximumLineCount: 3
                    elide: Text.ElideRight
                  }

                  // Confidence & latency chips
                  Row {
                    visible: root.activityConfidenceText !== "" || root.activityLatencyMs > 0 || (!root.activityLive && root.activityScope !== "")
                    width: parent.width
                    spacing: Style.space(6)

                    BorderSurface {
                      visible: !root.activityLive && root.activityScope !== ""
                      implicitWidth: Math.min(Style.space(132), idleScopeText.implicitWidth + Style.space(10))
                      implicitHeight: idleScopeText.implicitHeight + Style.space(4)
                      radius: Style.cornerRadius
                      color: root.alpha(root.foreground, 0.06)
                      borderSpec: Border.controlSpec("normal", root.foreground, root.accent)

                      Text {
                        id: idleScopeText
                        textFormat: Text.PlainText
                        anchors.centerIn: parent
                        width: Math.min(implicitWidth, Style.space(122))
                        text: root.activityScope
                        color: root.dim
                        font.family: root.fontFamily
                        font.pixelSize: Style.font.caption
                        elide: Text.ElideRight
                      }
                    }

                    BorderSurface {
                      visible: root.activityConfidenceText !== ""
                      implicitWidth: confChipText.implicitWidth + Style.space(10)
                      implicitHeight: confChipText.implicitHeight + Style.space(4)
                      radius: Style.cornerRadius
                      color: root.alpha(root.emeraldColor, 0.12)
                      borderSpec: Border.controlSpec("normal", root.foreground, root.emeraldColor)

                      Text {
                        id: confChipText
                        textFormat: Text.PlainText
                        anchors.centerIn: parent
                        text: root.activityConfidenceText + " confidence"
                        color: root.foreground
                        font.family: root.fontFamily
                        font.pixelSize: Style.font.caption
                        font.bold: true
                        font.features: { "tnum": 1 }
                      }
                    }

                    BorderSurface {
                      visible: root.activityLatencyMs > 0
                      implicitWidth: latChipText.implicitWidth + Style.space(10)
                      implicitHeight: latChipText.implicitHeight + Style.space(4)
                      radius: Style.cornerRadius
                      color: root.alpha(root.foreground, 0.06)
                      borderSpec: Border.controlSpec("normal", root.foreground, root.accent)

                      Text {
                        id: latChipText
                        textFormat: Text.PlainText
                        anchors.centerIn: parent
                        text: root.activityLatencyMs + " ms"
                        color: root.dim
                        font.family: root.fontFamily
                        font.pixelSize: Style.font.caption
                        font.bold: true
                        font.features: { "tnum": 1 }
                      }
                    }
                  }

                  // Smooth progress track (determinate 0..1 or animated indeterminate)
                  Rectangle {
                    id: progressTrack
                    visible: root.activityLive && (root.activityHasDeterminateProgress || root.activityIndeterminate || root.activityDoneOrError)
                    width: parent.width
                    height: Style.space(3)
                    radius: 0
                    color: root.alpha(root.foreground, 0.12)
                    clip: true

                    // Determinate fill
                    Rectangle {
                      visible: !root.activityIndeterminate
                      anchors.left: parent.left
                      anchors.top: parent.top
                      anchors.bottom: parent.bottom
                      radius: parent.radius
                      color: root.activityColor
                      width: {
                        var p = root.activityHasDeterminateProgress
                          ? root.activityProgress
                          : (root.activityIsDone || root.activityIsError ? 1.0 : 0.0)
                        return Math.round(parent.width * Math.max(0, Math.min(1, p)))
                      }
                      Behavior on width {
                        NumberAnimation {
                          duration: Style.duration(180)
                          easing.type: Easing.Bezier
                          easing.bezierCurve: Style.easeOut
                        }
                      }
                    }

                    // Indeterminate animated sweep (when busy && progress < 0)
                    Rectangle {
                      id: indeterminateBar
                      property real sweepProgress: 0.0
                      visible: root.activityIndeterminate
                      anchors.top: parent.top
                      anchors.bottom: parent.bottom
                      width: Math.max(Style.space(44), Math.round(progressTrack.width * 0.34))
                      radius: parent.radius
                      color: root.activityColor
                      opacity: Style.reduceMotion ? 0.55 : 0.92
                      x: Style.reduceMotion
                        ? Math.round((progressTrack.width - width) / 2)
                        : Math.round(-width + (progressTrack.width + width) * sweepProgress)

                      SequentialAnimation {
                        running: root.activityIndeterminate && root.opened && !Style.reduceMotion
                        loops: Animation.Infinite
                        NumberAnimation {
                          target: indeterminateBar
                          property: "sweepProgress"
                          from: 0.0
                          to: 1.0
                          duration: Style.duration(1050)
                          easing.type: Easing.InOutSine
                        }
                      }
                    }
                  }

                  // Breadcrumb trail (e.g. United Nations › Geography)
                  BorderSurface {
                    visible: root.activityBreadcrumbs.length > 0
                    width: parent.width
                    implicitHeight: breadcrumbText.implicitHeight + Style.space(10)
                    radius: Style.cornerRadius
                    color: root.alpha(root.foreground, 0.05)
                    borderSpec: Border.controlSpec("normal", root.foreground, root.accent)

                    Text {
                      id: breadcrumbText
                      textFormat: Text.PlainText
                      anchors.left: parent.left
                      anchors.right: parent.right
                      anchors.verticalCenter: parent.verticalCenter
                      anchors.leftMargin: Style.space(8)
                      anchors.rightMargin: Style.space(8)
                      text: root.activityBreadcrumbTrail
                      color: root.foreground
                      opacity: 0.88
                      font.family: root.fontFamily
                      font.pixelSize: Style.font.caption
                      wrapMode: Text.WordWrap
                      maximumLineCount: 2
                      elide: Text.ElideRight
                    }
                  }

                  // Compact Step Timeline (activity.steps)
                  Column {
                    visible: root.activitySteps.length > 0
                    width: parent.width
                    spacing: Style.space(5)

                    Rectangle {
                      width: parent.width
                      height: 1
                      color: root.alpha(root.foreground, 0.08)
                    }

                    Repeater {
                      model: root.activitySteps

                      Item {
                        id: stepRow
                        required property var modelData
                        required property int index

                        readonly property string statusKind: root.stepStatusKind(modelData)
                        readonly property bool isDone: statusKind === "done"
                        readonly property bool isActive: statusKind === "active"
                        readonly property bool isError: statusKind === "error"
                        readonly property string stepLabel: modelData
                          ? String(modelData.label || modelData.title || modelData.name || modelData.phase_label || ("Step " + (index + 1)))
                          : ""
                        readonly property string stepDetail: modelData
                          ? String(modelData.detail || modelData.summary || modelData.description || "").trim()
                          : ""
                        readonly property string stepMetrics: root.formatStepMetrics(modelData)

                        width: parent.width
                        implicitHeight: Math.max(stepIconBox.implicitHeight, stepTextCol.implicitHeight)

                        // Vertical timeline connector line to next step
                        Rectangle {
                          visible: stepRow.index < root.activitySteps.length - 1
                          x: stepIconBox.x + (stepIconBox.width - width) / 2
                          y: stepIconBox.y + stepIconBox.height - Style.space(1)
                          width: 1
                          height: Math.max(0, stepRow.height - stepIconBox.height + Style.space(5))
                          color: root.alpha(root.foreground, 0.14)
                        }

                        // Step status icon slot
                        Item {
                          id: stepIconBox
                          anchors.left: parent.left
                          anchors.top: parent.top
                          width: Style.space(14)
                          height: Style.space(15)
                          implicitWidth: width
                          implicitHeight: height

                          Text {
                            visible: stepRow.isDone
                            textFormat: Text.PlainText
                            anchors.centerIn: parent
                            text: "✓"
                            color: root.tone(root.emeraldColor)
                            font.family: root.fontFamily
                            font.pixelSize: Style.font.caption
                            font.bold: true
                          }

                          Text {
                            visible: stepRow.isError
                            textFormat: Text.PlainText
                            anchors.centerIn: parent
                            text: "✕"
                            color: root.tone(root.alertColor)
                            font.family: root.fontFamily
                            font.pixelSize: Style.font.caption
                            font.bold: true
                          }

                          Text {
                            visible: !stepRow.isDone && !stepRow.isActive && !stepRow.isError
                            textFormat: Text.PlainText
                            anchors.centerIn: parent
                            text: "·"
                            color: root.dim
                            font.family: root.fontFamily
                            font.pixelSize: Style.font.bodySmall
                            font.bold: true
                          }

                          Rectangle {
                            id: stepActiveDot
                            visible: stepRow.isActive
                            anchors.centerIn: parent
                            width: Style.space(6)
                            height: Style.space(6)
                            radius: 1
                            color: root.cyanColor

                            SequentialAnimation {
                              running: stepRow.isActive && root.opened && !Style.reduceMotion
                              loops: Animation.Infinite
                              NumberAnimation { target: stepActiveDot; property: "opacity"; from: 1.0; to: 0.4; duration: Style.duration(520); easing.type: Easing.InOutSine }
                              NumberAnimation { target: stepActiveDot; property: "opacity"; from: 0.4; to: 1.0; duration: Style.duration(520); easing.type: Easing.InOutSine }
                            }
                          }
                        }

                        // Step label + optional concise detail
                        Column {
                          id: stepTextCol
                          anchors.left: stepIconBox.right
                          anchors.leftMargin: Style.space(6)
                          anchors.right: stepMetricsText.visible ? stepMetricsText.left : parent.right
                          anchors.rightMargin: Style.space(6)
                          anchors.top: parent.top
                          spacing: Style.space(1)

                          Text {
                            textFormat: Text.PlainText
                            width: parent.width
                            text: stepRow.stepLabel
                            color: stepRow.isError
                              ? root.tone(root.alertColor)
                              : (stepRow.isActive || stepRow.isDone ? root.foreground : root.dim)
                            font.family: root.fontFamily
                            font.pixelSize: Style.font.bodySmall
                            font.bold: stepRow.isActive || stepRow.isError
                            elide: Text.ElideRight
                          }

                          Text {
                            visible: stepRow.stepDetail !== ""
                            textFormat: Text.PlainText
                            width: parent.width
                            text: stepRow.stepDetail
                            color: root.dim
                            font.family: root.fontFamily
                            font.pixelSize: Style.font.caption
                            elide: Text.ElideRight
                            maximumLineCount: 1
                          }
                        }

                        // Step latency & confidence
                        Text {
                          id: stepMetricsText
                          visible: stepRow.stepMetrics !== ""
                          textFormat: Text.PlainText
                          anchors.right: parent.right
                          anchors.top: parent.top
                          text: stepRow.stepMetrics
                          color: stepRow.isError ? root.tone(root.alertColor) : (stepRow.isActive ? root.tone(root.cyanColor) : root.dim)
                          font.family: root.fontFamily
                          font.pixelSize: Style.font.caption
                          font.features: { "tnum": 1 }
                        }
                      }
                    }
                  }
                }
              }
            }
          }

          PanelSeparator {
            foreground: root.foreground
          }

          // 5. Connected Agents Section
          Column {
            width: parent.width
            spacing: Style.space(8)

            PanelSectionHeader {
              text: "Connected agents (" + root.agents.length + ")"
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
                  id: agentCard
                  required property var modelData
                  readonly property color agentCol: String(modelData.color || "#3B74D4")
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
                        width: Style.space(7)
                        height: Style.space(7)
                        radius: 1
                        color: agentCard.agentCol
                        anchors.verticalCenter: parent.verticalCenter
                      }

                      Text {
                        id: agentNameText
                        textFormat: Text.PlainText
                        text: String(agentCard.modelData.name || "agent")
                        color: root.foreground
                        font.family: root.fontFamily
                        font.pixelSize: Style.font.body
                        font.bold: true
                        elide: Text.ElideRight
                      }

                      Text {
                        visible: String(agentCard.modelData.scope || "").length > 0
                        textFormat: Text.PlainText
                        text: "· " + String(agentCard.modelData.scope || "")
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
                      text: agentCard.recentlyActive ? "acting" : "connected"
                      color: agentCard.recentlyActive ? root.tone(agentCard.agentCol) : root.dim
                      font.family: root.fontFamily
                      font.pixelSize: Style.font.caption
                      font.bold: agentCard.recentlyActive
                    }
                  }
                }
              }
            }
          }

          PanelSeparator {
            foreground: root.foreground
          }

          // 6. Screenshot Preview & Audit Inspector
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
                text: "Screenshots and audit"
                foreground: root.foreground
                fontFamily: root.fontFamily
              }

              Text {
                id: shotsCounter
                textFormat: Text.PlainText
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                text: root.frameCount > 0
                  ? (root.pad2(root.activeIndex + 1) + " / " + root.pad2(root.frameCount))
                  : "None yet"
                color: root.dim
                font.family: root.fontFamily
                font.pixelSize: Style.font.caption
                font.bold: true
                font.features: { "tnum": 1 }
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
                color: root.wellColor
                border.color: (root.activeFrame && root.activeFrame.credential_flagged)
                  ? root.alertColor
                  : root.alpha(root.foreground, 0.18)
                border.width: (root.activeFrame && root.activeFrame.credential_flagged) ? 2 : 1
                clip: true

                Image {
                  anchors.fill: parent
                  anchors.margins: 1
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
                  color: root.alpha(root.wellColor, 0.9)

                  Text {
                    id: stepBadgeText
                    textFormat: Text.PlainText
                    anchors.centerIn: parent
                    text: root.activeFrame ? ("Step " + root.activeFrame.step_num) : ""
                    color: root.inkColor
                    font.family: root.fontFamily
                    font.pixelSize: Style.font.caption
                    font.bold: true
                    font.features: { "tnum": 1 }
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
                  color: (root.activeFrame && root.activeFrame.credential_flagged) ? root.alertColor : root.emeraldColor

                  Text {
                    id: auditBadgeText
                    textFormat: Text.PlainText
                    anchors.centerIn: parent
                    text: (root.activeFrame && root.activeFrame.credential_flagged)
                      ? "REDACTED · ROTATE"
                      : "AUDIT SAFE"
                    color: "#FFFFFF"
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
                  font.features: { "tnum": 1 }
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
                    width: Style.space(6)
                    height: Style.space(6)
                    radius: 1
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
                  font.features: { "tnum": 1 }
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
                  text: "Previous"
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

          // 7. Scrollable History List (click any step to inspect)
          Column {
            visible: root.frameCount > 1
            width: parent.width
            spacing: Style.space(6)

            PanelSeparator {
              foreground: root.foreground
            }

            PanelSectionHeader {
              text: "History"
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
                      width: Style.space(6)
                      height: Style.space(6)
                      radius: 1
                      color: (rowSurface.itemData && rowSurface.itemData.credential_flagged) ? root.alertColor : root.readyColor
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
                        text: rowSurface.itemData ? ("#" + rowSurface.itemData.step_num + " · " + String(rowSurface.itemData.title || "Screenshot")) : ""
                        color: root.foreground
                        font.family: root.fontFamily
                        font.pixelSize: Style.font.bodySmall
                        font.bold: rowSurface.isSelected
                        elide: Text.ElideRight
                      }

                      Text {
                        textFormat: Text.PlainText
                        width: parent.width
                        text: {
                          if (!rowSurface.itemData) return ""
                          var parts = []
                          if (rowSurface.itemData.agent) parts.push(String(rowSurface.itemData.agent))
                          if (rowSurface.itemData.summary) parts.push(String(rowSurface.itemData.summary))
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
                      text: rowSurface.itemData ? String(rowSurface.itemData.timestamp || "").replace(" UTC", "") : ""
                      color: root.dim
                      font.family: root.fontFamily
                      font.pixelSize: Style.font.caption
                      font.features: { "tnum": 1 }
                    }
                  }

                  MouseArea {
                    id: rowMouse
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: root.selectFrame(rowSurface.frameIdx)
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
            text: "s Stage HUD · p Pause · c Clear · r Refresh · ←/→ Scrub · Esc Close"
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
