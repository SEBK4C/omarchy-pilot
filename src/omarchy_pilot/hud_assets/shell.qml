import QtQuick
import Quickshell
import Quickshell.Io
import Quickshell.Wayland

// Full-screen CLICK-THROUGH live annotation, activity & click-ripple overlay for Omarchy Pilot.
// Persistent bar controls (host badge, connected agents, Pause/Resume, frame history) live in
// the native Omarchy top-bar widget (`k4c.omarchy-pilot`). This stage overlay stays unmapped and
// zero-cost when idle (or hidden via stage.json), and completely click-through (`mask: Region {}`)
// whenever live elements are visible.
ShellRoot {
    id: root

    property string hudDir: Quickshell.env("HUD_DIR")
        ? Quickshell.env("HUD_DIR")
        : (Quickshell.env("HOME") + "/.local/state/omarchy-pilot-hud")
    property string statePath: root.hudDir + "/state.json"
    property string cmdPath: root.hudDir + "/cmd.json"
    property string stagePath: root.hudDir + "/stage.json"
    property string controlPath: root.hudDir + "/control.json"
    // Packaged installs set OMARCHY_PILOT_HUD_CMD=/usr/bin/omarchy-pilot-hud-cmd in the unit.
    property string hudCmd: Quickshell.env("OMARCHY_PILOT_HUD_CMD")
        ? Quickshell.env("OMARCHY_PILOT_HUD_CMD")
        : (Quickshell.env("HOME") + "/.local/bin/omarchy-pilot-hud-cmd")

    property double nowMs: Date.now()
    property bool initialStateLoaded: false
    property bool initialCmdLoaded: false
    property bool stageHidden: false
    property bool paused: false

    property string lastStateRaw: ""
    property string lastStageRaw: ""
    property string lastControlRaw: ""
    property string lastCmdTs: ""
    property string lastRippleTs: ""
    property string lastToastKey: ""

    property real rippleX: 0
    property real rippleY: 0
    property string rippleColor: "#3B82F6"
    property bool rippleActive: false
    property string rippleLabel: ""
    property real rippleConfidence: -1
    property real rippleLatencyMs: -1
    property bool rippleMetaActive: false

    property double toastEffectiveExpiryMs: 0
    property real toastSlideOffset: 0
    property real toastEnterOpacity: 1.0

    property double lastActivityStartedMs: 0
    property double activityFrozenMs: -1
    property bool lastActivityBusy: false

    property real overlayOpacity: 1.0
    property int reloadTick: 0
    property var hudState: ({
        spotlight: false,
        overlays: [],
        expires_at_ms: 0,
        activity: { active: false, busy: false, phase: "idle" },
        stage_card: null,
        toast: null,
        ripple: null
    })

    // ---- Formatting & color helpers -----------------------------------------
    function safeColor(val, fallback) {
        var s = String(val || "").trim()
        if (/^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/.test(s)) return s
        return fallback
    }

    function phaseColorHex(phase) {
        var p = String(phase || "").toLowerCase().trim()
        if (p === "capturing") return "#7dcfff"
        if (p === "redacting") return "#10b981"
        if (p === "locating") return "#7aa2f7"
        if (p === "clicking") return "#10b981"
        if (p === "typing") return "#bb9af7"
        if (p === "waiting") return "#f59e0b"
        if (p === "backtracking") return "#f97316"
        if (p === "auditing") return "#06b6d4"
        if (p === "done" || p === "success") return "#10b981"
        if (p === "error" || p === "failed" || p === "paused") return "#f7768e"
        return "#7dcfff"
    }

    function phaseDisplayLabel(act, isPaused, effPhase) {
        if (isPaused) return "Paused"
        if (act && String(act.phase_label || "").trim().length > 0) {
            return String(act.phase_label).trim()
        }
        var p = String(effPhase || "idle").trim()
        if (!p) return "Idle"
        return p.charAt(0).toUpperCase() + p.slice(1)
    }

    function formatConfidence(val) {
        if (val === null || val === undefined || val === "") return ""
        var n = Number(val)
        if (isNaN(n) || n <= 0) return ""
        var pct = n <= 1.0 ? Math.round(n * 100) : Math.round(n)
        return Math.min(100, Math.max(0, pct)) + "%"
    }

    function confidenceColorHex(val) {
        var n = Number(val)
        var pct = n <= 1.0 ? n * 100 : n
        if (pct >= 80) return "#10b981"
        if (pct >= 55) return "#f59e0b"
        return "#f7768e"
    }

    function formatLatency(val) {
        if (val === null || val === undefined || val === "") return ""
        var n = Number(val)
        if (isNaN(n) || n <= 0) return ""
        return n < 10000 ? (Math.round(n) + "ms") : ((n / 1000.0).toFixed(1) + "s")
    }

    function formatElapsed(ms) {
        var m = Math.max(0, Number(ms || 0))
        if (m < 60000) return (m / 1000.0).toFixed(1) + "s"
        var mins = Math.floor(m / 60000)
        var secs = Math.floor((m % 60000) / 1000)
        return mins + "m" + (secs < 10 ? "0" : "") + secs + "s"
    }

    function formatBreadcrumbs(arr) {
        if (!Array.isArray(arr) || arr.length === 0) return ""
        var clean = []
        for (var i = 0; i < arr.length; i++) {
            var s = String(arr[i] || "").trim()
            if (s.length > 0) clean.push(s)
        }
        if (clean.length === 0) return ""
        if (clean.length <= 4) return clean.join(" › ")
        return clean[0] + " › … › " + clean.slice(clean.length - 2).join(" › ")
    }

    function formatMetrics(m) {
        if (m === null || m === undefined) return ""
        if (typeof m === "string") return m.trim()
        if (Array.isArray(m)) {
            var items = []
            for (var i = 0; i < m.length; i++) {
                var s = String(m[i] || "").trim()
                if (s.length > 0) items.push(s)
            }
            return items.join(" · ")
        }
        if (typeof m !== "object") return ""
        if (m.label || m.summary || m.text) return String(m.label || m.summary || m.text).trim()
        var parts = []
        var tok = (m.llm_tokens !== undefined ? m.llm_tokens : (m.llm_tok !== undefined ? m.llm_tok : (m.output_tokens !== undefined ? m.output_tokens : m.tokens)))
        if (tok !== undefined && tok !== null) {
            parts.push(String(tok) + ((m.llm_tokens !== undefined || m.llm_tok !== undefined || m.output_tokens !== undefined) ? " LLM tok" : " tok"))
        }
        var sph = (m.sec_per_hop !== undefined ? m.sec_per_hop : (m.s_per_hop !== undefined ? m.s_per_hop : m.hop_s))
        if (sph !== undefined && sph !== null) {
            parts.push(Number(sph).toFixed(2) + "s/hop")
        } else if (m.ms_per_hop !== undefined && m.ms_per_hop !== null) {
            parts.push((Number(m.ms_per_hop) / 1000.0).toFixed(2) + "s/hop")
        } else if (m.mean_ms !== undefined && m.mean_ms !== null && Number(m.mean_ms) > 0) {
            parts.push((Number(m.mean_ms) / 1000.0).toFixed(2) + "s/hop")
        }
        if (m.hops !== undefined && m.hops !== null) {
            parts.push(String(m.hops) + " hops")
        }
        if (m.backtracks !== undefined && m.backtracks !== null && Number(m.backtracks) > 0) {
            parts.push(String(m.backtracks) + " backtracks")
        }
        if (m.cost_usd !== undefined && m.cost_usd !== null) {
            parts.push("$" + Number(m.cost_usd).toFixed(4))
        }
        if (parts.length === 0) {
            var keys = Object.keys(m)
            for (var k = 0; k < keys.length && parts.length < 2; k++) {
                var val = m[keys[k]]
                if (val !== null && val !== undefined && typeof val !== "object") {
                    parts.push(keys[k] + ": " + String(val))
                }
            }
        }
        return parts.join(" · ")
    }

    function stepStatusKey(item) {
        if (item === null || item === undefined) return "pending"
        var s = (typeof item === "string") ? item : String(item.status || item.state || "pending")
        s = s.toLowerCase().trim()
        if (s === "done" || s === "ok" || s === "completed" || s === "pass") return "done"
        if (s === "active" || s === "running" || s === "busy" || s === "current") return "active"
        if (s === "error" || s === "failed" || s === "fail") return "error"
        return "pending"
    }

    // ---- Derived state properties -------------------------------------------
    readonly property var overlaysList: (hudState && Array.isArray(hudState.overlays)) ? hudState.overlays : []
    readonly property int overlayCount: overlaysList.length
    readonly property bool hasOverlays: overlayCount > 0

    readonly property var activityObj: (hudState && hudState.activity && typeof hudState.activity === "object")
        ? hudState.activity
        : null
    readonly property bool activityActive: !!(
        activityObj &&
        activityObj.active === true &&
        (!activityObj.expires_at_ms || Number(activityObj.expires_at_ms) <= 0 || root.nowMs <= Number(activityObj.expires_at_ms))
    )
    readonly property string activityRawPhase: activityObj ? String(activityObj.phase || "idle").toLowerCase().trim() : "idle"
    readonly property string effectivePhase: (root.paused && root.activityActive) ? "paused" : root.activityRawPhase
    readonly property bool activityBusy: !!(
        root.activityActive &&
        activityObj.busy === true &&
        !root.paused &&
        root.effectivePhase !== "done" &&
        root.effectivePhase !== "error" &&
        root.effectivePhase !== "paused"
    )
    readonly property color phaseColor: safeColor(phaseColorHex(root.effectivePhase), "#7dcfff")
    readonly property string activityAgentName: activityObj ? String(activityObj.agent || "").trim() : ""
    readonly property color activityAgentColor: safeColor(activityObj ? activityObj.agent_color : "", root.phaseColor)
    readonly property string activityPhaseText: phaseDisplayLabel(activityObj, root.paused && root.activityActive, root.effectivePhase)
    readonly property string activityConfText: activityObj ? formatConfidence(activityObj.confidence) : ""
    readonly property color activityConfColor: safeColor(activityObj ? confidenceColorHex(activityObj.confidence) : "", "#10b981")
    readonly property string activityLatText: activityObj ? formatLatency(activityObj.latency_ms) : ""
    readonly property int activityStepTotal: activityObj ? Math.max(0, Number(activityObj.step_total || 0)) : 0
    readonly property int activityStepNum: activityObj
        ? Math.max(0, Number(activityObj.step_num !== undefined ? activityObj.step_num : (activityObj.step_index !== undefined ? activityObj.step_index : (activityObj.step || 0))))
        : 0
    readonly property string activityStepText: activityStepTotal > 0 ? ("Step " + activityStepNum + "/" + activityStepTotal) : ""
    readonly property string activityElapsedText: {
        if (!root.activityActive || !activityObj) return ""
        if (root.activityFrozenMs >= 0) return formatElapsed(root.activityFrozenMs)
        var started = Number(activityObj.started_ms || 0)
        if (started > 0) return formatElapsed(Math.max(0, root.nowMs - started))
        return ""
    }
    readonly property string activityDetailText: activityObj ? String(activityObj.detail || "").trim() : ""
    readonly property string activityGoalRaw: activityObj ? String(activityObj.goal || "").trim() : ""
    readonly property string activityGoalText: (activityGoalRaw.length > 0 && activityGoalRaw !== activityDetailText) ? activityGoalRaw : ""
    readonly property string activityBreadcrumbsText: activityObj ? formatBreadcrumbs(activityObj.breadcrumbs) : ""
    readonly property string activityMetricsText: activityObj ? formatMetrics(activityObj.metrics) : ""
    readonly property var activityStepsList: {
        if (!activityObj || !Array.isArray(activityObj.steps) || activityObj.steps.length === 0) return []
        var s = activityObj.steps
        return s.length > 12 ? s.slice(s.length - 12) : s
    }
    readonly property bool hasKnownProgress: !!(
        activityObj &&
        activityObj.progress !== null &&
        activityObj.progress !== undefined &&
        !isNaN(Number(activityObj.progress)) &&
        Number(activityObj.progress) >= 0
    )
    readonly property real activityProgress: hasKnownProgress
        ? Math.max(0.0, Math.min(1.0, Number(activityObj.progress)))
        : 0.0

    readonly property var stageCardObj: (hudState && hudState.stage_card && typeof hudState.stage_card === "object")
        ? hudState.stage_card
        : null
    readonly property bool stageCardActive: !!(
        stageCardObj &&
        stageCardObj.active === true &&
        (!stageCardObj.expires_at_ms || Number(stageCardObj.expires_at_ms) <= 0 || root.nowMs <= Number(stageCardObj.expires_at_ms))
    )
    readonly property string stageCardTitle: stageCardObj ? String(stageCardObj.title || "").trim() : ""
    readonly property string stageCardBody: stageCardObj ? String(stageCardObj.body || stageCardObj.detail || "").trim() : ""
    readonly property string stageCardBadge: stageCardObj ? String(stageCardObj.badge || "").trim() : ""
    readonly property string stageCardFrom: stageCardObj ? String(stageCardObj.route_from || "").trim() : ""
    readonly property string stageCardTo: stageCardObj ? String(stageCardObj.route_to || "").trim() : ""
    readonly property string stageCardBudgetText: (stageCardObj && stageCardObj.budget_s !== undefined && stageCardObj.budget_s !== null && Number(stageCardObj.budget_s) > 0)
        ? ("Budget: " + Number(stageCardObj.budget_s).toFixed(0) + "s")
        : ""
    readonly property string stageCardCountdown: stageCardObj ? String(stageCardObj.countdown || "").trim() : ""
    readonly property string stageCardPos: stageCardObj ? String(stageCardObj.position || "center").toLowerCase().trim() : "center"
    readonly property bool stageCardDimBg: !!(stageCardObj && stageCardObj.dim_background === true)
    readonly property color stageCardColor: safeColor(stageCardObj ? stageCardObj.color : "", "#7dcfff")

    readonly property var activityRouteObj: (activityObj && activityObj.route && typeof activityObj.route === "object")
        ? activityObj.route
        : null
    readonly property string activityRouteFrom: activityRouteObj ? String(activityRouteObj.from || "").trim() : ""
    readonly property string activityRouteTo: activityRouteObj ? String(activityRouteObj.to || "").trim() : ""
    readonly property string activityRouteCurrent: activityRouteObj ? String(activityRouteObj.current || "").trim() : ""
    readonly property real activityBudgetS: (activityRouteObj && activityRouteObj.budget_s !== undefined && activityRouteObj.budget_s !== null)
        ? Number(activityRouteObj.budget_s)
        : 0
    readonly property string activityBudgetPillText: {
        if (activityBudgetS <= 0) return ""
        return "Goal ≤ " + (activityBudgetS % 1 === 0 ? activityBudgetS.toFixed(0) : activityBudgetS.toFixed(1)) + "s"
    }
    readonly property bool activityHasRoute: activityRouteFrom.length > 0 && activityRouteTo.length > 0

    readonly property bool activityPillVisible: !root.stageHidden && root.activityActive && (!root.activityObj || root.activityObj.show_pill !== false)

    // Scoped window halo geometry
    readonly property real safeWinW: overlayWin.width > 0 ? overlayWin.width : (overlayWin.screen ? overlayWin.screen.width : 1920)
    readonly property real safeWinH: overlayWin.height > 0 ? overlayWin.height : (overlayWin.screen ? overlayWin.screen.height : 1080)
    readonly property var rawScopeRect: (activityObj && activityObj.scope_rect) ? activityObj.scope_rect : null
    readonly property real scopeRawX: (rawScopeRect ? (Array.isArray(rawScopeRect) ? Number(rawScopeRect[0] || 0) : Number(rawScopeRect.x || 0)) : 0) - Number(overlayWin.screen ? overlayWin.screen.x : 0)
    readonly property real scopeRawY: (rawScopeRect ? (Array.isArray(rawScopeRect) ? Number(rawScopeRect[1] || 0) : Number(rawScopeRect.y || 0)) : 0) - Number(overlayWin.screen ? overlayWin.screen.y : 0)
    readonly property real scopeRawW: rawScopeRect ? (Array.isArray(rawScopeRect) ? Number(rawScopeRect[2] || 0) : Number(rawScopeRect.w || 0)) : 0
    readonly property real scopeRawH: rawScopeRect ? (Array.isArray(rawScopeRect) ? Number(rawScopeRect[3] || 0) : Number(rawScopeRect.h || 0)) : 0
    readonly property real scopeX: Math.max(2, scopeRawX)
    readonly property real scopeY: Math.max(2, scopeRawY)
    readonly property real scopeR: Math.min(safeWinW - 2, scopeRawX + scopeRawW)
    readonly property real scopeB: Math.min(safeWinH - 2, scopeRawY + scopeRawH)
    readonly property real scopeW: Math.max(0, scopeR - scopeX)
    readonly property real scopeH: Math.max(0, scopeB - scopeY)
    readonly property bool scopedHaloActive: !root.stageHidden &&
        root.activityActive &&
        (!root.activityObj || root.activityObj.show_scope_border !== false) &&
        scopeRawW > 0 && scopeRawH > 0 &&
        scopeW >= 16 && scopeH >= 16
    readonly property string scopeBadgeLabel: {
        if (!activityObj) return ""
        var lbl = String(activityObj.scope_label || activityObj.window_scope || activityObj.scope || "").trim()
        if (lbl.length === 0) return "Scope: target window"
        if (lbl.toLowerCase().indexOf("scope:") === 0) return lbl
        return "Scope: " + lbl
    }

    // Toast derived properties
    readonly property var toastObj: (hudState && hudState.toast && typeof hudState.toast === "object")
        ? hudState.toast
        : null
    readonly property string toastTitle: toastObj ? String(toastObj.title || "").trim() : ""
    readonly property string toastDetail: toastObj ? String(toastObj.detail || "").trim() : ""
    readonly property string toastIcon: toastObj ? String(toastObj.icon || "").trim() : ""
    readonly property color toastColor: safeColor(toastObj ? toastObj.color : "", "#7dcfff")
    readonly property bool toastActive: !!(
        toastObj &&
        toastTitle.length > 0 &&
        root.nowMs <= root.toastEffectiveExpiryMs
    )

    readonly property bool hasLiveElements: root.hasOverlays || root.rippleActive || root.rippleMetaActive || root.activityActive || root.toastActive || root.stageCardActive
    readonly property bool isBusyOrLive: root.activityBusy || root.hasOverlays || root.rippleActive || root.rippleMetaActive || root.toastActive || root.activityActive || root.stageCardActive

    // ---- State parsing & lifecycle ------------------------------------------
    function parseState(rawText) {
        if (!rawText || rawText.trim().length === 0) return
        if (rawText === root.lastStateRaw) return
        root.lastStateRaw = rawText
        try {
            var parsed = JSON.parse(rawText)
            if (!parsed || typeof parsed !== "object") return
            var now = Date.now()
            root.nowMs = now

            // Prevent stale already-expired overlays or stage cards from flashing when other fields update
            var exp = Number(parsed.expires_at_ms || 0)
            if (exp > 0 && now > exp) {
                parsed.overlays = []
                parsed.spotlight = false
                parsed.expires_at_ms = 0
            }
            if (parsed.stage_card && Number(parsed.stage_card.expires_at_ms || 0) > 0 && now > Number(parsed.stage_card.expires_at_ms)) {
                parsed.stage_card = null
            }

            // Track activity busy -> idle elapsed freeze
            var act = (parsed.activity && typeof parsed.activity === "object") ? parsed.activity : null
            var started = (act && act.started_ms) ? Number(act.started_ms) : 0
            var busyNow = !!(act && act.active === true && act.busy === true && !root.paused)
            if (started !== root.lastActivityStartedMs) {
                root.lastActivityStartedMs = started
                root.activityFrozenMs = -1
            }
            if (act && Number(act.elapsed_ms || 0) > 0) {
                root.activityFrozenMs = Number(act.elapsed_ms)
            } else if (act && Number(act.ended_ms || 0) > 0 && started > 0) {
                root.activityFrozenMs = Math.max(0, Number(act.ended_ms) - started)
            } else if (root.lastActivityBusy && !busyNow && started > 0) {
                root.activityFrozenMs = Math.max(0, now - started)
            } else if (busyNow) {
                root.activityFrozenMs = -1
            }
            root.lastActivityBusy = busyNow

            root.hudState = parsed

            // Ripple & labeled meta-tag
            if (parsed.ripple && parsed.ripple.ts && String(parsed.ripple.ts) !== root.lastRippleTs) {
                var skipStartupReplay = !root.initialStateLoaded
                root.lastRippleTs = String(parsed.ripple.ts)
                if (!skipStartupReplay) {
                    root.rippleX = Number(parsed.ripple.x || 0)
                    root.rippleY = Number(parsed.ripple.y || 0)
                    root.rippleColor = root.safeColor(parsed.ripple.color, "#3B82F6")
                    root.rippleActive = true
                    rippleAnim.restart()

                    var meta = (parsed.ripple.meta && typeof parsed.ripple.meta === "object") ? parsed.ripple.meta : null
                    var metaLabel = meta ? String(meta.label || "").trim() : ""
                    if (metaLabel.length > 0) {
                        root.rippleLabel = metaLabel
                        root.rippleConfidence = (meta.confidence !== undefined && meta.confidence !== null && String(meta.confidence) !== "")
                            ? Number(meta.confidence) : -1
                        root.rippleLatencyMs = (meta.latency_ms !== undefined && meta.latency_ms !== null && String(meta.latency_ms) !== "")
                            ? Number(meta.latency_ms) : -1
                        root.rippleMetaActive = true
                        rippleLabelAnim.restart()
                    } else {
                        root.rippleMetaActive = false
                    }
                }
            } else if (!parsed.ripple) {
                root.rippleActive = false
                root.rippleMetaActive = false
            }

            // Keystroke & action micro-toast
            var t = (parsed.toast && typeof parsed.toast === "object") ? parsed.toast : null
            if (t && String(t.title || "").trim().length > 0) {
                var tKey = (t.id !== undefined && t.id !== null && String(t.id) !== "")
                    ? String(t.id)
                    : (t.ts ? String(t.ts) : (String(t.title || "") + "|" + String(t.detail || "")))
                var tExp = Number(t.expires_at_ms || 0)
                if (tKey !== root.lastToastKey) {
                    root.lastToastKey = tKey
                    if (tExp > 0) {
                        root.toastEffectiveExpiryMs = tExp
                    } else {
                        root.toastEffectiveExpiryMs = root.initialStateLoaded ? (now + 2200) : (now + 2200)
                    }
                    if (now <= root.toastEffectiveExpiryMs) {
                        toastEnterAnim.restart()
                    }
                } else if (tExp > 0 && tExp !== root.toastEffectiveExpiryMs) {
                    root.toastEffectiveExpiryMs = tExp
                }
            } else {
                root.lastToastKey = ""
                root.toastEffectiveExpiryMs = 0
            }

            if (parsed.overlays && parsed.overlays.length > 0) {
                root.overlayOpacity = 1.0
            }
            root.initialStateLoaded = true
            root.reloadTick += 1
            scrimCanvas.requestPaint()
            leaderCanvas.requestPaint()
        } catch (e) {
            // Ignore partial writes
        }
    }

    function parseStage(rawText) {
        if (!rawText || rawText.trim().length === 0) return
        if (rawText === root.lastStageRaw) return
        root.lastStageRaw = rawText
        try {
            var s = JSON.parse(rawText)
            root.stageHidden = !!(s && s.hidden === true)
        } catch (e) {}
    }

    function parseControl(rawText) {
        if (!rawText || rawText.trim().length === 0) return
        if (rawText === root.lastControlRaw) return
        root.lastControlRaw = rawText
        try {
            var c = JSON.parse(rawText)
            root.paused = !!(c && c.paused === true)
        } catch (e) {}
    }

    // ---- File watchers ------------------------------------------------------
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
        onLoadFailed: function(err) {
            if (err === 2) {
                root.lastStageRaw = ""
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
        onLoaded: root.parseControl(text())
        onLoadFailed: function(err) {
            if (err === 2) {
                root.lastControlRaw = ""
                root.paused = false
            }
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
                    var skipStartup = !root.initialCmdLoaded
                    root.initialCmdLoaded = true
                    root.lastCmdTs = ts
                    if (!skipStartup && c.action === "clear") {
                        root.clearStageLocal()
                    }
                } else {
                    root.initialCmdLoaded = true
                }
            } catch (e) {}
        }
    }

    Process {
        id: clearProc
        command: [root.hudCmd, "clear"]
    }

    function clearOverlaysOnlyLocal() {
        root.hudState = Object.assign({}, root.hudState, { overlays: [], spotlight: false, expires_at_ms: 0 })
        root.overlayOpacity = 1.0
        scrimCanvas.requestPaint()
        leaderCanvas.requestPaint()
    }

    function clearStageLocal() {
        root.lastStateRaw = ""
        rippleAnim.stop()
        rippleLabelAnim.stop()
        toastEnterAnim.stop()
        root.rippleActive = false
        root.rippleMetaActive = false
        root.toastEffectiveExpiryMs = 0
        root.lastToastKey = ""
        root.lastActivityStartedMs = 0
        root.activityFrozenMs = -1
        root.lastActivityBusy = false
        root.overlayOpacity = 1.0
        root.hudState = Object.assign({}, root.hudState, {
            overlays: [],
            spotlight: false,
            expires_at_ms: 0,
            activity: { active: false, busy: false, phase: "idle" },
            toast: null,
            ripple: null
        })
        scrimCanvas.requestPaint()
        leaderCanvas.requestPaint()
    }

    function clearOverlaysNow() {
        clearOverlaysOnlyLocal()
        if (!clearProc.running) clearProc.running = true
    }

    // Lightweight live clock (150ms when live elements exist, 500ms when idle) + expiry check
    Timer {
        id: clockTimer
        interval: root.hasLiveElements ? 150 : 500
        running: true
        repeat: true
        onTriggered: {
            var now = Date.now()
            root.nowMs = now
            var exp = Number((root.hudState && root.hudState.expires_at_ms) ? root.hudState.expires_at_ms : 0)
            if (exp > 0 && root.hasOverlays) {
                var remMs = exp - now
                if (remMs <= 0) {
                    if (!root.activityActive && !root.toastActive) {
                        root.clearOverlaysNow()
                    } else {
                        root.clearOverlaysOnlyLocal()
                    }
                } else {
                    root.overlayOpacity = remMs < 600 ? Math.max(0.0, remMs / 600.0) : 1.0
                }
            } else {
                root.overlayOpacity = 1.0
            }
        }
    }

    // Snappy file reload fallback (120ms when active/busy, 400ms when idle)
    Timer {
        id: syncTimer
        interval: root.isBusyOrLive ? 120 : 400
        running: true
        repeat: true
        onTriggered: {
            stateFile.reload()
            cmdFile.reload()
            stageFile.reload()
            controlFile.reload()
        }
    }

    // =========================================================================
    // Full-screen CLICK-THROUGH Live Demo Stage Overlay
    //   1. Scoped target window halo + floating scope badge
    //   2. Spotlight scrim, Bezier leaders, double-halo boxes, callout cards + 2.5x loupe
    //   3. Bottom-center live activity capsule (spinner, phase/confidence/latency, progress, trail, steps)
    //   4. Keystroke & action micro-toast stacked cleanly above the capsule
    //   5. Upgraded 420ms click ripple + ~1050ms floating action meta-tag
    // =========================================================================
    PanelWindow {
        id: overlayWin
        visible: !root.stageHidden && (
            root.hasOverlays ||
            root.rippleActive ||
            root.rippleMetaActive ||
            root.activityPillVisible ||
            root.scopedHaloActive ||
            root.toastActive ||
            root.stageCardActive
        )
        anchors { top: true; left: true; bottom: true; right: true }
        color: "transparent"
        exclusionMode: ExclusionMode.Ignore
        WlrLayershell.namespace: "omarchy-pilot-overlay"
        WlrLayershell.layer: WlrLayer.Overlay
        WlrLayershell.keyboardFocus: WlrKeyboardFocus.None
        mask: Region {}   // Completely click-through!

        Item {
            anchors.fill: parent

            // -----------------------------------------------------------------
            // 1. Scoped Target Window Halo (isolated window indicator)
            // -----------------------------------------------------------------
            Item {
                id: scopeHalo
                visible: root.scopedHaloActive
                x: root.scopeX
                y: root.scopeY
                width: root.scopeW
                height: root.scopeH

                property real breathOpacity: 0.62
                opacity: root.activityBusy ? breathOpacity : 0.54

                SequentialAnimation on breathOpacity {
                    running: scopeHalo.visible && root.activityBusy
                    loops: Animation.Infinite
                    NumberAnimation { from: 0.45; to: 0.75; duration: 1100; easing.type: Easing.InOutSine }
                    NumberAnimation { from: 0.75; to: 0.45; duration: 1100; easing.type: Easing.InOutSine }
                }

                Canvas {
                    id: haloCanvas
                    anchors.fill: parent
                    property color strokeClr: root.phaseColor
                    onStrokeClrChanged: requestPaint()
                    onWidthChanged: requestPaint()
                    onHeightChanged: requestPaint()

                    onPaint: {
                        var ctx = getContext("2d")
                        ctx.clearRect(0, 0, width, height)
                        if (width < 16 || height < 16) return

                        var clr = root.phaseColor
                        var r = 10
                        var inset = 2
                        var x0 = inset
                        var y0 = inset
                        var w = width - inset * 2
                        var h = height - inset * 2
                        var rr = Math.min(r, w / 2, h / 2)

                        // Whisper-light dashed perimeter
                        ctx.save()
                        ctx.beginPath()
                        ctx.moveTo(x0 + rr, y0)
                        ctx.arcTo(x0 + w, y0, x0 + w, y0 + h, rr)
                        ctx.arcTo(x0 + w, y0 + h, x0, y0 + h, rr)
                        ctx.arcTo(x0, y0 + h, x0, y0, rr)
                        ctx.arcTo(x0, y0, x0 + w, y0, rr)
                        ctx.closePath()
                        ctx.strokeStyle = Qt.rgba(clr.r, clr.g, clr.b, 0.24)
                        ctx.lineWidth = 1.0
                        if (ctx.setLineDash) ctx.setLineDash([8, 6])
                        ctx.stroke()
                        ctx.restore()

                        // Subtle corner brackets
                        var arm = Math.min(20, Math.max(10, Math.min(w, h) * 0.12))
                        ctx.save()
                        ctx.strokeStyle = Qt.rgba(clr.r, clr.g, clr.b, 0.45)
                        ctx.lineWidth = 1.4
                        ctx.lineCap = "round"
                        ctx.lineJoin = "round"

                        // Top-left
                        ctx.beginPath()
                        ctx.moveTo(x0, y0 + arm)
                        ctx.lineTo(x0, y0 + rr)
                        ctx.arcTo(x0, y0, x0 + rr, y0, rr)
                        ctx.lineTo(x0 + arm, y0)
                        ctx.stroke()

                        // Top-right
                        ctx.beginPath()
                        ctx.moveTo(x0 + w - arm, y0)
                        ctx.lineTo(x0 + w - rr, y0)
                        ctx.arcTo(x0 + w, y0, x0 + w, y0 + rr, rr)
                        ctx.lineTo(x0 + w, y0 + arm)
                        ctx.stroke()

                        // Bottom-right
                        ctx.beginPath()
                        ctx.moveTo(x0 + w, y0 + h - arm)
                        ctx.lineTo(x0 + w, y0 + h - rr)
                        ctx.arcTo(x0 + w, y0 + h, x0 + w - rr, y0 + h, rr)
                        ctx.lineTo(x0 + w - arm, y0 + h)
                        ctx.stroke()

                        // Bottom-left
                        ctx.beginPath()
                        ctx.moveTo(x0 + arm, y0 + h)
                        ctx.lineTo(x0 + rr, y0 + h)
                        ctx.arcTo(x0, y0 + h, x0, y0 + h - rr, rr)
                        ctx.lineTo(x0, y0 + h - arm)
                        ctx.stroke()

                        ctx.restore()
                    }
                }
            }

            // Floating top-left scope badge (clamped safely inside overlay bounds)
            Rectangle {
                id: scopeBadge
                visible: root.scopedHaloActive && root.scopeBadgeLabel.length > 0
                x: Math.max(10, Math.min(root.safeWinW - width - 10, root.scopeX + 14))
                y: (root.scopeY >= 26)
                    ? (root.scopeY - 11)
                    : Math.max(6, Math.min(root.safeWinH - height - 6, root.scopeY + 8))
                width: Math.min(340, scopeBadgeRow.implicitWidth + 16)
                height: 22
                radius: 8
                color: "#eb0d111a"
                border.color: Qt.rgba(root.phaseColor.r, root.phaseColor.g, root.phaseColor.b, 0.72)
                border.width: 1
                opacity: scopeHalo.opacity + 0.18

                Row {
                    id: scopeBadgeRow
                    anchors.centerIn: parent
                    spacing: 6

                    Rectangle {
                        width: 6
                        height: 6
                        radius: 3
                        color: root.phaseColor
                        anchors.verticalCenter: parent.verticalCenter
                    }

                    Text {
                        id: scopeBadgeLbl
                        textFormat: Text.PlainText
                        text: root.scopeBadgeLabel
                        color: "#e2e8f0"
                        font.pixelSize: 11
                        font.bold: true
                        elide: Text.ElideRight
                        width: Math.min(scopeBadgeMetrics.advanceWidth, 306)
                        anchors.verticalCenter: parent.verticalCenter

                        TextMetrics {
                            id: scopeBadgeMetrics
                            font: scopeBadgeLbl.font
                            text: scopeBadgeLbl.text
                        }
                    }
                }
            }

            // -----------------------------------------------------------------
            // 1b. Boxless Stage Narration Card (Large Floating Challenge/Finale)
            // -----------------------------------------------------------------
            Item {
                id: stageCardLayer
                anchors.fill: parent
                visible: !root.stageHidden && root.stageCardActive

                Rectangle {
                    anchors.fill: parent
                    visible: root.stageCardDimBg
                    color: "#6b04070e"
                }

                Item {
                    id: stageCardWrap
                    readonly property real targetW: Math.min(840, Math.max(360, root.safeWinW - 80))
                    width: targetW
                    height: stageCardCol.implicitHeight + 48
                    anchors.horizontalCenter: parent.horizontalCenter
                    y: root.stageCardPos === "top"
                        ? 54
                        : Math.max(54, Math.min(root.safeWinH - height - 150, Math.round((root.safeWinH - height) * 0.40)))

                    // Ambient shadow
                    Rectangle {
                        anchors.fill: parent
                        anchors.leftMargin: 3
                        anchors.topMargin: 8
                        anchors.rightMargin: -3
                        anchors.bottomMargin: -8
                        radius: 22
                        color: "#7a04070e"
                    }

                    Rectangle {
                        anchors.fill: parent
                        radius: 20
                        color: "#f00c111c"
                        border.color: Qt.rgba(root.stageCardColor.r, root.stageCardColor.g, root.stageCardColor.b, 0.56)
                        border.width: 1.5
                        clip: true

                        Rectangle {
                            anchors.left: parent.left
                            anchors.top: parent.top
                            anchors.bottom: parent.bottom
                            width: 5
                            color: root.stageCardColor
                        }

                        Column {
                            id: stageCardCol
                            anchors.left: parent.left
                            anchors.right: parent.right
                            anchors.top: parent.top
                            anchors.leftMargin: 34
                            anchors.rightMargin: 30
                            anchors.topMargin: 24
                            spacing: 12

                            // Header badge + Budget + Countdown row
                            Row {
                                width: parent.width
                                spacing: 10
                                visible: root.stageCardBadge.length > 0 || root.stageCardBudgetText.length > 0 || root.stageCardCountdown.length > 0

                                Rectangle {
                                    visible: root.stageCardBadge.length > 0
                                    height: 24
                                    width: stageBadgeLbl.implicitWidth + 18
                                    radius: 12
                                    color: Qt.rgba(root.stageCardColor.r, root.stageCardColor.g, root.stageCardColor.b, 0.16)
                                    border.color: Qt.rgba(root.stageCardColor.r, root.stageCardColor.g, root.stageCardColor.b, 0.52)
                                    border.width: 1

                                    Text {
                                        id: stageBadgeLbl
                                        anchors.centerIn: parent
                                        textFormat: Text.PlainText
                                        text: root.stageCardBadge.toUpperCase()
                                        color: root.stageCardColor
                                        font.pixelSize: 11
                                        font.bold: true
                                    }
                                }

                                Rectangle {
                                    visible: root.stageCardBudgetText.length > 0
                                    height: 24
                                    width: stageBudgetLbl.implicitWidth + 16
                                    radius: 12
                                    color: Qt.rgba(0.06, 0.72, 0.50, 0.16)
                                    border.color: Qt.rgba(0.06, 0.72, 0.50, 0.48)
                                    border.width: 1

                                    Text {
                                        id: stageBudgetLbl
                                        anchors.centerIn: parent
                                        textFormat: Text.PlainText
                                        text: root.stageCardBudgetText
                                        color: "#34d399"
                                        font.pixelSize: 12
                                        font.bold: true
                                    }
                                }

                                Rectangle {
                                    visible: root.stageCardCountdown.length > 0
                                    height: 24
                                    width: stageCntLbl.implicitWidth + 16
                                    radius: 12
                                    color: Qt.rgba(0.96, 0.62, 0.04, 0.18)
                                    border.color: Qt.rgba(0.96, 0.62, 0.04, 0.55)
                                    border.width: 1

                                    Text {
                                        id: stageCntLbl
                                        anchors.centerIn: parent
                                        textFormat: Text.PlainText
                                        text: root.stageCardCountdown
                                        color: "#fbbf24"
                                        font.pixelSize: 12
                                        font.bold: true
                                    }
                                }
                            }

                            // Large clean headline
                            Text {
                                visible: root.stageCardTitle.length > 0
                                width: parent.width
                                textFormat: Text.PlainText
                                text: root.stageCardTitle
                                color: "#f4f8ff"
                                font.pixelSize: 28
                                font.bold: true
                                wrapMode: Text.WordWrap
                            }

                            // Prominent Route Banner ([ Linux ] ━━▶ [ 🎯 Moon ])
                            Row {
                                visible: root.stageCardFrom.length > 0 && root.stageCardTo.length > 0
                                spacing: 14

                                Rectangle {
                                    height: 40
                                    width: Math.min(310, fromChipTxt.implicitWidth + 28)
                                    radius: 11
                                    color: Qt.rgba(0.49, 0.81, 1.0, 0.15)
                                    border.color: Qt.rgba(0.49, 0.81, 1.0, 0.58)
                                    border.width: 1.2
                                    anchors.verticalCenter: parent.verticalCenter

                                    Text {
                                        id: fromChipTxt
                                        anchors.centerIn: parent
                                        textFormat: Text.PlainText
                                        text: root.stageCardFrom
                                        color: "#bae6fd"
                                        font.pixelSize: 21
                                        font.bold: true
                                        elide: Text.ElideRight
                                        width: Math.min(implicitWidth, 282)
                                        horizontalAlignment: Text.AlignHCenter
                                    }
                                }

                                Text {
                                    textFormat: Text.PlainText
                                    text: "━━▶"
                                    color: root.stageCardColor
                                    font.pixelSize: 22
                                    font.bold: true
                                    anchors.verticalCenter: parent.verticalCenter
                                }

                                Rectangle {
                                    height: 40
                                    width: Math.min(310, toChipTxt.implicitWidth + 28)
                                    radius: 11
                                    color: Qt.rgba(0.06, 0.72, 0.50, 0.18)
                                    border.color: Qt.rgba(0.06, 0.72, 0.50, 0.62)
                                    border.width: 1.2
                                    anchors.verticalCenter: parent.verticalCenter

                                    Text {
                                        id: toChipTxt
                                        anchors.centerIn: parent
                                        textFormat: Text.PlainText
                                        text: "🎯 " + root.stageCardTo
                                        color: "#6ee7b7"
                                        font.pixelSize: 21
                                        font.bold: true
                                        elide: Text.ElideRight
                                        width: Math.min(implicitWidth, 282)
                                        horizontalAlignment: Text.AlignHCenter
                                    }
                                }
                            }

                            // Crisp wrapped description (larger 17px typography, no bounding box around midair!)
                            Text {
                                visible: root.stageCardBody.length > 0
                                width: parent.width
                                textFormat: Text.PlainText
                                text: root.stageCardBody
                                color: "#cdd9f2"
                                font.pixelSize: 17
                                lineHeight: 1.36
                                wrapMode: Text.WordWrap
                            }
                        }
                    }
                }
            }

            // -----------------------------------------------------------------
            // 2. Live Annotations Layer (Spotlight Scrim, Bezier Leaders,
            //    Double-Halo Boxes, Callout Cards + 2.5x Loupe)
            // -----------------------------------------------------------------
            Item {
                id: annotationsLayer
                anchors.fill: parent
                visible: !root.stageHidden && root.hasOverlays
                opacity: root.overlayOpacity
                Behavior on opacity { NumberAnimation { duration: 180 } }

                // 2a. CleanShot-style Spotlight Scrim with rounded cutouts
                Canvas {
                    id: scrimCanvas
                    anchors.fill: parent
                    visible: !!root.hudState.spotlight && root.hasOverlays
                    onWidthChanged: requestPaint()
                    onHeightChanged: requestPaint()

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
                        var ovs = root.overlaysList
                        if (!root.hudState.spotlight || ovs.length === 0) return

                        ctx.globalCompositeOperation = "source-over"
                        ctx.fillStyle = "rgba(6, 9, 16, 0.34)"
                        ctx.fillRect(0, 0, width, height)

                        ctx.globalCompositeOperation = "destination-out"
                        ctx.fillStyle = "#000000"
                        for (var i = 0; i < ovs.length; i++) {
                            var o = ovs[i]
                            if (o.no_box === true || Number(o.x1 || 0) <= Number(o.x0 || 0)) continue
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

                // 2b. Smooth Cubic Bezier Leader Lines
                Canvas {
                    id: leaderCanvas
                    anchors.fill: parent
                    onWidthChanged: requestPaint()
                    onHeightChanged: requestPaint()

                    onPaint: {
                        var ctx = getContext("2d")
                        ctx.clearRect(0, 0, width, height)
                        var ovs = root.overlaysList
                        for (var i = 0; i < ovs.length; i++) {
                            var o = ovs[i]
                            if (o.no_box === true || Number(o.x1 || 0) <= Number(o.x0 || 0)) continue
                            if (o.anchor_x === undefined || o.port_x === undefined) continue
                            var ax = Number(o.anchor_x)
                            var ay = Number(o.anchor_y)
                            var px = Number(o.port_x)
                            var py = Number(o.port_y)
                            var side = String(o.side || "left")
                            var accent = root.safeColor(o.color, "#3B82F6")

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
                            ctx.strokeStyle = "rgba(6, 9, 16, 0.36)"
                            ctx.lineWidth = 2.6
                            ctx.lineCap = "round"
                            ctx.stroke()

                            ctx.beginPath()
                            ctx.moveTo(ax, ay)
                            ctx.bezierCurveTo(c1x, c1y, c2x, c2y, px, py)
                            ctx.strokeStyle = Qt.rgba(accent.r, accent.g, accent.b, 0.42)
                            ctx.lineWidth = 1.2
                            ctx.lineCap = "round"
                            ctx.stroke()

                            ctx.beginPath()
                            ctx.arc(ax, ay, 3.8, 0, Math.PI * 2)
                            ctx.fillStyle = "rgba(6, 9, 16, 0.45)"
                            ctx.fill()
                            ctx.beginPath()
                            ctx.arc(ax, ay, 2.4, 0, Math.PI * 2)
                            ctx.fillStyle = Qt.rgba(accent.r, accent.g, accent.b, 0.55)
                            ctx.fill()
                            ctx.beginPath()
                            ctx.arc(ax, ay, 1.2, 0, Math.PI * 2)
                            ctx.fillStyle = Qt.rgba(1, 1, 1, 0.72)
                            ctx.fill()

                            ctx.beginPath()
                            ctx.arc(px, py, 2.2, 0, Math.PI * 2)
                            ctx.fillStyle = Qt.rgba(accent.r, accent.g, accent.b, 0.55)
                            ctx.fill()
                        }
                    }
                }

                // 2c. Highlight Target Boxes + Sequence Pin Badges
                Repeater {
                    model: root.overlaysList

                    Item {
                        id: boxItem
                        required property var modelData
                        readonly property real bx: Number(modelData.x0 || 0)
                        readonly property real by: Number(modelData.y0 || 0)
                        readonly property real bw: Math.max(24, Number(modelData.x1 || 0) - bx)
                        readonly property real bh: Math.max(24, Number(modelData.y1 || 0) - by)
                        readonly property color accentClr: root.safeColor(modelData.color, "#3B82F6")
                        readonly property int seqIdx: Number(modelData.index || 0)
                        visible: modelData.no_box !== true && Number(modelData.x1 || 0) > Number(modelData.x0 || 0)

                        // Whisper-light transparent bounding outline + corner ticks so item stays unobstructed
                        Rectangle {
                            x: boxItem.bx
                            y: boxItem.by
                            width: boxItem.bw
                            height: boxItem.bh
                            radius: 7
                            color: Qt.rgba(boxItem.accentClr.r, boxItem.accentClr.g, boxItem.accentClr.b, 0.04)
                            border.color: Qt.rgba(boxItem.accentClr.r, boxItem.accentClr.g, boxItem.accentClr.b, 0.30)
                            border.width: 1
                        }

                        // Delicate corner ticks
                        Canvas {
                            x: boxItem.bx - 1
                            y: boxItem.by - 1
                            width: boxItem.bw + 2
                            height: boxItem.bh + 2
                            property color tickClr: boxItem.accentClr
                            onTickClrChanged: requestPaint()
                            onWidthChanged: requestPaint()
                            onHeightChanged: requestPaint()
                            onPaint: {
                                var ctx = getContext("2d")
                                ctx.clearRect(0, 0, width, height)
                                var c = boxItem.accentClr
                                var arm = Math.min(8, width * 0.25, height * 0.35)
                                ctx.strokeStyle = Qt.rgba(c.r, c.g, c.b, 0.54)
                                ctx.lineWidth = 1.5
                                ctx.lineCap = "round"
                                // Top-left
                                ctx.beginPath(); ctx.moveTo(1, 1 + arm); ctx.lineTo(1, 1); ctx.lineTo(1 + arm, 1); ctx.stroke()
                                // Top-right
                                ctx.beginPath(); ctx.moveTo(width - 1 - arm, 1); ctx.lineTo(width - 1, 1); ctx.lineTo(width - 1, 1 + arm); ctx.stroke()
                                // Bottom-right
                                ctx.beginPath(); ctx.moveTo(width - 1, height - 1 - arm); ctx.lineTo(width - 1, height - 1); ctx.lineTo(width - 1 - arm, height - 1); ctx.stroke()
                                // Bottom-left
                                ctx.beginPath(); ctx.moveTo(1 + arm, height - 1); ctx.lineTo(1, height - 1); ctx.lineTo(1, height - 1 - arm); ctx.stroke()
                            }
                        }

                        Rectangle {
                            visible: root.overlayCount > 1 && boxItem.seqIdx > 0
                            x: Math.max(8, boxItem.bx - 12)
                            y: Math.max(32, boxItem.by - 12)
                            width: 24
                            height: 24
                            radius: 12
                            color: boxItem.accentClr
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
                            Rectangle { anchors.centerIn: parent; width: 20; height: 1.5; color: Qt.rgba(1, 0.33, 0.33, 0.65) }
                            Rectangle { anchors.centerIn: parent; width: 1.5; height: 20; color: Qt.rgba(1, 0.33, 0.33, 0.65) }
                            Rectangle {
                                anchors.centerIn: parent; width: 8; height: 8; radius: 4
                                color: "transparent"; border.color: Qt.rgba(1, 1, 1, 0.65); border.width: 1.5
                            }
                        }
                    }
                }

                // 2d. Unified Opaque-Backdrop Non-Overlapping Callout Cards
                Repeater {
                    model: root.overlaysList

                    Item {
                        id: cardItem
                        required property var modelData
                        readonly property string accent: root.safeColor(modelData.color, "#3B82F6")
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
                                        visible: root.overlayCount > 1 && cardItem.seqIdx > 0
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
                                        width: parent.width - ((root.overlayCount > 1 && cardItem.seqIdx > 0) ? 28 : 0)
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
            }

            // -----------------------------------------------------------------
            // 3. Bottom-Center Live Activity Capsule
            // -----------------------------------------------------------------
            Item {
                id: activityCapsuleWrap
                visible: root.activityPillVisible
                anchors.horizontalCenter: parent.horizontalCenter
                anchors.bottom: parent.bottom
                anchors.bottomMargin: 22

                readonly property real maxCapW: Math.min(720, Math.max(280, root.safeWinW - 32))
                readonly property real maxInnerW: maxCapW - 28
                readonly property real desiredInnerW: Math.max(
                    capTopRow.implicitWidth,
                    routeHeroItem.visible ? routeHeroRow.implicitWidth + (routeBudgetPill.visible ? routeBudgetPill.width + 12 : 0) : 0,
                    Math.min(maxInnerW, detailMetrics.advanceWidth),
                    Math.min(maxInnerW, goalMetrics.advanceWidth),
                    Math.min(maxInnerW, crumbsRowDesiredW),
                    stepsRow.implicitWidth
                )
                readonly property real crumbsRowDesiredW: (crumbMetrics.advanceWidth > 0 ? crumbMetrics.advanceWidth : 0)
                    + (metricsPill.visible ? (metricsPill.width + 10) : 0)

                width: Math.min(maxCapW, Math.max(248, desiredInnerW + 28))
                height: capContentCol.implicitHeight + 17

                Behavior on width { NumberAnimation { duration: 180; easing.type: Easing.OutCubic } }
                Behavior on height { NumberAnimation { duration: 150; easing.type: Easing.OutCubic } }

                TextMetrics {
                    id: detailMetrics
                    font.pixelSize: 13
                    font.weight: Font.DemiBold
                    text: root.activityDetailText
                }
                TextMetrics {
                    id: goalMetrics
                    font.pixelSize: 11
                    text: root.activityGoalText
                }
                TextMetrics {
                    id: crumbMetrics
                    font.pixelSize: 11
                    text: root.activityBreadcrumbsText
                }

                // Soft ambient shadow
                Rectangle {
                    anchors.fill: parent
                    anchors.leftMargin: 2
                    anchors.topMargin: 6
                    anchors.rightMargin: -2
                    anchors.bottomMargin: -6
                    radius: 17
                    color: "#6604070e"
                }

                // Subtle phase glow ring
                Rectangle {
                    anchors.fill: parent
                    anchors.margins: -1
                    radius: 17
                    color: "transparent"
                    border.color: Qt.rgba(root.phaseColor.r, root.phaseColor.g, root.phaseColor.b, 0.22)
                    border.width: 1
                }

                // Main glass capsule surface
                Rectangle {
                    id: capSurface
                    anchors.fill: parent
                    radius: 16
                    color: "#e80d111a"
                    border.color: Qt.rgba(root.phaseColor.r, root.phaseColor.g, root.phaseColor.b, 0.58)
                    border.width: 1.2
                    clip: true

                    Column {
                        id: capContentCol
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.top: parent.top
                        anchors.leftMargin: 14
                        anchors.rightMargin: 14
                        anchors.topMargin: 8
                        spacing: 3

                        // Hero Route Strip (From › Now ──▶ 🎯 To + live budget chip)
                        Item {
                            id: routeHeroItem
                            visible: root.activityHasRoute
                            width: parent.width
                            height: 22

                            Row {
                                id: routeHeroRow
                                anchors.left: parent.left
                                anchors.right: routeBudgetPill.visible ? routeBudgetPill.left : parent.right
                                anchors.rightMargin: routeBudgetPill.visible ? 8 : 0
                                anchors.verticalCenter: parent.verticalCenter
                                spacing: 6

                                Rectangle {
                                    height: 20
                                    width: Math.min(130, rFromLbl.implicitWidth + 12)
                                    radius: 6
                                    color: Qt.rgba(0.49, 0.81, 1.0, 0.14)
                                    border.color: Qt.rgba(0.49, 0.81, 1.0, 0.45)
                                    border.width: 1
                                    anchors.verticalCenter: parent.verticalCenter

                                    Text {
                                        id: rFromLbl
                                        anchors.centerIn: parent
                                        textFormat: Text.PlainText
                                        text: root.activityRouteFrom
                                        color: "#bae6fd"
                                        font.pixelSize: 11
                                        font.bold: true
                                        elide: Text.ElideRight
                                        width: Math.min(implicitWidth, 118)
                                    }
                                }

                                Text {
                                    textFormat: Text.PlainText
                                    text: "›"
                                    color: "#64748b"
                                    font.pixelSize: 12
                                    font.bold: true
                                    anchors.verticalCenter: parent.verticalCenter
                                    visible: root.activityRouteCurrent.length > 0 && root.activityRouteCurrent.toLowerCase() !== root.activityRouteFrom.toLowerCase() && root.activityRouteCurrent.toLowerCase() !== root.activityRouteTo.toLowerCase()
                                }

                                Text {
                                    textFormat: Text.PlainText
                                    text: root.activityRouteCurrent
                                    color: "#e2e8f0"
                                    font.pixelSize: 11
                                    font.bold: true
                                    elide: Text.ElideRight
                                    width: Math.min(implicitWidth, 160)
                                    anchors.verticalCenter: parent.verticalCenter
                                    visible: root.activityRouteCurrent.length > 0 && root.activityRouteCurrent.toLowerCase() !== root.activityRouteFrom.toLowerCase() && root.activityRouteCurrent.toLowerCase() !== root.activityRouteTo.toLowerCase()
                                }

                                Text {
                                    textFormat: Text.PlainText
                                    text: "──▶"
                                    color: root.phaseColor
                                    font.pixelSize: 11
                                    font.bold: true
                                    anchors.verticalCenter: parent.verticalCenter
                                }

                                Rectangle {
                                    height: 20
                                    width: Math.min(140, rToLbl.implicitWidth + 12)
                                    radius: 6
                                    color: Qt.rgba(0.06, 0.72, 0.50, 0.16)
                                    border.color: Qt.rgba(0.06, 0.72, 0.50, 0.50)
                                    border.width: 1
                                    anchors.verticalCenter: parent.verticalCenter

                                    Text {
                                        id: rToLbl
                                        anchors.centerIn: parent
                                        textFormat: Text.PlainText
                                        text: "🎯 " + root.activityRouteTo
                                        color: "#6ee7b7"
                                        font.pixelSize: 11
                                        font.bold: true
                                        elide: Text.ElideRight
                                        width: Math.min(implicitWidth, 128)
                                    }
                                }
                            }

                            Rectangle {
                                id: routeBudgetPill
                                visible: root.activityBudgetPillText.length > 0
                                anchors.right: parent.right
                                anchors.verticalCenter: parent.verticalCenter
                                height: 18
                                width: rBudLbl.implicitWidth + 10
                                radius: 6
                                color: "#152136"
                                border.color: "#2b3d5c"
                                border.width: 1

                                Text {
                                    id: rBudLbl
                                    anchors.centerIn: parent
                                    textFormat: Text.PlainText
                                    text: root.activityBudgetPillText
                                    color: "#93c5fd"
                                    font.pixelSize: 10
                                    font.bold: true
                                }
                            }
                        }

                        // Top status row: spinner/glyph, agent pill, phase label, confidence, latency, elapsed, step counter
                        Item {
                            width: parent.width
                            height: 20

                            Row {
                                id: capTopRow
                                anchors.left: parent.left
                                anchors.verticalCenter: parent.verticalCenter
                                spacing: 7

                                // Spinning loader (when busy) or crisp status glyph (done/paused/error/idle)
                                Item {
                                    width: 20
                                    height: 20
                                    anchors.verticalCenter: parent.verticalCenter

                                    // Subtle ring track
                                    Rectangle {
                                        anchors.fill: parent
                                        radius: 10
                                        color: Qt.rgba(root.phaseColor.r, root.phaseColor.g, root.phaseColor.b, 0.14)
                                        border.color: Qt.rgba(root.phaseColor.r, root.phaseColor.g, root.phaseColor.b, 0.28)
                                        border.width: 1.5
                                    }

                                    // Crisp rotating arc
                                    Canvas {
                                        id: spinnerCanvas
                                        anchors.fill: parent
                                        visible: root.activityBusy
                                        property color arcClr: root.phaseColor
                                        onArcClrChanged: requestPaint()

                                        onPaint: {
                                            var ctx = getContext("2d")
                                            ctx.clearRect(0, 0, width, height)
                                            var c = root.phaseColor
                                            ctx.beginPath()
                                            ctx.arc(width / 2, height / 2, 7.5, -Math.PI * 0.5, Math.PI * 0.9, false)
                                            ctx.strokeStyle = Qt.rgba(c.r, c.g, c.b, 1.0)
                                            ctx.lineWidth = 2.4
                                            ctx.lineCap = "round"
                                            ctx.stroke()
                                        }

                                        RotationAnimation on rotation {
                                            from: 0
                                            to: 360
                                            duration: 820
                                            loops: Animation.Infinite
                                            running: activityCapsuleWrap.visible && root.activityBusy
                                        }
                                    }

                                    // Pause glyph (two vertical bars)
                                    Row {
                                        anchors.centerIn: parent
                                        spacing: 3
                                        visible: !root.activityBusy && (root.paused || root.effectivePhase === "paused")
                                        Rectangle { width: 2.5; height: 8; radius: 1; color: root.phaseColor }
                                        Rectangle { width: 2.5; height: 8; radius: 1; color: root.phaseColor }
                                    }

                                    // Done checkmark glyph
                                    Text {
                                        anchors.centerIn: parent
                                        visible: !root.activityBusy && (root.effectivePhase === "done" || root.effectivePhase === "success")
                                        textFormat: Text.PlainText
                                        text: "✓"
                                        color: root.phaseColor
                                        font.pixelSize: 12
                                        font.bold: true
                                    }

                                    // Error glyph
                                    Text {
                                        anchors.centerIn: parent
                                        visible: !root.activityBusy && (root.effectivePhase === "error" || root.effectivePhase === "failed")
                                        textFormat: Text.PlainText
                                        text: "!"
                                        color: root.phaseColor
                                        font.pixelSize: 12
                                        font.bold: true
                                    }

                                    // Idle static dot
                                    Rectangle {
                                        anchors.centerIn: parent
                                        visible: !root.activityBusy &&
                                            !root.paused &&
                                            root.effectivePhase !== "paused" &&
                                            root.effectivePhase !== "done" &&
                                            root.effectivePhase !== "success" &&
                                            root.effectivePhase !== "error" &&
                                            root.effectivePhase !== "failed"
                                        width: 7
                                        height: 7
                                        radius: 3.5
                                        color: root.phaseColor
                                    }
                                }

                                // Agent pill
                                Rectangle {
                                    visible: root.activityAgentName.length > 0
                                    height: 20
                                    width: Math.min(138, agentPillRow.implicitWidth + 14)
                                    radius: 10
                                    color: Qt.rgba(root.activityAgentColor.r, root.activityAgentColor.g, root.activityAgentColor.b, 0.17)
                                    border.color: Qt.rgba(root.activityAgentColor.r, root.activityAgentColor.g, root.activityAgentColor.b, 0.48)
                                    border.width: 1
                                    anchors.verticalCenter: parent.verticalCenter

                                    Row {
                                        id: agentPillRow
                                        anchors.centerIn: parent
                                        spacing: 5

                                        Rectangle {
                                            width: 6
                                            height: 6
                                            radius: 3
                                            color: root.activityAgentColor
                                            anchors.verticalCenter: parent.verticalCenter
                                        }

                                        Text {
                                            id: agentNameLbl
                                            textFormat: Text.PlainText
                                            text: root.activityAgentName
                                            color: "#f4f7fc"
                                            font.pixelSize: 11
                                            font.bold: true
                                            elide: Text.ElideRight
                                            width: Math.min(agentNameMetrics.advanceWidth, 108)
                                            anchors.verticalCenter: parent.verticalCenter

                                            TextMetrics {
                                                id: agentNameMetrics
                                                font: agentNameLbl.font
                                                text: agentNameLbl.text
                                            }
                                        }
                                    }
                                }

                                // Phase label
                                Text {
                                    textFormat: Text.PlainText
                                    text: root.activityPhaseText
                                    color: root.phaseColor
                                    font.pixelSize: 12
                                    font.bold: true
                                    anchors.verticalCenter: parent.verticalCenter
                                }

                                // Confidence badge
                                Rectangle {
                                    visible: root.activityConfText.length > 0
                                    height: 18
                                    width: confLbl.implicitWidth + 10
                                    radius: 6
                                    color: Qt.rgba(root.activityConfColor.r, root.activityConfColor.g, root.activityConfColor.b, 0.16)
                                    border.color: Qt.rgba(root.activityConfColor.r, root.activityConfColor.g, root.activityConfColor.b, 0.42)
                                    border.width: 1
                                    anchors.verticalCenter: parent.verticalCenter

                                    Text {
                                        id: confLbl
                                        anchors.centerIn: parent
                                        textFormat: Text.PlainText
                                        text: root.activityConfText
                                        color: root.activityConfColor
                                        font.pixelSize: 10
                                        font.bold: true
                                    }
                                }

                                // Latency badge
                                Rectangle {
                                    visible: root.activityLatText.length > 0
                                    height: 18
                                    width: latLbl.implicitWidth + 10
                                    radius: 6
                                    color: "#182235"
                                    border.color: "#2b3854"
                                    border.width: 1
                                    anchors.verticalCenter: parent.verticalCenter

                                    Text {
                                        id: latLbl
                                        anchors.centerIn: parent
                                        textFormat: Text.PlainText
                                        text: root.activityLatText
                                        color: "#a9b1d6"
                                        font.pixelSize: 10
                                    }
                                }

                                // Live elapsed timer
                                Text {
                                    visible: root.activityElapsedText.length > 0
                                    textFormat: Text.PlainText
                                    text: root.activityElapsedText
                                    color: "#94a3b8"
                                    font.pixelSize: 11
                                    font.family: "monospace"
                                    anchors.verticalCenter: parent.verticalCenter
                                }

                                // Step counter pill (Step 2/5)
                                Rectangle {
                                    visible: root.activityStepText.length > 0
                                    height: 19
                                    width: stepLbl.implicitWidth + 12
                                    radius: 7
                                    color: "#1a2338"
                                    border.color: "#33415c"
                                    border.width: 1
                                    anchors.verticalCenter: parent.verticalCenter

                                    Text {
                                        id: stepLbl
                                        anchors.centerIn: parent
                                        textFormat: Text.PlainText
                                        text: root.activityStepText
                                        color: "#cbd5e1"
                                        font.pixelSize: 11
                                        font.bold: true
                                    }
                                }
                            }
                        }

                        // Main detail line
                        Text {
                            visible: root.activityDetailText.length > 0
                            width: parent.width
                            textFormat: Text.PlainText
                            text: root.activityDetailText
                            color: "#eef2ff"
                            font.pixelSize: 13
                            font.weight: Font.DemiBold
                            maximumLineCount: 1
                            elide: Text.ElideRight
                        }

                        // Optional goal subtitle (when distinct from detail)
                        Text {
                            visible: root.activityGoalText.length > 0
                            width: parent.width
                            textFormat: Text.PlainText
                            text: root.activityGoalText
                            color: "#8b9bbf"
                            font.pixelSize: 11
                            maximumLineCount: 1
                            elide: Text.ElideRight
                        }

                        // Breadcrumbs trail + mini metrics pill
                        Item {
                            visible: root.activityBreadcrumbsText.length > 0 || root.activityMetricsText.length > 0
                            width: parent.width
                            height: 16

                            Text {
                                visible: root.activityBreadcrumbsText.length > 0
                                anchors.left: parent.left
                                anchors.right: metricsPill.visible ? metricsPill.left : parent.right
                                anchors.rightMargin: metricsPill.visible ? 8 : 0
                                anchors.verticalCenter: parent.verticalCenter
                                textFormat: Text.PlainText
                                text: root.activityBreadcrumbsText
                                color: "#9aa8c7"
                                font.pixelSize: 11
                                maximumLineCount: 1
                                elide: Text.ElideMiddle
                            }

                            Rectangle {
                                id: metricsPill
                                visible: root.activityMetricsText.length > 0
                                anchors.right: parent.right
                                anchors.verticalCenter: parent.verticalCenter
                                height: 17
                                width: Math.min(200, metricsTextMetric.advanceWidth + 14)
                                radius: 6
                                color: "#151d2e"
                                border.color: "#2b3854"
                                border.width: 1

                                Text {
                                    id: metricsLbl
                                    anchors.centerIn: parent
                                    textFormat: Text.PlainText
                                    text: root.activityMetricsText
                                    color: "#7dcfff"
                                    font.pixelSize: 10
                                    font.bold: true
                                    elide: Text.ElideRight
                                    width: Math.min(metricsTextMetric.advanceWidth, 186)

                                    TextMetrics {
                                        id: metricsTextMetric
                                        font: metricsLbl.font
                                        text: metricsLbl.text
                                    }
                                }
                            }
                        }

                        // Compact multi-step progress strip
                        Row {
                            id: stepsRow
                            visible: root.activityStepsList.length > 0
                            spacing: 4
                            height: 6

                            Repeater {
                                model: root.activityStepsList

                                Rectangle {
                                    id: stepSegment
                                    required property var modelData
                                    readonly property string stKey: root.stepStatusKey(modelData)
                                    readonly property bool isStepActive: stKey === "active"
                                    width: isStepActive ? 22 : 12
                                    height: 5
                                    radius: 2.5
                                    anchors.verticalCenter: parent.verticalCenter
                                    color: {
                                        if (stKey === "done") return "#10b981"
                                        if (stKey === "active") return "#7dcfff"
                                        if (stKey === "error") return "#f7768e"
                                        return "#2b3854"
                                    }
                                    property real pulseVal: 1.0
                                    opacity: (isStepActive && root.activityBusy) ? pulseVal : 1.0

                                    Behavior on width { NumberAnimation { duration: 180; easing.type: Easing.OutCubic } }

                                    SequentialAnimation on pulseVal {
                                        running: activityCapsuleWrap.visible && stepSegment.isStepActive && root.activityBusy
                                        loops: Animation.Infinite
                                        NumberAnimation { from: 0.45; to: 1.0; duration: 650; easing.type: Easing.InOutSine }
                                        NumberAnimation { from: 1.0; to: 0.45; duration: 650; easing.type: Easing.InOutSine }
                                    }
                                }
                            }
                        }
                    }

                    // Sleek 3px progress bar track across the bottom
                    Rectangle {
                        id: progressTrack
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.bottom: parent.bottom
                        anchors.leftMargin: 14
                        anchors.rightMargin: 14
                        anchors.bottomMargin: 4
                        height: 3
                        radius: 1.5
                        color: "#1e273c"
                        clip: true

                        // Determinate progress fill
                        Rectangle {
                            visible: root.hasKnownProgress
                            anchors.left: parent.left
                            anchors.top: parent.top
                            anchors.bottom: parent.bottom
                            radius: 1.5
                            width: parent.width * root.activityProgress
                            color: root.phaseColor
                            Behavior on width { NumberAnimation { duration: 220; easing.type: Easing.OutCubic } }
                        }

                        // Indeterminate sliding shimmer when progress is unknown & busy
                        Rectangle {
                            id: shimmerBar
                            visible: !root.hasKnownProgress && root.activityBusy
                            width: Math.max(44, parent.width * 0.28)
                            height: parent.height
                            radius: 1.5
                            x: -width
                            gradient: Gradient {
                                orientation: Gradient.Horizontal
                                GradientStop { position: 0.0; color: "transparent" }
                                GradientStop { position: 0.35; color: root.phaseColor }
                                GradientStop { position: 0.50; color: "#ffffff" }
                                GradientStop { position: 0.65; color: root.phaseColor }
                                GradientStop { position: 1.0; color: "transparent" }
                            }

                            NumberAnimation on x {
                                from: -shimmerBar.width
                                to: progressTrack.width
                                duration: 1150
                                loops: Animation.Infinite
                                easing.type: Easing.InOutSine
                                running: activityCapsuleWrap.visible && !root.hasKnownProgress && root.activityBusy
                            }
                        }
                    }
                }
            }

            // -----------------------------------------------------------------
            // 4. Keystroke & Action Micro-Toast (above capsule or bottom-center)
            // -----------------------------------------------------------------
            Item {
                id: toastCardWrap
                visible: !root.stageHidden && root.toastActive
                anchors.horizontalCenter: parent.horizontalCenter
                anchors.bottom: parent.bottom
                anchors.bottomMargin: root.activityPillVisible ? (22 + activityCapsuleWrap.height + 10) : 26

                Behavior on anchors.bottomMargin { NumberAnimation { duration: 160; easing.type: Easing.OutCubic } }

                readonly property real maxToastW: Math.min(540, Math.max(200, root.safeWinW - 32))
                readonly property real expiryRemMs: root.toastEffectiveExpiryMs - root.nowMs
                readonly property real expiryFade: expiryRemMs < 240 ? Math.max(0.0, expiryRemMs / 240.0) : 1.0
                readonly property real titleMaxW: root.toastDetail.length > 0 ? 250 : 460
                readonly property real desiredRowW: (toastIconLbl.visible ? (toastIconLbl.implicitWidth + 7) : 0)
                    + Math.min(titleMaxW, toastTitleMetrics.advanceWidth)
                    + (toastDetailLbl.visible ? (12 + Math.min(220, toastDetailMetrics.advanceWidth)) : 0)

                width: Math.min(maxToastW, Math.max(140, desiredRowW + 28))
                height: Math.max(34, toastRow.implicitHeight + 14)
                opacity: root.toastEnterOpacity * expiryFade
                Behavior on opacity { NumberAnimation { duration: 100; easing.type: Easing.OutCubic } }

                transform: Translate { y: root.toastSlideOffset }

                TextMetrics {
                    id: toastTitleMetrics
                    font.pixelSize: 12
                    font.bold: true
                    text: root.toastTitle
                }
                TextMetrics {
                    id: toastDetailMetrics
                    font.pixelSize: 11
                    text: root.toastDetail
                }

                ParallelAnimation {
                    id: toastEnterAnim
                    NumberAnimation { target: root; property: "toastSlideOffset"; from: 10; to: 0; duration: 180; easing.type: Easing.OutCubic }
                    NumberAnimation { target: root; property: "toastEnterOpacity"; from: 0.0; to: 1.0; duration: 160; easing.type: Easing.OutCubic }
                }

                Rectangle {
                    anchors.fill: parent
                    anchors.leftMargin: 1
                    anchors.topMargin: 4
                    anchors.rightMargin: -1
                    anchors.bottomMargin: -4
                    radius: 12
                    color: "#5504070e"
                }

                Rectangle {
                    anchors.fill: parent
                    radius: 11
                    color: "#ee0d111a"
                    border.color: Qt.rgba(root.toastColor.r, root.toastColor.g, root.toastColor.b, 0.5)
                    border.width: 1
                    clip: true

                    Rectangle {
                        anchors.left: parent.left
                        anchors.top: parent.top
                        anchors.bottom: parent.bottom
                        width: 3.5
                        color: root.toastColor
                    }

                    Row {
                        id: toastRow
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.verticalCenter: parent.verticalCenter
                        anchors.leftMargin: 13
                        anchors.rightMargin: 11
                        spacing: 7

                        Text {
                            id: toastIconLbl
                            visible: root.toastIcon.length > 0
                            textFormat: Text.PlainText
                            text: root.toastIcon
                            color: root.toastColor
                            font.pixelSize: 13
                            anchors.verticalCenter: parent.verticalCenter
                        }

                        Text {
                            id: toastTitleLbl
                            textFormat: Text.PlainText
                            text: root.toastTitle
                            color: "#f4f7fc"
                            font.pixelSize: 12
                            font.bold: true
                            maximumLineCount: 1
                            elide: Text.ElideRight
                            width: Math.min(toastTitleMetrics.advanceWidth, toastDetailLbl.visible ? 250 : (toastCardWrap.width - 28))
                            anchors.verticalCenter: parent.verticalCenter
                        }

                        Rectangle {
                            visible: toastDetailLbl.visible
                            width: 3
                            height: 3
                            radius: 1.5
                            color: "#565f89"
                            anchors.verticalCenter: parent.verticalCenter
                        }

                        Text {
                            id: toastDetailLbl
                            visible: root.toastDetail.length > 0
                            textFormat: Text.PlainText
                            text: root.toastDetail
                            color: "#a9b1d6"
                            font.pixelSize: 11
                            maximumLineCount: 1
                            elide: Text.ElideRight
                            width: Math.max(0, toastCardWrap.width - 24 - (toastIconLbl.visible ? (toastIconLbl.implicitWidth + 7) : 0) - toastTitleLbl.width - 17)
                            anchors.verticalCenter: parent.verticalCenter
                        }
                    }
                }
            }

            // -----------------------------------------------------------------
            // 5. Upgraded Click Ripple Trail (420ms ring + ~1050ms action meta-tag)
            // -----------------------------------------------------------------
            Item {
                id: rippleLayer
                visible: !root.stageHidden && (root.rippleActive || root.rippleMetaActive)
                anchors.fill: parent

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

                // Floating action meta-tag (auto-clamped inside overlayWin bounds)
                Item {
                    id: rippleTag
                    visible: root.rippleMetaActive && root.rippleLabel.length > 0
                    property real tagSlideY: 0
                    property real tagOpacity: 0.0
                    readonly property color rippleClr: root.rippleColor
                    readonly property string rConfText: root.formatConfidence(root.rippleConfidence)
                    readonly property color rConfColor: root.safeColor(root.confidenceColorHex(root.rippleConfidence), "#10b981")
                    readonly property string rLatText: root.formatLatency(root.rippleLatencyMs)

                    width: Math.min(310, rippleTagRow.implicitWidth + 18)
                    height: 26
                    x: (root.rippleX + 18 + width <= root.safeWinW - 12)
                        ? Math.max(12, root.rippleX + 18)
                        : Math.max(12, Math.min(root.safeWinW - width - 12, root.rippleX - width - 18))
                    y: (root.rippleY - 34 >= 12)
                        ? Math.min(root.safeWinH - height - 12, root.rippleY - 34)
                        : Math.min(root.safeWinH - height - 12, Math.max(12, root.rippleY + 20))
                    opacity: tagOpacity
                    transform: Translate { y: rippleTag.tagSlideY }

                    ParallelAnimation {
                        id: rippleLabelAnim
                        onStopped: root.rippleMetaActive = false
                        NumberAnimation { target: rippleTag; property: "tagSlideY"; from: 6; to: 0; duration: 140; easing.type: Easing.OutCubic }
                        SequentialAnimation {
                            NumberAnimation { target: rippleTag; property: "tagOpacity"; from: 0.0; to: 1.0; duration: 110; easing.type: Easing.OutCubic }
                            PauseAnimation { duration: 660 }
                            NumberAnimation { target: rippleTag; property: "tagOpacity"; from: 1.0; to: 0.0; duration: 280; easing.type: Easing.OutQuad }
                        }
                    }

                    Rectangle {
                        anchors.fill: parent
                        anchors.leftMargin: 1
                        anchors.topMargin: 3
                        anchors.rightMargin: -1
                        anchors.bottomMargin: -3
                        radius: 9
                        color: "#5504070e"
                    }

                    Rectangle {
                        anchors.fill: parent
                        radius: 9
                        color: "#ee0d111a"
                        border.color: Qt.rgba(rippleTag.rippleClr.r, rippleTag.rippleClr.g, rippleTag.rippleClr.b, 0.72)
                        border.width: 1

                        Row {
                            id: rippleTagRow
                            anchors.centerIn: parent
                            spacing: 6

                            Rectangle {
                                width: 6
                                height: 6
                                radius: 3
                                color: root.rippleColor
                                anchors.verticalCenter: parent.verticalCenter
                            }

                            Text {
                                id: rippleTagLbl
                                textFormat: Text.PlainText
                                text: root.rippleLabel
                                color: "#f4f7fc"
                                font.pixelSize: 12
                                font.bold: true
                                elide: Text.ElideRight
                                width: Math.min(rippleLblMetrics.advanceWidth, 200)
                                anchors.verticalCenter: parent.verticalCenter

                                TextMetrics {
                                    id: rippleLblMetrics
                                    font: rippleTagLbl.font
                                    text: rippleTagLbl.text
                                }
                            }

                            Rectangle {
                                visible: rippleTag.rConfText.length > 0
                                height: 16
                                width: rConfLbl.implicitWidth + 8
                                radius: 5
                                color: Qt.rgba(rippleTag.rConfColor.r, rippleTag.rConfColor.g, rippleTag.rConfColor.b, 0.18)
                                border.color: Qt.rgba(rippleTag.rConfColor.r, rippleTag.rConfColor.g, rippleTag.rConfColor.b, 0.45)
                                border.width: 1
                                anchors.verticalCenter: parent.verticalCenter

                                Text {
                                    id: rConfLbl
                                    anchors.centerIn: parent
                                    textFormat: Text.PlainText
                                    text: rippleTag.rConfText
                                    color: rippleTag.rConfColor
                                    font.pixelSize: 10
                                    font.bold: true
                                }
                            }

                            Text {
                                visible: rippleTag.rLatText.length > 0
                                textFormat: Text.PlainText
                                text: rippleTag.rLatText
                                color: "#94a3b8"
                                font.pixelSize: 10
                                anchors.verticalCenter: parent.verticalCenter
                            }
                        }
                    }
                }
            }
        }
    }
}
