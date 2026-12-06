#!/usr/bin/env python3
"""
Stdio MCP server (`omarchy-pilot-mcp`) supporting multiple Omarchy hosts
(e.g., `desktop-host` / `omarchy`, `dev-workstation`, `local`, or any host in
`~/.config/omarchy-pilot/hosts.json`).

Every tool accepts an optional `host` argument so you can tell your AI agent
"do this on desktop-host" or "do this on dev-workstation" seamlessly in one session.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any

from . import __version__
from .action_guard import ACTION_GUARD_TOOLS, ActionGuard, handle_tool_call as handle_guard_tool
from .ax_tree import AX_TREE_TOOLS, AXToolHandler
from .controller import DesktopLocked, OmarchyPilot, PilotPaused, build_t3_gallery_html
from .discovery import discover
from .hosts import resolve_host
from .input_actions import INPUT_ACTION_TOOLS, ActionRequest, execute_action
from .live_email_drafter import EMAIL_DRAFTER_TOOLS, LiveEmailDrafter, handle_email_tool
from .predictive_prefetch import PREFETCH_TOOLS, PredictivePrefetchEngine
from .room_copilot import ROOM_COPILOT_TOOLS, RoomCopilot
from .virtual_output import (
    VIRTUAL_OUTPUT_TOOLS,
    VirtualOutputManager,
    handle_tool_call as handle_virtual_stage_tool,
    local_runner,
    ssh_runner,
)

HOST_PROP = {
    "type": "string",
    "description": "Target Omarchy machine name or alias (e.g. 'desktop-host', 'omarchy', 'dev-workstation', 'local'). Defaults to OMARCHY_PILOT_HOST or 'local'.",
}
WINDOW_SCOPE_PROP = {
    "type": "string",
    "description": "Optional window class/title substring (e.g. 'wikipedia', 'chromium', 'ghostty') to isolate screenshots & clicks to only that window so sibling agents (e.g. Blender) stay untouched.",
}
WORKSPACE_PROP = {
    "type": "integer",
    "description": "Optional Hyprland workspace ID to switch to before acting.",
}

PARK_PROP = {
    "type": "boolean",
    "description": "Put the cursor and keyboard focus back where they were after acting. Default: true when window_scope is set (someone else is using the desktop), false otherwise.",
}

TOOLS = [
    {
        "name": "omarchy_list_hosts",
        "description": (
            "Which machines does this controller have virtual-desktop access to right now? Returns every known "
            "Omarchy desktop with a live `access` status (ready / paused / offline / no-session / unreachable), its "
            "tailnet name, desktop user, monitor and HUD state. Known hosts are re-checked over SSH (cached 5 min) "
            "only while Tailscale reports them online. Use the `name` or any alias as the `host` argument of the other tools."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"refresh": {"type": "boolean", "default": False, "description": "Ignore the probe cache and check every known host now."}},
        },
    },
    {
        "name": "omarchy_discover_hosts",
        "description": (
            "Find new Omarchy desktops on the Tailscale tailnet. Without `probe` this contacts nothing new: it lists "
            "tailnet peers that are Linux, online and have a documented SSH path as `candidates`. Tailscale cannot tell "
            "a desktop from a server, so a candidate is only confirmed by logging in: pass its name in `probe` ONLY for a "
            "machine the user named or that is expected to be an Omarchy desktop (max 4 per call; never sweep the list, "
            "most candidates are servers). A machine that answers as a pilot desktop is enrolled and becomes a known host."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "probe": {"type": "array", "items": {"type": "string"}, "description": "Tailnet peer names to log into and check."},
                "refresh": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "omarchy_agent_identify",
        "description": "Name this agent on the target desktop's HUD (a small coloured pill, e.g. 'Browser' next to another agent's 'Blender') so people at the screen can see who is acting where.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": HOST_PROP,
                "name": {"type": "string", "description": "Short label, up to 24 characters."},
                "color": {"type": "string", "description": "Optional hex colour like #10B981."},
            },
            "required": ["name"],
        },
    },
    {
        "name": "omarchy_pause",
        "description": "Freeze every pilot agent on the target desktop (same as the HUD Pause button): no screenshots, no clicks until a human at that machine resumes. There is no resume tool on purpose.",
        "inputSchema": {"type": "object", "properties": {"host": HOST_PROP}},
    },
    {
        "name": "omarchy_screenshot_audit",
        "description": "Capture the live Omarchy desktop, run always-on CredentialGuard redaction, log to audit/VictoriaLogs, and push to the lower-right Omarchy audit HUD.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": HOST_PROP,
                "window_scope": WINDOW_SCOPE_PROP,
                "workspace": WORKSPACE_PROP,
                "title": {"type": "string", "default": "Audit Snapshot"},
            },
        },
    },
    {
        "name": "omarchy_locate_and_click",
        "description": "Fast single-step click (~350ms parallel CredentialGuard + decision box). Annotations are OFF by default (only a brief 420ms fading click ripple) so actions stay ultra-fast; set annotate=true only if you want a persistent box/callout left on screen.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": HOST_PROP,
                "window_scope": WINDOW_SCOPE_PROP,
                "workspace": WORKSPACE_PROP,
                "park_cursor": PARK_PROP,
                "target": {"type": "string", "description": "Visual description of the UI element to click"},
                "type_text": {"type": "string", "description": "Optional text to type after clicking"},
                "submit": {"type": "boolean", "default": False},
                "double": {"type": "boolean", "default": False},
                "annotate": {"type": "boolean", "default": False, "description": "Set true only to leave a persistent annotation box on screen; false (default) uses a fast fading ripple."},
                "ttl_seconds": {"type": "number", "default": 0, "description": "Auto-fade TTL in seconds when annotate=true (0 = pinned until cleared)."},
                "note": {"type": "string", "default": ""},
            },
            "required": ["target"],
        },
    },
    {
        "name": "omarchy_autonomous_run",
        "description": "Ultra-fast pure System-1 multi-screen sprint: executes a sequence of clicks/typing/navigation across multiple screens (e.g., clicking through Wikipedia or search pages) at decision-model speed (~350-500ms/step) with ZERO LLM round-trips between screens. Always runs CredentialGuard in parallel and stops cleanly if confidence drops or a wait_for condition fails. If the human presses Pause on the machine the sprint waits about 20 s, then returns `paused: true` with the steps done so far: tell the user and do not retry until they resume.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": HOST_PROP,
                "window_scope": WINDOW_SCOPE_PROP,
                "workspace": WORKSPACE_PROP,
                "park_cursor": PARK_PROP,
                "goal": {"type": "string", "description": "Optional overall goal label displayed on the desktop HUD activity capsule."},
                "scroll_if_missing": {"type": "boolean", "default": True, "description": "Automatically scroll down and re-localize if a target isn't visible above the fold."},
                "steps": {
                    "type": "array",
                    "description": "Ordered actions executed autonomously by the System-1 decision loop.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "action": {"type": "string", "enum": ["click", "double_click", "key", "scroll"], "default": "click"},
                            "target": {"type": "string", "description": "Visual element description for click actions"},
                            "type_text": {"type": "string"},
                            "submit": {"type": "boolean", "default": False},
                            "key": {"type": "string"},
                            "delta": {"type": "integer"},
                            "wait_for": {"type": "string", "description": "Optional System-1 noul check before executing this step"},
                            "wait_s": {"type": "number", "description": "Seconds to wait after step for page paint (default 0.45)"},
                        },
                    },
                },
                "annotate": {"type": "boolean", "default": False, "description": "Keep false (default) for maximum speed with brief click ripples only."},
                "settle_s": {"type": "number", "default": 0.45},
            },
            "required": ["steps"],
        },
    },
    {
        "name": "omarchy_annotate_screen",
        "description": "Draw live glowing boxes and explanatory callouts directly over key points on the live Omarchy screen via Quickshell overlay.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": HOST_PROP,
                "window_scope": WINDOW_SCOPE_PROP,
                "topic": {"type": "string", "description": "Topic or question to visually explain on screen"},
                "ttl_seconds": {"type": "number", "default": 20, "description": "Auto-fade TTL in seconds (default 20s; 0 = keep until Clear)."},
            },
            "required": ["topic"],
        },
    },
    {
        "name": "omarchy_clear_annotations",
        "description": "Clear live on-screen highlight boxes and callouts on the target Omarchy host.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": HOST_PROP,
            },
        },
    },
    {
        "name": "omarchy_set_status",
        "description": (
            "Update or clear live UX status on the target Omarchy desktop HUD (loading/phase capsule, "
            "progress checklist, breadcrumbs, goal, or ephemeral secret-sanitized action toast)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": HOST_PROP,
                "action": {
                    "type": "string",
                    "enum": ["set", "clear", "toast", "stage_card", "clear_stage_card"],
                    "default": "set",
                    "description": "'set' updates activity capsule, 'clear' hides status/toast, 'toast' emits an ephemeral action toast, 'stage_card' shows a floating boxless message.",
                },
                "phase": {"type": "string", "default": "waiting"},
                "phase_label": {"type": "string"},
                "detail": {"type": "string", "default": ""},
                "goal": {"type": "string"},
                "route": {
                    "type": "object",
                    "properties": {
                        "from": {"type": "string"},
                        "to": {"type": "string"},
                        "current": {"type": "string"},
                        "budget_s": {"type": "number"},
                    },
                },
                "body": {"type": "string"},
                "route_from": {"type": "string"},
                "route_to": {"type": "string"},
                "budget_s": {"type": "number"},
                "badge": {"type": "string"},
                "countdown": {"type": "string"},
                "position": {"type": "string", "enum": ["center", "top"], "default": "center"},
                "dim_background": {"type": "boolean", "default": False},
                "step_index": {"type": "integer"},
                "step_total": {"type": "integer"},
                "progress": {"type": "number"},
                "busy": {"type": "boolean"},
                "scope": {"type": "string"},
                "breadcrumbs": {"type": "array", "items": {"type": "string"}},
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "label": {"type": "string"},
                            "status": {"type": "string", "enum": ["pending", "active", "done", "error", "paused"]},
                        },
                    },
                },
                "ttl_ms": {"type": "integer"},
                "title": {"type": "string"},
                "kind": {"type": "string", "default": "info"},
                "icon": {"type": "string", "default": ""},
                "color": {"type": "string"},
                "secret": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "omarchy_audit_history",
        "description": "Return recorded redacted steps, credential alerts, and interactive HTML gallery path for the target Omarchy host.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": HOST_PROP,
            },
        },
    },
    *INPUT_ACTION_TOOLS,
    *AX_TREE_TOOLS,
    *VIRTUAL_OUTPUT_TOOLS,
    *ACTION_GUARD_TOOLS,
    *PREFETCH_TOOLS,
    *EMAIL_DRAFTER_TOOLS,
    *ROOM_COPILOT_TOOLS,
]

_INPUT_TOOL_NAMES = {t["name"] for t in INPUT_ACTION_TOOLS}
_AX_TOOL_NAMES = {t["name"] for t in AX_TREE_TOOLS}
_STAGE_TOOL_NAMES = {t["name"] for t in VIRTUAL_OUTPUT_TOOLS}
_GUARD_TOOL_NAMES = {t["name"] for t in ACTION_GUARD_TOOLS}
_PREFETCH_TOOL_NAMES = {t["name"] for t in PREFETCH_TOOLS}
_EMAIL_TOOL_NAMES = {t["name"] for t in EMAIL_DRAFTER_TOOLS}
_ROOM_TOOL_NAMES = {t["name"] for t in ROOM_COPILOT_TOOLS}


class _SmartToolRuntime:
    """Lazy per-session stateful runtime backing all SOTA & Ambient Room MCP tools."""

    def __init__(self) -> None:
        self.guard = ActionGuard()
        self.ax_handler = AXToolHandler(guard=self.guard)
        self.prefetch = PredictivePrefetchEngine()
        self.email_drafter = LiveEmailDrafter()
        self.room = RoomCopilot(
            guard=self.guard,
            prefetch=self.prefetch,
            email_drafter=self.email_drafter,
        )
        self._stage_managers: dict[str, VirtualOutputManager] = {}

    def stage_manager(self, host: str | None, default_host: str) -> VirtualOutputManager:
        target, _ = resolve_host(host or default_host)
        if target not in self._stage_managers:
            runner = local_runner if target in ("local", "localhost") else ssh_runner(target)
            self._stage_managers[target] = VirtualOutputManager(runner=runner)
        return self._stage_managers[target]

    def close(self) -> None:
        try:
            self.prefetch.shutdown()
        except Exception:
            pass


_DEFAULT_RUNTIME: _SmartToolRuntime | None = None


def _get_default_runtime() -> _SmartToolRuntime:
    global _DEFAULT_RUNTIME
    if _DEFAULT_RUNTIME is None:
        _DEFAULT_RUNTIME = _SmartToolRuntime()
    return _DEFAULT_RUNTIME


def _reply(msg: dict[str, Any]):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def _handle_request(
    req: dict[str, Any],
    *,
    get_pilot: Any,
    default_host: str,
    agent_names: dict[str, str],
    runtime: _SmartToolRuntime | None = None,
) -> dict[str, Any] | None:
    """Dispatch a single JSON-RPC request and return the response dict (or None for notifications)."""
    req_id = req.get("id")
    method = req.get("method")
    params = req.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "omarchy-pilot", "version": __version__},
                "capabilities": {"tools": {}},
            },
        }
    if method == "notifications/initialized":
        return None
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        try:
            if name == "omarchy_list_hosts":
                out: Any = {"default_host": default_host, **discover(refresh=bool(args.get("refresh")), include_candidates=False)}
            elif name == "omarchy_discover_hosts":
                out = {"default_host": default_host, **discover(probe_names=args.get("probe") or [], refresh=bool(args.get("refresh")))}
            elif name in _INPUT_TOOL_NAMES:
                action_kind = str(name).removeprefix("omarchy_")
                params_clean = {k: v for k, v in args.items() if k != "host"}
                res = execute_action(ActionRequest(action=action_kind, params=params_clean))
                out = res.to_dict() if hasattr(res, "to_dict") else vars(res)
            elif name in _AX_TOOL_NAMES:
                rt = runtime or _get_default_runtime()
                out = rt.ax_handler.handle(name, args)
            elif name in _STAGE_TOOL_NAMES:
                rt = runtime or _get_default_runtime()
                mgr = rt.stage_manager(args.get("host"), default_host)
                out = handle_virtual_stage_tool(mgr, name, args)
            elif name in _GUARD_TOOL_NAMES:
                rt = runtime or _get_default_runtime()
                out = handle_guard_tool(name, args, guard=rt.guard)
            elif name in _PREFETCH_TOOL_NAMES:
                rt = runtime or _get_default_runtime()
                if name == "omarchy_predictive_prefetch":
                    cands = rt.prefetch.observe_utterance(
                        str(args.get("transcript_window") or args.get("text") or ""),
                        float(args.get("video_t", 0.0) or 0.0),
                        active_entities=args.get("active_entities"),
                    )
                    out = {
                        "dispatched": [vars(c) for c in cands],
                        "ready": [vars(c) for c in rt.prefetch.top_ready(limit=5)],
                    }
                else:
                    query = str(args.get("query") or "").strip()
                    hit = rt.prefetch.serve_instant(query) if query else None
                    out = {
                        "hit": vars(hit) if hit is not None else None,
                        "ready": [vars(c) for c in rt.prefetch.top_ready(limit=5)],
                        "stats": vars(rt.prefetch.stats()),
                    }
            elif name in _EMAIL_TOOL_NAMES:
                rt = runtime or _get_default_runtime()
                out = handle_email_tool(rt.email_drafter, name, args)
            elif name in _ROOM_TOOL_NAMES:
                rt = runtime or _get_default_runtime()
                out = rt.room.dispatch_tool_call(name, args)
            else:
                p = get_pilot(args.get("host"))
                if "park_cursor" in args:
                    p.park_cursor = None if args["park_cursor"] is None else bool(args["park_cursor"])
                if name == "omarchy_agent_identify":
                    agent_names["name"] = args["name"]
                    p.set_agent(name=args["name"], color=args.get("color"))
                    out = {"host": p.host, "agent": p.agent_name, "color": p.agent_color}
                elif name == "omarchy_pause":
                    out = {"host": p.host, **p.pause(), "resume": "Only on the machine: HUD ▶ Resume, Super+Shift+Escape, or `omarchy-pilot-hud-cmd resume`."}
                elif name == "omarchy_screenshot_audit":
                    _, safe, audit, cap_ms, _ = p.capture_safe(
                        "mcp_snapshot",
                        window_scope=args.get("window_scope"),
                        workspace=args.get("workspace"),
                    )
                    out = p.record_frame(
                        step_id="mcp_snapshot",
                        title=args.get("title", "Audit Snapshot"),
                        summary=f"Captured in {cap_ms:.0f}ms; credential_audit={audit.reason}",
                        safe_img=safe,
                        audit=audit,
                        latency_ms=audit.latency_ms,
                        models=audit.check_model,
                    )
                elif name == "omarchy_locate_and_click":
                    out = p.locate_and_click(
                        args["target"],
                        type_text=args.get("type_text"),
                        submit=bool(args.get("submit", False)),
                        double=bool(args.get("double", False)),
                        annotate=bool(args.get("annotate", False)),
                        ttl_seconds=float(args.get("ttl_seconds", 0.0)),
                        window_scope=args.get("window_scope"),
                        workspace=args.get("workspace"),
                        note=args.get("note", ""),
                    )
                elif name == "omarchy_autonomous_run":
                    out = p.autonomous_run(
                        args["steps"],
                        goal=args.get("goal"),
                        annotate=bool(args.get("annotate", False)),
                        settle_s=float(args.get("settle_s", 0.45)),
                        window_scope=args.get("window_scope"),
                        workspace=args.get("workspace"),
                        scroll_if_missing=bool(args.get("scroll_if_missing", True)),
                    )
                elif name == "omarchy_annotate_screen":
                    res = p.annotate_topic(
                        args["topic"],
                        ttl_seconds=float(args.get("ttl_seconds", 20.0)),
                        window_scope=args.get("window_scope"),
                    )
                    out = {
                        "headline": res["plan"].headline,
                        "overview": res["plan"].overview,
                        "overlays": res["overlays"],
                        "frame": res["frame"],
                    }
                elif name == "omarchy_clear_annotations":
                    p.clear_live_overlays()
                    out = {"cleared": True, "host": p.host}
                elif name == "omarchy_set_status":
                    status_action = str(args.get("action") or "set").strip().lower()
                    if status_action == "clear":
                        p.clear_activity(now=True)
                        out = {"ok": True, "host": p.host, "action": "clear"}
                    elif status_action == "toast":
                        toast = p.emit_action_toast(
                            args.get("title") or args.get("detail") or "Action",
                            detail=args.get("detail", ""),
                            kind=args.get("kind", "info"),
                            icon=args.get("icon", ""),
                            color=args.get("color"),
                            ttl_ms=int(args.get("ttl_ms", 2200)),
                            secret=bool(args.get("secret", False)),
                            now=True,
                        )
                        out = {"ok": True, "host": p.host, "action": "toast", "toast": toast}
                    elif status_action == "set":
                        act = p.set_activity(
                            phase=args.get("phase") or "waiting",
                            detail=args.get("detail", ""),
                            phase_label=args.get("phase_label"),
                            goal=args.get("goal"),
                            route=args.get("route"),
                            step_index=args.get("step_index"),
                            step_total=args.get("step_total"),
                            progress=args.get("progress"),
                            busy=args.get("busy"),
                            scope=args.get("scope"),
                            breadcrumbs=args.get("breadcrumbs"),
                            steps=args.get("steps"),
                            ttl_ms=args.get("ttl_ms"),
                            now=True,
                        )
                        out = {"ok": True, "host": p.host, "action": "set", "activity": act}
                    elif status_action == "stage_card":
                        card = p.show_stage_message(
                            args.get("title") or args.get("detail") or "Omarchy Pilot",
                            body=args.get("body") or args.get("detail", ""),
                            route_from=args.get("route_from", ""),
                            route_to=args.get("route_to", ""),
                            budget_s=args.get("budget_s"),
                            badge=args.get("badge", ""),
                            countdown=args.get("countdown", ""),
                            position=args.get("position", "center"),
                            color=args.get("color") or "#7dcfff",
                            dim_background=bool(args.get("dim_background", False)),
                            ttl_ms=int(args.get("ttl_ms", 8000)),
                            now=True,
                        )
                        out = {"ok": True, "host": p.host, "action": "stage_card", "stage_card": card}
                    elif status_action == "clear_stage_card":
                        p.clear_stage_message(now=True)
                        out = {"ok": True, "host": p.host, "action": "clear_stage_card"}
                    else:
                        raise ValueError(f"Unknown status action: {status_action}")
                elif name == "omarchy_audit_history":
                    gallery_path = p.out_dir / "gallery.html"
                    gallery_path.write_text(
                        build_t3_gallery_html(p.frames, title=f"Omarchy Pilot ({p.host}) — Audit Gallery"),
                        encoding="utf-8",
                    )
                    out = {
                        "host": p.host,
                        "run_id": p.run_id,
                        "frame_count": len(p.frames),
                        "credential_alerts": p.credential_alerts,
                        "total_cost_usd": round(p.total_cost_usd, 6),
                        "gallery_html": str(gallery_path),
                        "frames": p.frames,
                    }
                else:
                    raise ValueError(f"Unknown tool: {name}")

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(out, indent=2)}]},
            }
        except PilotPaused as e:
            # Not an error: the human took over. Say so plainly so the agent stops instead of retrying.
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps({"ok": False, "paused": True, "message": str(e)}, indent=2)}]},
            }
        except DesktopLocked as e:
            # Not a crash: the remote desktop is locked. Report clearly so the agent asks the human to unlock.
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{
                        "type": "text",
                        "text": json.dumps({
                            "ok": False,
                            "desktop_locked": True,
                            "message": str(e) or "The remote desktop is locked. Ask the human to unlock it before automating.",
                        }, indent=2),
                    }]
                },
            }
        except Exception as e:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"isError": True, "content": [{"type": "text", "text": str(e)}]},
            }
    if req_id is not None:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
    return None


def main():
    default_host = os.environ.get("OMARCHY_PILOT_HOST", "local")
    backend = os.environ.get("OMARCHY_PILOT_BACKEND", "openrouter-hybrid")
    planner = os.environ.get("OMARCHY_PILOT_PLANNER", "gpt-6.2-sol")
    pilots: dict[str, OmarchyPilot] = {}
    agent_names: dict[str, str] = {}      # last name chosen with omarchy_agent_identify, reused on other hosts
    runtime = _SmartToolRuntime()

    def get_pilot(requested_host: str | None) -> OmarchyPilot:
        target, label = resolve_host(requested_host or default_host)
        if target not in pilots:
            p = OmarchyPilot(host=target, backend_name=backend, planner_key=planner, agent_name=agent_names.get("name"))
            p.hud_headline = f"Omarchy Pilot — {label}"
            pilots[target] = p
        return pilots[target]

    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                continue

            resp = _handle_request(
                req,
                get_pilot=get_pilot,
                default_host=default_host,
                agent_names=agent_names,
                runtime=runtime,
            )
            if resp is not None:
                _reply(resp)
    finally:
        runtime.close()
        for p in pilots.values():
            p.close()


if __name__ == "__main__":
    main()
