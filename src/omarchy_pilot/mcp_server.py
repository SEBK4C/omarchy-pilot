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
from .controller import OmarchyPilot, PilotPaused, build_t3_gallery_html
from .discovery import discover
from .hosts import resolve_host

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
        "name": "omarchy_audit_history",
        "description": "Return recorded redacted steps, credential alerts, and interactive HTML gallery path for the target Omarchy host.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": HOST_PROP,
            },
        },
    },
]


def _reply(msg: dict[str, Any]):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def main():
    default_host = os.environ.get("OMARCHY_PILOT_HOST", "local")
    backend = os.environ.get("OMARCHY_PILOT_BACKEND", "openrouter-hybrid")
    planner = os.environ.get("OMARCHY_PILOT_PLANNER", "gpt-6.2-sol")
    pilots: dict[str, OmarchyPilot] = {}
    agent_names: dict[str, str] = {}      # last name chosen with omarchy_agent_identify, reused on other hosts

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

            req_id = req.get("id")
            method = req.get("method")
            params = req.get("params") or {}

            if method == "initialize":
                _reply({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "serverInfo": {"name": "omarchy-pilot", "version": __version__},
                        "capabilities": {"tools": {}},
                    },
                })
            elif method == "notifications/initialized":
                continue
            elif method == "tools/list":
                _reply({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
            elif method == "tools/call":
                name = params.get("name")
                args = params.get("arguments") or {}
                try:
                    if name == "omarchy_list_hosts":
                        out: Any = {"default_host": default_host, **discover(refresh=bool(args.get("refresh")), include_candidates=False)}
                    elif name == "omarchy_discover_hosts":
                        out = {"default_host": default_host, **discover(probe_names=args.get("probe") or [], refresh=bool(args.get("refresh")))}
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

                    _reply({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"content": [{"type": "text", "text": json.dumps(out, indent=2)}]},
                    })
                except PilotPaused as e:
                    # Not an error: the human took over. Say so plainly so the agent stops instead of retrying.
                    _reply({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"content": [{"type": "text", "text": json.dumps({"ok": False, "paused": True, "message": str(e)}, indent=2)}]},
                    })
                except Exception as e:
                    _reply({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"isError": True, "content": [{"type": "text", "text": str(e)}]},
                    })
            elif req_id is not None:
                _reply({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}})
    finally:
        for p in pilots.values():
            p.close()


if __name__ == "__main__":
    main()
