# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Primary user:** Technical founders, engineers, and power users running Omarchy Linux (Hyprland + Quickshell) who delegate live desktop actions to AI agents or run an ambient meeting-room co-pilot on a 1920x1200 conference display.
- **Room audience (Projector & Live Slides):** 2–6 people sitting 3–4 meters from a shared conference screen during a fast-moving discussion or live technical debate, glancing up to verify a fact, read the live argument structure, or approve an outgoing follow-up email before anything leaves the room.

## Product Purpose

Make autonomous computer control and live ambient room intelligence immediately legible, trustworthy, and controllable by humans:
- Show what an agent sees, clicks, and redacts without intruding on active work.
- Turn spoken room conversation into structured, speaker-attributed concept diagrams, ahead-of-time verified references, and confirm-gated outgoing email drafts visible to everyone in the room.
- Guarantee human sovereignty: one-tap or hotkey Pause (`Super+Shift+Escape`) freezes all agents at the machine level, local OCR redacts visible credentials before upload, and external side-effects never send without explicit human confirmation.

## Positioning

Unlike generic headless browser bots or cloud SaaS meeting-note dashboards, `omarchy-pilot` operates directly on native Wayland/Hyprland desktops with sub-300 ms visual grounding, local pixel-diff OCR secret redaction, a zero-footprint native top-bar control center, and a room-scale projector surface built for real physical presence rather than laptop micro-reading.

## Operating Context

- **1920x1200 Live Projector View (`room_copilot.py`):** Displayed fullscreen on a conference monitor or projector in daylight or warmly lit studio rooms, read from 3–4 meters away. Must work fully offline as self-contained HTML/CSS/SVG without external CDN fonts.
- **920x520 Excalidraw Live Slides (`excalidraw_bridge.py`):** Compiled deterministically onto stock Excalidraw frames alongside live video and reference panes; human edits are preserved via `ag_...` element tagging.
- **Native Wayland Overlay & Top-Bar Widget (`hud_assets/shell.qml`, `bar_plugin/Panel.qml`):** Click-through `WlrLayer.Overlay` (unmapped when idle) plus `omarchy-shell` top-bar dropdown (`k4c.omarchy-pilot`) that follows live Omarchy desktop theme tokens and passes `omarchy plugin validate`.
- **Interactive Audited Action Gallery (`controller.py`):** Self-contained HTML viewer rendered inside T3 Code (`html_render`) for scrubbing redacted agent frames.

## Capabilities and Constraints

- All rendered HTML/SVG surfaces must remain self-contained and offline-capable (no external font CDNs or third-party scripts).
- Publicly mirrored to GitHub (`public-scrub check` must exit 0 with zero private hostnames, local home paths, or secret literals).
- Existing Python/MCP/HTML test contracts (`tests/test_room_copilot.py`, `tests/test_live_stage*.py`, `tests/test_ux_activity.py`, `tests/test_sota_integration.py`) and `omarchy plugin validate src/omarchy_pilot/bar_plugin` must remain green.
- Never fabricate commercial claims, customer logos, or unmeasured latency/accuracy numbers in UI copy.

## Evidence on Hand

- Live baseline projector capture: `before_projector.png` (rendered from `RoomCopilot.render_projector_dashboard_html()`).
- Real live-stage Excalidraw captures from `v10_veritasium_eval` and `v10_dwarkesh_eval` (`runs/live_stage/`).
- Verified benchmark ledger: `bench/live_stage/experiments_snapshot.json` and `bench/live_stage/cua_snapshot.json`.

## Product Principles

1. **Legibility at real distance:** Every room-projected element earns its place from 4 meters away; dense SaaS micro-chrome is failure.
2. **Sovereign safety is visible, never noisy:** Armed confirmation gates and credential redaction states are unmistakable when active and whisper-quiet when idle.
3. **Structure carries meaning:** Color, scale, and alignment encode speaker polarity, evidence grounding, and risk tier — never decoration.
4. **Native calm on the desktop:** The Wayland HUD and top-bar widget stay invisible until acting and feel built into Omarchy Linux.

## Accessibility & Inclusion

- Minimum 4.5:1 text contrast on body copy and 3:1 on large display type across both daylight-lit projector surfaces and dark operating panels.
- Full keyboard navigation, visible focus rings, `prefers-reduced-motion` support, and clear non-color redundant cues (shape, line style, explicit action words) for every safety gate and slide relationship.
