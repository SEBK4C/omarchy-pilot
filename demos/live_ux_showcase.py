#!/usr/bin/env python3
"""
Live UX Telemetry & Replay Gallery Showcase for Omarchy Pilot.

Demonstrates on a live (or `--skip-browser` / `--offline`) Omarchy desktop:
  1. Agent identification (`DemoPilot`, `#7dcfff`) + multi-step goal checklist
  2. Capturing / CredentialGuard loading phases
  3. Scoped window halo around a dedicated demo fixture window (without touching workspace 1)
  4. Loading -> Locating -> Labeled click ripple + callout overlay + action toast
  5. Secret-safe typing toast (`secret=True` -> `••••••` & `_sanitize_hud_text` redaction)
  6. Navigation keystroke toast (`Alt+Left backtrack`) + breadcrumb trail
  7. Interactive T3 replay gallery (`gallery.html`) with Play/Pause, speed toggle, and progress bar

Usage:
  uv run python demos/live_ux_showcase.py --host local --workspace 6 --out runs/ux_showcase
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any

from omarchy_pilot.controller import (
    REPO_ROOT,
    DesktopLocked,
    OmarchyPilot,
    PilotPaused,
    _sanitize_hud_text,
    build_t3_gallery_html,
)
from omarchy_pilot.security import CredentialAudit

FIXTURE_TITLE = "Omarchy Pilot UX Showcase Fixture"

SHOWCASE_HTML = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{FIXTURE_TITLE}</title>
<style>
  body {{
    margin: 0; padding: 32px; background: #0f1420; color: #eef2fc;
    font-family: system-ui, -apple-system, sans-serif;
  }}
  .panel {{
    max-width: 780px; margin: 0 auto; background: #171d2c;
    border: 1px solid #2b3550; border-radius: 14px; padding: 26px 30px;
  }}
  .badge {{
    display: inline-block; padding: 4px 10px; border-radius: 999px;
    background: #1b2f4d; color: #7dcfff; font-size: 12px; font-weight: 700;
  }}
  h1 {{ margin: 12px 0 8px; font-size: 24px; }}
  p {{ color: #aebad6; font-size: 14px; line-height: 1.5; }}
  .row {{ display: flex; gap: 12px; margin-top: 18px; align-items: center; flex-wrap: wrap; }}
  input {{
    flex: 1; min-width: 240px; padding: 10px 14px; border-radius: 8px;
    border: 1px solid #334162; background: #0d111b; color: #eef2fc; font-size: 14px;
  }}
  button {{
    padding: 10px 18px; border-radius: 8px; border: 1px solid #58a6ff;
    background: #1d3557; color: #eef2fc; font-weight: 700; font-size: 14px; cursor: pointer;
  }}
  .cards {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-top: 22px; }}
  .card {{
    background: #111623; border: 1px solid #27314a; border-radius: 10px; padding: 12px 14px;
  }}
  .card .k {{ font-size: 11px; color: #8c9bbd; text-transform: uppercase; }}
  .card .v {{ font-size: 18px; font-weight: 700; margin-top: 4px; color: #7dcfff; }}
</style>
</head>
<body>
  <div class="panel">
    <span class="badge">OMARCHY PILOT · LIVE UX SHOWCASE</span>
    <h1>Screen-Control Telemetry &amp; Secret-Safe HUD</h1>
    <p>Isolated workspace fixture demonstrating scoped window halos, labeled click ripples, non-blocking loading capsules, and masked secret input toasts.</p>
    <div class="row">
      <input type="text" placeholder="Demo Search Input (secret-safe)" />
      <button id="inspectBtn">Inspect Telemetry</button>
    </div>
    <div class="cards">
      <div class="card"><div class="k">Critical Path</div><div class="v">0 ms HUD overhead</div></div>
      <div class="card"><div class="k">Secret Input</div><div class="v">•••••• Masked</div></div>
      <div class="card"><div class="k">Replay Gallery</div><div class="v">Play · 0.5x–4x</div></div>
    </div>
  </div>
</body>
</html>
"""


def _capture_step_frame(
    pilot: OmarchyPilot,
    step_id: str,
    *,
    window_scope: str | None = None,
    offline: bool = False,
) -> tuple[Any, CredentialAudit, float]:
    if offline:
        info = pilot.remote.call({"op": "info"})
        clients = info.get("clients", [])
        region_logical, _ = pilot._resolve_window_region(clients, window_scope)
        raw_img, cap_ms = pilot.remote.screenshot(
            region=region_logical, fmt=pilot.capture_format, quality=pilot.capture_quality
        )
        scrubbed, _ = pilot._pre_scrub(
            raw_img, step_id=step_id, clients=clients, region_logical=region_logical, window_scope=window_scope
        )
        audit = CredentialAudit(
            flagged=False,
            rotation_required=False,
            p_yes=0.01,
            confidence=0.99,
            reason="offline-local-pre-redact",
            check_model="local-pre-redact",
            latency_ms=cap_ms,
        )
        return scrubbed, audit, cap_ms

    _, safe_img, audit, cap_ms, _ = pilot.capture_safe(step_id, window_scope=window_scope, update_hud=False)
    return safe_img, audit, cap_ms


def _active_workspace(info: dict[str, Any]) -> int | None:
    active_addr = info.get("active")
    for c in info.get("clients", []):
        if c.get("address") == active_addr and c.get("workspace") is not None:
            return int(c["workspace"])
    return None


def _find_fixture_client(info: dict[str, Any]) -> dict[str, Any] | None:
    needle = FIXTURE_TITLE.lower()
    for c in info.get("clients", []):
        hay = f"{c.get('class', '')} {c.get('title', '')}".lower()
        if needle in hay:
            return c
    return None


def run_showcase(
    *,
    host: str = "local",
    workspace: int | None = None,
    out_dir: pathlib.Path | None = None,
    skip_browser: bool = False,
    offline: bool = False,
) -> dict[str, Any]:
    resolved_out = (out_dir or (REPO_ROOT / "runs" / "ux_showcase")).resolve()
    resolved_out.mkdir(parents=True, exist_ok=True)

    orig_workspace: int | None = None
    launched_browser = False
    bar_panel_open = False

    with OmarchyPilot(
        host=host,
        backend_name="openrouter-hybrid",
        out_dir=resolved_out,
        run_id=f"ux-showcase-{int(time.time())}",
        send_vlogs=False,
        agent_name="DemoPilot",
        agent_color="#7dcfff",
        async_audit=True,
    ) as pilot:
        try:
            pre_info = pilot.remote.call({"op": "info"})
            if pre_info.get("locked"):
                raise DesktopLocked(
                    f"Desktop on '{host}' is locked. Unlock the session before running live_ux_showcase."
                )
            if pre_info.get("paused"):
                raise PilotPaused(f"Desktop on '{host}' is paused. Resume on the machine before running showcase.")

            orig_workspace = _active_workspace(pre_info)
            if workspace is not None:
                pilot.remote.call({"op": "workspace", "id": int(workspace)})
                time.sleep(0.25)

            demo_steps: list[dict[str, Any]] = [
                {"id": "capture", "label": "Capture initial screen", "status": "active"},
                {"id": "scope", "label": "Scope demo window halo", "status": "pending"},
                {"id": "click", "label": "Labeled click ripple + callout", "status": "pending"},
                {"id": "secret", "label": "Secret-safe typing toast", "status": "pending"},
                {"id": "nav", "label": "Navigation keystroke toast", "status": "pending"},
                {"id": "gallery", "label": "Build replay gallery", "status": "pending"},
            ]

            def _mark(idx: int, status: str) -> None:
                demo_steps[idx]["status"] = status

            # 1. Initial status + capture
            pilot.set_activity(
                phase="capturing",
                detail="Capturing initial workspace state",
                goal="Omarchy Screen-Control UX Demo",
                step_index=1,
                step_total=len(demo_steps),
                steps=demo_steps,
                breadcrumbs=["Desktop"],
                now=True,
            )
            if not offline:
                time.sleep(0.28)
            img1, aud1, ms1 = _capture_step_frame(pilot, "ux_01_init", offline=offline)
            pilot.record_frame(
                step_id="ux_01_init",
                title="Initial Capture & Activity Capsule",
                summary="Identified DemoPilot (#7dcfff) and initialized 6-step goal checklist.",
                safe_img=img1,
                audit=aud1,
                latency_ms=ms1,
                models=aud1.check_model,
                extra={"phase": "capturing", "action": "capture", "confidence": 0.99},
            )
            _mark(0, "done")

            # 2. Scoped demo window halo
            _mark(1, "active")
            scope_name: str | None = None
            scope_rect: dict[str, int] | None = None
            if not skip_browser:
                fixture_path = f"{pilot.remote.home}/.local/state/omarchy-pilot-hud/ux_showcase_fixture.html"
                pilot.remote.call({"op": "write_file", "path": fixture_path, "content": SHOWCASE_HTML})
                pilot.remote.call({
                    "op": "launch",
                    "cmd": [
                        "chromium",
                        "--disable-extensions",
                        "--user-data-dir=/tmp/omarchy-pilot-ux-showcase",
                        "--no-first-run",
                        "--no-default-browser-check",
                        f"--app=file://{fixture_path}",
                    ],
                })
                launched_browser = True
                for _ in range(15):
                    time.sleep(0.2)
                    cur_info = pilot.remote.call({"op": "info"})
                    c = _find_fixture_client(cur_info)
                    if c is not None:
                        at = c.get("at") or [0, 0]
                        sz = c.get("size") or [0, 0]
                        if sz[0] > 40 and sz[1] > 40:
                            scope_name = FIXTURE_TITLE
                            scope_rect = {"x": int(at[0]), "y": int(at[1]), "w": int(sz[0]), "h": int(sz[1])}
                            break

            if scope_rect is None:
                mon = pilot.remote.monitor
                scope_rect = {
                    "x": int(mon["width"] * 0.12),
                    "y": int(mon["height"] * 0.12),
                    "w": int(mon["width"] * 0.76),
                    "h": int(mon["height"] * 0.74),
                }

            pilot.set_activity(
                phase="locating",
                detail="Scoped window halo active",
                scope=scope_name or "demo-viewport",
                scope_rect=scope_rect,
                step_index=2,
                step_total=len(demo_steps),
                steps=demo_steps,
                breadcrumbs=["Desktop", "UX Fixture"],
                now=True,
            )
            if not offline:
                time.sleep(0.28)
            img2, aud2, ms2 = _capture_step_frame(pilot, "ux_02_scoped", offline=offline)
            pilot.record_frame(
                step_id="ux_02_scoped",
                title="Scoped Window Halo Active",
                summary="Locked UX border and scope metadata onto isolated showcase window.",
                safe_img=img2,
                audit=aud2,
                latency_ms=ms2,
                models=aud2.check_model,
                extra={"phase": "locating", "action": "scope", "confidence": 0.98},
            )
            _mark(1, "done")

            # 3. Loading -> Locating -> Labeled Click Ripple + Callout Overlay
            _mark(2, "active")
            rx = scope_rect["x"] + int(scope_rect["w"] * 0.62)
            ry = scope_rect["y"] + int(scope_rect["h"] * 0.46)
            box_ov = [{
                "id": "ux_target",
                "x0": rx - 95,
                "y0": ry - 26,
                "x1": rx + 95,
                "y1": ry + 26,
                "title": "Inspect Telemetry",
                "explanation": "Labeled click ripple + confidence metadata without raw secret exposure.",
                "color": "#7dcfff",
                "box_is_dark": True,
                "show_crosshair": True,
            }]
            pilot.set_live_overlays(box_ov, headline="UX Showcase: Labeled Click Target", spotlight=False, ttl_seconds=4.0)
            pilot.set_activity(
                phase="clicking",
                detail="Clicking 'Inspect Telemetry'",
                step_index=3,
                step_total=len(demo_steps),
                steps=demo_steps,
                confidence=0.96,
                latency_ms=185,
                now=True,
            )
            pilot.emit_click_ripple(
                rx,
                ry,
                label="Inspect Telemetry",
                color="#7dcfff",
                meta={"label": "Inspect Telemetry", "confidence": 0.96, "latency_ms": 185, "kind": "click"},
                now=True,
            )
            pilot.emit_action_toast("Click", "Inspect Telemetry (conf=0.96, 185ms)", kind="click", icon="⌖", now=True)
            if not offline:
                time.sleep(0.24)
            img3, aud3, ms3 = _capture_step_frame(pilot, "ux_03_ripple_callout", offline=offline)
            pilot.record_frame(
                step_id="ux_03_ripple_callout",
                title="Labeled Click Ripple & Live Callout",
                summary="Rendered click ripple with confidence/latency metadata and Quickshell callout box.",
                safe_img=img3,
                audit=aud3,
                latency_ms=ms3,
                models=aud3.check_model,
                extra={"phase": "clicking", "action": "click", "confidence": 0.96, "callouts": box_ov},
            )
            pilot.clear_live_overlays()
            _mark(2, "done")

            # 4. Secret-Safe Typing Toast
            _mark(3, "active")
            synthetic_secret = "sk" + "-ant-SYNTHETIC-SHOWCASE-SECRET-9876543210"
            toast_sec = pilot.emit_action_toast(
                "Typing secret",
                synthetic_secret,
                kind="type",
                icon="🔒",
                secret=True,
                now=True,
            )
            assert toast_sec["detail"] == "••••••", f"Expected masked detail, got {toast_sec}"
            assert "SYNTHETIC" not in json.dumps(toast_sec)
            redacted_bearer = _sanitize_hud_text("Authorization: Bearer tok_synthetic_1234567890")
            assert "tok_synthetic" not in redacted_bearer

            pilot.set_activity(
                phase="typing",
                detail="Typed secret (••••••)",
                step_index=4,
                step_total=len(demo_steps),
                steps=demo_steps,
                now=True,
            )
            if not offline:
                time.sleep(0.28)
            img4, aud4, ms4 = _capture_step_frame(pilot, "ux_04_secret_safe", offline=offline)
            pilot.record_frame(
                step_id="ux_04_secret_safe",
                title="Secret-Safe Typing Telemetry",
                summary="Verified secret=True masks detail as '••••••' and secret tokens sanitize to '[redacted secret]'.",
                safe_img=img4,
                audit=aud4,
                latency_ms=ms4,
                models=aud4.check_model,
                extra={"phase": "typing", "action": "type_secret", "confidence": 1.0},
            )
            _mark(3, "done")

            # 5. Navigation Keystroke Toast
            _mark(4, "active")
            pilot.emit_action_toast("Alt+Left backtrack", "Returning to previous view", kind="key", icon="↩", now=True)
            pilot.set_activity(
                phase="backtracking",
                detail="Alt+Left navigation toast emitted",
                step_index=5,
                step_total=len(demo_steps),
                steps=demo_steps,
                breadcrumbs=["Desktop", "UX Fixture", "Telemetry View"],
                now=True,
            )
            if not offline:
                time.sleep(0.28)
            img5, aud5, ms5 = _capture_step_frame(pilot, "ux_05_nav_toast", offline=offline)
            pilot.record_frame(
                step_id="ux_05_nav_toast",
                title="Navigation Keystroke Toast & Breadcrumbs",
                summary="Emitted Alt+Left backtrack toast and updated breadcrumb trail.",
                safe_img=img5,
                audit=aud5,
                latency_ms=ms5,
                models=aud5.check_model,
                extra={"phase": "backtracking", "action": "key", "confidence": 1.0},
            )
            _mark(4, "done")

            # 5b. Live bar dropdown panel capture (skip in offline mock unit tests)
            if not offline:
                try:
                    pilot.remote.call({"op": "launch", "cmd": ["omarchy-shell", "k4c.omarchy-pilot", "open"]})
                    bar_panel_open = True
                    time.sleep(0.42)
                    img6, aud6, ms6 = _capture_step_frame(pilot, "ux_06_bar_panel", offline=offline)
                    pilot.record_frame(
                        step_id="ux_06_bar_panel",
                        title="Top-Bar Live Activity & Stage HUD Control Panel",
                        summary="Opened native Omarchy Shell dropdown showing LIVE ACTIVITY timeline and Stage HUD toggle.",
                        safe_img=img6,
                        audit=aud6,
                        latency_ms=ms6,
                        models=aud6.check_model,
                        extra={"phase": "auditing", "action": "bar_panel", "confidence": 1.0},
                    )
                finally:
                    if bar_panel_open:
                        try:
                            pilot.remote.call({"op": "launch", "cmd": ["omarchy-shell", "k4c.omarchy-pilot", "close"]})
                            bar_panel_open = False
                            time.sleep(0.15)
                        except Exception:
                            pass

            # 6. Done + Gallery Generation
            _mark(5, "done")
            pilot.set_activity(
                phase="done",
                detail="UX showcase complete",
                step_index=len(demo_steps),
                step_total=len(demo_steps),
                progress=1.0,
                steps=demo_steps,
                metrics={"frames": len(pilot.frames), "secrets_leaked": 0},
                ttl_ms=5000,
                now=False,
            )
            pilot.flush_audit(timeout_s=10.0)

            gallery_path = resolved_out / "gallery.html"
            gallery_path.write_text(
                build_t3_gallery_html(pilot.frames, title="Omarchy Pilot — Live UX Showcase Gallery"),
                encoding="utf-8",
            )
            report_path = pilot.save_report()
            return {
                "ok": True,
                "host": pilot.host,
                "workspace": workspace,
                "frame_count": len(pilot.frames),
                "frame_paths": [f["local_path"] for f in pilot.frames],
                "gallery_html": str(gallery_path),
                "report_json": str(report_path),
                "secret_masked_verified": True,
                "sanitized_bearer_sample": redacted_bearer,
            }
        except DesktopLocked as e:
            return {"ok": False, "desktop_locked": True, "host": host, "message": str(e)}
        except PilotPaused as e:
            return {"ok": False, "paused": True, "host": host, "message": str(e)}
        finally:
            if bar_panel_open:
                try:
                    pilot.remote.call({"op": "launch", "cmd": ["omarchy-shell", "k4c.omarchy-pilot", "close"]})
                except Exception:
                    pass
            try:
                pilot.clear_live_overlays()
            except Exception:
                pass
            try:
                pilot.clear_activity(now=True)
            except Exception:
                pass
            if launched_browser:
                try:
                    pilot.remote.call({"op": "close_clients", "match": FIXTURE_TITLE})
                except Exception:
                    pass
            if workspace is not None and orig_workspace is not None and orig_workspace != workspace:
                try:
                    pilot.remote.call({"op": "workspace", "id": int(orig_workspace)})
                except Exception:
                    pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Omarchy Pilot Live UX Showcase.")
    parser.add_argument("--host", default="local", help="Target Omarchy host alias (default: local).")
    parser.add_argument("--workspace", type=int, default=None, help="Isolated Hyprland workspace ID (e.g. 6).")
    parser.add_argument("--out", default="runs/ux_showcase", help="Output directory for frames and gallery.html.")
    parser.add_argument("--skip-browser", action="store_true", help="Skip launching Chromium showcase window.")
    parser.add_argument("--offline", action="store_true", help="Use local pre-redaction only without OpenRouter.")
    args = parser.parse_args(argv)

    out_path = pathlib.Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path

    res = run_showcase(
        host=args.host,
        workspace=args.workspace,
        out_dir=out_path,
        skip_browser=bool(args.skip_browser),
        offline=bool(args.offline),
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
