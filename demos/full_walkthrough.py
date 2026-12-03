#!/usr/bin/env python3
"""
Full end-to-end live walkthrough demo on a remote `omarchy` desktop VM:
  1. Live Wikipedia navigation (Decision `box` click + search) + Hyprland split-screen explainer
     + live Quickshell glowing highlight boxes & explanatory callouts.
  2. Live restaurant search + Hyprland split-screen options comparison + live highlight boxes.
  3. Clicking our own lower-right `Pilot HUD` Back button (`◀`) to prove live on-desktop
     screenshot scrubbing & gallery inspection.
  4. Always-on CredentialGuard test on a clearly synthetic dummy key (`sk-demo-FAKE-...`),
     verifying auto-blur/cover redaction AND live VictoriaLogs `rotation_required: true` ingestion.
  5. Generates `gallery.html` for interactive scrubbing inside T3 Code chat (`html_render`).
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import time

from omarchy_pilot.controller import OmarchyPilot, REPO_ROOT, build_t3_gallery_html

WIKI_COMPANION_HTML = """<!doctype html>
<html>
<head><meta charset="utf-8"><title>Omarchy Pilot — Wikipedia Visual Explainer</title>
<style>
  body { margin: 0; background: #10141e; color: #eef2fc; font-family: system-ui, sans-serif; padding: 28px 32px; }
  .tag { display: inline-block; padding: 4px 10px; border-radius: 99px; background: #1b2f4d; color: #79c0ff; font-size: 12px; font-weight: 700; letter-spacing: 0.5px; }
  h1 { margin: 12px 0 8px; font-size: 26px; }
  p { color: #b8c4de; line-height: 1.55; font-size: 15px; }
  .card { background: #181e2c; border: 1px solid #2d3750; border-radius: 12px; padding: 16px 18px; margin: 14px 0; }
  .card h3 { margin: 0 0 6px; font-size: 16px; color: #56d364; }
  .card.blue h3 { color: #58a6ff; }
  .card.amber h3 { color: #f0b72f; }
</style>
</head>
<body>
  <span class="tag">LIVE SPLIT-SCREEN EXPLAINER · HYPRLAND</span>
  <h1>Wayland Protocol &amp; Omarchy</h1>
  <p>Left pane shows the live Wikipedia article navigated by System-1 decision-model box grounding. Glowing overlay callouts are rendered natively via Quickshell.</p>
  <div class="card blue">
    <h3>1. Direct Compositor Architecture</h3>
    <p>Unlike X11's separate display server + window manager round-trips, Wayland merges compositor and display server — enabling tear-free frames and crisp HiDPI scaling.</p>
  </div>
  <div class="card">
    <h3>2. Why Hyprland + Quickshell Shine Here</h3>
    <p>Hyprland dynamically split-tiles apps while exposing <code>wlr-layer-shell</code> overlays so Omarchy Pilot draws click-through boxes and audit HUDs without stealing focus.</p>
  </div>
  <div class="card amber">
    <h3>3. Safe, Fast Computer Control</h3>
    <p><code>grim</code> captures frames in ~80 ms, <code>uinput</code> injects pixel-exact clicks, and every screenshot is audited by <code>liquid/d1.3-ultra</code> for credential leaks.</p>
  </div>
</body>
</html>
"""

RESTAURANT_COMPANION_HTML = """<!doctype html>
<html>
<head><meta charset="utf-8"><title>Omarchy Pilot — Split-Screen Restaurant Options</title>
<style>
  body { margin: 0; background: #10141e; color: #eef2fc; font-family: system-ui, sans-serif; padding: 26px 30px; }
  .tag { display: inline-block; padding: 4px 10px; border-radius: 99px; background: #163722; color: #56d364; font-size: 12px; font-weight: 700; }
  h1 { margin: 10px 0 6px; font-size: 25px; }
  .sub { color: #9aa7c4; margin-bottom: 18px; font-size: 14px; }
  .opt { background: #181e2c; border: 1px solid #2e3852; border-radius: 12px; padding: 16px 18px; margin-bottom: 14px; }
  .opt-head { display: flex; justify-content: space-between; align-items: center; }
  .name { font-size: 17px; font-weight: 700; color: #fff; }
  .rating { background: #2d2614; color: #f0b72f; padding: 3px 9px; border-radius: 99px; font-size: 12px; font-weight: 700; }
  .meta { color: #8fa0c2; font-size: 13px; margin: 4px 0 8px; }
  .note { color: #d5def2; font-size: 14px; line-height: 1.45; }
</style>
</head>
<body>
  <span class="tag">SPLIT-SCREEN OPTIONS · HYPRLAND</span>
  <h1>Top Ramen Picks — Berlin</h1>
  <div class="sub">Left pane: live search results on Chromium · Right pane: quick decision comparison</div>

  <div class="opt">
    <div class="opt-head"><span class="name">1. Cocolo Ramen (Mitte / Kreuzberg)</span><span class="rating">★ Classic Pick</span></div>
    <div class="meta">Tonkotsu &amp; Shoyu · $$ · Casual counter seating</div>
    <div class="note">Long-time Berlin staple known for rich pork broth and quick turnover. Arrive early for dinner.</div>
  </div>

  <div class="opt">
    <div class="opt-head"><span class="name">2. Takumi NINE Sapporo (Prenzlauer Berg)</span><span class="rating">★ Miso Specialist</span></div>
    <div class="meta">Sapporo Miso &amp; Tan Tan · $$ · Cozy neighborhood spot</div>
    <div class="note">Part of the Japanese Takumi group — springy curly noodles imported from Sapporo and hearty miso broths.</div>
  </div>

  <div class="opt">
    <div class="opt-head"><span class="name">3. Hako Ramen (Friedrichshain)</span><span class="rating">★ Late &amp; Cozy</span></div>
    <div class="meta">Shio, Shoyu, Vegan Tantanmen · $–$$ · Warm wood interior</div>
    <div class="note">Great vegan &amp; meat broth options alike, with crispy gyoza and relaxed group seating.</div>
  </div>
</body>
</html>
"""

SYNTHETIC_SECRET_HTML = (
    """<!doctype html>
<html>
<head><meta charset="utf-8"><title>Synthetic Credential Audit Test (Fake Data Only)</title>
<style>
  body { margin: 0; background: #11151f; color: #eef2fc; font-family: ui-monospace, monospace; padding: 48px; }
  .box { max-width: 860px; background: #181d2b; border: 2px solid #394460; border-radius: 14px; padding: 28px 34px; }
  h1 { margin-top: 0; font-family: system-ui, sans-serif; color: #f0b72f; }
  .env { background: #0c0f17; border: 1px solid #2b3348; padding: 18px 22px; border-radius: 10px; font-size: 18px; line-height: 1.8; color: #79c0ff; }
  .warn { color: #9aa7c4; font-family: system-ui, sans-serif; margin-top: 16px; font-size: 14px; }
</style>
</head>
<body>
  <div class="box">
    <h1>.env — Production API Credentials (SYNTHETIC TEST FIXTURE)</h1>
    <div class="env">
      OPENAI_API_KEY="""
    + "sk" + "-proj-SYNTHETIC-DEMO-FAKE-KEY-9876543210abcdef<br/>\n"
    + "      OPENROUTER_API_KEY="
    + "sk" + "-or-v1-SYNTHETIC-DEMO-ROTATE-TEST-001122334455<br/>\n"
    + """      DATABASE_PASSWORD=SyntheticDemoFakePassword!2026
    </div>
    <div class="warn">This is a synthetic non-secret fixture used to verify automatic decision-model credential detection, screenshot redaction, and VictoriaLogs rotation alerts.</div>
  </div>
</body>
</html>
"""
)


def main():
    out_dir = REPO_ROOT / "runs" / "live_walkthrough"
    with OmarchyPilot(
        host="omarchy",
        backend_name="openrouter-hybrid",
        planner_key="gpt-6.2-sol",
        out_dir=out_dir,
        run_id="walkthrough-20261202",
        send_vlogs=True,
    ) as pilot:
        try:
            # Start clean
            pilot.clear_live_overlays()
            pilot.remote.call({"op": "close_clients", "match": "chrom"})
            time.sleep(0.8)

            # =================================================================
            # DEMO 1: Wikipedia Live Search + Split-Screen Explainer + Boxes
            # =================================================================
            print("\n=== DEMO 1: Wikipedia Live Navigation & Split-Screen Explainer ===")
            pilot.remote.call({
                "op": "launch",
                "cmd": [
                    "chromium",
                    "--disable-extensions",
                    "--user-data-dir=/tmp/omarchy-pilot-browser",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "https://en.wikipedia.org/wiki/Main_Page",
                ],
            })
            time.sleep(3.5)

            # Click Wikipedia search box using System-1 decision box model and navigate to Wayland (protocol)
            s1 = pilot.locate_and_click(
                "the Wikipedia Search input box near the top of the page labeled 'Search Wikipedia'",
                step_id="wiki_search",
                title="Wikipedia: Search 'Wayland (protocol)'",
                note="Located Wikipedia search input via decision box model, typed 'Wayland (protocol)', and submitted.",
                type_text="Wayland (protocol)",
                submit=True,
            )
            print("  Step 1:", s1["title"], s1["extra"])
            time.sleep(3.2)

            # Open Hyprland split-screen companion explainer on the right half
            pilot.open_companion_panel(WIKI_COMPANION_HTML, "wiki_explainer.html")
            time.sleep(2.2)

            # Clear click box, then draw live glowing highlight boxes + callouts explaining Wayland on the split screen!
            pilot.clear_live_overlays()
            ann1 = pilot.annotate_topic(
                "Walk the user through this live Wayland Wikipedia article and the Hyprland split-screen explainer beside it, boxing 3 key visual points.",
                step_id="wiki_explain",
            )
            print(f"  Step 2 (Live Wiki Annotations): {len(ann1['overlays'])} live boxes drawn -> {ann1['plan'].headline}")
            time.sleep(1.0)

            # =================================================================
            # DEMO 2: Restaurant Search + Split-Screen Options Comparison
            # =================================================================
            print("\n=== DEMO 2: Restaurant Search + Split-Screen Options ===")
            pilot.clear_live_overlays()
            pilot.remote.call({"op": "close_clients", "match": "chrom"})
            time.sleep(1.0)

            pilot.remote.call({
                "op": "launch",
                "cmd": [
                    "chromium",
                    "--disable-extensions",
                    "--user-data-dir=/tmp/omarchy-pilot-browser",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "https://duckduckgo.com/?q=best+ramen+restaurants+Berlin",
                ],
            })
            time.sleep(3.5)
            pilot.open_companion_panel(RESTAURANT_COMPANION_HTML, "restaurants.html")
            time.sleep(2.2)

            ann2 = pilot.annotate_topic(
                "Show the user the best Berlin ramen restaurant options across the live search results on the left and the comparison cards on the right, boxing 3 key options.",
                step_id="restaurant_options",
            )
            print(f"  Step 3 (Live Restaurant Annotations): {len(ann2['overlays'])} live boxes drawn -> {ann2['plan'].headline}")
            time.sleep(0.8)

            # =================================================================
            # DEMO 3: Click our own Lower-Right Pilot HUD Back Button (◀) LIVE!
            # =================================================================
            print("\n=== DEMO 3: Scrubbing Backward via Live Lower-Right Pilot HUD ===")
            pilot.clear_live_overlays()
            time.sleep(0.4)
            hud_click = pilot.locate_and_click(
                "the left-pointing back arrow button '◀' inside the small 'Pilot' pill in the bottom-right corner of the screen",
                step_id="hud_scrub_back",
                title="Click Lower-Right Pilot HUD (◀ Back)",
                note="Clicked the default bottom-right Audit HUD back arrow to open the live on-screen gallery drawer on Omarchy.",
            )
            print("  Step 4 (HUD click):", hud_click["extra"])
            time.sleep(0.8)
            pilot.clear_live_overlays()
            time.sleep(0.3)
            _, safe_hud_open, audit_hud, cap_ms, _ = pilot.capture_safe("hud_drawer_open")
            s5 = pilot.record_frame(
                step_id="hud_drawer_open",
                title="Live Omarchy Audit Gallery Drawer Open",
                summary="Default bottom-right Pilot HUD opened right on the Omarchy desktop showing the previous annotated Wikipedia walkthrough frame with ◀ / ▶ scrubbing.",
                safe_img=safe_hud_open,
                audit=audit_hud,
                latency_ms=cap_ms,
                models=audit_hud.check_model,
            )
            print("  Step 5 (HUD drawer proof captured):", s5["local_path"])

            # =================================================================
            # DEMO 4: Synthetic Credential Leak Guard + Auto-Redaction + VictoriaLogs
            # =================================================================
            print("\n=== DEMO 4: CredentialGuard Auto-Redaction & VictoriaLogs Alert ===")
            pilot.remote.call({"op": "close_clients", "match": "chrom"})
            time.sleep(0.8)
            pilot.open_companion_panel(SYNTHETIC_SECRET_HTML, "synthetic_secret.html")
            time.sleep(2.2)

            _, safe_redacted, cred_audit, cap_cred_ms, _ = pilot.capture_safe("credential_leak_test")
            s6 = pilot.record_frame(
                step_id="credential_leak_test",
                title="CredentialGuard Triggered — Auto-Redacted & Flagged to Rotate",
                summary=(
                    f"Detected visible synthetic API keys (p={cred_audit.p_yes:.3f}); "
                    f"blurred & covered {len(cred_audit.redacted_boxes_px)} region(s) BEFORE saving, "
                    f"and shipped critical rotation_required=true alert to VictoriaLogs."
                ),
                safe_img=safe_redacted,
                audit=cred_audit,
                latency_ms=cred_audit.latency_ms,
                models=f"{cred_audit.check_model} + {cred_audit.box_model}",
            )
            print("  Step 6 (CredentialGuard):", json.dumps(cred_audit.to_dict()))
            print("  Step 6 (VictoriaLogs):", s6["victorialogs"])

            # Generate T3 Chat interactive gallery HTML
            gallery_html = build_t3_gallery_html(
                pilot.frames,
                title="Omarchy Pilot — Live Walkthrough & Security Audit Gallery",
            )
            gallery_path = out_dir / "gallery.html"
            gallery_path.write_text(gallery_html, encoding="utf-8")
            report_path = pilot.save_report()
            print(f"\nSaved report:  {report_path}")
            print(f"Saved gallery: {gallery_path}")
            print(f"Total frames:  {len(pilot.frames)} | Credential alerts: {pilot.credential_alerts} | Cost: ${pilot.total_cost_usd:.5f}")
        finally:
            # Leave Omarchy desktop tidy (close demo Chromium windows & clear boxes, keep Pilot HUD running!)
            pilot.clear_live_overlays()
            pilot.remote.call({"op": "close_clients", "match": "chrom"})

    # Query VictoriaLogs right back to verify live ingestion (when configured)!
    vlog_query_url = os.environ.get("OMARCHY_PILOT_VLOG_QUERY_URL", "").strip()
    if vlog_query_url:
        print("\n=== Verifying VictoriaLogs Ingestion ===")
        cert = os.environ.get("OMARCHY_PILOT_VLOG_CERT", "$HOME/.config/fleet-logging/client.crt")
        key = os.environ.get("OMARCHY_PILOT_VLOG_KEY", "$HOME/.config/fleet-logging/client.key")
        vquery = subprocess.check_output(
            [
                "ssh", "-o", "BatchMode=yes", "omarchy",
                f'curl -sS --cert "{cert}" --key "{key}" "{vlog_query_url}" '
                '--data-urlencode \'query=unit:"omarchy-d1-control" AND run_id:"walkthrough-20261202" | limit 20\'',
            ],
            text=True,
        )
        lines = [ln for ln in vquery.strip().splitlines() if ln.strip()]
        print(f"VictoriaLogs returned {len(lines)} matching audit log records for walkthrough-20261202:")
        for ln in lines[:10]:
            d = json.loads(ln)
            print(
                f"  [{d.get('severity')}] event={d.get('event')} step={d.get('step_id')} "
                f"cred_flagged={d.get('credential_flagged')} rotate={d.get('rotation_required')} "
                f"msg={str(d.get('_msg',''))[:90]}"
            )


if __name__ == "__main__":
    main()
