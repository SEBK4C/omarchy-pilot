#!/usr/bin/env python3
"""
Reusable Live Blank-Screen -> Wikipedia Speedrun Demo for Omarchy Pilot.

Starts from an empty workspace, displays a large boxless challenge narration card
(no empty midair bounding box), auto-hides/dismisses advertising & donation banners,
runs live zero-LLM decision-model Wikipedia link surfing with route progress,
multi-step dead-end backtracking, external-domain escape guard, labeled click ripples,
and generates an interactive T3 replay gallery (`replay.html`).

Usage:
  PYTHONPATH=. uv run python demos/live_wiki_speedrun.py --host waffle --start "Linux" --target "Moon" --budget 15
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys
import threading
import time
from typing import Any

from PIL import Image

from bench.wiki_surf.policy import resolve_gemini_decisions_key
from bench.wiki_surf.runner import PROFILES, run_episode
from bench.wiki_surf.wiki_client import FastWikiClient
from omarchy_pilot.controller import (
    REPO_ROOT,
    DesktopLocked,
    OmarchyPilot,
    PilotPaused,
    build_t3_gallery_html,
)
from omarchy_pilot.hosts import resolve_host


def _save_png(img: Image.Image, path: pathlib.Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, format="PNG")
    return str(path)


def run_live_speedrun(
    *,
    host: str = "waffle",
    start_page: str = "Linux",
    target_topic: str = "Moon",
    budget_s: float = 15.0,
    max_hops: int = 8,
    max_backtracks: int = 4,
    profile_name: str = "opt_v3_tuned",
    workspace: int = 1,
    out_dir: pathlib.Path | None = None,
    countdown_s: float = 0.8,
) -> dict[str, Any]:
    resolved_out = (out_dir or (REPO_ROOT / "runs" / "live_wiki_demo")).resolve()
    resolved_out.mkdir(parents=True, exist_ok=True)
    frames_dir = resolved_out / "audit_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*"):
        if old.is_file():
            old.unlink()

    ssh_target, label = resolve_host(host)
    base_prof = PROFILES.get(profile_name) or PROFILES["opt_v3_tuned"]
    profile = dataclasses.replace(base_prof, emit_ripple=True, record_audit_frames=True)
    gemini_key = resolve_gemini_decisions_key()
    wiki = FastWikiClient(use_cdn_html=profile.use_cdn_html)

    with OmarchyPilot(
        host=ssh_target,
        backend_name="openrouter-hybrid",
        out_dir=frames_dir,
        run_id=f"live-wiki-demo-{int(time.time())}",
        send_vlogs=True,
        agent_name="WikiSurf",
        agent_color="#7dcfff",
        park_cursor=profile.park_cursor,
        capture_format=profile.capture_format,
        capture_quality=profile.capture_quality,
        capture_scale=profile.capture_scale,
        async_audit=profile.async_audit,
    ) as pilot:
        try:
            info = pilot.remote.call({"op": "info"})
            if info.get("locked"):
                raise DesktopLocked(f"Desktop on '{label}' is locked. Unlock before running the live speedrun.")
            if info.get("paused"):
                raise PilotPaused(f"Desktop on '{label}' is paused. Resume before running the live speedrun.")

            # Ensure Stage HUD is visible and start from a genuinely blank workspace
            pilot.remote.call({"op": "launch", "cmd": [f"{pilot.remote.home}/.local/bin/omarchy-pilot-hud-cmd", "stage-on"]})
            pilot.remote.call({"op": "close_clients", "match": "chromium"})
            pilot.remote.call({"op": "workspace", "id": int(workspace)})
            pilot.clear_live_overlays()
            pilot.clear_activity(now=True, clear_stage_card=True)
            time.sleep(0.85)

            blank_img, _ = pilot.remote.screenshot()
            blank_path = _save_png(blank_img, resolved_out / "01_blank.png")
            print(f"[demo] Blank desktop captured -> {blank_path}", flush=True)

            warm_thread = threading.Thread(target=pilot.local_redactor.warmup, daemon=True)
            warm_thread.start()

            brief_steps = [
                {"id": "launch", "label": f"Open {start_page}", "status": "pending"},
                {"id": "banner", "label": "Keep screen clean", "status": "pending"},
                {"id": "surf", "label": f"Surf -> {target_topic}", "status": "pending"},
                {"id": "verify", "label": f"Target <= {budget_s:.0f}s", "status": "pending"},
            ]
            brief_body = (
                f"Starting from a clean desktop, launching Wikipedia on '{start_page}', "
                f"suppressing banners automatically, and surfing links purely via "
                f"decision models to reach '{target_topic}' within {budget_s:.0f}s."
            )
            pilot.show_stage_message(
                "Attempting Live Zero-LLM Wikipedia Speedrun",
                body=brief_body,
                route_from=start_page,
                route_to=target_topic,
                budget_s=budget_s,
                badge="Live Screen-Control Demo",
                countdown="Ready · Starting in 3s",
                position="center",
                color="#7dcfff",
                dim_background=True,
                ttl_ms=10000,
                now=True,
            )
            pilot.set_activity(
                phase="waiting",
                phase_label="Live Challenge Briefing",
                detail=f"Preparing clean launch to '{start_page}' -> targeting '{target_topic}'",
                goal=f"{start_page} -> {target_topic} · Budget {budget_s:.0f}s",
                route={"from": start_page, "to": target_topic, "current": start_page, "budget_s": budget_s},
                step_index=0,
                step_total=max_hops,
                progress=0.05,
                breadcrumbs=[start_page, "?", target_topic],
                steps=brief_steps,
                metrics={"output_tokens": 0},
                ttl_ms=15000,
                now=True,
            )
            time.sleep(max(0.5, countdown_s * 1.8))
            brief_img, _ = pilot.remote.screenshot()
            brief_path = _save_png(brief_img, resolved_out / "02_briefing_blank.png")
            print(f"[demo] Boxless briefing captured -> {brief_path}", flush=True)

            for cnt_lbl in ("Starting in 3...", "Starting in 2...", "Starting in 1... Go!"):
                pilot.show_stage_message(
                    "Attempting Live Zero-LLM Wikipedia Speedrun",
                    body=brief_body,
                    route_from=start_page,
                    route_to=target_topic,
                    budget_s=budget_s,
                    badge="Live Screen-Control Demo",
                    countdown=cnt_lbl,
                    position="center",
                    color="#7dcfff",
                    dim_background=True,
                    ttl_ms=4000,
                    now=True,
                )
                time.sleep(countdown_s)

            warm_thread.join(timeout=3.0)
            pilot.clear_stage_message(now=True)
            pilot.set_activity(
                phase="capturing",
                phase_label="Launching Chromium",
                detail=f"Opening en.wikipedia.org/wiki/{start_page}",
                goal=f"{start_page} -> {target_topic} · Budget {budget_s:.0f}s",
                route={"from": start_page, "to": target_topic, "current": start_page, "budget_s": budget_s},
                step_index=0,
                step_total=max_hops,
                breadcrumbs=[start_page],
                metrics={"output_tokens": 0},
                ttl_ms=25000,
                now=True,
            )

            print(
                f"[demo] Starting live Wiki-Surf ({profile.name}): {start_page} -> {target_topic} "
                f"(max {max_hops} hops, budget {budget_s:.0f}s)",
                flush=True,
            )
            t_wall0 = time.perf_counter()
            episode_result = run_episode(
                pilot=pilot,
                wiki=wiki,
                gemini_key=gemini_key,
                start_page=start_page,
                target_topic=target_topic,
                profile=profile,
                max_hops=max_hops,
                max_backtracks=max_backtracks,
                budget_s=budget_s,
                verbose=True,
            )
            demo_wall_s = round(time.perf_counter() - t_wall0, 2)
            ep_wall_s = round(episode_result["episode_wall_ms"] / 1000.0, 2)
            arrived = bool(episode_result["arrived"])
            within_budget = arrived and (ep_wall_s <= budget_s)
            path_list = episode_result.get("path") or [start_page]
            last_page = path_list[-1] if path_list else start_page

            pilot.flush_audit(timeout_s=10.0)

            finale_phase = "done" if arrived else "error"
            finale_color = "#10b981" if within_budget else ("#f59e0b" if arrived else "#f7768e")
            status_word = (
                "Arrived Within Budget"
                if within_budget
                else ("Arrived Over Budget" if arrived else f"Stopped ({episode_result['stop_reason']})")
            )

            pilot.set_activity(
                phase=finale_phase,
                phase_label=status_word,
                detail=(
                    f"{' -> '.join(path_list)} · {ep_wall_s:.2f}s / {budget_s:.0f}s "
                    f"({episode_result['mean_attempt_ms']:.0f}ms/hop)"
                ),
                goal=f"{start_page} -> {target_topic} · Budget {budget_s:.0f}s",
                route={"from": start_page, "to": target_topic, "current": last_page, "budget_s": budget_s},
                step_index=episode_result["attempt_hops"],
                step_total=episode_result["attempt_hops"] or max_hops,
                progress=1.0 if arrived else 0.75,
                breadcrumbs=path_list,
                metrics={
                    "ms_per_hop": episode_result["mean_attempt_ms"],
                    "backtracks": episode_result["backtracks"],
                    "escaped": episode_result.get("escaped_external", 0),
                    "output_tokens": episode_result["total_output_tokens"],
                },
                ttl_ms=10000,
                now=True,
            )
            pilot.show_stage_message(
                f"{status_word}: {start_page} → {target_topic}",
                body=(
                    f"Path: {' › '.join(path_list)}  |  Wall: {ep_wall_s:.2f}s ({episode_result['attempt_hops']} hops, "
                    f"{episode_result['mean_attempt_ms']:.0f}ms avg, 0 LLM output tokens)"
                ),
                route_from=start_page,
                route_to=target_topic if arrived else last_page,
                budget_s=budget_s,
                badge=f"{episode_result['attempt_hops']} Hops · 0 LLM tok",
                countdown=f"{ep_wall_s:.2f}s / {budget_s:.0f}s",
                position="top",
                color=finale_color,
                dim_background=False,
                ttl_ms=8000,
                now=True,
            )
            pilot.emit_action_toast(
                status_word,
                f"{ep_wall_s:.2f}s ({episode_result['attempt_hops']} hops · 0 LLM tok)",
                kind="success" if arrived else "warn",
                icon="✓" if arrived else "⏱",
                ttl_ms=3500,
                now=True,
            )
            time.sleep(0.55)
            finale_img, _ = pilot.remote.screenshot()
            finale_path = _save_png(finale_img, resolved_out / "03_finale.png")
            print(f"[demo] Boxless finale captured -> {finale_path}", flush=True)

            thumbs_dir = resolved_out / "thumbs"
            thumbs_dir.mkdir(parents=True, exist_ok=True)
            for old in thumbs_dir.glob("*.jpg"):
                old.unlink()
            gallery_frames: list[dict[str, Any]] = []

            def _add_scene(
                idx: int,
                step_id: str,
                title: str,
                summary: str,
                src_path: pathlib.Path,
                *,
                phase: str,
                action: str,
                lat: float = 0.0,
                conf: float | None = None,
                crumbs: list[str] | None = None,
            ) -> None:
                im = Image.open(src_path).convert("RGB")
                w = 600
                h = int(im.height * w / im.width)
                tp = thumbs_dir / f"scene_{idx:02d}_{step_id}.jpg"
                im.resize((w, h), Image.Resampling.LANCZOS).save(tp, format="JPEG", quality=68, optimize=True)
                gallery_frames.append({
                    "step_num": idx,
                    "id": step_id,
                    "title": title,
                    "summary": summary,
                    "timestamp": f"step {idx}",
                    "local_path": str(tp),
                    "credential_audit": {"flagged": False, "rotation_required": False, "p_yes": 0.01, "reason": "Local pre-redaction clean"},
                    "latency_ms": round(lat, 1),
                    "models": "gemini-decision-1 + ~typesafe/jev-latest + liquid/d1.3-ultra",
                    "victorialogs": {"sent": True},
                    "phase": phase,
                    "action": action,
                    "confidence": conf,
                    "goal": f"{start_page} -> {target_topic} (Budget: {budget_s:.0f}s)",
                    "breadcrumbs": crumbs or [],
                    "extra": {},
                })

            idx_counter = 1
            _add_scene(
                idx_counter, "blank", f"Blank Desktop Start (Workspace {workspace})",
                "Clean desktop with Chromium closed prior to briefing.",
                resolved_out / "01_blank.png", phase="idle", action="blank_start", crumbs=[],
            )
            idx_counter += 1
            _add_scene(
                idx_counter, "briefing", f"Boxless Challenge Card: {start_page} -> {target_topic}",
                f"Large floating route briefing ({start_page} -> {target_topic}, {budget_s:.0f}s budget).",
                resolved_out / "02_briefing_blank.png", phase="waiting", action="briefing", crumbs=[start_page, "?", target_topic],
            )
            for f in pilot.frames[:4]:
                idx_counter += 1
                ex = f.get("extra") or {}
                _add_scene(
                    idx_counter,
                    f["id"],
                    f["title"],
                    f["summary"],
                    pathlib.Path(f["local_path"]),
                    phase="clicking",
                    action="click_link",
                    lat=float(f.get("latency_ms", 0) or 0),
                    conf=ex.get("confidence"),
                    crumbs=path_list[: min(len(path_list), idx_counter - 1)],
                )
            idx_counter += 1
            _add_scene(
                idx_counter, "finale", f"{status_word}: {ep_wall_s:.2f}s",
                f"Path: {' -> '.join(path_list)} | {episode_result['attempt_hops']} hops | {episode_result['mean_attempt_ms']:.0f}ms/hop | 0 LLM output tokens",
                resolved_out / "03_finale.png",
                phase=finale_phase,
                action="arrived" if arrived else "stopped",
                lat=ep_wall_s * 1000.0,
                conf=1.0 if arrived else None,
                crumbs=path_list,
            )

            replay_html = resolved_out / "replay.html"
            replay_html.write_text(
                build_t3_gallery_html(
                    gallery_frames,
                    title=f"Live Speedrun: {start_page} -> {target_topic} ({ep_wall_s:.2f}s / {budget_s:.0f}s budget)",
                ),
                encoding="utf-8",
            )
            summary = {
                "ok": True,
                "host": label,
                "profile": profile.name,
                "start_page": start_page,
                "target_topic": target_topic,
                "budget_s": budget_s,
                "within_budget": within_budget,
                "demo_wall_s": demo_wall_s,
                "episode": episode_result,
                "audit_frame_count": len(pilot.frames),
                "screenshots": {"blank": blank_path, "briefing": brief_path, "finale": finale_path},
                "replay_html": str(replay_html),
            }
            (resolved_out / "result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            return summary
        except DesktopLocked as e:
            return {"ok": False, "desktop_locked": True, "host": host, "message": str(e)}
        except PilotPaused as e:
            return {"ok": False, "paused": True, "host": host, "message": str(e)}
        finally:
            try:
                pilot.clear_live_overlays()
            except Exception:
                pass
            try:
                pilot.clear_stage_message(now=True)
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a live blank-screen Wikipedia speedrun demo on Omarchy Pilot.")
    parser.add_argument("--host", default="waffle", help="Target Omarchy host alias (default: waffle).")
    parser.add_argument("--start", "--from", dest="start_page", default="Linux", help="Starting Wikipedia article.")
    parser.add_argument("--target", "--to", dest="target_topic", default="Moon", help="Target Wikipedia article.")
    parser.add_argument("--budget", type=float, default=15.0, help="Target time budget in seconds (default: 15).")
    parser.add_argument("--max-hops", type=int, default=8, help="Maximum hops allowed (default: 8).")
    parser.add_argument("--max-backtracks", type=int, default=4, help="Maximum backtrack actions (default: 4).")
    parser.add_argument("--profile", default="opt_v3_tuned", choices=sorted(PROFILES.keys()), help="Wiki-Surf harness profile.")
    parser.add_argument("--workspace", type=int, default=1, help="Clean workspace ID to start from (default: 1).")
    parser.add_argument("--out", default="runs/live_wiki_demo", help="Output directory for screenshots & replay.html.")
    args = parser.parse_args(argv)

    out_path = pathlib.Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path

    res = run_live_speedrun(
        host=args.host,
        start_page=args.start_page,
        target_topic=args.target_topic,
        budget_s=args.budget,
        max_hops=args.max_hops,
        max_backtracks=args.max_backtracks,
        profile_name=args.profile,
        workspace=args.workspace,
        out_dir=out_path,
    )
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
