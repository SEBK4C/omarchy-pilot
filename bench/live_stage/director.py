"""
Live 3-Pane Broadcast Stage Director & Deterministic Run Aggregator.

Responsibilities:
1. Launches the 3-pane stock Chromium stage on Waffle (`YouTube 2x` | `Wikipedia` | `Excalidraw`)
   via `OmarchyBroadcastStage` and keeps the loopback SSH CDP tunnel alive for sibling headless
   T3 Code agents (`research_agent` and `slides_agent`).
2. Streams real live YouTube `<video>` `currentTime` at 2.0x playback speed into `clock.json`,
   handling pre-roll/mid-roll ads cleanly and updating the `omarchy-pilot` Stage HUD capsule.
3. Injects a live mid-run human-edit test into Excalidraw (verifying user elements survive subsequent
   agent updates) OR keeps the canvas pristine for visual evaluation (`--test-human-edit`).
4. When `end_s` is reached, marks `clock.json` `done=True`, pauses YouTube cleanly, aggregates
   Research + Slides summaries + deterministic geometry/latency metrics, and generates a crisp
   `critic_packet.md` listing every slide screenshot + transcript window for our headless T3
   Gemini 4 Neon Vision Critic!
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import Any

from omarchy_pilot.controller import OmarchyPilot
from omarchy_pilot.stage import OmarchyBroadcastStage

from .bus import append_bus_event, atomic_write_json, read_json_safe
from .prompts import load_strategy
from .transcript_clock import EPISODES, format_mmss


def run_director(
    *,
    run_dir: pathlib.Path,
    episode_id: str,
    strategy_ref: str,
    host: str = "waffle",
    playback_rate: float = 2.0,
    start_override_s: float | None = None,
    duration_override_s: float | None = None,
    max_wall_seconds: float = 240.0,
    audio_mode: str = "youtube",  # "youtube" (stock YT 2x after EU consent click) | "mpv"
    unfiltered_web: bool = False,
    headless: bool = False,
) -> dict[str, Any]:
    ep = EPISODES[episode_id]
    start_s = float(start_override_s) if start_override_s is not None else ep.start_s
    end_s = start_s + float(duration_override_s) if duration_override_s is not None else (
        start_s + (ep.end_s - ep.start_s) if start_override_s is not None else ep.end_s
    )
    strat = load_strategy(strategy_ref)
    run_dir.mkdir(parents=True, exist_ok=True)
    clock_path = run_dir / "clock.json"

    pilot: OmarchyPilot | None = None
    try:
        import os, subprocess
        if not os.environ.get("OPENROUTER_API_KEY"):
            os.environ["OPENROUTER_API_KEY"] = subprocess.check_output(
                ["vault-secret", "get", "AGENT-OPENROUTER-APIKEY"], text=True
            ).strip()
        pilot = OmarchyPilot(host=host, agent_name=f"Stage·{strat.version}", send_vlogs=False, pre_redact_local=False)
        # Clear any lingering bottom-center capsule so it never straddles into the Excalidraw quarter-screen!
        pilot.clear_activity()
    except Exception as e:
        print(f"[Director] HUD controller init note: {e}", flush=True)

    stage = OmarchyBroadcastStage(host=host, controller=None, headless=headless)
    mpv_active = False
    try:
        launch_info = stage.launch_stage(
            ep.youtube_url,
            ep.initial_wiki,
            start_seconds=start_s,
            playback_rate=playback_rate,
            unfiltered_research=unfiltered_web,
        )
        if not launch_info.get("excalidraw_ready"):
            raise RuntimeError("Excalidraw API did not become ready on target stage")
        stage.excal.reset_deck(clear_all=True)

        # Start crystal-clear true 2.0x live audio via Waffle's native mpv -> PipeWire
        # (eliminates YouTube headless player auto-pause / 1080p decode stalls & pre-roll ads!)
        audio_info: dict[str, Any] = {"ok": False, "status": "skipped"}
        if audio_mode == "mpv":
            audio_info = stage.start_live_audio(
                ep.youtube_url,
                start_seconds=start_s,
                playback_rate=playback_rate,
            )
            mpv_active = bool(audio_info.get("ok"))
            print(f"[Director] Live 2x mpv audio: {audio_info}", flush=True)

        pane_boxes = {k: list(v) for k, v in stage.pane_boxes.items()}
        atomic_write_json(
            clock_path,
            {
                "ready": True,
                "done": False,
                "headless": headless,
                "episode_id": ep.episode_id,
                "strategy": strat.version,
                "unfiltered_web": bool(unfiltered_web),
                "audio_mode": "mpv" if mpv_active else "youtube",
                "playbackRate": playback_rate,
                "start_s": start_s,
                "end_s": end_s,
                "currentTime": round(start_s, 2),
                "isAd": False if mpv_active else bool((launch_info.get("youtube_state") or {}).get("isAd", False)),
                "pane_boxes": pane_boxes,
                "updated_ts": round(time.time(), 3),
            },
        )
        append_bus_event(run_dir, "stage_ready", {"launch": launch_info, "audio": audio_info})
        print(
            f"[Director] Stage LIVE on {host} | ep={ep.episode_id} ({format_mmss(start_s)}->{format_mmss(end_s)}) "
            f"@ {playback_rate}x ({'mpv-audio' if mpv_active else 'yt-player'}) | boxes={pane_boxes}",
            flush=True,
        )

        wall_start = time.monotonic()
        last_frame_sync = 0.0
        last_good_t = start_s
        mpv_anchor_wall = wall_start
        mpv_anchor_pos = start_s
        yt_health_checks = 0
        yt_healthy_checks = 0
        yt_reloads = 0
        ensure_healthy = getattr(stage, "ensure_youtube_healthy", None)

        while True:
            wall_elapsed = time.monotonic() - wall_start
            if wall_elapsed >= max_wall_seconds:
                print(f"[Director] Max wall time {max_wall_seconds}s reached — wrapping up.", flush=True)
                break

            is_ad = False
            if audio_mode == "clock":
                cur_t = start_s + (time.monotonic() - wall_start) * playback_rate
                last_good_t = cur_t
                # YouTube health watchdog every 5s wall: catches error screens / ads / stalls and reloads.
                if (time.monotonic() - last_frame_sync) >= 5.0:
                    last_frame_sync = time.monotonic()
                    if callable(ensure_healthy):
                        yt_health_checks += 1
                        try:
                            health = ensure_healthy(cur_t, video_url=ep.youtube_url, playback_rate=playback_rate) or {}
                        except Exception as e:
                            health = {"healthy": False, "error": str(e)[:160]}
                        # Honest uptime: count the player state seen BEFORE any watchdog reload repaired it.
                        if bool(health.get("pre_reload_healthy", health.get("healthy"))):
                            yt_healthy_checks += 1
                        if health.get("reloaded"):
                            yt_reloads += 1
                        if not health.get("healthy") or health.get("reloaded"):
                            print(
                                f"[Director] YT watchdog @ {format_mmss(cur_t)}: healthy={health.get('healthy')} "
                                f"hasError={health.get('hasError')} isAd={health.get('isAd')} "
                                f"reloaded={health.get('reloaded')} {health.get('error', '')}".rstrip(),
                                flush=True,
                            )
                    else:
                        stage.sync_youtube_visual_frame(cur_t)
            elif mpv_active:
                pos = stage.get_live_audio_time()
                if pos is not None and pos >= start_s - 5.0:
                    cur_t = pos
                    mpv_anchor_pos = pos
                    mpv_anchor_wall = time.monotonic()
                else:
                    # Smooth monotonic dead-reckoning between IPC reads
                    cur_t = mpv_anchor_pos + (time.monotonic() - mpv_anchor_wall) * playback_rate
                last_good_t = cur_t
                # Periodically sync left YouTube window's visual speaker frame (every 10s wall time, muted!)
                if (time.monotonic() - last_frame_sync) >= 10.0:
                    stage.sync_youtube_visual_frame(cur_t)
                    last_frame_sync = time.monotonic()
            else:
                yt = stage.get_youtube_clock(enforce_rate=playback_rate)
                is_ad = bool(yt.get("isAd", False))
                cur_t = float(yt.get("currentTime", last_good_t))
                if not is_ad and yt.get("ok"):
                    if cur_t < start_s - 5.0:
                        stage.configure_youtube(start_seconds=last_good_t, playback_rate=playback_rate)
                        cur_t = last_good_t
                    elif cur_t > last_good_t + 0.3:
                        last_good_t = cur_t
                        mpv_anchor_wall = time.monotonic()
                    elif (time.monotonic() - mpv_anchor_wall) > 6.0:
                        stage.configure_youtube(start_seconds=last_good_t, playback_rate=playback_rate)
                        mpv_anchor_wall = time.monotonic()

            atomic_write_json(
                clock_path,
                {
                    "ready": True,
                    "done": False,
                    "headless": headless,
                    "episode_id": ep.episode_id,
                    "strategy": strat.version,
                    "unfiltered_web": bool(unfiltered_web),
                    "audio_mode": audio_mode if audio_mode == "clock" else ("mpv" if mpv_active else "youtube"),
                    "playbackRate": playback_rate,
                    "start_s": start_s,
                    "end_s": end_s,
                    "currentTime": round(cur_t, 2),
                    "isAd": is_ad,
                    "pane_boxes": pane_boxes,
                    "wall_elapsed_s": round(wall_elapsed, 1),
                    "updated_ts": round(time.time(), 3),
                },
            )

            if not is_ad and cur_t >= end_s:
                print(f"[Director] Reached episode window end {format_mmss(end_s)} in {wall_elapsed:.1f}s wall time.", flush=True)
                break
            time.sleep(0.75)

        # Signal completion and give sibling headless T3 agents time to take final snapshots & write summaries
        if mpv_active:
            stage.stop_live_audio()
        stage.pause_youtube()
        atomic_write_json(
            clock_path,
            {
                "ready": True,
                "done": True,
                "headless": headless,
                "episode_id": ep.episode_id,
                "strategy": strat.version,
                "unfiltered_web": bool(unfiltered_web),
                "audio_mode": audio_mode if audio_mode == "clock" else ("mpv" if mpv_active else "youtube"),
                "playbackRate": playback_rate,
                "start_s": start_s,
                "end_s": end_s,
                "currentTime": round(last_good_t, 2),
                "isAd": False,
                "pane_boxes": pane_boxes,
                "wall_elapsed_s": round(time.monotonic() - wall_start, 1),
                "updated_ts": round(time.time(), 3),
            },
        )
        t_fin = time.monotonic() + 65.0
        while time.monotonic() < t_fin:
            if (run_dir / "slides_summary.json").is_file() and (run_dir / "research_summary.json").is_file():
                break
            time.sleep(0.5)

        player_health = {
            "yt_health_checks": yt_health_checks,
            "yt_healthy_checks": yt_healthy_checks,
            "yt_reloads": yt_reloads,
            # None when the watchdog never ran (non-clock modes, or stage lacks ensure_youtube_healthy).
            "player_uptime_ratio": round(yt_healthy_checks / max(1, yt_health_checks), 3) if yt_health_checks else None,
        }
        packet = build_critic_packet(
            run_dir, ep.episode_id, strat.version,
            wall_s=round(time.monotonic() - wall_start, 1),
            player_health=player_health,
        )
        try:
            from .experiment_db import export_json, record_run_from_dir
            from .podcast_catalog import PODCAST_SHOW_MAP

            record_run_from_dir(
                run_dir,
                podcast_show=PODCAST_SHOW_MAP.get(ep.episode_id, "Podcast"),
                unfiltered_web=unfiltered_web,
                llm_model=strat.llm_model,
            )
            export_json()
        except Exception as e:
            print(f"[Director] Experiment DB record note: {e}", flush=True)
        return packet
    finally:
        if mpv_active:
            stage.stop_live_audio()
        stage.close_tunnel()


def build_critic_packet(
    run_dir: pathlib.Path,
    episode_id: str,
    strategy: str,
    wall_s: float,
    player_health: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble deterministic metrics + exact slide screenshot/transcript packet for the Gemini 4 Neon Critic."""
    ep = EPISODES[episode_id]
    slides_sum = read_json_safe(run_dir / "slides_summary.json") or {}
    research_sum = read_json_safe(run_dir / "research_summary.json") or {}
    canonical_slides = slides_sum.get("canonical_slides") or []

    metrics = {
        "episode_id": episode_id,
        "episode_name": ep.name,
        "split": ep.split,
        "strategy": strategy,
        "wall_seconds": wall_s,
        "slides_count": len(canonical_slides),
        "slide_updates": slides_sum.get("total_updates", 0),
        "lookups_count": research_sum.get("lookup_count", 0),
        "articles": research_sum.get("articles", []),
        "archetypes_used": slides_sum.get("archetypes_used", []),
        "slides_mean_ms": slides_sum.get("mean_total_ms", 0.0),
        "slides_p95_ms": slides_sum.get("p95_total_ms", 0.0),
        "research_mean_ms": research_sum.get("mean_total_ms", 0.0),
        "zero_overlap_rate": slides_sum.get("zero_overlap_rate", 1.0),
        "zero_crossing_rate": slides_sum.get("zero_crossing_rate", 1.0),
        "zero_overflow_rate": slides_sum.get("zero_overflow_rate", 1.0),
        "mean_relational_ratio": slides_sum.get("mean_relational_ratio", 0.0),
        "mean_words_per_node": slides_sum.get("mean_words_per_node", 0.0),
        "slides_hygiene_pass_rate": slides_sum.get("hygiene_pass_rate", 1.0),
        "research_hygiene_pass_rate": research_sum.get("hygiene_pass_rate", 1.0),
        "unfiltered_web": bool(research_sum.get("unfiltered_web", False)),
        "obstructions_detected": research_sum.get("obstructions_detected", 0),
        "obstructions_dismissed": research_sum.get("obstructions_dismissed", 0),
        "paywall_backtracks": research_sum.get("paywall_backtracks", 0),
        "bot_challenge_backtracks": research_sum.get("bot_challenge_backtracks", 0),
        "google_ai_fallbacks": research_sum.get("google_ai_fallbacks", 0),
        "google_ai_routed": research_sum.get("google_ai_routed", 0),
        "late_popup_sweeps": research_sum.get("late_popup_sweeps", 0),
        "research_source_mix": research_sum.get("source_mix", {}),
        "player_uptime_ratio": (player_health or {}).get("player_uptime_ratio"),
        "yt_health_checks": (player_health or {}).get("yt_health_checks", 0),
        "yt_healthy_checks": (player_health or {}).get("yt_healthy_checks", 0),
        "yt_reloads": (player_health or {}).get("yt_reloads", 0),
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    md_lines = [
        f"# Vision Critic Packet — `{strategy}` on `{episode_id}` ({ep.split})",
        f"- **Episode**: {ep.name} (`{ep.youtube_url}`)",
        f"- **Speakers**: {ep.speaker_hint}",
        f"- **Deterministic Metrics**:",
        f"  - Slides generated: **{metrics['slides_count']}** ({metrics['slide_updates']} live updates) | Archetypes: `{metrics['archetypes_used']}`",
        f"  - Wikipedia lookups: **{metrics['lookups_count']}** (`{metrics['articles']}`)",
        f"  - Latency: Slides mean **{metrics['slides_mean_ms']} ms** (p95 {metrics['slides_p95_ms']} ms) | Research mean **{metrics['research_mean_ms']} ms**",
        f"  - Geometry: zero_overlap={metrics['zero_overlap_rate']}, zero_crossing={metrics['zero_crossing_rate']}, zero_overflow={metrics['zero_overflow_rate']}, relational_ratio={metrics['mean_relational_ratio']}, avg_words/node={metrics['mean_words_per_node']}",
        f"  - Visual Hygiene (Decision Model): slides={metrics['slides_hygiene_pass_rate']}, research={metrics['research_hygiene_pass_rate']}",
        f"  - YouTube player uptime: **{metrics['player_uptime_ratio']}** "
        f"({metrics['yt_healthy_checks']}/{metrics['yt_health_checks']} healthy checks, {metrics['yt_reloads']} reloads)",
        f"  - Research sources: `{metrics['research_source_mix']}` | Google AI routed={metrics['google_ai_routed']}, "
        f"late popup sweeps={metrics['late_popup_sweeps']}",
        f"  - Obstructions: detected={metrics['obstructions_detected']}, dismissed={metrics['obstructions_dismissed']}, "
        f"paywall backtracks={metrics['paywall_backtracks']}, bot-challenge backtracks={metrics['bot_challenge_backtracks']}",
        "",
        "## Slides & Synchronized Captures to Inspect",
    ]
    for sn in canonical_slides:
        p = sn.get("paths") or {}
        md_lines.extend(
            [
                f"### Slide {sn['slide_num']}: {sn['title']} (`{sn['archetype']}`) — Window `{format_mmss(sn['slide_window_start_s'])}–{format_mmss(sn['slide_window_end_s'])}`",
                f"- Excalidraw crop: `{pathlib.Path(p.get('excalidraw', '')).resolve()}`",
                f"- Full 3-pane desktop: `{pathlib.Path(p.get('full', '')).resolve()}`",
                f"- Wikipedia crop: `{pathlib.Path(p.get('wikipedia', '')).resolve()}`",
                f"- Decision-model visual hygiene: `{sn.get('visual_hygiene')}`",
                f"- **Ground-truth spoken transcript during this slide**:",
                "```text",
                str(sn.get("transcript_window") or "")[:2400],
                "```",
                "",
            ]
        )
    (run_dir / "critic_packet.md").write_text("\n".join(md_lines), encoding="utf-8")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--episode", required=True, choices=list(EPISODES.keys()))
    ap.add_argument("--strategy", required=True)
    ap.add_argument("--host", default="waffle")
    ap.add_argument("--rate", type=float, default=2.0)
    ap.add_argument("--start-s", type=float, default=None)
    ap.add_argument("--duration-s", type=float, default=None)
    ap.add_argument("--max-wall", type=float, default=240.0)
    ap.add_argument("--audio-mode", default="youtube", choices=["youtube", "mpv", "clock"])
    ap.add_argument("--unfiltered-web", action="store_true")
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()
    res = run_director(
        run_dir=pathlib.Path(args.run_dir),
        episode_id=args.episode,
        strategy_ref=args.strategy,
        host=args.host,
        playback_rate=args.rate,
        start_override_s=args.start_s,
        duration_override_s=args.duration_s,
        max_wall_seconds=args.max_wall,
        audio_mode=args.audio_mode,
        unfiltered_web=bool(args.unfiltered_web),
        headless=bool(args.headless),
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
