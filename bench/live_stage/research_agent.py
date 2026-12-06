"""
Live Wikipedia / Fact-Checking Research Agent (designed to run inside a headless T3 Code session).

Watches the live 2x YouTube transcript clock, runs Gemini Decision 1 (`evaluate_research`) on every
spoken chunk, grounds concrete claims/entities via official Wikipedia API, drives the top-right
quarter-screen stock Chromium Wikipedia pane with highlighted fact scrolling, checks visual hygiene
via Gemini Decision 1 multimodal `noul`, and publishes verified facts onto `stage_bus.jsonl`.
"""
from __future__ import annotations

import argparse
import inspect
import json
import pathlib
import sys
import re
import time
import urllib.parse
from typing import Any

from PIL import Image

from omarchy_pilot.decision_gates import GeminiDecisionGateClient
from omarchy_pilot.stage import OmarchyBroadcastStage
from omarchy_pilot.web_obstructions import MultiSourceNavigator

from .bus import append_bus_event, read_bus_events, read_json_safe
from .llm_client import call_fast_json, fetch_wikipedia_grounding
from .prompts import load_strategy
from .transcript_clock import (
    EPISODES,
    TRANSCRIPT_DIR,
    build_whole_video_digest,
    format_mmss,
    load_transcript_segments,
    slice_transcript,
)

# Dictionary-stub Wikipedia pages that cannot verify a specific spoken claim: route these to Google AI.
_GENERIC_STUBS = {"revenue", "financial risk", "money", "risk", "history", "time", "world", "life", "business", "market"}
_MIN_LOOKUP_P = 0.30  # gate floor: never look up below this p_needs_lookup, even on a fresh slide
# v9+ anti-starvation floors (v7/v8 keep the single 0.30 floor above, so their runs stay reproducible).
_V9_SLIDE_SHIFT_MIN_P = 0.10  # a freshly opened chapter gets synced research unless it is pure banter
_V9_STALE_PANE_S = 50.0       # video seconds without a pane change that open the staleness valve
_V9_STALE_MIN_P = 0.14        # floor once the valve is open, even when the gate itself says "skip"


def _strategy_gen(version: str) -> int:
    m = re.match(r"v(\d+)", version or "")
    return int(m.group(1)) if m else 0


def _call_compat(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Call `fn`, dropping keyword arguments its signature does not accept (sibling APIs land independently)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return fn(*args, **kwargs)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(*args, **kwargs)
    return fn(*args, **{k: v for k, v in kwargs.items() if k in params})


def _resolve_unfiltered_web(flag: bool, clk: dict[str, Any] | None) -> bool:
    """The stage is unfiltered when either the CLI flag or the Director's `clock.json` says so."""
    return bool(flag) or bool((clk or {}).get("unfiltered_web", False))


def _lookup_decision(
    *,
    gen: int,
    gate_action: str,
    p_needs_lookup: float,
    slide_shifted: bool,
    cooldown_ok: bool,
    since_pane_change_s: float,
) -> tuple[bool, str]:
    """
    Decide whether this tick runs a lookup. Returns `(go, reason)`.

    reason: 'gate' | 'slide_shift' | 'staleness' when go is True; 'cooldown' | 'no_signal' (silent skip) |
    'low_signal' (counted skip) otherwise. Generations below 9 keep the v7/v8 policy exactly.
    """
    p = float(p_needs_lookup or 0.0)
    if not cooldown_ok:
        return False, "cooldown"
    if gen < 9:
        if gate_action != "lookup" and not slide_shifted:
            return False, "no_signal"
        if p < _MIN_LOOKUP_P:
            return False, "low_signal"
        return True, ("gate" if gate_action == "lookup" else "slide_shift")
    if gate_action == "lookup" and p >= _MIN_LOOKUP_P:
        return True, "gate"
    if slide_shifted and p >= _V9_SLIDE_SHIFT_MIN_P:
        return True, "slide_shift"
    if since_pane_change_s >= _V9_STALE_PANE_S and p >= _V9_STALE_MIN_P:
        return True, "staleness"
    if gate_action == "lookup" or slide_shifted:
        return False, "low_signal"
    return False, "no_signal"


def _wiki_title_from_url(url: str) -> str:
    slug = (url or "").rsplit("/wiki/", 1)[-1].split("#", 1)[0]
    return urllib.parse.unquote(slug).replace("_", " ").strip()


def _crisp_web_query(query: str, claim: str, topic: str = "", limit: int = 80) -> str:
    """Return a web query no longer than `limit` chars, enriched with the claim when `query` is a single word."""
    q = " ".join((query or "").split())
    c = " ".join((claim or "").split())
    if len(q.split()) > 1 or not c:
        base = q
    else:
        t = " ".join((topic or "").split())
        base = " ".join(x for x in (t if t and t.lower() != q.lower() else q, c) if x)
    if len(base) <= limit:
        return base
    cut = base[:limit].rsplit(" ", 1)[0]
    return cut or base[:limit]


def run_research_agent(
    *,
    run_dir: pathlib.Path,
    episode_id: str,
    strategy_ref: str,
    host: str = "waffle",
    unfiltered_web: bool = False,
) -> dict[str, Any]:
    ep = EPISODES[episode_id]
    strat = load_strategy(strategy_ref)
    segments = load_transcript_segments(ep.youtube_id)
    digest = build_whole_video_digest(
        segments,
        episode_name=ep.name,
        speaker_hint=ep.speaker_hint,
        cache_path=TRANSCRIPT_DIR / f"{ep.youtube_id}.digest.json",
    )
    gate = GeminiDecisionGateClient()
    stage = OmarchyBroadcastStage(host=host)

    clock_path = run_dir / "clock.json"
    shots_dir = run_dir / "shots"
    shots_dir.mkdir(parents=True, exist_ok=True)

    # Wait for Director to launch stage and write clock.json
    t_wait = time.monotonic() + 120.0
    start_s = ep.start_s
    while time.monotonic() < t_wait:
        clk = read_json_safe(clock_path)
        if clk and clk.get("ready"):
            stage.headless = bool(clk.get("headless", False))
            if clk.get("pane_boxes"):
                stage.pane_boxes = {k: tuple(v) for k, v in clk["pane_boxes"].items()}
            start_s = float(clk.get("start_s", ep.start_s))
            # Inherit the Director's stage mode so an unfiltered stage never gets the clean fast-path.
            unfiltered_web = _resolve_unfiltered_web(unfiltered_web, clk)
            break
        time.sleep(0.4)
    else:
        raise RuntimeError(f"Timed out waiting for {clock_path} ready=True")

    # Built after clock.json so it sees the final stage mode and the Director's pane boxes / headless flag.
    navigator = MultiSourceNavigator.for_stage(stage, gate, wiki_resolver=fetch_wikipedia_grounding) if unfiltered_web else None

    gen = _strategy_gen(strat.version)
    zenith = gen >= 8
    # Frame the initial Wikipedia page cleanly right away (or dismiss popups like a human in unfiltered mode!)
    startup_nav: dict[str, Any] = {}
    t_start0 = time.perf_counter()
    try:
        if not (unfiltered_web and navigator is not None) or zenith:
            # Clean overview framing highlights the lead paragraph (empty highlight_terms -> overview_framed).
            startup_nav = stage.navigate_wikipedia(ep.initial_wiki, highlight_terms=[]) or {}
        if unfiltered_web and navigator is not None:
            navigator.handler.dismiss_or_backtrack(navigator.cdp, navigator.capture_fn, gate)
    except Exception as e:
        print(f"[ResearchAgent] Startup framing error: {e}", flush=True)

    current_wiki_title = ""
    recent_titles: list[str] = []
    preloaded_fact: dict[str, Any] | None = None
    if zenith and ep.initial_wiki:
        # Preloaded article = Lookup #0: credit the opening article immediately so Slide 1 can cite it.
        init_title = _wiki_title_from_url(ep.initial_wiki)
        init_info = fetch_wikipedia_grounding(init_title) if init_title else None
        if init_info and init_info.get("title", "").lower() != init_title.lower():
            init_info = None  # never let the search resolve the preloaded page to a different article
        canonical0 = (init_info or {}).get("title") or init_title
        if canonical0:
            preloaded_fact = {
                "lookup_num": 0,
                "video_t": round(start_s, 2),
                "video_mmss": format_mmss(start_s),
                "query": canonical0,
                "article_title": canonical0,
                "url": (init_info or {}).get("url") or ep.initial_wiki,
                "description": (init_info or {}).get("description", ""),
                "extract": str((init_info or {}).get("extract", ""))[:500],
                "matched_quote": str(startup_nav.get("matched_quote") or "")[:500],
                "scroll_mode": startup_nav.get("scroll_mode", "overview_framed"),
                "why_relevant": "Preloaded opening article for this episode",
                "claim_to_verify": "",
                "llm_ms": 0.0,
                "nav_ms": startup_nav.get("latency_ms", round((time.perf_counter() - t_start0) * 1000.0, 1)),
                "total_ms": round((time.perf_counter() - t_start0) * 1000.0, 1),
                "gate": {},
                "gate_ms": 0.0,
                "source_used": "wikipedia",
                "source_strategy": "preloaded",
                "wiki_entity": canonical0,
                "obstruction_trace": [],
                "visual_hygiene": None,
                "preloaded": True,
            }
            append_bus_event(run_dir, "research_fact", preloaded_fact)
            current_wiki_title = canonical0
            recent_titles.append(canonical0)
            print(f"[ResearchAgent] LOOKUP #0 (preloaded) @ {format_mmss(start_s)} -> '{canonical0}'", flush=True)
    last_eval_video_t = start_s - strat.poll_interval_video_s
    last_lookup_video_t = start_s - strat.research_cooldown_video_s
    last_pane_change_t = start_s  # the opening article is framed at start_s (v9 staleness valve)
    lookup_triggers: dict[str, int] = {}
    last_seen_slide_num = 0
    lookups: list[dict[str, Any]] = []
    gate_calls = 0
    gate_errors = 0
    hygiene_checks: list[dict[str, Any]] = []
    obstructions_detected = 0
    obstructions_dismissed = 0
    paywall_backtracks = 0
    bot_challenge_backtracks = 0
    late_sweep_events: list[dict[str, Any]] = []
    google_ai_fallbacks = 0
    google_ai_routed = 0
    late_sweeps = 0
    low_signal_skips = 0
    last_sweep_t = time.monotonic()

    print(
        f"[ResearchAgent] Online | ep={ep.episode_id} strat={strat.version} host={host} unfiltered={unfiltered_web}",
        flush=True,
    )

    while True:
        clk = read_json_safe(clock_path)
        if not clk:
            time.sleep(0.4)
            continue
        if clk.get("done"):
            break
        if clk.get("isAd"):
            time.sleep(0.5)
            continue

        cur_t = float(clk.get("currentTime", start_s))
        if cur_t < start_s - 2.0:
            time.sleep(0.4)
            continue

        # Late-appearing banner sweep: cookie walls / signup modals that render seconds after page load.
        if unfiltered_web and navigator is not None and time.monotonic() - last_sweep_t >= 3.0:
            last_sweep_t = time.monotonic()
            sweep_fn = getattr(navigator.handler, "sweep_late_popups", None)
            if callable(sweep_fn):
                try:
                    sweep = sweep_fn(navigator.cdp, navigator.capture_fn, gate)
                except Exception as e:
                    sweep = None
                    print(f"[ResearchAgent] Late-popup sweep error @ {format_mmss(cur_t)}: {e}", flush=True)
                if sweep is not None:
                    late_sweeps += 1
                    obstructions_detected += 1
                    if getattr(sweep, "dismissed_ok", False):
                        obstructions_dismissed += 1
                    if getattr(sweep, "should_backtrack", False):
                        if getattr(sweep, "final_class", "") == "bot_challenge":
                            bot_challenge_backtracks += 1
                        else:
                            paywall_backtracks += 1
                    # Auditable sweep: capture the after-state so Vision Critics can verify every dismissal.
                    shot_path = ""
                    try:
                        sweep_tag = f"late_sweep_{late_sweeps:02d}_{int(cur_t)}s"
                        cap = stage.capture_stage_bundle(shots_dir, sweep_tag)
                        src_png = pathlib.Path(cap["paths"].get("wikipedia") or cap["paths"]["full"])
                        after_png = shots_dir / f"{sweep_tag}_after.png"
                        src_png.replace(after_png)
                        shot_path = str(after_png)
                    except Exception as e:
                        print(f"[ResearchAgent] Late-sweep capture failed: {e}", flush=True)
                    sweep_ev = {
                        "sweep_num": late_sweeps,
                        "video_t": round(cur_t, 2),
                        "video_mmss": format_mmss(cur_t),
                        "initial_class": str(getattr(sweep, "initial_class", "") or ""),
                        "final_class": str(getattr(sweep, "final_class", "") or ""),
                        "action": str(getattr(sweep, "action", "") or ""),
                        "clicks_made": int(getattr(sweep, "clicks_made", 0) or 0),
                        "dismissed_ok": bool(getattr(sweep, "dismissed_ok", False)),
                        "should_backtrack": bool(getattr(sweep, "should_backtrack", False)),
                        "screenshot_path": shot_path,
                    }
                    late_sweep_events.append(sweep_ev)
                    append_bus_event(run_dir, "late_popup_sweep", sweep_ev)
                    print(
                        f"[ResearchAgent] Late popup @ {format_mmss(cur_t)}: {getattr(sweep, 'initial_class', '?')} "
                        f"-> {getattr(sweep, 'final_class', '?')} action={getattr(sweep, 'action', '?')} "
                        f"dismissed={getattr(sweep, 'dismissed_ok', False)} backtrack={getattr(sweep, 'should_backtrack', False)}",
                        flush=True,
                    )

        # Fast-path: check every 0.4s whether Slides Agent just opened a new topic slide!
        slide_events = read_bus_events(run_dir, kind="slide_update")
        latest_slide = slide_events[-1] if slide_events else None
        latest_slide_num = int(latest_slide.get("slide_num", 0)) if latest_slide else 0
        latest_slide_title = str(latest_slide.get("title", "")) if latest_slide else ""
        slide_shifted = latest_slide_num > last_seen_slide_num and latest_slide_num > 0

        if not slide_shifted and (cur_t - last_eval_video_t < max(10.0, strat.poll_interval_video_s * 0.65)):
            time.sleep(0.4)
            continue
        if slide_shifted:
            last_seen_slide_num = latest_slide_num

        win_start = max(start_s, cur_t - max(28.0, strat.poll_interval_video_s * 1.35))
        transcript_window = slice_transcript(segments, win_start, cur_t + 2.0)
        last_eval_video_t = cur_t
        if len(transcript_window) < 40:
            time.sleep(0.5)
            continue

        # 1. System-1 Decision Model Gate (Gemini Decision 1, ~266ms, 0 output tokens)
        try:
            g_res = gate.evaluate_research(
                current_wiki_title=current_wiki_title,
                recent_wiki_titles=recent_titles,
                new_utterance=transcript_window,
                cutoffs=strat.cutoffs,
            )
            gate_calls += 1
        except Exception as e:
            gate_errors += 1
            print(f"[ResearchAgent] Gate error @ {format_mmss(cur_t)}: {e}", flush=True)
            time.sleep(0.6)
            continue

        cooldown_ok = (cur_t - last_lookup_video_t) >= strat.research_cooldown_video_s or not current_wiki_title or slide_shifted
        print(
            f"[ResearchAgent] t={format_mmss(cur_t)} gate={g_res.action} "
            f"p={g_res.answers['p_needs_lookup']} kind={g_res.answers['lookup_kind']} "
            f"({g_res.latency_ms}ms) cooldown_ok={cooldown_ok} slide_shifted={slide_shifted}",
            flush=True,
        )

        go, trigger = _lookup_decision(
            gen=gen,
            gate_action=g_res.action,
            p_needs_lookup=float(g_res.answers.get("p_needs_lookup", 0.0) or 0.0),
            slide_shifted=slide_shifted,
            cooldown_ok=cooldown_ok,
            since_pane_change_s=cur_t - last_pane_change_t,
        )
        if not go:
            if trigger == "low_signal":
                low_signal_skips += 1
                print(
                    f"[ResearchAgent] Low-signal skip @ {format_mmss(cur_t)} "
                    f"(p_needs_lookup={g_res.answers.get('p_needs_lookup')}, slide_shifted={slide_shifted})",
                    flush=True,
                )
            continue
        if trigger == "staleness":
            print(
                f"[ResearchAgent] Staleness valve @ {format_mmss(cur_t)}: pane unchanged for "
                f"{cur_t - last_pane_change_t:.0f}s (p_needs_lookup={g_res.answers.get('p_needs_lookup')})",
                flush=True,
            )

        # 2. Fast JSON entity selection + claim extraction (anchored to overall talk theme + active slide!)
        t_action0 = time.perf_counter()
        theme_line = str(digest.get("theme_tagline") or ep.name)
        summary_lines = " | ".join(str(x) for x in (digest.get("summary_lines") or [])[:2])
        user_prompt = (
            f"Overall Talk Theme: {theme_line}\n"
            f"Full-Talk Context: {summary_lines}\n"
            f"Active Excalidraw Slide Title: {latest_slide_title or '(opening)'}\n"
            f"Speakers: {ep.speaker_hint}\n"
            f"Currently displayed Wikipedia article: {current_wiki_title or '(none)'}\n"
            f"Recently displayed articles: {', '.join(recent_titles[-5:]) or '(none)'}\n"
            f"Decision model category: {g_res.answers['lookup_kind']}\n\n"
            f"Live transcript window ({format_mmss(win_start)}–{format_mmss(cur_t)}):\n{transcript_window}\n"
        )
        try:
            plan, llm_ms = call_fast_json(
                system_prompt=strat.research_system_prompt,
                user_prompt=user_prompt,
                model=strat.llm_model,
                max_output_tokens=320,
            )
        except Exception as e:
            print(f"[ResearchAgent] LLM error @ {format_mmss(cur_t)}: {e}", flush=True)
            continue

        query = str(plan.get("search_query") or "").strip()
        if not query:
            continue
        wiki_entity = str(plan.get("wiki_entity") or "").strip() or query

        # 3 & 4. Ground & Navigate (either Unfiltered Multi-Source Waterfall OR clean Wikipedia fast-path!)
        terms = [str(x) for x in (plan.get("highlight_terms") or []) if x]
        source_used = "wikipedia"
        obstruction_trace: list[dict[str, Any]] = []
        if unfiltered_web and navigator is not None:
            wiki_info = fetch_wikipedia_grounding(wiki_entity)
            strategy_choice = str(plan.get("source_strategy") or "").strip().lower()
            prefer_google = (
                strategy_choice == "google_ai"
                or wiki_info is None
                or str(wiki_info.get("title") or "").lower() in _GENERIC_STUBS
            )
            if (
                not prefer_google
                and wiki_info
                and wiki_info["title"].lower() in {t.lower() for t in recent_titles}
            ):
                print(f"[ResearchAgent] Skipping duplicate article '{wiki_info['title']}' (already shown)", flush=True)
                continue
            nav_query = query
            if prefer_google:
                google_ai_routed += 1
                nav_query = _crisp_web_query(query, str(plan.get("claim_to_verify") or ""), latest_slide_title)
                print(
                    f"[ResearchAgent] Routing to Google AI (strategy={strategy_choice or '-'}, "
                    f"wiki={wiki_info['title'] if wiki_info else None}) query='{nav_query}'",
                    flush=True,
                )
            nav_res = _call_compat(
                navigator.find_readable,
                nav_query,
                primary_url=None if (prefer_google or not wiki_info) else wiki_info["url"],
                wiki_entity=wiki_entity,
                highlight_terms=terms,
                prefer_google_ai=prefer_google,
            )
            for st in nav_res.steps:
                ob = st.obstruction
                if ob is not None:
                    if ob.initial_class in ("dismissible_popup", "paywall_deadend", "bot_challenge"):
                        obstructions_detected += 1
                    if ob.dismissed_ok:
                        obstructions_dismissed += 1
                    if ob.should_backtrack and ob.final_class == "bot_challenge":
                        bot_challenge_backtracks += 1
                    elif ob.should_backtrack and ob.final_class in ("paywall_deadend", "dismissible_popup"):
                        paywall_backtracks += 1
                obstruction_trace.append(
                    {
                        "source": st.source,
                        "url": st.url,
                        "ok": st.ok,
                        "reason": st.reason,
                        "ms": st.ms,
                        "initial_class": ob.initial_class if ob else "",
                        "final_class": ob.final_class if ob else "",
                        "action": ob.action if ob else "",
                        "clicks": ob.clicks_made if ob else 0,
                    }
                )
            if not nav_res.success:
                print(f"[ResearchAgent] Unfiltered waterfall could not find clean page for '{query}'", flush=True)
                continue
            source_used = nav_res.source
            if source_used.startswith("google"):
                google_ai_fallbacks += 1
            wiki_landed = source_used in ("primary", "wikipedia")
            if wiki_landed and wiki_info and not prefer_google:
                canonical = wiki_info["title"]
            else:
                canonical = nav_res.title or nav_query
            if canonical.lower() in {t.lower() for t in recent_titles}:
                print(f"[ResearchAgent] Skipping duplicate result '{canonical}'", flush=True)
                continue
            if not (wiki_landed and wiki_info and not prefer_google):
                # Record what is actually on screen, never the stub article we routed around.
                wiki_info = {
                    "title": canonical,
                    "url": nav_res.url,
                    "description": f"Live {source_used} answer",
                    "extract": nav_res.text[:500],
                }
            query = nav_query
            nav = {
                "matched_quote": nav_res.text[:280],
                "scroll_mode": source_used,
                "latency_ms": nav_res.total_ms,
            }
        else:
            wiki_info = fetch_wikipedia_grounding(wiki_entity)
            if not wiki_info:
                print(f"[ResearchAgent] No Wikipedia hit for '{query}'", flush=True)
                continue
            canonical = wiki_info["title"]
            if canonical.lower() in {t.lower() for t in recent_titles}:
                print(f"[ResearchAgent] Skipping duplicate article '{canonical}' (already shown)", flush=True)
                continue

            # Drive live top-right stock Chromium Wikipedia pane + highlight fact paragraph!
            try:
                nav = stage.navigate_wikipedia(wiki_info["url"], highlight_terms=terms)
            except Exception as e:
                print(f"[ResearchAgent] CDP navigate error ({canonical}): {e}", flush=True)
                continue

        total_ms = round((time.perf_counter() - t_action0) * 1000.0, 1)
        current_wiki_title = canonical
        recent_titles.append(canonical)
        last_lookup_video_t = cur_t
        last_pane_change_t = cur_t
        lookup_triggers[trigger] = lookup_triggers.get(trigger, 0) + 1

        # 5. Always-on Visual Hygiene Check & dedicated wiki_0N capture (+ 1x automatic reframe retry on failure!)
        hygiene_dict: dict[str, Any] | None = None
        try:
            tag = f"wiki_{len(lookups)+1:02d}_{int(cur_t)}s"
            cap = stage.capture_stage_bundle(shots_dir, tag)
            w_img = Image.open(cap["paths"]["wikipedia"]).convert("RGB")
            vh = gate.evaluate_visual_hygiene(w_img, f"Wikipedia ({canonical})", cutoffs=strat.cutoffs)
            if vh.action != "pass" and source_used in ("wikipedia", "primary"):
                # Auto-retry once with overview_framed lead highlight (strips late banners/ambox cleanly)
                nav = stage.navigate_wikipedia(wiki_info["url"], highlight_terms=[])
                cap = stage.capture_stage_bundle(shots_dir, tag)
                w_img = Image.open(cap["paths"]["wikipedia"]).convert("RGB")
                vh = gate.evaluate_visual_hygiene(w_img, f"Wikipedia ({canonical})", cutoffs=strat.cutoffs)
            hygiene_dict = {"action": vh.action, "latency_ms": vh.latency_ms, **vh.answers}
            hygiene_checks.append(hygiene_dict)
        except Exception as e:
            print(f"[ResearchAgent] Visual hygiene check skipped: {e}", flush=True)

        record = {
            "lookup_num": len(lookups) + 1,
            "video_t": round(cur_t, 2),
            "video_mmss": format_mmss(cur_t),
            "query": query,
            "article_title": canonical,
            "url": wiki_info["url"],
            "description": wiki_info.get("description", ""),
            "extract": wiki_info.get("extract", "")[:500],
            "matched_quote": nav.get("matched_quote", ""),
            "scroll_mode": nav.get("scroll_mode", "overview_framed"),
            "why_relevant": str(plan.get("why_relevant") or ""),
            "claim_to_verify": str(plan.get("claim_to_verify") or ""),
            "llm_ms": llm_ms,
            "nav_ms": nav.get("latency_ms", 0.0),
            "total_ms": total_ms,
            "gate": g_res.answers,
            "gate_ms": g_res.latency_ms,
            "source_used": source_used,
            "source_strategy": str(plan.get("source_strategy") or ""),
            "wiki_entity": wiki_entity,
            "obstruction_trace": obstruction_trace,
            "visual_hygiene": hygiene_dict,
            "trigger": trigger,
        }
        lookups.append(record)
        append_bus_event(run_dir, "research_fact", record)
        print(
            f"[ResearchAgent] LOOKUP #{len(lookups)} @ {format_mmss(cur_t)} -> '{canonical}' "
            f"(llm={llm_ms}ms, nav={nav.get('latency_ms')}ms, total={total_ms}ms) "
            f"hygiene={hygiene_dict['action'] if hygiene_dict else 'skipped'}",
            flush=True,
        )

    summary = {
        "agent": "research",
        "episode_id": ep.episode_id,
        "strategy": strat.version,
        "gate_calls": gate_calls,
        "gate_errors": gate_errors,
        "lookup_count": len(lookups),
        "articles": [x["article_title"] for x in lookups],
        "mean_total_ms": round(sum(x["total_ms"] for x in lookups) / len(lookups), 1) if lookups else 0.0,
        "hygiene_checks_run": len(hygiene_checks),
        "hygiene_pass_rate": round(
            sum(1 for h in hygiene_checks if h.get("action") == "pass") / len(hygiene_checks), 3
        ) if hygiene_checks else None,
        "unfiltered_web": unfiltered_web,
        "obstructions_detected": obstructions_detected,
        "obstructions_dismissed": obstructions_dismissed,
        "paywall_backtracks": paywall_backtracks,
        "bot_challenge_backtracks": bot_challenge_backtracks,
        "google_ai_fallbacks": google_ai_fallbacks,
        "google_ai_routed": google_ai_routed,
        "late_popup_sweeps": late_sweeps,
        "late_popup_sweep_events": late_sweep_events,
        "preloaded_article": preloaded_fact["article_title"] if preloaded_fact else None,
        "low_signal_skips": low_signal_skips,
        "lookup_triggers": lookup_triggers,
        "source_mix": {
            src: sum(1 for x in lookups if x.get("source_used") == src)
            for src in sorted({str(x.get("source_used") or "") for x in lookups})
        },
        "lookups": lookups,
    }
    (run_dir / "research_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[ResearchAgent] Finished: {len(lookups)} lookups ({summary['articles']})", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--episode", required=True, choices=list(EPISODES.keys()))
    ap.add_argument("--strategy", required=True)
    ap.add_argument("--host", default="waffle")
    ap.add_argument("--unfiltered-web", action="store_true")
    args = ap.parse_args()
    run_research_agent(
        run_dir=pathlib.Path(args.run_dir),
        episode_id=args.episode,
        strategy_ref=args.strategy,
        host=args.host,
        unfiltered_web=bool(args.unfiltered_web),
    )


if __name__ == "__main__":
    main()
