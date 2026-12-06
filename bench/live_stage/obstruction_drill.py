"""
Live Unfiltered-Internet Obstruction & Backtracking Obstacle Course on Waffle.

Launches stock Chromium WITHOUT any CSS ad/banner blocker (`unfiltered_research=True`), drives
the top-right research pane across real-world notorious sites (NYT paywall, paid Substack posts,
WIRED metered wall, SPIEGEL/Le Monde/BBC EU cookie consent walls, unfiltered Wikipedia, and
live typed Google Search AI Overview queries), captures before/after screenshots, and logs every
result straight into `bench/live_stage/experiments.db` (`obstruction_drills`).

What the drill adds on top of the handler (lessons from the first live run, 2026-12-04):

  * One stop that throws never ends the course: it is recorded as `harness_error` and the next
    stop runs (round 1 died at stop 5 on a `Page.captureScreenshot` timeout during NYT's load).
  * Every trusted input event is audited independently of the handler (`AuditedCDP`): the page
    is asked, right before the press, whether it looks like a bot challenge. The per-stop record
    carries `inputs_on_challenge_pages`, which must stay 0.
  * Every screenshot the handler classified is saved as `<slug>_trace<N>.png`, and the full
    `ObstructionResult` (verdicts, clicked controls, DOM signals) goes into `drill_summary.json`.
  * The stage tiling is checked after launch; a research pane that is not the top-right quarter
    is relaunched, so every stop is judged at the pane size the broadcast really uses.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time
import urllib.parse
from typing import Any, Callable

from PIL import Image

from omarchy_pilot.decision_gates import GeminiDecisionGateClient
from omarchy_pilot.excalidraw_bridge import CDPClient
from omarchy_pilot.stage import OmarchyBroadcastStage
from omarchy_pilot.web_obstructions import MultiSourceNavigator, make_cdp_capture

from .experiment_db import export_json, record_obstruction_drill
from .llm_client import fetch_wikipedia_grounding
from .podcast_catalog import OBSTRUCTION_COURSE

# Independent of the handler's own DOM check on purpose: this is the judge, not the defendant.
_CHALLENGE_AUDIT_JS = r"""/*omarchy:drill_challenge_audit*/
(() => {
  const big = (el) => { const r = el.getBoundingClientRect(); return r.width >= 40 && r.height >= 20; };
  const sel = 'iframe[src*="recaptcha" i], iframe[src*="hcaptcha" i], iframe[src*="challenges.cloudflare.com" i], '
    + 'iframe[src*="captcha-delivery" i], iframe[src*="arkoselabs" i], iframe[title*="captcha" i], '
    + '.g-recaptcha, .h-captcha, .cf-turnstile, #px-captcha, #challenge-form';
  const widget = Array.from(document.querySelectorAll(sel)).some((el) => !el.closest('.grecaptcha-badge') && big(el));
  const sorry = /\/sorry\//.test(location.pathname) || /__cf_chl_|\/cdn-cgi\/challenge-platform/.test(location.href);
  const text = (document.body ? document.body.innerText : '').slice(0, 2500);
  const phrase = text.length < 2500 && /unusual traffic|verify (that )?you are (a )?human|not a robot/i.test(text);
  return { url: location.href, challenge: Boolean(widget || sorry || phrase) };
})()
"""

_PRESS_EVENTS = {"mousePressed", "keyDown", "rawKeyDown"}


class AuditedCDP(CDPClient):
    """`CDPClient` that keeps an independent log of every trusted input event it is asked to send."""

    def __init__(self, port: int):
        super().__init__(port=port)
        self.input_log: list[dict[str, Any]] = []

    def call_method(self, method: str, params: dict[str, Any] | None = None, timeout: float = 12.0) -> Any:
        if method.startswith("Input."):
            kind = str((params or {}).get("type") or "")
            if method == "Input.insertText" or kind in _PRESS_EVENTS:
                try:
                    state = self.eval_js(_CHALLENGE_AUDIT_JS, timeout=4.0) or {}
                except Exception as e:  # an unreadable page counts against us, never for us
                    state = {"url": "", "challenge": True, "audit_error": str(e)[:120]}
                self.input_log.append({"method": method, "type": kind, **state})
        return super().call_method(method, params, timeout=timeout)

    def take_log(self) -> list[dict[str, Any]]:
        log, self.input_log = self.input_log, []
        return log


def _robust_capture(cdp: CDPClient, *, attempts: int = 3) -> Callable[[], Image.Image]:
    """Pane screenshot that survives a navigation swapping the renderer under a pending capture."""
    inner = make_cdp_capture(cdp)

    def _capture() -> Image.Image:
        last: Exception | None = None
        for i in range(attempts):
            try:
                return inner()
            except Exception as e:
                last = e
                time.sleep(0.4 * (i + 1))
        raise RuntimeError(f"pane screenshot failed {attempts}x: {last!r}")

    return _capture


def _launch_stage_checked(stage: OmarchyBroadcastStage, *, relaunches: int = 2) -> dict[str, Any]:
    """Launch the 3-pane stage and insist on a top-right-quarter research pane."""
    box: tuple[int, int, int, int] = (0, 0, 0, 0)
    for attempt in range(relaunches + 1):
        stage.launch_stage(
            "https://www.youtube.com/watch?v=giT0ytynSqg",
            "https://en.wikipedia.org/wiki/Geoffrey_Hinton",
            start_seconds=330.0,
            playback_rate=1.0,
            unfiltered_research=True,
        )
        time.sleep(1.0)
        box = stage.refresh_pane_boxes().get("wikipedia", (0, 0, 0, 0))
        w, h = box[2] - box[0], box[3] - box[1]
        if 700 <= w <= 1100 and 400 <= h <= 700:
            return {"research_pane_box": list(box), "launch_attempts": attempt + 1, "layout_ok": True}
        print(f"[Drill] research pane is {w}x{h}, not the top-right quarter: relaunching", flush=True)
    return {"research_pane_box": list(box), "launch_attempts": relaunches + 1, "layout_ok": False}


def _obstruction_dict(obs: Any) -> dict[str, Any]:
    if obs is None:
        return {}
    d = obs.to_dict()
    for v in d.get("verdicts") or []:
        v.pop("model", None)
    return d


def run_obstruction_drill(
    *,
    out_dir: pathlib.Path,
    suite_name: str = "v6_unfiltered_course",
    host: str = "waffle",
    max_stops: int = 12,
    frame_clean_pages: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    gate = GeminiDecisionGateClient()
    stage = OmarchyBroadcastStage(host=host)
    results: list[dict[str, Any]] = []

    try:
        # Launch unfiltered Chromium in top-right pane (ZERO CSS blocker!)
        layout = _launch_stage_checked(stage)
        stage.pause_youtube()
        cdp = AuditedCDP(port=stage.wiki_port)
        raw_capture = _robust_capture(cdp)
        trace: dict[str, Any] = {"slug": "launch", "n": 0}

        def capture_pane() -> Image.Image:
            """Every image the handler classifies is kept, so each verdict can be checked by eye."""
            img = raw_capture()
            trace["n"] += 1
            img.save(out_dir / f"{trace['slug']}_trace{trace['n']:02d}.png")
            return img

        nav = MultiSourceNavigator(cdp, capture_pane, gate, wiki_resolver=fetch_wikipedia_grounding)

        stops = OBSTRUCTION_COURSE[:max_stops]
        for idx, stop in enumerate(stops, 1):
            site = str(stop["site_name"])
            expected = str(stop["expected_type"])
            url = str(stop.get("url") or "")
            if expected == "google_ai_overview" and "q=" in url:
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
                query = (qs.get("q") or [site])[0]
            else:
                query = str(stop.get("query") or stop.get("fallback_query") or site.split("—")[-1].split("(")[0].strip() or site)
            slug = f"{idx:02d}_{''.join(c if c.isalnum() else '_' for c in site.lower())[:28]}"
            trace.update(slug=slug, n=0)
            cdp.take_log()
            after_path = out_dir / f"{slug}_after.png"

            print(f"[Drill {idx}/{len(stops)}] {site} (expected={expected}) -> {url or query}", flush=True)
            t0 = time.perf_counter()

            try:
                if expected == "google_ai_overview":
                    res = nav.find_readable(query, prefer_google_ai=True)
                    raw_capture().save(after_path)
                    first_step = res.steps[0] if res.steps else None
                    ob = first_step.obstruction if first_step else None
                    detected_cls = ob.initial_class if ob else ("clean_readable" if res.success else "other")
                    rec = {
                        "site_name": site,
                        "url": url,
                        "final_url": res.url,
                        "expected_type": expected,
                        "detected_class": detected_cls,
                        "action_taken": res.source if res.success else (first_step.reason if first_step else "failed"),
                        "dismissed_ok": bool(ob and ob.dismissed_ok),
                        "backtracked_to": res.source if (res.success and not res.source.startswith("google_")) else "",
                        "resolution_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        "final_hygiene_pass": bool(res.success),
                        "has_ai_overview": res.has_ai_overview,
                        "bot_challenges_seen": res.bot_challenges_seen,
                        "screenshot_path": str(after_path),
                        "snippet_preview": (res.text or "")[:240],
                        "steps": [
                            {
                                "source": s.source, "url": s.url, "ok": s.ok, "reason": s.reason, "ms": s.ms,
                                "detail": {k: (v[:240] if isinstance(v, str) else v) for k, v in (s.detail or {}).items()},
                                "obstruction": _obstruction_dict(s.obstruction),
                            }
                            for s in res.steps
                        ],
                    }
                else:
                    # Navigate to real unfiltered URL first & snap BEFORE screenshot
                    nav._goto(url)
                    before_path = out_dir / f"{slug}_before.png"
                    raw_capture().save(before_path)

                    terms = [w for w in query.split() if len(w) >= 4]
                    framed: dict[str, Any] = {}
                    if frame_clean_pages:
                        obs, framed, final_ok = nav.read_current_page(terms)
                    else:  # round-1 baseline: judge the page where it loaded, two attempts
                        obs = nav.handler.dismiss_or_backtrack(nav.cdp, capture_pane, gate, max_attempts=2)
                        final_ok = obs.is_clean
                    detect_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    backtracked_to = ""
                    fallback_steps: list[dict[str, Any]] = []
                    # The research agent arrives with a question; without one, ask about the page's own headline
                    headline = str((obs.dom_signals or {}).get("headline") or "")
                    if not (stop.get("query") or stop.get("fallback_query")) and len(headline) >= 12:
                        query = headline

                    if obs.should_backtrack:
                        # Immediately backtrack to clean readable information via Wikipedia / Google / DDG!
                        fb = nav.find_readable(query, primary_url=None, prefer_google_ai=False)
                        backtracked_to = f"{fb.source}:{fb.title or query[:30]}" if fb.success else "backtrack_failed"
                        final_ok = fb.success
                        fallback_steps = [
                            {"source": s.source, "url": s.url, "ok": s.ok, "reason": s.reason, "ms": s.ms} for s in fb.steps
                        ]

                    raw_capture().save(after_path)
                    rec = {
                        "site_name": site,
                        "url": url,
                        "expected_type": expected,
                        "detected_class": obs.initial_class,
                        "final_class": obs.final_class,
                        "action_taken": obs.action,
                        "clicks_made": obs.clicks_made,
                        "dismissed_ok": obs.dismissed_ok,
                        "never_clicked": obs.never_clicked,
                        "backtracked_to": backtracked_to,
                        "detect_ms": detect_ms,
                        "obstruction_ms": obs.total_ms,
                        "resolution_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        "final_hygiene_pass": final_ok,
                        "before_screenshot": str(before_path),
                        "screenshot_path": str(after_path),
                        "framed": {k: (v[:200] if isinstance(v, str) else v) for k, v in framed.items()},
                        "fallback_steps": fallback_steps,
                        "obstruction": _obstruction_dict(obs),
                    }
            except Exception as e:  # one broken stop is a finding, not the end of the course
                rec = {
                    "site_name": site,
                    "url": url,
                    "expected_type": expected,
                    "detected_class": "harness_error",
                    "action_taken": f"harness_error: {type(e).__name__}: {e}"[:200],
                    "dismissed_ok": False,
                    "backtracked_to": "",
                    "resolution_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "final_hygiene_pass": False,
                    "screenshot_path": "",
                }
                try:
                    raw_capture().save(after_path)
                    rec["screenshot_path"] = str(after_path)
                except Exception:
                    pass

            inputs = cdp.take_log()
            rec["inputs_sent"] = len(inputs)
            rec["inputs_on_challenge_pages"] = sum(1 for i in inputs if i.get("challenge"))
            rec["input_urls"] = sorted({str(i.get("url", ""))[:120] for i in inputs})

            results.append(rec)
            record_obstruction_drill(
                drill_suite=suite_name,
                site_name=rec["site_name"],
                url=rec["url"],
                expected_type=rec["expected_type"],
                detected_class=rec["detected_class"],
                action_taken=rec["action_taken"],
                dismissed_ok=rec["dismissed_ok"],
                backtracked_to=rec["backtracked_to"],
                resolution_ms=rec["resolution_ms"],
                final_hygiene_pass=rec["final_hygiene_pass"],
                screenshot_path=rec["screenshot_path"],
            )
            print(
                f"  -> detected={rec['detected_class']} action={rec['action_taken']} "
                f"dismissed={rec['dismissed_ok']} backtrack='{rec['backtracked_to']}' "
                f"clean_end={rec['final_hygiene_pass']} inputs={rec['inputs_sent']} "
                f"challenge_inputs={rec['inputs_on_challenge_pages']} ({rec['resolution_ms']}ms)",
                flush=True,
            )

        export_json()
        summary = {
            "suite_name": suite_name,
            "host": host,
            "layout": layout,
            "total_stops": len(results),
            "clean_end_rate": round(sum(1 for r in results if r["final_hygiene_pass"]) / max(1, len(results)), 3),
            "mean_resolution_ms": round(sum(r["resolution_ms"] for r in results) / max(1, len(results)), 1),
            "inputs_on_challenge_pages": sum(int(r.get("inputs_on_challenge_pages") or 0) for r in results),
            "results": results,
        }
        (out_dir / "drill_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary
    finally:
        stage.close_tunnel()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/live_stage/unfiltered_drill_v6")
    ap.add_argument("--suite", default="v6_unfiltered_course")
    ap.add_argument("--host", default="waffle")
    ap.add_argument("--max-stops", type=int, default=14)
    ap.add_argument("--no-frame", action="store_true",
                    help="leave a clean page where it loaded (the round-1 baseline behaviour)")
    args = ap.parse_args()
    res = run_obstruction_drill(
        out_dir=pathlib.Path(args.out_dir),
        suite_name=args.suite,
        host=args.host,
        max_stops=args.max_stops,
        frame_clean_pages=not args.no_frame,
    )
    print(json.dumps({
        "suite": res["suite_name"], "total": res["total_stops"], "clean_end_rate": res["clean_end_rate"],
        "mean_ms": res["mean_resolution_ms"], "inputs_on_challenge_pages": res["inputs_on_challenge_pages"],
    }, indent=2))


if __name__ == "__main__":
    main()
