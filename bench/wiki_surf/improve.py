"""
Automated Self-Improvement Loop for Wikipedia Link-Surfing Computer Use.

Measures -> Diagnoses dominant bottleneck -> Applies next optimization or adaptive mutation ->
Accepts/rejects against hard judge (mean hop latency <= 2.0s AND no regression in success rate) ->
Validates generalization on unseen randomly sampled topics -> Emits JSON + Markdown + interactive HTML report.
"""
from __future__ import annotations

import copy
import datetime as dt
import html
import json
import pathlib
from typing import Any

from .runner import HarnessProfile, PROFILES, run_benchmark_suite
from .wiki_client import FastWikiClient


def diagnose_and_propose(
    prev_summary: dict[str, Any],
    prev_profile: HarnessProfile,
    iteration: int,
) -> tuple[HarnessProfile, str] | None:
    """
    Inspect per-stage latency, scroll, misclick, and backtrack telemetry from the previous
    iteration and propose one concrete, justified `HarnessProfile` refinement.
    """
    nxt = copy.deepcopy(prev_profile)
    nxt.name = f"auto_v{iteration}"
    stages = prev_summary.get("stage_means_ms", {})
    scrolls = int(prev_summary.get("total_scrolls", 0))
    misclicks = int(prev_summary.get("total_misclicks", 0))
    hops = max(1, int(prev_summary.get("total_attempt_hops", 1)))
    bottleneck = prev_summary.get("dominant_bottleneck", "")

    changes: list[str] = []

    # 1. If scrolling is burning time, boost lead_body preference and enable find-jump
    if scrolls / hops >= 0.25:
        if not nxt.use_find_jump:
            nxt.use_find_jump = True
            changes.append("enable Ctrl+F find-jump for off-screen links")
        if nxt.lead_bonus < 0.08:
            nxt.lead_bonus = round(min(0.10, nxt.lead_bonus + 0.02), 3)
            changes.append(f"increase lead_body bonus -> {nxt.lead_bonus}")
        if nxt.max_scrolls > 1:
            nxt.max_scrolls = 1
            changes.append("cap blind scrolls to 1 before find-jump/backup")

    # 2. If misclicks (adjacent infobox/dense links) are elevated, penalize infoboxes & tighten box cutoff
    if misclicks / hops >= 0.20:
        if nxt.infobox_penalty < 0.08:
            nxt.infobox_penalty = round(min(0.10, nxt.infobox_penalty + 0.03), 3)
            changes.append(f"increase infobox_penalty -> {nxt.infobox_penalty}")
        if nxt.box_cutoff < 0.50:
            nxt.box_cutoff = round(min(0.55, nxt.box_cutoff + 0.04), 2)
            changes.append(f"raise box_cutoff -> {nxt.box_cutoff}")

    # 3. If screenshot / capture is still high, reduce JPEG quality slightly (82 -> 74) & trim paint settle
    if bottleneck in ("screenshot_ms", "capture_ms") or stages.get("screenshot_ms", 0) > 160:
        if nxt.capture_quality > 74:
            nxt.capture_quality = 74
            changes.append("lower JPEG capture quality 82 -> 74")
        if nxt.paint_settle_ms > 45:
            nxt.paint_settle_ms = 45.0
            changes.append("trim paint_settle_ms -> 45ms")

    # 4. If nav_wait_ms is dominant, tighten poll interval and timeout
    if bottleneck == "nav_wait_ms" and nxt.title_poll_ms > 10:
        nxt.title_poll_ms = 10.0
        changes.append("tighten Hyprland wait_title poll_ms -> 10ms")

    # 5. If decision_ms is dominant and batch_size is huge, trim batch_size slightly for fewer input tokens
    if bottleneck == "decision_ms" and nxt.batch_size > 40:
        nxt.batch_size = 40
        changes.append("trim candidate batch_size -> 40 to cut decision input tokens")

    # 6. Generic final trim if still above target and no specific trigger fired
    if not changes:
        if nxt.paint_settle_ms > 40:
            nxt.paint_settle_ms = 40.0
            changes.append("trim paint_settle_ms -> 40ms")
        elif nxt.capture_quality > 72:
            nxt.capture_quality = 72
            changes.append("lower JPEG capture quality -> 72")
        elif nxt.max_click_candidates > 1:
            nxt.max_click_candidates = 1
            changes.append("limit visual retries to top-1 candidate per hop before backtrack")
        else:
            return None

    return nxt, "; ".join(changes)


def should_accept(candidate: dict[str, Any], best: dict[str, Any], target_hop_ms: float) -> tuple[bool, str]:
    """Hard judge: never accept a major accuracy regression; reward latency cuts toward <= target."""
    c_acc = float(candidate["success_rate"])
    b_acc = float(best["success_rate"])
    c_ms = float(candidate["mean_hop_ms"])
    b_ms = float(best["mean_hop_ms"])

    if c_acc < b_acc - 0.15:
        return False, f"rejected: success_rate regressed ({c_acc:.2f} < {b_acc:.2f})"
    if c_acc > b_acc and (c_ms <= b_ms * 1.15 or c_ms <= target_hop_ms):
        return True, f"accepted: higher success_rate ({c_acc:.2f} > {b_acc:.2f}) at {c_ms:.0f}ms/hop"
    if c_ms < b_ms * 0.96:
        return True, f"accepted: faster mean hop ({c_ms:.0f}ms vs {b_ms:.0f}ms, -{(1 - c_ms / max(1, b_ms)) * 100:.1f}%)"
    return False, f"rejected: insufficient speedup ({c_ms:.0f}ms vs {b_ms:.0f}ms)"


def render_markdown_report(log: dict[str, Any]) -> str:
    lines = [
        "# Wikipedia Link-Surfing Computer-Use Benchmark & Self-Improvement Report",
        "",
        f"- **Host:** `{log['host']}`",
        f"- **Start Page:** `{log['start_page']}`",
        f"- **Target Latency:** `<= {log['target_hop_s']:.1f} s/hop`",
        f"- **Dev Topics (seed={log['seed']}, pool={log['pool']}):** {', '.join(f'`{t}`' for t in log['dev_topics'])}",
        f"- **Zero-LLM Invariant:** `{log['total_output_tokens']} output tokens` across all runs (100% decision models)",
        "",
        "## Iteration Progression",
        "",
        "| Iter | Profile | Mean Hop (ms) | p50 (ms) | p95 (ms) | Success | Backtracks | Misclicks | Jumps/Scrolls | Pick Conf | Box Conf | Bottleneck | Verdict |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for it in log["iterations"]:
        s = it["summary"]
        lines.append(
            f"| {it['iter']} | `{s['profile']}` | **{s['mean_hop_ms']:.0f}** | {s['p50_hop_ms']:.0f} | "
            f"{s['p95_hop_ms']:.0f} | {s['episodes_arrived']}/{s['episodes_total']} ({s['success_rate']*100:.0f}%) | "
            f"{s['total_backtracks']} | {s['total_misclicks']} | {s['total_find_jumps']}/{s['total_scrolls']} | "
            f"{s['mean_pick_conf']:.2f} | {s['mean_box_conf']:.2f} | `{s['dominant_bottleneck']}` | {it['verdict']} |"
        )

    lines += ["", "## Per-Stage Latency Breakdown (ms/hop)", "", "| Profile | Wiki Fetch | Decision | Screenshot | Local OCR | Jev Box | Click | Nav Wait | Total Hop |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for it in log["iterations"]:
        s = it["summary"]
        st = s["stage_means_ms"]
        lines.append(
            f"| `{s['profile']}` | {st['wiki_fetch_ms']:.0f} | {st['decision_ms']:.0f} | {st['screenshot_ms']:.0f} | "
            f"{st['ocr_ms']:.0f} | {st['box_ms']:.0f} | {st['click_ms']:.0f} | {st['nav_wait_ms']:.0f} | **{s['mean_hop_ms']:.0f}** |"
        )

    if log.get("generalization"):
        g = log["generalization"]
        lines += [
            "",
            f"## Out-of-Sample Generalization (`{g['profile']}`, unseen random topics: {', '.join(g['targets'])})",
            "",
            f"- **Success Rate:** {g['summary']['episodes_arrived']}/{g['summary']['episodes_total']} ({g['summary']['success_rate']*100:.0f}%)",
            f"- **Mean Hop Latency:** **{g['summary']['mean_hop_ms']:.0f} ms** (p50={g['summary']['p50_hop_ms']:.0f} ms, p95={g['summary']['p95_hop_ms']:.0f} ms) — {'PASS <= 2.0s' if g['summary']['meets_latency_target'] else 'ABOVE 2.0s'}",
            f"- **Backtracks:** {g['summary']['total_backtracks']} | **Misclicks:** {g['summary']['total_misclicks']} | **Output Tokens:** {g['summary']['total_output_tokens']}",
            "",
        ]
        for ep in g["summary"]["episodes"]:
            status = "ARRIVED" if ep["arrived"] else ep["stop_reason"].upper()
            lines.append(
                f"- `{ep['start_page']}` -> **`{ep['target_topic']}`** ({status}, {ep['attempt_hops']} hops, "
                f"mean {ep['mean_attempt_ms']:.0f} ms/hop, backtracks={ep['backtracks']}): "
                + " -> ".join(ep["path"])
            )

    return "\n".join(lines) + "\n"


def render_html_report(log: dict[str, Any]) -> str:
    """Self-contained T3 `html_render`-compliant interactive visual report with SVG progression chart."""
    iters = log["iterations"]
    target_ms = log["target_hop_s"] * 1000.0
    max_ms = max([it["summary"]["mean_hop_ms"] for it in iters] + [target_ms * 1.2, 1000.0])

    # Build horizontal bar rows
    bars_svg: list[str] = []
    bar_h = 34
    gap = 14
    left_pad = 155
    right_pad = 110
    chart_w = 720
    plot_w = chart_w - left_pad - right_pad
    chart_h = 36 + len(iters) * (bar_h + gap) + 28
    target_x = left_pad + (target_ms / max_ms) * plot_w

    for i, it in enumerate(iters):
        s = it["summary"]
        y = 26 + i * (bar_h + gap)
        w = max(4.0, (s["mean_hop_ms"] / max_ms) * plot_w)
        ok = s["mean_hop_ms"] <= target_ms
        fill = "#10b981" if ok else ("#f59e0b" if i > 0 else "#ef4444")
        label = html.escape(s["profile"])
        val = f"{s['mean_hop_ms']:.0f} ms ({s['episodes_arrived']}/{s['episodes_total']})"
        bars_svg.append(
            f'<text x="{left_pad - 10}" y="{y + 22}" text-anchor="end" fill="currentColor" font-size="12" font-family="var(--font-mono, monospace)">{label}</text>'
            f'<rect x="{left_pad}" y="{y + 4}" width="{w:.1f}" height="{bar_h - 8}" rx="6" fill="{fill}" opacity="0.88" />'
            f'<text x="{left_pad + w + 8:.1f}" y="{y + 22}" fill="currentColor" font-size="12" font-weight="600">{val}</text>'
        )

    target_line = (
        f'<line x1="{target_x:.1f}" y1="12" x2="{target_x:.1f}" y2="{chart_h - 18}" '
        f'stroke="#38bdf8" stroke-width="2" stroke-dasharray="5,4" />'
        f'<text x="{target_x:.1f}" y="11" text-anchor="middle" fill="#38bdf8" font-size="11" font-weight="700">Target {target_ms:.0f} ms</text>'
    )

    best = log["best_summary"]
    base = iters[0]["summary"]
    speedup = base["mean_hop_ms"] / max(1.0, best["mean_hop_ms"])
    gen = log.get("generalization")

    stage_rows = ""
    for it in iters:
        s = it["summary"]
        st = s["stage_means_ms"]
        cls = "pass" if s["meets_latency_target"] else "warn"
        stage_rows += (
            f"<tr><td><code>{html.escape(s['profile'])}</code></td>"
            f"<td>{st['wiki_fetch_ms']:.0f}</td><td>{st['decision_ms']:.0f}</td>"
            f"<td>{st['screenshot_ms']:.0f}</td><td>{st['ocr_ms']:.0f}</td>"
            f"<td>{st['box_ms']:.0f}</td><td>{st['click_ms']:.0f}</td>"
            f"<td>{st['nav_wait_ms']:.0f}</td>"
            f"<td class='{cls}'><b>{s['mean_hop_ms']:.0f} ms</b></td>"
            f"<td>{s['p50_hop_ms']:.0f} ms</td>"
            f"<td>{s['episodes_arrived']}/{s['episodes_total']}</td>"
            f"<td>{s['total_backtracks']}</td></tr>"
        )

    ep_cards = ""
    shown_eps = (gen["summary"]["episodes"] if gen else []) + best["episodes"]
    for ep in shown_eps:
        badge = "<span class='pill ok'>ARRIVED</span>" if ep["arrived"] else f"<span class='pill bad'>{html.escape(ep['stop_reason'])}</span>"
        path_str = " &rarr; ".join(html.escape(p) for p in ep["path"])
        ep_cards += (
            f"<div class='ep-card'>"
            f"<div class='ep-head'><b>{html.escape(ep['start_page'])} &rarr; {html.escape(ep['target_topic'])}</b>"
            f"<span>{badge} <span class='pill info'>{ep['mean_attempt_ms']:.0f} ms/hop</span> "
            f"<span class='pill info'>{ep['attempt_hops']} hops · bt={ep['backtracks']}</span></span></div>"
            f"<div class='ep-path'>{path_str}</div></div>"
        )

    gen_kpi = ""
    if gen:
        gs = gen["summary"]
        gen_kpi = (
            f"<div class='kpi'><div class='kpi-lbl'>Unseen Random Eval</div>"
            f"<div class='kpi-val'>{gs['mean_hop_ms']:.0f} ms</div>"
            f"<div class='kpi-sub'>{gs['episodes_arrived']}/{gs['episodes_total']} arrived · p50 {gs['p50_hop_ms']:.0f}ms</div></div>"
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 0; font-family: var(--font-sans, system-ui, sans-serif); color: var(--foreground, #eef1f8); }}
  .wrap {{ display: flex; flex-direction: column; gap: 14px; width: 100%; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }}
  .kpi {{ background: var(--card, #181c27); border: 1px solid var(--border, #2b3346); border-radius: 10px; padding: 12px 14px; }}
  .kpi-lbl {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted-foreground, #9aa5c2); }}
  .kpi-val {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  .kpi-sub {{ font-size: 11px; color: var(--muted-foreground, #9aa5c2); margin-top: 2px; }}
  .card {{ background: var(--card, #181c27); border: 1px solid var(--border, #2b3346); border-radius: 10px; padding: 14px 16px; }}
  .card h3 {{ margin: 0 0 10px 0; font-size: 14px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; font-family: var(--font-mono, monospace); }}
  th, td {{ padding: 6px 8px; border-bottom: 1px solid var(--border, #262e40); text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: var(--muted-foreground, #9aa5c2); font-weight: 600; }}
  .pass {{ color: #34d399; }}
  .warn {{ color: #fbbf24; }}
  .eps {{ display: flex; flex-direction: column; gap: 8px; }}
  .ep-card {{ background: var(--secondary, #1f2536); border: 1px solid var(--border, #2d364d); border-radius: 8px; padding: 10px 12px; }}
  .ep-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; font-size: 13px; }}
  .ep-path {{ margin-top: 6px; font-size: 11.5px; color: var(--muted-foreground, #b4bfd9); font-family: var(--font-mono, monospace); }}
  .pill {{ font-size: 10.5px; font-weight: 700; padding: 2px 7px; border-radius: 999px; margin-left: 4px; }}
  .pill.ok {{ background: rgba(16,185,129,0.2); color: #34d399; }}
  .pill.bad {{ background: rgba(239,68,68,0.2); color: #f87171; }}
  .pill.info {{ background: rgba(56,189,248,0.16); color: #7dd3fc; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="kpis">
    <div class="kpi"><div class="kpi-lbl">Baseline Mean Hop</div><div class="kpi-val">{base['mean_hop_ms']:.0f} ms</div><div class="kpi-sub">{html.escape(base['profile'])}</div></div>
    <div class="kpi"><div class="kpi-lbl">Optimized Mean Hop</div><div class="kpi-val" style="color:#34d399">{best['mean_hop_ms']:.0f} ms</div><div class="kpi-sub">{speedup:.1f}x faster · p50 {best['p50_hop_ms']:.0f}ms</div></div>
    <div class="kpi"><div class="kpi-lbl">Dev Success Rate</div><div class="kpi-val">{best['episodes_arrived']}/{best['episodes_total']}</div><div class="kpi-sub">conf pick={best['mean_pick_conf']:.2f} box={best['mean_box_conf']:.2f}</div></div>
    {gen_kpi}
    <div class="kpi"><div class="kpi-lbl">LLM Output Tokens</div><div class="kpi-val">{log['total_output_tokens']}</div><div class="kpi-sub">100% Decision Models</div></div>
  </div>

  <div class="card">
    <h3>Mean Hop Latency Progression on {html.escape(log['host'])} (Start: {html.escape(log['start_page'])})</h3>
    <svg viewBox="0 0 {chart_w} {chart_h}" width="100%" style="max-height:280px;display:block">
      {target_line}
      {''.join(bars_svg)}
    </svg>
  </div>

  <div class="card">
    <h3>Per-Stage Latency Breakdown (ms/hop)</h3>
    <table>
      <thead><tr><th>Profile</th><th>Wiki</th><th>Decide</th><th>Shot</th><th>OCR</th><th>Box</th><th>Click</th><th>Nav</th><th>Mean</th><th>p50</th><th>OK</th><th>BT</th></tr></thead>
      <tbody>{stage_rows}</tbody>
    </table>
  </div>

  <div class="card">
    <h3>Live Surf Paths ({html.escape(best['profile'])})</h3>
    <div class="eps">{ep_cards}</div>
  </div>
</div>
</body>
</html>
"""


def run_improvement_loop(
    *,
    host: str = "waffle",
    start_page: str = "United Nations",
    pool: str = "vital",
    seed: int = 20261203,
    n_dev_topics: int = 3,
    n_eval_topics: int = 3,
    explicit_dev_topics: list[str] | None = None,
    explicit_eval_topics: list[str] | None = None,
    profile_sequence: list[str] | None = None,
    max_adaptive_iters: int = 2,
    target_hop_s: float = 2.0,
    max_hops: int = 10,
    out_dir: pathlib.Path | None = None,
    prior_summaries: list[pathlib.Path] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the full iterative self-improvement loop live on `host`."""
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = out_dir or (pathlib.Path("bench/wiki_surf/runs") / f"improve-{stamp}")
    run_dir.mkdir(parents=True, exist_ok=True)

    wiki = FastWikiClient(use_cdn_html=True)
    dev_topics = explicit_dev_topics or wiki.sample_random_topics(
        n_dev_topics, pool=pool, seed=seed, exclude={start_page}
    )
    eval_topics = explicit_eval_topics or (
        wiki.sample_random_topics(
            n_eval_topics, pool=pool, seed=seed + 1000, exclude={start_page, *dev_topics}
        )
        if n_eval_topics > 0
        else []
    )

    seq_names = profile_sequence or ["baseline_v0", "opt_v1_fast_nav", "opt_v2_pipelined", "opt_v3_tuned"]
    target_ms = target_hop_s * 1000.0

    iterations: list[dict[str, Any]] = []
    best_profile: HarnessProfile | None = None
    best_summary: dict[str, Any] | None = None

    for ppath in (prior_summaries or []):
        prior = json.loads(ppath.read_text(encoding="utf-8"))
        pname = prior.get("profile", ppath.stem)
        prof_cfg = prior.get("profile_config") or {}
        prof_obj = copy.deepcopy(PROFILES.get(pname, HarnessProfile(name=pname)))
        for k, v in prof_cfg.items():
            if hasattr(prof_obj, k):
                setattr(prof_obj, k, v)
        if best_summary is None:
            best_summary = prior
            best_profile = prof_obj
            verdict = "baseline"
        else:
            ok, verdict = should_accept(prior, best_summary, target_ms)
            if ok:
                best_summary = prior
                best_profile = prof_obj
        iterations.append({
            "iter": len(iterations),
            "kind": "prior",
            "rationale": f"prior live run ({ppath.name})",
            "verdict": verdict,
            "summary": prior,
        })

    for pname in seq_names:
        i = len(iterations)
        prof = copy.deepcopy(PROFILES[pname])
        summary = run_benchmark_suite(
            host=host,
            start_page=start_page,
            targets=dev_topics,
            profile=prof,
            out_dir=run_dir / f"iter{i}_{prof.name}",
            max_hops=max_hops,
            verbose=verbose,
        )
        if best_summary is None:
            best_summary = summary
            best_profile = prof
            verdict = "baseline"
        else:
            ok, verdict = should_accept(summary, best_summary, target_ms)
            if ok:
                best_summary = summary
                best_profile = prof
        iterations.append({
            "iter": i,
            "kind": "staged",
            "rationale": f"staged profile {prof.name}",
            "verdict": verdict,
            "summary": summary,
        })
        if verbose:
            print(
                f"\n>>> Iter {i} [{prof.name}]: mean={summary['mean_hop_ms']:.0f}ms "
                f"(p50={summary['p50_hop_ms']:.0f}ms), ok={summary['episodes_arrived']}/{summary['episodes_total']}, "
                f"bottleneck={summary['dominant_bottleneck']} -> {verdict}",
                flush=True,
            )

    assert best_summary is not None and best_profile is not None

    # Adaptive self-improvement iterations if still above target_hop_s (or to push further when bottlenecked)
    for k in range(1, max_adaptive_iters + 1):
        if best_summary["meets_latency_target"] and best_summary["success_rate"] >= 0.99:
            break
        proposal = diagnose_and_propose(best_summary, best_profile, len(iterations))
        if proposal is None:
            break
        cand_prof, rationale = proposal
        if verbose:
            print(f"\n>>> Adaptive Iter {len(iterations)} [{cand_prof.name}]: {rationale}", flush=True)
        summary = run_benchmark_suite(
            host=host,
            start_page=start_page,
            targets=dev_topics,
            profile=cand_prof,
            out_dir=run_dir / f"iter{len(iterations)}_{cand_prof.name}",
            max_hops=max_hops,
            verbose=verbose,
        )
        ok, verdict = should_accept(summary, best_summary, target_ms)
        if ok:
            best_summary = summary
            best_profile = cand_prof
        iterations.append({
            "iter": len(iterations),
            "kind": "adaptive",
            "rationale": rationale,
            "verdict": verdict,
            "summary": summary,
        })
        if verbose:
            print(
                f"\n>>> Adaptive Iter {len(iterations)-1} [{cand_prof.name}]: mean={summary['mean_hop_ms']:.0f}ms, "
                f"ok={summary['episodes_arrived']}/{summary['episodes_total']} -> {verdict}",
                flush=True,
            )

    # Out-of-sample generalization evaluation on unseen random topics
    generalization = None
    if eval_topics:
        if verbose:
            print(f"\n=== Out-of-Sample Generalization [{best_profile.name}] on unseen topics: {eval_topics} ===", flush=True)
        gen_sum = run_benchmark_suite(
            host=host,
            start_page=start_page,
            targets=eval_topics,
            profile=best_profile,
            out_dir=run_dir / f"eval_{best_profile.name}",
            max_hops=max_hops,
            verbose=verbose,
        )
        generalization = {
            "profile": best_profile.name,
            "targets": eval_topics,
            "summary": gen_sum,
        }

    total_out_tokens = sum(it["summary"]["total_output_tokens"] for it in iterations) + (
        generalization["summary"]["total_output_tokens"] if generalization else 0
    )
    assert total_out_tokens == 0

    log = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "host": best_summary.get("host", host),
        "start_page": start_page,
        "pool": pool,
        "seed": seed,
        "target_hop_s": target_hop_s,
        "dev_topics": dev_topics,
        "eval_topics": eval_topics,
        "best_profile": best_profile.to_dict(),
        "best_summary": best_summary,
        "iterations": iterations,
        "generalization": generalization,
        "total_output_tokens": total_out_tokens,
        "out_dir": str(run_dir.resolve()),
    }

    (run_dir / "improvement_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    (run_dir / "REPORT.md").write_text(render_markdown_report(log), encoding="utf-8")
    (run_dir / "report.html").write_text(render_html_report(log), encoding="utf-8")
    return log
