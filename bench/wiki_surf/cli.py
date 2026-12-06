"""CLI for the Wikipedia link-surfing computer-use benchmark & self-improvement loop."""
from __future__ import annotations

import argparse
import json
import pathlib

from .improve import run_improvement_loop
from .runner import PROFILES, run_benchmark_suite
from .wiki_client import FastWikiClient


def main() -> None:
    p = argparse.ArgumentParser(
        prog="python -m bench.wiki_surf.cli",
        description="Decision-model-only Wikipedia link-surfing computer-use benchmark & <=2s self-improvement loop",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_samp = sub.add_parser("sample", help="Sample random target Wikipedia topics reproducibly")
    p_samp.add_argument("--count", type=int, default=5)
    p_samp.add_argument("--pool", choices=["vital", "random", "curated"], default="vital")
    p_samp.add_argument("--seed", type=int, default=20261203)
    p_samp.add_argument("--start", default="United Nations")

    p_run = sub.add_parser("run", help="Run a benchmark suite under one HarnessProfile")
    p_run.add_argument("--host", default="waffle")
    p_run.add_argument("--start", default="United Nations")
    p_run.add_argument("--profile", choices=sorted(PROFILES.keys()), default="opt_v3_tuned")
    p_run.add_argument("--topics", default="", help="Comma-separated explicit target topics (overrides random sampling)")
    p_run.add_argument("--count", type=int, default=3)
    p_run.add_argument("--pool", choices=["vital", "random", "curated"], default="vital")
    p_run.add_argument("--seed", type=int, default=20261203)
    p_run.add_argument("--max-hops", type=int, default=10)
    p_run.add_argument("--out", default="bench/wiki_surf/runs/manual")

    p_imp = sub.add_parser("improve", help="Run the iterative self-improvement loop toward <=2.0s/hop")
    p_imp.add_argument("--host", default="waffle")
    p_imp.add_argument("--start", default="United Nations")
    p_imp.add_argument("--pool", choices=["vital", "random", "curated"], default="vital")
    p_imp.add_argument("--seed", type=int, default=20261203)
    p_imp.add_argument("--dev-count", type=int, default=3)
    p_imp.add_argument("--eval-count", type=int, default=3)
    p_imp.add_argument("--dev-topics", default="")
    p_imp.add_argument("--eval-topics", default="")
    p_imp.add_argument("--profiles", default="baseline_v0,opt_v1_fast_nav,opt_v2_pipelined,opt_v3_tuned")
    p_imp.add_argument("--max-adaptive", type=int, default=2)
    p_imp.add_argument("--target-s", type=float, default=2.0)
    p_imp.add_argument("--max-hops", type=int, default=10)
    p_imp.add_argument("--prior", default="", help="Comma-separated paths to prior live summary_*.json files to continue from")
    p_imp.add_argument("--out", default="")

    args = p.parse_args()
    wiki = FastWikiClient(use_cdn_html=True)

    if args.cmd == "sample":
        topics = wiki.sample_random_topics(args.count, pool=args.pool, seed=args.seed, exclude={args.start})
        print(json.dumps({"start": args.start, "pool": args.pool, "seed": args.seed, "topics": topics}, indent=2))
        return

    if args.cmd == "run":
        if args.topics.strip():
            targets = [t.strip() for t in args.topics.split(",") if t.strip()]
        else:
            targets = wiki.sample_random_topics(args.count, pool=args.pool, seed=args.seed, exclude={args.start})
        summary = run_benchmark_suite(
            host=args.host,
            start_page=args.start,
            targets=targets,
            profile=PROFILES[args.profile],
            out_dir=pathlib.Path(args.out),
            max_hops=args.max_hops,
        )
        print(
            json.dumps(
                {
                    "profile": summary["profile"],
                    "mean_hop_ms": summary["mean_hop_ms"],
                    "p50_hop_ms": summary["p50_hop_ms"],
                    "p95_hop_ms": summary["p95_hop_ms"],
                    "success_rate": summary["success_rate"],
                    "meets_latency_target": summary["meets_latency_target"],
                    "dominant_bottleneck": summary["dominant_bottleneck"],
                    "total_output_tokens": summary["total_output_tokens"],
                },
                indent=2,
            )
        )
        return

    if args.cmd == "improve":
        dev_t = [t.strip() for t in args.dev_topics.split(",") if t.strip()] or None
        eval_t = [t.strip() for t in args.eval_topics.split(",") if t.strip()] or None
        profs = [x.strip() for x in args.profiles.split(",") if x.strip()]
        priors = [pathlib.Path(x.strip()) for x in args.prior.split(",") if x.strip()]
        out_dir = pathlib.Path(args.out) if args.out.strip() else None
        log = run_improvement_loop(
            host=args.host,
            start_page=args.start,
            pool=args.pool,
            seed=args.seed,
            n_dev_topics=args.dev_count,
            n_eval_topics=args.eval_count,
            explicit_dev_topics=dev_t,
            explicit_eval_topics=eval_t,
            profile_sequence=profs,
            max_adaptive_iters=args.max_adaptive,
            target_hop_s=args.target_s,
            max_hops=args.max_hops,
            out_dir=out_dir,
            prior_summaries=priors or None,
        )
        print(f"\nSaved report to: {log['out_dir']}/REPORT.md and {log['out_dir']}/report.html", flush=True)


if __name__ == "__main__":
    main()
