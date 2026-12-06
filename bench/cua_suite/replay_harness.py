"""Simulate the nine cached live-stage episodes using a virtual clock.

Each demand is an observed transcript mention. Policies receive only prior transcript
windows. Fetch duration and warm-serve duration are simulation inputs in milliseconds.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from statistics import mean

from bench.live_stage.podcast_catalog import all_episodes
from bench.live_stage.transcript_clock import TRANSCRIPT_DIR, EpisodeSpec

EPISODE_SECONDS = 240
TICK_SECONDS = 5
# Select previously spoken proper names and technical acronyms; exclude common caption openers.
ENTITY = re.compile(r"\b(?:[A-Z]{2,}|[A-Z][a-z]{2,})(?:[- ][A-Z][a-z]{2,})*\b")
CAPTION_OPENERS = frozenset({
    "about", "actually", "because", "but", "does", "every", "from", "here", "how", "just",
    "like", "now", "okay", "right", "so", "some", "that", "the", "then", "there", "these",
    "they", "think", "this", "those", "was", "well", "what", "when", "where", "which",
    "who", "why", "with", "would", "yeah", "yes", "you",
})
Window = tuple[str, ...]
Policy = Callable[[Sequence[Window]], Iterable[str]]


def no_prefetch(history: Sequence[Window]) -> tuple[str, ...]:
    return ()


def recent_mentions(history: Sequence[Window]) -> tuple[str, ...]:
    """Prefetch recurring topics from the last six observed windows."""
    counts = Counter(entity for window in reversed(history[-6:]) for entity in window)
    return tuple(entity for entity, _ in counts.most_common(2))


STRATEGIES: dict[str, Policy] = {"baseline": no_prefetch, "recent_mentions": recent_mentions}


@dataclass(frozen=True)
class ReplayResult:
    episode_id: str
    split: str
    strategy: str
    duration_s: int
    ticks: int
    transcript_segments: int
    demand_count: int
    prefetches_started: int
    warm_hits: int
    prefetch_hit_rate: float
    mean_lookahead_s: float
    mean_latency_ms: float


def _load_windows(spec: EpisodeSpec, transcript_dir: Path) -> tuple[tuple[Window, ...], int]:
    path = transcript_dir / f"{spec.youtube_id}.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Cached transcript for {spec.episode_id} is required at {path}") from exc
    segments = payload["segments"]
    start, end = spec.start_s, spec.start_s + EPISODE_SECONDS
    if spec.end_s < end or not isinstance(segments, list):
        raise ValueError(f"{spec.episode_id} requires a {EPISODE_SECONDS}s transcript window")
    counts = 0
    buckets: list[list[str]] = [[] for _ in range(EPISODE_SECONDS // TICK_SECONDS)]
    last_start = float("-inf")
    for segment in segments:
        t = float(segment["start"])
        if not isfinite(t) or t < last_start:
            raise ValueError(f"Transcript timestamps must be finite and ordered in {path}")
        last_start = t
        line = str(segment["text"]).strip()
        if start <= t < end and line:
            counts += 1
            buckets[int((t - start) // TICK_SECONDS)].extend(
                phrase.casefold() for phrase in ENTITY.findall(line)
                if phrase.casefold() not in CAPTION_OPENERS
            )
    if not counts or last_start < end - TICK_SECONDS:
        raise ValueError(f"{path} lacks coverage for the replay window of {spec.episode_id}")
    return tuple(tuple(dict.fromkeys(bucket)) for bucket in buckets), counts


def _simulate(
    spec: EpisodeSpec, windows: tuple[Window, ...], segment_count: int, name: str, policy: Policy,
    *, fetch_ms: int, warm_ms: int, ttl_s: int,
) -> ReplayResult:
    history: list[Window] = []
    pending: dict[str, int] = {}
    lookaheads = []
    demand_count = prefetch_count = 0
    for tick, demand in enumerate(windows):
        now_ms = tick * TICK_SECONDS * 1000
        pending = {key: started for key, started in pending.items() if now_ms - started < ttl_s * 1000}
        for entity in demand:
            demand_count += 1
            started = pending.pop(entity, None)
            if started is not None and now_ms - started >= fetch_ms:
                lookaheads.append((now_ms - started) / 1000)
        history.append(demand)
        # Dispatch after scoring this window. A prediction can only satisfy a later demand.
        for entity in dict.fromkeys(policy(tuple(history))):
            if entity and entity not in pending:
                pending[entity] = now_ms
                prefetch_count += 1
    hits = len(lookaheads)
    return ReplayResult(
        spec.episode_id, spec.split, name, EPISODE_SECONDS, len(windows), segment_count, demand_count,
        prefetch_count, hits, hits / demand_count if demand_count else 0.0,
        mean(lookaheads) if hits else 0.0,
        (hits * warm_ms + (demand_count - hits) * fetch_ms) / demand_count if demand_count else 0.0,
    )


def replay_suite(
    transcript_dir: Path | str = TRANSCRIPT_DIR,
    *,
    strategies: Iterable[str] = ("baseline", "recent_mentions"),
    fetch_ms: int = 850,
    warm_ms: int = 12,
    ttl_s: int = 30,
) -> list[ReplayResult]:
    """Run each requested strategy against the same immutable corpus."""
    if not (0 <= warm_ms <= fetch_ms and ttl_s > 0):
        raise ValueError("Require 0 <= warm_ms <= fetch_ms and ttl_s > 0")
    selected = tuple((name, STRATEGIES[name]) for name in dict.fromkeys(strategies))
    results = []
    for spec in all_episodes().values():
        windows, count = _load_windows(spec, Path(transcript_dir))
        for name, policy in selected:
            results.append(_simulate(spec, windows, count, name, policy, fetch_ms=fetch_ms, warm_ms=warm_ms, ttl_s=ttl_s))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcript-dir", type=Path, default=TRANSCRIPT_DIR)
    parser.add_argument("--strategy", choices=STRATEGIES, action="append")
    args = parser.parse_args(argv)
    try:
        results = replay_suite(args.transcript_dir, strategies=args.strategy or STRATEGIES)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"Replay failed: {exc}\n")
    print(json.dumps([asdict(result) for result in results], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
