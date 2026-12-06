# Wikipedia Link-Surfing Computer-Use Benchmark (`bench/wiki_surf`)

A reproducible computer-use benchmark and automated self-improvement loop for `omarchy-pilot` that measures how **fast**, **confidently**, and **accurately** a **100% decision-model harness (0 LLM calls, 0 output tokens)** navigates Wikipedia link-by-link from a fixed start page (default: `United Nations`) to randomly sampled target topics on a live Omarchy desktop.

## Architecture (Zero LLMs During Surfing)

1. **Semantic Navigation & Backtrack Policy ([`policy.py`](policy.py))**
   - Backend: `gemini-decision-1` via persistent HTTP/1.1 keep-alive (`POST /v1beta/decisions`, strictly asserted `total_output_tokens == 0`).
   - One compact forward pass per hop asks three atomic questions (linted clean with `decision_lint.py`):
     - `arrived` (`noul`, explicit `true_description`/`false_description`): goal-arrival gate.
     - `progress` (`score`, 0..4 ordered rubric): measures proximity of the current article to the target; drives principled backtracking (`Alt+Left`) when a click regresses or hits a dead end.
     - `pick` (`choice` with mandatory `other` exit): selects the next outgoing link and returns full `probabilities` over all candidates for ranked backups without per-link score overhead.
   - Deterministic shortcuts run in code first (exact title match → `arrived`; direct outgoing target link → `click_link`; zone tie-breaking favors spacious above-the-fold `lead_body` links over dense `infobox` tables).

2. **Fast CDN Wikipedia Client & Random Topic Generator ([`wiki_client.py`](wiki_client.py))**
   - Uses direct `GET /wiki/<Title>` with `Accept-Encoding: gzip` + keep-alive (~25–40 ms via Wikipedia's Varnish CDN) vs MediaWiki PHP `action=parse` (~900–1,150 ms).
   - Zone-aware HTML parser tags links as `lead_body`, `body_upper`, `infobox`, or `body_lower`.
   - Seeded reproducible random topic pools:
     - `vital`: live Wikipedia Vital Articles Level 3 (~958 diverse, reachable encyclopedic topics).
     - `random`: live Wikipedia `generator=random` filtered to non-stub articles with >=12 backlinks.
     - `curated`: built-in 20-topic cross-domain fallback set.

3. **Pipelined Live Runner ([`runner.py`](runner.py)) & Self-Improvement Loop ([`improve.py`](improve.py))**
   - Pipelines Track 1 (`GET /wiki` + `gemini-decision-1`) in parallel with Track 2 (JPEG screenshot + warm Indra OCR pre-redaction + cloud `liquid/d1.3-ultra` CredentialGuard), then runs `~typesafe/jev-latest` `box` + virtual pointer click directly on the already-captured frame while async audit ships frames/VictoriaLogs off the critical path.
   - Replaces hardcoded post-click sleeps with local-socket Hyprland `wait_title` polling (~15–20 ms poll granularity).
   - Tracks full per-stage latency (`wiki_fetch_ms`, `decision_ms`, `screenshot_ms`, `ocr_ms`, `box_ms`, `click_ms`, `nav_wait_ms`, `total_hop_ms`), `p50`/`p95`, success rate, decision & box confidence, backtracks (`Alt+Left`), adjacent misclicks, scrolls/find-jumps, tokens (`output_tokens == 0`), and USD cost.
   - Automatically diagnoses the dominant bottleneck after each iteration, mutates `HarnessProfile` parameters, accepts/rejects against the hard judge (`<= 2.0 s/hop` without accuracy regression), validates generalization on unseen random topics, and emits `improvement_log.json`, `REPORT.md`, and interactive `report.html`.

## Usage

```bash
# Sample reproducible random target topics from Vital Articles Level 3
uv run python -m bench.wiki_surf.cli sample --pool vital --seed 20261203 --count 5

# Run a single profile on Waffle
uv run python -m bench.wiki_surf.cli run --host waffle --start "United Nations" --profile opt_v3_tuned --count 3 --seed 20261203

# Run the full baseline -> pipelined -> tuned -> adaptive self-improvement loop + unseen eval
uv run python -m bench.wiki_surf.cli improve --host waffle --start "United Nations" --pool vital --seed 20261203 --dev-count 3 --eval-count 3 --target-s 2.0
```
