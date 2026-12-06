"""
Pure Decision-Model Navigation Policy for Wikipedia Link Surfing (Zero LLM Calls).

Uses Gemini Decision 1 (`gemini-decision-1`) via REST `/v1beta/decisions` with persistent
HTTP/1.1 keep-alive (0 output tokens, verified on every call):
  - `arrived` (noul): explicit true/false goal-arrival gate
  - `progress` (score 0..4): ordered rubric measuring how close the current article is to the target
    (drives principled backtracking when a click lands on a regression or dead end)
  - `pick` (choice with `other` exit): selects the best outgoing link and returns a full
    probability distribution across all candidates in ONE compact forward pass (~900-1400 tokens).

Deterministic checks run first in code:
  1. Exact canonical title match -> `arrived` (0 ms, 0 API calls).
  2. Direct outgoing link to the exact target article -> `click_link` (0 ms, 0 API calls).
  3. Zone tie-breaking and backtrack comparisons happen strictly in Python code.
"""
from __future__ import annotations

import http.client
import json
import os
import shutil
import subprocess
import threading
import time
from typing import Any

GEMINI_DECISIONS_HOST = "generativelanguage.googleapis.com"
GEMINI_DECISIONS_PATH = "/v1beta/decisions"
MODEL = "gemini-decision-1"

# Cutoffs (calibrated and tuned via bench/wiki_surf/improve.py)
ARRIVED_CUTOFF = 0.85
PICK_CUTOFF = 0.35
PROB_BACKUP_MIN = 0.08
BACKTRACK_PROGRESS_DROP = 0.75
BACKTRACK_OVERRIDE_PICK_CONF = 0.75
OTHER_BACKTRACK_MAX_PROB = 0.18

PROGRESS_RUBRIC: list[str] = [
    "Completely unrelated domain with no obvious bridge to the target topic.",
    "Broadly adjacent domain such as a major country, global organization, or broad discipline.",
    "Clear bridge topic in the same region, era, scientific branch, or cultural family as the target.",
    "Closely related article that is a direct parent, sibling, or primary context of the target.",
    "Directly about the target topic itself or an exact primary coverage of it.",
]

_TLS = threading.local()
_TRANSIENT_HTTP = frozenset({429, 502, 503, 504})


def resolve_gemini_decisions_key() -> str:
    """Resolve Gemini Decisions API key from env or 1Password vault-secret (never logged)."""
    for env_name in ("GEMINI_DECISIONS_API_KEY", "GEMINI_API_KEY"):
        v = os.environ.get(env_name, "").strip()
        if v:
            return v
    if shutil.which("vault-secret"):
        try:
            out = subprocess.check_output(
                ["vault-secret", "get", "AGENT-GEMINI-DECISIONS-APIKEY"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    raise RuntimeError(
        "Missing Gemini Decisions API key: set GEMINI_API_KEY / GEMINI_DECISIONS_API_KEY "
        "or configure vault-secret AGENT-GEMINI-DECISIONS-APIKEY."
    )


def _get_conn(timeout: int = 25) -> http.client.HTTPSConnection:
    conn = getattr(_TLS, "gemini_conn", None)
    if conn is None:
        conn = http.client.HTTPSConnection(GEMINI_DECISIONS_HOST, timeout=timeout)
        _TLS.gemini_conn = conn
    return conn


def _drop_conn() -> None:
    conn = getattr(_TLS, "gemini_conn", None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
        _TLS.gemini_conn = None


def build_questions(target_topic: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Build atomic decision-model questions (goal check, progress score, choice with `other` exit)."""
    criteria: dict[str, str] = {}
    for idx, c in enumerate(candidates):
        key = f"L{idx:02d}"
        anchor = c["anchor"]
        target = c["target"]
        if anchor.lower() == target.lower():
            criteria[key] = f"Wikipedia article '{target}'."
        else:
            criteria[key] = f"Link '{anchor}' to Wikipedia article '{target}'."

    criteria["other"] = (
        f"None of the listed links plausibly move closer to '{target_topic}'."
    )

    return {
        "arrived": {
            "type": "noul",
            "instructions": (
                f"Is this Wikipedia article directly about '{target_topic}'?"
            ),
            "criteria": {
                "true_description": (
                    f"The article title and lead paragraph are specifically about '{target_topic}', "
                    f"an exact synonym/redirect of '{target_topic}', or the primary Wikipedia article covering it."
                ),
                "false_description": (
                    f"The article is about a broader country, organization, person, category, or related "
                    f"bridge subject rather than specifically '{target_topic}'."
                ),
            },
        },
        "progress": {
            "type": "score",
            "instructions": (
                f"How close is the current Wikipedia article to the target topic '{target_topic}'?"
            ),
            "criteria": PROGRESS_RUBRIC,
        },
        "pick": {
            "type": "choice",
            "instructions": (
                f"Which single outgoing Wikipedia link on this page moves closest toward '{target_topic}'?"
            ),
            "criteria": criteria,
        },
    }


def call_gemini_decisions(
    input_text: str,
    questions: dict[str, Any],
    api_key: str,
    timeout: int = 25,
    max_retries: int = 2,
) -> tuple[dict[str, Any], float]:
    """Call Gemini Decision 1 REST endpoint with keep-alive + transient retry (0 output tokens)."""
    body_bytes = json.dumps({
        "model": MODEL,
        "input": input_text,
        "questions": questions,
    }).encode("utf-8")
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
        "Connection": "keep-alive",
    }

    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        conn = _get_conn(timeout=timeout)
        try:
            conn.request("POST", GEMINI_DECISIONS_PATH, body=body_bytes, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            ms = (time.perf_counter() - t0) * 1000.0
            if resp.status == 200:
                parsed = json.loads(raw.decode("utf-8"))
                out_tok = int(parsed.get("usage", {}).get("total_output_tokens", 0) or 0)
                if out_tok != 0:
                    raise RuntimeError(f"Decision-model invariant violated: output_tokens={out_tok} != 0")
                return parsed, ms
            err_txt = raw.decode("utf-8", errors="replace")
            if resp.status in _TRANSIENT_HTTP and attempt < max_retries:
                _drop_conn()
                time.sleep(0.15 * (attempt + 1))
                last_err = RuntimeError(f"Gemini Decisions HTTP {resp.status}: {err_txt}")
                continue
            raise RuntimeError(f"Gemini Decisions HTTP {resp.status}: {err_txt}")
        except (
            http.client.RemoteDisconnected,
            http.client.BadStatusLine,
            http.client.CannotSendRequest,
            http.client.ResponseNotReady,
            ConnectionResetError,
            BrokenPipeError,
            TimeoutError,
            OSError,
        ) as e:
            _drop_conn()
            last_err = e
            if attempt < max_retries:
                time.sleep(0.10 * (attempt + 1))
                continue
            raise RuntimeError(f"Gemini Decisions request failed: {e}") from e
    assert last_err is not None
    raise last_err


def _normalize_topic(s: str) -> str:
    return " ".join(s.replace("_", " ").strip().lower().split())


def rank_candidates_with_zone_bias(
    candidates: list[dict[str, Any]],
    probabilities: dict[str, float],
    *,
    lead_bonus: float = 0.04,
    infobox_penalty: float = 0.03,
) -> list[dict[str, Any]]:
    """
    Combine decision-model probabilities with small deterministic visual-zone adjustments in code:
    when two links have near-equal relevance, prefer spacious above-the-fold `lead_body` links
    over dense `infobox` or below-the-fold `body_lower` links.
    """
    ranked: list[dict[str, Any]] = []
    for idx, c in enumerate(candidates):
        key = f"L{idx:02d}"
        prob = float(probabilities.get(key, 0.0))
        zone = c.get("zone", "body_upper")
        adj = prob
        if zone in ("lead_visible", "lead_body"):
            adj += lead_bonus
        elif zone in ("infobox", "infobox_top"):
            adj = max(0.0, adj - infobox_penalty)
        elif zone in ("body_lower", "lead_below"):
            adj = max(0.0, adj - 0.02)
        ranked.append({
            "key": key,
            "index": idx,
            "anchor": c["anchor"],
            "target": c["target"],
            "zone": zone,
            "prob": round(prob, 4),
            "adjusted_score": round(adj, 4),
        })
    ranked.sort(key=lambda x: (x["adjusted_score"], x["prob"]), reverse=True)
    return ranked


def route_decision(
    *,
    page_title: str,
    target_topic: str,
    candidates: list[dict[str, Any]],
    raw: dict[str, Any],
    latency_ms: float,
    can_backtrack: bool = False,
    parent_progress: float | None = None,
    has_more_links: bool = False,
    arrived_cutoff: float = ARRIVED_CUTOFF,
    pick_cutoff: float = PICK_CUTOFF,
    prob_backup_min: float = PROB_BACKUP_MIN,
    expand_max_prob: float = 0.10,
    backtrack_progress_drop: float = BACKTRACK_PROGRESS_DROP,
    lead_bonus: float = 0.04,
    infobox_penalty: float = 0.03,
) -> dict[str, Any]:
    """Pure deterministic routing function over a raw `gemini-decision-1` response (unit-testable offline)."""
    answers = raw.get("answers", {})
    arrived_ans = answers["arrived"]
    p_arrived = float(arrived_ans["noul"])
    arrived_conf = float(arrived_ans.get("confidence", max(p_arrived, 1.0 - p_arrived)))

    prog_ans = answers["progress"]
    progress_score = float(prog_ans["score"])
    progress_conf = float(prog_ans.get("confidence", 0.0))

    pick_ans = answers["pick"]
    pick_choice = str(pick_ans["choice"])
    pick_conf = float(pick_ans.get("confidence", 0.0))
    probs = {k: float(v) for k, v in (pick_ans.get("probabilities") or {}).items()}
    p_other = float(probs.get("other", 0.0))

    ranked = rank_candidates_with_zone_bias(
        candidates, probs, lead_bonus=lead_bonus, infobox_penalty=infobox_penalty
    )
    top_link = ranked[0] if ranked else None
    max_link_prob = max((r["prob"] for r in ranked), default=0.0)

    # 1. Precondition/goal arrival gate first
    if p_arrived >= arrived_cutoff:
        action = "arrived"
        chosen = None
        reason = f"arrived noul p={p_arrived:.3f} >= {arrived_cutoff}"
    # 2. Regression / dead-end backtrack check
    elif (
        can_backtrack
        and parent_progress is not None
        and (progress_score <= parent_progress - backtrack_progress_drop)
        and (pick_choice == "other" or pick_conf < BACKTRACK_OVERRIDE_PICK_CONF)
    ):
        action = "backtrack"
        chosen = None
        reason = (
            f"progress regressed ({progress_score:.2f} vs parent {parent_progress:.2f}) "
            f"and pick={pick_choice}({pick_conf:.2f}) < {BACKTRACK_OVERRIDE_PICK_CONF}"
        )
    # 3. Confident choice (explicitly never auto-action `other`)
    elif pick_choice != "other" and pick_conf >= pick_cutoff:
        idx = int(pick_choice[1:])
        # If top zone-adjusted link is a clean lead_body link nearly tied with pick, prefer it
        if (
            top_link is not None
            and top_link["index"] != idx
            and top_link["zone"] in ("lead_visible", "lead_body")
            and candidates[idx].get("zone") in ("infobox", "infobox_top", "lead_below", "body_lower")
            and (probs.get(pick_choice, 0.0) - top_link["prob"]) <= lead_bonus
        ):
            chosen = candidates[top_link["index"]]
            reason = (
                f"zone-adjusted lead_body tie-break '{chosen['anchor']}' (p={top_link['prob']:.3f}) "
                f"over {candidates[idx].get('zone')} '{candidates[idx]['anchor']}' (p={probs.get(pick_choice, 0.0):.3f})"
            )
        else:
            chosen = candidates[idx]
            reason = f"choice={pick_choice} ('{chosen['anchor']}' -> '{chosen['target']}') conf={pick_conf:.3f}"
        action = "click_link"
    # 4. Soft probability backup when probability mass split across multiple good links
    elif pick_choice != "other" and top_link is not None and top_link["prob"] >= prob_backup_min:
        chosen = candidates[top_link["index"]]
        action = "click_link"
        reason = (
            f"split-mass pick={pick_choice}({pick_conf:.3f}); top ranked "
            f"'{chosen['anchor']}' -> '{chosen['target']}' (p={top_link['prob']:.3f})"
        )
    # 5. `other` chosen: if an above-fold candidate still carries meaningful probability mass
    # (>= expand_max_prob), prefer clicking that fast above-fold bridge over paying scroll/find-jump cost!
    elif (
        has_more_links
        and top_link is not None
        and top_link["prob"] >= expand_max_prob
        and top_link["zone"] in ("lead_visible", "lead_body", "infobox_top")
    ):
        chosen = candidates[top_link["index"]]
        action = "click_link"
        reason = (
            f"above-fold bridge fallback (p_other={p_other:.3f}): "
            f"'{chosen['anchor']}' -> '{chosen['target']}' (p={top_link['prob']:.3f}, zone={top_link['zone']})"
        )
    elif has_more_links:
        action = "expand_links"
        chosen = None
        reason = f"pick={pick_choice}(p_other={p_other:.3f}, max_link_p={max_link_prob:.3f}); expanding link pool"
    elif can_backtrack and max_link_prob < OTHER_BACKTRACK_MAX_PROB:
        action = "backtrack"
        chosen = None
        reason = f"dead_end: pick={pick_choice}(p_other={p_other:.3f}), max_link_p={max_link_prob:.3f} < {OTHER_BACKTRACK_MAX_PROB}"
    elif top_link is not None and top_link["prob"] >= 0.02:
        chosen = candidates[top_link["index"]]
        action = "click_link"
        reason = f"low-conf fallback '{chosen['anchor']}' -> '{chosen['target']}' (p={top_link['prob']:.3f})"
    else:
        action = "backtrack" if can_backtrack else "stuck"
        chosen = None
        reason = f"no viable link (pick={pick_choice}, p_other={p_other:.3f})"

    return {
        "action": action,
        "chosen": chosen,
        "reason": reason,
        "deterministic": False,
        "p_arrived": round(p_arrived, 4),
        "arrived_conf": round(arrived_conf, 4),
        "progress_score": round(progress_score, 3),
        "progress_conf": round(progress_conf, 4),
        "pick_choice": pick_choice,
        "pick_conf": round(pick_conf, 4),
        "p_other": round(p_other, 4),
        "ranked": ranked[:6],
        "latency_ms": round(latency_ms, 1),
        "model": raw.get("model", MODEL),
        "usage": raw.get("usage", {}),
        "raw": raw,
    }


def decide_hop(
    *,
    page_title: str,
    page_extract: str,
    target_topic: str,
    candidates: list[dict[str, Any]],
    api_key: str,
    can_backtrack: bool = False,
    parent_progress: float | None = None,
    has_more_links: bool = False,
    arrived_cutoff: float = ARRIVED_CUTOFF,
    pick_cutoff: float = PICK_CUTOFF,
    prob_backup_min: float = PROB_BACKUP_MIN,
    expand_max_prob: float = 0.10,
    backtrack_progress_drop: float = BACKTRACK_PROGRESS_DROP,
    lead_bonus: float = 0.04,
    infobox_penalty: float = 0.03,
    call_fn=call_gemini_decisions,
) -> dict[str, Any]:
    """Run deterministic checks first, then one compact `gemini-decision-1` pass."""
    norm_page = _normalize_topic(page_title)
    norm_target = _normalize_topic(target_topic)

    # Deterministic check 1: exact page arrival (0 ms, 0 API calls)
    if norm_page == norm_target:
        return {
            "action": "arrived",
            "chosen": None,
            "reason": f"exact title match '{page_title}' == '{target_topic}'",
            "deterministic": True,
            "p_arrived": 1.0,
            "arrived_conf": 1.0,
            "progress_score": 4.0,
            "progress_conf": 1.0,
            "pick_choice": "other",
            "pick_conf": 1.0,
            "p_other": 1.0,
            "ranked": [],
            "latency_ms": 0.0,
            "model": "deterministic",
            "usage": {"total_input_tokens": 0, "total_output_tokens": 0},
            "raw": None,
        }

    if not candidates:
        return {
            "action": "expand_links" if has_more_links else ("backtrack" if can_backtrack else "stuck"),
            "chosen": None,
            "reason": "no_unvisited_candidates",
            "deterministic": True,
            "p_arrived": 0.0,
            "arrived_conf": 1.0,
            "progress_score": 0.0,
            "progress_conf": 1.0,
            "pick_choice": "other",
            "pick_conf": 1.0,
            "p_other": 1.0,
            "ranked": [],
            "latency_ms": 0.0,
            "model": "deterministic",
            "usage": {"total_input_tokens": 0, "total_output_tokens": 0},
            "raw": None,
        }

    # Deterministic check 2: direct link to exact target article in candidate list!
    for idx, c in enumerate(candidates):
        if _normalize_topic(c["target"]) == norm_target or _normalize_topic(c["anchor"]) == norm_target:
            ranked_item = {
                "key": f"L{idx:02d}",
                "index": idx,
                "anchor": c["anchor"],
                "target": c["target"],
                "zone": c.get("zone", "lead_body"),
                "prob": 1.0,
                "adjusted_score": 1.0,
            }
            return {
                "action": "click_link",
                "chosen": c,
                "reason": f"direct target link match '{c['anchor']}' -> '{c['target']}'",
                "deterministic": True,
                "p_arrived": 0.0,
                "arrived_conf": 1.0,
                "progress_score": 3.5,
                "progress_conf": 1.0,
                "pick_choice": f"L{idx:02d}",
                "pick_conf": 1.0,
                "p_other": 0.0,
                "ranked": [ranked_item],
                "latency_ms": 0.0,
                "model": "deterministic",
                "usage": {"total_input_tokens": 0, "total_output_tokens": 0},
                "raw": None,
            }

    # Compact input text (send only what the questions need: title, short lead, target, candidate list)
    lines = [
        f"Current page: {page_title}",
        f"Lead: {page_extract[:420]}",
        f"Target topic: {target_topic}",
        "Outgoing links:",
    ]
    for idx, c in enumerate(candidates):
        if c["anchor"].lower() == c["target"].lower():
            lines.append(f"L{idx:02d}: {c['target']}")
        else:
            lines.append(f"L{idx:02d}: {c['anchor']} -> {c['target']}")
    input_text = "\n".join(lines)

    questions = build_questions(target_topic, candidates)
    raw, latency_ms = call_fn(input_text, questions, api_key)
    return route_decision(
        page_title=page_title,
        target_topic=target_topic,
        candidates=candidates,
        raw=raw,
        latency_ms=latency_ms,
        can_backtrack=can_backtrack,
        parent_progress=parent_progress,
        has_more_links=has_more_links,
        arrived_cutoff=arrived_cutoff,
        pick_cutoff=pick_cutoff,
        prob_backup_min=prob_backup_min,
        expand_max_prob=expand_max_prob,
        backtrack_progress_drop=backtrack_progress_drop,
        lead_bonus=lead_bonus,
        infobox_penalty=infobox_penalty,
    )
