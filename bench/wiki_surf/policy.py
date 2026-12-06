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
import re
import shutil
import subprocess
import threading
import time
import unicodedata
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


_ZONE_RANK: dict[str, int] = {
    "lead_visible": 0,
    "lead_body": 0,
    "lead_below": 1,
    "infobox_top": 2,
    "body_upper": 3,
    "infobox": 4,
    "body_lower": 5,
}

_TOPIC_STOPWORDS = frozenset({
    "a", "an", "and", "as", "at", "by", "de", "for", "from", "in", "into",
    "is", "la", "le", "of", "on", "or", "the", "to", "with",
})

_GENERIC_TOPIC_WORDS = frozenset({
    "american", "art", "british", "century", "city", "country", "early",
    "english", "european", "first", "french", "general", "german", "great",
    "group", "history", "human", "international", "italian", "japanese",
    "large", "late", "law", "life", "list", "major", "modern", "music",
    "national", "natural", "new", "north", "old", "order", "part", "people",
    "period", "place", "public", "science", "second", "small", "social",
    "south", "special", "state", "states", "study", "style", "system",
    "theory", "time", "type", "united", "war", "west", "western", "work", "world",
})

_DASH_TRANSLATE = str.maketrans({
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u00a0": " ",
})

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_topic(s: str) -> str:
    """Canonical Unicode/punctuation/whitespace fold for Wikipedia titles and anchors."""
    folded = unicodedata.normalize("NFKD", str(s or "")).translate(_DASH_TRANSLATE)
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return " ".join(folded.replace("_", " ").strip().casefold().split())


def _normalize_topic(s: str) -> str:
    return normalize_topic(s)


def _topic_tokens(s: str) -> list[str]:
    norm = normalize_topic(s)
    return [tok for tok in _TOKEN_RE.findall(norm) if len(tok) >= 2 and tok not in _TOPIC_STOPWORDS]


def lexical_target_affinity(cand: dict[str, Any], target_topic: str) -> float:
    """
    Lightweight lexical affinity between a candidate link and `target_topic`.
    Used strictly to hoist deep-body candidate links into Batch 0 so `gemini-decision-1`
    evaluates them instead of truncating them behind infobox noise — never overrides the
    decision model except on exact canonical match (score >= 10.0).
    """
    norm_t = normalize_topic(target_topic)
    if not norm_t:
        return 0.0
    norm_c_target = normalize_topic(str(cand.get("target") or ""))
    norm_c_anchor = normalize_topic(str(cand.get("anchor") or ""))
    if norm_c_target == norm_t or norm_c_anchor == norm_t:
        return 10.0

    best = 0.0
    # Phrase containment (e.g. "crispr" inside "crispr-cas" / "crispr gene editing")
    if len(norm_t) >= 3:
        phrase_re = re.compile(rf"(?<![a-z0-9]){re.escape(norm_t)}(?![a-z0-9])")
        if phrase_re.search(norm_c_target) or phrase_re.search(norm_c_anchor):
            prefix_bonus = 0.8 if (norm_c_target.startswith(norm_t) or norm_c_anchor.startswith(norm_t)) else 0.0
            best = max(best, 4.2 + prefix_bonus)

    t_tokens = _topic_tokens(target_topic)
    if not t_tokens:
        return best
    c_tokens = set(_topic_tokens(norm_c_target)) | set(_topic_tokens(norm_c_anchor))
    if not c_tokens:
        return best

    overlap = 0.0
    for tok in t_tokens:
        if tok in c_tokens:
            if tok.isdigit() or len(tok) <= 3 or tok in _GENERIC_TOPIC_WORDS:
                overlap += 0.45
            else:
                overlap += 1.2 + 0.08 * min(len(tok), 10)
    return max(best, round(overlap, 3))


def _stratified_sample(items: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    if count <= 0 or not items:
        return []
    if len(items) <= count:
        return list(items)
    step = len(items) / float(count)
    out: list[dict[str, Any]] = []
    seen_idx: set[int] = set()
    for i in range(count):
        idx = min(len(items) - 1, int(i * step))
        if idx not in seen_idx:
            seen_idx.add(idx)
            out.append(items[idx])
    return out


def plan_candidate_batches(
    all_candidates: list[dict[str, Any]],
    target_topic: str,
    *,
    batch_size: int = 64,
    max_batches: int = 3,
    zone_prioritize: bool = True,
    max_infobox_in_batch0: int = 10,
    max_lexical_hoist: int = 10,
    deep_stratified_in_batch0: int = 12,
) -> list[list[dict[str, Any]]]:
    """
    Build strictly disjoint candidate batches from the FULL page link list:
      1. Exact canonical target matches anywhere on the page are hoisted to Batch 0 index 0
         (enabling 0 ms deterministic direct-target clicks even on 1,500-link hub articles).
      2. Strong lexical-affinity bridges (e.g. `CRISPR-Cas`, `Theory of relativity`, `Apollo program`)
         are hoisted into Batch 0 so deep-section links are never truncated.
      3. Batch 0 prioritizes lead paragraphs, caps infobox density so large infoboxes never
         crowd out body prose, and reserves a stratified slice of deep body links for cross-domain jumps.
      4. Expansion batches (1..max_batches-1) contain ONLY unseen candidates (zero duplicate re-scoring).
    """
    if not all_candidates:
        return [[]]

    # Deduplicate by canonical normalized target keeping highest-priority visual zone
    best_by_target: dict[str, tuple[int, int, dict[str, Any]]] = {}
    for orig_idx, c in enumerate(all_candidates):
        key = normalize_topic(str(c.get("target") or ""))
        if not key:
            continue
        z_rank = _ZONE_RANK.get(str(c.get("zone") or "body_upper"), 3)
        prev = best_by_target.get(key)
        if prev is None or (zone_prioritize and z_rank < prev[0]):
            best_by_target[key] = (z_rank, orig_idx, c)

    unique_rows = list(best_by_target.values())
    if zone_prioritize:
        unique_rows.sort(key=lambda r: (r[0], r[1]))
    else:
        unique_rows.sort(key=lambda r: r[1])
    deduped = [r[2] for r in unique_rows]

    if not zone_prioritize:
        # Still hoist exact direct target match to index 0 for 0ms deterministic hit
        norm_t = normalize_topic(target_topic)
        direct = [
            c for c in deduped
            if normalize_topic(str(c.get("target") or "")) == norm_t
            or normalize_topic(str(c.get("anchor") or "")) == norm_t
        ]
        rest = [c for c in deduped if c not in direct]
        ordered = direct + rest
        batches = [
            ordered[i * batch_size : (i + 1) * batch_size]
            for i in range(max(1, max_batches))
        ]
        return [b for b in batches if b] or [[]]

    # Score lexical affinity across the entire article
    scored = [(lexical_target_affinity(c, target_topic), _ZONE_RANK.get(str(c.get("zone") or "body_upper"), 3), i, c) for i, c in enumerate(deduped)]

    used_keys: set[str] = set()
    batch0: list[dict[str, Any]] = []

    def _add_to_b0(cand: dict[str, Any]) -> bool:
        if len(batch0) >= batch_size:
            return False
        k = normalize_topic(str(cand.get("target") or ""))
        if k in used_keys:
            return False
        used_keys.add(k)
        batch0.append(cand)
        return True

    # 1. Exact canonical matches anywhere on the page
    for aff, _zr, _i, c in scored:
        if aff >= 10.0:
            _add_to_b0(c)

    # 2. Top lexical-affinity bridge matches anywhere on the page
    lex_hits = [row for row in scored if 1.0 <= row[0] < 10.0]
    lex_hits.sort(key=lambda r: (-r[0], r[1], r[2]))
    for _aff, _zr, _i, c in lex_hits[:max_lexical_hoist]:
        _add_to_b0(c)

    # Partition remaining links by zone
    rem_lead: list[dict[str, Any]] = []
    rem_infobox: list[dict[str, Any]] = []
    rem_upper: list[dict[str, Any]] = []
    rem_lower: list[dict[str, Any]] = []
    for c in deduped:
        k = normalize_topic(str(c.get("target") or ""))
        if k in used_keys:
            continue
        z = str(c.get("zone") or "body_upper")
        if z in ("lead_visible", "lead_body", "lead_below"):
            rem_lead.append(c)
        elif z in ("infobox_top", "infobox"):
            rem_infobox.append(c)
        elif z == "body_upper":
            rem_upper.append(c)
        else:
            rem_lower.append(c)

    deep_reserve = min(deep_stratified_in_batch0, len(rem_lower), max(0, batch_size - len(batch0)) // 3)
    primary_cap = max(len(batch0), batch_size - deep_reserve)

    # 3. Lead paragraphs first
    for c in rem_lead:
        if len(batch0) >= primary_cap:
            break
        _add_to_b0(c)

    # 4. Capped infobox links (avoid 40-link infoboxes starving body prose)
    info_added = 0
    for c in rem_infobox:
        if len(batch0) >= primary_cap or info_added >= max_infobox_in_batch0:
            break
        if _add_to_b0(c):
            info_added += 1

    # 5. Upper body prose
    for c in rem_upper:
        if len(batch0) >= primary_cap:
            break
        _add_to_b0(c)

    # 6. Stratified sample across deep body_lower so cross-domain bridges in sections 3+ are seen on call 1
    if deep_reserve > 0 and len(batch0) < batch_size:
        for c in _stratified_sample(rem_lower, min(deep_reserve, batch_size - len(batch0))):
            _add_to_b0(c)

    # 7. Backfill any remaining Batch 0 slots
    for pool in (rem_lead, rem_upper, rem_lower, rem_infobox):
        for c in pool:
            if len(batch0) >= batch_size:
                break
            _add_to_b0(c)

    batches: list[list[dict[str, Any]]] = [batch0]
    if max_batches <= 1:
        return batches

    # Strictly disjoint expansion batches from remaining candidates
    remaining: list[dict[str, Any]] = []
    for pool in (rem_lead, rem_upper, rem_lower, rem_infobox):
        for c in pool:
            k = normalize_topic(str(c.get("target") or ""))
            if k not in used_keys:
                used_keys.add(k)
                remaining.append(c)

    extra_budget = max_batches - 1
    pos = 0
    for bi in range(extra_budget):
        rem = remaining[pos:]
        if not rem:
            break
        if bi == extra_budget - 1 and len(rem) > batch_size:
            half = batch_size // 2
            head_b = rem[:half]
            tail = rem[half:]
            batches.append(head_b + _stratified_sample(tail, batch_size - half))
        else:
            batches.append(rem[:batch_size])
        pos += batch_size

    return batches


def plan_backtrack_steps(
    path_stack: list[tuple[str, float]],
    tried_from: dict[str, set[str]],
    *,
    current_progress: float = 0.0,
    max_steps: int = 3,
    stagnant_window: int = 3,
    stagnant_threshold: float = 0.65,
) -> tuple[int, str, str]:
    """
    Decide how many steps (1..max_steps) to unwind on a dead end:
      1. Stagnant branch unwind: if the last `stagnant_window` nodes ALL scored below
         `stagnant_threshold`, unwind back to the deepest ancestor >= threshold (or root).
      2. Weak/exhausted parent skip: if parent scored below `stagnant_threshold` AND has
         multiple failed branches (or parent dropped >= 0.25 from grandparent), skip 2 steps.
      3. Otherwise backtrack 1 step.
    Returns `(steps_back, reason, target_ancestor_title)`.
    """
    if len(path_stack) <= 1:
        return 0, "", ""

    effective = list(path_stack[:-1]) + [(path_stack[-1][0], float(current_progress))]
    cap = max(1, min(int(max_steps), len(effective) - 1))

    if len(effective) >= stagnant_window:
        tail = effective[-stagnant_window:]
        if all(float(sc) < stagnant_threshold for _, sc in tail):
            target_idx = 0
            for idx in range(len(effective) - 2, max(-1, len(effective) - 1 - cap) - 1, -1):
                if float(effective[idx][1]) >= stagnant_threshold:
                    target_idx = idx
                    break
            else:
                target_idx = max(0, len(effective) - 1 - cap)
            steps = max(1, min(cap, (len(effective) - 1) - target_idx))
            return steps, f"stagnant branch ({steps} hops < {stagnant_threshold})", effective[target_idx][0]

    if len(effective) >= 3 and cap >= 2:
        parent_title, parent_prog = effective[-2]
        grand_prog = effective[-3][1]
        tried_n = len(tried_from.get(parent_title.strip().lower(), ()))
        if float(parent_prog) < stagnant_threshold and (tried_n >= 2 or float(grand_prog) >= float(parent_prog) + 0.25):
            best_idx = len(effective) - 3
            best_prog = float(grand_prog)
            min_idx = max(0, len(effective) - 1 - cap)
            for idx in range(len(effective) - 3, min_idx - 1, -1):
                if float(effective[idx][1]) > best_prog + 0.15:
                    best_prog = float(effective[idx][1])
                    best_idx = idx
            steps = max(2, min(cap, (len(effective) - 1) - best_idx))
            return steps, f"skipping weak/exhausted parent '{parent_title}' ({steps} steps)", effective[best_idx][0]

    return 1, "single step back", effective[-2][0]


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
        row = {
            "key": key,
            "index": idx,
            "anchor": c["anchor"],
            "target": c["target"],
            "zone": zone,
            "prob": round(prob, 4),
            "adjusted_score": round(adj, 4),
        }
        if "pathname" in c:
            row["pathname"] = c["pathname"]
        ranked.append(row)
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
    # 2. Regression / dead-end check: if more unseen batches exist on this page,
    #    expand FIRST before giving up on a hub article (e.g. United States -> Apollo 11)!
    elif (
        can_backtrack
        and parent_progress is not None
        and (progress_score <= parent_progress - backtrack_progress_drop)
        and (pick_choice == "other" or pick_conf < BACKTRACK_OVERRIDE_PICK_CONF)
    ):
        if has_more_links:
            action = "expand_links"
            chosen = None
            reason = (
                f"progress dipped ({progress_score:.2f} vs parent {parent_progress:.2f}) "
                f"with weak batch pick={pick_choice}({pick_conf:.2f}); expanding unseen links before backtracking"
            )
        else:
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
    # 5. `other` chosen: only short-circuit expansion to an above-fold bridge when `other`
    #    is NOT overwhelmingly dominant (p_other < 0.65 or top_link >= 25% of p_other).
    elif (
        has_more_links
        and top_link is not None
        and top_link["prob"] >= expand_max_prob
        and top_link["zone"] in ("lead_visible", "lead_body", "infobox_top")
        and (p_other < 0.65 or top_link["prob"] >= 0.25 * p_other)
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
            if "pathname" in c:
                ranked_item["pathname"] = c["pathname"]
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


def decide_hop_from_pool(
    *,
    page_title: str,
    page_extract: str,
    target_topic: str,
    all_candidates: list[dict[str, Any]],
    api_key: str,
    can_backtrack: bool = False,
    parent_progress: float | None = None,
    batch_size: int = 64,
    max_batches: int = 3,
    zone_prioritize: bool = True,
    max_infobox_in_batch0: int = 10,
    max_lexical_hoist: int = 10,
    deep_stratified_in_batch0: int = 12,
    arrived_cutoff: float = ARRIVED_CUTOFF,
    pick_cutoff: float = PICK_CUTOFF,
    prob_backup_min: float = PROB_BACKUP_MIN,
    expand_max_prob: float = 0.10,
    backtrack_progress_drop: float = BACKTRACK_PROGRESS_DROP,
    lead_bonus: float = 0.04,
    infobox_penalty: float = 0.03,
    call_fn=call_gemini_decisions,
) -> dict[str, Any]:
    """
    Full-page multi-batch navigation decision using `plan_candidate_batches` + `decide_hop`:
      - Deterministic exact arrival / full-page direct-target check (0 ms, 0 API calls).
      - Strictly disjoint batches (never re-scores rejected Batch 0 links).
      - Tracks globally best backup candidates across all evaluated batches and aggregates
        API calls, latency, and token usage (strictly enforcing 0 LLM output tokens).
    """
    norm_page = normalize_topic(page_title)
    norm_target = normalize_topic(target_topic)
    if norm_page == norm_target:
        dec = decide_hop(
            page_title=page_title,
            page_extract=page_extract,
            target_topic=target_topic,
            candidates=[],
            api_key=api_key,
            call_fn=call_fn,
        )
        dec["decision_calls"] = 0
        dec["batches_evaluated"] = 0
        dec["expanded"] = False
        dec["total_input_tokens"] = 0
        dec["total_output_tokens"] = 0
        return dec

    batches = plan_candidate_batches(
        all_candidates,
        target_topic,
        batch_size=batch_size,
        max_batches=max_batches,
        zone_prioritize=zone_prioritize,
        max_infobox_in_batch0=max_infobox_in_batch0,
        max_lexical_hoist=max_lexical_hoist,
        deep_stratified_in_batch0=deep_stratified_in_batch0,
    )

    decision_calls = 0
    total_input_tokens = 0
    total_output_tokens = 0
    total_latency_ms = 0.0
    all_ranked: list[dict[str, Any]] = []
    cand_by_key: dict[str, dict[str, Any]] = {}
    best_dec: dict[str, Any] | None = None
    batches_evaluated = 0

    for b_idx, batch in enumerate(batches):
        has_more = (b_idx + 1) < len(batches)
        for c in batch:
            cand_by_key.setdefault(normalize_topic(str(c.get("target") or "")), c)
        dec = decide_hop(
            page_title=page_title,
            page_extract=page_extract,
            target_topic=target_topic,
            candidates=batch,
            api_key=api_key,
            can_backtrack=can_backtrack,
            parent_progress=parent_progress,
            has_more_links=has_more,
            arrived_cutoff=arrived_cutoff,
            pick_cutoff=pick_cutoff,
            prob_backup_min=prob_backup_min,
            expand_max_prob=expand_max_prob,
            backtrack_progress_drop=backtrack_progress_drop,
            lead_bonus=lead_bonus,
            infobox_penalty=infobox_penalty,
            call_fn=call_fn,
        )
        batches_evaluated += 1
        total_latency_ms += float(dec.get("latency_ms", 0.0))
        if not dec.get("deterministic"):
            decision_calls += 1
            usage = dec.get("usage") or {}
            total_input_tokens += int(usage.get("total_input_tokens", 0) or 0)
            out_tok = int(usage.get("total_output_tokens", 0) or 0)
            if out_tok != 0:
                raise RuntimeError(f"Decision-model invariant violated: output_tokens={out_tok} != 0")
            total_output_tokens += out_tok
        all_ranked.extend(dec.get("ranked") or [])
        best_dec = dec
        if dec["action"] in ("arrived", "click_link", "backtrack", "stuck"):
            break

    assert best_dec is not None

    # Deduplicate merged ranked list across all evaluated batches by canonical target
    dedup_ranked: dict[str, dict[str, Any]] = {}
    for rk in all_ranked:
        k = normalize_topic(str(rk.get("target") or ""))
        if not k:
            continue
        prev = dedup_ranked.get(k)
        if prev is None or float(rk.get("prob", 0.0)) > float(prev.get("prob", 0.0)):
            dedup_ranked[k] = rk
    merged_ranked = sorted(
        dedup_ranked.values(),
        key=lambda r: (float(r.get("prob", 0.0)), float(r.get("adjusted_score", 0.0))),
        reverse=True,
    )

    # If the final batch fell back to a weak click_link after expansion, promote a stronger earlier-batch candidate
    if (
        batches_evaluated > 1
        and best_dec["action"] == "click_link"
        and not best_dec.get("deterministic")
        and merged_ranked
        and best_dec.get("chosen") is not None
    ):
        chosen_k = normalize_topic(str(best_dec["chosen"].get("target") or ""))
        chosen_prob = float(dedup_ranked.get(chosen_k, {}).get("prob", 0.0))
        best_global = merged_ranked[0]
        if float(best_global.get("prob", 0.0)) > chosen_prob + 0.03:
            promoted = cand_by_key.get(normalize_topic(str(best_global.get("target") or "")))
            if promoted is not None:
                best_dec = dict(best_dec)
                best_dec["chosen"] = promoted
                best_dec["reason"] = (
                    f"cross-batch promoted '{promoted['anchor']}' -> '{promoted['target']}' "
                    f"(p={best_global['prob']:.3f} > final-batch p={chosen_prob:.3f})"
                )

    out = dict(best_dec)
    out["ranked"] = merged_ranked[:8]
    out["latency_ms"] = round(total_latency_ms, 1)
    out["decision_calls"] = decision_calls
    out["batches_evaluated"] = batches_evaluated
    out["expanded"] = batches_evaluated > 1
    out["total_input_tokens"] = total_input_tokens
    out["total_output_tokens"] = total_output_tokens
    out["usage"] = {
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
    }
    return out
