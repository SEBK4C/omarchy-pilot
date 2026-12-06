"""
Live Excalidraw Dialectic Slides Agent (designed to run inside a headless T3 Code session).

Watches the live 2x YouTube transcript clock + verified facts emitted by the Research Agent on
`stage_bus.jsonl`, uses Gemini Decision 1 (`evaluate_dialectic`) to gate topic shifts & visual
archetypes, compiles zero-overlap Excalidraw Frame slides directly into stock `https://excalidraw.com`,
smoothly switches slides when the topic changes, checks visual hygiene via Gemini Decision 1 multimodal
`noul`, and captures synchronized 3-pane screenshots for Gemini 4 Neon Vision evaluation.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import time
from dataclasses import asdict
from typing import Any

from PIL import Image

from omarchy_pilot.decision_gates import GeminiDecisionGateClient
from omarchy_pilot.excalidraw_bridge import SlideEdge, SlideNode, SlideSpec
from omarchy_pilot.stage import OmarchyBroadcastStage

from .bus import append_bus_event, read_bus_events, read_json_safe
from .llm_client import call_fast_json
from .prompts import StrategyConfig, load_strategy
from .speaker_diarizer import (
    diarize_transcript_window,
    format_diarized_window,
    verify_speaker_attribution,
)
from .v10_policy import detect_youtube_ad_or_broken_frame, explain_v10_chapter_policy
from .research_agent import _call_compat
from .transcript_clock import (
    EPISODES,
    TRANSCRIPT_DIR,
    build_whole_video_digest,
    format_mmss,
    load_transcript_segments,
    slice_transcript,
)


_NUM_WORDS: dict[str, list[str]] = {
    "0": ["zero"], "1": ["one", "first"], "2": ["two", "second", "double", "twice"],
    "3": ["three", "third"], "4": ["four", "fourth"], "5": ["five", "fifth"],
    "6": ["six"], "7": ["seven"], "8": ["eight"], "9": ["nine"],
    "10": ["ten"], "12": ["twelve"], "15": ["fifteen"], "20": ["twenty"],
    "25": ["twenty-five", "twenty five"], "30": ["thirty"], "40": ["forty"],
    "50": ["fifty"], "57": ["fifty-seven", "fifty seven"], "60": ["sixty"],
    "70": ["seventy"], "80": ["eighty"], "90": ["ninety"], "100": ["hundred"],
    "1000": ["thousand"], "2500": ["two thousand five hundred", "2,500", "2500"],
    "90000": ["ninety thousand", "90,000", "90000", "90k"],
}


def find_ungrounded_numbers(spec: SlideSpec, transcript_text: str, verified_text: str) -> list[str]:
    """
    Deterministic post-LLM hallucination firewall:
    Check every numeric token in `title`, `hero_stat`, `hero_caption`, `nodes`, `takeaway`.
    Any number NOT attested in the current spoken transcript window or verified Wikipedia block is flagged!
    """
    corpus_raw = f"{transcript_text}\n{verified_text}".lower()
    corpus_compact = corpus_raw.replace(",", "")
    # Ignore timestamp patterns like 05:30 in subtitle (subtitle is system-generated, not checked here)
    fields = [spec.title, spec.hero_stat, spec.hero_caption, spec.takeaway]
    for nd in spec.nodes:
        fields.extend([nd.label, nd.detail])
    blob = " ".join(f for f in fields if f)

    ungrounded: list[str] = []
    for m in re.finditer(r"\b\d+(?:[.,]\d+)*\b", blob):
        tok = m.group(0)
        norm = tok.replace(",", "")
        # Trivial slide-list ordinals 1, 2, 3 are acceptable structural counts (e.g. "2 risk types")
        if norm in ("1", "2", "3"):
            continue
        if norm in corpus_compact or tok.lower() in corpus_raw:
            continue
        # Check English word equivalents (e.g. "ten" for "10", "ninety thousand" for "90000")
        word_hits = _NUM_WORDS.get(norm, [])
        if any(w in corpus_raw for w in word_hits):
            continue
        # Check split hyphenated ranges or compound spoken forms like "10" in "10%" or "90" in "90,000"
        if re.search(rf"\b{re.escape(norm)}\b", corpus_compact):
            continue
        if tok not in ungrounded:
            ungrounded.append(tok)
    return ungrounded


def _title_word_overlap(a: str, b: str) -> float:
    stop = {"the", "a", "an", "of", "and", "or", "in", "to", "for", "on", "vs", "ai"}
    wa = {w for w in re.findall(r"[a-z0-9]+", (a or "").lower()) if len(w) > 2 and w not in stop}
    wb = {w for w in re.findall(r"[a-z0-9]+", (b or "").lower()) if len(w) > 2 and w not in stop}
    if not wa or not wb:
        return 1.0
    return len(wa & wb) / max(1, len(wa | wb))


def _strategy_gen(version: str) -> int:
    m = re.match(r"v(\d+)", version or "")
    return int(m.group(1)) if m else 0


def _node_label_overlap(a: SlideSpec, b: SlideSpec) -> float:
    """Jaccard overlap of substantive (len >= 4) words across the node labels of two slides."""
    wa = {w for n in a.nodes for w in re.findall(r"[a-z0-9]+", (n.label or "").lower()) if len(w) >= 4}
    wb = {w for n in b.nodes for w in re.findall(r"[a-z0-9]+", (n.label or "").lower()) if len(w) >= 4}
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / max(1, len(wa | wb))


def _zenith_chapter_policy(active: SlideSpec, draft: SlideSpec, dwell_s: float) -> str:
    """v8+ update_slide policy: 'lock' the archetype, 'promote' a new chapter, or 'keep' as-is."""
    title_ov = _title_word_overlap(active.title, draft.title)
    if title_ov >= 0.55 and active.archetype != "stat_spotlight":
        return "lock"
    if dwell_s >= 30.0 and len(active.nodes) >= 3 and (
        title_ov < 0.35
        or (_node_label_overlap(active, draft) < 0.32 and title_ov < 0.48)
        or (active.archetype == "stat_spotlight" and draft.archetype != "stat_spotlight")
        or (
            draft.archetype == "stat_spotlight"
            and bool(draft.hero_stat)
            and active.archetype != "stat_spotlight"
            and dwell_s >= 36.0
        )
    ):
        return "promote"
    return "keep"


def _substantive_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) >= 4}


def _takeaway_overlap(a: str, b: str) -> float:
    """Jaccard overlap of substantive (len >= 4) words of two takeaways; 0.0 when either has none."""
    wa, wb = _substantive_words(a), _substantive_words(b)
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / max(1, len(wa | wb))


_TITLE_STOP = {"the", "a", "an", "of", "and", "or", "in", "to", "for", "on", "vs", "ai"}


def _is_near_duplicate(active: SlideSpec, draft: SlideSpec) -> bool:
    """v9: the draft restates the active chapter (same title words or same takeaway)."""
    def words(t: str) -> set[str]:
        return {w for w in re.findall(r"[a-z0-9]+", (t or "").lower()) if len(w) > 2 and w not in _TITLE_STOP}

    # _title_word_overlap() treats an empty word set as a full match; a near-duplicate needs real words.
    title_dup = bool(words(active.title)) and bool(words(draft.title)) and (
        _title_word_overlap(active.title, draft.title) >= 0.45
    )
    return title_dup or _takeaway_overlap(active.takeaway, draft.takeaway) >= 0.42


# Salient spoken quantities: percentages/ranges, dollar amounts with a scale, and bare billions/trillions.
_QUANT_PATTERNS = (
    re.compile(r"\b\d+(?:\.\d+)?(?:\s*(?:to|-|–)\s*\d+(?:\.\d+)?)?\s*(?:%|percent\b)", re.I),
    re.compile(r"\$\d+(?:[.,]\d+)?\s*(?:[BMKT]\b|billion\b|million\b|trillion\b)", re.I),
    re.compile(r"\b\d+(?:\.\d+)?\s*(?:billion|trillion)\b", re.I),
)
_TIMESTAMP = re.compile(r"\[\d{1,3}:\d{2}(?::\d{2})?\]")


def _numbers_in(text: str) -> list[str]:
    out = []
    for n in re.findall(r"\d+(?:\.\d+)?", (text or "").replace(",", "")):
        n = n.rstrip("0").rstrip(".") if "." in n else n
        out.append(n)
    return out


def _new_quant_figures(active: SlideSpec, transcript_window: str) -> list[str]:
    """Salient quantitative figures spoken in `transcript_window` that the active slide does not show yet."""
    text = _TIMESTAMP.sub(" ", transcript_window or "")
    shown_blob = " ".join(
        [active.hero_stat, active.hero_caption, active.title]
        + [f"{n.label} {n.detail}" for n in active.nodes]
    )
    shown = set(_numbers_in(shown_blob))
    found: list[str] = []
    spans: list[tuple[int, int]] = []
    for pat in _QUANT_PATTERNS:
        for m in pat.finditer(text):
            if any(m.start() < e and s < m.end() for s, e in spans):
                continue  # already matched by an earlier, more specific pattern
            spans.append((m.start(), m.end()))
            fig = " ".join(m.group(0).split())
            nums = _numbers_in(fig)
            if nums == ["100"] and "$" not in fig and not re.search(r"billion|trillion", fig, re.I):
                continue  # "100%" / "100 percent" is an idiom of certainty, not a quantitative bet
            if nums and not all(n in shown for n in nums) and fig not in found:
                found.append(fig)
    return found


def _quant_bet_pivot(active: SlideSpec | None, transcript_window: str, dwell_s: float) -> list[str]:
    """v9 fast trigger: new headline figures open their own chapter after >= 18s, unless one is already shown."""
    if active is None or dwell_s < 18.0 or active.archetype == "stat_spotlight":
        return []
    return _new_quant_figures(active, transcript_window)


def _prime_gate_action(
    action: str,
    active: SlideSpec | None,
    *,
    dwell_s: float,
    p_topic_shifted: float,
    new_utterance: str,
    min_dwell_s: float,
    max_nodes: int,
) -> tuple[str, str, list[str]]:
    """
    v9 pre-LLM chapter policy. Returns `(action, reason, quant_figures)`.

    - A newly spoken headline figure (see `_quant_bet_pivot`) opens a chapter right away.
    - A gate `new_slide` with weak shift evidence (p < 0.35) before 32s is downgraded to an update.
    - The minimum dwell still holds unless the slide is full; a long, developed chapter still advances.
    """
    if active is None:
        return action, "", []
    quant = _quant_bet_pivot(active, new_utterance, dwell_s)
    if quant and action in ("update_slide", "new_slide"):
        return "new_slide", "quant_bet", quant
    if action == "new_slide":
        if p_topic_shifted < 0.35 and dwell_s < 32.0:
            return "update_slide", "anti_oversplit", []
        if dwell_s < min_dwell_s and len(active.nodes) < max_nodes:
            return "update_slide", "min_dwell", []
    if action == "update_slide" and dwell_s >= 64.0 and len(active.nodes) >= 4 and p_topic_shifted >= 0.34:
        return "new_slide", "chapter_complete", []
    return action, "", []


def _prime_chapter_policy(
    active: SlideSpec,
    draft: SlideSpec,
    dwell_s: float,
    *,
    action: str,
    p_topic_shifted: float,
    quant_pivot: bool,
) -> str:
    """
    v9 post-LLM chapter policy.

    For `new_slide`: 'merge' (near-duplicate of the active chapter within 42s -> update instead) or 'split'.
    For `update_slide`: v8's 'lock' / 'promote' / 'keep', except that an early weak-shift promotion and a
    near-duplicate promotion both become 'keep'.
    """
    near_dup = dwell_s < 42.0 and _is_near_duplicate(active, draft)
    if action == "new_slide":
        return "merge" if (near_dup and not quant_pivot) else "split"
    policy = _zenith_chapter_policy(active, draft, dwell_s)
    if policy == "promote" and not quant_pivot:
        if near_dup or (p_topic_shifted < 0.35 and dwell_s < 32.0):
            return "keep"
    return policy


def _chapter_open_start(win_start: float, cur_t: float, *, prime: bool, has_active: bool) -> float:
    """
    Subtitle start of a chapter opened at `cur_t`. v9 starts it exactly where the previous chapter's final
    subtitle ends (`cur_t`), so windows are contiguous and never overlap. The first chapter and v1-v8 start at
    the speech window (`win_start`).
    """
    return cur_t if (prime and has_active) else win_start


_SPEAKER_SEP = re.compile(r"\s*(?:&|,|/|\band\b|\bvs\.?(?=\s)|\bversus\b)\s*", re.I)


def _extract_primary_guest(speaker_hint: str) -> str:
    """
    Name whose speaker tag is redundant on slides because the subtitle already credits them.

    - One speaker marked `(guest…)` -> that guest ("Steven Bartlett (Host) & Geoffrey Hinton (Guest)").
    - Exactly one named speaker -> that speaker ("Andrew Huberman", "Derek Muller").
    - Anything else (panels, unmarked 1v1 debates) -> "" so every speaker tag stays visible.
    """
    hint = re.split(r"\s+[—–]\s+", speaker_hint or "", maxsplit=1)[0].strip()
    if not hint:
        return ""
    # Mask parenthesised roles so commas/"and" inside "(Guest, ex-Tesla, OpenAI)" never split speakers.
    masked = re.sub(r"\([^)]*\)", lambda m: "(" + "x" * (len(m.group(0)) - 2) + ")", hint)
    parts: list[tuple[str, str]] = []
    pos = 0
    for m in list(_SPEAKER_SEP.finditer(masked)) + [None]:
        end = m.start() if m else len(hint)
        chunk = hint[pos:end]
        pos = m.end() if m else len(hint)
        role = " ".join(re.findall(r"\(([^)]*)\)", chunk)).lower()
        name = " ".join(re.sub(r"\([^)]*\)", " ", chunk).split()).strip(" .;:")
        if name:
            parts.append((name, role))
    guests = [n for n, r in parts if re.search(r"\bguests?\b", r)]
    if len(guests) == 1:
        return guests[0]
    if guests:
        return ""
    named = [n for n, _ in parts if n[:1].isupper()]
    return named[0] if len(named) == 1 else ""


_EDGE_LIST_KEYS = ("verdicts", "edges", "results", "answers")


def _edge_field(v: Any, *keys: str) -> Any:
    for k in keys:
        if isinstance(v, dict) and k in v:
            return v[k]
        if not isinstance(v, dict) and hasattr(v, k):
            return getattr(v, k)
    return None


def _normalize_edge_verdicts(result: Any) -> dict[str, tuple[str, float]]:
    """Map edge id -> (verdict, confidence) from whatever shape `verify_slide_edges` returns."""
    if result is None:
        return {}
    if not isinstance(result, (dict, list, tuple)):
        for attr in _EDGE_LIST_KEYS:
            if isinstance(getattr(result, attr, None), (dict, list, tuple)):
                result = getattr(result, attr)
                break
    if isinstance(result, dict):
        for key in _EDGE_LIST_KEYS:
            if isinstance(result.get(key), (dict, list, tuple)):
                result = result[key]
                break
    if isinstance(result, dict):
        items = [(str(k), v) for k, v in result.items()]
    elif isinstance(result, (list, tuple)):
        items = [(str(_edge_field(v, "id", "edge_id") or f"e{i}"), v) for i, v in enumerate(result)]
    else:
        return {}
    out: dict[str, tuple[str, float]] = {}
    for eid, v in items:
        if isinstance(v, str):
            verdict, conf = v, 1.0
        elif isinstance(v, (list, tuple)) and len(v) == 2:
            verdict, conf = v[0], v[1]
        else:
            verdict = _edge_field(v, "verdict", "choice", "label", "status")
            conf = _edge_field(v, "confidence", "conf", "p", "score")
            conf = 1.0 if conf is None else conf
        try:
            out[eid] = (str(verdict or "").strip().lower(), float(conf))
        except (TypeError, ValueError):
            continue
    return out


def _build_edge_items(spec: SlideSpec) -> list[dict[str, str]]:
    node_map = {n.id: n for n in spec.nodes}
    return [
        {
            "id": f"e{i}",
            "src_label": node_map[e.src].label,
            "label": e.label or e.relation,
            "dst_label": node_map[e.dst].label,
        }
        for i, e in enumerate(spec.edges)
        if e.src in node_map and e.dst in node_map
    ]


_ASSERTIVE_RELATIONS = ("verifies", "supports", "causes", "outperforms")


def _apply_edge_verdicts(spec: SlideSpec, verdicts: dict[str, tuple[str, float]]) -> int:
    """
    Repair edges in place from verifier verdicts (ids `e{i}` index `spec.edges`). Returns repairs made.

    - 'reversed' (conf >= 0.55): swap src/dst.
    - 'unsupported' (conf >= 0.65) on an assertive relation: drop it while another edge remains, else
      relabel it to a neutral 'contrasts'.
    """
    repairs = 0
    drop: set[int] = set()
    for i, e in enumerate(spec.edges):
        verdict, conf = verdicts.get(f"e{i}", ("", 0.0))
        if verdict in ("reversed", "reverse", "inverted") and conf >= 0.55:
            e.src, e.dst = e.dst, e.src
            repairs += 1
        elif verdict in ("unsupported", "not_supported") and conf >= 0.65 and e.relation in _ASSERTIVE_RELATIONS:
            if len(spec.edges) - len(drop) > 1:
                drop.add(i)
            else:
                e.relation = "contrasts"
                e.label = "contrasts"
            repairs += 1
    if drop:
        spec.edges = [e for i, e in enumerate(spec.edges) if i not in drop]
    return repairs


def _verify_and_repair_edges(gate: Any, spec: SlideSpec, transcript_window: str, cutoffs: dict[str, float]) -> int:
    """v9: ask the decision model to read every arrow against the speech; never lets a verifier error escape."""
    fn = getattr(gate, "verify_slide_edges", None)
    if not callable(fn) or not spec.edges:
        return 0
    try:
        items = _build_edge_items(spec)
        if not items:
            return 0
        result = _call_compat(fn, transcript_window, items, cutoffs=cutoffs)
        return _apply_edge_verdicts(spec, _normalize_edge_verdicts(result))
    except Exception as e:
        print(f"[SlidesAgent] Edge verification skipped: {e}", flush=True)
        return 0


_SUBTITLE_RANGE = re.compile(r"^(\s*\d{1,3}:\d{2}(?::\d{2})?\s*[–-]\s*)\d{1,3}:\d{2}(?::\d{2})?")


def _with_subtitle_end(subtitle: str, end_t: float) -> str:
    """Rewrite the end of a 'MM:SS–MM:SS · …' subtitle range to `end_t`."""
    return _SUBTITLE_RANGE.sub(lambda m: m.group(1) + format_mmss(end_t), subtitle or "", count=1)


def _should_promote_chapter(active: SlideSpec, draft: SlideSpec, dwell_s: float) -> bool:
    if len(active.nodes) < 4:
        return False
    stat_pivot = (
        draft.archetype == "stat_spotlight" and bool(draft.hero_stat) and active.archetype != "stat_spotlight"
    )
    return (dwell_s >= 42.0 and stat_pivot) or (
        dwell_s >= 56.0 and _title_word_overlap(active.title, draft.title) < 0.42
    )


_REF_STOPWORDS = {
    "this", "that", "with", "from", "have", "what", "when", "where", "which", "they", "them", "their",
    "there", "these", "those", "about", "into", "over", "more", "most", "than", "then", "will", "would",
    "could", "should", "been", "being", "were", "your", "just", "like", "also", "very", "some", "such",
    "only", "each", "other", "does", "make", "makes", "made", "real", "much", "many",
}


def _ref_words(text: str) -> set[str]:
    return {
        w for w in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(w) >= 4 and w not in _REF_STOPWORDS
    }


def _match_chapter_ref(
    events: list[dict[str, Any]], spec: SlideSpec, chapter_start_t: float
) -> dict[str, Any] | None:
    """Newest research lookup that belongs to this chapter by time window or shared content words."""
    slide_words = _ref_words(spec.title + " " + " ".join(n.label for n in spec.nodes))
    for ev in reversed(events):
        vt = float(ev.get("video_t", 0.0) or 0.0)
        if vt < chapter_start_t - 4.0:
            continue
        ev_words = _ref_words(f"{ev.get('article_title') or ''} {ev.get('query') or ''}")
        if vt >= chapter_start_t + 1.0 or (slide_words & ev_words):
            return ev
    return None


def _match_chapter_ref_strict(
    events: list[dict[str, Any]], spec: SlideSpec, slide_start_t: float
) -> dict[str, Any] | None:
    """v8+: newest lookup made during THIS slide's window AND sharing content words with its title/nodes."""
    slide_words = _ref_words(spec.title + " " + " ".join(f"{n.label} {n.detail}" for n in spec.nodes))
    if not slide_words:
        return None
    for ev in reversed(events):
        vt = float(ev.get("video_t", 0.0) or 0.0)
        if vt < slide_start_t - 2.0:
            continue
        ev_words = _ref_words(
            f"{ev.get('article_title') or ''} {ev.get('query') or ''} {ev.get('wiki_entity') or ''}"
        )
        if slide_words & ev_words:
            return ev
    return None


def _format_source_badge(ev: dict[str, Any]) -> str:
    src = str(ev.get("source_used") or "").lower()
    title = str(ev.get("article_title") or "").strip()
    if src.startswith("google"):
        return f"Google AI: {title or str(ev.get('query') or '').strip()}"
    if src == "duckduckgo":
        return f"Web: {title or str(ev.get('query') or '').strip()}"
    return f"Wiki: {title}" if title else ""


_SPEC_KEYS = {"nodes", "title", "archetype", "edges", "takeaway", "hero_stat"}


def _parse_slide_spec(
    raw: Any,
    *,
    slide_id: str,
    slide_num: int,
    subtitle: str,
    fallback_archetype: str,
    max_nodes: int,
) -> SlideSpec:
    if isinstance(raw, list):
        # LLM occasionally returns a bare node list or a [spec] list (take the first spec-shaped item).
        spec_like = next(
            (x for x in raw if isinstance(x, dict) and _SPEC_KEYS & set(x) and "label" not in x),
            None,
        )
        raw = spec_like if spec_like is not None else {"nodes": raw}
    if not isinstance(raw, dict):
        raw = {}
    nodes_raw = raw.get("nodes") or []
    if not isinstance(nodes_raw, list):
        nodes_raw = []
    nodes: list[SlideNode] = []
    seen_ids: set[str] = set()
    for i, item in enumerate(nodes_raw[:max_nodes]):
        if not isinstance(item, dict):
            continue
        nid = str(item.get("id") or f"n{i+1}").strip()
        if not nid or nid in seen_ids:
            nid = f"n{i+1}"
        seen_ids.add(nid)
        lbl = " ".join(str(item.get("label") or "").split()).strip()
        if not lbl:
            continue
        nodes.append(
            SlideNode(
                id=nid,
                label=lbl,
                role=str(item.get("role") or "claim").strip().lower(),
                detail=" ".join(str(item.get("detail") or "").split()).strip()[:52],
                speaker=" ".join(str(item.get("speaker") or "").split()),
                lane=str(item.get("lane") or "").strip().lower(),
            )
        )

    edges_raw = raw.get("edges") or []
    if not isinstance(edges_raw, list):
        edges_raw = []
    edges: list[SlideEdge] = []
    valid_ids = {n.id for n in nodes}
    for e in edges_raw[:10]:
        if not isinstance(e, dict):
            continue
        s = str(e.get("src") or "").strip()
        d = str(e.get("dst") or "").strip()
        if s in valid_ids and d in valid_ids and s != d:
            edges.append(
                SlideEdge(
                    src=s,
                    dst=d,
                    relation=str(e.get("relation") or "causes").strip().lower(),
                    label=" ".join(str(e.get("label") or "").split()).strip()[:20],
                )
            )

    arch = str(raw.get("archetype") or fallback_archetype or "dialectic").strip().lower()
    if arch not in ("dialectic", "causal_chain", "stat_spotlight", "comparison_matrix", "concept_map"):
        arch = fallback_archetype or "dialectic"

    return SlideSpec(
        slide_id=slide_id,
        slide_num=slide_num,
        title=" ".join(str(raw.get("title") or f"Topic {slide_num}").split()).strip(),
        archetype=arch,
        subtitle=subtitle,
        hero_stat=" ".join(str(raw.get("hero_stat") or "").split()).strip()[:24],
        hero_caption=" ".join(str(raw.get("hero_caption") or "").split()).strip()[:64],
        takeaway=" ".join(str(raw.get("takeaway") or "").split()).strip(),
        source_badge=" ".join(str(raw.get("source_badge") or "").split()).strip(),
        nodes=nodes,
        edges=edges,
    )


def _recent_verified_context(run_dir: pathlib.Path, max_items: int = 3) -> str:
    facts = read_bus_events(run_dir, kind="research_fact")[-max_items:]
    if not facts:
        return "(no Wikipedia articles fetched yet)"
    lines = []
    for f in facts:
        q = f.get("matched_quote") or f.get("extract") or ""
        lines.append(
            f"- Wikipedia '{f.get('article_title')}' (@ {f.get('video_mmss')}): "
            f"{f.get('description', '')}. Excerpt: {q[:260]}"
        )
    return "\n".join(lines)


def run_slides_agent(
    *,
    run_dir: pathlib.Path,
    episode_id: str,
    strategy_ref: str,
    host: str = "waffle",
) -> dict[str, Any]:
    ep = EPISODES[episode_id]
    strat: StrategyConfig = load_strategy(strategy_ref)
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

    # Wait for Director
    t_wait = time.monotonic() + 120.0
    start_s = ep.start_s
    while time.monotonic() < t_wait:
        clk = read_json_safe(clock_path)
        if clk and clk.get("ready"):
            stage.headless = bool(clk.get("headless", False))
            if clk.get("pane_boxes"):
                stage.pane_boxes = {k: tuple(v) for k, v in clk["pane_boxes"].items()}
            start_s = float(clk.get("start_s", ep.start_s))
            break
        time.sleep(0.4)
    else:
        raise RuntimeError(f"Timed out waiting for {clock_path} ready=True")

    stage.excal.wait_ready(timeout_s=15.0)

    active_spec: SlideSpec | None = None
    slide_start_video_t: float = start_s  # subtitle (display) start of the active chapter
    slide_speech_start_t: float = start_s  # first speech that fed the active chapter (prompt context)
    last_slide_update_video_t: float = start_s
    slide_num = 0
    last_eval_video_t = start_s - strat.poll_interval_video_s
    updates: list[dict[str, Any]] = []
    slide_snapshots: list[dict[str, Any]] = []
    gate_calls = 0
    gate_errors = 0
    grounding_repairs = 0
    edge_repairs = 0
    speaker_repairs = 0
    policy_events: dict[str, int] = {}
    hygiene_checks: list[dict[str, Any]] = []

    gen = _strategy_gen(strat.version)
    zenith = gen >= 8
    prime = gen >= 9
    ambient_v10 = gen >= 10
    # v9+: hide the redundant speaker tag of the one primary guest the subtitle already credits.
    primary_guest = _extract_primary_guest(ep.speaker_hint) if prime else ""
    if ambient_v10 and any(k in ep.speaker_hint.lower() for k in ("dwarkesh", "sutton", "debate", "all-in")):
        primary_guest = ""  # preserve both speaker tags on 1v1 & panel debates in v10

    def _upsert(spec: SlideSpec, *, animate: bool) -> dict[str, Any]:
        if prime:
            # Works whether or not the bridge already accepts `primary_guest` (sibling change).
            return _call_compat(stage.excal.upsert_slide, spec, focus=True, animate=animate, primary_guest=primary_guest)
        return stage.excal.upsert_slide(spec, focus=True, animate=animate)

    def _note(event: str) -> None:
        policy_events[event] = policy_events.get(event, 0) + 1

    print(f"[SlidesAgent] Online | ep={ep.episode_id} strat={strat.version} host={host}", flush=True)

    def _capture_slide_milestone(spec: SlideSpec, cur_t: float, transcript_win: str, reason: str) -> dict[str, Any]:
        tag = f"slide_{spec.slide_num:02d}_{reason}_{int(cur_t)}s"
        if reason == "final":
            # Honest end timestamp: the slide stayed up until cur_t, not just until its last update.
            honest_sub = _with_subtitle_end(spec.subtitle, cur_t)
            if honest_sub != spec.subtitle:
                spec.subtitle = honest_sub
                try:
                    _upsert(spec, animate=False)
                    time.sleep(0.25)
                except Exception as e:
                    print(f"[SlidesAgent] Final subtitle refresh failed: {e}", flush=True)
            # Canonical full captures must show live video, never a reload skeleton.
            ready_fn = getattr(stage, "ensure_youtube_frame_ready_for_capture", None)
            if callable(ready_fn):
                try:
                    ready_fn(cur_t, video_url=ep.youtube_url, playback_rate=2.0)
                except Exception as e:
                    print(f"[SlidesAgent] Pre-capture video readiness check failed: {e}", flush=True)
        cap = stage.capture_stage_bundle(shots_dir, tag)
        if ambient_v10 and reason == "final" and cap.get("paths", {}).get("youtube"):
            # v10: catch YouTube mid-roll ads (#FFCC00 bar) and error cards visually before freezing final frame.
            try:
                yt_img = Image.open(cap["paths"]["youtube"]).convert("RGB")
                yt_chk = detect_youtube_ad_or_broken_frame(yt_img, gate=gate)
                if not yt_chk.get("is_live", True):
                    _note(f"yt_frame_{yt_chk.get('frame_class', 'non_live')}")
                    ready_fn = getattr(stage, "ensure_youtube_frame_ready_for_capture", None)
                    if callable(ready_fn):
                        time.sleep(0.8)
                        ready_fn(cur_t, video_url=ep.youtube_url, playback_rate=2.0)
                        cap = stage.capture_stage_bundle(shots_dir, tag)
            except Exception as e:
                print(f"[SlidesAgent] v10 YouTube frame check skipped: {e}", flush=True)
        ex_img = Image.open(cap["paths"]["excalidraw"]).convert("RGB")
        vh = gate.evaluate_visual_hygiene(ex_img, f"Excalidraw Slide {spec.slide_num}: {spec.title}", cutoffs=strat.cutoffs)
        h_dict = {"action": vh.action, "latency_ms": vh.latency_ms, **vh.answers}
        hygiene_checks.append(h_dict)
        snap = {
            "tag": tag,
            "reason": reason,
            "slide_num": spec.slide_num,
            "slide_id": spec.slide_id,
            "title": spec.title,
            "archetype": spec.archetype,
            "video_t": round(cur_t, 2),
            "video_mmss": format_mmss(cur_t),
            "slide_window_start_s": round(slide_start_video_t, 1),
            "slide_window_end_s": round(cur_t, 1),
            "transcript_window": transcript_win,
            "spec": asdict(spec),
            "paths": cap["paths"],
            "visual_hygiene": h_dict,
        }
        slide_snapshots.append(snap)
        return snap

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
        if cur_t - last_eval_video_t < strat.poll_interval_video_s:
            time.sleep(0.4)
            continue

        # Accumulate speech since the last slide update (capped at 52s) so skipped host-pivot transitions NEVER vanish!
        win_start = max(start_s, last_slide_update_video_t if updates else start_s, cur_t - 52.0)

        def _carry_speaker(window_start_t: float) -> str | None:
            if window_start_t <= start_s + 0.5:
                return None
            prior = diarize_transcript_window(segments, start_s, window_start_t, ep.speaker_hint)
            return prior[-1].speaker if prior else None

        if ambient_v10:
            diar_turns = diarize_transcript_window(
                segments, win_start, cur_t + 2.0, ep.speaker_hint, initial_speaker=_carry_speaker(win_start),
            )
            new_utterance = format_diarized_window(diar_turns) or slice_transcript(segments, win_start, cur_t + 2.0)
        else:
            new_utterance = slice_transcript(segments, win_start, cur_t + 2.0)
        min_chars = 140 if not updates else 45
        if len(new_utterance) < min_chars:
            time.sleep(0.4)
            continue
        last_eval_video_t = cur_t

        # 1. System-1 Decision Model Gate (Gemini Decision 1, ~266ms, 0 output tokens)
        dwell_s = cur_t - slide_start_video_t
        try:
            g_res = gate.evaluate_dialectic(
                current_slide_title=active_spec.title if active_spec else "",
                current_node_count=len(active_spec.nodes) if active_spec else 0,
                seconds_on_slide=dwell_s,
                new_utterance=new_utterance,
                cutoffs=strat.cutoffs,
            )
            gate_calls += 1
        except Exception as e:
            gate_errors += 1
            print(f"[SlidesAgent] Gate error @ {format_mmss(cur_t)}: {e}", flush=True)
            time.sleep(0.5)
            continue

        action = g_res.action
        stale_s = cur_t - last_slide_update_video_t
        # Prevent slide freezes (>32s of active speech with no update -> force refresh or chapter advance!)
        if action == "skip" and active_spec is not None and stale_s >= 32.0 and len(new_utterance) >= 110 and g_res.answers["p_substance"] >= 0.28:
            action = "new_slide" if (g_res.answers["p_topic_shifted"] >= 0.35 and dwell_s >= strat.min_slide_dwell_video_s) else "update_slide"
        # Enforce minimum dwell unless deck is empty or slide is full
        quant_figs: list[str] = []
        if prime:
            # v9: anti-over-split, minimum dwell, completed-chapter advance, and fast quantitative-bet pivots.
            action, policy_reason, quant_figs = _prime_gate_action(
                action,
                active_spec,
                dwell_s=dwell_s,
                p_topic_shifted=float(g_res.answers["p_topic_shifted"]),
                new_utterance=new_utterance,
                min_dwell_s=strat.min_slide_dwell_video_s,
                max_nodes=strat.max_nodes_per_slide,
            )
            if policy_reason:
                _note(policy_reason)
                print(f"[SlidesAgent] v9 gate policy: {policy_reason} -> {action} {quant_figs or ''}", flush=True)
        else:
            if action == "new_slide" and active_spec is not None and dwell_s < strat.min_slide_dwell_video_s and len(active_spec.nodes) < strat.max_nodes_per_slide:
                action = "update_slide"
            # Preserve completed chapters: if active slide has been dwelt on >= 64s and >= 4 nodes and topic signal rises, open next slide cleanly
            if action == "update_slide" and active_spec is not None and dwell_s >= 64.0 and len(active_spec.nodes) >= 4 and g_res.answers["p_topic_shifted"] >= 0.34:
                action = "new_slide"

        print(
            f"[SlidesAgent] t={format_mmss(cur_t)} action={action} "
            f"p_sub={g_res.answers['p_substance']} p_shift={g_res.answers['p_topic_shifted']} "
            f"arch={g_res.answers['archetype']} ({g_res.latency_ms}ms)",
            flush=True,
        )
        if action == "skip":
            continue

        t_step0 = time.perf_counter()
        next_slide_num = slide_num
        next_start_video_t = slide_start_video_t
        next_speech_start_t = slide_speech_start_t
        if action == "new_slide" or active_spec is None:
            next_slide_num += 1
            slide_id = f"s{next_slide_num}"
            next_start_video_t = _chapter_open_start(win_start, cur_t, prime=prime, has_active=active_spec is not None)
            next_speech_start_t = win_start
            mode_note = f"CREATE NEW SLIDE #{next_slide_num} (topic shifted or opening slide)."
            prior_json = "(none — brand new slide)"
            slide_transcript = new_utterance
        else:
            slide_id = active_spec.slide_id
            mode_note = f"UPDATE EXISTING SLIDE #{slide_num} cleanly without changing its core topic."
            prior_json = json.dumps(asdict(active_spec), indent=2)
            if ambient_v10:
                diar_slide = diarize_transcript_window(
                    segments, slide_speech_start_t, cur_t + 2.0, ep.speaker_hint,
                    initial_speaker=_carry_speaker(slide_speech_start_t),
                )
                slide_transcript = format_diarized_window(diar_slide) or slice_transcript(segments, slide_speech_start_t, cur_t + 2.0)
            else:
                slide_transcript = slice_transcript(segments, slide_speech_start_t, cur_t + 2.0)

        verified_ctx = _recent_verified_context(run_dir)
        active_wiki_events = read_bus_events(run_dir, kind="research_fact")

        # Zero spoiler leakage: pass ONLY speaker attribution & show name, NEVER spoilers from later in the episode!
        attrib = str(digest.get("attribution") or ep.speaker_hint)
        subtitle = f"{format_mmss(next_start_video_t)}–{format_mmss(cur_t)} · Slide {next_slide_num} · {attrib}"
        user_prompt = (
            f"Mode: {mode_note}\n"
            f"Show & Speakers: {ep.speaker_hint}\n"
            f"Slide subtitle: {subtitle}\n"
            f"Suggested diagram archetype from System-1 gate: {g_res.answers['archetype']}\n"
            f"Max nodes allowed: {strat.max_nodes_per_slide} (3 max if stat_spotlight) | Max words per node label: {strat.max_words_per_node}\n\n"
            f"Current active slide JSON:\n{prior_json}\n\n"
            f"Verified Wikipedia facts from Research Agent:\n{verified_ctx}\n\n"
            f"Live spoken transcript for this slide ({format_mmss(next_start_video_t)}–{format_mmss(cur_t)}):\n"
            f"{slide_transcript[-2600:]}\n"
        )
        if action == "update_slide" and (strat.version in ("v6_broadcast_omni", "v7_broadcast_apex") or zenith):
            user_prompt += f"\nNewest speech since the last slide update:\n{new_utterance}\n"

        try:
            raw_spec, llm_ms = call_fast_json(
                system_prompt=strat.slides_system_prompt,
                user_prompt=user_prompt,
                model=strat.llm_model,
                max_output_tokens=950,
            )
        except Exception as e:
            print(f"[SlidesAgent] LLM error @ {format_mmss(cur_t)}: {e}", flush=True)
            continue

        spec = _parse_slide_spec(
            raw_spec,
            slide_id=slide_id,
            slide_num=next_slide_num,
            subtitle=subtitle,
            fallback_archetype=g_res.answers["archetype"],
            max_nodes=strat.max_nodes_per_slide,
        )
        if not spec.nodes:
            continue

        # Deterministic post-LLM numeric grounding firewall (catches any hallucinated number before rendering!)
        bad_nums = find_ungrounded_numbers(spec, slide_transcript, verified_ctx)
        if bad_nums:
            grounding_repairs += 1
            print(f"[SlidesAgent] Grounding guard caught ungrounded numbers {bad_nums} — repairing!", flush=True)
            try:
                repair_prompt = (
                    f"GROUNDING VIOLATION: Your JSON contained ungrounded numeric figures {bad_nums} that do NOT "
                    f"appear in the spoken transcript window or Verified Wikipedia facts below. "
                    f"Rewrite the slide JSON removing those ungrounded numbers and using ONLY facts & figures "
                    f"literally present in the text below.\n\n"
                    f"Your prior JSON:\n{json.dumps(raw_spec)}\n\n"
                    f"Verified Wikipedia facts:\n{verified_ctx}\n\n"
                    f"Spoken transcript:\n{slide_transcript[-2400:]}"
                )
                repaired_raw, rep_ms = call_fast_json(
                    system_prompt=strat.slides_system_prompt,
                    user_prompt=repair_prompt,
                    model=strat.llm_model,
                    max_output_tokens=950,
                )
                llm_ms = round(llm_ms + rep_ms, 1)
                repaired_spec = _parse_slide_spec(
                    repaired_raw,
                    slide_id=slide_id,
                    slide_num=next_slide_num,
                    subtitle=subtitle,
                    fallback_archetype=g_res.answers["archetype"],
                    max_nodes=strat.max_nodes_per_slide,
                )
                if repaired_spec.nodes:
                    spec = repaired_spec
            except Exception as e:
                print(f"[SlidesAgent] Grounding repair error: {e}", flush=True)

        if prime:
            # v9+: read every arrow against the speech; flip reversed ones, drop/neutralize unsupported claims.
            n_fixed = _verify_and_repair_edges(gate, spec, slide_transcript[-2600:], strat.cutoffs)
            if n_fixed:
                edge_repairs += n_fixed
                print(f"[SlidesAgent] Edge verifier repaired {n_fixed} edge(s) on '{spec.title}'", flush=True)

        if ambient_v10:
            # v10: verify attributed node claims against diarized speaker turns; clear/swap misattributed tags.
            claims = [
                {"id": nd.id, "speaker": nd.speaker, "claim": f"{nd.label} {nd.detail}".strip()}
                for nd in spec.nodes
                if nd.speaker
            ]
            if claims:
                try:
                    spk_res = verify_speaker_attribution(slide_transcript[-2600:], claims, gate)
                    verdicts = spk_res.get("verdicts") or {}
                    known_speakers = sorted({c["speaker"] for c in claims if c["speaker"]})
                    for nd in spec.nodes:
                        v = verdicts.get(nd.id) or {}
                        if v.get("verdict") == "swapped" and v.get("confident"):
                            other = next((s for s in known_speakers if s != nd.speaker), "")
                            nd.speaker = other
                            speaker_repairs += 1
                            _note("speaker_swap_repaired")
                        elif v.get("verdict") == "ungrounded" and v.get("confident"):
                            nd.speaker = ""
                            speaker_repairs += 1
                            _note("speaker_ungrounded_cleared")
                except Exception as e:
                    print(f"[SlidesAgent] v10 speaker verify skipped: {e}", flush=True)

        # A developed chapter can give way to a dedicated statistic or a distinct subtopic.
        # A finished stat_spotlight is never overwritten by a different archetype: it is kept and the new
        # material opens Frame N+1.
        preserve_stat = (
            action == "update_slide"
            and active_spec is not None
            and active_spec.archetype == "stat_spotlight"
            and dwell_s >= 28.0
            and spec.archetype != "stat_spotlight"
        )
        promote = False
        if ambient_v10 and active_spec is not None and action in ("new_slide", "update_slide"):
            v10_dec = explain_v10_chapter_policy(
                active_spec,
                spec,
                dwell_s,
                float(g_res.answers["p_topic_shifted"]),
                quant_bet=bool(quant_figs),
                action=action,
            )
            v10_pol = v10_dec["policy"]
            if v10_dec.get("reason"):
                _note(f"v10_{v10_dec['reason']}")
            if action == "new_slide" and v10_pol == "merge_duplicate":
                action = "update_slide"
                next_slide_num = slide_num
                next_start_video_t = slide_start_video_t
                next_speech_start_t = slide_speech_start_t
                spec.slide_id = active_spec.slide_id
                spec.slide_num = slide_num
                spec.archetype = active_spec.archetype
                spec.subtitle = f"{format_mmss(slide_start_video_t)}–{format_mmss(cur_t)} · Slide {slide_num} · {attrib}"
                slide_transcript = slice_transcript(segments, slide_speech_start_t, cur_t + 2.0)
            elif action == "update_slide":
                if v10_pol == "lock" and spec.archetype != active_spec.archetype:
                    spec.archetype = active_spec.archetype
                promote = v10_pol == "promote"
        elif prime and action == "new_slide" and active_spec is not None:
            p_policy = _prime_chapter_policy(
                active_spec,
                spec,
                dwell_s,
                action="new_slide",
                p_topic_shifted=float(g_res.answers["p_topic_shifted"]),
                quant_pivot=bool(quant_figs),
            )
            if p_policy == "merge":
                # Near-duplicate of the active chapter: fold it in as an update instead of a new frame.
                _note("near_duplicate_merge")
                print(f"[SlidesAgent] Near-duplicate '{spec.title}' merged into Slide #{slide_num} '{active_spec.title}'", flush=True)
                action = "update_slide"
                next_slide_num = slide_num
                next_start_video_t = slide_start_video_t
                next_speech_start_t = slide_speech_start_t
                spec.slide_id = active_spec.slide_id
                spec.slide_num = slide_num
                spec.archetype = active_spec.archetype
                spec.subtitle = f"{format_mmss(slide_start_video_t)}–{format_mmss(cur_t)} · Slide {slide_num} · {attrib}"
                if ambient_v10:
                    diar_slide = diarize_transcript_window(
                        segments, slide_speech_start_t, cur_t + 2.0, ep.speaker_hint,
                        initial_speaker=_carry_speaker(slide_speech_start_t),
                    )
                    slide_transcript = format_diarized_window(diar_slide) or slice_transcript(segments, slide_speech_start_t, cur_t + 2.0)
                else:
                    slide_transcript = slice_transcript(segments, slide_speech_start_t, cur_t + 2.0)
        elif action == "update_slide" and active_spec is not None:
            if prime:
                policy = _prime_chapter_policy(
                    active_spec,
                    spec,
                    dwell_s,
                    action="update_slide",
                    p_topic_shifted=float(g_res.answers["p_topic_shifted"]),
                    quant_pivot=bool(quant_figs),
                )
                if policy == "lock" and spec.archetype != active_spec.archetype:
                    spec.archetype = active_spec.archetype
                promote = policy == "promote"
            elif zenith:
                # v8: archetype hysteresis inside one chapter; preserve EVERY developed chapter on a real shift.
                policy = _zenith_chapter_policy(active_spec, spec, dwell_s)
                if policy == "lock" and spec.archetype != active_spec.archetype:
                    print(
                        f"[SlidesAgent] Archetype locked '{active_spec.title}': {spec.archetype} -> {active_spec.archetype}",
                        flush=True,
                    )
                    spec.archetype = active_spec.archetype
                promote = policy == "promote"
            else:
                promote = preserve_stat or _should_promote_chapter(active_spec, spec, dwell_s)
        if promote and active_spec is not None:
            next_slide_num += 1
            next_start_video_t = _chapter_open_start(win_start, cur_t, prime=prime, has_active=True)
            next_speech_start_t = win_start
            action = "new_slide"
            spec.slide_id = f"s{next_slide_num}"
            spec.slide_num = next_slide_num
            spec.subtitle = f"{format_mmss(next_start_video_t)}–{format_mmss(cur_t)} · Slide {next_slide_num} · {attrib}"
            slide_transcript = new_utterance
            print(
                f"[SlidesAgent] Auto-promoted chapter shift '{active_spec.title}' -> Slide #{next_slide_num} '{spec.title}' ({spec.archetype})"
                + (" [kept finished stat_spotlight]" if preserve_stat else ""),
                flush=True,
            )

        if action == "new_slide" and active_spec is not None:
            prev_win = slice_transcript(segments, slide_speech_start_t, cur_t)
            _capture_slide_milestone(active_spec, cur_t, prev_win, "final")

        # Content-matched source_badge: only a lookup from this chapter's window, or one sharing a substantive
        # word with this slide, may be cited; otherwise no Ref footer (never a stale cross-topic reference).
        ref_ev = (
            _match_chapter_ref_strict(active_wiki_events, spec, next_start_video_t)
            if zenith
            else _match_chapter_ref(active_wiki_events, spec, next_start_video_t)
        )
        spec.source_badge = _format_source_badge(ref_ev) if ref_ev else ""

        t_ex0 = time.perf_counter()
        try:
            up_res = _upsert(spec, animate=True)
        except Exception as e:
            print(f"[SlidesAgent] Excalidraw upsert error: {e}", flush=True)
            continue
        if not up_res.get("ok"):
            print(f"[SlidesAgent] Excalidraw upsert failed: {up_res.get('reason') or 'no result'}", flush=True)
            continue
        excal_ms = round((time.perf_counter() - t_ex0) * 1000.0, 1)
        total_ms = round((time.perf_counter() - t_step0) * 1000.0, 1)
        slide_num = next_slide_num
        slide_start_video_t = next_start_video_t
        slide_speech_start_t = next_speech_start_t
        active_spec = spec
        last_slide_update_video_t = cur_t

        time.sleep(0.45)  # allow Excalidraw smooth render paint
        snap_reason = "open" if action == "new_slide" else "update"
        snap = _capture_slide_milestone(spec, cur_t, slide_transcript, snap_reason)

        rec = {
            "update_num": len(updates) + 1,
            "action": action,
            "slide_num": slide_num,
            "slide_id": spec.slide_id,
            "title": spec.title,
            "archetype": spec.archetype,
            "video_t": round(cur_t, 2),
            "video_mmss": format_mmss(cur_t),
            "llm_ms": llm_ms,
            "excal_ms": excal_ms,
            "total_ms": total_ms,
            "gate": g_res.answers,
            "gate_ms": g_res.latency_ms,
            "geometry": up_res.get("geometry", {}),
            "ls_bytes": up_res.get("ls_bytes", 0),
            "user_added_preserved": up_res.get("user_added_preserved", 0),
            "user_moved_pinned": up_res.get("user_moved_pinned", 0),
            "visual_hygiene": snap["visual_hygiene"],
            "paths": snap["paths"],
        }
        updates.append(rec)
        append_bus_event(run_dir, "slide_update", rec)
        print(
            f"[SlidesAgent] {action.upper()} Slide #{slide_num} '{spec.title}' ({spec.archetype}) "
            f"@ {format_mmss(cur_t)} | llm={llm_ms}ms excal={excal_ms}ms total={total_ms}ms "
            f"geom_ok={rec['geometry'].get('clean_geometry')} hygiene={snap['visual_hygiene']['action']}",
            flush=True,
        )

    # Final snapshot of last active slide at episode window end
    if active_spec is not None:
        final_t = float((read_json_safe(clock_path) or {}).get("currentTime", ep.end_s))
        final_win = slice_transcript(segments, slide_speech_start_t, final_t)
        _capture_slide_milestone(active_spec, final_t, final_win, "final")

    # Select canonical final snapshot per unique slide_num for Vision Judge
    final_by_slide: dict[int, dict[str, Any]] = {}
    for sn in slide_snapshots:
        final_by_slide[int(sn["slide_num"])] = sn
    canonical_slides = [final_by_slide[k] for k in sorted(final_by_slide.keys())]

    geoms = [u["geometry"] for u in updates if u.get("geometry")]
    summary = {
        "agent": "slides",
        "episode_id": ep.episode_id,
        "strategy": strat.version,
        "gate_calls": gate_calls,
        "gate_errors": gate_errors,
        "grounding_repairs": grounding_repairs,
        "edge_repairs": edge_repairs,
        "speaker_repairs": speaker_repairs,
        "chapter_policy_events": policy_events,
        "primary_guest": primary_guest,
        "total_updates": len(updates),
        "unique_slides": len(canonical_slides),
        "archetypes_used": [s["archetype"] for s in canonical_slides],
        "mean_total_ms": round(sum(u["total_ms"] for u in updates) / len(updates), 1) if updates else 0.0,
        "p95_total_ms": round(sorted(u["total_ms"] for u in updates)[max(0, math.ceil(0.95 * len(updates)) - 1)], 1) if updates else 0.0,
        "zero_overlap_rate": round(sum(1 for g in geoms if g.get("overlap_pairs", 0) == 0) / len(geoms), 3) if geoms else None,
        "zero_crossing_rate": round(
            sum(not (g["arrow_box_crossings"] or g["arrow_arrow_crossings"] or g["arrowhead_collisions"]) for g in geoms)
            / len(geoms), 3
        ) if geoms else None,
        "zero_overflow_rate": round(sum(1 for g in geoms if g.get("frame_overflows", 0) == 0) / len(geoms), 3) if geoms else None,
        "mean_relational_ratio": round(sum(g.get("relational_ratio", 0.0) for g in geoms) / len(geoms), 2) if geoms else 0.0,
        "mean_words_per_node": round(sum(g.get("avg_words_per_node", 0.0) for g in geoms) / len(geoms), 2) if geoms else 0.0,
        "hygiene_checks_run": len(hygiene_checks),
        "hygiene_pass_rate": round(
            sum(1 for h in hygiene_checks if h.get("action") == "pass") / len(hygiene_checks), 3
        ) if hygiene_checks else None,
        "canonical_slides": canonical_slides,
        "updates": updates,
    }
    (run_dir / "slides_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[SlidesAgent] Finished: {len(canonical_slides)} slides, {len(updates)} updates, "
        f"mean={summary['mean_total_ms']}ms, clean_geom={summary['zero_overlap_rate']}/{summary['zero_crossing_rate']}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--episode", required=True, choices=list(EPISODES.keys()))
    ap.add_argument("--strategy", required=True)
    ap.add_argument("--host", default="waffle")
    args = ap.parse_args()
    run_slides_agent(
        run_dir=pathlib.Path(args.run_dir),
        episode_id=args.episode,
        strategy_ref=args.strategy,
        host=args.host,
    )


if __name__ == "__main__":
    main()
