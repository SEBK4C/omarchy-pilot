"""
v10_ambient_room chapter policy and YouTube frame check (track T9).

Two v9 eval failures this module fixes:

1. `v9_veritasium_eval` (critics 62.45 / 50.50): Slide 3 opened at 12:50 on Groves' security ban and then took
   four in-place updates in 80 s ("Dissertation Crisis" -> "Post-War Academic Exile" -> "Academic Exile" ->
   "...and Departure"). Each update replaced the nodes, so the Groves/Manhattan Project chain and the HUAC
   chain were erased and the canonical board kept only the weakest, last version. v9 never promoted because
   every update came either before 30 s of dwell or with a weak topic-shift probability, and the later titles
   shared enough words ("Academic Exile") to trigger the archetype lock.

   `v10_chapter_policy` adds the anti-overwrite rule: an update that would erase more than half of the active
   slide's substantive nodes, after >= 22 s on air, with title word overlap < 0.65, opens a new slide instead.
   A second, stricter rule covers a short-lived but complete chapter (>= 14 s, >= 75 % of nodes erased,
   title overlap < 0.35, topic-shift p >= 0.40). Both thresholds were set from this one failure; they are a
   starting point, checked by replay, not tuned on held-out data.

2. YouTube mid-roll ads and dead players in canonical captures (`clock.json` said `isAd=false` while the
   pane showed a German "Trader Webinar" ad, a Deutsche Bahn "Sponsored · 1 of 2" ad, a black reload
   skeleton or the "Something went wrong" card). `detect_youtube_ad_or_broken_frame` checks the pixels: the
   ad progress bar is YouTube yellow (#FFCC00) and starts at the player's left edge, the error card is a
   flat dark grey with a little white text, a dead frame is flat black. Anything it cannot settle from
   pixels goes to an optional Gemini Decision 1 `choice` with an `other` exit and a cutoff.

The v9 helpers (title/takeaway overlap, near-duplicate) are re-implemented here so `slides_agent.py` can
import this module without a cycle; `tests/test_v10_diarization.py` checks they agree with the v9 ones.
"""
from __future__ import annotations

import base64
import io
import re
import time
from typing import Any

from PIL import Image

# ---------------------------------------------------------------------------------------------------------
# Chapter policy
# ---------------------------------------------------------------------------------------------------------

ANTI_OVERWRITE_MIN_DWELL_S = 22.0
ANTI_OVERWRITE_MIN_REPLACEMENT = 0.50  # strictly more than half: at exactly 0.50, replay over-split Huberman
ANTI_OVERWRITE_MAX_TITLE_OVERLAP = 0.65
FULL_TURNOVER_MIN_DWELL_S = 14.0
FULL_TURNOVER_MIN_REPLACEMENT = 0.75
FULL_TURNOVER_MAX_TITLE_OVERLAP = 0.35
FULL_TURNOVER_MIN_P_SHIFT = 0.40
NEAR_DUPLICATE_WINDOW_S = 32.0      # v9 anti-over-split: never split on a restatement this early
WEAK_SHIFT_P = 0.35
WEAK_SHIFT_DWELL_S = 32.0
LOCK_TITLE_OVERLAP = 0.55           # v8 archetype hysteresis
MIN_PROTECTED_NODES = 2             # fewer substantive nodes than this: nothing worth protecting yet
NODE_KEPT_OVERLAP = 0.5             # a draft node keeps an active node when it shares >= half its words

_TITLE_STOP = {"the", "a", "an", "of", "and", "or", "in", "to", "for", "on", "vs", "ai"}


def _title_words(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (t or "").lower()) if len(w) > 2 and w not in _TITLE_STOP}


def title_word_overlap(a: str, b: str) -> float:
    """v9 `_title_word_overlap`: Jaccard of title words; 1.0 when either title has none."""
    wa, wb = _title_words(a), _title_words(b)
    if not wa or not wb:
        return 1.0
    return len(wa & wb) / max(1, len(wa | wb))


def _substantive_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) >= 4}


def takeaway_overlap(a: str, b: str) -> float:
    wa, wb = _substantive_words(a), _substantive_words(b)
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / max(1, len(wa | wb))


def node_label_overlap(active: Any, draft: Any) -> float:
    wa = {w for n in active.nodes for w in re.findall(r"[a-z0-9]+", (n.label or "").lower()) if len(w) >= 4}
    wb = {w for n in draft.nodes for w in re.findall(r"[a-z0-9]+", (n.label or "").lower()) if len(w) >= 4}
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / max(1, len(wa | wb))


def is_near_duplicate(active: Any, draft: Any) -> bool:
    """v9: the draft restates the active chapter (same title words or same takeaway)."""
    title_dup = bool(_title_words(active.title)) and bool(_title_words(draft.title)) and (
        title_word_overlap(active.title, draft.title) >= 0.45
    )
    return title_dup or takeaway_overlap(active.takeaway, draft.takeaway) >= 0.42


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def _node_words(node: Any) -> set[str]:
    text = f"{getattr(node, 'label', '')} {getattr(node, 'detail', '')}".lower().replace("'s", "")
    return {_stem(w) for w in re.findall(r"[a-z]+|\d+(?:\.\d+)?", text) if len(w) >= 4 or w[:1].isdigit()}


def node_replacement_ratio(active: Any, draft: Any) -> float:
    """
    Share of the active slide's substantive nodes (>= 2 content words) that no draft node keeps.

    A draft node keeps an active node when it shares at least half of the shorter node's words (stemmed,
    label + detail). Fewer than `MIN_PROTECTED_NODES` substantive nodes: 0.0, nothing to protect yet.
    """
    protected = [w for w in (_node_words(n) for n in active.nodes) if len(w) >= 2]
    if len(protected) < MIN_PROTECTED_NODES:
        return 0.0
    kept_by = [_node_words(n) for n in draft.nodes]
    erased = 0
    for a in protected:
        best = max((len(a & b) / max(1, min(len(a), len(b))) for b in kept_by if b), default=0.0)
        erased += best < NODE_KEPT_OVERLAP
    return erased / len(protected)


def _zenith_promote(active: Any, draft: Any, dwell_s: float, title_ov: float) -> bool:
    """v8 `_zenith_chapter_policy` promote branch (a developed chapter on a real shift)."""
    return dwell_s >= 30.0 and len(active.nodes) >= 3 and (
        title_ov < 0.35
        or (node_label_overlap(active, draft) < 0.32 and title_ov < 0.48)
        or (active.archetype == "stat_spotlight" and draft.archetype != "stat_spotlight")
        or (draft.archetype == "stat_spotlight" and bool(draft.hero_stat)
            and active.archetype != "stat_spotlight" and dwell_s >= 36.0)
    )


def explain_v10_chapter_policy(
    active: Any,
    draft: Any,
    dwell_s: float,
    p_topic_shifted: float,
    quant_bet: bool = False,
    *,
    action: str = "update_slide",
) -> dict[str, Any]:
    """`v10_chapter_policy` plus the reason and the numbers behind it (for `chapter_policy_events` logs)."""
    title_ov = title_word_overlap(active.title, draft.title)
    replacement = node_replacement_ratio(active, draft)
    # v9's guard counts a shared title as a restatement. v10 only does so when the draft also keeps the
    # content: "Bohm's Post-War Academic Exile" -> "Bohm's Academic Exile" replaced 2 of 3 nodes (HUAC ->
    # Oppenheimer's advice) and is a new beat, not a duplicate. A shared takeaway is still a duplicate.
    takeaway_dup = takeaway_overlap(active.takeaway, draft.takeaway) >= 0.42
    near_dup = dwell_s < NEAR_DUPLICATE_WINDOW_S and (
        takeaway_dup or (is_near_duplicate(active, draft) and replacement < ANTI_OVERWRITE_MIN_REPLACEMENT)
    )
    weak_shift = p_topic_shifted < WEAK_SHIFT_P and dwell_s < WEAK_SHIFT_DWELL_S  # v9: no early weak promotion
    info = {"title_overlap": round(title_ov, 3), "node_replacement": round(replacement, 3),
            "near_duplicate": near_dup, "dwell_s": round(float(dwell_s), 1),
            "p_topic_shifted": round(float(p_topic_shifted), 4), "action": action}

    def out(policy: str, reason: str) -> dict[str, Any]:
        return {"policy": policy, "reason": reason, **info}

    if quant_bet:
        return out("promote", "quant_bet")
    if near_dup:
        return out("merge_duplicate", "near_duplicate")
    if action == "new_slide":
        # The pre-LLM gate (`_prime_gate_action`) already downgraded weak-evidence splits; v9 parity.
        return out("promote", "gate_new_slide")
    if (
        dwell_s >= ANTI_OVERWRITE_MIN_DWELL_S
        and replacement > ANTI_OVERWRITE_MIN_REPLACEMENT
        and title_ov < ANTI_OVERWRITE_MAX_TITLE_OVERLAP
    ):
        return out("promote", "anti_overwrite")
    if (
        dwell_s >= FULL_TURNOVER_MIN_DWELL_S
        and replacement >= FULL_TURNOVER_MIN_REPLACEMENT
        and title_ov < FULL_TURNOVER_MAX_TITLE_OVERLAP
        and p_topic_shifted >= FULL_TURNOVER_MIN_P_SHIFT
    ):
        return out("promote", "full_turnover")
    if title_ov >= LOCK_TITLE_OVERLAP and active.archetype != "stat_spotlight":
        return out("lock", "archetype_hysteresis")
    if _zenith_promote(active, draft, dwell_s, title_ov) and not weak_shift:
        return out("promote", "chapter_shift")
    return out("keep", "in_place_update")


def v10_chapter_policy(
    active: Any,
    draft: Any,
    dwell_s: float,
    p_topic_shifted: float,
    quant_bet: bool = False,
    *,
    action: str = "update_slide",
) -> str:
    """
    v10 chapter decision for a draft slide against the slide on air. Returns one of:

    - `"promote"`: open the draft as a NEW slide (the active slide stays as it is).
    - `"lock"`: update in place but keep the active archetype (v8 hysteresis).
    - `"keep"`: update in place.
    - `"merge_duplicate"`: the draft restates the active chapter within 32 s; fold it in as an update and
      never open a new slide for it (v9 anti-over-split).

    Order: a new headline figure (`quant_bet`) always promotes; then the near-duplicate guard; then a gate
    `new_slide` promotes (weak-evidence splits were already downgraded before the LLM call, as in v9). For
    updates: the anti-overwrite rule (>= 22 s, > 50 % of substantive nodes erased, title overlap < 0.65), the
    full-turnover rule (>= 14 s, >= 75 % erased, title overlap < 0.35, p >= 0.40), the archetype lock
    (title overlap >= 0.55), then v8's developed-chapter promotion unless the shift evidence is weak.
    `active` and `draft` are `SlideSpec`s (anything with `title`, `takeaway`, `archetype`, `hero_stat`, `nodes`).
    """
    return explain_v10_chapter_policy(active, draft, dwell_s, p_topic_shifted, quant_bet, action=action)["policy"]


# ---------------------------------------------------------------------------------------------------------
# YouTube ad / broken-frame check
# ---------------------------------------------------------------------------------------------------------

YOUTUBE_FRAME_VERDICTS = ("live_episode", "commercial_ad", "error_or_loading", "black_or_blank")
YOUTUBE_FRAME_CUTOFF = 0.70        # starting value; not tuned on labeled frames yet
VISUAL_DECISIVE = 0.85             # visual verdicts at or above this skip the model call

YOUTUBE_FRAME_QUESTIONS: dict[str, Any] = {
    "youtube_frame": {
        "type": "choice",
        "instructions": "Which option matches what the YouTube video player area in this screenshot is showing?",
        "criteria": {
            "black_or_blank": "The player area is a flat black, grey or white surface with no picture and no text.",
            "commercial_ad": (
                "A commercial plays instead of the episode: a 'Sponsored' or 'Gesponsert' label, an ad counter "
                "such as '1 of 2', a 'Skip' or 'Skip Ad' button, a 'Learn more' or 'Visit site' button, an "
                "advertiser card, or a yellow ad progress bar."
            ),
            "error_or_loading": (
                "The player shows an error message such as 'Something went wrong. Refresh or try again later', "
                "a buffering spinner, or a loading skeleton instead of the episode."
            ),
            "live_episode": (
                "The episode itself is playing or paused on a real picture. A small 'Includes paid promotion' "
                "chip on top of the episode still counts as the episode."
            ),
            "other": "No YouTube player is visible, or the player shows something else.",
        },
    },
}

_AD_YELLOW = (255, 204, 0)  # YouTube's ad progress bar


def _is_ad_yellow(p: tuple[int, ...]) -> bool:
    r, g, b = p[0], p[1], p[2]
    return r >= 225 and 165 <= g <= 230 and b <= 70


def youtube_player_region(img: Image.Image) -> tuple[int, int, int, int]:
    """
    Player box inside a stage capture. A portrait pane is the whole watch page (header, player, title,
    comments), with the player from ~5 % to ~56 % of the height on the stage's 941x1059 pane; a landscape
    image is taken as the player itself.
    """
    w, h = img.size
    if h < 0.9 * w:
        return (0, 0, w, h)
    top, bottom = int(round(0.045 * h)), int(round(0.565 * h))
    # The light-theme page is white below the player: its first all-white row is the player's bottom edge.
    rgb = img.convert("RGB")
    px = rgb.load()
    xs = range(0, w, 4)
    for y in range(int(0.25 * h), int(0.70 * h)):
        white = sum(1 for x in xs if min(px[x, y][:3]) >= 245)
        if white >= 0.97 * len(xs):
            bottom = y
            break
    return (0, top, w, bottom)


def _find_ad_bar(player: Image.Image) -> dict[str, Any] | None:
    """A thin #FFCC00 bar that starts at the player's left edge (the ad progress bar)."""
    w, h = player.size
    px = player.load()
    min_len = max(12, int(0.012 * w))
    max_thick = max(8, int(0.015 * h))
    left = range(0, max(3, int(0.01 * w)))
    rows = [y for y in range(h) if any(_is_ad_yellow(px[x, y]) for x in left)]
    if not rows:
        return None
    # group consecutive rows into bars
    bars: list[list[int]] = [[rows[0]]]
    for y in rows[1:]:
        if y - bars[-1][-1] <= 1:
            bars[-1].append(y)
        else:
            bars.append([y])
    for bar in bars:
        if len(bar) > max_thick:
            continue  # a tall yellow shape at the edge, not a progress bar
        y = bar[len(bar) // 2]
        x = 0
        while x < w and _is_ad_yellow(px[x, y]):
            x += 1
        if x >= min_len:
            return {"y": y, "length_px": x, "thickness_px": len(bar), "fraction": round(x / w, 3)}
    return None


def _luma_stats(player: Image.Image) -> dict[str, float]:
    g = player.convert("L")
    if g.width > 480:
        g = g.resize((480, max(1, int(round(g.height * 480 / g.width)))), Image.Resampling.BILINEAR)
    hist = g.histogram()
    n = max(1, sum(hist))
    mode = max(range(256), key=lambda i: hist[i])
    near = sum(hist[max(0, mode - 6): mode + 7]) / n
    return {
        "mean": round(sum(i * c for i, c in enumerate(hist)) / n, 2),
        "mode": mode,
        "near_mode": round(near, 4),
        "dark": round(sum(hist[:40]) / n, 4),
        "bright": round(sum(hist[200:]) / n, 5),
    }


def _visual_verdict(player: Image.Image) -> tuple[str, float, dict[str, Any]]:
    stats = _luma_stats(player)
    bar = _find_ad_bar(player)
    feats: dict[str, Any] = {**stats, "ad_bar": bar}
    if bar:
        return "commercial_ad", 0.95, feats
    flat = stats["near_mode"]
    if flat >= 0.97 and stats["bright"] < 0.0005:
        return "black_or_blank", 0.95, feats                     # flat black / grey / white, nothing on it
    if stats["mode"] >= 15 and stats["mode"] <= 75 and flat >= 0.85 and 0.001 <= stats["bright"] <= 0.10:
        return "error_or_loading", 0.88, feats                   # flat dark grey card with a little white text
    if stats["mode"] < 15 and flat >= 0.90:
        # black with a spinner, glyph or player controls; a dark scene with captions looks the same
        return "error_or_loading", 0.65, feats
    return "live_episode", 0.5, feats                            # pixels cannot confirm a live picture


def detect_youtube_ad_or_broken_frame(
    img: Image.Image,
    gate: Any = None,
    *,
    player_box: tuple[int, int, int, int] | None = None,
    cutoff: float = YOUTUBE_FRAME_CUTOFF,
    timeout: float = 12.0,
) -> dict[str, Any]:
    """
    Is the YouTube pane showing the episode, an ad, an error/loading state or nothing?

    Pixels first: the yellow ad progress bar, a flat dark-grey error card or a flat black frame settle it
    without a model call (`source="visual"`). Otherwise, with a `gate` (`GeminiDecisionGateClient` or anything
    with `call_raw(input, questions, timeout=)`), one Gemini Decision 1 `choice` on the player crop decides at
    `cutoff`; `other` or a low-confidence answer means `needs_review`. Without a gate the visual verdict
    stands, and `needs_review` is set when it is below `VISUAL_DECISIVE`.

    Returns `{"verdict", "is_live", "is_ad", "is_broken", "needs_review", "confidence", "source", "visual",
    "model", "latency_ms", "error"}`. `verdict` is one of `YOUTUBE_FRAME_VERDICTS` or `"review"`.
    A failed model request is reported in `error` with verdict `review`; it never falls back silently.
    """
    t0 = time.perf_counter()
    im = img.convert("RGB")
    box = player_box or youtube_player_region(im)
    player = im.crop(box)
    v_label, v_conf, feats = _visual_verdict(player)
    feats["player_box"] = list(box)
    out: dict[str, Any] = {"verdict": v_label, "confidence": v_conf, "source": "visual", "visual": feats,
                           "model": None, "error": None, "needs_review": False}

    if v_conf >= VISUAL_DECISIVE or gate is None:
        out["needs_review"] = v_conf < VISUAL_DECISIVE
    else:
        small = player
        if small.width > 960:
            small = small.resize((960, int(round(small.height * 960 / small.width))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        small.save(buf, format="JPEG", quality=82)
        blocks = [
            {"type": "text", "text": "Screenshot of a YouTube video player."},
            {"type": "image", "data": base64.b64encode(buf.getvalue()).decode("ascii"), "mime_type": "image/jpeg"},
        ]
        try:
            raw, _ms = gate.call_raw(blocks, YOUTUBE_FRAME_QUESTIONS, timeout=timeout)
            ans = ((raw or {}).get("answers") or {}).get("youtube_frame") or {}
            choice = str(ans.get("choice") or "")
            probs = ans.get("probabilities") or {}
            conf = float(ans.get("confidence", probs.get(choice, 0.0)) or 0.0)
            out["model"] = {"choice": choice, "confidence": round(conf, 4), "model": getattr(gate, "model", None)}
            out["source"] = "visual+model"
            if choice in YOUTUBE_FRAME_VERDICTS and conf >= cutoff:
                out.update(verdict=choice, confidence=round(conf, 4))
            else:
                out.update(verdict="review", confidence=round(conf, 4), needs_review=True)
        except Exception as e:  # explicit review path for outages
            out.update(verdict="review", needs_review=True, error=f"{type(e).__name__}: {str(e)[:200]}")

    verdict = out["verdict"]
    out["is_live"] = verdict == "live_episode" and not out["needs_review"]
    out["is_ad"] = verdict == "commercial_ad"
    out["is_broken"] = verdict in ("error_or_loading", "black_or_blank")
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return out


# ---------------------------------------------------------------------------------------------------------
# Strategy config
# ---------------------------------------------------------------------------------------------------------

V10_SLIDES_PROMPT_RULES = (
    "\n28. SPEAKER LABELS: every transcript line starts with [Speaker] or [Speaker (est.)]. Credit each node to "
    "the labeled speaker. A host's question, hypothetical or analogy is never the guest's claim: when the guest "
    "rejects it ('No, of course not'), draw the host's claim and the guest's objection as two nodes. Never put a "
    "name on an [Other panelist] line; use 'Panelist'.\n"
    "29. CONCESSIONS: a line marked (concedes) is a concession ('I shouldn't have said never', 'In the face of "
    "new evidence'). Keep it as its own node for that speaker; never drop it to make the slide tidier.\n"
    "30. NEVER ERASE A BEAT: an update keeps every node from the slide on air that is still true and adds the new "
    "beat. When the new speech is a different episode of the story (a new person, institution, place or year), "
    "start a new chapter title instead of rewriting the old one."
)

V10_POLICY_PARAMS: dict[str, Any] = {
    "anti_overwrite_min_dwell_s": ANTI_OVERWRITE_MIN_DWELL_S,
    "anti_overwrite_min_replacement": ANTI_OVERWRITE_MIN_REPLACEMENT,
    "anti_overwrite_max_title_overlap": ANTI_OVERWRITE_MAX_TITLE_OVERLAP,
    "full_turnover_min_dwell_s": FULL_TURNOVER_MIN_DWELL_S,
    "full_turnover_min_replacement": FULL_TURNOVER_MIN_REPLACEMENT,
    "full_turnover_max_title_overlap": FULL_TURNOVER_MAX_TITLE_OVERLAP,
    "full_turnover_min_p_shift": FULL_TURNOVER_MIN_P_SHIFT,
    "near_duplicate_window_s": NEAR_DUPLICATE_WINDOW_S,
    "weak_shift_p": WEAK_SHIFT_P,
    "lock_title_overlap": LOCK_TITLE_OVERLAP,
    "youtube_frame_cutoff": YOUTUBE_FRAME_CUTOFF,
    "visual_decisive": VISUAL_DECISIVE,
}


def build_v10_strategy_overrides(base: Any = None) -> dict[str, Any]:
    """
    `StrategyConfig` field overrides for `V10_AMBIENT_ROOM = dataclasses.replace(V9_BROADCAST_PRIME, **overrides)`.

    `base` is the strategy v10 extends (default: `prompts.V9_BROADCAST_PRIME`, imported lazily so `prompts.py`
    can import this module). Only `StrategyConfig` fields are returned; the policy thresholds live in
    `V10_POLICY_PARAMS`.
    """
    if base is None:
        from .prompts import V9_BROADCAST_PRIME as base  # noqa: N811
    return {
        "version": "v10_ambient_room",
        "description": (
            "Ambient room: v9 plus speaker-diarized transcript windows ([Speaker] labels from `>>`/`- ` markers, "
            "question/answer and direct-address cues) with a batched System-1 speaker-attribution check, the "
            ">= 50 % node-turnover anti-overwrite chapter split, and a pixel + System-1 YouTube ad / dead-player "
            "check before every canonical capture."
        ),
        "poll_interval_video_s": float(base.poll_interval_video_s),
        "min_slide_dwell_video_s": ANTI_OVERWRITE_MIN_DWELL_S,
        "cutoffs": {
            **dict(base.cutoffs),
            "speaker_attribution": 0.70,
            "youtube_frame": YOUTUBE_FRAME_CUTOFF,
        },
        "slides_system_prompt": (base.slides_system_prompt or "") + V10_SLIDES_PROMPT_RULES,
    }
