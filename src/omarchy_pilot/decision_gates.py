"""
System-1 Calibrated Decision Gates for Real-Time Multi-Agent Stage Control.

Follows all 5 rules of the `decision-models` skill (verified by `decision_lint.py`):
  1. Every `choice` question has an exit (`other`, or `unsupported` for edge polarity), routed safely
     to skip/review.
  2. Sends only minimal structured context needed per judgment; arithmetic stays in Python.
  3. Atomic `noul` & `choice` questions with explicit true/false definitions — zero "what next?" asks.
  4. Tuned confidence cutoffs with explicit review/skip path; never silently falls back across backends.
  5. Untrusted transcript/web input never directly overrides deterministic policy bounds.

Backend: Gemini Decision 1 (`gemini-decision-1` over Google REST `/v1beta/decisions`, ~266 ms, 0 output tokens).
"""
from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from PIL import Image

GEMINI_DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
GEMINI_DECISION_MODEL = "gemini-decision-1"

# ---------------------------------------------------------------------------
# Atomic question sets (linted with decision_lint.py)
# ---------------------------------------------------------------------------

DIALECTIC_QUESTIONS: dict[str, Any] = {
    "has_substance": {
        "type": "noul",
        "instructions": (
            "Does the new spoken transcript segment contain a substantive claim, argument, "
            "mechanism, concrete fact, statistic, or counterpoint worth sketching on a slide? "
            "Answer yes if it introduces a concrete idea, causal mechanism, empirical statistic, "
            "comparison, objection, or synthesis that adds meaning for the audience; answer no "
            "for small talk, greetings, subscribe plugs, sponsor reads, filler ('yeah', 'totally'), "
            "or exact repetition with zero new information."
        ),
    },
    "topic_shifted": {
        "type": "noul",
        "instructions": (
            "Should this new spoken segment start a NEW slide chapter instead of updating the "
            "current slide title? Answer yes if the speakers moved to a different sub-topic, "
            "a new interview question, a distinct category/risk/study, or a new phase of the "
            "argument that does not accurately fit under the current slide title (even if still "
            "within the same broader podcast theme); answer no if they are still explaining, "
            "elaborating on, or giving direct evidence for the exact topic named in the current slide title."
        ),
    },
    "archetype": {
        "type": "choice",
        "instructions": "Which visual diagram archetype best fits the logical structure of this segment?",
        "criteria": {
            "dialectic": "Two opposing views, thesis vs counterpoint, myth vs reality, or a tension and synthesis.",
            "causal_chain": "Step-by-step cause-and-effect mechanism, process, or chain of consequences.",
            "stat_spotlight": "Centers on a striking quantitative figure, percentage, study sample size, or numeric comparison.",
            "comparison_matrix": "Side-by-side comparison of two distinct categories (e.g. biological vs digital, tool vs agent).",
            "concept_map": "Defining one central concept with multiple facets, examples, or properties.",
            "other": "Conversational banter, sponsor read, or unclear structure not suited for a slide.",
        },
    },
}

RESEARCH_QUESTIONS: dict[str, Any] = {
    "needs_lookup": {
        "type": "noul",
        "instructions": (
            "Does the new spoken transcript mention a concrete named entity, scientific concept, "
            "clinical study, historical event, or verifiable factual claim that a Wikipedia article "
            "would usefully clarify or fact-check for the viewer? Answer yes if it mentions a specific "
            "person, study/dataset, medical or technical concept, historical invention, or empirical "
            "claim that can be grounded in an encyclopedia entry; answer no for vague personal anecdotes, "
            "banter, sponsor reads, or topics already covered by the currently displayed Wikipedia article."
        ),
    },
    "lookup_kind": {
        "type": "choice",
        "instructions": "What category of encyclopedic reference best matches the spoken reference?",
        "criteria": {
            "scientific_concept": "Biological, neurological, medical, AI, or physical mechanism or disorder.",
            "study_or_dataset": "Named cohort, dataset, clinical trial, or empirical statistic (e.g. UK Biobank).",
            "historical_event": "Historical revolution, technology, or milestone (e.g. printing press, AlphaGo).",
            "person_or_org": "Named researcher, public figure, university, or institution.",
            "other": "No concrete encyclopedic entity or already displayed.",
        },
    },
}

VISUAL_HYGIENE_QUESTIONS: dict[str, Any] = {
    "pane_clean": {
        "type": "noul",
        "instructions": (
            "Is the primary content in this screenshot unobstructed and well-framed, showing the real "
            "video picture, article text, or diagram canvas? Answer yes only if the main video picture, "
            "article subject/portrait/fact, or diagram canvas fills the viewport cleanly. Answer no if "
            "the pane shows any of these: a CAPTCHA, reCAPTCHA, 'I'm not a robot' checkbox, or an "
            "'unusual traffic' / 'verify you are human' bot-check page; a Wikimedia or Wikipedia "
            "donation / fundraising banner; a cookie or consent banner, modal wall, or sign-in prompt; "
            "a YouTube 'Something went wrong' error card or any other video player error message; a "
            "pre-roll or mid-roll video advertisement (a 'Skip' button, 'Sponsored' label, or ad "
            "countdown counts as an ad); a black, grey, or white loading screen, spinner, or skeleton "
            "with no real picture or text yet; or excessive navigation header chrome pushing the real "
            "content out of view."
        ),
    },
    "text_legible": {
        "type": "noul",
        "instructions": (
            "Are the visible text, headings, and diagram boxes clearly separated, easy to read, and "
            "framed inside the viewport without overlapping text, clipped boxes, or toolbars "
            "covering slide headings? Answer yes if text is crisp, unclipped, and separated; answer no "
            "if boxes overlap text, words are cut off, or toolbars/overlays cover content."
        ),
    },
}

# Edge polarity (v9): one `choice` per drawn arrow, every arrow of a slide in ONE request. `{src}`,
# `{label}` and `{dst}` are filled in per edge by `verify_slide_edges`.
# The exit is `unsupported` (rejected, unclear or never said) and it is not named `other`: the three
# verdict names are the contract with the slides agent. Exact ties go to the first key, `accurate`,
# so a verdict only counts as `confident` at or above DEFAULT_CUTOFFS["edge_polarity"].
EDGE_POLARITY_QUESTIONS: dict[str, Any] = {
    "edge_polarity": {
        "type": "choice",
        "instructions": (
            "Which option matches what the spoken transcript says about the relationship drawn as a "
            'diagram arrow from "{src}" to "{dst}" with the label "{label}"?'
        ),
        "criteria": {
            "accurate": 'The speakers state this relationship in the drawn direction: "{src}" {label} "{dst}".',
            "reversed": 'The speakers state it in the opposite direction: "{dst}" {label} "{src}".',
            "unsupported": (
                "The speakers reject this relationship, or the transcript leaves it unclear or never states it."
            ),
        },
    },
}
EDGE_VERDICTS = ("accurate", "reversed", "unsupported")
MAX_EDGES_PER_CALL = 6            # one ~250 ms request per slide; further edges are reported `unchecked`
EDGE_LABEL_MAX_CHARS = 80
EDGE_TRANSCRIPT_MAX_CHARS = 6000  # ~1500 tokens, the most recent part of the slide's window

# Tunable cutoffs (updated by recursive self-improvement iterations)
DEFAULT_CUTOFFS = {
    "has_substance": 0.65,
    "topic_shifted": 0.68,
    "archetype": 0.45,
    "needs_lookup": 0.68,
    "lookup_kind": 0.45,
    "pane_clean": 0.75,
    "text_legible": 0.72,
    "edge_polarity": 0.60,  # starting value, not tuned on labeled edges yet
}


def _edge_text(value: Any) -> str:
    """One bounded line of plain text that can sit inside a quoted question."""
    return " ".join(str(value or "").split()).replace('"', "'")[:EDGE_LABEL_MAX_CHARS].strip()


def resolve_gemini_decisions_key() -> str:
    env_key = os.environ.get("GEMINI_DECISIONS_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if env_key:
        return env_key.strip()
    out = subprocess.check_output(["vault-secret", "get", "AGENT-GEMINI-DECISIONS-APIKEY"], text=True).strip()
    if not out:
        raise RuntimeError("AGENT-GEMINI-DECISIONS-APIKEY is empty")
    return out


@dataclass
class GateTrace:
    gate: str
    action: str
    latency_ms: float
    model: str
    answers: dict[str, Any]
    cutoffs: dict[str, float]


class GeminiDecisionGateClient:
    """Explicit Gemini Decision 1 REST client (0 output tokens, sub-second calibrated decisions)."""

    def __init__(self, api_key: str | None = None, model: str = GEMINI_DECISION_MODEL):
        self.api_key = api_key or resolve_gemini_decisions_key()
        self.model = model

    def _call(self, input_payload: Any, questions: dict[str, Any], timeout: float = 15) -> tuple[dict[str, Any], float]:
        url = f"{GEMINI_DECISIONS_URL}?key={self.api_key}"
        body = {
            "model": self.model,
            "input": input_payload,
            "questions": questions,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Gemini Decision 1 HTTP {e.code}: {err[:300]}") from e
        ms = (time.perf_counter() - t0) * 1000.0
        return data, ms

    def call_raw(self, input_payload: Any, questions: dict[str, Any], timeout: float = 20) -> tuple[dict[str, Any], float]:
        """Public raw decision API entry point for extension modules (e.g. `web_obstructions`)."""
        return self._call(input_payload, questions, timeout=timeout)

    def evaluate_dialectic(
        self,
        *,
        current_slide_title: str,
        current_node_count: int,
        seconds_on_slide: float,
        new_utterance: str,
        cutoffs: dict[str, float] | None = None,
    ) -> GateTrace:
        c = {**DEFAULT_CUTOFFS, **(cutoffs or {})}
        # Policy invariant: first slide always opens once substance appears
        text_in = (
            f"Current slide title: {current_slide_title or '(none yet)'}\n"
            f"New spoken segment:\n{new_utterance.strip()[:1400]}"
        )
        raw, ms = self._call(text_in, DIALECTIC_QUESTIONS)
        ans = raw.get("answers") or {}
        p_sub = float((ans.get("has_substance") or {}).get("noul", 0.0))
        p_shift = float((ans.get("topic_shifted") or {}).get("noul", 0.0))
        arch_ans = ans.get("archetype") or {}
        arch = str(arch_ans.get("choice", "other"))
        arch_conf = float(arch_ans.get("confidence", 0.0))

        # Deterministic policy in Python (never delegated to the model)
        if p_sub < c["has_substance"] or arch == "other":
            action = "skip"
        elif not current_slide_title:
            action = "new_slide"
        elif current_node_count >= 7 and seconds_on_slide >= 18.0:
            # Deterministic slide-overflow guard so no slide becomes cluttered
            action = "new_slide"
        elif p_shift >= c["topic_shifted"] and seconds_on_slide >= 16.0:
            action = "new_slide"
        else:
            action = "update_slide"

        chosen_arch = arch if (arch != "other" and arch_conf >= c["archetype"]) else "dialectic"
        return GateTrace(
            gate="dialectic",
            action=action,
            latency_ms=round(ms, 1),
            model=self.model,
            answers={
                "p_substance": round(p_sub, 4),
                "p_topic_shifted": round(p_shift, 4),
                "archetype": chosen_arch,
                "archetype_raw": arch,
                "archetype_conf": round(arch_conf, 4),
            },
            cutoffs={"has_substance": c["has_substance"], "topic_shifted": c["topic_shifted"]},
        )

    def evaluate_research(
        self,
        *,
        current_wiki_title: str,
        recent_wiki_titles: list[str],
        new_utterance: str,
        cutoffs: dict[str, float] | None = None,
    ) -> GateTrace:
        c = {**DEFAULT_CUTOFFS, **(cutoffs or {})}
        text_in = (
            f"Currently displayed Wikipedia article: {current_wiki_title or '(none)'}\n"
            f"Recently shown articles: {', '.join(recent_wiki_titles[-4:]) or '(none)'}\n"
            f"New spoken segment:\n{new_utterance.strip()[:1400]}"
        )
        raw, ms = self._call(text_in, RESEARCH_QUESTIONS)
        ans = raw.get("answers") or {}
        p_need = float((ans.get("needs_lookup") or {}).get("noul", 0.0))
        kind_ans = ans.get("lookup_kind") or {}
        kind = str(kind_ans.get("choice", "other"))
        kind_conf = float(kind_ans.get("confidence", 0.0))

        if p_need >= c["needs_lookup"] and kind != "other" and kind_conf >= c["lookup_kind"]:
            action = "lookup"
        else:
            action = "hold"

        return GateTrace(
            gate="research",
            action=action,
            latency_ms=round(ms, 1),
            model=self.model,
            answers={
                "p_needs_lookup": round(p_need, 4),
                "lookup_kind": kind,
                "lookup_kind_conf": round(kind_conf, 4),
            },
            cutoffs={"needs_lookup": c["needs_lookup"], "lookup_kind": c["lookup_kind"]},
        )

    def evaluate_visual_hygiene(
        self,
        img: Image.Image,
        pane_label: str,
        cutoffs: dict[str, float] | None = None,
    ) -> GateTrace:
        c = {**DEFAULT_CUTOFFS, **(cutoffs or {})}
        im = img.copy().convert("RGB")
        if im.width > 960:
            ratio = 960 / im.width
            im = im.resize((960, int(round(im.height * ratio))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=82)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        input_blocks = [
            {"type": "text", "text": f"Desktop stage pane: {pane_label}."},
            {"type": "image", "data": b64, "mime_type": "image/jpeg"},
        ]
        raw, ms = self._call(input_blocks, VISUAL_HYGIENE_QUESTIONS, timeout=20)
        ans = raw.get("answers") or {}
        p_clean = float((ans.get("pane_clean") or {}).get("noul", 0.0))
        p_legible = float((ans.get("text_legible") or {}).get("noul", 0.0))

        clean_ok = p_clean >= c["pane_clean"]
        legible_ok = p_legible >= c["text_legible"]
        action = "pass" if (clean_ok and legible_ok) else ("fix_overlay" if not clean_ok else "fix_layout")
        return GateTrace(
            gate=f"visual:{pane_label}",
            action=action,
            latency_ms=round(ms, 1),
            model=self.model,
            answers={
                "p_pane_clean": round(p_clean, 4),
                "p_text_legible": round(p_legible, 4),
                "clean_ok": clean_ok,
                "legible_ok": legible_ok,
            },
            cutoffs={"pane_clean": c["pane_clean"], "text_legible": c["text_legible"]},
        )

    def verify_slide_edges(
        self,
        transcript_window: str,
        edges: list[dict[str, str]],
        timeout: float = 8.0,
        *,
        cutoffs: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """
        Check the direction of up to `MAX_EDGES_PER_CALL` slide arrows against what was said, in ONE
        request: question `edge_{i}` asks whether the transcript states `src_label` `label` `dst_label`
        (`accurate`), the opposite direction (`reversed`), or neither (`unsupported`).

        `edges` are `{"id", "src_label", "label", "dst_label"}` dicts. Returns
        `{"verdicts": {edge_id: {"verdict", "confidence", "confident"}}, "latency_ms", "unchecked",
        "cutoff", "model"}`. `confident` is `confidence >= cutoff`: flip or drop an arrow only on a
        confident verdict. `unchecked` lists the ids with no verdict: an edge past the per-call limit,
        one with an empty label or endpoint (there is no relationship to ask about), or one the
        backend did not answer with one of the three verdicts. No edges or no transcript: no request,
        `latency_ms` 0.0. A failed request raises, like the other gates; nothing is guessed.
        """
        cutoff = float({**DEFAULT_CUTOFFS, **(cutoffs or {})}["edge_polarity"])
        verdicts: dict[str, dict[str, Any]] = {}
        unchecked: list[str] = []
        out: dict[str, Any] = {"verdicts": verdicts, "latency_ms": 0.0, "unchecked": unchecked,
                               "cutoff": cutoff, "model": self.model}
        transcript = (transcript_window or "").strip()[-EDGE_TRANSCRIPT_MAX_CHARS:]
        template = EDGE_POLARITY_QUESTIONS["edge_polarity"]
        questions: dict[str, Any] = {}
        asked: dict[str, str] = {}  # question key -> edge id
        for i, edge in enumerate(edges or []):
            edge_id = str(edge.get("id") or f"edge_{i}")
            parts = {k: _edge_text(edge.get(f)) for k, f in (("src", "src_label"), ("label", "label"), ("dst", "dst_label"))}
            if not transcript or len(questions) >= MAX_EDGES_PER_CALL or not all(parts.values()):
                unchecked.append(edge_id)
                continue
            key = f"edge_{i}"
            questions[key] = {
                "type": "choice",
                "instructions": template["instructions"].format(**parts),
                "criteria": {name: text.format(**parts) for name, text in template["criteria"].items()},
            }
            asked[key] = edge_id
        if not questions:
            return out

        raw, ms = self.call_raw(f"Spoken transcript:\n{transcript}", questions, timeout=timeout)
        answers = (raw or {}).get("answers") or {}
        for key, edge_id in asked.items():
            ans = answers.get(key) or {}
            verdict = str(ans.get("choice") or "")
            if verdict not in EDGE_VERDICTS:
                unchecked.append(edge_id)
                continue
            probs = ans.get("probabilities") or {}
            conf = float(ans.get("confidence", probs.get(verdict, 0.0)) or 0.0)
            verdicts[edge_id] = {"verdict": verdict, "confidence": round(conf, 4), "confident": conf >= cutoff}
        out["latency_ms"] = round(float(ms), 1)
        return out
