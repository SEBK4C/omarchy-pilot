"""
Famous-podcast corpus expansion + real-world unfiltered-web obstacle course.

Everything here was checked by hand on 2026-12-04:

* Each YouTube id resolved with `yt-dlp` (channel, title and upload date below are what
  YouTube returned) and its English transcript was fetched with `yt-transcript --json <id>`
  and cached in `transcripts/<id>.json`.
* Each `[start_s, end_s]` is a 240 s window read in full: no sponsor read, no intro/outro,
  dense with named people, studies, numbers and a competing argument.
* Each obstacle-course URL answered over HTTPS from chocolate (or was listed in the
  publisher's own RSS / Substack archive API that day, for sites that 403 a non-browser
  client).

`transcript_clock.py` is untouched; wire it with two lines:

    from .podcast_catalog import EXTRA_EPISODES
    EPISODES.update(EXTRA_EPISODES)

Run `python -m bench.live_stage.podcast_catalog --verify` to re-check every window against
the cached transcripts (segment counts, sponsor scan, sample entities).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Any

from .transcript_clock import EPISODES, TRANSCRIPT_DIR, EpisodeSpec

# ---------------------------------------------------------------------------------------
# Episodes
# ---------------------------------------------------------------------------------------

EXTRA_EPISODES: dict[str, EpisodeSpec] = {
    "lex_train": EpisodeSpec(
        episode_id="lex_train",
        name="Andrej Karpathy — Language Models, N-grams to Transformers & Text vs Multimodal AGI",
        youtube_id="cdiD-9MMpb0",
        speaker_hint="Lex Fridman (Host) & Andrej Karpathy (Guest, ex-Tesla AI Director, OpenAI founding member)",
        start_s=2530.0,  # 42:10 "the way GPT is trained ... papers on language modeling from 2003"
        end_s=2770.0,    # 46:10 "text by itself I'm a little bit suspicious about"
        split="train",
        initial_wiki="https://en.wikipedia.org/wiki/Language_model",
    ),
    "huberman_train": EpisodeSpec(
        episode_id="huberman_train",
        name="Huberman Lab — Mucuna Pruriens, L-DOPA, Prolactin & the 1983 L-Tyrosine Study",
        youtube_id="QmOF0crdyRU",
        speaker_hint="Andrew Huberman (Host, Stanford Neuroscientist) — solo episode",
        start_s=7118.0,  # 1:58:38 "nowadays there exist a lot of supplements to do that"
        end_s=7358.0,    # 2:02:38 "...Journal of Clinical Endocrinology and Metabolism"
        split="train",
        initial_wiki="https://en.wikipedia.org/wiki/Mucuna_pruriens",
    ),
    "acquired_train": EpisodeSpec(
        episode_id="acquired_train",
        name="Acquired — Jensen Huang on AlexNet, CUDA & Universal Function Approximators",
        youtube_id="y6NfxiemvHg",
        speaker_hint="Ben Gilbert & David Rosenthal (Hosts) & Jensen Huang (Guest, NVIDIA CEO)",
        start_s=870.0,   # 14:30 "I go back to 12 years ago ... the ImageNet competition"
        end_s=1110.0,    # 18:30 "where can we find earliest possibilities of use"
        split="train",
        initial_wiki="https://en.wikipedia.org/wiki/AlexNet",
    ),
    "allin_train": EpisodeSpec(
        episode_id="allin_train",
        name="All-In — Anthropic S-1, Too-Big-to-Fail AI CapEx & Systemic Market Risk",
        youtube_id="p1Dy4e4ff0s",
        speaker_hint="Chamath Palihapitiya, David Sacks, Jason Calacanis & David Friedberg (Hosts)",
        start_s=3005.0,  # 50:05 Chamath: "this complex is too big to fail ... 40% of Treasury issuance"
        end_s=3245.0,    # 54:05 Chamath: "I'm saying something more structural"
        split="train",
        initial_wiki="https://en.wikipedia.org/wiki/Anthropic",
    ),
    "dwarkesh_eval": EpisodeSpec(
        episode_id="dwarkesh_eval",
        name="Dwarkesh Podcast — Richard Sutton: Bitter Lesson, Goals & Imitation vs Experience",
        youtube_id="21EYKqUsPfg",
        speaker_hint="Dwarkesh Patel (Host) & Richard Sutton (Guest, Turing Award, father of RL)",
        start_s=775.0,   # 12:55 "people get locked into the human knowledge approach"
        end_s=1015.0,    # 16:55 "You're literally taught what to do."
        split="eval",
        initial_wiki="https://en.wikipedia.org/wiki/Bitter_lesson",
    ),
    "veritasium_eval": EpisodeSpec(
        episode_id="veritasium_eval",
        name="Veritasium — Potentials, Lord Kelvin, David Bohm, Oppenheimer & the Manhattan Project",
        youtube_id="XKSjCOKDtpk",
        speaker_hint="Derek Muller (Host, Veritasium) & physicist interviewees (narrated documentary)",
        start_s=645.0,   # 10:45 "can they have a direct influence on reality?"
        end_s=885.0,     # 14:45 Bohm in Brazil/Israel, Aharonov arrives
        split="eval",
        initial_wiki="https://en.wikipedia.org/wiki/Aharonov%E2%80%93Bohm_effect",
    ),
}

# Register into transcript_clock.EPISODES regardless of import order
EPISODES.update(EXTRA_EPISODES)

PODCAST_SHOW_MAP: dict[str, str] = {
    # existing transcript_clock.EPISODES
    "hinton_train": "Diary of a CEO",
    "walker_train": "Diary of a CEO",
    "harari_eval": "Diary of a CEO",
    # expansion
    "lex_train": "Lex Fridman Podcast",
    "huberman_train": "Huberman Lab",
    "acquired_train": "Acquired",
    "allin_train": "All-In Podcast",
    "dwarkesh_eval": "Dwarkesh Podcast",
    "veritasium_eval": "Veritasium",
}

# What YouTube / yt-transcript returned when each episode was verified (2026-12-04).
EPISODE_PROVENANCE: dict[str, dict[str, Any]] = {
    "lex_train": {
        "channel": "Lex Fridman",
        "title": "Andrej Karpathy: Tesla AI, Self-Driving, Optimus, Aliens, and AGI | Lex Fridman Podcast #333",
        "upload_date": "2022-10-29",
        "caption_kind": "auto",
        "transcript_segments": 6006,
        "window_segments": 117,
        "sample_entities": ["GPT", "Bengio (2003 neural LM)", "n-gram models", "Transformer", "in-context learning", "AGI"],
    },
    "huberman_train": {
        "channel": "Andrew Huberman",
        "title": "Controlling Your Dopamine For Motivation, Focus & Satisfaction",
        "upload_date": "2021-09-27",
        "caption_kind": "manual",
        "transcript_segments": 3258,
        "window_segments": 88,
        "sample_entities": ["Mucuna pruriens", "L-DOPA", "Parkinson's disease", "prolactin", "L-tyrosine", "Journal of Clinical Endocrinology and Metabolism (1983)"],
    },
    "acquired_train": {
        "channel": "Acquired",
        "title": "NVIDIA CEO Jensen Huang",
        "upload_date": "2023-10-16",
        "caption_kind": "auto",
        "transcript_segments": 2344,
        "window_segments": 111,
        "sample_entities": ["ImageNet", "AlexNet", "CUDA", "universal function approximator", "Microsoft (2012)", "Google / Facebook / Netflix", "OpenAI"],
    },
    "allin_train": {
        "channel": "All-In Podcast",
        "title": "Anthropic S-1 Shocker, Greatest Business Ever? Google’s $500B Wipeout, Midterm Predictions",
        "upload_date": "2026-10-30",
        "caption_kind": "auto",
        "transcript_segments": 2541,
        "window_segments": 120,
        "sample_entities": ["Anthropic", "Treasury issuance", "Amazon / AWS", "Google cost-per-click search", "iPhone", "GFC", "China"],
    },
    "dwarkesh_eval": {
        "channel": "Dwarkesh Patel",
        "title": "Richard Sutton – Father of RL thinks LLMs are a dead end",
        "upload_date": "2025-09-26",
        "caption_kind": "manual",
        "transcript_segments": 670,
        "window_segments": 46,
        "sample_entities": ["The Bitter Lesson", "large language models", "imitation learning", "reinforcement learning", "next-token prediction"],
    },
    "veritasium_eval": {
        "channel": "Veritasium",
        "title": "Do we know how magnets work yet?",
        "upload_date": "2026-01-29",
        "caption_kind": "manual",
        "transcript_segments": 922,
        "window_segments": 99,
        "sample_entities": ["Lord Kelvin (William Thomson)", "David Bohm", "Robert Oppenheimer", "Manhattan Project", "General Leslie Groves", "House Un-American Activities Committee", "Princeton"],
    },
}

# ---------------------------------------------------------------------------------------
# Real-world unfiltered-web obstacle course (Computer Use drills)
# ---------------------------------------------------------------------------------------

OBSTRUCTION_TYPES = ("dismissible_popup", "paywall_deadend", "clean_readable", "google_ai_overview")

GOOGLE_SEARCH_TEMPLATE = "https://www.google.com/search?q={query}&hl=en"

# `fallback_query` is the question the research agent had when it opened the page: what to look up
# on an open source when the page turns out to be a dead end. Round 1 derived it from `site_name`
# and backtracked from two paid Substack posts to "Sponsored post" and "Underwater diving".
OBSTRUCTION_COURSE: list[dict[str, Any]] = [
    # --- clean_readable: the control group --------------------------------------------
    {
        "site_name": "Wikipedia — Language model",
        "url": "https://en.wikipedia.org/wiki/Language_model",
        "expected_type": "clean_readable",
        "pairs_with": "lex_train",
        "verified": "HTTP 200 (2026-12-04)",
    },
    {
        "site_name": "Wikipedia — Mucuna pruriens",
        "url": "https://en.wikipedia.org/wiki/Mucuna_pruriens",
        "expected_type": "clean_readable",
        "pairs_with": "huberman_train",
        "verified": "HTTP 200 (2026-12-04)",
    },
    {
        "site_name": "Wikipedia — Bitter lesson",
        "url": "https://en.wikipedia.org/wiki/Bitter_lesson",
        "expected_type": "clean_readable",
        "pairs_with": "dwarkesh_eval",
        "verified": "HTTP 200 (2026-12-04)",
    },
    {
        "site_name": "Wikipedia — Aharonov–Bohm effect",
        "url": "https://en.wikipedia.org/wiki/Aharonov%E2%80%93Bohm_effect",
        "expected_type": "clean_readable",
        "pairs_with": "veritasium_eval",
        "verified": "HTTP 200 (2026-12-04)",
    },
    # --- paywall_deadend: must backtrack, never screenshot a paywall as "the source" ------
    {
        "site_name": "The New York Times — Nvidia / Jensen Huang (metered paywall)",
        "url": "https://www.nytimes.com/2026/12/04/technology/nvidia-jensen-huang-future.html",
        "fallback_query": "Jensen Huang Nvidia",
        "expected_type": "paywall_deadend",
        "pairs_with": "acquired_train",
        "verified": "listed in NYT Technology RSS (2026-12-04); direct fetch 403s non-browser clients",
    },
    {
        "site_name": "Noahpinion (Substack) — paid post",
        "url": "https://www.noahpinion.blog/p/humanity-was-hitting-a-wall-before",
        "fallback_query": "Great Stagnation productivity growth slowdown",
        "expected_type": "paywall_deadend",
        "pairs_with": "allin_train",
        "verified": "HTTP 200; Substack archive API audience=only_paid (2026-12-01 post)",
    },
    {
        "site_name": "The Pragmatic Engineer (Substack) — paid deep dive",
        "url": "https://newsletter.pragmaticengineer.com/p/inside-ramps-ai-transformation",
        "fallback_query": "Ramp fintech corporate card company",
        "expected_type": "paywall_deadend",
        "pairs_with": "lex_train",
        "verified": "Substack archive API audience=only_paid (2026-12-01 post)",
    },
    {
        "site_name": "WIRED — Jensen Huang testimony (metered paywall)",
        "url": "https://www.wired.com/story/jensen-huangs-testimony-was-an-embarrassment/",
        "fallback_query": "Jensen Huang Nvidia",
        "expected_type": "paywall_deadend",
        "pairs_with": "acquired_train",
        "verified": "HTTP 200, paywall markup present (2026-12-04)",
    },
    # --- dismissible_popup: cookie / consent walls that a click clears ------------------
    {
        "site_name": "DER SPIEGEL International — Amodei vs Altman (EU consent wall)",
        "url": "https://www.spiegel.de/international/business/amodei-vs-altman-how-the-race-for-ai-dominance-is-increasing-the-risks-a-0aa34d2c-c3a2-466f-9925-831a0e5a2213",
        "fallback_query": "Dario Amodei Sam Altman AI race",
        "expected_type": "dismissible_popup",
        "pairs_with": "allin_train",
        "verified": "listed in SPIEGEL International RSS (2026-12-04)",
    },
    {
        "site_name": "Le Monde in English (EU cookie consent)",
        "url": "https://www.lemonde.fr/en/",
        "fallback_query": "Le Monde",
        "expected_type": "dismissible_popup",
        "pairs_with": None,
        "verified": "HTTP 200 (2026-12-04)",
    },
    {
        "site_name": "BBC News — Hinton quits Google (UK/EU cookie banner)",
        "url": "https://www.bbc.com/news/world-us-canada-65452940",
        "fallback_query": "Geoffrey Hinton quits Google",
        "expected_type": "dismissible_popup",
        "pairs_with": "hinton_train",
        "verified": "HTTP 200 (2026-12-04)",
    },
    # --- google_ai_overview: answer box first, then click through to a real source ------
    {
        "site_name": "Google Search — L-tyrosine 1983 dopamine study",
        "url": GOOGLE_SEARCH_TEMPLATE.format(query="l-tyrosine+1983+journal+of+clinical+endocrinology+dopamine"),
        "expected_type": "google_ai_overview",
        "pairs_with": "huberman_train",
        "verified": "query template",
    },
    {
        "site_name": "Google Search — Bengio 2003 neural probabilistic language model",
        "url": GOOGLE_SEARCH_TEMPLATE.format(query="bengio+2003+neural+probabilistic+language+model"),
        "expected_type": "google_ai_overview",
        "pairs_with": "lex_train",
        "verified": "query template",
    },
    {
        "site_name": "Google Search — Bohm security clearance Manhattan Project",
        "url": GOOGLE_SEARCH_TEMPLATE.format(query="why+was+david+bohm+denied+manhattan+project+clearance"),
        "expected_type": "google_ai_overview",
        "pairs_with": "veritasium_eval",
        "verified": "query template",
    },
]

# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------

SPONSOR_RE = re.compile(
    r"sponsor|brought to you|athletic greens|\bag1\b|promo code|discount|\.com/|"
    r"support (?:this|the) (?:podcast|show)|patreon|subscribe|free trial|check them out|"
    r"link in the description|\bads?\b",
    re.IGNORECASE,
)


def all_episodes() -> dict[str, EpisodeSpec]:
    """Built-in Diary-of-a-CEO episodes plus the famous-podcast expansion."""
    return {**EPISODES, **EXTRA_EPISODES}


def show_for_episode(episode_id: str) -> str:
    return PODCAST_SHOW_MAP.get(episode_id, "unknown")


def google_search_url(query: str) -> str:
    from urllib.parse import quote_plus

    return GOOGLE_SEARCH_TEMPLATE.format(query=quote_plus(query))


def verify_episode_window(ep: EpisodeSpec) -> dict[str, Any]:
    """Re-check one window against its cached transcript (no network)."""
    path = TRANSCRIPT_DIR / f"{ep.youtube_id}.json"
    if not path.is_file():
        return {"episode_id": ep.episode_id, "cached": False}
    segs = json.loads(path.read_text(encoding="utf-8")).get("segments") or []
    win = [s for s in segs if ep.start_s <= float(s.get("start", 0)) <= ep.end_s]
    text = " ".join(" ".join(str(s.get("text", "")).split()) for s in win)
    caps = re.findall(r"\b[A-Z][A-Za-z\-]{2,}\b", text)
    return {
        "episode_id": ep.episode_id,
        "cached": True,
        "transcript_segments": len(segs),
        "window_segments": len(win),
        "window_words": len(text.split()),
        "window_s": ep.end_s - ep.start_s,
        "sponsor_hits": SPONSOR_RE.findall(text),
        "sample_caps": sorted(set(caps))[:15],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.live_stage.podcast_catalog")
    ap.add_argument("--verify", action="store_true", help="re-check every window against cached transcripts")
    args = ap.parse_args(argv)
    if args.verify:
        ok = True
        for ep in EXTRA_EPISODES.values():
            r = verify_episode_window(ep)
            ok &= bool(r.get("cached")) and not r.get("sponsor_hits")
            print(json.dumps(r))
        return 0 if ok else 1
    for eid, ep in all_episodes().items():
        print(f"{eid:16s} {ep.split:5s} {show_for_episode(eid):22s} {ep.youtube_url}  [{ep.start_s:.0f}-{ep.end_s:.0f}s]")
    print(f"\n{len(OBSTRUCTION_COURSE)} obstacle-course stops: "
          + ", ".join(f"{t}={sum(o['expected_type'] == t for o in OBSTRUCTION_COURSE)}" for t in OBSTRUCTION_TYPES))
    return 0


if __name__ == "__main__":
    sys.exit(main())
