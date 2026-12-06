"""
Timestamped YouTube Transcript Loader & Live 2x Playback Clock Synchronizer.

Reads cached or freshly fetched `yt-transcript --json` transcripts and slices exact spoken
windows `[t0, t1]` matching the live YouTube `<video>` `currentTime` on the stage.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
from dataclasses import dataclass
from typing import Any

TRANSCRIPT_DIR = pathlib.Path(__file__).resolve().parent / "transcripts"


@dataclass
class EpisodeSpec:
    episode_id: str
    name: str
    youtube_id: str
    speaker_hint: str
    start_s: float
    end_s: float
    split: str = "train"  # "train" | "eval"
    initial_wiki: str = "https://en.wikipedia.org/wiki/Artificial_intelligence"

    @property
    def youtube_url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.youtube_id}"


# Curated Diary of a CEO episodes (2 train + 1 strictly held-out unseen eval)
EPISODES: dict[str, EpisodeSpec] = {
    "hinton_train": EpisodeSpec(
        episode_id="hinton_train",
        name="Geoffrey Hinton — Neural Nets, Weight Sharing & AI Risk",
        youtube_id="giT0ytynSqg",
        speaker_hint="Steven Bartlett (Host) & Geoffrey Hinton (Guest, AI Pioneer)",
        start_s=180.0,
        end_s=500.0,   # 320s video = ~160s (2.6 min) wall-clock at 2x speed!
        split="train",
        initial_wiki="https://en.wikipedia.org/wiki/Geoffrey_Hinton",
    ),
    "walker_train": EpisodeSpec(
        episode_id="walker_train",
        name="Matthew Walker — Sleep Disorders, UK Biobank 90k Study & Heart Risk",
        youtube_id="qxxnRMT9C-8",
        speaker_hint="Steven Bartlett (Host) & Matthew Walker (Guest, Sleep Neuroscientist)",
        start_s=540.0,
        end_s=860.0,   # 320s video = ~160s wall-clock at 2x speed!
        split="train",
        initial_wiki="https://en.wikipedia.org/wiki/Sleep_apnea",
    ),
    "harari_eval": EpisodeSpec(
        episode_id="harari_eval",
        name="Yuval Noah Harari — Alien Intelligence, AlphaGo & Information Revolutions",
        youtube_id="78YN1e8UXdM",
        speaker_hint="Steven Bartlett (Host) & Yuval Noah Harari (Guest, Historian)",
        start_s=240.0,
        end_s=560.0,   # 320s video = ~160s wall-clock at 2x speed!
        split="eval",
        initial_wiki="https://en.wikipedia.org/wiki/AlphaGo",
    ),
}

try:
    from .podcast_catalog import EXTRA_EPISODES as _EXTRA_EPISODES

    EPISODES.update(_EXTRA_EPISODES)
except Exception:
    pass


def load_transcript_segments(youtube_id: str) -> list[dict[str, Any]]:
    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = TRANSCRIPT_DIR / f"{youtube_id}.json"
    if not cache_path.is_file():
        raw = subprocess.check_output(["yt-transcript", "--json", youtube_id], text=True)
        cache_path.write_text(raw, encoding="utf-8")
    data = json.loads(cache_path.read_text(encoding="utf-8"))
    segs = data.get("segments") or []
    return [
        {
            "start": float(s.get("start", 0.0)),
            "dur": float(s.get("dur", 0.0)),
            "text": " ".join(str(s.get("text", "")).split()),
        }
        for s in segs
        if str(s.get("text", "")).strip()
    ]


def slice_transcript(segments: list[dict[str, Any]], t_start: float, t_end: float) -> str:
    """Return clean timestamped transcript lines spoken within `[t_start, t_end]`."""
    lines: list[str] = []
    for s in segments:
        st = s["start"]
        if t_start <= st <= t_end:
            mm, ss = divmod(int(st), 60)
            lines.append(f"[{mm:02d}:{ss:02d}] {s['text']}")
    return "\n".join(lines)


def slice_transcript_prose(segments: list[dict[str, Any]], t_start: float, t_end: float) -> str:
    parts = [s["text"] for s in segments if t_start <= s["start"] <= t_end]
    return " ".join(parts)


def format_mmss(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    return f"{s // 60:02d}:{s % 60:02d}"


def build_whole_video_digest(
    segments: list[dict[str, Any]],
    *,
    episode_name: str,
    speaker_hint: str,
    cache_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """
    Summarize the entire video/talk transcript into a crisp global theme + attribution brief
    (cached per episode) so every live slide carries overarching context and speaker attribution.
    """
    if cache_path and cache_path.is_file():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    from .llm_client import call_fast_json

    # Sample evenly across the full transcript (~6,500 chars) so the whole arc of a 1-2h talk fits in one fast pass
    if not segments:
        return {"theme_tagline": episode_name[:60], "summary_lines": [], "attribution": speaker_hint}
    step = max(1, len(segments) // 90)
    sampled = []
    for s in segments[::step][:95]:
        sampled.append(f"[{format_mmss(s['start'])}] {s['text']}")
    sample_text = "\n".join(sampled)[:7500]

    sys_prompt = (
        "You summarize an entire spoken talk, podcast, or video transcript into a crisp global context header "
        "used to orient live audience slides. Return strict JSON:\n"
        "{\n"
        '  "theme_tagline": "Ultra-crisp 5-9 word overarching theme of the entire video",\n'
        '  "summary_lines": ["Line 1 (<=14 words): core thesis of the full talk", "Line 2 (<=14 words): key tension or evidence arc"],\n'
        '  "attribution": "Short speaker & show attribution (<=36 chars, e.g. Geoffrey Hinton · Diary of a CEO)"\n'
        "}"
    )
    user_prompt = f"Title: {episode_name}\nSpeakers: {speaker_hint}\n\nSampled full-video transcript:\n{sample_text}"
    try:
        digest, ms = call_fast_json(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            max_output_tokens=240,
        )
        digest["latency_ms"] = ms
    except Exception:
        digest = {
            "theme_tagline": episode_name[:56],
            "summary_lines": [],
            "attribution": speaker_hint[:36],
        }
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(digest, indent=2), encoding="utf-8")
    return digest
