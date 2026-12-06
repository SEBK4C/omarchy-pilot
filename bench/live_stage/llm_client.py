"""
Fast Structured JSON LLM Client (`gemini-3.1-flash-lite` ~1s) & Wikipedia REST Grounding Helper.

Used by the Research Agent and Slides Agent to stay strictly synchronized with 2x-speed speech.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from omarchy_pilot.decision_gates import resolve_gemini_decisions_key

GEMINI_GEN_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def call_fast_json(
    *,
    system_prompt: str,
    user_prompt: str,
    model: str = "gemini-3.1-flash-lite",
    max_output_tokens: int = 900,
    temperature: float = 0.25,
    api_key: str | None = None,
    timeout: int = 20,
) -> tuple[dict[str, Any], float]:
    """Call Gemini REST generateContent with strict JSON responseMimeType and return `(parsed_dict, latency_ms)`."""
    key = api_key or resolve_gemini_decisions_key()
    url = f"{GEMINI_GEN_URL.format(model=model)}?key={key}"
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Gemini {model} HTTP {e.code}: {err[:300]}") from e
    ms = (time.perf_counter() - t0) * 1000.0
    parts = (((body.get("candidates") or [{}])[0]).get("content") or {}).get("parts") or []
    txt = "".join(str(p.get("text", "")) for p in parts).strip()
    if not txt:
        raise RuntimeError(f"Empty JSON response from {model}: {body}")
    # Strip markdown fences if model emitted any
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.DOTALL).strip()
    return json.loads(txt), round(ms, 1)


def _person_name_mismatch(query: str, cand_title: str) -> bool:
    """
    Detect person namesake collisions (e.g. 'Kenneth Wright (scientist)' or 'Kenneth P. Wright Jr.'
    resolving to 'Frank Lloyd Wright'): if query looks like a capitalized personal name whose surname
    matches the candidate title's surname, reject whenever the given name is absent from the candidate!
    """
    q_clean = re.sub(r"\([^)]*\)", "", query or "").strip()
    suffixes = {"jr", "sr", "ii", "iii", "iv", "phd", "md", "dr"}
    q_words = [w for w in re.findall(r"[A-Za-z]+", q_clean) if len(w) >= 2 and w.lower() not in suffixes]
    c_words = [w for w in re.findall(r"[A-Za-z]+", cand_title or "") if len(w) >= 2 and w.lower() not in suffixes]
    return (
        len(q_words) in (2, 3)
        and all(w[0].isupper() for w in q_words)
        and len(c_words) >= 2
        and q_words[-1].lower() == c_words[-1].lower()
        and q_words[0].lower() not in [w.lower() for w in c_words]
    )


def _wiki_fetch_json(url: str, headers: dict[str, str], timeout: int = 8) -> dict[str, Any] | None:
    req = urllib.request.Request(url, headers=headers)
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt == 0:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    delay = min(max(float(retry_after or 0.5), 0.2), 2.0)
                except ValueError:
                    delay = 0.8
                time.sleep(delay)
                continue
            return None
        except Exception:
            return None
    return None


def fetch_wikipedia_grounding(query: str, timeout: int = 8) -> dict[str, Any] | None:
    """
    Resolve a query to the best English Wikipedia article via official Wikimedia REST summary
    (fast single-hop path) with MediaWiki search fallback.
    Returns `{title, url, description, extract}` or None if nothing relevant found.
    """
    headers = {
        "User-Agent": "OmarchyPilot/0.5 (https://github.com/SEBK4C/omarchy-pilot; research-companion) Python/3",
        "Accept": "application/json",
    }
    q = " ".join((query or "").split()).strip()
    if not q:
        return None

    # 1. Fast path: direct Varnish-cached REST summary (follows redirects in 1 round-trip)
    direct_slug = urllib.parse.quote(q.replace(" ", "_"), safe="()_-–—")
    direct = _wiki_fetch_json(
        f"https://en.wikipedia.org/api/rest_v1/page/summary/{direct_slug}",
        headers=headers,
        timeout=timeout,
    )
    if isinstance(direct, dict) and direct.get("type") not in ("disambiguation", "no-extract"):
        direct_title = str(direct.get("title") or "").strip()
        direct_extract = " ".join(str(direct.get("extract") or "").split())
        if direct_title and direct_extract and not _person_name_mismatch(q, direct_title):
            return {
                "title": direct_title,
                "url": ((direct.get("content_urls") or {}).get("desktop") or {}).get("page")
                or f"https://en.wikipedia.org/wiki/{direct_slug}",
                "description": str(direct.get("description") or ""),
                "extract": direct_extract[:900],
            }

    # 2. Fallback: MediaWiki search for canonical title
    search_url = (
        "https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=3&srsearch="
        + urllib.parse.quote(q)
    )
    sdata = _wiki_fetch_json(search_url, headers=headers, timeout=timeout)
    if not isinstance(sdata, dict):
        return None

    hits = (sdata.get("query") or {}).get("search") or []
    if not hits:
        return None

    chosen_hit = None
    for h in hits:
        cand_title = str(h.get("title") or "").strip()
        if not cand_title or _person_name_mismatch(q, cand_title):
            continue
        chosen_hit = h
        break

    if not chosen_hit:
        return None
    canonical = str(chosen_hit.get("title") or "").strip()
    if not canonical:
        return None

    # 3. Fetch concise REST summary for canonical hit
    slug = urllib.parse.quote(canonical.replace(" ", "_"), safe="()_-–—")
    sum_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
    summary = _wiki_fetch_json(sum_url, headers=headers, timeout=timeout)
    if not isinstance(summary, dict):
        return {
            "title": canonical,
            "url": f"https://en.wikipedia.org/wiki/{slug}",
            "description": "",
            "extract": re.sub(r"<[^>]+>", "", str(chosen_hit.get("snippet", ""))),
        }

    extract = " ".join(str(summary.get("extract") or "").split())
    return {
        "title": str(summary.get("title") or canonical),
        "url": ((summary.get("content_urls") or {}).get("desktop") or {}).get("page")
        or f"https://en.wikipedia.org/wiki/{slug}",
        "description": str(summary.get("description") or ""),
        "extract": extract[:900],
    }
