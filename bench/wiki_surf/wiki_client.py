"""
Fast CDN-backed Wikipedia fetcher, zone-aware HTML link parser, and seeded random topic generator.

Key latency optimization:
  - Uses direct `GET /wiki/<Title>` with `Accept-Encoding: gzip` + persistent HTTP/1.1 keep-alive
    (~25-40 ms via Wikipedia's Varnish CDN edge) instead of MediaWiki PHP `action=parse` (~900-1150 ms).
  - Parses outgoing article links into visual zones (`lead_body`, `infobox`, `body_upper`, `body_lower`)
    so the decision policy prioritizes clean above-the-fold lead paragraph links (zero scrolling,
    high visual click precision) and avoids dense multi-line infobox traps unless needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import gzip
import http.client
from html.parser import HTMLParser
import json
import pathlib
import random
import re
import threading
import time
from typing import Any
import urllib.parse

WIKI_HOST = "en.wikipedia.org"
USER_AGENT = "OmarchyPilotWikiSurfBench/1.0 (https://en.wikipedia.org/wiki/United_Nations)"

SKIP_PREFIXES = (
    "Wikipedia:", "Help:", "Portal:", "File:", "Special:", "Template:",
    "Template_talk:", "Category:", "Talk:", "User:", "MediaWiki:", "Module:",
    "Draft:", "Book:", "TimedText:", "Main_Page", "ISO_", "List_of_ISO",
)

# Curated cross-domain topics reachable from United Nations in 2-6 hops (offline fallback / deterministic tier)
CURATED_TOPICS: list[str] = [
    "Cocoa bean",
    "Quantum mechanics",
    "Great Barrier Reef",
    "Apollo 11",
    "Photosynthesis",
    "Machu Picchu",
    "Sourdough",
    "Origami",
    "Plate tectonics",
    "Antibiotic",
    "Jazz",
    "Solar eclipse",
    "Silk Road",
    "Penguin",
    "Coffee",
    "Renaissance",
    "Olympic Games",
    "Volcano",
    "DNA",
    "Symphony",
]

_TLS = threading.local()


def _get_wiki_conn(timeout: int = 15) -> http.client.HTTPSConnection:
    conn = getattr(_TLS, "wiki_conn", None)
    if conn is None:
        conn = http.client.HTTPSConnection(WIKI_HOST, timeout=timeout)
        _TLS.wiki_conn = conn
    return conn


def _reset_wiki_conn() -> None:
    conn = getattr(_TLS, "wiki_conn", None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
        _TLS.wiki_conn = None


def _wiki_get(path: str, timeout: int = 15, max_redirects: int = 4) -> tuple[bytes, str, float]:
    """GET from en.wikipedia.org over persistent HTTP/1.1 keep-alive + gzip. Returns (body, final_path, ms)."""
    t0 = time.perf_counter()
    cur_path = path
    for _ in range(max_redirects + 1):
        for attempt in range(2):
            conn = _get_wiki_conn(timeout=timeout)
            try:
                conn.request(
                    "GET",
                    cur_path,
                    headers={
                        "User-Agent": USER_AGENT,
                        "Accept-Encoding": "gzip",
                        "Connection": "keep-alive",
                    },
                )
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status in (301, 302, 303, 307, 308):
                    loc = resp.getheader("Location") or ""
                    if loc:
                        parsed = urllib.parse.urlsplit(loc)
                        cur_path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
                        break
                if resp.status != 200:
                    raise RuntimeError(f"Wikipedia HTTP {resp.status} for {cur_path}")
                if (resp.getheader("Content-Encoding") or "").lower() == "gzip":
                    raw = gzip.decompress(raw)
                return raw, cur_path, (time.perf_counter() - t0) * 1000.0
            except (
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
                http.client.CannotSendRequest,
                http.client.ResponseNotReady,
                ConnectionResetError,
                BrokenPipeError,
                OSError,
            ):
                _reset_wiki_conn()
                if attempt == 1:
                    raise
    raise RuntimeError(f"Too many redirects fetching {path}")


@dataclass
class WikiLink:
    anchor: str
    target: str
    zone: str  # "lead_body" | "body_upper" | "infobox" | "body_lower"
    dom_index: int
    context: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchor": self.anchor,
            "target": self.target,
            "zone": self.zone,
            "dom_index": self.dom_index,
            "context": self.context,
        }


@dataclass
class WikiPage:
    title: str
    extract: str
    links: list[WikiLink] = field(default_factory=list)
    fetch_ms: float = 0.0
    from_cache: bool = False


class ZoneWikiHTMLParser(HTMLParser):
    """
    Parse Wikipedia desktop HTML (`/wiki/<Title>`) into:
      - `title`: canonical H1 title
      - `extract`: lead paragraph plain text (~700 chars)
      - `links`: unique-by-target ordered article links tagged with visual zone:
          * `lead_body`: links inside `<p>` before the first `<h2>` heading (above the fold, spacious)
          * `infobox`: links inside `<table class="infobox">` (above the fold, but denser lines)
          * `body_upper`: links in sections 1-2 (`h2_count` in 1..2)
          * `body_lower`: links in later sections (`h2_count` >= 3)
    """

    VOID_TAGS = frozenset({
        "area", "base", "br", "col", "embed", "hr", "img",
        "input", "link", "meta", "param", "source", "track", "wbr",
    })
    SKIP_TAGS = frozenset({"style", "script", "sup", "math", "noscript"})
    SKIP_CLASSES = frozenset({
        "navbox", "vertical-navbox", "sistersitebox", "reflist", "references",
        "mw-editsection", "hatnote", "ambox", "metadata", "noprint", "catlinks",
        "printfooter", "authority-control", "shortdescription", "thumbcaption",
        "mw-jump-link", "vector-header-container", "vector-page-toolbar",
        "vector-column-start", "vector-column-end", "mw-footer-container",
        "sidebar", "side-box", "mw-collapsed",
    })

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.h1_text: list[str] = []
        self.lead_text: list[str] = []
        self.links: list[WikiLink] = []

        self._in_content = False
        self._content_depth = 0
        self._in_h1 = False
        self._skip_depth = 0
        self._infobox_depth = 0
        self._figure_depth = 0
        self._table_depth = 0
        self._p_depth = 0
        self._h2_count = 0
        self._lead_chars = 0
        self._infobox_rows = 0

        self._in_a = False
        self._a_href = ""
        self._a_text: list[str] = []
        self._recent_text: list[str] = []
        self._dom_idx = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.VOID_TAGS:
            return
        amap = dict(attrs)
        cls = set((amap.get("class") or "").split())
        elem_id = amap.get("id") or ""

        if tag == "h1" and elem_id == "firstHeading":
            self._in_h1 = True
            return

        if not self._in_content:
            if elem_id == "mw-content-text" or "mw-parser-output" in cls:
                self._in_content = True
                self._content_depth = 1
            return

        self._content_depth += 1

        if self._skip_depth > 0:
            self._skip_depth += 1
            return
        if tag in self.SKIP_TAGS or (cls & self.SKIP_CLASSES):
            self._skip_depth = 1
            return

        if tag == "table":
            self._table_depth += 1
            if "infobox" in cls or any(c.startswith("infobox") for c in cls):
                self._infobox_depth = 1
                self._infobox_rows = 0
            elif self._infobox_depth > 0:
                self._infobox_depth += 1
        elif self._infobox_depth > 0:
            self._infobox_depth += 1
            if tag == "tr":
                self._infobox_rows += 1

        if tag == "figure":
            self._figure_depth += 1
        if tag == "p":
            self._p_depth += 1
        if tag == "h2":
            self._h2_count += 1

        if tag == "a":
            if "new" in cls:
                return
            href = amap.get("href") or ""
            slug: str | None = None
            if href.startswith("/wiki/"):
                slug = href[6:]
            elif href.startswith("https://en.wikipedia.org/wiki/"):
                slug = href[len("https://en.wikipedia.org/wiki/"):]
            elif href.startswith("//en.wikipedia.org/wiki/"):
                slug = href[len("//en.wikipedia.org/wiki/"):]
            elif href.startswith("./") and "mw:WikiLink" in (amap.get("rel") or ""):
                slug = href[2:]
            if slug and "#" not in slug and ":" not in slug:
                self._in_a = True
                self._a_href = slug
                self._a_text = []

    def handle_endtag(self, tag: str) -> None:
        if tag in self.VOID_TAGS:
            return
        if tag == "h1" and self._in_h1:
            self._in_h1 = False
            return

        if not self._in_content:
            return

        if self._skip_depth > 0:
            self._skip_depth -= 1
            self._content_depth -= 1
            if self._content_depth <= 0:
                self._in_content = False
            return

        if tag == "a" and self._in_a:
            anchor = " ".join("".join(self._a_text).split()).strip()
            target_raw = urllib.parse.unquote(self._a_href)
            target = target_raw.replace("_", " ").strip()
            if (
                anchor
                and 2 <= len(anchor) <= 60
                and not anchor.isdigit()
                and not any(target_raw.startswith(p) for p in SKIP_PREFIXES)
                and self._figure_depth == 0
            ):
                if self._infobox_depth > 0:
                    zone = "infobox_top" if self._infobox_rows <= 6 else "infobox"
                elif self._h2_count == 0 and self._p_depth > 0 and self._table_depth == 0:
                    zone = "lead_visible" if self._lead_chars <= 920 else "lead_below"
                elif self._h2_count <= 2 and self._table_depth == 0:
                    zone = "body_upper"
                else:
                    zone = "body_lower"
                ctx = " ".join(self._recent_text[-10:]).strip()
                self._dom_idx += 1
                self.links.append(
                    WikiLink(
                        anchor=anchor,
                        target=target,
                        zone=zone,
                        dom_index=self._dom_idx,
                        context=ctx[:120],
                    )
                )
            self._in_a = False
            self._a_href = ""
            self._a_text = []

        if tag == "p" and self._p_depth > 0:
            self._p_depth -= 1
        if tag == "figure" and self._figure_depth > 0:
            self._figure_depth -= 1
        if tag == "table" and self._table_depth > 0:
            self._table_depth -= 1
        if self._infobox_depth > 0:
            self._infobox_depth -= 1

        self._content_depth -= 1
        if self._content_depth <= 0:
            self._in_content = False

    def handle_data(self, data: str) -> None:
        cleaned = " ".join(data.split())
        if not cleaned:
            return
        if self._in_h1:
            self.h1_text.append(cleaned)
            return
        if not self._in_content or self._skip_depth > 0:
            return
        if self._in_a:
            self._a_text.append(cleaned)
        if self._h2_count == 0 and self._p_depth > 0 and self._infobox_depth == 0 and self._table_depth == 0:
            self._lead_chars += len(cleaned) + 1
            if sum(len(x) for x in self.lead_text) < 900:
                self.lead_text.append(cleaned)
        self._recent_text.append(cleaned)
        if len(self._recent_text) > 25:
            self._recent_text = self._recent_text[-15:]


def parse_wiki_html(html_text: str, fallback_title: str) -> tuple[str, str, list[WikiLink]]:
    """Parse raw Wikipedia HTML and return (canonical_title, extract, zone-prioritized unique links)."""
    parser = ZoneWikiHTMLParser()
    parser.feed(html_text)
    title = " ".join(parser.h1_text).strip() or fallback_title
    extract = " ".join(parser.lead_text).strip()[:750]

    # Deduplicate by target while preferring guaranteed above-the-fold zones first
    zone_rank = {
        "lead_visible": 0,
        "infobox_top": 1,
        "lead_below": 2,
        "body_upper": 3,
        "infobox": 4,
        "body_lower": 5,
    }
    best_by_target: dict[str, WikiLink] = {}
    self_low = title.lower()
    for link in parser.links:
        t_low = link.target.lower()
        if t_low == self_low:
            continue
        prev = best_by_target.get(t_low)
        if prev is None or zone_rank[link.zone] < zone_rank[prev.zone]:
            best_by_target[t_low] = link

    unique = list(best_by_target.values())
    # Order by zone priority, then DOM order within each zone
    unique.sort(key=lambda lk: (zone_rank[lk.zone], lk.dom_index))
    return title, extract, unique


class FastWikiClient:
    """Fast keep-alive Wikipedia client with in-memory page cache for zero-cost backtracks."""

    def __init__(self, *, use_cdn_html: bool = True) -> None:
        self.use_cdn_html = use_cdn_html
        self._cache: dict[str, WikiPage] = {}

    @staticmethod
    def normalize_title(title: str) -> str:
        t = re.sub(r"\s*-\s*Chromium$", "", title).strip()
        if t == "Wikipedia, the free encyclopedia":
            return "Main Page"
        t = re.sub(r"\s*-\s*Wikipedia$", "", t).strip()
        return t

    @staticmethod
    def page_url(title: str) -> str:
        slug = urllib.parse.quote(title.replace(" ", "_"), safe="/():,'-")
        return f"https://{WIKI_HOST}/wiki/{slug}"

    def fetch_page(self, title: str, *, use_cache: bool = True) -> WikiPage:
        norm = self.normalize_title(title)
        key = norm.lower()
        if use_cache and key in self._cache:
            cached = self._cache[key]
            return WikiPage(
                title=cached.title,
                extract=cached.extract,
                links=cached.links,
                fetch_ms=0.0,
                from_cache=True,
            )

        if self.use_cdn_html:
            slug = urllib.parse.quote(norm.replace(" ", "_"), safe="/():,'-")
            raw, _final, ms = _wiki_get(f"/wiki/{slug}")
            canon_title, extract, links = parse_wiki_html(raw.decode("utf-8", errors="replace"), norm)
        else:
            # Legacy MediaWiki API mode (kept for A/B baseline benchmarking!)
            t0 = time.perf_counter()
            q1 = urllib.parse.urlencode({
                "action": "query", "titles": norm, "prop": "extracts",
                "exintro": "1", "explaintext": "1", "redirects": "1", "format": "json",
            })
            b1, _, _ = _wiki_get(f"/w/api.php?{q1}")
            pages = json.loads(b1).get("query", {}).get("pages", {})
            canon_title, extract = norm, ""
            for p in pages.values():
                canon_title = p.get("title", norm)
                extract = (p.get("extract") or "").strip()[:750]
                break
            q2 = urllib.parse.urlencode({
                "action": "parse", "page": canon_title, "prop": "text",
                "redirects": "1", "format": "json",
            })
            b2, _, _ = _wiki_get(f"/w/api.php?{q2}")
            raw_html = json.loads(b2).get("parse", {}).get("text", {}).get("*", "")
            _, _, links = parse_wiki_html(f'<div id="mw-content-text">{raw_html}</div>', canon_title)
            ms = (time.perf_counter() - t0) * 1000.0

        page = WikiPage(title=canon_title, extract=extract, links=links, fetch_ms=round(ms, 1), from_cache=False)
        self._cache[key] = page
        self._cache[canon_title.lower()] = page
        return page

    def fetch_vital_level3_topics(self, cache_path: pathlib.Path | None = None) -> list[str]:
        """Fetch and cache Wikipedia's Vital Articles Level 3 (~1,000 encyclopedic topics)."""
        cpath = cache_path or (pathlib.Path.home() / ".cache" / "omarchy-pilot" / "vital_articles_l3.json")
        if cpath.is_file():
            try:
                data = json.loads(cpath.read_text(encoding="utf-8"))
                if isinstance(data, list) and len(data) >= 200:
                    return data
            except Exception:
                pass

        raw, _, _ = _wiki_get("/wiki/Wikipedia:Vital_articles/Level/3")
        html_txt = raw.decode("utf-8", errors="replace")
        # Extract clean article links from the Vital Articles Level 3 list
        _, _, links = parse_wiki_html(html_txt, "Wikipedia:Vital articles/Level/3")
        topics = [
            lk.target
            for lk in links
            if len(lk.target) >= 3
            and not lk.target.startswith(("List of ", "Outline of ", "Index of ", "History of "))
            and "(" not in lk.target
        ]
        # Deduplicate preserving order
        seen: set[str] = set()
        out: list[str] = []
        for t in topics:
            if t.lower() not in seen:
                seen.add(t.lower())
                out.append(t)
        if len(out) >= 200:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cpath.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return out

    def sample_random_topics(
        self,
        count: int,
        *,
        pool: str = "vital",
        seed: int | None = None,
        exclude: set[str] | None = None,
    ) -> list[str]:
        """
        Sample `count` random target Wikipedia topics reproducibly with `seed`.
        Pools:
          - `vital`: Wikipedia Vital Articles Level 3 (~1,000 diverse, reachable topics)
          - `random`: Live Wikipedia `generator=random` filtered to non-stub articles (>= 12 backlinks)
          - `curated`: Built-in 20-topic diverse benchmark set (no network required)
        """
        rng = random.Random(seed)
        ex = {x.lower() for x in (exclude or set())}

        if pool == "curated":
            avail = [t for t in CURATED_TOPICS if t.lower() not in ex]
            return rng.sample(avail, min(count, len(avail)))

        if pool == "vital":
            try:
                vital = self.fetch_vital_level3_topics()
                avail = [t for t in vital if t.lower() not in ex]
                if len(avail) >= count:
                    return rng.sample(avail, count)
            except Exception:
                pass
            avail = [t for t in CURATED_TOPICS if t.lower() not in ex]
            return rng.sample(avail, min(count, len(avail)))

        if pool == "random":
            picked: list[str] = []
            seen = set(ex)
            for _ in range(12):
                if len(picked) >= count:
                    break
                q = urllib.parse.urlencode({
                    "action": "query",
                    "generator": "random",
                    "grnnamespace": "0",
                    "grnlimit": "20",
                    "prop": "extracts|linkshere",
                    "exintro": "1",
                    "explaintext": "1",
                    "lhnamespace": "0",
                    "lhlimit": "20",
                    "format": "json",
                })
                raw, _, _ = _wiki_get(f"/w/api.php?{q}")
                pages = json.loads(raw).get("query", {}).get("pages", {})
                cands = list(pages.values())
                rng.shuffle(cands)
                for p in cands:
                    title = (p.get("title") or "").strip()
                    extract = (p.get("extract") or "").strip()
                    lh = p.get("linkshere") or []
                    if (
                        title
                        and title.lower() not in seen
                        and "(" not in title
                        and not title.startswith("List of ")
                        and len(extract) >= 350
                        and len(lh) >= 12
                    ):
                        seen.add(title.lower())
                        picked.append(title)
                        if len(picked) >= count:
                            break
            return picked

        raise ValueError(f"Unknown topic pool: {pool}")
