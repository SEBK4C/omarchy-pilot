"""
Production CDP Wikipedia Link Extractor, Reliable Click Executor, and Pipelined Surfer.

Built for live open-web Wikipedia CUA navigation with zero LLM calls:
  - Parsoid- and legacy-DOM-aware non-empty lead extract + full-article zone-prioritized
    link extraction (never blinded by `<p class="mw-empty-elt">`, infobox/sidebar order,
    collapsed navboxes, redlinks, or arbitrary 60-link truncation).
  - High-reliability real mouse clicking (`Input.dispatchMouseEvent`) across multi-line
    wrapped links (`getClientRects`), dynamic sticky headers, dismissible banners, hover
    preview popovers (`.mwe-popups`), and duplicate hidden/collapsed anchors.
  - Fast `readyState !== 'loading' && #firstHeading` navigation waiting (cuts multi-second
    image-load stalls down to ~200-450ms) + external-domain escape guard.
  - Pipelined parallel `LocalPreUploadRedactor` OCR screening + `decide_hop_from_pool`
    (`gemini-decision-1`, strictly 0 output tokens) with stack-based backtracking.
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
import io
import json
import statistics
import time
from typing import Any, Callable
import urllib.parse

from PIL import Image

from .policy import (
    decide_hop_from_pool,
    normalize_topic,
    plan_backtrack_steps,
)

WIKI_DEFAULT_HOSTS: tuple[str, ...] = ("en.wikipedia.org",)


def _cdp_call(tab: Any, method: str, params: dict[str, Any] | None = None, timeout: float = 8.0) -> Any:
    if hasattr(tab, "call_method"):
        return tab.call_method(method, params or {}, timeout=timeout)
    return tab.call(method, params or {}, timeout=timeout)


def _eval_js(tab: Any, expr: str, timeout: float = 8.0) -> Any:
    if hasattr(tab, "eval_js"):
        try:
            return tab.eval_js(expr, timeout=timeout)
        except TypeError:
            return tab.eval_js(expr)
    res = _cdp_call(tab, "Runtime.evaluate", {"expression": expr, "returnByValue": True}, timeout=timeout)
    if isinstance(res, dict):
        return (res.get("result") or {}).get("value")
    return res


def _capture_shot(tab: Any, *, fmt: str = "jpeg", quality: int = 85) -> Image.Image:
    params: dict[str, Any] = {"format": fmt}
    if fmt == "jpeg":
        params["quality"] = int(quality)
    res = _cdp_call(tab, "Page.captureScreenshot", params, timeout=10.0)
    return Image.open(io.BytesIO(base64.b64decode(res["data"]))).convert("RGB")


def _build_extract_js(allowed_hosts: tuple[str, ...] | None, wiki_prefix: str = "/wiki/") -> str:
    hosts_json = json.dumps([h.lower() for h in allowed_hosts]) if allowed_hosts else "null"
    prefix_json = json.dumps(wiki_prefix)
    return f"""(() => {{
        const ALLOWED_HOSTS = {hosts_json};
        const WIKI_PREFIX = {prefix_json};

        // Dismiss Wikimedia fundraising / dismissible banners when present
        let dismissedBanner = false;
        for (const sel of [
            '#wmde-banner-app button',
            '.cn-fundraising button[aria-label*="Close"]',
            '.cn-fundraising .cn-close-button',
            '.mw-dismissable-notice-close a',
            '[data-wiki-banner-close]',
        ]) {{
            const b = document.querySelector(sel);
            if (b) {{
                const r = b.getBoundingClientRect();
                if (r.width > 0 && r.height > 0) {{
                    try {{ b.click(); dismissedBanner = true; }} catch {{}}
                }}
            }}
        }}

        const title = (document.querySelector('#firstHeading')?.innerText || document.title || '').trim();
        const url = location.href;
        const hostname = (location.hostname || '').toLowerCase();
        const root = document.querySelector('#mw-content-text .mw-parser-output') || document.querySelector('#mw-content-text') || document.body;
        if (!root) {{
            return {{title, url, hostname, extract: '', links: [], total_dom_links: 0, dismissed_banner: dismissedBanner}};
        }}

        const NOISE_SEL = [
            '.navbox', '.vertical-navbox', '.sistersitebox', '.reflist', '.references',
            '.mw-editsection', '.hatnote', '.ambox', '.metadata', '.noprint', '.catlinks',
            '.printfooter', '.authority-control', '.shortdescription', '.thumbcaption',
            '.mw-jump-link', '.sidebar', '.side-box', '.mw-collapsed', 'figure',
            'sup.reference', '[aria-hidden="true"]', '[hidden]', '.mwe-popups',
        ].join(',');

        const SKIP_PREFIXES = [
            'Wikipedia:', 'Help:', 'Portal:', 'File:', 'Special:', 'Template:',
            'Template_talk:', 'Category:', 'Talk:', 'User:', 'MediaWiki:', 'Module:',
            'Draft:', 'Book:', 'TimedText:', 'Main_Page', 'ISO_', 'List_of_ISO',
        ];

        // 1. Extract real non-empty lead prose (skipping <p class="mw-empty-elt"> and tables/sidebars)
        const cleanProse = (txt) => (txt || '')
            .replace(/\\[\\s*(?:\\d+|[a-z]|citation needed|note \\d+)\\s*\\]/gi, '')
            .replace(/\\s+/g, ' ')
            .trim();

        const leadParts = [];
        let leadChars = 0;
        const leadSec = root.querySelector('section[data-mw-section-id="0"]');
        const collectParagraphs = (container, stopAtH2) => {{
            const nodes = container.querySelectorAll(stopAtH2 ? 'h2, .mw-heading2, p' : 'p');
            for (const el of nodes) {{
                if (stopAtH2 && (el.tagName === 'H2' || el.classList.contains('mw-heading2'))) break;
                if (el.tagName !== 'P') continue;
                if (el.classList.contains('mw-empty-elt')) continue;
                if (el.closest(NOISE_SEL) || el.closest('.infobox, table')) continue;
                const txt = cleanProse(el.innerText || '');
                if (txt.length < 35) continue;
                leadParts.push(txt);
                leadChars += txt.length + 1;
                if (leadChars >= 480) break;
            }}
        }};
        if (leadSec) {{
            collectParagraphs(leadSec, false);
        }} else {{
            collectParagraphs(root, true);
        }}
        if (!leadParts.length) {{
            // Fallback for stub / non-standard layouts: any clean non-empty body paragraph
            for (const p of root.querySelectorAll('p')) {{
                if (p.classList.contains('mw-empty-elt')) continue;
                if (p.closest(NOISE_SEL) || p.closest('.infobox, table')) continue;
                const txt = cleanProse(p.innerText || '');
                if (txt.length >= 20) {{
                    leadParts.push(txt);
                    leadChars += txt.length + 1;
                    if (leadChars >= 480) break;
                }}
            }}
        }}
        const extract = leadParts.join(' ').slice(0, 480);

        // 2. Single O(N) linear pass across headings + links for Parsoid AND legacy DOMs
        const zoneRank = {{
            lead_visible: 0,
            lead_below: 1,
            infobox_top: 2,
            body_upper: 3,
            infobox: 4,
            body_lower: 5,
        }};

        const bestByTarget = new Map();
        const selfLow = title.toLowerCase();
        const vh = window.innerHeight || 860;
        let h2Count = 0;
        let domIdx = 0;
        let totalDomLinks = 0;

        const walkerNodes = root.querySelectorAll('h2, .mw-heading2, a[href]');
        for (const el of walkerNodes) {{
            if (el.tagName === 'H2') {{
                if (!el.closest('.mw-heading2')) h2Count++;
                continue;
            }}
            if (el.classList && el.classList.contains('mw-heading2')) {{
                h2Count++;
                continue;
            }}
            const a = el;
            totalDomLinks++;
            if (a.classList.contains('new')) continue;
            if (a.closest(NOISE_SEL)) continue;
            const rawHref = a.getAttribute('href') || '';
            if (!rawHref || rawHref.startsWith('#')) continue;

            let u;
            try {{ u = new URL(a.href, location.href); }} catch {{ continue; }}
            const hostLow = (u.hostname || '').toLowerCase();
            if (ALLOWED_HOSTS !== null) {{
                if (!ALLOWED_HOSTS.includes(hostLow)) continue;
            }} else if (hostLow !== hostname) {{
                continue;
            }}
            if (!u.pathname.startsWith(WIKI_PREFIX)) continue;
            if (u.hash) continue;
            const slug = u.pathname.slice(WIKI_PREFIX.length);
            if (!slug || slug.includes(':')) continue;
            if (SKIP_PREFIXES.some((p) => slug.startsWith(p))) continue;

            let target;
            try {{ target = decodeURIComponent(slug).replace(/_/g, ' ').trim(); }} catch {{ continue; }}
            const anchor = (a.innerText || '').replace(/\\s+/g, ' ').trim();
            if (!anchor || anchor.length < 2 || anchor.length > 68 || /^\\d+$/.test(anchor)) continue;
            if (!target || target.toLowerCase() === selfLow) continue;

            // Skip invisible/zero-area anchors (collapsed/hidden containers)
            const st = getComputedStyle(a);
            if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity || '1') <= 0.01) continue;
            const rects = a.getClientRects();
            let firstRect = null;
            for (const r of rects) {{
                if (r.width >= 3 && r.height >= 3) {{ firstRect = r; break; }}
            }}
            if (!firstRect) continue;

            let secIdx = h2Count;
            const secEl = a.closest('section[data-mw-section-id]');
            if (secEl) {{
                const parsed = parseInt(secEl.getAttribute('data-mw-section-id') || '', 10);
                if (!Number.isNaN(parsed)) secIdx = parsed;
            }}

            const infobox = a.closest('.infobox');
            const inTable = !!a.closest('table');
            const inP = !!a.closest('p');
            let zone;
            if (infobox) {{
                const tr = a.closest('tr');
                let rowIdx = 0;
                if (tr) {{
                    let prev = tr.previousElementSibling;
                    while (prev) {{ rowIdx++; prev = prev.previousElementSibling; }}
                }}
                zone = (rowIdx <= 6 || (firstRect.top >= 30 && firstRect.bottom <= vh)) ? 'infobox_top' : 'infobox';
            }} else if (secIdx === 0 && inP && !inTable) {{
                zone = (firstRect.top >= 30 && firstRect.bottom <= vh) ? 'lead_visible' : 'lead_below';
            }} else if (secIdx <= 2 && !inTable) {{
                zone = 'body_upper';
            }} else {{
                zone = 'body_lower';
            }}

            domIdx++;
            const tLow = target.toLowerCase();
            const prev = bestByTarget.get(tLow);
            if (!prev || zoneRank[zone] < zoneRank[prev.zone]) {{
                bestByTarget.set(tLow, {{
                    anchor,
                    target,
                    pathname: u.pathname,
                    zone,
                    dom_index: domIdx,
                }});
            }}
        }}

        const links = Array.from(bestByTarget.values());
        links.sort((a, b) => (zoneRank[a.zone] - zoneRank[b.zone]) || (a.dom_index - b.dom_index));
        return {{title, url, hostname, extract, links, total_dom_links: totalDomLinks, dismissed_banner: dismissedBanner}};
    }})()"""


def extract_wiki_page_cdp(
    tab: Any,
    *,
    allowed_hosts: tuple[str, ...] | None = WIKI_DEFAULT_HOSTS,
    wiki_prefix: str = "/wiki/",
    retries: int = 6,
) -> dict[str, Any]:
    """Extract canonical title, non-empty lead extract, and ALL zone-classified article links via CDP."""
    t0 = time.perf_counter()
    js = _build_extract_js(allowed_hosts, wiki_prefix=wiki_prefix)
    last_exc: Exception | None = None
    for _ in range(max(1, retries)):
        try:
            data = _eval_js(tab, js, timeout=10.0)
            if isinstance(data, dict) and data.get("title"):
                data["extract_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                return data
        except Exception as exc:
            last_exc = exc
        time.sleep(0.12)
    return {
        "title": "",
        "url": "",
        "hostname": "",
        "extract": "",
        "links": [],
        "total_dom_links": 0,
        "dismissed_banner": False,
        "extract_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "error": f"{type(last_exc).__name__}: {last_exc}" if last_exc else "empty_title",
    }


def _strip_fragment(url: str) -> str:
    return url.split("#", 1)[0]


def wait_wiki_navigation(
    tab: Any,
    old_url: str,
    *,
    timeout_s: float = 8.0,
    poll_s: float = 0.04,
    allowed_hosts: tuple[str, ...] | None = WIKI_DEFAULT_HOSTS,
) -> dict[str, Any]:
    """
    Wait for a real page navigation away from `old_url` using fast `readyState !== 'loading'`
    + `#firstHeading` readiness (avoids 2-5s stalls on large Wikipedia media subresources).
    Automatically escapes accidental off-Wikipedia external navigations via `history.back()`.
    """
    t0 = time.perf_counter()
    old_base = _strip_fragment(old_url)
    allowed_set = {h.lower() for h in allowed_hosts} if allowed_hosts else None
    deadline = time.monotonic() + timeout_s
    probe_js = (
        "[location.href, (location.hostname||'').toLowerCase(), document.readyState, "
        "(document.querySelector('#firstHeading')?.innerText || '').trim(), "
        "document.querySelectorAll('#mw-content-text a[href]').length]"
    )

    while time.monotonic() < deadline:
        with suppress(Exception):
            st = _eval_js(tab, probe_js, timeout=3.0)
            if isinstance(st, list) and len(st) == 5:
                cur_url, cur_host, rstate, heading, link_cnt = st
                cur_url = str(cur_url or "")
                cur_host = str(cur_host or "").lower()
                if cur_url and _strip_fragment(cur_url) != old_base:
                    # External-domain escape guard!
                    if allowed_set is not None and cur_host and cur_host not in allowed_set:
                        with suppress(Exception):
                            _cdp_call(tab, "Runtime.evaluate", {"expression": "history.back()"})
                        esc_deadline = time.monotonic() + 3.0
                        while time.monotonic() < esc_deadline:
                            with suppress(Exception):
                                back_host = str(_eval_js(tab, "(location.hostname||'').toLowerCase()", timeout=2.0) or "").lower()
                                if back_host in allowed_set:
                                    break
                            time.sleep(0.05)
                        return {
                            "navigated": False,
                            "escaped_external": True,
                            "external_url": cur_url,
                            "new_url": old_url,
                            "new_title": "",
                            "nav_wait_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        }
                    if rstate in ("interactive", "complete") and heading and (int(link_cnt or 0) > 0 or rstate == "complete"):
                        time.sleep(0.03)
                        return {
                            "navigated": True,
                            "escaped_external": False,
                            "new_url": cur_url,
                            "new_title": str(heading),
                            "ready_state": str(rstate),
                            "nav_wait_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        }
        time.sleep(poll_s)

    return {
        "navigated": False,
        "escaped_external": False,
        "new_url": old_url,
        "new_title": "",
        "nav_wait_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def _find_and_scroll_candidate_js(target_path: str, match_index: int) -> str:
    return f"""(() => {{
        const targetPath = {json.dumps(target_path)};
        let targetDecoded = targetPath;
        try {{ targetDecoded = decodeURIComponent(targetPath); }} catch {{}}

        const NOISE_SEL = '.mw-collapsed, [aria-hidden="true"], [hidden], figure, sup.reference, .navbox, .vertical-navbox';
        const matches = [];
        for (const a of document.querySelectorAll('#mw-content-text a[href]')) {{
            if (a.classList.contains('new')) continue;
            if (a.closest(NOISE_SEL)) continue;
            let u;
            try {{ u = new URL(a.href, location.href); }} catch {{ continue; }}
            if (u.hash) continue;
            let pDec = u.pathname;
            try {{ pDec = decodeURIComponent(u.pathname); }} catch {{}}
            if (u.pathname !== targetPath && pDec !== targetDecoded) continue;

            const st = getComputedStyle(a);
            if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity || '1') <= 0.01) continue;
            const rects = a.getClientRects();
            let hasVisibleRect = false;
            for (const r of rects) {{
                if (r.width >= 3 && r.height >= 3) {{ hasVisibleRect = true; break; }}
            }}
            if (!hasVisibleRect) continue;

            // Rank clean article body paragraphs ahead of lists, infoboxes, and tables
            let prio = 3;
            const inTable = !!a.closest('table');
            const inInfobox = !!a.closest('.infobox');
            const inSidebar = !!a.closest('.sidebar, .side-box');
            if (a.closest('p') && !inTable && !inSidebar) prio = 0;
            else if (a.closest('li') && !inTable && !inSidebar) prio = 1;
            else if (inInfobox) prio = 2;
            matches.push({{a, prio}});
        }}
        matches.sort((x, y) => x.prio - y.prio);
        if ({match_index} >= matches.length) {{
            return {{found: false, total_matches: matches.length}};
        }}
        const el = matches[{match_index}].a;
        el.scrollIntoView({{block: 'center', inline: 'center'}});
        return {{found: true, total_matches: matches.length, prio: matches[{match_index}].prio}};
    }})()"""


def _hittest_candidate_js(target_path: str, match_index: int) -> str:
    return f"""(() => {{
        const targetPath = {json.dumps(target_path)};
        let targetDecoded = targetPath;
        try {{ targetDecoded = decodeURIComponent(targetPath); }} catch {{}}

        // Dynamically measure sticky/fixed header bottom instead of guessing a hardcoded pixel constant
        let topSafe = 12;
        for (const h of document.querySelectorAll('header, .vector-sticky-header, .vector-header-container, [data-sticky-header], nav')) {{
            const st = getComputedStyle(h);
            if (st.position !== 'fixed' && st.position !== 'sticky') continue;
            if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity || '1') <= 0.01) continue;
            const r = h.getBoundingClientRect();
            if (r.top <= 8 && r.bottom > topSafe && r.height < 220 && r.width > window.innerWidth * 0.35) {{
                topSafe = Math.ceil(r.bottom) + 6;
            }}
        }}

        const NOISE_SEL = '.mw-collapsed, [aria-hidden="true"], [hidden], figure, sup.reference, .navbox, .vertical-navbox';
        const matches = [];
        for (const a of document.querySelectorAll('#mw-content-text a[href]')) {{
            if (a.classList.contains('new')) continue;
            if (a.closest(NOISE_SEL)) continue;
            let u;
            try {{ u = new URL(a.href, location.href); }} catch {{ continue; }}
            if (u.hash) continue;
            let pDec = u.pathname;
            try {{ pDec = decodeURIComponent(u.pathname); }} catch {{}}
            if (u.pathname !== targetPath && pDec !== targetDecoded) continue;
            const st = getComputedStyle(a);
            if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity || '1') <= 0.01) continue;
            const rects = a.getClientRects();
            let hasVisibleRect = false;
            for (const r of rects) {{
                if (r.width >= 3 && r.height >= 3) {{ hasVisibleRect = true; break; }}
            }}
            if (!hasVisibleRect) continue;
            let prio = 3;
            const inTable = !!a.closest('table');
            const inInfobox = !!a.closest('.infobox');
            const inSidebar = !!a.closest('.sidebar, .side-box');
            if (a.closest('p') && !inTable && !inSidebar) prio = 0;
            else if (a.closest('li') && !inTable && !inSidebar) prio = 1;
            else if (inInfobox) prio = 2;
            matches.push({{a, prio}});
        }}
        matches.sort((x, y) => x.prio - y.prio);
        if ({match_index} >= matches.length) return {{ok: false, reason: 'no_match'}};
        const a = matches[{match_index}].a;

        const tryHit = () => {{
            const rects = Array.from(a.getClientRects())
                .filter((r) => r.width >= 3 && r.height >= 3)
                .sort((r1, r2) => (r2.width * r2.height) - (r1.width * r1.height));
            let sawPopup = false;
            let sawHeader = false;
            for (const r of rects) {{
                if (r.top < topSafe) {{ sawHeader = true; continue; }}
                if (r.bottom > window.innerHeight - 12 || r.right < 4 || r.left > window.innerWidth - 4) continue;
                const xFracs = [0.5, 0.25, 0.75, 0.15, 0.85];
                for (const xf of xFracs) {{
                    const cx = Math.max(2, Math.min(window.innerWidth - 2, r.left + r.width * xf));
                    const cy = Math.max(topSafe + 1, Math.min(window.innerHeight - 2, r.top + r.height * 0.5));
                    const hit = document.elementFromPoint(cx, cy);
                    if (hit && (hit === a || a.contains(hit))) {{
                        return {{ok: true, x: cx, y: cy, top_safe: topSafe, rect_count: rects.length}};
                    }}
                    if (hit && hit.closest('.mwe-popups, #wmde-banner-app, .cn-fundraising, [data-wiki-popover]')) {{
                        sawPopup = true;
                    }}
                }}
            }}
            return {{ok: false, saw_popup: sawPopup, saw_header: sawHeader, top_safe: topSafe, rect_count: rects.length}};
        }};

        let res = tryHit();
        if (!res.ok && res.saw_header) {{
            const firstR = a.getClientRects()[0];
            if (firstR) {{
                window.scrollBy(0, firstR.top - topSafe - 64);
                res = tryHit();
            }}
        }}
        return res;
    }})()"""


def click_wiki_link_cdp(
    tab: Any,
    candidate: dict[str, Any],
    *,
    timeout_s: float = 8.0,
    allowed_hosts: tuple[str, ...] | None = WIKI_DEFAULT_HOSTS,
    max_element_tries: int = 3,
    wait_navigation: bool = True,
) -> dict[str, Any]:
    """
    Reliably scroll to, hit-test, and real-mouse-click a Wikipedia link via CDP.
    Handles multi-line wrapped links, duplicate hidden/collapsed links, dynamic sticky
    headers, hover preview popovers, and off-domain click escape.
    """
    t0 = time.perf_counter()
    target_path = str(candidate.get("pathname") or "")
    if not target_path and candidate.get("target"):
        target_path = "/wiki/" + urllib.parse.quote(str(candidate["target"]).replace(" ", "_"), safe="/():,'-")

    old_url = ""
    with suppress(Exception):
        old_url = str(_eval_js(tab, "location.href", timeout=3.0) or "")

    attempts = 0
    last_reason = "no_match"
    for match_idx in range(max(1, max_element_tries)):
        attempts += 1
        sc = None
        with suppress(Exception):
            sc = _eval_js(tab, _find_and_scroll_candidate_js(target_path, match_idx), timeout=4.0)
        if not isinstance(sc, dict) or not sc.get("found"):
            last_reason = "no_visible_match"
            break
        time.sleep(0.045)

        ht = None
        with suppress(Exception):
            ht = _eval_js(tab, _hittest_candidate_js(target_path, match_idx), timeout=4.0)

        # If occluded by a hover preview popover or banner, clear mouse to (2, 2), dismiss, and re-test
        if isinstance(ht, dict) and not ht.get("ok") and ht.get("saw_popup"):
            with suppress(Exception):
                _cdp_call(tab, "Input.dispatchMouseEvent", {"type": "mouseMoved", "x": 2, "y": 2})
                _eval_js(tab, """(() => {
                    for (const b of document.querySelectorAll('#wmde-banner-app button, .cn-fundraising button[aria-label*="Close"], [data-wiki-banner-close]')) {
                        try { b.click(); } catch {}
                    }
                    for (const p of document.querySelectorAll('.mwe-popups, [data-wiki-popover]')) {
                        p.style.pointerEvents = 'none';
                    }
                })()""", timeout=2.0)
            time.sleep(0.06)
            with suppress(Exception):
                ht = _eval_js(tab, _hittest_candidate_js(target_path, match_idx), timeout=4.0)

        if not isinstance(ht, dict) or not ht.get("ok"):
            last_reason = str((ht or {}).get("reason") or ("occluded_popup" if (ht or {}).get("saw_popup") else "hittest_failed"))
            continue

        cx, cy = float(ht["x"]), float(ht["y"])
        _cdp_call(tab, "Input.dispatchMouseEvent", {"type": "mouseMoved", "x": cx, "y": cy})
        _cdp_call(tab, "Input.dispatchMouseEvent", {"type": "mousePressed", "x": cx, "y": cy, "button": "left", "clickCount": 1})
        _cdp_call(tab, "Input.dispatchMouseEvent", {"type": "mouseReleased", "x": cx, "y": cy, "button": "left", "clickCount": 1})
        click_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        if not wait_navigation:
            return {
                "clicked": True,
                "navigated": False,
                "escaped_external": False,
                "x": round(cx, 1),
                "y": round(cy, 1),
                "attempts": attempts,
                "rect_count": int(ht.get("rect_count", 1)),
                "top_safe": int(ht.get("top_safe", 12)),
                "click_ms": click_ms,
                "nav_wait_ms": 0.0,
                "new_url": old_url,
                "new_title": "",
                "reason": "clicked",
            }

        nav = wait_wiki_navigation(tab, old_url, timeout_s=timeout_s, allowed_hosts=allowed_hosts)
        if nav["escaped_external"]:
            return {
                "clicked": True,
                "navigated": False,
                "escaped_external": True,
                "external_url": nav.get("external_url", ""),
                "x": round(cx, 1),
                "y": round(cy, 1),
                "attempts": attempts,
                "rect_count": int(ht.get("rect_count", 1)),
                "top_safe": int(ht.get("top_safe", 12)),
                "click_ms": click_ms,
                "nav_wait_ms": nav["nav_wait_ms"],
                "new_url": nav["new_url"],
                "new_title": "",
                "reason": "escaped_external",
            }
        if nav["navigated"]:
            return {
                "clicked": True,
                "navigated": True,
                "escaped_external": False,
                "x": round(cx, 1),
                "y": round(cy, 1),
                "attempts": attempts,
                "rect_count": int(ht.get("rect_count", 1)),
                "top_safe": int(ht.get("top_safe", 12)),
                "click_ms": click_ms,
                "nav_wait_ms": nav["nav_wait_ms"],
                "new_url": nav["new_url"],
                "new_title": nav["new_title"],
                "reason": "navigated",
            }
        last_reason = "nav_timeout"

    return {
        "clicked": False,
        "navigated": False,
        "escaped_external": False,
        "x": 0.0,
        "y": 0.0,
        "attempts": attempts,
        "click_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "nav_wait_ms": 0.0,
        "new_url": old_url,
        "new_title": "",
        "reason": last_reason,
    }


def surf_wikipedia_cdp(
    tab: Any,
    *,
    start_title: str,
    target_title: str,
    api_key: str,
    redactor: Any | None = None,
    max_hops: int = 10,
    max_backtracks: int = 3,
    batch_size: int = 64,
    max_batches: int = 3,
    max_click_candidates: int = 2,
    allowed_hosts: tuple[str, ...] | None = WIKI_DEFAULT_HOSTS,
    start_url: str | None = None,
    nav_timeout_s: float = 12.0,
    call_fn: Callable[..., tuple[dict[str, Any], float]] | None = None,
) -> dict[str, Any]:
    """
    Run one complete live CDP Wikipedia link-surfing episode with:
      - Full-article zone-aware DOM link & lead extraction
      - Parallel LocalPreUploadRedactor OCR screening + gemini-decision-1 policy (0 output tokens)
      - Multi-candidate fallback clicking + stack-based backtracking + per-stage telemetry
    """
    t_ep0 = time.perf_counter()
    url0 = start_url or f"https://en.wikipedia.org/wiki/{urllib.parse.quote(start_title.replace(' ', '_'))}"
    _cdp_call(tab, "Page.navigate", {"url": url0}, timeout=nav_timeout_s)
    wait_wiki_navigation(tab, "about:blank", timeout_s=nav_timeout_s, allowed_hosts=allowed_hosts)

    path_visited: list[str] = []
    path_stack: list[tuple[str, float]] = []
    visited_norm: set[str] = set()
    dead_ends: set[str] = set()
    tried_from: dict[str, set[str]] = {}

    reached = False
    stop_reason = "max_hops"
    backtracks = 0
    click_attempts = 0
    click_misses = 0
    nav_fails = 0
    escaped_external = 0
    ocr_checked = 0
    decision_calls = 0
    deterministic_hits = 0
    total_input_tokens = 0
    total_output_tokens = 0
    leads_non_empty = 0
    leads_total = 0
    hop_log: list[dict[str, Any]] = []

    target_norm = normalize_topic(target_title)
    start_norm = normalize_topic(start_title)
    ocr_pool = ThreadPoolExecutor(max_workers=1)

    try:
        for hop in range(max_hops):
            t_hop0 = time.perf_counter()
            page = extract_wiki_page_cdp(tab, allowed_hosts=allowed_hosts)
            cur_title = str(page.get("title") or "").strip()
            page_extract = str(page.get("extract") or "").strip()
            extract_ms = float(page.get("extract_ms", 0.0))

            if not cur_title:
                stop_reason = "empty_title"
                break

            cur_norm = normalize_topic(cur_title)
            path_visited.append(cur_title)
            visited_norm.add(cur_norm)
            if not path_stack or normalize_topic(path_stack[-1][0]) != cur_norm:
                path_stack.append((cur_title, 0.0))

            if cur_norm == target_norm:
                reached = True
                stop_reason = "arrived"
                deterministic_hits += 1
                hop_log.append({
                    "hop": hop,
                    "page": cur_title,
                    "action": "arrived",
                    "deterministic": True,
                    "extract_ms": extract_ms,
                    "ocr_ms": 0.0,
                    "decision_ms": 0.0,
                    "click_nav_ms": 0.0,
                    "total_hop_ms": round((time.perf_counter() - t_hop0) * 1000.0, 1),
                })
                break

            leads_total += 1
            if len(page_extract) >= 35:
                leads_non_empty += 1

            # Capture screenshot on main thread, then run local OCR redaction IN PARALLEL with decision!
            ocr_fut = None
            t_cap0 = time.perf_counter()
            if redactor is not None:
                shot = _capture_shot(tab, fmt="jpeg", quality=85)
                cap_ms = (time.perf_counter() - t_cap0) * 1000.0

                def _run_ocr(img: Image.Image) -> float:
                    t_o0 = time.perf_counter()
                    redactor.scrub_before_upload(img, cache_key="wiki")
                    return (time.perf_counter() - t_o0) * 1000.0

                ocr_fut = ocr_pool.submit(_run_ocr, shot)
            else:
                cap_ms = 0.0

            excluded = (visited_norm | dead_ends | tried_from.get(cur_norm, set())) - {target_norm}
            all_unvisited = [
                c for c in (page.get("links") or [])
                if normalize_topic(str(c.get("target") or "")) not in excluded
            ]

            can_backtrack = len(path_stack) > 1 and backtracks < max_backtracks
            parent_progress = path_stack[-2][1] if len(path_stack) > 1 else None

            dec_kwargs: dict[str, Any] = dict(
                page_title=cur_title,
                page_extract=page_extract,
                target_topic=target_title,
                all_candidates=all_unvisited,
                api_key=api_key,
                can_backtrack=can_backtrack,
                parent_progress=parent_progress,
                batch_size=batch_size,
                max_batches=max_batches,
            )
            if call_fn is not None:
                dec_kwargs["call_fn"] = call_fn
            dec = decide_hop_from_pool(**dec_kwargs)

            ocr_ms = 0.0
            if ocr_fut is not None:
                ocr_ms = round(cap_ms + ocr_fut.result(), 1)
                ocr_checked += 1

            decision_calls += int(dec.get("decision_calls", 0))
            if dec.get("deterministic"):
                deterministic_hits += 1
            total_input_tokens += int(dec.get("total_input_tokens", 0))
            total_output_tokens += int(dec.get("total_output_tokens", 0))
            if total_output_tokens != 0:
                raise RuntimeError(f"Zero-LLM invariant violated: output_tokens={total_output_tokens}")

            cur_progress = float(dec.get("progress_score", 0.0))
            path_stack[-1] = (cur_title, cur_progress)
            action = str(dec.get("action") or "")

            if action == "arrived":
                reached = True
                stop_reason = "arrived"
                hop_log.append({
                    "hop": hop,
                    "page": cur_title,
                    "action": "arrived",
                    "deterministic": bool(dec.get("deterministic")),
                    "progress_score": cur_progress,
                    "extract_ms": extract_ms,
                    "ocr_ms": ocr_ms,
                    "decision_ms": float(dec.get("latency_ms", 0.0)),
                    "click_nav_ms": 0.0,
                    "total_hop_ms": round((time.perf_counter() - t_hop0) * 1000.0, 1),
                })
                break

            # Stagnant low-progress chain unwind (matches runner.py safeguard)
            stagnant_bt = (
                can_backtrack
                and action == "click_link"
                and not dec.get("deterministic")
                and float(dec.get("pick_conf", 1.0)) < 0.65
                and len(path_stack) >= 4
                and all(float(sc) < 0.65 for _, sc in path_stack[-3:])
            )

            def _do_backtrack(reason_label: str) -> None:
                nonlocal backtracks
                steps_back, bt_why, _bt_target = plan_backtrack_steps(
                    path_stack, tried_from, current_progress=cur_progress, max_steps=min(3, len(path_stack) - 1)
                )
                steps_back = max(1, steps_back)
                old_u = str(page.get("url") or "")
                t_bt0 = time.perf_counter()
                with suppress(Exception):
                    _cdp_call(tab, "Runtime.evaluate", {"expression": f"history.go(-{steps_back})"})
                nav_bt = wait_wiki_navigation(tab, old_u, timeout_s=5.0, allowed_hosts=allowed_hosts)
                after_norm = normalize_topic(nav_bt.get("new_title") or "")
                match_idx: int | None = None
                if after_norm:
                    for idx in range(len(path_stack) - 2, -1, -1):
                        if normalize_topic(path_stack[idx][0]) == after_norm:
                            match_idx = idx
                            break
                if match_idx is not None:
                    abandoned = path_stack[match_idx + 1 :]
                    del path_stack[match_idx + 1 :]
                else:
                    pop_n = min(steps_back, max(1, len(path_stack) - 1))
                    abandoned = path_stack[-pop_n:]
                    del path_stack[-pop_n:]
                anchor_norm = normalize_topic(path_stack[-1][0]) if path_stack else ""
                for ab_title, _ in abandoned:
                    ab_n = normalize_topic(ab_title)
                    if ab_n != start_norm:
                        dead_ends.add(ab_n)
                    if anchor_norm:
                        tried_from.setdefault(anchor_norm, set()).add(ab_n)
                if cur_norm != start_norm:
                    dead_ends.add(cur_norm)
                if anchor_norm:
                    tried_from.setdefault(anchor_norm, set()).add(cur_norm)
                backtracks += 1
                hop_log.append({
                    "hop": hop,
                    "page": cur_title,
                    "action": reason_label,
                    "backtrack_steps": steps_back,
                    "backtrack_reason": bt_why,
                    "landed_on": nav_bt.get("new_title") or "",
                    "progress_score": cur_progress,
                    "extract_ms": extract_ms,
                    "ocr_ms": ocr_ms,
                    "decision_ms": float(dec.get("latency_ms", 0.0)),
                    "click_nav_ms": round((time.perf_counter() - t_bt0) * 1000.0, 1),
                    "total_hop_ms": round((time.perf_counter() - t_hop0) * 1000.0, 1),
                })

            if action == "backtrack" or stagnant_bt:
                if not can_backtrack:
                    stop_reason = "stuck_cannot_backtrack"
                    break
                _do_backtrack("backtrack")
                continue

            if action != "click_link" or not dec.get("chosen"):
                if can_backtrack:
                    _do_backtrack("backtrack_no_choice")
                    continue
                stop_reason = action or "no_choice"
                break

            # Build ranked click queue: primary pick + top ranked backups (avoid wasted API retries)
            click_queue: list[dict[str, Any]] = [dec["chosen"]]
            seen_q = {normalize_topic(str(dec["chosen"].get("target") or ""))}
            for rk in dec.get("ranked") or []:
                rk_n = normalize_topic(str(rk.get("target") or ""))
                if rk_n and rk_n not in seen_q:
                    seen_q.add(rk_n)
                    click_queue.append(rk)

            t_clk0 = time.perf_counter()
            navigated = False
            chosen_used: dict[str, Any] | None = None
            landed_title = ""
            for cand in click_queue[:max_click_candidates]:
                click_attempts += 1
                cres = click_wiki_link_cdp(tab, cand, timeout_s=8.0, allowed_hosts=allowed_hosts)
                tried_from.setdefault(cur_norm, set()).add(normalize_topic(str(cand.get("target") or "")))
                if cres.get("escaped_external"):
                    escaped_external += 1
                    continue
                if cres.get("navigated"):
                    navigated = True
                    chosen_used = cand
                    landed_title = str(cres.get("new_title") or "")
                    break
                if not cres.get("clicked"):
                    click_misses += 1
                else:
                    nav_fails += 1

            click_nav_ms = round((time.perf_counter() - t_clk0) * 1000.0, 1)
            if navigated and chosen_used is not None:
                hop_log.append({
                    "hop": hop,
                    "page": cur_title,
                    "action": "click_link",
                    "chosen": chosen_used.get("target"),
                    "anchor": chosen_used.get("anchor"),
                    "zone": chosen_used.get("zone"),
                    "landed_on": landed_title,
                    "deterministic": bool(dec.get("deterministic")),
                    "expanded": bool(dec.get("expanded")),
                    "progress_score": cur_progress,
                    "pick_conf": float(dec.get("pick_conf", 0.0)),
                    "extract_ms": extract_ms,
                    "ocr_ms": ocr_ms,
                    "decision_ms": float(dec.get("latency_ms", 0.0)),
                    "click_nav_ms": click_nav_ms,
                    "total_hop_ms": round((time.perf_counter() - t_hop0) * 1000.0, 1),
                })
                if normalize_topic(landed_title) == target_norm:
                    path_visited.append(landed_title)
                    reached = True
                    stop_reason = "arrived"
                    break
            else:
                if can_backtrack:
                    _do_backtrack("backtrack_click_miss")
                else:
                    stop_reason = "click_failed"
                    break
    finally:
        ocr_pool.shutdown(wait=False)

    # Final arrival check in case we landed on target on the final hop
    if not reached:
        with suppress(Exception):
            fin_title = str(_eval_js(tab, "(document.querySelector('#firstHeading')?.innerText || '').trim()", timeout=3.0) or "")
            if fin_title and normalize_topic(fin_title) == target_norm:
                if not path_visited or normalize_topic(path_visited[-1]) != target_norm:
                    path_visited.append(fin_title)
                reached = True
                stop_reason = "arrived"

    attempt_hops = [h for h in hop_log if h.get("action") != "arrived"]
    hop_ms_list = [float(h.get("total_hop_ms", 0.0)) for h in attempt_hops]
    sorted_ms = sorted(hop_ms_list)
    p95_idx = min(len(sorted_ms) - 1, int(round(0.95 * (len(sorted_ms) - 1)))) if sorted_ms else 0

    def _mean_stage(key: str) -> float:
        vals = [float(h.get(key, 0.0)) for h in attempt_hops]
        return round(statistics.mean(vals), 1) if vals else 0.0

    return {
        "pair": f"{start_title} -> {target_title}",
        "reached": reached,
        "stop_reason": stop_reason,
        "hops": max(0, len(path_visited) - 1),
        "path": path_visited,
        "backtracks": backtracks,
        "click_attempts": click_attempts,
        "click_misses": click_misses,
        "nav_fails": nav_fails,
        "escaped_external": escaped_external,
        "ocr_checked": ocr_checked,
        "decision_calls": decision_calls,
        "deterministic_hits": deterministic_hits,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "leads_non_empty": leads_non_empty,
        "leads_total": leads_total,
        "wall_ms": round((time.perf_counter() - t_ep0) * 1000.0, 1),
        "mean_hop_ms": round(statistics.mean(hop_ms_list), 1) if hop_ms_list else 0.0,
        "p50_hop_ms": round(statistics.median(hop_ms_list), 1) if hop_ms_list else 0.0,
        "p95_hop_ms": round(sorted_ms[p95_idx], 1) if sorted_ms else 0.0,
        "stage_means_ms": {
            "extract_ms": _mean_stage("extract_ms"),
            "ocr_ms": _mean_stage("ocr_ms"),
            "decision_ms": _mean_stage("decision_ms"),
            "click_nav_ms": _mean_stage("click_nav_ms"),
        },
        "hop_log": hop_log,
    }
