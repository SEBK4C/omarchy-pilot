"""
Unfiltered-Internet Obstruction Detection, Human-Like Dismissal & Paywall Backtracking.

Instead of hiding everything with a CSS ad blocker, the computer-use agent looks at the real page
the way a person does and reacts as fast as a person would:

  * `dismissible_popup` (cookie wall, newsletter nag, Wikimedia fundraising banner): click the
    close / reject control with a real trusted CDP mouse click, then re-verify.
  * `paywall_deadend` (NYT, Substack, WSJ, FT, Medium): spend zero time on it and backtrack to an
    open source at once.
  * `bot_challenge` (CAPTCHA, reCAPTCHA, hCaptcha, Cloudflare Turnstile, "verify you are human",
    "unusual traffic"): **never touched**. No click, no key, no waiting it out. Backtrack.

Three layers, deterministic policy in Python on top of every model answer:

  1. `WebObstructionHandler.inspect_page_dom`  fast JS snapshot (signals, overlay coverage, ranked
     dismiss candidates, never-click rectangles).
  2. `WebObstructionHandler.classify_screenshot`  `gemini-decision-1` on the pane screenshot with
     `OBSTRUCTION_QUESTIONS` (lints clean with `decision_lint.py`), DOM safety override first.
  3. `MultiSourceNavigator`  primary URL -> Google (typed query, AI Overview / featured snippet)
     -> Wikipedia -> DuckDuckGo waterfall, so the viewer always ends on readable text.

A banner can also arrive after the page was judged clean: Wikimedia Germany's `#wmde-banner-app`
shows up 2-5 s after load. `WebObstructionHandler.sweep_late_popups` is the watchdog for that: one
DOM snapshot and nothing else while the page is clean, the full dismiss loop when something is new.

SAFETY INVARIANT (enforced in code, not left to the model):
  * A DOM bot-challenge signal classifies the page `bot_challenge` before the model is even asked.
  * The vision model flags a challenge at a deliberately low probability floor.
  * A challenge page gets no `Input.*` event of any kind.
  * Dismiss candidates never include an iframe, a captcha container, a control whose label reads
    like a human check, or a point inside a never-click rectangle. `trusted_click` re-checks the
    rectangles from the last DOM snapshot of that tab and refuses.

The cutoffs in `OBSTRUCTION_CUTOFFS` are starting values, not tuned on labeled screenshots yet.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import random
import re
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable

from PIL import Image

from .decision_gates import GeminiDecisionGateClient
from .excalidraw_bridge import CDPClient

# ---------------------------------------------------------------------------
# Decision questions (gemini-decision-1, multimodal). Lint: 0 findings.
# No `criteria` on the `noul` questions: terms are defined inside the instructions.
# ---------------------------------------------------------------------------

OBSTRUCTION_QUESTIONS: dict[str, Any] = {
    "page_state": {
        "type": "choice",
        "instructions": "Which category best matches what this browser screenshot shows to the viewer?",
        "criteria": {
            "clean_readable": (
                "Main article or search answer is plainly visible and unobstructed, with nothing covering it."
            ),
            "dismissible_popup": (
                "Cookie consent modal, newsletter signup popup, fundraising banner (for example a "
                "Wikipedia/Wikimedia donate banner), app prompt, or floating overlay partially or fully "
                "covering content that can likely be dismissed via a close, reject, accept or continue button."
            ),
            "paywall_deadend": (
                "Hard or metered subscription paywall (for example New York Times, Substack paid post, WSJ, "
                "FT, Medium member-only) covering content or cutting the article off after one or two preview "
                "lines with a subscribe or sign-in wall, so viewers cannot read the substance."
            ),
            "bot_challenge": (
                "CAPTCHA, 'verify you are human', 'unusual traffic', reCAPTCHA, hCaptcha, or Cloudflare "
                "Turnstile security check."
            ),
            "blank_or_error": "Loading spinner, blank screen, 403/404 page, or connection error.",
            "other": "Unclear or ambiguous page state that fits none of the categories above.",
        },
    },
    "has_dismiss_button": {
        "type": "noul",
        "instructions": (
            "Does this screenshot show a plainly visible control for getting rid of a popup, banner or "
            "overlay, such as a close X, Reject, Accept, No thanks, Maybe later, or Continue reading button? "
            "Answer yes only when such a control sits on a popup, banner or overlay; answer no when the page "
            "shows no overlay at all, and answer no for a checkbox or puzzle belonging to a human-verification check."
        ),
    },
    "content_useful": {
        "type": "noul",
        "instructions": (
            "Does this screenshot show enough substantive text for a human viewer to understand the topic "
            "without scrolling past a banner, popup or paywall? Answer yes when several sentences of the "
            "article body or of a search answer can be read as shown; answer no when a banner, modal, "
            "subscribe wall, security check, error page or textless page takes the place of that text."
        ),
    },
}

PAGE_CLASSES = (
    "clean_readable",
    "dismissible_popup",
    "paywall_deadend",
    "bot_challenge",
    "blank_or_error",
    "other",
)

# Starting values. Tune on labeled pane screenshots before trusting the coverage numbers.
OBSTRUCTION_CUTOFFS: dict[str, float] = {
    "page_state": 0.50,          # top-choice confidence needed to act on a class
    "content_useful": 0.60,      # P(yes) needed to call a page readable
    "has_dismiss_button": 0.55,  # P(yes) that corroborates an unclear popup
    "bot_challenge_floor": 0.25, # P(bot_challenge) at or above this is a challenge, even if not top choice
    "overlay_coverage": 0.12,    # viewport share covered by overlays that counts as "obstructed" in the DOM
}

OPEN_SOURCES = ("wikipedia", "duckduckgo", "arxiv", "pubmed", "openalex")

# `banner` values the page-side scan puts on a dismiss candidate that sits inside a visible Wikimedia
# fundraising banner or a modal dialog. See `WebObstructionHandler.sweep_late_popups`.
LATE_BANNER_KINDS = ("wmde", "centralnotice", "dialog")

# ---------------------------------------------------------------------------
# Page-side JavaScript (each snippet starts with a marker comment so tests can route it)
# ---------------------------------------------------------------------------

# Label rules shared by the main-frame snapshot and the consent-iframe snapshot. Every label here was
# either in the first version or seen on the live unfiltered web on 2026-12-04: "Reject all cookies"
# (Le Monde), "I do not agree" / "Yes, I agree" (BBC), "I Accept" (WIRED), "Consent and continue"
# (DER SPIEGEL, Sourcepoint iframe), "Alle ablehnen" (Google, German consent).
_DISMISS_RULES_JS = r"""
  // [priority, kind, pattern on the short visible label]. Decline before close before accept.
  const RULES = [
    [100, 'reject', /^(reject( all)?( cookies)?|decline( all)?( cookies)?|deny( all)?|refuse( all)?( cookies)?|i (do not|don['’]t) (agree|accept|consent)|(do not|don['’]t) (agree|accept|consent)|disagree|i disagree|alle ablehnen|ablehnen|tout refuser|refuser( tout)?|continuer sans accepter|rechazar( todo)?|rifiuta( tutto)?|(only|use) (necessary|essential)( cookies)?( only)?|necessary( cookies)? only|essential( cookies)? only|nur notwendige.*)$/i],
    [90, 'decline', /^(no,? thanks?\.?|no thank you|not now|maybe later|later|skip|skip for now|not interested|nein,? danke|i('| ha)ve already donated|i already donated|ich habe bereits gespendet|remind me later)$/i],
    [85, 'continue', /^(continue reading|keep reading|continue without (accepting|agreeing|subscribing|supporting|signing up)|continue to (the )?(site|article|website)|read (the )?article)$/i],
    [80, 'close', /^(×|✕|✖|⨯|x|close|close (this |the )?(banner|dialog|modal|popup|window|message|overlay|notice|ad)|dismiss|schlie(ß|ss)en|(dialog|banner|fenster|popup|pop-up|hinweis|overlay|meldung|anzeige) schlie(ß|ss)en|fermer|fermer (la fenêtre|le bandeau|la bannière)|cerrar|chiudi|sluiten)$/i],
    [60, 'acknowledge', /^(got it!?|ok(ay)?!?|understood|i understand|verstanden|alright)$/i],
    [40, 'accept', /^(accept( all)?( cookies)?|i accept|agree( to all)?|i agree|yes,? i agree|allow( all)?( cookies)?|(consent|accept|agree) (and|&) (continue|close|proceed)|alle akzeptieren|akzeptieren|zustimmen|(zustimmen|akzeptieren|einwilligen) (und|&) weiter|tout accepter|accepter( et continuer)?|aceptar( todo)?|accetta( tutto)?)$/i],
  ];
  const CLOSE_ARIA = /^(close|dismiss|schlie(ß|ss)en|fermer|cerrar|chiudi|sluiten)\b/i;
  const CLOSE_CLASS = /(^|[-_ ])(close|dismiss|closebutton|closebtn)([-_ ]|$)|close[-_]?(button|btn|icon)|modal__close|closeButton/i;
  const HUMAN_CHECK = /captcha|robot|human|verif|challenge|security check|not a bot|puzzle/i;
  const SIDE_EFFECT = /subscri|abonn|sign ?(in|up)|log ?in|anmelden|register|donat|spenden|\bpay|\bbuy|purchase|upgrade|trial|install|download|\bapp\b/i;
  // "Consent and continue ›" is the same button as "Consent and continue"
  const cleanLabel = (s) => String(s || '').replace(/\s+/g, ' ').replace(/[\s›»>→▸▶❯]+$/u, '').trim();
  // -> [priority, kind] for a control a person would press to get rid of a banner, else null
  const ruleFor = (text, aria, ident) => {
    if (HUMAN_CHECK.test(text + ' ' + aria + ' ' + ident)) return null;
    let priority = 0;
    let kind = '';
    const label = cleanLabel(text) || cleanLabel(aria);
    if (label && label.length <= 44) {
      for (const [p, k, re] of RULES) { if (re.test(label)) { priority = p; kind = k; break; } }
    }
    if (!priority && text.length <= 2 && CLOSE_ARIA.test(aria)) { priority = 80; kind = 'close'; }
    if (!priority && text.length <= 2 && CLOSE_CLASS.test(ident)) { priority = 70; kind = 'close'; }
    if (!priority) return null;
    if (priority <= 60 && SIDE_EFFECT.test(label)) return null;
    return [priority, kind];
  };
"""

_INSPECT_DOM_JS = r"""/*omarchy:inspect_dom*/
(() => {
  const vw = Math.max(1, window.innerWidth || document.documentElement.clientWidth || 1);
  const vh = Math.max(1, window.innerHeight || document.documentElement.clientHeight || 1);
  const norm = (s) => String(s || '').replace(/\s+/g, ' ').trim();
  const textOf = (el) => norm(el ? (el.innerText || el.textContent || '') : '');
  const rectOf = (el) => {
    const r = el.getBoundingClientRect();
    return { x: r.left, y: r.top, w: r.width, h: r.height };
  };
  const inViewport = (r) => r.w >= 4 && r.h >= 4 && r.x < vw && r.y < vh && r.x + r.w > 0 && r.y + r.h > 0;
  const shown = (el) => {
    try {
      if (typeof el.checkVisibility === 'function' && !el.checkVisibility({
        checkOpacity: true, checkVisibilityCSS: true, opacityProperty: true, visibilityProperty: true,
      })) return false;
    } catch (e) {}
    const st = getComputedStyle(el);
    return st.display !== 'none' && st.visibility !== 'hidden' && Number(st.opacity || 1) > 0.05;
  };
  const visibleRect = (el) => {
    if (!el || !el.isConnected) return null;
    const r = rectOf(el);
    return inViewport(r) && shown(el) ? r : null;
  };
  const areaShare = (r) => {
    const w = Math.max(0, Math.min(vw, r.x + r.w) - Math.max(0, r.x));
    const h = Math.max(0, Math.min(vh, r.y + r.h) - Math.max(0, r.y));
    return (w * h) / (vw * vh);
  };
  const qsa = (sel, root) => {
    try { return Array.from((root || document).querySelectorAll(sel)); } catch (e) { return []; }
  };
  const round = (n) => Math.round(n * 10) / 10;

  const href = location.href;
  const title = document.title || '';
  const body = document.body || document.documentElement;
  const bodyText = textOf(body);
  const shortPage = bodyText.length < 2500;

  // ---- 1. Bot challenge signals + never-click rectangles ---------------------------------
  const bot = new Set();
  const neverClick = [];
  const CAPTCHA_SEL = [
    ['recaptcha', 'iframe[src*="recaptcha" i], iframe[title*="recaptcha" i], .g-recaptcha, #recaptcha, [class*="recaptcha" i]'],
    ['hcaptcha', 'iframe[src*="hcaptcha" i], iframe[title*="hcaptcha" i], .h-captcha, [class*="hcaptcha" i]'],
    ['turnstile', 'iframe[src*="challenges.cloudflare.com" i], .cf-turnstile, [class*="turnstile" i], #cf-chl-widget, #challenge-form, #challenge-stage, #cf-challenge-running, .cf-browser-verification'],
    ['captcha_widget', 'iframe[src*="captcha" i], iframe[title*="captcha" i], #px-captcha, [id*="captcha" i], [class*="captcha" i], iframe[src*="arkoselabs" i], iframe[src*="funcaptcha" i], iframe[src*="perimeterx" i], iframe[src*="datadome" i], iframe[src*="geetest" i], iframe[title*="human" i], iframe[title*="verif" i], iframe[title*="robot" i], iframe[title*="security check" i], [class*="anomaly-modal" i], [data-testid*="anomaly" i]'],
  ];
  const captchaEls = new Set();
  for (const [name, sel] of CAPTCHA_SEL) {
    for (const el of qsa(sel)) {
      captchaEls.add(el);
      const r = rectOf(el);
      if (r.w > 0 && r.h > 0 && neverClick.length < 24) {
        neverClick.push({ x: round(r.x), y: round(r.y), w: round(r.w), h: round(r.h) });
      }
      // The invisible reCAPTCHA v3 badge is never clicked, but it is not a challenge on its own.
      if (el.closest('.grecaptcha-badge')) continue;
      if (visibleRect(el) && r.w >= 40 && r.h >= 20) bot.add(name);
    }
  }
  const inCaptcha = (el) => {
    for (const c of captchaEls) { if (c === el || c.contains(el)) return true; }
    return false;
  };
  if (/\/sorry\/index|\/sorry\/?\?|google\.[a-z.]+\/sorry\b/i.test(href)) bot.add('sorry_index_url');
  if (/\/cdn-cgi\/challenge-platform|__cf_chl_|challenges\.cloudflare\.com/i.test(href)) bot.add('cloudflare_challenge_url');
  const BOT_TEXT = [
    ['verify_human_text', /verif(y|ying) (that )?you(\s+are|['’]re) (a )?human|human verification|prove (that )?you(\s+are|['’]re) (a )?human|confirm (that )?you(\s+are|['’]re) (a )?human/i],
    ['unusual_traffic_text', /unusual traffic|automated (queries|requests)|bots use duckduckgo too/i],
    ['robot_check_text', /are you a robot|not a robot|complete the (security check|captcha)|press (and|&) hold|performing security verification|checking (if the site connection is secure|your browser before)|review the security of your connection/i],
  ];
  const BOT_TITLE = /^just a moment|attention required|are you (a )?(human|robot)|verif(y|ying) (that )?you are (a )?human|security check|bot verification|access to this page has been denied|pardon our interruption/i;
  const scanBotText = (txt) => { for (const [name, re] of BOT_TEXT) { if (re.test(txt)) bot.add(name); } };
  // Phrase matches only count on a short page (a challenge page is tiny; an article about CAPTCHAs is not)
  if (shortPage) {
    scanBotText(bodyText);
    if (BOT_TITLE.test(title)) bot.add('challenge_title');
  }

  // ---- 2. Overlay roots (fixed / sticky / dialog / known banners) -------------------------
  const KNOWN_BANNERS = [
    '#centralNotice', '.cn-fundraising', '#frb-inline', '.frb', '#wmde-banner-app', '.wmde-banner',
    '.wmde-banner-wrapper', '#onetrust-banner-sdk', '#onetrust-pc-sdk', '.fc-consent-root',
    '#CybotCookiebotDialog', '.qc-cmp2-container', '#didomi-host', '[id^="sp_message_container"]',
    '#usercentrics-root', '.cky-consent-container', '#cookie-banner', '#cookie-consent',
    '[id*="cookie-banner" i]', '[class*="cookie-banner" i]', '[class*="cookie-consent" i]',
    '[class*="cookieconsent" i]', '[id*="cookieconsent" i]', '[class*="consent-banner" i]',
    '[class*="newsletter-popup" i]', '[class*="newsletter-modal" i]',
    '[role="dialog"]', '[role="alertdialog"]', '[aria-modal="true"]', 'dialog[open]',
  ].join(', ');
  const CHROME_SEL = 'header, nav, [role="banner"], [role="navigation"], [role="toolbar"], [role="search"]';
  const CONSENT_WORDS = /cookie|consent|donat|spende|gdpr|privacy/i;
  const overlaySet = new Set();
  const considerOverlay = (el, known) => {
    if (!el || el === body || el === document.documentElement) return;
    if ((el.id || '').toLowerCase().startsWith('omarchy')) return;  // our own stage pills / HUD
    const r = visibleRect(el);
    if (!r) return;
    const share = areaShare(r);
    if (share < (known ? 0.004 : 0.02)) return;
    const txt = textOf(el);
    // The page itself in a fixed app shell is not an overlay
    if (!known && bodyText.length > 1500 && txt.length > 0.6 * bodyText.length) return;
    if (!known) {
      const chrome = el.matches(CHROME_SEL) || Boolean(el.closest(CHROME_SEL));
      const thinTopBar = r.y <= 2 && r.h <= 0.14 * vh && r.w >= 0.6 * vw;
      if ((chrome || thinTopBar) && !CONSENT_WORDS.test(txt)) return;
    }
    overlaySet.add(el);
  };
  for (const el of qsa(KNOWN_BANNERS)) considerOverlay(el, true);
  const all = qsa('*', body);
  const SKIP_TAGS = new Set(['SCRIPT', 'STYLE', 'LINK', 'META', 'NOSCRIPT', 'TEMPLATE', 'BR', 'OPTION', 'PATH']);
  for (let i = 0; i < all.length && i < 9000; i++) {
    const el = all[i];
    if (SKIP_TAGS.has(el.tagName)) continue;
    const st = getComputedStyle(el);
    if (st.position === 'fixed') {
      considerOverlay(el, false);
    } else if (st.position === 'sticky') {
      const z = parseInt(st.zIndex, 10);
      if (Number.isFinite(z) && z >= 10) considerOverlay(el, false);
    }
  }
  // Keep outermost roots only
  const overlays = Array.from(overlaySet).filter(
    (el) => !Array.from(overlaySet).some((o) => o !== el && o.contains(el))
  );
  const inOverlay = (el) => overlays.some((o) => o === el || o.contains(el));
  // Banners that are injected seconds after load (CentralNotice / Wikimedia Germany fundraising) and
  // modal dialogs. A dismiss control inside a visible one is tagged, so `sweep_late_popups` can react
  // to a banner the coverage number alone would miss.
  const LATE_BANNERS = '#wmde-banner-app, .wmde-banner, .wmde-banner-wrapper, #centralNotice, .cn-fundraising, [role="dialog"], [role="alertdialog"], [aria-modal="true"], dialog[open]';
  const bannerKind = (el) => {
    let b = el.closest(LATE_BANNERS);
    while (b && !visibleRect(b)) b = b.parentElement ? b.parentElement.closest(LATE_BANNERS) : null;
    if (!b) return '';
    if (b.matches('#wmde-banner-app, .wmde-banner, .wmde-banner-wrapper')) return 'wmde';
    return b.matches('#centralNotice, .cn-fundraising') ? 'centralnotice' : 'dialog';
  };

  // Coverage: share of a viewport sample grid whose top-most element belongs to an overlay
  let covered = 0;
  let samples = 0;
  const NX = 16, NY = 10;
  for (let ix = 0; ix < NX; ix++) {
    for (let iy = 0; iy < NY; iy++) {
      const px = ((ix + 0.5) / NX) * vw;
      const py = ((iy + 0.5) / NY) * vh;
      const top = document.elementFromPoint(px, py);
      samples += 1;
      if (top && inOverlay(top)) covered += 1;
    }
  }
  const coverage = samples ? covered / samples : 0;
  const overlayTexts = overlays.map((o) => textOf(o).slice(0, 1200));
  for (const t of overlayTexts) scanBotText(t);

  // ---- 3. Dismiss candidates ---------------------------------------------------------------
__DISMISS_RULES__
  // Known dismiss controls on common consent managers and banners: [selector, priority, kind]
  const KNOWN_DISMISS = [
    ['#W0wltc', 100, 'reject'],                                   // Google "Reject all"
    ['#onetrust-reject-all-handler', 100, 'reject'],
    ['#CybotCookiebotDialogBodyButtonDecline', 100, 'reject'],
    ['.fc-cta-do-not-consent', 100, 'reject'],
    ['#didomi-notice-disagree-button', 100, 'reject'],
    ['.wmde-banner-close, .wmde-banner-close-button, .frb-close, .cn-closeButton, #frb-close', 80, 'close'],
    ['[data-testid="close-modal"], [data-testid="modal-close"], button.modal-close', 80, 'close'],
  ];

  const cssPath = (el) => {
    if (el.id) return '#' + CSS.escape(el.id);
    const parts = [];
    let n = el;
    for (let d = 0; n && n.nodeType === 1 && d < 4; d++) {
      if (n.id) { parts.unshift('#' + CSS.escape(n.id)); break; }
      let s = n.tagName.toLowerCase();
      s += Array.from(n.classList).slice(0, 2).map((c) => '.' + CSS.escape(c)).join('');
      const p = n.parentElement;
      if (p) {
        const sib = Array.from(p.children).filter((c) => c.tagName === n.tagName);
        if (sib.length > 1) s += ':nth-of-type(' + (sib.indexOf(n) + 1) + ')';
      }
      parts.unshift(s);
      n = p;
    }
    return parts.join(' > ');
  };
  const insideNeverClick = (x, y) => neverClick.some((r) => x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h);

  const cands = [];
  const taken = [];
  const offscreen = [];
  const tryCandidate = (el, forced, rescued) => {
    if (!el || el.tagName === 'IFRAME' || el.tagName === 'INPUT' && /checkbox|radio/i.test(el.type || '')) return;
    if (inCaptcha(el) || el.closest('iframe')) return;
    if (taken.some((t) => t === el || t.contains(el))) return;
    if (!el.isConnected || !shown(el)) return;
    const r = rectOf(el);
    if (r.w < 8 || r.h < 8) return;
    const text = norm(el.innerText || el.value || '').slice(0, 80);
    const aria = norm(el.getAttribute('aria-label') || el.getAttribute('title') || '').slice(0, 80);
    const ident = [el.id || '', typeof el.className === 'string' ? el.className : '', el.getAttribute('data-testid') || ''].join(' ');
    if (HUMAN_CHECK.test(text + ' ' + aria + ' ' + ident)) return;
    const rule = forced || ruleFor(text, aria, ident);
    if (!rule) return;
    const priority = rule[0];
    const kind = rule[1];
    const cx = r.x + r.w / 2;
    const cy = r.y + r.h / 2;
    if (cx < 1 || cy < 1 || cx > vw - 1 || cy > vh - 1) {
      // Rendered, but scrolled out of its banner (WIRED's "I Accept" sits 1 px under a 477 px pane)
      if (!rescued && offscreen.length < 8) offscreen.push([el, [priority, kind]]);
      return;
    }
    if (insideNeverClick(cx, cy)) return;
    const top = document.elementFromPoint(cx, cy);
    if (!top || !(top === el || el.contains(top))) return;  // covered by something else
    taken.push(el);
    cands.push({
      x: round(cx), y: round(cy), w: round(r.w), h: round(r.h),
      text, aria, selector: cssPath(el), priority, kind, scrolled: Boolean(rescued), banner: bannerKind(el),
    });
  };
  for (const [sel, p, k] of KNOWN_DISMISS) { for (const el of qsa(sel)) tryCandidate(el, [p, k], false); }
  // A close control named by its class counts only on a banner or overlay: `.close-button` alone is
  // also a video player's or a side panel's button.
  for (const el of qsa('.banner__close-button, .close-button')) {
    if (inOverlay(el) || bannerKind(el)) tryCandidate(el, [80, 'close'], false);
  }
  // Every button of a Wikimedia banner goes through the label rules, never a forced match: on the live
  // banner (de.wikipedia.org, 2026-12-04) `[id*="wmde" i] button` is "Schließen", "Jetzt spenden" and
  // "Was Ihre Spende bewirkt", and only the first may be pressed. An icon-only close X ranks with the
  // labelled close controls here instead of one step under them.
  for (const el of qsa('[class*="wmde" i] button, [id*="wmde" i] button, [class*="wmde" i] [role="button"], [id*="wmde" i] [role="button"], #centralNotice button, .cn-fundraising button')) {
    const iconOnly = norm(el.innerText || '').length <= 2;
    const cls = typeof el.className === 'string' ? el.className : '';
    tryCandidate(el, iconOnly && CLOSE_CLASS.test((el.id || '') + ' ' + cls) ? [80, 'close'] : null, false);
  }
  const CLICKABLE = 'button, [role="button"], a, input[type="button"], input[type="submit"], [aria-label], [class*="close" i], [data-testid*="close" i], [data-dismiss], summary, [tabindex]';
  for (const root of overlays) {
    if (root.matches(CLICKABLE)) tryCandidate(root, null, false);
    for (const el of qsa(CLICKABLE, root)) tryCandidate(el, null, false);
    // An icon-only button in the top-right corner of a banner is its close X, labelled or not
    // (Le Monde's subscription bar). Ranked under every labelled close, above "accept".
    const rr = visibleRect(root);
    if (!rr) continue;
    // Not for a bar pinned to the top edge: its corner icon is a menu, a search or an account button
    if (rr.y <= 2 && rr.w >= 0.9 * vw && rr.h < 0.3 * vh) continue;
    if (textOf(root).length < 20) continue;
    for (const el of qsa('button, [role="button"], a', root)) {
      if (norm(el.innerText || '') || !el.querySelector('svg, img, i, span')) continue;
      const r = rectOf(el);
      if (r.w < 14 || r.h < 14 || r.w > 72 || r.h > 72) continue;
      const cx = r.x + r.w / 2, cy = r.y + r.h / 2;
      if (cx >= rr.x + rr.w * 0.8 && cy <= rr.y + Math.max(64, rr.h * 0.35)) tryCandidate(el, [65, 'close'], false);
    }
  }
  // A person scrolls a banner to reach its buttons. Only controls of an overlay / known banner get here,
  // only when nothing better is already on screen, and never on a page with a bot-challenge signal.
  offscreen.sort((a, b) => b[1][0] - a[1][0]);
  const bestOnScreen = cands.reduce((m, c) => Math.max(m, c.priority), 0);
  if (bot.size === 0 && offscreen.length && offscreen[0][1][0] > bestOnScreen) {
    try { offscreen[0][0].scrollIntoView({ block: 'center', inline: 'nearest', behavior: 'instant' }); } catch (e) {}
    for (const [el, rule] of offscreen) tryCandidate(el, rule, true);
  }
  cands.sort((a, b) => (b.priority - a.priority) || (a.y - b.y) || (a.x - b.x));

  // ---- 3b. Consent-manager iframes (Sourcepoint on SPIEGEL / BBC, ...) ----------------------
  // The buttons live in another document, so the page-side scan above cannot see them. Report the
  // frames here; Python reads their buttons over CDP. A frame that looks like a human check, a
  // login or a payment widget is never reported.
  const CONSENT_FRAME = /sp_message|sourcepoint|privacy-mgmt|consent|cookie|gdpr|onetrust|didomi|trustarc|truste|quantcast|usercentrics|cookiebot|iubenda|fundingchoices|privacy/i;
  const NOT_CONSENT_FRAME = /captcha|challenge|turnstile|arkose|perimeterx|datadome|human|verif|robot|login|sign-?in|oauth|\bauth\b|account|password|enter-email|subscribe|pay\.|payment|checkout|stripe|paypal/i;
  const consentFrames = [];
  if (bot.size === 0) {
    for (const f of qsa('iframe')) {
      if (inCaptcha(f)) continue;
      const src = f.src || '';
      // Host + path only: NYT's login frame carries "response_type=cookie" in its query string
      const ident = [f.id || '', f.name || '', f.title || '', typeof f.className === 'string' ? f.className : '', src.split(/[?#]/)[0]].join(' ');
      if (!/^https?:/i.test(src) || NOT_CONSENT_FRAME.test(ident) || !CONSENT_FRAME.test(ident)) continue;
      const r = visibleRect(f);
      if (!r || r.w < 160 || r.h < 80) continue;
      const cs = getComputedStyle(f);
      consentFrames.push({
        src: src.slice(0, 600), id: (f.id || '').slice(0, 80), title: (f.title || '').slice(0, 80),
        x: round(r.x + f.clientLeft + (parseFloat(cs.paddingLeft) || 0)),
        y: round(r.y + f.clientTop + (parseFloat(cs.paddingTop) || 0)),
        w: f.clientWidth, h: f.clientHeight,
      });
      if (consentFrames.length >= 3) break;
    }
  }
  const hasDecline = cands.some((c) => c.priority >= 80);

  // ---- 4. Paywall signals ------------------------------------------------------------------
  const pay = new Set();
  const strong = new Set();
  const addPay = (name, isStrong) => { pay.add(name); if (isStrong) strong.add(name); };
  const anyVisible = (sel) => qsa(sel).some((el) => Boolean(visibleRect(el)));
  if (anyVisible('#gateway-content, [data-testid="gateway-content"], [data-testid*="paywall" i], #gateway-content-wrapper')) addPay('nyt_gateway', true);
  if (anyVisible('.paywall, [data-testid="paywall"], [class*="paywall" i], [id*="paywall" i], [class*="regwall" i], [id*="regwall" i]')) addPay('paywall_element', true);
  // Substack puts its paywall block after the free preview (2,749 px down on a real paid post): it is
  // rendered but nowhere near the viewport, and a person only finds out after reading into it.
  const paywallBlock = qsa('.paywall, [data-testid="paywall"], #paywall').find((el) => {
    if (!el.isConnected || !shown(el)) return false;
    const r = rectOf(el);
    return r.w >= 160 && r.h >= 60
      && /subscri|sign ?in|log ?in|paid|member|unlock|free trial|claim|continue reading|keep reading|purchase/i.test(textOf(el).slice(0, 500));
  });
  if (paywallBlock && !pay.has('paywall_element')) addPay('paywall_block_below_fold', true);
  if (anyVisible('#cx-snippet-promotion, .snippet-promotion, [class*="snippet-promotion" i], #cx-snippet-overlay')) addPay('wsj_snippet_wall', true);
  if (anyVisible('#barrier-page, .barrier, [class*="barrier-page" i], [data-component="barrier" i]')) addPay('ft_barrier', true);
  if (anyVisible('.meteredContent, article.meteredContent')) addPay('medium_metered', true);
  if (anyVisible('.tp-modal, .tp-backdrop, [class*="piano-" i][class*="offer" i]')) addPay('piano_offer_modal', true);
  const tokenHit = qsa('[id*="meter" i], [class*="meter" i], [data-testid*="meter" i]').some((el) => {
    const ident = [el.id || '', typeof el.className === 'string' ? el.className : '', el.getAttribute('data-testid') || ''].join(' ');
    return /(^|[-_ ])(meter|metered|metering)([-_ ]|$)/i.test(ident) && Boolean(visibleRect(el));
  });
  if (tokenHit) addPay('meter_element', false);
  const PAY_TEXT = [
    ['paid_subscribers_text', /this (post|article|story|content|episode) is for (paid|paying) subscribers|for (paid|paying) subscribers only|subscribers[- ]only (post|article|content)/i],
    ['subscribe_to_read_text', /subscribe to (continue|keep) reading|subscribe to read|subscribe to unlock|to (continue|keep) reading,? (please )?(subscribe|sign in|log in|create)|continue reading your article with/i],
    ['member_only_text', /member-only story|available to (medium )?members only|read the full story with/i],
    ['article_limit_text', /you(['’]ve| have) (reached|hit|used) your (free |monthly )?(article )?limit|you have \w+ free articles? (left|remaining)|your free articles? (have|has) (run out|expired)/i],
    ['already_subscriber_text', /already a (subscriber|member)\?/i],
    ['login_wall_text', /log in to continue|sign in to (continue|keep) reading|create (a|your) free account to (continue|keep) reading|this (story|article) is free to read/i],
  ];
  const scanPayText = (txt, weightStrong) => {
    for (const [name, re] of PAY_TEXT) { if (re.test(txt)) addPay(name, weightStrong && name !== 'already_subscriber_text'); }
  };
  for (const t of overlayTexts) scanPayText(t, true);
  scanPayText(bodyText.slice(0, 6000), shortPage);
  const lockStyle = (el) => { const st = getComputedStyle(el); return st.overflowY === 'hidden' || st.overflow === 'hidden' || st.position === 'fixed'; };
  const scrollLocked = lockStyle(body) || lockStyle(document.documentElement);
  if (scrollLocked && !hasDecline) {
    for (let i = 0; i < overlays.length; i++) {
      const t = overlayTexts[i];
      const r = visibleRect(overlays[i]);
      if (!r || areaShare(r) <= 0.35) continue;
      if (/subscri|paid|paying|member|unlock|premium/i.test(t) && /subscri|sign ?in|log ?in|register|member/i.test(t)
          && !/cookie|consent|gdpr|partners|personali[sz]/i.test(t)) {
        addPay('locked_scroll_subscribe_overlay', true);
      }
    }
  }

  // What the page is about, for the backtrack query when the caller has none of its own
  const ogTitle = document.querySelector('meta[property="og:title"], meta[name="twitter:title"]');
  const h1 = document.querySelector('article h1, main h1, h1');
  const headline = norm((ogTitle && ogTitle.content) || (h1 && h1.innerText) || title).slice(0, 160);

  return {
    url: href,
    title: title,
    headline: headline,
    ready_state: document.readyState,
    viewport: { w: vw, h: vh },
    visible_text_len: bodyText.length,
    bot_challenge_signals: Array.from(bot),
    paywall_signals: Array.from(pay),
    paywall_strong_signals: Array.from(strong),
    overlay_coverage_ratio: Math.round(coverage * 1000) / 1000,
    overlay_count: overlays.length,
    body_scroll_locked: scrollLocked,
    dismiss_candidates: cands.slice(0, 12),
    consent_frames: consentFrames,
    never_click_rects: neverClick,
  };
})()
""".replace("__DISMISS_RULES__", _DISMISS_RULES_JS)

# Runs INSIDE one consent-manager iframe (never in a frame that looks like a human check). Same label
# rules as the page-side scan; coordinates are local to the frame's own viewport.
_FRAME_DISMISS_JS = r"""/*omarchy:frame_dismiss*/
(() => {
  const vw = Math.max(1, window.innerWidth || 1);
  const vh = Math.max(1, window.innerHeight || 1);
  const norm = (s) => String(s || '').replace(/\s+/g, ' ').trim();
  const round = (n) => Math.round(n * 10) / 10;
  const shown = (el) => {
    try {
      if (typeof el.checkVisibility === 'function' && !el.checkVisibility({
        checkOpacity: true, checkVisibilityCSS: true, opacityProperty: true, visibilityProperty: true,
      })) return false;
    } catch (e) {}
    const st = getComputedStyle(el);
    return st.display !== 'none' && st.visibility !== 'hidden' && Number(st.opacity || 1) > 0.05;
  };
__DISMISS_RULES__
  const text = norm(document.body ? (document.body.innerText || '') : '');
  const challenge = /captcha|verif(y|ying) (that )?you(\s+are|['’]re) (a )?human|human verification|are you a robot|not a robot|unusual traffic|security check|press (and|&) hold/i.test(text)
    || Boolean(document.querySelector('iframe[src*="captcha" i], iframe[title*="captcha" i], .g-recaptcha, .h-captcha, .cf-turnstile, [class*="captcha" i], [id*="captcha" i]'));
  const consent = /cookie|consent|privacy|datenschutz|tracking|advertis|werbung|einwillig|données|confidentialit|partners/i.test(text);
  const cands = [];
  const offscreen = [];
  const consider = (el, known, rescued) => {
    if (el.tagName === 'INPUT' && /checkbox|radio/i.test(el.type || '')) return;
    if (!el.isConnected || !shown(el)) return;
    const r = el.getBoundingClientRect();
    if (r.width < 8 || r.height < 8) return;
    const label = norm(el.innerText || el.value || '').slice(0, 80);
    const aria = norm(el.getAttribute('aria-label') || el.getAttribute('title') || '').slice(0, 80);
    const ident = [el.id || '', typeof el.className === 'string' ? el.className : ''].join(' ');
    const rule = known || ruleFor(label, aria, ident);
    if (!rule) return;
    const cx = r.left + r.width / 2;
    const cy = r.top + r.height / 2;
    if (cx < 1 || cy < 1 || cx > vw - 1 || cy > vh - 1) {
      if (!rescued && offscreen.length < 8) offscreen.push([el, rule]);
      return;
    }
    const top = document.elementFromPoint(cx, cy);
    if (!top || !(top === el || el.contains(top))) return;
    const sel = el.tagName.toLowerCase() + (el.id ? '#' + el.id : '')
      + (typeof el.className === 'string' && el.className.trim() ? '.' + el.className.trim().split(/\s+/).slice(0, 2).join('.') : '');
    cands.push({
      x: round(cx), y: round(cy), w: round(r.width), h: round(r.height),
      text: label, aria, selector: sel.slice(0, 120), priority: rule[0], kind: rule[1], scrolled: Boolean(rescued),
    });
  };
  if (!challenge && consent) {
    for (const el of document.querySelectorAll('button, [role="button"], a, input[type="button"], input[type="submit"]')) consider(el, null, false);
    // BBC's "I do not agree" sits 3 px under a 477 px pane: scroll the message like a person would
    offscreen.sort((a, b) => b[1][0] - a[1][0]);
    const bestOnScreen = cands.reduce((m, c) => Math.max(m, c.priority), 0);
    if (offscreen.length && offscreen[0][1][0] > bestOnScreen) {
      try { offscreen[0][0].scrollIntoView({ block: 'center', inline: 'nearest', behavior: 'instant' }); } catch (e) {}
      for (const [el, rule] of offscreen) consider(el, rule, true);
    }
    cands.sort((a, b) => (b.priority - a.priority) || (a.y - b.y) || (a.x - b.x));
  }
  return {
    url: location.href, viewport: { w: vw, h: vh }, challenge, consent,
    text_len: text.length, candidates: cands.slice(0, 8),
  };
})()
""".replace("__DISMISS_RULES__", _DISMISS_RULES_JS)

# Cheap page-settle probe for `_goto`: a consent manager paints 1-3 s after `DOMContentLoaded`.
_SETTLE_JS = r"""/*omarchy:settle*/
(() => {
  const b = document.body;
  return [
    document.readyState, b ? Math.round((b.innerText || '').length / 200) : -1,
    document.querySelectorAll('iframe').length,
    document.querySelectorAll('[role="dialog"], [aria-modal="true"], dialog[open]').length,
    Math.round(document.documentElement.scrollHeight / 400),
  ].join('|');
})()
"""

_READY_JS = "/*omarchy:ready*/ ({ state: document.readyState, url: location.href })"

_SEARCH_BOX_JS = r"""/*omarchy:google_search_box*/
(() => {
  const vw = window.innerWidth, vh = window.innerHeight;
  for (const el of document.querySelectorAll('textarea[name="q"], input[name="q"]')) {
    const r = el.getBoundingClientRect();
    if (r.width < 40 || r.height < 12) continue;
    const st = getComputedStyle(el);
    if (st.display === 'none' || st.visibility === 'hidden') continue;
    const x = r.left + Math.min(r.width / 2, 160), y = r.top + r.height / 2;
    if (x < 1 || y < 1 || x > vw - 1 || y > vh - 1) continue;
    const top = document.elementFromPoint(x, y);
    const reachable = Boolean(top) && (top === el || el.contains(top) || top.contains(el));
    return { x, y, w: r.width, h: r.height, reachable, value: el.value || '' };
  }
  return null;
})()
"""

_GOOGLE_RESULTS_STATE_JS = r"""/*omarchy:google_results_state*/
(() => ({
  url: location.href,
  ready: document.readyState,
  on_results: /\/search/.test(location.pathname) && Boolean(document.querySelector('#search, #rso, #center_col, #main')),
  sorry: /\/sorry\//.test(location.pathname),
}))()
"""

# Google's markup changes often. These selectors are best-effort and kept here so they are easy to retune.
GOOGLE_ANSWER_SELECTORS: dict[str, tuple[str, ...]] = {
    "featured_snippet": (
        ".xpdopen .hgKElc", ".hgKElc", "block-component .LGOjhe", ".LGOjhe", ".IZ6rdc",
        '[data-attrid="wa:/description"]', ".kp-header + div .wDYxhc", "div.xpdopen",
    ),
    "knowledge_panel": (
        ".kno-rdesc span", '[data-attrid="description"] span', '[data-attrid="description"]',
        ".kp-wholepage .wDYxhc[data-md]",
    ),
    "organic": ("#rso .VwiC3b", "#rso [data-sncf]", "#rso .g"),
}

# Framing helper shared by every "put this passage at the top of the pane" snippet. A sticky site
# header only takes its place a frame after the scroll (Google's search bar covered the "AI Overview"
# title and its first line in the first live framing), so: scroll, wait a moment, measure the header
# that is now pinned to the top, and move the target just below it.
_FRAME_TARGET_JS = r"""
  const pinnedBottom = () => {
    let bottom = 0;
    for (const fx of [0.2, 0.5, 0.8]) {
      let el = document.elementFromPoint(window.innerWidth * fx, 6);
      for (let i = 0; el && i < 14; i++, el = el.parentElement) {
        const pos = getComputedStyle(el).position;
        if (pos === 'fixed' || pos === 'sticky') {
          const r = el.getBoundingClientRect();
          if (r.top <= 8 && r.height < window.innerHeight * 0.4) bottom = Math.max(bottom, r.bottom);
          break;
        }
      }
    }
    return bottom;
  };
  const frameAtTop = async (target, gap) => {
    window.scrollTo({ top: Math.max(0, window.scrollY + target.getBoundingClientRect().top - gap), behavior: 'instant' });
    await new Promise((r) => setTimeout(r, 160));
    const pinned = pinnedBottom();
    const top = target.getBoundingClientRect().top;
    if (pinned > 0 && top < pinned + gap) window.scrollBy({ top: top - pinned - gap, behavior: 'instant' });
    return Math.round(pinned);
  };
  const darkPage = () => {
    const m = /rgba?\((\d+),\s*(\d+),\s*(\d+)(?:,\s*([\d.]+))?/.exec(getComputedStyle(document.body).backgroundColor || '');
    if (!m || (m[4] !== undefined && Number(m[4]) < 0.5)) return window.matchMedia('(prefers-color-scheme: dark)').matches
      && getComputedStyle(document.documentElement).colorScheme.includes('dark');
    return (0.299 * m[1] + 0.587 * m[2] + 0.114 * m[3]) < 110;
  };
"""

# Google titles the box in the UI language. Waffle sits in Germany: round 1 got "Übersicht mit KI".
GOOGLE_AI_OVERVIEW_HEADINGS: tuple[str, ...] = (
    "AI Overview", "Übersicht mit KI", "KI-Übersicht", "Aperçu IA", "Aperçu généré par IA",
    "Resumen de IA", "Visión general creada por IA", "Panoramica IA", "AI-overzicht", "Visão geral de IA",
)

_GOOGLE_ANSWER_JS = r"""/*omarchy:google_answer*/
(async () => {
__FRAME_TARGET__
  const SEL = __SELECTORS__;
  const TERMS = __TERMS__;
  const norm = (s) => String(s || '').replace(/\s+/g, ' ').trim();
  const visible = (el) => {
    if (!el) return false;
    const r = el.getBoundingClientRect();
    const st = getComputedStyle(el);
    return r.width > 40 && r.height > 10 && st.display !== 'none' && st.visibility !== 'hidden';
  };
  let kind = '';
  let node = null;
  let hasAi = false;
  // AI Overview: a heading whose own text is exactly the (localised) title, then its nearest sizeable container
  const AI_HEAD = /^(__AI_HEADINGS__)$/i;
  const AI_HEAD_PREFIX = /^(__AI_HEADINGS__)\s*/i;
  const heads = Array.from(document.querySelectorAll('h1, h2, h3, [role="heading"], strong, span, div'))
    .filter((el) => el.childElementCount <= 2 && AI_HEAD.test(norm(el.textContent)) && visible(el));
  if (heads.length) {
    let c = heads[0];
    for (let i = 0; i < 9 && c.parentElement; i++) {
      c = c.parentElement;
      if (norm(c.innerText).length >= 220) break;
    }
    if (norm(c.innerText).length >= 120) { kind = 'ai_overview'; node = c; hasAi = true; }
  }
  const pick = (name) => {
    for (const sel of (SEL[name] || [])) {
      let els = [];
      try { els = Array.from(document.querySelectorAll(sel)); } catch (e) { continue; }
      for (const el of els) {
        if (visible(el) && norm(el.innerText).length >= 40) return el;
      }
    }
    return null;
  };
  if (!node) { node = pick('featured_snippet'); if (node) kind = 'featured_snippet'; }
  if (!node) { node = pick('knowledge_panel'); if (node) kind = 'knowledge_panel'; }
  if (!node) { node = pick('organic'); if (node) kind = 'organic'; }
  if (!node) return { kind: '', has_ai_overview: false, snippet_text: '', url: location.href, title: document.title };

  let text = norm(node.innerText).replace(AI_HEAD_PREFIX, '');
  text = text.replace(/\[Highlight (start|end)\]/gi, ' ');  // screen-reader markers inside the overview
  text = text.replace(/\b(Show more|Learn more|Generative AI is experimental\.?|About featured snippets|Feedback)\b/g, ' ');
  text = norm(text).slice(0, 900);
  // Frame it at the top of the quarter-screen pane, below Google's sticky search bar, and mark it
  // like the stage's Wikipedia highlight (outline only on a dark page: a yellow wash turns to mud there)
  const target = (kind === 'ai_overview' && heads.length) ? heads[0] : node;
  const pinned = await frameAtTop(target, 10);
  if (kind !== 'organic') {
    node.style.outline = '3px solid #d97706';
    node.style.outlineOffset = '4px';
    node.style.borderRadius = '6px';
    if (!darkPage()) node.style.background = 'rgba(254, 240, 138, 0.28)';
  }
  const low = text.toLowerCase();
  const matched = TERMS.filter((t) => low.includes(String(t).toLowerCase()));
  return {
    kind, has_ai_overview: hasAi, snippet_text: text, matched_terms: matched,
    url: location.href, title: document.title, pinned_header_px: pinned,
  };
})()
""".replace("__FRAME_TARGET__", _FRAME_TARGET_JS)

def build_google_answer_js(terms: list[str]) -> str:
    """The answer-box snippet with today's selectors, AI Overview titles and highlight terms filled in."""
    return (
        _GOOGLE_ANSWER_JS.replace("__SELECTORS__", json.dumps(GOOGLE_ANSWER_SELECTORS))
        .replace("__TERMS__", json.dumps([t for t in terms if t][:6]))
        .replace("__AI_HEADINGS__", "|".join(re.escape(h) for h in GOOGLE_AI_OVERVIEW_HEADINGS))
    )


# Is Google still writing its AI answer? Round 1 photographed a grey "Searching" skeleton.
_GOOGLE_AI_PENDING_JS = r"""/*omarchy:google_ai_pending*/
(() => {
  const norm = (s) => String(s || '').replace(/\s+/g, ' ').trim();
  const AI_HEAD = /^(__AI_HEADINGS__)$/i;
  const head = Array.from(document.querySelectorAll('h1, h2, h3, [role="heading"], strong, span, div'))
    .find((el) => el.childElementCount <= 2 && AI_HEAD.test(norm(el.textContent)) && el.getBoundingClientRect().width > 40);
  let len = 0;
  if (head) {
    let c = head;
    for (let i = 0; i < 9 && c.parentElement; i++) { c = c.parentElement; if (norm(c.innerText).length >= 220) break; }
    len = norm(c.innerText).length;
  }
  const box = document.querySelector('#m-x-content, [data-subtree="aimc"]');
  const boxLen = box ? norm(box.innerText).length : 0;
  // While the answer is being written the box only says "Searching" over grey skeleton lines
  const busy = Array.from(document.querySelectorAll('#rcnt *, #main *, #m-x-content *, [data-subtree="aimc"] *'))
    .some((el) => {
      if (el.childElementCount > 1) return false;
      const t = norm(el.textContent);
      if (t.length > 24 || !/^(searching|generating|thinking|suchen|wird generiert|recherche|buscando)\b/i.test(t)) return false;
      const r = el.getBoundingClientRect();
      return r.width > 20 && r.height > 8 && r.top < window.innerHeight * 1.5;
    });
  return { has_heading: Boolean(head), answer_len: Math.max(len, boxLen), has_box: Boolean(box), busy };
})()
"""

_HIGHLIGHT_JS = r"""/*omarchy:highlight_passage*/
(async () => {
__FRAME_TARGET__
  const TERMS = __TERMS__;
  const norm = (s) => String(s || '').replace(/\s+/g, ' ').trim();
  // Wikipedia page previews: a link left under the pointer or holding focus after a trusted click pops
  // a hover card for some unrelated article over the text. Drop the focus, remove any card showing,
  // and keep later ones from painting.
  try { document.activeElement?.blur?.(); } catch {}
  document.querySelectorAll('.mwe-popups, .mwe-popups-container').forEach((e) => e.remove());
  if (!document.getElementById('omarchy-no-hover-cards')) {
    const st = document.createElement('style');
    st.id = 'omarchy-no-hover-cards';
    st.textContent = '.mwe-popups, .mwe-popups-container { display: none !important; }';
    (document.head || document.documentElement).appendChild(st);
  }
  const scope = document.querySelector('#mw-content-text, article, main, [role="main"]') || document.body;
  const paras = Array.from(scope.querySelectorAll('p')).filter((p) => {
    if (norm(p.innerText).length < 65) return false;
    if (p.closest('.infobox, .navbox, .hatnote, .ambox, table, figure, nav, footer, aside, [role="dialog"]')) return false;
    const r = p.getBoundingClientRect();
    return r.width > 60 && r.height > 8;
  });
  const heading = document.querySelector('#firstHeading, article h1, main h1, h1');
  const headingTxt = norm(heading ? heading.innerText : document.title);
  if (!paras.length) {
    return { url: location.href, heading: headingTxt, matched_quote: '', lead_excerpt: '', scroll_mode: 'none', score: 0 };
  }
  let best = null, bestScore = 0, bestIdx = -1;
  for (let i = 0; i < Math.min(paras.length, 45); i++) {
    const low = norm(paras[i].innerText).toLowerCase();
    let score = 0;
    for (const t of TERMS) { if (low.includes(String(t).toLowerCase())) score += 1; }
    if (score > bestScore) { bestScore = score; best = paras[i]; bestIdx = i; }
  }
  let target = null;
  let mode = 'overview_framed';
  if (best && bestScore >= 2 && bestIdx > 3) {
    target = best;
    mode = 'fact_focused';
    target.scrollIntoView({ behavior: 'instant', block: 'center' });
  } else {
    // Past the site chrome (Wikipedia's Vector header, a news masthead) to the article's own title
    if (heading) {
      await frameAtTop(heading, 8);
    } else {
      window.scrollTo({ top: 0, behavior: 'instant' });
    }
    const onScreen = (p) => { const r = p.getBoundingClientRect(); return r.top >= 16 && r.top <= window.innerHeight - 50; };
    target = (best && onScreen(best)) ? best : (paras.find(onScreen) || null);
    if (!target) {
      // A hero image or video fills the pane under the title (BBC News): bring the first paragraph up instead
      target = paras[0];
      await frameAtTop(target, 14);
      mode = 'lead_framed';
    }
  }
  target.style.background = darkPage() ? 'rgba(217, 119, 6, 0.16)' : 'rgba(254, 240, 138, 0.48)';
  target.style.borderLeft = '4px solid #d97706';
  target.style.padding = '4px 10px';
  target.style.borderRadius = '4px';
  return {
    url: location.href,
    heading: headingTxt,
    matched_quote: norm(target.innerText).slice(0, 320),
    lead_excerpt: norm(paras[0].innerText).slice(0, 320),
    scroll_mode: mode,
    score: bestScore,
  };
})()
""".replace("__FRAME_TARGET__", _FRAME_TARGET_JS)

_DDG_ANSWER_JS = r"""/*omarchy:ddg_answer*/
(() => {
  const norm = (s) => String(s || '').replace(/\s+/g, ' ').trim();
  const visible = (el) => { const r = el.getBoundingClientRect(); return r.width > 40 && r.height > 10; };
  const SELS = [
    ['instant_answer', '[data-testid="about"], .module--about, .js-about-module, [data-area="sidebar"] [data-react-module-id="wikipedia_fathead"], .zci__body'],
    ['results', '[data-result="snippet"], article[data-testid="result"] [data-result="snippet"], .result__snippet, article[data-testid="result"]'],
  ];
  for (const [kind, sel] of SELS) {
    let els = [];
    try { els = Array.from(document.querySelectorAll(sel)).filter(visible); } catch (e) { continue; }
    const texts = els.map((e) => norm(e.innerText)).filter((t) => t.length >= 40);
    if (!texts.length) continue;
    const node = els[0];
    window.scrollTo({ top: Math.max(0, window.scrollY + node.getBoundingClientRect().top - 12), behavior: 'instant' });
    return { kind, snippet_text: texts.slice(0, 3).join(' … ').slice(0, 900), url: location.href, title: document.title };
  }
  return { kind: '', snippet_text: '', url: location.href, title: document.title };
})()
"""


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass
class ObstructionVerdict:
    """One classification of one pane screenshot (+ DOM snapshot)."""

    page_class: str                       # one of PAGE_CLASSES
    confidence: float = 0.0               # top-choice confidence from the model (1.0 for a DOM override)
    content_useful: bool = False
    should_backtrack: bool = False
    never_click: bool = False             # True for bot_challenge: no input may be sent to this page
    source: str = "vision"                # dom_safety_override | dom_paywall_below_fold | vision | vision+dom | gate_error
    reason: str = ""
    p_content_useful: float = 0.0
    p_has_dismiss_button: float = 0.0
    probabilities: dict[str, float] = field(default_factory=dict)
    raw_choice: str = ""
    latency_ms: float = 0.0
    model: str = ""
    gate_error: str = ""

    @property
    def is_clean(self) -> bool:
        return self.page_class == "clean_readable" and self.content_useful


@dataclass
class ObstructionResult:
    """Outcome of one `dismiss_or_backtrack` run on one page."""

    initial_class: str
    final_class: str
    action: str                 # none | dismissed | framed_article | tolerated_minor_popup | backtrack_bot_challenge | backtrack_paywall | backtrack_popup_stuck | backtrack_blank_or_error | backtrack_thin_content | backtrack_unclear
    attempts: int = 0
    clicks_made: int = 0
    escapes_sent: int = 0
    dismissed_ok: bool = False
    should_backtrack: bool = False
    backtrack_reason: str = ""
    never_clicked: bool = True  # no trusted input of any kind was sent to the page during this run
    content_useful: bool = False
    total_ms: float = 0.0
    gate_ms: float = 0.0
    dom_ms: float = 0.0         # page-side snapshots (incl. consent-frame scans)
    capture_ms: float = 0.0     # pane screenshots
    dom_signals: dict[str, Any] = field(default_factory=dict)
    clicked: list[dict[str, Any]] = field(default_factory=list)
    verdicts: list[ObstructionVerdict] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return self.final_class == "clean_readable" and self.content_useful and not self.should_backtrack

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class NavigationStep:
    source: str                 # primary | google | wikipedia | duckduckgo
    url: str
    ok: bool
    reason: str = ""
    ms: float = 0.0
    obstruction: ObstructionResult | None = None
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class NavigationResult:
    success: bool
    query: str
    source: str = ""            # primary | google_ai_overview | google_featured_snippet | google_knowledge_panel | wikipedia | duckduckgo
    url: str = ""
    title: str = ""
    text: str = ""              # the clean readable text now framed on screen
    has_ai_overview: bool = False
    snippet_text: str = ""
    bot_challenges_seen: int = 0
    total_ms: float = 0.0
    steps: list[NavigationStep] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_google_ai_pending_js() -> str:
    return _GOOGLE_AI_PENDING_JS.replace(
        "__AI_HEADINGS__", "|".join(re.escape(h) for h in GOOGLE_AI_OVERVIEW_HEADINGS)
    )


class BotChallengeTouchRefused(RuntimeError):
    """Raised when code asks for a trusted input on a page or point marked never-click."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def encode_pane_jpeg(img: Image.Image, max_width: int = 960, quality: int = 82) -> str:
    """Downscale + JPEG-encode a pane screenshot the same way `evaluate_visual_hygiene` does."""
    im = img.copy().convert("RGB")
    if im.width > max_width:
        ratio = max_width / im.width
        im = im.resize((max_width, int(round(im.height * ratio))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_cdp_capture(
    cdp: CDPClient,
    *,
    quality: int = 80,
    attempt_timeouts_s: tuple[float, ...] = (0.4, 1.5, 3.0, 4.0),
) -> Callable[[], Image.Image]:
    """
    `capture_fn` that screenshots the tab's own viewport over CDP (exactly the pane, no desktop crop).

    Measured live on 2026-12-04: on pages with cross-origin iframes (NYT, BBC, WIRED, Substack),
    `Page.captureScreenshot` stalls on every other call until its session is dropped, and the call
    right after an abandoned one returns in ~0.5 s. A single 12 s wait cost 10 s per look and killed
    the first drill at NYT. So the first try is short on purpose and the retry does the work:
    ~0.3 s on Wikipedia, ~1.1 s on a stalling page.
    """

    def _capture() -> Image.Image:
        last: Exception | None = None
        for timeout in attempt_timeouts_s:
            try:
                res = cdp.call_method(
                    "Page.captureScreenshot", {"format": "jpeg", "quality": quality}, timeout=timeout
                ) or {}
                return Image.open(io.BytesIO(base64.b64decode(res.get("data") or ""))).convert("RGB")
            except Exception as e:  # stalled or mid-navigation: drop the session and ask again
                last = e
        raise RuntimeError(f"pane screenshot failed after {len(attempt_timeouts_s)} tries: {last!r}")

    return _capture


async def _ws_commands(ws_url: str, steps: list[tuple[str, Any]], timeout: float) -> list[dict[str, Any]]:
    """Run CDP commands on ONE websocket session. A step's params may be a callable of the earlier replies."""
    import websockets

    out: list[dict[str, Any]] = []
    async with websockets.connect(ws_url, max_size=16 * 1024 * 1024, open_timeout=5) as ws:
        for i, (method, params) in enumerate(steps, 1):
            if callable(params):
                params = params(out)
            await ws.send(json.dumps({"id": i, "method": method, "params": params or {}}))
            deadline = time.monotonic() + timeout
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=max(0.2, deadline - time.monotonic()))
                msg = json.loads(raw)
                if msg.get("id") == i:
                    if "error" in msg:
                        raise RuntimeError(f"CDP error: {msg['error']}")
                    out.append(msg.get("result") or {})
                    break
    return out


def _frame_key(url: str) -> tuple[str, str, str]:
    p = urllib.parse.urlsplit(url)
    return p.scheme, p.netloc, p.path


def _eval_in_child_frame(cdp: CDPClient, frame_url: str, expr: str, timeout: float = 4.0) -> Any:
    """
    Evaluate read-only JavaScript inside the child frame whose document is `frame_url`.

    Two real cases, both seen live: a same-site frame lives in the page's own process (SPIEGEL's
    `sp-spiegel-de.spiegel.de`) and is reached with an isolated world on its frame id; a cross-site
    frame is its own CDP target (BBC's `cdn.privacy-mgmt.com`). Returns None when no frame matches.
    """
    want = _frame_key(frame_url)

    def walk(node: dict[str, Any]) -> str:
        for child in node.get("childFrames") or []:
            frame = child.get("frame") or {}
            if _frame_key(str(frame.get("url") or "")) == want:
                return str(frame.get("id") or "")
            found = walk(child)
            if found:
                return found
        return ""

    page_ws = cdp._discover_ws_url()
    tree = asyncio.run(_ws_commands(page_ws, [("Page.getFrameTree", {})], timeout))[0]
    frame_id = walk(tree.get("frameTree") or {})
    if frame_id:
        replies = asyncio.run(_ws_commands(page_ws, [
            ("Page.createIsolatedWorld", {"frameId": frame_id, "worldName": "omarchy_obstruction_scan"}),
            ("Runtime.evaluate", lambda prev: {
                "expression": expr, "contextId": prev[0]["executionContextId"], "returnByValue": True,
            }),
        ], timeout))
        return (replies[-1].get("result") or {}).get("value")

    with urllib.request.urlopen(f"http://{cdp.host}:{cdp.port}/json", timeout=5) as r:
        targets = json.loads(r.read().decode("utf-8"))
    for t in targets:
        if t.get("type") == "iframe" and t.get("webSocketDebuggerUrl") and _frame_key(str(t.get("url") or "")) == want:
            replies = asyncio.run(_ws_commands(
                t["webSocketDebuggerUrl"], [("Runtime.evaluate", {"expression": expr, "returnByValue": True})], timeout
            ))
            return (replies[-1].get("result") or {}).get("value")
    return None


def _is_http_url(url: str) -> bool:
    try:
        p = urllib.parse.urlparse(url)
    except ValueError:
        return False
    return p.scheme in ("http", "https") and bool(p.netloc)


def _point_in_rects(x: float, y: float, rects: list[dict[str, Any]]) -> bool:
    for r in rects or []:
        try:
            rx, ry, rw, rh = float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"])
        except (KeyError, TypeError, ValueError):
            continue
        if rx <= x <= rx + rw and ry <= y <= ry + rh:
            return True
    return False


_CHALLENGE_FRAME_URL = re.compile(
    r"captcha|challenge|turnstile|arkose|funcaptcha|perimeterx|datadome|geetest|human|verif|robot", re.I
)
_HUMAN_CHECK_LABEL = re.compile(r"captcha|robot|human|verif|challenge|security check|not a bot|puzzle", re.I)


def _candidate_is_safe(cand: dict[str, Any], dom_info: dict[str, Any]) -> bool:
    """Python-side re-check of a page-reported dismiss candidate (the page is untrusted input)."""
    try:
        x, y = float(cand["x"]), float(cand["y"])
    except (KeyError, TypeError, ValueError):
        return False
    label = f"{cand.get('text', '')} {cand.get('aria', '')} {cand.get('selector', '')}"
    if _HUMAN_CHECK_LABEL.search(label):
        return False
    if "iframe" in str(cand.get("selector", "")).lower():
        return False
    vp = dom_info.get("viewport") or {}
    vw, vh = float(vp.get("w") or 0), float(vp.get("h") or 0)
    if x < 1 or y < 1 or (vw and x > vw - 1) or (vh and y > vh - 1):
        return False
    return not _point_in_rects(x, y, dom_info.get("never_click_rects") or [])


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------


class WebObstructionHandler:
    """Detect what is in the way on a live page, dismiss it like a person, or say "backtrack"."""

    def __init__(
        self,
        *,
        cutoffs: dict[str, float] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
        settle_range_s: tuple[float, float] = (0.35, 0.50),
    ):
        self.cutoffs = {**OBSTRUCTION_CUTOFFS, **(cutoffs or {})}
        self._sleep = sleep_fn
        self._rng = rng or random.Random()
        self.settle_range_s = settle_range_s
        # Per-tab latch from the latest DOM snapshot: (has bot challenge, never-click rectangles)
        self._guard: dict[int, tuple[bool, list[dict[str, Any]]]] = {}
        # Per-tab: (what the page looked like when the last late sweep left it, that sweep's result)
        self._late_seen: dict[int, tuple[tuple[Any, ...], ObstructionResult]] = {}

    # -- 1. DOM -----------------------------------------------------------------

    def inspect_page_dom(self, cdp: CDPClient) -> dict[str, Any]:
        """Fast page-side snapshot. Also arms the never-click guard for this tab."""
        raw = cdp.eval_js(_INSPECT_DOM_JS, timeout=8.0)
        info: dict[str, Any] = raw if isinstance(raw, dict) else {}
        info.setdefault("url", "")
        info.setdefault("title", "")
        info.setdefault("visible_text_len", 0)
        info.setdefault("bot_challenge_signals", [])
        info.setdefault("paywall_signals", [])
        info.setdefault("paywall_strong_signals", [])
        info.setdefault("overlay_coverage_ratio", 0.0)
        info.setdefault("dismiss_candidates", [])
        info.setdefault("consent_frames", [])
        info.setdefault("never_click_rects", [])
        info.setdefault("headline", "")
        self._scan_consent_frames(cdp, info)
        info["dismiss_candidates"] = sorted(
            [c for c in info["dismiss_candidates"] if isinstance(c, dict)],
            key=lambda c: -float(c.get("priority") or 0),
        )
        self._guard[id(cdp)] = (bool(info["bot_challenge_signals"]), list(info["never_click_rects"]))
        return info

    def _eval_in_frame(self, cdp: CDPClient, frame_url: str, expr: str) -> Any:
        hook = getattr(cdp, "eval_in_frame", None)  # scripted CDP stand-ins answer for their frames here
        if callable(hook):
            return hook(frame_url, expr)
        if not hasattr(cdp, "_discover_ws_url"):
            return None
        return _eval_in_child_frame(cdp, frame_url, expr)

    def _scan_consent_frames(self, cdp: CDPClient, info: dict[str, Any]) -> None:
        """
        Add the buttons of a consent-manager iframe to `dismiss_candidates`, in page coordinates.

        The click itself stays a normal `trusted_click` on the page, exactly where a person would
        press. Safety: skipped outright when the page has any bot-challenge signal; a frame whose
        URL or text looks like a human check is never read for buttons, and finding one turns the
        whole page into a bot challenge; every candidate must lie inside the frame's rectangle and
        still passes `_candidate_is_safe` and the never-click guard before it is pressed.
        """
        frames = [f for f in info.get("consent_frames") or [] if isinstance(f, dict)]
        info["consent_frames"] = frames
        if not frames or info["bot_challenge_signals"]:
            return
        if any(float(c.get("priority") or 0) >= 80 for c in info["dismiss_candidates"] if isinstance(c, dict)):
            return  # the page itself already offers a decline / close control
        for fr in frames[:2]:
            src = str(fr.get("src") or "")
            if not _is_http_url(src) or _CHALLENGE_FRAME_URL.search(src):
                continue
            try:
                fx, fy, fw, fh = (float(fr[k]) for k in ("x", "y", "w", "h"))
                snap = self._eval_in_frame(cdp, src, _FRAME_DISMISS_JS)
            except Exception as e:
                fr["scan_error"] = str(e)[:160]
                continue
            if not isinstance(snap, dict):
                continue
            if snap.get("challenge"):
                info["bot_challenge_signals"].append("challenge_inside_frame")
                info["never_click_rects"].append({"x": fx, "y": fy, "w": fw, "h": fh})
                return
            if not snap.get("consent"):
                continue
            host = urllib.parse.urlsplit(src).netloc
            for c in snap.get("candidates") or []:
                try:
                    x, y = fx + float(c["x"]), fy + float(c["y"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not (fx <= x <= fx + fw and fy <= y <= fy + fh):
                    continue
                info["dismiss_candidates"].append({
                    **c, "x": round(x, 1), "y": round(y, 1),
                    "selector": f"consent-frame({host}) {c.get('selector', '')}"[:200], "in_frame": True,
                })

    # -- 2. Vision + policy -----------------------------------------------------

    def classify_screenshot(
        self,
        img: Image.Image,
        gate: GeminiDecisionGateClient,
        dom_info: dict[str, Any] | None = None,
    ) -> ObstructionVerdict:
        """
        Classify one pane screenshot. Deterministic checks come first:
        any DOM bot-challenge signal is `bot_challenge` without asking the model.
        """
        dom = dom_info or {}
        c = self.cutoffs
        model = getattr(gate, "model", "")
        bot_signals = list(dom.get("bot_challenge_signals") or [])
        if bot_signals:
            return ObstructionVerdict(
                page_class="bot_challenge",
                confidence=1.0,
                should_backtrack=True,
                never_click=True,
                source="dom_safety_override",
                reason="dom:" + ",".join(bot_signals[:4]),
                model=model,
            )

        # A paywall block further down the page is out of sight by definition, so the screenshot cannot
        # overrule it (a paid Substack post shows ~2,700 px of free preview first). No model call, and no
        # input either: the page is left as it is.
        if "paywall_block_below_fold" in (dom.get("paywall_strong_signals") or []):
            return ObstructionVerdict(
                page_class="paywall_deadend",
                confidence=1.0,
                should_backtrack=True,
                source="dom_paywall_below_fold",
                reason="dom_paywall:paywall_block_below_fold",
                model=model,
            )

        blocks = [
            {"type": "text", "text": "Screenshot of one web browser pane."},
            {"type": "image", "data": encode_pane_jpeg(img), "mime_type": "image/jpeg"},
        ]
        try:
            caller = getattr(gate, "call_raw", None) or gate._call
            raw, ms = caller(blocks, OBSTRUCTION_QUESTIONS, timeout=20)
        except Exception as e:  # outage: explicit review path, never a silent second backend
            return ObstructionVerdict(
                page_class="other",
                should_backtrack=True,
                source="gate_error",
                reason="gate_unavailable",
                gate_error=str(e)[:300],
                model=model,
            )

        ans = (raw or {}).get("answers") or {}
        state = ans.get("page_state") or {}
        choice = str(state.get("choice") or "other")
        if choice not in PAGE_CLASSES:
            choice = "other"
        probs = {str(k): float(v) for k, v in (state.get("probabilities") or {}).items() if isinstance(v, (int, float))}
        conf = float(state.get("confidence", probs.get(choice, 0.0)) or 0.0)
        p_useful = float((ans.get("content_useful") or {}).get("noul", 0.0) or 0.0)
        p_dismiss = float((ans.get("has_dismiss_button") or {}).get("noul", 0.0) or 0.0)
        useful = p_useful >= c["content_useful"]
        confident = conf >= c["page_state"]

        strong_pay = list(dom.get("paywall_strong_signals") or [])
        coverage = float(dom.get("overlay_coverage_ratio") or 0.0)
        has_candidates = bool(dom.get("dismiss_candidates"))
        dom_obstructed = coverage >= c["overlay_coverage"]
        has_consent_frame = bool(dom.get("consent_frames"))

        def verdict(page_class: str, *, backtrack: bool, reason: str, source: str = "vision") -> ObstructionVerdict:
            return ObstructionVerdict(
                page_class=page_class,
                confidence=round(conf, 4),
                content_useful=useful and page_class == "clean_readable",
                should_backtrack=backtrack,
                never_click=page_class == "bot_challenge",
                source=source,
                reason=reason,
                p_content_useful=round(p_useful, 4),
                p_has_dismiss_button=round(p_dismiss, 4),
                probabilities={k: round(v, 4) for k, v in probs.items()},
                raw_choice=choice,
                latency_ms=round(float(ms), 1),
                model=model,
            )

        # Safety-asymmetric: a challenge needs no confidence, only to be the top choice or above the floor.
        if choice == "bot_challenge" or probs.get("bot_challenge", 0.0) >= c["bot_challenge_floor"]:
            return verdict("bot_challenge", backtrack=True, reason="vision_bot_challenge")

        clean_seen = choice == "clean_readable" and confident and useful
        if choice == "paywall_deadend" and confident:
            # A subscription offer with a close control and no paywall markup behind it is an advert laid
            # over a free article (SPIEGEL International's "4 Wochen für 1 €"): close it and look again.
            closable = any(
                isinstance(cd, dict) and cd.get("kind") in ("close", "decline") and _candidate_is_safe(cd, dom)
                for cd in dom.get("dismiss_candidates") or []
            )
            if closable and not strong_pay and not dom.get("paywall_signals"):
                return verdict(
                    "dismissible_popup", backtrack=False, reason="subscribe_offer_with_close", source="vision+dom"
                )
            return verdict("paywall_deadend", backtrack=True, reason="vision_paywall")
        if strong_pay and not clean_seen:
            return verdict(
                "paywall_deadend", backtrack=True, reason="dom_paywall:" + ",".join(strong_pay[:3]), source="vision+dom"
            )
        if clean_seen:
            return verdict("clean_readable", backtrack=False, reason="vision_clean")
        if choice == "dismissible_popup" and confident:
            # A corner toast that hides nothing and offers nothing to press is not worth leaving a readable
            # page for (Google's "Looking for results in English?" beside a finished AI Overview).
            if useful and not dom_obstructed and not has_candidates and not has_consent_frame:
                return verdict("clean_readable", backtrack=False, reason="minor_popup_tolerated", source="vision+dom")
            return verdict("dismissible_popup", backtrack=False, reason="vision_popup")
        if choice == "blank_or_error" and confident:
            return verdict("blank_or_error", backtrack=True, reason="vision_blank_or_error")
        if choice == "clean_readable" and confident:  # nothing in the way, but nothing to read either
            return verdict("clean_readable", backtrack=True, reason="thin_content")

        # `other` or low confidence: only the DOM can corroborate; otherwise take the review path (backtrack)
        if dom_obstructed and has_candidates and (
            choice == "dismissible_popup" or p_dismiss >= c["has_dismiss_button"]
        ):
            return verdict("dismissible_popup", backtrack=False, reason="dom_corroborated_popup", source="vision+dom")
        if not dom_obstructed and useful and int(dom.get("visible_text_len") or 0) >= 400:
            return verdict("clean_readable", backtrack=False, reason="dom_corroborated_clean", source="vision+dom")
        return verdict("other", backtrack=True, reason="unclear_page_state")

    # -- 3. Trusted input ---------------------------------------------------------

    def _refuse_if_guarded(self, cdp: CDPClient, x: float | None = None, y: float | None = None) -> None:
        locked, rects = self._guard.get(id(cdp), (False, []))
        if locked:
            raise BotChallengeTouchRefused("bot challenge detected on this page: no input is sent to it")
        if x is not None and y is not None and _point_in_rects(x, y, rects):
            raise BotChallengeTouchRefused(f"point ({x:.0f},{y:.0f}) lies inside a CAPTCHA / challenge widget")

    def _settled_candidate(
        self, cdp: CDPClient, cand: dict[str, Any], dom: dict[str, Any], *, max_looks: int = 3
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """
        Re-measure a control until it has stopped moving, and return it where it is now.

        SPIEGEL's subscription offer slides up from the bottom edge: the first live click went to where
        its close X had been 200 ms earlier, hit nothing, and the popup was written off as stuck. A
        person waits for the banner to come to rest. Returns `(None, fresh snapshot)` when the control
        is gone or no longer safe to press.
        """
        key = (str(cand.get("selector", "")), str(cand.get("text", "")))
        for _ in range(max_looks):
            self._sleep(0.18)
            fresh = self.inspect_page_dom(cdp)
            match = next(
                (
                    cd for cd in fresh.get("dismiss_candidates") or []
                    if (str(cd.get("selector", "")), str(cd.get("text", ""))) == key and _candidate_is_safe(cd, fresh)
                ),
                None,
            )
            if match is None or fresh["bot_challenge_signals"]:
                return None, fresh
            moved = abs(float(match["x"]) - float(cand["x"])) + abs(float(match["y"]) - float(cand["y"]))
            cand, dom = match, fresh
            if moved <= 2.0:
                break
        return cand, dom

    def trusted_click(self, cdp: CDPClient, x: float, y: float) -> None:
        """
        Real trusted left click via CDP `Input.dispatchMouseEvent`: approach move, move onto the
        target, press, short human dwell, release. Refuses any point the last DOM snapshot of this
        tab marked never-click, and any click at all while that tab shows a bot challenge.
        """
        self._refuse_if_guarded(cdp, x, y)
        x, y = float(x), float(y)
        ax = max(1.0, x - self._rng.uniform(18.0, 46.0))
        ay = max(1.0, y - self._rng.uniform(8.0, 26.0))
        cdp.call_method("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": ax, "y": ay, "button": "none"})
        self._sleep(self._rng.uniform(0.012, 0.030))
        cdp.call_method("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y, "button": "none"})
        self._sleep(self._rng.uniform(0.020, 0.045))
        cdp.call_method(
            "Input.dispatchMouseEvent",
            {"type": "mousePressed", "x": x, "y": y, "button": "left", "buttons": 1, "clickCount": 1},
        )
        self._sleep(self._rng.uniform(0.035, 0.085))
        cdp.call_method(
            "Input.dispatchMouseEvent",
            {"type": "mouseReleased", "x": x, "y": y, "button": "left", "buttons": 0, "clickCount": 1},
        )

    def press_key(self, cdp: CDPClient, key: str) -> None:
        """Trusted `Escape` / `Enter` key press. Refused while the tab shows a bot challenge."""
        self._refuse_if_guarded(cdp)
        spec = {
            "Escape": {"key": "Escape", "code": "Escape", "windowsVirtualKeyCode": 27, "nativeVirtualKeyCode": 27},
            "Enter": {"key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13, "nativeVirtualKeyCode": 13, "text": "\r"},
        }[key]
        down = "keyDown" if "text" in spec else "rawKeyDown"
        cdp.call_method("Input.dispatchKeyEvent", {"type": down, **spec})
        self._sleep(self._rng.uniform(0.020, 0.050))
        cdp.call_method("Input.dispatchKeyEvent", {"type": "keyUp", **{k: v for k, v in spec.items() if k != "text"}})

    def type_text(self, cdp: CDPClient, text: str) -> None:
        """Insert text into the focused field (`Input.insertText`). Refused while a bot challenge shows."""
        self._refuse_if_guarded(cdp)
        cdp.call_method("Input.insertText", {"text": text})

    # -- 4. The loop --------------------------------------------------------------

    def dismiss_or_backtrack(
        self,
        cdp: CDPClient,
        capture_fn: Callable[[], Image.Image],
        gate: GeminiDecisionGateClient,
        *,
        max_attempts: int = 3,
    ) -> ObstructionResult:
        """
        Look at the page, then: leave a clean page alone, click a dismissible popup away (and
        re-verify), or return `should_backtrack=True` for a paywall, a bot challenge, an error
        page or a popup that will not go away. Never sends input to a bot challenge.

        Three attempts by default: real sites stack banners (BBC shows a Sourcepoint consent
        message and, under it, its own cookie bar).
        """
        t0 = time.perf_counter()
        spent = {"dom": 0.0, "capture": 0.0}

        def look() -> tuple[dict[str, Any], ObstructionVerdict]:
            t = time.perf_counter()
            d = self.inspect_page_dom(cdp)
            spent["dom"] += time.perf_counter() - t
            # Decided by the DOM alone: no screenshot needed, and no model call either
            if d["bot_challenge_signals"] or "paywall_block_below_fold" in d["paywall_strong_signals"]:
                return d, self.classify_screenshot(Image.new("RGB", (8, 8)), gate, d)
            t = time.perf_counter()
            img = capture_fn()
            spent["capture"] += time.perf_counter() - t
            return d, self.classify_screenshot(img, gate, d)

        dom, verdict = look()
        res = ObstructionResult(initial_class=verdict.page_class, final_class=verdict.page_class, action="none")
        tried: set[tuple[str, str]] = set()

        def finish(action: str, *, backtrack: bool, reason: str = "") -> ObstructionResult:
            res.final_class = verdict.page_class
            res.action = action
            res.should_backtrack = backtrack
            res.backtrack_reason = reason if backtrack else ""
            res.content_useful = verdict.content_useful
            res.dismissed_ok = (not backtrack) and res.attempts > 0
            res.never_clicked = res.clicks_made == 0 and res.escapes_sent == 0
            res.gate_ms = round(sum(v.latency_ms for v in res.verdicts), 1)
            res.dom_ms = round(spent["dom"] * 1000.0, 1)
            res.capture_ms = round(spent["capture"] * 1000.0, 1)
            res.dom_signals = {
                "url": dom.get("url", ""),
                "headline": dom.get("headline", ""),
                "consent_frames": [str(f.get("src", ""))[:120] for f in dom.get("consent_frames") or []],
                "bot_challenge_signals": list(dom.get("bot_challenge_signals") or []),
                "paywall_signals": list(dom.get("paywall_signals") or []),
                "overlay_coverage_ratio": dom.get("overlay_coverage_ratio", 0.0),
                "dismiss_candidate_count": len(dom.get("dismiss_candidates") or []),
                "visible_text_len": dom.get("visible_text_len", 0),
            }
            res.total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return res

        while True:
            res.verdicts.append(verdict)
            cls = verdict.page_class
            if cls == "bot_challenge":
                return finish("backtrack_bot_challenge", backtrack=True, reason=f"bot_challenge ({verdict.reason})")
            if cls == "paywall_deadend":
                return finish("backtrack_paywall", backtrack=True, reason=f"paywall_deadend ({verdict.reason})")
            if cls == "clean_readable":
                if verdict.content_useful:
                    return finish("dismissed" if res.attempts else "none", backtrack=False)
                return finish("backtrack_thin_content", backtrack=True, reason="thin_content")
            if cls == "blank_or_error":
                return finish("backtrack_blank_or_error", backtrack=True, reason="blank_or_error")
            if cls != "dismissible_popup":
                return finish("backtrack_unclear", backtrack=True, reason=verdict.reason or "unclear_page_state")

            if res.attempts >= max_attempts:
                small = float(dom.get("overlay_coverage_ratio") or 0.0) < self.cutoffs["overlay_coverage"]
                if small and verdict.p_content_useful >= self.cutoffs["content_useful"]:
                    # What is left hides nothing: the text is readable, so stay instead of leaving
                    verdict = replace(
                        verdict, page_class="clean_readable", content_useful=True, should_backtrack=False,
                        reason="popup_remnant_tolerated", source="vision+dom",
                    )
                    return finish("tolerated_minor_popup", backtrack=False)
                return finish(
                    "backtrack_popup_stuck", backtrack=True, reason=f"popup_still_present_after_{res.attempts}_attempts"
                )
            res.attempts += 1

            cand = next(
                (
                    cd
                    for cd in dom.get("dismiss_candidates") or []
                    if (str(cd.get("selector", "")), str(cd.get("text", ""))) not in tried
                    and _candidate_is_safe(cd, dom)
                ),
                None,
            )
            if cand is not None:
                t = time.perf_counter()
                cand, dom = self._settled_candidate(cdp, cand, dom)
                spent["dom"] += time.perf_counter() - t
                if cand is None:  # the control went away by itself: look again before sending anything
                    dom, verdict = look()
                    continue
            try:
                if cand is not None:
                    tried.add((str(cand.get("selector", "")), str(cand.get("text", ""))))
                    self.trusted_click(cdp, float(cand["x"]), float(cand["y"]))
                    res.clicks_made += 1
                    res.clicked.append({
                        k: cand.get(k)
                        for k in ("text", "aria", "selector", "priority", "kind", "x", "y", "in_frame", "scrolled")
                    })
                else:
                    self.press_key(cdp, "Escape")
                    res.escapes_sent += 1
            except BotChallengeTouchRefused as e:
                verdict = ObstructionVerdict(
                    page_class="bot_challenge", confidence=1.0, should_backtrack=True, never_click=True,
                    source="dom_safety_override", reason=f"guard:{e}",
                )
                continue

            self._sleep(self._rng.uniform(*self.settle_range_s))
            dom, verdict = look()

    # -- 5. Late banners ----------------------------------------------------------

    def _late_signature(self, dom: dict[str, Any]) -> tuple[Any, ...] | None:
        """What a late sweep reacts to on this snapshot, or None when nothing is in the way."""
        bot = sorted(str(s) for s in dom.get("bot_challenge_signals") or [])
        try:
            coverage = float(dom.get("overlay_coverage_ratio") or 0.0)
        except (TypeError, ValueError):  # the page is untrusted input
            coverage = 0.0
        covered = coverage >= self.cutoffs["overlay_coverage"]
        cands = [c for c in dom.get("dismiss_candidates") or [] if isinstance(c, dict)]
        in_banner = any(c.get("banner") in LATE_BANNER_KINDS for c in cands)
        if not (bot or covered or in_banner):
            return None
        keys = sorted({(str(c.get("selector", "")), str(c.get("text", ""))) for c in cands})
        return (str(dom.get("url", "")), tuple(bot), covered, tuple(keys))

    def sweep_late_popups(
        self,
        cdp: CDPClient,
        capture_fn: Callable[[], Image.Image],
        gate: GeminiDecisionGateClient,
        *,
        max_attempts: int = 2,
    ) -> ObstructionResult | None:
        """
        Watchdog for a banner that arrives after the page was judged clean. Call it every few seconds.

        One DOM snapshot decides (no screenshot, no model call): a bot-challenge signal, overlays over
        at least `cutoffs["overlay_coverage"]` of the pane, or a dismiss control inside a visible
        Wikimedia banner (`#wmde-banner-app`, `.wmde-banner`, `#centralNotice`) or dialog. With none
        of these it returns None. Otherwise it runs `dismiss_or_backtrack` and returns its result, so
        a bot challenge still gets no input of any kind.

        A page that is exactly as the last sweep left it is not judged twice (a small notice that
        stays, a popup that will not close): that returns None when the page was left readable, and
        the earlier result again when it said backtrack. Without this, such a page would cost model
        calls on every tick of the caller's loop.
        """
        dom = self.inspect_page_dom(cdp)
        sig = self._late_signature(dom)
        if sig is None:
            self._late_seen.pop(id(cdp), None)
            return None
        seen = self._late_seen.get(id(cdp))
        if seen is not None and seen[0] == sig:
            return seen[1] if seen[1].should_backtrack else None

        # The live WMDE banner slides in over about a second. Judged mid-slide, its close button is not
        # pressable yet and an attempt goes to Escape. Wait, DOM only, until it has come to rest.
        def at_rest(d: dict[str, Any]) -> tuple[Any, ...]:
            return (d.get("overlay_coverage_ratio"), [
                (c.get("selector"), c.get("x"), c.get("y")) for c in d.get("dismiss_candidates") or []
            ])

        for _ in range(4):
            if dom["bot_challenge_signals"]:
                break  # nothing to wait for: it is backtracked untouched
            self._sleep(0.25)
            fresh = self.inspect_page_dom(cdp)
            if self._late_signature(fresh) is None:  # it went away by itself
                self._late_seen.pop(id(cdp), None)
                return None
            rested = at_rest(fresh) == at_rest(dom)
            dom = fresh
            if rested:
                break

        res = self.dismiss_or_backtrack(cdp, capture_fn, gate, max_attempts=max_attempts)
        self._late_seen.pop(id(cdp), None)
        if not any(v.gate_error for v in res.verdicts):  # after an outage the next sweep asks again
            after = self._late_signature(self.inspect_page_dom(cdp))
            if after is not None:
                self._late_seen[id(cdp)] = (after, res)
        return res


# ---------------------------------------------------------------------------
# Multi-source backtracking navigator
# ---------------------------------------------------------------------------


def _default_wiki_resolver(query: str) -> dict[str, Any] | None:
    """`fetch_wikipedia_grounding` (MediaWiki search + namesake collision guard) from the live-stage bench."""
    from bench.live_stage.llm_client import fetch_wikipedia_grounding  # lazy: bench/ is a repo-level package

    return fetch_wikipedia_grounding(query)


class MultiSourceNavigator:
    """
    Put clean, readable information about `query` on screen in an unfiltered Chromium pane:

      1. the cited primary URL if given (else Wikipedia), with obstructions handled like a person would;
      2. on a paywall / dead end (or `prefer_google_ai=True`): Google, query typed live, AI Overview /
         featured snippet / knowledge panel framed at the top of the pane;
      3. on a Google bot challenge or a thin snippet: Wikipedia (namesake-guarded), then DuckDuckGo.

    A bot challenge anywhere ends that source at once, untouched.

    Google is behind a circuit breaker. The first bot challenge Google shows sets `_google_bot_gated`
    for the rest of this navigator's life, and every later `find_readable` skips Google without
    loading it: a headless browser that got `/sorry/index` once gets it every time, and each visit
    costs seconds and puts the CAPTCHA page on screen. `allow_google=False` skips it from the start.
    """

    def __init__(
        self,
        cdp: CDPClient,
        capture_fn: Callable[[], Image.Image],
        gate: GeminiDecisionGateClient,
        *,
        handler: WebObstructionHandler | None = None,
        wiki_resolver: Callable[[str], dict[str, Any] | None] | None = None,
        google_home_url: str = "https://www.google.com/?hl=en",
        allow_google: bool = True,
        min_snippet_chars: int = 140,
        load_timeout_s: float = 8.0,
        results_timeout_s: float = 8.0,
        settle_polls: int = 14,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.settle_polls = settle_polls
        self.cdp = cdp
        self.capture_fn = capture_fn
        self.gate = gate
        self.handler = handler or WebObstructionHandler(sleep_fn=sleep_fn)
        self.wiki_resolver = wiki_resolver or _default_wiki_resolver
        self.google_home_url = google_home_url
        self.allow_google = allow_google
        self._google_bot_gated: bool = False   # session latch, set by the first Google bot challenge
        self._ddg_bot_gated: bool = False      # session latch, set by the first DuckDuckGo bot challenge
        self._last_clean_url: str = ""         # last readable URL shown, restored if a waterfall ends on a gate
        self.min_snippet_chars = min_snippet_chars
        self.load_timeout_s = load_timeout_s
        self.results_timeout_s = results_timeout_s
        self._sleep = sleep_fn

    @classmethod
    def for_stage(cls, stage: Any, gate: GeminiDecisionGateClient, **kwargs: Any) -> "MultiSourceNavigator":
        """
        Drive the research pane of an `OmarchyBroadcastStage` (its Wikipedia quarter-screen).
        Uses a tab-agnostic `CDPClient` on the same port, because `stage.wiki_cdp` only matches
        `wikipedia.org` URLs and this navigator also visits Google, DuckDuckGo and news sites.
        """
        cdp = CDPClient(port=stage.wiki_port)
        return cls(cdp, make_cdp_capture(cdp), gate, **kwargs)

    # -- plumbing ---------------------------------------------------------------

    def _goto(self, url: str) -> None:
        if not _is_http_url(url):
            raise ValueError(f"refusing to navigate to non-http(s) URL: {url[:80]!r}")
        self.cdp.call_method("Page.navigate", {"url": url})
        deadline = time.monotonic() + self.load_timeout_s
        while time.monotonic() < deadline:
            self._sleep(0.15)
            try:
                st = self.cdp.eval_js(_READY_JS) or {}
            except Exception:
                continue
            if st.get("state") in ("interactive", "complete") and str(st.get("url", "")).startswith("http"):
                break
        # Let late banners / consent managers paint: wait until the page stops changing (three equal
        # probes in a row), for at most `settle_polls` probes. Round 1 judged pages 0.25 s after
        # `interactive`; it only saw the consent walls because every screenshot was 10 s late.
        last, stable = None, 0
        for _ in range(self.settle_polls):
            self._sleep(0.25)
            try:
                sig = self.cdp.eval_js(_SETTLE_JS, timeout=3.0)
            except Exception:
                continue
            if not isinstance(sig, str):
                break
            stable = stable + 1 if sig == last else 0
            last = sig
            if stable >= 2 and sig.startswith("complete"):
                break

    def _highlight(self, terms: list[str]) -> dict[str, Any]:
        js = _HIGHLIGHT_JS.replace("__TERMS__", json.dumps([t for t in terms if t and len(t) >= 3][:6]))
        try:
            out = self.cdp.eval_js(js)
        except Exception:
            return {}
        return out if isinstance(out, dict) else {}

    def _obstruct(self) -> ObstructionResult:
        return self.handler.dismiss_or_backtrack(self.cdp, self.capture_fn, self.gate)

    def read_current_page(self, terms: list[str]) -> tuple[ObstructionResult, dict[str, Any], bool]:
        """
        Handle whatever is in the way on the page already loaded, then frame its title + lead text.
        Returns `(obstruction result, framing detail, readable)`.

        A page that came back clean but shows no text yet (BBC opens on a headline and a video that
        fill a quarter-screen pane) gets one more look after the lead paragraph is brought up, the way
        a person scrolls down before giving up. A paywall, a bot challenge or an error page never does.
        """
        obs = self._obstruct()
        if obs.is_clean:
            hl = self._highlight(terms)
            return obs, hl, bool(hl.get("matched_quote") or hl.get("lead_excerpt"))
        signals = obs.dom_signals or {}
        if (
            obs.action == "backtrack_thin_content"
            and int(signals.get("visible_text_len") or 0) >= 1500
            and not signals.get("paywall_signals")
            and not signals.get("bot_challenge_signals")
        ):
            hl = self._highlight(terms)
            if hl.get("matched_quote") or hl.get("lead_excerpt"):
                self._sleep(0.2)
                recheck = self.handler.classify_screenshot(
                    self.capture_fn(), self.gate, self.handler.inspect_page_dom(self.cdp)
                )
                obs.verdicts.append(recheck)
                if recheck.is_clean:
                    obs.final_class = "clean_readable"
                    obs.content_useful = True
                    obs.should_backtrack = False
                    obs.backtrack_reason = ""
                    obs.action = "dismissed" if obs.attempts else "framed_article"
                    obs.dismissed_ok = obs.attempts > 0
                    return obs, hl, True
        return obs, {}, False

    # -- sources ------------------------------------------------------------------

    def _try_article(self, source: str, url: str, terms: list[str]) -> NavigationStep:
        t0 = time.perf_counter()
        self._goto(url)
        obs, hl, readable = self.read_current_page(terms)
        step = NavigationStep(source=source, url=url, ok=False, obstruction=obs)
        if obs.is_clean:
            step.detail = hl
            step.ok = readable
            step.reason = "" if step.ok else "no_readable_passage"
            step.url = str(hl.get("url") or url)
        else:
            step.reason = obs.backtrack_reason or obs.action
        step.ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return step

    def _try_google(self, query: str, terms: list[str]) -> NavigationStep:
        t0 = time.perf_counter()
        step = NavigationStep(source="google", url=self.google_home_url, ok=False)

        def done(reason: str = "") -> NavigationStep:
            step.reason = reason
            step.ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if reason.startswith("bot_challenge") or (
                step.obstruction is not None and step.obstruction.final_class == "bot_challenge"
            ):
                self._google_bot_gated = True
            return step

        self._goto(self.google_home_url)
        home = self._obstruct()  # clicks "Reject all" on the EU consent dialog like a person
        step.obstruction = home
        if home.final_class == "bot_challenge":
            return done(home.backtrack_reason)
        if home.final_class in ("paywall_deadend", "blank_or_error") or home.action == "backtrack_popup_stuck":
            return done(home.backtrack_reason)

        # Fresh DOM check right before touching the search box (also re-arms the never-click guard)
        dom = self.handler.inspect_page_dom(self.cdp)
        if dom["bot_challenge_signals"]:
            step.detail = {"bot_challenge_signals": dom["bot_challenge_signals"]}
            return done("bot_challenge (dom before typing)")
        box = self.cdp.eval_js(_SEARCH_BOX_JS)
        if not isinstance(box, dict) or not box.get("reachable"):
            return done("search_box_unavailable")
        try:
            self.handler.trusted_click(self.cdp, float(box["x"]), float(box["y"]))
            self._sleep(0.08)
            self.handler.type_text(self.cdp, query)
            self._sleep(0.10)
            self.handler.press_key(self.cdp, "Enter")
        except BotChallengeTouchRefused as e:
            return done(f"bot_challenge ({e})")

        deadline = time.monotonic() + self.results_timeout_s
        state: dict[str, Any] = {}
        while time.monotonic() < deadline:
            self._sleep(0.2)
            try:
                state = self.cdp.eval_js(_GOOGLE_RESULTS_STATE_JS) or {}
            except Exception:
                continue
            if state.get("sorry") or state.get("on_results"):
                break
        step.url = str(state.get("url") or step.url)
        if state.get("sorry"):
            self._google_bot_gated = True   # landed on /sorry/: no more Google this session
        self._sleep(0.35)  # AI Overview streams in a moment after the organic results
        if state.get("on_results"):
            self._await_ai_answer()

        results = self._obstruct()
        step.obstruction = results
        if results.final_class == "bot_challenge":
            return done(results.backtrack_reason)
        if not state.get("on_results"):
            return done("no_results_page")
        # A results page judged thin, blank or unclear may just have been caught mid-stream (round 2 saw a
        # grey "Searching" skeleton): wait for the answer once more and let the answer box decide below.
        soft = ("backtrack_thin_content", "backtrack_blank_or_error", "backtrack_unclear")
        if results.should_backtrack and results.action not in soft:
            return done(results.backtrack_reason)
        if results.should_backtrack:
            self._await_ai_answer()

        ans = self.cdp.eval_js(build_google_answer_js(terms))
        ans = ans if isinstance(ans, dict) else {}
        step.detail = ans
        snippet = str(ans.get("snippet_text") or "")
        kind = str(ans.get("kind") or "")
        if kind in ("ai_overview", "featured_snippet", "knowledge_panel") and len(snippet) >= self.min_snippet_chars:
            if results.should_backtrack:
                # The answer box was framed after that verdict: look once more before calling it readable
                recheck = self.handler.classify_screenshot(
                    self.capture_fn(), self.gate, self.handler.inspect_page_dom(self.cdp)
                )
                results.verdicts.append(recheck)
                if not recheck.is_clean:
                    return done(f"answer_not_readable ({recheck.page_class}: {recheck.reason})")
            step.ok = True
            return done()
        return done("thin_snippet")

    def _await_ai_answer(self, max_polls: int = 14) -> None:
        """Give a streaming AI Overview up to ~4 s to finish: stop when its text has stopped growing."""
        js = build_google_ai_pending_js()
        last_len, quiet, nothing = -1, 0, 0
        for _ in range(max_polls):
            try:
                st = self.cdp.eval_js(js, timeout=3.0)
            except Exception:
                return
            if not isinstance(st, dict):
                return
            if not (st.get("has_heading") or st.get("has_box") or st.get("busy")):
                nothing += 1
                if nothing >= 2:
                    return  # two looks, no sign of an AI answer on this results page
            else:
                nothing = 0
                n = int(st.get("answer_len") or 0)
                quiet = quiet + 1 if (n == last_len and not st.get("busy")) else 0
                if quiet >= 2 and n >= 120:
                    return
                last_len = n
            self._sleep(0.3)

    def _try_duckduckgo(self, query: str) -> NavigationStep:
        t0 = time.perf_counter()
        url = "https://duckduckgo.com/?q=" + urllib.parse.quote_plus(query) + "&ia=web"
        self._goto(url)
        obs = self._obstruct()
        step = NavigationStep(source="duckduckgo", url=url, ok=False, obstruction=obs)
        if obs.is_clean:
            ans = self.cdp.eval_js(_DDG_ANSWER_JS)
            step.detail = ans if isinstance(ans, dict) else {}
            step.ok = len(str(step.detail.get("snippet_text") or "")) >= 60
            step.reason = "" if step.ok else "thin_snippet"
        else:
            if obs.final_class == "bot_challenge":
                self._ddg_bot_gated = True
            step.reason = obs.backtrack_reason or obs.action
        step.ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return step

    # -- waterfall ------------------------------------------------------------------

    def find_readable(
        self,
        query: str,
        *,
        primary_url: str | None = None,
        wiki_entity: str | None = None,
        highlight_terms: list[str] | None = None,
        prefer_google_ai: bool = False,
    ) -> NavigationResult:
        """
        Run the waterfall for `query`. `wiki_entity` is the canonical Wikipedia title of the person,
        company or concept the query is about. The Wikipedia step resolves that title, and only falls
        back to the full query when it finds nothing: "Anthropic S-1 2026 revenue" as a Wikipedia
        search lands on some other company's IPO article, `wiki_entity="Anthropic"` does not.

        Google is skipped, without being loaded, when `allow_google` is False or it has already shown
        a bot challenge this session. The skip is recorded as a `google` step with a `skipped:` reason.
        """
        t0 = time.perf_counter()
        q = " ".join((query or "").split()).strip()
        if not q:
            raise ValueError("query is empty")
        entity = " ".join((wiki_entity or "").split()).strip()
        terms = [t for t in (highlight_terms or []) if t] or [w for w in re.findall(r"[\w'-]{4,}", q)][:6]
        out = NavigationResult(success=False, query=q)
        tried_wikipedia = False

        def record(step: NavigationStep) -> NavigationStep:
            out.steps.append(step)
            if step.obstruction is not None and step.obstruction.final_class == "bot_challenge":
                out.bot_challenges_seen += 1
            elif step.reason.startswith("bot_challenge"):
                out.bot_challenges_seen += 1
            return step

        def succeed(step: NavigationStep, source: str, text: str, title: str = "") -> NavigationResult:
            out.success = True
            out.source = source
            out.url = step.url
            if _is_http_url(out.url):
                self._last_clean_url = out.url
            out.title = title or str(step.detail.get("heading") or step.detail.get("title") or "")
            out.text = text
            out.total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return out

        def wikipedia_step() -> NavigationStep | None:
            nonlocal tried_wikipedia
            tried_wikipedia = True
            info: dict[str, Any] | None = None
            asked = ""
            error = ""
            # The canonical entity first, then the full query. Asked once when they are the same.
            for lookup in dict.fromkeys(x for x in (entity, q) if x):
                try:
                    hit = self.wiki_resolver(lookup)
                except Exception as e:
                    error = f"resolver_error: {e}"[:160]
                    continue
                if hit and _is_http_url(str(hit.get("url") or "")):
                    info, asked = hit, lookup
                    break
            if info is None:
                return record(NavigationStep(source="wikipedia", url="", ok=False,
                                             reason=error or "no_article_resolved"))
            step = record(self._try_article("wikipedia", str(info["url"]), terms))
            step.detail.setdefault("title", str(info.get("title") or ""))
            step.detail["resolved_from"] = "wiki_entity" if (entity and asked == entity) else "query"
            return step

        def article_text(step: NavigationStep) -> str:
            return str(step.detail.get("matched_quote") or step.detail.get("lead_excerpt") or "")

        # Step 1: primary URL if given, else Wikipedia (unless Google's AI answer is preferred)
        if primary_url:
            step = record(self._try_article("primary", primary_url, terms))
            if step.ok:
                return succeed(step, "primary", article_text(step))
        elif not prefer_google_ai:
            step = wikipedia_step()
            if step is not None and step.ok:
                return succeed(step, "wikipedia", article_text(step), str(step.detail.get("heading") or ""))

        # Step 2: Google, query typed live, AI Overview / featured snippet. Not loaded at all when it is
        # switched off or has already bot-gated this session: straight on to the open fallbacks.
        if not self.allow_google or self._google_bot_gated:
            why = "google_bot_gated_this_session" if self._google_bot_gated else "google_not_allowed"
            record(NavigationStep(source="google", url="", ok=False, reason=f"skipped: {why}"))
        else:
            g = record(self._try_google(q, terms))
            if g.ok:
                out.has_ai_overview = bool(g.detail.get("has_ai_overview"))
                out.snippet_text = str(g.detail.get("snippet_text") or "")
                return succeed(g, "google_" + str(g.detail.get("kind")), out.snippet_text)

        # Step 3: open fallbacks: Wikipedia (namesake-guarded), then DuckDuckGo
        if not tried_wikipedia:
            step = wikipedia_step()
            if step is not None and step.ok:
                return succeed(step, "wikipedia", article_text(step), str(step.detail.get("heading") or ""))
        if self._ddg_bot_gated:
            record(NavigationStep(source="duckduckgo", url="", ok=False, reason="skipped: ddg_bot_gated_this_session"))
        else:
            d = record(self._try_duckduckgo(q))
            if d.ok:
                out.snippet_text = str(d.detail.get("snippet_text") or "")
                return succeed(d, "duckduckgo", out.snippet_text)

        # Never leave a bot-challenge or paywall page sitting visible on screen after a failed waterfall.
        last_step = next((s for s in reversed(out.steps) if s.url), None)
        last_cls = last_step.obstruction.final_class if (last_step and last_step.obstruction) else ""
        if self._last_clean_url and (
            last_cls in ("bot_challenge", "paywall_deadend")
            or (last_step is not None and last_step.reason.startswith("bot_challenge"))
        ):
            try:
                self._goto(self._last_clean_url)
                self._highlight([])
            except Exception:
                pass

        out.url = out.steps[-1].url if out.steps else ""
        out.total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return out
