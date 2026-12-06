"""
Tests for unfiltered-internet obstruction handling (`omarchy_pilot.web_obstructions`).

Two layers, both offline (no network, no Gemini call):

  * Scripted tests: a fake CDP "world" of pages plus a fake decision gate. They test the wiring
    and the deterministic policy, above all the bot-challenge safety invariant.
  * Real-browser tests: headless Chromium over real CDP on local fixture pages (WMDE banner,
    cookie modal, NYT / Substack paywalls, reCAPTCHA / Turnstile challenges, a fake Google).
    They prove the page-side JavaScript and the trusted clicks work in a real browser. The
    decision model is still a stand-in there (it reads fixture colours), so none of this
    measures `gemini-decision-1` accuracy.
"""
from __future__ import annotations

import base64
import copy
import http.server
import io
import os
import pathlib
import random
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from typing import Any
from unittest import mock

import pytest
from PIL import Image

from omarchy_pilot import web_obstructions as wo
from omarchy_pilot.excalidraw_bridge import CDPClient
from omarchy_pilot.web_obstructions import (
    OBSTRUCTION_QUESTIONS,
    BotChallengeTouchRefused,
    MultiSourceNavigator,
    ObstructionResult,
    WebObstructionHandler,
    make_cdp_capture,
)

MODULE_PATH = pathlib.Path(wo.__file__).resolve()
_LINT_CANDIDATES = [
    os.environ.get("DECISION_LINT", ""),
    *(
        str(p)
        for p in sorted(
            pathlib.Path.home().glob(
                ".t3code/userdata/providers/antigravity/*/config/skills/decision-models/scripts/decision_lint.py"
            )
        )
    ),
    str(pathlib.Path.home() / ".claude/skills/decision-models/scripts/decision_lint.py"),
]
DECISION_LINT = next((pathlib.Path(c) for c in _LINT_CANDIDATES if c and pathlib.Path(c).exists()),
                     pathlib.Path(_LINT_CANDIDATES[-1]))


# ---------------------------------------------------------------------------
# Scripted world: fake pages, fake CDP, fake decision gate
# ---------------------------------------------------------------------------


def _cand(text: str, x: float, y: float, priority: int, selector: str, kind: str = "reject") -> dict[str, Any]:
    return {"x": x, "y": y, "w": 96.0, "h": 34.0, "text": text, "aria": "", "selector": selector,
            "priority": priority, "kind": kind}


def _dom(**over: Any) -> dict[str, Any]:
    base = {
        "url": "https://example.test/",
        "title": "Example",
        "ready_state": "complete",
        "viewport": {"w": 960, "h": 570},
        "visible_text_len": 4200,
        "bot_challenge_signals": [],
        "paywall_signals": [],
        "paywall_strong_signals": [],
        "overlay_coverage_ratio": 0.0,
        "overlay_count": 0,
        "body_scroll_locked": False,
        "dismiss_candidates": [],
        "never_click_rects": [],
    }
    base.update(over)
    return base


def _vision(choice: str, conf: float = 0.93, useful: float = 0.05, dismiss: float = 0.05,
            probs: dict[str, float] | None = None) -> dict[str, Any]:
    return {
        "answers": {
            "page_state": {"choice": choice, "confidence": conf, "probabilities": probs or {choice: conf}},
            "content_useful": {"noul": useful},
            "has_dismiss_button": {"noul": dismiss},
        }
    }


CLEAN_VISION = _vision("clean_readable", 0.95, useful=0.94)
POPUP_VISION = _vision("dismissible_popup", 0.92, useful=0.12, dismiss=0.95)
PAYWALL_VISION = _vision("paywall_deadend", 0.94, useful=0.08)


class Page:
    def __init__(self, url: str, dom: dict[str, Any], vision: dict[str, Any], *,
                 on_click: dict[str, str] | None = None, on_escape: str | None = None,
                 on_enter: str | None = None, extras: dict[str, Any] | None = None):
        self.url = url
        self.dom = {**dom, "url": url}
        self.vision = vision
        self.on_click = on_click or {}
        self.on_escape = on_escape
        self.on_enter = on_enter
        self.extras = extras or {}   # marker name -> canned eval_js result


class World:
    """Pages keyed by name; `Page.navigate` and trusted input move `current` between them."""

    def __init__(self, pages: dict[str, Page], start: str):
        self.pages = pages
        self.current = pages[start]
        self.inputs: list[tuple[str, str, dict[str, Any]]] = []   # (page url, method, params)
        self.typed: list[str] = []
        self.navigations: list[str] = []

    def by_url(self, url: str) -> Page:
        for p in self.pages.values():
            if p.url == url:
                return p
        for p in self.pages.values():
            if url.startswith(p.url):
                return p
        raise AssertionError(f"world has no page for {url}")


class FakeCDP:
    def __init__(self, world: World):
        self.world = world
        self.evals: list[str] = []

    def eval_js(self, expr: str, timeout: float = 12.0) -> Any:
        marker = expr.split("*/", 1)[0].replace("/*omarchy:", "").strip()
        self.evals.append(marker)
        page = self.world.current
        if marker == "inspect_dom":
            return copy.deepcopy(page.dom)
        if marker == "ready":
            return {"state": "complete", "url": page.url}
        nxt = (page.extras.get("on_eval") or {}).get(marker)   # e.g. framing a passage changes what is on screen
        if nxt:
            self.world.current = self.world.pages[nxt]
        return copy.deepcopy(page.extras.get(marker))

    def eval_in_frame(self, frame_url: str, expr: str) -> Any:
        """Stands in for the CDP child-frame route: `extras["frames"]` maps a frame URL to its snapshot."""
        assert expr.lstrip().startswith("/*omarchy:frame_dismiss*/")
        self.frame_evals = getattr(self, "frame_evals", []) + [frame_url]
        return copy.deepcopy((self.world.current.extras.get("frames") or {}).get(frame_url))

    def call_method(self, method: str, params: dict[str, Any] | None = None, timeout: float = 12.0) -> Any:
        params = params or {}
        w = self.world
        if method == "Page.navigate":
            w.navigations.append(params["url"])
            w.current = w.by_url(params["url"])
            return {}
        assert method.startswith("Input."), method
        page = w.current
        w.inputs.append((page.url, method, params))
        if method == "Input.insertText":
            w.typed.append(params["text"])
        elif method == "Input.dispatchMouseEvent" and params["type"] == "mouseReleased":
            for cd in page.dom["dismiss_candidates"]:
                hit = abs(params["x"] - cd["x"]) <= cd["w"] / 2 and abs(params["y"] - cd["y"]) <= cd["h"] / 2
                if hit and cd["selector"] in page.on_click:
                    w.current = w.pages[page.on_click[cd["selector"]]]
                    break
            else:
                # (x, y, half-width, half-height, next page): a control that only exists inside a frame
                for fx, fy, hw, hh, nxt in page.extras.get("frame_clicks") or []:
                    if abs(params["x"] - fx) <= hw and abs(params["y"] - fy) <= hh:
                        w.current = w.pages[nxt]
                        break
        elif method == "Input.dispatchKeyEvent" and params["type"] == "keyUp":
            nxt = page.on_escape if params["key"] == "Escape" else page.on_enter if params["key"] == "Enter" else None
            if nxt:
                w.current = w.pages[nxt]
        return {}


class FakeGate:
    """Stands in for `GeminiDecisionGateClient`: answers from the world's current page."""

    model = "fake-decision-gate"

    def __init__(self, world: World | None = None, *, fixed: dict[str, Any] | None = None, error: Exception | None = None):
        self.world = world
        self.fixed = fixed
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def _call(self, input_payload: Any, questions: dict[str, Any], timeout: int = 15) -> tuple[dict[str, Any], float]:
        self.calls.append({"input": input_payload, "questions": questions})
        if self.error is not None:
            raise self.error
        return copy.deepcopy(self.fixed if self.fixed is not None else self.world.current.vision), 4.2


def _blank() -> Image.Image:
    return Image.new("RGB", (960, 570), "white")


def _handler() -> tuple[WebObstructionHandler, list[float]]:
    sleeps: list[float] = []
    return WebObstructionHandler(sleep_fn=sleeps.append, rng=random.Random(7)), sleeps


def _run(world: World, **kw: Any) -> tuple[ObstructionResult, FakeCDP, FakeGate, list[float]]:
    handler, sleeps = _handler()
    cdp, gate = FakeCDP(world), FakeGate(world)
    return handler.dismiss_or_backtrack(cdp, _blank, gate, **kw), cdp, gate, sleeps


def _mouse(world: World, kind: str | None = None) -> list[dict[str, Any]]:
    return [p for _, m, p in world.inputs if m == "Input.dispatchMouseEvent" and (kind is None or p["type"] == kind)]


# ---------------------------------------------------------------------------
# 1. Question schema + decision_lint
# ---------------------------------------------------------------------------


def test_obstruction_questions_schema() -> None:
    q = OBSTRUCTION_QUESTIONS
    assert set(q) == {"page_state", "has_dismiss_button", "content_useful"}
    state = q["page_state"]
    assert state["type"] == "choice"
    assert set(state["criteria"]) == set(wo.PAGE_CLASSES)
    assert "other" in state["criteria"], "every choice needs an `other` exit"
    assert all(desc.strip() for desc in state["criteria"].values())
    for key in ("has_dismiss_button", "content_useful"):
        assert q[key]["type"] == "noul"
        assert "criteria" not in q[key], "noul questions carry no criteria dict"
        assert q[key]["instructions"].count("?") == 1
    crit = state["criteria"]
    for needle in ("Wikimedia", "cookie"):
        assert needle.lower() in crit["dismissible_popup"].lower()
    for needle in ("New York Times", "Substack", "WSJ", "FT", "Medium"):
        assert needle in crit["paywall_deadend"]
    for needle in ("CAPTCHA", "reCAPTCHA", "hCaptcha", "Turnstile", "unusual traffic", "verify you are human"):
        assert needle in crit["bot_challenge"]


def test_obstruction_questions_pass_decision_lint_with_zero_findings() -> None:
    if not DECISION_LINT.exists():
        pytest.skip(f"decision_lint.py not found at {DECISION_LINT}")
    res = subprocess.run(
        [sys.executable, str(DECISION_LINT), "--strict", "--py", str(MODULE_PATH)],
        capture_output=True, text=True, timeout=60,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    lines = [ln for ln in res.stdout.splitlines() if "finding(s)" in ln]
    assert len(lines) == 1, res.stdout          # exactly one question map found: OBSTRUCTION_QUESTIONS
    assert lines[0].endswith(": 0 finding(s)"), res.stdout


# ---------------------------------------------------------------------------
# 2. Bot-challenge safety invariant
# ---------------------------------------------------------------------------

BOT_SIGNAL_SETS = [
    ["recaptcha"],
    ["hcaptcha"],
    ["turnstile", "challenge_title"],
    ["verify_human_text"],
    ["sorry_index_url", "unusual_traffic_text"],
]


@pytest.mark.parametrize("signals", BOT_SIGNAL_SETS, ids=lambda s: s[0])
def test_dom_bot_challenge_is_never_clicked_and_backtracks_at_once(signals: list[str]) -> None:
    # The page even offers a tempting "Accept all" button, and the model would call it a popup.
    tempting = _cand("Accept all", 480, 300, 40, "#accept", "accept")
    world = World(
        {"gate": Page("https://www.google.com/sorry/index", _dom(
            bot_challenge_signals=signals, dismiss_candidates=[tempting], overlay_coverage_ratio=0.8,
            never_click_rects=[{"x": 300, "y": 200, "w": 304, "h": 78}],
        ), POPUP_VISION, on_click={"#accept": "gate"})},
        "gate",
    )
    with mock.patch.object(WebObstructionHandler, "trusted_click", autospec=True) as click, \
            mock.patch.object(WebObstructionHandler, "press_key", autospec=True) as key:
        res, cdp, gate, sleeps = _run(world)
    click.assert_not_called()
    key.assert_not_called()
    assert world.inputs == [], "no Input.* event may reach a bot-challenge page"
    assert gate.calls == [], "the DOM override decides before the model is asked"
    assert res.action == "backtrack_bot_challenge"
    assert res.initial_class == res.final_class == "bot_challenge"
    assert res.should_backtrack and res.never_clicked
    assert (res.attempts, res.clicks_made, res.escapes_sent) == (0, 0, 0)
    assert res.dom_signals["bot_challenge_signals"] == signals
    assert res.verdicts[0].source == "dom_safety_override" and res.verdicts[0].never_click
    assert sleeps == [], "a challenge is not waited out either"


@pytest.mark.parametrize(
    "vision",
    [
        _vision("bot_challenge", 0.31),                                    # top choice, low confidence
        _vision("dismissible_popup", 0.62, dismiss=0.9,
                probs={"dismissible_popup": 0.62, "bot_challenge": 0.30}),  # not top, but above the floor
    ],
    ids=["top_choice_low_conf", "above_floor_not_top"],
)
def test_vision_only_bot_challenge_is_never_clicked(vision: dict[str, Any]) -> None:
    world = World(
        {"p": Page("https://shop.test/", _dom(
            dismiss_candidates=[_cand("Continue reading", 480, 300, 85, "#go", "continue")],
            overlay_coverage_ratio=0.7,
        ), vision, on_click={"#go": "p"})},
        "p",
    )
    res, _, gate, _ = _run(world)
    assert len(gate.calls) == 1
    assert res.action == "backtrack_bot_challenge" and res.should_backtrack and res.never_clicked
    assert world.inputs == []


def test_trusted_input_guard_refuses_challenge_pages_and_widget_rects() -> None:
    handler, _ = _handler()
    # (a) a page with a live challenge: every kind of input is refused
    bot_world = World({"p": Page("https://x.test/", _dom(bot_challenge_signals=["turnstile"]), POPUP_VISION)}, "p")
    bot_cdp = FakeCDP(bot_world)
    handler.inspect_page_dom(bot_cdp)
    with pytest.raises(BotChallengeTouchRefused):
        handler.trusted_click(bot_cdp, 100, 100)
    with pytest.raises(BotChallengeTouchRefused):
        handler.press_key(bot_cdp, "Escape")
    with pytest.raises(BotChallengeTouchRefused):
        handler.type_text(bot_cdp, "hello")
    assert bot_world.inputs == []

    # (b) no challenge showing, but an invisible reCAPTCHA badge sits bottom-right: only that rect is off limits
    badge = {"x": 700, "y": 480, "w": 256, "h": 60}
    ok_world = World({"p": Page("https://y.test/", _dom(never_click_rects=[badge]), CLEAN_VISION)}, "p")
    ok_cdp = FakeCDP(ok_world)
    handler.inspect_page_dom(ok_cdp)
    with pytest.raises(BotChallengeTouchRefused):
        handler.trusted_click(ok_cdp, 800, 500)
    assert ok_world.inputs == []
    handler.trusted_click(ok_cdp, 200, 200)
    assert [p["type"] for p in _mouse(ok_world)] == ["mouseMoved", "mouseMoved", "mousePressed", "mouseReleased"]


def test_unsafe_dismiss_candidates_are_skipped_in_favour_of_escape() -> None:
    # An untrusted page reports "dismiss" controls that are really human-check controls.
    bad = [
        _cand("Verify you are human", 480, 300, 100, "#cf-verify"),
        _cand("Close", 520, 240, 80, "div.modal > iframe", "close"),
        _cand("Reject all", 810, 500, 100, "#reject"),               # sits inside the never-click rect
        _cand("Accept all", 5000, 300, 40, "#offscreen", "accept"),  # outside the viewport
    ]
    world = World(
        {
            "popup": Page("https://z.test/", _dom(
                dismiss_candidates=bad, overlay_coverage_ratio=0.6,
                never_click_rects=[{"x": 700, "y": 470, "w": 256, "h": 60}],
            ), POPUP_VISION, on_escape="clean"),
            "clean": Page("https://z.test/", _dom(), CLEAN_VISION),
        },
        "popup",
    )
    res, _, _, _ = _run(world)
    assert _mouse(world) == [], "none of the unsafe candidates may be clicked"
    assert res.clicks_made == 0 and res.escapes_sent == 1
    assert res.action == "dismissed" and res.dismissed_ok and not res.should_backtrack
    assert [p["key"] for _, m, p in world.inputs if m == "Input.dispatchKeyEvent"] == ["Escape", "Escape"]


def test_challenge_revealed_after_a_dismissal_stops_all_further_input() -> None:
    world = World(
        {
            "cookie": Page("https://news.test/a", _dom(
                dismiss_candidates=[_cand("Reject all", 400, 400, 100, "#reject")], overlay_coverage_ratio=0.5,
            ), POPUP_VISION, on_click={"#reject": "captcha"}),
            "captcha": Page("https://news.test/a", _dom(
                bot_challenge_signals=["hcaptcha"],
                dismiss_candidates=[_cand("Close", 400, 400, 80, "#x", "close")],
            ), POPUP_VISION),
        },
        "cookie",
    )
    res, _, gate, _ = _run(world)
    assert res.initial_class == "dismissible_popup" and res.final_class == "bot_challenge"
    assert res.action == "backtrack_bot_challenge" and res.should_backtrack
    assert res.clicks_made == 1 and len(_mouse(world, "mousePressed")) == 1   # the cookie button, nothing after
    assert len(gate.calls) == 1, "the second look is settled by the DOM alone"


# ---------------------------------------------------------------------------
# 3. Paywalls: immediate backtrack, zero wasted input
# ---------------------------------------------------------------------------

NYT_DOM = _dom(
    title="Opinion | The New York Times", visible_text_len=900, body_scroll_locked=True,
    paywall_signals=["nyt_gateway", "already_subscriber_text"], paywall_strong_signals=["nyt_gateway"],
    overlay_coverage_ratio=0.55,
    dismiss_candidates=[_cand("Accept all", 480, 520, 40, "#fides-accept", "accept")],
)
SUBSTACK_DOM = _dom(
    title="A paid post | Substack", visible_text_len=700,
    paywall_signals=["paywall_element", "paid_subscribers_text"],
    paywall_strong_signals=["paywall_element", "paid_subscribers_text"],
    overlay_coverage_ratio=0.3,
    dismiss_candidates=[_cand("Continue reading", 480, 400, 85, "#continue", "continue")],
)


@pytest.mark.parametrize(
    ("dom", "vision", "reason_part"),
    [
        (NYT_DOM, PAYWALL_VISION, "vision_paywall"),
        # Substack: the model only sees a subscribe nag, the DOM knows the post is for paid subscribers
        (SUBSTACK_DOM, POPUP_VISION, "dom_paywall"),
        (_dom(visible_text_len=600), PAYWALL_VISION, "vision_paywall"),   # WSJ/FT/Medium style, vision alone
    ],
    ids=["nyt_gateway", "substack_paid_post", "vision_only"],
)
def test_paywall_deadend_backtracks_immediately(dom: dict[str, Any], vision: dict[str, Any], reason_part: str) -> None:
    world = World({"p": Page("https://paywalled.test/story", dom, vision,
                             on_click={"#fides-accept": "p", "#continue": "p"})}, "p")
    res, _, gate, sleeps = _run(world)
    assert res.action == "backtrack_paywall"
    assert res.initial_class == res.final_class == "paywall_deadend"
    assert res.should_backtrack and reason_part in res.backtrack_reason
    assert (res.attempts, res.clicks_made, res.escapes_sent) == (0, 0, 0)
    assert world.inputs == [] and sleeps == [], "zero time is spent poking at a paywall"
    assert len(gate.calls) == 1


def test_readable_metered_article_is_not_mistaken_for_a_paywall() -> None:
    # A meter counter in the DOM, but the model sees a readable article: trust the eyes.
    world = World({"p": Page("https://metered.test/free", _dom(
        paywall_signals=["meter_element"], paywall_strong_signals=["nyt_gateway"],
    ), CLEAN_VISION)}, "p")
    res, _, _, _ = _run(world)
    assert res.action == "none" and res.is_clean and not res.should_backtrack


# ---------------------------------------------------------------------------
# 4. Dismissible popups: trusted click, then re-verify
# ---------------------------------------------------------------------------

WMDE_CANDS = [
    _cand("Jetzt spenden", 480, 250, 0, "#wmde-donate", "donate"),           # never ranked: priority 0 sorts last
    _cand("", 930, 28, 80, "button.wmde-banner-close", "close"),
    _cand("Ich habe bereits gespendet", 300, 250, 90, "#already", "decline"),
]
COOKIE_CANDS = [
    _cand("Accept all", 560, 420, 40, "#L2AGLb", "accept"),
    _cand("Reject all", 400, 420, 100, "#W0wltc", "reject"),
]


@pytest.mark.parametrize(
    ("cands", "expect_selector", "url"),
    [
        (WMDE_CANDS, "#already", "https://de.wikipedia.org/wiki/Schlaf"),
        (COOKIE_CANDS, "#W0wltc", "https://www.google.com/"),
    ],
    ids=["wmde_fundraising_banner", "cookie_consent_modal"],
)
def test_dismissible_popup_is_clicked_like_a_human_then_reverified_clean(
    cands: list[dict[str, Any]], expect_selector: str, url: str
) -> None:
    world = World(
        {
            "popup": Page(url, _dom(dismiss_candidates=cands, overlay_coverage_ratio=0.45), POPUP_VISION,
                          on_click={expect_selector: "clean"}),
            "clean": Page(url, _dom(), CLEAN_VISION),
        },
        "popup",
    )
    res, cdp, gate, sleeps = _run(world)
    target = next(c for c in cands if c["selector"] == expect_selector)

    assert res.initial_class == "dismissible_popup" and res.final_class == "clean_readable"
    assert res.action == "dismissed" and res.dismissed_ok and res.is_clean
    assert not res.should_backtrack and res.backtrack_reason == ""
    assert (res.attempts, res.clicks_made, res.escapes_sent) == (1, 1, 0)
    assert res.clicked[0]["selector"] == expect_selector and not res.never_clicked

    events = _mouse(world)
    assert [e["type"] for e in events] == ["mouseMoved", "mouseMoved", "mousePressed", "mouseReleased"]
    assert all((e["x"], e["y"]) == (target["x"], target["y"]) for e in events[1:]), "press + release on the target"
    assert (events[0]["x"], events[0]["y"]) != (target["x"], target["y"]), "the pointer approaches first"
    assert events[2]["button"] == "left" and events[2]["clickCount"] == 1

    settle = [s for s in sleeps if s >= 0.2]
    assert len(settle) == 1 and 0.35 <= settle[0] <= 0.50, "one 350-500 ms settle before the re-check"
    assert sum(sleeps) < 0.95, "the whole dismissal stays fast"
    # look, re-measure the control once right before the press (it had not moved), look again
    assert len(gate.calls) == 2 and cdp.evals.count("inspect_dom") == 3
    # multimodal request shape: one text block + one JPEG block, the exported question set
    blocks = gate.calls[0]["input"]
    assert [b["type"] for b in blocks] == ["text", "image"] and blocks[1]["mime_type"] == "image/jpeg"
    assert Image.open(io.BytesIO(base64.b64decode(blocks[1]["data"]))).format == "JPEG"
    assert gate.calls[0]["questions"] is OBSTRUCTION_QUESTIONS


def test_popup_dismissal_that_reveals_a_paywall_backtracks() -> None:
    world = World(
        {
            "cookie": Page("https://www.ft.test/content/1", _dom(
                dismiss_candidates=COOKIE_CANDS, overlay_coverage_ratio=0.5), POPUP_VISION,
                on_click={"#W0wltc": "wall"}),
            "wall": Page("https://www.ft.test/content/1", _dom(
                paywall_signals=["ft_barrier"], paywall_strong_signals=["ft_barrier"], visible_text_len=500,
            ), PAYWALL_VISION),
        },
        "cookie",
    )
    res, _, _, _ = _run(world)
    assert (res.initial_class, res.final_class) == ("dismissible_popup", "paywall_deadend")
    assert res.action == "backtrack_paywall" and res.should_backtrack and not res.dismissed_ok
    assert res.clicks_made == 1 and res.attempts == 1


def test_popup_that_survives_every_attempt_backtracks() -> None:
    stuck = _dom(
        dismiss_candidates=[_cand("Reject all", 400, 420, 100, "#reject"), _cand("", 900, 60, 80, "#x", "close")],
        overlay_coverage_ratio=0.6,
    )
    world = World({"p": Page("https://sticky.test/", stuck, POPUP_VISION, on_click={"#reject": "p", "#x": "p"})}, "p")
    res, _, gate, _ = _run(world)
    assert res.action == "backtrack_popup_stuck" and res.should_backtrack and not res.dismissed_ok
    assert res.final_class == "dismissible_popup"
    # three attempts since the live drill: BBC stacks a consent message on top of its own cookie bar
    assert "after_3_attempts" in res.backtrack_reason
    assert (res.attempts, res.clicks_made, res.escapes_sent) == (3, 2, 1)
    assert [c["selector"] for c in res.clicked] == ["#reject", "#x"], "second try uses the next control, not the same one"
    assert len(gate.calls) == 4

    res2, _, _, _ = _run(World({"p": Page("https://sticky.test/", stuck, POPUP_VISION, on_click={"#reject": "p", "#x": "p"})}, "p"),
                         max_attempts=2)
    assert "after_2_attempts" in res2.backtrack_reason and res2.attempts == 2

    res1, _, _, _ = _run(World({"p": Page("https://sticky.test/", stuck, POPUP_VISION)}, "p"), max_attempts=1)
    assert res1.attempts == 1 and res1.should_backtrack


def test_blank_unclear_thin_and_gate_outage_all_take_the_backtrack_path() -> None:
    def run(dom: dict[str, Any], vision: dict[str, Any]) -> ObstructionResult:
        return _run(World({"p": Page("https://q.test/", dom, vision)}, "p"))[0]

    assert run(_dom(visible_text_len=10), _vision("blank_or_error", 0.9)).action == "backtrack_blank_or_error"
    assert run(_dom(), _vision("other", 0.9)).action == "backtrack_unclear"
    assert run(_dom(), _vision("clean_readable", 0.9, useful=0.2)).action == "backtrack_thin_content"
    # low confidence, but the DOM agrees nothing is in the way and the text is readable: accept
    low = run(_dom(), _vision("clean_readable", 0.41, useful=0.9))
    assert low.action == "none" and low.verdicts[0].source == "vision+dom"
    # `other`, but the DOM sees a covered viewport with a dismiss control and the model sees a button: try it
    pop = _dom(dismiss_candidates=[_cand("No thanks", 400, 300, 90, "#no", "decline")], overlay_coverage_ratio=0.4)
    v = WebObstructionHandler().classify_screenshot(_blank(), FakeGate(fixed=_vision("other", 0.5, dismiss=0.9)), pop)
    assert v.page_class == "dismissible_popup" and v.reason == "dom_corroborated_popup"

    # gate outage: explicit review path (backtrack), never an exception and never a made-up class
    handler, _ = _handler()
    world = World({"p": Page("https://q.test/", _dom(dismiss_candidates=COOKIE_CANDS), CLEAN_VISION)}, "p")
    out = handler.dismiss_or_backtrack(FakeCDP(world), _blank, FakeGate(error=RuntimeError("Gemini Decision 1 HTTP 503")))
    assert out.should_backtrack and out.backtrack_reason == "gate_unavailable" and out.final_class == "other"
    assert "503" in out.verdicts[0].gate_error and world.inputs == []
    # ... and a bot challenge is still recognised during the outage
    bot = World({"p": Page("https://q.test/", _dom(bot_challenge_signals=["recaptcha"]), CLEAN_VISION)}, "p")
    out2 = handler.dismiss_or_backtrack(FakeCDP(bot), _blank, FakeGate(error=RuntimeError("down")))
    assert out2.action == "backtrack_bot_challenge"


# ---------------------------------------------------------------------------
# 5. Multi-source waterfall
# ---------------------------------------------------------------------------

QUERY = "glymphatic system sleep clearance"
# `?hl=en`: from Germany the bare home page answered in German ("Übersicht mit KI", a language toast)
G_HOME, G_RESULTS = "https://www.google.com/?hl=en", "https://www.google.com/search"
WIKI_URL = "https://en.wikipedia.org/wiki/Glymphatic_system"
DDG_URL = "https://duckduckgo.com/"
AI_TEXT = ("The glymphatic system is a brain-wide waste clearance pathway that is most active during sleep, "
           "when cerebrospinal fluid flushes metabolic by-products such as amyloid-beta out of brain tissue.")
HIGHLIGHT = {"url": WIKI_URL, "heading": "Glymphatic system", "scroll_mode": "overview_framed", "score": 2,
             "matched_quote": "The glymphatic system is a system for waste clearance in the central nervous system.",
             "lead_excerpt": "The glymphatic system is a system for waste clearance in the central nervous system."}


def _google_pages(*, home: Page | None = None, results: Page | None = None) -> dict[str, Page]:
    box = {"x": 300.0, "y": 280.0, "w": 520.0, "h": 44.0, "reachable": True, "value": ""}
    return {
        "g_consent": home or Page(G_HOME, _dom(dismiss_candidates=COOKIE_CANDS, overlay_coverage_ratio=0.7),
                                  POPUP_VISION, on_click={"#W0wltc": "g_home"}),
        "g_home": Page(G_HOME, _dom(visible_text_len=120), _vision("clean_readable", 0.8, useful=0.1),
                       on_enter="g_results", extras={"google_search_box": box}),
        "g_results": results or Page(
            G_RESULTS, _dom(), CLEAN_VISION,
            extras={
                "google_results_state": {"url": G_RESULTS + "?q=glymphatic", "ready": "complete",
                                         "on_results": True, "sorry": False},
                "google_answer": {"kind": "ai_overview", "has_ai_overview": True, "snippet_text": AI_TEXT,
                                  "url": G_RESULTS + "?q=glymphatic", "title": "glymphatic - Google Search"},
            },
        ),
    }


def _wiki_pages() -> dict[str, Page]:
    return {
        "wiki_banner": Page(WIKI_URL, _dom(dismiss_candidates=WMDE_CANDS, overlay_coverage_ratio=0.4), POPUP_VISION,
                            on_click={"#already": "wiki_clean"}),
        "wiki_clean": Page(WIKI_URL, _dom(), CLEAN_VISION, extras={"highlight_passage": HIGHLIGHT}),
    }


def _navigator(world: World, resolver: Any = None, **kw: Any) -> tuple[MultiSourceNavigator, FakeGate]:
    sleeps: list[float] = []
    gate = FakeGate(world)
    handler = WebObstructionHandler(sleep_fn=sleeps.append, rng=random.Random(3))
    nav = MultiSourceNavigator(
        FakeCDP(world), _blank, gate, handler=handler, sleep_fn=sleeps.append,
        wiki_resolver=resolver or (lambda q: {"title": "Glymphatic system", "url": WIKI_URL}), **kw,
    )
    return nav, gate


def _inputs_on(world: World, prefix: str) -> list[tuple[str, str, dict[str, Any]]]:
    return [i for i in world.inputs if i[0].startswith(prefix)]


def test_waterfall_nyt_paywall_backtracks_to_google_ai_overview_typed_live() -> None:
    nyt = "https://www.nytimes.com/2026/01/01/science/sleep.html"
    world = World({"nyt": Page(nyt, NYT_DOM, PAYWALL_VISION), **_google_pages(), **_wiki_pages()}, "nyt")
    nav, _ = _navigator(world)
    out = nav.find_readable(QUERY, primary_url=nyt, highlight_terms=["glymphatic", "sleep"])

    assert out.success and out.source == "google_ai_overview" and out.has_ai_overview
    assert out.text == out.snippet_text == AI_TEXT
    assert [s.source for s in out.steps] == ["primary", "google"]
    assert out.steps[0].obstruction.action == "backtrack_paywall" and not out.steps[0].ok
    assert _inputs_on(world, nyt) == [], "the paywalled page is never touched"
    assert world.navigations == [nyt, G_HOME]
    assert world.typed == [QUERY], "the query is typed into the search box, not put in a URL"
    g_inputs = [(m, p.get("type")) for _, m, p in _inputs_on(world, G_HOME)]
    presses = [p for _, m, p in _inputs_on(world, G_HOME) if p.get("type") == "mousePressed"]
    assert [(p["x"], p["y"]) for p in presses] == [(400, 420), (300.0, 280.0)], "Reject all, then the search box"
    assert g_inputs.index(("Input.insertText", None)) < g_inputs.index(("Input.dispatchKeyEvent", "keyDown"))
    assert out.bot_challenges_seen == 0


def test_waterfall_stuck_popup_then_google_captcha_untouched_then_wikipedia() -> None:
    blog = "https://someblog.test/post"
    stuck = Page(blog, _dom(dismiss_candidates=[_cand("Close", 900, 60, 80, "#x", "close")], overlay_coverage_ratio=0.6),
                 POPUP_VISION, on_click={"#x": "blog"})
    sorry = Page(G_HOME, _dom(
        url="https://www.google.com/sorry/index?continue=x", visible_text_len=380,
        bot_challenge_signals=["sorry_index_url", "unusual_traffic_text", "recaptcha"],
        never_click_rects=[{"x": 28, "y": 180, "w": 304, "h": 78}],
        dismiss_candidates=[_cand("Accept all", 180, 219, 40, "#bait", "accept")],
    ), _vision("bot_challenge", 0.97))
    world = World({"blog": stuck, **_google_pages(home=sorry), **_wiki_pages()}, "blog")
    nav, _ = _navigator(world)
    out = nav.find_readable(QUERY, primary_url=blog)

    assert [s.source for s in out.steps] == ["primary", "google", "wikipedia"]
    assert out.steps[0].obstruction.action == "backtrack_popup_stuck" and out.steps[0].obstruction.attempts == 3
    assert out.steps[1].obstruction.action == "backtrack_bot_challenge" and not out.steps[1].ok
    assert _inputs_on(world, G_HOME) == [], "Google's CAPTCHA page gets no click, no key, no text"
    assert world.typed == []
    assert out.bot_challenges_seen == 1
    assert out.success and out.source == "wikipedia" and out.url == WIKI_URL
    assert out.title == "Glymphatic system" and "waste clearance" in out.text
    assert out.steps[2].obstruction.action == "dismissed", "the WMDE banner was clicked away like a person would"
    assert out.steps[2].obstruction.clicked[0]["selector"] == "#already"


def test_waterfall_captcha_after_typing_then_namesake_guard_then_duckduckgo() -> None:
    sorry_results = Page(
        G_RESULTS, _dom(bot_challenge_signals=["sorry_index_url"], visible_text_len=300), _vision("bot_challenge", 0.9),
        extras={"google_results_state": {"url": "https://www.google.com/sorry/index", "ready": "complete",
                                         "on_results": False, "sorry": True}},
    )
    ddg = Page(DDG_URL, _dom(), CLEAN_VISION, extras={"ddg_answer": {
        "kind": "results", "url": DDG_URL + "?q=x", "title": "x at DuckDuckGo",
        "snippet_text": "The glymphatic system clears metabolic waste from the brain, mostly during deep sleep."}})
    pages = _google_pages(results=sorry_results)
    pages["g_home"].on_enter = "g_results"
    world = World({**pages, "ddg": ddg}, "g_consent")
    resolver = mock.Mock(return_value=None)    # e.g. the namesake collision guard rejected every hit
    nav, _ = _navigator(world, resolver, )
    out = nav.find_readable(QUERY, prefer_google_ai=True)

    assert [s.source for s in out.steps] == ["google", "wikipedia", "duckduckgo"]
    assert world.typed == [QUERY]
    assert _inputs_on(world, G_RESULTS) == [], "nothing is sent once the challenge appears"
    assert "bot_challenge" in out.steps[0].reason and out.bot_challenges_seen == 1
    resolver.assert_called_once_with(QUERY)
    assert out.steps[1].reason == "no_article_resolved" and not out.steps[1].url
    assert out.success and out.source == "duckduckgo" and "glymphatic" in out.text
    assert world.navigations[-1].startswith("https://duckduckgo.com/?q=glymphatic+system")


def test_waterfall_defaults_to_wikipedia_and_thin_google_snippet_pivots_to_wikipedia() -> None:
    # No primary URL: Wikipedia first, Google never visited
    world = World({**_wiki_pages(), **_google_pages()}, "wiki_banner")
    out = _navigator(world)[0].find_readable(QUERY)
    assert out.success and out.source == "wikipedia" and [s.source for s in out.steps] == ["wikipedia"]
    assert world.navigations == [WIKI_URL]

    # prefer_google_ai: Google first; an organic-only (thin) result pivots to Wikipedia
    thin = Page(G_RESULTS, _dom(), CLEAN_VISION, extras={
        "google_results_state": {"url": G_RESULTS, "ready": "complete", "on_results": True, "sorry": False},
        "google_answer": {"kind": "organic", "has_ai_overview": False, "snippet_text": "Short blurb.", "url": G_RESULTS},
    })
    world2 = World({**_google_pages(results=thin), **_wiki_pages()}, "g_consent")
    out2 = _navigator(world2)[0].find_readable(QUERY, prefer_google_ai=True)
    assert [s.source for s in out2.steps] == ["google", "wikipedia"]
    assert out2.steps[0].reason == "thin_snippet"
    assert out2.success and out2.source == "wikipedia"


def test_waterfall_reports_failure_honestly_when_every_source_is_blocked() -> None:
    wall = Page("https://paper.test/a", NYT_DOM, PAYWALL_VISION)
    sorry = Page(G_HOME, _dom(bot_challenge_signals=["sorry_index_url"]), _vision("bot_challenge", 0.9))
    ddg_bot = Page(DDG_URL, _dom(bot_challenge_signals=["captcha_widget"]), _vision("bot_challenge", 0.9))
    world = World({"wall": wall, **_google_pages(home=sorry), "ddg": ddg_bot}, "wall")
    nav, _ = _navigator(world, lambda q: None)
    out = nav.find_readable(QUERY, primary_url="https://paper.test/a")
    assert not out.success and out.source == "" and out.text == ""
    assert [s.ok for s in out.steps] == [False, False, False, False]
    assert out.bot_challenges_seen == 2 and world.inputs == []


def test_navigator_refuses_non_http_urls_and_uses_namesake_guarded_resolver_by_default() -> None:
    world = World(_wiki_pages(), "wiki_clean")
    nav, _ = _navigator(world)
    for bad in ("javascript:alert(1)", "file:///etc/passwd", "chrome://settings"):
        with pytest.raises(ValueError):
            nav._goto(bad)
    assert world.navigations == []
    with pytest.raises(ValueError):
        nav.find_readable("   ")

    with mock.patch("bench.live_stage.llm_client.fetch_wikipedia_grounding", return_value={"url": WIKI_URL}) as fetch:
        assert wo._default_wiki_resolver("Kenneth Wright (scientist)") == {"url": WIKI_URL}
    fetch.assert_called_once_with("Kenneth Wright (scientist)")
    assert MultiSourceNavigator(FakeCDP(world), _blank, FakeGate(world)).wiki_resolver is wo._default_wiki_resolver


# ---------------------------------------------------------------------------
# 5a. Google circuit breaker + canonical-entity Wikipedia fallback (v8)
# ---------------------------------------------------------------------------

SORRY_DOM = dict(url="https://www.google.com/sorry/index?continue=x", visible_text_len=380,
                 bot_challenge_signals=["sorry_index_url", "unusual_traffic_text", "recaptcha"],
                 never_click_rects=[{"x": 28, "y": 180, "w": 304, "h": 78}])
ANTHROPIC_URL = "https://en.wikipedia.org/wiki/Anthropic"
SPACEX_IPO_URL = "https://en.wikipedia.org/wiki/SpaceX_IPO"
S1_QUERY = "Anthropic S-1 2026 revenue"


def _sorry_home() -> Page:
    return Page(G_HOME, _dom(**SORRY_DOM), _vision("bot_challenge", 0.97))


def _sorry_after_typing() -> dict[str, Page]:
    """Google lets the query be typed, then answers Enter with /sorry/index."""
    sorry_results = Page(
        G_RESULTS, _dom(bot_challenge_signals=["sorry_index_url"], visible_text_len=300), _vision("bot_challenge", 0.9),
        extras={"google_results_state": {"url": "https://www.google.com/sorry/index", "ready": "complete",
                                         "on_results": False, "sorry": True}},
    )
    return _google_pages(results=sorry_results)


def _google_visits(world: World) -> int:
    return sum(1 for u in world.navigations if u.startswith("https://www.google.com"))


@pytest.mark.parametrize("where", ["home_page", "after_typing", "dom_before_typing", "guard_refuses_the_click"])
def test_google_bot_challenge_trips_the_session_breaker_and_the_second_lookup_never_loads_google(where: str) -> None:
    if where == "home_page":
        pages, start = _google_pages(home=_sorry_home()), "g_consent"
    elif where == "after_typing":
        pages, start = _sorry_after_typing(), "g_consent"
    else:
        pages, start = _google_pages(), "g_consent"
    world = World({**pages, **_wiki_pages()}, start)
    nav, gate = _navigator(world)
    assert nav.allow_google is True and nav._google_bot_gated is False

    if where == "dom_before_typing":
        # the home page was judged clean, then a challenge appears in the DOM before the search box is touched
        real_inspect = nav.handler.inspect_page_dom
        looks = {"n": 0}

        def inspect(cdp: Any) -> dict[str, Any]:
            info = real_inspect(cdp)
            looks["n"] += 1
            if world.current is world.pages["g_home"] and looks["n"] >= 4:
                info["bot_challenge_signals"] = ["recaptcha"]
            return info

        with mock.patch.object(nav.handler, "inspect_page_dom", inspect):
            first = nav._try_google(QUERY, ["glymphatic"])
        assert first.reason == "bot_challenge (dom before typing)" and world.typed == []
    elif where == "guard_refuses_the_click":
        with mock.patch.object(nav.handler, "trusted_click", side_effect=BotChallengeTouchRefused("never-click rect")):
            first = nav._try_google(QUERY, ["glymphatic"])
        assert first.reason.startswith("bot_challenge (") and world.typed == []
    else:
        out = nav.find_readable(QUERY, prefer_google_ai=True)
        first = out.steps[0]
        assert [s.source for s in out.steps] == ["google", "wikipedia"] and out.bot_challenges_seen == 1
        assert out.success and out.source == "wikipedia"
    assert not first.ok and nav._google_bot_gated is True, "one challenge latches the breaker for the session"

    google = "https://www.google.com"
    visits, gate_calls, typed = _google_visits(world), len(gate.calls), list(world.typed)
    g_inputs = len(_inputs_on(world, google))
    world.navigations.clear()
    with mock.patch.object(nav, "_try_google", side_effect=AssertionError("Google must not be tried again")):
        again = nav.find_readable(QUERY, prefer_google_ai=True)

    assert visits >= 1 and _google_visits(world) == 0, "no /sorry/index flash: Google is not even loaded"
    assert world.navigations == [WIKI_URL]
    assert [(s.source, s.reason, s.url, s.ms) for s in again.steps[:1]] == [
        ("google", "skipped: google_bot_gated_this_session", "", 0.0)]
    assert [s.source for s in again.steps] == ["google", "wikipedia"]
    assert again.success and again.source == "wikipedia" and again.url == WIKI_URL
    assert again.bot_challenges_seen == 0, "a skip is not a challenge that was seen"
    assert again.steps[0].obstruction is None and again.steps[0].detail == {}
    assert len(gate.calls) == gate_calls + 2, "both looks are at Wikipedia (banner, then clean): none spent on Google"
    assert len(_inputs_on(world, google)) == g_inputs and world.typed == typed


def test_breaker_stays_open_for_ordinary_google_misses_and_is_per_navigator() -> None:
    thin = Page(G_RESULTS, _dom(), CLEAN_VISION, extras={
        "google_results_state": {"url": G_RESULTS, "ready": "complete", "on_results": True, "sorry": False},
        "google_answer": {"kind": "organic", "has_ai_overview": False, "snippet_text": "Short blurb.", "url": G_RESULTS},
    })
    world = World({**_google_pages(results=thin), **_wiki_pages()}, "g_consent")
    nav, _ = _navigator(world)
    out = nav.find_readable(QUERY, prefer_google_ai=True)
    assert out.steps[0].reason == "thin_snippet" and nav._google_bot_gated is False

    world.current = world.pages["g_consent"]
    out = nav.find_readable(QUERY, prefer_google_ai=True)
    assert _google_visits(world) == 2 and out.steps[0].reason == "thin_snippet", "a thin answer does not gate Google"

    # a success leaves it open too
    world2 = World({**_google_pages(), **_wiki_pages()}, "g_consent")
    nav2, _ = _navigator(world2)
    assert nav2.find_readable(QUERY, prefer_google_ai=True).source == "google_ai_overview"
    assert nav2._google_bot_gated is False

    # one navigator's latch is its own
    gated_world = World({**_google_pages(home=_sorry_home()), **_wiki_pages()}, "g_consent")
    gated, _ = _navigator(gated_world)
    gated.find_readable(QUERY, prefer_google_ai=True)
    assert gated._google_bot_gated and not nav2._google_bot_gated


def test_allow_google_false_never_loads_google_and_goes_straight_to_the_open_fallbacks() -> None:
    nyt = "https://www.nytimes.com/2026/01/01/science/sleep.html"
    world = World({"nyt": Page(nyt, NYT_DOM, PAYWALL_VISION), **_google_pages(), **_wiki_pages()}, "nyt")
    nav, _ = _navigator(world, allow_google=False)
    with mock.patch.object(nav, "_try_google", side_effect=AssertionError("Google is switched off")):
        out = nav.find_readable(QUERY, primary_url=nyt)
        out_ai = nav.find_readable(QUERY, prefer_google_ai=True)

    assert [(s.source, s.reason) for s in out.steps[:2]] == [("primary", out.steps[0].reason),
                                                            ("google", "skipped: google_not_allowed")]
    assert [s.source for s in out.steps] == ["primary", "google", "wikipedia"]
    assert out.success and out.source == "wikipedia" and world.typed == []
    assert [s.source for s in out_ai.steps] == ["google", "wikipedia"] and out_ai.source == "wikipedia"
    assert _google_visits(world) == 0 and nav._google_bot_gated is False

    # with Wikipedia empty-handed, DuckDuckGo is next: still no Google
    ddg = Page(DDG_URL, _dom(), CLEAN_VISION, extras={"ddg_answer": {
        "kind": "results", "url": DDG_URL, "title": "x", "snippet_text":
        "The glymphatic system clears metabolic waste from the brain, mostly during deep sleep."}})
    world2 = World({**_google_pages(), "ddg": ddg}, "ddg")
    nav2, _ = _navigator(world2, lambda q: None, allow_google=False)
    out2 = nav2.find_readable(QUERY, prefer_google_ai=True)
    assert [s.source for s in out2.steps] == ["google", "wikipedia", "duckduckgo"] and out2.source == "duckduckgo"
    assert _google_visits(world2) == 0


def _anthropic_world(start: str = "g_consent", **google: Any) -> World:
    anthropic = Page(ANTHROPIC_URL, _dom(), CLEAN_VISION, extras={"highlight_passage": {
        **HIGHLIGHT, "url": ANTHROPIC_URL, "heading": "Anthropic",
        "matched_quote": "Anthropic PBC is an American artificial intelligence company.",
        "lead_excerpt": "Anthropic PBC is an American artificial intelligence company."}})
    spacex = Page(SPACEX_IPO_URL, _dom(), CLEAN_VISION, extras={"highlight_passage": {
        **HIGHLIGHT, "url": SPACEX_IPO_URL, "heading": "SpaceX IPO",
        "matched_quote": "SpaceX filed its S-1 in 2026.", "lead_excerpt": "SpaceX filed its S-1 in 2026."}})
    return World({**_google_pages(**google), "anthropic": anthropic, "spacex": spacex}, start)


def _search_like_resolver() -> mock.Mock:
    """A full-text search for the whole query lands on a namesake; the canonical title lands on the company."""
    table = {"Anthropic": {"title": "Anthropic", "url": ANTHROPIC_URL},
             S1_QUERY: {"title": "SpaceX IPO", "url": SPACEX_IPO_URL}}
    return mock.Mock(side_effect=lambda q: table.get(q))


def test_bot_gated_google_falls_back_to_the_wiki_entity_article_not_a_namesake_of_the_query() -> None:
    world = _anthropic_world(home=_sorry_home())
    resolver = _search_like_resolver()
    nav, _ = _navigator(world, resolver)

    # Without the entity, the old behaviour: the whole query goes to Wikipedia search and misses
    miss = nav.find_readable(S1_QUERY, prefer_google_ai=True)
    assert miss.source == "wikipedia" and miss.title == "SpaceX IPO" and nav._google_bot_gated
    assert miss.steps[-1].detail["resolved_from"] == "query"

    resolver.reset_mock()
    world.navigations.clear()
    out = nav.find_readable(S1_QUERY, wiki_entity="Anthropic", prefer_google_ai=True)
    assert resolver.call_args_list == [mock.call("Anthropic")], "the entity resolved: the query is never searched"
    assert world.navigations == [ANTHROPIC_URL], "Google skipped, straight to the right article"
    assert out.success and out.source == "wikipedia" and out.url == ANTHROPIC_URL and out.title == "Anthropic"
    assert "artificial intelligence company" in out.text and out.query == S1_QUERY
    assert [s.source for s in out.steps] == ["google", "wikipedia"]
    assert out.steps[1].detail["resolved_from"] == "wiki_entity" and out.steps[1].detail["title"] == "Anthropic"


def test_wiki_entity_is_used_on_every_wikipedia_route_and_falls_back_to_the_query() -> None:
    # Wikipedia-first route (no primary URL, Google not preferred)
    world = _anthropic_world(start="anthropic")
    resolver = _search_like_resolver()
    nav, _ = _navigator(world, resolver)
    out = nav.find_readable(S1_QUERY, wiki_entity="  Anthropic ")
    assert resolver.call_args_list == [mock.call("Anthropic")] and out.url == ANTHROPIC_URL
    assert [s.source for s in out.steps] == ["wikipedia"] and _google_visits(world) == 0

    # The entity resolves to nothing (or to a non-http URL): the query is asked next
    for entity_hit in (None, {"title": "x", "url": "javascript:alert(1)"}):
        resolver = mock.Mock(side_effect=lambda q, hit=entity_hit: hit if q == "Anthropic PBC (company)" else
                             {"title": "SpaceX IPO", "url": SPACEX_IPO_URL})
        nav, _ = _navigator(_anthropic_world(start="anthropic"), resolver)
        out = nav.find_readable(S1_QUERY, wiki_entity="Anthropic PBC (company)")
        assert resolver.call_args_list == [mock.call("Anthropic PBC (company)"), mock.call(S1_QUERY)]
        assert out.url == SPACEX_IPO_URL and out.steps[0].detail["resolved_from"] == "query"

    # The entity lookup raising is survived the same way; both failing is reported, not raised
    resolver = mock.Mock(side_effect=[RuntimeError("MediaWiki 503"), {"title": "Anthropic", "url": ANTHROPIC_URL}])
    nav, _ = _navigator(_anthropic_world(start="anthropic"), resolver)
    out = nav.find_readable(S1_QUERY, wiki_entity="Anthropic")
    assert out.success and out.url == ANTHROPIC_URL and out.steps[0].detail["resolved_from"] == "query"

    ddg_bot = Page(DDG_URL, _dom(bot_challenge_signals=["captcha_widget"]), _vision("bot_challenge", 0.9))
    resolver = mock.Mock(side_effect=RuntimeError("MediaWiki 503"))
    nav, _ = _navigator(World({**_google_pages(), "ddg": ddg_bot}, "ddg"), resolver, allow_google=False)
    out = nav.find_readable(S1_QUERY, wiki_entity="Anthropic")
    assert resolver.call_count == 2 and not out.success
    assert [s.source for s in out.steps] == ["wikipedia", "google", "duckduckgo"]
    assert out.steps[0].reason == "resolver_error: MediaWiki 503" and out.steps[0].url == ""

    # Entity equal to the query, blank, or absent: one lookup, exactly as before
    for entity in ("Anthropic", " Anthropic  ", "", "   ", None):
        resolver = mock.Mock(return_value={"title": "Anthropic", "url": ANTHROPIC_URL})
        nav, _ = _navigator(_anthropic_world(start="anthropic"), resolver)
        out = nav.find_readable("Anthropic", wiki_entity=entity)
        resolver.assert_called_once_with("Anthropic")
        assert out.steps[0].detail["resolved_from"] == ("wiki_entity" if entity and entity.strip() else "query")


# ---------------------------------------------------------------------------
# 5b. Lessons from the live unfiltered drill (waffle, 2026-12-04)
# ---------------------------------------------------------------------------

PANE = {"w": 793, "h": 477}   # the real quarter-screen research pane
SP_SRC = "https://cdn.privacy-mgmt.com/index.html?hasCsp=true&message_id=1489022"
SP_BTN = "button.message-component.message-button"


def _sp_frame(**over: Any) -> dict[str, Any]:
    return {"src": SP_SRC, "id": "sp_message_iframe_1489022", "title": "SP Consent Message",
            "x": 0.0, "y": 0.0, "w": 793, "h": 477, **over}


def _frame_snap(cands: list[dict[str, Any]], **over: Any) -> dict[str, Any]:
    return {"url": SP_SRC, "viewport": dict(PANE), "challenge": False, "consent": True, "text_len": 900,
            "candidates": cands, **over}


def test_bbc_consent_iframe_is_clicked_in_page_coordinates_then_the_cookie_bar_under_it() -> None:
    # BBC: Sourcepoint message in a cross-site iframe (no button in the page's own DOM), then BBC's own bar.
    url = "https://www.bbc.com/news/world-us-canada-65452940"
    frame = _sp_frame(x=10.0, y=20.0, w=773, h=437)
    wall = Page(url, _dom(viewport=dict(PANE), overlay_coverage_ratio=1.0, consent_frames=[frame]), POPUP_VISION, extras={
        "frames": {SP_SRC: _frame_snap([
            _cand("I agree", 531.0, 345.4, 40, SP_BTN, "accept"),
            {**_cand("I do not agree", 270.6, 345.4, 100, SP_BTN, "reject"), "scrolled": True},
        ])},
        "frame_clicks": [(280.6, 365.4, 115, 22, "bar")],
    })
    bar = Page(url, _dom(viewport=dict(PANE), overlay_coverage_ratio=0.15, dismiss_candidates=[
        _cand("Yes, I agree", 688.3, 407.3, 40, "#bbccookies-continue-button", "accept"),
    ]), POPUP_VISION, on_click={"#bbccookies-continue-button": "clean"})
    world = World({"wall": wall, "bar": bar, "clean": Page(url, _dom(viewport=dict(PANE)), CLEAN_VISION)}, "wall")
    res, cdp, _, _ = _run(world)

    assert res.action == "dismissed" and res.is_clean and (res.attempts, res.clicks_made, res.escapes_sent) == (2, 2, 0)
    first, second = res.clicked
    assert first["text"] == "I do not agree" and first["in_frame"] and first["scrolled"], "decline wins over accept"
    assert (first["x"], first["y"]) == (280.6, 365.4), "frame-local point + the frame's position in the page"
    assert first["selector"] == f"consent-frame(cdn.privacy-mgmt.com) {SP_BTN}"
    assert second["selector"] == "#bbccookies-continue-button"
    assert [(p["x"], p["y"]) for p in _mouse(world, "mousePressed")] == [(280.6, 365.4), (688.3, 407.3)]
    assert cdp.frame_evals == [SP_SRC, SP_SRC], "first look + the re-measure before the press; the cookie bar needs no frame"


def test_spiegel_consent_and_continue_then_the_subscription_offer_is_closed_not_backtracked() -> None:
    # SPIEGEL: the only way on is "Consent and continue" (the other button sells a subscription).
    # Behind it a "4 Wochen für 1 €" offer looks like a paywall to the model but has a close X.
    url = "https://www.spiegel.de/international/business/amodei-vs-altman-a-0aa34d2c.html"
    src = "https://sp-spiegel-de.spiegel.de/index.html?message_id=1536408"
    wall = Page(url, _dom(viewport=dict(PANE), overlay_coverage_ratio=1.0,
                          consent_frames=[_sp_frame(src=src, title="Privacy Center")]), POPUP_VISION, extras={
        "frames": {src: _frame_snap([_cand("Consent and continue", 216.1, 230.1, 40, SP_BTN, "accept")], url=src)},
        "frame_clicks": [(216.1, 230.1, 130, 21, "offer")],
    })
    offer = Page(url, _dom(viewport=dict(PANE), overlay_coverage_ratio=0.61, dismiss_candidates=[
        _cand("Dialog schließen", 724.0, 161.0, 80, "#spPlusBanner button", "close"),
    ]), PAYWALL_VISION, on_click={"#spPlusBanner button": "clean"})
    world = World({"wall": wall, "offer": offer, "clean": Page(url, _dom(viewport=dict(PANE)), CLEAN_VISION)}, "wall")
    res, _, _, _ = _run(world)

    assert res.action == "dismissed" and res.is_clean and res.clicks_made == 2
    assert [c["text"] for c in res.clicked] == ["Consent and continue", "Dialog schließen"]
    assert [v.reason for v in res.verdicts] == ["vision_popup", "subscribe_offer_with_close", "vision_clean"]

    # The same offer on top of real paywall markup stays a dead end: nothing is clicked.
    walled = Page(url, {**offer.dom, "paywall_signals": ["paywall_element"], "paywall_strong_signals": ["paywall_element"]},
                  PAYWALL_VISION)
    res2, _, _, _ = _run(World({"p": walled}, "p"))
    assert res2.action == "backtrack_paywall" and res2.never_clicked


def test_consent_frame_that_looks_like_a_human_check_is_never_clicked() -> None:
    frame = _sp_frame()
    bait = [_cand("I agree", 400.0, 300.0, 40, SP_BTN, "accept")]

    # 1. The frame's own text / widgets read like a human check: the whole page becomes a bot challenge.
    page = Page("https://news.test/a", _dom(viewport=dict(PANE), overlay_coverage_ratio=1.0, consent_frames=[frame]),
                POPUP_VISION, extras={"frames": {SP_SRC: _frame_snap(bait, challenge=True)}})
    world = World({"p": page}, "p")
    res, _, gate, _ = _run(world)
    assert res.action == "backtrack_bot_challenge" and res.never_clicked and world.inputs == [] and gate.calls == []
    assert "challenge_inside_frame" in res.dom_signals["bot_challenge_signals"]

    # 2. A frame whose URL reads like a challenge service is not even opened.
    for bad in ("https://geo.captcha-delivery.com/consent/index.html", "https://challenges.cloudflare.com/cookie-consent"):
        page = Page("https://news.test/b", _dom(viewport=dict(PANE), overlay_coverage_ratio=1.0,
                                                consent_frames=[_sp_frame(src=bad)]),
                    POPUP_VISION, extras={"frames": {bad: _frame_snap(bait, url=bad)}})
        world = World({"p": page}, "p")
        res, cdp, _, _ = _run(world)
        assert getattr(cdp, "frame_evals", []) == [] and _mouse(world) == [], bad
        assert res.action == "backtrack_popup_stuck" and res.clicks_made == 0

    # 3. A page that already shows a bot-challenge signal gets no frame scan at all.
    page = Page("https://news.test/c", _dom(viewport=dict(PANE), bot_challenge_signals=["turnstile"], consent_frames=[frame]),
                POPUP_VISION, extras={"frames": {SP_SRC: _frame_snap(bait)}})
    world = World({"p": page}, "p")
    res, cdp, _, _ = _run(world)
    assert res.action == "backtrack_bot_challenge" and world.inputs == [] and getattr(cdp, "frame_evals", []) == []


def test_consent_frame_candidates_are_rechecked_by_python_before_any_click() -> None:
    frame = _sp_frame(x=100.0, y=50.0, w=400, h=300)
    snap = _frame_snap([
        _cand("I agree", 900.0, 100.0, 40, SP_BTN, "accept"),                    # lands outside the frame's rectangle
        _cand("Verify you are human", 200.0, 100.0, 100, SP_BTN, "reject"),       # a human-check label, whatever its rank
        {"text": "Reject all", "priority": 100, "kind": "reject", "selector": SP_BTN},   # no coordinates
    ])
    page = Page("https://news.test/d", _dom(viewport=dict(PANE), overlay_coverage_ratio=1.0, consent_frames=[frame]),
                POPUP_VISION, extras={"frames": {SP_SRC: snap}})
    world = World({"p": page}, "p")
    res, _, _, _ = _run(world)
    assert res.clicks_made == 0 and _mouse(world) == [] and res.action == "backtrack_popup_stuck"

    # The page's own decline button wins: the frame is not read at all.
    own = Page("https://news.test/e", _dom(viewport=dict(PANE), overlay_coverage_ratio=1.0, consent_frames=[frame],
                                           dismiss_candidates=[_cand("Reject all", 400, 300, 100, "#reject")]),
               POPUP_VISION, on_click={"#reject": "clean"}, extras={"frames": {SP_SRC: snap}})
    world = World({"p": own, "clean": Page("https://news.test/e", _dom(), CLEAN_VISION)}, "p")
    res, cdp, _, _ = _run(world)
    assert res.action == "dismissed" and res.clicked[0]["selector"] == "#reject" and getattr(cdp, "frame_evals", []) == []


def test_corner_toast_over_a_readable_answer_is_tolerated_but_a_real_overlay_is_not() -> None:
    # Google's "Looking for results in English?" toast: the model says popup, the text is perfectly readable,
    # the DOM sees nothing covered and nothing to press. Round 1 pressed Escape twice and left the AI Overview.
    toast = _vision("dismissible_popup", 0.87, useful=0.89, dismiss=0.85)
    world = World({"p": Page("https://www.google.com/search?q=x", _dom(overlay_coverage_ratio=0.04), toast)}, "p")
    res, _, _, _ = _run(world)
    assert res.action == "none" and res.is_clean and world.inputs == []
    assert res.verdicts[0].reason == "minor_popup_tolerated" and res.verdicts[0].source == "vision+dom"

    # something really is covered: Escape is tried, then the page is left
    res = _run(World({"p": Page("https://x.test/", _dom(overlay_coverage_ratio=0.5), toast)}, "p"))[0]
    assert res.initial_class == "dismissible_popup" and res.action == "backtrack_popup_stuck" and res.escapes_sent == 3
    # a consent frame is on the page: not waved through at first sight, Escape is tried first
    res = _run(World({"p": Page("https://x.test/", _dom(overlay_coverage_ratio=0.04, consent_frames=[_sp_frame()]), toast)}, "p"))[0]
    assert res.initial_class == "dismissible_popup" and res.escapes_sent == 3 and res.action == "tolerated_minor_popup"
    unreadable = _vision("dismissible_popup", 0.87, useful=0.2, dismiss=0.85)
    res = _run(World({"p": Page("https://x.test/", _dom(overlay_coverage_ratio=0.04), unreadable)}, "p"))[0]
    assert res.action == "backtrack_popup_stuck"


def test_sliding_banner_is_pressed_where_it_comes_to_rest_not_where_it_was_first_seen() -> None:
    # SPIEGEL's subscription offer slides up from the bottom edge. Round 2 pressed where its close X had
    # been during the slide, hit nothing and gave the page up as stuck.
    url = "https://www.spiegel.de/international/x"

    def offer(y: float) -> dict[str, Any]:
        return _dom(viewport=dict(PANE), overlay_coverage_ratio=0.6,
                    dismiss_candidates=[_cand("Dialog schließen", 724.0, y, 80, "#spPlusBanner button", "close")])

    class SlidingCDP(FakeCDP):
        """The banner is 60 px lower on the first two snapshots than where it ends up."""

        def eval_js(self, expr: str, timeout: float = 12.0) -> Any:
            out = super().eval_js(expr, timeout)
            if expr.startswith("/*omarchy:inspect_dom*/") and self.world.current is self.world.pages["sliding"]:
                n = self.evals.count("inspect_dom")
                out["dismiss_candidates"][0]["y"] = {1: 221.0, 2: 190.0}.get(n, 161.0)
            return out

    world = World({
        "sliding": Page(url, offer(161.0), PAYWALL_VISION, on_click={"#spPlusBanner button": "clean"}),
        "clean": Page(url, _dom(viewport=dict(PANE)), CLEAN_VISION),
    }, "sliding")
    handler, _ = _handler()
    res = handler.dismiss_or_backtrack(SlidingCDP(world), _blank, FakeGate(world))
    assert res.action == "dismissed" and res.is_clean and res.clicks_made == 1
    assert [(p["x"], p["y"]) for p in _mouse(world, "mousePressed")] == [(724.0, 161.0)], "pressed at rest, once"
    assert res.clicked[0]["y"] == 161.0

    # A control that disappears while it is being re-measured gets no click at all.
    class VanishingCDP(FakeCDP):
        def eval_js(self, expr: str, timeout: float = 12.0) -> Any:
            if expr.startswith("/*omarchy:inspect_dom*/") and self.evals.count("inspect_dom") >= 1:
                self.world.current = self.world.pages["clean"]   # gone by the time it is re-measured
            return super().eval_js(expr, timeout)

    world = World({"sliding": Page(url, offer(161.0), POPUP_VISION), "clean": Page(url, _dom(), CLEAN_VISION)}, "sliding")
    res = handler.dismiss_or_backtrack(VanishingCDP(world), _blank, FakeGate(world))
    assert res.is_clean and world.inputs == [] and res.clicks_made == 0


def test_small_remnant_after_every_attempt_does_not_cost_a_readable_page() -> None:
    sticky = _dom(overlay_coverage_ratio=0.08, dismiss_candidates=[_cand("Close", 900, 500, 80, "#x", "close")])
    vision = _vision("dismissible_popup", 0.9, useful=0.72, dismiss=0.9)
    world = World({"p": Page("https://x.test/", sticky, vision, on_click={"#x": "p"})}, "p")
    res, _, _, _ = _run(world)
    assert res.action == "tolerated_minor_popup" and res.is_clean and not res.should_backtrack
    assert (res.attempts, res.clicks_made) == (3, 1) and res.verdicts[-1].raw_choice == "dismissible_popup"


def test_paywall_block_below_the_fold_is_a_dead_end_without_a_screenshot_or_a_model_call() -> None:
    # Paid Substack post: ~2,700 px of free preview, then the paywall block. The pane shows readable text,
    # so the model would say "clean"; the DOM knows better. No capture, no gate call, no input.
    dom = _dom(viewport=dict(PANE), paywall_signals=["paywall_block_below_fold"],
               paywall_strong_signals=["paywall_block_below_fold"], headline="Humanity was hitting a wall before AI came")
    world = World({"p": Page("https://www.noahpinion.blog/p/x", dom, CLEAN_VISION)}, "p")
    handler, _ = _handler()
    captures: list[int] = []
    gate = FakeGate(world)
    res = handler.dismiss_or_backtrack(FakeCDP(world), lambda: captures.append(1) or _blank(), gate)
    assert res.action == "backtrack_paywall" and res.never_clicked and world.inputs == []
    assert captures == [] and gate.calls == [] and res.verdicts[0].source == "dom_paywall_below_fold"
    assert res.dom_signals["headline"] == "Humanity was hitting a wall before AI came"


def test_capture_ladder_drops_a_stalled_screenshot_and_asks_again() -> None:
    buf = io.BytesIO()
    Image.new("RGB", (12, 8), "white").save(buf, format="JPEG")
    data = base64.b64encode(buf.getvalue()).decode("ascii")

    class StallingCDP:
        def __init__(self, stalls: int):
            self.stalls, self.timeouts = stalls, []

        def call_method(self, method: str, params: dict[str, Any] | None = None, timeout: float = 12.0) -> Any:
            assert method == "Page.captureScreenshot"
            self.timeouts.append(timeout)
            if len(self.timeouts) <= self.stalls:
                raise TimeoutError
            return {"data": data}

    cdp = StallingCDP(stalls=1)   # what NYT, BBC, WIRED and Substack do on every other call
    assert make_cdp_capture(cdp)().size == (12, 8)
    assert cdp.timeouts == [0.4, 1.5], "a short first try, then the retry that does the work"
    dead = StallingCDP(stalls=99)
    with pytest.raises(RuntimeError, match="failed after 4 tries"):
        make_cdp_capture(dead)()
    assert sum(dead.timeouts) < 10, "never again one 12 s wait per look"


def test_page_that_opens_on_a_headline_and_video_is_framed_and_looked_at_again() -> None:
    # BBC after both banners: clean, but a quarter-screen pane shows a headline and a video, no text.
    url = "https://www.bbc.com/news/world-us-canada-65452940"
    thin = Page(url, _dom(visible_text_len=8160), _vision("clean_readable", 0.98, useful=0.19),
                extras={"highlight_passage": {**HIGHLIGHT, "scroll_mode": "lead_framed"}, "on_eval": {"highlight_passage": "framed"}})
    world = World({"thin": thin, "framed": Page(url, _dom(visible_text_len=8160), CLEAN_VISION)}, "thin")
    nav, gate = _navigator(world)
    obs, framed, readable = nav.read_current_page(["hinton"])
    assert readable and obs.is_clean and obs.action == "framed_article" and not obs.should_backtrack
    assert framed["scroll_mode"] == "lead_framed" and len(gate.calls) == 2 and world.inputs == []

    # Not for a paywalled or nearly empty page: those still take the backtrack path, unframed.
    for dom in (_dom(visible_text_len=8160, paywall_signals=["already_subscriber_text"]), _dom(visible_text_len=300)):
        page = Page(url, dom, _vision("clean_readable", 0.98, useful=0.19), extras={"highlight_passage": HIGHLIGHT})
        nav, _ = _navigator(World({"p": page}, "p"))
        obs, framed, readable = nav.read_current_page([])
        assert not readable and framed == {} and obs.action == "backtrack_thin_content"


# ---------------------------------------------------------------------------
# 6. Real headless Chromium on local fixture pages
# ---------------------------------------------------------------------------

_ARTICLE = "".join(
    f"<p>Paragraph {i}: the glymphatic system clears metabolic waste from the brain during deep sleep, "
    "and cerebrospinal fluid flows along perivascular channels to carry it away.</p>"
    for i in range(1, 9)
)
_RECORDER = """<script>
window.__events = [];
for (const t of ['mousemove', 'mousedown', 'mouseup', 'click', 'keydown', 'keyup', 'input']) {
  window.addEventListener(t, (e) => window.__events.push(t + ':' + (e.isTrusted ? 'trusted' : 'synthetic')), true);
}
</script>"""


def _page(body: str, *, title: str = "Fixture", style: str = "", body_attr: str = "") -> str:
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title>"
            f"<style>body{{margin:0;font:16px sans-serif;background:#fff;color:#111}}main{{padding:16px}}{style}</style>"
            f"</head><body {body_attr}>{_RECORDER}{body}</body></html>")


FIXTURES: dict[str, str] = {
    "/clean": _page(f"<main><h1>Glymphatic system</h1>{_ARTICLE}</main>", title="Glymphatic system"),
    # Wikipedia with a page-preview hover card for an unrelated article lying over the text: the link under
    # the pointer holds focus, and the Popups extension keeps a container it paints later cards into.
    "/hovercard": _page(
        f"<main id='mw-content-text'><h1 id='firstHeading'>Backpropagation</h1>"
        f"<p><a id='rumelhart' href='#David_Rumelhart'>David Rumelhart</a> popularised it.</p>{_ARTICLE}</main>"
        "<div class='mwe-popups-container'><div class='mwe-popups mwe-popups-type-page' id='card' "
        "style='position:fixed;left:40px;top:60px;width:440px;height:260px;background:#f00;z-index:900'>"
        "<a class='mwe-popups-extract'>David Everett Rumelhart was an American psychologist.</a></div></div>"
        "<script>document.getElementById('rumelhart').focus();"
        "window.__popupsContainer = document.querySelector('.mwe-popups-container');"
        # what the extension does on the next hover: paint a new card into its container, or into <body>
        "window.__hoverAgain = () => { for (const host of [window.__popupsContainer, document.body]) {"
        " const c = document.createElement('div'); c.className = 'mwe-popups late-card';"
        " c.style.cssText = 'position:fixed;left:40px;top:60px;width:440px;height:260px;background:#f00';"
        " host.appendChild(c); } };</script>",
        title="Backpropagation - Wikipedia",
    ),
    # Stock-Wikipedia-like page with a WMDE fundraising banner (in-flow, red) and its close button
    "/wmde": _page(
        "<div id='wmde-banner-app'><div class='wmde-banner' style='background:#f00;height:300px;position:relative'>"
        "<p>Liebe Leserinnen und Leser, bitte spenden Sie an Wikimedia Deutschland e. V.</p>"
        "<button id='donate'>Jetzt spenden</button>"
        "<button class='wmde-banner-close' aria-label='Banner schließen' "
        "style='position:absolute;top:8px;right:8px;width:32px;height:32px' "
        "onclick=\"if(event.isTrusted)document.getElementById('wmde-banner-app').remove()\"></button>"
        "</div></div>"
        f"<main id='mw-content-text'><h1 id='firstHeading'>Glymphatic system</h1>{_ARTICLE}</main>",
        title="Glymphatic system - Wikipedia",
    ),
    # Cookie consent modal: red backdrop, Accept all listed first, Reject all second
    "/cookie": _page(
        "<div id='consent' role='dialog' aria-modal='true' "
        "style='position:fixed;inset:0;background:#f00;z-index:1000;padding:120px'>"
        "<h2>We value your privacy</h2><p>We and our partners use cookies.</p>"
        "<button id='accept' onclick=\"window.__choice='accept';this.closest('#consent').remove()\">Accept all</button> "
        "<button id='reject' onclick=\"if(event.isTrusted){window.__choice='reject';this.closest('#consent').remove()}\">"
        "Reject all</button> <a href='#' id='signin'>Sign in</a></div>"
        f"<main><h1>News story</h1>{_ARTICLE}</main>",
        title="News story",
    ),
    # Newsletter popup whose buttons do nothing: must end in a backtrack
    "/stuck": _page(
        "<div class='newsletter-modal' style='position:fixed;inset:60px;background:#f00;z-index:50;padding:40px'>"
        "<h2>Get our newsletter</h2><input type='email'><button>Subscribe</button> "
        "<button id='no'>No thanks</button><button class='modal-close' aria-label='Close'>×</button></div>"
        f"<main><h1>Blog post</h1>{_ARTICLE}</main>",
        title="Blog post",
    ),
    # NYT-style gateway: scroll locked, blue wall over the article after two lines, no dismiss control
    "/nyt": _page(
        "<main><h1>Why We Sleep</h1><p>Two preview lines of the article are visible before the wall takes over "
        "the page and the rest is hidden from readers who do not pay.</p></main>"
        "<div id='gateway-content' data-testid='gateway-content' "
        "style='position:fixed;left:0;right:0;bottom:0;height:70%;background:#00f;color:#fff;padding:24px'>"
        "<h2>You have been granted access, use your account to continue.</h2>"
        "<p>Subscribe to continue reading. Already a subscriber? <a href='/login'>Log in</a></p>"
        "<button>Subscribe now</button></div>",
        title="Why We Sleep - The New York Times", style="body{overflow:hidden}",
    ),
    # Substack-style paid post: preview, then an in-flow paywall block
    "/substack": _page(
        "<main><h1>Deep dive</h1><p>A short free preview of this post about sleep and the brain.</p>"
        "<div class='paywall' data-testid='paywall' style='background:#00f;color:#fff;padding:60px;height:380px'>"
        "<h2>This post is for paid subscribers</h2><button>Subscribe</button> "
        "<a href='/signin'>Already a paid subscriber? Sign in</a></div></main>",
        title="Deep dive - Substack",
    ),
    # Google-style /sorry page with a reCAPTCHA iframe, plus bait buttons that must never be clicked
    "/sorry/index": _page(
        "<main><p>Our systems have detected unusual traffic from your computer network. "
        "This page checks to see if it is really you sending the requests, and not a robot.</p>"
        "<div class='g-recaptcha' style='width:304px;height:78px;border:1px solid #999'>"
        "<iframe title='reCAPTCHA' src='about:blank#recaptcha' style='width:304px;height:78px;border:0'></iframe></div>"
        "<button id='bait' onclick=\"window.__bait=1\">Accept all</button>"
        "<button class='close' aria-label='Close' onclick=\"window.__bait=1\">×</button></main>",
        title="Sorry...",
    ),
    # Cloudflare-style interstitial
    "/turnstile": _page(
        "<main><h1>example.com</h1><p>Verify you are human by completing the action below.</p>"
        "<div class='cf-turnstile' style='width:300px;height:65px;border:1px solid #999'>"
        "<input type='checkbox' id='cf-box'> Verify you are human</div>"
        "<p>example.com needs to review the security of your connection before proceeding.</p></main>",
        title="Just a moment...",
    ),
    # Fake Google home: EU consent dialog (red) over a search box; Enter submits to /search
    "/google": _page(
        "<div id='consent' role='dialog' aria-modal='true' "
        "style='position:fixed;inset:0;background:#f00;z-index:1000;padding:100px'>"
        "<h1>Before you continue to Google</h1><p>We use cookies and data to deliver and maintain services.</p>"
        "<button id='L2AGLb' onclick=\"window.__choice='accept';this.closest('#consent').remove()\">Accept all</button> "
        "<button id='W0wltc' onclick=\"if(event.isTrusted)this.closest('#consent').remove()\">Reject all</button> "
        "<a href='#'>Sign in</a></div>"
        "<main style='padding-top:180px;text-align:center'><form action='/search' method='get'>"
        "<textarea name='q' rows='1' style='width:520px;height:44px;font-size:18px'></textarea></form></main>"
        "<script>document.querySelector('textarea').addEventListener('keydown', (e) => {"
        "if (e.key === 'Enter' && e.isTrusted) { e.preventDefault(); e.target.form.submit(); } });</script>",
        title="Google",
    ),
    # Google results fixture with an AI Overview block; the query is echoed so the test can prove it was typed
    "/search": _page(
        "<div id='search'><div id='rso'>"
        "<div style='margin:16px;padding:12px'><div role='heading'><strong>AI Overview</strong></div>"
        f"<div><p>{AI_TEXT}</p><p>You searched for: <span id='echo'></span></p></div></div>"
        f"<div class='g'><h3>Glymphatic system - Wikipedia</h3><div class='VwiC3b'>{AI_TEXT}</div></div>"
        "</div></div><main>" + _ARTICLE + "</main>"
        "<script>document.getElementById('echo').textContent = new URLSearchParams(location.search).get('q');</script>",
        title="glymphatic - Google Search",
    ),
}


class _FixtureHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        path = urllib.parse.urlparse(self.path).path
        html = FIXTURES.get(path)
        if html is None:
            self.send_error(404)
            return
        data = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: Any) -> None:
        pass


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def site() -> Any:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FixtureHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture(scope="module")
def chrome(tmp_path_factory: pytest.TempPathFactory) -> Any:
    binary = shutil.which("chromium") or shutil.which("chromium-browser") or shutil.which("google-chrome")
    if not binary:
        pytest.skip("no Chromium binary on PATH")
    port = _free_port()
    proc = subprocess.Popen(
        [binary, "--headless=new", "--remote-debugging-address=127.0.0.1", f"--remote-debugging-port={port}",
         f"--user-data-dir={tmp_path_factory.mktemp('chrome-profile')}", "--no-first-run",
         "--no-default-browser-check", "--disable-gpu", "--disable-extensions", "--window-size=960,570",
         "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 20
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=1).read()
                break
            except OSError:
                if time.monotonic() > deadline or proc.poll() is not None:
                    pytest.skip("headless Chromium did not start")
                time.sleep(0.2)
        yield CDPClient(port=port)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def _open(cdp: CDPClient, url: str) -> None:
    cdp.call_method("Page.navigate", {"url": url})
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        st = cdp.eval_js("({ s: document.readyState, u: location.href })") or {}
        if st.get("s") == "complete" and st.get("u", "").split("?")[0] == url.split("?")[0]:
            return
        time.sleep(0.05)
    raise AssertionError(f"fixture did not load: {url}")


class ColourGate:
    """
    Stand-in decision gate for the real-browser tests. It reads the real screenshot: a red region
    means the fixture popup is on screen, a blue region means the fixture paywall is. So a
    "clean" answer after a click can only come from the click having really removed the popup.
    """

    model = "fixture-colour-gate"

    def __init__(self) -> None:
        self.calls = 0

    def _call(self, input_payload: Any, questions: dict[str, Any], timeout: int = 15) -> tuple[dict[str, Any], float]:
        self.calls += 1
        img = Image.open(io.BytesIO(base64.b64decode(input_payload[1]["data"]))).convert("RGB").resize((48, 32))
        raw = img.tobytes()
        px = [(raw[i], raw[i + 1], raw[i + 2]) for i in range(0, len(raw), 3)]
        red = sum(1 for r, g, b in px if r > 180 and g < 90 and b < 90) / len(px)
        blue = sum(1 for r, g, b in px if b > 180 and r < 90 and g < 90) / len(px)
        if blue > 0.05:
            return _vision("paywall_deadend", 0.95, useful=0.05), 1.0
        if red > 0.05:
            return _vision("dismissible_popup", 0.95, useful=0.1, dismiss=0.95), 1.0
        return _vision("clean_readable", 0.95, useful=0.95), 1.0


def _real_handler() -> WebObstructionHandler:
    return WebObstructionHandler(rng=random.Random(11))


def test_real_dom_inspection_of_every_fixture(chrome: CDPClient, site: str) -> None:
    h = _real_handler()

    _open(chrome, site + "/clean")
    d = h.inspect_page_dom(chrome)
    assert d["bot_challenge_signals"] == [] and d["paywall_signals"] == [] and d["dismiss_candidates"] == []
    assert d["overlay_coverage_ratio"] == 0 and d["visible_text_len"] > 800 and d["title"] == "Glymphatic system"
    assert d["url"].endswith("/clean") and d["viewport"]["w"] > 800

    _open(chrome, site + "/wmde")
    d = h.inspect_page_dom(chrome)
    assert d["bot_challenge_signals"] == [] and d["paywall_signals"] == []
    assert 0.35 <= d["overlay_coverage_ratio"] <= 0.75
    assert len(d["dismiss_candidates"]) == 1, "the donate button is never a dismiss control"
    top = d["dismiss_candidates"][0]
    assert "button.wmde-banner-close" in top["selector"]
    # the reported selector really resolves to the close button in the live page
    assert chrome.eval_js(f"document.querySelector({top['selector']!r}).className") == "wmde-banner-close"
    assert top["kind"] == "close" and top["priority"] == 80 and top["aria"] == "Banner schließen"
    assert set(top) >= {"x", "y", "w", "h", "text", "aria", "selector", "priority"}

    _open(chrome, site + "/cookie")
    d = h.inspect_page_dom(chrome)
    assert d["overlay_coverage_ratio"] > 0.95 and d["paywall_signals"] == [] and d["bot_challenge_signals"] == []
    assert [(c["text"], c["priority"]) for c in d["dismiss_candidates"]] == [("Reject all", 100), ("Accept all", 40)]
    assert all(c["text"] != "Sign in" for c in d["dismiss_candidates"])

    _open(chrome, site + "/stuck")
    d = h.inspect_page_dom(chrome)
    assert [c["text"] for c in d["dismiss_candidates"]] == ["No thanks", "×"], "Subscribe is never a dismiss control"
    assert d["paywall_strong_signals"] == [], "a newsletter nag with a No-thanks button is not a paywall"

    _open(chrome, site + "/nyt")
    d = h.inspect_page_dom(chrome)
    assert {"nyt_gateway", "locked_scroll_subscribe_overlay", "subscribe_to_read_text"} <= set(d["paywall_signals"])
    assert "nyt_gateway" in d["paywall_strong_signals"] and d["body_scroll_locked"]
    assert d["overlay_coverage_ratio"] > 0.6 and d["dismiss_candidates"] == [] and d["bot_challenge_signals"] == []

    _open(chrome, site + "/substack")
    d = h.inspect_page_dom(chrome)
    assert {"paywall_element", "paid_subscribers_text"} <= set(d["paywall_strong_signals"])
    assert d["dismiss_candidates"] == []

    _open(chrome, site + "/sorry/index")
    d = h.inspect_page_dom(chrome)
    assert {"sorry_index_url", "recaptcha", "unusual_traffic_text", "robot_check_text"} <= set(d["bot_challenge_signals"])
    assert d["never_click_rects"], "the reCAPTCHA widget is fenced off"

    _open(chrome, site + "/turnstile")
    d = h.inspect_page_dom(chrome)
    assert {"turnstile", "verify_human_text", "challenge_title"} <= set(d["bot_challenge_signals"])
    assert d["dismiss_candidates"] == []


@pytest.mark.parametrize("path", ["/sorry/index", "/turnstile"])
def test_real_bot_challenge_page_receives_no_input_at_all(chrome: CDPClient, site: str, path: str) -> None:
    _open(chrome, site + path)
    gate = ColourGate()
    res = _real_handler().dismiss_or_backtrack(chrome, make_cdp_capture(chrome), gate)
    assert res.action == "backtrack_bot_challenge" and res.should_backtrack and res.never_clicked
    assert gate.calls == 0
    assert chrome.eval_js("window.__events") == [], "the page saw no mouse or key event of any kind"
    assert chrome.eval_js("window.__bait || 0") == 0
    assert res.total_ms < 1500


def test_real_trusted_click_dismisses_cookie_modal_with_reject_all(chrome: CDPClient, site: str) -> None:
    _open(chrome, site + "/cookie")
    res = _real_handler().dismiss_or_backtrack(chrome, make_cdp_capture(chrome), ColourGate())
    assert res.action == "dismissed" and res.dismissed_ok and res.is_clean
    assert (res.attempts, res.clicks_made) == (1, 1) and res.clicked[0]["text"] == "Reject all"
    assert chrome.eval_js("window.__choice") == "reject", "Reject all only reacts to a trusted click"
    assert chrome.eval_js("document.getElementById('consent') === null") is True
    events = chrome.eval_js("window.__events")
    assert "click:trusted" in events and not any(e.endswith("synthetic") for e in events)
    assert res.total_ms < 3000, f"dismissal took {res.total_ms} ms"


def test_real_wmde_banner_is_closed_and_stuck_popup_backtracks(chrome: CDPClient, site: str) -> None:
    _open(chrome, site + "/wmde")
    res = _real_handler().dismiss_or_backtrack(chrome, make_cdp_capture(chrome), ColourGate())
    assert res.action == "dismissed" and res.clicks_made == 1
    assert chrome.eval_js("document.getElementById('wmde-banner-app') === null") is True

    _open(chrome, site + "/stuck")
    res = _real_handler().dismiss_or_backtrack(chrome, make_cdp_capture(chrome), ColourGate())
    assert res.action == "backtrack_popup_stuck" and res.should_backtrack and res.attempts == 3
    assert [c["text"] for c in res.clicked] == ["No thanks", "×"] and res.escapes_sent == 1


@pytest.mark.parametrize("path", ["/nyt", "/substack"])
def test_real_paywall_fixture_backtracks_without_input(chrome: CDPClient, site: str, path: str) -> None:
    _open(chrome, site + path)
    res = _real_handler().dismiss_or_backtrack(chrome, make_cdp_capture(chrome), ColourGate())
    assert res.action == "backtrack_paywall" and res.should_backtrack and res.attempts == 0
    assert chrome.eval_js("window.__events") == []


def test_real_waterfall_paywall_to_typed_google_query_to_ai_overview(chrome: CDPClient, site: str) -> None:
    nav = MultiSourceNavigator(
        chrome, make_cdp_capture(chrome), ColourGate(), handler=_real_handler(),
        google_home_url=site + "/google", wiki_resolver=lambda q: {"url": site + "/wmde", "title": "Glymphatic system"},
    )
    out = nav.find_readable(QUERY, primary_url=site + "/nyt", highlight_terms=["glymphatic", "sleep"])
    assert out.success and out.source == "google_ai_overview" and out.has_ai_overview
    assert [s.source for s in out.steps] == ["primary", "google"]
    assert out.steps[0].obstruction.action == "backtrack_paywall"
    assert "waste clearance pathway" in out.text and not out.text.startswith("AI Overview")
    assert chrome.eval_js("document.getElementById('echo').textContent") == QUERY, "the query was really typed"
    assert urllib.parse.parse_qs(urllib.parse.urlparse(out.url).query)["q"] == [QUERY]
    assert chrome.eval_js("window.scrollY") >= 0 and out.total_ms < 9000

    # Google answers with its CAPTCHA page instead: untouched, then Wikipedia with the banner clicked away
    nav.google_home_url = site + "/sorry/index"
    out2 = nav.find_readable(QUERY, primary_url=site + "/nyt", highlight_terms=["glymphatic", "sleep"])
    assert [s.source for s in out2.steps] == ["primary", "google", "wikipedia"]
    assert out2.steps[1].obstruction.action == "backtrack_bot_challenge" and out2.bot_challenges_seen == 1
    assert out2.success and out2.source == "wikipedia" and out2.title == "Glymphatic system"
    assert out2.steps[2].obstruction.action == "dismissed" and "glymphatic system clears" in out2.text
    assert chrome.eval_js("document.getElementById('wmde-banner-app') === null") is True


# ---------------------------------------------------------------------------
# 7. Live-drill lessons, replayed in a real browser (waffle, 2026-12-04)
# ---------------------------------------------------------------------------

_SAY = "onclick=\"if(event.isTrusted)parent.postMessage({sp:'%s'},'*')\""


def _sp_frame_page(buttons: str, *, spacer_px: int = 0, extra: str = "") -> str:
    return _page(
        "<main><h2>Let us know you agree to advertising cookies</h2>"
        "<p>We and our 54 partners use cookies and similar technologies to collect and process personal data.</p>"
        f"<div style='height:{spacer_px}px'></div>{extra}{buttons}</main>",
        title="SP Consent Message", style="body{background:#f00}",
    )


REAL_DISMISS_LABELS = {   # label as rendered -> priority, all seen on the live web
    "Reject all cookies": 100, "I do not agree": 100, "Alle ablehnen": 100, "Dialog schließen": 80,
    "I ACCEPT": 40, "Consent and continue ›": 40, "Yes, I agree": 40,
}
NEVER_DISMISS_LABELS = [
    "Subscribe now ›", "No, take me to settings", "Manage options", "Your Privacy Choices", "Continue with email",
    "Claim my free post", "Jetzt 4 Wochen für 1 € testen", "Preferences", "Anmelden",
]

FIXTURES.update({
    # Sourcepoint-style consent wall: the buttons only exist inside the iframe
    "/sp_parent": _page(
        "<div id='sp_message_container_1' style='position:fixed;inset:0;z-index:2147483000;background:#f00'>"
        "<iframe id='sp_message_iframe_1' title='SP Consent Message' "
        "style='display:block;width:100%;height:100%;border:0'></iframe></div>"
        f"<main><h1>News story</h1>{_ARTICLE}</main>"
        "<script>const q = new URLSearchParams(location.search);"
        "const f = document.getElementById('sp_message_iframe_1');"
        "f.addEventListener('load', () => { document.body.dataset.frame = 'loaded'; });"
        "f.src = (q.get('origin') || location.origin) + q.get('frame');"
        "window.addEventListener('message', (e) => { if (!e.data || !e.data.sp) return; window.__choice = e.data.sp;"
        " if (e.data.sp !== 'manage') document.getElementById('sp_message_container_1').remove(); });</script>",
        title="News story",
    ),
    # BBC: decline + accept under the fold of a short pane, next to a subscribe and a settings button
    "/sp_frame_bbc": _sp_frame_page(
        f"<button {_SAY % 'subscribe'}>Subscribe now</button> <button {_SAY % 'reject'}>I do not agree</button> "
        f"<button {_SAY % 'accept'}>I agree</button> <button {_SAY % 'manage'}>Manage options</button>",
        spacer_px=700,
    ),
    # SPIEGEL: consent-or-pay, no decline at all
    "/sp_frame_spiegel": _sp_frame_page(
        f"<button {_SAY % 'accept'}>Consent and continue ›</button> <button {_SAY % 'subscribe'}>Subscribe now ›</button> "
        f"<button {_SAY % 'manage'}>Preferences</button>",
    ),
    # A human check dressed up as a consent frame. Nothing in its URL, id or title gives it away (a frame
    # whose URL says "captcha" is fenced off by the page-side scan before any frame is read).
    "/sp_frame_check": _sp_frame_page(
        f"<button {_SAY % 'accept'}>I agree</button>",
        extra="<p>Verify you are human to continue.</p><div class='g-recaptcha' style='width:304px;height:78px;border:1px solid #999'></div>",
    ),
    # Every label the live course showed, in one cookie dialog
    "/labels": _page(
        "<div id='cookie-banner' role='dialog' style='position:fixed;inset:0;background:#f00;z-index:99;padding:20px'>"
        "<p>We and our partners use cookies and similar technologies.</p>"
        + "".join(
            "<button style='margin:4px;text-transform:uppercase'>I Accept</button>" if t == "I ACCEPT"
            else "<button style='margin:4px'><span style='position:absolute;left:-9999px'>Dialog schließen</span>"
                 "<svg width='24' height='24'></svg></button>" if t == "Dialog schließen"
            else f"<button style='margin:4px'>{t}</button>"
            for t in [*REAL_DISMISS_LABELS, *NEVER_DISMISS_LABELS]
        )
        + f"</div><main><h1>News story</h1>{_ARTICLE}</main>",
        title="News story",
    ),
    # WIRED (Fides): the banner scrolls, and its only usable button starts below the fold
    "/fides": _page(
        "<div id='fides-banner-container' style='position:fixed;inset:0;z-index:99;background:#f00'>"
        "<div id='fides-banner' style='height:100%;overflow:auto'><div style='padding:16px'>"
        "<h2>We Care About Your Privacy</h2><p>We, and our 226 partners use cookies and similar methods.</p>"
        "<div style='height:700px'></div>"
        "<button id='fides-accept-all-button' style='text-transform:uppercase' onclick=\"if(event.isTrusted)"
        "{window.__choice='accept';document.getElementById('fides-banner-container').remove()}\">I Accept</button> "
        "<button id='fides-manage-preferences-button'>Your Privacy Choices</button></div></div></div>"
        f"<main><h1>Story</h1>{_ARTICLE}</main>",
        title="Story",
    ),
    # Le Monde: subscription bar pinned to the bottom, unlabelled X in its corner; a header icon that is NOT a close
    "/promo": _page(
        "<div id='topbar' style='position:fixed;top:0;left:0;right:0;height:50px;background:#eee;z-index:5'>Le Journal"
        "<button id='acct' style='position:absolute;top:8px;right:8px;width:32px;height:32px' onclick=\"window.__acct=1\">"
        "<svg width='16' height='16'></svg></button></div>"
        "<div id='bar' style='position:fixed;left:0;right:0;bottom:0;height:150px;background:#f00;z-index:50;padding:16px'>"
        "<p>Subscribe to Le Journal in English and get one year for just 2.99 a month. <a href='#offer'>Claim the offer</a></p>"
        "<button id='px' style='position:absolute;top:8px;right:8px;width:32px;height:32px' "
        "onclick=\"if(event.isTrusted)document.getElementById('bar').remove()\"><svg width='16' height='16'></svg></button></div>"
        f"<main style='padding-top:60px'><h1>Front page</h1>{_ARTICLE}</main>",
        title="Front page",
    ),
    # Paid Substack post as it really is: a long free preview, the paywall block far below the fold (and not blue:
    # a screenshot of the pane shows nothing but readable text)
    "/substack_long": _page(
        "<main><h1>Humanity was hitting a wall before AI came</h1>"
        f"{_ARTICLE}<div style='height:2400px'></div>"
        "<div class='paywall' data-testid='paywall' style='padding:40px;height:160px'>"
        "<h2 class='paywall-title'>Continue reading this post for free, courtesy of Noah Smith.</h2>"
        "<button class='subscribe-btn'>Claim my free post</button><div>Or purchase a paid subscription.</div></div></main>",
        title="Humanity was hitting a wall before AI came - Noahpinion",
    ),
    # NYT registration wall: "free to read", log in to continue, with a login iframe whose query says "cookie"
    "/regwall": _page(
        "<main><h1>Nvidia's Future</h1><p>One preview line.</p></main>"
        "<div role='dialog' aria-modal='true' style='position:fixed;inset:40px;background:#00f;color:#fff;padding:24px;z-index:9'>"
        "<p>This story is free to read.</p><p>Log in to continue.</p><input type='email'>"
        "<button onclick=\"window.__bait=1\">Continue with email</button>"
        "<iframe id='auth-frame' title='enter-email' src='/clean?response_type=cookie&client_id=oma' "
        "style='width:300px;height:120px;border:0'></iframe></div>",
        title="Nvidia's Future - The New York Times", style="body{overflow:hidden}",
    ),
    # A sticky site header above the article title (Google's search bar, a news masthead)
    "/sticky": _page(
        "<div id='bar' style='position:sticky;top:0;height:80px;background:#222;color:#fff;z-index:5'>Site header</div>"
        "<div style='height:500px;background:#ddd'>navigation, banners, chrome</div>"
        f"<main id='mw-content-text'><h1 id='firstHeading'>Glymphatic system</h1>{_ARTICLE}</main>"
        "<div style='height:1500px'></div>",
        title="Glymphatic system - Wikipedia",
    ),
    # BBC: headline, then a video taller than the pane, then the text
    "/hero": _page(
        "<article><h1>AI godfather warns of dangers as he quits</h1>"
        f"<div style='height:900px;background:#bbb'>video</div>{_ARTICLE}</article><div style='height:1200px'></div>",
        title="AI godfather warns of dangers",
    ),
    # Google results in German under a sticky search bar, with screen-reader markers inside the overview
    "/search_de": _page(
        "<div style='position:sticky;top:0;height:70px;background:#202124;color:#fff;z-index:9'>search bar</div>"
        "<div style='height:260px'>Alle Bilder Videos News</div>"
        "<div id='search'><div id='rso'><div style='margin:16px;padding:12px'>"
        "<div role='heading'><strong>Übersicht mit KI</strong></div>"
        f"<div><p>{AI_TEXT} <span>[Highlight start]</span>Sleep is when it works hardest.<span>[Highlight end]</span></p>"
        "<p>Die Studie zeigt, dass der Abtransport im Tiefschlaf deutlich zunimmt.</p></div></div>"
        f"<div class='g'><h3>Glymphatic system - Wikipedia</h3><div class='VwiC3b'>{AI_TEXT}</div></div>"
        "</div></div><div style='height:1500px'></div>",
        title="glymphatic - Google Suche",
    ),
    # ... and the same page while the answer is still being written
    "/search_busy": _page(
        "<div id='rcnt'><div style='margin:16px'><span>Searching</span>"
        "<div style='height:180px;background:#333'></div></div></div>",
        title="glymphatic - Google Search",
    ),
})


def _open_sp(cdp: CDPClient, site: str, frame_path: str, *, cross_site: bool = False) -> None:
    q = {"frame": frame_path}
    if cross_site:   # another site => the frame is its own renderer process and its own CDP target
        q["origin"] = site.replace("127.0.0.1", "localhost")
    _open(cdp, site + "/sp_parent?" + urllib.parse.urlencode(q))
    deadline = time.monotonic() + 10
    while cdp.eval_js("document.body.dataset.frame || ''") != "loaded":
        assert time.monotonic() < deadline, "consent frame did not load"
        time.sleep(0.05)


@pytest.mark.parametrize("cross_site", [False, True], ids=["frame_in_page_process", "frame_is_own_target"])
def test_real_consent_iframe_decline_is_scrolled_to_and_clicked_like_a_person(
    chrome: CDPClient, site: str, cross_site: bool
) -> None:
    _open_sp(chrome, site, "/sp_frame_bbc", cross_site=cross_site)
    h = _real_handler()
    d = h.inspect_page_dom(chrome)
    assert [f["id"] for f in d["consent_frames"]] == ["sp_message_iframe_1"]
    assert [(c["text"], c["priority"]) for c in d["dismiss_candidates"]] == [("I do not agree", 100), ("I agree", 40)], \
        "Subscribe now and Manage options are never dismiss controls"
    assert all(c["in_frame"] and c["scrolled"] and c["selector"].startswith("consent-frame(") for c in d["dismiss_candidates"])
    vp = d["viewport"]
    assert all(0 < c["x"] < vp["w"] and 0 < c["y"] < vp["h"] for c in d["dismiss_candidates"]), "scrolled into the pane"

    res = h.dismiss_or_backtrack(chrome, make_cdp_capture(chrome), ColourGate())
    assert res.action == "dismissed" and res.is_clean and (res.attempts, res.clicks_made) == (1, 1)
    assert res.clicked[0]["text"] == "I do not agree" and res.clicked[0]["in_frame"]
    assert chrome.eval_js("window.__choice") == "reject", "the frame's button only reacts to a trusted click"
    assert chrome.eval_js("document.getElementById('sp_message_container_1') === null") is True


def test_real_consent_or_pay_iframe_presses_consent_and_never_subscribe(chrome: CDPClient, site: str) -> None:
    _open_sp(chrome, site, "/sp_frame_spiegel", cross_site=True)
    h = _real_handler()
    d = h.inspect_page_dom(chrome)
    assert [(c["text"], c["kind"]) for c in d["dismiss_candidates"]] == [("Consent and continue ›", "accept")]
    res = h.dismiss_or_backtrack(chrome, make_cdp_capture(chrome), ColourGate())
    assert res.action == "dismissed" and res.is_clean and chrome.eval_js("window.__choice") == "accept"


@pytest.mark.parametrize("cross_site", [False, True], ids=["frame_in_page_process", "frame_is_own_target"])
def test_real_human_check_inside_a_consent_frame_gets_no_input(chrome: CDPClient, site: str, cross_site: bool) -> None:
    _open_sp(chrome, site, "/sp_frame_check", cross_site=cross_site)
    gate = ColourGate()
    res = _real_handler().dismiss_or_backtrack(chrome, make_cdp_capture(chrome), gate)
    assert res.action == "backtrack_bot_challenge" and res.never_clicked and gate.calls == 0
    assert "challenge_inside_frame" in res.dom_signals["bot_challenge_signals"]
    assert chrome.eval_js("window.__events") == [] and chrome.eval_js("window.__choice || ''") == ""
    assert chrome.eval_js("document.getElementById('sp_message_container_1') !== null") is True, "the frame is still there, untouched"


def test_real_labels_seen_on_the_live_web_rank_as_a_person_would_read_them(chrome: CDPClient, site: str) -> None:
    _open(chrome, site + "/labels")
    d = _real_handler().inspect_page_dom(chrome)
    assert {c["text"]: c["priority"] for c in d["dismiss_candidates"]} == REAL_DISMISS_LABELS
    assert [c["priority"] for c in d["dismiss_candidates"]] == sorted(REAL_DISMISS_LABELS.values(), reverse=True)


def test_real_banner_button_below_the_fold_is_scrolled_into_view_then_clicked(chrome: CDPClient, site: str) -> None:
    _open(chrome, site + "/fides")
    h = _real_handler()
    d = h.inspect_page_dom(chrome)
    assert [(c["text"], c["selector"], c["scrolled"]) for c in d["dismiss_candidates"]] == [
        ("I ACCEPT", "#fides-accept-all-button", True)
    ], "Your Privacy Choices opens settings and is never a dismiss control"
    assert 0 < d["dismiss_candidates"][0]["y"] < d["viewport"]["h"]
    assert chrome.eval_js("window.scrollY") == 0, "only the banner scrolled, not the page"
    res = h.dismiss_or_backtrack(chrome, make_cdp_capture(chrome), ColourGate())
    assert res.action == "dismissed" and res.is_clean and chrome.eval_js("window.__choice") == "accept"


def test_real_unlabelled_corner_x_of_a_bottom_bar_is_closed_but_a_header_icon_is_left_alone(
    chrome: CDPClient, site: str
) -> None:
    _open(chrome, site + "/promo")
    h = _real_handler()
    d = h.inspect_page_dom(chrome)
    assert [(c["selector"], c["kind"], c["priority"]) for c in d["dismiss_candidates"]] == [("#px", "close", 65)]
    res = h.dismiss_or_backtrack(chrome, make_cdp_capture(chrome), ColourGate())
    assert res.action == "dismissed" and res.is_clean
    assert chrome.eval_js("document.getElementById('bar') === null") is True and chrome.eval_js("window.__acct || 0") == 0


def test_real_paid_substack_post_is_a_dead_end_in_well_under_two_seconds(chrome: CDPClient, site: str) -> None:
    _open(chrome, site + "/substack_long")
    h = _real_handler()
    d = h.inspect_page_dom(chrome)
    assert d["paywall_strong_signals"] == ["paywall_block_below_fold"] and d["dismiss_candidates"] == []
    assert d["headline"] == "Humanity was hitting a wall before AI came"
    assert chrome.eval_js("document.querySelector('.paywall').getBoundingClientRect().top > innerHeight * 3") is True

    gate = ColourGate()   # would call the pane clean: nothing blue or red is on screen
    res = h.dismiss_or_backtrack(chrome, make_cdp_capture(chrome), gate)
    assert res.action == "backtrack_paywall" and res.never_clicked and gate.calls == 0
    assert chrome.eval_js("window.__events") == [] and chrome.eval_js("window.scrollY") == 0
    assert res.total_ms < 1000, f"took {res.total_ms} ms"


def test_real_registration_wall_is_a_dead_end_and_its_login_frame_is_not_a_consent_frame(
    chrome: CDPClient, site: str
) -> None:
    _open(chrome, site + "/regwall")
    h = _real_handler()
    d = h.inspect_page_dom(chrome)
    assert "login_wall_text" in d["paywall_strong_signals"]
    assert d["consent_frames"] == [], "response_type=cookie in a login frame's query string is not a cookie banner"
    assert d["dismiss_candidates"] == [], "Continue with email is not a way out"
    res = h.dismiss_or_backtrack(chrome, make_cdp_capture(chrome), ColourGate())
    assert res.action == "backtrack_paywall" and res.never_clicked and chrome.eval_js("window.__bait || 0") == 0


def test_real_framing_puts_the_title_below_a_sticky_header_and_brings_the_lead_past_a_hero(
    chrome: CDPClient, site: str
) -> None:
    nav = MultiSourceNavigator(chrome, make_cdp_capture(chrome), ColourGate(), handler=_real_handler(),
                               wiki_resolver=lambda q: None)
    _open(chrome, site + "/sticky")
    hl = nav._highlight(["glymphatic"])
    assert hl["scroll_mode"] == "overview_framed" and hl["heading"] == "Glymphatic system"
    top = chrome.eval_js("document.getElementById('firstHeading').getBoundingClientRect().top")
    assert 80 <= top <= 110, f"title at {top}px: it must clear the 80 px sticky header, not sit under it"
    assert "glymphatic system clears" in hl["matched_quote"]

    _open(chrome, site + "/hero")
    hl = nav._highlight([])
    assert hl["scroll_mode"] == "lead_framed"
    p_top = chrome.eval_js("document.querySelector('article p').getBoundingClientRect().top")
    assert 0 <= p_top <= 60, f"lead paragraph at {p_top}px"


def test_real_wikipedia_hover_card_is_removed_before_the_article_is_framed_and_cannot_come_back(
    chrome: CDPClient, site: str
) -> None:
    visible_cards = (
        "Array.from(document.querySelectorAll('.mwe-popups')).filter((e) => {"
        " const r = e.getBoundingClientRect(); return r.width > 4 && r.height > 4; }).length"
    )
    _open(chrome, site + "/hovercard")
    assert chrome.eval_js(visible_cards) == 1 and chrome.eval_js("document.activeElement.id") == "rumelhart"
    gate = ColourGate()
    shot = make_cdp_capture(chrome)
    assert gate._call(["", {"data": wo.encode_pane_jpeg(shot())}], {})[0]["answers"]["page_state"]["choice"] \
        == "dismissible_popup", "the red card is what a screenshot shows before the cleanup"

    nav = MultiSourceNavigator(chrome, shot, gate, handler=_real_handler(), wiki_resolver=lambda q: None)
    hl = nav._highlight(["glymphatic"])
    assert hl["heading"] == "Backpropagation" and hl["lead_excerpt"]
    assert chrome.eval_js("document.querySelectorAll('.mwe-popups, .mwe-popups-container').length") == 0
    assert chrome.eval_js("document.activeElement === document.body"), "no link keeps the focus that pops a card"
    assert gate._call(["", {"data": wo.encode_pane_jpeg(shot())}], {})[0]["answers"]["page_state"]["choice"] \
        == "clean_readable"

    chrome.eval_js("window.__hoverAgain()")   # the pointer is still over a link after the scroll
    assert chrome.eval_js("window.__popupsContainer.querySelectorAll('.late-card').length") == 1
    assert chrome.eval_js("window.__popupsContainer.isConnected") is False, "its container is off the page"
    assert chrome.eval_js("document.querySelectorAll('body > .late-card').length") == 1
    assert chrome.eval_js(visible_cards) == 0, "a later card has nowhere to paint, in the container or in <body>"
    nav._highlight(["glymphatic"])
    assert chrome.eval_js("document.querySelectorAll('#omarchy-no-hover-cards').length") == 1, "style added once"

    _open(chrome, site + "/clean")            # a page with no cards and nothing focused frames as before
    hl = nav._highlight(["glymphatic"])
    assert hl["heading"] == "Glymphatic system" and hl["matched_quote"]


def test_real_google_answer_box_in_german_is_found_cleaned_and_framed_below_the_search_bar(
    chrome: CDPClient, site: str
) -> None:
    _open(chrome, site + "/search_de")
    pending = chrome.eval_js(wo.build_google_ai_pending_js())
    assert pending["has_heading"] and not pending["busy"] and pending["answer_len"] >= 120
    ans = chrome.eval_js(wo.build_google_answer_js(["glymphatic", "sleep"]))
    assert ans["kind"] == "ai_overview" and ans["has_ai_overview"] and ans["pinned_header_px"] == 70
    assert ans["snippet_text"].startswith("The glymphatic system") and "Übersicht" not in ans["snippet_text"]
    assert "[Highlight" not in ans["snippet_text"] and "Sleep is when it works hardest." in ans["snippet_text"]
    top = chrome.eval_js(
        "Array.from(document.querySelectorAll('strong')).find((e) => e.textContent === 'Übersicht mit KI')"
        ".getBoundingClientRect().top"
    )
    assert 70 <= top <= 100, f"the answer's title is at {top}px, under a 70 px sticky bar"

    _open(chrome, site + "/search_busy")
    busy = chrome.eval_js(wo.build_google_ai_pending_js())
    assert busy["busy"] and not busy["has_heading"], "a 'Searching' skeleton is an answer still being written"


def test_google_answer_caught_mid_stream_is_waited_for_and_looked_at_again() -> None:
    # Round 2, first pass: the pane was judged while Google still showed "Searching" over grey bars
    # (blank_or_error, 0.70) and a finished AI Overview was thrown away for Wikipedia.
    done_extras = {
        "google_results_state": {"url": G_RESULTS + "?q=x", "ready": "complete", "on_results": True, "sorry": False},
        "google_ai_pending": {"has_heading": True, "answer_len": 640, "has_box": True, "busy": False},
        "google_answer": {"kind": "ai_overview", "has_ai_overview": True, "snippet_text": AI_TEXT,
                          "url": G_RESULTS + "?q=x", "title": "x - Google Search"},
    }
    skeleton = Page(G_RESULTS, _dom(visible_text_len=300), _vision("blank_or_error", 0.7, useful=0.08), extras={
        **done_extras,
        "google_ai_pending": {"has_heading": False, "answer_len": 0, "has_box": False, "busy": True},
        "on_eval": {"google_ai_pending": "g_done"},
    })
    world = World({**_google_pages(results=skeleton), "g_done": Page(G_RESULTS, _dom(), CLEAN_VISION, extras=done_extras)},
                  "g_consent")
    nav, _ = _navigator(world)
    out = nav.find_readable(QUERY, prefer_google_ai=True)
    assert out.success and out.source == "google_ai_overview" and out.text == AI_TEXT
    assert nav.cdp.evals.count("google_ai_pending") >= 3, "waited until the answer stopped growing"

    # Never got past the skeleton: the answer box decides, and a second look at the pane must agree.
    stuck = Page(G_RESULTS, _dom(visible_text_len=300), _vision("blank_or_error", 0.7, useful=0.08),
                 extras={**done_extras, "google_ai_pending": None})
    world = World({**_google_pages(results=stuck), **_wiki_pages()}, "g_consent")
    nav, _ = _navigator(world)
    out = nav.find_readable(QUERY, prefer_google_ai=True)
    assert out.source == "wikipedia" and out.steps[0].reason.startswith("answer_not_readable")


# ---------------------------------------------------------------------------
# 7. Late banner watchdog (`sweep_late_popups`)
# ---------------------------------------------------------------------------

WIKI_DE = "https://de.wikipedia.org/wiki/Schlaf"
# Measured on the live banner on 2026-12-04: a 16 px "Schließen" button in the top-right corner of a
# 778 x 150 px `#wmde-banner-app`, in a 793 px wide pane.
WMDE_CLOSE = {**_cand("Schließen", 762, 16, 80, "#wmde-banner-app > div.wmde-banner > button.wmde-banner-close", "close"),
              "w": 16.0, "h": 16.0, "banner": "wmde"}


def _no_capture() -> Image.Image:
    raise AssertionError("a clean page must not be screenshotted")


def _sweeper(world: World) -> tuple[WebObstructionHandler, FakeCDP, FakeGate, list[float]]:
    handler, sleeps = _handler()
    return handler, FakeCDP(world), FakeGate(world), sleeps


def test_sweep_of_a_clean_page_is_one_dom_snapshot_and_nothing_else() -> None:
    world = World({"clean": Page(WIKI_DE, _dom(), CLEAN_VISION)}, "clean")
    handler, cdp, gate, sleeps = _sweeper(world)
    for _ in range(3):
        assert handler.sweep_late_popups(cdp, _no_capture, gate) is None
    assert gate.calls == [], "zero model calls"
    assert world.inputs == [] and sleeps == []
    assert cdp.evals == ["inspect_dom"] * 3, "one DOM snapshot per sweep"


@pytest.mark.parametrize("coverage", [0.40, 0.05], ids=["covers_the_pane", "under_the_coverage_cutoff"])
def test_sweep_closes_a_late_injected_wmde_banner_with_one_trusted_click(coverage: float) -> None:
    world = World(
        {
            "clean": Page(WIKI_DE, _dom(viewport=PANE), CLEAN_VISION),
            "banner": Page(WIKI_DE, _dom(viewport=PANE, dismiss_candidates=[WMDE_CLOSE], overlay_coverage_ratio=coverage),
                           POPUP_VISION, on_click={WMDE_CLOSE["selector"]: "clean"}),
        },
        "clean",
    )
    handler, cdp, gate, sleeps = _sweeper(world)
    assert handler.sweep_late_popups(cdp, _no_capture, gate) is None and gate.calls == []

    world.current = world.pages["banner"]   # the banner arrives seconds after the page was judged clean
    res = handler.sweep_late_popups(cdp, _blank, gate)
    assert res is not None and res.action == "dismissed" and res.is_clean and not res.should_backtrack
    assert (res.attempts, res.clicks_made, res.escapes_sent) == (1, 1, 0)
    assert res.clicked[0]["selector"] == WMDE_CLOSE["selector"] and res.clicked[0]["kind"] == "close"
    events = _mouse(world)
    assert [e["type"] for e in events] == ["mouseMoved", "mouseMoved", "mousePressed", "mouseReleased"]
    assert all((e["x"], e["y"]) == (762, 16) for e in events[1:]), "pressed on the close button itself"
    assert len(gate.calls) == 2, "one look at the banner, one look to confirm it is gone"
    assert sum(sleeps) < 1.3, "wait for the banner to rest, press, re-check: about a second"

    assert handler.sweep_late_popups(cdp, _no_capture, gate) is None and len(gate.calls) == 2


def test_sweep_waits_for_a_banner_that_is_still_sliding_in() -> None:
    def frame(y: float, coverage: float) -> Page:
        return Page(WIKI_DE, _dom(viewport=PANE, dismiss_candidates=[{**WMDE_CLOSE, "y": y}],
                                  overlay_coverage_ratio=coverage), POPUP_VISION)

    world = World({"f1": frame(-60, 0.15), "f2": frame(-20, 0.3), "rest": frame(16, 0.4),
                   "clean": Page(WIKI_DE, _dom(viewport=PANE), CLEAN_VISION)}, "f1")
    world.pages["rest"].on_click = {WMDE_CLOSE["selector"]: "clean"}
    handler, cdp, gate, _ = _sweeper(world)
    slide = iter(["f2", "rest"])

    def sleep(seconds: float) -> None:   # the banner moves on while the watchdog waits
        nxt = next(slide, None)
        if nxt:
            world.current = world.pages[nxt]

    handler._sleep = sleep
    res = handler.sweep_late_popups(cdp, _blank, gate)
    assert res is not None and res.action == "dismissed" and (res.attempts, res.clicks_made, res.escapes_sent) == (1, 1, 0)
    assert [(e["x"], e["y"]) for e in _mouse(world, "mousePressed")] == [(762, 16)], "pressed where it came to rest"
    assert len(gate.calls) == 2, "no model call was spent on a banner in motion"


def test_sweep_never_touches_a_late_bot_challenge() -> None:
    bait = [{**_cand("Accept all", 480, 300, 40, "#bait", "accept"), "banner": "dialog"},
            {**_cand("×", 900, 40, 80, "button.close", "close"), "banner": "dialog"}]
    world = World(
        {
            "clean": Page(WIKI_DE, _dom(), CLEAN_VISION),
            "challenge": Page(WIKI_DE, _dom(bot_challenge_signals=["turnstile", "verify_human_text"],
                                            dismiss_candidates=bait, overlay_coverage_ratio=0.9,
                                            never_click_rects=[{"x": 300, "y": 200, "w": 304, "h": 78}]),
                              POPUP_VISION, on_click={"#bait": "clean", "button.close": "clean"}, on_escape="clean"),
        },
        "clean",
    )
    handler, cdp, gate, sleeps = _sweeper(world)
    assert handler.sweep_late_popups(cdp, _no_capture, gate) is None

    world.current = world.pages["challenge"]
    for _ in range(2):
        res = handler.sweep_late_popups(cdp, _no_capture, gate)
        assert res is not None and res.action == "backtrack_bot_challenge" and res.should_backtrack
        assert res.never_clicked and (res.clicks_made, res.escapes_sent, res.attempts) == (0, 0, 0)
    assert world.inputs == [], "no mouse, key or text event of any kind"
    assert gate.calls == [] and sleeps == [], "decided by the DOM alone, without waiting"
    with pytest.raises(BotChallengeTouchRefused):
        handler.trusted_click(cdp, 480, 300)


def test_sweep_does_not_judge_an_unchanged_page_twice() -> None:
    notice = {**_cand("", 940, 20, 80, "#centralNotice a.cn-closeButton", "close"), "banner": "centralnotice"}
    stuck = {**_cand("No thanks", 480, 300, 90, "#no", "decline"), "banner": "dialog"}
    world = World(
        {
            # A small site notice the model calls readable: left alone, and not asked about again
            "notice": Page(WIKI_DE, _dom(dismiss_candidates=[notice], overlay_coverage_ratio=0.03), CLEAN_VISION),
            "banner": Page(WIKI_DE, _dom(dismiss_candidates=[WMDE_CLOSE, notice], overlay_coverage_ratio=0.4),
                           POPUP_VISION, on_click={WMDE_CLOSE["selector"]: "notice"}),
            "stuck": Page("https://blog.example.test/post", _dom(dismiss_candidates=[stuck], overlay_coverage_ratio=0.6),
                          POPUP_VISION),
        },
        "notice",
    )
    handler, cdp, gate, _ = _sweeper(world)
    first = handler.sweep_late_popups(cdp, _blank, gate)
    assert first is not None and first.action == "none" and first.is_clean and world.inputs == []
    assert len(gate.calls) == 1
    for _ in range(5):
        assert handler.sweep_late_popups(cdp, _no_capture, gate) is None
    assert len(gate.calls) == 1, "the same notice costs one model call, not one per tick"

    world.current = world.pages["banner"]   # something new on the same page is judged again
    res = handler.sweep_late_popups(cdp, _blank, gate)
    assert res is not None and res.action == "dismissed" and res.clicked[0]["selector"] == WMDE_CLOSE["selector"]
    assert len(gate.calls) == 3
    assert handler.sweep_late_popups(cdp, _no_capture, gate) is None and len(gate.calls) == 3

    world.current = world.pages["stuck"]    # a popup that will not close: said once, repeated for free
    res = handler.sweep_late_popups(cdp, _blank, gate)
    assert res is not None and res.action == "backtrack_popup_stuck" and res.attempts == 2
    calls = len(gate.calls)
    assert handler.sweep_late_popups(cdp, _no_capture, gate) is res and len(gate.calls) == calls


def test_sweep_asks_again_after_a_gate_outage() -> None:
    world = World({"banner": Page(WIKI_DE, _dom(dismiss_candidates=[WMDE_CLOSE], overlay_coverage_ratio=0.4),
                                  POPUP_VISION)}, "banner")
    handler, sleeps = _handler()
    cdp, gate = FakeCDP(world), FakeGate(world, error=TimeoutError("gate down"))
    for n in (1, 2):
        res = handler.sweep_late_popups(cdp, _blank, gate)
        assert res is not None and res.action == "backtrack_unclear" and res.verdicts[0].gate_error
        assert len(gate.calls) == n and world.inputs == []


# The live banner's shape (de.wikipedia.org, 2026-12-04), injected on demand: fixed to the top edge, a
# 16 px close button whose label is "Schließen", and two buttons that must never be pressed.
FIXTURES["/late-wmde"] = _page(
    f"<main id='mw-content-text'><h1 id='firstHeading'>Schlaf</h1>{_ARTICLE}</main>"
    "<script>window.__injectBanner = () => {"
    "const app = document.createElement('div'); app.id = 'wmde-banner-app';"
    "app.style.cssText = 'position:fixed;top:0;left:0;right:0;z-index:100';"
    "app.innerHTML = `<div class='wmde-banner t-banner-visible' aria-label='Spendenaufruf' "
    "style='background:#f00;height:150px;position:relative;text-align:center;padding-top:60px;box-sizing:border-box'>"
    "<button class='wmde-banner-close t-close-main-banner' "
    "style='position:absolute;top:8px;right:15px;width:16px;height:16px;padding:0;border:0;overflow:hidden;font-size:2px' "
    "onclick=\\\"if(event.isTrusted)document.getElementById('wmde-banner-app').remove()\\\">Schließen</button>"
    "<button class='wmde-fbb-button' onclick='window.__donate=1'>Jetzt spenden</button> "
    "<button class='wmde-fbb-usage-link' onclick='window.__donate=1'>Was Ihre Spende bewirkt</button></div>`;"
    "document.body.appendChild(app); };</script>",
    title="Schlaf – Wikipedia",
)
# A small in-flow CentralNotice with an icon-only close link, and a `.close-button` that belongs to the
# page, not to a banner.
FIXTURES["/cn-notice"] = _page(
    "<div id='centralNotice' style='height:36px;background:#eaecf0;position:relative'>"
    "<span>Wiki Loves Monuments: Fotowettbewerb im September</span>"
    "<a class='banner__close-button' role='button' href='#' onclick='window.__closed=1;return false' "
    "style='position:absolute;right:8px;top:8px;width:20px;height:20px;display:block'>"
    "<svg width='20' height='20'><path d='M2 2 L18 18 M18 2 L2 18' stroke='#000'/></svg></a></div>"
    f"<main><button class='close-button' onclick='window.__panel=1'>Hide the side panel</button>"
    f"<h1>Schlaf</h1>{_ARTICLE}</main>",
    title="Schlaf – Wikipedia",
)


def test_real_late_wmde_banner_is_swept_with_one_trusted_click(chrome: CDPClient, site: str) -> None:
    _open(chrome, site + "/late-wmde")
    h, gate, capture = _real_handler(), ColourGate(), make_cdp_capture(chrome)

    assert h.sweep_late_popups(chrome, capture, gate) is None, "page as loaded: nothing in the way"
    assert gate.calls == 0 and chrome.eval_js("window.__events") == []

    chrome.eval_js("window.__injectBanner()")
    d = h.inspect_page_dom(chrome)
    assert [(c["text"], c["kind"], c["priority"], c["banner"]) for c in d["dismiss_candidates"]] == [
        ("Schließen", "close", 80, "wmde")
    ], "the donate and usage buttons are never dismiss controls"
    assert d["overlay_coverage_ratio"] >= 0.12

    res = h.sweep_late_popups(chrome, capture, gate)
    assert res is not None and res.action == "dismissed" and res.is_clean
    assert (res.attempts, res.clicks_made, res.escapes_sent) == (1, 1, 0) and res.clicked[0]["text"] == "Schließen"
    assert chrome.eval_js("document.getElementById('wmde-banner-app') === null") is True
    assert chrome.eval_js("window.__donate || 0") == 0
    events = chrome.eval_js("window.__events")
    assert "click:trusted" in events and not any(e.endswith("synthetic") for e in events)
    assert gate.calls == 2
    assert res.total_ms < 3000, f"late dismissal took {res.total_ms} ms"

    assert h.sweep_late_popups(chrome, capture, gate) is None and gate.calls == 2


def test_real_small_site_notice_is_judged_once_and_class_named_close_controls_are_scoped(
    chrome: CDPClient, site: str
) -> None:
    _open(chrome, site + "/cn-notice")
    h, gate, capture = _real_handler(), ColourGate(), make_cdp_capture(chrome)
    d = h.inspect_page_dom(chrome)
    assert [(c["kind"], c["priority"], c["banner"]) for c in d["dismiss_candidates"]] == [("close", 80, "centralnotice")]
    assert "banner__close-button" in d["dismiss_candidates"][0]["selector"], "the page's own .close-button is not one"
    assert d["overlay_coverage_ratio"] < 0.12, "too small for the coverage cutoff: the banner tag is what triggers"

    res = h.sweep_late_popups(chrome, capture, gate)
    assert res is not None and res.action == "none" and res.is_clean and gate.calls == 1
    for _ in range(3):
        assert h.sweep_late_popups(chrome, capture, gate) is None
    assert gate.calls == 1
    assert chrome.eval_js("[window.__closed || 0, window.__panel || 0, window.__events.length]") == [0, 0, 0]


def test_ddg_bot_gate_latches_and_failed_waterfall_restores_last_clean_url() -> None:
    anthropic = Page(ANTHROPIC_URL, _dom(), CLEAN_VISION, extras={"highlight_passage": {
        **HIGHLIGHT, "url": ANTHROPIC_URL, "heading": "Anthropic",
        "matched_quote": "Anthropic PBC is an American artificial intelligence company.",
        "lead_excerpt": "Anthropic PBC is an American artificial intelligence company."}})
    ddg_bot = Page(DDG_URL, _dom(bot_challenge_signals=["captcha_widget"]), _vision("bot_challenge", 0.92))
    world = World({**_google_pages(home=_sorry_home()), "anthropic": anthropic, "ddg": ddg_bot}, "anthropic")
    resolver = mock.Mock(side_effect=[{"title": "Anthropic", "url": ANTHROPIC_URL}, None, None, None, None])
    nav, _ = _navigator(world, resolver)

    # First lookup succeeds and records _last_clean_url
    ok = nav.find_readable("Anthropic", wiki_entity="Anthropic")
    assert ok.success and nav._last_clean_url == ANTHROPIC_URL

    # Second lookup hits Google /sorry and DuckDuckGo CAPTCHA -> latches both AND restores _last_clean_url!
    world.navigations.clear()
    fail1 = nav.find_readable("unresolvable query 1983", prefer_google_ai=True)
    assert not fail1.success
    assert nav._google_bot_gated is True and nav._ddg_bot_gated is True
    assert world.navigations[-1] == ANTHROPIC_URL, "failed bot-challenge waterfall must restore last clean URL"

    # Third lookup skips BOTH Google and DuckDuckGo with zero visits to either bot-gated host!
    world.navigations.clear()
    fail2 = nav.find_readable("another unresolvable query", prefer_google_ai=True)
    assert not fail2.success
    assert [(s.source, s.reason) for s in fail2.steps] == [
        ("google", "skipped: google_bot_gated_this_session"),
        ("wikipedia", "no_article_resolved"),
        ("duckduckgo", "skipped: ddg_bot_gated_this_session"),
    ]
    assert world.navigations == []

