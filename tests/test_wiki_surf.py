"""
Offline unit tests for bench/wiki_surf:
  - Zone-aware Wikipedia HTML parsing (lead_body vs infobox vs body_upper vs body_lower)
  - Decision-model policy routing at cutoff boundaries (arrived, pick, zone tie-break, backtrack, expand, deterministic match)
  - Self-improvement loop diagnosis & accept/reject judge
  - Seeded random topic sampling determinism
"""
from __future__ import annotations

from PIL import Image, ImageDraw

from bench.wiki_surf.improve import diagnose_and_propose, render_html_report, render_markdown_report, should_accept
from bench.wiki_surf.policy import build_questions, decide_hop, route_decision
from bench.wiki_surf.runner import PROFILES, snap_click_to_blue_link, summarize_suite
from bench.wiki_surf.wiki_client import FastWikiClient, parse_wiki_html


SAMPLE_HTML = """
<html><body>
<h1 id="firstHeading">United Nations</h1>
<div id="mw-content-text"><div class="mw-parser-output">
  <table class="infobox vcard">
    <tr><td>Headquarters</td><td><a href="/wiki/New_York_City">New York City</a></td></tr>
    <tr><td>Official languages</td><td><a href="/wiki/Spanish_language">Spanish</a></td></tr>
  </table>
  <p>The <b>United Nations</b> is an <a href="/wiki/Intergovernmental_organization">intergovernmental organization</a>
     promoting <a href="/wiki/Agriculture">agriculture</a> and <a href="/wiki/Latin_America">Latin America</a> cooperation.
     <sup class="reference"><a href="/wiki/Citation_needed">1</a></sup></p>
  <h2>History</h2>
  <p>Founded after <a href="/wiki/World_War_II">World War II</a> with <a href="/wiki/Mexico">Mexico</a>.</p>
  <h2>Structure</h2>
  <p>Includes <a href="/wiki/UNESCO">UNESCO</a>.</p>
  <h2>Specialized agencies</h2>
  <p>Includes <a href="/wiki/Food_and_Agriculture_Organization">FAO</a>.</p>
  <div class="mw-collapsed"><a href="/wiki/Collapsed_Noise">Collapsed Noise</a></div>
  <p>Has a <a class="new" href="/wiki/Redlink_Page">redlink</a>.</p>
  <div class="navbox"><a href="/wiki/Navbox_Noise">Navbox Noise</a></div>
</div></div>
</body></html>
"""


def test_zone_parser_prioritizes_lead_body_and_strips_navbox():
    title, extract, links = parse_wiki_html(SAMPLE_HTML, "Fallback")
    assert title == "United Nations"
    assert "intergovernmental organization" in extract
    by_target = {lk.target: lk for lk in links}
    assert "Navbox Noise" not in by_target
    assert "Collapsed Noise" not in by_target
    assert "Redlink Page" not in by_target
    assert "Citation needed" not in by_target
    assert by_target["Agriculture"].zone == "lead_visible"
    assert by_target["Latin America"].zone == "lead_visible"
    assert by_target["New York City"].zone == "infobox_top"
    assert by_target["World War II"].zone == "body_upper"
    assert by_target["Food and Agriculture Organization"].zone == "body_lower"
    # Lead body links appear BEFORE infobox links
    lead_idx = [lk.target for lk in links].index("Agriculture")
    info_idx = [lk.target for lk in links].index("New York City")
    assert lead_idx < info_idx


def test_policy_deterministic_shortcuts_make_zero_api_calls():
    called = False

    def boom(*a, **kw):
        nonlocal called
        called = True
        raise AssertionError("API should not be called for exact match")

    # Exact title arrival
    r1 = decide_hop(
        page_title="Cocoa bean",
        page_extract="The cocoa bean...",
        target_topic="cocoa bean",
        candidates=[{"anchor": "Chocolate", "target": "Chocolate", "zone": "lead_body"}],
        api_key="unused",
        call_fn=boom,
    )
    assert r1["action"] == "arrived" and r1["deterministic"] is True and not called

    # Direct outgoing link to exact target
    r2 = decide_hop(
        page_title="Aztecs",
        page_extract="The Aztecs...",
        target_topic="Cocoa bean",
        candidates=[
            {"anchor": "Mexico", "target": "Mexico", "zone": "lead_body"},
            {"anchor": "cocoa beans", "target": "Cocoa bean", "zone": "lead_body"},
        ],
        api_key="unused",
        call_fn=boom,
    )
    assert r2["action"] == "click_link" and r2["chosen"]["target"] == "Cocoa bean" and r2["deterministic"] is True


def test_policy_routes_arrived_backtrack_other_and_zone_tiebreak():
    cands = [
        {"anchor": "Mexico", "target": "Mexico", "zone": "lead_body"},
        {"anchor": "New Spain", "target": "New Spain", "zone": "infobox"},
    ]
    q = build_questions("Cocoa bean", cands)
    assert "other" in q["pick"]["criteria"]
    assert "true_description" in q["arrived"]["criteria"] and "false_description" in q["arrived"]["criteria"]

    # 1. Backtrack on sharp progress regression with low pick confidence
    raw_regress = {
        "model": "gemini-decision-1",
        "usage": {"total_input_tokens": 500, "total_output_tokens": 0},
        "answers": {
            "arrived": {"noul": 0.01, "confidence": 0.99},
            "progress": {"score": 0.8, "confidence": 0.8},
            "pick": {"choice": "L00", "confidence": 0.45, "probabilities": {"L00": 0.45, "L01": 0.25, "other": 0.30}},
        },
    }
    d_bt = route_decision(
        page_title="Unrelated Page",
        target_topic="Cocoa bean",
        candidates=cands,
        raw=raw_regress,
        latency_ms=250.0,
        can_backtrack=True,
        parent_progress=2.2,
    )
    assert d_bt["action"] == "backtrack", d_bt

    # 2. Zone tie-break prefers lead_body over infobox when within lead_bonus
    raw_tie = {
        "model": "gemini-decision-1",
        "usage": {"total_input_tokens": 500, "total_output_tokens": 0},
        "answers": {
            "arrived": {"noul": 0.01, "confidence": 0.99},
            "progress": {"score": 2.1, "confidence": 0.8},
            "pick": {"choice": "L01", "confidence": 0.46, "probabilities": {"L00": 0.43, "L01": 0.46, "other": 0.11}},
        },
    }
    d_tie = route_decision(
        page_title="Latin America",
        target_topic="Cocoa bean",
        candidates=cands,
        raw=raw_tie,
        latency_ms=240.0,
        lead_bonus=0.05,
        infobox_penalty=0.03,
    )
    assert d_tie["action"] == "click_link"
    assert d_tie["chosen"]["target"] == "Mexico"

    # 3. `other` exit never auto-actions `other`; expands if more links, else backtracks
    raw_other = {
        "model": "gemini-decision-1",
        "usage": {"total_input_tokens": 500, "total_output_tokens": 0},
        "answers": {
            "arrived": {"noul": 0.01, "confidence": 0.99},
            "progress": {"score": 1.0, "confidence": 0.9},
            "pick": {"choice": "other", "confidence": 0.85, "probabilities": {"L00": 0.08, "L01": 0.07, "other": 0.85}},
        },
    }
    d_exp = route_decision(
        page_title="Bridge", target_topic="Cocoa bean", candidates=cands, raw=raw_other,
        latency_ms=220.0, can_backtrack=True, has_more_links=True,
    )
    assert d_exp["action"] == "expand_links"
    d_dead = route_decision(
        page_title="Bridge", target_topic="Cocoa bean", candidates=cands, raw=raw_other,
        latency_ms=220.0, can_backtrack=True, has_more_links=False,
    )
    assert d_dead["action"] == "backtrack"


def test_seeded_curated_topic_sampling_is_reproducible():
    w = FastWikiClient()
    t1 = w.sample_random_topics(4, pool="curated", seed=42, exclude={"United Nations"})
    t2 = w.sample_random_topics(4, pool="curated", seed=42, exclude={"United Nations"})
    t3 = w.sample_random_topics(4, pool="curated", seed=99, exclude={"United Nations"})
    assert t1 == t2 and len(t1) == 4
    assert t1 != t3


def test_improve_judge_and_diagnosis_and_report_rendering():
    ep_slow = {
        "arrived": True, "stop_reason": "arrived", "start_page": "United Nations", "target_topic": "Coffee",
        "attempt_hops": 2, "mean_attempt_ms": 4200.0, "backtracks": 0, "misclicks": 1, "scrolls": 2, "find_jumps": 0,
        "mean_pick_conf": 0.72, "mean_box_conf": 0.80, "total_input_tokens": 1800, "total_output_tokens": 0,
        "path": ["United Nations", "Brazil", "Coffee"],
        "hops": [
            {"action": "click_link", "total_hop_ms": 4200.0, "wiki_fetch_ms": 900.0, "decision_ms": 400.0, "capture_ms": 600.0, "screenshot_ms": 500.0, "ocr_ms": 100.0, "box_ms": 300.0, "click_ms": 100.0, "nav_wait_ms": 2200.0},
            {"action": "click_link", "total_hop_ms": 4200.0, "wiki_fetch_ms": 900.0, "decision_ms": 400.0, "capture_ms": 600.0, "screenshot_ms": 500.0, "ocr_ms": 100.0, "box_ms": 300.0, "click_ms": 100.0, "nav_wait_ms": 2200.0},
            {"action": "arrived", "total_hop_ms": 10.0},
        ],
    }
    ep_fast = dict(ep_slow, mean_attempt_ms=1350.0, scrolls=0, misclicks=0, hops=[
        {"action": "click_link", "total_hop_ms": 1350.0, "wiki_fetch_ms": 30.0, "decision_ms": 280.0, "capture_ms": 220.0, "screenshot_ms": 130.0, "ocr_ms": 90.0, "box_ms": 250.0, "click_ms": 60.0, "nav_wait_ms": 350.0},
        {"action": "click_link", "total_hop_ms": 1350.0, "wiki_fetch_ms": 30.0, "decision_ms": 280.0, "capture_ms": 220.0, "screenshot_ms": 130.0, "ocr_ms": 90.0, "box_ms": 250.0, "click_ms": 60.0, "nav_wait_ms": 350.0},
        {"action": "arrived", "total_hop_ms": 5.0},
    ])
    s0 = summarize_suite([ep_slow], PROFILES["baseline_v0"])
    s1 = summarize_suite([ep_fast], PROFILES["opt_v3_tuned"])
    assert s0["dominant_bottleneck"] == "nav_wait_ms"
    assert s1["meets_latency_target"] is True
    ok, _ = should_accept(s1, s0, 2000.0)
    assert ok is True

    prop = diagnose_and_propose(s0, PROFILES["baseline_v0"], 1)
    assert prop is not None
    log = {
        "host": "omarchy · waffle", "start_page": "United Nations", "pool": "vital", "seed": 1,
        "target_hop_s": 2.0, "dev_topics": ["Coffee"], "eval_topics": [], "total_output_tokens": 0,
        "best_summary": s1,
        "iterations": [
            {"iter": 0, "verdict": "baseline", "summary": s0},
            {"iter": 1, "verdict": "accepted", "summary": s1},
        ],
        "generalization": None,
    }
    md = render_markdown_report(log)
    ht = render_html_report(log)
    assert "4200" in md and "1350" in md
    assert "<svg" in ht and "Target 2000 ms" in ht


def test_snap_click_to_blue_link_moves_off_black_text_onto_blue_link():
    img = Image.new("RGB", (300, 80), (255, 255, 255))
    d = ImageDraw.Draw(img)
    # Blue hyperlink on the left (x=40..100), black plain text in the middle/right (x=120..220)
    d.rectangle([40, 30, 100, 48], fill=(51, 102, 204))
    d.rectangle([120, 30, 220, 48], fill=(32, 33, 34))
    # Coarse box center (130, 39) would hit black plain text!
    cx, cy, snapped = snap_click_to_blue_link(img, 30, 20, 230, 58)
    assert snapped is True
    assert 40 <= cx <= 100 and 30 <= cy <= 48, (cx, cy)

    # Also snaps onto classic visited purple (#663366) Wikipedia links
    img_v = Image.new("RGB", (300, 80), (255, 255, 255))
    dv = ImageDraw.Draw(img_v)
    dv.rectangle([40, 30, 100, 48], fill=(102, 51, 102))
    dv.rectangle([120, 30, 220, 48], fill=(32, 33, 34))
    vcx, vcy, vsnapped = snap_click_to_blue_link(img_v, 30, 20, 230, 58)
    assert vsnapped is True
    assert 40 <= vcx <= 100 and 30 <= vcy <= 48, (vcx, vcy)


def test_wiki_runner_hud_shield_rejects_capsule_self_click():
    import types
    from bench.wiki_surf.runner import HarnessProfile, _locate_and_click_wiki_link
    from omarchy_pilot.decisions import BoxResult
    from omarchy_pilot.local_redact import LocalPreRedactResult

    class _MockPilot:
        def __init__(self):
            self.total_cost_usd = 0.0
            self.async_audit = False
            self._audit_queue = None
            self.acted = False
            self.backend = types.SimpleNamespace(
                locate_box=lambda img, prompt, cutoff=0.4: BoxResult(True, 0.45, 0.90, 0.55, 0.96, 0.88, "jev", 50.0, 0.0, {})
            )

        def _mask_hud_overlay_for_box(self, img):
            return img.copy(), (240, 665, 960, 800)

        def resolve_captured_guard(self, cap):
            return cap["scrubbed_img"], types.SimpleNamespace(check_model="guard")

        def act(self, *args, **kwargs):
            self.acted = True
            return {"ok": True}

    mp = _MockPilot()
    cap = {
        "scrubbed_img": Image.new("RGB", (1200, 800), (255, 255, 255)),
        "phys_offset": (0, 0),
        "phys_size": (1200, 800),
        "window_scope": "chromium",
        "clients": [],
        "pre_res": LocalPreRedactResult(False, "noop", 1.0),
    }
    res = _locate_and_click_wiki_link(
        mp,
        cap,
        {"anchor": "Moon", "target": "Moon"},
        step_id="hop1",
        title="Hop 1",
        note="test",
        profile=HarnessProfile(name="test", snap_blue_link=False, use_content_crop=False, record_audit_frames=False),
    )
    assert res["hud_shield_hit"] is True
    assert res["found"] is False
    assert mp.acted is False


def test_plan_backtrack_steps_and_external_domain_escape(monkeypatch):
    import json
    import types
    import bench.wiki_surf.runner as ws_runner
    from bench.wiki_surf.runner import HarnessProfile, plan_backtrack_steps, run_episode
    from bench.wiki_surf.wiki_client import WikiLink, WikiPage
    from omarchy_pilot.decisions import BoxResult
    from omarchy_pilot.local_redact import LocalPreRedactResult

    # 1. Single-step on strong parent
    steps1, _, anc1 = plan_backtrack_steps([("Linux", 1.2), ("Internet", 0.3)], {}, current_progress=0.2)
    assert steps1 == 1 and anc1 == "Linux"

    # 2. 2-step skip when parent was weak & exhausted (>=2 tried branches)
    steps2, _, anc2 = plan_backtrack_steps(
        [("Linux", 1.1), ("Ken Thompson", 0.35), ("Plan 9", 0.2)],
        {"ken thompson": {"bell labs", "unix"}},
        current_progress=0.2,
    )
    assert steps2 == 2 and anc2 == "Linux"

    # 3. 3-step stagnant branch unwind back to strong root
    steps3, why3, anc3 = plan_backtrack_steps(
        [("Linux", 1.3), ("Ed Wood", 0.25), ("B movie", 0.30), ("Star Wars", 0.40)],
        {},
        current_progress=0.35,
    )
    assert steps3 == 3 and anc3 == "Linux" and "stagnant" in why3

    # 4. External-domain escape guard catches non-Wikipedia transition & escapes cleanly via Alt+Left
    class _FakeWiki:
        def __init__(self):
            self._cache = {}

        @staticmethod
        def page_url(title: str) -> str:
            return f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"

        @staticmethod
        def normalize_title(raw: str) -> str:
            return raw.replace(" - Wikipedia - Chromium", "").replace(" - Wikipedia", "").strip()

        def fetch_page(self, title: str, *, use_cache: bool = True):
            if title == "Space opera":
                return WikiPage(
                    title="Space opera",
                    extract="Science fiction subgenre",
                    links=[
                        WikiLink("Universe", "Universe", "lead_visible", 1, ""),
                        WikiLink("Moon", "Moon", "lead_visible", 2, ""),
                    ],
                    fetch_ms=5.0,
                    from_cache=True,
                )
            return WikiPage(title=title, extract="", links=[], fetch_ms=1.0, from_cache=True)

    states: list[dict] = []
    acts: list[list[dict]] = []

    class _FakeRemote:
        home = "/tmp"
        monitor = {"width": 1200, "height": 800, "scale": 1.0}

        def call(self, payload):
            if payload.get("op") == "hud_state":
                states.append(json.loads(json.dumps(payload["state"])))
            elif payload.get("op") == "act":
                acts.append(payload.get("steps", []))
            return {"ok": True}

    from tests.test_ux_activity import _make_pilot

    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = _make_pilot(td, async_audit=True)
        p.remote.calls.clear()
        orig_call = p.remote.call

        def _call_hook(payload):
            if payload.get("op") == "hud_state":
                states.append(json.loads(json.dumps(payload["state"])))
            elif payload.get("op") == "act":
                acts.append(payload.get("steps", []))
            elif payload.get("op") == "wait_title":
                return {"ok": True, "changed": True, "title": "Space opera - Wikipedia - Chromium", "polls": 1}
            return orig_call(payload)

        p.remote.call = _call_hook
        p.backend = types.SimpleNamespace(
            locate_box=lambda img, prompt, cutoff=0.4, **kw: BoxResult(True, 0.2, 0.2, 0.3, 0.3, 0.9, "jev", 40.0, 0.0, {})
        )
        monkeypatch.setattr(ws_runner, "FastWikiClient", _FakeWiki)
        monkeypatch.setattr(ws_runner.time, "sleep", lambda _s: None)

        titles = iter([
            "Space opera - Wikipedia - Chromium",  # navigate_to_start_page
            "Space opera - Wikipedia - Chromium",  # hop 1 cur_title
            "Moon - Wikipedia - Chromium",         # hop 2 exact arrival
        ])
        monkeypatch.setattr(ws_runner, "get_chromium_title", lambda pilot: (t := next(titles), _FakeWiki.normalize_title(t)))

        # First candidate click navigates OFF Wikipedia to Google Books; backup arrives on Moon!
        waits = iter([
            (True, "A History of the Universe - Google Books", "A History of the Universe - Google Books", 80.0),
            (True, "Moon - Wikipedia - Chromium", "Moon", 75.0),
        ])
        monkeypatch.setattr(ws_runner, "_wait_after_click", lambda pilot, raw, prof: next(waits))
        monkeypatch.setattr(
            ws_runner,
            "decide_hop",
            lambda **kw: {
                "action": "click_link",
                "reason": "pick Universe then Moon",
                "deterministic": False,
                "p_arrived": 0.01,
                "progress_score": 1.2,
                "pick_choice": "L00",
                "pick_conf": 0.85,
                "p_other": 0.05,
                "latency_ms": 10.0,
                "usage": {"total_input_tokens": 50, "total_output_tokens": 0},
                "chosen": {"anchor": "Universe", "target": "Universe", "zone": "lead_visible"},
                "ranked": [
                    {"anchor": "Universe", "target": "Universe", "zone": "lead_visible", "prob": 0.55},
                    {"anchor": "Moon", "target": "Moon", "zone": "lead_visible", "prob": 0.45},
                ],
            },
        )
        try:
            ep = run_episode(
                pilot=p,
                wiki=_FakeWiki(),
                gemini_key="unused",
                start_page="Space opera",
                target_topic="Moon",
                profile=HarnessProfile(
                    name="escape_test",
                    async_audit=True,
                    record_audit_frames=False,
                    snap_blue_link=False,
                    require_blue_pixels=False,
                    use_ocr_visibility_filter=False,
                    use_find_jump=False,
                    speculative_prefetch=False,
                    paint_settle_ms=0.0,
                    max_scrolls=0,
                    max_click_candidates=2,
                ),
                max_hops=4,
                verbose=False,
            )
            p.flush_audit(timeout_s=2.0)
            assert ep["arrived"] is True
            assert ep["escaped_external"] >= 1
            assert any(st.get("toast", {}).get("title") == "Left Wikipedia!" for st in states)
            # Alt+Left step was issued during external escape
            assert any(any(s.get("mods") == ["alt"] and s.get("key") == "Left" for s in step_list) for step_list in acts)
        finally:
            p.close()


