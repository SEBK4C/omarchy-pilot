"""Regression tests for bugs exposed by the Hard Real-Agent CUA Benchmark Suite."""
from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from bench.cua_suite import hard_bench
from bench.live_stage import llm_client, slides_agent
from omarchy_pilot.ax_tree import (
    CDPAXExtractor,
    CDPError,
    CDPSession,
    CDPTabInfo,
    CDPTabManager,
)
from omarchy_pilot.excalidraw_bridge import ExcalidrawLiveBridge, SlideNode, SlideSpec
from omarchy_pilot.live_email_drafter import LiveEmailDrafter
from omarchy_pilot.predictive_prefetch import PredictivePrefetchEngine
from omarchy_pilot.skill_compiler import SkillCompiler


class _FakeIframeCDP:
    """Minimal CDP responder returning a main frame + one child iframe with translated bbox."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def call_method(self, method: str, params: dict | None = None):
        params = params or {}
        self.calls.append((method, params))
        if method == "Accessibility.enable":
            return {}
        if method == "Runtime.evaluate":
            return {"result": {"value": ["Checkout", "http://127.0.0.1/hard/checkout", 1280, 860]}}
        if method == "Accessibility.getFullAXTree":
            fid = params.get("frameId")
            if fid == "child-frame-1":
                return {
                    "nodes": [
                        {
                            "nodeId": "c1",
                            "role": {"value": "RootWebArea"},
                            "name": {"value": "Terms frame"},
                            "childIds": ["c2"],
                        },
                        {
                            "nodeId": "c2",
                            "role": {"value": "checkbox"},
                            "name": {"value": "I accept the SLA terms"},
                            "backendDOMNodeId": 202,
                            "properties": [{"name": "focusable", "value": {"value": True}}],
                        },
                    ]
                }
            return {
                "nodes": [
                    {
                        "nodeId": "m1",
                        "role": {"value": "RootWebArea"},
                        "name": {"value": "Checkout"},
                        "childIds": ["m2"],
                    },
                    {
                        "nodeId": "m2",
                        "role": {"value": "button"},
                        "name": {"value": "Complete order"},
                        "backendDOMNodeId": 101,
                        "properties": [{"name": "focusable", "value": {"value": True}}],
                    },
                ]
            }
        if method == "Page.getFrameTree":
            return {
                "frameTree": {
                    "frame": {"id": "main-frame"},
                    "childFrames": [{"frame": {"id": "child-frame-1"}}],
                }
            }
        if method == "DOM.getFrameOwner":
            return {"backendNodeId": 150}
        if method == "DOMSnapshot.captureSnapshot":
            return {
                "strings": ["child-frame-1"],
                "documents": [
                    {
                        "nodes": {"backendNodeId": [101, 150]},
                        "layout": {
                            "nodeIndex": [0, 1],
                            "bounds": [
                                [20.0, 40.0, 140.0, 36.0],
                                [100.0, 220.0, 420.0, 68.0],  # iframe owner box at (100, 220)
                            ],
                        },
                    },
                    {
                        "frameId": 0,  # strings[0] == "child-frame-1"
                        "nodes": {"backendNodeId": [202]},
                        "layout": {
                            "nodeIndex": [0],
                            "bounds": [[12.0, 18.0, 16.0, 16.0]],  # local coords inside iframe
                        },
                    },
                ],
            }
        return {}


def test_ax_extractor_includes_child_iframe_nodes_with_translated_viewport_bbox():
    snap = CDPAXExtractor().extract(_FakeIframeCDP())
    main_btn = snap.find(role="button", name_contains="Complete order")
    iframe_cb = snap.find(role="checkbox", name_contains="SLA terms")
    assert len(main_btn) == 1
    assert len(iframe_cb) == 1
    # Local iframe (x=12, y=18, w=16, h=16) + owner offset (100, 220) -> viewport (112, 238, 16, 16)
    assert iframe_cb[0].bbox == (112, 238, 16, 16)


def test_skill_compiler_extracts_text_payload_for_type_actions_without_polluting_text_anchor():
    compiler = SkillCompiler()
    skill = compiler.compile_trace(
        "deploy_flow",
        "deploy.internal",
        [
            {
                "action": "type",
                "ax_role": "textbox",
                "ax_name": "Release tag",
                "css_selector": "#tag",
                "text": "v0.6.0-rc1",
            },
            {
                "action": "click",
                "ax_role": "button",
                "text": "Promote release",
            },
        ],
    )
    assert len(skill.steps) == 2
    type_step, click_step = skill.steps
    assert type_step.params["type_text"] == "v0.6.0-rc1"
    assert type_step.params["text"] == "v0.6.0-rc1"
    assert type_step.locators.text_anchor is None
    assert click_step.locators.text_anchor == "Promote release"


def test_live_email_drafter_compound_remove_and_add_plus_declarative_body():
    drafter = LiveEmailDrafter()
    drafter.ingest_utterance(
        "Draft an email to maria underscore chen at sub dot acme dash labs dot co dot uk "
        "and cc devon at acme dot io about Q4 serving rollout.",
        speaker="Elena",
    )
    drafter.ingest_utterance(
        "Actually remove devon from the email and cc priya at acme dot io instead. "
        "All latency benchmarks are green.",
        speaker="Marcus",
    )
    st = drafter.mark_ready_for_confirmation()
    assert "maria_chen@sub.acme-labs.co.uk" in st.to
    assert "devon@acme.io" not in st.cc
    assert "priya@acme.io" in st.cc
    assert any("benchmarks are green" in b.lower() for b in st.body_bullets)


def test_predictive_prefetch_plural_key_stemming_and_wait_idle():
    def _stub_wiki(q: str) -> dict:
        return {
            "title": "Artificial neural network",
            "url": "https://en.wikipedia.org/wiki/Artificial_neural_network",
            "extract": "Computing systems inspired by biological neural networks.",
            "aliases": ["Neural networks"],
        }

    with PredictivePrefetchEngine(
        predictor=lambda *_: [{"entity": "Neural networks", "confidence": 0.9, "rationale": "Discussed directly."}],
        wiki_resolver=_stub_wiki,
    ) as eng:
        dispatched = eng.observe_utterance("We train large neural networks.", 10.0)
        assert len(dispatched) == 1
        assert eng.wait_idle(timeout_s=2.0) is True
        hit = eng.serve_instant("Neural network", 20.0)
        assert hit is not None
        assert hit.cached_title == "Artificial neural network"


def test_excalidraw_bridge_shifts_bound_text_when_human_moves_card():
    captured_js: list[str] = []

    class _FakeCDP:
        def eval_js(self, expr: str, timeout: float = 12.0):
            captured_js.append(expr)
            return {"ok": True, "total_elements": 4, "user_added_preserved": 0, "user_moved_pinned": 1, "recorded_pos": {}}

    bridge = ExcalidrawLiveBridge(cdp_port=19999)
    bridge.cdp = _FakeCDP()  # type: ignore[assignment]
    bridge.upsert_slide(
        SlideSpec(
            slide_id="s1",
            slide_num=1,
            title="Test",
            nodes=[SlideNode("n1", "Card A")],
        ),
        focus=False,
        animate=False,
    )
    assert captured_js
    assert "movedDeltas" in captured_js[-1]
    assert "el.containerId" in captured_js[-1]


def test_slides_agent_wires_initial_speaker_continuity():
    src = Path(slides_agent.__file__).read_text(encoding="utf-8")
    assert "def _carry_speaker" in src
    assert "initial_speaker=" in src


def test_fetch_wikipedia_grounding_uses_policy_ua_and_single_hop_rest_summary():
    seen_urls: list[str] = []
    seen_uas: list[str] = []

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=8):
        seen_urls.append(req.full_url)
        seen_uas.append(req.get_header("User-agent") or "")
        return _FakeResp({
            "type": "standard",
            "title": "David Bohm",
            "description": "Theoretical physicist",
            "extract": "David Joseph Bohm was an American-Brazilian theoretical physicist.",
            "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/David_Bohm"}},
        })

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        res = llm_client.fetch_wikipedia_grounding("David Bohm")

    assert res is not None
    assert res["title"] == "David Bohm"
    assert len(seen_urls) == 1
    assert "/api/rest_v1/page/summary/" in seen_urls[0]
    assert "https://github.com/SEBK4C/omarchy-pilot" in seen_uas[0]


def test_ax_extractor_isolates_refs_across_tabs_with_overlapping_backend_ids():
    class _TabSession:
        def __init__(self, target_id: str, title: str, btn_name: str) -> None:
            self.target_id = target_id
            self.ax_enabled = False
            self._title = title
            self._btn = btn_name

        def call_many(self, calls, timeout=None, *, raise_errors=True):
            out = []
            for method, _params in calls:
                if method == "Accessibility.enable":
                    out.append({})
                elif method == "Runtime.evaluate":
                    out.append({"result": {"value": 10}})
                elif method == "Accessibility.getFullAXTree":
                    out.append({
                        "nodes": [
                            {"nodeId": "1", "role": {"value": "RootWebArea"}, "name": {"value": self._title}, "childIds": ["2"]},
                            {
                                "nodeId": "2",
                                "role": {"value": "button"},
                                "name": {"value": self._btn},
                                "backendDOMNodeId": 101,  # IDENTICAL backendDOMNodeId in both tabs!
                                "properties": [{"name": "focusable", "value": {"value": True}}],
                            },
                        ]
                    })
                elif method == "Page.getLayoutMetrics":
                    out.append({"cssVisualViewport": {"clientWidth": 1280, "clientHeight": 860}})
                elif method == "Page.getFrameTree":
                    out.append({"frameTree": {"frame": {"id": "main"}, "childFrames": []}})
                elif method == "DOMSnapshot.captureSnapshot":
                    out.append({
                        "strings": [],
                        "documents": [{
                            "nodes": {"backendNodeId": [101]},
                            "layout": {"nodeIndex": [0], "bounds": [[20.0, 40.0, 120.0, 32.0]]},
                        }],
                    })
                else:
                    out.append({})
            return out

    extractor = CDPAXExtractor()
    portal_sess = _TabSession("tab-portal", "Portal", "Launch SSO")
    popup_sess = _TabSession("tab-popup", "Consent", "Grant Access")

    s_portal = extractor.extract(portal_sess)
    s_popup = extractor.extract(popup_sess)
    s_portal_again = extractor.extract(portal_sess)

    assert s_portal.meta["target_id"] == "tab-portal"
    assert s_popup.meta["target_id"] == "tab-popup"
    assert set(s_portal.by_ref).isdisjoint(set(s_popup.by_ref))
    assert list(s_portal.by_ref) == list(s_portal_again.by_ref)
    diff = s_portal.diff(s_popup)
    assert diff["target_changed"] is True
    assert diff["changed"] == []


def test_cdp_session_wait_ready_survives_blank_and_transient_redirect_errors():
    class _RedirectSess:
        target_id = "tab-redir"
        ws_url = "ws://127.0.0.1:9222/devtools/page/tab-redir"

        def __init__(self) -> None:
            self.step = 0

        def eval_js(self, expr: str, *, timeout=None, await_promise=True):
            self.step += 1
            if self.step == 1:
                return ["about:blank", "complete", ""]
            if self.step == 2:
                raise CDPError("Runtime.evaluate", {"message": "Execution context was destroyed."})
            if self.step == 3:
                return ["http://127.0.0.1/hop2", "loading", ""]
            if self.step == 4:
                return ["http://127.0.0.1/hop2", "complete", "Redirecting"]
            return ["http://127.0.0.1/final", "complete", "Consent"]

    ready = CDPSession.wait_ready(_RedirectSess(), timeout_s=2.0, settle_ms=35.0, poll_s=0.01)  # type: ignore[arg-type]
    assert ready["ok"] is True
    assert ready["url"] == "http://127.0.0.1/final"
    assert ready["title"] == "Consent"


def test_cdp_tab_manager_handoff_and_sync_popup_self_close():
    class _ConnectionClosed(Exception):
        pass

    class _FakeTabSess:
        def __init__(self, tid: str, on_click) -> None:
            self.target_id = tid
            self.ax_enabled = False
            self.closed = False
            self.activated = 0
            self._on_click = on_click

        def activate(self) -> None:
            self.activated += 1

        def wait_ready(self, **kwargs):
            return {"ok": True, "url": f"http://127.0.0.1/{self.target_id}", "title": self.target_id, "target_id": self.target_id, "latency_ms": 1.0}

        def close(self) -> None:
            self.closed = True

        def call_many(self, calls, timeout=None, *, raise_errors=True):
            out = []
            for method, _params in calls:
                if method == "Accessibility.enable":
                    out.append({})
                elif method == "Runtime.evaluate":
                    out.append({"result": {"value": 5}})
                elif method == "Accessibility.getFullAXTree":
                    out.append({
                        "nodes": [
                            {"nodeId": "1", "role": {"value": "RootWebArea"}, "name": {"value": self.target_id}, "childIds": ["2"]},
                            {
                                "nodeId": "2",
                                "role": {"value": "button"},
                                "name": {"value": "Action"},
                                "backendDOMNodeId": 50,
                                "properties": [{"name": "focusable", "value": {"value": True}}],
                            },
                        ]
                    })
                elif method == "Page.getLayoutMetrics":
                    out.append({"cssVisualViewport": {"clientWidth": 1000, "clientHeight": 800}})
                elif method == "Page.getFrameTree":
                    out.append({"frameTree": {"frame": {"id": "main"}, "childFrames": []}})
                elif method == "DOMSnapshot.captureSnapshot":
                    out.append({
                        "strings": [],
                        "documents": [{
                            "nodes": {"backendNodeId": [50]},
                            "layout": {"nodeIndex": [0], "bounds": [[10.0, 10.0, 100.0, 30.0]]},
                        }],
                    })
                elif method == "DOM.getBoxModel":
                    out.append({"model": {"content": [10, 10, 110, 10, 110, 40, 10, 40]}})
                elif method == "Input.dispatchMouseEvent":
                    if _params and _params.get("type") == "mouseReleased":
                        self._on_click(self.target_id)
                    out.append({})
                else:
                    out.append({})
            return out

    tab_a = CDPTabInfo("tab-a", "http://127.0.0.1/portal", "Portal", "ws://127.0.0.1:9222/devtools/page/tab-a")
    tab_b = CDPTabInfo("tab-b", "http://127.0.0.1/popup", "Popup", "ws://127.0.0.1:9222/devtools/page/tab-b", opener_id="tab-a")
    open_tabs: list[CDPTabInfo] = [tab_a]
    created_sessions: dict[str, _FakeTabSess] = {}

    def _on_click(tid: str) -> None:
        if tid == "tab-a":
            if tab_b not in open_tabs:
                open_tabs.append(tab_b)
        elif tid == "tab-b":
            open_tabs[:] = [t for t in open_tabs if t.target_id != "tab-b"]
            raise _ConnectionClosed("target closed synchronously by window.close()")

    def _open(info: CDPTabInfo) -> _FakeTabSess:
        s = _FakeTabSess(info.target_id, _on_click)
        created_sessions[info.target_id] = s
        return s

    with CDPTabManager(
        9222,
        tab_lister=lambda: list(open_tabs),
        session_factory=_open,
        tab_activator=lambda tid: True,
        tab_closer=lambda tid: True,
    ) as mgr:
        mgr.attach("tab-a")
        snap_a = mgr.snapshot("tab-a")
        res1 = mgr.click_and_handoff(snap_a.nodes[0].ref, snap_a, expect_new_tab=True, wait_new_tab_s=0.5)
        assert res1["ok"] is True
        assert res1["opened_tab"]["target_id"] == "tab-b"
        assert mgr.active_target_id == "tab-b"

        snap_b = mgr.snapshot("tab-b")
        assert set(snap_a.by_ref).isdisjoint(set(snap_b.by_ref))
        res2 = mgr.click_and_handoff(snap_b.nodes[0].ref, snap_b, expect_new_tab=False, wait_new_tab_s=0.1)
        assert res2["ok"] is True
        assert res2["tab_closed"] is True
        assert res2["returned_to_opener"] is True
        assert mgr.active_target_id == "tab-a"
        assert created_sessions["tab-b"].closed is True


def test_ax_extractor_retries_transient_navigation_error():
    class _FlakyNavSess:
        target_id = "tab-nav"
        ax_enabled = True

        def __init__(self) -> None:
            self.attempts = 0

        def call_many(self, calls, timeout=None, *, raise_errors=True):
            out = []
            for method, _params in calls:
                if method == "Runtime.evaluate":
                    out.append({"result": {"value": 5}})
                elif method == "Accessibility.getFullAXTree":
                    self.attempts += 1
                    if self.attempts == 1:
                        out.append(CDPError(method, {"message": "Execution context was destroyed."}))
                    else:
                        out.append({
                            "nodes": [
                                {"nodeId": "1", "role": {"value": "RootWebArea"}, "name": {"value": "Settled"}, "childIds": ["2"]},
                                {"nodeId": "2", "role": {"value": "button"}, "name": {"value": "Continue"}, "backendDOMNodeId": 7},
                            ]
                        })
                elif method == "Page.getLayoutMetrics":
                    out.append({"cssVisualViewport": {"clientWidth": 1000, "clientHeight": 800}})
                elif method == "Page.getFrameTree":
                    out.append({"frameTree": {"frame": {"id": "main"}, "childFrames": []}})
                elif method == "DOMSnapshot.captureSnapshot":
                    out.append({
                        "strings": [],
                        "documents": [{
                            "nodes": {"backendNodeId": [7]},
                            "layout": {"nodeIndex": [0], "bounds": [[5.0, 5.0, 80.0, 28.0]]},
                        }],
                    })
                else:
                    out.append({})
            return out

    sess = _FlakyNavSess()
    snap = CDPAXExtractor().extract(sess)
    assert sess.attempts == 2
    assert snap.find(role="button", name_contains="Continue")


def test_hard_bench_offline_tasks_pass(tmp_path: Path):
    """Run all offline Chromium + engine tasks from hard_bench cleanly."""
    payload = hard_bench.run_hard_suite(
        live=False,
        task_filter={
            "hard_ax_shadow_iframe_checkout",
            "hard_virtual_grid_scroll_agg",
            "hard_skill_compiler_drift_heal",
            "hard_obstruction_4stage_maze",
            "hard_spoken_email_adversarial",
            "hard_diarizer_dwarkesh_eval",
            "hard_nested_shadow_iframe_chaos",
            "hard_multitab_popup_redirect_handoff",
        },
        db_path=tmp_path / "hard.db",
        json_path=tmp_path / "latest.json",
    )
    assert payload["passed_tasks"] == payload["total_tasks"] == 8
    assert (tmp_path / "latest.json").is_file()
