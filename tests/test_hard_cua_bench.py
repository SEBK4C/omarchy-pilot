"""Regression tests for bugs exposed by the Hard Real-Agent CUA Benchmark Suite."""
from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from bench.cua_suite import hard_bench
from bench.live_stage import llm_client, slides_agent
from omarchy_pilot.ax_tree import CDPAXExtractor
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
        },
        db_path=tmp_path / "hard.db",
        json_path=tmp_path / "latest.json",
    )
    assert payload["passed_tasks"] == payload["total_tasks"] == 7
    assert (tmp_path / "latest.json").is_file()
