"""
Offline unit tests for live UX telemetry, secret sanitization, interactive replay gallery,
MCP status / DesktopLocked handling, and non-blocking Wiki-Surf HUD instrumentation.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import pathlib
import queue
import re
import tempfile
import threading
import time
from typing import Any

from PIL import Image

from bench.wiki_surf.runner import HarnessProfile, run_episode
from bench.wiki_surf.wiki_client import WikiLink, WikiPage
from omarchy_pilot import mcp_server
from omarchy_pilot.controller import (
    DesktopLocked,
    OmarchyPilot,
    _sanitize_hud_text,
    build_t3_gallery_html,
    detect_banner_in_text,
)
from omarchy_pilot.decisions import BoxResult, NoulResult
from omarchy_pilot.local_redact import LocalPreRedactResult
from omarchy_pilot.security import CredentialAudit, CredentialGuard


class _FakeRemote:
    def __init__(self, *, hud_delay_s: float = 0.0, locked: bool = False):
        self.home = "/tmp"
        self.monitor = {"width": 1920, "height": 1200, "scale": 1.0}
        self.hud_delay_s = hud_delay_s
        self.locked = locked
        self.calls: list[dict[str, Any]] = []
        self.states: list[dict[str, Any]] = []
        self.img = Image.new("RGB", (1200, 800), (245, 245, 245))
        self.window_title = "United Nations - Wikipedia - Chromium"

    def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(payload)
        op = payload.get("op")
        if op == "hud_state":
            if self.hud_delay_s > 0:
                time.sleep(self.hud_delay_s)
            self.states.append(json.loads(json.dumps(payload["state"])))
            return {"ok": True, "state_path": "/tmp/state.json"}
        if op == "info":
            if self.locked:
                raise DesktopLocked("Session is locked.")
            return {
                "ok": True,
                "paused": False,
                "locked": False,
                "active": "0x1",
                "clients": [
                    {
                        "address": "0x1",
                        "class": "chromium",
                        "title": self.window_title,
                        "at": [10, 40],
                        "size": [1200, 800],
                        "workspace": 1,
                    }
                ],
            }
        if op == "capture_scoped":
            if self.locked:
                raise DesktopLocked("Session is locked.")
            return {"ok": False}  # trigger standard screenshot path using self.screenshot
        if op == "wait_title":
            return {"ok": True, "changed": True, "title": self.window_title, "polls": 1}
        if op == "act":
            return {"ok": True, "done": len(payload.get("steps", [])), "ms": 20.0}
        return {"ok": True, "status": 200, "ms": 4.0}

    def screenshot(self, region=None, fmt="png", quality=85, scale=1.0):
        self.calls.append({"op": "screenshot", "region": region, "format": fmt})
        return self.img, 18.0

    def close(self):
        pass


class _FakeBackend:
    name = "fake-decision"

    def locate_box(self, img, target_desc, cutoff=0.55):
        return BoxResult(True, 0.2, 0.3, 0.3, 0.35, 0.94, "typesafe/jev-1.14", 120.0, 0.0001, {})

    def check_noul(self, img, instructions, true_desc, false_desc, cutoff=0.7):
        return NoulResult(0.01, 0.99, "no", "liquid/d1.3-ultra", 30.0, 0.00005, {})


class _NoopRedactor:
    def scrub_before_upload(self, img, **kw):
        return img, LocalPreRedactResult(False, "noop", 1.5, ocr_mode="cached", ocr_rows=0)


def _make_pilot(
    tmp_dir: str,
    *,
    async_audit: bool = False,
    hud_delay_s: float = 0.0,
    locked: bool = False,
) -> OmarchyPilot:
    pilot = object.__new__(OmarchyPilot)
    pilot.host = "fake"
    pilot.backend_name = "fake"
    pilot.planner_key = "none"
    pilot.capture_format = "jpeg"
    pilot.capture_quality = 80
    pilot.capture_scale = 1.0
    pilot.async_audit = async_audit
    pilot.show_hud = True
    pilot.api_key = ""
    pilot.backend = _FakeBackend()
    pilot.remote = _FakeRemote(hud_delay_s=hud_delay_s, locked=locked)
    pilot.run_id = "test-ux"
    pilot.out_dir = pathlib.Path(tmp_dir)
    pilot.send_vlogs = False
    pilot.park_cursor = False
    pilot.pause_wait_s = 2.0
    pilot.agent_id = "ux1"
    pilot.agent_name = "TestPilot"
    pilot.agent_color = "#7dcfff"
    pilot.agent_scope = ""
    pilot.frames = []
    pilot.live_overlays = []
    pilot.live_spotlight = False
    pilot.live_expires_at_ms = 0
    pilot.last_ripple = None
    pilot.hud_headline = "Test HUD"
    pilot.hud_topic = ""
    pilot.hud_summary = ""
    pilot.total_cost_usd = 0.0
    pilot.credential_alerts = 0
    pilot.pre_redacted_count = 0
    pilot._hud_lock = threading.Lock()
    pilot._hud_activity = None
    pilot._hud_toast = None
    pilot._hud_push_pending = False
    pilot._action_depth = 0
    pilot._guard_pool = ThreadPoolExecutor(max_workers=2)
    pilot.guard = CredentialGuard(pilot.backend)
    pilot.local_redactor = _NoopRedactor()
    if async_audit:
        pilot._audit_queue = queue.Queue()
        pilot._audit_thread = threading.Thread(target=pilot._audit_worker, daemon=True)
        pilot._audit_thread.start()
    else:
        pilot._audit_queue = None
        pilot._audit_thread = None
    return pilot


def test_set_activity_and_clear_activity_schema_sticky_and_ttl():
    with tempfile.TemporaryDirectory() as td:
        p = _make_pilot(td, async_audit=False)
        try:
            s1 = p.set_activity(
                phase="locating",
                detail="Finding search bar",
                goal="Goal Alpha",
                step_index=1,
                step_total=3,
                scope="chromium",
                scope_rect={"x": 10, "y": 40, "w": 1200, "h": 800},
                breadcrumbs=["Home"],
                steps=[{"id": "s1", "label": "Find search", "status": "active"}],
            )
            assert s1["active"] is True
            assert s1["busy"] is True
            assert s1["phase"] == "locating"
            assert s1["phase_label"] == "Locating target"
            assert 25000 <= (s1["expires_at_ms"] - s1["updated_ms"]) <= 31000
            started_first = s1["started_ms"]

            # Sticky fields merge when omitted under the same goal
            s2 = p.set_activity(phase="done", detail="Completed step 1")
            assert s2["busy"] is False
            assert s2["phase_label"] == "Done"
            assert s2["goal"] == "Goal Alpha"
            assert s2["started_ms"] == started_first
            assert s2["scope"] == "chromium"
            assert s2["scope_rect"] == {"x": 10, "y": 40, "w": 1200, "h": 800}
            assert s2["breadcrumbs"] == ["Home"]
            assert s2["progress"] == 1.0
            assert 9000 <= (s2["expires_at_ms"] - s2["updated_ms"]) <= 11000

            # New goal resets sticky breadcrumbs/steps/scope_rect
            s3 = p.set_activity(phase="capturing", detail="Fresh run", goal="Goal Beta")
            assert s3["goal"] == "Goal Beta"
            assert s3["breadcrumbs"] == []
            assert s3["steps"] == []
            assert "scope_rect" not in s3

            # Clear resets activity & toast
            p.emit_action_toast("Notice", "Active toast")
            assert "toast" in p.remote.states[-1]
            p.clear_activity(now=True)
            last = p.remote.states[-1]
            assert last["activity"]["active"] is False
            assert last["activity"]["busy"] is False
            assert last["activity"]["phase"] == "idle"
            assert "toast" not in last
        finally:
            p.close()


def test_toast_expiry_and_preservation_across_hud_updates():
    with tempfile.TemporaryDirectory() as td:
        p = _make_pilot(td, async_audit=False)
        try:
            p.set_activity(phase="waiting", detail="Waiting for UI")
            p.emit_action_toast("Click", "Target button", ttl_ms=5000)
            assert "toast" in p.remote.states[-1]

            # record_frame preserves both activity and active toast
            audit = CredentialAudit(False, False, 0.01, 0.99, "clean", check_model="fake")
            p.record_frame(
                step_id="f1",
                title="Frame 1",
                summary="Summary",
                safe_img=p.remote.img,
                audit=audit,
            )
            st_after_frame = p.remote.states[-1]
            assert st_after_frame["activity"]["phase"] == "waiting"
            assert st_after_frame["toast"]["title"] == "Click"

            # Force toast expiration and verify next HUD push omits it
            with p._hud_lock:
                assert p._hud_toast is not None
                p._hud_toast["expires_at_ms"] = int(time.time() * 1000) - 500
            p.set_live_overlays([], headline="Cleared overlays")
            st_expired = p.remote.states[-1]
            assert st_expired["activity"]["phase"] == "waiting"
            assert "toast" not in st_expired
        finally:
            p.close()


def test_secret_sanitization_never_leaks_to_hud_state():
    assert _sanitize_hud_text("raw-secret", secret=True) == "••••••"

    samples = [
        "Using key " + "sk-" + "ant-api03-SUPERSECRET1234567890abcdef",
        "OPENROUTER_API_KEY=" + "sk-" + "or-v1-syntheticsecret9876543210",
        "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.secret",
        "Passing token my_secret_tok_987654",
        "Vault ref " + "op://" + "EXAMPLE_VAULT_ID/AGENT-API/password",
        "line1\nline2   with   newlines",
    ]
    for s in samples:
        san = _sanitize_hud_text(s, max_len=64)
        assert "\n" not in san
        assert len(san) <= 64
        for leak in ("SUPERSECRET1234567890", "syntheticsecret9876543210", "eyJhbGciOi", "my_secret_tok_987654", "AGENT-API"):
            assert leak not in san

    with tempfile.TemporaryDirectory() as td:
        p = _make_pilot(td, async_audit=False)
        try:
            t1 = p.emit_action_toast("Secret input", "raw_password_123", secret=True)
            assert t1["detail"] == "••••••"
            assert "raw_password_123" not in json.dumps(p.remote.states[-1])

            p.emit_action_toast("API Key", "sk-" + "ant-api03-LEAKED999999999999")
            assert "LEAKED999999999999" not in json.dumps(p.remote.states[-1])

            # _locate_and_click_once MUST NEVER emit raw type_text into state.json
            p._locate_and_click_once(
                "password field",
                t0=time.perf_counter(),
                paused_s=0.0,
                step_id="pw_step",
                title="Enter Password",
                note="",
                double=False,
                type_text="unlabeled-user-password-9876",
                submit=True,
                box_cutoff=0.5,
                annotate=False,
                ttl_seconds=0.0,
                window_scope="chromium",
                workspace=None,
                record_audit_frame=False,
            )
            dumped = json.dumps(p.remote.states)
            assert "unlabeled-user-password-9876" not in dumped
            assert "Typed 28 chars + Enter" in dumped

            p._locate_and_click_once(
                "api field",
                t0=time.perf_counter(),
                paused_s=0.0,
                step_id="key_step",
                title="Enter API Key",
                note="",
                double=False,
                type_text="sk-" + "ant-api03-NEVERLEAKTHIS12345",
                submit=False,
                box_cutoff=0.5,
                annotate=False,
                ttl_seconds=0.0,
                window_scope="chromium",
                workspace=None,
                record_audit_frame=False,
            )
            dumped2 = json.dumps(p.remote.states, ensure_ascii=False)
            assert "NEVERLEAKTHIS12345" not in dumped2
            assert "Typed secret (••••••)" in dumped2
        finally:
            p.close()


def test_async_hud_queue_is_nonblocking_and_coalesces():
    with tempfile.TemporaryDirectory() as td:
        p = _make_pilot(td, async_audit=True, hud_delay_s=0.08)
        try:
            t0 = time.perf_counter()
            for i in range(6):
                p.set_activity(phase="locating", detail=f"Step {i}", goal="Fast Sprint", now=False)
            p.emit_action_toast("Key", "Ctrl+F", kind="key", now=False)
            p.emit_click_ripple(200, 300, label="Click", meta={"confidence": 0.91}, now=False)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert elapsed_ms < 25.0, f"Async HUD enqueue blocked caller for {elapsed_ms:.1f}ms"

            p.flush_audit(timeout_s=5.0)
            assert len(p.remote.states) >= 1
            assert len(p.remote.states) < 8  # rapid updates coalesced
            final_state = p.remote.states[-1]
            assert final_state["activity"]["detail"] == "Step 5"
            assert final_state["toast"]["detail"] == "Ctrl+F"
            assert final_state["ripple"]["meta"]["confidence"] == 0.91
        finally:
            p.close()


def test_emit_click_ripple_includes_sanitized_meta():
    with tempfile.TemporaryDirectory() as td:
        p = _make_pilot(td, async_audit=False)
        try:
            p.emit_click_ripple(
                450,
                320,
                label="Submit",
                color="#7dcfff",
                meta={
                    "confidence": 0.97,
                    "latency_ms": 142.3,
                    "double": False,
                    "submit": True,
                    "note": "Bearer secret_bearer_token_abcdef",
                },
            )
            rip = p.remote.states[-1]["ripple"]
            assert rip["x"] == 450 and rip["y"] == 320
            assert rip["meta"]["confidence"] == 0.97
            assert rip["meta"]["submit"] is True
            assert "secret_bearer_token_abcdef" not in rip["meta"]["note"]
            assert "[redacted secret]" in rip["meta"]["note"]
        finally:
            p.close()


def test_autonomous_run_updates_checklist_and_done_summary():
    with tempfile.TemporaryDirectory() as td:
        p = _make_pilot(td, async_audit=True)
        try:
            out = p.autonomous_run(
                [
                    {"id": "s1", "action": "click", "target": "search box", "title": "Click search"},
                    {"id": "s2", "action": "key", "key": "Return", "wait_s": 0.04},
                    {"id": "s3", "action": "scroll", "delta": -5},
                ],
                goal="Navigate UX Flow",
                settle_s=0.04,
                window_scope="chromium",
            )
            assert out["ok"] is True
            assert out["completed_steps"] == 3
            p.flush_audit(timeout_s=5.0)

            final_act = p.remote.states[-1]["activity"]
            assert final_act["goal"] == "Navigate UX Flow"
            assert final_act["phase"] == "done"
            assert final_act["busy"] is False
            assert final_act["step_index"] == 3
            assert final_act["step_total"] == 3
            assert final_act["progress"] == 1.0
            assert [s["status"] for s in final_act["steps"]] == ["done", "done", "done"]
            assert any(st.get("toast", {}).get("kind") == "key" for st in p.remote.states)
            assert any(st.get("toast", {}).get("kind") == "scroll" for st in p.remote.states)
        finally:
            p.close()


def test_build_t3_gallery_html_preserves_ids_and_constraints():
    frames = [
        {
            "step_num": 1,
            "id": "s1",
            "title": "Click Search",
            "summary": "Clicked search box",
            "timestamp": "12:00:00 UTC",
            "local_path": "/tmp/001.png",
            "credential_audit": {"flagged": False, "rotation_required": False, "p_yes": 0.01, "reason": "clean"},
            "latency_ms": 210.0,
            "models": "jev-latest + d1.3-ultra",
            "victorialogs": {"sent": True},
            "extra": {
                "phase": "clicking",
                "action": "click",
                "confidence": 0.95,
                "goal": "Find Wayland",
                "breadcrumbs": ["Main Page", "Wayland"],
            },
        },
        # Plain screenshot missing optional metadata should degrade gracefully
        {
            "step_num": 2,
            "id": "s2",
            "title": "Plain Frame",
            "summary": "No extra metadata",
            "local_path": "/tmp/002.png",
        },
    ]
    doc = build_t3_gallery_html(frames, title="UX Gallery Test")
    for dom_id in ("prevBtn", "nextBtn", "latestBtn", "mainImg", "thumbs", "counter", "playBtn", "speedToggle", "progressBar", "progressFill", "metaStrip"):
        assert f'id="{dom_id}"' in doc, f"Missing DOM id {dom_id}"
    for spd in ("0.5x", "1x", "2x", "4x"):
        assert spd in doc
    assert ":root" in doc
    assert re.search(r"\b\d+(?:\.\d+)?[dsl]?vh\b", doc) is None, "Must not use vh units"
    body_css = re.search(r"body\s*\{([^}]*)\}", doc)
    assert body_css is not None
    assert "border" not in body_css.group(1) and "background" not in body_css.group(1)
    assert "Space" in doc and "ArrowLeft" in doc and "ArrowRight" in doc and "Home" in doc and "End" in doc


def test_mcp_server_desktop_locked_and_set_status_and_goal():
    tool_names = {t["name"] for t in mcp_server.TOOLS}
    assert "omarchy_set_status" in tool_names
    auto_tool = next(t for t in mcp_server.TOOLS if t["name"] == "omarchy_autonomous_run")
    assert "goal" in auto_tool["inputSchema"]["properties"]

    with tempfile.TemporaryDirectory() as td:
        p = _make_pilot(td, async_audit=False)
        try:
            get_pilot = lambda _host: p
            names: dict[str, str] = {}

            # 1. omarchy_set_status set -> toast -> clear
            r_set = mcp_server._handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "omarchy_set_status",
                        "arguments": {
                            "action": "set",
                            "phase": "locating",
                            "detail": "Finding target",
                            "goal": "MCP Demo",
                            "step_index": 1,
                            "step_total": 2,
                            "breadcrumbs": ["Start"],
                        },
                    },
                },
                get_pilot=get_pilot,
                default_host="local",
                agent_names=names,
            )
            assert r_set is not None and "isError" not in r_set["result"]
            set_body = json.loads(r_set["result"]["content"][0]["text"])
            assert set_body["ok"] is True
            assert set_body["activity"]["goal"] == "MCP Demo"

            r_toast = mcp_server._handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "omarchy_set_status",
                        "arguments": {"action": "toast", "title": "Secret", "detail": "hunter2", "secret": True},
                    },
                },
                get_pilot=get_pilot,
                default_host="local",
                agent_names=names,
            )
            toast_body = json.loads(r_toast["result"]["content"][0]["text"])
            assert toast_body["toast"]["detail"] == "••••••"

            r_clr = mcp_server._handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "omarchy_set_status", "arguments": {"action": "clear"}},
                },
                get_pilot=get_pilot,
                default_host="local",
                agent_names=names,
            )
            assert json.loads(r_clr["result"]["content"][0]["text"])["action"] == "clear"
            assert p.remote.states[-1]["activity"]["active"] is False

            # 2. omarchy_autonomous_run passes goal
            r_auto = mcp_server._handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "omarchy_autonomous_run",
                        "arguments": {"goal": "MCP Sprint Goal", "steps": [{"action": "key", "key": "Return"}], "settle_s": 0.0},
                    },
                },
                get_pilot=get_pilot,
                default_host="local",
                agent_names=names,
            )
            auto_body = json.loads(r_auto["result"]["content"][0]["text"])
            assert auto_body["ok"] is True
            assert p.remote.states[-1]["activity"]["goal"] == "MCP Sprint Goal"

            # 3. DesktopLocked produces clean structured non-crashing response
            p.remote.locked = True
            r_locked = mcp_server._handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "omarchy_screenshot_audit", "arguments": {}},
                },
                get_pilot=get_pilot,
                default_host="local",
                agent_names=names,
            )
            assert "isError" not in r_locked["result"]
            locked_body = json.loads(r_locked["result"]["content"][0]["text"])
            assert locked_body["ok"] is False
            assert locked_body["desktop_locked"] is True
        finally:
            p.close()


def test_wiki_surf_ux_instrumentation_zero_llm_and_nonblocking(monkeypatch):
    import bench.wiki_surf.runner as ws_runner

    class _FakeWiki:
        def __init__(self):
            self._cache: dict[str, WikiPage] = {}

        @staticmethod
        def page_url(title: str) -> str:
            return f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"

        @staticmethod
        def normalize_title(raw: str) -> str:
            return raw.replace(" - Wikipedia - Chromium", "").strip()

        def fetch_page(self, title: str, use_cache: bool = True) -> WikiPage:
            pages = {
                "united nations": WikiPage(
                    title="United Nations",
                    extract="UN page",
                    links=[WikiLink(anchor="Mexico", target="Mexico", zone="body_upper", dom_index=1)],
                    fetch_ms=2.0,
                    from_cache=True,
                ),
                "mexico": WikiPage(
                    title="Mexico",
                    extract="Dead end page",
                    links=[WikiLink(anchor="Cocoa bean", target="Cocoa bean", zone="lead_visible", dom_index=1)],
                    fetch_ms=2.0,
                    from_cache=True,
                ),
            }
            p_obj = pages[title.lower()]
            self._cache[title.lower()] = p_obj
            return p_obj

    with tempfile.TemporaryDirectory() as td:
        p = _make_pilot(td, async_audit=True)
        try:
            # 1st hop on Mexico -> pretend it triggers backtrack, then back on United Nations -> click Mexico?
            # Even cleaner: start on "United Nations", step 1 backtracks? Wait: can't backtrack at depth 1.
            # So hop 1: click Mexico (using body_upper -> Ctrl+F toast!); hop 2 on Mexico -> backtrack to United Nations (Alt+Left toast!),
            # then hop 3 on United Nations -> arrive directly by setting title!
            title_seq = iter([
                "United Nations - Wikipedia - Chromium",  # navigate_to_start_page check
                "United Nations - Wikipedia - Chromium",  # hop 1 cur_title
                "Cocoa bean - Wikipedia - Chromium",      # wait_after_click / final
            ])
            # Let's drive cleanly through both Ctrl+F (body_upper) and Alt+Left (_backtrack_browser)
            monkeypatch.setattr(ws_runner, "FastWikiClient", _FakeWiki)
            monkeypatch.setattr(ws_runner.time, "sleep", lambda _s: None)

            call_idx = {"dec": 0, "nav": 0}

            def fake_decide_hop(**kw):
                call_idx["dec"] += 1
                if kw["page_title"] == "United Nations":
                    return {
                        "action": "click_link",
                        "reason": "pick Mexico",
                        "deterministic": False,
                        "p_arrived": 0.01,
                        "progress_score": 1.5,
                        "pick_choice": "L00",
                        "pick_conf": 0.88,
                        "p_other": 0.05,
                        "latency_ms": 15.0,
                        "usage": {"total_input_tokens": 100, "total_output_tokens": 0},
                        "chosen": {"anchor": "Mexico", "target": "Mexico", "zone": "body_upper"},
                        "ranked": [],
                    }
                return {
                    "action": "backtrack",
                    "reason": "dead end",
                    "deterministic": False,
                    "p_arrived": 0.01,
                    "progress_score": 0.5,
                    "pick_choice": "other",
                    "pick_conf": 0.2,
                    "p_other": 0.8,
                    "latency_ms": 12.0,
                    "usage": {"total_input_tokens": 90, "total_output_tokens": 0},
                    "chosen": None,
                    "ranked": [],
                }

            monkeypatch.setattr(ws_runner, "decide_hop", fake_decide_hop)

            # Track title transitions:
            # 0: navigate_to_start_page -> United Nations
            # 1: hop 1 -> United Nations (picks Mexico in body_upper -> Ctrl+F jump toast!)
            # 2: hop 2 -> Mexico (backtracks via Alt+Left -> backtrack toast!)
            # 3: hop 3 / final check -> Cocoa bean (arrived!)
            titles = [
                "United Nations - Wikipedia - Chromium",
                "United Nations - Wikipedia - Chromium",
                "Mexico - Wikipedia - Chromium",
                "Cocoa bean - Wikipedia - Chromium",
            ]
            t_ptr = {"i": 0}

            def fake_get_title(pilot):
                t = titles[min(t_ptr["i"], len(titles) - 1)]
                t_ptr["i"] += 1
                return t, _FakeWiki.normalize_title(t)

            monkeypatch.setattr(ws_runner, "get_chromium_title", fake_get_title)
            monkeypatch.setattr(ws_runner, "_wait_after_click", lambda pilot, raw, prof: (pilot.flush_audit(timeout_s=2.0) or True, "Mexico - Wikipedia - Chromium", "Mexico", 12.0))
            orig_bt = ws_runner._backtrack_browser

            def fake_bt(pilot, raw_before, profile):
                # Run real _backtrack_browser toast + act, flush async HUD so test observes toast, and return Cocoa bean
                res = orig_bt(pilot, raw_before, profile)
                pilot.flush_audit(timeout_s=2.0)
                res["after_title"] = "Cocoa bean"
                return res

            monkeypatch.setattr(ws_runner, "_backtrack_browser", fake_bt)

            prof = HarnessProfile(
                name="test_async_ux",
                async_audit=True,
                emit_ripple=True,
                record_audit_frames=False,
                snap_blue_link=False,
                require_blue_pixels=False,
                use_find_jump=True,
                use_ocr_visibility_filter=False,
                speculative_prefetch=False,
                paint_settle_ms=0.0,
            )
            ep = run_episode(
                pilot=p,
                wiki=_FakeWiki(),
                gemini_key="unused",
                start_page="United Nations",
                target_topic="Cocoa bean",
                profile=prof,
                max_hops=4,
                verbose=False,
            )
            assert ep["total_output_tokens"] == 0
            assert ep["arrived"] is True
            assert ep["find_jumps"] >= 1
            assert ep["backtracks"] == 1

            toast_titles = [st["toast"]["title"] for st in p.remote.states if "toast" in st]
            assert "Find on page" in toast_titles
            assert "Alt+Left backtrack" in toast_titles
            assert "Arrived" in toast_titles

            final_act = p.remote.states[-1]["activity"]
            assert final_act["goal"] == "United Nations -> Cocoa bean"
            assert final_act["metrics"]["output_tokens"] == 0
            assert "United Nations" in final_act["breadcrumbs"]
            assert "Mexico" in final_act["breadcrumbs"]
        finally:
            p.close()


def test_live_ux_showcase_offline_and_desktop_locked_guard(monkeypatch):
    import demos.live_ux_showcase as showcase
    import omarchy_pilot.controller as ctrl

    class _ShowcaseRemote(_FakeRemote):
        def __init__(self, locked: bool = False):
            super().__init__(locked=locked)
            self.workspaces_switched: list[int] = []

        def call(self, payload: dict[str, Any]) -> dict[str, Any]:
            if payload.get("op") == "info" and self.locked:
                return {"ok": True, "paused": False, "locked": True, "clients": []}
            if payload.get("op") == "workspace":
                self.workspaces_switched.append(int(payload["id"]))
                return {"ok": True, "workspace": payload["id"]}
            return super().call(payload)

    created: list[_ShowcaseRemote] = []

    def make_remote(host: str = "local", *, locked: bool = False):
        r = _ShowcaseRemote(locked=locked)
        created.append(r)
        return r

    monkeypatch.setattr(ctrl, "RemoteOmarchy", lambda host="local": make_remote(host, locked=False))
    monkeypatch.setattr(ctrl.LocalPreUploadRedactor, "warmup", lambda self: None)
    monkeypatch.setattr(ctrl.LocalPreUploadRedactor, "scrub_before_upload", lambda self, img, **kw: (img, LocalPreRedactResult(False, "noop", 1.0)))
    monkeypatch.setattr(showcase.time, "sleep", lambda _s: None)

    with tempfile.TemporaryDirectory() as td:
        out_dir = pathlib.Path(td) / "ux_out"
        res = showcase.run_showcase(
            host="local",
            workspace=6,
            out_dir=out_dir,
            skip_browser=True,
            offline=True,
        )
        assert res["ok"] is True
        assert res["frame_count"] == 5
        assert res["secret_masked_verified"] is True
        assert pathlib.Path(res["gallery_html"]).is_file()
        assert pathlib.Path(res["report_json"]).is_file()
        assert created[0].workspaces_switched == [6, 1]  # switched to 6, restored original workspace 1!
        gallery_text = pathlib.Path(res["gallery_html"]).read_text(encoding="utf-8")
        assert "playBtn" in gallery_text and "progressBar" in gallery_text
        assert "SYNTHETIC-SHOWCASE-SECRET" not in gallery_text

    # Locked desktop guard returns cleanly with desktop_locked=True
    monkeypatch.setattr(ctrl, "RemoteOmarchy", lambda host="local": make_remote(host, locked=True))
    with tempfile.TemporaryDirectory() as td:
        res_locked = showcase.run_showcase(
            host="local",
            workspace=6,
            out_dir=pathlib.Path(td) / "locked_out",
            skip_browser=True,
            offline=True,
        )
        assert res_locked["ok"] is False
        assert res_locked["desktop_locked"] is True


def test_stage_card_route_and_mcp_stage_actions(monkeypatch):
    with tempfile.TemporaryDirectory() as td:
        p = _make_pilot(td, async_audit=False)
        card = p.show_stage_message(
            "LIVE CHALLENGE",
            body="Start from blank desktop; reach Moon in 15s.",
            route_from="Linux",
            route_to="Moon",
            budget_s=15.0,
            badge="Challenge",
            countdown="3...",
        )
        assert card["active"] is True
        assert card["route_from"] == "Linux"
        assert card["route_to"] == "Moon"
        assert p.remote.states[-1]["stage_card"]["title"] == "LIVE CHALLENGE"

        act = p.set_activity(
            phase="clicking",
            detail="Hop 1",
            goal="Linux -> Moon",
            route={"from": "Linux", "to": "Moon", "current": "Telecommunications", "budget_s": 15.0},
            now=True,
        )
        assert act["route"]["from"] == "Linux"
        assert act["route"]["to"] == "Moon"
        assert act["route"]["current"] == "Telecommunications"

        # Sticky route across subsequent updates for the same goal
        act2 = p.set_activity(phase="waiting", detail="Waiting", now=True)
        assert act2["route"]["to"] == "Moon"

        p.clear_stage_message(now=True)
        assert "stage_card" not in p.remote.states[-1]

        # MCP stage_card / clear_stage_card dispatch
        get_pilot = lambda _host: p
        names: dict[str, str] = {}
        r1 = mcp_server._handle_request(
            {
                "jsonrpc": "2.0",
                "id": 91,
                "method": "tools/call",
                "params": {
                    "name": "omarchy_set_status",
                    "arguments": {
                        "host": "fake",
                        "action": "stage_card",
                        "title": "MCP Stage",
                        "route_from": "A",
                        "route_to": "B",
                        "budget_s": 12,
                    },
                },
            },
            get_pilot=get_pilot,
            default_host="fake",
            agent_names=names,
        )
        payload1 = json.loads(r1["result"]["content"][0]["text"])
        assert payload1["ok"] is True
        assert payload1["stage_card"]["route_to"] == "B"
        r2 = mcp_server._handle_request(
            {
                "jsonrpc": "2.0",
                "id": 92,
                "method": "tools/call",
                "params": {"name": "omarchy_set_status", "arguments": {"host": "fake", "action": "clear_stage_card"}},
            },
            get_pilot=get_pilot,
            default_host="fake",
            agent_names=names,
        )
        assert json.loads(r2["result"]["content"][0]["text"])["ok"] is True
        assert "stage_card" not in p.remote.states[-1]
        p.close()


def test_hud_self_click_shield_and_banner_auto_dismisser():
    class _ShieldTestBackend(_FakeBackend):
        def __init__(self, cy_frac: float):
            self.cy_frac = cy_frac
            self.seen_imgs: list[Image.Image] = []

        def locate_box(self, img, target_desc, cutoff=0.55):
            self.seen_imgs.append(img)
            return BoxResult(True, 0.45, self.cy_frac - 0.02, 0.55, self.cy_frac + 0.02, 0.91, "typesafe/jev-1.14", 90.0, 0.0001, {})

    with tempfile.TemporaryDirectory() as td:
        p = _make_pilot(td, async_audit=False)
        img = Image.new("RGB", (1200, 800), (250, 250, 250))

        # Idle: no mask
        untouched, m0 = p._mask_hud_overlay_for_box(img)
        assert m0 is None and untouched is img

        # Active HUD capsule: bottom-center masked out, self-click rejected
        p.set_activity(phase="locating", detail="Active capsule", now=True)
        masked, rect = p._mask_hud_overlay_for_box(img)
        assert rect is not None
        assert masked.getpixel((600, 760)) == (20, 24, 34)
        p.backend = _ShieldTestBackend(0.95)
        captured = p.capture_for_pipeline("s1", use_capture_scoped=False)
        click_res = p.click_on_captured_frame(captured, "bottom hidden link", record_audit_frame=False, wait_for_guard_before_click=True)
        assert click_res["found"] is False

        # Banner detection & protection of top 7% tab strip
        assert detect_banner_in_text("The internet is changing. Proceed with the donation.") == "the internet is changing"
        assert detect_banner_in_text("Normal Wikipedia article text about spacecraft.") is None

        # Tab strip click (y=0.03*H inside crop) must be rejected
        p.backend = _ShieldTestBackend(0.03)
        res_tab = p.dismiss_page_banner(img, ocr_text="The internet is changing.")
        assert res_tab["dismissed"] is False

        # Valid close button inside banner (y=0.22*top_crop) succeeds
        p.backend = _ShieldTestBackend(0.22)
        res_ok = p.dismiss_page_banner(img, ocr_text="Proceed with the donation today.")
        assert res_ok["dismissed"] is True
        assert res_ok["banner_hit"] == "proceed with the donation"
        p.close()


def test_draw_annotations_thin_rgba_and_clean_extension():
    from omarchy_pilot.controller import draw_annotations_on_image

    with tempfile.TemporaryDirectory() as td:
        img = Image.new("RGB", (640, 400), (240, 240, 240))
        annotated = draw_annotations_on_image(
            img,
            [
                {"x0": 100, "y0": 100, "x1": 220, "y1": 140, "title": "Target", "color": "#10b981", "show_crosshair": True},
                {"x0": 0, "y0": 0, "x1": 0, "y1": 0, "no_box": True, "title": "Boxless note", "color": "#7dcfff"},
            ],
            banner="step_1",
        )
        assert annotated.size == (640, 400)
        assert annotated.mode == "RGB"
        # Inside subtle fill area (away from center crosshair at 160,120) should still be bright
        r, g, b = annotated.getpixel((120, 110))
        assert r > 200 and g > 200 and b > 200

        p = _make_pilot(td, async_audit=False)
        ext_dir = p.ensure_clean_browser_extension()
        assert ext_dir is not None and ext_dir.endswith("/clean_stage_ext")
        write_calls = [c for c in p.remote.calls if c.get("op") == "write_file"]
        paths = [c["path"] for c in write_calls]
        assert any(path.endswith("manifest.json") for path in paths)
        assert any(path.endswith("clean.css") for path in paths)
        # Cached on second call
        assert p.ensure_clean_browser_extension() == ext_dir
        assert len([c for c in p.remote.calls if c.get("op") == "write_file"]) == len(write_calls)
        p.close()



