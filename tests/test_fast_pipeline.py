"""
Unit tests for the low-latency computer-use optimizations in omarchy-pilot:
  - worker.py: DPMS auto-wake, modifier hotkeys (Alt+Left), local-socket wait_for_title_change
  - decisions.py: persistent HTTP keep-alive and bounded retry on transient 502/503/504
  - controller.py: pipelined capture_for_pipeline + click_on_captured_frame + async_audit
"""
from __future__ import annotations

import contextlib
import http.server
import json
import pathlib
import tempfile
import threading
import time
from typing import Any

from PIL import Image

from omarchy_pilot import worker
from omarchy_pilot.controller import OmarchyPilot
from omarchy_pilot.decisions import BoxResult, NoulResult, _post_json
from omarchy_pilot.local_redact import LocalPreRedactResult
from omarchy_pilot.security import CredentialAudit

HENV = {"XDG_RUNTIME_DIR": "/nonexistent", "home": "/nonexistent", "need_sudo": False}
MON = {"width": 1920, "height": 1200, "scale": 1.0}


def test_modifier_hotkey_alt_left_passes_wtype_flags():
    orig_hypr = worker.hypr
    orig_run = worker.run_as_user
    orig_cursor = worker.cursor_logical
    orig_active = worker.active_address
    orig_ctl = worker.read_control
    orig_lock = worker.pointer_lock
    orig_sleep = worker.time.sleep
    sent: list[list[str]] = []
    try:
        worker.cursor_logical = lambda henv: (100, 100)
        worker.active_address = lambda henv: "0xCHROME"
        worker.read_control = lambda henv: {"paused": False}
        worker.pointer_lock = lambda henv: contextlib.nullcontext()
        worker.time.sleep = lambda s: None
        worker.hypr = lambda henv, cmd, as_json=False: "ok"
        worker.run_as_user = lambda henv, args, capture=True: (sent.append(list(args)), b"")[1]

        out = worker.perform_actions(
            HENV,
            MON,
            None,
            None,
            {
                "park": False,
                "focus": "0xCHROME",
                "expect_focus": "0xCHROME",
                "steps": [{"do": "key", "key": "Left", "mods": ["alt"]}],
            },
        )
        assert out["done"] == 1
        assert sent == [["wtype", "-M", "alt", "-k", "Left", "-m", "alt"]], sent
    finally:
        worker.hypr = orig_hypr
        worker.run_as_user = orig_run
        worker.cursor_logical = orig_cursor
        worker.active_address = orig_active
        worker.read_control = orig_ctl
        worker.pointer_lock = orig_lock
        worker.time.sleep = orig_sleep


def test_ensure_dpms_on_wakes_idle_monitor():
    orig_hypr = worker.hypr
    orig_sleep = worker.time.sleep
    calls: list[str] = []
    try:
        worker.time.sleep = lambda s: None

        def fake_hypr(henv, command, as_json=False):
            calls.append(command)
            if command == "monitors":
                return [{"name": "HEADLESS-1", "focused": True, "dpmsStatus": False}]
            if "hl.dsp.dpms" in command:
                return "ok"
            return "error"

        worker.hypr = fake_hypr
        assert worker.ensure_dpms_on(HENV) is True
        assert any("hl.dsp.dpms" in c for c in calls), calls
    finally:
        worker.hypr = orig_hypr
        worker.time.sleep = orig_sleep


def test_locked_desktop_refuses_input():
    orig_hypr = worker.hypr
    orig_ctl = worker.read_control
    orig_lock = worker.pointer_lock
    try:
        worker.read_control = lambda henv: {"paused": False}
        worker.pointer_lock = lambda henv: contextlib.nullcontext()
        worker.hypr = lambda henv, cmd, as_json=False: (
            [{"name": "HEADLESS-1", "focused": True, "solitaryBlockedBy": ["LOCK", "WINDOWED"]}]
            if cmd == "monitors"
            else "ok"
        )
        try:
            worker.perform_actions(HENV, MON, None, None, {"steps": [{"do": "key", "key": "Return"}]})
            raise AssertionError("expected LockedError")
        except worker.LockedError:
            pass
    finally:
        worker.hypr = orig_hypr
        worker.read_control = orig_ctl
        worker.pointer_lock = orig_lock


def test_wait_for_title_change_detects_transition_and_ignores_transient():
    orig_hypr = worker.hypr
    orig_sleep = worker.time.sleep
    seq = iter([
        [{"class": "chromium", "title": "United Nations - Wikipedia - Chromium"}],
        [{"class": "chromium", "title": "Untitled - Chromium"}],
        [{"class": "chromium", "title": "Mexico - Wikipedia - Chromium"}],
    ])
    try:
        worker.time.sleep = lambda s: None
        worker.hypr = lambda henv, command, as_json=False: next(seq)
        res = worker.wait_for_title_change(
            HENV,
            window_scope="chromium",
            prev_title="United Nations - Wikipedia - Chromium",
            timeout_s=2.0,
            poll_ms=5.0,
            ignore_substrings=["untitled"],
        )
        assert res["changed"] is True
        assert res["title"] == "Mexico - Wikipedia - Chromium"
        assert res["polls"] == 3
    finally:
        worker.hypr = orig_hypr
        worker.time.sleep = orig_sleep


def test_post_json_retries_transient_504_and_reuses_keepalive():
    state = {"count": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            state["count"] += 1
            if state["count"] == 1:
                body = b'{"error": "gateway timeout"}'
                self.send_response(504)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = json.dumps({"ok": True, "attempt": state["count"]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{port}/v1/test"
        body1, _ = _post_json(url, "fake-key", {"ping": 1}, timeout=5, max_retries=2)
        assert body1 == {"ok": True, "attempt": 2}
        body2, _ = _post_json(url, "fake-key", {"ping": 2}, timeout=5, max_retries=2)
        assert body2 == {"ok": True, "attempt": 3}
    finally:
        srv.shutdown()
        srv.server_close()


class _FakeRemote:
    def __init__(self):
        self.home = "/tmp"
        self.monitor = {"width": 1920, "height": 1200, "scale": 1.0}
        self.calls: list[dict[str, Any]] = []
        self.img = Image.new("RGB", (1200, 800), (240, 240, 240))

    def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(payload)
        op = payload.get("op")
        if op == "info":
            return {
                "ok": True,
                "paused": False,
                "clients": [{"address": "0x1", "class": "chromium", "title": "United Nations - Wikipedia - Chromium", "at": [10, 40], "size": [1200, 800]}],
            }
        if op == "act":
            return {"ok": True, "done": len(payload.get("steps", [])), "ms": 35.0}
        return {"ok": True, "status": 200, "ms": 5.0}

    def screenshot(self, region=None, fmt="png", quality=85, scale=1.0):
        self.calls.append({"op": "screenshot", "region": region, "format": fmt, "quality": quality, "scale": scale})
        if scale != 1.0:
            im = self.img.resize((int(round(self.img.width * scale)), int(round(self.img.height * scale))))
            return im, 42.0
        return self.img, 42.0

    def close(self):
        pass


class _FakeBackend:
    name = "fake-decision"

    def locate_box(self, img, target_desc, cutoff=0.55):
        return BoxResult(True, 0.2, 0.3, 0.3, 0.34, 0.92, "typesafe/jev-1.14", 180.0, 0.0001, {})

    def check_noul(self, img, instructions, true_desc, false_desc, cutoff=0.7):
        time.sleep(0.05)
        return NoulResult(0.01, 0.99, "no", "liquid/d1.3-ultra", 50.0, 0.00005, {})


def test_pipelined_capture_click_and_async_audit():
    with tempfile.TemporaryDirectory() as td:
        pilot = object.__new__(OmarchyPilot)
        pilot.host = "fake"
        pilot.backend_name = "fake"
        pilot.planner_key = "none"
        pilot.capture_format = "jpeg"
        pilot.capture_quality = 85
        pilot.capture_scale = 0.70
        pilot.async_audit = True
        pilot.api_key = ""
        pilot.backend = _FakeBackend()
        pilot.remote = _FakeRemote()
        pilot.run_id = "test-pipe"
        pilot.out_dir = pathlib.Path(td)
        pilot.send_vlogs = False
        pilot.park_cursor = False
        pilot.pause_wait_s = 5.0
        pilot.agent_id = "t1"
        pilot.agent_name = "test"
        pilot.agent_color = "#10B981"
        pilot.agent_scope = ""
        pilot.frames = []
        pilot.live_overlays = []
        pilot.live_spotlight = False
        pilot.live_expires_at_ms = 0
        pilot.last_ripple = None
        pilot.hud_headline = ""
        pilot.total_cost_usd = 0.0
        pilot.credential_alerts = 0
        pilot.pre_redacted_count = 0

        from concurrent.futures import ThreadPoolExecutor
        import queue
        from omarchy_pilot.security import CredentialGuard

        pilot._guard_pool = ThreadPoolExecutor(max_workers=2)
        pilot.guard = CredentialGuard(pilot.backend)
        pilot._audit_queue = queue.Queue()
        pilot._audit_thread = threading.Thread(target=pilot._audit_worker, daemon=True)
        pilot._audit_thread.start()

        class _NoopRedactor:
            def scrub_before_upload(self, img, **kw):
                return img, LocalPreRedactResult(False, "noop", 2.0, ocr_mode="cached", ocr_rows=0)

        pilot.local_redactor = _NoopRedactor()

        cap = pilot.capture_for_pipeline("hop1", window_scope="chromium")
        res = pilot.click_on_captured_frame(cap, "link 'Mexico'", step_id="hop1", emit_ripple=False, park=False)
        assert res["found"] is True
        assert res["center_px"] == [310, 296]  # 0.25*1200+10, 0.32*800+40
        pilot.flush_audit(timeout_s=5.0)
        assert len(pilot.frames) == 1
        assert pathlib.Path(pilot.frames[0]["local_path"]).is_file()
        assert any(c.get("op") == "screenshot" and c.get("format") == "jpeg" for c in pilot.remote.calls)
        pilot.close()


def test_probe_phrases_privacy_and_zero_reencode_redaction_invariant():
    from omarchy_pilot.local_redact import LocalPreUploadRedactor

    fake_lines = [
        ([10, 10, 200, 30], "United Nations promotes international peace"),
        ([10, 50, 300, 70], "SECRET_TOKEN=" + "sk-" + "or-v1-SYNTHETICFAKEKEY123456"),
    ]
    red = LocalPreUploadRedactor(enabled=True, scan_fn=lambda gray: (fake_lines, "fake-ocr"), frame_cache=False)
    img = Image.new("RGB", (400, 120), (255, 255, 255))
    _, res = red.scrub_before_upload(img, probe_phrases=["international peace", "Mars"])
    # Secret must be caught, public anchor matched, and neither raw text nor probes serialized in to_dict()
    assert res.prevented is True
    assert res.matched_phrases == ["international peace"]
    d = res.to_dict()
    assert "matched_phrases" not in d
    assert "SYNTHETICFAKEKEY" not in json.dumps(d)
