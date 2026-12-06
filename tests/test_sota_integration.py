"""End-to-end integration tests wiring all 10 SOTA & Ambient Room tracks (T1–T10) together."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from omarchy_pilot.action_guard import ActionGuard
from omarchy_pilot.live_email_drafter import EmailApprovalRequiredError, LiveEmailDrafter
from omarchy_pilot.mcp_server import TOOLS, _SmartToolRuntime, _handle_request
from omarchy_pilot.predictive_prefetch import PredictivePrefetchEngine
from omarchy_pilot.room_copilot import ApprovalRequiredError, RoomCopilot


class TestSotaMcpAndRoomIntegration(unittest.TestCase):
    def test_mcp_server_registers_all_53_unique_tools(self) -> None:
        names = [t["name"] for t in TOOLS]
        self.assertEqual(len(names), len(set(names)), "duplicate MCP tool names found")
        self.assertGreaterEqual(len(names), 53)
        for expected in (
            "omarchy_click",
            "omarchy_drag_and_drop",
            "omarchy_hotkey",
            "omarchy_clipboard_read",
            "omarchy_snapshot_tree",
            "omarchy_click_ref",
            "omarchy_stage_probe",
            "omarchy_guard_screen_text",
            "omarchy_approval_request",
            "omarchy_predictive_prefetch",
            "omarchy_email_draft_update",
            "omarchy_room_start",
            "omarchy_room_ingest",
            "omarchy_room_confirm",
            "omarchy_room_render_projector",
        ):
            self.assertIn(expected, names)

    def test_mcp_tools_list_and_room_copilot_dispatch_end_to_end(self) -> None:
        rt = _SmartToolRuntime()
        try:
            list_resp = _handle_request(
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
                get_pilot=lambda _h: None,
                default_host="local",
                agent_names={},
                runtime=rt,
            )
            assert list_resp is not None
            self.assertEqual(len(list_resp["result"]["tools"]), len(TOOLS))

            def call(tool: str, args: dict) -> dict:
                resp = _handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {"name": tool, "arguments": args},
                    },
                    get_pilot=lambda _h: None,
                    default_host="local",
                    agent_names={},
                    runtime=rt,
                )
                assert resp is not None
                self.assertFalse(resp["result"].get("isError"), f"{tool} failed: {resp}")
                return json.loads(resp["result"]["content"][0]["text"])

            started = call(
                "omarchy_room_start",
                {"room_name": "Projector Boardroom", "participants": ["Seb", "Alex", "Sarah"]},
            )
            self.assertEqual(started["room_name"], "Projector Boardroom")

            # Spoken email addresses parsed live via real T7 LiveEmailDrafter wired inside RoomCopilot
            r1 = call(
                "omarchy_room_ingest",
                {
                    "speaker": "Alex",
                    "text": "Send the Q4 GPU cluster plan to alex dot chen at acme dot com and cc sarah at ops dot io.",
                    "timestamp_s": 12.0,
                },
            )
            self.assertIn("alex.chen@acme.com", r1["email_draft"]["to"])
            self.assertIn("sarah@ops.io", r1["email_draft"]["cc"])
            self.assertNotEqual(r1["email_draft"]["status"], "sent")

            # Unapproved send MUST fail closed
            with self.assertRaises((ApprovalRequiredError, EmailApprovalRequiredError)):
                rt.room.attempt_send_email()

            # Projector HTML includes recipients + approval banner
            proj = call("omarchy_room_render_projector", {})
            self.assertIn("alex.chen@acme.com", proj["html"])
            self.assertIn("sarah@ops.io", proj["html"])
        finally:
            rt.close()

    def test_room_copilot_autowires_real_t5_t6_t7_and_respects_confirm_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            guard = ActionGuard(state_dir=Path(td))
            prefetch = PredictivePrefetchEngine(
                predictor=lambda text, _disp: [
                    {"entity": "Kubernetes", "query": "Kubernetes", "confidence": 0.9, "rationale": "cluster rollout"}
                ]
                if "cluster" in text.lower()
                else [],
                wiki_resolver=lambda q: {
                    "title": q,
                    "url": f"https://en.wikipedia.org/wiki/{q}",
                    "extract": f"Summary of {q}.",
                },
            )
            drafter = LiveEmailDrafter()
            copilot = RoomCopilot(guard=guard, prefetch=prefetch, email_drafter=drafter)
            try:
                copilot.start_session("Live Demo Room", ["Seb", "Elena", "Marcus"])
                copilot.ingest_utterance(
                    "Elena",
                    "We're rolling out the Kubernetes cluster next week. Please email elena dot vance at corp dot io and cc marcus at corp dot io.",
                    timestamp_s=10.0,
                )
                res = copilot.ingest_utterance(
                    "Marcus",
                    "We agreed to run the canary deployment Tuesday. Action item: Marcus will share the rollout checklist by Friday.",
                    timestamp_s=18.0,
                )
                self.assertIn("elena.vance@corp.io", res["email_draft"]["to"])
                self.assertIn("marcus@corp.io", res["email_draft"]["cc"])
                # Unapproved send is blocked
                with self.assertRaises((ApprovalRequiredError, EmailApprovalRequiredError)):
                    copilot.attempt_send_email()
                # Confirm cleanly via spoken room approval
                conf = copilot.handle_room_confirmation(
                    "Seb", "Yeah that looks good to me, go ahead and send", approval_id=res.get("approval_id")
                )
                self.assertEqual(conf["decision"], "approve")
                self.assertTrue(conf["approved"])
                self.assertIn(conf["email_draft"]["status"], ("confirmed", "staged"))
            finally:
                prefetch.shutdown()

    def test_v10_ambient_room_strategy_loads_cleanly(self) -> None:
        from bench.live_stage.prompts import STRATEGIES, load_strategy

        self.assertIn("v10_ambient_room", STRATEGIES)
        cfg = load_strategy("v10_ambient_room")
        self.assertEqual(cfg.version, "v10_ambient_room")
        self.assertIn("speaker", cfg.slides_system_prompt.lower())


if __name__ == "__main__":
    unittest.main()
