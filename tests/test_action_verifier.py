"""
Comprehensive unit & live smoke tests for Track T4:
  - `omarchy_pilot.action_verifier` (pixel delta, AX diff, zero-change fast-path,
    mocked & live `gemini-decision-1` verification, loupe auto-retry loop)
  - `omarchy_pilot.skill_compiler` (trace distillation, atomic save/load, priority
    locator replay, and self-healing locator promotion)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw, ImageFont

from omarchy_pilot.action_verifier import (
    ACTION_VERIFY_QUESTIONS,
    DEFAULT_PIXEL_ZERO_THRESHOLD,
    ActionVerifier,
    VerificationResult,
    build_before_after_composite,
    compute_pixel_deltas,
    compute_region_pixel_delta,
)
from omarchy_pilot.decision_gates import GeminiDecisionGateClient
from omarchy_pilot.skill_compiler import (
    CompiledSkill,
    CompiledStep,
    LocatorChain,
    SkillCompiler,
)


# ---------------------------------------------------------------------------
# Helpers & fakes
# ---------------------------------------------------------------------------

class FakeGate:
    """Deterministic fake `GeminiDecisionGateClient` recording every `call_raw` invocation."""

    def __init__(self, responses: list[dict[str, Any]] | dict[str, Any], api_ms: float = 180.0):
        self.model = "gemini-decision-1-mock"
        self.api_ms = api_ms
        self._responses = list(responses) if isinstance(responses, list) else [responses]
        self.calls: list[dict[str, Any]] = []

    def call_raw(
        self,
        input_payload: Any,
        questions: dict[str, Any],
        timeout: float = 20.0,
    ) -> tuple[dict[str, Any], float]:
        self.calls.append({"input": input_payload, "questions": questions, "timeout": timeout})
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        return self._responses[idx], self.api_ms


def _make_gate_response(
    choice: str,
    confidence: float,
    p_retry: float = 0.05,
) -> dict[str, Any]:
    return {
        "answers": {
            "action_outcome": {
                "choice": choice,
                "confidence": confidence,
                "probabilities": {choice: confidence},
            },
            "needs_retry": {
                "noul": p_retry,
            },
        }
    }


def _solid(color: tuple[int, int, int], size: tuple[int, int] = (200, 120)) -> Image.Image:
    return Image.new("RGB", size, color)


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for path in (
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _make_synthetic_button_pair() -> tuple[Image.Image, Image.Image, tuple[int, int, int, int]]:
    """Render crisp synthetic BEFORE/AFTER UI frames for a Submit button click."""
    w, h = 640, 360
    font_lg = _load_font(26)
    font_md = _load_font(20)
    font_sm = _load_font(16)

    # BEFORE: form card with idle blue "Submit Order" button and "Status: Draft"
    before = Image.new("RGB", (w, h), (242, 245, 249))
    db = ImageDraw.Draw(before)
    db.rounded_rectangle((40, 30, 600, 330), radius=14, fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    db.text((70, 58), "Checkout Confirmation", fill=(15, 23, 42), font=font_lg)
    db.text((70, 108), "Item: Mechanical Keyboard  |  Total: $149.00", fill=(51, 65, 85), font=font_sm)
    db.rounded_rectangle((70, 150, 570, 196), radius=8, fill=(241, 245, 249), outline=(203, 213, 225), width=1)
    db.text((88, 163), "Status: Ready to submit", fill=(71, 85, 105), font=font_md)
    btn_bbox = (70, 230, 220, 56)  # x, y, w, h
    db.rounded_rectangle((70, 230, 290, 286), radius=10, fill=(37, 99, 235))
    db.text((112, 247), "Submit Order", fill=(255, 255, 255), font=font_md)

    # AFTER: bright green confirmation banner + disabled "Submitted" button
    after = Image.new("RGB", (w, h), (242, 245, 249))
    da = ImageDraw.Draw(after)
    da.rounded_rectangle((40, 30, 600, 330), radius=14, fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    da.text((70, 58), "Checkout Confirmation", fill=(15, 23, 42), font=font_lg)
    da.text((70, 108), "Item: Mechanical Keyboard  |  Total: $149.00", fill=(51, 65, 85), font=font_sm)
    da.rounded_rectangle((70, 146, 570, 206), radius=8, fill=(22, 163, 74), outline=(21, 128, 61), width=2)
    da.text((88, 164), "ORDER SUBMITTED - Confirmation #8421", fill=(255, 255, 255), font=font_md)
    da.rounded_rectangle((70, 230, 290, 286), radius=10, fill=(148, 163, 184))
    da.text((126, 247), "Submitted", fill=(255, 255, 255), font=font_md)

    return before, after, btn_bbox


# ---------------------------------------------------------------------------
# 1. Pixel delta math tests
# ---------------------------------------------------------------------------

def test_pixel_delta_identical_images_is_zero():
    img = _solid((40, 80, 120))
    assert compute_region_pixel_delta(img, img.copy()) == 0.0
    assert compute_region_pixel_delta(img, img.copy(), bbox=(10, 10, 50, 50)) == 0.0


def test_pixel_delta_black_vs_white_is_one():
    black = _solid((0, 0, 0))
    white = _solid((255, 255, 255))
    assert compute_region_pixel_delta(black, white) == pytest.approx(1.0, abs=1e-6)


def test_pixel_delta_exact_l1_fraction():
    a = _solid((0, 0, 0))
    b = _solid((51, 51, 51))  # 51 / 255 == 0.2
    assert compute_region_pixel_delta(a, b) == pytest.approx(0.2, abs=1e-6)


def test_pixel_delta_local_button_change_not_diluted_by_large_frame():
    before = _solid((240, 240, 240), size=(1920, 1200))
    after = before.copy()
    # Flip a small 40x20 button from light grey to dark blue
    ImageDraw.Draw(after).rectangle((100, 100, 139, 119), fill=(10, 30, 180))

    region_delta, full_delta = compute_pixel_deltas(before, after, bbox=(100, 100, 40, 20))
    assert full_delta < DEFAULT_PIXEL_ZERO_THRESHOLD
    assert region_delta > 0.5
    assert compute_region_pixel_delta(before, after, bbox=(100, 100, 40, 20)) == pytest.approx(region_delta)


def test_pixel_delta_detects_change_outside_bbox_via_full_frame():
    before = _solid((250, 250, 250), size=(400, 300))
    after = _solid((20, 20, 20), size=(400, 300))
    # Keep the target bbox region identical while the rest of the page navigated
    ImageDraw.Draw(after).rectangle((10, 10, 49, 49), fill=(250, 250, 250))

    region_delta, full_delta = compute_pixel_deltas(before, after, bbox=(10, 10, 40, 40))
    assert region_delta == 0.0
    assert full_delta > 0.8
    assert compute_region_pixel_delta(before, after, bbox=(10, 10, 40, 40)) == pytest.approx(full_delta)


def test_pixel_delta_handles_size_and_mode_mismatch():
    before = Image.new("RGBA", (120, 80), (10, 20, 30, 255))
    after = Image.new("L", (240, 160), 200)
    delta = compute_region_pixel_delta(before, after, bbox=(10, 10, 30, 20))
    assert 0.5 < delta < 1.0


def test_pixel_delta_out_of_bounds_or_empty_bbox_falls_back_to_full():
    a = _solid((0, 0, 0), size=(100, 100))
    b = _solid((255, 255, 255), size=(100, 100))
    assert compute_region_pixel_delta(a, b, bbox=(500, 500, 20, 20)) == pytest.approx(1.0)
    assert compute_region_pixel_delta(a, b, bbox=(10, 10, 0, 20)) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 2. Question schema & zero-change fast-path tests
# ---------------------------------------------------------------------------

def test_action_verify_questions_contract():
    assert set(ACTION_VERIFY_QUESTIONS.keys()) == {"action_outcome", "needs_retry"}
    ao = ACTION_VERIFY_QUESTIONS["action_outcome"]
    assert ao["type"] == "choice"
    assert set(ao["criteria"].keys()) == {"succeeded", "no_effect", "unexpected_state", "unclear"}
    assert ACTION_VERIFY_QUESTIONS["needs_retry"]["type"] == "noul"


def test_zero_change_fast_path_skips_api_call():
    gate = FakeGate(_make_gate_response("succeeded", 0.99))
    verifier = ActionVerifier(gate=gate)
    img = _solid((100, 120, 140))

    res = verifier.verify(
        img,
        img.copy(),
        action_desc="Click Submit",
        expected_effect="Confirmation banner appears",
        before_ax_summary="button 'Submit'",
        after_ax_summary="button   'Submit'\n",
    )
    assert isinstance(res, VerificationResult)
    assert res.succeeded is False
    assert res.outcome_class == "no_effect"
    assert res.pixel_delta == 0.0
    assert res.ax_changed is False
    assert res.needs_retry is True
    assert res.model == "deterministic"
    assert len(gate.calls) == 0


def test_ax_change_alone_bypasses_fast_path_and_calls_gate():
    gate = FakeGate(_make_gate_response("succeeded", 0.92, p_retry=0.04))
    verifier = ActionVerifier(gate=gate)
    img = _solid((100, 120, 140))

    res = verifier.verify(
        img,
        img.copy(),
        action_desc="Press Tab to focus email field",
        expected_effect="Email input gains keyboard focus",
        before_ax_summary="textbox 'Email' [unfocused]",
        after_ax_summary="textbox 'Email' [focused]",
    )
    assert res.succeeded is True
    assert res.outcome_class == "succeeded"
    assert res.ax_changed is True
    assert len(gate.calls) == 1
    text_block = gate.calls[0]["input"][0]["text"]
    assert "Accessibility diff:" in text_block
    assert "[focused]" in text_block


def test_ax_snapshot_object_support():
    class FakeAXSnapshot:
        def __init__(self, text: str):
            self._text = text

        def to_compact_text(self) -> str:
            return self._text

    gate = FakeGate(_make_gate_response("succeeded", 0.91))
    verifier = ActionVerifier(gate=gate)
    img = _solid((20, 20, 20))
    res = verifier.verify(
        img,
        img.copy(),
        "Toggle switch",
        "Switch turns on",
        before_ax_summary=FakeAXSnapshot("switch 'Dark Mode' [off]"),
        after_ax_summary=FakeAXSnapshot("switch 'Dark Mode' [on]"),
    )
    assert res.ax_changed is True
    assert res.succeeded is True
    assert len(gate.calls) == 1


# ---------------------------------------------------------------------------
# 3. Mocked gemini-decision-1 policy & composite tests
# ---------------------------------------------------------------------------

def test_mocked_gate_succeeded_verdict():
    before, after, bbox = _make_synthetic_button_pair()
    gate = FakeGate(_make_gate_response("succeeded", 0.95, p_retry=0.02))
    verifier = ActionVerifier(gate=gate)

    res = verifier.verify(before, after, "Click Submit Order", "Green confirmation banner", bbox=bbox)
    assert res.succeeded is True
    assert res.outcome_class == "succeeded"
    assert res.confidence == pytest.approx(0.95)
    assert res.needs_retry is False
    assert res.pixel_delta > 0.1
    assert len(gate.calls) == 1
    assert gate.calls[0]["questions"] is ACTION_VERIFY_QUESTIONS


def test_mocked_gate_unexpected_state_does_not_recommend_retry():
    before = _solid((255, 255, 255))
    after = _solid((220, 30, 30))
    gate = FakeGate(_make_gate_response("unexpected_state", 0.91, p_retry=0.12))
    verifier = ActionVerifier(gate=gate)

    res = verifier.verify(before, after, "Click Save", "Document saves cleanly")
    assert res.succeeded is False
    assert res.outcome_class == "unexpected_state"
    assert res.needs_retry is False


def test_mocked_gate_explicit_unclear_exit_never_succeeds():
    before = _solid((255, 255, 255))
    after = _solid((180, 180, 180))
    gate = FakeGate(_make_gate_response("unclear", 0.97, p_retry=0.72))
    verifier = ActionVerifier(gate=gate)

    res = verifier.verify(before, after, "Click Next", "Page 2 loads")
    assert res.succeeded is False
    assert res.outcome_class == "unclear"
    assert res.needs_retry is True


def test_mocked_gate_low_confidence_routed_to_unclear():
    before = _solid((255, 255, 255))
    after = _solid((120, 120, 120))
    gate = FakeGate(_make_gate_response("succeeded", 0.42, p_retry=0.35))
    verifier = ActionVerifier(gate=gate, cutoffs={"action_outcome": 0.65, "needs_retry": 0.60})

    res = verifier.verify(before, after, "Click Next", "Page 2 loads")
    assert res.succeeded is False
    assert res.outcome_class == "unclear"
    assert "Low-confidence" in res.reason


def test_before_after_composite_crops_context_and_adds_header():
    before = _solid((20, 20, 20), size=(1920, 1200))
    after = _solid((200, 200, 200), size=(1920, 1200))
    comp = build_before_after_composite(before, after, bbox=(900, 550, 100, 40), max_panel_width=640)
    assert comp.mode == "RGB"
    # Contextual crop around bbox is much smaller than 1920*2 and has header + divider
    assert comp.width <= 640 * 2 + 4
    assert comp.height > 40 + 24


# ---------------------------------------------------------------------------
# 4. Closed-loop run_with_verification + loupe auto-retry tests
# ---------------------------------------------------------------------------

def test_run_with_verification_immediate_success_no_retry():
    before, after, _ = _make_synthetic_button_pair()
    frames = iter([before, after])
    gate = FakeGate(_make_gate_response("succeeded", 0.96, p_retry=0.01))
    verifier = ActionVerifier(gate=gate)

    loupe_calls: list[int] = []
    exec_result, vres = verifier.run_with_verification(
        execute_fn=lambda: {"clicked": (180, 255)},
        capture_fn=lambda: next(frames),
        action_desc="Click Submit Order",
        expected_effect="Order submitted confirmation appears",
        max_retries=2,
        loupe_retry_fn=lambda attempt: loupe_calls.append(attempt),
    )
    assert exec_result == {"clicked": (180, 255)}
    assert vres.succeeded is True
    assert vres.retries_used == 0
    assert loupe_calls == []


def test_run_with_verification_loupe_auto_retry_recovers_from_no_effect():
    before, after, _ = _make_synthetic_button_pair()
    # Frame 0 (before), Frame 1 (after miss -> identical to before!), Frame 2 (after loupe retry -> success!)
    frames = iter([before, before.copy(), after])
    gate = FakeGate(_make_gate_response("succeeded", 0.94, p_retry=0.03))
    verifier = ActionVerifier(gate=gate)

    loupe_events: list[tuple[int, str]] = []

    def loupe_retry(attempt: int, last_v: VerificationResult) -> dict[str, Any]:
        loupe_events.append((attempt, last_v.outcome_class))
        return {"loupe_attempt": attempt, "clicked": (182, 258)}

    exec_result, vres = verifier.run_with_verification(
        execute_fn=lambda: {"initial_click": (5, 5)},
        capture_fn=lambda: next(frames),
        action_desc="Click Submit Order",
        expected_effect="Green confirmation banner appears",
        max_retries=2,
        loupe_retry_fn=loupe_retry,
    )
    assert vres.succeeded is True
    assert vres.retries_used == 1
    assert loupe_events == [(1, "no_effect")]
    assert exec_result == {"loupe_attempt": 1, "clicked": (182, 258)}
    # First check used deterministic fast-path (0 API calls); only the successful retry called the gate!
    assert len(gate.calls) == 1


def test_run_with_verification_exhausts_max_retries():
    img = _solid((90, 90, 90))
    gate = FakeGate(_make_gate_response("no_effect", 0.95, p_retry=0.9))
    verifier = ActionVerifier(gate=gate)
    loupe_calls: list[int] = []

    _, vres = verifier.run_with_verification(
        execute_fn=lambda: "miss0",
        capture_fn=lambda: img.copy(),
        action_desc="Click disabled button",
        expected_effect="Dialog opens",
        max_retries=2,
        loupe_retry_fn=lambda attempt: loupe_calls.append(attempt) or f"miss{attempt}",
    )
    assert vres.succeeded is False
    assert vres.outcome_class == "no_effect"
    assert vres.retries_used == 2
    assert loupe_calls == [1, 2]
    assert len(gate.calls) == 0


def test_run_with_verification_does_not_retry_on_unexpected_state():
    before = _solid((255, 255, 255))
    after_err = _solid((200, 20, 20))
    frames = iter([before, after_err])
    gate = FakeGate(_make_gate_response("unexpected_state", 0.93, p_retry=0.05))
    verifier = ActionVerifier(gate=gate)
    loupe_calls: list[int] = []

    _, vres = verifier.run_with_verification(
        execute_fn=lambda: "clicked",
        capture_fn=lambda: next(frames),
        action_desc="Click Save",
        expected_effect="File saves",
        max_retries=2,
        loupe_retry_fn=lambda attempt: loupe_calls.append(attempt),
    )
    assert vres.succeeded is False
    assert vres.outcome_class == "unexpected_state"
    assert vres.retries_used == 0
    assert loupe_calls == []


def test_run_with_verification_without_loupe_reinvokes_execute_fn():
    before, after, _ = _make_synthetic_button_pair()
    frames = iter([before, before.copy(), after])
    exec_count = 0

    def do_click() -> str:
        nonlocal exec_count
        exec_count += 1
        return f"attempt-{exec_count}"

    gate = FakeGate(_make_gate_response("succeeded", 0.92))
    verifier = ActionVerifier(gate=gate)
    res, vres = verifier.run_with_verification(
        execute_fn=do_click,
        capture_fn=lambda: next(frames),
        action_desc="Click Submit",
        expected_effect="Confirmation banner appears",
        max_retries=2,
    )
    assert res == "attempt-2"
    assert exec_count == 2
    assert vres.succeeded is True
    assert vres.retries_used == 1


# ---------------------------------------------------------------------------
# 5. LIVE `gemini-decision-1` smoke test (real API, synthetic button click)
# ---------------------------------------------------------------------------

def test_live_gemini_decision_1_button_click_verification_smoke():
    """Real live smoke test calling `gemini-decision-1` on synthetic BEFORE/AFTER UI frames."""
    before, after, btn_bbox = _make_synthetic_button_pair()
    gate = GeminiDecisionGateClient()
    verifier = ActionVerifier(gate=gate)

    res = verifier.verify(
        before,
        after,
        action_desc="Click the blue 'Submit Order' button",
        expected_effect="The green 'ORDER SUBMITTED' confirmation banner appears and the button changes to 'Submitted'",
        before_ax_summary="status 'Status: Ready to submit'\nbutton 'Submit Order' [enabled]",
        after_ax_summary="banner 'ORDER SUBMITTED - Confirmation #8421'\nbutton 'Submitted' [disabled]",
        bbox=btn_bbox,
    )
    print(
        f"\n[LIVE gemini-decision-1 smoke] outcome={res.outcome_class} "
        f"succeeded={res.succeeded} conf={res.confidence:.4f} "
        f"p_retry={res.needs_retry_prob:.4f} latency_ms={res.latency_ms:.1f}"
    )
    assert res.model == "gemini-decision-1"
    assert res.succeeded is True
    assert res.outcome_class == "succeeded"
    assert res.confidence >= 0.60
    assert res.latency_ms > 0.0
    assert res.pixel_delta > 0.1
    assert res.ax_changed is True


# ---------------------------------------------------------------------------
# 6. SkillCompiler tests: compile, save/load, priority replay, self-healing
# ---------------------------------------------------------------------------

def test_skill_compiler_compile_trace_filters_noise_and_failures():
    compiler = SkillCompiler()
    trace = [
        {"type": "screenshot", "path": "/tmp/0.png"},
        {"type": "think", "text": "Let me click login"},
        {
            "action": "click",
            "succeeded": False,
            "ax_role": "button",
            "ax_name": "Wrong Button",
        },
        {
            "id": "open_search",
            "action": "click",
            "succeeded": True,
            "ax_role": "textbox",
            "ax_name": "Search Wikipedia",
            "css_selector": "#searchInput",
            "text_anchor": "Search Wikipedia",
            "visual_description": "top search input box",
            "expected_effect": "Search box gains focus",
            "timeout_s": 4.0,
        },
        # Duplicate consecutive emission should be collapsed
        {
            "id": "open_search_dup",
            "action": "click",
            "succeeded": True,
            "ax_role": "textbox",
            "ax_name": "Search Wikipedia",
            "css_selector": "#searchInput",
            "text_anchor": "Search Wikipedia",
            "visual_description": "top search input box",
            "expected_effect": "Search box gains focus",
        },
        {
            "action": "type_text",
            "verified": True,
            "type_text": "Geoffrey Hinton",
            "submit": True,
            "target": {
                "ax_role": "textbox",
                "ax_name": "Search Wikipedia",
                "css_selector": "#searchInput",
            },
            "expected_effect": "Navigates to Geoffrey Hinton article",
        },
    ]

    skill = compiler.compile_trace("wiki-search", "wikipedia.org", trace)
    assert isinstance(skill, CompiledSkill)
    assert skill.name == "wiki-search"
    assert skill.domain_or_app == "wikipedia.org"
    assert skill.version == 1
    assert skill.success_count == 0
    assert skill.heal_count == 0
    assert len(skill.steps) == 2

    s1, s2 = skill.steps
    assert s1.id == "open_search"
    assert s1.action == "click"
    assert s1.locators.ax_role == "textbox"
    assert s1.locators.ax_name == "Search Wikipedia"
    assert s1.locators.css_selector == "#searchInput"
    assert s1.locators.text_anchor == "Search Wikipedia"
    assert s1.locators.visual_description == "top search input box"
    assert s1.timeout_s == 4.0

    assert s2.id == "step_2"
    assert s2.action == "type_text"
    assert s2.params["type_text"] == "Geoffrey Hinton"
    assert s2.params["submit"] is True


def test_skill_compiler_save_and_load_roundtrip(tmp_path: Path):
    compiler = SkillCompiler()
    skill = CompiledSkill(
        name="Approve Invoice!",
        description="Approves pending invoice in portal",
        domain_or_app="billing.internal",
        version=2,
        steps=[
            CompiledStep(
                id="s1",
                action="click",
                locators=LocatorChain(
                    ax_role="button",
                    ax_name="Approve",
                    css_selector="button.approve",
                    text_anchor="Approve",
                    visual_description="green Approve button",
                ),
                expected_effect="Status badge becomes Approved",
                timeout_s=6.5,
                params={"confirm": True},
            )
        ],
        created_at="2026-12-06T02:00:00Z",
        success_count=7,
        heal_count=1,
    )

    saved_path = compiler.save(skill, tmp_path)
    assert saved_path.exists()
    assert saved_path.name == "approve-invoice.json"

    loaded = compiler.load(saved_path)
    assert loaded == skill


def test_skill_compiler_load_rejects_malformed_json(tmp_path: Path):
    bad_file = tmp_path / "broken.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid skill JSON"):
        SkillCompiler().load(bad_file)


def test_skill_replay_uses_primary_ax_locator_without_healing():
    compiler = SkillCompiler()
    skill = compiler.compile_trace(
        "open-settings",
        "omarchy-settings",
        [
            {
                "id": "btn_settings",
                "action": "click",
                "ax_role": "button",
                "ax_name": "Settings",
                "css_selector": "#settings",
                "text_anchor": "Settings",
                "visual_description": "gear icon button",
            }
        ],
    )

    called: list[str] = []
    report = compiler.replay(
        skill,
        resolvers={
            "ax": lambda step, loc: called.append(f"ax:{loc['ax_name']}") or {"ok": True},
            "css": lambda step, loc: called.append("css") or {"ok": True},
            "vision": lambda step, loc: called.append("vision") or {"ok": True},
        },
    )
    assert report["succeeded"] is True
    assert report["steps_completed"] == 1
    assert report["heal_count"] == 0
    assert report["success_count"] == 1
    assert skill.success_count == 1
    assert skill.heal_count == 0
    assert called == ["ax:Settings"]


def test_skill_replay_self_heals_primary_ax_locator_from_vision_fallback(tmp_path: Path):
    compiler = SkillCompiler()
    skill = compiler.compile_trace(
        "submit-form",
        "acme.app",
        [
            {
                "id": "submit_btn",
                "action": "click",
                "ax_role": "button",
                "ax_name": "Old Submit",
                "css_selector": "#old-submit",
                "text_anchor": "Old Submit",
                "visual_description": "primary blue button at bottom right",
                "expected_effect": "Form submits",
            }
        ],
    )

    order: list[str] = []

    def ax_resolver(step: CompiledStep, loc: dict[str, Any]) -> dict[str, Any]:
        order.append(f"ax:{loc['ax_name']}")
        return {"ok": loc["ax_name"] == "Save & Continue"}

    def css_resolver(step: CompiledStep, selector: str) -> dict[str, Any]:
        order.append(f"css:{selector}")
        return {"ok": False}

    def text_resolver(step: CompiledStep, text: str) -> dict[str, Any]:
        order.append(f"text:{text}")
        return {"ok": False}

    def vision_resolver(step: CompiledStep, desc: str) -> dict[str, Any]:
        order.append("vision")
        # Vision locates the renamed control and returns refreshed AX/CSS metadata
        return {
            "ok": True,
            "ax_role": "button",
            "ax_name": "Save & Continue",
            "css_selector": "#save-continue",
            "text_anchor": "Save & Continue",
        }

    resolvers = {"ax": ax_resolver, "css": css_resolver, "text": text_resolver, "vision": vision_resolver}

    # First replay: AX -> CSS -> text fail; vision succeeds & self-heals primary locator
    r1 = compiler.replay(skill, resolvers, save_dir=tmp_path)
    assert r1["succeeded"] is True
    assert r1["heal_count"] == 1
    assert skill.heal_count == 1
    assert skill.success_count == 1
    assert order == ["ax:Old Submit", "css:#old-submit", "text:Old Submit", "vision"]
    assert skill.steps[0].locators.ax_name == "Save & Continue"
    assert skill.steps[0].locators.css_selector == "#save-continue"
    assert len(r1["healed_steps"]) == 1
    assert r1["healed_steps"][0]["succeeded_tier"] == "vision"

    # Saved JSON on disk has the healed locator
    reloaded = compiler.load(tmp_path / "submit-form.json")
    assert reloaded.steps[0].locators.ax_name == "Save & Continue"
    assert reloaded.heal_count == 1

    # Second replay: healed primary AX locator succeeds immediately on first try!
    order.clear()
    r2 = compiler.replay(reloaded, resolvers)
    assert r2["succeeded"] is True
    assert r2["heal_count"] == 1
    assert r2["success_count"] == 2
    assert order == ["ax:Save & Continue"]


def test_skill_replay_self_heals_when_fallback_returns_no_new_ax_metadata():
    compiler = SkillCompiler()
    skill = CompiledSkill(
        name="dismiss-banner",
        description="Dismisses cookie popup",
        domain_or_app="news.example",
        steps=[
            CompiledStep(
                id="reject",
                action="click",
                locators=LocatorChain(
                    ax_role="button",
                    ax_name="Legacy Reject",
                    css_selector=".consent-reject",
                    visual_description="Reject all button",
                ),
            )
        ],
    )

    tiers_tried: list[str] = []

    def broken_ax(step: CompiledStep) -> bool:
        tiers_tried.append("ax")
        raise LookupError("AX node disappeared")

    def working_css_text(step: CompiledStep, payload: dict[str, Any]) -> bool:
        tiers_tried.append("css_text")
        return True

    r1 = compiler.replay(skill, {"ax": broken_ax, "css/text": working_css_text})
    assert r1["succeeded"] is True
    assert skill.heal_count == 1
    assert tiers_tried == ["ax", "css_text"]
    # Broken AX fields were cleared so css/text is now primary
    assert skill.steps[0].locators.ax_name is None
    assert skill.steps[0].locators.css_selector == ".consent-reject"

    tiers_tried.clear()
    r2 = compiler.replay(skill, {"ax": broken_ax, "css/text": working_css_text})
    assert r2["succeeded"] is True
    assert skill.heal_count == 1
    assert tiers_tried == ["css_text"]


def test_skill_replay_with_action_verifier_triggers_fallback_and_heals():
    before, after, _ = _make_synthetic_button_pair()
    gate = FakeGate(_make_gate_response("succeeded", 0.95, p_retry=0.02))
    verifier = ActionVerifier(gate=gate)
    compiler = SkillCompiler()

    skill = CompiledSkill(
        name="verified-checkout",
        description="Checkout with post-action verification",
        domain_or_app="shop.example",
        steps=[
            CompiledStep(
                id="submit",
                action="click",
                locators=LocatorChain(
                    ax_role="button",
                    ax_name="Stale Submit",
                    visual_description="blue Submit Order button",
                ),
                expected_effect="Green confirmation banner appears",
            )
        ],
    )

    # AX returns ok=True but screen didn't change (before -> before -> fast-path rejects!);
    # Vision clicks the right spot (before -> after -> verifier approves!)
    r = compiler.replay(
        skill,
        resolvers={
            "ax": lambda step: {"ok": True, "before_img": before, "after_img": before.copy()},
            "vision": lambda step: {
                "ok": True,
                "before_img": before,
                "after_img": after,
                "ax_role": "button",
                "ax_name": "Submit Order",
            },
        },
        verifier=verifier,
    )
    assert r["succeeded"] is True
    assert r["heal_count"] == 1
    assert skill.steps[0].locators.ax_name == "Submit Order"
    assert r["step_results"][0]["tier_used"] == "vision"
    assert r["step_results"][0]["attempts"][0]["ok"] is False


def test_skill_replay_stops_on_unrecoverable_step():
    compiler = SkillCompiler()
    skill = CompiledSkill(
        name="two-step-fail",
        description="Fails on step 1",
        domain_or_app="example.com",
        steps=[
            CompiledStep(
                id="s1",
                action="click",
                locators=LocatorChain(ax_name="Missing", visual_description="missing icon"),
            ),
            CompiledStep(
                id="s2",
                action="click",
                locators=LocatorChain(ax_name="Never Reached"),
            ),
        ],
    )

    report = compiler.replay(
        skill,
        resolvers={"ax": lambda step: False, "vision": lambda step: False},
    )
    assert report["succeeded"] is False
    assert report["failed_step_id"] == "s1"
    assert report["steps_completed"] == 0
    assert skill.success_count == 0
    assert skill.heal_count == 0
