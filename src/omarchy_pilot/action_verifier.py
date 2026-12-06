"""
Closed-Loop Post-Action Verifier for Omarchy Pilot (Track T4).

Verifies whether an executed UI action achieved its expected effect using:
  1. Fast deterministic pixel-delta + accessibility-tree diff short-circuit
     (zero API calls when both signals show zero observable change).
  2. Multimodal `gemini-decision-1` verification via `GeminiDecisionGateClient.call_raw`
     on a labeled side-by-side BEFORE | AFTER image + concise action context.
  3. Bounded zoom-loupe auto-retry loop (`run_with_verification`) that retries only
     when the action had no effect (or unclear + retry recommended), never blindly
     retrying on an unexpected state transition.

Follows all 5 rules of the `decision-models` skill (0 findings under `decision_lint.py --strict`):
  - `action_outcome` (`choice`) has an explicit exit option (`unclear`) routed safely.
  - `needs_retry` (`noul`) uses positive phrasing with inline definitions.
  - Minimal structured context sent; numeric thresholds and retry policy live in Python.
  - Never silently falls back across backends or to mocks when a live gate call fails.
"""
from __future__ import annotations

import base64
import difflib
import inspect
import io
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Literal

from PIL import Image, ImageChops, ImageDraw, ImageStat

from .decision_gates import GeminiDecisionGateClient

try:
    import numpy as _np
except ImportError:  # pragma: no cover - Pillow fallback
    _np = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Atomic decision-model questions (linted with decision_lint.py --strict: 0 findings)
# ---------------------------------------------------------------------------

ACTION_VERIFY_QUESTIONS: dict[str, Any] = {
    "action_outcome": {
        "type": "choice",
        "instructions": (
            "Compare the BEFORE (left) and AFTER (right) desktop screenshots against the "
            "executed UI action and expected effect. Which outcome occurred?"
        ),
        "criteria": {
            "succeeded": (
                "The AFTER screenshot visibly shows the expected effect of the UI action "
                "(such as an activated button, toggled switch, opened menu or dialog, "
                "navigated page, entered text, or dismissed popup)."
            ),
            "no_effect": (
                "The AFTER screenshot appears identical to BEFORE in the target area, "
                "meaning the action missed its target or produced zero observable UI change."
            ),
            "unexpected_state": (
                "The screen visibly changed into a different state than expected "
                "(such as an error dialog, wrong link, accidental close, or unrelated focus jump)."
            ),
            "unclear": (
                "The outcome is unclear or ambiguous from the screenshots and fits none of "
                "the options above (such as a transient loading frame or occluded target)."
            ),
        },
    },
    "needs_retry": {
        "type": "noul",
        "instructions": (
            "Should the agent retry the UI action with tighter visual targeting "
            "(counts as yes when the target control stays unactivated on screen after a miss, "
            "rather than when the expected effect already happened or a blocking error appeared)?"
        ),
    },
}

OUTCOME_CLASSES: tuple[str, ...] = ("succeeded", "no_effect", "unexpected_state", "unclear")
OutcomeClass = Literal["succeeded", "no_effect", "unexpected_state", "unclear"]

# Starting cutoffs (calibrate on labeled verification traces before tightening).
DEFAULT_VERIFY_CUTOFFS: dict[str, float] = {
    "action_outcome": 0.60,
    "needs_retry": 0.60,
}

# Fast deterministic zero-change cutoff: below this mean L1 RGB delta with no AX change,
# skip the decision-model call and immediately report `no_effect`.
DEFAULT_PIXEL_ZERO_THRESHOLD = 0.002


# ---------------------------------------------------------------------------
# Frozen cross-track VerificationResult contract
# ---------------------------------------------------------------------------

@dataclass
class VerificationResult:
    """Structured outcome of a closed-loop post-action verification check."""

    succeeded: bool
    outcome_class: OutcomeClass
    confidence: float
    pixel_delta: float
    ax_changed: bool
    reason: str
    retries_used: int = 0
    latency_ms: float = 0.0
    needs_retry: bool = False
    needs_retry_prob: float = 0.0
    raw_answers: dict[str, Any] = field(default_factory=dict)
    model: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Fast RGB pixel-delta math & image preparation
# ---------------------------------------------------------------------------

def _mean_l1_rgb_delta(a: Image.Image, b: Image.Image) -> float:
    """Return normalized mean L1 RGB delta in [0.0, 1.0] for two same-sized RGB images."""
    if a.width == 0 or a.height == 0:
        return 0.0
    if _np is not None:
        arr_a = _np.asarray(a, dtype=_np.int16)
        arr_b = _np.asarray(b, dtype=_np.int16)
        return float(_np.abs(arr_a - arr_b).mean() / 255.0)
    diff = ImageChops.difference(a, b)
    stat = ImageStat.Stat(diff)
    return float(sum(stat.mean) / (len(stat.mean) * 255.0))


def _clamp_bbox(
    bbox: tuple[int, int, int, int],
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    """Convert `(x, y, w, h)` to clamped PIL `(left, top, right, bottom)` or None if empty."""
    x, y, w, h = (int(round(v)) for v in bbox)
    if w <= 0 or h <= 0 or width <= 0 or height <= 0:
        return None
    left = max(0, min(x, width))
    top = max(0, min(y, height))
    right = max(0, min(x + w, width))
    bottom = max(0, min(y + h, height))
    if right <= left or bottom <= top:
        return None
    return (left, top, right, bottom)


def compute_pixel_deltas(
    before: Image.Image,
    after: Image.Image,
    bbox: tuple[int, int, int, int] | None = None,
) -> tuple[float, float]:
    """
    Compute `(region_delta, full_frame_delta)` as normalized mean L1 RGB differences in `[0.0, 1.0]`.

    `bbox` uses `(x, y, w, h)` in image pixel coordinates (matching `AXNode.bbox`).
    When `bbox` is None or out of bounds, `region_delta == full_frame_delta`.
    """
    before_rgb = before.convert("RGB")
    after_rgb = after.convert("RGB")
    if after_rgb.size != before_rgb.size:
        after_rgb = after_rgb.resize(before_rgb.size, Image.Resampling.BILINEAR)

    full_delta = _mean_l1_rgb_delta(before_rgb, after_rgb)
    if bbox is None:
        return full_delta, full_delta

    box = _clamp_bbox(bbox, before_rgb.width, before_rgb.height)
    if box is None:
        return full_delta, full_delta

    region_delta = _mean_l1_rgb_delta(before_rgb.crop(box), after_rgb.crop(box))
    return region_delta, full_delta


def compute_region_pixel_delta(
    before: Image.Image,
    after: Image.Image,
    bbox: tuple[int, int, int, int] | None = None,
) -> float:
    """
    Compute fast normalized mean L1 pixel delta in `[0.0, 1.0]` over the cropped target region
    and full frame, returning `max(region_delta, full_frame_delta)` so neither localized button
    flips on large monitors nor global page navigations outside `bbox` are diluted.
    """
    region_delta, full_delta = compute_pixel_deltas(before, after, bbox=bbox)
    return max(region_delta, full_delta)


def _extract_ax_text(summary: Any) -> str:
    """Normalize an AX summary string or `AXSnapshot`-like object into plain text."""
    if summary is None:
        return ""
    if hasattr(summary, "to_compact_text") and callable(summary.to_compact_text):
        return str(summary.to_compact_text() or "")
    return str(summary)


def _compute_ax_diff(before_ax: Any, after_ax: Any, max_chars: int = 500) -> tuple[bool, str]:
    """Return `(ax_changed, concise_diff)` comparing before/after accessibility summaries."""
    raw_before = _extract_ax_text(before_ax)
    raw_after = _extract_ax_text(after_ax)
    norm_before = " ".join(raw_before.split())
    norm_after = " ".join(raw_after.split())
    if norm_before == norm_after:
        return False, ""

    before_lines = [ln.strip() for ln in raw_before.splitlines() if ln.strip()]
    after_lines = [ln.strip() for ln in raw_after.splitlines() if ln.strip()]
    diff_lines = [
        ln
        for ln in difflib.unified_diff(before_lines, after_lines, n=0, lineterm="")
        if (ln.startswith("+") or ln.startswith("-"))
        and not ln.startswith("+++")
        and not ln.startswith("---")
    ]
    snippet = "\n".join(diff_lines)
    if not snippet:
        snippet = f"- {norm_before[:200]}\n+ {norm_after[:200]}"
    return True, snippet[:max_chars]


def build_before_after_composite(
    before_img: Image.Image,
    after_img: Image.Image,
    bbox: tuple[int, int, int, int] | None = None,
    *,
    max_panel_width: int = 640,
) -> Image.Image:
    """
    Build a labeled side-by-side BEFORE (left) | AFTER (right) composite image for `gemini-decision-1`.

    When `bbox` is provided on a large frame, crops a generous contextual window around `bbox`
    so the acted-upon control and immediate UI feedback remain crisp and legible.
    """
    b_rgb = before_img.convert("RGB")
    a_rgb = after_img.convert("RGB")
    if a_rgb.size != b_rgb.size:
        a_rgb = a_rgb.resize(b_rgb.size, Image.Resampling.BILINEAR)

    if bbox is not None:
        box = _clamp_bbox(bbox, b_rgb.width, b_rgb.height)
        if box is not None and (b_rgb.width > max_panel_width or b_rgb.height > max_panel_width):
            left, top, right, bottom = box
            bw = right - left
            bh = bottom - top
            pad_x = max(160, bw * 2)
            pad_y = max(120, bh * 2)
            crop_box = (
                max(0, left - pad_x),
                max(0, top - pad_y),
                min(b_rgb.width, right + pad_x),
                min(b_rgb.height, bottom + pad_y),
            )
            b_rgb = b_rgb.crop(crop_box)
            a_rgb = a_rgb.crop(crop_box)

    if b_rgb.width > max_panel_width:
        ratio = max_panel_width / b_rgb.width
        new_size = (max_panel_width, max(1, int(round(b_rgb.height * ratio))))
        b_rgb = b_rgb.resize(new_size, Image.Resampling.LANCZOS)
        a_rgb = a_rgb.resize(new_size, Image.Resampling.LANCZOS)

    header_h = 24
    divider_w = 4
    panel_w, panel_h = b_rgb.size
    canvas = Image.new("RGB", (panel_w * 2 + divider_w, panel_h + header_h), (24, 24, 28))
    canvas.paste(b_rgb, (0, header_h))
    canvas.paste(a_rgb, (panel_w + divider_w, header_h))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle((panel_w, 0, panel_w + divider_w - 1, panel_h + header_h - 1), fill=(220, 220, 230))
    draw.text((8, 6), "BEFORE", fill=(255, 255, 255))
    draw.text((panel_w + divider_w + 8, 6), "AFTER", fill=(160, 255, 180))
    return canvas


def _encode_jpeg_b64(img: Image.Image, quality: int = 85) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _invoke_loupe_retry(
    loupe_retry_fn: Callable[..., Any],
    attempt: int,
    last_verification: VerificationResult,
) -> Any:
    """Invoke `loupe_retry_fn` adapting cleanly to 0-, 1-, or 2-argument callables."""
    try:
        sig = inspect.signature(loupe_retry_fn)
        params = list(sig.parameters.values())
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        pos_params = [
            p
            for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if has_varargs or len(pos_params) >= 2:
            return loupe_retry_fn(attempt, last_verification)
        if len(pos_params) == 1:
            return loupe_retry_fn(attempt)
        return loupe_retry_fn()
    except (TypeError, ValueError):
        return loupe_retry_fn()


# ---------------------------------------------------------------------------
# Closed-loop ActionVerifier
# ---------------------------------------------------------------------------

class ActionVerifier:
    """
    Closed-loop post-action verifier combining deterministic pixel/AX short-circuiting
    with calibrated `gemini-decision-1` verification and zoom-loupe auto-retry.
    """

    def __init__(
        self,
        *,
        gate: GeminiDecisionGateClient | None = None,
        pixel_zero_threshold: float = DEFAULT_PIXEL_ZERO_THRESHOLD,
        cutoffs: dict[str, float] | None = None,
        timeout: float = 20.0,
    ) -> None:
        self.gate = gate
        self.pixel_zero_threshold = float(pixel_zero_threshold)
        self.cutoffs = {**DEFAULT_VERIFY_CUTOFFS, **(cutoffs or {})}
        self.timeout = float(timeout)

    def _resolve_gate(self, gate: GeminiDecisionGateClient | None) -> GeminiDecisionGateClient:
        if gate is not None:
            return gate
        if self.gate is None:
            self.gate = GeminiDecisionGateClient()
        return self.gate

    def verify(
        self,
        before_img: Image.Image,
        after_img: Image.Image,
        action_desc: str,
        expected_effect: str,
        before_ax_summary: Any = "",
        after_ax_summary: Any = "",
        bbox: tuple[int, int, int, int] | None = None,
        gate: GeminiDecisionGateClient | None = None,
    ) -> VerificationResult:
        """
        Verify whether `action_desc` achieved `expected_effect`.

        Fast-path: if `pixel_delta < pixel_zero_threshold` AND accessibility state did not change,
        returns `no_effect` immediately with 0 API calls.
        Otherwise calls `gemini-decision-1` via `gate.call_raw(...)` with a labeled BEFORE | AFTER
        composite image and concise action context.
        """
        t0 = time.perf_counter()
        pixel_delta = compute_region_pixel_delta(before_img, after_img, bbox=bbox)
        ax_changed, ax_diff_snippet = _compute_ax_diff(before_ax_summary, after_ax_summary)

        # Deterministic zero-change short-circuit (0 API calls)
        if pixel_delta < self.pixel_zero_threshold and not ax_changed:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return VerificationResult(
                succeeded=False,
                outcome_class="no_effect",
                confidence=0.99,
                pixel_delta=round(pixel_delta, 6),
                ax_changed=False,
                reason=(
                    f"Fast-path zero-change short-circuit: pixel_delta={pixel_delta:.5f} "
                    f"(< {self.pixel_zero_threshold}) and no accessibility change."
                ),
                retries_used=0,
                latency_ms=round(elapsed_ms, 2),
                needs_retry=True,
                needs_retry_prob=1.0,
                raw_answers={"short_circuit": "zero_change"},
                model="deterministic",
            )

        # Multimodal Gemini Decision 1 verification
        active_gate = self._resolve_gate(gate)
        composite = build_before_after_composite(before_img, after_img, bbox=bbox)
        img_b64 = _encode_jpeg_b64(composite)

        prompt_lines = [
            f"UI action executed: {(action_desc or '').strip()[:240]}",
            f"Expected effect: {(expected_effect or '').strip()[:240]}",
            f"Accessibility tree changed: {'yes' if ax_changed else 'no'}",
        ]
        if ax_changed and ax_diff_snippet:
            prompt_lines.append(f"Accessibility diff:\n{ax_diff_snippet}")

        input_blocks = [
            {"type": "text", "text": "\n".join(prompt_lines)},
            {"type": "image", "data": img_b64, "mime_type": "image/jpeg"},
        ]

        raw, api_ms = active_gate.call_raw(input_blocks, ACTION_VERIFY_QUESTIONS, timeout=self.timeout)
        total_ms = (time.perf_counter() - t0) * 1000.0

        answers = (raw or {}).get("answers") or {}
        outcome_ans = answers.get("action_outcome") or {}
        raw_choice = str(outcome_ans.get("choice") or "unclear")
        probs = outcome_ans.get("probabilities") or {}
        conf = float(outcome_ans.get("confidence", probs.get(raw_choice, 0.0)) or 0.0)

        retry_ans = answers.get("needs_retry") or {}
        p_retry = float(retry_ans.get("noul", 0.0) or 0.0)

        outcome_cutoff = float(self.cutoffs["action_outcome"])
        retry_cutoff = float(self.cutoffs["needs_retry"])

        if raw_choice not in OUTCOME_CLASSES:
            raw_choice = "unclear"

        # Calibrated policy gate in Python (rule 1 & rule 4: route `unclear` and low-conf safely)
        if raw_choice == "unclear" or conf < outcome_cutoff:
            outcome_class: OutcomeClass = "unclear"
            succeeded = False
            needs_retry = p_retry >= retry_cutoff
            if raw_choice == "unclear":
                reason = (
                    f"Decision gate judged outcome unclear "
                    f"(confidence={conf:.3f}, p_retry={p_retry:.3f}, api_ms={api_ms:.1f})."
                )
            else:
                reason = (
                    f"Low-confidence verdict routed to unclear "
                    f"(raw={raw_choice}, confidence={conf:.3f} < cutoff={outcome_cutoff:.2f}, "
                    f"p_retry={p_retry:.3f})."
                )
        else:
            outcome_class = raw_choice  # type: ignore[assignment]
            succeeded = outcome_class == "succeeded"
            needs_retry = (not succeeded) and (
                outcome_class == "no_effect" or p_retry >= retry_cutoff
            )
            reason = (
                f"Decision gate classified '{outcome_class}' "
                f"(confidence={conf:.3f}, p_retry={p_retry:.3f}, api_ms={api_ms:.1f})."
            )

        return VerificationResult(
            succeeded=succeeded,
            outcome_class=outcome_class,
            confidence=round(conf, 4),
            pixel_delta=round(pixel_delta, 6),
            ax_changed=ax_changed,
            reason=reason,
            retries_used=0,
            latency_ms=round(total_ms, 2),
            needs_retry=needs_retry,
            needs_retry_prob=round(p_retry, 4),
            raw_answers=answers,
            model=getattr(active_gate, "model", "gemini-decision-1"),
        )

    def run_with_verification(
        self,
        execute_fn: Callable[[], Any],
        capture_fn: Callable[[], Image.Image],
        action_desc: str,
        expected_effect: str,
        max_retries: int = 2,
        loupe_retry_fn: Callable[..., Any] | None = None,
        *,
        bbox: tuple[int, int, int, int] | None = None,
        gate: GeminiDecisionGateClient | None = None,
        ax_capture_fn: Callable[[], Any] | None = None,
        settle_s: float = 0.0,
    ) -> tuple[Any, VerificationResult]:
        """
        Execute `execute_fn`, verify the post-action state, and trigger `loupe_retry_fn`
        (or re-execute `execute_fn` if `loupe_retry_fn` is None) up to `max_retries` times
        whenever the action produces `no_effect` (or `unclear` with `needs_retry=True`).

        Never blindly retries on `unexpected_state`.
        """
        retries_cap = max(0, int(max_retries))
        before_img = capture_fn()
        before_ax = ax_capture_fn() if ax_capture_fn is not None else ""

        exec_result = execute_fn()
        if settle_s > 0:
            time.sleep(settle_s)

        after_img = capture_fn()
        after_ax = ax_capture_fn() if ax_capture_fn is not None else ""

        verification = self.verify(
            before_img,
            after_img,
            action_desc,
            expected_effect,
            before_ax_summary=before_ax,
            after_ax_summary=after_ax,
            bbox=bbox,
            gate=gate,
        )
        total_latency_ms = verification.latency_ms
        retries_used = 0

        while not verification.succeeded and retries_used < retries_cap:
            should_retry = verification.outcome_class == "no_effect" or (
                verification.outcome_class == "unclear" and verification.needs_retry
            )
            if not should_retry:
                break

            retries_used += 1
            before_img = after_img
            before_ax = after_ax

            if loupe_retry_fn is not None:
                exec_result = _invoke_loupe_retry(loupe_retry_fn, retries_used, verification)
            else:
                exec_result = execute_fn()

            if settle_s > 0:
                time.sleep(settle_s)

            after_img = capture_fn()
            after_ax = ax_capture_fn() if ax_capture_fn is not None else ""

            verification = self.verify(
                before_img,
                after_img,
                action_desc,
                expected_effect,
                before_ax_summary=before_ax,
                after_ax_summary=after_ax,
                bbox=bbox,
                gate=gate,
            )
            total_latency_ms += verification.latency_ms

        final_verification = replace(
            verification,
            retries_used=retries_used,
            latency_ms=round(total_latency_ms, 2),
        )
        return exec_result, final_verification
