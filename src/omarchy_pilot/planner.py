"""
Fast-mode System-2 Planner over OpenRouter.
Supports:
  - `openai/gpt-6.2-sol` (reasoning.effort = "low")
  - `google/gemini-4-neon` (reasoning.effort = "minimal")

Provides two planning modes:
  1. `plan_route`: plans a multi-step UI route ONCE up front for System-1 execution.
  2. `plan_annotations`: analyzes the live screen and selects 2–4 key points to
     highlight with boxes + concise explanatory callouts for guided walkthroughs.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from PIL import Image

from .decisions import encode_image_jpeg

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

PLANNER_PRESETS = {
    "gpt-6.2-sol": {
        "model": "openai/gpt-6.2-sol",
        "reasoning": {"effort": "low"},
    },
    "gemini-4-neon": {
        "model": "google/gemini-4-neon",
        "reasoning": {"effort": "minimal"},
    },
}

ROUTE_SYSTEM_PROMPT = """You are a fast System-2 UI route planner for a Linux (Omarchy/Hyprland) computer-control agent.
You will see a screenshot of the current screen and a user goal.
A fast System-1 visual decision model will execute your route step-by-step by:
  1. Checking each step's `precondition` (yes/no visual check).
  2. Finding the exact bounding box of `target` (a concrete, visually unambiguous UI element on screen).
  3. Moving the cursor to the box center and clicking (and optionally typing text or pressing a key).
  4. Checking `postcondition` (yes/no visual check) to confirm the step worked.

Rules:
- Return ONLY a JSON object with keys: `summary` (string) and `steps` (array).
- Keep steps minimal and atomic.
- Every `target` must describe a visually distinct element (label text, color, region).
- Every `precondition` and `postcondition` must have `question`, `true`, and `false` strings with concrete visual definitions.
- Allowed `action` values: `"click"`, `"double_click"`, `"click_and_type"`, `"key"`, `"scroll"`.
  For `"click_and_type"`, set `"submit": true` if pressing Return right after typing is needed.
- Output schema:
{
  "summary": "short plan overview",
  "steps": [
    {
      "id": "step_1",
      "action": "click",
      "target": "visual description of clickable element",
      "text": null,
      "submit": false,
      "key": null,
      "note": "Short human-readable explanation of why this step is taken",
      "precondition": {
        "question": "Is ... visible?",
        "true": "Concrete visual condition when true.",
        "false": "Concrete visual condition when false."
      },
      "postcondition": {
        "question": "Did ... happen?",
        "true": "Concrete visual condition after step succeeds.",
        "false": "Concrete visual condition if step did not take effect."
      }
    }
  ]
}
"""

ANNOTATE_SYSTEM_PROMPT = """You are a live visual tutor for an Omarchy Linux desktop walkthrough.
You will see a screenshot and a topic or question to explain to the user.
Select 2 to 4 visually distinct key elements visible on screen right now so our fast System-1
box-grounding model can draw glowing highlight boxes directly around each one on the live desktop,
paired with crisp explanatory text callouts.

Return ONLY valid JSON:
{
  "headline": "Short title for the walkthrough card",
  "overview": "2-3 sentence summary explaining what is shown on screen",
  "callouts": [
    {
      "id": "c1",
      "title": "Short 2-5 word badge title",
      "target": "Visually unambiguous description of the exact visible section/card/box/heading/map item to box on screen",
      "explanation": "1-2 clear sentences explaining this highlighted point to the user.",
      "color": "#58a6ff"
    }
  ]
}
Use distinct accent hex colors from: ["#3B82F6", "#10B981", "#F59E0B", "#A855F7"].
"""


@dataclass
class PlanResult:
    summary: str
    steps: list[dict[str, Any]]
    model: str
    latency_ms: float
    cost_usd: float
    raw: dict[str, Any]


@dataclass
class AnnotationPlan:
    headline: str
    overview: str
    callouts: list[dict[str, Any]]
    model: str
    latency_ms: float
    cost_usd: float
    raw: dict[str, Any]


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if m:
        text = m.group(1)
    return json.loads(text)


def _call_chat(
    api_key: str,
    planner_key: str,
    system_prompt: str,
    user_text: str,
    img: Image.Image,
    max_tokens: int = 2048,
) -> tuple[dict[str, Any], dict[str, Any], float, float]:
    preset = PLANNER_PRESETS.get(planner_key)
    if preset is None:
        preset = {"model": planner_key, "reasoning": {"effort": "low"}}

    _, data_url = encode_image_jpeg(img, max_width=1280, quality=82)
    payload = {
        "model": preset["model"],
        "reasoning": preset["reasoning"],
        "temperature": 0,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ],
    }

    t0 = time.perf_counter()
    req = urllib.request.Request(
        OPENROUTER_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://omarchy.local/omarchy-pilot",
            "X-Title": "omarchy-pilot",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as r:
            body = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Planner HTTP {e.code}: {e.read().decode('utf-8', errors='replace')}") from e

    ms = (time.perf_counter() - t0) * 1000.0
    content = body["choices"][0]["message"]["content"]
    parsed = _extract_json(content)
    cost = float(body.get("usage", {}).get("cost", 0.0) or 0.0)
    return parsed, body, ms, cost


def plan_route(
    api_key: str,
    planner_key: str,
    img: Image.Image,
    goal: str,
    context_note: str | None = None,
) -> PlanResult:
    user_text = f"Goal: {goal}\nScreen size: {img.width}x{img.height}."
    if context_note:
        user_text += f"\nContext / replan reason: {context_note}"
    parsed, body, ms, cost = _call_chat(api_key, planner_key, ROUTE_SYSTEM_PROMPT, user_text, img)
    return PlanResult(
        summary=parsed.get("summary", ""),
        steps=parsed.get("steps", []),
        model=body.get("model", planner_key),
        latency_ms=ms,
        cost_usd=cost,
        raw=body,
    )


def plan_annotations(
    api_key: str,
    planner_key: str,
    img: Image.Image,
    topic: str,
) -> AnnotationPlan:
    user_text = f"Topic / walkthrough focus: {topic}\nScreen size: {img.width}x{img.height}."
    parsed, body, ms, cost = _call_chat(api_key, planner_key, ANNOTATE_SYSTEM_PROMPT, user_text, img)
    return AnnotationPlan(
        headline=parsed.get("headline", topic),
        overview=parsed.get("overview", ""),
        callouts=parsed.get("callouts", []),
        model=body.get("model", planner_key),
        latency_ms=ms,
        cost_usd=cost,
        raw=body,
    )
