"""
Trace-to-Skill Self-Healing Compiler for Omarchy Pilot (Track T4).

Distills verified System-2 interaction traces into deterministic, cached System-1 JSON skills
with multi-tier self-healing locators:
  1. Accessibility (`ax`: `ax_role` + `ax_name`)
  2. DOM/Text (`css` / `text`: `css_selector`, `text_anchor`)
  3. Visual (`vision`: `visual_description`)

During replay, each step tries locators strictly in priority order (`ax` -> `css/text` -> `vision`).
When the primary locator fails and a fallback locator succeeds (and passes optional post-action
verification), the compiler **self-heals** the skill in place by updating the primary locator and
incrementing `heal_count`.
"""
from __future__ import annotations

import inspect
import json
import os
import re
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

# Trace event types that represent observation/planning noise rather than executable UI steps.
_NON_ACTION_EVENTS = frozenset({
    "observe",
    "observation",
    "screenshot",
    "think",
    "thought",
    "plan",
    "noop",
    "wait",
    "verify",
    "audit",
    "log",
})

_SAFE_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _clean_opt_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _slugify_skill_name(name: str) -> str:
    raw = (name or "").strip().lower()
    slug = _SAFE_SLUG_RE.sub("-", raw).strip("-._")
    if not slug:
        raise ValueError(f"Invalid skill name: {name!r}")
    return slug[:96]


# ---------------------------------------------------------------------------
# Skill data contracts
# ---------------------------------------------------------------------------

@dataclass
class LocatorChain:
    """Ordered multi-modal locator specification for a single UI target."""

    ax_role: str | None = None
    ax_name: str | None = None
    css_selector: str | None = None
    text_anchor: str | None = None
    visual_description: str | None = None

    def has_ax(self) -> bool:
        return bool(self.ax_role or self.ax_name)

    def has_css(self) -> bool:
        return bool(self.css_selector)

    def has_text(self) -> bool:
        return bool(self.text_anchor)

    def has_vision(self) -> bool:
        return bool(self.visual_description)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> LocatorChain:
        d = data or {}
        return cls(
            ax_role=_clean_opt_str(d.get("ax_role") or d.get("role")),
            ax_name=_clean_opt_str(d.get("ax_name") or d.get("name")),
            css_selector=_clean_opt_str(d.get("css_selector") or d.get("selector") or d.get("css")),
            text_anchor=_clean_opt_str(d.get("text_anchor") or d.get("text") or d.get("label")),
            visual_description=_clean_opt_str(
                d.get("visual_description") or d.get("target_desc") or d.get("visual")
            ),
        )


@dataclass
class CompiledStep:
    """Single deterministic action step inside a compiled skill."""

    id: str
    action: str
    locators: LocatorChain
    expected_effect: str = ""
    timeout_s: float = 5.0
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "action": self.action,
            "locators": self.locators.to_dict(),
            "expected_effect": self.expected_effect,
            "timeout_s": float(self.timeout_s),
            "params": dict(self.params),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CompiledStep:
        if not isinstance(data, dict):
            raise ValueError("CompiledStep entry must be a dict")
        step_id = _clean_opt_str(data.get("id"))
        action = _clean_opt_str(data.get("action"))
        if not step_id or not action:
            raise ValueError(f"CompiledStep requires non-empty 'id' and 'action': {data!r}")
        raw_loc = data.get("locators")
        locators = raw_loc if isinstance(raw_loc, LocatorChain) else LocatorChain.from_dict(raw_loc)
        return cls(
            id=step_id,
            action=action,
            locators=locators,
            expected_effect=str(data.get("expected_effect") or ""),
            timeout_s=float(data.get("timeout_s", 5.0)),
            params=dict(data.get("params") or {}),
        )


@dataclass
class CompiledSkill:
    """Cached, self-healing System-1 skill distilled from a verified System-2 trace."""

    name: str
    description: str
    domain_or_app: str
    version: int = 1
    steps: list[CompiledStep] = field(default_factory=list)
    created_at: str = ""
    success_count: int = 0
    heal_count: int = 0

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = _utc_now_iso()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "domain_or_app": self.domain_or_app,
            "version": int(self.version),
            "steps": [step.to_dict() for step in self.steps],
            "created_at": self.created_at,
            "success_count": int(self.success_count),
            "heal_count": int(self.heal_count),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CompiledSkill:
        if not isinstance(data, dict):
            raise ValueError("CompiledSkill JSON payload must be an object")
        name = _clean_opt_str(data.get("name"))
        domain_or_app = _clean_opt_str(data.get("domain_or_app"))
        if not name or not domain_or_app:
            raise ValueError("CompiledSkill requires 'name' and 'domain_or_app'")
        raw_steps = data.get("steps")
        if not isinstance(raw_steps, list):
            raise ValueError("CompiledSkill 'steps' must be a list")
        return cls(
            name=name,
            description=str(data.get("description") or ""),
            domain_or_app=domain_or_app,
            version=int(data.get("version", 1)),
            steps=[CompiledStep.from_dict(s) for s in raw_steps],
            created_at=str(data.get("created_at") or _utc_now_iso()),
            success_count=int(data.get("success_count", 0)),
            heal_count=int(data.get("heal_count", 0)),
        )


# ---------------------------------------------------------------------------
# Internal helpers for trace distillation & self-healing replay
# ---------------------------------------------------------------------------

_TYPING_ACTIONS = frozenset({"type", "type_text", "fill", "input"})


def _extract_locators_from_event(event: dict[str, Any], action: str = "") -> LocatorChain:
    nested = event.get("locators") if isinstance(event.get("locators"), dict) else {}
    target = event.get("target") if isinstance(event.get("target"), dict) else {}
    ax_node = event.get("ax_node") if isinstance(event.get("ax_node"), dict) else {}
    is_typing = action.lower() in _TYPING_ACTIONS

    def pick(*keys: str, include_top_event: bool = True) -> str | None:
        sources = (nested, target, ax_node, event) if include_top_event else (nested, target, ax_node)
        for src in sources:
            for k in keys:
                val = _clean_opt_str(src.get(k))
                if val is not None:
                    return val
        return None

    visual = pick("visual_description", "target_desc", "visual", "description")
    if visual is None and isinstance(event.get("target"), str):
        visual = _clean_opt_str(event.get("target"))

    # For typing events, top-level event["text"] is the text payload to type, not a UI label anchor.
    text_anchor = (
        pick("text_anchor", "label") or pick("text", include_top_event=False)
        if is_typing
        else pick("text_anchor", "text", "label")
    )

    return LocatorChain(
        ax_role=pick("ax_role", "role"),
        ax_name=pick("ax_name", "name"),
        css_selector=pick("css_selector", "selector", "css"),
        text_anchor=text_anchor,
        visual_description=visual,
    )


def _extract_params_from_event(event: dict[str, Any], action: str = "") -> dict[str, Any]:
    params: dict[str, Any] = {}
    if isinstance(event.get("params"), dict):
        params.update(event["params"])
    for key in ("type_text", "input_text", "value", "key", "keys", "hotkey", "delta", "url", "submit"):
        if key in event and key not in params and event[key] is not None:
            params[key] = event[key]
    if action.lower() in _TYPING_ACTIONS and event.get("text") is not None:
        params.setdefault("type_text", event["text"])
        params.setdefault("text", event["text"])
    return params


def _invoke_resolver(
    resolver: Callable[..., Any],
    step: CompiledStep,
    locator_payload: Any,
) -> Any:
    """Call `resolver(step, locator_payload)` or `resolver(step)` based on its signature."""
    try:
        sig = inspect.signature(resolver)
        params = list(sig.parameters.values())
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        pos_params = [
            p
            for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if has_varargs or len(pos_params) >= 2:
            return resolver(step, locator_payload)
        if len(pos_params) == 1:
            return resolver(step)
        return resolver()
    except (TypeError, ValueError):
        return resolver(step, locator_payload)


def _resolver_result_succeeded(result: Any) -> bool:
    if result is None or result is False:
        return False
    if isinstance(result, bool):
        return result
    if isinstance(result, dict):
        for flag in ("succeeded", "ok", "found", "success"):
            if flag in result:
                return bool(result[flag])
        return not bool(result.get("error"))
    if hasattr(result, "succeeded"):
        return bool(result.succeeded)
    return True


def _extract_healed_fields(result: Any) -> dict[str, str]:
    """Extract refreshed locator fields returned by a fallback resolver (if any)."""
    if not isinstance(result, dict):
        return {}
    sources: list[dict[str, Any]] = []
    for nested_key in ("healed_locator", "healed_locators", "locators", "ax", "locator"):
        sub = result.get(nested_key)
        if isinstance(sub, dict):
            sources.append(sub)
    sources.append(result)

    key_map = {
        "ax_role": ("ax_role", "role"),
        "ax_name": ("ax_name", "name"),
        "css_selector": ("css_selector", "selector", "css"),
        "text_anchor": ("text_anchor", "text", "label"),
        "visual_description": ("visual_description", "visual"),
    }
    updates: dict[str, str] = {}
    for field_name, aliases in key_map.items():
        for src in sources:
            for alias in aliases:
                val = _clean_opt_str(src.get(alias))
                if val is not None:
                    updates[field_name] = val
                    break
            if field_name in updates:
                break
    return updates


def _apply_self_heal(
    locators: LocatorChain,
    failed_tiers: list[str],
    succeeded_tier: str,
    fallback_result: Any,
) -> bool:
    """
    Update `locators` in place when a primary locator failed and a fallback succeeded.

    1. If `fallback_result` reports refreshed locator fields (e.g. a renamed `ax_name` or new
       `css_selector`), write those directly into `locators`.
    2. Otherwise, demote/clear the broken primary locator field(s) (or refresh `ax_name` from a
       working `text_anchor` if `ax` failed and `text` did not) so future replays resolve directly
       on the working tier without stalling on stale selectors.
    """
    before = locators.to_dict()
    updates = _extract_healed_fields(fallback_result)

    if updates:
        for attr, value in updates.items():
            setattr(locators, attr, value)
        # If AX failed and the fallback didn't supply a new AX locator, clear stale AX values
        # so the newly healed tier becomes primary instead of retrying dead AX fields forever.
        if "ax" in failed_tiers and "ax_role" not in updates and "ax_name" not in updates:
            locators.ax_role = None
            locators.ax_name = None
        if "css" in failed_tiers and "css_selector" not in updates:
            locators.css_selector = None
        if "text" in failed_tiers and "text_anchor" not in updates:
            locators.text_anchor = None
    else:
        for tier in failed_tiers:
            if tier == "ax":
                locators.ax_role = None
                locators.ax_name = None
            elif tier == "css":
                locators.css_selector = None
            elif tier == "text":
                locators.text_anchor = None
            elif tier == "css_text":
                locators.css_selector = None
                locators.text_anchor = None

    return locators.to_dict() != before


def _build_tier_plan(
    locators: LocatorChain,
    resolvers: dict[str, Callable[..., Any]],
) -> list[tuple[str, Callable[..., Any], Any]]:
    """
    Build ordered `(tier_name, resolver_fn, payload)` attempts for a step:
      `ax` -> `css` / `text` (or combined `css_text` / `css/text`) -> `vision`.
    """
    plan: list[tuple[str, Callable[..., Any], Any]] = []

    if locators.has_ax() and "ax" in resolvers:
        plan.append((
            "ax",
            resolvers["ax"],
            {"ax_role": locators.ax_role, "ax_name": locators.ax_name},
        ))

    combined_css_text_fn = resolvers.get("css_text") or resolvers.get("css/text")
    used_combined = False

    if locators.has_css():
        if "css" in resolvers:
            plan.append(("css", resolvers["css"], locators.css_selector))
        elif combined_css_text_fn is not None:
            plan.append((
                "css_text",
                combined_css_text_fn,
                {"css_selector": locators.css_selector, "text_anchor": locators.text_anchor},
            ))
            used_combined = True

    if locators.has_text():
        if "text" in resolvers:
            plan.append(("text", resolvers["text"], locators.text_anchor))
        elif combined_css_text_fn is not None and not used_combined:
            plan.append((
                "css_text",
                combined_css_text_fn,
                {"css_selector": locators.css_selector, "text_anchor": locators.text_anchor},
            ))

    if locators.has_vision() and "vision" in resolvers:
        plan.append(("vision", resolvers["vision"], locators.visual_description))

    return plan


def _verify_step_outcome(
    verifier: Any,
    step: CompiledStep,
    resolver_result: Any,
    before_img: Any,
    after_img: Any,
) -> tuple[bool, Any]:
    """Run optional post-action verifier (ActionVerifier or plain callable)."""
    if verifier is None:
        return True, None

    if hasattr(verifier, "verify") and callable(verifier.verify):
        b_img = before_img
        a_img = after_img
        b_ax = ""
        a_ax = ""
        bbox = None
        if isinstance(resolver_result, dict):
            b_img = b_img if b_img is not None else resolver_result.get("before_img")
            a_img = a_img if a_img is not None else resolver_result.get("after_img")
            b_ax = resolver_result.get("before_ax_summary", "")
            a_ax = resolver_result.get("after_ax_summary", "")
            bbox = resolver_result.get("bbox")
        if b_img is not None and a_img is not None:
            vres = verifier.verify(
                b_img,
                a_img,
                action_desc=f"{step.action} ({step.id})",
                expected_effect=step.expected_effect or f"{step.action} succeeds",
                before_ax_summary=b_ax,
                after_ax_summary=a_ax,
                bbox=bbox,
            )
            return bool(vres.succeeded), vres.to_dict() if hasattr(vres, "to_dict") else vres

    if callable(verifier):
        out = verifier(step, resolver_result)
        if hasattr(out, "succeeded"):
            return bool(out.succeeded), out.to_dict() if hasattr(out, "to_dict") else out
        return bool(out), out

    return True, None


# ---------------------------------------------------------------------------
# SkillCompiler
# ---------------------------------------------------------------------------

class SkillCompiler:
    """Compiles raw System-2 traces into cached, self-healing System-1 skills."""

    def compile_trace(
        self,
        name: str,
        domain_or_app: str,
        trace_events: list[dict[str, Any]],
        *,
        description: str = "",
    ) -> CompiledSkill:
        """
        Distill a raw System-2 trace into a deterministic `CompiledSkill`.

        - Drops non-action observation/thinking events and failed (`succeeded=False`) attempts.
        - Extracts multi-tier `LocatorChain` (`ax_role`, `ax_name`, `css_selector`,
          `text_anchor`, `visual_description`) per step.
        - Deduplicates consecutive identical no-op repeats.
        """
        clean_name = _clean_opt_str(name)
        clean_domain = _clean_opt_str(domain_or_app)
        if not clean_name:
            raise ValueError("Skill name must be non-empty")
        if not clean_domain:
            raise ValueError("domain_or_app must be non-empty")

        compiled_steps: list[CompiledStep] = []
        last_signature: tuple[str, dict[str, Any], dict[str, Any]] | None = None

        for raw_event in trace_events or []:
            if not isinstance(raw_event, dict):
                continue

            # Skip explicitly failed or unverified retry attempts
            if raw_event.get("succeeded") is False or raw_event.get("verified") is False:
                continue

            action = _clean_opt_str(raw_event.get("action") or raw_event.get("op") or raw_event.get("type"))
            if not action or action.lower() in _NON_ACTION_EVENTS:
                continue

            locators = _extract_locators_from_event(raw_event, action=action)
            params = _extract_params_from_event(raw_event, action=action)

            # Deduplicate identical consecutive actions (e.g. duplicate log emissions)
            sig = (action.lower(), locators.to_dict(), params)
            if sig == last_signature:
                continue
            last_signature = sig

            step_idx = len(compiled_steps) + 1
            step_id = _clean_opt_str(raw_event.get("id")) or f"step_{step_idx}"
            label = (
                locators.ax_name
                or locators.text_anchor
                or locators.visual_description
                or locators.css_selector
                or action
            )
            expected_effect = str(
                raw_event.get("expected_effect")
                or raw_event.get("effect")
                or f"{action} on '{label}' takes effect"
            ).strip()
            timeout_s = max(0.5, float(raw_event.get("timeout_s", 5.0)))

            compiled_steps.append(
                CompiledStep(
                    id=step_id,
                    action=action,
                    locators=locators,
                    expected_effect=expected_effect,
                    timeout_s=timeout_s,
                    params=params,
                )
            )

        skill_desc = description.strip() or (
            f"Compiled {len(compiled_steps)}-step self-healing skill for {clean_domain}"
        )
        return CompiledSkill(
            name=clean_name,
            description=skill_desc,
            domain_or_app=clean_domain,
            version=1,
            steps=compiled_steps,
            created_at=_utc_now_iso(),
            success_count=0,
            heal_count=0,
        )

    def save(self, skill: CompiledSkill, directory: str | Path) -> Path:
        """Atomically persist `skill` as `<slug>.json` inside `directory`."""
        target_dir = Path(directory)
        target_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{_slugify_skill_name(skill.name)}.json"
        target_path = target_dir / filename

        payload = json.dumps(skill.to_dict(), indent=2, sort_keys=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(dir=str(target_dir), prefix=f".{filename}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, target_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return target_path

    def load(self, path: str | Path) -> CompiledSkill:
        """Load and validate a `CompiledSkill` from a JSON file."""
        file_path = Path(path)
        raw_text = file_path.read_text(encoding="utf-8")
        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid skill JSON in {file_path}: {exc}") from exc
        return CompiledSkill.from_dict(data)

    def replay(
        self,
        skill: CompiledSkill,
        resolvers: dict[str, Callable[..., Any]],
        verifier: Any = None,
        *,
        capture_fn: Callable[[], Any] | None = None,
        save_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """
        Replay `skill` step-by-step using `resolvers` in priority order (`ax` -> `css/text` -> `vision`).

        When the primary locator fails and a fallback locator succeeds (and passes optional
        `verifier`), self-heals the step's primary locator in place and increments `skill.heal_count`.
        Increments `skill.success_count` when all steps succeed.
        """
        t0 = time.perf_counter()
        step_results: list[dict[str, Any]] = []
        healed_steps: list[dict[str, Any]] = []
        failed_step_id: str | None = None

        for step in skill.steps:
            plan = _build_tier_plan(step.locators, resolvers)
            attempts: list[dict[str, Any]] = []
            failed_tiers: list[str] = []
            step_succeeded = False
            tier_used: str | None = None
            last_error: str | None = None
            last_verification: Any = None
            winning_result: Any = None

            if not plan:
                last_error = "No matching locator tier available in resolvers"
            else:
                for tier_name, resolver_fn, payload in plan:
                    before_img = capture_fn() if capture_fn is not None else None
                    try:
                        res = _invoke_resolver(resolver_fn, step, payload)
                    except Exception as exc:
                        failed_tiers.append(tier_name)
                        last_error = f"{tier_name} raised {type(exc).__name__}: {exc}"
                        attempts.append({"tier": tier_name, "ok": False, "error": last_error})
                        continue

                    if not _resolver_result_succeeded(res):
                        failed_tiers.append(tier_name)
                        last_error = f"{tier_name} resolver returned failure"
                        attempts.append({"tier": tier_name, "ok": False, "error": last_error})
                        continue

                    after_img = capture_fn() if capture_fn is not None else None
                    verified_ok, verification_info = _verify_step_outcome(
                        verifier, step, res, before_img, after_img
                    )
                    last_verification = verification_info
                    if not verified_ok:
                        failed_tiers.append(tier_name)
                        last_error = f"{tier_name} failed post-action verification"
                        attempts.append({
                            "tier": tier_name,
                            "ok": False,
                            "error": last_error,
                            "verification": verification_info,
                        })
                        continue

                    step_succeeded = True
                    tier_used = tier_name
                    winning_result = res
                    attempts.append({
                        "tier": tier_name,
                        "ok": True,
                        "verification": verification_info,
                    })
                    break

            healed = False
            if step_succeeded and failed_tiers and tier_used is not None:
                old_loc = step.locators.to_dict()
                _apply_self_heal(step.locators, failed_tiers, tier_used, winning_result)
                skill.heal_count += 1
                healed = True
                healed_steps.append({
                    "step_id": step.id,
                    "failed_tiers": list(failed_tiers),
                    "succeeded_tier": tier_used,
                    "old_locators": old_loc,
                    "new_locators": step.locators.to_dict(),
                })

            step_results.append({
                "step_id": step.id,
                "action": step.action,
                "succeeded": step_succeeded,
                "tier_used": tier_used,
                "attempts": attempts,
                "healed": healed,
                "verification": last_verification,
                "error": None if step_succeeded else last_error,
            })

            if not step_succeeded:
                failed_step_id = step.id
                break

        all_succeeded = failed_step_id is None
        if all_succeeded:
            skill.success_count += 1

        if save_dir is not None and (healed_steps or all_succeeded):
            self.save(skill, save_dir)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "skill_name": skill.name,
            "succeeded": all_succeeded,
            "steps_total": len(skill.steps),
            "steps_completed": sum(1 for r in step_results if r["succeeded"]),
            "healed_steps": healed_steps,
            "heal_count": skill.heal_count,
            "success_count": skill.success_count,
            "step_results": step_results,
            "failed_step_id": failed_step_id,
            "latency_ms": round(elapsed_ms, 2),
        }
