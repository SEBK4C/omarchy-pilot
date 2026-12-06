"""
Always-on Credential & Secret Leak Guard + Redaction + VictoriaLogs audit payloads.

Every screenshot captured during computer control passes through `CredentialGuard`:
1. Runs `liquid/d1.3-ultra` (`type: "noul"`) to detect visible passwords, API keys,
   tokens, private keys, recovery codes, or open password-manager secrets.
2. Also checks active window metadata (e.g., 1Password / KeePass / Bitwarden).
3. If flagged (conservative threshold p_yes >= 0.35), calls `~typesafe/jev-latest`
   (`type: "box"`) to localize the credential region(s), applies heavy Gaussian blur
   plus an opaque `[REDACTED — ROTATE CREDENTIAL]` shield before the image is ever
   saved to disk, pushed to the Omarchy HUD, or rendered in T3 chat.
4. Builds a structured VictoriaLogs event (zero secret content) flagging
   `rotation_required: true` because the raw screenshot was sent to OpenRouter.
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .decisions import BoxResult, NoulResult

PASSWORD_MANAGER_RE = re.compile(
    r"(1password|bitwarden|keepass|enpass|lastpass|dashlane|vaultwarden|passbolt)",
    re.IGNORECASE,
)

CREDENTIAL_NOUL_QUESTION = (
    "Does this screenshot visibly display any sensitive credential, secret, password, "
    "API key, bearer token, private key, recovery code, credit card number, or secret "
    "value inside a terminal, browser, config file, or password manager?"
)

CREDENTIAL_NOUL_TRUE = (
    "A visible password in plaintext, API key (such as sk-..., ghp_..., AIza..., Bearer ...), "
    "secret token, private key block, recovery key, or revealed secret field is readable on screen."
)

CREDENTIAL_NOUL_FALSE = (
    "Normal web pages, code without literal secret keys, masked password dots (••••••), "
    "public documentation, Wikipedia articles, maps, or UI controls with no visible secrets."
)

CREDENTIAL_BOX_PROMPT = (
    "Locate the visible credential, API key, secret token, password text, or secret field "
    "shown on screen."
)


@dataclass
class CredentialAudit:
    flagged: bool
    rotation_required: bool
    p_yes: float
    confidence: float
    reason: str
    redacted_boxes_px: list[list[int]] = field(default_factory=list)
    check_model: str = ""
    box_model: str = ""
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    exposed_to: str = "openrouter"

    def to_dict(self) -> dict[str, Any]:
        return {
            "flagged": self.flagged,
            "rotation_required": self.rotation_required,
            "p_yes": round(self.p_yes, 4),
            "confidence": round(self.confidence, 4),
            "reason": self.reason,
            "redacted_boxes_px": self.redacted_boxes_px,
            "check_model": self.check_model,
            "box_model": self.box_model,
            "latency_ms": round(self.latency_ms, 1),
            "cost_usd": round(self.cost_usd, 6),
            "exposed_to": self.exposed_to,
        }


def redact_regions(img: Image.Image, boxes_px: list[list[int]], pad: int = 24) -> Image.Image:
    """Heavily blur and cover each box with an opaque redaction shield."""
    out = img.copy().convert("RGB")
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    for fp in (
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/Adwaita/AdwaitaSans-Bold.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
    ):
        try:
            font = ImageFont.truetype(fp, 20)
            break
        except Exception:
            pass

    for rect in boxes_px:
        x0 = max(0, int(rect[0]) - pad)
        y0 = max(0, int(rect[1]) - pad)
        x1 = min(out.width, int(rect[2]) + pad)
        y1 = min(out.height, int(rect[3]) + pad)
        if x1 <= x0 + 4 or y1 <= y0 + 4:
            continue
        region = out.crop((x0, y0, x1, y1))
        blurred = region.filter(ImageFilter.GaussianBlur(radius=28))
        # Darken heavily and overlay opaque redaction band so nothing is recoverable
        overlay = Image.new("RGB", blurred.size, (34, 8, 12))
        blended = Image.blend(blurred, overlay, alpha=0.82)
        out.paste(blended, (x0, y0))
        draw.rectangle([x0, y0, x1, y1], outline=(248, 81, 73), width=4)

        label = "REDACTED - ROTATE CREDENTIAL"
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        tx = x0 + max(8, ((x1 - x0) - tw) // 2)
        ty = y0 + max(4, ((y1 - y0) - th) // 2)
        draw.rectangle([tx - 6, ty - 3, tx + tw + 6, ty + th + 3], fill=(160, 24, 32))
        draw.text((tx, ty), label, fill=(255, 245, 245), font=font)
    return out


class CredentialGuard:
    """Runs always-on credential leak detection + redaction on every screenshot."""

    def __init__(self, backend, flag_threshold: float = 0.35):
        self.backend = backend
        self.flag_threshold = flag_threshold

    def inspect_and_redact(
        self,
        img: Image.Image,
        clients: list[dict[str, Any]] | None = None,
        *,
        preencoded_data_url: str | None = None,
    ) -> tuple[Image.Image, CredentialAudit]:
        clients = clients or []
        pm_boxes: list[list[int]] = []
        pm_titles: list[str] = []
        for c in clients:
            cls = str(c.get("class") or "")
            title = str(c.get("title") or "")
            if PASSWORD_MANAGER_RE.search(cls) or PASSWORD_MANAGER_RE.search(title):
                pm_titles.append(f"{cls}:{title}")
                at = c.get("at") or [0, 0]
                sz = c.get("size") or [0, 0]
                if sz[0] > 0 and sz[1] > 0:
                    pm_boxes.append([int(at[0]), int(at[1]), int(at[0] + sz[0]), int(at[1] + sz[1])])

        noul_kw: dict[str, Any] = dict(
            instructions=CREDENTIAL_NOUL_QUESTION,
            true_desc=CREDENTIAL_NOUL_TRUE,
            false_desc=CREDENTIAL_NOUL_FALSE,
            cutoff=0.70,
        )
        if preencoded_data_url:
            try:
                nr: NoulResult = self.backend.check_noul(img, preencoded_data_url=preencoded_data_url, **noul_kw)
            except TypeError:
                nr = self.backend.check_noul(img, **noul_kw)
        else:
            nr = self.backend.check_noul(img, **noul_kw)
        total_ms = nr.latency_ms
        total_cost = nr.cost_usd
        flagged = (nr.p_yes >= self.flag_threshold) or bool(pm_boxes)

        if not flagged:
            return img, CredentialAudit(
                flagged=False,
                rotation_required=False,
                p_yes=nr.p_yes,
                confidence=nr.confidence,
                reason="clean",
                check_model=nr.model,
                latency_ms=total_ms,
                cost_usd=total_cost,
            )

        reasons: list[str] = []
        if nr.p_yes >= self.flag_threshold:
            reasons.append(f"decision_model_p_yes={nr.p_yes:.3f}")
        if pm_titles:
            reasons.append(f"password_manager_window={','.join(pm_titles)}")

        redacted_boxes: list[list[int]] = list(pm_boxes)
        box_model = ""

        # Localize the visible secret region with the box decision model
        try:
            box: BoxResult = self.backend.locate_box(img, CREDENTIAL_BOX_PROMPT, cutoff=0.30)
            total_ms += box.latency_ms
            total_cost += box.cost_usd
            box_model = box.model
            if box.found:
                x0, y0, x1, y1 = box.rect_px(img.width, img.height)
                redacted_boxes.append([x0, y0, x1, y1])
        except Exception as e:
            reasons.append(f"box_locate_error={type(e).__name__}")

        # Fail-safe: if flagged by decision model but box couldn't localize a region,
        # blur the entire frame so no secret can ever leak into saved logs or T3 chat.
        if not redacted_boxes:
            redacted_boxes.append([0, 0, img.width, img.height])
            reasons.append("failsafe_full_screen_redact")

        safe_img = redact_regions(img, redacted_boxes, pad=28)
        return safe_img, CredentialAudit(
            flagged=True,
            rotation_required=True,
            p_yes=nr.p_yes,
            confidence=nr.confidence,
            reason="; ".join(reasons),
            redacted_boxes_px=redacted_boxes,
            check_model=nr.model,
            box_model=box_model,
            latency_ms=total_ms,
            cost_usd=total_cost,
        )


def build_vlog_event(
    *,
    host: str,
    run_id: str,
    step_id: str,
    event: str,
    message: str,
    severity: str = "info",
    audit: CredentialAudit | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "host": host,
        "unit": "omarchy-d1-control",
        "severity": severity,
        "event": event,
        "run_id": run_id,
        "step_id": step_id,
        "message": message,
    }
    if audit is not None:
        record["credential_flagged"] = audit.flagged
        record["rotation_required"] = audit.rotation_required
        record["credential_p_yes"] = round(audit.p_yes, 4)
        record["credential_reason"] = audit.reason
        record["redacted_region_count"] = len(audit.redacted_boxes_px)
        record["exposed_to_external_api"] = audit.exposed_to if audit.flagged else "none"
    if extra:
        for k, v in extra.items():
            record[k] = v
    return record
