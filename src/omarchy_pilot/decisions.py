"""
System 1 Decision & Visual Grounding backends.

Design principles:
- Explicit backend selection; NEVER silently fall back across backends.
- Atomic `noul` questions with explicit true/false definitions.
- Every `choice` question includes an `other` exit.
- Retain raw payloads, latency (ms), resolved model ID, and reported cost.
"""
from __future__ import annotations

import base64
import http.client
import io
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageDraw, ImageFont

OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
LIQUID_DIRECT_DECISIONS_URL = "https://api.liquid.ai/decisions/v1/systemone"


@dataclass
class BoxResult:
    found: bool
    left: float  # normalized [0, 1]
    top: float
    right: float
    bottom: float
    confidence: float
    model: str
    latency_ms: float
    cost_usd: float
    raw: dict[str, Any]

    def center_px(self, width: int, height: int) -> tuple[int, int]:
        cx = int(round(((self.left + self.right) / 2.0) * width))
        cy = int(round(((self.top + self.bottom) / 2.0) * height))
        return cx, cy

    def rect_px(self, width: int, height: int) -> tuple[int, int, int, int]:
        return (
            int(round(self.left * width)),
            int(round(self.top * height)),
            int(round(self.right * width)),
            int(round(self.bottom * height)),
        )


@dataclass
class NoulResult:
    p_yes: float
    confidence: float
    verdict: str  # "yes" | "no" | "review"
    model: str
    latency_ms: float
    cost_usd: float
    raw: dict[str, Any]


_TLS_LOCAL = threading.local()
_TRANSIENT_HTTP = frozenset({429, 502, 503, 504})


def _get_conn(scheme: str, host: str, port: int | None, timeout: int) -> http.client.HTTPConnection:
    pool: dict[tuple[str, str, int | None], http.client.HTTPConnection] = getattr(_TLS_LOCAL, "conns", None)
    if pool is None:
        pool = {}
        _TLS_LOCAL.conns = pool
    key = (scheme, host, port)
    conn = pool.get(key)
    if conn is None:
        if scheme == "https":
            conn = http.client.HTTPSConnection(host, port=port, timeout=timeout)
        else:
            conn = http.client.HTTPConnection(host, port=port, timeout=timeout)
        pool[key] = conn
    return conn


def _drop_conn(scheme: str, host: str, port: int | None) -> None:
    pool = getattr(_TLS_LOCAL, "conns", None)
    if not pool:
        return
    conn = pool.pop((scheme, host, port), None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass


def _post_json(
    url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout: int = 30,
    max_retries: int = 2,
) -> tuple[dict[str, Any], float]:
    """POST JSON with thread-local HTTP/1.1 keep-alive and bounded transient retry (same backend only)."""
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme or "https"
    host = parsed.hostname or ""
    port = parsed.port
    path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    body_bytes = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Connection": "keep-alive",
        "HTTP-Referer": "https://omarchy.local/d1-control",
        "X-Title": "omarchy-d1-control",
    }

    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        conn = _get_conn(scheme, host, port, timeout)
        try:
            conn.request("POST", path, body=body_bytes, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            ms = (time.perf_counter() - t0) * 1000.0
            if resp.status == 200:
                return json.loads(raw.decode("utf-8")), ms
            err_body = raw.decode("utf-8", errors="replace")
            if resp.status in _TRANSIENT_HTTP and attempt < max_retries:
                _drop_conn(scheme, host, port)
                time.sleep(0.15 * (attempt + 1))
                last_err = RuntimeError(f"HTTP {resp.status} from {url}: {err_body}")
                continue
            raise RuntimeError(f"HTTP {resp.status} from {url}: {err_body}")
        except (
            http.client.RemoteDisconnected,
            http.client.BadStatusLine,
            http.client.CannotSendRequest,
            http.client.ResponseNotReady,
            ConnectionResetError,
            BrokenPipeError,
            TimeoutError,
            OSError,
        ) as e:
            _drop_conn(scheme, host, port)
            last_err = e
            if attempt < max_retries:
                time.sleep(0.10 * (attempt + 1))
                continue
            raise RuntimeError(f"Request to {url} failed after {attempt + 1} attempts: {e}") from e
    assert last_err is not None
    raise last_err


def encode_image_jpeg(img: Image.Image, max_width: int = 1280, quality: int = 85) -> tuple[str, str]:
    """Resize if wider than max_width and return (base64_str, data_url)."""
    if img.width > max_width:
        ratio = max_width / img.width
        img = img.resize((max_width, int(round(img.height * ratio))), Image.Resampling.LANCZOS)
    if img.mode != "RGB":
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return b64, f"data:image/jpeg;base64,{b64}"


def _two_sided_noul(p: float, cutoff: float) -> tuple[str, float]:
    conf = max(p, 1.0 - p)
    if p >= cutoff:
        return "yes", conf
    if p <= (1.0 - cutoff):
        return "no", conf
    return "review", conf


class OpenRouterHybridBackend:
    """
    Uses OpenRouter /api/alpha/decisions with ONE API key:
      - `~typesafe/jev-latest` for native sub-second `box` localization (~250ms)
      - `liquid/d1.3-ultra` for sub-second `noul` visual precondition/postcondition checks (~450ms)

    Why hybrid? Verified live on 2026-12-02: OpenRouter currently returns HTTP 400
    ("Liquid does not accept box questions") for `type: "box"` on `liquid/d1.*`,
    while accepting `noul`/`choice`/`score` on `liquid/d1.3-ultra` and native `box`
    on `~typesafe/jev-latest`.
    """

    name = "openrouter-hybrid"

    def __init__(
        self,
        api_key: str,
        box_model: str = "~typesafe/jev-latest",
        verify_model: str = "liquid/d1.3-ultra",
    ):
        self.api_key = api_key
        self.box_model = box_model
        self.verify_model = verify_model

    def locate_box(
        self,
        img: Image.Image,
        target_desc: str,
        cutoff: float = 0.65,
        *,
        preencoded_data_url: str | None = None,
    ) -> BoxResult:
        if preencoded_data_url:
            data_url = preencoded_data_url
        else:
            _, data_url = encode_image_jpeg(img, max_width=1280, quality=88)
        payload = {
            "model": self.box_model,
            "state": [{"type": "image_url", "image_url": {"url": data_url}}],
            "questions": {
                "target": {
                    "type": "box",
                    "instructions": target_desc,
                }
            },
        }
        body, ms = _post_json(OPENROUTER_DECISIONS_URL, self.api_key, payload)
        ans = body["answers"]["target"]
        box = ans.get("box")
        conf = float(ans.get("confidence", 0.0))
        cost = float(body.get("usage", {}).get("cost", 0.0) or 0.0)
        resolved = body.get("model", self.box_model)
        if not box or conf < cutoff:
            return BoxResult(False, 0, 0, 0, 0, conf, resolved, ms, cost, body)
        return BoxResult(
            found=True,
            left=float(box["left"]),
            top=float(box["top"]),
            right=float(box["right"]),
            bottom=float(box["bottom"]),
            confidence=conf,
            model=resolved,
            latency_ms=ms,
            cost_usd=cost,
            raw=body,
        )

    def check_noul(
        self,
        img: Image.Image,
        instructions: str,
        true_desc: str,
        false_desc: str,
        cutoff: float = 0.75,
        *,
        preencoded_data_url: str | None = None,
    ) -> NoulResult:
        if preencoded_data_url:
            data_url = preencoded_data_url
        else:
            _, data_url = encode_image_jpeg(img, max_width=1024, quality=80)
        payload = {
            "model": self.verify_model,
            "state": [{"type": "image_url", "image_url": {"url": data_url}}],
            "questions": {
                "check": {
                    "type": "noul",
                    "instructions": instructions,
                    "criteria": {
                        "true": true_desc,
                        "false": false_desc,
                    },
                }
            },
        }
        body, ms = _post_json(OPENROUTER_DECISIONS_URL, self.api_key, payload)
        ans = body["answers"]["check"]
        p = float(ans["noul"])
        verdict, conf = _two_sided_noul(p, cutoff)
        cost = float(body.get("usage", {}).get("cost", 0.0) or 0.0)
        return NoulResult(
            p_yes=p,
            confidence=conf,
            verdict=verdict,
            model=body.get("model", self.verify_model),
            latency_ms=ms,
            cost_usd=cost,
            raw=body,
        )


class OpenRouterLiquidGridBackend:
    """
    100% Liquid AI (`liquid/d1.3-ultra`) over OpenRouter /api/alpha/decisions.
    Because OpenRouter currently blocks `type: "box"` for Liquid, this backend
    performs 2-stage coarse-to-fine localization using `choice` (with `other` exit!)
    over a high-contrast labeled grid drawn onto the screenshot:
      Pass 1: 4x3 grid (A1..D3 + other) across the full screen
      Pass 2: 3x3 subgrid (1..9 + other) zoomed into a padded crop around the chosen cell
    """

    name = "openrouter-liquid-grid"

    def __init__(self, api_key: str, model: str = "liquid/d1.3-ultra"):
        self.api_key = api_key
        self.model = model

    @staticmethod
    def _draw_grid(img: Image.Image, cols: int, rows: int, labels: list[str]) -> Image.Image:
        out = img.copy().convert("RGB")
        draw = ImageDraw.Draw(out)
        w, h = out.size
        cw, ch = w / cols, h / rows
        for c in range(1, cols):
            x = int(round(c * cw))
            draw.line([(x, 0), (x, h)], fill=(255, 220, 40), width=2)
        for r in range(1, rows):
            y = int(round(r * ch))
            draw.line([(0, y), (w, y)], fill=(255, 220, 40), width=2)

        try:
            font = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", max(18, int(min(cw, ch) * 0.16)))
        except Exception:
            font = ImageFont.load_default()

        idx = 0
        for r in range(rows):
            for c in range(cols):
                label = labels[idx]
                idx += 1
                x0 = int(round(c * cw)) + 6
                y0 = int(round(r * ch)) + 6
                tb = draw.textbbox((x0, y0), label, font=font)
                pad = 4
                draw.rectangle([tb[0] - pad, tb[1] - pad, tb[2] + pad, tb[3] + pad], fill=(10, 10, 14), outline=(255, 220, 40), width=1)
                draw.text((x0, y0), label, fill=(255, 235, 80), font=font)
        return out

    def _ask_grid_choice(self, img: Image.Image, labels: list[str], target_desc: str) -> tuple[str, float, float, float, str, dict]:
        _, data_url = encode_image_jpeg(img, max_width=1280, quality=85)
        criteria = {lbl: f"The center of the target UI element lies inside grid cell {lbl}." for lbl in labels}
        criteria["other"] = "The target UI element is not visible in this image or cannot be located."
        payload = {
            "model": self.model,
            "state": [{"type": "image_url", "image_url": {"url": data_url}}],
            "questions": {
                "cell": {
                    "type": "choice",
                    "instructions": (
                        f"Which labeled yellow grid cell contains the center of: {target_desc}? "
                        "Pick the single cell whose label is in its top-left corner."
                    ),
                    "criteria": criteria,
                }
            },
        }
        body, ms = _post_json(OPENROUTER_DECISIONS_URL, self.api_key, payload)
        ans = body["answers"]["cell"]
        choice = ans["choice"]
        probs = ans.get("probabilities") or {}
        conf = float(ans.get("confidence", probs.get(choice, 0.0)))
        cost = float(body.get("usage", {}).get("cost", 0.0) or 0.0)
        return choice, conf, ms, cost, body.get("model", self.model), body

    def locate_box(self, img: Image.Image, target_desc: str, cutoff: float = 0.55) -> BoxResult:
        # Pass 1: 4x3 coarse grid
        cols1, rows1 = 4, 3
        labels1 = [f"{col}{row}" for row in (1, 2, 3) for col in ("A", "B", "C", "D")]
        grid1 = self._draw_grid(img, cols1, rows1, labels1)
        ch1, conf1, ms1, cost1, model1, raw1 = self._ask_grid_choice(grid1, labels1, target_desc)
        if ch1 == "other" or conf1 < cutoff or ch1 not in labels1:
            return BoxResult(False, 0, 0, 0, 0, conf1, model1, ms1, cost1, {"pass1": raw1})

        idx1 = labels1.index(ch1)
        r1, c1 = divmod(idx1, cols1)
        # Padded crop around chosen coarse cell (+25% margin each side for border targets)
        pad_x = 0.25 / cols1
        pad_y = 0.25 / rows1
        nx0 = max(0.0, c1 / cols1 - pad_x)
        ny0 = max(0.0, r1 / rows1 - pad_y)
        nx1 = min(1.0, (c1 + 1) / cols1 + pad_x)
        ny1 = min(1.0, (r1 + 1) / rows1 + pad_y)

        crop = img.crop((
            int(round(nx0 * img.width)),
            int(round(ny0 * img.height)),
            int(round(nx1 * img.width)),
            int(round(ny1 * img.height)),
        ))

        # Pass 2: 3x3 fine grid inside crop
        cols2, rows2 = 3, 3
        labels2 = [f"S{i}" for i in range(1, 10)]
        grid2 = self._draw_grid(crop, cols2, rows2, labels2)
        ch2, conf2, ms2, cost2, model2, raw2 = self._ask_grid_choice(grid2, labels2, target_desc)
        total_ms = ms1 + ms2
        total_cost = cost1 + cost2
        if ch2 == "other" or ch2 not in labels2:
            # Fall back to coarse cell bounds ONLY if pass1 was confident? No — flag not found / low confidence.
            return BoxResult(False, nx0, ny0, nx1, ny1, conf2, model2, total_ms, total_cost, {"pass1": raw1, "pass2": raw2})

        idx2 = labels2.index(ch2)
        r2, c2 = divmod(idx2, cols2)
        sub_w = (nx1 - nx0) / cols2
        sub_h = (ny1 - ny0) / rows2
        left = nx0 + c2 * sub_w
        top = ny0 + r2 * sub_h
        right = left + sub_w
        bottom = top + sub_h
        return BoxResult(
            found=True,
            left=left,
            top=top,
            right=right,
            bottom=bottom,
            confidence=min(conf1, conf2),
            model=model2,
            latency_ms=total_ms,
            cost_usd=total_cost,
            raw={"pass1": raw1, "pass2": raw2, "coarse_cell": ch1, "fine_cell": ch2},
        )

    def check_noul(
        self,
        img: Image.Image,
        instructions: str,
        true_desc: str,
        false_desc: str,
        cutoff: float = 0.75,
        *,
        preencoded_data_url: str | None = None,
    ) -> NoulResult:
        if preencoded_data_url:
            data_url = preencoded_data_url
        else:
            _, data_url = encode_image_jpeg(img, max_width=1024, quality=80)
        payload = {
            "model": self.model,
            "state": [{"type": "image_url", "image_url": {"url": data_url}}],
            "questions": {
                "check": {
                    "type": "noul",
                    "instructions": instructions,
                    "criteria": {"true": true_desc, "false": false_desc},
                }
            },
        }
        body, ms = _post_json(OPENROUTER_DECISIONS_URL, self.api_key, payload)
        p = float(body["answers"]["check"]["noul"])
        verdict, conf = _two_sided_noul(p, cutoff)
        cost = float(body.get("usage", {}).get("cost", 0.0) or 0.0)
        return NoulResult(p, conf, verdict, body.get("model", self.model), ms, cost, body)


class LiquidDirectBackend:
    """
    Direct Liquid AI Decisions API (`POST https://api.liquid.ai/decisions/v1/systemone`)
    supporting native `box` + `noul` on `d1.3-ultra` / `d1.2-ultra`.
    Requires `LIQUID_API_KEY`.
    """

    name = "liquid-direct"

    def __init__(self, api_key: str, model: str = "d1.3-ultra"):
        self.api_key = api_key
        self.model = model

    def locate_box(
        self,
        img: Image.Image,
        target_desc: str,
        cutoff: float = 0.65,
        *,
        preencoded_data_url: str | None = None,
    ) -> BoxResult:
        if preencoded_data_url:
            data_url = preencoded_data_url
        else:
            _, data_url = encode_image_jpeg(img, max_width=1280, quality=88)
        payload = {
            "model": self.model,
            "state": "Inspect this desktop screenshot and locate the requested UI element.",
            "images": [data_url],
            "questions": {
                "target": {"type": "box", "instructions": target_desc},
            },
        }
        body, ms = _post_json(LIQUID_DIRECT_DECISIONS_URL, self.api_key, payload)
        ans = body["answers"]["target"]
        box = ans.get("box")
        conf = float(ans.get("confidence", 0.0))
        cost = float(body.get("usage", {}).get("cost", 0.0) or 0.0)
        resolved = body.get("model", self.model)
        if not box or conf < cutoff:
            return BoxResult(False, 0, 0, 0, 0, conf, resolved, ms, cost, body)
        return BoxResult(
            True,
            float(box["left"]),
            float(box["top"]),
            float(box["right"]),
            float(box["bottom"]),
            conf,
            resolved,
            ms,
            cost,
            body,
        )

    def check_noul(
        self,
        img: Image.Image,
        instructions: str,
        true_desc: str,
        false_desc: str,
        cutoff: float = 0.75,
        *,
        preencoded_data_url: str | None = None,
    ) -> NoulResult:
        if preencoded_data_url:
            data_url = preencoded_data_url
        else:
            _, data_url = encode_image_jpeg(img, max_width=1024, quality=80)
        payload = {
            "model": self.model,
            "state": "Inspect this desktop screenshot.",
            "images": [data_url],
            "questions": {
                "check": {
                    "type": "noul",
                    "instructions": instructions,
                    "criteria": {"true": true_desc, "false": false_desc},
                }
            },
        }
        body, ms = _post_json(LIQUID_DIRECT_DECISIONS_URL, self.api_key, payload)
        p = float(body["answers"]["check"]["noul"])
        verdict, conf = _two_sided_noul(p, cutoff)
        cost = float(body.get("usage", {}).get("cost", 0.0) or 0.0)
        return NoulResult(p, conf, verdict, body.get("model", self.model), ms, cost, body)


def make_backend(name: str):
    if name == "openrouter-hybrid":
        key = os.environ.get("OPENROUTER_API_KEY", "")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is required for openrouter-hybrid")
        return OpenRouterHybridBackend(key)
    if name == "openrouter-liquid-grid":
        key = os.environ.get("OPENROUTER_API_KEY", "")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is required for openrouter-liquid-grid")
        return OpenRouterLiquidGridBackend(key)
    if name == "liquid-direct":
        key = os.environ.get("LIQUID_API_KEY", "")
        if not key:
            raise RuntimeError("LIQUID_API_KEY is required for liquid-direct")
        return LiquidDirectBackend(key)
    raise ValueError(f"Unknown backend: {name}")
