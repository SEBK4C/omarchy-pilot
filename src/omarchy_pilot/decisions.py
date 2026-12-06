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
import math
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
    loupe_used: bool = False
    loupe_passes: int = 0
    loupe_crop_norm: tuple[float, float, float, float] | None = None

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


def encode_image_jpeg(
    img: Image.Image,
    max_width: int = 1280,
    quality: int = 85,
    *,
    subsampling: int | None = None,
) -> tuple[str, str]:
    """Resize if wider than max_width and return (base64_str, data_url)."""
    if img.width > max_width:
        ratio = max_width / img.width
        img = img.resize((max_width, int(round(img.height * ratio))), Image.Resampling.LANCZOS)
    if img.mode != "RGB":
        img = img.convert("RGB")
    buf = io.BytesIO()
    save_kw: dict[str, Any] = {"format": "JPEG", "quality": quality}
    if subsampling is not None:
        save_kw["subsampling"] = subsampling
    img.save(buf, **save_kw)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return b64, f"data:image/jpeg;base64,{b64}"


def _parse_norm_box(box: dict[str, Any] | None) -> tuple[float, float, float, float] | None:
    """Validate and clamp a normalized `[0, 1]` box dict into `(left, top, right, bottom)`."""
    if not isinstance(box, dict):
        return None
    try:
        l = max(0.0, min(1.0, float(box["left"])))
        t = max(0.0, min(1.0, float(box["top"])))
        r = max(0.0, min(1.0, float(box["right"])))
        b = max(0.0, min(1.0, float(box["bottom"])))
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(l) and math.isfinite(t) and math.isfinite(r) and math.isfinite(b)):
        return None
    if r <= l or b <= t:
        return None
    return (l, t, r, b)


def prepare_loupe_crop(
    img: Image.Image,
    box_norm: tuple[float, float, float, float],
    *,
    zoom: float = 2.0,
    min_crop_w: int = 380,
    min_crop_h: int = 240,
    min_out_w: int = 520,
    min_out_h: int = 340,
    max_out_w: int = 1280,
    max_out_h: int = 960,
) -> tuple[Image.Image, tuple[int, int, int, int], tuple[float, float, float, float]]:
    """
    Build a magnified loupe crop centered around `box_norm` for fine visual refocusing.

    Preserves safe aspect ratio and minimum output dimensions (>= 520x340) so vision box
    backends (`~typesafe/jev-latest`) never reject small crops with HTTP 400 dimension errors.
    Returns `(zoomed_img, crop_rect_px, crop_rect_norm)`.
    """
    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError("Cannot build loupe crop from empty image")
    l1, t1, r1, b1 = box_norm[0] * w, box_norm[1] * h, box_norm[2] * w, box_norm[3] * h
    bw = max(1.0, r1 - l1)
    bh = max(1.0, b1 - t1)
    cx = (l1 + r1) / 2.0
    cy = (t1 + b1) / 2.0

    eff_zoom = max(1.25, float(zoom))
    cw = min(w, max(min(w, min_crop_w), int(round(w / eff_zoom)), int(round(bw * 2.4))))
    ch = min(h, max(min(h, min_crop_h), int(round(h / eff_zoom)), int(round(bh * 2.4))))

    # Guard against extreme aspect ratios that decision box APIs reject.
    if cw > ch * 2.1:
        ch = min(h, max(ch, int(round(cw / 2.1))))
    if ch > cw * 2.1:
        cw = min(w, max(cw, int(round(ch / 2.1))))

    x0 = max(0, min(w - cw, int(round(cx - cw / 2.0))))
    y0 = max(0, min(h - ch, int(round(cy - ch / 2.0))))
    x1 = min(w, x0 + cw)
    y1 = min(h, y0 + ch)
    cw = max(1, x1 - x0)
    ch = max(1, y1 - y0)

    scale = max(eff_zoom, min_out_w / cw, min_out_h / ch)
    max_scale = min(max_out_w / cw, max_out_h / ch)
    if max_scale > 0:
        scale = min(scale, max_scale)
    out_w = max(1, int(round(cw * scale)))
    out_h = max(1, int(round(ch * scale)))

    crop = img.crop((x0, y0, x1, y1))
    zoomed = crop.resize((out_w, out_h), Image.Resampling.LANCZOS)
    crop_norm = (x0 / w, y0 / h, x1 / w, y1 / h)
    return zoomed, (x0, y0, x1, y1), crop_norm


def map_loupe_box_to_full(
    crop_box_norm: tuple[float, float, float, float],
    crop_rect_px: tuple[int, int, int, int],
    full_w: int,
    full_h: int,
) -> tuple[float, float, float, float]:
    """Map normalized `[0, 1]` box coordinates from a loupe crop back to full-image `[0, 1]`."""
    x0, y0, x1, y1 = crop_rect_px
    cw = max(1, x1 - x0)
    ch = max(1, y1 - y0)
    fw = max(1, full_w)
    fh = max(1, full_h)
    l = max(0.0, min(1.0, (x0 + crop_box_norm[0] * cw) / fw))
    t = max(0.0, min(1.0, (y0 + crop_box_norm[1] * ch) / fh))
    r = max(l, min(1.0, (x0 + crop_box_norm[2] * cw) / fw))
    b = max(t, min(1.0, (y0 + crop_box_norm[3] * ch) / fh))
    return (l, t, r, b)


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

    def _locate_box_once(
        self,
        img: Image.Image,
        target_desc: str,
        *,
        preencoded_data_url: str | None = None,
        jpeg_quality: int = 88,
        subsampling: int | None = None,
    ) -> tuple[tuple[float, float, float, float] | None, float, str, float, float, dict[str, Any]]:
        if preencoded_data_url:
            data_url = preencoded_data_url
        else:
            _, data_url = encode_image_jpeg(img, max_width=1280, quality=jpeg_quality, subsampling=subsampling)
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
        parsed_box = _parse_norm_box(ans.get("box"))
        conf = float(ans.get("confidence", 0.0) or 0.0)
        cost = float(body.get("usage", {}).get("cost", 0.0) or 0.0)
        resolved = str(body.get("model", self.box_model))
        return parsed_box, conf, resolved, ms, cost, body

    def locate_box(
        self,
        img: Image.Image,
        target_desc: str,
        cutoff: float = 0.65,
        *,
        preencoded_data_url: str | None = None,
        loupe_retry: bool = True,
        loupe_conf_threshold: float | None = None,
        loupe_min_coarse_conf: float = 0.15,
        loupe_zoom: float = 2.0,
        loupe_small_px: int = 44,
    ) -> BoxResult:
        """
        Locate `target_desc` via `~typesafe/jev-latest`, with automatic 2x crop-and-refocus
        loupe retry on low-confidence, marginal, or small (e.g. 24x24 dark-mode icon) hits.
        """
        box1, conf1, resolved1, ms1, cost1, body1 = self._locate_box_once(
            img,
            target_desc,
            preencoded_data_url=preencoded_data_url,
        )
        if box1 is None:
            return BoxResult(False, 0.0, 0.0, 0.0, 0.0, conf1, resolved1, ms1, cost1, body1)

        l1, t1, r1, b1 = box1
        bw1_px = (r1 - l1) * img.width
        bh1_px = (b1 - t1) * img.height
        eff_loupe_thresh = (
            float(loupe_conf_threshold)
            if loupe_conf_threshold is not None
            else min(0.90, max(float(cutoff) + 0.12, 0.78))
        )

        trigger_reason = ""
        if loupe_retry and img.width >= 320 and img.height >= 240 and conf1 >= loupe_min_coarse_conf:
            if conf1 < cutoff:
                trigger_reason = "low_confidence"
            elif conf1 < eff_loupe_thresh:
                trigger_reason = "marginal_confidence"
            elif min(bw1_px, bh1_px) <= loupe_small_px and max(bw1_px, bh1_px) <= loupe_small_px * 5:
                trigger_reason = "small_target"

        if not trigger_reason:
            if conf1 < cutoff:
                return BoxResult(False, 0.0, 0.0, 0.0, 0.0, conf1, resolved1, ms1, cost1, body1)
            return BoxResult(
                found=True,
                left=l1,
                top=t1,
                right=r1,
                bottom=b1,
                confidence=conf1,
                model=resolved1,
                latency_ms=ms1,
                cost_usd=cost1,
                raw=body1,
            )

        # Pass 2: 2x crop-and-refocus loupe (4:4:4 JPEG subsampling=0 to keep thin dark strokes sharp).
        # Use a slightly tighter crop (2.4x) when Pass 1 already met cutoff on a compact target,
        # and full 2.0x (50% viewport) when rescuing a low-confidence coarse hit.
        eff_zoom = float(loupe_zoom)
        if trigger_reason != "low_confidence" and loupe_zoom == 2.0 and max(bw1_px, bh1_px) <= 220:
            eff_zoom = 2.6
        zoomed_img, crop_rect_px, crop_norm = prepare_loupe_crop(img, box1, zoom=eff_zoom)
        box2_crop, conf2, resolved2, ms2, cost2, body2 = self._locate_box_once(
            zoomed_img,
            target_desc,
            jpeg_quality=94,
            subsampling=0,
        )
        total_ms = ms1 + ms2
        total_cost = cost1 + cost2

        box2_full: tuple[float, float, float, float] | None = None
        box2_plausible = False
        shift_px: float | None = None
        if box2_crop is not None:
            crop_bw = box2_crop[2] - box2_crop[0]
            crop_bh = box2_crop[3] - box2_crop[1]
            # Reject degenerate full-crop boxes unless Pass 1 already spanned almost the whole crop
            crop_w_px = max(1, crop_rect_px[2] - crop_rect_px[0])
            crop_h_px = max(1, crop_rect_px[3] - crop_rect_px[1])
            p1_filled_crop = (bw1_px >= 0.78 * crop_w_px) and (bh1_px >= 0.78 * crop_h_px)
            if p1_filled_crop or not (crop_bw >= 0.92 and crop_bh >= 0.92):
                box2_full = map_loupe_box_to_full(box2_crop, crop_rect_px, img.width, img.height)
                box2_plausible = True
                cx1, cy1 = ((l1 + r1) * 0.5) * img.width, ((t1 + b1) * 0.5) * img.height
                cx2, cy2 = ((box2_full[0] + box2_full[2]) * 0.5) * img.width, ((box2_full[1] + box2_full[3]) * 0.5) * img.height
                shift_px = round(math.hypot(cx2 - cx1, cy2 - cy1), 2)

        loupe_meta: dict[str, Any] = {
            "triggered_by": trigger_reason,
            "zoom": round(eff_zoom, 2),
            "crop_rect_px": list(crop_rect_px),
            "crop_norm": [round(v, 4) for v in crop_norm],
            "loupe_img_size": [zoomed_img.width, zoomed_img.height],
            "pass1_confidence": round(conf1, 4),
            "pass2_confidence": round(conf2, 4),
            "pass1_box": [round(l1, 4), round(t1, 4), round(r1, 4), round(b1, 4)],
            "pass1_ms": round(ms1, 1),
            "pass2_ms": round(ms2, 1),
            "shift_px": shift_px,
        }
        combined_raw: dict[str, Any] = {
            "pass1": body1,
            "pass2": body2,
            "loupe": loupe_meta,
        }

        if conf1 < cutoff:
            # Low-confidence rescue mode: require Pass 2 to genuinely clear cutoff.
            if box2_plausible and box2_full is not None and conf2 >= cutoff:
                loupe_meta["accepted"] = True
                loupe_meta["rescued"] = True
                return BoxResult(
                    found=True,
                    left=box2_full[0],
                    top=box2_full[1],
                    right=box2_full[2],
                    bottom=box2_full[3],
                    confidence=conf2,
                    model=resolved2,
                    latency_ms=total_ms,
                    cost_usd=total_cost,
                    raw=combined_raw,
                    loupe_used=True,
                    loupe_passes=1,
                    loupe_crop_norm=crop_norm,
                )
            loupe_meta["accepted"] = False
            loupe_meta["rescued"] = False
            return BoxResult(
                found=False,
                left=0.0,
                top=0.0,
                right=0.0,
                bottom=0.0,
                confidence=max(conf1, conf2),
                model=resolved2,
                latency_ms=total_ms,
                cost_usd=total_cost,
                raw=combined_raw,
                loupe_used=True,
                loupe_passes=1,
                loupe_crop_norm=crop_norm,
            )

        # Pass 1 already met cutoff: accept Pass 2 when it is confident and spatially consistent
        # with Pass 1's coarse neighborhood (or decisively higher confidence), so loupe refinement
        # sharpens small targets without ever dragging a good Pass-1 hit to an unrelated icon.
        accept_p2 = False
        if box2_plausible and box2_full is not None:
            l2, t2, r2, b2 = box2_full
            cx2_px = ((l2 + r2) * 0.5) * img.width
            cy2_px = ((t2 + b2) * 0.5) * img.height
            margin_x = max(56.0, bw1_px * 0.85)
            margin_y = max(56.0, bh1_px * 0.85)
            in_p1_neighborhood = (
                (l1 * img.width - margin_x) <= cx2_px <= (r1 * img.width + margin_x)
                and (t1 * img.height - margin_y) <= cy2_px <= (b1 * img.height + margin_y)
            )
            min_refine_conf = max(0.35, float(cutoff) * 0.65)
            if (in_p1_neighborhood and conf2 >= min_refine_conf) or (conf2 >= max(float(cutoff), conf1 + 0.05)):
                accept_p2 = True

        loupe_meta["accepted"] = accept_p2
        loupe_meta["rescued"] = False
        if accept_p2 and box2_full is not None:
            return BoxResult(
                found=True,
                left=box2_full[0],
                top=box2_full[1],
                right=box2_full[2],
                bottom=box2_full[3],
                confidence=max(conf1, conf2),
                model=resolved2,
                latency_ms=total_ms,
                cost_usd=total_cost,
                raw=combined_raw,
                loupe_used=True,
                loupe_passes=1,
                loupe_crop_norm=crop_norm,
            )
        return BoxResult(
            found=True,
            left=l1,
            top=t1,
            right=r1,
            bottom=b1,
            confidence=conf1,
            model=resolved1,
            latency_ms=total_ms,
            cost_usd=total_cost,
            raw=combined_raw,
            loupe_used=True,
            loupe_passes=1,
            loupe_crop_norm=crop_norm,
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
