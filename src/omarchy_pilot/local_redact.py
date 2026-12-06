"""
Ultra-fast Local Pre-Upload Secret Redaction Gate (Zero-Exposure Mode).

Runs ONLY right before sending a screenshot to a remote API (never in the background,
zero interference with native desktop usage):

  Stage 0 (~1 ms): Instant Hyprland window-class/title blackout for open password
    managers (1Password, Bitwarden, KeePass, Vaultwarden, etc.).
  Stage 1 (~150-500 ms CPU): Local ONNX OCR via Datalab's `indra-ocr`
    (`OrtOCR.detect` + `OrtOCR.recognize`, loaded once as a warm singleton, with
    automatic fallback to Omarchy's pre-installed `tesseract` if `indra-ocr` is absent).
    Scans every recognized line against high-precision secret patterns (API keys,
    tokens, private keys, password/secret assignments) and blurs + shields matching
    bounding boxes BEFORE the pixels ever leave the machine.

Frame cache (exact, not perceptual): the previous grayscale frame of each capture scope is
kept in memory. A new frame is compared row by row (~2 ms for 1920x1200):
  - identical rows everywhere  -> the previous verdict is reused, OCR is skipped;
  - a few changed rows         -> only those bands (plus a margin) are OCRed again;
  - most of the frame changed  -> full OCR as before.
The comparison is on the very pixels the OCR reads, so a skipped region is one whose OCR
result cannot have changed. A coarse perceptual hash (e.g. a 32x18 grid) was rejected for
this gate: on an ordinary desktop frame one new line of text flips none of its 576 bits
(tests/test_frame_cache.py), so "unchanged" would not mean "nothing new to read".

Because secrets caught here never reach OpenRouter, `rotation_required` stays `false`
and `prevented_exposure` is logged as `true` in VictoriaLogs / local audit JSONL.
The cloud `liquid/d1.3-ultra` CredentialGuard still runs afterward as a second-line
safety net for non-standard or visual secrets.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

PASSWORD_MANAGER_RE = re.compile(
    r"(1password|bitwarden|keepass|enpass|lastpass|dashlane|vaultwarden|passbolt)",
    re.IGNORECASE,
)

# High-precision secret patterns (label, regex). Never log matched text — only the rule label!
SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("openrouter_key", re.compile(r"sk-or-v1-[A-Za-z0-9_-]{12,}", re.I)),
    ("openai_or_anthropic_key", re.compile(r"sk-(?:proj|ant|live|test|demo|svcacct)?-?[A-Za-z0-9_-]{16,}")),
    ("github_token", re.compile(r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{20,}")),
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z_-]{20,}")),
    ("aws_access_key", re.compile(r"(?:AKIA|ASIA)[0-9A-Z]{16}")),
    ("slack_token", re.compile(r"xox[baprs]-[0-9A-Za-z-]{12,}")),
    ("hf_token", re.compile(r"hf_[A-Za-z0-9]{16,}")),
    ("stripe_key", re.compile(r"(?:sk|rk)_(?:live|test)_[0-9A-Za-z]{16,}")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{16,}", re.I)),
    ("private_key_block", re.compile(r"BEGIN\s+(?:RSA|EC|OPENSSH|DSA|PGP)?\s*PRIVATE\s+KEY", re.I)),
    (
        "env_secret_assignment",
        re.compile(
            r"\b[A-Z0-9_]*(?:API_?KEY|SECRET|PASSWORD|PASSWD|TOKEN|CREDENTIAL|AUTH_KEY)[A-Z0-9_]*\s*[:=]\s*['\"]?[^\s'\"*•]{8,}",
            re.I,
        ),
    ),
    ("db_uri_password", re.compile(r"(?:postgres|postgresql|mysql|mongodb|redis)://[^:\s]+:[^@\s]{6,}@", re.I)),
]


@dataclass
class LocalPreRedactResult:
    prevented: bool
    engine: str
    latency_ms: float
    boxes_px: list[list[int]] = field(default_factory=list)
    rules_hit: list[str] = field(default_factory=list)
    lines_scanned: int = 0
    ocr_mode: str = "full"       # full | incremental | cached | none
    ocr_rows: int = 0            # pixel rows actually OCRed this time
    # Ephemeral in-memory subset of caller-supplied public phrases found in OCR lines (NEVER serialized!)
    matched_phrases: list[str] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prevented": self.prevented,
            "engine": self.engine,
            "latency_ms": round(self.latency_ms, 1),
            "boxes_px": self.boxes_px,
            "rules_hit": self.rules_hit,
            "lines_scanned": self.lines_scanned,
            "ocr_mode": self.ocr_mode,
            "ocr_rows": self.ocr_rows,
        }


def _shield_pre_redacted(img: Image.Image, boxes_px: list[list[int]], pad: int = 16) -> Image.Image:
    """Blur and shield pre-upload secret regions BEFORE the image leaves the machine."""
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
            font = ImageFont.truetype(fp, 16)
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
        blurred = region.filter(ImageFilter.GaussianBlur(radius=26))
        overlay = Image.new("RGB", blurred.size, (36, 26, 8))
        out.paste(Image.blend(blurred, overlay, alpha=0.86), (x0, y0))
        draw.rectangle([x0, y0, x1, y1], outline=(245, 158, 11), width=3)

        label = "PRE-REDACTED LOCALLY"
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        if (x1 - x0) >= tw + 12 and (y1 - y0) >= th + 6:
            tx = x0 + ((x1 - x0) - tw) // 2
            ty = y0 + ((y1 - y0) - th) // 2
            draw.rectangle([tx - 5, ty - 2, tx + tw + 5, ty + th + 2], fill=(146, 64, 14))
            draw.text((tx, ty), label, fill=(255, 250, 235), font=font)
    return out


class _IndraSingleton:
    _lock = threading.Lock()
    _instance = None
    _failed = False

    @classmethod
    def get(cls):
        if cls._failed:
            return None
        if cls._instance is not None:
            return cls._instance
        with cls._lock:
            if cls._instance is not None or cls._failed:
                return cls._instance
            try:
                import indra_ocr

                mdir = indra_ocr.model_dir(math=False)
                cls._instance = indra_ocr.OrtOCR(
                    mdir,
                    threads=int(os.environ.get("OMARCHY_PILOT_OCR_THREADS", "4")),
                    adaptive=True,
                    table_heads=False,
                    furniture=False,
                    math=False,
                )
            except Exception:
                cls._failed = True
                cls._instance = None
            return cls._instance


def _as_gray(img) -> np.ndarray:
    if isinstance(img, np.ndarray):
        return img
    return np.asarray(img.convert("L"))


def _scan_lines_indra(img) -> tuple[list[tuple[list[int], str]], str] | None:
    ocr = _IndraSingleton.get()
    if ocr is None:
        return None
    gray = np.ascontiguousarray(_as_gray(img))
    boxes = ocr.detect(gray)
    if boxes is None or len(boxes) == 0:
        return [], "indra-ocr"
    recs = ocr.recognize(gray, boxes)
    out: list[tuple[list[int], str]] = []
    for box, rec in zip(boxes, recs):
        text = rec[0] if isinstance(rec, (tuple, list)) else str(rec)
        if text and text.strip():
            out.append(([int(box[0]), int(box[1]), int(box[2]), int(box[3])], text))
    return out, "indra-ocr"


def _scan_lines_tesseract(img) -> tuple[list[tuple[list[int], str]], str]:
    if not shutil.which("tesseract"):
        return [], "none"
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_path = tf.name
    try:
        Image.fromarray(_as_gray(img)).save(tmp_path)
        env = dict(os.environ, OMP_THREAD_LIMIT="2")
        tsv = subprocess.check_output(
            ["tesseract", tmp_path, "stdout", "--oem", "1", "--psm", "11", "tsv"],
            env=env,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    # Group words by (block, par, line) into full lines so multi-token assignments match
    lines_map: dict[tuple[str, str, str], list[tuple[int, int, int, int, str]]] = {}
    for row in tsv.splitlines()[1:]:
        parts = row.split("\t")
        if len(parts) != 12 or not parts[11].strip():
            continue
        key = (parts[2], parts[3], parts[4])
        x, y, w, h = int(parts[6]), int(parts[7]), int(parts[8]), int(parts[9])
        lines_map.setdefault(key, []).append((x, y, x + w, y + h, parts[11].strip()))

    out: list[tuple[list[int], str]] = []
    for items in lines_map.values():
        x0 = min(i[0] for i in items)
        y0 = min(i[1] for i in items)
        x1 = max(i[2] for i in items)
        y1 = max(i[3] for i in items)
        text = " ".join(i[4] for i in items)
        out.append(([x0, y0, x1, y1], text))
    return out, "tesseract"


def _match_secret_rules(text: str) -> list[str]:
    normalized = re.sub(r"\s*-\s*", "-", text)
    hits = []
    for name, rx in SECRET_PATTERNS:
        if rx.search(text) or rx.search(normalized):
            hits.append(name)
    return hits


def _default_scan(gray: np.ndarray) -> tuple[list[tuple[list[int], str]], str]:
    out = _scan_lines_indra(gray)
    if out is None:
        out = _scan_lines_tesseract(gray)
    return out


@dataclass
class _CachedFrame:
    gray: np.ndarray
    hits: list[tuple[list[int], list[str]]]   # boxes + rule labels only, never the text
    lines: int
    engine: str


ScanFn = Callable[[np.ndarray], tuple[list[tuple[list[int], str]], str]]


class LocalPreUploadRedactor:
    """
    Runs ONLY right before sending pixels to an external API.
    Masks password-manager windows (Stage 0) + OCR-detected plaintext secrets (Stage 1).
    """

    BAND_MARGIN = 40        # rows of unchanged context OCRed around a changed band
    BAND_MIN_HEIGHT = 160   # text detectors degrade on very thin strips
    FULL_SCAN_FRACTION = 0.6
    MAX_SCOPES = 8

    def __init__(self, enabled: bool = True, scan_fn: ScanFn | None = None, frame_cache: bool = True):
        self.enabled = enabled
        self.scan_fn: ScanFn = scan_fn or _default_scan
        self.frame_cache = frame_cache
        self._cache: OrderedDict[str, _CachedFrame] = OrderedDict()

    def warmup(self) -> None:
        """Pre-load the ONNX OCR engine once so the first real capture avoids cold init latency."""
        if self.enabled and self.scan_fn is _default_scan:
            _IndraSingleton.get()

    # ---- Stage 1 with the exact frame cache ---------------------------------
    def _bands(self, changed_rows: np.ndarray, height: int) -> list[tuple[int, int, int, int]]:
        """Group changed rows into (band_y0, band_y1, core_y0, core_y1); core = rows that really changed."""
        idx = np.flatnonzero(changed_rows)
        cores: list[list[int]] = []
        for start, end in zip(
            idx[np.r_[True, np.diff(idx) > 2 * self.BAND_MARGIN]],
            idx[np.r_[np.diff(idx) > 2 * self.BAND_MARGIN, True]],
        ):
            cores.append([int(start), int(end) + 1])
        bands = []
        for c0, c1 in cores:
            b0, b1 = c0 - self.BAND_MARGIN, c1 + self.BAND_MARGIN
            short = self.BAND_MIN_HEIGHT - (b1 - b0)
            if short > 0:
                b0 -= short // 2
                b1 += short - short // 2
            if b0 < 0:
                b1, b0 = b1 - b0, 0
            if b1 > height:
                b0, b1 = max(0, b0 - (b1 - height)), height
            bands.append((b0, b1, c0, c1))
        return bands

    def _scan(self, gray: np.ndarray, cache_key: str | None, probe_phrases: list[str] | None = None):
        """Returns (hits, lines_scanned, engine, mode, rows_ocred, matched_phrases)."""
        prev = self._cache.get(cache_key) if (cache_key is not None and self.frame_cache) else None
        matched_phrases: list[str] = []

        def _match_probes(lines: list[tuple[list[int], str]]) -> list[str]:
            if not probe_phrases or not lines:
                return []
            # Join recognized line text ephemerally in local scope only; never store or return raw text!
            haystack = " \n ".join(t for _, t in lines).lower()
            out_p: list[str] = []
            for ph in probe_phrases:
                p_low = ph.strip().lower()
                if len(p_low) >= 2 and p_low in haystack:
                    out_p.append(ph)
            return out_p

        def full():
            lines, engine = self.scan_fn(gray)
            hits = [(box, h) for box, text in lines if (h := _match_secret_rules(text))]
            return hits, len(lines), engine, "full", gray.shape[0], _match_probes(lines)

        if prev is None or prev.gray.shape != gray.shape or prev.engine == "none":
            result = full()
        else:
            changed = (prev.gray != gray).any(axis=1)
            n_changed = int(changed.sum())
            if n_changed == 0:
                if probe_phrases:
                    # Caller asked for viewport visibility probes on an unchanged frame: run probe scan
                    result = full()
                else:
                    result = (prev.hits, prev.lines, prev.engine, "cached", 0, [])
            else:
                height = gray.shape[0]
                bands = self._bands(changed, height)
                rows = sum(b1 - b0 for b0, b1, _, _ in bands)
                result = None
                if rows <= self.FULL_SCAN_FRACTION * height and not probe_phrases:
                    hits = [(box, h) for box, h in prev.hits if not changed[max(0, box[1]):max(0, box[3]) + 1].any()]
                    new_lines = 0
                    engine = prev.engine
                    for b0, b1, c0, c1 in bands:
                        lines, engine = self.scan_fn(np.ascontiguousarray(gray[b0:b1]))
                        for box, text in lines:
                            y0, y1 = box[1] + b0, box[3] + b0
                            if y1 < c0 or y0 >= c1:
                                continue    # an unchanged line inside the margin: the cached verdict stands
                            cut = (box[1] <= 1 and b0 > 0) or (box[3] >= (b1 - b0) - 2 and b1 < height)
                            if cut:
                                hits = None  # a changed line taller than the margin: do not trust a cropped read
                                break
                            new_lines += 1
                            h = _match_secret_rules(text)
                            if h:
                                hits.append(([box[0], y0, box[2], y1], h))
                        if hits is None:
                            break
                    if hits is not None:
                        result = (hits, prev.lines + new_lines, engine, "incremental", rows, [])
                if result is None:
                    result = full()

        if cache_key is not None and self.frame_cache:
            self._cache[cache_key] = _CachedFrame(gray, result[0], result[1], result[2])
            self._cache.move_to_end(cache_key)
            while len(self._cache) > self.MAX_SCOPES:
                self._cache.popitem(last=False)
        return result

    def scrub_before_upload(
        self,
        img: Image.Image,
        *,
        clients: list[dict[str, Any]] | None = None,
        region_offset: tuple[int, int] = (0, 0),
        scale: float = 1.0,
        cache_key: str | None = None,
        probe_phrases: list[str] | None = None,
    ) -> tuple[Image.Image, LocalPreRedactResult]:
        if not self.enabled:
            return img, LocalPreRedactResult(False, "disabled", 0.0, ocr_mode="none")

        t0 = time.perf_counter()
        boxes: list[list[int]] = []
        rules_hit: list[str] = []
        ox, oy = region_offset

        # Stage 0: Instant password-manager window blackout (~0.1ms)
        for c in clients or []:
            cls = str(c.get("class") or "")
            title = str(c.get("title") or "")
            if PASSWORD_MANAGER_RE.search(cls) or PASSWORD_MANAGER_RE.search(title):
                at = c.get("at") or [0, 0]
                sz = c.get("size") or [0, 0]
                if sz[0] > 0 and sz[1] > 0:
                    x0 = int(round((at[0] - ox) * scale))
                    y0 = int(round((at[1] - oy) * scale))
                    x1 = int(round((at[0] + sz[0] - ox) * scale))
                    y1 = int(round((at[1] + sz[1] - oy) * scale))
                    if x1 > 0 and y1 > 0 and x0 < img.width and y0 < img.height:
                        boxes.append([max(0, x0), max(0, y0), min(img.width, x1), min(img.height, y1)])
                        rules_hit.append("password_manager_window")

        # Stage 1: local OCR (Indra ONNX -> Tesseract fallback), skipped where the pixels did not change
        gray = np.array(img.convert("L"))
        hits, n_lines, engine, mode, rows, matched_phrases = self._scan(gray, cache_key, probe_phrases=probe_phrases)
        for box, labels in hits:
            boxes.append(box)
            for h in labels:
                if h not in rules_hit:
                    rules_hit.append(h)

        ms = (time.perf_counter() - t0) * 1000.0
        if not boxes:
            return img, LocalPreRedactResult(False, engine, ms, [], [], n_lines, mode, rows, matched_phrases)

        redacted = _shield_pre_redacted(img, boxes, pad=18)
        return redacted, LocalPreRedactResult(True, engine, ms, boxes, rules_hit, n_lines, mode, rows, matched_phrases)
