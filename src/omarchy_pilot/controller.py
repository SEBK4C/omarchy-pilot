"""
Core `OmarchyPilot` controller:
- Persistent SSH bridge to `worker.py` on the target Omarchy host
- Always-on `CredentialGuard` (`liquid/d1.3-ultra` + `jev-latest` redaction) on EVERY capture
- Automatic VictoriaLogs audit shipping (never logging raw secret content)
- Live Quickshell on-screen highlight boxes + callouts + default lower-right audit scrubber HUD
- Interactive self-contained HTML gallery generator for T3 Code chat (`html_render`)
- Human takeover: a Pause on the machine stops captures and input; runs wait briefly, then yield
- Polite bursts: with a `window_scope` the cursor and focus are parked and handed back
"""
from __future__ import annotations

import base64
from concurrent.futures import Future, ThreadPoolExecutor
import datetime as dt
import hashlib
import html
import io
import json
import os
import pathlib
import queue
import re
import shutil
import subprocess
import threading
import time
import uuid
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageStat

from .decisions import BoxResult, NoulResult, make_backend
from .layout import solve_annotation_layout
from .local_redact import SECRET_PATTERNS, LocalPreRedactResult, LocalPreUploadRedactor, _match_secret_rules
from .planner import AnnotationPlan, plan_annotations, plan_route
from .security import CredentialAudit, CredentialGuard, build_vlog_event

PKG_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent.parent


def _load_font(size: int = 18):
    for p in (
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
    ):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) == 6:
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (88, 166, 255)


def draw_annotations_on_image(
    img: Image.Image,
    boxes: list[dict[str, Any]],
    banner: str | None = None,
) -> Image.Image:
    """Draw subtle transparent highlight boxes, corner ticks, crosshairs, and crisp floating tags."""
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _load_font(17)
    font_sm = _load_font(14)

    for b in boxes:
        x0, y0, x1, y1 = int(b["x0"]), int(b["y0"]), int(b["x1"]), int(b["y1"])
        r, g, bl = _hex_to_rgb(b.get("color", "#3fb950"))
        no_box = bool(b.get("no_box")) or x1 <= x0 or y1 <= y0

        if not no_box:
            # Whisper-light tint + hairline perimeter + crisp 8px corner ticks
            draw.rectangle([x0, y0, x1, y1], fill=(r, g, bl, 16), outline=(r, g, bl, 95), width=1)
            arm = max(5, min(10, (x1 - x0) // 3, (y1 - y0) // 2))
            tick = (r, g, bl, 185)
            # Top-left
            draw.line([(x0, y0 + arm), (x0, y0), (x0 + arm, y0)], fill=tick, width=2)
            # Top-right
            draw.line([(x1 - arm, y0), (x1, y0), (x1, y0 + arm)], fill=tick, width=2)
            # Bottom-right
            draw.line([(x1, y1 - arm), (x1, y1), (x1 - arm, y1)], fill=tick, width=2)
            # Bottom-left
            draw.line([(x0 + arm, y1), (x0, y1), (x0, y1 - arm)], fill=tick, width=2)

            if b.get("show_crosshair"):
                cx = (x0 + x1) // 2
                cy = (y0 + y1) // 2
                draw.line([(cx - 10, cy), (cx + 10, cy)], fill=(255, 85, 85, 155), width=2)
                draw.line([(cx, cy - 10), (cx, cy + 10)], fill=(255, 85, 85, 155), width=2)
                draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], outline=(255, 255, 255, 165), width=1)

        title = b.get("title") or ""
        expl = b.get("explanation") or ""
        if title:
            ly = max(10, y0 - 32)
            tb = draw.textbbox((x0, ly), title, font=font)
            px0 = max(6, tb[0] - 6)
            px1 = min(base.width - 6, tb[2] + 6)
            dx = (tb[0] - 6) - px0
            if px1 - tb[2] - 6 < 0:
                dx = (base.width - 12) - tb[2]
                px0 = max(6, tb[0] + dx - 6)
                px1 = min(base.width - 6, tb[2] + dx + 6)
            draw.rounded_rectangle(
                [px0, max(4, tb[1] - 4), px1, min(base.height - 4, tb[3] + 4)],
                radius=6,
                fill=(12, 16, 24, 224),
                outline=(r, g, bl, 155),
                width=1,
            )
            draw.text((x0 + dx if px1 < base.width else x0, ly), title, fill=(242, 247, 255, 248), font=font)
        if expl:
            ey = min(base.height - 44, y1 + 8)
            short = expl if len(expl) <= 95 else expl[:92] + "..."
            tb2 = draw.textbbox((x0, ey), short, font=font_sm)
            dx = max(0, (tb2[2] + 12) - base.width)
            draw.rounded_rectangle(
                [max(6, tb2[0] - dx - 6), tb2[1] - 4, min(base.width - 6, tb2[2] - dx + 6), tb2[3] + 4],
                radius=6,
                fill=(15, 20, 30, 224),
                outline=(r, g, bl, 130),
                width=1,
            )
            draw.text((max(12, x0 - dx), ey), short, fill=(225, 232, 245, 245), font=font_sm)

    if banner:
        tb = draw.textbbox((16, base.height - 40), banner, font=font)
        draw.rounded_rectangle(
            [tb[0] - 8, tb[1] - 6, tb[2] + 8, tb[3] + 6],
            radius=7,
            fill=(12, 16, 24, 224),
            outline=(88, 166, 255, 160),
            width=1,
        )
        draw.text((16, base.height - 40), banner, fill=(255, 235, 130, 250), font=font)

    return Image.alpha_composite(base, overlay).convert("RGB")


def _box_mean_luminance(img: Image.Image, x0: int, y0: int, x1: int, y1: int) -> float:
    """Return mean brightness [0..255] inside a box so HUD can auto-tune light/dark contrast."""
    cx0 = max(0, min(img.width - 1, x0))
    cy0 = max(0, min(img.height - 1, y0))
    cx1 = max(cx0 + 1, min(img.width, x1))
    cy1 = max(cy0 + 1, min(img.height, y1))
    crop = img.crop((cx0, cy0, cx1, cy1)).convert("L")
    return float(ImageStat.Stat(crop).mean[0])


def _make_loupe_b64(img: Image.Image, x0: int, y0: int, x1: int, y1: int, zoom: float = 2.5, size: int = 128) -> str:
    """Create a Shottr-style zoomed magnifier loupe crop (PNG base64) around a small UI element."""
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    src_half = (size / zoom) * 0.5
    sx0 = int(max(0, round(cx - src_half)))
    sy0 = int(max(0, round(cy - src_half)))
    sx1 = int(min(img.width, round(cx + src_half)))
    sy1 = int(min(img.height, round(cy + src_half)))
    crop = img.crop((sx0, sy0, max(sx0 + 8, sx1), max(sy0 + 8, sy1)))
    zoomed = crop.resize((size, size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    zoomed.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def resolve_openrouter_key() -> str:
    """Resolve OPENROUTER_API_KEY from env, with optional vault-secret CLI fallback."""
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    if shutil.which("vault-secret"):
        try:
            secret_name = os.environ.get("OMARCHY_PILOT_VAULT_SECRET", "AGENT-OPENROUTER-APIKEY")
            out = subprocess.check_output(["vault-secret", "get", secret_name], stderr=subprocess.DEVNULL, text=True).strip()
            if out:
                os.environ["OPENROUTER_API_KEY"] = out
                return out
        except Exception:
            pass
    return ""


class PilotPaused(RuntimeError):
    """The human at the machine pressed Pause. Nothing is captured or clicked until they resume."""


class PointerContended(RuntimeError):
    """The cursor was not on target right before a click (someone is using the mouse)."""


class DesktopLocked(RuntimeError):
    """The desktop screen is locked; ask the human to unlock before automating."""


AGENT_COLORS = ["#1D54B5", "#15805B", "#C27803", "#D9411E", "#5A4CA8", "#1E6F8C", "#8F5B0A", "#3F6212"]

_HUD_PHASE_LABELS: dict[str, str] = {
    "idle": "Idle",
    "capturing": "Capturing screen",
    "redacting": "CredentialGuard",
    "locating": "Locating target",
    "clicking": "Clicking",
    "typing": "Typing input",
    "waiting": "Waiting for UI",
    "backtracking": "Backtracking",
    "auditing": "Auditing",
    "annotating": "Annotating",
    "navigating": "Navigating",
    "deciding": "Choosing link",
    "scrolling": "Scrolling",
    "done": "Done",
    "error": "Blocked",
    "paused": "Paused",
}

BANNER_PROBE_PHRASES: tuple[str, ...] = (
    "the internet is changing",
    "proceed with the donation",
    "your donation helps",
    "donation account:",
    "donate €",
    "donate $",
    "wikimedia e. v.",
    "support wikipedia",
    "accept all cookies",
    "manage cookies",
    "subscribe to continue",
)


def detect_banner_in_text(text: str) -> str | None:
    """Return matching banner signature phrase if `text` shows a donation/ad/cookie banner, else None."""
    low = (text or "").strip().lower()
    if not low:
        return None
    for phrase in BANNER_PROBE_PHRASES:
        if phrase in low:
            return phrase
    if "fundraising" in low and ("donate" in low or "wikipedia" in low):
        return "fundraising"
    return None

_HUD_SECRET_PATTERNS: list[re.Pattern[str]] = [
    *(rx for _, rx in SECRET_PATTERNS),
    re.compile(r"\bsk-(?:proj|ant|or-v1|live|test|demo|svcacct)?-?[A-Za-z0-9_-]{6,}", re.I),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{4,}", re.I),
    re.compile(r"\btoken\s*[:=]\s*['\"]?[^\s'\"*•]{4,}", re.I),
    re.compile(r"\btoken\s+(?=[A-Za-z0-9._~+/=-]*(?:secret|tok_|ghp_|sk-|eyJ|[0-9_-]))[A-Za-z0-9._~+/=-]{6,}", re.I),
    re.compile(r"\b(?:api[_-]?key|vault[_-]?key|secret|password|passwd|auth[_-]?key|credential)\s*[:=]\s*['\"]?[^\s'\"*•]{4,}", re.I),
    re.compile(r"\bop://[^\s'\"]+", re.I),
    re.compile(r"\bvault-[A-Za-z0-9_-]{8,}", re.I),
]


def _has_hud_secret(text: str) -> bool:
    if not text:
        return False
    if _match_secret_rules(text):
        return True
    return any(rx.search(text) for rx in _HUD_SECRET_PATTERNS)


def _sanitize_hud_text(text: Any, *, secret: bool = False, max_len: int = 96) -> str:
    """Collapse whitespace, redact secret/token patterns, and truncate cleanly for HUD state."""
    if secret:
        return "••••••"
    if text is None:
        return ""
    clean = re.sub(r"\s+", " ", str(text)).strip()
    if not clean:
        return ""

    redacted = clean
    matched = bool(_match_secret_rules(redacted))
    for rx in _HUD_SECRET_PATTERNS:
        if rx.search(redacted):
            matched = True
            redacted = rx.sub("[redacted secret]", redacted)

    if matched and (redacted == clean or bool(_match_secret_rules(redacted))):
        redacted = "[redacted secret]"

    if max_len > 0 and len(redacted) > max_len:
        if max_len <= 1:
            return redacted[:max_len]
        return redacted[: max_len - 1].rstrip() + "…"
    return redacted


def _summarize_typed_input(type_text: str, *, submit: bool = False, secret: bool = False) -> str:
    """Summarize typed input for HUD telemetry without ever storing raw text."""
    is_sec = secret or _has_hud_secret(type_text)
    base = "Typed secret (••••••)" if is_sec else f"Typed {len(type_text)} chars"
    return f"{base} + Enter" if submit else base


def worker_command(extra: str = "") -> tuple[list[str], str]:
    """(local argv, remote shell command) that run this package's worker.py, optionally with a flag."""
    worker_path = PKG_DIR / "worker.py"
    b64_src = base64.b64encode(worker_path.read_bytes()).decode("ascii")
    remote = f"python3 -u -c \"import base64; exec(base64.b64decode('{b64_src}'))\"" + (f" {extra}" if extra else "")
    local = ["python3", "-u", str(worker_path)] + ([extra] if extra else [])
    return local, remote


class RemoteOmarchy:
    def __init__(self, host: str = "local"):
        from .hosts import resolve_host
        resolved_target, _resolved_label = resolve_host(host)
        self.host = resolved_target
        self.requested_host = host
        self._rpc_lock = threading.Lock()
        local_argv, remote_cmd = worker_command()
        if self.host in ("local", "localhost", "127.0.0.1"):
            self.proc = subprocess.Popen(
                local_argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        else:
            self.proc = subprocess.Popen(
                ["ssh", "-o", "BatchMode=yes", self.host, remote_cmd],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read()
            raise RuntimeError(f"Failed to start omarchy worker on {host}: {err}")
        hello = json.loads(line)
        if not hello.get("ready"):
            raise RuntimeError(f"Unexpected worker hello: {hello}")
        self.hello = hello
        self.monitor = hello["monitor"]
        self.user = hello.get("user", os.environ.get("USER", "user"))
        self.home = hello.get("home", os.path.expanduser("~"))
        self.pointer_ready = bool(hello.get("pointer_ready", True))
        self.pointer_backend = hello.get("pointer_backend")
        self.victorialogs_enabled = bool(hello.get("victorialogs_enabled", False))

    def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin and self.proc.stdout
        with self._rpc_lock:
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"Worker closed unexpectedly: {err}")
        resp = json.loads(line)
        if not resp.get("ok"):
            if resp.get("paused"):
                raise PilotPaused(resp.get("error") or "Paused by the human at the machine.")
            if resp.get("locked"):
                raise DesktopLocked(resp.get("error") or "Desktop is locked.")
            if resp.get("contended"):
                raise PointerContended(resp.get("error") or "Pointer contended.")
            raise RuntimeError(f"Worker error on {payload.get('op')}: {resp}")
        return resp

    def screenshot(
        self,
        region: list[int] | None = None,
        fmt: str = "png",
        quality: int = 85,
        scale: float = 1.0,
    ) -> tuple[Image.Image, float]:
        req: dict[str, Any] = {"op": "screenshot"}
        if region:
            req["region"] = region
        if fmt != "png":
            req["format"] = fmt
            req["quality"] = int(quality)
        if abs(float(scale) - 1.0) > 1e-3:
            req["scale"] = round(float(scale), 3)
        r = self.call(req)
        raw = base64.b64decode(r.get("img_b64") or r["png_b64"])
        return Image.open(io.BytesIO(raw)).convert("RGB"), float(r["ms"])

    def close(self):
        try:
            self.call({"op": "quit"})
        except Exception:
            pass
        try:
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


class OmarchyPilot:
    def __init__(
        self,
        host: str = "local",
        backend_name: str = "openrouter-hybrid",
        planner_key: str = "gpt-6.2-sol",
        out_dir: pathlib.Path | None = None,
        run_id: str | None = None,
        send_vlogs: bool = True,
        pre_redact_local: bool = True,
        agent_name: str | None = None,
        agent_color: str | None = None,
        park_cursor: bool | None = None,
        pause_wait_s: float | None = None,
        capture_format: str = "png",
        capture_quality: int = 85,
        capture_scale: float = 1.0,
        async_audit: bool = False,
        show_hud: bool = True,
    ):
        from .hosts import resolve_host
        resolved_target, _resolved_label = resolve_host(host)
        self.host = resolved_target
        self.requested_host = host
        self.backend_name = backend_name
        self.planner_key = planner_key
        self.capture_format = capture_format
        self.capture_quality = int(capture_quality)
        self.capture_scale = float(capture_scale)
        self.async_audit = bool(async_audit)
        self.show_hud = bool(show_hud)
        self._audit_queue: queue.Queue[Any] | None = None
        self._audit_thread: threading.Thread | None = None
        self._guard_pool = ThreadPoolExecutor(max_workers=2)
        self._hud_lock = threading.Lock()
        self._hud_activity: dict[str, Any] | None = None
        self._hud_toast: dict[str, Any] | None = None
        self._hud_push_pending: bool = False
        self._action_depth: int = 0
        self.hud_topic: str = ""
        self.hud_summary: str = ""
        self.api_key = resolve_openrouter_key()
        self.backend = make_backend(backend_name)
        self.local_redactor = LocalPreUploadRedactor(enabled=pre_redact_local)
        if pre_redact_local:
            # Pre-warm Indra ONNX singleton in background so hop 1 does not pay ~1.1s cold model init
            self._guard_pool.submit(self.local_redactor.warmup)
        self.guard = CredentialGuard(self.backend)
        self.remote = RemoteOmarchy(host=self.host)
        self.run_id = run_id or f"run-{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        default_runs = pathlib.Path.home() / ".local" / "state" / "omarchy-pilot" / "runs" / self.run_id
        self.out_dir = out_dir or default_runs
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.send_vlogs = send_vlogs

        # None = park the cursor/focus only when acting inside a window_scope (shared desktop).
        self.park_cursor = park_cursor
        self.pause_wait_s = float(
            pause_wait_s if pause_wait_s is not None else os.environ.get("OMARCHY_PILOT_PAUSE_WAIT_S", "20")
        )
        self.agent_id = uuid.uuid4().hex[:10]
        self.agent_name = (agent_name or os.environ.get("OMARCHY_PILOT_AGENT") or f"agent-{self.agent_id[:4]}").strip()
        self.agent_color = agent_color or os.environ.get("OMARCHY_PILOT_AGENT_COLOR") or AGENT_COLORS[
            int(hashlib.sha1(self.agent_name.encode()).hexdigest(), 16) % len(AGENT_COLORS)
        ]
        self.agent_scope = ""
        self._register_agent()

        self.frames: list[dict[str, Any]] = []
        self.live_overlays: list[dict[str, Any]] = []
        self.live_spotlight: bool = False
        self.live_expires_at_ms: int = 0
        self.last_ripple: dict[str, Any] | None = None
        self.hud_headline: str = "Omarchy Pilot — Ready"
        self.total_cost_usd: float = 0.0
        self.credential_alerts: int = 0
        self.pre_redacted_count: int = 0
        if self.async_audit:
            self._audit_queue = queue.Queue()
            self._audit_thread = threading.Thread(target=self._audit_worker, name="omarchy-pilot-audit", daemon=True)
            self._audit_thread.start()

    def _audit_worker(self) -> None:
        q = self._audit_queue
        assert q is not None
        while True:
            item = q.get()
            try:
                if item is None:
                    return
                if item == "hud":
                    self._ensure_hud_state()
                    with self._hud_lock:
                        self._hud_push_pending = False
                    if getattr(self, "show_hud", True):
                        self._push_hud()
                else:
                    fn, args, kwargs = item
                    fn(*args, **kwargs)
            except Exception:
                pass
            finally:
                q.task_done()

    def flush_audit(self, timeout_s: float = 15.0) -> None:
        """Wait for all queued async audit frames, HUD updates, and VictoriaLogs records to finish."""
        if self._audit_queue is None:
            return
        deadline = time.perf_counter() + timeout_s
        while self._audit_queue.unfinished_tasks > 0 and time.perf_counter() < deadline:
            time.sleep(0.02)

    def close(self):
        if self._audit_queue is not None:
            self.flush_audit(timeout_s=15.0)
            self._audit_queue.put(None)
            if self._audit_thread is not None:
                self._audit_thread.join(timeout=5.0)
            self._audit_queue = None
            self._audit_thread = None
        self._guard_pool.shutdown(wait=False)
        self.remote.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    # ---- agent pill, pause and input bursts ---------------------------------
    def _register_agent(self):
        try:
            self.remote.call({
                "op": "agent", "id": self.agent_id, "name": self.agent_name,
                "color": self.agent_color, "scope": self.agent_scope,
            })
        except Exception:
            pass   # an older worker / read-only HUD dir must not stop the pilot

    def set_agent(self, name: str | None = None, color: str | None = None, scope: str | None = None):
        if name:
            self.agent_name = name.strip()[:24]
        if color:
            self.agent_color = color
        if scope is not None:
            self.agent_scope = scope
        self._register_agent()

    def is_paused(self) -> bool:
        return bool(self.remote.call({"op": "control"}).get("paused"))

    def pause(self, by: str | None = None) -> dict[str, Any]:
        """Freeze every agent on this desktop. There is deliberately no resume() here."""
        return self.remote.call({"op": "control", "paused": True, "by": by or f"controller:{self.agent_name}"})

    def wait_until_resumed(self, max_wait_s: float | None = None) -> float:
        """Block while the human holds Pause. Returns seconds waited; raises PilotPaused on timeout."""
        limit = self.pause_wait_s if max_wait_s is None else max_wait_s
        t0 = time.perf_counter()
        while True:
            ctl = self.remote.call({"op": "control"})
            if not ctl.get("paused"):
                return time.perf_counter() - t0
            if time.perf_counter() - t0 >= limit:
                raise PilotPaused(
                    f"The desktop on {self.host} is paused (by {ctl.get('by') or 'human'}) and stayed paused for {limit:.0f}s. "
                    "Nothing was captured or clicked. Do not retry in a loop: tell the user, and continue only after "
                    "someone at that machine resumes (HUD Resume button, Super+Shift+Escape, or `omarchy-pilot-hud-cmd resume`)."
                )
            time.sleep(0.25)

    def _scope_address(self, clients: list[dict[str, Any]], window_scope: str | None) -> str | None:
        if not window_scope:
            return None
        needle = window_scope.strip().lower()
        for c in clients:
            if needle in f"{c.get('class', '')} {c.get('title', '')}".lower():
                return c.get("address")
        return None

    def act(
        self,
        steps: list[dict[str, Any]],
        *,
        window_scope: str | None = None,
        clients: list[dict[str, Any]] | None = None,
        focus: bool = False,
        park: bool | None = None,
    ) -> dict[str, Any]:
        """
        Run pointer/keyboard steps as ONE locked burst on the machine.
        Inside a window_scope the burst is polite by default: the cursor and keyboard focus
        go back to where the human (or the sibling agent) had them.
        """
        if park is None:
            park = self.park_cursor if self.park_cursor is not None else bool(window_scope)
        scope_addr = None
        if window_scope and (focus or any(st.get("do") in ("type", "key") for st in steps)):
            if clients is None:
                clients = self.remote.call({"op": "info"}).get("clients", [])
            scope_addr = self._scope_address(clients, window_scope)
        scope_label = window_scope or ""
        if scope_label != self.agent_scope:
            self.agent_scope = scope_label
        return self.remote.call({
            "op": "act", "steps": steps, "park": bool(park), "scope": scope_label,
            "focus": scope_addr if focus else None,     # focus it before the first step
            "expect_focus": scope_addr,                 # and never type unless it has focus
        })

    def _emit_vlog(self, record: dict[str, Any]) -> dict[str, Any]:
        if not self.send_vlogs:
            return {"sent": False, "reason": "disabled"}
        try:
            r = self.remote.call({"op": "vlog", "record": record})
            return {"sent": True, "status": r.get("status"), "ms": r.get("ms")}
        except Exception as e:
            return {"sent": False, "error": str(e)}

    def _ensure_hud_state(self) -> None:
        if not hasattr(self, "_hud_lock"):
            self._hud_lock = threading.Lock()
        if not hasattr(self, "_hud_activity"):
            self._hud_activity = None
        if not hasattr(self, "_hud_toast"):
            self._hud_toast = None
        if not hasattr(self, "_hud_stage_card"):
            self._hud_stage_card = None
        if not hasattr(self, "_hud_push_pending"):
            self._hud_push_pending = False
        if not hasattr(self, "_action_depth"):
            self._action_depth = 0
        if not hasattr(self, "show_hud"):
            self.show_hud = True
        if not hasattr(self, "hud_topic"):
            self.hud_topic = ""
        if not hasattr(self, "hud_summary"):
            self.hud_summary = ""

    def _build_hud_payload(self, *, include_frames: bool = True) -> dict[str, Any]:
        self._ensure_hud_state()
        now_ms = int(time.time() * 1000)
        with self._hud_lock:
            if isinstance(self._hud_activity, dict):
                act_out = dict(self._hud_activity)
                if act_out.get("active"):
                    act_out.setdefault("updated_ms", now_ms)
                    act_out.setdefault("updated_at_ms", act_out["updated_ms"])
                    if "started_ms" in act_out:
                        act_out.setdefault("started_at_ms", act_out["started_ms"])
                    if "expires_at_ms" not in act_out or act_out["expires_at_ms"] is None:
                        act_out["expires_at_ms"] = now_ms + (30000 if act_out.get("busy") else 10000)
            else:
                act_out = {"active": False, "busy": False, "phase": "idle", "phase_label": "Idle"}

            toast_out: dict[str, Any] | None = None
            if isinstance(self._hud_toast, dict) and now_ms <= int(self._hud_toast.get("expires_at_ms", 0)):
                toast_out = dict(self._hud_toast)
            else:
                self._hud_toast = None

            stage_card_out: dict[str, Any] | None = None
            if isinstance(self._hud_stage_card, dict) and self._hud_stage_card.get("active"):
                sc_exp = int(self._hud_stage_card.get("expires_at_ms") or 0)
                if sc_exp <= 0 or now_ms <= sc_exp:
                    stage_card_out = dict(self._hud_stage_card)
                else:
                    self._hud_stage_card = None

            ripple_out = dict(self.last_ripple) if isinstance(self.last_ripple, dict) else self.last_ripple
            overlays_out = list(self.live_overlays)
            spotlight_out = self.live_spotlight
            expires_out = self.live_expires_at_ms
            headline_out = self.hud_headline
            topic_out = getattr(self, "hud_topic", "")
            summary_out = getattr(self, "hud_summary", "")

        frames_out = (
            [
                {
                    "step_num": f["step_num"],
                    "id": f["id"],
                    "title": f["title"],
                    "summary": f["summary"],
                    "timestamp": f["timestamp"],
                    "path": f.get("remote_frame_path", ""),
                    "credential_flagged": f["credential_audit"]["flagged"],
                    "rotation_required": f["credential_audit"]["rotation_required"],
                    "latency_ms": f.get("latency_ms", 0),
                    "models": f.get("models", ""),
                    "agent": f.get("agent", ""),
                    "agent_color": f.get("agent_color", ""),
                }
                for f in self.frames[-50:]
            ]
            if include_frames
            else []
        )

        payload: dict[str, Any] = {
            "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "run_id": self.run_id,
            "headline": headline_out,
            "topic": topic_out,
            "summary": summary_out,
            "spotlight": spotlight_out,
            "expires_at_ms": expires_out,
            "ripple": ripple_out,
            "activity": act_out,
            "monitor": self.remote.monitor,
            "credential_alerts": self.credential_alerts,
            "overlays": overlays_out,
            "frames": frames_out,
        }
        if toast_out is not None:
            payload["toast"] = toast_out
        if stage_card_out is not None:
            payload["stage_card"] = stage_card_out
        return payload

    def _push_hud(
        self,
        frame_img: Image.Image | None = None,
        frame_meta: dict[str, Any] | None = None,
    ):
        self._ensure_hud_state()
        if not getattr(self, "show_hud", True) and frame_img is None:
            return
        frame_name = None
        frame_b64 = None
        if frame_img is not None and frame_meta is not None:
            buf = io.BytesIO()
            hud_img = frame_img
            if self.async_audit:
                # Compact JPEG thumbnail (~35 KB) avoids starving the SSH RPC pipe during fast sprints
                frame_name = f"{frame_meta['step_num']:03d}_{frame_meta['id']}.jpg"
                if hud_img.width > 960:
                    ratio = 960 / hud_img.width
                    hud_img = hud_img.resize((960, int(round(hud_img.height * ratio))), Image.Resampling.BILINEAR)
                hud_img.convert("RGB").save(buf, format="JPEG", quality=80)
            else:
                frame_name = f"{frame_meta['step_num']:03d}_{frame_meta['id']}.png"
                if hud_img.width > 1280:
                    ratio = 1280 / hud_img.width
                    hud_img = hud_img.resize((1280, int(round(hud_img.height * ratio))), Image.Resampling.BILINEAR)
                hud_img.save(buf, format="PNG", compress_level=1)
            frame_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            frame_meta["remote_frame_path"] = f"{self.remote.home}/.local/state/omarchy-pilot-hud/frames/{frame_name}"

        hud_payload = self._build_hud_payload(include_frames=True)
        self.remote.call({
            "op": "hud_state",
            "frame_name": frame_name,
            "frame_png_b64": frame_b64,
            "state": hud_payload,
        })

    def _push_hud_fast(self, *, now: bool = False) -> None:
        """Push HUD state without blocking caller when async_audit=True (coalescing stale updates)."""
        self._ensure_hud_state()
        if not getattr(self, "show_hud", True):
            return
        q = getattr(self, "_audit_queue", None)
        is_worker = threading.current_thread() is getattr(self, "_audit_thread", None)
        if getattr(self, "async_audit", False) and q is not None and not now and not is_worker:
            with self._hud_lock:
                if self._hud_push_pending:
                    return
                self._hud_push_pending = True
                q.put("hud")
            return
        self._push_hud()

    @staticmethod
    def _scope_rect_from_clients(clients: list[dict[str, Any]], window_scope: str | None) -> dict[str, int] | None:
        if not window_scope:
            return None
        needle = window_scope.strip().lower()
        for c in clients:
            hay = f"{c.get('class', '')} {c.get('title', '')}".lower()
            if needle in hay:
                at = c.get("at") or [0, 0]
                sz = c.get("size") or [0, 0]
                if sz[0] > 40 and sz[1] > 40:
                    return {"x": int(at[0]), "y": int(at[1]), "w": int(sz[0]), "h": int(sz[1])}
        return None

    def set_activity(
        self,
        *,
        phase: str,
        detail: str = "",
        phase_label: str | None = None,
        goal: str | None = None,
        route: dict[str, Any] | None = None,
        step_index: int | None = None,
        step_total: int | None = None,
        progress: float | None = None,
        busy: bool | None = None,
        scope: str | None = None,
        scope_rect: dict[str, Any] | None = None,
        latency_ms: int | float | None = None,
        confidence: float | None = None,
        breadcrumbs: list[str] | None = None,
        steps: list[dict[str, Any]] | None = None,
        metrics: dict[str, Any] | None = None,
        ttl_ms: int | None = None,
        now: bool = False,
        show_pill: bool = True,
        show_scope_border: bool = True,
    ) -> dict[str, Any]:
        """Update live HUD activity capsule with automatic secret sanitization and sticky field merging."""
        self._ensure_hud_state()
        now_ms = int(time.time() * 1000)
        phase_norm = str(phase or "idle").strip().lower() or "idle"
        is_busy = (phase_norm not in ("idle", "done", "error", "paused")) if busy is None else bool(busy)
        label = (
            _sanitize_hud_text(phase_label, max_len=48)
            if phase_label is not None
            else _HUD_PHASE_LABELS.get(phase_norm, phase_norm.replace("_", " ").title())
        )
        detail_safe = _sanitize_hud_text(detail, max_len=120)

        with self._hud_lock:
            prev = self._hud_activity if isinstance(self._hud_activity, dict) else None
            prev_active = bool(prev and prev.get("active") and prev.get("phase") != "idle")
            if goal is not None:
                goal_safe = _sanitize_hud_text(goal, max_len=120)
                new_goal_reset = (not prev_active) or (prev.get("goal", "") != goal_safe)
            else:
                goal_safe = prev.get("goal", "") if prev_active else ""
                new_goal_reset = not prev_active

            started_ms = now_ms if new_goal_reset else int(prev.get("started_ms") or now_ms)

            if scope is not None:
                scope_safe = _sanitize_hud_text(scope, max_len=48)
            elif not new_goal_reset and prev:
                scope_safe = prev.get("scope", "")
            else:
                scope_safe = _sanitize_hud_text(getattr(self, "agent_scope", ""), max_len=48)

            if scope_rect is not None:
                rect_out = {
                    "x": int(scope_rect.get("x", 0)),
                    "y": int(scope_rect.get("y", 0)),
                    "w": int(scope_rect.get("w", 0)),
                    "h": int(scope_rect.get("h", 0)),
                }
            elif not new_goal_reset and prev and isinstance(prev.get("scope_rect"), dict):
                rect_out = dict(prev["scope_rect"])
            else:
                rect_out = None

            if breadcrumbs is not None:
                crumbs_out = [_sanitize_hud_text(b, max_len=48) for b in breadcrumbs if str(b).strip()][-12:]
            elif not new_goal_reset and prev and isinstance(prev.get("breadcrumbs"), list):
                crumbs_out = list(prev["breadcrumbs"])
            else:
                crumbs_out = []

            if steps is not None:
                steps_out = []
                for idx, s in enumerate(steps[:24], start=1):
                    if not isinstance(s, dict):
                        continue
                    s_copy: dict[str, Any] = {
                        "id": _sanitize_hud_text(s.get("id") or f"step_{idx}", max_len=32),
                        "label": _sanitize_hud_text(s.get("label") or s.get("title") or s.get("id") or f"Step {idx}", max_len=64),
                        "status": str(s.get("status") or "pending"),
                    }
                    if s.get("latency_ms") is not None:
                        s_copy["latency_ms"] = int(round(float(s["latency_ms"])))
                    steps_out.append(s_copy)
            elif not new_goal_reset and prev and isinstance(prev.get("steps"), list):
                steps_out = [dict(s) for s in prev["steps"]]
            else:
                steps_out = []

            idx_out = int(step_index) if step_index is not None else (prev.get("step_index") if (not new_goal_reset and prev) else None)
            total_out = int(step_total) if step_total is not None else (prev.get("step_total") if (not new_goal_reset and prev) else None)

            if progress is not None:
                prog_out: float | None = round(max(0.0, min(1.0, float(progress))), 4)
            elif phase_norm == "done":
                prog_out = 1.0
            elif idx_out is not None and total_out:
                prog_out = round(max(0.0, min(1.0, float(idx_out) / max(1, int(total_out)))), 4)
            elif not new_goal_reset and prev:
                prog_out = prev.get("progress")
            else:
                prog_out = None

            if metrics is not None:
                metrics_out = {
                    _sanitize_hud_text(k, max_len=32): (
                        _sanitize_hud_text(v, max_len=48) if isinstance(v, str) else v
                    )
                    for k, v in metrics.items()
                }
            elif not new_goal_reset and prev and isinstance(prev.get("metrics"), dict):
                metrics_out = dict(prev["metrics"])
            else:
                metrics_out = {}

            if route is not None and isinstance(route, dict):
                route_out: dict[str, Any] | None = {
                    "from": _sanitize_hud_text(route.get("from", ""), max_len=48),
                    "to": _sanitize_hud_text(route.get("to", ""), max_len=48),
                    "current": _sanitize_hud_text(route.get("current", ""), max_len=48),
                }
                if route.get("budget_s") is not None:
                    route_out["budget_s"] = round(float(route["budget_s"]), 2)
            elif not new_goal_reset and prev and isinstance(prev.get("route"), dict):
                route_out = dict(prev["route"])
            else:
                route_out = None

            if ttl_ms is not None:
                expires_ms = (now_ms + int(ttl_ms)) if int(ttl_ms) > 0 else 0
            else:
                expires_ms = now_ms + (30000 if is_busy else 10000)

            act: dict[str, Any] = {
                "active": True,
                "busy": is_busy,
                "phase": phase_norm,
                "phase_label": label,
                "detail": detail_safe,
                "goal": goal_safe,
                "started_ms": started_ms,
                "started_at_ms": started_ms,
                "updated_ms": now_ms,
                "updated_at_ms": now_ms,
                "expires_at_ms": expires_ms,
                "scope": scope_safe,
                "breadcrumbs": crumbs_out,
                "steps": steps_out,
                "metrics": metrics_out,
                "agent": getattr(self, "agent_name", ""),
                "agent_color": getattr(self, "agent_color", "#3B74D4"),
                "show_pill": bool(show_pill),
                "show_scope_border": bool(show_scope_border),
            }
            if idx_out is not None:
                act["step_index"] = idx_out
            if total_out is not None:
                act["step_total"] = total_out
            if prog_out is not None:
                act["progress"] = prog_out
            if route_out is not None:
                act["route"] = route_out
            if rect_out is not None:
                act["scope_rect"] = rect_out
            if latency_ms is not None:
                act["latency_ms"] = int(round(float(latency_ms)))
            if confidence is not None:
                act["confidence"] = round(float(confidence), 3)

            self._hud_activity = act
            if goal_safe:
                self.hud_topic = goal_safe
            if detail_safe:
                self.hud_summary = detail_safe

        self._push_hud_fast(now=now)
        return dict(act)

    def clear_activity(self, *, now: bool = True, clear_stage_card: bool = True) -> None:
        """Clear active HUD activity capsule, any active toast, and optionally any stage card."""
        self._ensure_hud_state()
        now_ms = int(time.time() * 1000)
        with self._hud_lock:
            self._hud_activity = {
                "active": False,
                "busy": False,
                "phase": "idle",
                "phase_label": _HUD_PHASE_LABELS["idle"],
                "updated_ms": now_ms,
            }
            self._hud_toast = None
            if clear_stage_card:
                self._hud_stage_card = None
        self._push_hud_fast(now=now)

    def show_stage_message(
        self,
        title: str,
        body: str = "",
        *,
        route_from: str = "",
        route_to: str = "",
        budget_s: float | None = None,
        badge: str = "",
        countdown: str = "",
        position: str = "center",
        color: str = "#7dcfff",
        dim_background: bool = False,
        ttl_ms: int = 8000,
        now: bool = True,
    ) -> dict[str, Any]:
        """Show a large, boxless floating narration card on the Quickshell stage (no empty midair box)."""
        self._ensure_hud_state()
        now_ms = int(time.time() * 1000)
        card: dict[str, Any] = {
            "active": True,
            "title": _sanitize_hud_text(title, max_len=120),
            "body": _sanitize_hud_text(body, max_len=280),
            "route_from": _sanitize_hud_text(route_from, max_len=48),
            "route_to": _sanitize_hud_text(route_to, max_len=48),
            "badge": _sanitize_hud_text(badge, max_len=40),
            "countdown": _sanitize_hud_text(countdown, max_len=24),
            "position": "top" if str(position).lower() == "top" else "center",
            "color": str(color or "#7dcfff"),
            "dim_background": bool(dim_background),
            "updated_ms": now_ms,
            "expires_at_ms": (now_ms + max(250, int(ttl_ms))) if int(ttl_ms) > 0 else 0,
        }
        if budget_s is not None:
            card["budget_s"] = round(float(budget_s), 2)
        with self._hud_lock:
            self._hud_stage_card = card
        self._push_hud_fast(now=now)
        return dict(card)

    def clear_stage_message(self, *, now: bool = True) -> None:
        """Dismiss any floating boxless stage narration card cleanly."""
        self._ensure_hud_state()
        with self._hud_lock:
            self._hud_stage_card = None
        self._push_hud_fast(now=now)

    def _mask_hud_overlay_for_box(
        self,
        img: Image.Image,
        *,
        active_capsule: bool | None = None,
    ) -> tuple[Image.Image, tuple[int, int, int, int] | None]:
        """
        Mask the bottom-center HUD capsule/toast zone before visual box grounding so `jev`
        cannot click through our own click-through Quickshell status pill/toast.
        """
        self._ensure_hud_state()
        if active_capsule is None:
            if not getattr(self, "show_hud", True):
                return img, None
            with self._hud_lock:
                act_live = bool(isinstance(self._hud_activity, dict) and self._hud_activity.get("active"))
                toast_live = isinstance(self._hud_toast, dict)
            active_capsule = act_live or toast_live
        if not active_capsule:
            return img, None

        w, h = img.size
        if w < 300 or h < 240:
            return img, None
        x0 = int(round(w * 0.20))
        x1 = int(round(w * 0.80))
        y0 = max(0, h - max(135, int(round(h * 0.16))))
        y1 = h
        masked = img.copy()
        ImageDraw.Draw(masked).rectangle([x0, y0, x1, y1], fill=(20, 24, 34))
        return masked, (x0, y0, x1, y1)

    def dismiss_page_banner(
        self,
        img: Image.Image,
        *,
        window_scope: str | None = None,
        clients: list[dict[str, Any]] | None = None,
        phys_offset: tuple[int, int] = (0, 0),
        phys_size: tuple[int, int] | None = None,
        ocr_text: str = "",
        force_check: bool = False,
    ) -> dict[str, Any]:
        """
        Zero-LLM banner auto-dismisser: when fundraising, cookie, or ad banners take over the
        top viewport, locate its close button (`✕`) with `jev` and click it cleanly.
        """
        hit = detect_banner_in_text(ocr_text)
        if not force_check and not hit:
            return {"dismissed": False, "reason": "no_banner_detected"}

        w, h = img.size
        top_h = max(120, int(round(h * 0.62)))
        top_crop = img.crop((0, 0, w, top_h))
        box = self.backend.locate_box(
            top_crop,
            "the X close button at the top right corner of the donation or advertising banner",
            0.36,
        )
        self.total_cost_usd += box.cost_usd
        if not box.found:
            return {"dismissed": False, "reason": "close_button_not_found", "banner_hit": hit, "box_ms": round(box.latency_ms, 1)}

        lcx, lcy = box.center_px(top_crop.width, top_crop.height)
        # Never click inside Chromium's top tab/window close strip (~top 7% of window)
        min_safe_y = max(44, int(round(h * 0.07)))
        if lcy < min_safe_y or lcy > top_h:
            return {"dismissed": False, "reason": "outside_safe_banner_band", "banner_hit": hit, "box_ms": round(box.latency_ms, 1)}

        pw, ph = phys_size or (w, h)
        sx = pw / max(1, w)
        sy = ph / max(1, h)
        cx = int(round(lcx * sx)) + int(phys_offset[0])
        cy = int(round(lcy * sy)) + int(phys_offset[1])

        self.emit_click_ripple(
            cx,
            cy,
            label="Close banner",
            color="#f59e0b",
            meta={"label": "Dismiss banner ✕", "confidence": round(box.confidence, 3), "latency_ms": round(box.latency_ms, 1), "kind": "banner"},
            now=False,
        )
        self.emit_action_toast("Cleared banner", "Closed top donation/ad banner", kind="info", icon="✕", ttl_ms=2000, now=False)
        self.act(
            [{"do": "click", "x": cx, "y": cy, "double": False}],
            window_scope=window_scope,
            clients=clients,
            park=False,
        )
        return {
            "dismissed": True,
            "banner_hit": hit,
            "center_px": [cx, cy],
            "confidence": round(box.confidence, 3),
            "box_ms": round(box.latency_ms, 1),
        }

    def ensure_clean_browser_extension(self) -> str | None:
        """
        Install the local pure-CSS MV3 Clean Stage extension on the remote host once per session
        so Chromium hides fundraising/cookie banners before first paint. Returns remote extension path.
        """
        cached = getattr(self, "_clean_ext_dir", None)
        if isinstance(cached, str) and cached:
            return cached
        ext_src = PKG_DIR / "browser_assets" / "clean_stage_ext"
        manifest_file = ext_src / "manifest.json"
        css_file = ext_src / "clean.css"
        if not manifest_file.is_file() or not css_file.is_file():
            return None
        try:
            remote_dir = f"{self.remote.home}/.local/state/omarchy-pilot-hud/clean_stage_ext"
            self.remote.call({
                "op": "write_file",
                "path": f"{remote_dir}/manifest.json",
                "content": manifest_file.read_text(encoding="utf-8"),
            })
            self.remote.call({
                "op": "write_file",
                "path": f"{remote_dir}/clean.css",
                "content": css_file.read_text(encoding="utf-8"),
            })
            self._clean_ext_dir = remote_dir
            return remote_dir
        except Exception:
            return None

    def emit_action_toast(
        self,
        title: str,
        detail: str = "",
        *,
        kind: str = "info",
        icon: str = "",
        color: str | None = None,
        ttl_ms: int = 2200,
        secret: bool = False,
        now: bool = False,
    ) -> dict[str, Any]:
        """Emit an ephemeral, secret-sanitized action toast to the HUD."""
        self._ensure_hud_state()
        now_ms = int(time.time() * 1000)
        kind_norm = str(kind or "info").strip().lower() or "info"
        default_colors = {
            "info": "#3B74D4",
            "click": "#1D54B5",
            "type": "#5A4CA8",
            "key": "#1E6F8C",
            "scroll": "#5F6A78",
            "success": "#15805B",
            "warn": "#C27803",
            "warning": "#C27803",
            "error": "#D9411E",
            "secret": "#C27803",
        }
        toast: dict[str, Any] = {
            "id": uuid.uuid4().hex[:8],
            "ts": str(time.time_ns()),
            "created_ms": now_ms,
            "expires_at_ms": now_ms + max(100, int(ttl_ms)),
            "title": _sanitize_hud_text(title, secret=False, max_len=64),
            "detail": _sanitize_hud_text(detail, secret=secret, max_len=96),
            "kind": kind_norm,
            "icon": str(icon or "")[:8],
            "color": color or default_colors.get(kind_norm, "#3B74D4"),
        }
        with self._hud_lock:
            self._hud_toast = toast
        self._push_hud_fast(now=now)
        return dict(toast)

    def _resolve_window_region(
        self,
        clients: list[dict[str, Any]],
        window_scope: str | None,
    ) -> tuple[list[int] | None, tuple[int, int]]:
        """
        If `window_scope` matches an open Hyprland window (class or title substring),
        return (logical_region [x, y, w, h], physical_offset (ox, oy)) so screenshots
        capture ONLY that window and clicks/annotations map back to full-screen coords!
        """
        if not window_scope:
            return None, (0, 0)
        needle = window_scope.strip().lower()
        scale = float(self.remote.monitor.get("scale", 1.0)) or 1.0
        for c in clients:
            hay = f"{c.get('class', '')} {c.get('title', '')}".lower()
            if needle in hay:
                at = c.get("at") or [0, 0]
                sz = c.get("size") or [0, 0]
                if sz[0] > 40 and sz[1] > 40:
                    lx, ly, lw, lh = int(at[0]), int(at[1]), int(sz[0]), int(sz[1])
                    return [lx, ly, lw, lh], (int(round(lx * scale)), int(round(ly * scale)))
        return None, (0, 0)

    @staticmethod
    def _visible_clients_for_capture(
        clients: list[dict[str, Any]],
        *,
        window_scope: str | None = None,
        active_addr: str | None = None,
        workspace: int | None = None,
    ) -> list[dict[str, Any]]:
        """Filter clients to only those on the captured workspace (fail-safe: keep clients with no workspace)."""
        if not clients:
            return []
        target_ws: int | None = int(workspace) if workspace is not None else None
        if target_ws is None and window_scope:
            needle = window_scope.strip().lower()
            for c in clients:
                hay = f"{c.get('class', '')} {c.get('title', '')}".lower()
                if needle in hay and c.get("workspace") is not None:
                    target_ws = int(c["workspace"])
                    break
        if target_ws is None and active_addr:
            for c in clients:
                if c.get("address") == active_addr and c.get("workspace") is not None:
                    target_ws = int(c["workspace"])
                    break
        if target_ws is None:
            return list(clients)
        return [
            c for c in clients
            if c.get("workspace") is None or int(c["workspace"]) == target_ws
        ]

    def _pre_scrub(
        self,
        raw_img: Image.Image,
        *,
        step_id: str,
        clients: list[dict[str, Any]],
        region_logical: list[int] | None,
        window_scope: str | None = None,
        active_addr: str | None = None,
        workspace: int | None = None,
        probe_phrases: list[str] | None = None,
    ) -> tuple[Image.Image, LocalPreRedactResult]:
        scale = float(self.remote.monitor.get("scale", 1.0)) or 1.0
        reg_off = (region_logical[0], region_logical[1]) if region_logical else (0, 0)
        visible_clients = self._visible_clients_for_capture(
            clients, window_scope=window_scope, active_addr=active_addr, workspace=workspace,
        )
        scrub_kw: dict[str, Any] = dict(
            clients=visible_clients,
            region_offset=reg_off,
            scale=scale,
            cache_key=(window_scope or "").strip().lower() or "<screen>",
        )
        if probe_phrases:
            scrub_kw["probe_phrases"] = probe_phrases
        try:
            scrubbed, pre_res = self.local_redactor.scrub_before_upload(raw_img, **scrub_kw)
        except TypeError:
            scrub_kw.pop("probe_phrases", None)
            scrubbed, pre_res = self.local_redactor.scrub_before_upload(raw_img, **scrub_kw)
        if pre_res.prevented:
            self.pre_redacted_count += 1
            self._emit_vlog(
                build_vlog_event(
                    host=self.host,
                    run_id=self.run_id,
                    step_id=step_id,
                    event="credential_prevented_pre_upload",
                    severity="warning",
                    message=(
                        f"PRE-UPLOAD SECRET PREVENTED LOCALLY ({pre_res.engine}, {pre_res.latency_ms:.0f}ms) — "
                        f"masked {len(pre_res.boxes_px)} region(s) BEFORE sending to OpenRouter; rotation NOT required."
                    ),
                    extra={
                        "prevented_exposure": True,
                        "rotation_required": False,
                        "local_engine": pre_res.engine,
                        "local_rules_hit": pre_res.rules_hit,
                        "local_ms": round(pre_res.latency_ms, 1),
                    },
                )
            )
        return scrubbed, pre_res

    def capture_safe(
        self,
        step_id: str,
        *,
        window_scope: str | None = None,
        workspace: int | None = None,
        update_hud: bool = True,
    ) -> tuple[Image.Image, Image.Image, CredentialAudit, float, list[dict]]:
        """
        Capture screen (optionally scoped to one window/workspace):
          1. Runs LocalPreUploadRedactor (Indra OCR + password-manager mask) BEFORE any upload!
          2. Runs cloud CredentialGuard (`liquid/d1.3-ultra`) on the pre-scrubbed image as safety net.
        """
        self._ensure_hud_state()
        emit_async_hud = bool(
            update_hud
            and getattr(self, "async_audit", False)
            and getattr(self, "_audit_queue", None) is not None
            and getattr(self, "show_hud", True)
        )
        nested = getattr(self, "_action_depth", 0) > 0 or bool(
            isinstance(self._hud_activity, dict) and self._hud_activity.get("goal")
        )
        if emit_async_hud:
            self.set_activity(phase="capturing", detail=f"Capturing {step_id}", scope=window_scope)

        if workspace is not None:
            self.remote.call({"op": "workspace", "id": int(workspace)})
            time.sleep(0.15)
        info = self.remote.call({"op": "info"})
        if info.get("paused"):
            raise PilotPaused(f"The desktop on {self.host} is paused; no screenshot taken.")
        if info.get("locked"):
            raise DesktopLocked(f"The desktop on {self.host} is locked; no screenshot taken.")
        clients = info.get("clients", [])
        region_logical, _ = self._resolve_window_region(clients, window_scope)
        scope_rect = self._scope_rect_from_clients(clients, window_scope)
        raw_img, cap_ms = self.remote.screenshot(
            region=region_logical, fmt=self.capture_format, quality=self.capture_quality
        )
        if emit_async_hud:
            self.set_activity(
                phase="redacting",
                detail="Local OCR + CredentialGuard",
                scope=window_scope,
                scope_rect=scope_rect,
            )
        scrubbed_img, _pre_res = self._pre_scrub(
            raw_img,
            step_id=step_id,
            clients=clients,
            region_logical=region_logical,
            window_scope=window_scope,
            active_addr=info.get("active"),
            workspace=workspace,
        )
        visible_clients = self._visible_clients_for_capture(
            clients, window_scope=window_scope, active_addr=info.get("active"), workspace=workspace,
        )
        safe_img, audit = self.guard.inspect_and_redact(scrubbed_img, clients=visible_clients if not window_scope else [])
        self.total_cost_usd += audit.cost_usd
        if audit.flagged:
            self.credential_alerts += 1
            vlog_rec = build_vlog_event(
                host=self.host,
                run_id=self.run_id,
                step_id=step_id,
                event="credential_exposure_detected",
                severity="critical",
                message=(
                    "CREDENTIAL DETECTED ON SCREEN — REDACTED FROM SAVED SCREENSHOTS — "
                    "ROTATE CREDENTIAL IMMEDIATELY (raw frame was sent to OpenRouter)"
                ),
                audit=audit,
                extra={
                    "open_windows": [f"{c.get('class')}:{c.get('title')}" for c in clients],
                    "redacted_boxes_px": audit.redacted_boxes_px,
                },
            )
            self._emit_vlog(vlog_rec)
        if emit_async_hud and not nested:
            self.set_activity(
                phase="done",
                detail=f"Captured in {cap_ms:.0f}ms",
                scope=window_scope,
                scope_rect=scope_rect,
                latency_ms=int(round(cap_ms)),
                ttl_ms=5000,
            )
        return scrubbed_img, safe_img, audit, cap_ms, clients

    def record_frame(
        self,
        *,
        step_id: str,
        title: str,
        summary: str,
        safe_img: Image.Image,
        audit: CredentialAudit,
        boxes: list[dict[str, Any]] | None = None,
        banner: str | None = None,
        latency_ms: float = 0.0,
        models: str = "",
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._ensure_hud_state()
        extra_out = dict(extra or {})
        with self._hud_lock:
            act = self._hud_activity if isinstance(self._hud_activity, dict) else None
            if act and act.get("active"):
                extra_out.setdefault("phase", act.get("phase", ""))
                if act.get("goal"):
                    extra_out.setdefault("goal", act["goal"])
                if act.get("breadcrumbs"):
                    extra_out.setdefault("breadcrumbs", list(act["breadcrumbs"]))
                if act.get("confidence") is not None:
                    extra_out.setdefault("confidence", act["confidence"])

        step_num = len(self.frames) + 1
        annotated = draw_annotations_on_image(safe_img, boxes or [], banner=banner)
        local_path = self.out_dir / f"{step_num:03d}_{step_id}.png"
        annotated.save(local_path, compress_level=1)

        entry: dict[str, Any] = {
            "step_num": step_num,
            "id": step_id,
            "title": title,
            "summary": summary,
            "timestamp": dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S UTC"),
            "local_path": str(local_path),
            "credential_audit": audit.to_dict(),
            "boxes": boxes or [],
            "latency_ms": round(latency_ms, 1),
            "models": models,
            "agent": self.agent_name,
            "agent_color": self.agent_color,
            "extra": extra_out,
        }
        self.frames.append(entry)
        self._push_hud(frame_img=annotated, frame_meta=entry)

        vlog_res = self._emit_vlog(
            build_vlog_event(
                host=self.host,
                run_id=self.run_id,
                step_id=step_id,
                event="ui_action",
                severity="warning" if audit.flagged else "info",
                message=f"[{title}] {summary}",
                audit=audit,
                extra={"latency_ms": round(latency_ms, 1), "models": models, **extra_out},
            )
        )
        entry["victorialogs"] = vlog_res
        return entry

    def set_live_overlays(
        self,
        overlays: list[dict[str, Any]],
        headline: str | None = None,
        spotlight: bool | None = None,
        ttl_seconds: float = 0.0,
    ):
        if overlays:
            solved = solve_annotation_layout(
                overlays,
                int(self.remote.monitor["width"]),
                int(self.remote.monitor["height"]),
            )
            self.live_overlays = solved
            self.live_spotlight = (len(solved) > 1) if spotlight is None else spotlight
            self.live_expires_at_ms = int((time.time() + ttl_seconds) * 1000) if ttl_seconds > 0 else 0
        else:
            self.live_overlays = []
            self.live_spotlight = False
            self.live_expires_at_ms = 0
        if headline is not None:
            self.hud_headline = headline
        self._push_hud()

    def clear_live_overlays(self):
        self.live_overlays = []
        self.live_spotlight = False
        self.live_expires_at_ms = 0
        self._push_hud()

    def emit_click_ripple(
        self,
        x: int,
        y: int,
        label: str = "",
        color: str = "#3B74D4",
        *,
        meta: dict[str, Any] | None = None,
        now: bool = False,
    ):
        """Show a brief self-fading 420ms click ripple on the live desktop without leaving sticky boxes."""
        self._ensure_hud_state()
        ripple: dict[str, Any] = {
            "x": int(x),
            "y": int(y),
            "label": _sanitize_hud_text(label, max_len=40),
            "color": color,
            "ts": str(time.time_ns()),
        }
        if isinstance(meta, dict) and meta:
            clean_meta: dict[str, Any] = {}
            for k, v in meta.items():
                ks = _sanitize_hud_text(k, max_len=32)
                if not ks:
                    continue
                if isinstance(v, str):
                    clean_meta[ks] = _sanitize_hud_text(v, max_len=64)
                elif isinstance(v, (bool, int, float)) or v is None:
                    clean_meta[ks] = v
                else:
                    clean_meta[ks] = _sanitize_hud_text(v, max_len=64)
            if clean_meta:
                ripple["meta"] = clean_meta
        with self._hud_lock:
            self.last_ripple = ripple
        self._push_hud_fast(now=now)

    def _capture_and_locate_parallel(
        self,
        step_id: str,
        target: str,
        box_cutoff: float,
        *,
        window_scope: str | None = None,
        workspace: int | None = None,
    ) -> tuple[Image.Image, Image.Image, CredentialAudit, BoxResult, LocalPreRedactResult, float, tuple[int, int], list[dict]]:
        """
        Ultra-fast safe pipeline:
          1. Captures screen (or ONLY `window_scope` region so sibling agents stay isolated).
          2. Runs LocalPreUploadRedactor (Indra OCR) BEFORE any upload!
          3. Runs cloud CredentialGuard (`liquid/d1.3-ultra`) AND `box` (`~typesafe/jev-latest`)
             simultaneously in parallel on the pre-scrubbed frame.
        """
        if workspace is not None:
            self.remote.call({"op": "workspace", "id": int(workspace)})
            time.sleep(0.15)
        info = self.remote.call({"op": "info"})
        if info.get("paused"):
            raise PilotPaused(f"The desktop on {self.host} is paused; no screenshot taken.")
        clients = info.get("clients", [])
        region_logical, phys_offset = self._resolve_window_region(clients, window_scope)
        raw_img, cap_ms = self.remote.screenshot(
            region=region_logical, fmt=self.capture_format, quality=self.capture_quality
        )
        scrubbed_img, pre_res = self._pre_scrub(
            raw_img,
            step_id=step_id,
            clients=clients,
            region_logical=region_logical,
            window_scope=window_scope,
            active_addr=info.get("active"),
            workspace=workspace,
        )
        visible_clients = self._visible_clients_for_capture(
            clients, window_scope=window_scope, active_addr=info.get("active"), workspace=workspace,
        )

        box_img, mask_rect = self._mask_hud_overlay_for_box(scrubbed_img)
        f_guard = self._guard_pool.submit(self.guard.inspect_and_redact, scrubbed_img, visible_clients if not window_scope else [])
        f_box = self._guard_pool.submit(self.backend.locate_box, box_img, target, box_cutoff)
        safe_img, audit = f_guard.result()
        box = f_box.result()
        if mask_rect is not None and box.found:
            bcx, bcy = box.center_px(box_img.width, box_img.height)
            if mask_rect[0] <= bcx <= mask_rect[2] and mask_rect[1] <= bcy <= mask_rect[3]:
                box.found = False

        self.total_cost_usd += audit.cost_usd + box.cost_usd
        if audit.flagged:
            self.credential_alerts += 1
            self._emit_vlog(
                build_vlog_event(
                    host=self.host,
                    run_id=self.run_id,
                    step_id=step_id,
                    event="credential_exposure_detected",
                    severity="critical",
                    message=(
                        "CREDENTIAL DETECTED ON SCREEN — REDACTED FROM SAVED SCREENSHOTS — "
                        "ROTATE CREDENTIAL IMMEDIATELY (raw frame was sent to OpenRouter)"
                    ),
                    audit=audit,
                    extra={
                        "open_windows": [f"{c.get('class')}:{c.get('title')}" for c in clients],
                        "redacted_boxes_px": audit.redacted_boxes_px,
                    },
                )
            )
        return scrubbed_img, safe_img, audit, box, pre_res, cap_ms, phys_offset, clients

    def wait_window_title_change(
        self,
        window_scope: str | None,
        prev_title: str,
        *,
        timeout_s: float = 4.0,
        poll_ms: float = 20.0,
        settle_ms: float = 0.0,
        ignore_substrings: list[str] | None = None,
        require_substrings: list[str] | None = None,
    ) -> dict[str, Any]:
        """Fast local-socket Hyprland title change wait (avoids hardcoded post-click sleeps)."""
        return self.remote.call({
            "op": "wait_title",
            "window_scope": window_scope,
            "prev_title": prev_title,
            "timeout_s": float(timeout_s),
            "poll_ms": float(poll_ms),
            "settle_ms": float(settle_ms),
            "ignore_substrings": ignore_substrings or [],
            "require_substrings": require_substrings or [],
        })

    def capture_for_pipeline(
        self,
        step_id: str,
        *,
        window_scope: str | None = None,
        workspace: int | None = None,
        probe_phrases: list[str] | None = None,
        use_capture_scoped: bool = True,
    ) -> dict[str, Any]:
        """
        Capture + local pre-redaction + start cloud CredentialGuard asynchronously.
        Uses single-RPC `capture_scoped` (eliminating a separate `info` SSH round-trip) and
        passes clean `<=1280px` JPEG bytes straight through without PIL re-encoding.
        """
        t_cap0 = time.perf_counter()
        if workspace is not None:
            self.remote.call({"op": "workspace", "id": int(workspace)})
            time.sleep(0.15)

        preencoded_data_url: str | None = None
        clients: list[dict[str, Any]] = []
        region_logical: list[int] | None = None
        phys_offset = (0, 0)
        phys_size = (int(self.remote.monitor["width"]), int(self.remote.monitor["height"]))

        t_ss0 = time.perf_counter()
        used_scoped = False
        if use_capture_scoped:
            try:
                r = self.remote.call({
                    "op": "capture_scoped",
                    "window_scope": window_scope,
                    "format": self.capture_format,
                    "quality": self.capture_quality,
                    "scale": self.capture_scale,
                })
                if r.get("img_b64"):
                    b64_img = r["img_b64"]
                    raw_bytes = base64.b64decode(b64_img)
                    raw_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                    remote_cap_ms = float(r.get("ms", 0.0))
                    clients = r.get("clients") or []
                    region_logical = r.get("region")
                    po = r.get("phys_offset") or [0, 0]
                    ps = r.get("phys_size") or list(phys_size)
                    phys_offset = (int(po[0]), int(po[1]))
                    phys_size = (int(ps[0]), int(ps[1]))
                    if (r.get("format") == "jpeg") and raw_img.width <= 1280:
                        preencoded_data_url = f"data:image/jpeg;base64,{b64_img}"
                    used_scoped = True
            except (PilotPaused, DesktopLocked):
                raise
            except Exception:
                used_scoped = False

        if not used_scoped:
            info = self.remote.call({"op": "info"})
            if info.get("paused"):
                raise PilotPaused(f"The desktop on {self.host} is paused; no screenshot taken.")
            clients = info.get("clients", [])
            region_logical, phys_offset = self._resolve_window_region(clients, window_scope)
            t_ss0 = time.perf_counter()
            raw_img, remote_cap_ms = self.remote.screenshot(
                region=region_logical,
                fmt=self.capture_format,
                quality=self.capture_quality,
                scale=self.capture_scale,
            )
            mon_scale = float(self.remote.monitor.get("scale", 1.0)) or 1.0
            if region_logical:
                phys_size = (int(round(region_logical[2] * mon_scale)), int(round(region_logical[3] * mon_scale)))
        ss_wall_ms = (time.perf_counter() - t_ss0) * 1000.0

        scrubbed_img, pre_res = self._pre_scrub(
            raw_img,
            step_id=step_id,
            clients=clients,
            region_logical=region_logical,
            window_scope=window_scope,
            workspace=workspace,
            probe_phrases=probe_phrases,
        )
        # SECURITY INVARIANT: never reuse raw JPEG bytes if local redaction masked any pixels!
        if pre_res.prevented:
            preencoded_data_url = None

        visible_clients = self._visible_clients_for_capture(
            clients, window_scope=window_scope, workspace=workspace,
        )
        guard_future: Future = self._guard_pool.submit(
            self.guard.inspect_and_redact,
            scrubbed_img,
            visible_clients if not window_scope else [],
            preencoded_data_url=preencoded_data_url,
        )
        return {
            "step_id": step_id,
            "window_scope": window_scope,
            "clients": clients,
            "region_logical": region_logical,
            "phys_offset": phys_offset,
            "phys_size": phys_size,
            "scrubbed_img": scrubbed_img,
            "preencoded_data_url": preencoded_data_url,
            "pre_res": pre_res,
            "remote_cap_ms": remote_cap_ms,
            "screenshot_wall_ms": round(ss_wall_ms, 1),
            "capture_total_ms": round((time.perf_counter() - t_cap0) * 1000.0, 1),
            "guard_future": guard_future,
            "_guard_resolved": None,
        }

    def resolve_captured_guard(self, captured: dict[str, Any]) -> tuple[Image.Image, CredentialAudit]:
        """Resolve and account for a pipelined frame's CredentialGuard future (idempotent)."""
        if captured.get("_guard_resolved") is not None:
            return captured["_guard_resolved"]
        safe_img, audit = captured["guard_future"].result()
        captured["_guard_resolved"] = (safe_img, audit)
        self.total_cost_usd += audit.cost_usd
        if audit.flagged:
            self.credential_alerts += 1
            self._emit_vlog(
                build_vlog_event(
                    host=self.host,
                    run_id=self.run_id,
                    step_id=captured["step_id"],
                    event="credential_exposure_detected",
                    severity="critical",
                    message=(
                        "CREDENTIAL DETECTED ON SCREEN — REDACTED FROM SAVED SCREENSHOTS — "
                        "ROTATE CREDENTIAL IMMEDIATELY (raw frame was sent to OpenRouter)"
                    ),
                    audit=audit,
                    extra={
                        "open_windows": [f"{c.get('class')}:{c.get('title')}" for c in captured["clients"]],
                        "redacted_boxes_px": audit.redacted_boxes_px,
                    },
                )
            )
        return safe_img, audit

    def click_on_captured_frame(
        self,
        captured: dict[str, Any],
        target: str,
        *,
        step_id: str | None = None,
        title: str | None = None,
        note: str = "",
        double: bool = False,
        type_text: str | None = None,
        submit: bool = False,
        box_cutoff: float = 0.55,
        annotate: bool = False,
        ttl_seconds: float = 0.0,
        record_audit_frame: bool = True,
        emit_ripple: bool = True,
        park: bool | None = None,
        wait_for_guard_before_click: bool = False,
    ) -> dict[str, Any]:
        """
        Run visual `box` localization + click directly on an already-captured & pre-scrubbed frame.
        When `async_audit=True` and `wait_for_guard_before_click=False`, the click executes as soon
        as `box` returns while CredentialGuard finishes and gates the async audit frame save/HUD push.
        """
        t0 = time.perf_counter()
        sid = step_id or captured["step_id"]
        scrubbed_img: Image.Image = captured["scrubbed_img"]
        pre_res: LocalPreRedactResult = captured["pre_res"]
        ox, oy = captured["phys_offset"]
        clients = captured["clients"]
        window_scope = captured["window_scope"]

        box_img, mask_rect = self._mask_hud_overlay_for_box(scrubbed_img)
        box = self.backend.locate_box(box_img, target, box_cutoff)
        self.total_cost_usd += box.cost_usd
        if mask_rect is not None and box.found:
            bcx, bcy = box.center_px(box_img.width, box_img.height)
            if mask_rect[0] <= bcx <= mask_rect[2] and mask_rect[1] <= bcy <= mask_rect[3]:
                box.found = False

        lx0, ly0, lx1, ly1 = box.rect_px(scrubbed_img.width, scrubbed_img.height)
        pw, ph = captured.get("phys_size") or (scrubbed_img.width, scrubbed_img.height)
        px0, py0, px1, py1 = box.rect_px(pw, ph)
        pcx, pcy = box.center_px(pw, ph)
        x0, y0, x1, y1 = px0 + ox, py0 + oy, px1 + ox, py1 + oy
        cx, cy = pcx + ox, pcy + oy

        act_res: dict[str, Any] = {}
        act_t0 = time.perf_counter()
        if wait_for_guard_before_click or not self.async_audit:
            safe_img, audit = self.resolve_captured_guard(captured)
        else:
            safe_img, audit = None, None

        if box.found:
            if annotate:
                src_lum = safe_img if safe_img is not None else scrubbed_img
                overlays = [{
                    "id": sid,
                    "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                    "title": title or sid,
                    "explanation": note or target,
                    "color": "#15805B",
                    "box_is_dark": _box_mean_luminance(src_lum, lx0, ly0, lx1, ly1) < 110,
                    "show_crosshair": True,
                }]
                self.set_live_overlays(
                    overlays,
                    headline=f"Clicking: {title or target[:48]}",
                    spotlight=False,
                    ttl_seconds=ttl_seconds,
                )
            elif emit_ripple:
                ripple_meta = {
                    "label": _sanitize_hud_text(title or sid, max_len=40),
                    "confidence": round(box.confidence, 3),
                    "latency_ms": round(box.latency_ms, 1),
                    "double": bool(double),
                    "submit": bool(submit),
                    "kind": "double_click" if double else "click",
                }
                self.emit_click_ripple(cx, cy, label=title or sid, color="#3B74D4", meta=ripple_meta)

            burst: list[dict[str, Any]] = [{"do": "click", "x": cx, "y": cy, "double": double}]
            if type_text:
                burst[0]["after_s"] = 0.10
                burst.append({"do": "type", "text": type_text})
                if submit:
                    burst[-1]["after_s"] = 0.08
                    burst.append({"do": "key", "key": "Return"})
                if emit_ripple:
                    self.emit_action_toast(
                        "Typing input",
                        _summarize_typed_input(type_text, submit=submit),
                        kind="type",
                        icon="⌨",
                    )
            act_res = self.act(burst, window_scope=window_scope, clients=clients, park=park)
        act_wall_ms = (time.perf_counter() - act_t0) * 1000.0
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        saved_boxes = [{
            "id": sid, "x0": lx0, "y0": ly0, "x1": lx1, "y1": ly1,
            "title": title or sid, "explanation": "", "color": "#15805B", "show_crosshair": True,
        }] if box.found else []

        def _finalize_audit():
            s_img, aud = self.resolve_captured_guard(captured)
            return self.record_frame(
                step_id=sid,
                title=title or f"Click: {target[:42]}",
                summary=note or f"Localized ({cx},{cy}) conf={box.confidence:.2f} in {box.latency_ms:.0f}ms (pre-ocr {pre_res.latency_ms:.0f}ms, click {wall_ms:.0f}ms)",
                safe_img=s_img,
                audit=aud,
                boxes=saved_boxes,
                banner=f"{sid}: ({cx},{cy}) conf={box.confidence:.2f} {box.latency_ms:.0f}ms [{box.model}]",
                latency_ms=wall_ms,
                models=f"{box.model} + {aud.check_model} + {pre_res.engine}",
                extra={
                    "found": box.found,
                    "center_px": [cx, cy],
                    "confidence": round(box.confidence, 3),
                    "box_ms": round(box.latency_ms, 1),
                    "pre_redact": pre_res.to_dict(),
                    "window_scope": window_scope,
                    "capture_ms": captured["remote_cap_ms"],
                    "act_ms": act_res.get("ms"),
                    "parked": act_res.get("parked"),
                    "wall_ms": wall_ms,
                },
            )

        if record_audit_frame:
            if self.async_audit and self._audit_queue is not None:
                self._audit_queue.put((_finalize_audit, (), {}))
            else:
                return _finalize_audit()

        return {
            "id": sid,
            "found": box.found,
            "center_px": [cx, cy],
            "box_rect_px": [x0, y0, x1, y1],
            "confidence": round(box.confidence, 3),
            "box_ms": round(box.latency_ms, 1),
            "box_model": box.model,
            "box_cost_usd": box.cost_usd,
            "pre_redact": pre_res.to_dict(),
            "act_ms": round(act_wall_ms, 1),
            "remote_act_ms": act_res.get("ms"),
            "parked": act_res.get("parked"),
            "wall_ms": wall_ms,
            "extra": {
                "found": box.found,
                "center_px": [cx, cy],
                "confidence": round(box.confidence, 3),
                "box_ms": round(box.latency_ms, 1),
                "pre_redact": pre_res.to_dict(),
                "capture_ms": captured["remote_cap_ms"],
                "act_ms": act_res.get("ms"),
                "wall_ms": wall_ms,
            },
        }

    def locate_and_click(
        self,
        target: str,
        *,
        step_id: str = "click",
        title: str | None = None,
        note: str = "",
        double: bool = False,
        type_text: str | None = None,
        submit: bool = False,
        box_cutoff: float = 0.55,
        annotate: bool = False,
        ttl_seconds: float = 0.0,
        window_scope: str | None = None,
        workspace: int | None = None,
        record_audit_frame: bool = True,
    ) -> dict[str, Any]:
        """
        Fast single-action click with local Indra OCR pre-redaction + parallel guard/box
        + cross-agent pointer lock + optional window isolation.
        """
        t0 = time.perf_counter()
        paused_s = 0.0
        contended = 0
        while True:
            try:
                return self._locate_and_click_once(
                    target, t0=t0, paused_s=paused_s, step_id=step_id, title=title, note=note, double=double,
                    type_text=type_text, submit=submit, box_cutoff=box_cutoff, annotate=annotate,
                    ttl_seconds=ttl_seconds, window_scope=window_scope, workspace=workspace,
                    record_audit_frame=record_audit_frame,
                )
            except PilotPaused:
                # Paused before the capture or between capture and click: wait, then look again.
                # The screen the human leaves behind is not the one we located on.
                paused_s += self.wait_until_resumed(max(0.0, self.pause_wait_s - paused_s))
                time.sleep(0.2)
            except PointerContended:
                contended += 1
                if contended > 2:
                    raise
                time.sleep(0.5)

    def _locate_and_click_once(
        self,
        target: str,
        *,
        t0: float,
        paused_s: float,
        step_id: str,
        title: str | None,
        note: str,
        double: bool,
        type_text: str | None,
        submit: bool,
        box_cutoff: float,
        annotate: bool,
        ttl_seconds: float,
        window_scope: str | None,
        workspace: int | None,
        record_audit_frame: bool,
    ) -> dict[str, Any]:
        self._ensure_hud_state()
        self._action_depth += 1
        emit_async_hud = bool(
            getattr(self, "async_audit", False)
            and getattr(self, "_audit_queue", None) is not None
            and getattr(self, "show_hud", True)
        )
        in_outer = self._action_depth > 1
        try:
            if emit_async_hud:
                self.set_activity(
                    phase="locating",
                    detail=_sanitize_hud_text(target, max_len=72),
                    scope=window_scope,
                )
            raw_img, safe_img, audit, box, pre_res, cap_ms, (ox, oy), clients = self._capture_and_locate_parallel(
                step_id, target, box_cutoff, window_scope=window_scope, workspace=workspace
            )
            scope_rect = self._scope_rect_from_clients(clients, window_scope)
            lx0, ly0, lx1, ly1 = box.rect_px(raw_img.width, raw_img.height)
            lcx, lcy = box.center_px(raw_img.width, raw_img.height)
            # Map scoped-window coordinates back to full-screen physical pixels
            x0, y0, x1, y1 = lx0 + ox, ly0 + oy, lx1 + ox, ly1 + oy
            cx, cy = lcx + ox, lcy + oy

            overlays = []
            act_res: dict[str, Any] = {}
            action_kind = "double_click" if double else "click"
            if box.found:
                if emit_async_hud:
                    self.set_activity(
                        phase="clicking",
                        detail=_sanitize_hud_text(title or target, max_len=72),
                        scope=window_scope,
                        scope_rect=scope_rect,
                        confidence=round(box.confidence, 3),
                        latency_ms=int(round(box.latency_ms)),
                    )
                if annotate:
                    overlays = [{
                        "id": step_id,
                        "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                        "title": title or step_id,
                        "explanation": note or target,
                        "color": "#15805B",
                        "box_is_dark": _box_mean_luminance(safe_img, lx0, ly0, lx1, ly1) < 110,
                        "show_crosshair": True,
                    }]
                    self.set_live_overlays(
                        overlays,
                        headline=f"Clicking: {title or target[:48]}",
                        spotlight=False,
                        ttl_seconds=ttl_seconds,
                    )
                else:
                    ripple_meta = {
                        "label": _sanitize_hud_text(title or step_id, max_len=40),
                        "confidence": round(box.confidence, 3),
                        "latency_ms": round(box.latency_ms, 1),
                        "double": bool(double),
                        "submit": bool(submit),
                        "kind": action_kind,
                    }
                    self.emit_click_ripple(cx, cy, label=title or step_id, color="#3B74D4", meta=ripple_meta)

                burst: list[dict[str, Any]] = [{"do": "click", "x": cx, "y": cy, "double": double}]
                if type_text:
                    burst[0]["after_s"] = 0.10
                    burst.append({"do": "type", "text": type_text})
                    if submit:
                        burst[-1]["after_s"] = 0.08
                        burst.append({"do": "key", "key": "Return"})
                    typed_summary = _summarize_typed_input(type_text, submit=submit)
                    self.emit_action_toast("Typing input", typed_summary, kind="type", icon="⌨")
                act_res = self.act(burst, window_scope=window_scope, clients=clients)

            wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if emit_async_hud and not in_outer:
                self.set_activity(
                    phase="done" if box.found else "error",
                    detail=_sanitize_hud_text(title or target, max_len=72) if box.found else f"Target not found: {_sanitize_hud_text(target, max_len=48)}",
                    scope=window_scope,
                    scope_rect=scope_rect,
                    confidence=round(box.confidence, 3),
                    latency_ms=int(round(wall_ms)),
                    ttl_ms=5000,
                )

            if not record_audit_frame:
                return {
                    "id": step_id,
                    "found": box.found,
                    "center_px": [cx, cy],
                    "confidence": round(box.confidence, 3),
                    "box_ms": round(box.latency_ms, 1),
                    "pre_redact": pre_res.to_dict(),
                    "wall_ms": wall_ms,
                    "paused_s": round(paused_s, 1),
                    "parked": act_res.get("parked"),
                    "credential_audit": audit.to_dict(),
                }

            saved_boxes = [{
                "id": step_id, "x0": lx0, "y0": ly0, "x1": lx1, "y1": ly1,
                "title": title or step_id, "explanation": "", "color": "#15805B", "show_crosshair": True,
            }] if box.found else []

            frame_extra = {
                "found": box.found,
                "center_px": [cx, cy],
                "confidence": round(box.confidence, 3),
                "box_ms": round(box.latency_ms, 1),
                "pre_redact": pre_res.to_dict(),
                "window_scope": window_scope,
                "capture_ms": cap_ms,
                "act_ms": act_res.get("ms"),
                "parked": act_res.get("parked"),
                "paused_s": round(paused_s, 1),
                "wall_ms": wall_ms,
                "phase": "clicking",
                "action": action_kind,
            }

            if self.async_audit and self._audit_queue is not None:
                self._audit_queue.put((
                    self.record_frame,
                    (),
                    dict(
                        step_id=step_id,
                        title=title or f"Click: {target[:42]}",
                        summary=note or f"Localized ({cx},{cy}) conf={box.confidence:.2f} in {box.latency_ms:.0f}ms (pre-ocr {pre_res.latency_ms:.0f}ms, total {wall_ms:.0f}ms)",
                        safe_img=safe_img,
                        audit=audit,
                        boxes=saved_boxes,
                        banner=f"{step_id}: ({cx},{cy}) conf={box.confidence:.2f} {box.latency_ms:.0f}ms [{box.model}]",
                        latency_ms=wall_ms,
                        models=f"{box.model} + {audit.check_model} + {pre_res.engine}",
                        extra=frame_extra,
                    ),
                ))
                return {
                    "id": step_id,
                    "found": box.found,
                    "center_px": [cx, cy],
                    "confidence": round(box.confidence, 3),
                    "box_ms": round(box.latency_ms, 1),
                    "pre_redact": pre_res.to_dict(),
                    "wall_ms": wall_ms,
                    "paused_s": round(paused_s, 1),
                    "parked": act_res.get("parked"),
                    "credential_audit": audit.to_dict(),
                    "extra": frame_extra,
                }

            return self.record_frame(
                step_id=step_id,
                title=title or f"Click: {target[:42]}",
                summary=note or f"Localized ({cx},{cy}) conf={box.confidence:.2f} in {box.latency_ms:.0f}ms (pre-ocr {pre_res.latency_ms:.0f}ms, total {wall_ms:.0f}ms)",
                safe_img=safe_img,
                audit=audit,
                boxes=saved_boxes,
                banner=f"{step_id}: ({cx},{cy}) conf={box.confidence:.2f} {box.latency_ms:.0f}ms [{box.model}]",
                latency_ms=wall_ms,
                models=f"{box.model} + {audit.check_model} + {pre_res.engine}",
                extra=frame_extra,
            )
        finally:
            self._action_depth = max(0, self._action_depth - 1)

    def autonomous_run(
        self,
        steps: list[dict[str, Any]],
        *,
        goal: str | None = None,
        annotate: bool = False,
        box_cutoff: float = 0.50,
        settle_s: float = 0.45,
        window_scope: str | None = None,
        workspace: int | None = None,
        scroll_if_missing: bool = True,
        max_scroll_retries: int = 2,
        stop_on_miss: bool = True,
    ) -> dict[str, Any]:
        """
        Pure System-1 Autonomous Sprint with optional window/workspace isolation
        and automatic scroll-to-find retries when a target is below the fold!
        """
        self._ensure_hud_state()
        self._action_depth += 1
        t_all = time.perf_counter()
        results: list[dict[str, Any]] = []
        aborted_at: str | None = None
        abort_reason: str | None = None
        paused = False

        step_items: list[dict[str, Any]] = []
        for idx, st in enumerate(steps, start=1):
            sid = str(st.get("id") or f"auto_{idx}")
            act_name = str(st.get("action") or "click")
            if act_name == "key":
                lbl = f"Key {st.get('key', '')}".strip()
            elif act_name == "scroll":
                lbl = "Scroll page"
            else:
                lbl = _sanitize_hud_text(st.get("title") or st.get("target") or sid, max_len=48)
            step_items.append({"id": sid, "label": lbl, "status": "pending"})

        goal_label = _sanitize_hud_text(goal, max_len=96) if goal else f"Autonomous run ({len(steps)} steps)"
        try:
            self.set_activity(
                phase="locating",
                detail=f"Starting {len(steps)} step(s)",
                goal=goal_label,
                step_index=0,
                step_total=len(steps),
                progress=0.0,
                scope=window_scope,
                steps=step_items,
            )

            for i, st in enumerate(steps, start=1):
                sid = st.get("id") or f"auto_{i}"
                step_items[i - 1]["status"] = "active"
                action_name = st.get("action", "click")
                step_phase = (
                    "waiting"
                    if st.get("wait_for")
                    else ("scrolling" if action_name == "scroll" else ("typing" if action_name == "key" else "locating"))
                )
                self.set_activity(
                    phase=step_phase,
                    detail=step_items[i - 1]["label"],
                    step_index=i,
                    step_total=len(steps),
                    progress=(i - 1) / max(1, len(steps)),
                    steps=step_items,
                )
                step_t0 = time.perf_counter()
                try:
                    stop = self._autonomous_step(
                        i, st, sid, results,
                        annotate=annotate, box_cutoff=box_cutoff, window_scope=window_scope, workspace=workspace,
                        scroll_if_missing=scroll_if_missing, max_scroll_retries=max_scroll_retries, stop_on_miss=stop_on_miss,
                    )
                except PilotPaused as e:
                    # The human took over and did not hand back in time: yield cleanly, keep what was done.
                    aborted_at, abort_reason, paused = sid, str(e), True
                    step_items[i - 1]["status"] = "paused"
                    self.set_activity(
                        phase="paused",
                        detail="Paused by human",
                        step_index=i,
                        step_total=len(steps),
                        steps=step_items,
                        ttl_ms=10000,
                    )
                    break
                if stop:
                    aborted_at, abort_reason = sid, stop
                    step_items[i - 1]["status"] = "error"
                    self.set_activity(
                        phase="error",
                        detail=_sanitize_hud_text(stop, max_len=80),
                        step_index=i,
                        step_total=len(steps),
                        steps=step_items,
                        ttl_ms=10000,
                    )
                    break
                step_items[i - 1]["status"] = "done"
                step_items[i - 1]["latency_ms"] = int(round((time.perf_counter() - step_t0) * 1000.0))
                wait_s = float(st.get("wait_s", settle_s))
                if wait_s > 0 and i < len(steps):
                    time.sleep(wait_s)

            if not annotate:
                try:
                    self.clear_live_overlays()
                except PilotPaused:
                    pass

            total_ms = round((time.perf_counter() - t_all) * 1000.0, 1)
            if aborted_at is None:
                self.set_activity(
                    phase="done",
                    detail=f"Completed {len(results)}/{len(steps)} steps in {total_ms:.0f}ms",
                    step_index=len(steps),
                    step_total=len(steps),
                    progress=1.0,
                    steps=step_items,
                    latency_ms=int(round(total_ms)),
                    ttl_ms=5000,
                )
        finally:
            self._action_depth = max(0, self._action_depth - 1)

        return {
            "ok": aborted_at is None,
            "paused": paused,
            "completed_steps": len(results),
            "requested_steps": len(steps),
            "aborted_at": aborted_at,
            "abort_reason": abort_reason,
            "total_ms": total_ms,
            "avg_ms_per_step": round(total_ms / max(1, len(results)), 1),
            "pre_redacted_count": self.pre_redacted_count,
            "credential_alerts": self.credential_alerts,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "steps": results,
        }

    def _act_waiting(self, steps: list[dict[str, Any]], **kw) -> dict[str, Any]:
        """act(), but a Pause in the middle is waited out (up to pause_wait_s) instead of failing."""
        while True:
            try:
                return self.act(steps, **kw)
            except PilotPaused:
                self.wait_until_resumed()

    def _autonomous_step(
        self,
        i: int,
        st: dict[str, Any],
        sid: str,
        results: list[dict[str, Any]],
        *,
        annotate: bool,
        box_cutoff: float,
        window_scope: str | None,
        workspace: int | None,
        scroll_if_missing: bool,
        max_scroll_retries: int,
        stop_on_miss: bool,
    ) -> str | None:
        """Run one sprint step. Returns an abort reason, or None to carry on."""
        action = st.get("action", "click")
        target = st.get("target")
        step_scope = st.get("window_scope", window_scope)
        step_scroll_retry = bool(st.get("scroll_if_missing", scroll_if_missing))

        wf = st.get("wait_for")
        if wf:
            q = wf if isinstance(wf, str) else wf["question"]
            td = "The expected page or UI element is visible and loaded." if isinstance(wf, str) else wf.get("true", "Visible.")
            fd = "The page is still loading or showing a different screen." if isinstance(wf, str) else wf.get("false", "Not visible.")
            ready = False
            for _attempt in range(3):
                self.wait_until_resumed()
                raw_chk, _, _, _, _ = self.capture_safe(f"{sid}_wait", window_scope=step_scope, workspace=workspace)
                nr = self.backend.check_noul(raw_chk, q, td, fd, cutoff=0.65)
                self.total_cost_usd += nr.cost_usd
                if nr.verdict == "yes":
                    ready = True
                    break
                time.sleep(0.6)
            if not ready and stop_on_miss:
                return f"wait_for condition not met: {q}"

        def scope_center() -> tuple[int, int, list[dict[str, Any]]]:
            info = self.remote.call({"op": "info"})
            clients = info.get("clients", [])
            reg, _ = self._resolve_window_region(clients, step_scope)
            scale = float(self.remote.monitor.get("scale", 1.0)) or 1.0
            if reg:
                return int(round((reg[0] + reg[2] * 0.5) * scale)), int(round((reg[1] + reg[3] * 0.5) * scale)), clients
            return self.remote.monitor["width"] // 2, self.remote.monitor["height"] // 2, clients

        if action == "key":
            # In a scoped sprint the previous burst handed focus back, so focus the window again first.
            self.emit_action_toast("Keypress", _sanitize_hud_text(str(st["key"]), max_len=32), kind="key", icon="⌨")
            self._act_waiting([{"do": "key", "key": st["key"]}], window_scope=step_scope, focus=True)
            results.append({"id": sid, "action": "key", "key": st["key"], "ok": True})
            return None
        if action == "scroll":
            dx, dy, clients = scope_center()
            delta_val = int(st.get("delta", -5))
            self.emit_action_toast("Scroll", f"delta={delta_val}", kind="scroll", icon="↕")
            self._act_waiting(
                [{"do": "scroll", "x": int(st.get("x", dx)), "y": int(st.get("y", dy)), "delta": delta_val}],
                window_scope=step_scope, clients=clients,
            )
            results.append({"id": sid, "action": "scroll", "ok": True})
            return None

        click_kw = dict(
            double=(action == "double_click"),
            type_text=st.get("type_text") or st.get("text"),
            submit=bool(st.get("submit", False)),
            box_cutoff=box_cutoff,
            annotate=annotate,
            window_scope=step_scope,
            workspace=workspace,
        )
        res = self.locate_and_click(
            target, step_id=sid, title=st.get("title") or f"Auto #{i}: {str(target)[:34]}", note=st.get("note", ""), **click_kw
        )
        found = res.get("extra", {}).get("found", res.get("found", False))

        # Auto-scroll retry if target wasn't visible above the fold!
        retries = 0
        while not found and step_scroll_retry and retries < max_scroll_retries:
            retries += 1
            sx, sy, clients = scope_center()
            self._act_waiting([{"do": "scroll", "x": sx, "y": sy, "delta": -6}], window_scope=step_scope, clients=clients)
            time.sleep(0.35)
            res = self.locate_and_click(
                target,
                step_id=f"{sid}_scroll{retries}",
                title=st.get("title") or f"Auto #{i} (after scroll {retries})",
                note=f"Located after auto-scroll retry #{retries}",
                **click_kw,
            )
            found = res.get("extra", {}).get("found", res.get("found", False))

        results.append(res)
        if not found and stop_on_miss:
            return f"target not localized above cutoff ({box_cutoff}) after {retries} scroll retries: {target}"
        return None

    def annotate_topic(
        self,
        topic: str,
        step_id: str = "annotate",
        ttl_seconds: float = 20.0,
        window_scope: str | None = None,
    ) -> dict[str, Any]:
        """
        Live visual explainer with local pre-redaction, optional window isolation,
        non-overlapping layout, 2.5x magnifier loupe, and automatic TTL fade-out!
        """
        self._ensure_hud_state()
        self._action_depth += 1
        try:
            self.set_activity(phase="annotating", detail=_sanitize_hud_text(topic, max_len=80), scope=window_scope)
            info = self.remote.call({"op": "info"})
            _, (ox, oy) = self._resolve_window_region(info.get("clients", []), window_scope)
            raw_img, safe_img, audit, _, _ = self.capture_safe(step_id, window_scope=window_scope)
            aplan: AnnotationPlan = plan_annotations(self.api_key, self.planner_key, safe_img, topic)
            self.total_cost_usd += aplan.cost_usd

            overlays: list[dict[str, Any]] = []
            box_ms_sum = 0.0
            box_model = ""
            for idx, c in enumerate(aplan.callouts[:4], start=1):
                box: BoxResult = self.backend.locate_box(raw_img, c["target"], cutoff=0.45)
                self.total_cost_usd += box.cost_usd
                box_ms_sum += box.latency_ms
                box_model = box.model
                if box.found:
                    lx0, ly0, lx1, ly1 = box.rect_px(raw_img.width, raw_img.height)
                    x0, y0, x1, y1 = lx0 + ox, ly0 + oy, lx1 + ox, ly1 + oy
                    bw, bh = lx1 - lx0, ly1 - ly0
                    is_dark = _box_mean_luminance(safe_img, lx0, ly0, lx1, ly1) < 115.0
                    loupe_path = ""
                    if (bw < 160 or bh < 64) and not audit.flagged:
                        loupe_name = f"loupe_{step_id}_{idx}.png"
                        loupe_b64 = _make_loupe_b64(safe_img, lx0, ly0, lx1, ly1, zoom=2.5, size=112)
                        lr = self.remote.call({
                            "op": "hud_state",
                            "frame_name": loupe_name,
                            "frame_png_b64": loupe_b64,
                            "state": self._build_hud_payload(include_frames=False),
                        })
                        loupe_path = lr.get("frame_path") or ""
                    overlays.append({
                        "id": c.get("id", f"c{idx}"),
                        "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                        "title": c.get("title", "Key Point"),
                        "explanation": c.get("explanation", ""),
                        "color": c.get("color", "#3B74D4"),
                        "box_is_dark": is_dark,
                        "loupe_path": loupe_path,
                        "confidence": round(box.confidence, 3),
                        "latency_ms": round(box.latency_ms, 1),
                        "show_crosshair": False,
                    })

            self.set_live_overlays(overlays, headline=aplan.headline, spotlight=True, ttl_seconds=ttl_seconds)
            time.sleep(0.45)
            _, safe_with_hud, audit2, _, _ = self.capture_safe(f"{step_id}_live")

            self.set_activity(
                phase="done",
                detail=f"Annotated {len(overlays)} region(s)",
                scope=window_scope,
                latency_ms=int(round(box_ms_sum)),
                ttl_ms=5000,
            )

            entry = self.record_frame(
                step_id=step_id,
                title=aplan.headline,
                summary=aplan.overview,
                safe_img=safe_with_hud,
                audit=audit2 if audit2.flagged else audit,
                boxes=[],  # Already rendered natively on screen by Quickshell!
                latency_ms=box_ms_sum,
                models=f"{aplan.model} + {box_model} + {audit.check_model}",
                extra={
                    "callouts": overlays,
                    "plan_ms": round(aplan.latency_ms, 1),
                    "box_total_ms": round(box_ms_sum, 1),
                    "phase": "annotating",
                    "action": "annotate",
                },
            )
            return {"plan": aplan, "overlays": overlays, "frame": entry}
        finally:
            self._action_depth = max(0, self._action_depth - 1)

    def open_companion_panel(self, html_content: str, filename: str = "companion.html"):
        """Write an HTML explainer/comparison panel on omarchy and open it in Hyprland split-screen."""
        remote_path = f"{self.remote.home}/.local/state/omarchy-pilot-hud/{filename}"
        self.remote.call({"op": "write_file", "path": remote_path, "content": html_content})
        self.remote.call({
            "op": "launch",
            "cmd": [
                "chromium",
                "--disable-extensions",
                "--user-data-dir=/tmp/omarchy-pilot-companion-profile",
                "--no-first-run",
                "--no-default-browser-check",
                f"--app=file://{remote_path}",
            ],
        })

    def save_report(self) -> pathlib.Path:
        report = {
            "run_id": self.run_id,
            "host": self.host,
            "monitor": self.remote.monitor,
            "backend": self.backend_name,
            "planner": self.planner_key,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "credential_alerts": self.credential_alerts,
            "frame_count": len(self.frames),
            "frames": self.frames,
        }
        p = self.out_dir / "report.json"
        p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return p


_GALLERY_FONT_FILES = (
    # (css family, weight, file) — only the faces the gallery actually sets, to keep the page light.
    ("Bricolage Grotesque", 700, "BricolageGrotesque-Bold.ttf"),
    ("Work Sans", 400, "WorkSans-Regular.ttf"),
    ("Red Hat Mono", 400, "RedHatMono-Regular.ttf"),
)


def _gallery_font_faces() -> str:
    """Inline the bundled OFL fonts as data: URIs so the gallery stays offline and self-contained.

    Missing files are skipped silently; the CSS font stacks then fall back to the host/system faces.
    """
    global _GALLERY_FONT_CSS
    if _GALLERY_FONT_CSS is not None:
        return _GALLERY_FONT_CSS
    font_dir = pathlib.Path(__file__).resolve().parent / "assets" / "fonts"
    rules = []
    for family, weight, fname in _GALLERY_FONT_FILES:
        try:
            data = (font_dir / fname).read_bytes()
        except OSError:
            continue
        b64 = base64.b64encode(data).decode("ascii")
        rules.append(
            f"@font-face{{font-family:'{family}';font-style:normal;font-weight:{weight};font-display:swap;"
            f"src:url(data:font/ttf;base64,{b64}) format('truetype');}}"
        )
    _GALLERY_FONT_CSS = "\n".join(rules)
    return _GALLERY_FONT_CSS


_GALLERY_FONT_CSS: str | None = None

_GALLERY_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__TITLE__</title>
<style>
__FONTS__
  :root {
    /* Host (T3) theme tokens win when present; Ulm instrument defaults otherwise. */
    --g-fg: var(--foreground, #132238);
    --g-muted: var(--muted-foreground, #4B5B70);
    --g-rule: var(--border, #C5CBC2);
    --g-radius: min(var(--radius, 4px), 4px);
    /* Calibrated signal colours: fixed, so audit states read the same in every theme. */
    --sig-cobalt: #3B74D4;
    --sig-optical: #1D54B5;
    --sig-emerald: #15805B;
    --sig-ochre: #C27803;
    --sig-vermilion: #D9411E;
    --sig-vermilion-fill: #C43A19; /* text-bearing vermilion fill, white ink clears 4.5:1 */
    --well: #132238;
    --well-rule: #2B4162;
    --ink: #F2F4F0;
    --font-display: 'Bricolage Grotesque', var(--font-sans, system-ui), sans-serif;
    --font-body: 'Work Sans', var(--font-sans, system-ui), sans-serif;
    --font-data: 'Red Hat Mono', var(--font-mono, ui-monospace), monospace;
    --ease-out: cubic-bezier(0.16, 1, 0.3, 1);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: var(--font-body);
    font-synthesis: none;
    color: var(--g-fg);
    -webkit-font-smoothing: antialiased;
  }
  ::selection { background: rgba(59, 116, 212, 0.28); }
  .g { display: flex; flex-direction: column; gap: 16px; width: 100%; min-width: 0; }
  .num, .data { font-family: var(--font-data); font-variant-numeric: tabular-nums; }

  /* Header */
  .g-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 8px 24px; flex-wrap: wrap; }
  .g-titles { min-width: 0; flex: 1 1 320px; }
  .g-title {
    margin: 0; font-family: var(--font-display); font-weight: 700;
    font-size: 21px; line-height: 1.2; letter-spacing: -0.012em; text-wrap: balance;
  }
  .meta-strip { display: none; margin: 4px 0 0; font-size: 13px; line-height: 1.45; color: var(--g-muted); }
  .meta-strip.visible { display: block; }
  .meta-strip .goal { color: var(--g-fg); }
  .meta-strip .crumbs::before { content: ""; display: inline-block; width: 1px; height: 11px; margin: 0 10px -1px; background: var(--g-rule); }
  .meta-strip .crumbs:empty::before, .meta-strip .goal:empty + .crumbs::before { display: none; }
  .audit-sum { margin: 2px 0 0; font-size: 13px; color: var(--g-muted); display: flex; align-items: center; gap: 8px; white-space: nowrap; }
  .pip { display: inline-block; width: 8px; height: 8px; border-radius: 1px; background: var(--sig-emerald); flex: none; }
  .pip.alert { background: var(--sig-vermilion); }

  /* Viewer: instrument well + viewfinder registration brackets + audit strip */
  .viewer { margin: 0; }
  .well {
    background: var(--well); border: 1px solid var(--well-rule);
    border-radius: var(--g-radius) var(--g-radius) 0 0; overflow: hidden;
  }
  /* Readouts live in the well's own band so they never cover the evidence. */
  .well-head {
    display: flex; justify-content: space-between; align-items: baseline; gap: 12px;
    padding: 7px 14px; border-bottom: 1px solid var(--well-rule); color: #BCC6D2; font-size: 12px;
  }
  .well-head .counter { color: var(--ink); font-size: 13px; letter-spacing: 0.02em; }
  .frame {
    position: relative; padding: 14px; aspect-ratio: 16 / 10; max-height: 520px; margin: 0 auto;
    display: flex; align-items: center; justify-content: center;
  }
  .frame img { display: block; width: 100%; height: 100%; object-fit: contain; }
  .frame .empty { color: #BCC6D2; font-size: 14px; max-width: 40ch; text-align: center; line-height: 1.5; padding: 16px; }
  .vf { position: absolute; inset: 5px; pointer-events: none; transition: inset 280ms var(--ease-out); }
  .vf.hunt { inset: 0; transition: none; }
  .vf i {
    position: absolute; width: 22px; height: 22px; border: 0 solid var(--ink);
    filter: drop-shadow(0 0 1px rgba(10, 18, 32, 0.95));
  }
  .vf i:nth-child(1) { top: 0; left: 0; border-top-width: 2px; border-left-width: 2px; }
  .vf i:nth-child(2) { top: 0; right: 0; border-top-width: 2px; border-right-width: 2px; }
  .vf i:nth-child(3) { bottom: 0; left: 0; border-bottom-width: 2px; border-left-width: 2px; }
  .vf i:nth-child(4) { bottom: 0; right: 0; border-bottom-width: 2px; border-right-width: 2px; }
  .viewer.flagged .vf i { border-color: var(--sig-vermilion); }
  .audit-bar {
    display: flex; align-items: center; gap: 6px 16px; flex-wrap: wrap;
    padding: 10px 16px; border-radius: 0 0 var(--g-radius) var(--g-radius);
    background: var(--sig-emerald); color: #FFFFFF; font-size: 13px; line-height: 1.4;
  }
  .audit-bar.alert { background: var(--sig-vermilion-fill); }
  .audit-bar .stamp { font-family: var(--font-display); font-weight: 700; font-size: 14px; letter-spacing: 0.04em; white-space: nowrap; }
  .audit-bar .why { flex: 1 1 200px; min-width: 0; }
  .audit-bar .log { white-space: nowrap; opacity: 0.92; }

  /* Transport */
  .transport { display: flex; flex-direction: column; gap: 6px; }
  .controls-row { display: flex; align-items: center; justify-content: space-between; gap: 10px 16px; flex-wrap: wrap; }
  .btns { display: flex; gap: 6px; }
  .btn {
    display: inline-flex; align-items: center; gap: 6px; height: 32px; padding: 0 12px;
    font: inherit; font-size: 13px; color: var(--g-fg); background: transparent;
    border: 1px solid var(--g-rule); border-radius: var(--g-radius); cursor: pointer;
    transition: background-color 120ms ease, border-color 120ms ease;
  }
  .btn svg { width: 14px; height: 14px; flex: none; }
  .btn:hover:not(:disabled) { background: color-mix(in srgb, var(--g-fg) 7%, transparent); }
  .btn:disabled { opacity: 0.4; cursor: default; }
  .btn.primary { background: var(--sig-optical); border-color: var(--sig-optical); color: var(--ink); min-width: 84px; justify-content: center; }
  .btn.primary:hover { background: #18489C; }
  .btn.primary.active { background: var(--well); border-color: var(--well); }
  .progress { position: relative; width: 100%; height: 28px; cursor: pointer; }
  .progress .track { position: absolute; left: 0; right: 0; top: 12px; height: 4px; background: color-mix(in srgb, var(--g-fg) 14%, transparent); }
  .progress-fill { position: absolute; left: 0; top: 12px; height: 4px; width: 0%; background: var(--sig-cobalt); transition: width 200ms var(--ease-out); }
  .progress .tick { position: absolute; top: 8px; width: 1px; height: 12px; background: color-mix(in srgb, var(--g-fg) 35%, transparent); }
  .progress .flag { position: absolute; top: 4px; width: 4px; height: 20px; margin-left: -2px; background: var(--sig-vermilion); }
  .speed { display: inline-flex; border: 1px solid var(--g-rule); border-radius: var(--g-radius); overflow: hidden; }
  .speed-btn {
    height: 30px; min-width: 42px; padding: 0 8px; border: 0; background: transparent; cursor: pointer;
    font-family: var(--font-data); font-variant-numeric: tabular-nums; font-size: 12px; color: var(--g-muted);
  }
  .speed-btn + .speed-btn { border-left: 1px solid var(--g-rule); }
  .speed-btn:hover { color: var(--g-fg); }
  .speed-btn.active { background: var(--g-fg); color: var(--background, #E8EAE5); }

  /* Step record */
  .step { display: flex; flex-direction: column; gap: 6px; margin-top: 8px; }
  .step-title { margin: 0; font-family: var(--font-display); font-weight: 700; font-size: 17px; line-height: 1.3; text-wrap: balance; }
  .summary { margin: 0; font-size: 14px; line-height: 1.55; max-width: 72ch; }
  .facts {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(118px, 1fr));
    margin: 10px 0 0; border-top: 1px solid var(--g-rule);
  }
  .facts div { padding: 8px 12px 8px 0; min-width: 0; }
  .facts dt { font-size: 12px; color: var(--g-muted); margin-bottom: 2px; }
  .facts dd { margin: 0; font-size: 13px; overflow-wrap: anywhere; display: flex; align-items: center; gap: 6px; }
  .facts .wide { grid-column: 1 / -1; border-top: 1px solid var(--g-rule); }
  .callouts { list-style: none; margin: 6px 0 0; padding: 0; display: grid; gap: 8px; }
  .callouts:empty { display: none; }
  .callouts li { display: grid; grid-template-columns: 8px 1fr; gap: 0 10px; font-size: 13px; line-height: 1.5; }
  .callouts .pip { margin-top: 6px; }
  .callouts b { font-family: var(--font-display); font-weight: 700; }
  .callouts span { color: var(--g-muted); }

  /* Filmstrip */
  .thumbs { display: flex; gap: 8px; overflow-x: auto; padding: 4px 2px 8px; scrollbar-width: thin; scrollbar-color: var(--g-rule) transparent; }
  .thumbs::-webkit-scrollbar { height: 6px; }
  .thumbs::-webkit-scrollbar-thumb { background: var(--g-rule); border-radius: 3px; }
  .thumb {
    position: relative; flex: 0 0 124px; padding: 0; text-align: left; cursor: pointer;
    font: inherit; color: inherit; background: transparent;
    border: 1px solid var(--g-rule); border-radius: var(--g-radius); overflow: hidden;
  }
  .thumb img { display: block; width: 100%; height: 70px; object-fit: cover; background: var(--well); }
  .thumb.danger::before { content: ""; position: absolute; left: 0; right: 0; top: 0; height: 3px; background: var(--sig-vermilion); }
  .thumb.active { border-color: var(--sig-cobalt); box-shadow: 0 0 0 1px var(--sig-cobalt); }
  .thumb-cap { display: flex; gap: 6px; align-items: baseline; padding: 5px 7px 6px; font-size: 12px; line-height: 1.3; }
  .thumb-cap .num { color: var(--g-muted); flex: none; }
  .thumb-cap .t { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .keys { margin: 0; font-size: 12px; color: var(--g-muted); line-height: 1.8; }
  kbd {
    font-family: var(--font-data); font-size: 11px; padding: 1px 5px; margin-right: 3px;
    border: 1px solid var(--g-rule); border-bottom-width: 2px; border-radius: 3px; color: var(--g-fg);
  }
  .keys span { margin-right: 14px; white-space: nowrap; }

  :focus { outline: none; }
  :focus-visible { outline: 2px solid var(--sig-cobalt); outline-offset: 2px; }
  .sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
  @media (max-width: 520px) {
    .keys { display: none; }
    .btn .lbl { display: none; }
    .btn.primary .lbl { display: inline; }
  }
  @media (prefers-reduced-motion: reduce) {
    *, .vf, .progress-fill { transition: none !important; }
  }
</style>
</head>
<body>
<div class="g" id="gallery">
  <header class="g-head">
    <div class="g-titles">
      <h1 class="g-title">__TITLE__</h1>
      <p class="meta-strip" id="metaStrip"><span class="goal" id="goalText"></span><span class="crumbs" id="breadcrumbsText"></span></p>
    </div>
    <p class="audit-sum" id="auditSummary"></p>
  </header>

  <figure class="viewer" id="viewer">
    <div class="well">
      <div class="well-head">
        <span class="counter num" id="counter" aria-live="polite">00 / 00</span>
        <span class="num" id="tsPlate"></span>
      </div>
      <div class="frame">
        <img id="mainImg" alt="" />
        <div class="vf" id="vf" aria-hidden="true"><i></i><i></i><i></i><i></i></div>
      </div>
    </div>
    <div class="audit-bar" id="auditBar" role="status">
      <span class="stamp" id="auditStamp"></span>
      <span class="why" id="auditWhy"></span>
      <span class="log" id="auditLog"></span>
    </div>
  </figure>

  <div class="transport" id="transport">
    <div class="progress" id="progressBar" role="slider" tabindex="0" aria-label="Frame position" aria-valuemin="1" aria-valuemax="1" aria-valuenow="1" title="Click to jump to a frame">
      <div class="track"></div>
      <div class="progress-fill" id="progressFill"></div>
      <div id="ticks"></div>
    </div>
    <div class="controls-row">
      <div class="btns">
        <button class="btn" id="prevBtn" type="button" title="Previous frame (←)" aria-label="Back"><svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M10 3.5 5.5 8l4.5 4.5"/></svg><span class="lbl">Back</span></button>
        <button class="btn primary" id="playBtn" type="button" title="Play or pause (Space)"><svg id="playIcon" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M5 3.2v9.6L12.6 8z"/></svg><span class="lbl" id="playLbl">Play</span></button>
        <button class="btn" id="nextBtn" type="button" title="Next frame (→)" aria-label="Next"><span class="lbl">Next</span><svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="m6 3.5 4.5 4.5L6 12.5"/></svg></button>
        <button class="btn" id="latestBtn" type="button" title="Latest frame (End)" aria-label="Latest"><span class="lbl">Latest</span><svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="m4 3.5 4.5 4.5L4 12.5M12 3v10"/></svg></button>
      </div>
      <div class="speed" id="speedToggle" role="group" aria-label="Replay speed">
        <button class="speed-btn" type="button" data-speed="0.5" aria-pressed="false">0.5x</button>
        <button class="speed-btn active" type="button" data-speed="1" aria-pressed="true">1x</button>
        <button class="speed-btn" type="button" data-speed="2" aria-pressed="false">2x</button>
        <button class="speed-btn" type="button" data-speed="4" aria-pressed="false">4x</button>
      </div>
    </div>
  </div>

  <section class="step" aria-labelledby="stepTitle">
    <h2 class="step-title" id="stepTitle"></h2>
    <p class="summary" id="stepSummary"></p>
    <dl class="facts" id="facts"></dl>
    <ul class="callouts" id="callouts"></ul>
  </section>

  <div class="thumbs" id="thumbs" aria-label="All frames"></div>

  <p class="keys"><span><kbd>←</kbd><kbd>→</kbd> step</span> <span><kbd>Space</kbd> play or pause</span> <span><kbd>Home</kbd><kbd>End</kbd> first, latest</span> <span><kbd>1</kbd><kbd>2</kbd><kbd>4</kbd> speed</span></p>
</div>
<script>
const FRAMES = __DATA__;
let idx = FRAMES.length ? FRAMES.length - 1 : 0;
let playing = false;
let speed = 1;
let playTimer = null;
const $ = (id) => document.getElementById(id);
const reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const PHASE_COLORS = {
  capturing: '#3B74D4', typing: '#3B74D4', auditing: '#3B74D4', locating: '#1D54B5',
  redacting: '#15805B', clicking: '#15805B', done: '#15805B', success: '#15805B', verified: '#15805B',
  waiting: '#C27803', paused: '#C27803', warning: '#C27803', backtracking: '#C27803',
  error: '#D9411E', failed: '#D9411E', alert: '#D9411E', blocked: '#D9411E', approval: '#D9411E'
};
const pad2 = (n) => String(n).padStart(2, '0');
const cap = (s) => { s = String(s || ''); return s ? s.charAt(0).toUpperCase() + s.slice(1) : s; };
const ICON_PLAY = '<path d="M5 3.2v9.6L12.6 8z"/>';
const ICON_PAUSE = '<path d="M4.5 3.5h2.5v9H4.5zM9 3.5h2.5v9H9z"/>';

function stopPlay() {
  playing = false;
  if (playTimer) { clearInterval(playTimer); playTimer = null; }
  $('playIcon').innerHTML = ICON_PLAY;
  $('playLbl').textContent = 'Play';
  $('playBtn').classList.remove('active');
  $('playBtn').setAttribute('aria-pressed', 'false');
}

function startPlay() {
  if (FRAMES.length <= 1) return;
  if (idx >= FRAMES.length - 1) idx = 0;
  playing = true;
  if (playTimer) clearInterval(playTimer);
  $('playIcon').innerHTML = ICON_PAUSE;
  $('playLbl').textContent = 'Pause';
  $('playBtn').classList.add('active');
  $('playBtn').setAttribute('aria-pressed', 'true');
  render();
  const intervalMs = Math.max(180, Math.round(1200 / speed));
  playTimer = setInterval(() => {
    if (idx < FRAMES.length - 1) { idx++; render(); } else { stopPlay(); }
  }, intervalMs);
}

function togglePlay() { if (playing) stopPlay(); else startPlay(); }

function setSpeed(s) {
  speed = s;
  document.querySelectorAll('.speed-btn').forEach((b) => {
    const on = Number(b.dataset.speed) === s;
    b.classList.toggle('active', on);
    b.setAttribute('aria-pressed', on ? 'true' : 'false');
  });
  if (playing) startPlay();
}

function go(i) {
  if (!FRAMES.length) return;
  idx = Math.max(0, Math.min(FRAMES.length - 1, i));
  render();
}

function fact(dl, label, value, opts) {
  if (value === '' || value == null) return;
  const d = document.createElement('div');
  if (opts && opts.wide) d.className = 'wide';
  const dt = document.createElement('dt'); dt.textContent = label;
  const dd = document.createElement('dd');
  if (opts && opts.pip) { const p = document.createElement('span'); p.className = 'pip'; p.style.background = opts.pip; dd.appendChild(p); }
  const v = document.createElement('span'); v.textContent = value;
  if (!opts || opts.data !== false) v.className = 'data';
  dd.appendChild(v);
  d.appendChild(dt); d.appendChild(dd); dl.appendChild(d);
}

function hunt() {
  if (reduceMotion) return;
  const vf = $('vf');
  vf.classList.add('hunt');
  void vf.offsetWidth;
  vf.classList.remove('hunt');
}

function renderSummary() {
  const flagged = FRAMES.filter((f) => f.flagged).length;
  const el = $('auditSummary');
  el.innerHTML = '';
  const pip = document.createElement('span');
  pip.className = 'pip' + (flagged ? ' alert' : '');
  const t = document.createElement('span');
  const n = FRAMES.length;
  t.innerHTML = '<span class="num">' + n + '</span> ' + (n === 1 ? 'frame' : 'frames') + ', ' +
    (flagged ? '<span class="num">' + flagged + '</span> credential ' + (flagged === 1 ? 'alert' : 'alerts') : 'no credential alerts');
  el.appendChild(pip); el.appendChild(t);
}

function renderTicks() {
  const wrap = $('ticks');
  wrap.innerHTML = '';
  const n = FRAMES.length;
  for (let i = 1; i < n; i++) {
    const t = document.createElement('span'); t.className = 'tick'; t.style.left = (i / n * 100) + '%'; wrap.appendChild(t);
  }
  FRAMES.forEach((f, i) => {
    if (!f.flagged) return;
    const m = document.createElement('span'); m.className = 'flag'; m.title = 'Credential alert on frame ' + (i + 1);
    m.style.left = ((i + 0.5) / n * 100) + '%'; wrap.appendChild(m);
  });
}

function render() {
  const n = FRAMES.length;
  if (!n) {
    $('counter').textContent = '00 / 00';
    $('mainImg').remove();
    const e = document.createElement('p'); e.className = 'empty';
    e.textContent = 'No frames recorded yet. Frames appear here after the next audited action.';
    document.querySelector('.frame').appendChild(e);
    $('auditBar').hidden = true; $('transport').hidden = true; $('thumbs').hidden = true;
    $('stepTitle').textContent = 'Nothing to replay';
    return;
  }
  const f = FRAMES[idx];
  $('counter').textContent = pad2(idx + 1) + ' / ' + pad2(n);
  $('counter').setAttribute('aria-label', 'Frame ' + (idx + 1) + ' of ' + n);
  $('tsPlate').textContent = f.ts || '';
  const img = $('mainImg');
  img.src = f.src;
  img.alt = 'Frame ' + (idx + 1) + ': ' + (f.title || 'annotated screenshot');
  $('stepTitle').textContent = f.title || ('Frame ' + (idx + 1));
  $('stepSummary').textContent = f.summary || '';

  const pct = Math.round(((idx + 1) / n) * 100);
  $('progressFill').style.width = pct + '%';
  const pb = $('progressBar');
  pb.setAttribute('aria-valuemax', String(n));
  pb.setAttribute('aria-valuenow', String(idx + 1));
  pb.setAttribute('aria-valuetext', 'Frame ' + (idx + 1) + ' of ' + n);

  const crumbs = Array.isArray(f.breadcrumbs) ? f.breadcrumbs.filter(Boolean) : [];
  $('metaStrip').classList.toggle('visible', Boolean(f.goal) || crumbs.length > 0);
  $('goalText').textContent = f.goal ? 'Goal: ' + f.goal : '';
  $('breadcrumbsText').textContent = crumbs.join(' › ');

  const viewer = $('viewer');
  viewer.classList.toggle('flagged', !!f.flagged);
  const bar = $('auditBar');
  bar.classList.toggle('alert', !!f.flagged);
  if (f.flagged) {
    $('auditStamp').textContent = 'REDACTED · ROTATE';
    $('auditWhy').textContent = (f.reason && f.reason !== 'clean' ? cap(f.reason) + '. ' : 'A credential was visible and has been masked. ') +
      (f.rotate ? 'Rotate it before sharing this replay.' : 'Masked before upload.');
  } else {
    $('auditStamp').textContent = 'AUDIT SAFE';
    $('auditWhy').textContent = 'No credentials visible (p ' + Number(f.p_yes || 0).toFixed(2) + ')';
  }
  $('auditLog').textContent = f.vlog_ok ? 'Logged to VictoriaLogs' : 'Not logged';

  const dl = $('facts');
  dl.innerHTML = '';
  const ph = String(f.phase || '').toLowerCase();
  fact(dl, 'Phase', cap(f.phase), { pip: PHASE_COLORS[ph] || (ph ? '#3B74D4' : null), data: false });
  fact(dl, 'Action', f.action);
  if (typeof f.confidence === 'number') fact(dl, 'Confidence', Math.round(f.confidence * (f.confidence <= 1 ? 100 : 1)) + '%');
  if (Number(f.latency_ms || 0) > 0) fact(dl, 'Latency', Math.round(Number(f.latency_ms)) + ' ms');
  fact(dl, 'Models', f.models, { wide: true });

  const cWrap = $('callouts');
  cWrap.innerHTML = '';
  for (const c of f.callouts || []) {
    const li = document.createElement('li');
    const p = document.createElement('span'); p.className = 'pip';
    p.style.background = /^#[0-9a-fA-F]{3,8}$/.test(String(c.color || '')) ? c.color : '#3B74D4';
    const body = document.createElement('div');
    const b = document.createElement('b'); b.textContent = c.title || '';
    const s = document.createElement('span'); s.textContent = c.explanation ? ' ' + c.explanation : '';
    body.appendChild(b); body.appendChild(s);
    li.appendChild(p); li.appendChild(body); cWrap.appendChild(li);
  }

  $('prevBtn').disabled = idx === 0;
  $('nextBtn').disabled = idx === n - 1;
  $('latestBtn').disabled = idx === n - 1;
  const strip = $('thumbs');
  document.querySelectorAll('.thumb').forEach((el, i) => {
    el.classList.toggle('active', i === idx);
    el.setAttribute('aria-current', i === idx ? 'true' : 'false');
    if (i === idx) {
      // Scroll the filmstrip only; never move the page under the reader.
      const l = el.offsetLeft - strip.offsetLeft, r = l + el.offsetWidth;
      if (l < strip.scrollLeft || r > strip.scrollLeft + strip.clientWidth) {
        strip.scrollTo({ left: Math.max(0, l - 8), behavior: reduceMotion ? 'auto' : 'smooth' });
      }
    }
  });
  hunt();
}

function buildThumbs() {
  const container = $('thumbs');
  container.innerHTML = '';
  FRAMES.forEach((f, i) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'thumb' + (f.flagged ? ' danger' : '');
    btn.title = (f.flagged ? 'Credential alert. ' : '') + (f.title || '');
    const im = document.createElement('img'); im.src = f.src; im.alt = ''; im.loading = 'lazy';
    const capEl = document.createElement('span'); capEl.className = 'thumb-cap';
    const num = document.createElement('span'); num.className = 'num'; num.textContent = pad2(i + 1);
    const t = document.createElement('span'); t.className = 't'; t.textContent = f.title || '';
    capEl.appendChild(num); capEl.appendChild(t);
    btn.appendChild(im); btn.appendChild(capEl);
    btn.onclick = () => { stopPlay(); go(i); };
    container.appendChild(btn);
  });
}

$('prevBtn').onclick = () => { stopPlay(); go(idx - 1); };
$('nextBtn').onclick = () => { stopPlay(); go(idx + 1); };
$('latestBtn').onclick = () => { stopPlay(); go(FRAMES.length - 1); };
$('playBtn').onclick = togglePlay;
document.querySelectorAll('.speed-btn').forEach((btn) => { btn.onclick = () => setSpeed(Number(btn.dataset.speed || 1)); });

$('progressBar').onclick = (e) => {
  if (!FRAMES.length) return;
  const rect = e.currentTarget.getBoundingClientRect();
  const ratio = Math.max(0, Math.min(0.9999, (e.clientX - rect.left) / Math.max(1, rect.width)));
  stopPlay();
  go(Math.floor(ratio * FRAMES.length));
};

window.addEventListener('keydown', (e) => {
  const tag = e.target && e.target.tagName;
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes(tag)) return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.code === 'Space' || e.key === ' ') {
    if (tag === 'BUTTON') return;  // let the focused button activate itself
    e.preventDefault(); togglePlay();
  }
  else if (e.key === 'ArrowLeft') { e.preventDefault(); stopPlay(); go(idx - 1); }
  else if (e.key === 'ArrowRight') { e.preventDefault(); stopPlay(); go(idx + 1); }
  else if (e.key === 'Home') { e.preventDefault(); stopPlay(); go(0); }
  else if (e.key === 'End') { e.preventDefault(); stopPlay(); go(FRAMES.length - 1); }
  else if (e.key === '1' || e.key === '2' || e.key === '4') setSpeed(Number(e.key));
  else if (e.key === '0') setSpeed(0.5);
});

renderSummary();
renderTicks();
buildThumbs();
render();
</script>
</body>
</html>
"""


def build_t3_gallery_html(frames: list[dict[str, Any]], title: str = "Omarchy Pilot — Audited Action Gallery") -> str:
    """
    Generate a self-contained interactive HTML gallery compliant with T3 Code's `html_render` rules:
    - Host theme tokens (:root --foreground/--border/--radius/...) win; Ulm instrument defaults otherwise
    - No outer page background/border/banner/vh units; offline (bundled OFL fonts inlined as data: URIs)
    - Optical viewfinder well with frame counter, Signal Vermilion REDACTED · ROTATE vs Anodized Emerald
      AUDIT SAFE strip, graduated timeline with credential-alert marks, Play/Pause, speed toggle
      (0.5x / 1x / 2x / 4x), keyboard (Space, Left/Right, Home/End, 1/2/4/0), live phase/confidence/latency,
      goal/breadcrumbs, callouts, filmstrip
    - References absolute paths to the ALREADY-REDACTED local PNGs (inlined automatically by html_preview/html_render)
    """
    js_frames = []
    for f in frames:
        audit = f.get("credential_audit") or {}
        vlog = f.get("victorialogs") or {}
        extra = f.get("extra") or {}
        conf = f.get("confidence") if f.get("confidence") is not None else extra.get("confidence")
        js_frames.append({
            "step": f["step_num"],
            "id": f["id"],
            "title": f["title"],
            "summary": f["summary"],
            "ts": f.get("timestamp", ""),
            "src": f["local_path"],
            "flagged": bool(audit.get("flagged")),
            "rotate": bool(audit.get("rotation_required")),
            "p_yes": audit.get("p_yes", 0.0),
            "reason": audit.get("reason", "clean"),
            "latency_ms": f.get("latency_ms", 0),
            "models": f.get("models", ""),
            "vlog_ok": bool(vlog.get("sent")),
            "callouts": extra.get("callouts") or [],
            "phase": str(f.get("phase") or extra.get("phase") or ""),
            "action": str(f.get("action") or extra.get("action") or ""),
            "confidence": float(conf) if conf is not None else None,
            "goal": str(f.get("goal") or extra.get("goal") or ""),
            "breadcrumbs": list(f.get("breadcrumbs") or extra.get("breadcrumbs") or []),
        })

    # `</` would let a frame title close the <script> element; JSON keeps it valid as `<\/`.
    data_json = json.dumps(js_frames).replace("</", "<\\/")
    return (
        _GALLERY_TEMPLATE
        .replace("__FONTS__", _gallery_font_faces())
        .replace("__TITLE__", html.escape(title))
        .replace("__DATA__", data_json)
    )
