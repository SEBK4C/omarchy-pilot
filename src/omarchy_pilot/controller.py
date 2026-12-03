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
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import hashlib
import html
import io
import json
import os
import pathlib
import shutil
import subprocess
import time
import uuid
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageStat

from .decisions import BoxResult, NoulResult, make_backend
from .layout import solve_annotation_layout
from .local_redact import LocalPreRedactResult, LocalPreUploadRedactor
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
    """Draw highlight boxes, optional crosshairs, and explanatory callouts on a safe (redacted) image."""
    out = img.copy().convert("RGB")
    draw = ImageDraw.Draw(out)
    font = _load_font(18)
    font_sm = _load_font(15)

    for b in boxes:
        x0, y0, x1, y1 = int(b["x0"]), int(b["y0"]), int(b["x1"]), int(b["y1"])
        rgb = _hex_to_rgb(b.get("color", "#3fb950"))
        draw.rectangle([x0, y0, x1, y1], outline=rgb, width=4)

        if b.get("show_crosshair"):
            cx = (x0 + x1) // 2
            cy = (y0 + y1) // 2
            draw.line([(cx - 14, cy), (cx + 14, cy)], fill=(255, 75, 75), width=3)
            draw.line([(cx, cy - 14), (cx, cy + 14)], fill=(255, 75, 75), width=3)
            draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], outline=(255, 255, 255), width=2)

        title = b.get("title") or ""
        expl = b.get("explanation") or ""
        if title:
            ly = max(10, y0 - 34)
            tb = draw.textbbox((x0, ly), title, font=font)
            draw.rectangle([tb[0] - 6, tb[1] - 4, tb[2] + 6, tb[3] + 4], fill=(12, 16, 24), outline=rgb, width=2)
            draw.text((x0, ly), title, fill=(240, 248, 255), font=font)
        if expl:
            ey = min(out.height - 46, y1 + 8)
            short = expl if len(expl) <= 95 else expl[:92] + "..."
            tb2 = draw.textbbox((x0, ey), short, font=font_sm)
            # Keep callout inside image bounds
            dx = max(0, (tb2[2] + 12) - out.width)
            draw.rectangle(
                [tb2[0] - dx - 6, tb2[1] - 4, tb2[2] - dx + 6, tb2[3] + 4],
                fill=(15, 20, 30),
                outline=rgb,
                width=1,
            )
            draw.text((x0 - dx, ey), short, fill=(225, 232, 245), font=font_sm)

    if banner:
        tb = draw.textbbox((16, out.height - 40), banner, font=font)
        draw.rectangle([tb[0] - 8, tb[1] - 6, tb[2] + 8, tb[3] + 6], fill=(12, 16, 24), outline=(88, 166, 255), width=1)
        draw.text((16, out.height - 40), banner, fill=(255, 235, 130), font=font)

    return out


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


AGENT_COLORS = ["#3B82F6", "#10B981", "#F59E0B", "#EC4899", "#8B5CF6", "#06B6D4", "#F97316", "#84CC16"]


def worker_command(extra: str = "") -> tuple[list[str], str]:
    """(local argv, remote shell command) that run this package's worker.py, optionally with a flag."""
    worker_path = PKG_DIR / "worker.py"
    b64_src = base64.b64encode(worker_path.read_bytes()).decode("ascii")
    remote = f"python3 -u -c \"import base64; exec(base64.b64decode('{b64_src}'))\"" + (f" {extra}" if extra else "")
    local = ["python3", "-u", str(worker_path)] + ([extra] if extra else [])
    return local, remote


class RemoteOmarchy:
    def __init__(self, host: str = "local"):
        self.host = host
        local_argv, remote_cmd = worker_command()
        if host in ("local", "localhost", "127.0.0.1"):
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
                ["ssh", "-o", "BatchMode=yes", host, remote_cmd],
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
            if resp.get("contended"):
                raise PointerContended(resp.get("error") or "Pointer contended.")
            raise RuntimeError(f"Worker error on {payload.get('op')}: {resp}")
        return resp

    def screenshot(self, region: list[int] | None = None) -> tuple[Image.Image, float]:
        req: dict[str, Any] = {"op": "screenshot"}
        if region:
            req["region"] = region
        r = self.call(req)
        raw = base64.b64decode(r["png_b64"])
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
    ):
        self.host = host
        self.backend_name = backend_name
        self.planner_key = planner_key
        self.api_key = resolve_openrouter_key()
        self.backend = make_backend(backend_name)
        self.local_redactor = LocalPreUploadRedactor(enabled=pre_redact_local)
        self.guard = CredentialGuard(self.backend)
        self.remote = RemoteOmarchy(host=host)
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

    def close(self):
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

    def _push_hud(
        self,
        frame_img: Image.Image | None = None,
        frame_meta: dict[str, Any] | None = None,
    ):
        frame_name = None
        frame_b64 = None
        if frame_img is not None and frame_meta is not None:
            frame_name = f"{frame_meta['step_num']:03d}_{frame_meta['id']}.png"
            buf = io.BytesIO()
            # Resize slightly for instant Qt Image rendering on HUD
            hud_img = frame_img
            if hud_img.width > 1280:
                ratio = 1280 / hud_img.width
                hud_img = hud_img.resize((1280, int(round(hud_img.height * ratio))), Image.Resampling.LANCZOS)
            hud_img.save(buf, format="PNG", optimize=True)
            frame_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            frame_meta["remote_frame_path"] = f"{self.remote.home}/.local/state/omarchy-pilot-hud/frames/{frame_name}"

        hud_payload = {
            "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "run_id": self.run_id,
            "headline": self.hud_headline,
            "spotlight": self.live_spotlight,
            "expires_at_ms": self.live_expires_at_ms,
            "ripple": self.last_ripple,
            "monitor": self.remote.monitor,
            "credential_alerts": self.credential_alerts,
            "overlays": self.live_overlays,
            "frames": [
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
            ],
        }
        self.remote.call({
            "op": "hud_state",
            "frame_name": frame_name,
            "frame_png_b64": frame_b64,
            "state": hud_payload,
        })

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

    def _pre_scrub(
        self,
        raw_img: Image.Image,
        *,
        step_id: str,
        clients: list[dict[str, Any]],
        region_logical: list[int] | None,
        window_scope: str | None = None,
    ) -> tuple[Image.Image, LocalPreRedactResult]:
        scale = float(self.remote.monitor.get("scale", 1.0)) or 1.0
        reg_off = (region_logical[0], region_logical[1]) if region_logical else (0, 0)
        scrubbed, pre_res = self.local_redactor.scrub_before_upload(
            raw_img,
            clients=clients,
            region_offset=reg_off,
            scale=scale,
            cache_key=(window_scope or "").strip().lower() or "<screen>",
        )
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
    ) -> tuple[Image.Image, Image.Image, CredentialAudit, float, list[dict]]:
        """
        Capture screen (optionally scoped to one window/workspace):
          1. Runs LocalPreUploadRedactor (Indra OCR + password-manager mask) BEFORE any upload!
          2. Runs cloud CredentialGuard (`liquid/d1.3-ultra`) on the pre-scrubbed image as safety net.
        """
        if workspace is not None:
            self.remote.call({"op": "workspace", "id": int(workspace)})
            time.sleep(0.15)
        info = self.remote.call({"op": "info"})
        if info.get("paused"):
            raise PilotPaused(f"The desktop on {self.host} is paused; no screenshot taken.")
        clients = info.get("clients", [])
        region_logical, _ = self._resolve_window_region(clients, window_scope)
        raw_img, cap_ms = self.remote.screenshot(region=region_logical)
        scrubbed_img, _pre_res = self._pre_scrub(
            raw_img, step_id=step_id, clients=clients, region_logical=region_logical, window_scope=window_scope
        )
        safe_img, audit = self.guard.inspect_and_redact(scrubbed_img, clients=clients if not window_scope else [])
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
        step_num = len(self.frames) + 1
        annotated = draw_annotations_on_image(safe_img, boxes or [], banner=banner)
        local_path = self.out_dir / f"{step_num:03d}_{step_id}.png"
        annotated.save(local_path)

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
            "extra": extra or {},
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
                extra={"latency_ms": round(latency_ms, 1), "models": models, **(extra or {})},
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

    def emit_click_ripple(self, x: int, y: int, label: str = "", color: str = "#3B82F6"):
        """Show a brief self-fading 420ms click ripple on the live desktop without leaving sticky boxes."""
        self.last_ripple = {
            "x": int(x),
            "y": int(y),
            "label": label[:40],
            "color": color,
            "ts": str(time.time_ns()),
        }
        self._push_hud()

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
        raw_img, cap_ms = self.remote.screenshot(region=region_logical)
        scrubbed_img, pre_res = self._pre_scrub(
            raw_img, step_id=step_id, clients=clients, region_logical=region_logical, window_scope=window_scope
        )

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_guard = pool.submit(self.guard.inspect_and_redact, scrubbed_img, clients if not window_scope else [])
            f_box = pool.submit(self.backend.locate_box, scrubbed_img, target, box_cutoff)
            safe_img, audit = f_guard.result()
            box = f_box.result()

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
        raw_img, safe_img, audit, box, pre_res, cap_ms, (ox, oy), clients = self._capture_and_locate_parallel(
            step_id, target, box_cutoff, window_scope=window_scope, workspace=workspace
        )
        lx0, ly0, lx1, ly1 = box.rect_px(raw_img.width, raw_img.height)
        lcx, lcy = box.center_px(raw_img.width, raw_img.height)
        # Map scoped-window coordinates back to full-screen physical pixels
        x0, y0, x1, y1 = lx0 + ox, ly0 + oy, lx1 + ox, ly1 + oy
        cx, cy = lcx + ox, lcy + oy

        overlays = []
        act_res: dict[str, Any] = {}
        if box.found:
            if annotate:
                overlays = [{
                    "id": step_id,
                    "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                    "title": title or step_id,
                    "explanation": note or target,
                    "color": "#10B981",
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
                self.emit_click_ripple(cx, cy, label=title or step_id, color="#3B82F6")

            burst: list[dict[str, Any]] = [{"do": "click", "x": cx, "y": cy, "double": double}]
            if type_text:
                burst[0]["after_s"] = 0.10
                burst.append({"do": "type", "text": type_text})
                if submit:
                    burst[-1]["after_s"] = 0.08
                    burst.append({"do": "key", "key": "Return"})
            act_res = self.act(burst, window_scope=window_scope, clients=clients)

        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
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
            "title": title or step_id, "explanation": "", "color": "#10B981", "show_crosshair": True,
        }] if box.found else []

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
            extra={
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
            },
        )

    def autonomous_run(
        self,
        steps: list[dict[str, Any]],
        *,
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
        t_all = time.perf_counter()
        results: list[dict[str, Any]] = []
        aborted_at: str | None = None
        abort_reason: str | None = None
        paused = False

        for i, st in enumerate(steps, start=1):
            sid = st.get("id") or f"auto_{i}"
            try:
                stop = self._autonomous_step(
                    i, st, sid, results,
                    annotate=annotate, box_cutoff=box_cutoff, window_scope=window_scope, workspace=workspace,
                    scroll_if_missing=scroll_if_missing, max_scroll_retries=max_scroll_retries, stop_on_miss=stop_on_miss,
                )
            except PilotPaused as e:
                # The human took over and did not hand back in time: yield cleanly, keep what was done.
                aborted_at, abort_reason, paused = sid, str(e), True
                break
            if stop:
                aborted_at, abort_reason = sid, stop
                break
            wait_s = float(st.get("wait_s", settle_s))
            if wait_s > 0 and i < len(steps):
                time.sleep(wait_s)

        if not annotate:
            try:
                self.clear_live_overlays()
            except PilotPaused:
                pass

        total_ms = round((time.perf_counter() - t_all) * 1000.0, 1)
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
            self._act_waiting([{"do": "key", "key": st["key"]}], window_scope=step_scope, focus=True)
            results.append({"id": sid, "action": "key", "key": st["key"], "ok": True})
            return None
        if action == "scroll":
            dx, dy, clients = scope_center()
            self._act_waiting(
                [{"do": "scroll", "x": int(st.get("x", dx)), "y": int(st.get("y", dy)), "delta": int(st.get("delta", -5))}],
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
                        "state": {
                            "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                            "run_id": self.run_id,
                            "headline": self.hud_headline,
                            "spotlight": self.live_spotlight,
                            "expires_at_ms": self.live_expires_at_ms,
                            "ripple": self.last_ripple,
                            "monitor": self.remote.monitor,
                            "credential_alerts": self.credential_alerts,
                            "overlays": self.live_overlays,
                            "frames": [],
                        },
                    })
                    loupe_path = lr.get("frame_path") or ""
                overlays.append({
                    "id": c.get("id", f"c{idx}"),
                    "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                    "title": c.get("title", "Key Point"),
                    "explanation": c.get("explanation", ""),
                    "color": c.get("color", "#3B82F6"),
                    "box_is_dark": is_dark,
                    "loupe_path": loupe_path,
                    "confidence": round(box.confidence, 3),
                    "latency_ms": round(box.latency_ms, 1),
                    "show_crosshair": False,
                })

        self.set_live_overlays(overlays, headline=aplan.headline, spotlight=True, ttl_seconds=ttl_seconds)
        time.sleep(0.45)
        _, safe_with_hud, audit2, _, _ = self.capture_safe(f"{step_id}_live")

        entry = self.record_frame(
            step_id=step_id,
            title=aplan.headline,
            summary=aplan.overview,
            safe_img=safe_with_hud,
            audit=audit2 if audit2.flagged else audit,
            boxes=[],  # Already rendered natively on screen by Quickshell!
            latency_ms=box_ms_sum,
            models=f"{aplan.model} + {box_model} + {audit.check_model}",
            extra={"callouts": overlays, "plan_ms": round(aplan.latency_ms, 1), "box_total_ms": round(box_ms_sum, 1)},
        )
        return {"plan": aplan, "overlays": overlays, "frame": entry}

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


def build_t3_gallery_html(frames: list[dict[str, Any]], title: str = "Omarchy Pilot — Audited Action Gallery") -> str:
    """
    Generate a self-contained interactive HTML gallery compliant with T3 Code's `html_render` rules:
    - Uses :root theme CSS variables
    - No outer page background/border/banner/vh units
    - Forward/Backward scrubbing buttons + keyboard arrows + thumbnail strip + Credential/VictoriaLogs badges
    - References absolute paths to the ALREADY-REDACTED local PNGs (inlined automatically by html_preview/html_render)
    """
    js_frames = []
    for f in frames:
        audit = f.get("credential_audit") or {}
        vlog = f.get("victorialogs") or {}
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
            "callouts": (f.get("extra") or {}).get("callouts") or [],
        })

    data_json = json.dumps(js_frames)
    safe_title = html.escape(title)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 0;
    font-family: var(--font-sans, system-ui, sans-serif);
    color: var(--foreground, #eef1f8);
  }}
  .wrap {{ display: flex; flex-direction: column; gap: 12px; width: 100%; }}
  .topbar {{
    display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
    background: var(--card, #191d28); border: 1px solid var(--border, #2e364a);
    border-radius: var(--radius, 10px); padding: 12px 16px;
  }}
  .title-block {{ display: flex; flex-direction: column; gap: 2px; min-width: 0; }}
  .title {{ font-size: 14px; font-weight: 700; }}
  .sub {{ font-size: 12px; color: var(--muted-foreground, #9aa5c2); }}
  .controls {{ display: flex; align-items: center; gap: 8px; }}
  .btn {{
    background: var(--secondary, #252c3d); color: var(--foreground, #eef1f8);
    border: 1px solid var(--border, #343d55); border-radius: 8px;
    padding: 6px 12px; font-size: 12px; font-weight: 600; cursor: pointer;
  }}
  .btn:hover {{ background: var(--accent, #2e3b55); }}
  .btn:disabled {{ opacity: 0.4; cursor: default; }}
  .pill {{
    font-family: var(--font-mono, monospace); font-size: 11px; font-weight: 700;
    padding: 4px 9px; border-radius: 999px; border: 1px solid transparent;
  }}
  .pill-safe {{ background: rgba(63,185,80,0.16); color: #56d364; border-color: rgba(63,185,80,0.4); }}
  .pill-danger {{ background: rgba(248,81,73,0.18); color: #ff7b72; border-color: rgba(248,81,73,0.5); }}
  .pill-info {{ background: rgba(88,166,255,0.15); color: #79c0ff; border-color: rgba(88,166,255,0.35); }}
  .stage {{
    background: var(--card, #141822); border: 1px solid var(--border, #2e364a);
    border-radius: var(--radius, 10px); overflow: hidden;
  }}
  .stage img {{
    display: block; width: 100%; height: auto; background: #0c0f16;
  }}
  .meta {{
    padding: 14px 16px; display: flex; flex-direction: column; gap: 8px;
    border-top: 1px solid var(--border, #2e364a);
  }}
  .meta-head {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }}
  .step-title {{ font-size: 14px; font-weight: 700; }}
  .badges {{ display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }}
  .summary {{ font-size: 13px; line-height: 1.45; color: var(--foreground, #dce3f2); }}
  .tech {{ font-family: var(--font-mono, monospace); font-size: 11px; color: var(--muted-foreground, #8e9ab8); }}
  .callouts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 8px; margin-top: 4px; }}
  .callout-card {{
    padding: 8px 10px; border-radius: 8px; background: var(--secondary, #1d2333);
    border-left: 3px solid var(--primary, #58a6ff); font-size: 12px;
  }}
  .callout-card b {{ display: block; margin-bottom: 2px; }}
  .thumbs {{
    display: flex; gap: 8px; overflow-x: auto; padding: 4px 2px;
  }}
  .thumb {{
    flex: 0 0 118px; border-radius: 8px; overflow: hidden; cursor: pointer;
    border: 2px solid var(--border, #2e364a); background: var(--card, #191d28);
    padding: 0; text-align: left; color: inherit;
  }}
  .thumb.active {{ border-color: var(--primary, #58a6ff); }}
  .thumb.danger {{ border-color: #f85149; }}
  .thumb img {{ display: block; width: 100%; height: 66px; object-fit: cover; }}
  .thumb-cap {{
    padding: 4px 6px; font-size: 10px; font-weight: 600; white-space: nowrap;
    overflow: hidden; text-overflow: ellipsis;
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="title-block">
      <div class="title">{safe_title}</div>
      <div class="sub" id="counter">Step 1 / 1</div>
    </div>
    <div class="controls">
      <button class="btn" id="prevBtn">&#9664; Back</button>
      <button class="btn" id="nextBtn">Next &#9654;</button>
      <button class="btn" id="latestBtn">Latest</button>
    </div>
  </div>

  <div class="stage">
    <img id="mainImg" alt="Annotated step screenshot" />
    <div class="meta">
      <div class="meta-head">
        <div class="step-title" id="stepTitle"></div>
        <div class="badges" id="badges"></div>
      </div>
      <div class="summary" id="stepSummary"></div>
      <div class="callouts" id="callouts"></div>
      <div class="tech" id="stepTech"></div>
    </div>
  </div>

  <div class="thumbs" id="thumbs"></div>
</div>
<script>
const FRAMES = {data_json};
let idx = 0;

function render() {{
  if (!FRAMES.length) return;
  const f = FRAMES[idx];
  document.getElementById('counter').textContent = `Step ${{idx + 1}} of ${{FRAMES.length}} · ${{f.ts}}`;
  document.getElementById('mainImg').src = f.src;
  document.getElementById('stepTitle').textContent = `#${{f.step}} — ${{f.title}}`;
  document.getElementById('stepSummary').textContent = f.summary;

  const badges = document.getElementById('badges');
  badges.innerHTML = '';
  const sec = document.createElement('span');
  if (f.flagged) {{
    sec.className = 'pill pill-danger';
    sec.textContent = 'REDACTED · ROTATE CREDENTIAL';
  }} else {{
    sec.className = 'pill pill-safe';
    sec.textContent = `SAFE (p=${{f.p_yes.toFixed(2)}})`;
  }}
  badges.appendChild(sec);

  const vl = document.createElement('span');
  vl.className = 'pill pill-info';
  vl.textContent = f.vlog_ok ? 'VictoriaLogs ✓' : 'VictoriaLogs';
  badges.appendChild(vl);

  const cWrap = document.getElementById('callouts');
  cWrap.innerHTML = '';
  for (const c of f.callouts || []) {{
    const div = document.createElement('div');
    div.className = 'callout-card';
    div.style.borderLeftColor = c.color || '#58a6ff';
    div.innerHTML = `<b>${{c.title}}</b><span>${{c.explanation}}</span>`;
    cWrap.appendChild(div);
  }}

  document.getElementById('stepTech').textContent =
    `Models: ${{f.models || 'n/a'}} | Latency: ${{f.latency_ms}} ms | Audit: ${{f.reason}}`;

  document.getElementById('prevBtn').disabled = idx === 0;
  document.getElementById('nextBtn').disabled = idx === FRAMES.length - 1;

  const thumbEls = document.querySelectorAll('.thumb');
  thumbEls.forEach((el, i) => el.classList.toggle('active', i === idx));
}}

function buildThumbs() {{
  const container = document.getElementById('thumbs');
  container.innerHTML = '';
  FRAMES.forEach((f, i) => {{
    const btn = document.createElement('button');
    btn.className = 'thumb' + (f.flagged ? ' danger' : '');
    btn.innerHTML = `<img src="${{f.src}}" /><div class="thumb-cap">${{i + 1}}. ${{f.title}}</div>`;
    btn.onclick = () => {{ idx = i; render(); }};
    container.appendChild(btn);
  }});
}}

document.getElementById('prevBtn').onclick = () => {{ if (idx > 0) {{ idx--; render(); }} }};
document.getElementById('nextBtn').onclick = () => {{ if (idx < FRAMES.length - 1) {{ idx++; render(); }} }};
document.getElementById('latestBtn').onclick = () => {{ idx = FRAMES.length - 1; render(); }};
window.addEventListener('keydown', (e) => {{
  if (e.key === 'ArrowLeft' && idx > 0) {{ idx--; render(); }}
  if (e.key === 'ArrowRight' && idx < FRAMES.length - 1) {{ idx++; render(); }}
}});

buildThumbs();
render();
</script>
</body>
</html>
"""
