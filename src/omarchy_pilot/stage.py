"""
Generalizable 3-Pane Omarchy Desktop Stage Manager (`youtube` 50% | `wiki` 25% | `excalidraw` 25%).

Works on ANY Omarchy host (`waffle`, `local`, or any enrolled tailnet Omarchy machine) using
100% stock software:
  - Stock Chromium with isolated clean stage profiles + loopback-only CDP ports (9222/9223/9224)
  - Stock `youtube.com`, stock `en.wikipedia.org`, stock `excalidraw.com`
  - Clean Hyprland native `dwindle` layout on a dedicated workspace (default: 4) with `preselect d`
    giving exact 50% Left / 25% Top-Right / 25% Bottom-Right tiling on 1920x1200!
  - Loopback-only SSH tunnel when targeting a remote Omarchy host (zero externally exposed ports).
"""
from __future__ import annotations

import base64
import io
import json
import os
import pathlib
import shlex
import socket
import subprocess
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageStat

from .controller import OmarchyPilot
from .excalidraw_bridge import CDPClient, ExcalidrawLiveBridge
from .hosts import resolve_host


@dataclass
class StageLayout:
    workspace: int = 4
    yt_remote_port: int = 9222
    wiki_remote_port: int = 9223
    excal_remote_port: int = 9224
    yt_local_port: int = 19222
    wiki_local_port: int = 19223
    excal_local_port: int = 19224


# Page-side view of the YouTube player, shared by the health watchdog and the frame probe so the two
# can never disagree about what an error screen is. A hidden `.ytp-error` box is not an error.
_YT_PLAYER_STATE_JS = r"""
            const player = document.querySelector('#movie_player');
            const v = document.querySelector('video');
            const visible = (el) => {
                const r = el.getBoundingClientRect();
                const st = getComputedStyle(el);
                return r.width > 4 && r.height > 4 && st.display !== 'none' && st.visibility !== 'hidden';
            };
            const errorBox = Array.from(document.querySelectorAll('.ytp-error, .ytp-error-content-wrap')).some(visible);
            const text = String(player ? (player.innerText || '') : '').toLowerCase();
            const hasError = errorBox || /something went wrong|video player configuration error/.test(text);
            const isAd = Boolean(document.querySelector('.ad-showing'));
"""

# Read-only: does the left pane show a decoded video frame right now? Changes nothing on the page.
_YT_FRAME_PROBE_JS = (
    "/*omarchy:yt_frame*/ (() => {"
    + _YT_PLAYER_STATE_JS
    + r"""
            const readyState = v ? v.readyState : 0;
            const videoWidth = v ? v.videoWidth : 0;
            return {
                hasVideo: Boolean(v),
                hasError: hasError,
                isAd: isAd,
                readyState: readyState,
                videoWidth: videoWidth,
                currentTime: v ? Number(v.currentTime.toFixed(2)) : 0,
                frameReady: Boolean(v) && readyState >= 2 && videoWidth > 0 && !hasError,
            };
        })()"""
)

# The look right before a screenshot: the frame probe's fields plus `paused`, the player's rectangle
# (`rect`, and `clip` = the part of it inside the viewport, for a clipped screenshot) and the viewport.
# It also puts `#movie_player` into YouTube's own settled "controls hidden" state, so the scrubber and
# control bar never cover the speaker or the captions. The player sets `ytp-autohide` itself after a few
# seconds without mouse movement, and keeps `ytp-autohide-active` only while the bar is fading
# (www-player.css, checked 2026-12-04; `ytp-autohide-fadeonly` is not in that build and removing it is a
# no-op). `controlsHidden` is true when the classes had to be changed.
_YT_CAPTURE_LOOK_JS = (
    "/*omarchy:yt_capture*/ (() => {"
    + _YT_PLAYER_STATE_JS
    + r"""
            const readyState = v ? v.readyState : 0;
            let rect = null, clip = null, controlsHidden = false;
            if (player) {
                const r = player.getBoundingClientRect();
                rect = { x: r.left, y: r.top, width: r.width, height: r.height };
                const x0 = Math.max(0, r.left), y0 = Math.max(0, r.top);
                const x1 = Math.min(window.innerWidth, r.right), y1 = Math.min(window.innerHeight, r.bottom);
                if (x1 - x0 >= 16 && y1 - y0 >= 16) clip = { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
                const cl = player.classList;
                if (!cl.contains('ytp-autohide') || cl.contains('ytp-autohide-active') || cl.contains('ytp-autohide-fadeonly')) {
                    cl.add('ytp-autohide');
                    cl.remove('ytp-autohide-active', 'ytp-autohide-fadeonly');
                    controlsHidden = true;
                }
            }
            return {
                hasVideo: Boolean(v),
                hasError: hasError,
                isAd: isAd,
                readyState: readyState,
                videoWidth: v ? v.videoWidth : 0,
                currentTime: v ? Number(v.currentTime.toFixed(2)) : 0,
                paused: v ? v.paused : true,
                rect: rect,
                clip: clip,
                viewport: { width: window.innerWidth, height: window.innerHeight },
                controlsHidden: controlsHidden,
            };
        })()"""
)

# Ask a player that is loading, paused or showing black to play. Never restarts a finished video.
_YT_PLAY_NUDGE_JS = r"""/*omarchy:yt_play*/ (() => {
    const player = document.querySelector('#movie_player');
    const v = document.querySelector('video');
    if (!v || v.ended) return false;
    try { if (player && typeof player.playVideo === 'function') player.playVideo(); } catch {}
    try { const p = v.play(); if (p && typeof p.catch === 'function') p.catch(() => {}); } catch {}
    return true;
})()"""


class OmarchyBroadcastStage:
    """
    Sets up and controls the 3-pane stock-software broadcast stage on any Omarchy host:
      - Left 50%: YouTube playing at 2x speed with synced `<video>` clock & ad-skip
      - Top-Right 25%: Wikipedia / Research pane with clean-stage CSS + section scroll
      - Bottom-Right 25%: Stock Excalidraw live native slides via `ExcalidrawLiveBridge`
    """

    # How long a freshly reloaded player may take to show its first decoded frame
    YT_FRAME_READY_AFTER_RELOAD_S = 4.5
    # The pre-capture check: seconds between looks, the mean luminance (0-255) below which the player
    # area counts as black, and how long forced-hidden controls get to fade out (CSS: opacity .1s)
    YT_CAPTURE_POLL_S = 0.4
    YT_MIN_FRAME_LUMA = 8.0
    YT_CONTROLS_FADE_S = 0.15

    def __init__(
        self,
        host: str = "waffle",
        layout: StageLayout | None = None,
        controller: OmarchyPilot | None = None,
        headless: bool = False,
    ):
        self.requested_host = host
        self.target, self.host_label = resolve_host(host)
        self.layout = layout or StageLayout()
        self.controller = controller
        self.headless = headless
        self._tunnel_proc: subprocess.Popen[bytes] | None = None
        self.pane_boxes: dict[str, tuple[int, int, int, int]] = {}
        # `ensure_youtube_healthy`: reloads in a row that did not clear the error, when the last one
        # was, and when it last moved the playhead
        self._yt_reload_streak = 0
        self._yt_reload_at = 0.0
        self._yt_seek_at = float("-inf")
        # Last playhead seen on a healthy player: where a pre-capture reload resumes when the caller
        # gave no `target_seconds`
        self._yt_last_time = 0.0

        if self.target == "local":
            self.yt_port = self.layout.yt_remote_port
            self.wiki_port = self.layout.wiki_remote_port
            self.excal_port = self.layout.excal_remote_port
        else:
            self.yt_port = self.layout.yt_local_port
            self.wiki_port = self.layout.wiki_local_port
            self.excal_port = self.layout.excal_local_port

        self.yt_cdp = CDPClient(port=self.yt_port, url_substring="youtube.com")
        self.wiki_cdp = CDPClient(port=self.wiki_port, url_substring="")
        self.excal = ExcalidrawLiveBridge(cdp_port=self.excal_port)

    def _run_remote_user(self, script: str, timeout: int = 30) -> str:
        """Run a bash script as the desktop user (`seb` on remote, current user locally) with Hyprland env."""
        wrapped = f"""
set -euo pipefail
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export HYPRLAND_INSTANCE_SIGNATURE="$(ls "$XDG_RUNTIME_DIR/hypr" 2>/dev/null | head -n1)"
export WAYLAND_DISPLAY="${{WAYLAND_DISPLAY:-wayland-1}}"
export PULSE_SERVER="unix:$XDG_RUNTIME_DIR/pulse/native"
{script}
"""
        if self.target == "local":
            res = subprocess.run(["bash", "-s"], input=wrapped, capture_output=True, text=True, timeout=timeout)
        else:
            # SSH connects as root on `omarchy`; drop cleanly into desktop user `seb` via stdin (nothing hits argv!)
            cmd = ["ssh", "-o", "BatchMode=yes", self.target, "su - seb -s /bin/bash"]
            res = subprocess.run(cmd, input=wrapped, capture_output=True, text=True, timeout=timeout)
        if res.returncode != 0:
            raise RuntimeError(f"Stage host command failed ({res.returncode}): {res.stderr.strip()[:400]}")
        return res.stdout

    def _deploy_clean_ext(self) -> str:
        """Ensure our pure-CSS Clean Stage extension is synced to the target host."""
        ext_src = pathlib.Path(__file__).resolve().parent / "browser_assets" / "clean_stage_ext"
        remote_dir = "/tmp/omarchy-stage-ext"
        manifest = (ext_src / "manifest.json").read_text(encoding="utf-8")
        css = (ext_src / "clean.css").read_text(encoding="utf-8")
        script = f"""
mkdir -p {shlex.quote(remote_dir)}
cat > {shlex.quote(remote_dir)}/manifest.json <<'EOF_MAN'
{manifest}
EOF_MAN
cat > {shlex.quote(remote_dir)}/clean.css <<'EOF_CSS'
{css}
EOF_CSS
echo {shlex.quote(remote_dir)}
"""
        self._run_remote_user(script, timeout=15)
        return remote_dir

    def _ensure_tunnel(self) -> None:
        if self.target == "local":
            return
        # Check if tunnel is already forwarding
        def _port_open(p: int) -> bool:
            try:
                with socket.create_connection(("127.0.0.1", p), timeout=0.4):
                    return True
            except OSError:
                return False

        if all(_port_open(p) for p in (self.yt_port, self.wiki_port, self.excal_port)):
            return
        self.close_tunnel()
        cmd = [
            "ssh",
            "-N",
            "-o", "BatchMode=yes",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=15",
            "-L", f"127.0.0.1:{self.yt_port}:127.0.0.1:{self.layout.yt_remote_port}",
            "-L", f"127.0.0.1:{self.wiki_port}:127.0.0.1:{self.layout.wiki_remote_port}",
            "-L", f"127.0.0.1:{self.excal_port}:127.0.0.1:{self.layout.excal_remote_port}",
            self.target,
        ]
        self._tunnel_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if self._tunnel_proc.poll() is not None:
                err = self._tunnel_proc.stderr.read().decode("utf-8", errors="replace") if self._tunnel_proc.stderr else ""
                raise RuntimeError(f"SSH CDP tunnel exited: {err[:300]}")
            if all(_port_open(p) for p in (self.yt_port, self.wiki_port, self.excal_port)):
                return
            time.sleep(0.2)

    def close_tunnel(self) -> None:
        if self._tunnel_proc is not None:
            try:
                self._tunnel_proc.terminate()
                self._tunnel_proc.wait(timeout=3)
            except Exception:
                try:
                    self._tunnel_proc.kill()
                except Exception:
                    pass
            self._tunnel_proc = None

    def launch_stage(
        self,
        youtube_url: str,
        initial_wiki_url: str = "https://en.wikipedia.org/wiki/Artificial_intelligence",
        *,
        start_seconds: float = 0.0,
        playback_rate: float = 2.0,
        reuse_existing: bool = False,
        unfiltered_research: bool = False,
    ) -> dict[str, Any]:
        """
        Launch (or refresh) the 3-pane stock Chromium stage on the target Omarchy desktop
        and tile it cleanly as Left 50% (YouTube) + Top-Right 25% (Research/Web) + Bottom-Right 25% (Excalidraw).
        When `unfiltered_research=True`, the top-right browser runs WITHOUT any CSS banner/ad blocker
        so real-world computer-use obstruction handling (`WebObstructionHandler`) is trained & tested live.
        """
        ext_dir = self._deploy_clean_ext()
        ws = self.layout.workspace
        yt_full = youtube_url
        if start_seconds > 0 and "t=" not in youtube_url:
            sep = "&" if "?" in youtube_url else "?"
            yt_full = f"{youtube_url}{sep}t={int(start_seconds)}s"

        # Clean up previous stage Chromium instances, while KEEPING persistent YouTube profile
        # at ~/.local/share/omarchy-stage/yt-profile so Seb's YouTube Premium login persists across runs!
        cleanup_cmd = ""
        if not reuse_existing:
            cleanup_cmd = """
for pidfile in /tmp/omarchy-stage-prof/*.pid; do
  [ -f "$pidfile" ] && kill "$(cat "$pidfile")" 2>/dev/null || true
done
pkill -f "/usr/lib/chromium/chromium.*(omarchy-stage-prof|omarchy-stage/yt-profile)" 2>/dev/null || true
sleep 0.6
rm -rf /tmp/omarchy-stage-prof/wiki /tmp/omarchy-stage-prof/excal /tmp/omarchy-stage-prof/*.pid
"""

        research_ext_flags = (
            "--disable-extensions"
            if unfiltered_research
            else f"--disable-features=DisableLoadExtensionCommandLineSwitch --disable-extensions-except={ext_dir} --load-extension={ext_dir}"
        )

        if self.headless:
            headless_script = f"""
{cleanup_cmd}
mkdir -p "$HOME/.local/share/omarchy-stage/yt-profile" /tmp/omarchy-stage-prof/wiki /tmp/omarchy-stage-prof/excal

COMMON_FLAGS="--headless=new --disable-gpu --no-first-run --no-default-browser-check --disable-features=DisableLoadExtensionCommandLineSwitch --disable-extensions-except={ext_dir} --load-extension={ext_dir} --disable-session-crashed-bubble"
RESEARCH_FLAGS="--headless=new --disable-gpu --no-first-run --no-default-browser-check {research_ext_flags} --disable-session-crashed-bubble"

nohup chromium $COMMON_FLAGS \
  --window-size=941,1146 \
  --user-data-dir="$HOME/.local/share/omarchy-stage/yt-profile" \
  --remote-debugging-address=127.0.0.1 \
  --remote-debugging-port={self.layout.yt_remote_port} \
  --autoplay-policy=no-user-gesture-required \
  {shlex.quote(yt_full)} >/tmp/omarchy-stage-prof/yt.log 2>&1 </dev/null &
echo $! > /tmp/omarchy-stage-prof/yt.pid

nohup chromium $RESEARCH_FLAGS \
  --window-size=941,566 \
  --user-data-dir=/tmp/omarchy-stage-prof/wiki \
  --remote-debugging-address=127.0.0.1 \
  --remote-debugging-port={self.layout.wiki_remote_port} \
  {shlex.quote(initial_wiki_url)} >/tmp/omarchy-stage-prof/wiki.log 2>&1 </dev/null &
echo $! > /tmp/omarchy-stage-prof/wiki.pid

nohup chromium $COMMON_FLAGS \
  --window-size=941,566 \
  --user-data-dir=/tmp/omarchy-stage-prof/excal \
  --remote-debugging-address=127.0.0.1 \
  --remote-debugging-port={self.layout.excal_remote_port} \
  "https://excalidraw.com" >/tmp/omarchy-stage-prof/excal.log 2>&1 </dev/null &
echo $! > /tmp/omarchy-stage-prof/excal.pid

sleep 2.8
echo "[]"
"""
            self._run_remote_user(headless_script, timeout=45)
            self.pane_boxes = {
                "youtube": (12, 42, 953, 1188),
                "wikipedia": (967, 42, 1908, 608),
                "excalidraw": (967, 622, 1908, 1188),
            }
            self._ensure_tunnel()
            excal_ok = self.excal.wait_ready(timeout_s=22.0)
            if excal_ok:
                self.excal.reset_deck()
            yt_state = self.configure_youtube(start_seconds=start_seconds, playback_rate=playback_rate)
            return {
                "host": self.host_label,
                "workspace": ws,
                "headless": True,
                "clients": [],
                "pane_boxes": self.pane_boxes,
                "excalidraw_ready": excal_ok,
                "youtube_state": yt_state,
            }

        launch_script = f"""
if hyprctl monitors -j 2>/dev/null | jq -e 'any(.[]; (.solitaryBlockedBy // []) | map(ascii_upcase) | index("LOCK") != null)' >/dev/null 2>&1; then
  echo "OMARCHY_STAGE_LOCKED: Wayland session lock is active on target desktop — unlock or use headless=True." >&2
  exit 78
fi
if pgrep -x hyprlock >/dev/null 2>&1 || pgrep -x swaylock >/dev/null 2>&1; then
  echo "OMARCHY_STAGE_LOCKED" >&2
  exit 78
fi
{cleanup_cmd}
mkdir -p "$HOME/.local/share/omarchy-stage/yt-profile" /tmp/omarchy-stage-prof/wiki /tmp/omarchy-stage-prof/excal
hyprctl dispatch 'hl.dsp.dpms({{ action = "on" }})' >/dev/null 2>&1 || hyprctl dispatch dpms on >/dev/null 2>&1 || true
hyprctl dispatch 'hl.dsp.focus({{ workspace = "{ws}" }})' >/dev/null 2>&1 || hyprctl dispatch workspace {ws} >/dev/null 2>&1 || true
sleep 0.3

COMMON_FLAGS="--no-first-run --no-default-browser-check --disable-features=DisableLoadExtensionCommandLineSwitch --disable-extensions-except={ext_dir} --load-extension={ext_dir} --ozone-platform-hint=auto --disable-session-crashed-bubble"
RESEARCH_FLAGS="--no-first-run --no-default-browser-check {research_ext_flags} --ozone-platform-hint=auto --disable-session-crashed-bubble"

# 1. Left 50%: Stock YouTube (persistent user-data-dir so YouTube Premium login stays signed in!)
nohup chromium $COMMON_FLAGS \
  --user-data-dir="$HOME/.local/share/omarchy-stage/yt-profile" \
  --remote-debugging-address=127.0.0.1 \
  --remote-debugging-port={self.layout.yt_remote_port} \
  --autoplay-policy=no-user-gesture-required \
  --new-window {shlex.quote(yt_full)} >/tmp/omarchy-stage-prof/yt.log 2>&1 </dev/null &
echo $! > /tmp/omarchy-stage-prof/yt.pid
sleep 1.8

# 2. Right 50% -> Top-Right 25%: Stock Research Browser (--app removes tab bar; unfiltered if requested!)
nohup chromium $RESEARCH_FLAGS \
  --user-data-dir=/tmp/omarchy-stage-prof/wiki \
  --remote-debugging-address=127.0.0.1 \
  --remote-debugging-port={self.layout.wiki_remote_port} \
  --app={shlex.quote(initial_wiki_url)} >/tmp/omarchy-stage-prof/wiki.log 2>&1 </dev/null &
echo $! > /tmp/omarchy-stage-prof/wiki.pid
sleep 1.6
# Dwindle splits the FOCUSED window, so focus the research window (the only `--app` window so far)
# by address before Excalidraw opens. Without this a late YouTube activation makes Excalidraw split
# the YouTube half (seen live 2026-12-04: research pane 941x1146 instead of 941x566). A directional
# focus is no good here: with nothing further right, Hyprland falls back to the YouTube window.
RESEARCH_ADDR=""
for _ in $(seq 1 25); do
  RESEARCH_ADDR="$(hyprctl clients -j | jq -r '[.[] | select(.workspace.id == {ws} and (.class | startswith("chrome-")))][0].address // empty')"
  [ -n "$RESEARCH_ADDR" ] && break
  sleep 0.2
done
if [ -n "$RESEARCH_ADDR" ]; then
  hyprctl dispatch "hl.dsp.focus({{ window = \\"address:$RESEARCH_ADDR\\" }})" >/dev/null 2>&1 \
    || hyprctl dispatch focuswindow "address:$RESEARCH_ADDR" >/dev/null 2>&1 || true
fi
sleep 0.2

# 3. Bottom-Right 25%: Stock https://excalidraw.com
nohup chromium $COMMON_FLAGS \
  --user-data-dir=/tmp/omarchy-stage-prof/excal \
  --remote-debugging-address=127.0.0.1 \
  --remote-debugging-port={self.layout.excal_remote_port} \
  --app="https://excalidraw.com" >/tmp/omarchy-stage-prof/excal.log 2>&1 </dev/null &
echo $! > /tmp/omarchy-stage-prof/excal.pid
sleep 2.4

hyprctl clients -j | jq -c '[.[] | select(.workspace.id == {ws}) | {{address, class, title, at, size}}]'
"""
        raw_clients = self._run_remote_user(launch_script, timeout=45).strip().splitlines()[-1]
        clients = json.loads(raw_clients) if raw_clients.startswith("[") else []
        self._update_pane_boxes(clients)
        self._ensure_tunnel()

        # Wait for Excalidraw API ready + configure YouTube 2x speed
        excal_ok = self.excal.wait_ready(timeout_s=22.0)
        if excal_ok:
            self.excal.reset_deck()
        yt_state = self.configure_youtube(start_seconds=start_seconds, playback_rate=playback_rate)

        return {
            "host": self.host_label,
            "workspace": ws,
            "clients": clients,
            "pane_boxes": self.pane_boxes,
            "excalidraw_ready": excal_ok,
            "youtube_state": yt_state,
        }

    def _update_pane_boxes(self, clients: list[dict[str, Any]]) -> None:
        boxes: dict[str, tuple[int, int, int, int]] = {}
        for c in clients:
            title = (c.get("title") or "").lower()
            at = c.get("at") or [0, 0]
            sz = c.get("size") or [0, 0]
            rect = (int(at[0]), int(at[1]), int(at[0]) + int(sz[0]), int(at[1]) + int(sz[1]))
            if "youtube" in title or at[0] < 200:
                boxes["youtube"] = rect
            elif "excalidraw" in title or at[1] > 450:
                boxes["excalidraw"] = rect
            else:
                boxes["wikipedia"] = rect
        # Fallback nominal 1920x1200 bounds if any title was still loading
        boxes.setdefault("youtube", (0, 36, 960, 1200))
        boxes.setdefault("wikipedia", (960, 36, 1920, 618))
        boxes.setdefault("excalidraw", (960, 618, 1920, 1200))
        self.pane_boxes = boxes

    def refresh_pane_boxes(self) -> dict[str, tuple[int, int, int, int]]:
        ws = self.layout.workspace
        out = self._run_remote_user(
            f"hyprctl clients -j | jq -c '[.[] | select(.workspace.id == {ws}) | {{address, class, title, at, size}}]'",
            timeout=10,
        ).strip().splitlines()[-1]
        clients = json.loads(out) if out.startswith("[") else []
        self._update_pane_boxes(clients)
        return self.pane_boxes

    # ------------------------------------------------------------------
    # YouTube Live 2x Clock + Hygiene Controls (Stock youtube.com via CDP)
    # ------------------------------------------------------------------

    def _click_youtube_skip_if_visible(self) -> bool:
        """Fire a real trusted CDP mouse click on YouTube's Skip Ad button if visible."""
        try:
            pt = self.yt_cdp.eval_js("""(() => {
                for (const sel of [
                    '.ytp-skip-ad-button',
                    '.ytp-ad-skip-button-modern',
                    '.ytp-ad-skip-button',
                    'button.ytp-skip-ad-button',
                    '.ytp-ad-skip-button-slot button',
                    'ytd-consent-bump-v2-lightbox button[aria-label*="Reject" i]',
                    'ytd-consent-bump-v2-lightbox button[aria-label*="Accept" i]',
                    'button[aria-label*="Reject the use of cookies" i]',
                    'button[aria-label*="Accept the use of cookies" i]'
                ]) {
                    const b = document.querySelector(sel);
                    if (!b) continue;
                    const r = b.getBoundingClientRect();
                    if (r.width > 12 && r.height > 12) {
                        return { x: r.left + r.width / 2, y: r.top + r.height / 2, sel };
                    }
                }
                return null;
            })()""")
            if pt and isinstance(pt, dict) and "x" in pt:
                self._yt_trusted_click(pt["x"], pt["y"])
                return True
        except Exception:
            pass
        return False

    def _yt_trusted_click(self, x: float, y: float) -> None:
        for kind in ("mousePressed", "mouseReleased"):
            self.yt_cdp.call_method(
                "Input.dispatchMouseEvent",
                {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1},
            )

    def _probe_youtube_frame(self) -> dict[str, Any]:
        """One read-only look at the player: `{hasVideo, hasError, isAd, readyState, videoWidth, frameReady}`."""
        try:
            res = self.yt_cdp.eval_js(_YT_FRAME_PROBE_JS, timeout=4.0)
        except Exception as e:
            return {"error": str(e)[:200]}
        return res if isinstance(res, dict) else {"error": "no_result"}

    def _wait_youtube_frame_ready(self, timeout_s: float) -> dict[str, Any]:
        """
        Poll until the `<video>` has a decoded frame (`readyState >= 2`, `videoWidth > 0`) and no error
        card, for at most `timeout_s`. Returns the last probe. An error card seen three times in a row
        ends the wait early: it is not going to turn into a picture.
        """
        deadline = time.monotonic() + timeout_s
        polls = max(1, int(round(timeout_s / 0.15)))
        last: dict[str, Any] = {}
        errors_in_a_row = 0
        for i in range(polls):
            last = self._probe_youtube_frame()
            if last.get("frameReady"):
                break
            errors_in_a_row = errors_in_a_row + 1 if last.get("hasError") else 0
            if errors_in_a_row >= 3 or i == polls - 1 or time.monotonic() + 0.15 > deadline:
                break
            time.sleep(0.15)
        return last

    def configure_youtube(self, *, start_seconds: float = 0.0, playback_rate: float = 2.0) -> dict[str, Any]:
        """
        Configure stock YouTube for clean 2x live playback:
        dismiss consent overlays via trusted click, skip any pre-roll ad cleanly via trusted CDP click
        (never stalling ads at duration-0.1), seek to `start_seconds`, and pin `playbackRate = 2.0`.

        The "Recommendations not quite right?" nudge in the feed is left alone: clicking Dismiss puts
        an empty "Got it, message hidden" box in its place, which looks worse than the stock feed.
        """
        js = f"""(async () => {{
            const sizeBtn = document.querySelector('.ytp-size-button');
            const flexy = document.querySelector('ytd-watch-flexy');
            if (sizeBtn && flexy && !flexy.hasAttribute('theater')) {{
                try {{ sizeBtn.click(); }} catch {{}}
            }}
            const player = document.querySelector('#movie_player');
            const v = document.querySelector('video');
            if (!v) return {{ ok: false, reason: 'no_video' }};
            const isAd = Boolean(document.querySelector('.ad-showing'));
            if (isAd) {{
                // Let the ad play at 1x/muted so YouTube's Skip timer finishes normally and Skip button becomes clickable!
                try {{ if (player && player.mute) player.mute(); }} catch {{}}
                v.muted = true;
                try {{ if (player && player.playVideo) player.playVideo(); else await v.play(); }} catch {{}}
                return {{ ok: true, isAd: true, currentTime: Number(v.currentTime.toFixed(2)), playbackRate: v.playbackRate }};
            }}
            try {{
                if (player && typeof player.setPlaybackQualityRange === 'function') {{
                    player.setPlaybackQualityRange('small', 'medium');
                }}
            }} catch {{}}
            if ({float(start_seconds)} > 0 && Math.abs(v.currentTime - {float(start_seconds)}) > 3.0) {{
                if (player && typeof player.seekTo === 'function') {{
                    player.seekTo({float(start_seconds)}, true);
                }} else {{
                    v.currentTime = {float(start_seconds)};
                }}
            }}
            if (player && typeof player.setPlaybackRate === 'function') {{
                player.setPlaybackRate({float(playback_rate)});
            }}
            v.playbackRate = {float(playback_rate)};
            try {{ if (player && player.unMute) player.unMute(); if (player && player.setVolume) player.setVolume(85); }} catch {{}}
            v.muted = false;
            v.volume = 0.85;
            if (player && typeof player.playVideo === 'function') {{
                player.playVideo();
            }} else {{
                try {{ await v.play(); }} catch {{}}
            }}
            return {{
                ok: true,
                currentTime: Number(v.currentTime.toFixed(2)),
                playbackRate: v.playbackRate,
                paused: v.paused,
                muted: v.muted,
                isAd: false,
                quality: player && player.getPlaybackQuality ? player.getPlaybackQuality() : '',
                title: document.title,
            }};
        }})()"""
        last_res: dict[str, Any] = {"ok": False, "reason": "timeout"}
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            try:
                self._click_youtube_skip_if_visible()
                res = self.yt_cdp.eval_js(js)
                if isinstance(res, dict) and res.get("ok"):
                    last_res = res
                    if not res.get("isAd"):
                        return res
            except Exception:
                pass
            time.sleep(0.8)
        return last_res

    def get_youtube_clock(self, *, enforce_rate: float | None = 2.0) -> dict[str, Any]:
        """Read live YouTube video timestamp, click Skip Ad via trusted CDP mouse event, and keep playbackRate pinned."""
        self._click_youtube_skip_if_visible()
        rate_js = (
            f"if (!isAd && Math.abs(v.playbackRate - {float(enforce_rate)}) > 0.05) {{"
            f"  if (player && player.setPlaybackRate) player.setPlaybackRate({float(enforce_rate)});"
            f"  v.playbackRate = {float(enforce_rate)};"
            f"}}"
            if enforce_rate
            else ""
        )
        js = f"""(() => {{
            const player = document.querySelector('#movie_player');
            const v = document.querySelector('video');
            if (!v) return {{ ok: false }};
            const isAd = Boolean(document.querySelector('.ad-showing'));
            {rate_js}
            if (v.paused && !v.ended) {{
                try {{
                    if (player && typeof player.playVideo === 'function') player.playVideo();
                    else v.play();
                }} catch {{}}
            }}
            return {{
                ok: true,
                currentTime: Number(v.currentTime.toFixed(2)),
                playbackRate: v.playbackRate,
                paused: v.paused,
                ended: v.ended,
                isAd: isAd,
            }};
        }})()"""
        try:
            return self.yt_cdp.eval_js(js) or {"ok": False}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def pause_youtube(self) -> None:
        try:
            self.yt_cdp.eval_js(
                "(() => { const p = document.querySelector('#movie_player'); if (p && p.pauseVideo) p.pauseVideo(); "
                "const v = document.querySelector('video'); if (v) { v.muted = true; v.pause(); } return true; })()"
            )
        except Exception:
            pass

    def sync_youtube_visual_frame(self, seconds: float) -> None:
        """Keep the left stock YouTube video frame visually synced to the live audio timestamp (muted, zero decode stutter)."""
        try:
            self.yt_cdp.eval_js(f"""(() => {{
                for (const sel of ['.ytp-ad-skip-button', '.ytp-ad-skip-button-modern', '.ytp-skip-ad-button']) {{
                    const b = document.querySelector(sel);
                    if (b && b.offsetParent !== null) {{ try {{ b.click(); }} catch {{}} }}
                }}
                const p = document.querySelector('#movie_player');
                const v = document.querySelector('video');
                if (!v || document.querySelector('.ad-showing')) return false;
                if (p && typeof p.mute === 'function') p.mute();
                v.muted = true;
                if (p && typeof p.seekTo === 'function') p.seekTo({float(seconds)}, true);
                else v.currentTime = {float(seconds)};
                if (p && typeof p.pauseVideo === 'function') p.pauseVideo();
                else v.pause();
                return true;
            }})()""")
        except Exception:
            pass

    def ensure_youtube_healthy(
        self,
        target_seconds: float,
        *,
        video_url: str,
        playback_rate: float = 2.0,
        muted: bool | None = None,
    ) -> dict[str, Any]:
        """
        Health watchdog for continuous playback of the left pane. Call it every few seconds.

        It never pauses the video. In `v6_hinton` and `v6_allin`, `sync_youtube_visual_frame`
        (`seekTo` + `pauseVideo` every 8 s) left headless YouTube on "Something went wrong. Refresh or
        try again later." for over 70% of the broadcast; continuous muted 2x playback ran clean.

          * clicks Skip Ad / the consent button when one is showing;
          * keeps the video playing at `playback_rate` (an ad is left at its own rate so it can be
            skipped), and muted when `muted` (default: the stage is headless);
          * seeks only when the video is more than 6.5 s away from `target_seconds`, never during
            an ad or on an error screen, and at most once in 20 s: a player that is still buffering
            from the last seek is left to finish, not sent somewhere new on every call;
          * on a player error screen, reloads `video_url` at `target_seconds` and runs
            `configure_youtube` again, then waits up to 4.5 s for the new player's first decoded
            frame. A reload that did not clear the error is not repeated at once: the next one waits
            15 s, then 30, 60, 120.

        Returns `{healthy, hasError, isAd, currentTime, reloaded}` plus `hasVideo`, `paused`,
        `playbackRate`, `sought`, `seekDeferred`, `reloadDeferred`, `pre_reload_healthy` and, when the
        tab could not be read, `error`.
        `healthy` is False without a `<video>` element as well. It describes the player after any
        repair. `pre_reload_healthy` describes it as this call found it, so it is False whenever an
        error screen forced a reload: count uptime from that one. After a reload, `frameReady` says
        whether a decoded frame arrived in time.
        """
        target = max(0.0, float(target_seconds))
        rate = float(playback_rate)
        keep_muted = self.headless if muted is None else bool(muted)

        def page_script() -> str:
            can_seek = time.monotonic() - self._yt_seek_at >= 20.0
            return js.replace("__CAN_SEEK__", str(can_seek).lower())

        js = f"""/*omarchy:yt_health*/ (() => {{
            const canSeek = __CAN_SEEK__;{_YT_PLAYER_STATE_JS}
            let sought = false;
            let farOff = false;
            if (v) {{
                if ({str(keep_muted).lower()}) {{
                    try {{ if (player && typeof player.mute === 'function') player.mute(); }} catch {{}}
                    v.muted = true;
                }}
                if (!isAd && !hasError) {{
                    if (Math.abs(v.playbackRate - {rate}) > 0.05) {{
                        try {{ if (player && typeof player.setPlaybackRate === 'function') player.setPlaybackRate({rate}); }} catch {{}}
                        v.playbackRate = {rate};
                    }}
                    farOff = Math.abs(v.currentTime - {target}) > 6.5;
                    if (farOff && canSeek) {{
                        if (player && typeof player.seekTo === 'function') player.seekTo({target}, true);
                        else v.currentTime = {target};
                        sought = true;
                    }}
                }}
                if (!hasError && v.paused && !v.ended) {{
                    try {{
                        if (player && typeof player.playVideo === 'function') player.playVideo();
                        else v.play();
                    }} catch {{}}
                }}
            }}
            return {{
                hasVideo: Boolean(v),
                hasError: hasError,
                isAd: isAd,
                currentTime: v ? Number(v.currentTime.toFixed(2)) : 0,
                paused: v ? v.paused : true,
                playbackRate: v ? v.playbackRate : 0,
                sought: sought,
                seekDeferred: farOff && !sought,
            }};
        }})()"""

        def check() -> dict[str, Any]:
            self._click_youtube_skip_if_visible()
            try:
                res = self.yt_cdp.eval_js(page_script())
            except Exception as e:
                return {"error": str(e)[:200]}
            if not isinstance(res, dict):
                return {"error": "no_result"}
            if res.get("sought"):
                self._yt_seek_at = time.monotonic()
            return res

        state = check()
        # What this look found, before anything was repaired. A reload below can make `healthy` true
        # again; the player was still down when we looked, and uptime is counted from this.
        pre_reload_healthy = bool(
            not state.get("hasError") and not state.get("isAd") and state.get("hasVideo")
        )
        reloaded = False
        deferred = False
        frame: dict[str, Any] = {}
        if state.get("hasError"):
            wait_s = min(120.0, 15.0 * 2 ** (self._yt_reload_streak - 1)) if self._yt_reload_streak else 0.0
            if time.monotonic() - self._yt_reload_at < wait_s:
                deferred = True
            else:
                self._yt_reload_streak += 1
                self._yt_reload_at = time.monotonic()
                parts = urllib.parse.urlsplit(video_url)
                query = [(k, val) for k, val in urllib.parse.parse_qsl(parts.query, keep_blank_values=True) if k != "t"]
                query.append(("t", f"{int(target)}s"))
                url = urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query)))
                try:
                    self.yt_cdp.call_method("Page.navigate", {"url": url})
                    time.sleep(2.5)
                    self.configure_youtube(start_seconds=target, playback_rate=rate)
                    reloaded = True
                except Exception as e:
                    state = {**state, "error": str(e)[:200]}
                if reloaded:
                    # Do not hand back a black loading skeleton: give the new player time to decode a frame
                    frame = self._wait_youtube_frame_ready(self.YT_FRAME_READY_AFTER_RELOAD_S)
                    state = check()  # also mutes again: `configure_youtube` unmutes
        has_error = bool(state.get("hasError"))
        if "error" not in state and not has_error:
            self._yt_reload_streak = 0
        is_ad = bool(state.get("isAd"))
        if state.get("hasVideo") and not has_error and not is_ad and float(state.get("currentTime") or 0.0) > 0:
            self._yt_last_time = float(state["currentTime"])
        out: dict[str, Any] = {
            "healthy": bool(state.get("hasVideo")) and not has_error and not is_ad,
            "hasError": has_error,
            "isAd": is_ad,
            "currentTime": float(state.get("currentTime") or 0.0),
            "reloaded": reloaded,
            "hasVideo": bool(state.get("hasVideo")),
            "paused": bool(state.get("paused", True)),
            "playbackRate": float(state.get("playbackRate") or 0.0),
            "sought": bool(state.get("sought")),
            "seekDeferred": bool(state.get("seekDeferred")),
            "reloadDeferred": deferred,
            "pre_reload_healthy": pre_reload_healthy,
        }
        if reloaded:
            out["frameReady"] = bool(frame.get("frameReady"))
        if "error" in state:
            out["error"] = state["error"]
        return out

    @staticmethod
    def _yt_dom_frame_ready(p: dict[str, Any]) -> bool:
        """The `<video>` says it has a picture of the talk: decoded, no error card, not an ad."""
        ready_state = int(p.get("readyState") or 0)
        playing = ready_state >= 2 and float(p.get("currentTime") or 0.0) > 0 and not p.get("paused", True)
        return (
            "error" not in p
            and bool(p.get("hasVideo"))
            and int(p.get("videoWidth") or 0) > 0
            and (ready_state >= 3 or playing)
            and not p.get("hasError")
            and not p.get("isAd")
        )

    def _park_youtube_mouse(self, look: dict[str, Any]) -> list[float] | None:
        """
        Move the pointer off `#movie_player` (a hovered player keeps its control bar up): `(5, 5)`, or
        another viewport corner when the player covers that one. Returns the point, or None when the
        player fills the whole viewport (a move inside it would bring the controls up) or the tab did
        not take the event.
        """
        rect = look.get("rect") or {}
        view = look.get("viewport") or {}
        w, h = float(view.get("width") or 0.0), float(view.get("height") or 0.0)
        points = [(5.0, 5.0)]
        if w > 10 and h > 10:
            points += [(5.0, h - 5.0), (w - 5.0, h - 5.0), (w - 5.0, 5.0)]
        for x, y in points:
            if rect:
                rx, ry = float(rect.get("x") or 0.0), float(rect.get("y") or 0.0)
                if rx <= x <= rx + float(rect.get("width") or 0.0) and ry <= y <= ry + float(rect.get("height") or 0.0):
                    continue
            try:
                self.yt_cdp.call_method("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
            except Exception:
                return None
            return [x, y]
        return None

    def _youtube_player_luma(self, clip: dict[str, Any]) -> float | None:
        """
        Mean luminance (0-255) of a small screenshot clipped to the player. A screenshot sees what the
        viewer sees and no cross-origin rule can blank it, unlike a canvas `drawImage` of the `<video>`.
        None when the tab gave no picture.
        """
        try:
            width = max(1.0, float(clip["width"]))
            raw = self.yt_cdp.call_method(
                "Page.captureScreenshot",
                {"format": "jpeg", "quality": 60,
                 "clip": {"x": float(clip["x"]), "y": float(clip["y"]), "width": width,
                          "height": max(1.0, float(clip["height"])), "scale": min(1.0, 160.0 / width)}},
                timeout=4.0,
            ) or {}
            data = raw.get("data")
            if not data:
                return None
            gray = Image.open(io.BytesIO(base64.b64decode(data))).convert("L")
            return round(float(ImageStat.Stat(gray).mean[0]), 2)
        except Exception:
            return None

    def ensure_youtube_frame_ready_for_capture(
        self,
        target_seconds: float | None = None,
        *,
        video_url: str | None = None,
        playback_rate: float = 2.0,
        max_wait_s: float = 3.5,
    ) -> dict[str, Any]:
        """
        Call right before a canonical screenshot of the stage. The frame is fit to show when the
        `<video>` has a decoded picture (`readyState >= 3`, or `>= 2` while playing past 0:00), there
        is no error card and no ad, and the player area is not black: a screenshot clipped to
        `#movie_player` must have a mean luminance of at least 8 (of 255), which also catches a
        stuck spinner. A healthy player costs one page script, one mouse move and one small screenshot.

        Every look also hides the player's control bar (`ytp-autohide`), and the pointer is parked
        outside the player, so neither the scrubber nor a hover state covers the speaker or captions.

        When the frame is not fit to show:
          * error card, ad, no `<video>`, unreachable tab: `ensure_youtube_healthy` runs once. It
            reloads an error card (its back-off between reloads applies), at `target_seconds` on
            `video_url`; without them, at the last playhead seen on the tab's own URL;
          * still loading, paused or black with no error: the player is asked to play.
        Then it looks again every 0.4 s, for at most `max_wait_s`, asking again each time (an ad gets
        a Skip Ad click instead). That bounds the waiting, not the reload itself, which takes its own
        few seconds.

        Returns `{ready, readyAtFirstLook, repairAttempted, hasVideo, hasError, isAd, videoWidth,
        readyState, currentTime, paused, meanLuma, black, nudges, mouseParked, controlsHidden, ms}`
        plus `health` (the watchdog's result) when it ran and `error` when the tab could not be read.
        `ready` is what the screenshot will show: it stays False if no clean frame came back.
        `meanLuma` is None when it was not measured (the `<video>` was not ready, or the tab gave no
        screenshot; `ready` then rests on the `<video>` alone).
        """
        t0 = time.perf_counter()
        step = self.YT_CAPTURE_POLL_S
        luma_available = True
        parked: list[float] | None = None
        controls_hidden = False

        def look() -> dict[str, Any]:
            nonlocal luma_available, parked, controls_hidden
            try:
                res = self.yt_cdp.eval_js(_YT_CAPTURE_LOOK_JS, timeout=4.0)
                p: dict[str, Any] = dict(res) if isinstance(res, dict) else {"error": "no_result"}
            except Exception as e:
                p = {"error": str(e)[:200]}
            controls_hidden = controls_hidden or bool(p.get("controlsHidden"))
            if parked is None and "error" not in p:
                parked = self._park_youtube_mouse(p)
            luma = None
            if luma_available and p.get("clip") and self._yt_dom_frame_ready(p):
                luma = self._youtube_player_luma(p["clip"])
                luma_available = luma is not None  # no picture from this tab: do not keep asking
            p["meanLuma"] = luma
            p["black"] = luma is not None and luma < self.YT_MIN_FRAME_LUMA
            return p

        def capturable(p: dict[str, Any]) -> bool:
            return self._yt_dom_frame_ready(p) and not p["black"]

        last = look()
        first_ok = capturable(last)
        out: dict[str, Any] = {"ready": first_ok, "readyAtFirstLook": first_ok, "repairAttempted": False}
        nudges = 0
        if not first_ok:
            health: dict[str, Any] | None = None
            if "error" in last or last.get("hasError") or last.get("isAd") or not last.get("hasVideo"):
                health = self._repair_youtube_for_capture(last, target_seconds, video_url, playback_rate)
                parked = None  # the watchdog may have clicked Skip Ad inside the player
            deadline = time.monotonic() + max_wait_s
            errors_in_a_row = 0
            for i in range(max(1, int(round(max_wait_s / step)))):
                if i or health is None:
                    if last.get("isAd"):
                        if self._click_youtube_skip_if_visible():
                            parked = None  # Skip Ad sits inside the player
                    elif "error" not in last and last.get("hasVideo") and not last.get("hasError"):
                        try:
                            self.yt_cdp.eval_js(_YT_PLAY_NUDGE_JS, timeout=4.0)
                            nudges += 1
                        except Exception:
                            pass
                    time.sleep(step)
                last = look()
                if capturable(last):
                    break
                # An error card or a dead tab seen three times in a row is not going to turn into a picture
                errors_in_a_row = errors_in_a_row + 1 if (last.get("hasError") or "error" in last) else 0
                if errors_in_a_row >= 3 or time.monotonic() + step > deadline:
                    break
            out.update(ready=capturable(last), repairAttempted=True)
            if health is not None:
                out["health"] = health
        if last.get("controlsHidden"):
            time.sleep(self.YT_CONTROLS_FADE_S)  # hidden a moment ago: let the bar finish fading
        if out["ready"] and float(last.get("currentTime") or 0.0) > 0:
            self._yt_last_time = float(last["currentTime"])
        out.update(
            hasVideo=bool(last.get("hasVideo")),
            hasError=bool(last.get("hasError")),
            isAd=bool(last.get("isAd")),
            videoWidth=int(last.get("videoWidth") or 0),
            readyState=int(last.get("readyState") or 0),
            currentTime=float(last.get("currentTime") or 0.0),
            paused=bool(last.get("paused", True)),
            meanLuma=last["meanLuma"],
            black=last["black"],
            nudges=nudges,
            mouseParked=parked,
            controlsHidden=controls_hidden,
        )
        if "error" in last:
            out["error"] = last["error"]
        out["ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return out

    def _repair_youtube_for_capture(
        self,
        look: dict[str, Any],
        target_seconds: float | None,
        video_url: str | None,
        playback_rate: float,
    ) -> dict[str, Any]:
        """Run the watchdog once for the pre-capture check. Never raises: the capture goes on either way."""
        try:
            url = video_url
            if not url:
                href = self.yt_cdp.eval_js("/*omarchy:yt_href*/ location.href", timeout=4.0)
                url = href if isinstance(href, str) and href.startswith("http") else None
            if not url:
                return {"healthy": False, "error": "no_video_url"}
            target = target_seconds
            if target is None:
                # The tab's own playhead when it shows the talk; an error card or an ad has none worth resuming
                clean = "error" not in look and not look.get("hasError") and not look.get("isAd")
                seen = float(look.get("currentTime") or 0.0)
                target = seen if clean and seen > 0 else self._yt_last_time
            return self.ensure_youtube_healthy(target, video_url=url, playback_rate=playback_rate)
        except Exception as e:
            return {"healthy": False, "error": str(e)[:200]}

    # ------------------------------------------------------------------
    # True 2.0x Live Audio Engine (mpv + yt-dlp -> Waffle PipeWire!)
    # ------------------------------------------------------------------

    def start_live_audio(
        self,
        youtube_url: str,
        *,
        start_seconds: float = 0.0,
        playback_rate: float = 2.0,
    ) -> dict[str, Any]:
        """
        Stream crystal-clear live audio at exact `playback_rate` (e.g. 2.0x) straight to Waffle's
        PipeWire sink via `mpv --no-video` with zero YouTube ads or Chromium decode stalls!
        Returns `{ok, mode, start_s, rate}`.
        """
        script = f"""
set -euo pipefail
mkdir -p /tmp/omarchy-stage-prof
if [ -f /tmp/omarchy-stage-prof/mpv.pid ]; then
  kill "$(cat /tmp/omarchy-stage-prof/mpv.pid)" 2>/dev/null || true
  rm -f /tmp/omarchy-stage-prof/mpv.pid /tmp/omarchy-stage-prof/mpv.sock
fi
AUDIO_URL="$(yt-dlp -f "bestaudio[ext=m4a]/bestaudio" -g --no-playlist {shlex.quote(youtube_url)} 2>/dev/null | head -n1 || true)"
if [ -z "$AUDIO_URL" ]; then
  echo "NO_AUDIO_URL"
  exit 0
fi
nohup mpv --no-video --really-quiet \
  --speed={float(playback_rate):.2f} \
  --start={float(start_seconds):.2f} \
  --volume=85 \
  --input-ipc-server=/tmp/omarchy-stage-prof/mpv.sock \
  "$AUDIO_URL" >/tmp/omarchy-stage-prof/mpv.log 2>&1 </dev/null &
echo $! > /tmp/omarchy-stage-prof/mpv.pid
sleep 1.4
if kill -0 "$(cat /tmp/omarchy-stage-prof/mpv.pid)" 2>/dev/null; then
  echo "MPV_LIVE"
else
  echo "MPV_FAILED"
fi
"""
        out = self._run_remote_user(script, timeout=30).strip().splitlines()[-1]
        ok = out == "MPV_LIVE"
        if ok:
            # Mute the visual YouTube tab so audio never doubles up
            self.pause_youtube()
            self.sync_youtube_visual_frame(start_seconds)
        return {"ok": ok, "status": out, "start_s": start_seconds, "playback_rate": playback_rate}

    def get_live_audio_time(self) -> float | None:
        """Query live `time-pos` from Waffle's running `mpv` IPC socket."""
        script = r"""
python3 -c '
import socket, json, sys
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(1.5)
try:
    s.connect("/tmp/omarchy-stage-prof/mpv.sock")
    s.sendall(b"{\"command\":[\"get_property\",\"time-pos\"]}\n")
    data = s.recv(4096).decode("utf-8", errors="replace").splitlines()[0]
    obj = json.loads(data)
    if obj.get("error") == "success" and obj.get("data") is not None:
        print(f"{float(obj[\"data\"]):.2f}")
except Exception:
    pass
finally:
    s.close()
'
"""
        try:
            out = self._run_remote_user(script, timeout=6).strip()
            return float(out) if out else None
        except Exception:
            return None

    def stop_live_audio(self) -> None:
        try:
            self._run_remote_user(
                'if [ -f /tmp/omarchy-stage-prof/mpv.pid ]; then kill "$(cat /tmp/omarchy-stage-prof/mpv.pid)" 2>/dev/null || true; rm -f /tmp/omarchy-stage-prof/mpv.pid /tmp/omarchy-stage-prof/mpv.sock; fi',
                timeout=8,
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Wikipedia Live Research Pane Controls (Stock en.wikipedia.org via CDP)
    # ------------------------------------------------------------------

    def navigate_wikipedia(self, title_or_url: str, *, highlight_terms: list[str] | None = None) -> dict[str, Any]:
        """
        Navigate the top-right Wikipedia quarter-screen cleanly to an article, strip any stray
        notices, optionally scroll to the most relevant section/sentence, and highlight a key fact!
        """
        if title_or_url.startswith("http"):
            url = title_or_url
        else:
            slug = urllib.parse.quote(title_or_url.strip().replace(" ", "_"))
            url = f"https://en.wikipedia.org/wiki/{slug}"

        t0 = time.perf_counter()
        self.wiki_cdp.call_method("Page.navigate", {"url": url})
        # Wait for Wikipedia main heading to appear
        deadline = time.monotonic() + 8.0
        loaded_title = ""
        while time.monotonic() < deadline:
            try:
                loaded_title = self.wiki_cdp.eval_js(
                    "document.readyState !== 'loading' ? (document.querySelector('#firstHeading')?.innerText || document.title || '') : ''"
                ) or ""
                if loaded_title and "wikipedia" not in loaded_title.lower() or " — " in loaded_title or len(loaded_title) > 2:
                    break
            except Exception:
                pass
            time.sleep(0.18)

        terms_json = json.dumps([t for t in (highlight_terms or []) if t and len(t) >= 3][:6])
        scroll_res = self.wiki_cdp.eval_js(f"""(() => {{
            // Strip top Wikipedia header/toolbar/language/banner/TOC chrome + install MutationObserver for late WMDE banners!
            const HIDE_SELS = [
                '#centralNotice', '#siteNotice', '.cn-fundraising', '.frb-nag',
                '#wmde-banner-app', '.wmde-banner', '.wmde-banner-wrapper',
                '#vector-page-titlebar-toc', '.vector-sticky-header',
                'table.ambox', '.ambox', '.ombox', '.cmbox', '.tmbox',
                '.mbox-small', 'table.metadata', '.hatnote', '.shortdescription', '.box-Update',
                '.vector-header-container', '.vector-page-toolbar', '#siteSub',
                '.vector-pinnable-header', '#p-lang-btn', '.mw-editsection',
                '.vector-column-start', '.vector-column-end'
            ];
            const purgeChrome = () => {{
                for (const sel of HIDE_SELS) {{
                    for (const el of document.querySelectorAll(sel)) {{ el.style.display = 'none'; }}
                }}
                for (const el of document.querySelectorAll('div[id*="banner" i], div[class*="wmde" i]')) {{
                    const st = getComputedStyle(el);
                    if (st.position === 'fixed' || /donate|wikimedia e\\. v\\.|iban/i.test(el.innerText || '')) {{
                        el.style.display = 'none';
                    }}
                }}
            }};
            purgeChrome();
            if (!window.__omarchyWikiObs) {{
                window.__omarchyWikiObs = new MutationObserver(() => purgeChrome());
                window.__omarchyWikiObs.observe(document.documentElement, {{ childList: true, subtree: true }});
            }}
            const heading = document.querySelector('#firstHeading');
            const headingTxt = (heading?.innerText || document.title || '').replace(/ - Wikipedia$/, '').trim();
            // Ensure infobox portrait fits cleanly inside quarter-screen alongside lead paragraph
            for (const img of document.querySelectorAll('.infobox img')) {{
                img.style.maxHeight = '210px';
                img.style.width = 'auto';
                img.style.objectFit = 'contain';
            }}
            const infobox = document.querySelector('.infobox');
            if (infobox) {{
                infobox.style.marginTop = '0px';
                infobox.style.maxWidth = '290px';
                infobox.style.fontSize = '88%';
            }}

            const applyHighlight = (el) => {{
                if (!el) return;
                el.style.background = 'rgba(254, 240, 138, 0.48)';
                el.style.borderLeft = '4px solid #d97706';
                el.style.padding = '4px 10px';
                el.style.borderRadius = '4px';
            }};
            const clearHighlight = (el) => {{
                if (!el) return;
                el.style.background = '';
                el.style.borderLeft = '';
                el.style.padding = '';
                el.style.borderRadius = '';
            }};
            const isBodyPara = (p) => {{
                if (!p || (p.innerText || '').trim().length < 65) return false;
                if (p.closest('.infobox, .navbox, .hatnote, .ambox, .ombox, table, figure, .mw-empty-elt')) return false;
                return true;
            }};

            const terms = {terms_json};
            let matchedText = "";
            let scrollMode = "overview_framed";
            const paras = Array.from(document.querySelectorAll('#mw-content-text p')).filter(isBodyPara);
            let bestP = null;
            let bestScore = 0;
            let bestIdx = -1;
            for (let i = 0; i < Math.min(paras.length, 45); i++) {{
                const txt = (paras[i].innerText || "").trim();
                const low = txt.toLowerCase();
                let score = 0;
                for (const t of terms) {{
                    if (low.includes(t.toLowerCase())) score += 1;
                }}
                if (score > bestScore) {{
                    bestScore = score;
                    bestP = paras[i];
                    bestIdx = i;
                }}
            }}

            // Content-aware viewport framing:
            // Prefer overview_framed (H1 + portrait/diagram + VISIBLE highlighted lead!) unless a deep paragraph
            // matches >= 3 distinct query terms.
            if (bestP && bestScore >= 3 && bestIdx > 3) {{
                document.body.style.paddingTop = '34px';
                applyHighlight(bestP);
                bestP.scrollIntoView({{ behavior: 'instant', block: 'center' }});
                matchedText = (bestP.innerText || "").trim().slice(0, 280);
                scrollMode = "fact_focused";
                let pill = document.getElementById('omarchy-wiki-pill');
                if (!pill) {{
                    pill = document.createElement('div');
                    pill.id = 'omarchy-wiki-pill';
                    pill.style.cssText = 'position:fixed;top:6px;right:12px;z-index:99999;background:rgba(15,23,42,0.88);color:#f8fafc;font:600 12px/1.2 sans-serif;padding:4px 10px;border-radius:999px;box-shadow:0 2px 8px rgba(0,0,0,0.22);pointer-events:none;';
                    document.body.appendChild(pill);
                }}
                pill.textContent = 'Wikipedia · ' + headingTxt;
            }} else {{
                if (heading) {{
                    const rect = heading.getBoundingClientRect();
                    const targetY = Math.max(0, window.scrollY + rect.top - 8);
                    window.scrollTo({{ top: targetY, behavior: 'instant' }});
                }} else {{
                    window.scrollTo({{ top: 0, behavior: 'instant' }});
                }}
                scrollMode = "overview_framed";
                // Guarantee the highlighted paragraph is ACTUALLY VISIBLE above the fold in the quarter-screen pane!
                let visibleTarget = null;
                if (bestP) {{
                    const r = bestP.getBoundingClientRect();
                    if (r.top >= 24 && r.top <= window.innerHeight - 70) {{
                        visibleTarget = bestP;
                    }}
                }}
                if (!visibleTarget) {{
                    visibleTarget = paras.find(p => {{
                        const r = p.getBoundingClientRect();
                        return r.top >= 24 && r.top <= window.innerHeight - 60;
                    }}) || paras[0] || null;
                }}
                if (visibleTarget) {{
                    applyHighlight(visibleTarget);
                    matchedText = (visibleTarget.innerText || "").trim().slice(0, 280);
                }}
            }}

            const lead = (paras[0] && (paras[0].innerText || "").trim()) || "";
            return {{
                url: location.href,
                heading: headingTxt,
                scroll_mode: scrollMode,
                matched_quote: matchedText,
                lead_excerpt: lead.slice(0, 320),
            }};
        }})()""") or {}
        scroll_res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return scroll_res

    # ------------------------------------------------------------------
    # Synchronized Stage Capture (Full 1920x1200 + 3 Clean Pane Crops)
    # ------------------------------------------------------------------

    def ensure_display_awake(self) -> None:
        """Wake virtual Hyprland DPMS (`HEADLESS-1`) if idle sleep blanked the output."""
        try:
            self._run_remote_user(
                'hyprctl dispatch \'hl.dsp.dpms({ action = "on" })\' >/dev/null 2>&1 || hyprctl dispatch dpms on >/dev/null 2>&1 || true',
                timeout=8,
            )
        except Exception:
            pass

    def capture_stage_bundle(self, out_dir: pathlib.Path, tag: str) -> dict[str, Any]:
        """
        Capture the live 3-pane desktop via `omarchy-pilot` and save:
          - `<tag>_full.png` (full 1920x1200 stage)
          - `<tag>_excalidraw.png` (bottom-right Excalidraw slide crop)
          - `<tag>_wikipedia.png` (top-right Wikipedia crop)
          - `<tag>_youtube.png` (left YouTube crop)
        """
        out_dir.mkdir(parents=True, exist_ok=True)
        if self.headless:
            t0_cap = time.perf_counter()
            boxes = self.pane_boxes or {
                "youtube": (12, 42, 953, 1188),
                "wikipedia": (967, 42, 1908, 608),
                "excalidraw": (967, 622, 1908, 1188),
            }
            canvas = Image.new("RGB", (1920, 1200), (15, 23, 42))
            paths: dict[str, str] = {}
            cdp_map = {
                "youtube": self.yt_cdp,
                "wikipedia": self.wiki_cdp,
                "excalidraw": self.excal.cdp,
            }
            for name, cdp_cli in cdp_map.items():
                x0, y0, x1, y1 = boxes[name]
                tw, th = max(1, x1 - x0), max(1, y1 - y0)
                try:
                    raw = cdp_cli.call_method("Page.captureScreenshot", {"format": "png"}, timeout=6.0) or {}
                    pane_img = Image.open(io.BytesIO(base64.b64decode(raw.get("data") or ""))).convert("RGB")
                except Exception:
                    pane_img = Image.new("RGB", (tw, th), (24, 30, 44))
                cpath = out_dir / f"{tag}_{name}.png"
                pane_img.save(cpath)
                paths[name] = str(cpath)
                if pane_img.size != (tw, th):
                    pane_img = pane_img.resize((tw, th), Image.Resampling.LANCZOS)
                canvas.paste(pane_img, (x0, y0))

            full_path = out_dir / f"{tag}_full.png"
            canvas.save(full_path)
            paths["full"] = str(full_path)
            return {
                "paths": paths,
                "capture_ms": round((time.perf_counter() - t0_cap) * 1000.0, 1),
                "size": [1920, 1200],
            }

        if not self.pane_boxes:
            self.refresh_pane_boxes()

        # Capture full desktop cleanly (via omarchy-pilot controller or direct grim stdout pipe — zero temp file races!)
        def _grab_once() -> tuple[Image.Image, float]:
            t0_cap = time.perf_counter()
            if self.controller is not None:
                raw_bytes, _meta = self.controller.remote.screenshot_bytes()
            else:
                cap_script = (
                    'export XDG_RUNTIME_DIR="/run/user/$(id -u)"; '
                    'export WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-wayland-1}"; '
                    'grim -t png -'
                )
                if self.target == "local":
                    raw_bytes = subprocess.check_output(["bash", "-lc", cap_script], timeout=12)
                else:
                    raw_bytes = subprocess.check_output(
                        ["ssh", "-o", "BatchMode=yes", self.target, "su - seb -s /bin/bash"],
                        input=cap_script.encode("utf-8"),
                        timeout=15,
                    )
            im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            return im, (time.perf_counter() - t0_cap) * 1000.0

        img, cap_ms = _grab_once()
        # Self-heal DPMS idle sleep: if grim captured a solid-black frame, wake DPMS and re-capture once!
        if max(hi for _lo, hi in img.getextrema()) < 8:
            self.ensure_display_awake()
            time.sleep(0.35)
            img, cap_ms = _grab_once()

        full_path = out_dir / f"{tag}_full.png"
        img.save(full_path)

        paths: dict[str, str] = {"full": str(full_path)}
        w, h = img.size
        for name, (x0, y0, x1, y1) in self.pane_boxes.items():
            cx0 = max(0, min(w - 1, x0))
            cy0 = max(0, min(h - 1, y0))
            cx1 = max(cx0 + 1, min(w, x1))
            cy1 = max(cy0 + 1, min(h, y1))
            crop = img.crop((cx0, cy0, cx1, cy1))
            cpath = out_dir / f"{tag}_{name}.png"
            crop.save(cpath)
            paths[name] = str(cpath)

        return {"paths": paths, "capture_ms": round(cap_ms, 1), "size": [w, h]}
