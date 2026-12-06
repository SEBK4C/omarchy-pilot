#!/usr/bin/env python3
"""
Omarchy (Hyprland on Wayland) execution worker.
Runs either locally or over SSH stdin/stdout JSON-lines RPC.
Zero third-party dependencies — Python stdlib only.

Key capabilities:
  - Zero-root native Wayland `zwlr_virtual_pointer_v1` backend (automatic HiDPI scaling,
    zero udev rules, works out of the box for any local user), with `/dev/uinput` fallback.
  - Cross-agent `fcntl.flock` pointer lock (`/run/user/<uid>/omarchy-pilot-pointer.lock`)
    so multiple T3 agents sharing the same Omarchy machine never collide mid-click.
  - Region/window-scoped screenshots (`grim -g "X,Y WxH"`) for multi-agent isolation.
  - Optional VictoriaLogs mTLS/HTTP shipping + local `~/.local/state/omarchy-pilot/audit.jsonl`.
  - `act` bursts: one lock, cursor + focus parked before and restored after, the click
    refused unless the cursor really is on target (a human moving the mouse wins).
  - Human takeover: while `control.json` says paused, every capture and input op is refused
    here on the machine, so no controller can click or look past a Pause.
  - Agent pills: each connected controller registers a name/colour/scope shown in the HUD.
  - `--probe`: print one JSON node report and exit (used by tailnet discovery).
"""
import base64
import contextlib
import fcntl
import json
import os
import pwd
import re
import select
import shutil
import signal
import socket
import ssl
import struct
import subprocess
import sys
import time
import urllib.request

# Linux input event constants
UI_SET_EVBIT = 0x40045564
UI_SET_KEYBIT = 0x40045565
UI_SET_RELBIT = 0x40045566
UI_SET_ABSBIT = 0x40045567
UI_DEV_CREATE = 0x5501
UI_DEV_DESTROY = 0x5502
UI_DEV_SETUP = 0x405C5503
UI_ABS_SETUP = 0x401C5504

EV_SYN = 0x00
EV_KEY = 0x01
EV_REL = 0x02
EV_ABS = 0x03
SYN_REPORT = 0
BTN_LEFT = 0x110
BTN_RIGHT = 0x111
BTN_MIDDLE = 0x112
REL_WHEEL = 0x08
ABS_X = 0x00
ABS_Y = 0x01
BUS_VIRTUAL = 0x06


NODE_VERSION = "0.5.0"


class PausedError(RuntimeError):
    """The human pressed Pause on this machine: no capture, no input until they resume."""


class ContendedError(RuntimeError):
    """The cursor was not where we put it right before the click (a human is moving the mouse)."""


class LockedError(RuntimeError):
    """The Wayland session lock screen is active; never type or click into a lock screen."""


def _socket_alive(path: str) -> bool:
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(0.5)
        s.connect(path)
        s.close()
        return True
    except OSError:
        return False


def discover_hypr_env(preferred_user: str | None = None) -> dict:
    """Discover active Hyprland user, UID, home dir, WAYLAND_DISPLAY, and signature."""
    euid = os.geteuid()
    candidates: list[tuple[int, str]] = []

    if preferred_user:
        pw = pwd.getpwnam(preferred_user)
        candidates.append((pw.pw_uid, pw.pw_name))
    elif euid != 0:
        pw = pwd.getpwuid(euid)
        candidates.append((pw.pw_uid, pw.pw_name))
    else:
        if os.path.isdir("/run/user"):
            for entry in sorted(os.listdir("/run/user")):
                if entry.isdigit() and os.path.isdir(f"/run/user/{entry}/hypr"):
                    uid = int(entry)
                    try:
                        pw = pwd.getpwuid(uid)
                        candidates.append((uid, pw.pw_name))
                    except KeyError:
                        pass

    for uid, username in candidates:
        runtime_dir = f"/run/user/{uid}"
        hypr_dir = os.path.join(runtime_dir, "hypr")
        if not os.path.isdir(hypr_dir):
            continue
        sigs = sorted(os.listdir(hypr_dir))
        if not sigs:
            continue
        # A crashed session leaves its directory behind: prefer the one whose socket answers.
        live = [s for s in sigs if _socket_alive(os.path.join(hypr_dir, s, ".socket.sock"))]
        sigs = live or sigs
        wayland_display = os.environ.get("WAYLAND_DISPLAY") or "wayland-1"
        if not os.path.exists(os.path.join(runtime_dir, wayland_display)):
            for cand in ("wayland-1", "wayland-0", "wayland-2"):
                if os.path.exists(os.path.join(runtime_dir, cand)):
                    wayland_display = cand
                    break
        pw = pwd.getpwuid(uid)
        return {
            "user": username,
            "uid": uid,
            "gid": pw.pw_gid,
            "home": pw.pw_dir,
            "need_sudo": (euid == 0 and uid != 0),
            "XDG_RUNTIME_DIR": runtime_dir,
            "WAYLAND_DISPLAY": wayland_display,
            "HYPRLAND_INSTANCE_SIGNATURE": sigs[0],
        }

    raise RuntimeError("No active Hyprland session found under /run/user/*/hypr")


def discover_vlog_config(henv: dict) -> dict | None:
    url = os.environ.get("OMARCHY_PILOT_VICTORIALOGS_URL", "").strip()
    if url:
        return {
            "url": url,
            "cert": os.environ.get("OMARCHY_PILOT_VLOG_CERT", "").strip() or None,
            "key": os.environ.get("OMARCHY_PILOT_VLOG_KEY", "").strip() or None,
            "token": os.environ.get("OMARCHY_PILOT_VLOG_TOKEN", "").strip() or None,
        }

    vec_path = os.path.join(henv["home"], ".config", "fleet-logging", "vector.yaml")
    if os.path.isfile(vec_path):
        try:
            txt = open(vec_path, "r", encoding="utf-8").read()
            m_uri = re.search(r'uri:\s*"([^"]+)"', txt)
            m_crt = re.search(r"crt_file:\s*(\S+)", txt)
            m_key = re.search(r"key_file:\s*(\S+)", txt)
            if m_uri:
                return {
                    "url": m_uri.group(1),
                    "cert": m_crt.group(1) if m_crt else None,
                    "key": m_key.group(1) if m_key else None,
                    "token": None,
                }
        except Exception:
            pass
    return None


def run_as_user(henv: dict, args: list[str], capture: bool = True) -> bytes:
    env_prefix = [
        "env",
        f"XDG_RUNTIME_DIR={henv['XDG_RUNTIME_DIR']}",
        f"WAYLAND_DISPLAY={henv['WAYLAND_DISPLAY']}",
        f"HYPRLAND_INSTANCE_SIGNATURE={henv['HYPRLAND_INSTANCE_SIGNATURE']}",
    ]
    if os.path.isdir("/usr/share/omarchy"):
        env_prefix.append("OMARCHY_PATH=/usr/share/omarchy")
    cmd = (["sudo", "-u", henv["user"]] if henv["need_sudo"] else []) + env_prefix + args
    if capture:
        return subprocess.check_output(cmd, stderr=subprocess.PIPE)
    subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    return b""


def _chown_if_root(path: str, henv: dict):
    if henv["need_sudo"]:
        os.chown(path, henv["uid"], henv["gid"])


def hypr(henv: dict, command: str, as_json: bool = False):
    """
    Ask Hyprland over its request socket (~0.1 ms) instead of spawning `hyprctl`
    (5 ms locally, ~35 ms through `sudo -u` on a root SSH session). Falls back to hyprctl.
    """
    path = os.path.join(henv["XDG_RUNTIME_DIR"], "hypr", henv["HYPRLAND_INSTANCE_SIGNATURE"], ".socket.sock")
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(3.0)
        s.connect(path)
        s.sendall((("j/" if as_json else "/") + command).encode("utf-8"))
        chunks = []
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
        s.close()
        out = b"".join(chunks).decode("utf-8", "replace")
    except OSError:
        out = run_as_user(henv, ["hyprctl"] + (["-j"] if as_json else []) + command.split(" ")).decode()
    return json.loads(out) if as_json else out.strip()


def hypr_dispatch(henv: dict, lua: str, legacy: str) -> bool:
    """
    Run a dispatcher on either flavour of Hyprland. With a Lua config (Omarchy 4, Hyprland
    0.56) `dispatch` only accepts `hl.dsp.*` calls and answers the classic form with a Lua
    syntax error, so the classic form is the fallback, and the reply is always checked:
    a refocus that silently did nothing is how keys end up in the wrong window.
    """
    for command in (f"dispatch {lua}", f"dispatch {legacy}"):
        try:
            if hypr(henv, command).strip().lower().startswith("ok"):
                return True
        except Exception:
            pass
    return False


def focus_window(henv: dict, address: str) -> bool:
    return hypr_dispatch(henv, f'hl.dsp.focus({{ window = "address:{address}" }})', f"focuswindow address:{address}")


def is_session_locked(henv: dict) -> bool:
    """True if Hyprland reports an active Wayland session lock (`LOCK` in solitaryBlockedBy)."""
    try:
        monitors = hypr(henv, "monitors", as_json=True)
    except Exception:
        return False
    if not isinstance(monitors, list):
        return False
    for m in monitors:
        if not isinstance(m, dict):
            continue
        blocked = m.get("solitaryBlockedBy") or []
        if any(str(b).upper() == "LOCK" for b in blocked):
            return True
    return False


def require_not_locked(henv: dict):
    if is_session_locked(henv):
        raise LockedError(
            "This desktop is currently locked (Wayland session lock is active). "
            "No input was sent. Unlock the desktop on the machine (or via Selkies) and retry."
        )


def ensure_dpms_on(henv: dict) -> bool:
    """Wake headless/idle monitors if DPMS turned off so grim does not capture an all-black frame."""
    try:
        monitors = hypr(henv, "monitors", as_json=True)
    except Exception:
        return False
    if not monitors:
        return False
    m = next((x for x in monitors if x.get("focused")), monitors[0])
    if m.get("dpmsStatus") is False:
        ok = hypr_dispatch(henv, "hl.dsp.dpms({ state = true })", "dpms on")
        if ok:
            time.sleep(0.08)
        return ok
    return False


def match_window_title(clients: list[dict], window_scope: str | None) -> str:
    """Return the title of the first Hyprland client matching `window_scope` (class or title substring)."""
    needle = (window_scope or "").strip().lower()
    for c in clients:
        if not needle or needle in f"{c.get('class', '')} {c.get('title', '')}".lower():
            return str(c.get("title") or "")
    return ""


def wait_for_title_change(
    henv: dict,
    *,
    window_scope: str | None = None,
    prev_title: str = "",
    timeout_s: float = 4.0,
    poll_ms: float = 20.0,
    settle_ms: float = 0.0,
    ignore_substrings: list[str] | None = None,
    require_substrings: list[str] | None = None,
) -> dict:
    """
    Wait for a matching Hyprland window's title to change from `prev_title`.
    Prefers event-driven `.socket2.sock` (`windowtitle`/`windowtitlev2`, <1 ms wake)
    and falls back cleanly to local `.socket.sock` polling if socket2 is unavailable.
    """
    t0 = time.perf_counter()
    deadline = t0 + max(0.05, float(timeout_s))
    poll_s = max(0.005, float(poll_ms) / 1000.0)
    prev_norm = prev_title.strip().lower()
    ignores = [s.lower() for s in (ignore_substrings or []) if s]
    requires = [s.lower() for s in (require_substrings or []) if s]
    last_title = ""
    polls = 0

    def _check_now() -> tuple[bool, str]:
        nonlocal polls, last_title
        polls += 1
        clients = hypr(henv, "clients", as_json=True)
        cur = match_window_title(clients, window_scope)
        last_title = cur
        cur_norm = cur.strip().lower()
        ignored = any(sub in cur_norm for sub in ignores) if cur_norm else True
        has_req = all(sub in cur_norm for sub in requires) if requires else True
        if cur_norm and not ignored and has_req and cur_norm != prev_norm:
            return True, cur
        return False, cur

    ok, cur = _check_now()
    if ok:
        if settle_ms > 0:
            time.sleep(min(2.0, float(settle_ms) / 1000.0))
        return {"ok": True, "changed": True, "title": cur, "polls": polls, "mode": "immediate", "ms": round((time.perf_counter() - t0) * 1000.0, 1)}

    # Try event-driven Hyprland .socket2.sock (<1ms latency on windowtitlev2>>)
    sock2 = None
    sock2_path = os.path.join(
        henv.get("XDG_RUNTIME_DIR", ""), "hypr", henv.get("HYPRLAND_INSTANCE_SIGNATURE", ""), ".socket2.sock"
    )
    if henv.get("HYPRLAND_INSTANCE_SIGNATURE") and os.path.exists(sock2_path):
        try:
            sock2 = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock2.setblocking(False)
            sock2.connect(sock2_path)
        except OSError:
            if sock2 is not None:
                with contextlib.suppress(OSError):
                    sock2.close()
                sock2 = None

    try:
        buf = ""
        while True:
            rem = deadline - time.perf_counter()
            if rem <= 0:
                return {"ok": True, "changed": False, "title": last_title, "polls": polls, "mode": "socket2" if sock2 else "poll", "ms": round((time.perf_counter() - t0) * 1000.0, 1)}
            if sock2 is not None:
                rlist, _, _ = select.select([sock2], [], [], min(rem, 0.10))
                if rlist:
                    try:
                        chunk = sock2.recv(8192).decode("utf-8", "replace")
                    except OSError:
                        chunk = ""
                    if not chunk:
                        sock2.close()
                        sock2 = None
                        continue
                    buf += chunk
                    saw_title_ev = False
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        if line.startswith(("windowtitle>>", "windowtitlev2>>", "activewindow>>")):
                            saw_title_ev = True
                    if saw_title_ev:
                        ok, cur = _check_now()
                        if ok:
                            if settle_ms > 0:
                                time.sleep(min(2.0, float(settle_ms) / 1000.0))
                            return {"ok": True, "changed": True, "title": cur, "polls": polls, "mode": "socket2", "ms": round((time.perf_counter() - t0) * 1000.0, 1)}
                else:
                    ok, cur = _check_now()
                    if ok:
                        if settle_ms > 0:
                            time.sleep(min(2.0, float(settle_ms) / 1000.0))
                        return {"ok": True, "changed": True, "title": cur, "polls": polls, "mode": "socket2", "ms": round((time.perf_counter() - t0) * 1000.0, 1)}
            else:
                time.sleep(min(poll_s, rem))
                ok, cur = _check_now()
                if ok:
                    if settle_ms > 0:
                        time.sleep(min(2.0, float(settle_ms) / 1000.0))
                    return {"ok": True, "changed": True, "title": cur, "polls": polls, "mode": "poll", "ms": round((time.perf_counter() - t0) * 1000.0, 1)}
    finally:
        if sock2 is not None:
            with contextlib.suppress(OSError):
                sock2.close()


def cursor_logical(henv: dict) -> tuple[int, int]:
    pos = hypr(henv, "cursorpos", as_json=True)
    return int(pos["x"]), int(pos["y"])


def active_address(henv: dict) -> str | None:
    try:
        return hypr(henv, "activewindow", as_json=True).get("address") or None
    except Exception:
        return None


def get_primary_monitor(henv: dict) -> dict:
    monitors = hypr(henv, "monitors", as_json=True)
    if not monitors:
        raise RuntimeError("No monitors reported by hyprctl")
    m = next((x for x in monitors if x.get("focused")), monitors[0])
    scale = float(m.get("scale", 1.0)) or 1.0
    w = int(m["width"])
    h = int(m["height"])
    return {
        "name": m["name"],
        "width": w,
        "height": h,
        "logical_width": int(round(w / scale)),
        "logical_height": int(round(h / scale)),
        "scale": scale,
    }


def write_local_audit(henv: dict, record: dict) -> str:
    state_dir = os.path.join(henv["home"], ".local", "state", "omarchy-pilot")
    os.makedirs(state_dir, exist_ok=True)
    _chown_if_root(state_dir, henv)
    audit_path = os.path.join(state_dir, "audit.jsonl")
    with open(audit_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, separators=(",", ":")) + "\n")
    _chown_if_root(audit_path, henv)
    return audit_path


def send_victorialogs(vlog_cfg: dict, record: dict) -> int:
    ctx = ssl.create_default_context()
    if vlog_cfg.get("cert") and vlog_cfg.get("key"):
        ctx.load_cert_chain(certfile=vlog_cfg["cert"], keyfile=vlog_cfg["key"])
    headers = {"Content-Type": "application/stream+json"}
    if vlog_cfg.get("token"):
        headers["Authorization"] = f"Bearer {vlog_cfg['token']}"
    body = (json.dumps(record, separators=(",", ":")) + "\n").encode("utf-8")
    req = urllib.request.Request(vlog_cfg["url"], data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, context=ctx, timeout=10) as r:
        return r.status


def ensure_hud_dir(henv: dict) -> tuple[str, str]:
    hud_dir = os.path.join(henv["home"], ".local", "state", "omarchy-pilot-hud")
    frames_dir = os.path.join(hud_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    _chown_if_root(hud_dir, henv)
    _chown_if_root(frames_dir, henv)
    return hud_dir, frames_dir


def _write_json_atomic(path: str, data, henv: dict):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    _chown_if_root(tmp, henv)
    os.replace(tmp, path)


def read_control(henv: dict) -> dict:
    """`control.json` is written by the HUD Pause button / hotkey (`omarchy-pilot-hud-cmd`)."""
    path = os.path.join(henv["home"], ".local", "state", "omarchy-pilot-hud", "control.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def require_not_paused(henv: dict):
    ctl = read_control(henv)
    if ctl.get("paused"):
        raise PausedError(
            f"This desktop is paused (by {ctl.get('by') or 'human'}). Nothing was captured or clicked. "
            "Only the person at the machine can resume: HUD Resume button or Super+Shift+Escape."
        )


def set_paused(henv: dict, paused: bool, by: str) -> dict:
    hud_dir, _ = ensure_hud_dir(henv)
    data = {"paused": bool(paused), "by": by, "ts": str(time.time_ns())}
    _write_json_atomic(os.path.join(hud_dir, "control.json"), data, henv)
    return data


def _pilot_bar_panel_open(henv: dict) -> bool:
    """True when the native Omarchy top-bar Pilot dropdown (`k4c.omarchy-pilot`) is open."""
    if not shutil.which("omarchy-shell"):
        return False
    try:
        out = run_as_user(henv, ["omarchy-shell", "k4c.omarchy-pilot", "isOpen"]).decode("utf-8", "replace").strip().lower()
        return out == "open"
    except Exception:
        return False


def hud_drawer_rect(henv: dict) -> list[int] | None:
    """Logical [x, y, w, h] of an open Pilot audit panel (native bar dropdown or legacy drawer), else None."""
    try:
        layers = hypr(henv, "layers", as_json=True)
    except Exception:
        return None
    kbd_layer = None
    for mon in layers.values():
        for level in (mon.get("levels") or {}).values():
            for layer in level:
                ns = layer.get("namespace")
                if ns == "omarchy-pilot-hud" and int(layer.get("h", 0)) > 220:
                    return [int(layer["x"]), int(layer["y"]), int(layer["w"]), int(layer["h"])]
                if ns == "omarchy-keyboard-panel" and int(layer.get("h", 0)) > 120:
                    kbd_layer = [int(layer["x"]), int(layer["y"]), int(layer["w"]), int(layer["h"])]
    if kbd_layer is not None and _pilot_bar_panel_open(henv):
        return kbd_layer
    return None


def collapse_hud_drawer(henv: dict, region: list[int] | None) -> bool:
    """
    The audit panel sits in the Overlay layer above every window, so an open panel is *in*
    the screenshot and hides whatever the agent is looking for under it. If it overlaps the
    capture, close it cleanly and wait until the compositor drops the layer.
    """
    rect = hud_drawer_rect(henv)
    if not rect:
        return False
    if region:
        rx, ry, rw, rh = region
        if rect[0] >= rx + rw or rx >= rect[0] + rect[2] or rect[1] >= ry + rh or ry >= rect[1] + rect[3]:
            return False
    if shutil.which("omarchy-shell"):
        with contextlib.suppress(Exception):
            run_as_user(henv, ["omarchy-shell", "k4c.omarchy-pilot", "close"])
    hud_dir, _ = ensure_hud_dir(henv)
    _write_json_atomic(os.path.join(hud_dir, "cmd.json"), {"action": "collapse", "ts": str(time.time_ns())}, henv)
    for _ in range(20):
        time.sleep(0.05)
        if not hud_drawer_rect(henv):
            time.sleep(0.07)        # let the compositor paint the frame without it
            break
    return True


def _pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


def publish_agents(henv: dict, mine: dict | None = None, remove_id: str | None = None) -> list[dict]:
    """
    Each connected controller owns `agents/<id>.json`; the HUD reads the merged
    `agents.json`. Entries whose worker process is gone are dropped here.
    """
    hud_dir, _ = ensure_hud_dir(henv)
    adir = os.path.join(hud_dir, "agents")
    os.makedirs(adir, exist_ok=True)
    _chown_if_root(adir, henv)
    lock_fd = os.open(os.path.join(adir, ".lock"), os.O_CREAT | os.O_RDWR, 0o660)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        if mine:
            _write_json_atomic(os.path.join(adir, f"{mine['id']}.json"), mine, henv)
        if remove_id:
            with contextlib.suppress(OSError):
                os.remove(os.path.join(adir, f"{remove_id}.json"))
        agents = []
        for name in sorted(os.listdir(adir)):
            if not name.endswith(".json"):
                continue
            fp = os.path.join(adir, name)
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    a = json.load(f)
            except (OSError, ValueError):
                continue
            if not _pid_alive(a.get("pid")):
                with contextlib.suppress(OSError):
                    os.remove(fp)
                continue
            agents.append(a)
        agents.sort(key=lambda a: a.get("joined_ms", 0))
        _write_json_atomic(os.path.join(hud_dir, "agents.json"), {"agents": agents}, henv)
        return agents
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def node_report(henv: dict, mon: dict, pointer, pointer_err) -> dict:
    """What this machine offers a controller. Also the `--probe` output used by discovery."""
    home = henv["home"]
    packaged = "/usr/share/omarchy-pilot/hud/shell.qml"
    user_qml = os.path.join(home, ".config", "omarchy-pilot-hud", "shell.qml")
    hud_install = "user" if os.path.isfile(user_qml) else ("package" if os.path.isfile(packaged) else None)
    hud_version = None
    for vp in (os.path.join(home, ".config", "omarchy-pilot-hud", "VERSION"), "/usr/share/omarchy-pilot/VERSION"):
        try:
            hud_version = open(vp, "r", encoding="utf-8").read().strip() or None
            break
        except OSError:
            pass
    bar_plugin_dir = os.path.join(home, ".config", "omarchy", "plugins", "k4c.omarchy-pilot")
    bar_plugin_installed = os.path.isfile(os.path.join(bar_plugin_dir, "manifest.json"))
    bar_plugin_enabled = False
    try:
        shell_cfg = json.load(open(os.path.join(home, ".config", "omarchy", "shell.json"), encoding="utf-8"))
        layout = (shell_cfg.get("bar") or {}).get("layout") or {}
        for entries in layout.values():
            if isinstance(entries, list) and any(
                (e.get("id") if isinstance(e, dict) else e) == "k4c.omarchy-pilot" for e in entries
            ):
                bar_plugin_enabled = True
                break
    except Exception:
        pass
    hud_on_screen = False
    try:
        layers_txt = hypr(henv, "layers")
        hud_on_screen = (
            (bar_plugin_installed and bar_plugin_enabled and ("omarchy-bar" in layers_txt or "quickshell" in layers_txt))
            or ("omarchy-pilot-hud" in layers_txt)
        )
    except Exception:
        pass
    label = None
    try:
        label = open(os.path.join(home, ".config", "omarchy-pilot-hud", "host_label"), encoding="utf-8").read().strip() or None
    except OSError:
        pass
    return {
        "hostname": socket.gethostname(),
        "user": henv["user"],
        "home": home,
        "monitor": mon,
        "pointer_ready": pointer is not None,
        "pointer_backend": pointer.backend_name if pointer else None,
        "pointer_error": pointer_err,
        "tools": {t: bool(shutil.which(t)) for t in ("grim", "wtype", "quickshell")},
        "hud": {
            "installed": hud_install,
            "on_screen": hud_on_screen,
            "bar_plugin": bar_plugin_installed and bar_plugin_enabled,
            "version": hud_version,
            "label": label,
        },
        "paused": bool(read_control(henv).get("paused")),
        "worker_version": NODE_VERSION,
    }


@contextlib.contextmanager
def pointer_lock(henv: dict):
    """Cross-agent advisory lock so two agents on the same Omarchy host never race the cursor."""
    lock_path = os.path.join(henv["XDG_RUNTIME_DIR"], "omarchy-pilot-pointer.lock")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o660)
    try:
        if henv["need_sudo"]:
            try:
                os.fchown(fd, henv["uid"], henv["gid"])
            except OSError:
                pass
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


class WaylandVirtualPointer:
    """
    Pure-Python zero-root `zwlr_virtual_pointer_v1` Wayland client.
    Coordinates `(x, y)` are passed in physical screenshot pixels `(0..width, 0..height)`,
    which `motion_absolute(x, y, width, height)` maps accurately even under fractional scaling!
    """

    backend_name = "zwlr_virtual_pointer_v1"

    def __init__(self, henv: dict, width: int, height: int):
        self.width = width
        self.height = height
        self._next_sync_id = 6
        self._buf = b""
        sock_path = os.path.join(henv["XDG_RUNTIME_DIR"], henv["WAYLAND_DISPLAY"])
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(2.0)
        self.sock.connect(sock_path)

        # wl_display(1).get_registry(1) -> id=2; wl_display(1).sync(0) -> id=3
        self._send(1, 1, struct.pack("<I", 2))
        self._send(1, 0, struct.pack("<I", 3))

        vpm_name = None
        vpm_ver = 1
        buf = b""
        done = False
        while not done:
            chunk = self.sock.recv(4096)
            if not chunk:
                break
            buf += chunk
            while len(buf) >= 8:
                oid, sz_op = struct.unpack("<II", buf[:8])
                sz, op = sz_op >> 16, sz_op & 0xFFFF
                if len(buf) < sz:
                    break
                payload = buf[8:sz]
                buf = buf[sz:]
                if oid == 2 and op == 0:
                    name, slen = struct.unpack("<II", payload[:8])
                    iface = payload[8 : 8 + slen - 1].decode("utf-8", "replace")
                    pad = (4 - (slen % 4)) % 4
                    ver = struct.unpack("<I", payload[8 + slen + pad : 12 + slen + pad])[0]
                    if iface == "zwlr_virtual_pointer_manager_v1":
                        vpm_name, vpm_ver = name, min(ver, 2)
                elif oid == 3 and op == 0:
                    done = True
                    break

        if vpm_name is None:
            self.sock.close()
            raise RuntimeError("Compositor does not advertise zwlr_virtual_pointer_manager_v1")

        # Bind zwlr_virtual_pointer_manager_v1 to id=4
        b_iface = b"zwlr_virtual_pointer_manager_v1\x00"
        pad = (4 - (len(b_iface) % 4)) % 4
        bind_payload = struct.pack("<II", vpm_name, len(b_iface)) + b_iface + (b"\x00" * pad) + struct.pack("<II", vpm_ver, 4)
        self._send(2, 0, bind_payload)
        # create_virtual_pointer(seat=0, id=5)
        self._send(4, 0, struct.pack("<II", 0, 5))
        self._roundtrip()

    def _send(self, oid: int, op: int, payload: bytes = b""):
        sz = 8 + len(payload)
        self.sock.sendall(struct.pack("<II", oid, (sz << 16) | op) + payload)

    def _roundtrip(self):
        cb_id = self._next_sync_id
        self._next_sync_id += 1
        self._send(1, 0, struct.pack("<I", cb_id))
        while True:
            while len(self._buf) >= 8:
                oid, sz_op = struct.unpack("<II", self._buf[:8])
                sz, op = sz_op >> 16, sz_op & 0xFFFF
                if len(self._buf) < sz:
                    break
                self._buf = self._buf[sz:]
                if oid == cb_id and op == 0:
                    return
            chunk = self.sock.recv(4096)
            if not chunk:
                raise BrokenPipeError("Wayland compositor closed connection")
            self._buf += chunk

    @staticmethod
    def _t_ms() -> int:
        return int(time.monotonic() * 1000) & 0xFFFFFFFF

    def move(self, x: int, y: int):
        x = max(0, min(self.width - 1, int(round(x))))
        y = max(0, min(self.height - 1, int(round(y))))
        # motion_absolute(time, x, y, x_extent, y_extent) + frame()
        self._send(5, 1, struct.pack("<IIIII", self._t_ms(), x, y, self.width, self.height))
        self._send(5, 4)
        self._roundtrip()

    def press(self, button: str = "left", double: bool = False):
        """Press and release at the current cursor position (move first, then verify, then press)."""
        btn = {"left": BTN_LEFT, "right": BTN_RIGHT, "middle": BTN_MIDDLE}.get(button, BTN_LEFT)
        for i in range(2 if double else 1):
            # button(time, button, state=1 pressed) + frame()
            self._send(5, 2, struct.pack("<III", self._t_ms(), btn, 1))
            self._send(5, 4)
            self._roundtrip()
            time.sleep(0.012)
            # button(time, button, state=0 released) + frame()
            self._send(5, 2, struct.pack("<III", self._t_ms(), btn, 0))
            self._send(5, 4)
            self._roundtrip()
            if double and i == 0:
                time.sleep(0.05)

    def click(self, x: int, y: int, button: str = "left", double: bool = False):
        self.move(x, y)
        time.sleep(0.025)
        self.press(button, double)

    def scroll(self, x: int, y: int, delta: int):
        """Scroll vertically at (x, y). Negative delta scrolls down (matching uinput REL_WHEEL)."""
        self.move(x, y)
        time.sleep(0.02)
        # In Wayland vertical axis: positive value scrolls DOWN, negative scrolls UP
        steps = -int(delta)
        val_fixed = int(steps * 15 * 256)
        self._send(5, 5, struct.pack("<I", 0))  # axis_source = wheel (0)
        self._send(5, 7, struct.pack("<IIii", self._t_ms(), 0, val_fixed, steps))  # axis_discrete
        self._send(5, 4)
        self._roundtrip()

    def close(self):
        try:
            self._send(5, 8)  # virtual_pointer.destroy
            self._send(4, 1)  # manager.destroy
        except Exception:
            pass
        finally:
            self.sock.close()


class UInputPointer:
    backend_name = "uinput"

    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.fd = os.open("/dev/uinput", os.O_WRONLY | os.O_NONBLOCK)
        try:
            fcntl.ioctl(self.fd, UI_SET_EVBIT, EV_KEY)
            fcntl.ioctl(self.fd, UI_SET_KEYBIT, BTN_LEFT)
            fcntl.ioctl(self.fd, UI_SET_KEYBIT, BTN_RIGHT)
            fcntl.ioctl(self.fd, UI_SET_KEYBIT, BTN_MIDDLE)
            fcntl.ioctl(self.fd, UI_SET_EVBIT, EV_ABS)
            fcntl.ioctl(self.fd, UI_SET_ABSBIT, ABS_X)
            fcntl.ioctl(self.fd, UI_SET_ABSBIT, ABS_Y)
            fcntl.ioctl(self.fd, UI_SET_EVBIT, EV_REL)
            fcntl.ioctl(self.fd, UI_SET_RELBIT, REL_WHEEL)
            fcntl.ioctl(self.fd, UI_ABS_SETUP, struct.pack("HHiiiiii", ABS_X, 0, 0, 0, width - 1, 0, 0, 0))
            fcntl.ioctl(self.fd, UI_ABS_SETUP, struct.pack("HHiiiiii", ABS_Y, 0, 0, 0, height - 1, 0, 0, 0))
            name = b"omarchy-pilot-pointer".ljust(80, b"\x00")
            fcntl.ioctl(self.fd, UI_DEV_SETUP, struct.pack("HHHH80sI", BUS_VIRTUAL, 0x1234, 0x5678, 1, name, 0))
            fcntl.ioctl(self.fd, UI_DEV_CREATE)
            time.sleep(0.25)
        except Exception:
            os.close(self.fd)
            raise

    def _emit(self, etype: int, code: int, value: int):
        os.write(self.fd, struct.pack("llHHi", 0, 0, etype, code, value))

    def move(self, x: int, y: int):
        x = max(0, min(self.width - 1, int(round(x))))
        y = max(0, min(self.height - 1, int(round(y))))
        self._emit(EV_ABS, ABS_X, x)
        self._emit(EV_ABS, ABS_Y, y)
        self._emit(EV_SYN, SYN_REPORT, 0)

    def press(self, button: str = "left", double: bool = False):
        btn = {"left": BTN_LEFT, "right": BTN_RIGHT, "middle": BTN_MIDDLE}.get(button, BTN_LEFT)
        for i in range(2 if double else 1):
            self._emit(EV_KEY, btn, 1)
            self._emit(EV_SYN, SYN_REPORT, 0)
            time.sleep(0.03)
            self._emit(EV_KEY, btn, 0)
            self._emit(EV_SYN, SYN_REPORT, 0)
            if double and i == 0:
                time.sleep(0.06)

    def click(self, x: int, y: int, button: str = "left", double: bool = False):
        self.move(x, y)
        time.sleep(0.03)
        self.press(button, double)

    def scroll(self, x: int, y: int, delta: int):
        self.move(x, y)
        time.sleep(0.02)
        self._emit(EV_REL, REL_WHEEL, int(delta))
        self._emit(EV_SYN, SYN_REPORT, 0)

    def close(self):
        try:
            fcntl.ioctl(self.fd, UI_DEV_DESTROY)
        finally:
            os.close(self.fd)


def create_pointer(henv: dict, mon: dict):
    """Prefer zero-root Wayland `zwlr_virtual_pointer_v1`; fall back to `/dev/uinput`."""
    errs = []
    # Note: Wayland socket is owned by target user; connect directly if same uid or root
    try:
        return WaylandVirtualPointer(henv, mon["width"], mon["height"]), None
    except Exception as e:
        errs.append(f"wayland:{e}")
    try:
        return UInputPointer(mon["width"], mon["height"]), None
    except Exception as e:
        errs.append(f"uinput:{e}")
    return None, "; ".join(errs)


def _on_target(henv: dict, mon: dict, x: int, y: int, tol: float = 3.0) -> bool:
    scale = float(mon.get("scale", 1.0)) or 1.0
    cx, cy = cursor_logical(henv)
    return abs(cx - x / scale) <= tol and abs(cy - y / scale) <= tol


def perform_actions(henv: dict, mon: dict, pointer, pointer_err, req: dict) -> dict:
    """
    One burst = one pointer lock. Steps: click / move / scroll / type / key / sleep.

    park=True  -> remember where the human's (or the sibling agent's) cursor and keyboard
                  focus were, and put both back when the burst ends.
    focus=addr -> focus that window first, so typed keys land in the scoped window even
                  though the previous burst handed focus back.
    expect_focus=addr -> keys are only sent while that window has keyboard focus. If another
                  window took focus (a dialog, another agent's new window) it is refocused
                  once; if that fails the keys are NOT sent. Typing into the wrong window
                  is the one mistake a shared desktop cannot shrug off.
    Every step re-checks Pause. A click is only pressed once the cursor is verifiably on
    target; if a human is dragging the mouse the click is refused, not misplaced.
    """
    steps = req.get("steps") or []
    park = bool(req.get("park", False))
    focus_addr = req.get("focus") or None
    expect_focus = req.get("expect_focus") or focus_addr
    scale = float(mon.get("scale", 1.0)) or 1.0
    if any(st.get("do") in ("click", "move", "scroll") for st in steps) and not pointer:
        raise RuntimeError(pointer_err or "Pointer unavailable")

    out: dict = {"ok": True, "done": 0}
    with pointer_lock(henv):
        require_not_paused(henv)
        require_not_locked(henv)
        saved_cursor = cursor_logical(henv)
        saved_focus = active_address(henv)
        try:
            if focus_addr and focus_addr != saved_focus:
                focus_window(henv, focus_addr)
                time.sleep(0.04)
            for st in steps:
                require_not_paused(henv)
                do = st.get("do")
                if do in ("click", "move", "scroll"):
                    x, y = int(round(st["x"])), int(round(st["y"]))
                    pointer.move(x, y)
                    time.sleep(0.010)
                    if do == "click":
                        if not _on_target(henv, mon, x, y):
                            pointer.move(x, y)
                            time.sleep(0.025)
                            if not _on_target(henv, mon, x, y):
                                raise ContendedError(
                                    "Cursor is not on the target (someone is moving the mouse); click not sent."
                                )
                        pointer.press(st.get("button", "left"), bool(st.get("double", False)))
                    elif do == "scroll":
                        pointer.scroll(x, y, int(st.get("delta", -3)))
                elif do in ("type", "key"):
                    if expect_focus and active_address(henv) != expect_focus:
                        focus_window(henv, expect_focus)
                        time.sleep(0.04)
                        if active_address(henv) != expect_focus:
                            raise ContendedError(
                                "Keyboard focus is not on the scoped window (another window took it); keys not sent."
                            )
                    if do == "type":
                        args = ["wtype", "--", str(st["text"])]
                    else:
                        mods = [str(m) for m in (st.get("mods") or []) if m]
                        args = ["wtype"]
                        for m in mods:
                            args += ["-M", m]
                        args += ["-k", str(st["key"])]
                        for m in reversed(mods):
                            args += ["-m", m]
                    run_as_user(henv, args)
                    if expect_focus and active_address(henv) != expect_focus:
                        out["focus_lost_while_typing"] = True   # keys may have gone elsewhere: say so
                elif do == "sleep":
                    time.sleep(min(2.0, float(st.get("s", 0.1))))
                else:
                    raise RuntimeError(f"Unknown act step: {do}")
                out["done"] += 1
                if st.get("after_s"):
                    time.sleep(min(2.0, float(st["after_s"])))
        finally:
            out["cursorpos"] = "%d, %d" % cursor_logical(henv)
            if park and pointer:
                time.sleep(0.03)
                px, py = saved_cursor[0] * scale, saved_cursor[1] * scale
                pointer.move(px, py)
                focus_ok = True
                if saved_focus:
                    time.sleep(0.02)
                    if active_address(henv) != saved_focus:
                        # focusing may warp the cursor, so place the cursor again afterwards.
                        focus_window(henv, saved_focus)
                        time.sleep(0.02)
                        pointer.move(px, py)
                        time.sleep(0.02)
                        focus_ok = active_address(henv) == saved_focus
                out["parked"] = {
                    "cursor_before": list(saved_cursor),
                    "cursor_after": list(cursor_logical(henv)),
                    "focus_restored": focus_ok,
                }
    out["backend"] = pointer.backend_name if pointer else None
    return out


def main():
    preferred_user = os.environ.get("OMARCHY_PILOT_USER") or None
    probe = "--probe" in sys.argv[1:]
    try:
        henv = discover_hypr_env(preferred_user)
        mon = get_primary_monitor(henv)
    except Exception as e:
        if probe:
            sys.stdout.write(json.dumps({"ready": False, "hostname": socket.gethostname(), "error": str(e)}) + "\n")
            return
        raise
    vlog_cfg = discover_vlog_config(henv)
    pointer, pointer_err = create_pointer(henv, mon)
    agent: dict | None = None
    last_agent_publish_ms = 0

    try:
        hello = {"ready": True, "victorialogs_enabled": vlog_cfg is not None}
        hello.update(node_report(henv, mon, pointer, pointer_err))
        sys.stdout.write(json.dumps(hello) + "\n")
        sys.stdout.flush()
        if probe:
            return

        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                op = req.get("op")
                t0 = time.perf_counter()

                if op == "info":
                    cx, cy = cursor_logical(henv)
                    clients = hypr(henv, "clients", as_json=True)
                    resp = {
                        "ok": True,
                        "monitor": mon,
                        "cursorpos": f"{cx}, {cy}",
                        "paused": bool(read_control(henv).get("paused")),
                        "locked": is_session_locked(henv),
                        "active": active_address(henv),
                        "clients": [
                            {
                                "address": c.get("address"),
                                "pid": c.get("pid"),
                                "class": c.get("class"),
                                "title": c.get("title"),
                                "at": c.get("at"),
                                "size": c.get("size"),
                                "workspace": c.get("workspace", {}).get("id"),
                            }
                            for c in clients
                        ],
                    }

                elif op == "control":
                    if "paused" in req:
                        # A controller may pause (freeze every agent on this desktop) but never resume:
                        # un-pausing is the human's call, made on the machine itself.
                        if not req["paused"]:
                            raise RuntimeError("Resume is only possible on the machine (HUD button, Super+Shift+Escape, or `omarchy-pilot-hud-cmd resume`).")
                        set_paused(henv, True, str(req.get("by", "controller")))
                    ctl = read_control(henv)
                    resp = {"ok": True, "paused": bool(ctl.get("paused")), "by": ctl.get("by"), "ts": ctl.get("ts")}

                elif op == "agent":
                    now_ms = int(time.time() * 1000)
                    base = agent or {"joined_ms": now_ms, "last_action_ms": 0}
                    agent = {
                        **base,
                        "id": re.sub(r"[^A-Za-z0-9_-]", "", str(req.get("id", "")))[:32] or f"a{os.getpid()}",
                        "name": str(req.get("name", "agent"))[:24],
                        "color": str(req.get("color", "#3B82F6"))[:9],
                        "scope": str(req.get("scope") or "")[:28],
                        "pid": os.getpid(),
                    }
                    resp = {"ok": True, "agents": publish_agents(henv, mine=agent)}

                elif op == "screenshot":
                    require_not_paused(henv)
                    ensure_dpms_on(henv)
                    fmt = str(req.get("format", "png")).strip().lower()
                    if fmt == "jpg":
                        fmt = "jpeg"
                    if fmt not in ("png", "jpeg"):
                        raise RuntimeError(f"Unsupported screenshot format: {fmt}")
                    args = ["grim", "-t", fmt]
                    if fmt == "jpeg":
                        quality = max(10, min(100, int(req.get("quality", 85))))
                        args += ["-q", str(quality)]
                    region = req.get("region")  # optional [x, y, w, h] in logical coords
                    hud_collapsed = collapse_hud_drawer(henv, region if region and len(region) == 4 else None)
                    if region and len(region) == 4:
                        rx, ry, rw, rh = [int(round(v)) for v in region]
                        args += ["-g", f"{rx},{ry} {rw}x{rh}"]
                    scale = req.get("scale", 1.0)
                    if scale != 1.0:
                        args += ["-s", str(scale)]
                    args += ["-"]
                    img_bytes = run_as_user(henv, args)
                    b64 = base64.b64encode(img_bytes).decode("ascii")
                    resp = {
                        "ok": True,
                        "format": fmt,
                        "img_b64": b64,
                        "png_b64": b64,
                        "bytes": len(img_bytes),
                        "hud_collapsed": hud_collapsed,
                        "ms": round((time.perf_counter() - t0) * 1000, 1),
                    }

                elif op == "capture_scoped":
                    require_not_paused(henv)
                    require_not_locked(henv)
                    ensure_dpms_on(henv)
                    clients_raw = hypr(henv, "clients", as_json=True)
                    clients_out = [
                        {
                            "address": c.get("address"),
                            "pid": c.get("pid"),
                            "class": c.get("class"),
                            "title": c.get("title"),
                            "at": c.get("at"),
                            "size": c.get("size"),
                            "workspace": c.get("workspace", {}).get("id"),
                        }
                        for c in clients_raw
                    ]
                    scope = (req.get("window_scope") or "").strip().lower()
                    mon_scale = float(mon.get("scale", 1.0)) or 1.0
                    region = None
                    phys_offset = [0, 0]
                    phys_size = [int(mon["width"]), int(mon["height"])]
                    if scope:
                        for c in clients_out:
                            if scope in f"{c.get('class', '')} {c.get('title', '')}".lower():
                                at = c.get("at") or [0, 0]
                                sz = c.get("size") or [0, 0]
                                if sz[0] > 40 and sz[1] > 40:
                                    lx, ly, lw, lh = int(at[0]), int(at[1]), int(sz[0]), int(sz[1])
                                    region = [lx, ly, lw, lh]
                                    phys_offset = [int(round(lx * mon_scale)), int(round(ly * mon_scale))]
                                    phys_size = [int(round(lw * mon_scale)), int(round(lh * mon_scale))]
                                    break
                    fmt = str(req.get("format", "jpeg")).strip().lower()
                    if fmt == "jpg":
                        fmt = "jpeg"
                    if fmt not in ("png", "jpeg"):
                        raise RuntimeError(f"Unsupported screenshot format: {fmt}")
                    args = ["grim", "-t", fmt]
                    if fmt == "jpeg":
                        quality = max(10, min(100, int(req.get("quality", 80))))
                        args += ["-q", str(quality)]
                    hud_collapsed = collapse_hud_drawer(henv, region)
                    if region:
                        args += ["-g", f"{region[0]},{region[1]} {region[2]}x{region[3]}"]
                    cap_scale = float(req.get("scale", 1.0))
                    if abs(cap_scale - 1.0) > 1e-3:
                        args += ["-s", str(round(cap_scale, 3))]
                    args += ["-"]
                    img_bytes = run_as_user(henv, args)
                    b64 = base64.b64encode(img_bytes).decode("ascii")
                    resp = {
                        "ok": True,
                        "format": fmt,
                        "img_b64": b64,
                        "bytes": len(img_bytes),
                        "clients": clients_out,
                        "region": region,
                        "phys_offset": phys_offset,
                        "phys_size": phys_size,
                        "hud_collapsed": hud_collapsed,
                        "ms": round((time.perf_counter() - t0) * 1000, 1),
                    }

                elif op == "wait_title":
                    resp = wait_for_title_change(
                        henv,
                        window_scope=req.get("window_scope"),
                        prev_title=str(req.get("prev_title") or ""),
                        timeout_s=float(req.get("timeout_s", 4.0)),
                        poll_ms=float(req.get("poll_ms", 20.0)),
                        settle_ms=float(req.get("settle_ms", 0.0)),
                        ignore_substrings=req.get("ignore_substrings"),
                        require_substrings=req.get("require_substrings"),
                    )

                elif op in ("act", "move", "click", "scroll", "type", "key"):
                    if op == "act":
                        burst = req
                    else:  # single-step ops kept for older controllers
                        step = {k: v for k, v in req.items() if k != "op"}
                        step["do"] = op
                        burst = {"steps": [step], "park": bool(req.get("park", False)), "focus": req.get("focus")}
                    if agent is not None:
                        now_ms = int(time.time() * 1000)
                        new_scope = str(req.get("scope") or "")[:28] if "scope" in req else agent.get("scope", "")
                        scope_changed = new_scope != agent.get("scope", "")
                        agent["last_action_ms"] = now_ms
                        agent["scope"] = new_scope
                        if scope_changed or (now_ms - last_agent_publish_ms) >= 1500:
                            publish_agents(henv, mine=agent)
                            last_agent_publish_ms = now_ms
                    resp = perform_actions(henv, mon, pointer, pointer_err, burst)
                    resp["ms"] = round((time.perf_counter() - t0) * 1000, 1)

                elif op == "workspace":
                    require_not_paused(henv)
                    ws = int(req["id"])
                    if not hypr_dispatch(henv, f'hl.dsp.focus({{ workspace = "{ws}" }})', f"workspace {ws}"):
                        raise RuntimeError(f"Hyprland refused to switch to workspace {ws}")
                    resp = {"ok": True, "workspace": ws}

                elif op == "launch":
                    require_not_paused(henv)
                    run_as_user(henv, req["cmd"], capture=False)
                    resp = {"ok": True}

                elif op == "close_clients":
                    needle = str(req.get("match", "")).lower()
                    clients = hypr(henv, "clients", as_json=True)
                    closed = 0
                    for c in clients:
                        hay = f"{c.get('class', '')} {c.get('title', '')}".lower()
                        if not needle or needle in hay:
                            pid = c.get("pid")
                            if pid:
                                try:
                                    os.kill(int(pid), signal.SIGTERM)
                                    closed += 1
                                except OSError:
                                    pass
                    resp = {"ok": True, "closed": closed}

                elif op == "vlog":
                    audit_path = write_local_audit(henv, req["record"])
                    status = None
                    if vlog_cfg:
                        status = send_victorialogs(vlog_cfg, req["record"])
                    resp = {
                        "ok": True,
                        "local_audit": audit_path,
                        "victorialogs_sent": vlog_cfg is not None,
                        "status": status,
                        "ms": round((time.perf_counter() - t0) * 1000, 1),
                    }

                elif op == "hud_state":
                    hud_dir, frames_dir = ensure_hud_dir(henv)
                    frame_path = None
                    if req.get("frame_name") and req.get("frame_png_b64"):
                        frame_path = os.path.join(frames_dir, os.path.basename(req["frame_name"]))
                        with open(frame_path, "wb") as f:
                            f.write(base64.b64decode(req["frame_png_b64"]))
                        _chown_if_root(frame_path, henv)

                    state_path = os.path.join(hud_dir, "state.json")
                    _write_json_atomic(state_path, req["state"], henv)
                    resp = {"ok": True, "frame_path": frame_path, "state_path": state_path}

                elif op == "write_file":
                    path = req["path"]
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(req["content"])
                    _chown_if_root(path, henv)
                    resp = {"ok": True, "path": path}

                elif op == "quit":
                    sys.stdout.write(json.dumps({"ok": True}) + "\n")
                    sys.stdout.flush()
                    break

                else:
                    resp = {"ok": False, "error": f"Unknown op: {op}"}

            except PausedError as e:
                resp = {"ok": False, "paused": True, "error": str(e)}
            except LockedError as e:
                resp = {"ok": False, "locked": True, "error": str(e)}
            except ContendedError as e:
                resp = {"ok": False, "contended": True, "error": str(e)}
            except Exception as e:
                resp = {"ok": False, "error": str(e)}

            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    finally:
        if agent is not None:
            with contextlib.suppress(Exception):
                publish_agents(henv, remove_id=agent["id"])
        if pointer is not None:
            pointer.close()


if __name__ == "__main__":
    main()
