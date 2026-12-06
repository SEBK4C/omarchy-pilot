#!/usr/bin/env python3
"""
`omarchy-pilot-node`: everything a machine needs to be *controlled* (stdlib only).

    omarchy-pilot-node setup [--label NAME] [--no-bindings]   enable the HUD + hotkeys for the desktop user
    omarchy-pilot-node status                                  one JSON node report (what discovery reads)
    omarchy-pilot-node pause | resume | paused                 the human-takeover switch

It runs three ways from the same file:
  1. as `/usr/bin/omarchy-pilot-node` from the `omarchy-pilot-node` Arch package
     (HUD in /usr/share/omarchy-pilot/hud, unit in /usr/lib/systemd/user);
  2. imported by the controller for a local, package-less install into ~/.config;
  3. piped over SSH by `omarchy-pilot --host X install-hud` with the HUD files in a JSON payload.

As root (a root SSH session) it finds the user who owns the Hyprland session and does
everything as that user.
"""
from __future__ import annotations

import json
import os
import pwd
import shutil
import socket
import subprocess
import sys
import time

VERSION = "0.5.0"
SHARE = "/usr/share/omarchy-pilot"
BAR_PLUGIN_ID = "k4c.omarchy-pilot"
BLOCK_BEGIN = "-- >>> omarchy-pilot (managed block: delete it to opt out)"
BLOCK_END = "-- <<< omarchy-pilot"
CONF_BEGIN = "# >>> omarchy-pilot (managed block: delete it to opt out)"
CONF_END = "# <<< omarchy-pilot"


def find_session(preferred_user: str | None = None) -> dict:
    """The user that owns the running Hyprland session (or the caller, if it has none yet)."""
    euid = os.geteuid()
    uids: list[int] = []
    if preferred_user:
        uids.append(pwd.getpwnam(preferred_user).pw_uid)
    elif euid != 0:
        uids.append(euid)
    elif os.path.isdir("/run/user"):
        uids += [int(e) for e in sorted(os.listdir("/run/user")) if e.isdigit() and os.path.isdir(f"/run/user/{e}/hypr")]
    if not uids:
        raise RuntimeError("No Hyprland session found under /run/user/*/hypr; log into the desktop first.")
    uid = uids[0]
    pw = pwd.getpwuid(uid)
    runtime = f"/run/user/{uid}"
    hypr_dir = os.path.join(runtime, "hypr")
    sigs = sorted(os.listdir(hypr_dir)) if os.path.isdir(hypr_dir) else []
    live = [s for s in sigs if _alive(os.path.join(hypr_dir, s, ".socket.sock"))]
    wayland = next((w for w in ("wayland-1", "wayland-0", "wayland-2") if os.path.exists(os.path.join(runtime, w))), "wayland-1")
    return {
        "uid": uid, "gid": pw.pw_gid, "user": pw.pw_name, "home": pw.pw_dir, "runtime": runtime,
        "sig": (live or sigs or [None])[0], "wayland": wayland, "session": bool(live),
    }


def _alive(path: str) -> bool:
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(0.5)
        s.connect(path)
        s.close()
        return True
    except OSError:
        return False


def become(sess: dict):
    """Drop from root to the desktop user, with the environment a user unit manager expects."""
    if os.geteuid() == 0 and sess["uid"] != 0:
        os.setgroups(os.getgrouplist(sess["user"], sess["gid"]))
        os.setgid(sess["gid"])
        os.setuid(sess["uid"])
    os.environ.update({
        "HOME": sess["home"], "USER": sess["user"], "LOGNAME": sess["user"],
        "XDG_RUNTIME_DIR": sess["runtime"],
        "DBUS_SESSION_BUS_ADDRESS": f"unix:path={sess['runtime']}/bus",
        "WAYLAND_DISPLAY": sess["wayland"],
    })
    if os.path.isdir("/usr/share/omarchy") and not os.environ.get("OMARCHY_PATH"):
        os.environ["OMARCHY_PATH"] = "/usr/share/omarchy"
    if sess["sig"]:
        os.environ["HYPRLAND_INSTANCE_SIGNATURE"] = sess["sig"]
    os.chdir(sess["home"])


def _write(path: str, text: str, mode: int = 0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.chmod(tmp, mode)
    os.replace(tmp, path)


def _hyprctl(*args: str) -> str:
    try:
        return subprocess.run(["hyprctl", *args], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return ""


def _bound_keys() -> dict[tuple[int, str], str]:
    try:
        binds = json.loads(_hyprctl("binds", "-j") or "[]")
    except ValueError:
        return {}
    return {(int(b.get("modmask", 0)), str(b.get("key", "")).lower()): str(b.get("description") or b.get("arg") or "") for b in binds}


def install_bindings(home: str, cmd: str) -> dict:
    """
    Add the pilot hotkeys to the user's Hyprland bindings as one marked block, then
    validate with `hyprctl reload` + `hyprctl configerrors` and roll back on any error.
    Keys already bound to something else are left alone and reported, except Super+< which
    Omarchy ships as "dismiss all notifications" and the HUD has always replaced.
    """
    lua = os.path.join(home, ".config", "hypr", "bindings.lua")
    conf = os.path.join(home, ".config", "hypr", "bindings.conf")
    path, is_lua = (lua, True) if os.path.isfile(lua) else ((conf, False) if os.path.isfile(conf) else (None, True))
    if not path:
        return {"installed": False, "reason": "no ~/.config/hypr/bindings.lua or bindings.conf"}
    text = open(path, encoding="utf-8").read()
    begin, end = (BLOCK_BEGIN, BLOCK_END) if is_lua else (CONF_BEGIN, CONF_END)
    if begin in text and end in text:
        text = text[: text.index(begin)].rstrip("\n") + "\n" + text[text.index(end) + len(end):].lstrip("\n")

    bound = _bound_keys()
    SUPER, SHIFT = 64, 1
    wanted = [
        # (key name, hypr key, action, description, replace an existing binding?)
        ("COMMA", "comma", "prev", "Pilot HUD: previous step (<)", True),
        ("PERIOD", "period", "next", "Pilot HUD: next step (>)", False),
        ("ESCAPE", "escape", "toggle-pause", "Pilot: pause / resume agents (human takeover)", False),
    ]
    lines, added, skipped, replaced = [], [], [], []
    for name, key, action, desc, may_replace in wanted:
        if f"omarchy-pilot-hud-cmd {action}" in text:
            continue                                   # already bound by hand or by an older install
        owner = bound.get((SUPER | SHIFT, key))
        if owner and "pilot" not in owner.lower():
            if not may_replace:
                skipped.append({"key": f"SUPER+SHIFT+{name}", "kept": owner})
                continue
            replaced.append({"key": f"SUPER+SHIFT+{name}", "was": owner})
        if is_lua:
            fn = "o.rebind" if (owner and may_replace) else "o.bind"
            lines.append(f'{fn}("SUPER + SHIFT + {name}", "{desc}", "{cmd} {action}")')
        else:
            if owner and may_replace:
                lines.append(f"unbind = SUPER SHIFT, {name}")
            lines.append(f"bindd = SUPER SHIFT, {name}, {desc}, exec, {cmd} {action}")
        added.append(f"SUPER+SHIFT+{name}")
    if not lines:
        return {"installed": True, "file": path, "added": [], "skipped": skipped, "note": "already present"}

    new_text = text.rstrip("\n") + "\n\n" + begin + "\n" + "\n".join(lines) + "\n" + end + "\n"
    if new_text == open(path, encoding="utf-8").read():
        return {"installed": True, "file": path, "added": [], "skipped": skipped, "note": "already present"}
    backup = f"{path}.bak.{int(time.time())}"
    shutil.copy2(path, backup)
    _write(path, new_text)
    _hyprctl("reload")
    time.sleep(0.4)
    errors = _hyprctl("configerrors").strip()
    if errors and errors.lower() not in ("no errors", "[]") and "no errors" not in errors.lower():
        shutil.copy2(backup, path)
        _hyprctl("reload")
        return {"installed": False, "reason": "hyprctl configerrors after adding the block; rolled back", "errors": errors[:400]}
    return {"installed": True, "file": path, "backup": backup, "added": added, "replaced": replaced, "skipped": skipped}


def _bar_plugin_present(shell_cfg: dict) -> bool:
    layout = (shell_cfg.get("bar") or {}).get("layout") or {}
    for entries in layout.values():
        if isinstance(entries, list) and any(
            (e.get("id") if isinstance(e, dict) else e) == BAR_PLUGIN_ID for e in entries
        ):
            return True
    return False


def install_bar_plugin(home: str, packaged: bool, bar_assets: dict | None, has_session: bool) -> dict:
    """
    Install the native Omarchy top-bar widget (`k4c.omarchy-pilot`) into
    `~/.config/omarchy/plugins/k4c.omarchy-pilot/`, validate it, rescan plugins,
    and place it in the right section of the Omarchy top bar (before `omarchy.agents`).
    """
    plugin_dir = os.path.join(home, ".config", "omarchy", "plugins", BAR_PLUGIN_ID)
    os.makedirs(plugin_dir, exist_ok=True)
    if packaged and os.path.isfile(f"{SHARE}/bar-plugin/manifest.json"):
        for fname in ("manifest.json", "Panel.qml"):
            src = f"{SHARE}/bar-plugin/{fname}"
            if os.path.isfile(src):
                _write(os.path.join(plugin_dir, fname), open(src, encoding="utf-8").read())
    elif bar_assets:
        for fname, content in bar_assets.items():
            _write(os.path.join(plugin_dir, fname), content)
    else:
        return {"installed": False, "reason": "no bar_plugin assets available"}

    info: dict = {"installed": True, "id": BAR_PLUGIN_ID, "dir": plugin_dir}

    if shutil.which("omarchy"):
        val = subprocess.run(["omarchy", "plugin", "validate", plugin_dir], capture_output=True, text=True, timeout=15)
        info["validated"] = val.returncode == 0
        if val.returncode != 0:
            info["validate_error"] = (val.stderr or val.stdout).strip()[:300]

    if has_session and shutil.which("omarchy-shell"):
        subprocess.run(["omarchy-shell", "shell", "rescanPlugins"], capture_output=True, text=True, timeout=10)

    shell_json = os.path.join(home, ".config", "omarchy", "shell.json")
    already_in_bar = False
    shell_cfg: dict = {}
    if os.path.isfile(shell_json):
        try:
            shell_cfg = json.load(open(shell_json, encoding="utf-8"))
            already_in_bar = _bar_plugin_present(shell_cfg)
        except Exception:
            shell_cfg = {}

    if already_in_bar:
        info["placed"] = "already_in_bar"
    elif shutil.which("omarchy"):
        # Put right before omarchy.agents when present, else at the start of right.
        right_entries = ((shell_cfg.get("bar") or {}).get("layout") or {}).get("right") or []
        has_agents = any((e.get("id") if isinstance(e, dict) else e) == "omarchy.agents" for e in right_entries)
        put_cmd = (
            ["omarchy", "bar", "put", BAR_PLUGIN_ID, "--before", "omarchy.agents"]
            if has_agents
            else ["omarchy", "bar", "put", BAR_PLUGIN_ID, "--section", "right"]
        )
        put = subprocess.run(put_cmd, capture_output=True, text=True, timeout=15)
        if put.returncode == 0:
            info["placed"] = "omarchy bar put"
        else:
            info["placed"] = "shell.json fallback"
            info["put_error"] = (put.stderr or put.stdout).strip()[:200]
            already_in_bar = False
    if not already_in_bar and info.get("placed") != "omarchy bar put" and os.path.isfile(shell_json):
        try:
            cfg_data = json.load(open(shell_json, encoding="utf-8"))
            bar = cfg_data.setdefault("bar", {})
            layout = bar.setdefault("layout", {})
            right = layout.setdefault("right", [])
            if not _bar_plugin_present(cfg_data):
                idx = next(
                    (i for i, e in enumerate(right) if (e.get("id") if isinstance(e, dict) else e) == "omarchy.agents"),
                    len(right),
                )
                right.insert(idx, {"id": BAR_PLUGIN_ID})
                _write(shell_json, json.dumps(cfg_data, indent=2) + "\n")
                info["placed"] = "shell.json"
        except Exception as e:
            info["place_error"] = str(e)

    if has_session and shutil.which("omarchy-shell"):
        subprocess.run(["omarchy-shell", "shell", "rescanPlugins"], capture_output=True, text=True, timeout=10)
    return info


def setup(
    label: str | None = None,
    assets: dict | None = None,
    bindings: bool = True,
    version: str = VERSION,
    bar_assets: dict | None = None,
) -> dict:
    """
    assets=None  -> packaged install: overlay & bar-plugin files live in /usr/share/omarchy-pilot.
    assets={...} -> user install: write overlay / bar-plugin / unit / hud-cmd under the user's home.
    """
    sess = find_session(os.environ.get("OMARCHY_PILOT_USER") or None)
    become(sess)
    home = sess["home"]
    cfg = os.path.join(home, ".config", "omarchy-pilot-hud")
    state = os.path.join(home, ".local", "state", "omarchy-pilot-hud")
    unit_dir = os.path.join(home, ".config", "systemd", "user")
    user_cmd = os.path.join(home, ".local", "bin", "omarchy-pilot-hud-cmd")
    os.makedirs(os.path.join(state, "frames"), exist_ok=True)
    os.makedirs(os.path.join(state, "agents"), exist_ok=True)
    os.makedirs(cfg, exist_ok=True)

    packaged = assets is None
    if packaged:
        if not os.path.isfile(f"{SHARE}/hud/shell.qml"):
            raise RuntimeError(f"{SHARE}/hud/shell.qml not found: install the omarchy-pilot-node package, or run "
                               "`omarchy-pilot install-hud` from a controller.")
        cmd = "/usr/bin/omarchy-pilot-hud-cmd"
        # Files left by an earlier user-mode install would shadow the package: retire them.
        for stale in (os.path.join(unit_dir, "omarchy-pilot-hud.service"), os.path.join(cfg, "shell.qml"), os.path.join(cfg, "VERSION")):
            if os.path.lexists(stale):
                os.remove(stale)
        if os.path.lexists(user_cmd) and not os.path.islink(user_cmd):
            os.remove(user_cmd)                         # old hotkeys point here; keep them working
            os.symlink(cmd, user_cmd)
    else:
        cmd = user_cmd
        _write(os.path.join(cfg, "shell.qml"), assets["shell.qml"])
        _write(os.path.join(cfg, "VERSION"), version + "\n")
        _write(os.path.join(unit_dir, "omarchy-pilot-hud.service"), assets["omarchy-pilot-hud.service"])
        if os.path.islink(user_cmd):
            os.remove(user_cmd)
        _write(user_cmd, assets["omarchy-pilot-hud-cmd"], 0o755)

    if label:
        _write(os.path.join(cfg, "host_label"), label.strip() + "\n")
    defaults = {
        "state.json": {"headline": f"Omarchy Pilot — {label or socket.gethostname()}", "overlays": [], "frames": [], "credential_alerts": 0},
        "cmd.json": {"action": "none", "ts": "0"},
        "control.json": {"paused": False, "by": "setup", "ts": "0"},
        "agents.json": {"agents": []},
    }
    for name, value in defaults.items():
        fp = os.path.join(state, name)
        if not os.path.exists(fp):
            _write(fp, json.dumps(value) + "\n")

    result: dict = {"ok": True, "user": sess["user"], "mode": "package" if packaged else "user", "version": version, "label": label}
    result["bar_plugin"] = install_bar_plugin(home, packaged, bar_assets, sess["session"])
    sc = ["systemctl", "--user"]
    if sess["session"]:
        subprocess.run(sc + ["import-environment", "WAYLAND_DISPLAY", "HYPRLAND_INSTANCE_SIGNATURE", "XDG_RUNTIME_DIR"], check=False)
    subprocess.run(sc + ["daemon-reload"], check=False)
    subprocess.run(sc + ["enable", "omarchy-pilot-hud.service"], check=False, capture_output=True)
    if sess["session"]:
        subprocess.run(sc + ["restart", "omarchy-pilot-hud.service"], check=False)
        time.sleep(1.0)
        result["hud"] = subprocess.run(sc + ["is-active", "omarchy-pilot-hud.service"], capture_output=True, text=True).stdout.strip()
        if bindings:
            result["bindings"] = install_bindings(home, cmd)
    else:
        result["hud"] = "enabled (starts at the next Hyprland login)"
    return result


def status() -> dict:
    """The same node report a controller gets from `worker.py --probe`."""
    here = os.path.dirname(os.path.abspath(globals().get("__file__", SHARE + "/x")))
    for wp in (os.path.join(here, "worker.py"), f"{SHARE}/worker.py"):
        if os.path.isfile(wp):
            out = subprocess.run([sys.executable, wp, "--probe"], capture_output=True, text=True, timeout=20)
            return json.loads(out.stdout.strip().splitlines()[-1])
    raise RuntimeError("worker.py not found")


def _packaged_matches(assets: dict | None, bar_assets: dict | None, version: str | None = None) -> bool:
    """Return True only when the packaged /usr/share/omarchy-pilot install matches the requested assets/version."""
    expected_ver = (version or VERSION).strip()
    try:
        with open(f"{SHARE}/VERSION", encoding="utf-8") as f:
            if f.read().strip() != expected_ver:
                return False
        pkg_files = {
            f"{SHARE}/hud/shell.qml": (assets or {}).get("shell.qml"),
            "/usr/bin/omarchy-pilot-hud-cmd": (assets or {}).get("omarchy-pilot-hud-cmd"),
            f"{SHARE}/bar-plugin/manifest.json": (bar_assets or {}).get("manifest.json"),
            f"{SHARE}/bar-plugin/Panel.qml": (bar_assets or {}).get("Panel.qml"),
        }
        for path, wanted in pkg_files.items():
            if not os.path.isfile(path):
                return False
            if wanted is not None:
                with open(path, encoding="utf-8") as f:
                    if f.read() != wanted:
                        return False
        return True
    except OSError:
        return False


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "status"
    try:
        if cmd == "setup":
            label = argv[argv.index("--label") + 1] if "--label" in argv else None
            print(json.dumps(setup(label=label, bindings="--no-bindings" not in argv), indent=2))
        elif cmd == "setup-from-stdin":             # controller -> SSH: {"assets": {...}, "bar_assets": {...}, "label": ..., "version": ...}
            payload = json.load(sys.stdin)
            assets = payload.get("assets")
            bar_assets = payload.get("bar_assets")
            ver = payload.get("version", VERSION)
            packaged = _packaged_matches(assets, bar_assets, ver)
            print(json.dumps(setup(label=payload.get("label"), assets=None if packaged else assets,
                                   bindings=payload.get("bindings", True),
                                   version=VERSION if packaged else ver,
                                   bar_assets=None if packaged else bar_assets)))
        elif cmd == "status":
            print(json.dumps(status(), indent=2))
        elif cmd in ("pause", "resume", "paused"):
            sess = find_session(os.environ.get("OMARCHY_PILOT_USER") or None)
            become(sess)
            hud_cmd = shutil.which("omarchy-pilot-hud-cmd") or os.path.join(sess["home"], ".local", "bin", "omarchy-pilot-hud-cmd")
            return subprocess.run([hud_cmd, cmd]).returncode
        else:
            print(__doc__.strip(), file=sys.stderr)
            return 2
    except Exception as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
