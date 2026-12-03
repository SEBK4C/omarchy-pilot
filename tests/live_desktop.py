#!/usr/bin/env python3
"""
Live check on a real Omarchy desktop, with no model calls: a test page whose title records
every click and keystroke is the judge, so "the click landed" and "the text went to the
right window" are read back from the compositor, not assumed.

    uv run python tests/live_desktop.py --host desktop-host

It opens two Chromium app windows of its own and closes them again: `pilot-test`, which it
acts in, and `pilot-home`, which stands in for the person (or other agent) using the desktop:
cursor and keyboard focus are put there first, and must be back there after every burst.
Nothing else on the desktop is clicked, typed into or focused by this test.
"""
from __future__ import annotations

import argparse
import base64
import json
import pathlib
import subprocess
import sys
import threading
import time

from omarchy_pilot.controller import OmarchyPilot, PilotPaused, REPO_ROOT
from omarchy_pilot.hosts import resolve_host

PAGE = """<!doctype html><meta charset=utf-8><title>pilot-test ready</title>
<style>html,body{margin:0;height:100%;background:#111}.g{display:grid;grid-template:1fr 1fr/1fr 1fr;height:100vh}
button,textarea{font:600 34px system-ui;border:6px solid #222;background:#1d2433;color:#e8eefc}</style>
<div class=g><button id=A>A</button><button id=B>B</button><textarea id=T placeholder="type here"></textarea><button id=C>C</button></div>
<script>let clicks=[],enter=0;const T=document.getElementById('T');
function upd(){document.title='pilot-test|clicks:'+clicks.join('')+'|typed:'+T.value.replace(/\\n/g,'')+'|enter:'+enter}
for(const b of document.querySelectorAll('button'))b.onclick=()=>{clicks.push(b.id);upd()};
T.oninput=upd;T.onkeydown=e=>{if(e.key==='Enter'){enter++;setTimeout(upd,0)}};</script>"""

HOME_PAGE = """<!doctype html><meta charset=utf-8><title>pilot-home</title>
<body style="margin:0;background:#101418;color:#7f8ba3;font:600 28px system-ui;display:grid;place-items:center;height:100vh">
the human is working here</body>"""

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = ""):
    results.append((name, bool(ok), detail))
    print(("PASS  " if ok else "FAIL  ") + name + (f"   [{detail}]" if detail else ""), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="local")
    ap.add_argument("--keep", action="store_true", help="leave the test window open")
    args = ap.parse_args()
    target, label = resolve_host(args.host)
    out_dir = REPO_ROOT / "runs" / "v03_live"
    out_dir.mkdir(parents=True, exist_ok=True)

    pilot = OmarchyPilot(host=target, send_vlogs=False, pre_redact_local=False, agent_name="Browser", out_dir=out_dir, run_id="v03-live")
    remote = pilot.remote
    user, home = remote.user, remote.home
    scale = float(remote.monitor.get("scale", 1.0)) or 1.0

    def human(cmd: str) -> str:
        """Something the person at the machine does (never through the pilot)."""
        if target == "local":
            return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout
        uid = subprocess.run(["ssh", "-o", "BatchMode=yes", target, f"id -u {user}"], capture_output=True, text=True).stdout.strip()
        full = f"sudo -u {user} env HOME={home} XDG_RUNTIME_DIR=/run/user/{uid} WAYLAND_DISPLAY=wayland-1 sh -c {json.dumps(cmd)}"
        return subprocess.run(["ssh", "-o", "BatchMode=yes", target, full], capture_output=True, text=True).stdout

    hud_cmd = f"{home}/.local/bin/omarchy-pilot-hud-cmd"
    if "paused" in human(f"{hud_cmd} paused"):
        print("The desktop is paused by its human; not running the live test.")
        return 2

    def clients():
        return remote.call({"op": "info"})

    def test_win(info=None):
        info = info or clients()
        return next((c for c in info["clients"] if "pilot-test" in (c.get("title") or "")), None)

    def title() -> str:
        w = test_win()
        return (w or {}).get("title") or ""

    def quad(w, qx: float, qy: float) -> tuple[int, int]:
        return int(round((w["at"][0] + w["size"][0] * qx) * scale)), int(round((w["at"][1] + w["size"][1] * qy) * scale))

    def cursor(info=None) -> tuple[int, int]:
        x, y = (info or clients())["cursorpos"].split(",")
        return int(x), int(y)

    try:
        page_path = f"{home}/.local/state/omarchy-pilot-hud/pilot-test.html"
        home_path = f"{home}/.local/state/omarchy-pilot-hud/pilot-home.html"
        remote.call({"op": "write_file", "path": page_path, "content": PAGE})
        remote.call({"op": "write_file", "path": home_path, "content": HOME_PAGE})
        chromium = ["chromium", "--disable-extensions", "--user-data-dir=/tmp/omarchy-pilot-livetest", "--no-first-run", "--no-default-browser-check"]
        remote.call({"op": "launch", "cmd": chromium + [f"--app=file://{home_path}"]})
        for _ in range(40):
            time.sleep(0.25)
            if any("pilot-home" in (c.get("title") or "") for c in clients()["clients"]):
                break
        remote.call({"op": "launch", "cmd": chromium + [f"--app=file://{page_path}"]})
        w = None
        for _ in range(40):
            time.sleep(0.25)
            w = test_win()
            if w and w["size"][0] > 200:
                break
        check("test window opened", bool(w), str(w and (w["at"], w["size"])))
        if not w:
            return 1
        time.sleep(1.0)
        w = test_win()

        # The "human" is in the stand-in window: cursor and keyboard focus there.
        other = next((c for c in clients()["clients"] if "pilot-home" in (c.get("title") or "")), None)
        check("stand-in window for the human opened", bool(other))
        if other:
            ox, oy = int((other["at"][0] + other["size"][0] * 0.5) * scale), int((other["at"][1] + other["size"][1] * 0.6) * scale)
            pilot.act([{"do": "move", "x": ox, "y": oy}], window_scope="pilot-home", focus=True, park=False)
            time.sleep(0.2)
        start = clients()
        home_cursor, home_focus = cursor(start), start["active"]
        print(f"human is at cursor={home_cursor} focus={home_focus} (pilot-home), {len(start['clients']) - 2} other windows on the desktop are left alone")

        # 1. parked click
        r = pilot.act([{"do": "click", "x": quad(w, .25, .25)[0], "y": quad(w, .25, .25)[1]}], window_scope="pilot-test")
        time.sleep(0.25)
        after = clients()
        check("click landed on button A", "clicks:A|" in title(), title())
        dx, dy = abs(cursor(after)[0] - home_cursor[0]), abs(cursor(after)[1] - home_cursor[1])
        check("cursor handed back (<=1 px)", dx <= 1 and dy <= 1, f"before={home_cursor} after={cursor(after)}")
        if other:
            check("keyboard focus handed back", after["active"] == home_focus, f"{after['active']} vs {home_focus}")
        t_parked = r["ms"]

        # 2. one burst: click the text box, type, press Return
        tx, ty = quad(w, .25, .75)
        r = pilot.act([{"do": "click", "x": tx, "y": ty, "after_s": 0.12}, {"do": "type", "text": "hello", "after_s": 0.08},
                       {"do": "key", "key": "Return"}], window_scope="pilot-test")
        time.sleep(0.3)
        after = clients()
        check("typed text and Return reached the scoped window", "typed:hello|enter:1" in title(), title())
        if other:
            check("focus back with the human after typing", after["active"] == home_focus)
        check("cursor back after the burst", abs(cursor(after)[0] - home_cursor[0]) <= 1 and abs(cursor(after)[1] - home_cursor[1]) <= 1, str(cursor(after)))

        # 3. keys only: the window must be focused first, then focus returns
        pilot.act([{"do": "type", "text": "x"}], window_scope="pilot-test", focus=True)
        time.sleep(0.3)
        after = clients()
        check("key-only step went to the scoped window", "typed:hellox|" in title(), title())
        if other:
            check("focus back after key-only step", after["active"] == home_focus)

        # 4. unparked (single-agent mode): cursor stays on the target
        bx, by = quad(w, .75, .25)
        r2 = pilot.act([{"do": "click", "x": bx, "y": by}], window_scope="pilot-test", park=False)
        time.sleep(0.25)
        after = clients()
        check("park=False leaves the cursor on the target", abs(cursor(after)[0] - bx / scale) <= 2 and abs(cursor(after)[1] - by / scale) <= 2 and "clicks:AB|" in title(), f"{cursor(after)} {title()}")
        print(f"burst timings: parked click {t_parked} ms, plain click {r2['ms']} ms")
        if other:
            pilot.act([{"do": "move", "x": ox, "y": oy}], window_scope="pilot-home", focus=True, park=False)

        # 5. agent pills
        second = OmarchyPilot(host=target, send_vlogs=False, pre_redact_local=False, agent_name="Blender", out_dir=out_dir, run_id="v03-live-b")
        pilot.set_agent(scope="pilot-test")
        second.set_agent(scope="blender")
        agents = remote.call({"op": "agent", "id": pilot.agent_id, "name": pilot.agent_name, "color": pilot.agent_color, "scope": "pilot-test"})["agents"]
        check("two agents registered on the HUD", sorted(a["name"] for a in agents) == ["Blender", "Browser"], str([(a["name"], a["scope"], a["color"]) for a in agents]))
        time.sleep(0.6)
        mon = remote.monitor
        hud_region = [max(0, mon["logical_width"] - 640), 0, min(640, mon["logical_width"]), 64]
        img, _ = remote.screenshot(region=hud_region)
        img.save(out_dir / "hud_two_agents.png")

        # 5b. an open top-bar dropdown panel must not end up in (and hide part of) a capture
        human(f"{hud_cmd} toggle")
        time.sleep(0.8)
        region = [w["at"][0], w["at"][1], w["size"][0], w["size"][1]]
        shot = remote.call({"op": "screenshot", "region": region})
        check("open audit panel folds itself before a capture it would cover", shot.get("hud_collapsed") is True, f"capture took {shot['ms']} ms")
        shot2 = remote.call({"op": "screenshot", "region": region})
        check("with the panel folded a capture is not delayed", shot2.get("hud_collapsed") is False, f"{shot2['ms']} ms")

        # 6. pause: the human's switch
        t0 = time.perf_counter()
        human(f"{hud_cmd} pause")
        check("worker sees the pause", pilot.is_paused(), f"{(time.perf_counter() - t0) * 1000:.0f} ms after the command")
        cx, cy = quad(w, .75, .75)
        refused_click = refused_shot = False
        try:
            pilot.act([{"do": "click", "x": cx, "y": cy}], window_scope="pilot-test")
        except PilotPaused:
            refused_click = True
        try:
            remote.screenshot()
        except PilotPaused:
            refused_shot = True
        time.sleep(0.3)
        t_paused = title()          # window titles are still readable while paused; pixels are not
        check("paused: click refused and nothing was clicked", refused_click and "clicks:AB|" in t_paused, f"refused={refused_click} {t_paused}")
        check("paused: screenshot refused too", refused_shot)
        try:
            remote.call({"op": "control", "paused": False})
            check("a controller cannot resume", False)
        except RuntimeError as e:
            check("a controller cannot resume", "only possible on the machine" in str(e))
        time.sleep(0.5)
        shot = human(f"grim -g '{hud_region[0]},{hud_region[1]} {hud_region[2]}x{hud_region[3]}' - | base64 -w0")
        if shot.strip():
            (out_dir / "hud_paused.png").write_bytes(base64.b64decode(shot.strip()))

        # the human resumes 1.5 s later; a waiting run picks up by itself
        threading.Timer(1.5, lambda: human(f"{hud_cmd} resume")).start()
        waited = pilot.wait_until_resumed(15)
        check("run waited for the human and resumed", 1.0 <= waited <= 6.0, f"waited {waited:.1f} s")
        pilot.act([{"do": "click", "x": cx, "y": cy}], window_scope="pilot-test")
        time.sleep(0.3)
        check("after resume the click goes through", "clicks:ABC|" in title(), title())

        # 6b. a whole sprint (capture -> locate -> click, per step) with the human pausing in the middle.
        # The model is replaced by a stub that "finds" the quadrant named in the target, so the only
        # thing under test is the pause handling: wait, look again, carry on. No model calls.
        from omarchy_pilot.decisions import BoxResult
        from omarchy_pilot.security import CredentialAudit
        centers = {"A": (.25, .25), "B": (.75, .25), "C": (.75, .75)}

        def fake_box(img, target, cutoff=0.5):
            qx, qy = centers[target[-1]]
            return BoxResult(True, qx - .05, qy - .05, qx + .05, qy + .05, 0.99, "stub", 1.0, 0.0, {})

        pilot.backend.locate_box = fake_box
        pilot.guard.inspect_and_redact = lambda img, clients=None: (img, CredentialAudit(False, False, 0.0, 1.0, "stub"))
        pilot.local_redactor.enabled = True
        pilot.pause_wait_s = 15
        marks = {}

        def takeover():
            time.sleep(0.9)
            human(f"{hud_cmd} pause"); marks["p"] = time.perf_counter()
            time.sleep(2.5)
            human(f"{hud_cmd} resume"); marks["r"] = time.perf_counter()

        base = title()
        t0 = time.perf_counter()
        th = threading.Thread(target=takeover)
        th.start()
        sprint = pilot.autonomous_run(
            [{"id": f"s{i}", "target": f"button {b}", "wait_s": 0.5} for i, b in enumerate("ABCAB")],
            window_scope="pilot-test", scroll_if_missing=False,
        )
        th.join()
        took = time.perf_counter() - t0
        time.sleep(0.3)
        held = marks["r"] - marks["p"]
        waited = sum(s.get("extra", {}).get("paused_s", 0) for s in sprint["steps"])
        check("sprint survives a mid-run pause and finishes all 5 steps", sprint["ok"] and sprint["completed_steps"] == 5 and "clicks:ABCABCAB|" in title(),
              f"{base.split('|')[1]} -> {title().split('|')[1]}, human held {held:.1f} s, run waited {waited:.1f} s, total {took:.1f} s")
        modes = [s["extra"]["pre_redact"]["ocr_mode"] for s in sprint["steps"]]
        check("secret gate used the frame cache during the sprint", modes[0] == "full" and all(m in ("incremental", "cached") for m in modes[1:]),
              f"{modes} {[s['extra']['pre_redact']['latency_ms'] for s in sprint['steps']]} ms")

        pilot.pause_wait_s = 2          # the human keeps control: the run yields instead of clicking
        human(f"{hud_cmd} pause")
        held_sprint = pilot.autonomous_run([{"id": "h1", "target": "button C"}], window_scope="pilot-test")
        check("a held pause ends the run with paused:true and no click", held_sprint["paused"] and not held_sprint["ok"] and held_sprint["completed_steps"] == 0 and "clicks:ABCABCAB|" in title(),
              (held_sprint["abort_reason"] or "")[:70])
        human(f"{hud_cmd} resume")
        time.sleep(0.4)

        second.close()
        time.sleep(0.2)
        agents = remote.call({"op": "agent", "id": pilot.agent_id, "name": pilot.agent_name, "color": pilot.agent_color, "scope": "pilot-test"})["agents"]
        check("a disconnected agent's pill is removed", [a["name"] for a in agents] == ["Browser"], str([a["name"] for a in agents]))

        # 7. how fast is the compositor round trip now
        ts = []
        for _ in range(5):
            a = time.perf_counter()
            clients()
            ts.append((time.perf_counter() - a) * 1000)
        print(f"info round trip: median {sorted(ts)[2]:.1f} ms")
    finally:
        try:
            human(f"{hud_cmd} resume")
            if not args.keep:
                remote.call({"op": "close_clients", "match": "pilot-test"})
                remote.call({"op": "close_clients", "match": "pilot-home"})
        finally:
            pilot.close()

    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} live checks passed on {label}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
