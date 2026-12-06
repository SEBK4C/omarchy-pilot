"""
Tests for the background virtual monitor (`omarchy_pilot.virtual_output`).

Three layers:

  * Unit tests against `FakeHypr`, a small in-memory Hyprland that answers the exact `hyprctl`,
    `grim` and probe commands the manager sends, in both the Lua (Hyprland 0.56 / Omarchy 4)
    and classic flavours. No display is touched. These prove the manager's logic and its safety
    refusals; they do not prove that a real Hyprland accepts the commands.
  * A live read-only probe of this machine's Hyprland, PipeWire, portal and libei. The runner is
    wrapped so the test fails if anything other than a read is sent.
  * An opt-in live read-only probe of a remote desktop over ssh
    (`OMARCHY_PILOT_LIVE_SSH_HOST=omarchy` for waffle). Off by default: each command is a login.

Nothing here creates or removes a real monitor.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket

import pytest

from omarchy_pilot import virtual_output as vo
from omarchy_pilot.virtual_output import (
    VIRTUAL_OUTPUT_TOOLS,
    CommandResult,
    MonitorSpec,
    StageLockedError,
    StagePausedError,
    StageUnavailableError,
    VirtualOutputError,
    VirtualOutputManager,
    VirtualStageHandle,
    handle_tool_call,
    parse_pipewire_probe,
)

FAKE_PNG = vo.PNG_MAGIC + b"\x00\x00\x00\rIHDR-fake-frame"
STAGE = "HEADLESS-PILOT"

# `hyprctl monitors -j` on a local dev workstation VM, 2026-12-06, locked with the display off.
CHOCOLATE_MONITOR = {
    "id": 0, "name": "Virtual-1", "description": "", "width": 1920, "height": 1200, "refreshRate": 59.95,
    "x": 0, "y": 0, "activeWorkspace": {"id": 4, "name": "4"}, "specialWorkspace": {"id": 0, "name": ""},
    "reserved": [0, 30, 0, 0], "scale": 1, "transform": 0, "focused": True, "dpmsStatus": False,
    "solitaryBlockedBy": ["LOCK", "WINDOWED", "CANDIDATE"], "disabled": False, "mirrorOf": "none",
}
# `hyprctl monitors -j` on waffle (ssh target `omarchy`), same day: the user's desktop IS a headless output.
WAFFLE_MONITOR = {
    "id": 1, "name": "HEADLESS-1", "description": "", "width": 1920, "height": 1200, "refreshRate": 60.0,
    "x": 0, "y": 0, "activeWorkspace": {"id": 4, "name": "4"}, "reserved": [0, 30, 0, 0], "scale": 1,
    "transform": 0, "focused": True, "dpmsStatus": False,
    "solitaryBlockedBy": ["LOCK", "WINDOWED", "CANDIDATE"], "disabled": False,
}

# Probe output as measured on chocolate (interfaces shortened).
CHOCOLATE_PROBE = """pw_cli=1
grim=1
pipewire_running=1
wireplumber_running=1
pipewire_version=1.6.9
portal_running=1
xdph_bin=/usr/lib/xdg-desktop-portal-hyprland
xdph_running=1
portal_interfaces=org.freedesktop.portal.InputCapture org.freedesktop.portal.ScreenCast org.freedesktop.portal.Screenshot
xdph_impl_interfaces=org.freedesktop.impl.portal.Screenshot;org.freedesktop.impl.portal.ScreenCast;org.freedesktop.impl.portal.GlobalShortcuts;org.freedesktop.impl.portal.InputCapture;
libei_lib=/usr/lib/libei.so.1
libeis_lib=/usr/lib/libeis.so.1
libei_version=1.6.0
hyprland_version=0.56.2
"""


def mon(id, name, w=1920, h=1200, x=0, y=0, ws=1, focused=False, dpms=True, **extra):
    return {"id": id, "name": name, "width": w, "height": h, "refreshRate": 60.0, "x": x, "y": y,
            "activeWorkspace": {"id": ws, "name": str(ws)}, "scale": 1, "transform": 0, "focused": focused,
            "dpmsStatus": dpms, "solitaryBlockedBy": ["WINDOWED", "CANDIDATE"], "disabled": False, **extra}


def win(address, cls="chromium", ws=1, monitor=0, focus=1):
    return {"address": address, "class": cls, "title": cls, "workspace": {"id": ws, "name": str(ws)},
            "monitor": monitor, "focusHistoryID": focus}


class FakeHypr:
    """An in-memory Hyprland behind the manager's command runner. Records every command."""

    def __init__(self, monitors, clients=(), *, flavour="lua", locked=False, has_locked_cmd=True,
                 omarchy_blocks=False, steal_focus_on_create=False, steal_focus_on_move=False,
                 create_reply="ok", create_appears=True, ignore_mode=False, move_lands=True,
                 close_works=True, paused=False, grim_rc=0, grim_out=FAKE_PNG, probe_text=CHOCOLATE_PROBE):
        self.monitors = [dict(m) for m in monitors]
        self.clients = [dict(c) for c in clients]
        self.flavour, self.locked, self.has_locked_cmd = flavour, locked, has_locked_cmd
        self.omarchy_blocks = omarchy_blocks
        self.steal_focus_on_create, self.steal_focus_on_move = steal_focus_on_create, steal_focus_on_move
        self.create_reply, self.create_appears, self.ignore_mode = create_reply, create_appears, ignore_mode
        self.move_lands, self.close_works = move_lands, close_works
        self.paused, self.grim_rc, self.grim_out, self.probe_text = paused, grim_rc, grim_out, probe_text
        self.monitor_rules: dict[str, tuple[int, int, int, int]] = {}
        self.workspace_rules: list[dict] = []
        self.calls: list[list[str]] = []
        self.migrated: list[str] = []  # windows Hyprland moved off a removed monitor

    # -- helpers -----------------------------------------------------------
    def __call__(self, argv, timeout=5.0):
        argv = [str(a) for a in argv]
        self.calls.append(argv)
        out = self._handle(argv)
        if isinstance(out, CommandResult):
            return out
        return CommandResult(0, out if isinstance(out, bytes) else str(out).encode())

    def mutations(self):
        return [c for c in self.calls if c[0] == "hyprctl" and c[1] != "-j"]

    def verbs(self):
        return [" ".join(c[1:3]) for c in self.mutations()]

    def monitor(self, name):
        return next((m for m in self.monitors if m["name"] == name), None)

    def client(self, address):
        return next((c for c in self.clients if c["address"] == address), None)

    def _focus_monitor(self, name):
        for m in self.monitors:
            m["focused"] = m["name"] == name

    def _focus_window(self, address):
        for c in self.clients:
            c["focusHistoryID"] = 0 if c["address"] == address else max(1, c["focusHistoryID"])
        c = self.client(address)
        if c:
            self._focus_monitor(next(m["name"] for m in self.monitors if m["id"] == c["monitor"]))

    def _monitor_of_workspace(self, ws):
        for m in self.monitors:
            if m["activeWorkspace"]["id"] == ws:
                return m
        for c in self.clients:
            if c["workspace"]["id"] == ws:
                return next(m for m in self.monitors if m["id"] == c["monitor"])
        for r in self.workspace_rules:
            if r["workspaceString"] == str(ws) and self.monitor(r["monitor"]):
                return self.monitor(r["monitor"])
        return next(m for m in self.monitors if m["focused"])

    def _apply_monitor_rule(self, name, w, h, x, y):
        self.monitor_rules[name] = (w, h, x, y)
        m = self.monitor(name)
        if m and not self.ignore_mode:
            m.update(width=w, height=h, x=x, y=y)

    # -- protocol ----------------------------------------------------------
    def _handle(self, argv):
        if argv[:2] == ["sh", "-c"]:
            if argv[2] == vo._PROBE_SCRIPT:
                return self.probe_text
            assert argv[2] == vo._CAPTURE_SCRIPT, argv
            if self.paused:
                return CommandResult(vo.EXIT_PAUSED)
            return CommandResult(self.grim_rc, self.grim_out if self.grim_rc == 0 else b"", b"grim: failed")
        assert argv[0] == "hyprctl", argv
        rest = argv[1:]
        if rest[0] == "-j":
            return self._read(rest[1:])
        if rest[0] == "eval":
            return self._rule_lua(rest[1]) if self.flavour == "lua" else "unknown request"
        if rest[0] == "keyword":
            return self._rule_classic(rest[1], rest[2]) if self.flavour == "legacy" else "error: keyword needs a classic config"
        if rest[0] == "output":
            return self._output(rest[1:])
        if rest[0] == "dispatch":
            is_lua = rest[1].startswith("hl.dsp.")
            if is_lua != (self.flavour == "lua"):
                return "Invalid dispatcher" if is_lua else '[string "dispatch"]:1: syntax error near <eof>'
            return self._dispatch(rest[1])
        raise AssertionError(f"FakeHypr got an unexpected command: {argv}")

    def _read(self, args):
        if args == ["monitors", "all"]:
            out = []
            for m in self.monitors:
                m = dict(m)
                if self.locked and "LOCK" not in m["solitaryBlockedBy"]:
                    m["solitaryBlockedBy"] = ["LOCK"] + list(m["solitaryBlockedBy"])
                out.append(m)
            return json.dumps(out)
        if args == ["clients"]:
            return json.dumps(self.clients)
        if args == ["workspacerules"]:
            return json.dumps(self.workspace_rules)
        if args == ["locked"]:
            return json.dumps({"locked": self.locked}) if self.has_locked_cmd else "unknown request"
        raise AssertionError(f"unexpected read: {args}")

    def _rule_lua(self, code):
        m = re.fullmatch(r'hl\.monitor\(\{ output = "([^"]+)", mode = "(\d+)x(\d+)@(\d+)", position = "(-?\d+)x(-?\d+)", scale = 1 \}\)', code)
        if m:
            self._apply_monitor_rule(m[1], int(m[2]), int(m[3]), int(m[5]), int(m[6]))
            return "ok"
        m = re.fullmatch(r'hl\.workspace_rule\(\{ workspace = "(\d+)", monitor = "([^"]+)", default = true \}\)', code)
        assert m, code
        self.workspace_rules.append({"workspaceString": m[1], "monitor": m[2], "default": True})
        return "ok"

    def _rule_classic(self, key, value):
        if key == "monitor":
            name, mode, pos, _scale = value.split(",")
            w, h = mode.split("@")[0].split("x")
            x, y = pos.split("x")
            self._apply_monitor_rule(name, int(w), int(h), int(x), int(y))
        else:
            ws, monitor, _default = value.split(",")
            self.workspace_rules.append({"workspaceString": ws, "monitor": monitor.split(":")[1], "default": True})
        return "ok"

    def _output(self, args):
        if args[:2] == ["create", "headless"]:
            name = args[2]
            if self.create_reply != "ok" or not self.create_appears:
                return self.create_reply
            w, h, x, y = self.monitor_rules.get(name, (1920, 1080, 9999, 0))
            if self.ignore_mode:
                w, h = 1920, 1080
            taken = {m["activeWorkspace"]["id"] for m in self.monitors} | {c["workspace"]["id"] for c in self.clients}
            rule = next((int(r["workspaceString"]) for r in self.workspace_rules if r["monitor"] == name), None)
            ws = 11 if self.omarchy_blocks else rule or next(i for i in range(1, 99) if i not in taken)
            new_id = max(m["id"] for m in self.monitors) + 1
            self.monitors.append(mon(new_id, name, w, h, x, y, ws))
            if self.steal_focus_on_create:
                self._focus_monitor(name)
            return "ok"
        assert args[0] == "remove", args
        gone = self.monitor(args[1])
        if gone is None:
            return "no such output"
        self.monitors.remove(gone)
        home = self.monitors[0]
        for c in self.clients:
            if c["monitor"] == gone["id"]:
                c["monitor"], c["workspace"] = home["id"], dict(home["activeWorkspace"])
                self.migrated.append(c["address"])
        if gone["focused"]:
            self._focus_monitor(home["name"])
        return "ok"

    def _dispatch(self, d):
        move = (re.fullmatch(r'hl\.dsp\.window\.move\(\{ workspace = "(\d+)", follow = false, window = "address:(0x[0-9a-f]+)" \}\)', d)
                or re.fullmatch(r"movetoworkspacesilent (\d+),address:(0x[0-9a-f]+)", d))
        if move:
            c = self.client(move[2])
            if c is None:
                return "Window not found"
            if self.move_lands:
                target = self._monitor_of_workspace(int(move[1]))
                c["workspace"], c["monitor"] = {"id": int(move[1]), "name": move[1]}, target["id"]
                if self.steal_focus_on_move:
                    self._focus_monitor(target["name"])
            return "ok"
        wsmove = (re.fullmatch(r'hl\.dsp\.workspace\.move\(\{ workspace = "(\d+)", monitor = "([^"]+)" \}\)', d)
                  or re.fullmatch(r"moveworkspacetomonitor (\d+) (\S+)", d))
        if wsmove:
            return "ok" if any(c["workspace"]["id"] == int(wsmove[1]) for c in self.clients) else "Bad workspace"
        focus = (re.fullmatch(r'hl\.dsp\.focus\(\{ (monitor|window) = "(?:address:)?([^"]+)" \}\)', d)
                 or re.fullmatch(r"focus(monitor|window) (?:address:)?(\S+)", d))
        if focus:
            (self._focus_window if focus[1] == "window" else self._focus_monitor)(focus[2])
            return "ok"
        close = (re.fullmatch(r'hl\.dsp\.window\.close\(\{ window = "address:(0x[0-9a-f]+)" \}\)', d)
                 or re.fullmatch(r"closewindow address:(0x[0-9a-f]+)", d))
        assert close, d
        if self.close_works:
            self.clients = [c for c in self.clients if c["address"] != close[1]]
        return "ok"


def manager(fake):
    return VirtualOutputManager(fake, sleep=lambda _s: None, settle_timeout_s=0.2, poll_interval_s=0.05)


def desk(**kw):
    """An unlocked chocolate-like desktop: one user display with a focused browser and an editor."""
    return FakeHypr(
        [mon(0, "Virtual-1", ws=4, focused=True)],
        [win("0xaaa1", "chromium", ws=4, focus=0), win("0xaaa2", "com.t3tools.T3Code", ws=1)],
        **kw,
    )


def user_snapshot(fake):
    """Everything that belongs to the user: their displays, and where their windows are."""
    return (
        [(m["name"], m["width"], m["height"], m["x"], m["y"], m["activeWorkspace"]["id"], m["focused"])
         for m in fake.monitors if not m["name"].startswith(STAGE)],
        [(c["address"], c["workspace"]["id"], c["monitor"], c["focusHistoryID"])
         for c in fake.clients if c["address"].startswith("0xaaa")],
    )


# ---------------------------------------------------------------------------
# Monitor parsing
# ---------------------------------------------------------------------------
def test_parse_chocolate_monitor_as_locked_user_display():
    m = MonitorSpec.from_hyprctl(CHOCOLATE_MONITOR)
    assert (m.name, m.width, m.height, m.id) == ("Virtual-1", 1920, 1200, 0)
    assert m.refresh == pytest.approx(59.95)
    assert m.active_workspace_id == 4 and m.focused
    assert m.locked and not m.dpms_on
    assert m.is_user_display and not m.is_headless and not m.is_pilot_stage
    assert m.rect == (0, 0, 1920, 1200)


def test_waffle_headless_1_is_a_user_display_not_a_pilot_stage():
    m = MonitorSpec.from_hyprctl(WAFFLE_MONITOR)
    assert m.is_headless and not m.is_pilot_stage
    assert m.is_user_display, "waffle's desktop lives on HEADLESS-1; headless must not mean 'ours'"
    assert MonitorSpec.from_hyprctl(mon(3, "HEADLESS-PILOT-2")).is_pilot_stage


def test_parse_tolerates_sparse_and_scaled_or_rotated_monitors():
    sparse = MonitorSpec.from_hyprctl({"name": "DP-1"})
    assert (sparse.width, sparse.height, sparse.id, sparse.active_workspace_id) == (0, 0, -1, None)
    assert sparse.dpms_on and not sparse.locked and not sparse.disabled
    hidpi = MonitorSpec.from_hyprctl(mon(1, "eDP-1", 2880, 1800, scale=2))
    assert hidpi.logical_size == (1440, 900)
    rotated = MonitorSpec.from_hyprctl(mon(2, "DP-2", 2560, 1440, x=1440, transform=1))
    assert rotated.rect == (1440, 0, 1440, 2560)


def test_list_monitors_asks_for_all_outputs_and_skips_junk():
    fake = FakeHypr([mon(0, "Virtual-1"), {"id": 9}, mon(1, "DP-3", disabled=True)])
    names = [m.name for m in manager(fake).list_monitors()]
    assert names == ["Virtual-1", "DP-3"]
    assert fake.calls == [["hyprctl", "-j", "monitors", "all"]]


@pytest.mark.parametrize("result", [CommandResult(0, b"not json"), CommandResult(1, b"", b"no socket"),
                                    CommandResult(0, b'{"a": 1}')])
def test_list_monitors_raises_a_clear_error_on_bad_output(result):
    with pytest.raises(VirtualOutputError):
        VirtualOutputManager(lambda argv, timeout: result).list_monitors()


# ---------------------------------------------------------------------------
# ensure_virtual_output
# ---------------------------------------------------------------------------
def test_ensure_creates_named_headless_output_with_rules_set_first():
    fake = desk()
    before = user_snapshot(fake)
    h = manager(fake).ensure_virtual_output()
    assert (h.name, h.width, h.height, h.workspace, h.requested_workspace) == (STAGE, 1920, 1200, 90, 90)
    assert h.created and not h.adopted and h.workspace_pinned and h.focus_preserved
    assert h.warnings == []
    verbs = fake.verbs()
    assert verbs.count("output create") == 1
    assert ["hyprctl", "output", "create", "headless", STAGE] in fake.calls
    # The workspace and mode rules are in place before the output exists, so it comes up right.
    assert verbs.index("eval hl.workspace_rule({ workspace = \"90\", monitor = \"HEADLESS-PILOT\", default = true })") \
        < verbs.index("output create")
    assert next(i for i, v in enumerate(verbs) if v.startswith("eval hl.monitor(")) < verbs.index("output create")
    assert user_snapshot(fake) == before


def test_ensure_is_idempotent_and_never_creates_twice():
    fake = desk()
    m = manager(fake)
    first = m.ensure_virtual_output()
    count = len(fake.mutations())
    for _ in range(3):
        again = m.ensure_virtual_output()
        assert (again.name, again.monitor_id, again.width, again.height, again.workspace) == \
            (first.name, first.monitor_id, first.width, first.height, first.workspace)
        assert again.adopted and not again.created
    assert len(fake.mutations()) == count, "a matching stage must be adopted without a single command"
    assert sum(mm["name"] == STAGE for mm in fake.monitors) == 1


def test_ensure_adopts_a_stage_made_by_another_process():
    fake = desk()
    fake.monitors.append(mon(1, STAGE, x=6016, ws=90))
    fake.workspace_rules.append({"workspaceString": "90", "monitor": STAGE, "default": True})
    h = manager(fake).ensure_virtual_output()
    assert h.adopted and h.workspace_pinned and h.workspace == 90
    assert fake.mutations() == []


def test_ensure_uses_classic_keywords_and_dispatchers_on_a_classic_config():
    fake = desk(flavour="legacy")
    h = manager(fake).ensure_virtual_output(width=1280, height=800, workspace=77)
    assert (h.width, h.height, h.workspace, h.workspace_pinned) == (1280, 800, 77, True)
    assert ["hyprctl", "keyword", "workspace", "77,monitor:HEADLESS-PILOT,default:true"] in fake.calls
    assert any(c[:3] == ["hyprctl", "keyword", "monitor"] and c[3].startswith("HEADLESS-PILOT,1280x800@60,")
               for c in fake.calls)


def test_ensure_places_the_stage_where_the_mouse_cannot_reach_it():
    fake = FakeHypr([mon(0, "eDP-1", 2880, 1800, scale=2, focused=True), mon(1, "DP-1", 2560, 1440, x=1440)])
    h = manager(fake).ensure_virtual_output()
    sx, sy, sw, sh = MonitorSpec.from_hyprctl(fake.monitor(STAGE)).rect
    assert (h.x, h.y) == (sx, sy)
    for m in fake.monitors[:2]:
        x, y, w, hh = MonitorSpec.from_hyprctl(m).rect
        # Not overlapping and not touching: a gap on the x axis in both directions.
        assert sx > x + w and sx - (x + w) >= vo.DETACH_GAP_PX


def test_ensure_remodes_a_pilot_stage_of_the_wrong_size_without_recreating_it():
    fake = desk()
    fake.monitors.append(mon(1, STAGE, 1280, 720, x=6016, ws=90))
    h = manager(fake).ensure_virtual_output(width=1920, height=1200)
    assert (h.width, h.height, h.x) == (1920, 1200, 6016)
    assert "output create" not in fake.verbs()


def test_ensure_never_reconfigures_a_user_headless_display():
    fake = FakeHypr([dict(WAFFLE_MONITOR, solitaryBlockedBy=[], dpmsStatus=True)])
    m = manager(fake)
    adopted = m.ensure_virtual_output(name="HEADLESS-1")  # same size: adopt, read-only
    assert adopted.adopted and not adopted.is_pilot_stage and not adopted.workspace_pinned
    with pytest.raises(ValueError, match="refusing to reconfigure a user display"):
        m.ensure_virtual_output(name="HEADLESS-1", width=1280, height=720)
    assert fake.mutations() == []


@pytest.mark.parametrize("name", ["Virtual-1", "DP-1", "HDMI-A-1", "eDP-1", "HEADLESS-7", 'HEADLESS-PILOT"; x',
                                  "HEADLESS-PILOT A", "", "../HEADLESS-PILOT"])
def test_ensure_refuses_names_outside_the_pilot_namespace(name):
    fake = desk()
    with pytest.raises(ValueError):
        manager(fake).ensure_virtual_output(name=name)
    assert fake.mutations() == []


@pytest.mark.parametrize("kw", [{"width": 0}, {"height": 99999}, {"refresh": 0}, {"workspace": -1},
                                {"width": "1920"}, {"workspace": True}])
def test_ensure_refuses_bad_sizes_before_talking_to_hyprland(kw):
    fake = desk()
    with pytest.raises(ValueError):
        manager(fake).ensure_virtual_output(**kw)
    assert fake.calls == []


def test_ensure_refuses_to_create_while_the_session_is_locked():
    fake = desk(locked=True)
    with pytest.raises(StageLockedError):
        manager(fake).ensure_virtual_output()
    assert fake.mutations() == []


def test_ensure_refuses_when_only_hyprctl_locked_reports_the_lock():
    fake = desk()
    fake.locked = True
    fake._read = lambda args, real=fake._read: (json.dumps([m for m in fake.monitors]) if args == ["monitors", "all"]
                                               else real(args))
    with pytest.raises(StageLockedError):
        manager(fake).ensure_virtual_output()
    assert fake.mutations() == []


def test_ensure_puts_focus_back_when_the_new_monitor_takes_it():
    fake = desk(steal_focus_on_create=True)
    h = manager(fake).ensure_virtual_output()
    assert not h.focus_preserved
    assert any("focus was put back" in w for w in h.warnings)
    assert fake.monitor("Virtual-1")["focused"] and not fake.monitor(STAGE)["focused"]
    assert fake.client("0xaaa1")["focusHistoryID"] == 0


def test_ensure_reports_the_workspace_the_stage_really_shows():
    """Omarchy hands every monitor its own block of ten workspaces: the stage shows 11, not 90."""
    fake = desk(omarchy_blocks=True)
    h = manager(fake).ensure_virtual_output()
    assert (h.workspace, h.requested_workspace) == (11, 90)
    assert any("workspace 90" in w and "11" in w for w in h.warnings)


def test_ensure_reports_a_mode_hyprland_did_not_apply():
    fake = desk(ignore_mode=True)
    h = manager(fake).ensure_virtual_output()
    assert (h.width, h.height) == (1920, 1080)
    assert any("1920x1200" in w and "1920x1080" in w for w in h.warnings)


@pytest.mark.parametrize("kw", [{"create_reply": "backend not available"}, {"create_appears": False}])
def test_ensure_raises_when_hyprland_does_not_create_the_output(kw):
    fake = desk(**kw)
    with pytest.raises(VirtualOutputError):
        manager(fake).ensure_virtual_output()
    assert fake.monitor(STAGE) is None


# ---------------------------------------------------------------------------
# pin_window_to_stage
# ---------------------------------------------------------------------------
def staged(**kw):
    fake = desk(**kw)
    fake.clients.append(win("0xbbb1", "chromium-agent", ws=4, focus=2))
    m = manager(fake)
    return fake, m, m.ensure_virtual_output()


def test_pin_moves_the_window_silently_with_the_lua_dispatcher():
    fake, m, h = staged()
    before = user_snapshot(fake)
    m.pin_window_to_stage("0xBBB1", h)
    assert ["hyprctl", "dispatch",
            'hl.dsp.window.move({ workspace = "90", follow = false, window = "address:0xbbb1" })'] in fake.calls
    c = fake.client("0xbbb1")
    assert (c["monitor"], c["workspace"]["id"]) == (fake.monitor(STAGE)["id"], 90)
    assert h.agent_windows == ["0xbbb1"] and h.focus_preserved and h.warnings == []
    assert fake.monitor("Virtual-1")["focused"]
    assert user_snapshot(fake) == before, "the user's windows, workspace and focus must not move"


def test_pin_uses_movetoworkspacesilent_on_a_classic_config():
    fake, m, h = staged(flavour="legacy")
    m.pin_window_to_stage("0xbbb1", h)
    dispatched = [c[2] for c in fake.calls if c[:2] == ["hyprctl", "dispatch"]]
    assert "movetoworkspacesilent 90,address:0xbbb1" in dispatched
    assert fake.client("0xbbb1")["monitor"] == fake.monitor(STAGE)["id"]


def test_pin_never_uses_a_focus_following_dispatcher():
    for flavour in ("lua", "legacy"):
        fake, m, h = staged(flavour=flavour)
        m.pin_window_to_stage("0xbbb1", h)
        for c in fake.calls:
            if c[:2] == ["hyprctl", "dispatch"]:
                assert not re.match(r"(movetoworkspace |focuswindow|focusmonitor|workspace )", c[2]), c
                assert "follow = true" not in c[2] and "hl.dsp.focus" not in c[2]


def test_pin_targets_the_workspace_the_stage_shows_now():
    fake, m, h = staged(omarchy_blocks=True)
    m.pin_window_to_stage("0xbbb1", h)
    assert fake.client("0xbbb1")["workspace"]["id"] == 11 and h.workspace == 11
    assert not any("workspace = \"90\", follow" in c[-1] for c in fake.calls)


def test_pin_is_idempotent():
    fake, m, h = staged()
    m.pin_window_to_stage("0xbbb1", h)
    count = len(fake.mutations())
    m.pin_window_to_stage("bbb1", h)  # also accepts an address without 0x
    assert len(fake.mutations()) == count and h.agent_windows == ["0xbbb1"]


def test_pin_puts_focus_back_if_the_move_dragged_it_to_the_stage():
    fake, m, h = staged(steal_focus_on_move=True)
    m.pin_window_to_stage("0xbbb1", h)
    assert not h.focus_preserved and any("focus was put back" in w for w in h.warnings)
    assert fake.monitor("Virtual-1")["focused"] and fake.client("0xaaa1")["focusHistoryID"] == 0


def test_pin_raises_when_the_window_did_not_land_on_the_stage():
    fake, m, h = staged(move_lands=False)
    with pytest.raises(VirtualOutputError, match="did not land"):
        m.pin_window_to_stage("0xbbb1", h)
    assert h.agent_windows == []


@pytest.mark.parametrize("address", ["", "zzz", "0x", "0xbbb1; reload", "address:0xbbb1", "0x" + "f" * 17])
def test_pin_refuses_malformed_addresses(address):
    fake, m, h = staged()
    count = len(fake.calls)
    with pytest.raises(ValueError):
        m.pin_window_to_stage(address, h)
    assert len(fake.calls) == count


def test_pin_refuses_unknown_windows_user_displays_and_a_locked_session():
    fake, m, h = staged()
    with pytest.raises(ValueError, match="no window"):
        m.pin_window_to_stage("0xdead", h)
    physical = VirtualStageHandle("Virtual-1", 1920, 1200, 60.0, 4, 4, 0)
    with pytest.raises(ValueError, match="user display"):
        m.pin_window_to_stage("0xbbb1", physical)
    count = len(fake.mutations())
    fake.locked = True
    with pytest.raises(StageLockedError):
        m.pin_window_to_stage("0xbbb1", h)
    assert len(fake.mutations()) == count and fake.client("0xbbb1")["monitor"] == 0


# ---------------------------------------------------------------------------
# capture_monitor
# ---------------------------------------------------------------------------
def test_capture_is_scoped_to_one_output_with_grim_o():
    fake, m, h = staged()
    assert m.capture_monitor(h.name) == FAKE_PNG
    grim = [c for c in fake.calls if c[:2] == ["sh", "-c"]]
    assert len(grim) == 1 and grim[0][3:] == ["sh", STAGE]
    script = grim[0][2]
    assert 'exec grim -t png -o "$1" -' in script, "the output name is passed as an argument, never spliced in"
    assert " -g" not in script and script.count("grim") == 1, "one grim call, never a region or the whole layout"
    assert STAGE not in script and "Virtual-1" not in script


def test_capture_refuses_an_unknown_output_without_running_grim():
    fake, m, _h = staged()
    with pytest.raises(ValueError, match="no output named"):
        m.capture_monitor("HEADLESS-NOPE")
    with pytest.raises(ValueError):
        m.capture_monitor("x; rm -rf ~")
    assert not any(c[0] == "sh" for c in fake.calls)


def test_capture_refuses_locked_powered_down_and_disabled_outputs():
    fake, m, h = staged()
    fake.monitor(STAGE)["dpmsStatus"] = False
    with pytest.raises(StageUnavailableError, match="DPMS off"):
        m.capture_monitor(h.name)
    fake.monitor(STAGE).update(dpmsStatus=True, disabled=True)
    with pytest.raises(StageUnavailableError, match="disabled"):
        m.capture_monitor(h.name)
    fake.monitor(STAGE)["disabled"] = False
    fake.locked = True
    with pytest.raises(StageLockedError):
        m.capture_monitor(h.name)
    assert not any(c[0] == "sh" for c in fake.calls), "grim must not run for any of these"
    assert not any("dpms" in " ".join(c) for c in fake.calls), "and nothing is woken up"


def test_capture_honours_pause_and_reports_grim_failures():
    fake, m, h = staged(paused=True)
    with pytest.raises(StagePausedError):
        m.capture_monitor(h.name)
    fake.paused, fake.grim_rc = False, vo.EXIT_TIMEOUT
    with pytest.raises(StageUnavailableError, match="no frame"):
        m.capture_monitor(h.name, timeout_s=1.5)
    fake.grim_rc = 1
    with pytest.raises(VirtualOutputError, match="exit 1"):
        m.capture_monitor(h.name)
    fake.grim_rc, fake.grim_out = 0, b"<html>not a png</html>"
    with pytest.raises(VirtualOutputError, match="PNG"):
        m.capture_monitor(h.name)


def test_capture_script_checks_pause_before_grim():
    script = vo._CAPTURE_SCRIPT
    assert script.index("control.json") < script.index("exit 75") < script.index("exec grim")
    assert ".local/state/omarchy-pilot-hud/control.json" in script, "same file worker.read_control uses"


# ---------------------------------------------------------------------------
# teardown_virtual_output
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["Virtual-1", "DP-1", "DP-2", "HDMI-A-1", "eDP-1", "WL-1", "X11-1"])
def test_teardown_refuses_every_physical_display_without_a_single_command(name):
    fake = FakeHypr([mon(0, name, focused=True), mon(1, "DP-9", x=1920)])
    with pytest.raises(ValueError, match="physical/user display"):
        manager(fake).teardown_virtual_output(VirtualStageHandle(name, 1920, 1200, 60.0, 1, 1, 0, created=True))
    assert fake.calls == [] and fake.monitor(name) is not None


def test_teardown_refuses_the_users_headless_desktop_on_waffle():
    fake = FakeHypr([dict(WAFFLE_MONITOR, solitaryBlockedBy=[]), mon(2, "HEADLESS-2", x=1920)])
    for name in ("HEADLESS-1", "HEADLESS-2"):
        handle = VirtualStageHandle(name, 1920, 1200, 60.0, 4, 4, 1, created=True)
        with pytest.raises(ValueError, match="only HEADLESS-PILOT"):
            manager(fake).teardown_virtual_output(handle)
    assert fake.calls == [] and len(fake.monitors) == 2


def test_teardown_refuses_while_a_user_window_is_on_the_stage():
    fake, m, h = staged()
    m.pin_window_to_stage("0xbbb1", h)
    stage = fake.monitor(STAGE)
    fake.client("0xaaa2").update(monitor=stage["id"], workspace={"id": 90, "name": "90"})  # the user dragged it there
    with pytest.raises(ValueError, match=r"1 window\(s\) the pilot did not put there: 0xaaa2"):
        m.teardown_virtual_output(h, close_agent_windows=True)
    assert fake.monitor(STAGE) is not None and "output remove" not in fake.verbs()
    assert fake.client("0xaaa2") is not None and fake.client("0xbbb1") is not None, "nothing was closed"


def test_teardown_will_not_spill_pilot_windows_onto_the_user_display():
    fake, m, h = staged()
    m.pin_window_to_stage("0xbbb1", h)
    with pytest.raises(ValueError, match="close_agent_windows=True"):
        m.teardown_virtual_output(h)
    assert fake.monitor(STAGE) is not None and fake.migrated == []


def test_teardown_closes_pilot_windows_then_removes_only_the_stage():
    fake, m, h = staged()
    before = user_snapshot(fake)
    m.pin_window_to_stage("0xbbb1", h)
    assert m.teardown_virtual_output(h, close_agent_windows=True) is True
    assert fake.monitor(STAGE) is None and fake.client("0xbbb1") is None
    assert [c for c in fake.calls if c[:2] == ["hyprctl", "output"] and c[2] == "remove"] == \
        [["hyprctl", "output", "remove", STAGE]]
    assert fake.migrated == [], "no window may be moved onto the user's display by the removal"
    assert user_snapshot(fake) == before and h.agent_windows == []


def test_teardown_of_an_empty_stage_and_of_a_missing_one():
    fake, m, h = staged()
    assert m.teardown_virtual_output(h) is True
    count = len(fake.mutations())
    assert m.teardown_virtual_output(h) is False, "already gone: report it, send nothing"
    assert len(fake.mutations()) == count


def test_teardown_refuses_the_last_output_and_a_locked_session():
    alone = FakeHypr([mon(0, STAGE, focused=True)])
    with pytest.raises(ValueError, match="only output left"):
        manager(alone).teardown_virtual_output(VirtualStageHandle(STAGE, 1920, 1200, 60.0, 1, 1, 0))
    assert alone.mutations() == []
    fake, m, h = staged()
    count = len(fake.mutations())
    fake.locked = True
    with pytest.raises(StageLockedError):
        m.teardown_virtual_output(h)
    assert len(fake.mutations()) == count and fake.monitor(STAGE) is not None


def test_teardown_leaves_the_stage_when_pilot_windows_refuse_to_close():
    fake, m, h = staged(close_works=False)
    m.pin_window_to_stage("0xbbb1", h)
    with pytest.raises(VirtualOutputError, match="did not close"):
        m.teardown_virtual_output(h, close_agent_windows=True)
    assert fake.monitor(STAGE) is not None and "output remove" not in fake.verbs()


# ---------------------------------------------------------------------------
# Zero-downtime invariants
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("argv", [
    ["hyprctl", "reload"],
    ["hyprctl", "dispatch", "exit"],
    ["hyprctl", "dispatch", "dpms off"],
    ["hyprctl", "dispatch", "hl.dsp.dpms({ state = false })"],
    ["hyprctl", "dispatch", "killactive"],
    ["hyprctl", "dispatch", "movetoworkspace 3,address:0x1"],
    ["hyprctl", "output", "remove", "Virtual-1"],
    ["hyprctl", "output", "remove", "HEADLESS-1"],
    ["hyprctl", "output", "remove", "DP-1"],
    ["hyprctl", "output", "create", "headless", "HEADLESS-9"],
    ["hyprctl", "output", "create", "wayland", "HEADLESS-PILOT"],
    ["hyprctl", "keyword", "monitor", "Virtual-1,disable"],
    ["hyprctl", "keyword", "monitor", ",preferred,auto,1"],
    ["hyprctl", "keyword", "workspace", "4,monitor:Virtual-1,default:true"],
    ["hyprctl", "eval", 'hl.monitor({ output = "Virtual-1", disabled = true })'],
    ["hyprctl", "eval", 'hl.monitor({ output = "HEADLESS-PILOT", disabled = true })'],
    ["hyprctl", "eval", "os.execute('systemctl --user restart t3code')"],
    ["hyprctl", "kill"],
    ["systemctl", "--user", "restart", "t3code.service"],
    ["pkill", "Hyprland"],
    ["sh", "-c", "hyprctl reload"],
    ["grim", "-"],
])
def test_the_command_gate_refuses_everything_that_could_hurt(argv):
    sent = []
    m = VirtualOutputManager(lambda a, t: sent.append(a) or CommandResult(0, b"ok"))
    with pytest.raises(VirtualOutputError, match="refused"):
        m._run(argv)
    assert sent == [], "a refused command must never reach the runner"


def test_full_lifecycle_touches_nothing_of_the_users():
    for flavour in ("lua", "legacy"):
        fake, m, h = staged(flavour=flavour)
        before = user_snapshot(fake)
        m.ensure_virtual_output()
        m.pin_window_to_stage("0xbbb1", h)
        m.capture_monitor(h.name)
        m.probe_pipewire_portal()
        m.lock_report()
        m.teardown_virtual_output(h, close_agent_windows=True)
        assert user_snapshot(fake) == before
        assert [m_["name"] for m_ in fake.monitors] == ["Virtual-1"]
        text = "\n".join(" ".join(c) for c in fake.calls if c[0] == "hyprctl")
        for forbidden in ("reload", "dpms", "exit", "kill", "systemctl", "plugin", "Virtual-1,"):
            assert forbidden not in text, forbidden
        removed = [c[3] for c in fake.calls if c[:3] == ["hyprctl", "output", "remove"]]
        created = [c[4] for c in fake.calls if c[:3] == ["hyprctl", "output", "create"]]
        assert removed == [STAGE] and created == [STAGE]
        # Every rule and dispatch names the stage or a pilot window, never a user display or window.
        for c in fake.mutations():
            assert "Virtual-1" not in " ".join(c) and "0xaaa" not in " ".join(c), c


# ---------------------------------------------------------------------------
# PipeWire / portal / libei probe
# ---------------------------------------------------------------------------
def test_probe_parses_the_chocolate_stack():
    p = parse_pipewire_probe(CHOCOLATE_PROBE)
    assert p.pw_cli and p.pipewire_running and p.wireplumber_running and p.grim
    assert (p.pipewire_version, p.libei_version, p.hyprland_version) == ("1.6.9", "1.6.0", "0.56.2")
    assert p.xdph_installed and p.xdph_running and p.portal_running
    assert p.screencast_portal and p.input_capture_portal and p.screencast_ready
    assert p.libei_installed and p.libeis_installed
    assert not p.remote_desktop_portal and not p.libei_input_ready, \
        "libei.so alone is not input: there is no RemoteDesktop portal on Hyprland"
    assert any("RemoteDesktop" in n for n in p.notes()) and any("grim -o" in n for n in p.notes())
    assert p.to_dict()["libei_input_ready"] is False


def test_probe_parses_a_bare_machine_and_ignores_garbage():
    p = parse_pipewire_probe("pw_cli=0\npipewire_running=0\nnonsense line\n=1\nxdph_bin=\nlibei_lib=\n\x00\n")
    assert not (p.pw_cli or p.pipewire_running or p.xdph_installed or p.libei_installed)
    assert not p.screencast_ready and not p.libei_input_ready
    assert parse_pipewire_probe("") == vo.PipeWireProbe()
    assert any("not running" in n for n in p.notes()) and any("libei is not installed" in n for n in p.notes())


def test_probe_falls_back_to_declared_interfaces_and_needs_the_whole_chain():
    declared = parse_pipewire_probe(re.sub(r"(?m)^portal_interfaces=.*$", "portal_interfaces=", CHOCOLATE_PROBE))
    assert declared.portal_interfaces == () and declared.screencast_portal and not declared.remote_desktop_portal
    no_wp = parse_pipewire_probe(CHOCOLATE_PROBE.replace("wireplumber_running=1", "wireplumber_running=0"))
    assert not no_wp.screencast_ready
    with_rd = parse_pipewire_probe(CHOCOLATE_PROBE.replace(
        "portal_interfaces=", "portal_interfaces=org.freedesktop.portal.RemoteDesktop "))
    assert with_rd.libei_input_ready


def test_probe_is_one_read_only_command():
    fake = desk()
    p = manager(fake).probe_pipewire_portal()
    assert p.pipewire_running
    assert fake.calls == [["sh", "-c", vo._PROBE_SCRIPT]]
    script = vo._PROBE_SCRIPT
    for word in ("systemctl", "pw-cli create", "pw-cli destroy", "busctl call", "kill ", " rm ", ">/", "tee "):
        assert word not in script.replace(">/dev/null", ""), word
    assert "$2 ~ /^[0-9]+$/" in script, "the portal is only introspected when it is already running"


# ---------------------------------------------------------------------------
# Session lock
# ---------------------------------------------------------------------------
def test_unlocked_desktop_with_a_stage_works_natively():
    fake, m, _h = staged()
    r = m.lock_report()
    assert (r.session_locked, r.stage_usable, r.recommendation) == (False, True, "native_headless_output")
    assert r.stage_outputs == (STAGE,) and r.lock_source == "hyprctl locked"
    assert m.is_physical_locked_but_headless_usable() is False, "nothing is locked, so the question is moot"


def test_locked_session_locks_the_stage_too():
    fake, m, _h = staged()
    fake.locked = True
    r = m.lock_report()
    assert r.session_locked and r.user_displays_locked and not r.stage_usable
    assert r.recommendation == "separate_compositor_or_chromium_headless_new"
    assert m.is_physical_locked_but_headless_usable() is False


def test_hyprctl_locked_overrides_a_stage_without_the_lock_flag():
    """Even if the stage's own flags look clean, an authoritative global lock covers it."""
    fake, m, _h = staged()
    fake.locked = True
    fake._read = lambda args, real=fake._read: (
        json.dumps([dict(x, solitaryBlockedBy=[] if x["name"] == STAGE else ["LOCK"]) for x in fake.monitors])
        if args == ["monitors", "all"] else real(args))
    assert m.is_physical_locked_but_headless_usable() is False


def test_per_output_lock_evidence_is_used_only_without_hyprctl_locked():
    fake, m, _h = staged(has_locked_cmd=False)
    fake.monitor("Virtual-1")["solitaryBlockedBy"] = ["LOCK"]
    r = m.lock_report()
    assert r.lock_source == "solitaryBlockedBy" and r.session_locked and r.user_displays_locked
    assert r.headless_usable_while_locked and m.is_physical_locked_but_headless_usable() is True
    fake.monitor(STAGE)["dpmsStatus"] = False
    assert m.is_physical_locked_but_headless_usable() is False, "a powered-down stage is not usable"


def test_lock_report_without_a_stage_says_create_one():
    r = manager(desk()).lock_report()
    assert (r.stage_outputs, r.stage_usable, r.recommendation) == ((), False, "create_stage_first")
    waffle = manager(FakeHypr([WAFFLE_MONITOR], locked=True)).lock_report()
    assert waffle.stage_outputs == () and waffle.session_locked, "HEADLESS-1 is not counted as a stage"


def test_lock_docstring_states_the_fallbacks():
    doc = VirtualOutputManager.is_physical_locked_but_headless_usable.__doc__
    for phrase in ("ext-session-lock-v1", "WlSessionLock", "COMPOSITOR", "--headless=new", "SEPARATE headless compositor"):
        assert phrase in doc, phrase


# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------
def test_ssh_runner_uses_plain_ssh_and_quotes_every_argument():
    argv = vo.ssh_argv("omarchy", ["hyprctl", "eval", 'hl.monitor({ output = "HEADLESS-PILOT" })', "a'b; reboot"])
    assert argv[:4] == ["ssh", "-o", "BatchMode=yes", "omarchy"] and len(argv) == 5
    assert not {"-F", "-i"} & set(argv) and "LocalCommand" not in " ".join(argv[:4])
    remote = argv[4]
    assert remote.startswith("sh -c '") and "HYPRLAND_INSTANCE_SIGNATURE" in remote
    assert remote.endswith(""" sh hyprctl eval 'hl.monitor({ output = "HEADLESS-PILOT" })' 'a'"'"'b; reboot'""")
    for bad in ("root@logs; id", "-oProxyCommand=x", "", "host name"):
        with pytest.raises(ValueError):
            vo.ssh_runner(bad)


def test_local_runner_runs_inside_the_given_session(monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen.update(cmd=cmd, env=kw.get("env"), stdin=kw.get("stdin"))
        return type("P", (), {"returncode": 0, "stdout": b"ok", "stderr": b""})()

    monkeypatch.setattr(vo.subprocess, "run", fake_run)
    henv = {"XDG_RUNTIME_DIR": "/run/user/1000", "WAYLAND_DISPLAY": "wayland-1",
            "HYPRLAND_INSTANCE_SIGNATURE": "sig", "home": "/home/user", "user": "user", "need_sudo": False}
    assert vo.local_runner(henv)(["hyprctl", "-j", "clients"], 2.0).text == "ok"
    assert seen["cmd"] == ["hyprctl", "-j", "clients"] and seen["env"]["HYPRLAND_INSTANCE_SIGNATURE"] == "sig"
    assert seen["stdin"] == vo.subprocess.DEVNULL
    vo.local_runner({**henv, "need_sudo": True})(["grim", "-"], 2.0)
    assert seen["cmd"][:4] == ["sudo", "-u", "user", "env"] and seen["cmd"][-2:] == ["grim", "-"]


def test_runner_reports_timeouts_and_missing_tools_instead_of_raising():
    assert vo._subprocess_run(["definitely-not-a-binary-xyz"], 1.0).returncode == vo.EXIT_NOT_FOUND
    assert vo._subprocess_run(["sleep", "5"], 0.1).returncode == vo.EXIT_TIMEOUT


# ---------------------------------------------------------------------------
# MCP tools
# ---------------------------------------------------------------------------
def test_tool_schemas_are_well_formed_and_all_handled():
    names = [t["name"] for t in VIRTUAL_OUTPUT_TOOLS]
    assert len(names) == len(set(names)) == 6 and all(n.startswith("omarchy_stage_") for n in names)
    for t in VIRTUAL_OUTPUT_TOOLS:
        assert set(t) == {"name", "description", "inputSchema"} and len(t["description"]) > 60
        schema = t["inputSchema"]
        assert schema["type"] == "object" and "host" in schema["properties"]
        assert set(schema.get("required", [])) <= set(schema["properties"])
    json.dumps(VIRTUAL_OUTPUT_TOOLS)
    fake, m, _h = staged()
    handle_tool_call(m, "omarchy_stage_status")
    handle_tool_call(m, "omarchy_stage_ensure", {"width": 1920, "height": 1200})
    handle_tool_call(m, "omarchy_stage_pin_window", {"window_address": "0xbbb1"})
    handle_tool_call(m, "omarchy_stage_capture")
    handle_tool_call(m, "omarchy_stage_probe")
    assert handle_tool_call(m, "omarchy_stage_teardown", {"close_agent_windows": True}) == {"removed": True, "name": STAGE}
    assert handle_tool_call(m, "omarchy_stage_teardown")["removed"] is False
    with pytest.raises(ValueError):
        handle_tool_call(m, "omarchy_stage_reboot")


def test_capture_tool_withholds_pixels_until_a_redactor_is_wired():
    fake, m, _h = staged()
    raw = handle_tool_call(m, "omarchy_stage_capture")
    assert raw["png_base64"] is None and raw["redacted"] is False and raw["raw_bytes"] == len(FAKE_PNG)
    assert FAKE_PNG.hex() not in json.dumps(raw)
    red = handle_tool_call(m, "omarchy_stage_capture", redactor=lambda png: png + b"-redacted")
    assert red["redacted"] is True and vo.base64.b64decode(red["png_base64"]).endswith(b"-redacted")


def test_status_tool_marks_user_displays_and_teardown_tool_protects_them():
    fake = FakeHypr([dict(WAFFLE_MONITOR, solitaryBlockedBy=[], dpmsStatus=True)])
    m = manager(fake)
    status = handle_tool_call(m, "omarchy_stage_status")
    assert status["stage"] is None and status["monitors"][0]["is_user_display"] is True
    with pytest.raises(ValueError):
        handle_tool_call(m, "omarchy_stage_teardown", {"name": "HEADLESS-1"})
    assert fake.mutations() == [] and fake.monitor("HEADLESS-1") is not None


# ---------------------------------------------------------------------------
# Live, read-only
# ---------------------------------------------------------------------------
def read_only_manager(runner):
    """A manager whose runner fails the test if anything but a read is sent."""
    sent = []

    def guarded(argv, timeout=5.0):
        argv = list(argv)
        sent.append(argv)
        is_read = (argv[:2] == ["hyprctl", "-j"]) or (argv[:2] == ["sh", "-c"] and argv[2] == vo._PROBE_SCRIPT)
        assert is_read, f"live test tried to send a non-read command: {argv[:4]}"
        return runner(argv, timeout)

    return VirtualOutputManager(guarded), sent


def test_live_local_hyprland_pipewire_and_libei_probe_is_read_only():
    if not shutil.which("hyprctl"):
        pytest.skip("no hyprctl on this machine")
    m, sent = read_only_manager(vo.local_runner())
    try:
        monitors = m.list_monitors()
    except VirtualOutputError as e:
        pytest.skip(f"no reachable Hyprland session: {e}")
    names_before = sorted(x.name for x in monitors)
    assert monitors and all(x.width > 0 and x.height > 0 for x in monitors)
    assert sum(x.focused for x in monitors) == 1

    report = m.lock_report()
    probe = m.probe_pipewire_portal()
    usable_while_locked = m.is_physical_locked_but_headless_usable()
    print("\nLIVE", socket.gethostname(), json.dumps({
        "monitors": [(x.name, x.width, x.height, x.is_user_display, x.dpms_on, x.locked) for x in monitors],
        "lock": report.__dict__, "headless_usable_while_locked": usable_while_locked, "probe": probe.to_dict(),
    }, default=str))

    assert report.session_locked == (report.recommendation == "separate_compositor_or_chromium_headless_new") \
        or report.headless_usable_while_locked
    assert probe.grim == bool(shutil.which("grim")) and probe.pw_cli == bool(shutil.which("pw-cli"))
    assert probe.hyprland_version, "hyprctl version should be readable"
    assert probe.libei_input_ready <= probe.remote_desktop_portal
    if report.lock_source == "hyprctl locked" and report.session_locked:
        assert usable_while_locked is False

    if any(x.name == "Virtual-1" for x in monitors):
        user = next(x for x in monitors if x.name == "Virtual-1")
        assert (user.width, user.height) == (1920, 1200) and user.is_user_display
        assert probe.pipewire_running and probe.xdph_installed and probe.libei_installed
        assert probe.screencast_portal and not probe.remote_desktop_portal

    assert sorted(x.name for x in m.list_monitors()) == names_before, "the probe must not add or remove a monitor"
    assert sent and not any(c[:2] == ["hyprctl", "output"] for c in sent)


def test_live_remote_desktop_probe_is_read_only():
    host = os.environ.get("OMARCHY_PILOT_LIVE_SSH_HOST", "").strip()
    if not host:
        pytest.skip("set OMARCHY_PILOT_LIVE_SSH_HOST=omarchy to probe waffle (three ssh logins)")
    m, sent = read_only_manager(vo.ssh_runner(host))
    monitors = m.list_monitors()
    report = m.lock_report()
    probe = m.probe_pipewire_portal()
    print("\nLIVE", host, json.dumps({
        "monitors": [(x.name, x.width, x.height, x.is_user_display, x.dpms_on, x.locked) for x in monitors],
        "lock": report.__dict__, "probe": probe.to_dict(),
    }, default=str))
    assert monitors and all(x.is_user_display for x in monitors if not x.is_pilot_stage)
    assert probe.hyprland_version
    if host == "omarchy":  # waffle's desktop VM
        user = next(x for x in monitors if x.name == "HEADLESS-1")
        assert (user.width, user.height) == (1920, 1200)
        assert user.is_headless and user.is_user_display and not user.is_pilot_stage
    assert not any(c[:2] == ["hyprctl", "output"] for c in sent)
