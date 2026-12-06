"""
Background virtual monitor ("stage") for the pilot: a Hyprland headless output the agent can
put its windows on and capture, without drawing on, focusing or resizing the user's displays.

Python stdlib only. Every command goes through an injectable runner (`local_runner`,
`ssh_runner`, or a fake in tests) and through one allow-list (`_assert_safe_argv`), so nothing
in this module can restart Hyprland, reload its config, change DPMS or remove a user display.

What is a "user display" here
-----------------------------
Not "anything that isn't HEADLESS". On `waffle` the user's only desktop IS `HEADLESS-1`
(a GPU VM streamed out), and on `chocolate` it is `Virtual-1`. So ownership goes by name:

  * `HEADLESS-PILOT*`  -> the pilot's stage. Only these are ever created or removed.
  * everything else    -> a user display (`Virtual-1`, `DP-*`, `HDMI-*`, `eDP-*`, and
                          auto-numbered `HEADLESS-N`). Read-only: never created, resized or removed.

Both Hyprland flavours
----------------------
Omarchy 4 runs Hyprland 0.56 with a Lua config: `dispatch` only takes `hl.dsp.*` calls and rules
are set with `hyprctl eval 'hl.monitor({...})'`. Classic configs take `dispatch movetoworkspacesilent`
and `keyword monitor ...`. As in `worker.hypr_dispatch`, the Lua form is tried first, the classic
form second, and the reply is checked every time. The Lua field names come from Hyprland's own
stub (`/usr/share/hypr/stubs/hl.meta.lua`) and Omarchy's `monitor-workspaces.lua`.

Omarchy's per-monitor workspaces
--------------------------------
Omarchy gives every monitor its own block of ten workspaces and re-homes workspaces whenever a
monitor appears. A new stage may therefore end up showing workspace 11 instead of the 90 we asked
for. This module never assumes the number: `VirtualStageHandle.workspace` is the workspace the
stage is really showing (read back after creation), and `pin_window_to_stage` re-reads it on
every call, so a pinned window is always on the workspace `grim -o` will capture.

What a stage does NOT isolate
-----------------------------
  * Session lock. `ext-session-lock-v1` (Quickshell `WlSessionLock`, hyprlock) locks the whole
    compositor. See `is_physical_locked_but_headless_usable`.
  * The pointer and keyboard focus. Hyprland has one seat: a real click on the stage takes the
    user's cursor and focus there. Drive stage windows with CDP / AT-SPI; use the stage for
    window placement and capture.
  * DPMS. When the idle daemon turns displays off, the stage stops producing frames too and
    `grim` blocks. This module reports that instead of waking anything: a wake-up that also
    lit the user's screen would be exactly the intrusion the stage exists to avoid.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shlex
import subprocess
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

HEADLESS_PREFIX = "HEADLESS-"
PILOT_OUTPUT_PREFIX = "HEADLESS-PILOT"
DEFAULT_OUTPUT_NAME = "HEADLESS-PILOT"
DEFAULT_STAGE_WORKSPACE = 90
# Gap between the user's rightmost display and the stage. Hyprland clamps the cursor to the
# nearest monitor, so a monitor that touches nothing cannot be reached by moving the mouse.
DETACH_GAP_PX = 4096
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
EXIT_PAUSED = 75
EXIT_TIMEOUT = 124
EXIT_NOT_FOUND = 127

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_ADDRESS_RE = re.compile(r"^0x[0-9a-fA-F]{1,16}$")


class VirtualOutputError(RuntimeError):
    """A stage command failed, or the compositor did not end up in the state we asked for."""


class StageUnavailableError(VirtualOutputError):
    """The stage cannot be used right now (display off, disabled, locked or paused)."""


class StageLockedError(StageUnavailableError):
    """The Wayland session is locked. Nothing was created, moved, removed or captured."""


class StagePausedError(StageUnavailableError):
    """The person at the machine pressed Pause (`control.json`). Nothing was captured."""


# ---------------------------------------------------------------------------
# Command runners
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: bytes = b""
    stderr: bytes = b""

    @property
    def text(self) -> str:
        return self.stdout.decode("utf-8", "replace").strip()


# A runner takes (argv, timeout seconds) and never raises for a failing command.
CommandRunner = Callable[[Sequence[str], float], CommandResult]


def _subprocess_run(cmd: Sequence[str], timeout: float, env: dict | None = None) -> CommandResult:
    try:
        p = subprocess.run(list(cmd), stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout, env=env)
        return CommandResult(p.returncode, p.stdout, p.stderr)
    except subprocess.TimeoutExpired as e:
        return CommandResult(EXIT_TIMEOUT, e.stdout or b"", f"timed out after {timeout:g}s".encode())
    except FileNotFoundError as e:
        return CommandResult(EXIT_NOT_FOUND, b"", str(e).encode())


def local_runner(henv: dict | None = None) -> CommandRunner:
    """
    Run commands on this machine inside the Hyprland session. `henv` is the dict from
    `worker.discover_hypr_env()`; when omitted it is discovered on first use, and if that fails
    the commands run with the current environment.
    """
    state: dict[str, Any] = {"henv": henv, "tried": henv is not None}

    def run(argv: Sequence[str], timeout: float = 5.0) -> CommandResult:
        if not state["tried"]:
            state["tried"] = True
            try:
                from .worker import discover_hypr_env

                state["henv"] = discover_hypr_env()
            except Exception:
                state["henv"] = None
        h = state["henv"]
        if not h:
            return _subprocess_run(argv, timeout)
        session = {k: str(h[k]) for k in ("XDG_RUNTIME_DIR", "WAYLAND_DISPLAY", "HYPRLAND_INSTANCE_SIGNATURE")}
        if h.get("home"):
            session["HOME"] = str(h["home"])
        if h.get("need_sudo"):
            prefix = ["sudo", "-u", str(h["user"]), "env"] + [f"{k}={v}" for k, v in session.items()]
            return _subprocess_run(prefix + list(argv), timeout)
        return _subprocess_run(argv, timeout, env={**os.environ, **session})

    return run


# Finds the live Hyprland session on the remote machine and runs "$@" inside it, as its user.
# Stateless on purpose: one plain `ssh` login per command, nothing cached on either side.
_REMOTE_PRELUDE = r"""
rt=; sig=
for d in /run/user/*/hypr; do
  [ -d "$d" ] || continue
  for s in "$d"/*; do
    [ -S "$s/.socket.sock" ] && { rt=${d%/hypr}; sig=${s##*/}; }
  done
done
[ -n "$sig" ] || { echo "no Hyprland session under /run/user/*/hypr" >&2; exit 69; }
uid=${rt##*/}
u=$(id -nu "$uid") || exit 69
wd=wayland-1
for w in wayland-1 wayland-0 wayland-2; do [ -S "$rt/$w" ] && { wd=$w; break; }; done
home=$(getent passwd "$u" | cut -d: -f6)
if [ "$(id -u)" = "$uid" ]; then
  exec env HOME="$home" XDG_RUNTIME_DIR="$rt" WAYLAND_DISPLAY="$wd" HYPRLAND_INSTANCE_SIGNATURE="$sig" "$@"
fi
exec sudo -u "$u" env HOME="$home" XDG_RUNTIME_DIR="$rt" WAYLAND_DISPLAY="$wd" HYPRLAND_INSTANCE_SIGNATURE="$sig" "$@"
""".strip()


def ssh_argv(host: str, argv: Sequence[str]) -> list[str]:
    """The exact local command `ssh_runner` runs. Plain `ssh` plus BatchMode, like `RemoteOmarchy`."""
    if not _NAME_RE.match(host or ""):
        raise ValueError(f"not a plain ssh host name: {host!r}")
    remote = "sh -c " + shlex.quote(_REMOTE_PRELUDE) + " sh " + " ".join(shlex.quote(str(a)) for a in argv)
    return ["ssh", "-o", "BatchMode=yes", host, remote]


def ssh_runner(host: str) -> CommandRunner:
    """
    Run commands on another Omarchy desktop (e.g. ssh target `omarchy` for waffle). Uses the
    machine's documented name from `~/.ssh/config` and the plain `ssh` client, so the fleet's
    ssh session hook sees and tags every login.
    """
    ssh_argv(host, ["true"])  # validate the host now, not on first use

    def run(argv: Sequence[str], timeout: float = 5.0) -> CommandResult:
        return _subprocess_run(ssh_argv(host, argv), timeout + 20.0)

    return run


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _is_headless(name: str) -> bool:
    return name.startswith(HEADLESS_PREFIX)


def _is_pilot_stage(name: str) -> bool:
    return name.startswith(PILOT_OUTPUT_PREFIX)


@dataclass(frozen=True)
class MonitorSpec:
    """One entry of `hyprctl monitors -j`, reduced to what the stage manager needs."""

    id: int
    name: str
    width: int
    height: int
    refresh: float = 60.0
    x: int = 0
    y: int = 0
    scale: float = 1.0
    transform: int = 0
    focused: bool = False
    dpms_on: bool = True
    disabled: bool = False
    locked: bool = False  # "LOCK" in solitaryBlockedBy, the flag worker.is_session_locked reads
    active_workspace_id: int | None = None
    active_workspace_name: str = ""
    description: str = ""

    @classmethod
    def from_hyprctl(cls, raw: dict) -> "MonitorSpec":
        ws = raw.get("activeWorkspace") if isinstance(raw.get("activeWorkspace"), dict) else {}
        ws_id = ws.get("id")
        blocked = raw.get("solitaryBlockedBy") or []
        return cls(
            id=int(raw.get("id", -1)),
            name=str(raw.get("name") or ""),
            width=int(raw.get("width") or 0),
            height=int(raw.get("height") or 0),
            refresh=float(raw.get("refreshRate") or 0.0),
            x=int(raw.get("x") or 0),
            y=int(raw.get("y") or 0),
            scale=float(raw.get("scale") or 1.0),
            transform=int(raw.get("transform") or 0),
            focused=bool(raw.get("focused")),
            dpms_on=raw.get("dpmsStatus") is not False,
            disabled=bool(raw.get("disabled")),
            locked=isinstance(blocked, list) and any(str(b).upper() == "LOCK" for b in blocked),
            active_workspace_id=int(ws_id) if isinstance(ws_id, int) and not isinstance(ws_id, bool) else None,
            active_workspace_name=str(ws.get("name") or ""),
            description=str(raw.get("description") or ""),
        )

    @property
    def is_headless(self) -> bool:
        return _is_headless(self.name)

    @property
    def is_pilot_stage(self) -> bool:
        return _is_pilot_stage(self.name)

    @property
    def is_user_display(self) -> bool:
        """Anything the pilot did not create, including waffle's `HEADLESS-1`."""
        return not self.is_pilot_stage

    @property
    def logical_size(self) -> tuple[int, int]:
        s = self.scale if self.scale > 0 else 1.0
        w, h = round(self.width / s), round(self.height / s)
        return (h, w) if self.transform % 2 else (w, h)

    @property
    def rect(self) -> tuple[int, int, int, int]:
        w, h = self.logical_size
        return (self.x, self.y, w, h)


@dataclass
class VirtualStageHandle:
    """What `ensure_virtual_output` hands back. `workspace` is measured, not assumed."""

    name: str
    width: int
    height: int
    refresh: float
    workspace: int | None  # the workspace the stage is showing right now
    requested_workspace: int
    monitor_id: int
    x: int = 0
    y: int = 0
    created: bool = False  # this call created the output
    adopted: bool = False  # the output already existed
    workspace_pinned: bool = False  # a workspace rule binds requested_workspace to this output
    focus_preserved: bool = True  # focus never left the user's display (or was put back)
    agent_windows: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_pilot_stage(self) -> bool:
        return _is_pilot_stage(self.name)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PipeWireProbe:
    """Read-only readiness of the PipeWire / portal / libei stack on one desktop."""

    pw_cli: bool = False
    pipewire_running: bool = False
    pipewire_version: str = ""
    wireplumber_running: bool = False
    portal_running: bool = False
    xdph_installed: bool = False
    xdph_running: bool = False
    portal_interfaces: tuple[str, ...] = ()  # live D-Bus interfaces of org.freedesktop.portal.Desktop
    xdph_impl_interfaces: tuple[str, ...] = ()  # what hyprland.portal declares
    libei_installed: bool = False
    libei_version: str = ""
    libeis_installed: bool = False
    grim: bool = False
    hyprland_version: str = ""

    def _has(self, short: str) -> bool:
        if self.portal_interfaces:
            return f"org.freedesktop.portal.{short}" in self.portal_interfaces
        return f"org.freedesktop.impl.portal.{short}" in self.xdph_impl_interfaces

    @property
    def screencast_portal(self) -> bool:
        return self._has("ScreenCast")

    @property
    def remote_desktop_portal(self) -> bool:
        return self._has("RemoteDesktop")

    @property
    def input_capture_portal(self) -> bool:
        return self._has("InputCapture")

    @property
    def screencast_ready(self) -> bool:
        """A PipeWire screencast of an output can be negotiated (it still needs the share picker)."""
        return (self.pipewire_running and self.wireplumber_running and self.portal_running
                and self.xdph_running and self.screencast_portal)

    @property
    def libei_input_ready(self) -> bool:
        """
        libei can only inject input through a compositor EIS endpoint, which clients reach via the
        RemoteDesktop portal. Having `libei.so` installed is not enough.
        """
        return self.libei_installed and self.portal_running and self.remote_desktop_portal

    def notes(self) -> list[str]:
        out = []
        if not self.pipewire_running:
            out.append("PipeWire is not running: no portal screencast; `grim -o` (wlr-screencopy) still works.")
        elif self.screencast_ready:
            out.append("Portal ScreenCast is available but asks through the share picker (or a restore token); "
                       "`grim -o <output>` is the unattended capture path.")
        else:
            out.append("PipeWire runs but the ScreenCast portal chain is incomplete; use `grim -o <output>`.")
        if self.libei_installed and not self.remote_desktop_portal:
            out.append("libei is installed but no RemoteDesktop portal is exposed, so libei cannot inject input "
                       "here; input stays on zwlr_virtual_pointer_v1 / wtype.")
        elif not self.libei_installed:
            out.append("libei is not installed; input stays on zwlr_virtual_pointer_v1 / wtype.")
        return out

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(screencast_portal=self.screencast_portal, remote_desktop_portal=self.remote_desktop_portal,
                 input_capture_portal=self.input_capture_portal, screencast_ready=self.screencast_ready,
                 libei_input_ready=self.libei_input_ready, notes=self.notes())
        return d


@dataclass(frozen=True)
class StageLockReport:
    """Lock state of the user's displays versus the stage. See `VirtualOutputManager.lock_report`."""

    session_locked: bool
    lock_source: str  # "hyprctl locked" | "solitaryBlockedBy"
    user_displays_locked: bool
    stage_outputs: tuple[str, ...]
    stage_usable: bool  # a stage exists and can be captured right now
    headless_usable_while_locked: bool
    recommendation: str  # native_headless_output | create_stage_first | separate_compositor_or_chromium_headless_new
    reason: str


# ---------------------------------------------------------------------------
# Shell snippets (the only two `sh -c` scripts this module may run)
# ---------------------------------------------------------------------------
# Pause check and capture in one command, so a Pause cannot slip in between them.
_CAPTURE_SCRIPT = (
    'f="${HOME:-/nonexistent}/.local/state/omarchy-pilot-hud/control.json"; '
    'if [ -r "$f" ] && grep -Eq \'"paused"[[:space:]]*:[[:space:]]*true\' "$f"; then exit 75; fi; '
    'exec grim -t png -o "$1" -'
)

# Prints key=value lines. Reads only: no D-Bus activation (the portal is introspected only if it
# already owns its name), no PipeWire objects created.
_PROBE_SCRIPT = r"""
have() { command -v "$1" >/dev/null 2>&1 && echo 1 || echo 0; }
alive() { pgrep "$@" >/dev/null 2>&1 && echo 1 || echo 0; }
echo "pw_cli=$(have pw-cli)"
echo "grim=$(have grim)"
echo "pipewire_running=$(alive -x pipewire)"
echo "wireplumber_running=$(alive -x wireplumber)"
echo "pipewire_version=$(pw-cli info 0 2>/dev/null | sed -n 's/.*version: "\(.*\)".*/\1/p' | head -n 1)"
echo "portal_running=$(alive -f '[x]dg-desktop-portal$')"
xdph=
for p in /usr/lib/xdg-desktop-portal-hyprland /usr/libexec/xdg-desktop-portal-hyprland; do
  [ -x "$p" ] && xdph=$p
done
[ -n "$xdph" ] || xdph=$(command -v xdg-desktop-portal-hyprland 2>/dev/null)
echo "xdph_bin=$xdph"
echo "xdph_running=$(alive -f '[x]dg-desktop-portal-hyprland')"
ifaces=
if command -v busctl >/dev/null 2>&1 && busctl --user --timeout=5 list 2>/dev/null \
    | awk '$1 == "org.freedesktop.portal.Desktop" && $2 ~ /^[0-9]+$/ { f = 1 } END { exit !f }'; then
  ifaces=$(busctl --user --timeout=5 introspect org.freedesktop.portal.Desktop /org/freedesktop/portal/desktop 2>/dev/null \
    | awk '$2 == "interface" { print $1 }' | tr '\n' ' ')
fi
echo "portal_interfaces=$ifaces"
echo "xdph_impl_interfaces=$(sed -n 's/^Interfaces=//p' /usr/share/xdg-desktop-portal/portals/hyprland.portal 2>/dev/null | head -n 1)"
lib() {
  for p in /usr/lib/$1 /usr/lib64/$1 /usr/lib/*/$1 /run/current-system/sw/lib/$1; do
    [ -e "$p" ] && { echo "$p"; return; }
  done
}
echo "libei_lib=$(lib libei.so.1)"
echo "libeis_lib=$(lib libeis.so.1)"
echo "libei_version=$(pkg-config --modversion libei-1.0 2>/dev/null)"
echo "hyprland_version=$(hyprctl version 2>/dev/null | sed -n '1s/^Hyprland \([^ ]*\).*/\1/p')"
""".strip()


def parse_pipewire_probe(text: str) -> PipeWireProbe:
    """Parse the key=value lines of `_PROBE_SCRIPT`. Unknown or malformed lines are ignored."""
    kv: dict[str, str] = {}
    for line in (text or "").splitlines():
        key, sep, value = line.partition("=")
        if sep and re.fullmatch(r"[a-z_]+", key.strip()):
            kv[key.strip()] = value.strip()

    def flag(key: str) -> bool:
        return kv.get(key, "") == "1"

    def names(key: str) -> tuple[str, ...]:
        return tuple(x for x in re.split(r"[;\s]+", kv.get(key, "")) if x)

    return PipeWireProbe(
        pw_cli=flag("pw_cli"),
        pipewire_running=flag("pipewire_running"),
        pipewire_version=kv.get("pipewire_version", ""),
        wireplumber_running=flag("wireplumber_running"),
        portal_running=flag("portal_running"),
        xdph_installed=bool(kv.get("xdph_bin")),
        xdph_running=flag("xdph_running"),
        portal_interfaces=names("portal_interfaces"),
        xdph_impl_interfaces=names("xdph_impl_interfaces"),
        libei_installed=bool(kv.get("libei_lib")),
        libei_version=kv.get("libei_version", ""),
        libeis_installed=bool(kv.get("libeis_lib")),
        grim=flag("grim"),
        hyprland_version=kv.get("hyprland_version", ""),
    )


# ---------------------------------------------------------------------------
# The one gate every command passes
# ---------------------------------------------------------------------------
_READ_ONLY_HYPRCTL = (["monitors", "all"], ["clients"], ["workspacerules"], ["locked"])
_EVAL_MONITOR_RE = re.compile(r'^hl\.monitor\(\{ output = "HEADLESS-PILOT[A-Za-z0-9_.-]*", mode = "\d+x\d+@\d+", '
                              r'position = "-?\d+x-?\d+", scale = 1 \}\)$')
_EVAL_WORKSPACE_RE = re.compile(r'^hl\.workspace_rule\(\{ workspace = "\d+", monitor = "HEADLESS-PILOT[A-Za-z0-9_.-]*", '
                                r'default = true \}\)$')
_KEYWORD_WORKSPACE_RE = re.compile(r"^\d+,monitor:HEADLESS-PILOT[A-Za-z0-9_.-]*,default:true$")
_DISPATCH_PREFIXES = (
    "hl.dsp.window.move({ workspace = ", "hl.dsp.workspace.move({ workspace = ", "hl.dsp.focus({ ",
    "hl.dsp.window.close({ window = ",
    "movetoworkspacesilent ", "moveworkspacetomonitor ", "focusmonitor ", "focuswindow address:",
    "closewindow address:",
)


def _assert_safe_argv(argv: Sequence[str]) -> None:
    """
    Refuse any command this module has no business running. This is the structural form of the
    zero-downtime rule: there is no `reload`, `exit`, `dpms`, `systemctl` or `kill` to mistype,
    and `output remove` physically cannot name a display the pilot does not own.
    """
    a = [str(x) for x in argv]
    ok = False
    if a[:1] == ["hyprctl"]:
        rest = a[1:]
        if rest[:1] == ["-j"]:
            ok = rest[1:] in [list(x) for x in _READ_ONLY_HYPRCTL]
        elif rest[:1] == ["eval"] and len(rest) == 2:
            ok = bool(_EVAL_MONITOR_RE.match(rest[1]) or _EVAL_WORKSPACE_RE.match(rest[1]))
        elif rest[:1] == ["keyword"] and len(rest) == 3:
            ok = ((rest[1] == "monitor" and rest[2].startswith(PILOT_OUTPUT_PREFIX))
                  or (rest[1] == "workspace" and bool(_KEYWORD_WORKSPACE_RE.match(rest[2]))))
        elif rest[:1] == ["dispatch"] and len(rest) == 2:
            ok = rest[1].startswith(_DISPATCH_PREFIXES)
        elif rest[:3] == ["output", "create", "headless"] and len(rest) == 4:
            ok = _is_pilot_stage(rest[3]) and bool(_NAME_RE.match(rest[3]))
        elif rest[:2] == ["output", "remove"] and len(rest) == 3:
            ok = _is_pilot_stage(rest[2]) and bool(_NAME_RE.match(rest[2]))
    elif a[:2] == ["sh", "-c"] and len(a) >= 3:
        ok = a[2] in (_PROBE_SCRIPT, _CAPTURE_SCRIPT)
    if not ok:
        raise VirtualOutputError(f"refused: not a command the stage manager is allowed to run: {a[:4]}")


def _valid_name(name: str, what: str = "output") -> str:
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise ValueError(f"invalid {what} name: {name!r}")
    return name


def _valid_address(address: str) -> str:
    a = str(address or "").strip()
    if a and not a.lower().startswith("0x"):
        a = "0x" + a
    if not _ADDRESS_RE.match(a):
        raise ValueError(f"invalid window address: {address!r}")
    return a.lower()


def _replied_ok(res: CommandResult) -> bool:
    return res.returncode == 0 and res.text.lower().startswith("ok")


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------
class VirtualOutputManager:
    def __init__(
        self,
        runner: CommandRunner | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        settle_timeout_s: float = 2.0,
        poll_interval_s: float = 0.05,
        command_timeout_s: float = 5.0,
    ):
        self._runner = runner or local_runner()
        self._sleep = sleep
        self._settle_timeout_s = settle_timeout_s
        self._poll_interval_s = poll_interval_s
        self._command_timeout_s = command_timeout_s
        self._handles: dict[str, VirtualStageHandle] = {}

    # -- plumbing ----------------------------------------------------------
    def _run(self, argv: Sequence[str], timeout: float | None = None) -> CommandResult:
        _assert_safe_argv(argv)
        return self._runner(list(argv), self._command_timeout_s if timeout is None else timeout)

    def _json(self, *args: str) -> Any:
        res = self._run(["hyprctl", "-j", *args])
        if res.returncode != 0:
            raise VirtualOutputError(
                f"hyprctl {' '.join(args)} failed (exit {res.returncode}): "
                f"{res.stderr.decode('utf-8', 'replace').strip()[:200]}")
        try:
            return json.loads(res.stdout.decode("utf-8", "replace"))
        except ValueError as e:
            raise VirtualOutputError(f"hyprctl {' '.join(args)} did not return JSON: {res.text[:120]!r}") from e

    def _either(self, lua: Sequence[str], legacy: Sequence[str]) -> bool:
        """Lua form, then classic form; True only if Hyprland answered `ok` to one of them."""
        return _replied_ok(self._run(lua)) or _replied_ok(self._run(legacy))

    def _dispatch(self, lua: str, legacy: str) -> bool:
        return self._either(["hyprctl", "dispatch", lua], ["hyprctl", "dispatch", legacy])

    def _clients(self) -> list[dict]:
        data = self._json("clients")
        return [c for c in data if isinstance(c, dict)] if isinstance(data, list) else []

    def _wait_for(self, predicate: Callable[[list[MonitorSpec]], bool]) -> list[MonitorSpec]:
        waited = 0.0
        while True:
            monitors = self.list_monitors()
            if predicate(monitors) or waited >= self._settle_timeout_s:
                return monitors
            self._sleep(self._poll_interval_s)
            waited += self._poll_interval_s

    def _locked_by_command(self) -> bool | None:
        """`hyprctl -j locked` (Hyprland >= 0.5x). None when this Hyprland does not have it."""
        res = self._run(["hyprctl", "-j", "locked"])
        if res.returncode != 0:
            return None
        try:
            data = json.loads(res.stdout.decode("utf-8", "replace"))
        except ValueError:
            return {"true": True, "false": False}.get(res.text.lower())
        if isinstance(data, dict) and isinstance(data.get("locked"), bool):
            return data["locked"]
        return data if isinstance(data, bool) else None

    def _require_unlocked(self, monitors: list[MonitorSpec], action: str) -> None:
        if any(m.locked for m in monitors) or self._locked_by_command() is True:
            raise StageLockedError(
                f"The desktop is locked, so the pilot will not {action}. A session lock covers every "
                "output of this compositor, the stage included. Nothing was changed.")

    @staticmethod
    def _focus(monitors: list[MonitorSpec], clients: list[dict]) -> tuple[str, str]:
        mon = next((m.name for m in monitors if m.focused), "")
        win = next((str(c.get("address") or "") for c in clients if c.get("focusHistoryID") == 0), "")
        return mon, win

    def _restore_focus(self, monitor: str, window: str) -> bool:
        if window and _ADDRESS_RE.match(window):
            if self._dispatch(f'hl.dsp.focus({{ window = "address:{window}" }})', f"focuswindow address:{window}"):
                return True
        if monitor and _NAME_RE.match(monitor):
            return self._dispatch(f'hl.dsp.focus({{ monitor = "{monitor}" }})', f"focusmonitor {monitor}")
        return False

    @staticmethod
    def _user_state_changes(before: list[MonitorSpec], after: list[MonitorSpec], clients_before: list[dict],
                            clients_after: list[dict], moved: str = "") -> list[str]:
        """What changed on the user's side across one of our operations. Empty is the goal."""
        notes = []
        now = {m.name: m for m in after}
        for m in before:
            if m.is_pilot_stage:
                continue
            n = now.get(m.name)
            if n is None:
                notes.append(f"user display {m.name} disappeared")
            elif (n.rect, n.scale) != (m.rect, m.scale):
                notes.append(f"user display {m.name} geometry changed {m.rect} -> {n.rect}")
            elif n.active_workspace_id != m.active_workspace_id:
                notes.append(f"user display {m.name} switched workspace "
                             f"{m.active_workspace_id} -> {n.active_workspace_id}")
        where = {str(c.get("address")): (c.get("monitor"), (c.get("workspace") or {}).get("id")) for c in clients_after}
        for c in clients_before:
            addr = str(c.get("address"))
            was = (c.get("monitor"), (c.get("workspace") or {}).get("id"))
            if addr != moved and addr in where and where[addr] != was:
                notes.append(f"window {addr} moved (monitor, workspace) {was} -> {where[addr]}")
        return notes

    # -- reads -------------------------------------------------------------
    def list_monitors(self) -> list[MonitorSpec]:
        """Every output Hyprland knows, disabled ones included (`hyprctl monitors all -j`)."""
        data = self._json("monitors", "all")
        if not isinstance(data, list):
            raise VirtualOutputError("hyprctl monitors did not return a list")
        return [MonitorSpec.from_hyprctl(m) for m in data if isinstance(m, dict) and m.get("name")]

    def _workspace_rule_exists(self, workspace: int, name: str) -> bool:
        try:
            rules = self._json("workspacerules")
        except VirtualOutputError:
            return False
        return any(isinstance(r, dict) and str(r.get("workspaceString")) == str(workspace)
                   and r.get("monitor") == name for r in (rules if isinstance(rules, list) else []))

    def get_stage(self, name: str = DEFAULT_OUTPUT_NAME) -> VirtualStageHandle | None:
        """The handle for an existing stage, without changing anything. None if it does not exist."""
        _valid_name(name)
        m = next((x for x in self.list_monitors() if x.name == name), None)
        if m is None:
            self._handles.pop(name, None)
            return None
        known = self._handles.get(name)
        requested = known.requested_workspace if known else (m.active_workspace_id or DEFAULT_STAGE_WORKSPACE)
        handle = self._handle_from(m, requested, created=False)
        if known:
            handle.agent_windows = known.agent_windows
        self._handles[name] = handle
        return handle

    def _handle_from(self, m: MonitorSpec, requested_workspace: int, *, created: bool) -> VirtualStageHandle:
        return VirtualStageHandle(
            name=m.name, width=m.width, height=m.height, refresh=m.refresh, workspace=m.active_workspace_id,
            requested_workspace=requested_workspace, monitor_id=m.id, x=m.x, y=m.y, created=created,
            adopted=not created,
        )

    # -- ensure ------------------------------------------------------------
    def _set_monitor_rule(self, name: str, width: int, height: int, refresh: int, position: str) -> bool:
        mode = f"{width}x{height}@{refresh}"
        return self._either(
            ["hyprctl", "eval", f'hl.monitor({{ output = "{name}", mode = "{mode}", position = "{position}", scale = 1 }})'],
            ["hyprctl", "keyword", "monitor", f"{name},{mode},{position},1"],
        )

    def _set_workspace_rule(self, workspace: int, name: str) -> bool:
        return self._either(
            ["hyprctl", "eval", f'hl.workspace_rule({{ workspace = "{workspace}", monitor = "{name}", default = true }})'],
            ["hyprctl", "keyword", "workspace", f"{workspace},monitor:{name},default:true"],
        )

    @staticmethod
    def detached_position(monitors: list[MonitorSpec]) -> str:
        """A spot that touches no existing monitor, so the user's mouse cannot wander onto the stage."""
        live = [m for m in monitors if not m.disabled]
        if not live:
            return "0x0"
        right = max(m.rect[0] + m.rect[2] for m in live)
        top = min(m.rect[1] for m in live)
        return f"{right + DETACH_GAP_PX}x{top}"

    def ensure_virtual_output(
        self,
        name: str = DEFAULT_OUTPUT_NAME,
        width: int = 1920,
        height: int = 1200,
        refresh: int = 60,
        workspace: int = DEFAULT_STAGE_WORKSPACE,
    ) -> VirtualStageHandle:
        """
        Return a headless stage of this size, creating it only if it is not there yet.

        * An existing output of that name and size is adopted with no change to the monitor.
        * A pilot stage of the wrong size is re-moded in place. A user display of the wrong size
          (say `HEADLESS-1` on waffle) is refused: the pilot does not resize other people's screens.
        * A new output is only ever created under `HEADLESS-PILOT*`, away from every existing
          monitor (`detached_position`), with its mode and workspace rule set first so it comes up
          right. Afterwards the user's focus, monitors, workspaces and window positions are compared
          with before: focus is put back if the compositor moved it, anything else is reported in
          `handle.warnings` verbatim.

        Raises `ValueError` for a bad name or size, `StageLockedError` when the session is locked,
        `VirtualOutputError` when Hyprland refuses.
        """
        _valid_name(name)
        if not _is_headless(name):
            raise ValueError(f"{name!r} is not a headless output; the stage must be named {PILOT_OUTPUT_PREFIX}*")
        for label, value, lo, hi in (("width", width, 320, 7680), ("height", height, 200, 4320),
                                     ("refresh", refresh, 1, 240), ("workspace", workspace, 1, 9999)):
            if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
                raise ValueError(f"{label} must be an integer in {lo}..{hi}, got {value!r}")

        before = self.list_monitors()
        existing = next((m for m in before if m.name == name), None)

        if existing is not None:
            warnings: list[str] = []
            if (existing.width, existing.height) != (width, height) or existing.disabled:
                if not existing.is_pilot_stage:
                    raise ValueError(
                        f"{name} exists at {existing.width}x{existing.height} and is not a pilot stage; "
                        "refusing to reconfigure a user display")
                self._require_unlocked(before, "reconfigure the stage")
                self._set_monitor_rule(name, width, height, refresh, f"{existing.x}x{existing.y}")
                after = self._wait_for(lambda ms: any(
                    m.name == name and (m.width, m.height) == (width, height) for m in ms))
                existing = next((m for m in after if m.name == name), existing)
                if (existing.width, existing.height) != (width, height):
                    warnings.append(f"asked for {width}x{height}, stage is {existing.width}x{existing.height}")
            handle = self._handle_from(existing, workspace, created=False)
            handle.warnings = warnings
            known = self._handles.get(name)
            if known:
                handle.agent_windows = known.agent_windows
            # Asked for at most once per manager: every accepted rule is appended to Hyprland's list.
            handle.workspace_pinned = bool(
                (known and known.workspace_pinned and known.requested_workspace == workspace)
                or self._workspace_rule_exists(workspace, name))
            if existing.is_pilot_stage and not handle.workspace_pinned and not any(m.locked for m in before):
                handle.workspace_pinned = self._set_workspace_rule(workspace, name)
            self._handles[name] = handle
            return handle

        if not _is_pilot_stage(name):
            raise ValueError(
                f"{name} does not exist and is not in the pilot namespace; new outputs are only created as "
                f"{PILOT_OUTPUT_PREFIX}*, so they can never be confused with a user display")
        self._require_unlocked(before, "create a stage")

        clients_before = self._clients()
        focus_before = self._focus(before, clients_before)
        position = self.detached_position(before)

        # Rules first: they name an output that does not exist yet and apply the moment it appears.
        pinned = self._set_workspace_rule(workspace, name)
        ruled = self._set_monitor_rule(name, width, height, refresh, position)
        res = self._run(["hyprctl", "output", "create", "headless", name])
        if not _replied_ok(res):
            raise VirtualOutputError(f"Hyprland refused to create {name}: {res.text[:200] or res.returncode}")

        after = self._wait_for(lambda ms: any(m.name == name for m in ms))
        stage = next((m for m in after if m.name == name), None)
        if stage is None:
            raise VirtualOutputError(f"Hyprland answered ok but {name} never appeared in `hyprctl monitors`")

        warnings = [] if ruled else [f"monitor rule for {name} was not accepted"]
        if (stage.width, stage.height) != (width, height):
            self._set_monitor_rule(name, width, height, refresh, position)
            after = self._wait_for(lambda ms: any(
                m.name == name and (m.width, m.height) == (width, height) for m in ms))
            stage = next((m for m in after if m.name == name), stage)
            if (stage.width, stage.height) != (width, height):
                warnings.append(f"asked for {width}x{height}, stage came up as {stage.width}x{stage.height}")

        # Only succeeds once the workspace exists; the rule above covers the case where it does not.
        self._dispatch(f'hl.dsp.workspace.move({{ workspace = "{workspace}", monitor = "{name}" }})',
                       f"moveworkspacetomonitor {workspace} {name}")

        after = self.list_monitors()
        clients_after = self._clients()
        stage = next((m for m in after if m.name == name), stage)
        focus_preserved = True
        if self._focus(after, clients_after)[0] != focus_before[0]:
            focus_preserved = False
            restored = self._restore_focus(*focus_before)
            after = self.list_monitors()
            warnings.append(f"creating {name} moved focus off {focus_before[0]}; "
                            + ("focus was put back" if restored and self._focus(after, [])[0] == focus_before[0]
                               else "focus could NOT be put back"))
        warnings += self._user_state_changes(before, after, clients_before, clients_after)
        if stage.active_workspace_id != workspace:
            warnings.append(f"asked for workspace {workspace}; the stage shows workspace {stage.active_workspace_id} "
                            "(Omarchy assigns each monitor its own block). Windows are pinned to the shown one.")

        handle = self._handle_from(stage, workspace, created=True)
        handle.workspace_pinned = pinned
        handle.focus_preserved = focus_preserved
        handle.warnings = warnings
        self._handles[name] = handle
        return handle

    # -- capture -----------------------------------------------------------
    def capture_monitor(self, output_name: str, timeout_s: float = 5.0) -> bytes:
        """
        PNG of exactly one output: `grim -o <output_name> -`. Never a region (`-g`) and never the
        whole layout, so a stage capture cannot contain pixels from a user display.

        Refuses instead of returning a misleading frame: unknown or disabled output (`ValueError` /
        `StageUnavailableError`), session locked (`StageLockedError`: the frame would be the lock
        screen), display off (`StageUnavailableError`: no frame is produced and grim would block;
        measured on chocolate, 10 s without a frame), or Pause pressed (`StagePausedError`).

        The bytes are raw pixels. They must go through CredentialGuard before leaving the host.
        """
        _valid_name(output_name)
        monitors = self.list_monitors()
        m = next((x for x in monitors if x.name == output_name), None)
        if m is None:
            raise ValueError(f"no output named {output_name!r}; have: {', '.join(x.name for x in monitors) or 'none'}")
        if m.disabled:
            raise StageUnavailableError(f"{output_name} is disabled")
        if any(x.locked for x in monitors):
            raise StageLockedError(f"The desktop is locked; a capture of {output_name} would only show the lock screen.")
        if not m.dpms_on:
            raise StageUnavailableError(
                f"{output_name} is powered down (DPMS off), so it produces no frames. Not waking it: "
                "the caller decides whether lighting up displays is acceptable.")
        res = self._run(["sh", "-c", _CAPTURE_SCRIPT, "sh", output_name], timeout=timeout_s)
        if res.returncode == EXIT_PAUSED:
            raise StagePausedError("This desktop is paused by the person at the machine. Nothing was captured.")
        if res.returncode == EXIT_TIMEOUT:
            raise StageUnavailableError(f"grim -o {output_name} produced no frame within {timeout_s:g}s")
        if res.returncode != 0:
            raise VirtualOutputError(
                f"grim -o {output_name} failed (exit {res.returncode}): "
                f"{res.stderr.decode('utf-8', 'replace').strip()[:200]}")
        if not res.stdout.startswith(PNG_MAGIC):
            raise VirtualOutputError(f"grim -o {output_name} did not return a PNG ({len(res.stdout)} bytes)")
        return res.stdout

    # -- probe -------------------------------------------------------------
    def probe_pipewire_portal(self) -> PipeWireProbe:
        """One read-only shell command: is PipeWire, the Hyprland portal and libei there?"""
        res = self._run(["sh", "-c", _PROBE_SCRIPT], timeout=20.0)
        if res.returncode != 0 and not res.stdout:
            raise VirtualOutputError(
                f"probe failed (exit {res.returncode}): {res.stderr.decode('utf-8', 'replace').strip()[:200]}")
        return parse_pipewire_probe(res.stdout.decode("utf-8", "replace"))

    # -- pin ---------------------------------------------------------------
    def pin_window_to_stage(self, window_address: str, handle: VirtualStageHandle) -> VirtualStageHandle:
        """
        Move one window onto the stage without following it: Lua `window.move({ follow = false })`,
        classic `movetoworkspacesilent`. The user's focused monitor stays focused.

        The target is the workspace the stage is showing now (re-read here), not a remembered
        number. The move is verified, the window is recorded in `handle.agent_windows`, and focus
        is put back if it ended up on the stage anyway.

        To avoid the window ever flashing on the user's display, open it with the exec rule
        `[workspace <handle.workspace> silent]`; pinning afterwards is the fallback.
        """
        address = _valid_address(window_address)
        _valid_name(handle.name)
        if not _is_headless(handle.name):
            raise ValueError(f"{handle.name} is not a headless stage; refusing to move windows onto a user display")
        monitors = self.list_monitors()
        stage = next((m for m in monitors if m.name == handle.name), None)
        if stage is None:
            raise VirtualOutputError(f"stage {handle.name} no longer exists")
        self._require_unlocked(monitors, "move windows")
        clients = self._clients()
        win = next((c for c in clients if str(c.get("address") or "").lower() == address), None)
        if win is None:
            raise ValueError(f"no window with address {address}")

        target = stage.active_workspace_id or handle.workspace or handle.requested_workspace
        handle.workspace, handle.monitor_id = target, stage.id

        def on_stage(c: dict) -> bool:
            return c.get("monitor") == stage.id and (c.get("workspace") or {}).get("id") == target

        if not on_stage(win):
            focus_before = self._focus(monitors, clients)
            if not self._dispatch(
                f'hl.dsp.window.move({{ workspace = "{target}", follow = false, window = "address:{address}" }})',
                f"movetoworkspacesilent {target},address:{address}",
            ):
                raise VirtualOutputError(f"Hyprland refused to move {address} to workspace {target}")
            after_clients = self._clients()
            moved = next((c for c in after_clients if str(c.get("address") or "").lower() == address), None)
            if moved is None or not on_stage(moved):
                raise VirtualOutputError(
                    f"{address} did not land on {handle.name} workspace {target} "
                    f"(it is on monitor {moved.get('monitor') if moved else '?'})")
            after = self.list_monitors()
            focused = self._focus(after, after_clients)[0]
            if focused == handle.name and focus_before[0] != handle.name:
                handle.focus_preserved = False
                # The window we moved may have been the focused one; then only the monitor can be restored.
                restored = self._restore_focus(focus_before[0], "" if focus_before[1] == address else focus_before[1])
                handle.warnings.append(f"moving {address} pulled focus onto {handle.name}; "
                                       + ("focus was put back" if restored else "focus could NOT be put back"))
            handle.warnings += self._user_state_changes(monitors, after, clients, after_clients, moved=address)
        if address not in handle.agent_windows:
            handle.agent_windows.append(address)
        self._handles[handle.name] = handle
        return handle

    # -- teardown ----------------------------------------------------------
    def teardown_virtual_output(self, handle: VirtualStageHandle, close_agent_windows: bool = False) -> bool:
        """
        Remove a pilot stage. Returns True if it was removed, False if it was already gone.

        Raises `ValueError`, before any command that changes anything, when the output is
        * not headless (`Virtual-1`, `DP-*`, `HDMI-*`, `eDP-*`),
        * headless but not the pilot's (`HEADLESS-1` on waffle is the user's desktop),
        * the only output left,
        * hosting any window the pilot did not pin there (it would be a user's window), or
        * hosting pilot windows while `close_agent_windows` is False. Hyprland moves the windows
          of a removed monitor onto another one, which would drop them on the user's screen.

        Raises `StageLockedError` when the session is locked. After removal every other monitor
        must still be there, or this raises `VirtualOutputError`.
        """
        name = _valid_name(handle.name)
        if not _is_headless(name):
            raise ValueError(f"refusing to remove {name}: it is a physical/user display, not a headless output")
        if not _is_pilot_stage(name):
            raise ValueError(
                f"refusing to remove {name}: only {PILOT_OUTPUT_PREFIX}* outputs belong to the pilot "
                "(an auto-numbered headless output can be the user's own desktop, as on waffle)")
        monitors = self.list_monitors()
        stage = next((m for m in monitors if m.name == name), None)
        if stage is None:
            self._handles.pop(name, None)
            return False
        others = [m for m in monitors if m.name != name and not m.disabled]
        if not others:
            raise ValueError(f"refusing to remove {name}: it is the only output left")

        mine = {a.lower() for a in handle.agent_windows}
        on_stage = [c for c in self._clients() if c.get("monitor") == stage.id]
        foreign = [c for c in on_stage if str(c.get("address") or "").lower() not in mine]
        if foreign:
            listing = ", ".join(f"{c.get('address')} ({str(c.get('class') or '?')[:40]})" for c in foreign[:5])
            raise ValueError(f"refusing to remove {name}: it hosts {len(foreign)} window(s) the pilot did not "
                             f"put there: {listing}")
        if on_stage and not close_agent_windows:
            raise ValueError(
                f"refusing to remove {name}: {len(on_stage)} pilot window(s) are still on it and would move to a "
                "user display. Close them first, or pass close_agent_windows=True.")
        self._require_unlocked(monitors, "remove the stage")

        for c in on_stage:
            address = _valid_address(str(c.get("address")))
            self._dispatch(f'hl.dsp.window.close({{ window = "address:{address}" }})', f"closewindow address:{address}")
        if on_stage:
            waited = 0.0
            while any(c.get("monitor") == stage.id for c in self._clients()):
                if waited >= self._settle_timeout_s:
                    raise VirtualOutputError(f"pilot windows on {name} did not close; the stage was left in place")
                self._sleep(self._poll_interval_s)
                waited += self._poll_interval_s

        res = self._run(["hyprctl", "output", "remove", name])
        if not _replied_ok(res):
            raise VirtualOutputError(f"Hyprland refused to remove {name}: {res.text[:200] or res.returncode}")
        after = self._wait_for(lambda ms: all(m.name != name for m in ms))
        if any(m.name == name for m in after):
            raise VirtualOutputError(f"Hyprland answered ok but {name} is still present")
        missing = sorted({m.name for m in others} - {m.name for m in after})
        if missing:
            raise VirtualOutputError(f"after removing {name} these outputs are gone too: {', '.join(missing)}")
        self._handles.pop(name, None)
        handle.agent_windows.clear()
        return True

    # -- lock --------------------------------------------------------------
    def lock_report(self) -> StageLockReport:
        """Lock state of the user's displays and of the stage, with what to do about it."""
        monitors = self.list_monitors()
        by_command = self._locked_by_command()
        flagged = [m for m in monitors if m.locked]
        session_locked = by_command if by_command is not None else bool(flagged)
        stages = [m for m in monitors if m.is_pilot_stage and not m.disabled]
        user_locked = session_locked or any(m.is_user_display for m in flagged)
        live_stages = [m for m in stages if m.dpms_on]
        # With an authoritative "locked", every output is covered. Per-output evidence is only
        # consulted on a Hyprland too old to say.
        usable_locked = bool(user_locked and by_command is None
                             and any(not m.locked for m in live_stages))
        stage_usable = bool(live_stages) and (not session_locked or usable_locked)
        if session_locked and not usable_locked:
            rec = "separate_compositor_or_chromium_headless_new"
            reason = ("The session lock covers every output of this compositor, including HEADLESS ones: "
                      "captures show the lock surface and no input reaches a window.")
        elif not stages:
            rec, reason = "create_stage_first", "Unlocked, but there is no pilot stage yet (ensure_virtual_output)."
        elif not live_stages:
            rec, reason = "create_stage_first", "Unlocked, but the stage is powered down (DPMS off): no frames."
        else:
            rec, reason = "native_headless_output", "Unlocked: the stage on this compositor works natively."
        return StageLockReport(
            session_locked=bool(session_locked),
            lock_source="hyprctl locked" if by_command is not None else "solitaryBlockedBy",
            user_displays_locked=bool(user_locked),
            stage_outputs=tuple(m.name for m in stages),
            stage_usable=stage_usable,
            headless_usable_while_locked=usable_locked,
            recommendation=rec,
            reason=reason,
        )

    def is_physical_locked_but_headless_usable(self) -> bool:
        """
        "The screen is locked, can the agent keep working on its background monitor?"

        On Hyprland the honest answer is no, and this returns False whenever the session is
        locked (it was False on both chocolate and waffle when probed locked on 2026-12-06):

        * `ext-session-lock-v1` (Quickshell `WlSessionLock`, hyprlock) is a lock on the
          COMPOSITOR, not on a monitor. While it is held Hyprland presents only lock surfaces on
          every output, headless ones included, and gives input to nothing else. A `HEADLESS-N`
          output of the same Hyprland is locked together with the physical screen: by protocol a
          capture can show only the lock surface, clicks and keys reach no window, and once DPMS
          is off `grim -o` gets no frame at all (measured on chocolate: 10 s, no frame).
        * Clients are not stopped. A Chromium already on the stage keeps running and still answers
          CDP, but it gets no frame callbacks, so anything waiting for a paint may stall.

        So, by situation:

        * Unlocked: a `HEADLESS-PILOT` output on the user's own Hyprland works natively. That is
          what `ensure_virtual_output` / `capture_monitor` / `pin_window_to_stage` are for.
        * Locked, and the agent must keep working: it needs a display server the lock does not
          own. Either a SEPARATE headless compositor (a second Hyprland, sway or cage on the
          headless backend, with its own WAYLAND_DISPLAY and its own lock state), or, for web
          work, Chromium `--headless=new`, which needs no compositor at all and is captured over
          CDP. `lock_report().recommendation` says which case applies.
        * Never: unlocking, or typing into, the lock screen.

        The one way this returns True is a compositor that reports lock per output with the stage
        unlocked, on a Hyprland too old to have `hyprctl locked`. The result is computed from what
        the compositor reports rather than hard-coded, so it stays right if that ever changes.
        """
        return self.lock_report().headless_usable_while_locked


# ---------------------------------------------------------------------------
# MCP tools
# ---------------------------------------------------------------------------
_HOST_PROP = {"type": "string", "description": "Omarchy desktop to act on (name or alias from omarchy_list_hosts). Default: local."}
_NAME_PROP = {"type": "string", "default": DEFAULT_OUTPUT_NAME, "pattern": "^HEADLESS-PILOT[A-Za-z0-9_.-]*$",
              "description": "Stage output name. Must start with HEADLESS-PILOT."}

VIRTUAL_OUTPUT_TOOLS = [
    {
        "name": "omarchy_stage_status",
        "description": (
            "Read-only. Lists every monitor (which are user displays, which is the pilot's background stage), "
            "says whether the session is locked, and whether the stage can be used right now. When the desktop "
            "is locked the stage is locked with it; `recommendation` then names the fallback."
        ),
        "inputSchema": {"type": "object", "properties": {"host": _HOST_PROP}},
    },
    {
        "name": "omarchy_stage_ensure",
        "description": (
            "Create (or reuse) the pilot's background monitor: a Hyprland headless output placed away from the "
            "user's displays, with its own workspace. Idempotent. Never resizes, moves or focuses a user display; "
            "anything that changed on the user's side is listed in `warnings`. Refused while the desktop is locked."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": _HOST_PROP,
                "name": _NAME_PROP,
                "width": {"type": "integer", "default": 1920, "minimum": 320, "maximum": 7680},
                "height": {"type": "integer", "default": 1200, "minimum": 200, "maximum": 4320},
                "refresh": {"type": "integer", "default": 60, "minimum": 1, "maximum": 240},
                "workspace": {"type": "integer", "default": DEFAULT_STAGE_WORKSPACE, "minimum": 1, "maximum": 9999,
                              "description": "Preferred workspace. The result's `workspace` is the one really shown."},
            },
        },
    },
    {
        "name": "omarchy_stage_pin_window",
        "description": (
            "Move one window onto the background stage silently (no focus change, the user's monitor keeps "
            "focus). The window is then counted as the pilot's. Use the address from the window list."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": _HOST_PROP,
                "name": _NAME_PROP,
                "window_address": {"type": "string", "pattern": "^(0x)?[0-9a-fA-F]{1,16}$",
                                   "description": "Hyprland window address, e.g. 0x55d0c0ffee00."},
            },
            "required": ["window_address"],
        },
    },
    {
        "name": "omarchy_stage_capture",
        "description": (
            "Screenshot of one output only (`grim -o <output>`), by default the background stage, so no pixel of a "
            "user display is included. Refused while locked, paused or powered down. The image is returned only "
            "after secret redaction; without a redactor wired in, only its size and hash come back."
        ),
        "inputSchema": {"type": "object", "properties": {"host": _HOST_PROP, "name": {**_NAME_PROP, "pattern": "^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$", "description": "Output to capture. Default: the pilot stage."}}},
    },
    {
        "name": "omarchy_stage_teardown",
        "description": (
            "Remove the pilot's background monitor. Refuses any output the pilot does not own (every physical "
            "display, and headless ones like HEADLESS-1), the last remaining output, and a stage that still holds "
            "a window the pilot did not put there. Pilot windows are closed only with close_agent_windows=true."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": _HOST_PROP,
                "name": _NAME_PROP,
                "close_agent_windows": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "omarchy_stage_probe",
        "description": (
            "Read-only readiness check of PipeWire, WirePlumber, xdg-desktop-portal-hyprland and libei on the "
            "desktop: whether a portal screencast could be negotiated and whether libei input injection is "
            "actually reachable (it needs a RemoteDesktop portal, not just the library)."
        ),
        "inputSchema": {"type": "object", "properties": {"host": _HOST_PROP}},
    },
]


def handle_tool_call(
    manager: VirtualOutputManager,
    name: str,
    arguments: dict | None = None,
    *,
    redactor: Callable[[bytes], bytes] | None = None,
) -> dict:
    """
    Run one `VIRTUAL_OUTPUT_TOOLS` call against a manager (the caller picks the manager for `host`).
    `redactor` is the CredentialGuard step for screenshots; without it no pixels are returned.
    """
    args = dict(arguments or {})
    output = args.get("name") or DEFAULT_OUTPUT_NAME
    if name == "omarchy_stage_status":
        stage = manager.get_stage(DEFAULT_OUTPUT_NAME)
        return {
            "monitors": [{**asdict(m), "is_user_display": m.is_user_display, "is_pilot_stage": m.is_pilot_stage}
                         for m in manager.list_monitors()],
            "lock": asdict(manager.lock_report()),
            "stage": stage.to_dict() if stage else None,
        }
    if name == "omarchy_stage_ensure":
        return manager.ensure_virtual_output(
            output, int(args.get("width", 1920)), int(args.get("height", 1200)), int(args.get("refresh", 60)),
            int(args.get("workspace", DEFAULT_STAGE_WORKSPACE)),
        ).to_dict()
    if name == "omarchy_stage_probe":
        return manager.probe_pipewire_portal().to_dict()
    if name == "omarchy_stage_capture":
        png = manager.capture_monitor(output)
        result = {"output": output, "raw_bytes": len(png), "raw_sha256": hashlib.sha256(png).hexdigest()}
        if redactor is None:
            return {**result, "redacted": False, "png_base64": None,
                    "note": "pixels withheld: no CredentialGuard redactor is wired to this tool"}
        return {**result, "redacted": True, "png_base64": base64.b64encode(redactor(png)).decode("ascii")}
    if name in ("omarchy_stage_pin_window", "omarchy_stage_teardown"):
        handle = manager.get_stage(output)
        if name == "omarchy_stage_teardown":
            if handle is None:
                _valid_name(output)
                return {"removed": False, "name": output, "note": "no such output"}
            return {"removed": manager.teardown_virtual_output(handle, bool(args.get("close_agent_windows"))),
                    "name": output}
        if handle is None:
            raise VirtualOutputError(f"stage {output} does not exist; call omarchy_stage_ensure first")
        return manager.pin_window_to_stage(str(args.get("window_address") or ""), handle).to_dict()
    raise ValueError(f"unknown tool: {name}")


__all__ = [
    "CommandResult", "CommandRunner", "MonitorSpec", "PipeWireProbe", "StageLockReport", "StageLockedError",
    "StagePausedError", "StageUnavailableError", "VIRTUAL_OUTPUT_TOOLS", "VirtualOutputError",
    "VirtualOutputManager", "VirtualStageHandle", "handle_tool_call", "local_runner", "parse_pipewire_probe",
    "ssh_argv", "ssh_runner",
]
