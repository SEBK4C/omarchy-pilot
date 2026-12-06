"""Native desktop primitives. Run the executor on the desktop host before serializing outcomes."""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import struct
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any

from . import worker
from .local_redact import _match_secret_rules

__all__ = [
    "ActionRequest",
    "ActionOutcome",
    "WindowInfo",
    "WaylandActionExecutor",
    "INPUT_ACTION_TOOLS",
    "execute_action",
    "build_wtype_hotkey_args",
    "interpolate_drag_points",
]

Point = tuple[int, int]
Runner = Callable[..., str | bytes | subprocess.CompletedProcess]
TargetGuard = Callable[[str, Point | None], None]


@dataclass(frozen=True)
class ActionRequest:
    action: str
    params: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class ActionOutcome:
    ok: bool
    action: str
    result: Any = field(default=None, repr=False)
    error: str | None = None
    latency_ms: float = 0.0


@dataclass(frozen=True)
class WindowInfo:
    address: str
    class_name: str
    title: str
    x: int
    y: int
    w: int
    h: int
    workspace: int | None = None
    workspace_name: str = ""
    monitor: int | None = None
    floating: bool = False
    pid: int | None = None
    initial_class: str = ""


_BUTTON_CODES = {"left": worker.BTN_LEFT, "right": worker.BTN_RIGHT, "middle": worker.BTN_MIDDLE}
_MODIFIERS = {
    "ctrl": "ctrl", "control": "ctrl",
    "shift": "shift", "alt": "alt", "altgr": "altgr",
    "super": "logo", "logo": "logo", "win": "logo", "windows": "logo",
    "meta": "logo", "cmd": "logo", "command": "logo",
    "capslock": "capslock",
}
_KEY_NAMES = {
    "enter": "Return", "return": "Return", "esc": "Escape", "escape": "Escape",
    "space": "space", "spacebar": "space", "backspace": "BackSpace",
    "del": "Delete", "delete": "Delete", "ins": "Insert", "insert": "Insert",
    "tab": "Tab", "left": "Left", "right": "Right", "up": "Up", "down": "Down",
    "home": "Home", "end": "End", "pageup": "Page_Up", "pgup": "Page_Up",
    "pagedown": "Page_Down", "pgdn": "Page_Down",
}
_KEY_PUNCTUATION = {
    "+": "plus", "-": "minus", "=": "equal", "_": "underscore", "/": "slash",
    "\\": "backslash", ".": "period", ",": "comma", ";": "semicolon", ":": "colon",
    "'": "apostrophe", '"': "quotedbl", "`": "grave", "~": "asciitilde",
    "[": "bracketleft", "]": "bracketright", "{": "braceleft", "}": "braceright",
    "!": "exclam", "@": "at", "#": "numbersign", "$": "dollar", "%": "percent",
    "^": "asciicircum", "&": "ampersand", "*": "asterisk", "(": "parenleft",
    ")": "parenright", "?": "question", "<": "less", ">": "greater", "|": "bar",
}
_ADDRESS = re.compile(r"0x[0-9a-f]+", re.I)
_WORKSPACE = re.compile(r"(?:[1-9][0-9]*|(?:name|special):[A-Za-z0-9_.-]+)")
_CLIPBOARD_ASSIGNMENT = re.compile(
    r"""["'][\w-]*(?:api[-_]?key|secret|password|passwd|token|credential)[\w-]*["']\s*:\s*["'][^"'\n]+""",
    re.I,
)
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b")
_REDACTED = "[REDACTED: possible credential]"
_MAX_DURATION_MS = 30_000
_MAX_DRAG_STEPS = 1_000
_POINTER_EXTENT = 1_000_000


def _modifier(key: str) -> str | None:
    return _MODIFIERS.get(key.strip().casefold())


def _key_name(key: str) -> str:
    if key == " ":
        return "space"
    name = key.strip()
    if name in _KEY_PUNCTUATION:
        return _KEY_PUNCTUATION[name]
    if len(name) == 1 and not name.isascii() and name.isprintable():
        return f"U{ord(name):04X}"
    if not re.fullmatch(r"[a-zA-Z0-9_]+", name):
        raise ValueError("Invalid key name")
    if len(name) == 1:
        return name.lower()
    alias = name.casefold().replace("_", "")
    if re.fullmatch(r"f[1-9][0-9]?", alias):
        return alias.upper()
    return _KEY_NAMES.get(alias, name)


def build_wtype_hotkey_args(keys: Sequence[str]) -> list[str]:
    """Build a wtype argument list, with modifiers released in reverse order."""
    if isinstance(keys, (str, bytes)) or not keys or any(not isinstance(key, str) for key in keys):
        raise ValueError("Hotkey requires a nonempty array of key names")
    mods: list[str] = []
    primary_keys: list[str] = []
    for key in keys:
        modifier = _modifier(key)
        if modifier is None:
            normalized = _key_name(key)
            if normalized not in primary_keys:
                primary_keys.append(normalized)
        elif modifier not in mods:
            mods.append(modifier)
    if len(primary_keys) == 1:
        key_args = ["-k", primary_keys[0]]
    else:
        key_args = (
            [part for key in primary_keys for part in ("-P", key)]
            + [part for key in reversed(primary_keys) for part in ("-p", key)]
        )
    return (
        [part for mod in mods for part in ("-M", mod)]
        + key_args
        + [part for mod in reversed(mods) for part in ("-m", mod)]
    )


def _point(xy: Sequence[int | float]) -> Point:
    if len(xy) != 2 or any(
        type(value) not in (int, float) or (isinstance(value, float) and not math.isfinite(value))
        for value in xy
    ):
        raise ValueError("Expected two finite pixel coordinates")
    return round(xy[0]), round(xy[1])


def interpolate_drag_points(start: Sequence[int], end: Sequence[int], steps: int) -> list[Point]:
    """Return the starting pixel followed by exactly `steps` linear motion samples."""
    if type(steps) is not int or steps < 1:
        raise ValueError("Drag steps must be a positive integer")
    x0, y0 = _point(start)
    x1, y1 = _point(end)
    return [
        (round((x0 * (steps - i) + x1 * i) / steps), round((y0 * (steps - i) + y1 * i) / steps))
        for i in range(steps + 1)
    ]


def _duration(duration_ms: int) -> None:
    if type(duration_ms) is not int or not 0 <= duration_ms <= _MAX_DURATION_MS:
        raise ValueError(f"Duration must be between 0 and {_MAX_DURATION_MS} ms")


def _button(button: str) -> str:
    if button not in _BUTTON_CODES:
        raise ValueError("Button must be left, right, or middle")
    return button


def _has_secret(text: str) -> bool:
    return bool(_match_secret_rules(text) or _CLIPBOARD_ASSIGNMENT.search(text) or _JWT.search(text))


def _lua_string(text: str) -> str:
    # JSON's quotes/backslashes are also valid Lua syntax for strings without control bytes.
    return json.dumps(text, ensure_ascii=False)


class _ActionError(RuntimeError):
    """An error with a message safe to serialize."""


class _NativePointer(worker.WaylandVirtualPointer):
    def send_button(self, button: str, pressed: bool) -> None:
        self._send(5, 2, struct.pack("<III", self._t_ms(), _BUTTON_CODES[button], int(pressed)))
        self._send(5, 4)
        self._roundtrip()

    def scroll_axes(self, delta_x: int, delta_y: int) -> None:
        self._send(5, 5, struct.pack("<I", 0))  # wheel axis source
        # Match the worker's REL_WHEEL convention for vertical scroll.
        for axis, steps in ((0, -delta_y), (1, delta_x)):
            if steps:
                self._send(5, 7, struct.pack("<IIii", self._t_ms(), axis, steps * 15 * 256, steps))
        self._send(5, 4)
        self._roundtrip()


def _output_size(monitor: dict) -> Point:
    w, h = int(monitor["width"]), int(monitor["height"])
    return (h, w) if monitor.get("transform", 0) % 2 else (w, h)


def _map_pointer(point: Point, monitor: dict, monitors: list[dict]) -> tuple[Point, tuple[float, float]]:
    """Map output-local screenshot pixels into Hyprland's global Wayland pointer space."""
    w, h = _output_size(monitor)
    if not (0 <= point[0] < w and 0 <= point[1] < h):
        raise ValueError("Pointer coordinates lie outside the monitor")
    left = min(m["x"] for m in monitors)
    top = min(m["y"] for m in monitors)
    right = max(m["x"] + _output_size(m)[0] / m["scale"] for m in monitors)
    bottom = max(m["y"] + _output_size(m)[1] / m["scale"] for m in monitors)
    x = monitor["x"] + point[0] / monitor["scale"]
    y = monitor["y"] + point[1] / monitor["scale"]
    return (
        (round((x - left) * _POINTER_EXTENT / (right - left)), round((y - top) * _POINTER_EXTENT / (bottom - top))),
        (x, y),
    )


class WaylandActionExecutor:
    """Execute actions with one persistent pointer per worker session.

    A runner receives an argv list and an `input` keyword (text or None), and may
    return text, bytes, or a CompletedProcess. An SSH runner can supply Hyprland
    commands. Clipboard actions use the host-local subprocess backend, with
    `clipboard_runner` available for an in-process test double. SSH workers
    should instantiate this class on the desktop host for clipboard and native
    pointer actions. The optional target guard checks scoped input for
    challenges using the caller's current browser or desktop context.
    """

    def __init__(
        self,
        *,
        henv: dict[str, Any] | None = None,
        runner: Runner | None = None,
        clipboard_runner: Runner | None = None,
        pointer_factory: Callable[[], Any] | None = None,
        output: str | None = None,
        target_guard: TargetGuard | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._henv = henv
        self._runner = runner
        self._clipboard_runner = clipboard_runner
        self._pointer_factory = pointer_factory
        self._output = output
        self._monitors: list[dict] = []
        self._target_guard = target_guard
        self._sleep = sleep
        self._pointer: Any = None
        self._held: set[str] = set()
        self._lock = threading.RLock()

    def __enter__(self) -> WaylandActionExecutor:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            try:
                if self._held:
                    with self._input_lock():
                        self._check_input("mouse_up")
                        for button in sorted(self._held):
                            self._release(self._pointer, button)
            except Exception:
                # Disconnect the virtual input device if a guarded release cannot run.
                pass
            finally:
                self._discard_pointer()

    def _discard_pointer(self) -> None:
        pointer, self._pointer = self._pointer, None
        self._held.clear()
        if pointer is not None:
            pointer.close()

    def _desktop(self) -> dict[str, Any]:
        if self._henv is None:
            self._henv = worker.discover_hypr_env()
            if all(os.environ.get(key) for key in ("XDG_RUNTIME_DIR", "WAYLAND_DISPLAY", "HYPRLAND_INSTANCE_SIGNATURE")):
                for key in ("XDG_RUNTIME_DIR", "WAYLAND_DISPLAY", "HYPRLAND_INSTANCE_SIGNATURE"):
                    self._henv[key] = os.environ[key]
        return self._henv

    def _get_pointer(self) -> Any:
        if self._pointer is None:
            if self._pointer_factory is not None:
                self._pointer = self._pointer_factory()
            else:
                if self._runner is not None:
                    raise _ActionError("Native pointer actions must execute on the desktop host")
                self._pointer = _NativePointer(self._desktop(), _POINTER_EXTENT, _POINTER_EXTENT)
        return self._pointer

    def _run_local(self, args: list[str], *, input: str | None) -> subprocess.CompletedProcess:
        henv = self._desktop()
        env_vars = {
            key: henv[key] for key in ("XDG_RUNTIME_DIR", "WAYLAND_DISPLAY", "HYPRLAND_INSTANCE_SIGNATURE")
        }
        is_copy = args == _COPY_ARGS
        if henv.get("need_sudo"):
            args = ["sudo", "-n", "-u", henv["user"], "env", *(f"{k}={v}" for k, v in env_vars.items()), *args]
        # wl-copy forks an owner that outlives the command. Do not pipe its output.
        env = {**os.environ, **env_vars}
        env.pop("WAYLAND_SOCKET", None)
        return subprocess.run(
            args, input=input.encode("utf-8") if input is not None else None,
            stdin=subprocess.DEVNULL if input is None else None,
            stdout=subprocess.DEVNULL if is_copy else subprocess.PIPE,
            stderr=subprocess.DEVNULL, env=env, timeout=(_MAX_DURATION_MS / 1000) + 5,
        )

    def _run(self, args: list[str], *, input: str | None = None, clipboard: bool = False) -> str:
        runner = self._runner
        if clipboard:
            if self._runner is not None and self._clipboard_runner is None:
                raise _ActionError("Clipboard actions must execute on the desktop host")
            runner = self._clipboard_runner
        try:
            output = (runner or self._run_local)(args, input=input)
            if isinstance(output, subprocess.CompletedProcess):
                if output.returncode:
                    raise _ActionError(f"{args[0]} exited with status {output.returncode}")
                output = output.stdout or ""
            return output.decode("utf-8") if isinstance(output, bytes) else output
        except subprocess.TimeoutExpired:
            raise _ActionError(f"{args[0]} timed out") from None
        except subprocess.CalledProcessError as exc:
            raise _ActionError(f"{args[0]} exited with status {exc.returncode}") from None
        except OSError:
            raise _ActionError(f"Could not run {args[0]}") from None
        except UnicodeError:
            raise _ActionError(f"{args[0]} returned invalid text") from None

    def _check_desktop(self) -> None:
        if self._runner is None:
            henv = self._desktop()
            worker.require_not_paused(henv)
            monitors = worker.hypr(henv, "monitors", as_json=True)
        else:
            monitors = json.loads(self._run(["hyprctl", "monitors", "-j"]))
        if not isinstance(monitors, list) or not monitors or any(
            not isinstance(m, dict) or not isinstance(m.get("solitaryBlockedBy"), list) for m in monitors
        ):
            raise _ActionError("Could not check the desktop lock state")
        if any(
            str(blocker).upper() == "LOCK"
            for m in monitors for blocker in m["solitaryBlockedBy"]
        ):
            raise worker.LockedError("Desktop is locked")
        self._monitors = monitors

    def _check_input(self, action: str, point: Point | None = None) -> None:
        self._check_desktop()
        if self._target_guard is not None:
            self._target_guard(action, point)

    @contextmanager
    def _input_lock(self) -> Iterator[None]:
        with self._lock:
            cross_worker = worker.pointer_lock(self._desktop()) if self._runner is None else nullcontext()
            with cross_worker:
                yield

    def _move(self, pointer: Any, point: Point) -> tuple[float, float] | None:
        if self._pointer_factory is not None:
            pointer.move(*point)
            return None
        monitors = [m for m in self._monitors if not m.get("disabled") and m.get("mirrorOf") in (None, "", "none")]
        if not monitors:
            raise _ActionError("No active Hyprland monitors")
        if self._output is None:
            self._output = next((m for m in monitors if m.get("focused")), monitors[0])["name"]
        monitor = next((m for m in monitors if m["name"] == self._output), None)
        if monitor is None:
            raise _ActionError("The target monitor is unavailable")
        mapped, logical = _map_pointer(point, monitor, monitors)
        pointer.move(*mapped)
        return logical

    def _verify_cursor(self, logical: tuple[float, float] | None) -> None:
        if logical is not None:
            actual = worker.cursor_logical(self._desktop())
            if any(abs(a - b) > 3 for a, b in zip(actual, logical)):
                raise _ActionError("Cursor did not reach the target")

    def _release(self, pointer: Any, button: str) -> None:
        try:
            self._check_desktop()
            pointer.send_button(button, False)
        except Exception:
            self._discard_pointer()
            raise
        self._held.discard(button)

    def _press(self, pointer: Any, button: str) -> None:
        if button in self._held:
            raise _ActionError("Mouse button is already held")
        try:
            pointer.send_button(button, True)
        except Exception:
            self._discard_pointer()
            raise
        self._held.add(button)

    def _click(self, action: str, x: int, y: int, button: str, count: int) -> None:
        point = _point((x, y))
        button = _button(button)
        with self._input_lock():
            self._check_input(action, point)
            pointer = self._get_pointer()
            logical = self._move(pointer, point)
            for index in range(count):
                if index:
                    self._sleep(0.014)
                    self._check_input(action, point)
                self._verify_cursor(logical)
                self._press(pointer, button)
                try:
                    self._sleep(0.012)
                finally:
                    self._release(pointer, button)

    def click(self, x: int, y: int, button: str = "left") -> None:
        self._click("click", x, y, button, 1)

    def double_click(self, x: int, y: int, button: str = "left") -> None:
        self._click("double_click", x, y, button, 2)

    def triple_click(self, x: int, y: int, button: str = "left") -> None:
        self._click("triple_click", x, y, button, 3)

    def right_click(self, x: int, y: int) -> None:
        self._click("right_click", x, y, "right", 1)

    def middle_click(self, x: int, y: int) -> None:
        self._click("middle_click", x, y, "middle", 1)

    def hover(self, x: int, y: int) -> None:
        point = _point((x, y))
        with self._input_lock():
            self._check_input("hover", point)
            pointer = self._get_pointer()
            self._move(pointer, point)

    def mouse_down(self, x: int | None = None, y: int | None = None, button: str = "left") -> None:
        button = _button(button)
        point = None if x is None and y is None else _point((x, y))
        with self._input_lock():
            self._check_input("mouse_down", point)
            pointer = self._get_pointer()
            if point is not None:
                self._verify_cursor(self._move(pointer, point))
            self._press(pointer, button)

    def mouse_up(self, x: int | None = None, y: int | None = None, button: str = "left") -> None:
        button = _button(button)
        with self._input_lock():
            if button not in self._held:
                raise _ActionError("Mouse button is not held by this executor")
            pointer = self._get_pointer()
            try:
                point = None if x is None and y is None else _point((x, y))
                self._check_input("mouse_up", point)
                if point is not None:
                    self._verify_cursor(self._move(pointer, point))
            except Exception:
                self._discard_pointer()
                raise
            self._release(pointer, button)

    def drag_and_drop(
        self, from_xy: Sequence[int], to_xy: Sequence[int], steps: int = 12,
        duration_ms: int = 220, button: str = "left",
    ) -> None:
        _duration(duration_ms)
        if type(steps) is not int or not 1 <= steps <= _MAX_DRAG_STEPS:
            raise ValueError(f"Drag steps must be between 1 and {_MAX_DRAG_STEPS}")
        button = _button(button)
        start, *points = interpolate_drag_points(from_xy, to_xy, steps)
        with self._input_lock():
            self._check_input("drag_and_drop", start)
            pointer = self._get_pointer()
            self._verify_cursor(self._move(pointer, start))
            self._press(pointer, button)
            try:
                started = time.monotonic()
                interval = duration_ms / (1000 * steps)
                for index, point in enumerate(points, start=1):
                    delay = (started + index * interval) - time.monotonic()
                    if delay > 0:
                        self._sleep(delay)
                    try:
                        self._check_input("drag_and_drop", point)
                    except Exception:
                        self._discard_pointer()
                        raise
                    self._move(pointer, point)
            finally:
                if button in self._held:
                    self._release(pointer, button)

    def scroll(self, x: int, y: int, delta_x: int = 0, delta_y: int = 0) -> None:
        point = _point((x, y))
        if any(type(delta) is not int or abs(delta) > 2**31 // (15 * 256) for delta in (delta_x, delta_y)):
            raise ValueError("Scroll deltas must be signed integer wheel steps within range")
        if not (delta_x or delta_y):
            return
        with self._input_lock():
            self._check_input("scroll", point)
            pointer = self._get_pointer()
            self._verify_cursor(self._move(pointer, point))
            pointer.scroll_axes(delta_x, delta_y)

    def _keyboard(self, action: str, args: list[str], *, text: str | None = None) -> None:
        with self._input_lock():
            self._check_input(action)
            self._run(["wtype", *args], input=text)

    def type_text(self, text: str) -> None:
        if not isinstance(text, str) or "\0" in text:
            raise ValueError("Expected text without NUL characters")
        if text:
            self._keyboard("type_text", ["-"], text=text)

    def hotkey(self, keys: list[str]) -> None:
        self._keyboard("hotkey", build_wtype_hotkey_args(keys))

    def hold_key(self, key: str, duration_ms: int) -> None:
        _duration(duration_ms)
        modifier = _modifier(key)
        down, up = ("-M", "-m") if modifier else ("-P", "-p")
        name = modifier or _key_name(key)
        self._keyboard("hold_key", [down, name, "-s", str(duration_ms), up, name])

    def clipboard_read(self, screen_secrets: bool = True) -> str:
        """Return text from the clipboard with credential screening always enabled."""
        text = self._run(["wl-paste", "--no-newline", "--type", "text"], clipboard=True)
        return _REDACTED if _has_secret(text) else text

    def clipboard_write(self, text: str, screen_secrets: bool = True) -> None:
        """Write text on stdin. Reject suspected credentials before invoking wl-copy."""
        if not isinstance(text, str):
            raise ValueError("Expected clipboard text")
        if _has_secret(text):
            raise _ActionError("Clipboard write blocked by local credential screening")
        self._run(_COPY_ARGS.copy(), input=text, clipboard=True)

    def window_list(self) -> list[WindowInfo]:
        try:
            clients = json.loads(self._run(["hyprctl", "clients", "-j"]))
            if not isinstance(clients, list):
                raise TypeError
            windows = []
            for client in clients:
                address = client["address"]
                if not _ADDRESS.fullmatch(address):
                    raise ValueError
                x, y = client["at"]
                w, h = client["size"]
                workspace = client.get("workspace") or {}
                windows.append(WindowInfo(
                    address, client.get("class", ""), client.get("title", ""),
                    int(x), int(y), int(w), int(h),
                    workspace=workspace.get("id"), workspace_name=workspace.get("name", ""),
                    monitor=client.get("monitor"), floating=bool(client.get("floating")),
                    pid=client.get("pid"), initial_class=client.get("initialClass", ""),
                ))
            return windows
        except (AttributeError, KeyError, TypeError, ValueError):
            raise _ActionError("Invalid Hyprland clients response") from None

    def _find_window(self, match: str) -> WindowInfo:
        needle = match.strip().casefold()
        if not needle:
            raise ValueError("Window match must be nonempty")
        windows = self.window_list()
        if needle.startswith("address:") or _ADDRESS.fullmatch(needle):
            matches = [w for w in windows if w.address.casefold() == needle.removeprefix("address:")]
        else:
            def window_names(window: WindowInfo) -> tuple[str, str, str]:
                return window.title.casefold(), window.class_name.casefold(), window.initial_class.casefold()

            names = [(window, window_names(window)) for window in windows]
            matches = [window for window, fields in names if needle in fields]
            if not matches:
                matches = [window for window, fields in names if any(needle in field for field in fields)]
        if len(matches) != 1:
            raise _ActionError("Window match is ambiguous" if matches else "No matching window")
        return matches[0]

    def _dispatch(self, lua: str, legacy: list[str], *, operation: str) -> None:
        reply = self._run(["hyprctl", "dispatch", lua])
        if reply.strip().lower() == "ok":
            return
        if not re.search(r"invalid dispatcher|unknown dispatcher|invalid dispatch", reply, re.I):
            raise _ActionError(f"Hyprland refused to {operation}")
        if self._run(["hyprctl", "dispatch", *legacy]).strip().lower() != "ok":
            raise _ActionError(f"Hyprland refused to {operation}")

    def window_focus(self, match: str) -> WindowInfo:
        with self._input_lock():
            window = self._find_window(match)
            self._check_input("window_focus")
            target = f"address:{window.address}"
            self._dispatch(f'hl.dsp.focus({{ window = "{target}" }})', ["focuswindow", target], operation="focus window")
            return window

    def window_move_resize(self, match: str, x: int, y: int, w: int, h: int) -> None:
        if any(type(n) is not int for n in (x, y, w, h)) or w <= 0 or h <= 0:
            raise ValueError("Window geometry requires integer coordinates and positive sizes")
        with self._input_lock():
            window = self._find_window(match)
            self._check_input("window_move_resize")
            target = f"address:{window.address}"
            if not window.floating:
                self._dispatch(
                    f'hl.dsp.window.float({{ action = "set", window = "{target}" }})',
                    ["setfloating", target], operation="float window",
                )
            self._dispatch(
                f'hl.dsp.window.move({{ x = {x}, y = {y}, relative = false, window = "{target}" }})',
                ["movewindowpixel", f"exact {x} {y},{target}"], operation="move window",
            )
            self._dispatch(
                f'hl.dsp.window.resize({{ x = {w}, y = {h}, relative = false, window = "{target}" }})',
                ["resizewindowpixel", f"exact {w} {h},{target}"], operation="resize window",
            )

    def launch_app(self, command: str, workspace: int | str | None = None) -> None:
        """Launch a caller-authorized executable and arguments on a Hyprland workspace."""
        if not isinstance(command, str) or any(ord(char) < 32 or ord(char) == 127 for char in command):
            raise ValueError("Invalid app command")
        try:
            argv = shlex.split(command)
        except ValueError:
            raise ValueError("Invalid app command quoting") from None
        if not argv or not argv[0] or argv[0].startswith(("-", "[")):
            raise ValueError("An app executable is required")
        app = shlex.join(argv)
        lua = f"hl.dsp.exec_cmd({_lua_string(app)})"
        if workspace is not None:
            ws = str(workspace)
            if not _WORKSPACE.fullmatch(ws):
                raise ValueError("Invalid workspace selector")
            lua = f"hl.dsp.exec_cmd({_lua_string(app)}, {{ workspace = {_lua_string(ws + ' silent')} }})"
            app = f"[workspace {ws} silent] {app}"
        with self._input_lock():
            self._check_input("launch_app")
            self._dispatch(lua, ["exec", app], operation="launch app")

    def execute(self, req: ActionRequest) -> ActionOutcome:
        """Dispatch a named action and sanitize failures before they leave the host."""
        start = time.perf_counter()
        error = None
        result = None
        try:
            if req.action not in _ACTION_NAMES:
                raise _ActionError("Unknown desktop action")
            result = getattr(self, req.action)(**req.params)
        except _ActionError as exc:
            error = str(exc)
        except worker.PausedError:
            error = "Desktop is paused"
        except worker.LockedError:
            error = "Desktop is locked"
        except (TypeError, ValueError):
            error = "Invalid action arguments or desktop response"
        except Exception as exc:
            # The runner/target probe can include command arguments, keys, or stdout in exceptions.
            error = f"Desktop action failed ({type(exc).__name__})"
        return ActionOutcome(error is None, req.action, result, error, (time.perf_counter() - start) * 1000)


def execute_action(
    req: ActionRequest, executor: WaylandActionExecutor | None = None, **executor_options: Any,
) -> ActionOutcome:
    """Execute an action. Pass a persistent executor for separate mouse-down/up calls."""
    if executor is not None:
        if executor_options:
            raise TypeError("Pass either an executor or executor options")
        return executor.execute(req)
    if req.action in {"mouse_down", "mouse_up"}:
        return ActionOutcome(False, req.action, error="Mouse down/up requires a persistent executor")
    with WaylandActionExecutor(**executor_options) as local:
        return local.execute(req)


_COPY_ARGS = ["wl-copy", "--type", "text/plain;charset=utf-8"]
_PIXEL = {"type": "integer"}
_XY = {"x": _PIXEL, "y": _PIXEL}
_POS = {"type": "array", "items": _PIXEL, "minItems": 2, "maxItems": 2}
_TEXT = {"type": "string"}
_MATCH = {"type": "string", "minLength": 1}
_BUTTON = {"type": "string", "enum": list(_BUTTON_CODES), "default": "left"}
_DURATION = {"type": "integer", "minimum": 0, "maximum": _MAX_DURATION_MS}


def _tool(name: str, description: str, properties: dict, *required: str) -> dict:
    schema: dict[str, Any] = {
        "type": "object", "properties": {"host": _TEXT, **properties}, "additionalProperties": False,
    }
    if required:
        schema["required"] = list(required)
    return {"name": f"omarchy_{name}", "description": description, "inputSchema": schema}


INPUT_ACTION_TOOLS = [
    _tool("click", "Click at screenshot pixel coordinates.", {**_XY, "button": _BUTTON}, "x", "y"),
    _tool("double_click", "Double-click at screenshot pixel coordinates.", {**_XY, "button": _BUTTON}, "x", "y"),
    _tool("triple_click", "Triple-click at screenshot pixel coordinates.", {**_XY, "button": _BUTTON}, "x", "y"),
    _tool("right_click", "Right-click at screenshot pixel coordinates.", _XY, "x", "y"),
    _tool("middle_click", "Middle-click at screenshot pixel coordinates.", _XY, "x", "y"),
    _tool("hover", "Move the pointer to screenshot pixel coordinates.", _XY, "x", "y"),
    _tool("mouse_down", "Hold a button within the current worker session.", {**_XY, "button": _BUTTON}),
    _tool("mouse_up", "Release a button held by this worker session.", {**_XY, "button": _BUTTON}),
    _tool("drag_and_drop", "Drag between screenshot pixel coordinates.", {
        "from_xy": _POS, "to_xy": _POS, "button": _BUTTON,
        "steps": {"type": "integer", "minimum": 1, "maximum": _MAX_DRAG_STEPS, "default": 12},
        "duration_ms": {**_DURATION, "default": 220},
    }, "from_xy", "to_xy"),
    _tool("scroll", "Scroll wheel steps at a point. Negative vertical steps scroll down and positive horizontal steps scroll right.", {
        **_XY, "delta_x": {**_PIXEL, "default": 0}, "delta_y": {**_PIXEL, "default": 0},
    }, "x", "y"),
    _tool("type_text", "Type text in the focused window.", {"text": _TEXT}, "text"),
    _tool("hotkey", "Send a keyboard chord.", {
        "keys": {"type": "array", "items": _TEXT, "minItems": 1},
    }, "keys"),
    _tool("hold_key", "Hold a key for a duration in milliseconds.", {"key": _TEXT, "duration_ms": _DURATION}, "key", "duration_ms"),
    _tool("clipboard_read", "Read clipboard text with local credential screening.", {}),
    _tool("clipboard_write", "Write clipboard text after local credential screening.", {"text": _TEXT}, "text"),
    _tool("window_list", "List Hyprland windows and geometry.", {}),
    _tool("window_focus", "Focus a window by address, title, or class.", {"match": _MATCH}, "match"),
    _tool("window_move_resize", "Move and resize a window in logical compositor coordinates.", {
        "match": _MATCH, **_XY, "w": {**_PIXEL, "minimum": 1}, "h": {**_PIXEL, "minimum": 1},
    }, "match", "x", "y", "w", "h"),
    _tool("launch_app", "Launch an approved executable and arguments, optionally on a workspace.", {
        "command": _TEXT, "workspace": {"type": ["integer", "string"]},
    }, "command"),
]
_ACTION_NAMES = frozenset(tool["name"].removeprefix("omarchy_") for tool in INPUT_ACTION_TOOLS)
