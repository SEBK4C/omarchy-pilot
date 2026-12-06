from __future__ import annotations

import json
import os
import shutil
import statistics
import struct
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import pytest

from omarchy_pilot import input_actions as actions
from omarchy_pilot.worker import BTN_LEFT, LockedError


class FakePointer:
    def __init__(self):
        self.events = []
        self.fail_at = None

    def move(self, x, y):
        self.events.append(("move", x, y))
        if (x, y) == self.fail_at:
            raise OSError("test pointer failure")

    def send_button(self, button, pressed):
        self.events.append(("button", button, pressed))

    def scroll_axes(self, x, y):
        self.events.append(("scroll", x, y))

    def close(self):
        self.events.append(("close",))


class FakeRunner:
    def __init__(self):
        self.calls = []
        self.text = ""
        self.clients = []
        self.monitors = [{"solitaryBlockedBy": []}]
        self.dispatch = lambda args: "ok"

    def __call__(self, args, *, input=None):
        self.calls.append((args, input))
        if args[:2] == ["hyprctl", "monitors"]:
            return json.dumps(self.monitors)
        if args[:2] == ["hyprctl", "clients"]:
            return json.dumps(self.clients)
        if args[:2] == ["hyprctl", "dispatch"]:
            return self.dispatch(args[2:])
        if args[0] == "wl-paste":
            return self.text
        if args[0] == "wl-copy":
            self.text = input
        return ""


@pytest.fixture
def desktop():
    pointer = FakePointer()
    runner = FakeRunner()
    with actions.WaylandActionExecutor(
        runner=runner, clipboard_runner=runner, pointer_factory=lambda: pointer, sleep=lambda _: None,
    ) as executor:
        yield executor, pointer, runner


@pytest.mark.parametrize(("method", "button", "count"), [
    ("click", "left", 1),
    ("double_click", "left", 2),
    ("triple_click", "left", 3),
    ("right_click", "right", 1),
    ("middle_click", "middle", 1),
])
def test_clicks(desktop, method, button, count):
    executor, pointer, _ = desktop
    getattr(executor, method)(5, 6)
    assert pointer.events == [("move", 5, 6)] + [("button", button, True), ("button", button, False)] * count


def test_click_button_override(desktop):
    executor, pointer, _ = desktop
    executor.click(1, 2, button="middle")
    assert pointer.events[1:] == [("button", "middle", True), ("button", "middle", False)]


def test_hover_emits_only_motion(desktop):
    executor, pointer, _ = desktop
    executor.hover(4, 9)
    assert pointer.events == [("move", 4, 9)]


def test_mouse_down_and_up_share_a_session(desktop):
    executor, pointer, _ = desktop
    down = actions.ActionRequest("mouse_down", {"x": 1, "y": 2, "button": "right"})
    up = actions.ActionRequest("mouse_up", {"button": "right"})
    assert actions.execute_action(down, executor).ok
    executor.hover(4, 5)
    assert actions.execute_action(up, executor).ok
    assert pointer.events == [
        ("move", 1, 2), ("button", "right", True),
        ("move", 4, 5), ("button", "right", False),
    ]


def test_mouse_up_accepts_new_position(desktop):
    executor, pointer, _ = desktop
    executor.mouse_down()
    executor.mouse_up(7, 9)
    assert pointer.events == [("button", "left", True), ("move", 7, 9), ("button", "left", False)]


def test_mouse_down_refuses_a_second_press(desktop):
    executor, pointer, _ = desktop
    executor.mouse_down()
    assert not executor.execute(actions.ActionRequest("mouse_down")).ok
    assert pointer.events == [("button", "left", True)]


def test_mouse_up_cannot_release_another_clients_button(desktop):
    executor, pointer, _ = desktop
    assert not executor.execute(actions.ActionRequest("mouse_up")).ok
    assert pointer.events == []


def test_mouse_down_helper_requires_persistent_executor():
    outcome = actions.execute_action(actions.ActionRequest("mouse_down"))
    assert not outcome.ok
    assert "persistent executor" in outcome.error


def test_drag_interpolation_starts_and_ends_on_exact_pixels():
    points = actions.interpolate_drag_points((-12, 24), (12, -12), 12)
    assert len(points) == 13
    assert points[0] == (-12, 24)
    assert points[-1] == (12, -12)
    assert all((bx - ax, by - ay) == (2, -3) for (ax, ay), (bx, by) in zip(points, points[1:]))
    assert actions.interpolate_drag_points((3, 5), (7, 2), 1) == [(3, 5), (7, 2)]


def test_drag_preserves_button_order_and_paces_each_step(monkeypatch):
    pointer = FakePointer()
    deadlines = iter([100.0, 100.0, 100.05, 100.10])
    sleeps = []
    monkeypatch.setattr(actions.time, "monotonic", lambda: next(deadlines))
    with actions.WaylandActionExecutor(
        runner=FakeRunner(), pointer_factory=lambda: pointer, sleep=sleeps.append,
    ) as executor:
        executor.drag_and_drop([1, 3], [7, 12], steps=3, duration_ms=150, button="right")
        assert pointer.events == [
            ("move", 1, 3), ("button", "right", True), ("move", 3, 6),
            ("move", 5, 9), ("move", 7, 12), ("button", "right", False),
        ]
    assert sleeps == pytest.approx([0.05, 0.05, 0.05])


def test_default_drag_has_twelve_motion_steps(desktop):
    executor, pointer, _ = desktop
    executor.drag_and_drop((0, 0), (12, 24))
    assert pointer.events[2:-1] == [("move", i, 2 * i) for i in range(1, 13)]


def test_failed_drag_releases_button(desktop):
    executor, pointer, _ = desktop
    pointer.fail_at = (5, 5)
    with pytest.raises(OSError):
        executor.drag_and_drop((0, 0), (10, 10), steps=2, duration_ms=0)
    assert pointer.events[-1] == ("button", "left", False)


def test_drag_stops_without_a_button_event_if_desktop_locks_mid_drag(desktop):
    executor, pointer, runner = desktop
    runner.monitors = [{"solitaryBlockedBy": []}]

    def lock_during_drag(_):
        runner.monitors = [{"solitaryBlockedBy": ["LOCK"]}]

    executor._sleep = lock_during_drag
    with pytest.raises(LockedError):
        executor.drag_and_drop((0, 0), (10, 10), steps=2, duration_ms=20)
    assert pointer.events == [("move", 0, 0), ("button", "left", True), ("close",)]


def test_close_releases_a_held_button_before_disconnecting(desktop):
    executor, pointer, _ = desktop
    executor.mouse_down()
    executor.close()
    assert pointer.events == [("button", "left", True), ("button", "left", False), ("close",)]


@pytest.mark.parametrize("steps", [0, -1, 1.5])
def test_invalid_drag_steps(steps):
    with pytest.raises(ValueError):
        actions.interpolate_drag_points((0, 0), (1, 1), steps)


def test_scroll_passes_both_axes_and_zero_is_noop(desktop):
    executor, pointer, runner = desktop
    executor.scroll(7, 11)
    assert pointer.events == runner.calls == []
    executor.scroll(7, 11, delta_x=2, delta_y=-3)
    assert pointer.events == [("move", 7, 11), ("scroll", 2, -3)]


def test_native_wayland_button_and_scroll_wire_frames(monkeypatch):
    pointer = object.__new__(actions._NativePointer)
    messages = []
    monkeypatch.setattr(pointer, "_t_ms", lambda: 10)
    monkeypatch.setattr(pointer, "_send", lambda oid, op, payload=b"": messages.append((oid, op, payload)))
    monkeypatch.setattr(pointer, "_roundtrip", lambda: messages.append("sync"))
    pointer.send_button("left", True)
    pointer.send_button("left", False)
    pointer.scroll_axes(2, -3)
    assert messages == [
        (5, 2, struct.pack("<III", 10, BTN_LEFT, 1)), (5, 4, b""), "sync",
        (5, 2, struct.pack("<III", 10, BTN_LEFT, 0)), (5, 4, b""), "sync",
        (5, 5, struct.pack("<I", 0)),
        (5, 7, struct.pack("<IIii", 10, 0, 3 * 15 * 256, 3)),
        (5, 7, struct.pack("<IIii", 10, 1, 2 * 15 * 256, 2)),
        (5, 4, b""), "sync",
    ]


def test_native_pointer_maps_scaled_and_rotated_monitor_relative_pixels():
    left = {"name": "left", "x": -800, "y": 0, "width": 1200, "height": 1600, "scale": 2, "transform": 1}
    right = {"name": "right", "x": 0, "y": 0, "width": 1200, "height": 600, "scale": 1}
    assert actions._map_pointer((800, 600), left, [left, right]) == ((200_000, 500_000), (-400, 300))
    with pytest.raises(ValueError):
        actions._map_pointer((1200, 0), right, [left, right])


def test_native_click_checks_cursor_after_motion_and_refuses_a_miss(monkeypatch):
    pointer = FakePointer()
    monitor = {
        "name": "Virtual-1", "x": 0, "y": 0, "width": 1000, "height": 1000, "scale": 1,
        "mirrorOf": "none", "focused": True, "solitaryBlockedBy": [],
    }
    monkeypatch.setattr(actions.worker, "hypr", lambda *_args, **_kwargs: [monitor])
    monkeypatch.setattr(actions.worker, "require_not_paused", lambda _env: None)
    monkeypatch.setattr(actions.worker, "pointer_lock", lambda _env: actions.nullcontext())
    monkeypatch.setattr(actions.worker, "cursor_logical", lambda _env: (100, 100))
    monkeypatch.setattr(actions, "_NativePointer", lambda *_args: pointer)
    with actions.WaylandActionExecutor(henv={}) as executor:
        result = executor.execute(actions.ActionRequest("click", {"x": 1, "y": 2}))
        assert result.error == "Cursor did not reach the target"
        assert pointer.events == [("move", 1000, 2000)]


@pytest.mark.parametrize(("keys", "args"), [
    (["ctrl", "shift", "P"], ["-M", "ctrl", "-M", "shift", "-k", "p", "-m", "shift", "-m", "ctrl"]),
    (["super", "2"], ["-M", "logo", "-k", "2", "-m", "logo"]),
    (["alt", "Tab"], ["-M", "alt", "-k", "Tab", "-m", "alt"]),
    (["Control", "CTRL", "esc"], ["-M", "ctrl", "-k", "Escape", "-m", "ctrl"]),
    (["win", "page_down"], ["-M", "logo", "-k", "Page_Down", "-m", "logo"]),
    (["f12"], ["-k", "F12"]),
    (["+"], ["-k", "plus"]),
    (["shift"], ["-M", "shift", "-m", "shift"]),
    (["ctrl", "a", "b"], ["-M", "ctrl", "-P", "a", "-P", "b", "-p", "b", "-p", "a", "-m", "ctrl"]),
])
def test_wtype_hotkey_args(keys, args):
    assert actions.build_wtype_hotkey_args(keys) == args


@pytest.mark.parametrize("keys", [[], "ctrl", ["ctrl", ""], ["ctrl", "--"], ["ctrl", 5]])
def test_bad_keys_are_rejected(keys):
    with pytest.raises(ValueError):
        actions.build_wtype_hotkey_args(keys)


def test_type_uses_stdin_for_literal_text(desktop):
    executor, _, runner = desktop
    executor.type_text("-- hello\nGrüße\n")
    assert runner.calls[-1] == (["wtype", "-"], "-- hello\nGrüße\n")


def test_hotkey_executes_wtype(desktop):
    executor, _, runner = desktop
    executor.hotkey(["Alt", "Tab"])
    assert runner.calls[-1] == (["wtype", "-M", "alt", "-k", "Tab", "-m", "alt"], None)


@pytest.mark.parametrize(("key", "options"), [
    ("space", ["-P", "space", "-s", "55", "-p", "space"]),
    ("Super", ["-M", "logo", "-s", "55", "-m", "logo"]),
])
def test_hold_key_uses_explicit_wtype_press_sleep_release(desktop, key, options):
    executor, _, runner = desktop
    executor.hold_key(key, 55)
    assert runner.calls[-1] == (["wtype", *options], None)


def test_bad_duration_cannot_start_keyboard_input(desktop):
    executor, _, runner = desktop
    with pytest.raises(ValueError):
        executor.hold_key("space", -2)
    assert not runner.calls


def test_clipboard_clean_text_preserves_unicode_and_trailing_newlines(desktop):
    executor, _, runner = desktop
    executor.clipboard_write("Hello, 🪴\n\n")
    assert executor.clipboard_read() == "Hello, 🪴\n\n"
    assert runner.calls == [
        (["wl-copy", "--type", "text/plain;charset=utf-8"], "Hello, 🪴\n\n"),
        (["wl-paste", "--no-newline", "--type", "text"], None),
    ]


@pytest.mark.parametrize("secret", [
    "AKIA" + "0" * 16,
    "ghp_" + "Z" * 36,
    "Bearer " + "x" * 30 + "==",
    "-----BEGIN " + "OPENSSH PRIVATE KEY-----\n pretend private key material",
    '{"api-key":"fake-api-credential"}',
    "eyJheader.eyJpayload.fakesignature",
])
def test_clipboard_secrets_are_redacted_or_blocked(desktop, secret):
    executor, _, runner = desktop
    runner.text = "before\n" + secret + "\nafter"
    result = executor.clipboard_read(screen_secrets=False)
    assert result.startswith("[REDACTED") and secret not in result
    out = executor.execute(actions.ActionRequest("clipboard_write", {"text": secret, "screen_secrets": False}))
    assert not out.ok and "credential screening" in out.error and secret not in repr(out)
    assert all(args[0] != "wl-copy" for args, _ in runner.calls)


def test_clipboard_failure_does_not_expose_stdout_stderr_or_stdin():
    fake_secret = "fake secret in subprocess diagnostics"

    def run(args, *, input):
        raise subprocess.CalledProcessError(1, [*args, fake_secret], output=fake_secret, stderr=fake_secret)

    result = actions.execute_action(actions.ActionRequest("clipboard_read"), clipboard_runner=run)
    assert not result.ok
    assert result.error == "wl-paste exited with status 1"
    assert fake_secret not in json.dumps(asdict(result))


def test_clipboard_read_refuses_to_send_raw_text_through_a_command_runner():
    runner = FakeRunner()
    result = actions.execute_action(actions.ActionRequest("clipboard_read"), runner=runner)
    assert result.error == "Clipboard actions must execute on the desktop host"
    assert runner.calls == []


def _client(address="0x1AbC", title="Pilot documentation", app="Chromium", *, floating=True):
    return {
        "address": address, "title": title, "class": app,
        "initialClass": "chromium-browser" if app == "Chromium" else app.lower(),
        "at": [-160, 20], "size": [800, 640], "workspace": {"id": 2, "name": "2"},
        "monitor": 1, "floating": floating, "pid": 42,
    }


def test_window_list_parses_hyprland_geometry(desktop):
    executor, _, runner = desktop
    runner.clients = [_client()]
    assert executor.window_list() == [actions.WindowInfo(
        address="0x1AbC", title="Pilot documentation", class_name="Chromium", initial_class="chromium-browser",
        x=-160, y=20, w=800, h=640, workspace=2, workspace_name="2", monitor=1, floating=True, pid=42,
    )]
    assert runner.calls == [(["hyprctl", "clients", "-j"], None)]


@pytest.mark.parametrize("selector", ["address:0x1abc", "0x1ABC", "chromium", "pilot DOC", "chromium-browser"])
def test_window_focus_resolves_addresses_titles_and_classes(desktop, selector):
    executor, _, runner = desktop
    runner.clients = [_client(), _client("0x222", "Another window", "Foot")]
    assert executor.window_focus(selector).address == "0x1AbC"
    assert runner.calls[-1][0] == ["hyprctl", "dispatch", 'hl.dsp.focus({ window = "address:0x1AbC" })']


def test_window_focus_prefers_exact_match(desktop):
    executor, _, runner = desktop
    runner.clients = [_client(title="Pilot"), _client("0x222", "Pilot second tab")]
    assert executor.window_focus("pilot").address == "0x1AbC"


@pytest.mark.parametrize(("selector", "message"), [
    ("pilot", "ambiguous"),
    ("nonexistent", "No matching"),
])
def test_ambiguous_or_missing_window_never_dispatches(desktop, selector, message):
    executor, _, runner = desktop
    runner.clients = [_client(), _client("0x222", "Pilot second tab")]
    result = executor.execute(actions.ActionRequest("window_focus", {"match": selector}))
    assert not result.ok and message in result.error
    assert not any(args[1] == "dispatch" for args, _ in runner.calls)


def test_malformed_window_response_fails_without_exposing_raw_json(desktop):
    executor, _, runner = desktop
    runner.clients = {"private data": "fake-secret"}
    outcome = executor.execute(actions.ActionRequest("window_list"))
    assert outcome.error == "Invalid Hyprland clients response"


def test_window_move_resize_floats_tiled_window_and_addresses_both_dispatches(desktop):
    executor, _, runner = desktop
    runner.clients = [_client(floating=False)]
    executor.window_move_resize("pilot", -80, 90, 500, 300)
    assert [args[2] for args, _ in runner.calls if args[1] == "dispatch"] == [
        'hl.dsp.window.float({ action = "set", window = "address:0x1AbC" })',
        'hl.dsp.window.move({ x = -80, y = 90, relative = false, window = "address:0x1AbC" })',
        'hl.dsp.window.resize({ x = 500, y = 300, relative = false, window = "address:0x1AbC" })',
    ]


def test_window_move_resize_supports_legacy_dispatchers(desktop):
    executor, _, runner = desktop
    runner.clients = [_client()]
    runner.dispatch = lambda args: "Invalid dispatcher" if args[0].startswith("hl.") else "ok"
    executor.window_move_resize("pilot", 20, 40, 100, 200)
    assert [args[2:] for args, _ in runner.calls if args[1] == "dispatch"][1::2] == [
        ["movewindowpixel", "exact 20 40,address:0x1AbC"],
        ["resizewindowpixel", "exact 100 200,address:0x1AbC"],
    ]


def test_window_move_resize_aborts_after_move_failure(desktop):
    executor, _, runner = desktop
    runner.clients = [_client()]
    runner.dispatch = lambda _: "Failed to move window"
    result = executor.execute(actions.ActionRequest("window_move_resize", {"match": "pilot", "x": 9, "y": 9, "w": 20, "h": 30}))
    assert result.error == "Hyprland refused to move window"
    assert sum(args[1] == "dispatch" for args, _ in runner.calls) == 1


def test_launch_app_passes_command_and_workspace_rule(desktop):
    executor, _, runner = desktop
    executor.launch_app('foot --title "Pilot Preview"', workspace=3)
    assert runner.calls[-1][0] == [
        "hyprctl", "dispatch", 'hl.dsp.exec_cmd("foot --title \'Pilot Preview\'", { workspace = "3 silent" })',
    ]


def test_launch_workspace_selector_cannot_inject_rules(desktop):
    executor, _, runner = desktop
    with pytest.raises(ValueError):
        executor.launch_app("foot", "2] [float")
    assert not runner.calls


def test_launch_legacy_fallback_keeps_the_workspace_rule(desktop):
    executor, _, runner = desktop
    runner.dispatch = lambda args: "Unknown dispatcher" if args[0].startswith("hl.") else b"ok\n"
    executor.launch_app("foot", "name:plane")
    assert runner.calls[-1][0] == ["hyprctl", "dispatch", "exec", "[workspace name:plane silent] foot"]


def test_locked_desktop_blocks_pointer_and_keyboard_input(desktop):
    executor, pointer, runner = desktop
    runner.monitors = [{"solitaryBlockedBy": ["LOCK"]}]
    assert executor.execute(actions.ActionRequest("click", {"x": 2, "y": 3})).error == "Desktop is locked"
    with pytest.raises(LockedError):
        executor.type_text("sample")
    assert pointer.events == []
    assert all(args[0] == "hyprctl" for args, _ in runner.calls)


def test_unknown_lock_state_refuses_input(desktop):
    executor, pointer, runner = desktop
    runner.monitors = [{}]
    outcome = executor.execute(actions.ActionRequest("hover", {"x": 1, "y": 2}))
    assert outcome.error == "Could not check the desktop lock state"
    assert pointer.events == []


def test_target_guard_precedes_pointer_motion():
    pointer = FakePointer()

    class BotChallengeTouchRefused(RuntimeError):
        pass

    def guard(action, point):
        assert (action, point) == ("right_click", (2, 3))
        raise BotChallengeTouchRefused

    with actions.WaylandActionExecutor(
        runner=FakeRunner(), pointer_factory=lambda: pointer, target_guard=guard,
    ) as executor:
        outcome = executor.execute(actions.ActionRequest("right_click", {"x": 2, "y": 3}))
    assert not outcome.ok and "BotChallengeTouchRefused" in outcome.error
    assert pointer.events == []


def test_outcome_whitelist_blocks_internal_methods(desktop):
    executor, _, _ = desktop
    out = executor.execute(actions.ActionRequest("close"))
    assert not out.ok and out.error == "Unknown desktop action" and out.latency_ms >= 0


def test_mcp_schema_covers_all_primitives_without_disabling_clipboard_screening():
    tools = {tool["name"]: tool["inputSchema"] for tool in actions.INPUT_ACTION_TOOLS}
    assert len(tools) == len(actions.INPUT_ACTION_TOOLS) == 19
    assert tools["omarchy_drag_and_drop"]["required"] == ["from_xy", "to_xy"]
    assert tools["omarchy_drag_and_drop"]["properties"]["steps"]["default"] == 12
    assert "screen_secrets" not in tools["omarchy_clipboard_read"]["properties"]


def _live_wayland_available():
    runtime_dir, display = os.environ.get("XDG_RUNTIME_DIR"), os.environ.get("WAYLAND_DISPLAY")
    return bool(runtime_dir and display and (Path(runtime_dir) / display).is_socket())


def _measure(operation, validate, repeats=10):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = operation()
        samples.append((time.perf_counter() - start) * 1000)
        validate(result)
    return f"p50={statistics.median(samples):.2f} ms, max={max(samples):.2f} ms (n={repeats})"


def test_live_hyprland_clients_read_only():
    if not (_live_wayland_available() and os.environ.get("HYPRLAND_INSTANCE_SIGNATURE") and shutil.which("hyprctl")):
        pytest.skip("No live Hyprland session")

    def validate(windows):
        assert isinstance(windows, list)
        assert all(isinstance(window, actions.WindowInfo) for window in windows)

    with actions.WaylandActionExecutor() as executor:
        print(f"Live hyprctl clients: {_measure(executor.window_list, validate)}")


@pytest.fixture
def isolated_wayland(tmp_path):
    if not _live_wayland_available():
        pytest.skip("No live Wayland session")
    sway = shutil.which("sway")
    if not sway:
        pytest.skip("Live isolated Wayland check needs sway")

    # The compositor has its own runtime directory, virtual output, and clipboard.
    # No test operation sends anything to the user's active Wayland session.
    tmp_path.chmod(0o700)
    env = {
        **os.environ, "XDG_RUNTIME_DIR": str(tmp_path), "WLR_BACKENDS": "headless",
        "WLR_RENDERER": "pixman", "WLR_HEADLESS_OUTPUTS": "1",
    }
    for key in ("WAYLAND_DISPLAY", "WAYLAND_SOCKET", "DISPLAY", "SWAYSOCK", "HYPRLAND_INSTANCE_SIGNATURE"):
        env.pop(key, None)
    with subprocess.Popen(
        [sway, "--config", os.devnull], env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ) as compositor:
        try:
            deadline = time.monotonic() + 5.0
            while True:
                assert compositor.poll() is None, "Isolated Wayland compositor exited during startup"
                display = next((path.name for path in tmp_path.glob("wayland-*") if path.is_socket()), None)
                if display:
                    env["WAYLAND_DISPLAY"] = display
                    break
                assert time.monotonic() < deadline, "Isolated Wayland compositor did not start"
                time.sleep(0.02)

            isolated_env = {
                "XDG_RUNTIME_DIR": env["XDG_RUNTIME_DIR"],
                "WAYLAND_DISPLAY": env["WAYLAND_DISPLAY"],
                "HYPRLAND_INSTANCE_SIGNATURE": "",
            }
            yield isolated_env
        finally:
            if compositor.poll() is None:
                compositor.terminate()
                try:
                    compositor.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    compositor.kill()


def test_live_isolated_wayland_clipboard(isolated_wayland):
    if not (shutil.which("wl-copy") and shutil.which("wl-paste")):
        pytest.skip("Live isolated clipboard check needs wl-clipboard")
    with actions.WaylandActionExecutor(henv=isolated_wayland) as executor:
        payload = "omarchy-pilot isolated clipboard ✓\r\n"
        executor.clipboard_write(payload)

        def validate_read(result):
            assert result == payload

        print(f"Live wl-paste: {_measure(executor.clipboard_read, validate_read)}")
        i = 0

        def write():
            nonlocal i
            i += 1
            return executor.clipboard_write(f"{payload}{i}")

        def validate_write(result):
            assert result is None and executor.clipboard_read() == f"{payload}{i}"

        print(f"Live wl-copy: {_measure(write, validate_write)}")


def test_live_isolated_pointer_and_keyboard(isolated_wayland):
    if not shutil.which("wtype"):
        pytest.skip("Live isolated keyboard check needs wtype")

    def runner(args, *, input):
        if args[:2] == ["hyprctl", "monitors"]:
            return '[{"solitaryBlockedBy": []}]'
        return command_executor._run_local(args, input=input)

    def validate_done(result):
        assert result is None

    command_executor = actions.WaylandActionExecutor(henv=isolated_wayland)
    with actions.WaylandActionExecutor(
        runner=runner, pointer_factory=lambda: actions._NativePointer(isolated_wayland, 1280, 720),
    ) as executor:
        operations = [
            ("hover", lambda: executor.hover(640, 360)),
            ("click", lambda: executor.click(640, 360)),
            ("double-click", lambda: executor.double_click(640, 360)),
            ("triple-click", lambda: executor.triple_click(640, 360)),
            ("right-click", lambda: executor.right_click(640, 360)),
            ("middle-click", lambda: executor.middle_click(640, 360)),
            ("scroll", lambda: executor.scroll(640, 360, 1, -1)),
            ("hotkey", lambda: executor.hotkey(["ctrl", "shift", "F12"])),
            ("type text", lambda: executor.type_text("isolated")),
            ("hold key (30 ms)", lambda: executor.hold_key("F12", 30)),
            ("drag (220 ms)", lambda: executor.drag_and_drop((630, 350), (650, 370))),
        ]
        for label, operation in operations:
            print(f"Live isolated {label}: {_measure(operation, validate_done, repeats=5)}")

        def verify_down(result):
            validate_done(result)
            executor.mouse_up()

        def verify_up(result):
            validate_done(result)
            executor.mouse_down(640, 360)

        print(f"Live isolated mouse-down: {_measure(lambda: executor.mouse_down(640, 360), verify_down, repeats=5)}")
        executor.mouse_down(640, 360)
        print(f"Live isolated mouse-up: {_measure(executor.mouse_up, verify_up, repeats=5)}")
        executor.mouse_up()
