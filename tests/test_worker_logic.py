"""
The burst rules that protect the human at the machine, tested without a desktop:
a fake pointer records what would have been sent, a fake compositor says where the cursor is.
"""
import contextlib

from omarchy_pilot import worker

HENV = {"XDG_RUNTIME_DIR": "/nonexistent", "home": "/nonexistent", "need_sudo": False}
MON = {"width": 1920, "height": 1200, "scale": 1.6}


class FakeDesk:
    """Cursor in logical px. `human` moves it after every pointer.move() when set."""

    def __init__(self, cursor=(100, 200), focus="0xUSER"):
        self.cursor = list(cursor)
        self.focus = focus
        self.paused = False
        self.human = None
        self.events: list[tuple] = []
        self.typed: list[str] = []
        self.pause_after_events: int | None = None
        self.thief: str | None = None         # a window that takes focus back whenever we focus ours

    backend_name = "fake"

    def move(self, x, y):
        self.cursor = [round(x / MON["scale"]), round(y / MON["scale"])]
        self.events.append(("move", round(x), round(y)))
        if self.human:
            self.cursor = list(self.human)
        self._maybe_pause()

    def press(self, button="left", double=False):
        self.events.append(("press", tuple(self.cursor)))
        self.focus = "0xTARGET"                       # clicking a window focuses it
        self._maybe_pause()

    def scroll(self, x, y, delta):
        self.events.append(("scroll", delta))

    def _maybe_pause(self):
        if self.pause_after_events is not None and len(self.events) >= self.pause_after_events:
            self.paused = True


def install(desk: FakeDesk):
    worker.cursor_logical = lambda henv: tuple(desk.cursor)
    worker.active_address = lambda henv: desk.focus
    worker.read_control = lambda henv: {"paused": desk.paused}
    worker.pointer_lock = lambda henv: contextlib.nullcontext()
    worker.time.sleep = lambda s: None

    def hypr(henv, command, as_json=False):
        if command.startswith("dispatch focuswindow"):
            # this fake compositor runs a Lua config: the classic form is a syntax error
            return "error: ')' expected near 'address'"
        if command.startswith("dispatch hl.dsp.focus({ window = \"address:"):
            asked = command.split("address:", 1)[1].split('"', 1)[0]
            desk.focus = desk.thief if (desk.thief and asked == "0xSCOPED") else asked
            desk.events.append(("focus", asked))
        return "ok"

    def run_as_user(henv, args, capture=True):
        desk.typed.append(" ".join(args))
        desk.events.append(("keys", args[-1]))
        return b""

    worker.hypr = hypr
    worker.run_as_user = run_as_user


def presses(desk):
    return [e for e in desk.events if e[0] == "press"]


def test_click_lands_on_target_and_cursor_and_focus_are_handed_back():
    desk = FakeDesk(cursor=(100, 200), focus="0xUSER")
    install(desk)
    out = worker.perform_actions(HENV, MON, desk, None, {
        "park": True,
        "steps": [{"do": "click", "x": 800, "y": 480}, {"do": "type", "text": "hello"}, {"do": "key", "key": "Return"}],
    })
    assert presses(desk) == [("press", (500, 300))], desk.events          # 800/1.6, 480/1.6
    assert desk.typed == ["wtype -- hello", "wtype -k Return"]
    assert out["done"] == 3
    assert tuple(desk.cursor) == (100, 200), "cursor not handed back"
    assert desk.focus == "0xUSER" and out["parked"]["focus_restored"] is True
    # typing happened while the target still had focus, i.e. before the hand-back
    assert desk.events.index(("keys", "Return")) < desk.events.index(("focus", "0xUSER"))


def test_without_park_the_cursor_stays_on_the_target():
    desk = FakeDesk()
    install(desk)
    out = worker.perform_actions(HENV, MON, desk, None, {"steps": [{"do": "click", "x": 800, "y": 480}]})
    assert tuple(desk.cursor) == (500, 300) and "parked" not in out


def test_a_human_moving_the_mouse_wins_no_click_is_sent():
    desk = FakeDesk()
    install(desk)
    desk.human = (640, 20)                      # every move we make is immediately overridden
    try:
        worker.perform_actions(HENV, MON, desk, None, {"park": False, "steps": [{"do": "click", "x": 800, "y": 480}]})
        raise AssertionError("expected ContendedError")
    except worker.ContendedError:
        pass
    assert presses(desk) == [], "clicked although the cursor was not on the target"


def test_paused_means_nothing_is_touched():
    desk = FakeDesk()
    install(desk)
    desk.paused = True
    try:
        worker.perform_actions(HENV, MON, desk, None, {"park": True, "steps": [{"do": "click", "x": 800, "y": 480}]})
        raise AssertionError("expected PausedError")
    except worker.PausedError:
        pass
    assert desk.events == [] and tuple(desk.cursor) == (100, 200)


def test_pause_in_the_middle_of_a_burst_stops_before_the_next_step_and_still_hands_back():
    desk = FakeDesk(cursor=(100, 200), focus="0xUSER")
    install(desk)
    desk.pause_after_events = 2                 # pause arrives right after the click's press
    try:
        worker.perform_actions(HENV, MON, desk, None, {
            "park": True,
            "steps": [{"do": "click", "x": 800, "y": 480}, {"do": "type", "text": "secret"}, {"do": "key", "key": "Return"}],
        })
        raise AssertionError("expected PausedError")
    except worker.PausedError:
        pass
    assert desk.typed == [], "typed after the human pressed Pause"
    assert tuple(desk.cursor) == (100, 200) and desk.focus == "0xUSER"


def test_keys_go_to_the_scoped_window_then_focus_returns():
    desk = FakeDesk(focus="0xUSER")
    install(desk)
    worker.perform_actions(HENV, MON, desk, None, {"park": True, "focus": "0xSCOPED", "steps": [{"do": "key", "key": "Return"}]})
    kinds = [e for e in desk.events if e[0] in ("focus", "keys")]
    assert kinds == [("focus", "0xSCOPED"), ("keys", "Return"), ("focus", "0xUSER")], kinds


def test_keys_are_not_sent_when_another_window_holds_focus():
    desk = FakeDesk(focus="0xUSER")
    install(desk)
    desk.thief = "0xDIALOG"                      # e.g. the other agent's app just opened a dialog
    try:
        worker.perform_actions(HENV, MON, desk, None, {
            "park": True, "focus": "0xSCOPED", "expect_focus": "0xSCOPED",
            "steps": [{"do": "type", "text": "rm -rf"}, {"do": "key", "key": "Return"}],
        })
        raise AssertionError("expected ContendedError")
    except worker.ContendedError:
        pass
    assert desk.typed == [], f"typed into a window that is not ours: {desk.typed}"


def test_focus_stolen_between_click_and_typing_is_taken_back_first():
    desk = FakeDesk(focus="0xUSER")
    install(desk)
    orig_press = desk.press

    def press_then_popup(button="left", double=False):
        orig_press(button, double)
        desk.focus = "0xPOPUP"                   # focus moves away right after our click

    desk.press = press_then_popup
    out = worker.perform_actions(HENV, MON, desk, None, {
        "park": False, "expect_focus": "0xSCOPED",
        "steps": [{"do": "click", "x": 800, "y": 480}, {"do": "type", "text": "hello"}],
    })
    assert desk.typed == ["wtype -- hello"]
    assert desk.events.index(("focus", "0xSCOPED")) < desk.events.index(("keys", "hello"))
    assert "focus_lost_while_typing" not in out


def test_classic_hyprland_dispatch_is_the_fallback():
    desk = FakeDesk(focus="0xUSER")
    install(desk)
    seen = []

    def classic_only(henv, command, as_json=False):
        seen.append(command)
        if command.startswith("dispatch hl.dsp"):
            return "Invalid dispatcher"
        desk.focus = command.rsplit(":", 1)[1]
        return "ok"

    worker.hypr = classic_only
    assert worker.focus_window(HENV, "0xA") and desk.focus == "0xA"
    assert seen == ['dispatch hl.dsp.focus({ window = "address:0xA" })', "dispatch focuswindow address:0xA"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok  ", name)
    print("ALL WORKER LOGIC TESTS PASSED")
