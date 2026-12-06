"""
Tests for `OmarchyBroadcastStage.ensure_youtube_healthy` (continuous-playback health watchdog),
`ensure_youtube_frame_ready_for_capture` (the look at the player right before a screenshot) and
`GeminiDecisionGateClient.verify_slide_edges` (the edge polarity gate, at the end of the file).

Scripted tests use a stand-in CDP tab. The real-browser tests run the same page-side JavaScript in
headless Chromium on a local fixture shaped like the YouTube player (`#movie_player`, a `<video>`,
`.ytp-error`, `.ytp-chrome-bottom`), with player methods that record their calls. No network, no
YouTube. The edge gate tests mock `call_raw`: they test the wiring and the policy, not the model.
"""
from __future__ import annotations

import base64
import http.server
import io
import shutil
import socket
import subprocess
import threading
import time
from typing import Any
from unittest import mock

import pytest
from PIL import Image

from omarchy_pilot import decision_gates
from omarchy_pilot import stage as stage_mod
from omarchy_pilot.decision_gates import GeminiDecisionGateClient
from omarchy_pilot.excalidraw_bridge import CDPClient
from omarchy_pilot.stage import OmarchyBroadcastStage

VIDEO = "https://www.youtube.com/watch?v=abc123"
OK = {"hasVideo": True, "hasError": False, "isAd": False, "currentTime": 754.2, "paused": False,
      "playbackRate": 2.0, "sought": False, "seekDeferred": False}
BROKEN = {**OK, "hasError": True, "currentTime": 0.0, "paused": True}
# What the read-only frame probe sees: a decoded picture, a black loading skeleton, an error card, an ad
FRAME = {"hasVideo": True, "hasError": False, "isAd": False, "readyState": 4, "videoWidth": 1280,
         "currentTime": 754.2, "frameReady": True}
BLACK = {**FRAME, "readyState": 0, "videoWidth": 0, "frameReady": False}
ERROR_CARD = {**BLACK, "hasError": True}
AD_FRAME = {**FRAME, "isAd": True}


# What the capture look adds to those fields: the player's place on the page (theater mode, under the
# 56 px masthead) and whether the control bar had to be hidden
PLAYER = {"paused": False, "rect": {"x": 0.0, "y": 56.0, "width": 941.0, "height": 529.0},
          "clip": {"x": 0.0, "y": 56.0, "width": 941.0, "height": 529.0},
          "viewport": {"width": 941.0, "height": 1146.0}, "controlsHidden": False}
PARK = ("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": 5.0, "y": 5.0})


def _shot(luma: int) -> dict[str, str]:
    """A `Page.captureScreenshot` answer: a flat grey picture of that brightness."""
    buf = io.BytesIO()
    Image.new("RGB", (160, 90), (luma, luma, luma)).save(buf, format="PNG")
    return {"data": base64.b64encode(buf.getvalue()).decode("ascii")}


class FakeTab:
    """
    Answers each page script from its own queue (the last answer repeats): the health probe from
    `states`, the read-only frame probe from `frames`, the capture look from `looks`. Screenshots are
    flat pictures with the brightness next in `shots` (None: the tab gives no picture). Everything
    else is recorded.
    """

    def __init__(self, *states: Any, frames: tuple[Any, ...] = (FRAME,), looks: tuple[Any, ...] = (FRAME,),
                 shots: tuple[int | None, ...] = (120,), href: str | None = None):
        self.states = list(states)
        self.frames = list(frames)
        self.looks = list(looks)
        self.shots = list(shots)
        self.href = href
        self.probes: list[str] = []
        self.frame_probes = 0
        self.look_count = 0
        self.play_nudges = 0
        self.calls: list[tuple[str, dict[str, Any]]] = []

    @staticmethod
    def _next(queue: list[Any]) -> Any:
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        return dict(item)

    def eval_js(self, expr: str, timeout: float = 12.0) -> Any:
        if "omarchy:yt_frame" in expr:
            self.frame_probes += 1
            return self._next(self.frames)
        if "omarchy:yt_capture" in expr:
            self.look_count += 1
            look = {**PLAYER, **self._next(self.looks)}
            look.pop("frameReady", None)
            return look
        if "omarchy:yt_play" in expr:
            self.play_nudges += 1
            return True
        if "omarchy:yt_href" in expr:
            return self.href
        if "omarchy:yt_health" not in expr:
            return None  # the Skip Ad probe: nothing to click
        self.probes.append(expr)
        return self._next(self.states)

    def call_method(self, method: str, params: dict[str, Any] | None = None, timeout: float = 12.0) -> Any:
        self.calls.append((method, params or {}))
        if method == "Page.captureScreenshot":
            luma = self.shots.pop(0) if len(self.shots) > 1 else self.shots[0]
            return _shot(luma) if luma is not None else {}
        return {}

    def of(self, method: str) -> list[dict[str, Any]]:
        return [params for m, params in self.calls if m == method]


def _stage(*states: Any, headless: bool = True, **tab_kw: Any) -> tuple[OmarchyBroadcastStage, FakeTab, mock.Mock]:
    st = OmarchyBroadcastStage(host="local", headless=headless)
    tab = FakeTab(*states, **tab_kw)
    st.yt_cdp = tab  # type: ignore[assignment]
    st.configure_youtube = mock.Mock(return_value={"ok": True})  # type: ignore[method-assign]
    return st, tab, st.configure_youtube


def _navigations(tab: FakeTab) -> list[str]:
    return [p["url"] for m, p in tab.calls if m == "Page.navigate"]


def test_healthy_player_is_left_playing_and_never_paused() -> None:
    st, tab, configure = _stage(OK)
    out = st.ensure_youtube_healthy(754.9, video_url=VIDEO)
    assert out == {"healthy": True, "hasError": False, "isAd": False, "currentTime": 754.2, "reloaded": False,
                   "hasVideo": True, "paused": False, "playbackRate": 2.0, "sought": False, "seekDeferred": False,
                   "reloadDeferred": False, "pre_reload_healthy": True}
    assert tab.calls == [] and not configure.called and tab.frame_probes == 0
    js = tab.probes[0]
    assert "pauseVideo" not in js and ".pause(" not in js, "the watchdog never pauses the video"
    assert "player.mute()" in js and "> 6.5" in js and "seekTo(754.9, true)" in js and "setPlaybackRate(2.0)" in js


def test_a_player_still_buffering_from_the_last_seek_is_not_seeked_again_for_20_seconds() -> None:
    st, tab, _ = _stage({**OK, "sought": True}, {**OK, "seekDeferred": True})
    clock = [500.0]
    with mock.patch.object(stage_mod.time, "monotonic", lambda: clock[0]):
        for step in (0.0, 8.0, 8.0, 8.0):   # the director's tick
            clock[0] += step
            st.ensure_youtube_healthy(100 + 2 * (clock[0] - 500.0), video_url=VIDEO)
    assert ["const canSeek = true" in js for js in tab.probes] == [True, False, False, True]


def test_muting_follows_headless_unless_the_caller_says_otherwise() -> None:
    def muting(headless: bool, **kw: Any) -> bool:
        st, tab, _ = _stage(OK, headless=headless)
        st.ensure_youtube_healthy(10, video_url=VIDEO, **kw)
        return "if (true)" in tab.probes[0]

    assert muting(True) and not muting(False)
    assert muting(False, muted=True), "live audio from mpv on a real display: keep the tab silent"
    assert not muting(True, muted=False)


@pytest.mark.parametrize(
    ("video_url", "expect"),
    [
        (VIDEO, "https://www.youtube.com/watch?v=abc123&t=754s"),
        ("https://www.youtube.com/watch?v=abc123&t=10s&list=PL1", "https://www.youtube.com/watch?v=abc123&list=PL1&t=754s"),
        ("https://youtu.be/abc123", "https://youtu.be/abc123?t=754s"),
    ],
)
def test_error_screen_reloads_the_video_at_the_target_time(video_url: str, expect: str) -> None:
    st, tab, configure = _stage(BROKEN, OK)
    with mock.patch.object(stage_mod.time, "sleep") as sleep:
        out = st.ensure_youtube_healthy(754.9, video_url=video_url, playback_rate=2.0)
    assert _navigations(tab) == [expect]
    sleep.assert_called_once_with(2.5)
    configure.assert_called_once_with(start_seconds=754.9, playback_rate=2.0)
    assert out["reloaded"] and out["healthy"] and not out["hasError"] and out["currentTime"] == 754.2
    assert len(tab.probes) == 2, "checked again after the reload"
    assert out["pre_reload_healthy"] is False, "the reload fixed it, but the player was down when we looked"
    assert out["frameReady"] is True and tab.frame_probes == 1


def test_uptime_counted_from_pre_reload_healthy_never_reaches_one_when_errors_forced_reloads() -> None:
    """Three error screens in ten looks, each cleared by its reload: `healthy` says 10/10, the truth is 7/10."""
    looks = [OK, OK, BROKEN, OK, OK, BROKEN, OK, OK, BROKEN, OK]
    st, tab, configure = _stage(OK)
    outs = []
    with mock.patch.object(stage_mod.time, "sleep"):
        for look in looks:
            tab.states[:] = [look, OK]      # what the watchdog finds, then the player after any reload
            outs.append(st.ensure_youtube_healthy(100, video_url=VIDEO))
    assert sum(o["reloaded"] for o in outs) == 3 == configure.call_count
    assert sum(o["healthy"] for o in outs) / len(outs) == 1.0, "the after-repair view hides every outage"
    assert sum(o["pre_reload_healthy"] for o in outs) / len(outs) == 0.7
    assert [o["pre_reload_healthy"] for o in outs] == [look is OK for look in looks]
    assert all("frameReady" in o for o in outs if o["reloaded"])
    assert not any("frameReady" in o for o in outs if not o["reloaded"])


def test_reloaded_player_is_given_time_to_decode_a_frame_and_not_handed_back_black() -> None:
    st, tab, _ = _stage(BROKEN, OK, frames=(BLACK, BLACK, BLACK, FRAME))
    with mock.patch.object(stage_mod.time, "sleep") as sleep:
        out = st.ensure_youtube_healthy(100, video_url=VIDEO)
    assert out["reloaded"] and out["frameReady"] and tab.frame_probes == 4
    assert [c.args[0] for c in sleep.call_args_list] == [2.5, 0.15, 0.15, 0.15]

    # Still black when the 4.5 s are up: said so, and the wait is bounded even on a frozen clock
    st, tab, _ = _stage(BROKEN, OK, frames=(BLACK,))
    with mock.patch.object(stage_mod.time, "sleep") as sleep, \
            mock.patch.object(stage_mod.time, "monotonic", lambda: 1000.0):
        out = st.ensure_youtube_healthy(100, video_url=VIDEO)
    assert out["reloaded"] and out["healthy"] and out["frameReady"] is False
    assert tab.frame_probes == 30 and sum(c.args[0] for c in sleep.call_args_list) == pytest.approx(2.5 + 29 * 0.15)

    # ... and by the wall clock when each probe is slow (a tunnelled CDP round trip)
    st, tab, _ = _stage(BROKEN, OK, frames=(BLACK,))
    clock = [0.0]

    def slow_sleep(seconds: float) -> None:
        clock[0] += seconds + 0.85

    with mock.patch.object(stage_mod.time, "sleep", slow_sleep), \
            mock.patch.object(stage_mod.time, "monotonic", lambda: clock[0]):
        st.ensure_youtube_healthy(100, video_url=VIDEO)
    assert tab.frame_probes <= 6

    # An error card that is still there after the reload is not waited on for the full 4.5 s
    st, tab, _ = _stage(BROKEN, frames=(ERROR_CARD,))
    with mock.patch.object(stage_mod.time, "sleep"):
        out = st.ensure_youtube_healthy(100, video_url=VIDEO)
    assert out["reloaded"] and out["hasError"] and out["frameReady"] is False and tab.frame_probes == 3
    assert not out["healthy"] and not out["pre_reload_healthy"]


def test_reload_that_does_not_help_backs_off_instead_of_hammering_youtube() -> None:
    st, tab, _ = _stage(BROKEN)
    clock = [1000.0]
    with mock.patch.object(stage_mod.time, "sleep"), mock.patch.object(stage_mod.time, "monotonic", lambda: clock[0]):
        first = st.ensure_youtube_healthy(100, video_url=VIDEO)
        assert first["reloaded"] and first["hasError"] and not first["healthy"] and not first["reloadDeferred"]

        reloads = []
        for _ in range(40):          # the director's 8 s tick, for a bit over five minutes
            clock[0] += 8.0
            out = st.ensure_youtube_healthy(100, video_url=VIDEO)
            assert out["reloaded"] != out["reloadDeferred"]
            if out["reloaded"]:
                reloads.append(clock[0] - 1000.0)
                assert out["pre_reload_healthy"] is False, "down on every look, reloaded or not"
        assert reloads == [16.0, 48.0, 112.0, 232.0], "waits 15, 30, 60, then 120 s between reloads"
        assert len(_navigations(tab)) == 5

        tab.states[:] = [OK]         # the player recovers: the next error is reloaded at once again
        assert st.ensure_youtube_healthy(100, video_url=VIDEO)["healthy"]
        tab.states[:] = [BROKEN]
        clock[0] += 8.0
        assert st.ensure_youtube_healthy(100, video_url=VIDEO)["reloaded"]


def test_ad_missing_video_and_unreachable_tab_are_unhealthy_but_never_reloaded() -> None:
    for state, expect in [
        ({**OK, "isAd": True}, {"healthy": False, "isAd": True, "hasError": False}),
        ({**OK, "hasVideo": False, "currentTime": 0}, {"healthy": False, "hasVideo": False}),
        (RuntimeError("No debuggable Chromium page found"), {"healthy": False, "hasError": False,
                                                           "error": "No debuggable Chromium page found"}),
    ]:
        st, tab, configure = _stage(state)
        out = st.ensure_youtube_healthy(30, video_url=VIDEO)
        assert {k: out[k] for k in expect} == expect
        assert not out["reloaded"] and tab.calls == [] and not configure.called
        assert out["pre_reload_healthy"] is False and "frameReady" not in out


# ---------------------------------------------------------------------------
# The look at the player right before a canonical screenshot
# ---------------------------------------------------------------------------


def _capture_stage(*looks: Any, health: dict[str, Any] | None = None,
                   **tab_kw: Any) -> tuple[OmarchyBroadcastStage, FakeTab, mock.Mock]:
    st, tab, _ = _stage(OK, looks=looks, **tab_kw)
    st.ensure_youtube_healthy = mock.Mock(  # type: ignore[method-assign]
        return_value=health or {"healthy": True, "reloaded": True, "pre_reload_healthy": False})
    return st, tab, st.ensure_youtube_healthy


def test_capture_check_on_a_healthy_player_is_one_look_one_mouse_move_and_one_small_screenshot() -> None:
    st, tab, health = _capture_stage(FRAME)
    with mock.patch.object(stage_mod.time, "sleep") as sleep:
        out = st.ensure_youtube_frame_ready_for_capture(754.9, video_url=VIDEO)
    assert out.pop("ms") >= 0
    assert out == {"ready": True, "readyAtFirstLook": True, "repairAttempted": False, "hasVideo": True,
                   "hasError": False, "isAd": False, "videoWidth": 1280, "readyState": 4, "currentTime": 754.2,
                   "paused": False, "meanLuma": 120.0, "black": False, "nudges": 0, "mouseParked": [5.0, 5.0],
                   "controlsHidden": False}
    assert tab.look_count == 1 and tab.probes == [] and tab.play_nudges == 0 and not health.called
    assert not sleep.called, "nothing to wait for"
    assert tab.calls[0] == PARK and [m for m, _ in tab.calls] == ["Input.dispatchMouseEvent", "Page.captureScreenshot"]
    shot = tab.of("Page.captureScreenshot")[0]
    assert shot["clip"] == {"x": 0.0, "y": 56.0, "width": 941.0, "height": 529.0, "scale": 160.0 / 941.0}, \
        "only the player, shrunk to 160 px wide"
    look_js, probe_js = stage_mod._YT_CAPTURE_LOOK_JS, stage_mod._YT_FRAME_PROBE_JS
    for word in ("seekTo", "pauseVideo", "playVideo", "mute(", ".click(", "playbackRate ="):
        assert word not in probe_js and word not in look_js, "neither script touches playback"
    assert "classList" not in probe_js, "the frame probe only reads"
    assert "cl.add('ytp-autohide')" in look_js and "'ytp-autohide-active', 'ytp-autohide-fadeonly'" in look_js


@pytest.mark.parametrize(
    ("look", "ready"),
    [({**FRAME, "readyState": 3}, True),
     ({**FRAME, "readyState": 2, "currentTime": 12.0, "paused": False}, True),   # playing: the frame is moving
     ({**FRAME, "readyState": 2, "currentTime": 12.0, "paused": True}, False),
     ({**FRAME, "readyState": 2, "currentTime": 0.0, "paused": False}, False),
     ({**FRAME, "readyState": 1}, False),
     ({**FRAME, "videoWidth": 0}, False),
     (AD_FRAME, False), (ERROR_CARD, False), ({**FRAME, "hasVideo": False}, False)],
)
def test_capture_check_readiness_rule(look: dict[str, Any], ready: bool) -> None:
    st, tab, _ = _capture_stage(look)
    with mock.patch.object(stage_mod.time, "sleep"), mock.patch.object(stage_mod.time, "monotonic", lambda: 0.0):
        out = st.ensure_youtube_frame_ready_for_capture(100, video_url=VIDEO)
    assert out["readyAtFirstLook"] is ready and out["ready"] is ready
    assert (out["meanLuma"] is not None) is ready, "the screenshot is only taken once the <video> says ready"


def test_black_frame_is_nudged_to_play_and_looked_at_again_until_a_picture_shows() -> None:
    """The `<video>` says ready the whole time; only the screenshot shows the player is black."""
    st, tab, health = _capture_stage(FRAME, shots=(0, 3, 96))
    with mock.patch.object(stage_mod.time, "sleep") as sleep:
        out = st.ensure_youtube_frame_ready_for_capture(max_wait_s=3.5)
    assert out["ready"] and not out["readyAtFirstLook"] and out["repairAttempted"]
    assert out["meanLuma"] == 96.0 and not out["black"] and out["nudges"] == 2 == tab.play_nudges
    assert tab.look_count == 3 and len(tab.of("Page.captureScreenshot")) == 3
    assert [c.args[0] for c in sleep.call_args_list] == [0.4, 0.4]
    assert not health.called and "health" not in out, "no error card: nothing to reload"
    assert tab.of("Input.dispatchMouseEvent") == [PARK[1]], "parked once"

    # 7.9 is black, 8.0 is a picture
    for luma, ready in ((7, False), (8, True)):
        st, tab, _ = _capture_stage(FRAME, shots=(luma,))
        with mock.patch.object(stage_mod.time, "sleep"), mock.patch.object(stage_mod.time, "monotonic", lambda: 0.0):
            out = st.ensure_youtube_frame_ready_for_capture()
        assert out["ready"] is ready and out["black"] is (not ready) and out["meanLuma"] == float(luma)


def test_player_that_is_still_loading_is_nudged_and_given_time_but_only_max_wait_s() -> None:
    st, tab, health = _capture_stage(BLACK, BLACK, FRAME)
    with mock.patch.object(stage_mod.time, "sleep") as sleep:
        out = st.ensure_youtube_frame_ready_for_capture(100, video_url=VIDEO)
    assert out["ready"] and out["nudges"] == 2 and tab.look_count == 3 and not health.called
    assert [c.args[0] for c in sleep.call_args_list] == [0.4, 0.4]
    assert len(tab.of("Page.captureScreenshot")) == 1, "no screenshot while the <video> has no frame"

    # Black for good: bounded on a frozen clock ...
    st, tab, _ = _capture_stage(FRAME, shots=(0,))
    with mock.patch.object(stage_mod.time, "sleep") as sleep, \
            mock.patch.object(stage_mod.time, "monotonic", lambda: 1000.0):
        out = st.ensure_youtube_frame_ready_for_capture(max_wait_s=3.5)
    assert not out["ready"] and out["black"] and out["meanLuma"] == 0.0 and out["repairAttempted"]
    assert tab.look_count == 1 + 9 and out["nudges"] == 9
    assert sum(c.args[0] for c in sleep.call_args_list) == pytest.approx(9 * 0.4)

    # ... and by the wall clock when every look is slow (a tunnelled CDP round trip)
    st, tab, _ = _capture_stage(FRAME, shots=(0,))
    clock = [0.0]

    def slow_sleep(seconds: float) -> None:
        clock[0] += seconds + 0.9

    with mock.patch.object(stage_mod.time, "sleep", slow_sleep), \
            mock.patch.object(stage_mod.time, "monotonic", lambda: clock[0]):
        out = st.ensure_youtube_frame_ready_for_capture(max_wait_s=3.5)
    assert not out["ready"] and tab.look_count <= 4

    # A shorter budget is honoured
    st, tab, _ = _capture_stage(FRAME, shots=(0,))
    with mock.patch.object(stage_mod.time, "sleep") as sleep, \
            mock.patch.object(stage_mod.time, "monotonic", lambda: 1000.0):
        st.ensure_youtube_frame_ready_for_capture(max_wait_s=0.8)
    assert sum(c.args[0] for c in sleep.call_args_list) == pytest.approx(0.8)


@pytest.mark.parametrize(
    ("first", "why"),
    [(ERROR_CARD, "Something went wrong"), (AD_FRAME, "an ad is playing"),
     ({**BLACK, "hasVideo": False}, "no <video> at all"), (RuntimeError("No debuggable Chromium page found"), "tab gone")],
)
def test_capture_check_runs_the_watchdog_exactly_once_when_the_player_is_broken(first: Any, why: str) -> None:
    st, tab, health = _capture_stage(first, FRAME)
    with mock.patch.object(stage_mod.time, "sleep") as sleep:
        out = st.ensure_youtube_frame_ready_for_capture(754.9, video_url=VIDEO, playback_rate=1.5)
    health.assert_called_once_with(754.9, video_url=VIDEO, playback_rate=1.5)
    assert out["repairAttempted"] and not out["readyAtFirstLook"], why
    assert out["ready"] and out["videoWidth"] == 1280 and not out["hasError"] and not out["isAd"]
    assert out["health"] == health.return_value and tab.look_count == 2
    assert out["nudges"] == 0 and not sleep.called, "the watchdog already waited: look at once"
    assert tab.of("Input.dispatchMouseEvent")[-1] == PARK[1] and out["mouseParked"] == [5.0, 5.0]


def test_error_card_is_reloaded_at_the_last_playhead_then_waited_on_until_the_frame_is_not_black() -> None:
    """The v9 call: no `target_seconds`, no `video_url`. The real watchdog does the reload."""
    st, tab, configure = _stage(BROKEN, OK, looks=(ERROR_CARD, FRAME), shots=(0, 0, 77), href=VIDEO + "&t=10s")
    st._yt_last_time = 612.4
    with mock.patch.object(stage_mod.time, "sleep") as sleep:
        out = st.ensure_youtube_frame_ready_for_capture(max_wait_s=3.5)
    assert _navigations(tab) == ["https://www.youtube.com/watch?v=abc123&t=612s"]
    configure.assert_called_once_with(start_seconds=612.4, playback_rate=2.0)
    assert out["health"]["reloaded"] and out["health"]["pre_reload_healthy"] is False
    assert out["ready"] and not out["readyAtFirstLook"] and not out["hasError"] and out["meanLuma"] == 77.0
    assert tab.look_count == 4 and out["nudges"] == 2, "black twice after the reload, then a picture"
    assert [c.args[0] for c in sleep.call_args_list] == [2.5, 0.4, 0.4]
    assert tab.of("Input.dispatchMouseEvent") == [PARK[1], PARK[1]], "parked again after the repair"
    assert st._yt_last_time == 754.2, "the playhead of the frame that was fit to show"

    # The reload did not help and the next one is backing off: no second navigation, and said so
    st, tab, _ = _stage(BROKEN, looks=(ERROR_CARD,), frames=(ERROR_CARD,), href=VIDEO)
    clock = [1000.0]
    with mock.patch.object(stage_mod.time, "sleep"), mock.patch.object(stage_mod.time, "monotonic", lambda: clock[0]):
        first = st.ensure_youtube_frame_ready_for_capture()
        clock[0] += 5.0
        again = st.ensure_youtube_frame_ready_for_capture()
    assert first["health"]["reloaded"] and not first["ready"] and first["hasError"]
    assert again["health"]["reloadDeferred"] and not again["health"]["reloaded"] and not again["ready"]
    assert len(_navigations(tab)) == 1 and tab.play_nudges == 0, "an error card is never asked to play"

    # No URL to reload: reported, never guessed
    st, tab, _ = _stage(BROKEN, looks=(ERROR_CARD,))
    with mock.patch.object(stage_mod.time, "sleep"), mock.patch.object(stage_mod.time, "monotonic", lambda: 0.0):
        out = st.ensure_youtube_frame_ready_for_capture()
    assert not out["ready"] and out["health"] == {"healthy": False, "error": "no_video_url"}
    assert _navigations(tab) == []


def test_capture_check_says_so_when_the_repair_did_not_bring_a_clean_frame_back() -> None:
    # The reload did not clear the error card: looked at three times, not for the whole 3.5 s
    st, tab, health = _capture_stage(ERROR_CARD, health={"healthy": False, "reloaded": True, "hasError": True})
    with mock.patch.object(stage_mod.time, "sleep") as sleep:
        out = st.ensure_youtube_frame_ready_for_capture(100, video_url=VIDEO)
    assert not out["ready"] and out["hasError"] and out["repairAttempted"] and health.call_count == 1
    assert tab.look_count == 4 and sleep.call_count == 2 and out["meanLuma"] is None and out["nudges"] == 0

    # An ad that could not be skipped yet has a picture, but it is not the talk
    st, tab, health = _capture_stage(AD_FRAME, health={"healthy": False, "reloaded": False, "isAd": True})
    with mock.patch.object(stage_mod.time, "sleep"), mock.patch.object(stage_mod.time, "monotonic", lambda: 0.0):
        out = st.ensure_youtube_frame_ready_for_capture(100, video_url=VIDEO)
    assert not out["ready"] and out["isAd"] and out["videoWidth"] == 1280 and health.call_count == 1
    assert out["nudges"] == 0 and tab.play_nudges == 0

    # The watchdog itself blowing up never breaks the capture path
    st, tab, health = _capture_stage(RuntimeError("tab gone"))
    health.side_effect = RuntimeError("ssh tunnel closed")
    with mock.patch.object(stage_mod.time, "sleep"):
        out = st.ensure_youtube_frame_ready_for_capture(100, video_url=VIDEO)
    assert not out["ready"] and out["error"] == "tab gone" and out["health"]["error"] == "ssh tunnel closed"
    assert tab.look_count == 4 and tab.calls == [], "a dead tab gets no mouse event and is not waited on for long"


def test_a_tab_that_gives_no_screenshot_is_judged_on_the_video_element_alone() -> None:
    st, tab, _ = _capture_stage(FRAME, shots=(None,))
    out = st.ensure_youtube_frame_ready_for_capture()
    assert out["ready"] and out["meanLuma"] is None and not out["black"]

    st, tab, _ = _capture_stage(BLACK, BLACK, FRAME, FRAME, shots=(None,))
    with mock.patch.object(stage_mod.time, "sleep"):
        out = st.ensure_youtube_frame_ready_for_capture()
    assert out["ready"] and len(tab.of("Page.captureScreenshot")) == 1


def test_mouse_is_parked_off_the_player_and_the_control_bar_is_given_time_to_fade() -> None:
    # A player that covers the top-left corner: (5, 5) would hover it, so the pointer goes elsewhere
    top_left = {"rect": {"x": 0.0, "y": 0.0, "width": 941.0, "height": 529.0},
                "clip": {"x": 0.0, "y": 0.0, "width": 941.0, "height": 529.0}}
    st, tab, _ = _capture_stage({**FRAME, **top_left})
    out = st.ensure_youtube_frame_ready_for_capture()
    assert out["mouseParked"] == [5.0, 1141.0]
    assert tab.of("Input.dispatchMouseEvent") == [{"type": "mouseMoved", "x": 5.0, "y": 1141.0}]

    # A player that fills the viewport: any move would bring the controls up, so there is none
    full = {"rect": {"x": 0.0, "y": 0.0, "width": 941.0, "height": 1146.0},
            "clip": {"x": 0.0, "y": 0.0, "width": 941.0, "height": 1146.0}}
    st, tab, _ = _capture_stage({**FRAME, **full})
    out = st.ensure_youtube_frame_ready_for_capture()
    assert out["ready"] and out["mouseParked"] is None and tab.of("Input.dispatchMouseEvent") == []

    # No #movie_player on the page at all: (5, 5) is as good as anywhere
    st, tab, _ = _capture_stage({**FRAME, "hasVideo": False, "rect": None, "clip": None})
    with mock.patch.object(stage_mod.time, "sleep"), mock.patch.object(stage_mod.time, "monotonic", lambda: 0.0):
        assert st.ensure_youtube_frame_ready_for_capture()["mouseParked"] == [5.0, 5.0]

    # Only moves, never a button: a click on the video would pause it
    assert all(p["type"] == "mouseMoved" and "button" not in p for p in tab.of("Input.dispatchMouseEvent"))

    # The control bar was showing and has just been hidden: 0.15 s for its fade before the screenshot
    st, tab, _ = _capture_stage({**FRAME, "controlsHidden": True})
    with mock.patch.object(stage_mod.time, "sleep") as sleep:
        out = st.ensure_youtube_frame_ready_for_capture()
    assert out["ready"] and out["readyAtFirstLook"] and out["controlsHidden"] is True
    assert [c.args[0] for c in sleep.call_args_list] == [0.15]


# ---------------------------------------------------------------------------
# The page-side JavaScript in a real browser
# ---------------------------------------------------------------------------

_PLAYER_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Fixture - YouTube</title>
<style>
  body { margin: 0; padding-top: 56px; }
  .ytp-chrome-bottom { position: absolute; left: 0; right: 0; bottom: 0; height: 48px; background: #f00; }
  .ytp-autohide .ytp-chrome-bottom { opacity: 0; }
  .ytp-autohide:not(.ytp-autohide-active) .ytp-gradient-bottom { display: none; }
</style></head><body>
<div id="movie_player" class="html5-video-player __CLASSES__" style="width:640px;height:360px;position:relative;background:__BG__">
  <video muted style="width:640px;height:360px"></video>__ERROR____IN_PLAYER__
  <div class="ytp-gradient-bottom" style="position:absolute;left:0;right:0;bottom:0;height:120px"></div>
  <div class="ytp-chrome-bottom"></div>
</div>__BELOW__
<script>
window.__calls = [];
window.__mouse = [];
const p = document.getElementById('movie_player');
const v = document.querySelector('video');
for (const name of ['mute', 'unMute', 'seekTo', 'setPlaybackRate', 'playVideo', 'pauseVideo']) {
  p[name] = (...args) => { window.__calls.push([name, ...args]); };
}
v.pause = () => { window.__calls.push(['video.pause']); };
// Like YouTube: a mouse move over the player brings the control bar up
p.addEventListener('mousemove', () => { window.__mouse.push('move'); p.classList.remove('ytp-autohide'); });
p.addEventListener('mouseleave', () => { window.__mouse.push('leave'); });
// A player stuck on black shows its picture once it is told to play
if (__STUCK_BLACK__) p.playVideo = () => { window.__calls.push(['playVideo']); p.style.background = '#6a8caf'; };
// A source-less <video> never decodes: stand in for "a frame is on screen" unless this page is still loading
if (__DECODED__) {
  Object.defineProperty(v, 'videoWidth', { get: () => 1280 });
  Object.defineProperty(v, 'readyState', { get: () => 4 });
}
</script></body></html>"""
# The "Recommendations not quite right?" nudge under the player, with a working close button, plus a
# hidden dismiss button and one inside the player. None of them is ever clicked: dismissing the nudge
# leaves an empty "Got it, message hidden" box in the feed.
_NUDGE = ('<ytd-feed-nudge-renderer id="nudge" style="display:block;position:fixed;left:0;right:0;bottom:0;height:56px;'
          'background:#222;color:#fff">Recommendations not quite right?'
          '<button aria-label="Close" style="position:absolute;right:12px;top:12px;width:32px;height:32px" '
          "onclick=\"if(event.isTrusted){window.__calls.push(['nudge.close']);"
          "document.getElementById('nudge').remove()}\">×</button></ytd-feed-nudge-renderer>"
          '<div id="dismiss-button" style="display:none"><button style="width:32px;height:32px" '
          "onclick=\"window.__calls.push(['hidden.dismiss'])\">×</button></div>")
_PLAYER_DISMISS = ('<div id="dismiss-button" style="position:absolute;right:8px;top:8px"><button '
                   "style=\"width:32px;height:32px\" onclick=\"window.__calls.push(['player.dismiss'])\">×</button></div>")


def _player_page(*, classes: str = "ytp-autohide", error: str = "", in_player: str = "", below: str = "",
                 decoded: bool = True, bg: str = "#6a8caf", stuck_black: bool = False) -> str:
    return (_PLAYER_PAGE.replace("__CLASSES__", classes).replace("__ERROR__", error)
            .replace("__IN_PLAYER__", in_player).replace("__BELOW__", below)
            .replace("__BG__", "#000" if stuck_black else bg)
            .replace("__STUCK_BLACK__", "true" if stuck_black else "false")
            .replace("__DECODED__", "true" if decoded else "false"))

_ERROR_BOX = ('<div class="ytp-error" style="position:absolute;inset:0"><div class="ytp-error-content-wrap">'
              "Something went wrong. Refresh or try again later.</div></div>")
_HIDDEN_ERROR_BOX = '<div class="ytp-error" style="display:none">An error occurred.</div>'
_PAGES = {
    "/watch": _player_page(error=_HIDDEN_ERROR_BOX),
    "/ad": _player_page(classes="ytp-autohide ad-showing"),
    "/broken": _player_page(error=_ERROR_BOX, decoded=False),
    "/loading": _player_page(error=_HIDDEN_ERROR_BOX, decoded=False),
    "/nudge": _player_page(error=_HIDDEN_ERROR_BOX, in_player=_PLAYER_DISMISS, below=_NUDGE),
    "/black": _player_page(error=_HIDDEN_ERROR_BOX, stuck_black=True),
    "/black-forever": _player_page(error=_HIDDEN_ERROR_BOX, bg="#000"),
    # paused a moment ago: the control bar is up (no `ytp-autohide`) and its fade class is still on
    "/controls": _player_page(error=_HIDDEN_ERROR_BOX, classes="ytp-autohide-active ytp-autohide-fadeonly"),
}


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        html = _PAGES.get(self.path.split("?")[0])
        if html is None:
            self.send_error(404)
            return
        data = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture(scope="module")
def site() -> Any:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture(scope="module")
def chrome(tmp_path_factory: pytest.TempPathFactory) -> Any:
    binary = shutil.which("chromium") or shutil.which("chromium-browser") or shutil.which("google-chrome")
    if not binary:
        pytest.skip("no Chromium binary on PATH")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    proc = subprocess.Popen(
        [binary, "--headless=new", "--remote-debugging-address=127.0.0.1", f"--remote-debugging-port={port}",
         f"--user-data-dir={tmp_path_factory.mktemp('chrome-profile')}", "--no-first-run",
         "--no-default-browser-check", "--disable-gpu", "--disable-extensions", "--window-size=960,570",
         "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        cdp = CDPClient(port=port)
        deadline = time.monotonic() + 20
        while True:
            try:
                cdp.eval_js("1")
                break
            except Exception:
                if time.monotonic() > deadline or proc.poll() is not None:
                    pytest.skip("headless Chromium did not start")
                time.sleep(0.2)
        yield cdp
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def _open(cdp: CDPClient, url: str) -> None:
    cdp.call_method("Page.navigate", {"url": url})
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        st = cdp.eval_js("({ s: document.readyState, u: location.href, c: typeof window.__calls })") or {}
        if st.get("s") == "complete" and st.get("u") == url and st.get("c") == "object":
            return
        time.sleep(0.05)
    raise AssertionError(f"fixture did not load: {url}")


def _real_stage(chrome: CDPClient, *, headless: bool = True) -> OmarchyBroadcastStage:
    st = OmarchyBroadcastStage(host="local", headless=headless)
    st.yt_cdp = chrome
    return st


def _calls(chrome: CDPClient) -> list[list[Any]]:
    return chrome.eval_js("window.__calls") or []


def test_real_page_script_keeps_a_player_muted_playing_at_2x_and_seeks_only_when_far_off(
    chrome: CDPClient, site: str
) -> None:
    _open(chrome, site + "/watch")
    st = _real_stage(chrome)
    out = st.ensure_youtube_healthy(120.0, video_url=site + "/watch")
    assert out["healthy"] and out["hasVideo"] and not out["hasError"] and not out["isAd"] and not out["reloaded"]
    assert out["sought"] and out["playbackRate"] == 2.0, "a hidden .ytp-error box is not an error"
    assert _calls(chrome) == [["mute"], ["setPlaybackRate", 2], ["seekTo", 120, True], ["playVideo"]]

    chrome.eval_js("window.__calls.length = 0")
    out = st.ensure_youtube_healthy(5.0, video_url=site + "/watch")   # 5 s away from 0: inside the 6.5 s band
    assert out["healthy"] and not out["sought"]
    assert _calls(chrome) == [["mute"], ["playVideo"]], "no seek, and never a pause"

    chrome.eval_js("window.__calls.length = 0")
    out = st.ensure_youtube_healthy(300.0, video_url=site + "/watch")   # far off, but it was moved a moment ago
    assert out["seekDeferred"] and not out["sought"] and _calls(chrome) == [["mute"], ["playVideo"]]

    chrome.eval_js("window.__calls.length = 0")
    _real_stage(chrome, headless=False).ensure_youtube_healthy(5.0, video_url=site + "/watch")
    assert _calls(chrome) == [["playVideo"]], "with a display the tab keeps its sound"


def test_real_page_script_leaves_an_ad_at_its_own_rate_and_position(chrome: CDPClient, site: str) -> None:
    _open(chrome, site + "/ad")
    out = _real_stage(chrome).ensure_youtube_healthy(300.0, video_url=site + "/ad")
    assert out["isAd"] and not out["healthy"] and not out["hasError"] and not out["reloaded"] and not out["sought"]
    assert _calls(chrome) == [["mute"], ["playVideo"]]


def test_real_error_screen_is_seen_and_the_reload_lands_on_a_healthy_player(chrome: CDPClient, site: str) -> None:
    _open(chrome, site + "/broken")
    st = _real_stage(chrome)
    st.configure_youtube = mock.Mock(return_value={"ok": True})  # type: ignore[method-assign]
    assert chrome.eval_js("document.querySelector('.ytp-error').getBoundingClientRect().height") > 100

    out = st.ensure_youtube_healthy(754.9, video_url=site + "/watch")
    assert out["reloaded"] and out["healthy"] and not out["hasError"]
    assert out["pre_reload_healthy"] is False and out["frameReady"] is True
    assert chrome.eval_js("location.href") == site + "/watch?t=754s"
    st.configure_youtube.assert_called_once_with(start_seconds=754.9, playback_rate=2.0)
    assert not any(c[0] in ("pauseVideo", "video.pause") for c in _calls(chrome))


def test_real_reload_onto_a_player_that_never_decodes_is_reported_as_not_frame_ready(
    chrome: CDPClient, site: str
) -> None:
    _open(chrome, site + "/broken")
    st = _real_stage(chrome)
    st.configure_youtube = mock.Mock(return_value={"ok": True})  # type: ignore[method-assign]
    st.YT_FRAME_READY_AFTER_RELOAD_S = 0.6  # type: ignore[misc]
    t0 = time.monotonic()
    out = st.ensure_youtube_healthy(30.0, video_url=site + "/loading")
    waited = time.monotonic() - t0
    assert out["reloaded"] and out["healthy"] and out["frameReady"] is False and not out["pre_reload_healthy"]
    assert 2.5 + 0.4 <= waited < 2.5 + 2.5, f"waited {waited:.2f}s for a first frame"


def test_real_frame_probe_reads_each_player_state_and_changes_nothing(chrome: CDPClient, site: str) -> None:
    st = _real_stage(chrome)
    seen = {}
    for path in ("/watch", "/ad", "/broken", "/loading"):
        _open(chrome, site + path)
        seen[path] = st._probe_youtube_frame()
        assert _calls(chrome) == [], "the probe calls no player method"
    assert seen["/watch"] == {"hasVideo": True, "hasError": False, "isAd": False, "readyState": 4,
                              "videoWidth": 1280, "currentTime": 0, "frameReady": True}
    assert seen["/ad"]["isAd"] and seen["/ad"]["frameReady"]
    assert seen["/broken"]["hasError"] and not seen["/broken"]["frameReady"]
    assert not seen["/loading"]["hasError"] and seen["/loading"]["videoWidth"] == 0
    assert not seen["/loading"]["frameReady"], "a hidden error box and no frame: loading, not broken"


def test_real_capture_check_is_fast_when_healthy_and_reloads_an_error_card_before_the_screenshot(
    chrome: CDPClient, site: str
) -> None:
    _open(chrome, site + "/watch")
    st = _real_stage(chrome)
    st.configure_youtube = mock.Mock(return_value={"ok": True})  # type: ignore[method-assign]
    fast = min(st.ensure_youtube_frame_ready_for_capture(5.0, video_url=site + "/watch")["ms"] for _ in range(5))
    out = st.ensure_youtube_frame_ready_for_capture(5.0, video_url=site + "/watch")
    assert out["ready"] and out["readyAtFirstLook"] and not out["repairAttempted"] and "health" not in out
    assert out["meanLuma"] > 100 and not out["black"] and out["nudges"] == 0 and not out["controlsHidden"]
    assert _calls(chrome) == [] and not st.configure_youtube.called, "a healthy player is only looked at"
    assert fast < 250.0, f"healthy pre-capture check took {fast} ms"

    _open(chrome, site + "/broken")
    out = st.ensure_youtube_frame_ready_for_capture(754.9, video_url=site + "/watch")
    assert not out["readyAtFirstLook"] and out["repairAttempted"] and out["ready"] and out["meanLuma"] > 100
    assert out["health"]["reloaded"] and out["health"]["pre_reload_healthy"] is False
    assert chrome.eval_js("location.href") == site + "/watch?t=754s"
    st.configure_youtube.assert_called_once_with(start_seconds=754.9, playback_rate=2.0)

    _open(chrome, site + "/ad")
    out = st.ensure_youtube_frame_ready_for_capture(5.0, video_url=site + "/ad", max_wait_s=0.8)
    assert not out["ready"] and out["isAd"] and out["repairAttempted"] and not out["health"]["reloaded"]


def test_real_error_card_is_reloaded_from_the_tabs_own_url_when_the_caller_names_none(
    chrome: CDPClient, site: str
) -> None:
    _open(chrome, site + "/broken")
    st = _real_stage(chrome)
    st.configure_youtube = mock.Mock(return_value={"ok": True})  # type: ignore[method-assign]
    st._yt_last_time = 88.0
    out = st.ensure_youtube_frame_ready_for_capture(max_wait_s=1.2)
    assert out["health"]["reloaded"] and chrome.eval_js("location.href") == site + "/broken?t=88s"
    assert not out["ready"] and out["hasError"], "this fixture stays broken, and the check says so"
    assert not any(c[0] == "playVideo" for c in _calls(chrome)), "an error card is never asked to play"


def test_real_black_player_is_seen_in_the_screenshot_and_nudged_until_a_picture_shows(
    chrome: CDPClient, site: str
) -> None:
    """`readyState` 4 and `videoWidth` 1280 the whole time: only the clipped screenshot can tell."""
    _open(chrome, site + "/black")
    st = _real_stage(chrome)
    assert st._probe_youtube_frame()["frameReady"], "the <video> element alone says all is well"
    out = st.ensure_youtube_frame_ready_for_capture()
    assert out["ready"] and not out["readyAtFirstLook"] and out["repairAttempted"] and "health" not in out
    assert out["nudges"] == 1 and _calls(chrome) == [["playVideo"]]
    assert out["meanLuma"] > 100 and not out["black"]
    assert 400.0 <= out["ms"] < 1500.0, "one 0.4 s step, not the whole budget"

    _open(chrome, site + "/black-forever")
    t0 = time.monotonic()
    out = st.ensure_youtube_frame_ready_for_capture(max_wait_s=1.2)
    waited = time.monotonic() - t0
    assert not out["ready"] and out["black"] and out["meanLuma"] < 8.0 and out["repairAttempted"]
    # 0.4 s steps inside a 1.2 s budget: the time the looks themselves take comes out of it
    assert out["nudges"] in (2, 3) and 0.8 <= waited < 1.2 + 0.6, f"waited {waited:.2f}s"
    assert _calls(chrome) == [["playVideo"]] * out["nudges"], "asked to play, never moved or reloaded"


def test_real_control_bar_is_hidden_and_the_mouse_is_parked_off_the_player(chrome: CDPClient, site: str) -> None:
    _open(chrome, site + "/controls")
    st = _real_stage(chrome)
    bar_opacity = "getComputedStyle(document.querySelector('.ytp-chrome-bottom')).opacity"
    gradient = "getComputedStyle(document.querySelector('.ytp-gradient-bottom')).display"
    classes = "Array.from(document.querySelector('#movie_player').classList)"
    # The pointer is over the scrubber, as after a Skip Ad click
    chrome.call_method("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": 320, "y": 400})
    assert chrome.eval_js("document.querySelector('#movie_player').matches(':hover')")
    assert chrome.eval_js(bar_opacity) == "1" and chrome.eval_js(gradient) == "block"
    chrome.eval_js("window.__mouse.length = 0")

    out = st.ensure_youtube_frame_ready_for_capture()
    assert out["ready"] and out["readyAtFirstLook"] and out["controlsHidden"] and out["mouseParked"] == [5.0, 5.0]
    assert out["ms"] >= 150.0, "waited for the bar to fade"
    got = chrome.eval_js(classes)
    assert "ytp-autohide" in got and "ytp-autohide-active" not in got and "ytp-autohide-fadeonly" not in got
    assert chrome.eval_js(bar_opacity) == "0" and chrome.eval_js(gradient) == "none"
    assert not chrome.eval_js("document.querySelector('#movie_player').matches(':hover')")
    assert chrome.eval_js("window.__mouse") == ["leave"], "left the player; no move event landed on it"
    assert _calls(chrome) == [], "hiding the bar touches no player method"

    out = st.ensure_youtube_frame_ready_for_capture()     # already hidden: nothing to change or wait for
    assert out["ready"] and not out["controlsHidden"] and chrome.eval_js("window.__mouse") == ["leave"]


def test_real_recommendations_nudge_is_left_alone_and_nothing_is_clicked(chrome: CDPClient, site: str) -> None:
    assert not hasattr(stage_mod, "_YT_NUDGE_JS") and not hasattr(OmarchyBroadcastStage, "_dismiss_youtube_nudge_if_visible")
    _open(chrome, site + "/nudge")
    st = _real_stage(chrome)
    nudge_there = "Boolean(document.querySelector('ytd-feed-nudge-renderer button[aria-label=\"Close\"]'))"
    out = st.ensure_youtube_healthy(5.0, video_url=site + "/nudge")
    assert out["healthy"] and not out["reloaded"]
    assert _calls(chrome) == [["mute"], ["setPlaybackRate", 2], ["playVideo"]]
    assert chrome.eval_js(nudge_there), "the stock feed stays as YouTube drew it"

    res = st.configure_youtube(start_seconds=0.0, playback_rate=2.0)   # the same nudge, met while configuring
    assert res["ok"] and not res["isAd"]
    assert st.ensure_youtube_frame_ready_for_capture()["ready"]
    calls = _calls(chrome)
    assert not any(c[0] in ("nudge.close", "player.dismiss", "hidden.dismiss") for c in calls)
    assert chrome.eval_js(nudge_there)


# ---------------------------------------------------------------------------
# The edge polarity gate (`verify_slide_edges`): `call_raw` is mocked, so these test wiring and policy
# ---------------------------------------------------------------------------

TRANSCRIPT = ("Hinton: digital intelligence shares weights across copies, so it learns far faster than "
              "biological brains. It is not that sleep loss is caused by dementia; poor sleep raises dementia risk.")
EDGES = [
    {"id": "e_sleep", "src_label": "Poor sleep", "label": "raises", "dst_label": "Dementia risk"},
    {"id": "e_learn", "src_label": "Biological brains", "label": "learn faster than", "dst_label": "Digital copies"},
    {"id": "e_cost", "src_label": "Weight sharing", "label": "lowers", "dst_label": "Energy cost"},
]


def _gate(answers: dict[str, Any], ms: float = 248.26) -> tuple[GeminiDecisionGateClient, mock.Mock]:
    gate = GeminiDecisionGateClient(api_key="test-key")
    gate.call_raw = mock.Mock(return_value=({"answers": answers}, ms))  # type: ignore[method-assign]
    return gate, gate.call_raw


def test_verify_slide_edges_returns_one_verdict_per_edge_from_a_single_batched_call() -> None:
    gate, call_raw = _gate({
        "edge_0": {"choice": "accurate", "confidence": 0.93},
        "edge_1": {"choice": "reversed", "confidence": 0.88},
        "edge_2": {"choice": "unsupported", "confidence": 0.71},
    })
    out = gate.verify_slide_edges(TRANSCRIPT, EDGES)
    assert out == {
        "verdicts": {
            "e_sleep": {"verdict": "accurate", "confidence": 0.93, "confident": True},
            "e_learn": {"verdict": "reversed", "confidence": 0.88, "confident": True},
            "e_cost": {"verdict": "unsupported", "confidence": 0.71, "confident": True},
        },
        "latency_ms": 248.3, "unchecked": [], "cutoff": 0.6, "model": "gemini-decision-1",
    }
    call_raw.assert_called_once()
    (payload, questions), kwargs = call_raw.call_args
    assert kwargs == {"timeout": 8.0}
    assert payload == "Spoken transcript:\n" + TRANSCRIPT, "the transcript and nothing else"
    assert list(questions) == ["edge_0", "edge_1", "edge_2"]
    for q in questions.values():
        assert q["type"] == "choice" and list(q["criteria"]) == ["accurate", "reversed", "unsupported"]
        assert q["instructions"].count("?") == 1
    q = questions["edge_1"]
    assert 'from "Biological brains" to "Digital copies" with the label "learn faster than"' in q["instructions"]
    assert '"Biological brains" learn faster than "Digital copies"' in q["criteria"]["accurate"]
    assert '"Digital copies" learn faster than "Biological brains"' in q["criteria"]["reversed"]
    assert "Biological" not in q["criteria"]["unsupported"] and "unclear" in q["criteria"]["unsupported"]

    gate.verify_slide_edges(TRANSCRIPT, EDGES[:1], timeout=2.5)
    assert call_raw.call_args.kwargs == {"timeout": 2.5}


def test_verify_slide_edges_with_no_edges_or_no_transcript_makes_no_request() -> None:
    gate, call_raw = _gate({})
    assert gate.verify_slide_edges(TRANSCRIPT, []) == {
        "verdicts": {}, "latency_ms": 0.0, "unchecked": [], "cutoff": 0.6, "model": "gemini-decision-1"}
    out = gate.verify_slide_edges("   ", EDGES)
    assert out["verdicts"] == {} and out["latency_ms"] == 0.0
    assert out["unchecked"] == ["e_sleep", "e_learn", "e_cost"], "nothing was said, so nothing was checked"
    assert not call_raw.called


def test_verify_slide_edges_gates_on_confidence_and_never_invents_a_verdict() -> None:
    edges = EDGES + [
        {"id": "e_blank", "src_label": "Sleep", "label": "  ", "dst_label": "Memory"},       # no relationship to ask about
        {"id": "e_silent", "src_label": "AI", "label": "replaces", "dst_label": "Jobs"},      # the backend skips it
        {"id": "e_odd", "src_label": "AI", "label": "writes", "dst_label": "Code"},           # not one of the three
        {"src_label": "Tools", "label": "become", "dst_label": "Agents"},                     # no id: `edge_6`
    ]
    gate, call_raw = _gate({
        "edge_0": {"choice": "accurate", "confidence": 0.6},                                  # at the cutoff
        "edge_1": {"choice": "reversed", "confidence": 0.5999},                               # just under
        "edge_2": {"choice": "accurate", "probabilities": {"accurate": 0.34, "reversed": 0.33, "unsupported": 0.33}},
        "edge_5": {"choice": "maybe", "confidence": 0.99},
        "edge_6": {"choice": "unsupported", "confidence": 0.97},
    })
    out = gate.verify_slide_edges(TRANSCRIPT, edges)
    assert list(call_raw.call_args.args[1]) == ["edge_0", "edge_1", "edge_2", "edge_4", "edge_5", "edge_6"]
    assert out["verdicts"] == {
        "e_sleep": {"verdict": "accurate", "confidence": 0.6, "confident": True},
        "e_learn": {"verdict": "reversed", "confidence": 0.5999, "confident": False},
        "e_cost": {"verdict": "accurate", "confidence": 0.34, "confident": False},   # a near tie goes to the first key
        "edge_6": {"verdict": "unsupported", "confidence": 0.97, "confident": True},
    }
    assert out["unchecked"] == ["e_blank", "e_silent", "e_odd"]

    out = gate.verify_slide_edges(TRANSCRIPT, EDGES[:2], cutoffs={"edge_polarity": 0.5})
    assert out["cutoff"] == 0.5 and out["verdicts"]["e_learn"]["confident"] is True


def test_verify_slide_edges_asks_about_six_edges_at_most_and_bounds_what_it_sends() -> None:
    edges = [{"id": f"e{i}", "src_label": f"A{i}", "label": "causes", "dst_label": f"B{i}"} for i in range(9)]
    edges[0] = {"id": "e0", "src_label": 'He said "stop"\n\tnow', "label": "x" * 200, "dst_label": "B0"}
    gate, call_raw = _gate({f"edge_{i}": {"choice": "accurate", "confidence": 0.9} for i in range(9)})
    out = gate.verify_slide_edges("old words " * 2000 + "THE LAST WORDS", edges)
    call_raw.assert_called_once()
    payload, questions = call_raw.call_args.args
    assert list(questions) == [f"edge_{i}" for i in range(6)] and decision_gates.MAX_EDGES_PER_CALL == 6
    assert sorted(out["verdicts"]) == ["e0", "e1", "e2", "e3", "e4", "e5"] and out["unchecked"] == ["e6", "e7", "e8"]
    assert len(payload) <= 6000 + len("Spoken transcript:\n") and payload.endswith("THE LAST WORDS")
    q0 = questions["edge_0"]["instructions"]
    assert "from \"He said 'stop' now\" to" in q0, "one line, and its quotes cannot close ours"
    assert f'"{"x" * 80}"' in q0 and "x" * 81 not in q0


def test_verify_slide_edges_lets_a_backend_failure_through_instead_of_guessing() -> None:
    gate, call_raw = _gate({})
    call_raw.side_effect = RuntimeError("Gemini Decision 1 HTTP 503: unavailable")
    with pytest.raises(RuntimeError, match="HTTP 503"):
        gate.verify_slide_edges(TRANSCRIPT, EDGES)


def test_edge_polarity_question_template_is_a_closed_three_way_choice_with_an_exit() -> None:
    q = decision_gates.EDGE_POLARITY_QUESTIONS["edge_polarity"]
    assert q["type"] == "choice" and tuple(q["criteria"]) == decision_gates.EDGE_VERDICTS
    assert "{src}" in q["criteria"]["accurate"] and q["criteria"]["accurate"].index("{src}") < q["criteria"]["accurate"].index("{dst}")
    assert q["criteria"]["reversed"].index("{dst}") < q["criteria"]["reversed"].index("{src}")
    assert "edge_polarity" in decision_gates.DEFAULT_CUTOFFS
