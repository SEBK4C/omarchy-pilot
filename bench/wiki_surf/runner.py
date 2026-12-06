"""
Live Wikipedia Link-Surfing Computer-Use Benchmark Runner on Omarchy/Waffle.

Zero LLM calls during surfing:
  - Semantic navigation, arrival, progress, and backtrack gating: `gemini-decision-1` (0 output tokens)
  - Visual localization: `~typesafe/jev-latest` (`box`)
  - Always-on safety: local Indra OCR pre-upload redaction + cloud `liquid/d1.3-ultra` CredentialGuard

Supports configurable `HarnessProfile` presets so the self-improvement loop can benchmark
baseline vs pipelined/tuned optimizations apples-to-apples with exact per-stage latency telemetry.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import json
import pathlib
import statistics
import time
from typing import Any

import numpy as np
from PIL import Image

from omarchy_pilot.controller import (
    BANNER_PROBE_PHRASES,
    DesktopLocked,
    OmarchyPilot,
    PilotPaused,
    detect_banner_in_text,
)
from omarchy_pilot.hosts import resolve_host

from .policy import (
    ARRIVED_CUTOFF,
    BACKTRACK_PROGRESS_DROP,
    PICK_CUTOFF,
    PROB_BACKUP_MIN,
    decide_hop,
    resolve_gemini_decisions_key,
)
from .wiki_client import FastWikiClient, WikiLink


@dataclass
class HarnessProfile:
    name: str = "opt_v3_tuned"
    # Wikipedia fetch
    use_cdn_html: bool = True
    zone_prioritize: bool = True
    # Capture & audit
    capture_format: str = "jpeg"
    capture_quality: int = 75
    capture_scale: float = 0.70
    async_audit: bool = True
    send_vlogs: bool = True
    record_audit_frames: bool = True
    emit_ripple: bool = False
    annotate_clicks: bool = False
    park_cursor: bool = False
    # Pipelining & timing
    pipeline_capture_and_decide: bool = True
    wait_for_guard_before_click: bool = False
    use_wait_title: bool = True
    post_click_sleep_s: float = 2.2  # only used when use_wait_title=False (baseline)
    paint_settle_ms: float = 90.0
    title_timeout_s: float = 3.5
    title_poll_ms: float = 20.0
    # Decision & visual grounding
    batch_size: int = 50
    max_batches: int = 2
    box_cutoff: float = 0.45
    arrived_cutoff: float = ARRIVED_CUTOFF
    pick_cutoff: float = PICK_CUTOFF
    prob_backup_min: float = PROB_BACKUP_MIN
    backtrack_progress_drop: float = BACKTRACK_PROGRESS_DROP
    lead_bonus: float = 0.05
    infobox_penalty: float = 0.04
    # Below-the-fold recovery & visual precision
    use_content_crop: bool = False
    snap_blue_link: bool = True
    require_blue_pixels: bool = True
    above_fold_batch0: bool = True
    expand_max_prob: float = 0.08
    use_find_jump: bool = True
    use_capture_scoped: bool = True
    zero_reencode_jpeg: bool = True
    speculative_prefetch: bool = True
    use_ocr_visibility_filter: bool = True
    max_scrolls: int = 2
    max_click_candidates: int = 2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PROFILES: dict[str, HarnessProfile] = {
    "baseline_v0": HarnessProfile(
        name="baseline_v0",
        use_cdn_html=False,
        zone_prioritize=False,
        capture_format="png",
        capture_quality=85,
        capture_scale=1.0,
        async_audit=False,
        emit_ripple=False,
        annotate_clicks=True,
        park_cursor=True,
        pipeline_capture_and_decide=False,
        wait_for_guard_before_click=True,
        use_wait_title=False,
        post_click_sleep_s=2.2,
        paint_settle_ms=0.0,
        batch_size=35,
        max_batches=3,
        box_cutoff=0.55,
        lead_bonus=0.0,
        infobox_penalty=0.0,
        use_content_crop=False,
        snap_blue_link=False,
        require_blue_pixels=False,
        above_fold_batch0=False,
        expand_max_prob=0.99,
        use_find_jump=False,
        use_capture_scoped=False,
        zero_reencode_jpeg=False,
        speculative_prefetch=False,
        use_ocr_visibility_filter=False,
        max_scrolls=3,
        max_click_candidates=3,
    ),
    "opt_v1_fast_nav": HarnessProfile(
        name="opt_v1_fast_nav",
        use_cdn_html=True,
        zone_prioritize=True,
        capture_format="jpeg",
        capture_quality=80,
        capture_scale=0.80,
        async_audit=True,
        emit_ripple=True,
        annotate_clicks=False,
        park_cursor=False,
        pipeline_capture_and_decide=False,
        wait_for_guard_before_click=True,
        use_wait_title=True,
        paint_settle_ms=90.0,
        title_timeout_s=1.4,
        batch_size=40,
        max_batches=2,
        box_cutoff=0.45,
        lead_bonus=0.04,
        infobox_penalty=0.03,
        use_content_crop=False,
        snap_blue_link=False,
        require_blue_pixels=False,
        above_fold_batch0=True,
        expand_max_prob=0.12,
        use_find_jump=False,
        use_capture_scoped=False,
        zero_reencode_jpeg=False,
        speculative_prefetch=False,
        use_ocr_visibility_filter=False,
        max_scrolls=2,
        max_click_candidates=2,
    ),
    "opt_v2_pipelined": HarnessProfile(
        name="opt_v2_pipelined",
        use_cdn_html=True,
        zone_prioritize=True,
        capture_format="jpeg",
        capture_quality=75,
        capture_scale=0.70,
        async_audit=True,
        emit_ripple=True,
        annotate_clicks=False,
        park_cursor=False,
        pipeline_capture_and_decide=True,
        wait_for_guard_before_click=False,
        use_wait_title=True,
        paint_settle_ms=65.0,
        title_timeout_s=1.1,
        title_poll_ms=15.0,
        batch_size=40,
        max_batches=2,
        box_cutoff=0.40,
        lead_bonus=0.05,
        infobox_penalty=0.03,
        use_content_crop=False,
        snap_blue_link=True,
        require_blue_pixels=True,
        above_fold_batch0=True,
        expand_max_prob=0.08,
        use_find_jump=True,
        use_capture_scoped=False,
        zero_reencode_jpeg=False,
        speculative_prefetch=False,
        use_ocr_visibility_filter=False,
        max_scrolls=1,
        max_click_candidates=2,
    ),
    "opt_v3_tuned": HarnessProfile(
        name="opt_v3_tuned",
        use_cdn_html=True,
        zone_prioritize=True,
        capture_format="jpeg",
        capture_quality=72,
        capture_scale=0.68,
        async_audit=True,
        emit_ripple=True,
        annotate_clicks=False,
        park_cursor=False,
        pipeline_capture_and_decide=True,
        wait_for_guard_before_click=False,
        use_wait_title=True,
        paint_settle_ms=40.0,
        title_timeout_s=0.95,
        title_poll_ms=10.0,
        batch_size=90,
        max_batches=3,
        box_cutoff=0.42,
        lead_bonus=0.06,
        infobox_penalty=0.06,
        use_content_crop=False,
        snap_blue_link=True,
        require_blue_pixels=True,
        above_fold_batch0=True,
        expand_max_prob=0.06,
        use_find_jump=True,
        use_capture_scoped=True,
        zero_reencode_jpeg=True,
        speculative_prefetch=True,
        use_ocr_visibility_filter=True,
        max_scrolls=1,
        max_click_candidates=2,
    ),
    "opt_v4_hyper": HarnessProfile(
        name="opt_v4_hyper",
        use_cdn_html=True,
        zone_prioritize=True,
        capture_format="jpeg",
        capture_quality=68,
        capture_scale=0.65,
        async_audit=True,
        emit_ripple=True,
        annotate_clicks=False,
        park_cursor=False,
        pipeline_capture_and_decide=True,
        wait_for_guard_before_click=False,
        use_wait_title=True,
        paint_settle_ms=25.0,
        title_timeout_s=0.90,
        title_poll_ms=10.0,
        batch_size=90,
        max_batches=3,
        box_cutoff=0.36,
        lead_bonus=0.07,
        infobox_penalty=0.03,
        use_content_crop=False,
        snap_blue_link=True,
        require_blue_pixels=True,
        above_fold_batch0=True,
        expand_max_prob=0.06,
        use_find_jump=True,
        use_capture_scoped=True,
        zero_reencode_jpeg=True,
        speculative_prefetch=True,
        use_ocr_visibility_filter=True,
        max_scrolls=1,
        max_click_candidates=2,
    ),
}


def get_chromium_title(pilot: OmarchyPilot) -> tuple[str, str]:
    """Return (raw_window_title, normalized_wiki_title) for Chromium on target host."""
    info = pilot.remote.call({"op": "info"})
    for c in info.get("clients", []):
        cls = (c.get("class") or "").lower()
        if "chrom" in cls:
            raw = str(c.get("title") or "")
            return raw, FastWikiClient.normalize_title(raw)
    return "", ""


WIKI_IGNORE_TITLES = ["en.wikipedia.org/", "http://", "https://", "untitled", "new tab"]
WIKI_REQUIRE_TITLES = ["wikipedia"]


def _is_wikipedia_title(raw_title: str) -> bool:
    """Return True if a browser window title belongs to Wikipedia."""
    return "wikipedia" in (raw_title or "").lower()


def navigate_to_start_page(pilot: OmarchyPilot, start_page: str, timeout_s: float = 7.0) -> dict[str, Any]:
    """Ensure Chromium is open on Waffle and navigated cleanly to `start_page` at scroll=0."""
    t0 = time.perf_counter()
    raw_before, norm_before = get_chromium_title(pilot)
    url = FastWikiClient.page_url(start_page)

    if not raw_before:
        cmd = ["chromium", "--no-first-run", "--no-default-browser-check"]
        ext_dir = pilot.ensure_clean_browser_extension() if hasattr(pilot, "ensure_clean_browser_extension") else None
        if ext_dir:
            cmd.extend([
                "--disable-features=DisableLoadExtensionCommandLineSwitch",
                f"--load-extension={ext_dir}",
            ])
        cmd.append(url)
        pilot.remote.call({"op": "launch", "cmd": cmd})
        w = pilot.wait_window_title_change(
            "chromium", "", timeout_s=timeout_s, poll_ms=40, settle_ms=250,
            ignore_substrings=WIKI_IGNORE_TITLES, require_substrings=WIKI_REQUIRE_TITLES,
        )
        return {"ok": w.get("changed", False), "title": FastWikiClient.normalize_title(w.get("title", "")), "ms": round((time.perf_counter() - t0) * 1000.0, 1)}

    if norm_before.lower() == start_page.lower():
        # Already on start page; jump to top cleanly
        pilot.act([{"do": "key", "key": "Home"}], window_scope="chromium", focus=True, park=False)
        time.sleep(0.12)
        return {"ok": True, "title": norm_before, "ms": round((time.perf_counter() - t0) * 1000.0, 1)}

    # Use Ctrl+L -> URL -> Return inside one locked focus-checked burst
    pilot.act(
        [
            {"do": "key", "key": "l", "mods": ["ctrl"], "after_s": 0.06},
            {"do": "type", "text": url, "after_s": 0.04},
            {"do": "key", "key": "Return"},
        ],
        window_scope="chromium",
        focus=True,
        park=False,
    )
    w = pilot.wait_window_title_change(
        "chromium",
        raw_before,
        timeout_s=timeout_s,
        poll_ms=25,
        settle_ms=150,
        ignore_substrings=WIKI_IGNORE_TITLES,
        require_substrings=WIKI_REQUIRE_TITLES,
    )
    final_norm = FastWikiClient.normalize_title(w.get("title", ""))
    return {
        "ok": final_norm.lower() == start_page.lower() or bool(w.get("changed")),
        "title": final_norm,
        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def _visual_target_prompt(cand: dict[str, Any]) -> str:
    anchor = cand["anchor"]
    return f"the blue link '{anchor}'"


def snap_click_to_blue_link(
    img: Image.Image,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> tuple[int, int, bool]:
    """
    2 ms Wikipedia blue-hyperlink pixel snapper:
    When a coarse `box` model returns a rectangle spanning both black plain text and a blue
    hyperlink (`#3366CC` / visited `#663366`), snap the click target onto the densest blue/purple
    hyperlink pixel span inside the box so the click never lands on black filler words (`by`, `the`).
    Returns `(cx, cy, snapped)`.
    """
    w, h = img.size
    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2
    pad = 6
    bx0 = max(0, min(w - 1, x0 - pad))
    by0 = max(0, min(h - 1, y0 - pad))
    bx1 = max(bx0 + 1, min(w, x1 + pad))
    by1 = max(by0 + 1, min(h, y1 + pad))
    arr = np.asarray(img.crop((bx0, by0, bx1, by1)), dtype=np.int16)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return cx, cy, False
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    # Standard Wikipedia blue (#3366cc / #0645ad) or visited purple (#6b4ba1 / #795cb2) text on light bg
    blue_mask = ((b - r) >= 34) & (b >= 110) & (r <= 175) & ((r + g + b) < 640)
    ys, xs = np.nonzero(blue_mask)
    if len(xs) < 6:
        return cx, cy, False

    # Group blue pixels into horizontal text spans (gaps > 14px separate adjacent links) and pick largest
    # weighted by proximity to box center
    cols = np.flatnonzero(blue_mask.any(axis=0))
    if len(cols) == 0:
        return cx, cy, False
    breaks = np.flatnonzero(np.diff(cols) > 14) + 1
    spans = np.split(cols, breaks)
    local_cx = (bx1 - bx0) * 0.5
    best_span = max(
        spans,
        key=lambda sp: (int(blue_mask[:, sp].sum()) / (1.0 + abs(float(sp.mean()) - local_cx) / 80.0)),
    )
    sub_mask = blue_mask[:, best_span]
    s_ys, s_xs = np.nonzero(sub_mask)
    if len(s_xs) == 0:
        return cx, cy, False
    snap_x = bx0 + int(round(float(best_span[int(round(float(s_xs.mean())))])))
    snap_y = by0 + int(round(float(s_ys.mean())))
    return snap_x, snap_y, True


def _locate_and_click_wiki_link(
    pilot: OmarchyPilot,
    captured: dict[str, Any],
    cand: dict[str, Any],
    *,
    step_id: str,
    title: str,
    note: str,
    profile: HarnessProfile,
) -> dict[str, Any]:
    """
    Visual grounding + click on an already-captured frame, with optional native-resolution
    article-column cropping (for sharper text & zero sidebar distraction) and 2ms blue-link
    pixel snapping inside the coarse `jev` box.
    """
    t0 = time.perf_counter()
    scrubbed_img: Image.Image = captured["scrubbed_img"]
    ox, oy = captured["phys_offset"]
    w, h = scrubbed_img.size

    # Crop to the main Wikipedia article + infobox viewport when enabled (eliminates left/right sidebars
    # and keeps 1280px width at ~1.0x native pixel resolution!)
    if profile.use_content_crop and w >= 1200 and h >= 700:
        crop_x0 = int(round(w * 0.14))
        crop_y0 = int(round(h * 0.14))
        crop_x1 = int(round(w * 0.80))
        crop_y1 = int(round(h * 0.99))
        search_img = scrubbed_img.crop((crop_x0, crop_y0, crop_x1, crop_y1))
    else:
        crop_x0, crop_y0 = 0, 0
        search_img = scrubbed_img

    visual_prompt = _visual_target_prompt(cand)
    mask_rect: tuple[int, int, int, int] | None = None
    pre_durl = captured.get("preencoded_data_url") if (profile.zero_reencode_jpeg and crop_x0 == 0 and crop_y0 == 0) else None
    if hasattr(pilot, "_mask_hud_overlay_for_box"):
        masked_img, mask_rect = pilot._mask_hud_overlay_for_box(search_img)
        if mask_rect is not None:
            search_img = masked_img
            pre_durl = None

    if pre_durl:
        try:
            box = pilot.backend.locate_box(search_img, visual_prompt, profile.box_cutoff, preencoded_data_url=pre_durl)
        except TypeError:
            box = pilot.backend.locate_box(search_img, visual_prompt, profile.box_cutoff)
    else:
        box = pilot.backend.locate_box(search_img, visual_prompt, profile.box_cutoff)
    pilot.total_cost_usd += box.cost_usd

    lx0, ly0, lx1, ly1 = box.rect_px(search_img.width, search_img.height)
    lcx_local, lcy_local = (lx0 + lx1) // 2, (ly0 + ly1) // 2
    hud_shield_hit = bool(
        mask_rect is not None
        and box.found
        and mask_rect[0] <= lcx_local <= mask_rect[2]
        and mask_rect[1] <= lcy_local <= mask_rect[3]
    )
    lx0 += crop_x0
    ly0 += crop_y0
    lx1 += crop_x0
    ly1 += crop_y0
    lcx, lcy = (lx0 + lx1) // 2, (ly0 + ly1) // 2
    snapped = False
    clickable = box.found and (not hud_shield_hit)
    if clickable and profile.snap_blue_link:
        lcx, lcy, snapped = snap_click_to_blue_link(scrubbed_img, lx0, ly0, lx1, ly1)
        if profile.require_blue_pixels and not snapped:
            # Coarse box landed on plain black text / non-link area: abort click immediately
            # instead of wasting ~1.1s waiting for a page navigation that will never happen!
            clickable = False

    pw, ph = captured.get("phys_size") or (w, h)
    sx = pw / max(1, w)
    sy = ph / max(1, h)
    x0, y0, x1, y1 = int(round(lx0 * sx)) + ox, int(round(ly0 * sy)) + oy, int(round(lx1 * sx)) + ox, int(round(ly1 * sy)) + oy
    cx, cy = int(round(lcx * sx)) + ox, int(round(lcy * sy)) + oy

    act_t0 = time.perf_counter()
    act_res: dict[str, Any] = {}
    if profile.wait_for_guard_before_click or not pilot.async_audit:
        safe_img, audit = pilot.resolve_captured_guard(captured)
    else:
        safe_img, audit = None, None

    if clickable:
        if profile.annotate_clicks:
            overlays = [{
                "id": step_id, "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                "title": title, "explanation": note, "color": "#10B981",
                "box_is_dark": False, "show_crosshair": True,
            }]
            pilot.set_live_overlays(overlays, headline=f"Clicking: {title[:48]}", spotlight=False, ttl_seconds=1.8)
        elif profile.emit_ripple:
            ripple_meta = {
                "label": title,
                "confidence": round(box.confidence, 3),
                "latency_ms": round(box.latency_ms, 1),
                "snapped": snapped,
                "kind": "wiki_link",
            }
            pilot.emit_click_ripple(cx, cy, label=title, color="#3B82F6", meta=ripple_meta, now=False)
        act_res = pilot.act(
            [{"do": "click", "x": cx, "y": cy, "double": False}],
            window_scope=captured["window_scope"],
            clients=captured["clients"],
            park=profile.park_cursor,
        )
    act_wall_ms = (time.perf_counter() - act_t0) * 1000.0
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    saved_boxes = [{
        "id": step_id, "x0": lx0, "y0": ly0, "x1": lx1, "y1": ly1,
        "title": title, "explanation": "", "color": "#10B981", "show_crosshair": True,
    }] if box.found else []

    pre_res = captured["pre_res"]

    def _finalize_audit():
        s_img, aud = pilot.resolve_captured_guard(captured)
        return pilot.record_frame(
            step_id=step_id,
            title=title,
            summary=note,
            safe_img=s_img,
            audit=aud,
            boxes=saved_boxes,
            banner=f"{step_id}: ({cx},{cy}) snap={snapped} conf={box.confidence:.2f} {box.latency_ms:.0f}ms [{box.model}]",
            latency_ms=wall_ms,
            models=f"{box.model} + {aud.check_model} + {pre_res.engine}",
            extra={"found": box.found, "center_px": [cx, cy], "snapped": snapped, "confidence": round(box.confidence, 3), "box_ms": round(box.latency_ms, 1)},
        )

    if profile.record_audit_frames:
        if pilot.async_audit and pilot._audit_queue is not None:
            pilot._audit_queue.put((_finalize_audit, (), {}))
        else:
            _finalize_audit()

    return {
        "id": step_id,
        "found": clickable,
        "raw_box_found": box.found,
        "hud_shield_hit": hud_shield_hit,
        "snapped": snapped,
        "center_px": [cx, cy],
        "confidence": round(box.confidence, 3),
        "box_ms": round(box.latency_ms, 1),
        "act_ms": round(act_wall_ms, 1),
        "wall_ms": wall_ms,
    }


def _find_jump_to_anchor(pilot: OmarchyPilot, anchor: str) -> float:
    """Jump to Home first, use Ctrl+F to scroll to the first prose match, then close Find bar."""
    t0 = time.perf_counter()
    query = anchor[:32]
    if getattr(pilot, "async_audit", False) and hasattr(pilot, "emit_action_toast"):
        pilot.emit_action_toast("Find on page", f"Home + Ctrl+F '{query}'", kind="key", icon="⌘", now=False)
    pilot.act(
        [
            {"do": "key", "key": "Home", "after_s": 0.03},
            {"do": "key", "key": "f", "mods": ["ctrl"], "after_s": 0.04},
            {"do": "type", "text": query, "after_s": 0.05},
            {"do": "key", "key": "Return", "after_s": 0.04},
            {"do": "key", "key": "Escape"},
        ],
        window_scope="chromium",
        focus=True,
        park=False,
    )
    time.sleep(0.08)
    return (time.perf_counter() - t0) * 1000.0


def _scroll_chromium(pilot: OmarchyPilot, delta: int = -7) -> float:
    t0 = time.perf_counter()
    info = pilot.remote.call({"op": "info"})
    clients = info.get("clients", [])
    reg, _ = pilot._resolve_window_region(clients, "chromium")
    scale = float(pilot.remote.monitor.get("scale", 1.0)) or 1.0
    if reg:
        sx = int(round((reg[0] + reg[2] * 0.45) * scale))
        sy = int(round((reg[1] + reg[3] * 0.5) * scale))
    else:
        sx, sy = pilot.remote.monitor["width"] // 2, pilot.remote.monitor["height"] // 2
    pilot.act(
        [{"do": "scroll", "x": sx, "y": sy, "delta": delta}],
        window_scope="chromium",
        clients=clients,
        park=False,
    )
    time.sleep(0.22)
    return (time.perf_counter() - t0) * 1000.0


def plan_backtrack_steps(
    path_stack: list[tuple[str, float]],
    tried_from: dict[str, set[str]],
    *,
    current_progress: float = 0.0,
    max_steps: int = 3,
    stagnant_window: int = 3,
    stagnant_threshold: float = 0.65,
) -> tuple[int, str, str]:
    """
    Decide how many steps (1..max_steps) to unwind on a dead end:
      1. Stagnant branch unwind: if the last `stagnant_window` nodes ALL scored below
         `stagnant_threshold`, unwind back to the deepest ancestor >= threshold (or root).
      2. Weak/exhausted parent skip: if parent scored below `stagnant_threshold` AND has
         multiple failed branches (or parent dropped >= 0.25 from grandparent), skip 2 steps.
      3. Otherwise backtrack 1 step.
    Returns `(steps_back, reason, target_ancestor_title)`.
    """
    if len(path_stack) <= 1:
        return 0, "", ""

    effective = list(path_stack[:-1]) + [(path_stack[-1][0], float(current_progress))]
    cap = max(1, min(int(max_steps), len(effective) - 1))

    # 1. Stagnant branch check across trailing window
    if len(effective) >= stagnant_window:
        tail = effective[-stagnant_window:]
        if all(float(sc) < stagnant_threshold for _, sc in tail):
            target_idx = 0
            for idx in range(len(effective) - 2, max(-1, len(effective) - 1 - cap) - 1, -1):
                if float(effective[idx][1]) >= stagnant_threshold:
                    target_idx = idx
                    break
            else:
                target_idx = max(0, len(effective) - 1 - cap)
            steps = max(1, min(cap, (len(effective) - 1) - target_idx))
            return steps, f"stagnant branch ({steps} hops < {stagnant_threshold})", effective[target_idx][0]

    # 2. Weak/exhausted parent skip
    if len(effective) >= 3 and cap >= 2:
        parent_title, parent_prog = effective[-2]
        grand_prog = effective[-3][1]
        tried_n = len(tried_from.get(parent_title.strip().lower(), ()))
        if float(parent_prog) < stagnant_threshold and (tried_n >= 2 or float(grand_prog) >= float(parent_prog) + 0.25):
            # Look back up to `cap` for best ancestor
            best_idx = len(effective) - 3
            best_prog = float(grand_prog)
            min_idx = max(0, len(effective) - 1 - cap)
            for idx in range(len(effective) - 3, min_idx - 1, -1):
                if float(effective[idx][1]) > best_prog + 0.15:
                    best_prog = float(effective[idx][1])
                    best_idx = idx
            steps = max(2, min(cap, (len(effective) - 1) - best_idx))
            return steps, f"skipping weak/exhausted parent '{parent_title}' ({steps} steps)", effective[best_idx][0]

    return 1, "single step back", effective[-2][0]


def _backtrack_browser(
    pilot: OmarchyPilot,
    raw_before: str,
    profile: HarnessProfile,
    *,
    steps: int = 1,
    target_ancestor: str = "",
    emit_toast: bool = True,
) -> dict[str, Any]:
    """Go back `steps` pages in Chromium via Escape + Alt+Left (with retry per step)."""
    t0 = time.perf_counter()
    target_steps = max(1, int(steps))
    if emit_toast and (profile.async_audit or getattr(pilot, "async_audit", False)) and hasattr(pilot, "emit_action_toast"):
        if target_steps > 1:
            dest = target_ancestor or "earlier branch"
            pilot.emit_action_toast(f"Backtracking {target_steps} steps", f"Unwinding to '{dest}'", kind="key", icon="⏪", now=False)
        else:
            pilot.emit_action_toast("Alt+Left backtrack", "Navigating back", kind="key", icon="↩", now=False)

    cur_raw = raw_before
    steps_done = 0
    for step_i in range(target_steps):
        step_changed = False
        after_raw = cur_raw
        for attempt in range(2):
            pilot.act(
                [
                    {"do": "key", "key": "Escape", "after_s": 0.03},
                    {"do": "key", "key": "Left", "mods": ["alt"]},
                ],
                window_scope="chromium",
                focus=True,
                park=profile.park_cursor,
            )
            if profile.use_wait_title:
                w = pilot.wait_window_title_change(
                    "chromium",
                    cur_raw,
                    timeout_s=profile.title_timeout_s if attempt == 0 else max(0.75, profile.title_timeout_s),
                    poll_ms=profile.title_poll_ms,
                    settle_ms=profile.paint_settle_ms if step_i == target_steps - 1 else 25.0,
                    ignore_substrings=WIKI_IGNORE_TITLES,
                    require_substrings=[],
                )
                step_changed = bool(w.get("changed"))
                after_raw = str(w.get("title") or cur_raw)
            else:
                time.sleep(profile.post_click_sleep_s)
                after_raw, _ = get_chromium_title(pilot)
                step_changed = bool(after_raw) and (after_raw.lower() != cur_raw.lower())
            if step_changed:
                steps_done += 1
                cur_raw = after_raw
                break
        if not step_changed:
            break

    return {
        "changed": steps_done > 0,
        "steps_completed": steps_done,
        "after_raw": cur_raw,
        "after_title": FastWikiClient.normalize_title(cur_raw),
        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def _wait_after_click(
    pilot: OmarchyPilot,
    raw_before: str,
    profile: HarnessProfile,
) -> tuple[bool, str, str, float]:
    t0 = time.perf_counter()
    if profile.use_wait_title:
        # Watch ANY title change (require_substrings=[]) so off-Wikipedia clicks are caught immediately!
        w = pilot.wait_window_title_change(
            "chromium",
            raw_before,
            timeout_s=profile.title_timeout_s,
            poll_ms=profile.title_poll_ms,
            settle_ms=0.0,
            ignore_substrings=WIKI_IGNORE_TITLES,
            require_substrings=[],
        )
        changed = bool(w.get("changed"))
        after_raw = str(w.get("title") or raw_before)
    else:
        time.sleep(profile.post_click_sleep_s)
        after_raw, _ = get_chromium_title(pilot)
        changed = bool(after_raw) and (after_raw.lower() != raw_before.lower())
    return changed, after_raw, FastWikiClient.normalize_title(after_raw), round((time.perf_counter() - t0) * 1000.0, 1)


def _select_candidates(
    links: list[WikiLink],
    excluded_targets: set[str],
    *,
    zone_prioritize: bool,
) -> list[dict[str, Any]]:
    filtered = [lk for lk in links if lk.target.lower() not in excluded_targets]
    if not zone_prioritize:
        filtered.sort(key=lambda lk: lk.dom_index)
    return [lk.to_dict() for lk in filtered]


def run_episode(
    *,
    pilot: OmarchyPilot,
    wiki: FastWikiClient,
    gemini_key: str,
    start_page: str,
    target_topic: str,
    profile: HarnessProfile,
    max_hops: int = 10,
    max_backtracks: int = 3,
    budget_s: float | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run one complete live Wikipedia link-surf episode from `start_page` to `target_topic`."""
    nav_start = navigate_to_start_page(pilot, start_page)
    t_ep0 = time.perf_counter()

    visited: set[str] = set()
    dead_ends: set[str] = set()
    tried_from: dict[str, set[str]] = {}
    # Stack of (title, progress_score)
    path_stack: list[tuple[str, float]] = []

    hops: list[dict[str, Any]] = []
    arrived = False
    stop_reason = "max_hops"
    backtracks = 0
    misclicks = 0
    scrolls_total = 0
    find_jumps_total = 0
    total_input_tokens = 0
    total_output_tokens = 0
    decision_calls = 0
    box_calls = 0
    box_hits = 0
    prefetch_pool = ThreadPoolExecutor(max_workers=2)
    prefetch_futures: dict[str, Any] = {}
    breadcrumbs: list[str] = [start_page]
    goal_label = f"{start_page} -> {target_topic}"
    use_async_hud = bool(getattr(pilot, "async_audit", False) and hasattr(pilot, "set_activity"))

    def _hud_update(
        phase: str,
        detail: str,
        *,
        hop_idx: int = 0,
        current_page: str = "",
        confidence: float | None = None,
        latency_ms: float | None = None,
        ttl_ms: int | None = None,
        scope_rect: dict[str, int] | None = None,
    ) -> None:
        if not use_async_hud:
            return
        done_ms = [h["total_hop_ms"] for h in hops if h.get("action") != "arrived"]
        mean_so_far = round(statistics.mean(done_ms), 1) if done_ms else 0.0
        route_payload: dict[str, Any] = {
            "from": start_page,
            "to": target_topic,
            "current": current_page or (breadcrumbs[-1] if breadcrumbs else start_page),
        }
        if budget_s is not None:
            route_payload["budget_s"] = budget_s
        pilot.set_activity(
            phase=phase,
            detail=detail,
            goal=goal_label,
            route=route_payload,
            step_index=hop_idx,
            step_total=max_hops,
            scope="chromium",
            scope_rect=scope_rect,
            breadcrumbs=breadcrumbs[-8:],
            confidence=confidence,
            latency_ms=latency_ms,
            metrics={
                "mean_ms": mean_so_far,
                "backtracks": backtracks,
                "output_tokens": 0,
            },
            ttl_ms=ttl_ms,
            now=False,
        )

    _hud_update("navigating", f"Starting on {start_page}", hop_idx=0, current_page=start_page)
    banner_checked = False
    escaped_external = 0

    def _run_backtrack_call(raw_cur: str, steps: int = 1, target_ancestor: str = "", emit_toast: bool = True) -> dict[str, Any]:
        try:
            return _backtrack_browser(pilot, raw_cur, profile, steps=steps, target_ancestor=target_ancestor, emit_toast=emit_toast)
        except TypeError:
            return _backtrack_browser(pilot, raw_cur, profile)

    def _apply_backtrack_unwind(steps_req: int, bt_res: dict[str, Any], cur_page_title: str) -> None:
        done_n = max(1, int(bt_res.get("steps_completed", steps_req)))
        after_low = str(bt_res.get("after_title") or "").strip().lower()
        # Try to align `path_stack` directly with the ancestor Chromium actually landed on
        match_idx: int | None = None
        if after_low:
            for idx in range(len(path_stack) - 2, -1, -1):
                if path_stack[idx][0].strip().lower() == after_low:
                    match_idx = idx
                    break
        if match_idx is not None:
            abandoned = path_stack[match_idx + 1 :]
            del path_stack[match_idx + 1 :]
        else:
            pop_n = min(done_n, max(1, len(path_stack) - 1))
            abandoned = path_stack[-pop_n:]
            del path_stack[-pop_n:]
        anchor_low = path_stack[-1][0].strip().lower() if path_stack else ""
        for ab_title, _ in abandoned:
            ab_low = ab_title.strip().lower()
            if ab_low != start_page.strip().lower():
                dead_ends.add(ab_low)
            if anchor_low:
                tried_from.setdefault(anchor_low, set()).add(ab_low)
        cur_low_local = cur_page_title.strip().lower()
        if cur_low_local != start_page.strip().lower():
            dead_ends.add(cur_low_local)
        if anchor_low:
            tried_from.setdefault(anchor_low, set()).add(cur_low_local)

    def _speculative_prefetch(target_name: str) -> None:
        if not profile.speculative_prefetch or not target_name:
            return
        k = target_name.strip().lower()
        if k in prefetch_futures:
            return
        prefetch_futures[k] = prefetch_pool.submit(wiki.fetch_page, target_name, use_cache=True)

    # Pre-fetch start page immediately while settling
    _speculative_prefetch(start_page)

    try:
     for hop_idx in range(1, max_hops + 1):
        hop_t0 = time.perf_counter()
        raw_title, cur_title = get_chromium_title(pilot)
        if not cur_title:
            stop_reason = "no_chromium_window"
            break

        # Guard: if delayed redirect carried us off Wikipedia, escape straight back before OCR/decision!
        if not _is_wikipedia_title(raw_title):
            if use_async_hud:
                _hud_update("backtracking", f"Left Wikipedia ('{raw_title[:36]}') -> Alt+Left", hop_idx=hop_idx, current_page=raw_title[:36])
                if hasattr(pilot, "emit_action_toast"):
                    pilot.emit_action_toast("Left Wikipedia!", f"Escaping '{raw_title[:36]}' via Alt+Left", kind="warn", icon="🚧", now=True)
            bt_ext = _run_backtrack_call(raw_title, steps=1, target_ancestor=breadcrumbs[-1] if breadcrumbs else start_page, emit_toast=False)
            escaped_external += 1
            backtracks += 1
            hops.append({
                "hop": hop_idx, "page": raw_title[:60], "action": "escape_external",
                "reason": f"left Wikipedia ('{raw_title[:48]}') -> escaped via Alt+Left",
                "deterministic": True, "p_arrived": 0.0, "progress_score": 0.0,
                "pick_choice": "other", "pick_conf": 0.0, "p_other": 0.0,
                "wiki_fetch_ms": 0.0, "wiki_cached": False, "decision_ms": 0.0,
                "semantic_wall_ms": 0.0, "decision_calls": 0, "input_tokens": 0, "output_tokens": 0,
                "capture_ms": 0.0, "screenshot_ms": 0.0, "ocr_ms": 0.0, "ocr_mode": "none",
                "box_ms": 0.0, "box_conf": 0.0, "click_ms": 0.0, "nav_wait_ms": bt_ext["ms"],
                "scrolls": 0, "find_jumps": 0, "backtrack": True, "backtrack_steps": int(bt_ext.get("steps_completed", 1)),
                "escaped_external": True, "misclick": False,
                "navigated_to": bt_ext["after_title"], "intended_target": None,
                "total_hop_ms": round((time.perf_counter() - hop_t0) * 1000.0, 1),
            })
            if verbose:
                print(f"  [hop {hop_idx}] ESCAPE-EXTERNAL '{raw_title[:42]}' -> '{bt_ext['after_title']}' ({bt_ext['ms']:.0f}ms)", flush=True)
            continue

        cur_low = cur_title.lower()
        visited.add(cur_low)
        if not breadcrumbs or breadcrumbs[-1].lower() != cur_low:
            breadcrumbs.append(cur_title)
        if not path_stack or path_stack[-1][0].lower() != cur_low:
            path_stack.append((cur_title, 0.0))

        _hud_update("deciding", f"Evaluating links on {cur_title}", hop_idx=hop_idx)

        can_backtrack = len(path_stack) > 1 and backtracks < max_backtracks
        parent_progress = path_stack[-2][1] if len(path_stack) > 1 else None

        # Fast exact-title arrival check BEFORE spawning screenshot/API threads (0 ms!)
        if cur_low == target_topic.strip().lower():
            arrived = True
            stop_reason = "arrived"
            hops.append({
                "hop": hop_idx, "page": cur_title, "action": "arrived",
                "reason": f"exact title match '{cur_title}' == '{target_topic}'",
                "deterministic": True, "p_arrived": 1.0, "progress_score": 4.0,
                "pick_choice": "other", "pick_conf": 1.0, "p_other": 1.0,
                "wiki_fetch_ms": 0.0, "wiki_cached": True, "decision_ms": 0.0,
                "semantic_wall_ms": 0.0, "decision_calls": 0, "input_tokens": 0, "output_tokens": 0,
                "capture_ms": 0.0, "screenshot_ms": 0.0, "ocr_ms": 0.0, "ocr_mode": "none",
                "box_ms": 0.0, "box_conf": 0.0, "click_ms": 0.0, "nav_wait_ms": 0.0,
                "scrolls": 0, "find_jumps": 0, "backtrack": False, "misclick": False,
                "navigated_to": None, "intended_target": None,
                "total_hop_ms": round((time.perf_counter() - hop_t0) * 1000.0, 1),
            })
            if verbose:
                print(f"  [hop {hop_idx}] ARRIVED '{cur_title}' (exact match, 0ms)", flush=True)
            break

        # ---- Stage 1 + 2: Semantic decision & Visual Capture (pipelined or serial) ----
        def _semantic_track() -> tuple[Any, dict[str, Any], int, int, float]:
            t_s0 = time.perf_counter()
            page = wiki.fetch_page(cur_title, use_cache=True)
            excluded = (visited | dead_ends | tried_from.get(cur_low, set())) - {target_topic.lower()}
            cands_all = _select_candidates(page.links, excluded, zone_prioritize=profile.zone_prioritize)

            # When above_fold_batch0 is enabled, Batch 0 presents strictly above-the-fold links
            # (lead_visible + infobox_top, plus direct target match if present anywhere on the page)
            # so gemini-decision-1 picks immediately clickable links at scroll=0!
            if profile.above_fold_batch0:
                norm_t = target_topic.strip().lower()
                direct = [c for c in cands_all if c["target"].lower() == norm_t or c["anchor"].lower() == norm_t]
                above = [c for c in cands_all if c.get("zone") in ("lead_visible", "infobox_top") and c not in direct]
                below = [c for c in cands_all if c not in direct and c not in above]
                batches = []
                b0 = (direct + above)[: profile.batch_size]
                if b0:
                    batches.append(b0)
                if below and profile.max_batches > 1:
                    extra_budget = profile.max_batches - 1
                    pos = 0
                    for bi in range(extra_budget):
                        rem = below[pos:]
                        if not rem:
                            break
                        if bi == extra_budget - 1 and len(rem) > profile.batch_size:
                            # Final batch stratifies across the rest of the article so deep body links stay reachable
                            half = profile.batch_size // 2
                            head_b = rem[:half]
                            tail = rem[half:]
                            need = profile.batch_size - half
                            step = max(1.0, len(tail) / max(1, need))
                            sampled_tail = [tail[int(i * step)] for i in range(need) if int(i * step) < len(tail)]
                            batches.append(head_b + sampled_tail)
                        else:
                            batches.append(rem[: profile.batch_size])
                        pos += profile.batch_size
                if not batches:
                    batches = [cands_all[: profile.batch_size]]
            else:
                batches = [
                    cands_all[i * profile.batch_size : (i + 1) * profile.batch_size]
                    for i in range(profile.max_batches)
                ]
                batches = [b for b in batches if b] or [[]]

            best_dec = None
            calls_made = 0
            in_tok = 0
            for b_idx, batch in enumerate(batches):
                has_more = (b_idx + 1) < len(batches)
                d = decide_hop(
                    page_title=page.title,
                    page_extract=page.extract,
                    target_topic=target_topic,
                    candidates=batch,
                    api_key=gemini_key,
                    can_backtrack=can_backtrack,
                    parent_progress=parent_progress,
                    has_more_links=has_more,
                    arrived_cutoff=profile.arrived_cutoff,
                    pick_cutoff=profile.pick_cutoff,
                    prob_backup_min=profile.prob_backup_min,
                    expand_max_prob=profile.expand_max_prob,
                    backtrack_progress_drop=profile.backtrack_progress_drop,
                    lead_bonus=profile.lead_bonus,
                    infobox_penalty=profile.infobox_penalty,
                )
                if not d.get("deterministic"):
                    calls_made += 1
                    usage = d.get("usage") or {}
                    in_tok += int(usage.get("total_input_tokens", 0) or 0)
                    out_t = int(usage.get("total_output_tokens", 0) or 0)
                    assert out_t == 0, f"Non-zero LLM output tokens detected: {out_t}"
                best_dec = d
                if d["action"] in ("arrived", "click_link", "backtrack", "stuck"):
                    break
            assert best_dec is not None
            return page, best_dec, calls_made, in_tok, round((time.perf_counter() - t_s0) * 1000.0, 1)

        # If a speculative prefetch for cur_title is already in flight, wait briefly for it so cache hits at 0 ms!
        pf = prefetch_futures.get(cur_low)
        if pf is not None and pf.done():
            try:
                pf.result()
            except Exception:
                pass

        # Prepare public Wikipedia anchor probes (+ banner markers until checked cleanly)
        probe_anchors: list[str] | None = None
        if profile.use_ocr_visibility_filter and cur_low in wiki._cache:
            probe_anchors = [lk.anchor for lk in wiki._cache[cur_low].links[:60]]
        if not banner_checked:
            probe_anchors = (probe_anchors or []) + list(BANNER_PROBE_PHRASES)

        def _capture_track() -> dict[str, Any]:
            if profile.paint_settle_ms > 0 and hop_idx > 1:
                time.sleep(profile.paint_settle_ms / 1000.0)
            return pilot.capture_for_pipeline(
                f"ep_{hop_idx}",
                window_scope="chromium",
                probe_phrases=probe_anchors,
                use_capture_scoped=profile.use_capture_scoped,
            )

        captured: dict[str, Any] | None = None
        if profile.pipeline_capture_and_decide:
            with ThreadPoolExecutor(max_workers=2) as ex:
                f_sem = ex.submit(_semantic_track)
                f_cap = ex.submit(_capture_track)
                page, decision, calls_made, in_tok, sem_wall_ms = f_sem.result()
                # If we already arrived or are backtracking, we still cleanly let capture finish (no orphaned future)
                captured = f_cap.result()
        else:
            page, decision, calls_made, in_tok, sem_wall_ms = _semantic_track()

        # Auto-dismiss advertising/donation/cookie banner immediately on first view so content fills viewport
        if not banner_checked and captured is not None:
            if captured["pre_res"].ocr_mode != "none":
                banner_checked = True
            matched_str = " ".join(captured["pre_res"].matched_phrases or [])
            if detect_banner_in_text(matched_str) and hasattr(pilot, "dismiss_page_banner"):
                banner_checked = True
                d_res = pilot.dismiss_page_banner(
                    captured["scrubbed_img"],
                    window_scope="chromium",
                    clients=captured["clients"],
                    phys_offset=captured["phys_offset"],
                    phys_size=captured["phys_size"],
                    ocr_text=matched_str,
                )
                if d_res.get("dismissed"):
                    if verbose:
                        print(f"  [banner] Auto-dismissed '{d_res.get('banner_hit')}' banner at {d_res.get('center_px')} ({d_res.get('box_ms')}ms)", flush=True)
                    time.sleep(0.25)
                    captured = None

        decision_calls += calls_made
        total_input_tokens += in_tok
        path_stack[-1] = (page.title, float(decision.get("progress_score", 0.0)))

        hop_rec: dict[str, Any] = {
            "hop": hop_idx,
            "page": page.title,
            "action": decision["action"],
            "reason": decision["reason"],
            "deterministic": bool(decision.get("deterministic")),
            "p_arrived": decision.get("p_arrived", 0.0),
            "progress_score": decision.get("progress_score", 0.0),
            "pick_choice": decision.get("pick_choice", ""),
            "pick_conf": decision.get("pick_conf", 0.0),
            "p_other": decision.get("p_other", 0.0),
            "wiki_fetch_ms": page.fetch_ms,
            "wiki_cached": page.from_cache,
            "decision_ms": decision.get("latency_ms", 0.0),
            "semantic_wall_ms": sem_wall_ms,
            "decision_calls": calls_made,
            "input_tokens": in_tok,
            "output_tokens": 0,
            "capture_ms": captured["capture_total_ms"] if captured else 0.0,
            "screenshot_ms": captured["screenshot_wall_ms"] if captured else 0.0,
            "ocr_ms": round(captured["pre_res"].latency_ms, 1) if captured else 0.0,
            "ocr_mode": captured["pre_res"].ocr_mode if captured else "none",
            "box_ms": 0.0,
            "box_conf": 0.0,
            "click_ms": 0.0,
            "nav_wait_ms": 0.0,
            "scrolls": 0,
            "find_jumps": 0,
            "backtrack": False,
            "misclick": False,
            "navigated_to": None,
            "intended_target": None,
        }

        if decision["action"] == "arrived":
            arrived = True
            stop_reason = "arrived"
            hop_rec["total_hop_ms"] = round((time.perf_counter() - hop_t0) * 1000.0, 1)
            hops.append(hop_rec)
            if verbose:
                print(
                    f"  [hop {hop_idx}] ARRIVED '{page.title}' (p={decision['p_arrived']:.3f}, "
                    f"det={decision['deterministic']}, {hop_rec['total_hop_ms']:.0f}ms)",
                    flush=True,
                )
            break

        if decision["action"] == "backtrack" or (
            can_backtrack
            and decision["action"] == "click_link"
            and not decision.get("deterministic")
            and float(decision.get("pick_conf", 1.0)) < 0.65
            and len(path_stack) >= 4
            and all(float(sc) < 0.65 for _, sc in path_stack[-3:])
        ):
            if not can_backtrack:
                stop_reason = "stuck_cannot_backtrack"
                hop_rec["total_hop_ms"] = round((time.perf_counter() - hop_t0) * 1000.0, 1)
                hops.append(hop_rec)
                break
            cur_prog = float(decision.get("progress_score", 0.0))
            bt_steps, bt_why, bt_target = plan_backtrack_steps(
                path_stack, tried_from, current_progress=cur_prog, max_steps=min(3, len(path_stack) - 1)
            )
            bt_steps = max(1, bt_steps)
            _hud_update(
                "backtracking",
                f"Backtracking {bt_steps} step(s) to '{bt_target}': {bt_why}",
                hop_idx=hop_idx,
            )
            bt = _run_backtrack_call(raw_title, steps=bt_steps, target_ancestor=bt_target)
            _apply_backtrack_unwind(bt_steps, bt, page.title)
            backtracks += 1
            hop_rec["action"] = "backtrack"
            hop_rec["backtrack"] = True
            hop_rec["backtrack_steps"] = int(bt.get("steps_completed", bt_steps))
            hop_rec["nav_wait_ms"] = bt["ms"]
            hop_rec["navigated_to"] = bt["after_title"]
            hop_rec["total_hop_ms"] = round((time.perf_counter() - hop_t0) * 1000.0, 1)
            hops.append(hop_rec)
            if verbose:
                print(
                    f"  [hop {hop_idx}] BACKTRACK x{hop_rec['backtrack_steps']} '{page.title}' -> '{bt['after_title']}' "
                    f"({bt_why}; {decision['reason']}, {hop_rec['total_hop_ms']:.0f}ms)",
                    flush=True,
                )
            continue

        if decision["action"] != "click_link":
            stop_reason = decision["action"]
            hop_rec["total_hop_ms"] = round((time.perf_counter() - hop_t0) * 1000.0, 1)
            hops.append(hop_rec)
            break

        # Build ranked click queue: chosen link first, then top ranked backups.
        # If OCR viewport visibility probes ran, promote a strong backup that is PROVEN visible on screen
        # over an off-screen #1 pick to avoid wasting ~1.2s on Ctrl+F + 2nd capture!
        visible_set = (
            {p.strip().lower() for p in captured["pre_res"].matched_phrases}
            if (captured is not None and profile.use_ocr_visibility_filter and captured["pre_res"].matched_phrases)
            else set()
        )
        click_queue: list[dict[str, Any]] = []
        if decision.get("chosen"):
            ch = dict(decision["chosen"])
            ch["_prob"] = float(decision.get("pick_conf", 0.0))
            click_queue.append(ch)
        for rk in decision.get("ranked", []):
            if not any(x["target"].lower() == rk["target"].lower() for x in click_queue):
                click_queue.append({
                    "anchor": rk["anchor"],
                    "target": rk["target"],
                    "zone": rk.get("zone", "body_upper"),
                    "_prob": float(rk.get("prob", 0.0)),
                })

        if visible_set and len(click_queue) >= 2 and not decision.get("deterministic"):
            top_vis = click_queue[0]["anchor"].strip().lower() in visible_set
            if not top_vis:
                for alt_i in range(1, min(len(click_queue), 4)):
                    alt = click_queue[alt_i]
                    if alt["anchor"].strip().lower() in visible_set and alt.get("_prob", 0.0) >= 0.14:
                        click_queue.insert(0, click_queue.pop(alt_i))
                        break

        # ---- Stage 3: Visual Grounding + Click + Navigation Wait ----
        if click_queue:
            s_rect = (
                pilot._scope_rect_from_clients(captured.get("clients", []), "chromium")
                if (captured is not None and hasattr(pilot, "_scope_rect_from_clients"))
                else None
            )
            _hud_update(
                "clicking",
                f"Clicking '{click_queue[0]['anchor']}' -> {click_queue[0]['target']}",
                hop_idx=hop_idx,
                confidence=float(decision.get("pick_conf", 0.0)),
                scope_rect=s_rect,
            )
        navigated = False
        after_title = cur_title
        chosen_clicked: dict[str, Any] | None = None
        hop_box_ms = 0.0
        hop_click_ms = 0.0
        hop_nav_ms = 0.0
        hop_box_conf = 0.0

        for cand_i, cand in enumerate(click_queue[: profile.max_click_candidates]):
            zone = cand.get("zone", "body_upper")
            # If OCR proved anchor is NOT visible on screen (or zone is known below fold),
            # jump directly with Ctrl+F instead of burning a wasted scroll=0 box miss + extra capture!
            ocr_known_offscreen = bool(visible_set) and (cand["anchor"].strip().lower() not in visible_set)
            used_jump_for_cand = False
            if (zone in ("lead_below", "body_upper", "body_lower") or ocr_known_offscreen) and profile.use_find_jump:
                _find_jump_to_anchor(pilot, cand["anchor"])
                find_jumps_total += 1
                hop_rec["find_jumps"] += 1
                used_jump_for_cand = True
                captured = None  # Need fresh frame at new scroll position

            for scroll_try in range(profile.max_scrolls + 1):
                if captured is None:
                    captured = pilot.capture_for_pipeline(
                        f"ep_{hop_idx}_c{cand_i}_s{scroll_try}",
                        window_scope="chromium",
                        use_capture_scoped=profile.use_capture_scoped,
                    )
                    hop_rec["capture_ms"] = round(hop_rec["capture_ms"] + captured["capture_total_ms"], 1)
                    hop_rec["screenshot_ms"] = round(hop_rec["screenshot_ms"] + captured["screenshot_wall_ms"], 1)
                    hop_rec["ocr_ms"] = round(hop_rec["ocr_ms"] + captured["pre_res"].latency_ms, 1)
                    hop_rec["ocr_mode"] = captured["pre_res"].ocr_mode

                res = _locate_and_click_wiki_link(
                    pilot,
                    captured,
                    cand,
                    step_id=f"hop{hop_idx}_c{cand_i}_s{scroll_try}",
                    title=f"Hop {hop_idx}: '{cand['anchor']}' -> {cand['target']}",
                    note=f"Surf -> {target_topic}: '{cand['anchor']}' ({zone})",
                    profile=profile,
                )
                captured = None  # consumed
                box_calls += 1
                b_ms = float(res.get("box_ms") or res.get("extra", {}).get("box_ms") or 0.0)
                b_conf = float(res.get("confidence") or res.get("extra", {}).get("confidence") or 0.0)
                a_ms = float(res.get("act_ms") or res.get("extra", {}).get("act_ms") or 0.0)
                found = bool(res.get("found", res.get("extra", {}).get("found", False)))
                hop_box_ms += b_ms
                hop_click_ms += a_ms
                hop_box_conf = b_conf

                if found:
                    box_hits += 1
                    # Speculatively prefetch intended target Wikipedia page DURING Chromium navigation!
                    _speculative_prefetch(cand["target"])
                    changed, _after_raw, new_title, wait_ms = _wait_after_click(pilot, raw_title, profile)
                    hop_nav_ms += wait_ms
                    if changed and _after_raw and not _is_wikipedia_title(_after_raw):
                        # External-Domain Escape Guard: left Wikipedia (e.g., Google Books citation link)!
                        # Immediately Alt+Left back to our Wikipedia article in ~150ms without wasting a hop.
                        if use_async_hud:
                            _hud_update("backtracking", f"Left Wikipedia ('{_after_raw[:32]}') -> Alt+Left back", hop_idx=hop_idx, current_page=cur_title)
                            if hasattr(pilot, "emit_action_toast"):
                                pilot.emit_action_toast("Left Wikipedia!", f"Escaping '{_after_raw[:36]}' via Alt+Left", kind="warn", icon="🚧", now=True)
                        bt_esc = _run_backtrack_call(_after_raw, steps=1, target_ancestor=cur_title, emit_toast=False)
                        hop_nav_ms += bt_esc["ms"]
                        escaped_external += 1
                        hop_rec["escaped_external"] = True
                        tried_from.setdefault(cur_low, set()).add(cand["target"].lower())
                        misclicks += 1
                        continue
                    if changed and new_title and new_title.lower() != cur_low:
                        navigated = True
                        after_title = new_title
                        chosen_clicked = cand
                        break

                # If not found (or click didn't navigate): try Ctrl+F jump once if enabled and not yet jumped
                if not used_jump_for_cand and profile.use_find_jump:
                    _find_jump_to_anchor(pilot, cand["anchor"])
                    find_jumps_total += 1
                    hop_rec["find_jumps"] += 1
                    used_jump_for_cand = True
                    continue

                if not found and res.get("hud_shield_hit") and scroll_try < profile.max_scrolls:
                    # Target landed under bottom-center HUD capsule; nudge viewport slightly up and retry
                    _scroll_chromium(pilot, delta=-4)
                    scrolls_total += 1
                    hop_rec["scrolls"] += 1
                    continue

                if scroll_try < profile.max_scrolls:
                    _scroll_chromium(pilot, delta=-7)
                    scrolls_total += 1
                    hop_rec["scrolls"] += 1

            if navigated:
                break
            # Return to top before trying next backup link
            if cand_i + 1 < min(len(click_queue), profile.max_click_candidates):
                pilot.act([{"do": "key", "key": "Home"}], window_scope="chromium", focus=True, park=False)
                time.sleep(0.10)

        hop_rec["box_ms"] = round(hop_box_ms, 1)
        hop_rec["box_conf"] = round(hop_box_conf, 3)
        hop_rec["click_ms"] = round(hop_click_ms, 1)
        hop_rec["nav_wait_ms"] = round(hop_nav_ms, 1)

        if navigated and chosen_clicked is not None:
            tried_from.setdefault(cur_low, set()).add(chosen_clicked["target"].lower())
            hop_rec["intended_target"] = chosen_clicked["target"]
            hop_rec["navigated_to"] = after_title
            # Check if visual click hit an adjacent link instead of intended target
            if after_title.lower() != chosen_clicked["target"].lower():
                hop_rec["misclick"] = True
                misclicks += 1
            hop_rec["total_hop_ms"] = round((time.perf_counter() - hop_t0) * 1000.0, 1)
            hops.append(hop_rec)
            if verbose:
                mc = " [ADJACENT]" if hop_rec["misclick"] else ""
                print(
                    f"  [hop {hop_idx}] '{page.title}' --('{chosen_clicked['anchor']}' [{chosen_clicked.get('zone')}], "
                    f"pick={decision['pick_conf']:.2f}, box={hop_box_conf:.2f})--> '{after_title}'{mc} | "
                    f"total={hop_rec['total_hop_ms']:.0f}ms "
                    f"(wiki={page.fetch_ms:.0f}, dec={decision['latency_ms']:.0f}, cap={hop_rec['capture_ms']:.0f}, "
                    f"box={hop_box_ms:.0f}, nav={hop_nav_ms:.0f})",
                    flush=True,
                )
        else:
            # Visual click failed for all candidates: multi-step backtrack if on weak branch
            if can_backtrack:
                bt_steps, bt_why, bt_target = plan_backtrack_steps(
                    path_stack, tried_from, current_progress=float(decision.get("progress_score", 0.0)), max_steps=min(3, len(path_stack) - 1)
                )
                bt_steps = max(1, bt_steps)
                _hud_update("backtracking", f"Visual miss -> backtracking {bt_steps} step(s) to '{bt_target}'", hop_idx=hop_idx)
                bt = _run_backtrack_call(raw_title, steps=bt_steps, target_ancestor=bt_target)
                _apply_backtrack_unwind(bt_steps, bt, page.title)
                backtracks += 1
                hop_rec["action"] = "backtrack_visual_miss"
                hop_rec["backtrack"] = True
                hop_rec["backtrack_steps"] = int(bt.get("steps_completed", bt_steps))
                hop_rec["nav_wait_ms"] = round(hop_nav_ms + bt["ms"], 1)
                hop_rec["navigated_to"] = bt["after_title"]
                hop_rec["total_hop_ms"] = round((time.perf_counter() - hop_t0) * 1000.0, 1)
                hops.append(hop_rec)
                if verbose:
                    print(
                        f"  [hop {hop_idx}] VISUAL-MISS BACKTRACK x{hop_rec['backtrack_steps']} '{page.title}' -> '{bt['after_title']}' "
                        f"({bt_why}, {hop_rec['total_hop_ms']:.0f}ms)",
                        flush=True,
                    )
            else:
                stop_reason = "visual_click_failed"
                hop_rec["total_hop_ms"] = round((time.perf_counter() - hop_t0) * 1000.0, 1)
                hops.append(hop_rec)
                break

    finally:
        prefetch_pool.shutdown(wait=False)

    # Final exact arrival check in case we landed on target on the final hop
    if not arrived:
        _, final_title = get_chromium_title(pilot)
        if final_title.lower() == target_topic.lower():
            arrived = True
            stop_reason = "arrived"

    ep_wall_ms = round((time.perf_counter() - t_ep0) * 1000.0, 1)
    # Exclude the zero-click terminal arrival check from per-attempt click hop latency,
    # and report BOTH all-step latency and navigation-attempt latency transparently!
    attempt_hops = [h for h in hops if h["action"] != "arrived"]
    attempt_ms = [h["total_hop_ms"] for h in attempt_hops]
    all_hop_ms = [h["total_hop_ms"] for h in hops]
    mean_attempt_ms = round(statistics.mean(attempt_ms), 1) if attempt_ms else 0.0

    if use_async_hud:
        if arrived and (not breadcrumbs or breadcrumbs[-1].lower() != target_topic.strip().lower()):
            breadcrumbs.append(target_topic)
        _hud_update(
            "done" if arrived or stop_reason == "max_hops" else "error",
            (
                f"Arrived '{target_topic}' in {len(attempt_hops)} hops ({mean_attempt_ms:.0f}ms avg)"
                if arrived
                else f"Stopped: {stop_reason}"
            ),
            hop_idx=len(hops),
            confidence=1.0 if arrived else None,
            latency_ms=mean_attempt_ms,
            ttl_ms=6000,
        )
        if arrived and hasattr(pilot, "emit_action_toast"):
            pilot.emit_action_toast("Arrived", target_topic, kind="success", icon="✓", now=False)
        if hasattr(pilot, "flush_audit"):
            pilot.flush_audit(timeout_s=5.0)

    return {
        "profile": profile.name,
        "start_page": start_page,
        "target_topic": target_topic,
        "start_nav_ms": nav_start["ms"],
        "arrived": arrived,
        "stop_reason": stop_reason,
        "episode_wall_ms": ep_wall_ms,
        "total_hops": len(hops),
        "attempt_hops": len(attempt_hops),
        "mean_attempt_ms": mean_attempt_ms,
        "p50_attempt_ms": round(statistics.median(attempt_ms), 1) if attempt_ms else 0.0,
        "mean_all_step_ms": round(statistics.mean(all_hop_ms), 1) if all_hop_ms else 0.0,
        "backtracks": backtracks,
        "escaped_external": escaped_external,
        "misclicks": misclicks,
        "scrolls": scrolls_total,
        "find_jumps": find_jumps_total,
        "decision_calls": decision_calls,
        "box_calls": box_calls,
        "box_hit_rate": round(box_hits / box_calls, 3) if box_calls else 0.0,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "mean_pick_conf": round(
            statistics.mean([h["pick_conf"] for h in attempt_hops if not h["deterministic"]]), 3
        ) if any(not h["deterministic"] for h in attempt_hops) else 1.0,
        "mean_box_conf": round(
            statistics.mean([h["box_conf"] for h in attempt_hops if h["box_conf"] > 0]), 3
        ) if any(h["box_conf"] > 0 for h in attempt_hops) else 0.0,
        "path": [h["page"] for h in hops],
        "hops": hops,
    }


def summarize_suite(episodes: list[dict[str, Any]], profile: HarnessProfile, target_hop_s: float = 2.0) -> dict[str, Any]:
    """Aggregate honest per-stage latency, accuracy, confidence, backtrack, and cost metrics."""
    attempt_hops = [h for ep in episodes for h in ep["hops"] if h["action"] != "arrived"]
    attempt_ms = [h["total_hop_ms"] for h in attempt_hops]
    sorted_ms = sorted(attempt_ms)
    p95_idx = min(len(sorted_ms) - 1, int(round(0.95 * (len(sorted_ms) - 1)))) if sorted_ms else 0

    def _mean(key: str) -> float:
        vals = [float(h.get(key, 0.0)) for h in attempt_hops]
        return round(statistics.mean(vals), 1) if vals else 0.0

    n_ep = len(episodes)
    n_ok = sum(1 for ep in episodes if ep["arrived"])
    mean_ms = round(statistics.mean(attempt_ms), 1) if attempt_ms else 0.0
    p50_ms = round(statistics.median(attempt_ms), 1) if attempt_ms else 0.0
    p95_ms = round(sorted_ms[p95_idx], 1) if sorted_ms else 0.0

    # Diagnose dominant latency bottleneck automatically for self-improvement loop!
    stage_means = {
        "wiki_fetch_ms": _mean("wiki_fetch_ms"),
        "decision_ms": _mean("decision_ms"),
        "capture_ms": _mean("capture_ms"),
        "screenshot_ms": _mean("screenshot_ms"),
        "ocr_ms": _mean("ocr_ms"),
        "box_ms": _mean("box_ms"),
        "click_ms": _mean("click_ms"),
        "nav_wait_ms": _mean("nav_wait_ms"),
    }
    bottleneck = max(
        ("wiki_fetch_ms", "decision_ms", "screenshot_ms", "ocr_ms", "box_ms", "click_ms", "nav_wait_ms"),
        key=lambda k: stage_means[k],
    )

    total_out_tokens = sum(ep["total_output_tokens"] for ep in episodes)
    assert total_out_tokens == 0, f"Zero-LLM invariant violated: output_tokens={total_out_tokens}"

    return {
        "profile": profile.name,
        "profile_config": profile.to_dict(),
        "episodes_total": n_ep,
        "episodes_arrived": n_ok,
        "success_rate": round(n_ok / n_ep, 3) if n_ep else 0.0,
        "total_attempt_hops": len(attempt_hops),
        "mean_hop_ms": mean_ms,
        "p50_hop_ms": p50_ms,
        "p95_hop_ms": p95_ms,
        "target_hop_ms": round(target_hop_s * 1000.0, 1),
        "meets_latency_target": (mean_ms <= target_hop_s * 1000.0) if attempt_hops else False,
        "stage_means_ms": stage_means,
        "dominant_bottleneck": bottleneck,
        "total_backtracks": sum(ep["backtracks"] for ep in episodes),
        "total_misclicks": sum(ep["misclicks"] for ep in episodes),
        "total_scrolls": sum(ep["scrolls"] for ep in episodes),
        "total_find_jumps": sum(ep["find_jumps"] for ep in episodes),
        "mean_pick_conf": round(
            statistics.mean([ep["mean_pick_conf"] for ep in episodes]), 3
        ) if episodes else 0.0,
        "mean_box_conf": round(
            statistics.mean([ep["mean_box_conf"] for ep in episodes if ep["mean_box_conf"] > 0]), 3
        ) if any(ep["mean_box_conf"] > 0 for ep in episodes) else 0.0,
        "total_input_tokens": sum(ep["total_input_tokens"] for ep in episodes),
        "total_output_tokens": total_out_tokens,
        "episodes": episodes,
    }


def run_benchmark_suite(
    *,
    host: str = "waffle",
    start_page: str = "United Nations",
    targets: list[str],
    profile: HarnessProfile,
    out_dir: pathlib.Path,
    max_hops: int = 10,
    max_backtracks: int = 3,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run all `targets` sequentially on `host` under `profile` and save full telemetry JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gemini_key = resolve_gemini_decisions_key()
    ssh_target, label = resolve_host(host)
    wiki = FastWikiClient(use_cdn_html=profile.use_cdn_html)

    episodes: list[dict[str, Any]] = []
    with OmarchyPilot(
        host=ssh_target,
        backend_name="openrouter-hybrid",
        out_dir=out_dir / "audit_frames",
        run_id=f"wiki-bench-{profile.name}",
        send_vlogs=profile.send_vlogs,
        agent_name=f"WikiBench:{profile.name[:12]}",
        agent_color="#10B981",
        park_cursor=profile.park_cursor,
        capture_format=profile.capture_format,
        capture_quality=profile.capture_quality,
        capture_scale=profile.capture_scale,
        async_audit=profile.async_audit,
    ) as pilot:
        pilot.clear_live_overlays()
        pre_info = pilot.remote.call({"op": "info"})
        if pre_info.get("locked"):
            raise DesktopLocked(
                f"{label} is currently locked (Wayland session lock active). "
                "Unlock the desktop (e.g. via Selkies) and re-run."
            )
        if verbose:
            print(
                f"\n=== Suite [{profile.name}] on {label} | start='{start_page}' | targets={targets} ===",
                flush=True,
            )
        for idx, topic in enumerate(targets, start=1):
            if verbose:
                print(f"\n-- Episode {idx}/{len(targets)}: '{start_page}' -> '{topic}' --", flush=True)
            try:
                ep = run_episode(
                    pilot=pilot,
                    wiki=wiki,
                    gemini_key=gemini_key,
                    start_page=start_page,
                    target_topic=topic,
                    profile=profile,
                    max_hops=max_hops,
                    max_backtracks=max_backtracks,
                    verbose=verbose,
                )
            except PilotPaused as e:
                print(f"PAUSED by human on {label}: {e}", flush=True)
                break
            episodes.append(ep)
        pilot.flush_audit(timeout_s=15.0)
        pilot_cost = round(pilot.total_cost_usd, 6)
        cred_alerts = pilot.credential_alerts
        pre_redacted = pilot.pre_redacted_count

    summary = summarize_suite(episodes, profile)
    summary["host"] = label
    summary["pilot_cost_usd"] = pilot_cost
    summary["gemini_cost_usd"] = round((summary["total_input_tokens"] / 1_000_000.0) * 0.10, 6)
    summary["total_cost_usd"] = round(pilot_cost + summary["gemini_cost_usd"], 6)
    summary["credential_alerts"] = cred_alerts
    summary["pre_redacted_count"] = pre_redacted
    (out_dir / f"summary_{profile.name}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
