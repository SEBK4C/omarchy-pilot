"""
Stock Excalidraw (`https://excalidraw.com`) Live Native Bridge & Deterministic Slide Compiler.

Design goals:
1. 100% default software: drives unmodified `https://excalidraw.com` running in normal Chromium
   over loopback CDP (`--remote-debugging-port`) by discovering Excalidraw's own React fiber
   `excalidrawAPI` (`updateScene`, `scrollToContent`, `getSceneElements`) — with `localStorage`
   persistence happening natively inside Excalidraw itself so the user can pan, drag, edit,
   or export as normal Excalidraw at any moment.
2. Human-edit preservation: tags agent-generated elements via deterministic `ag_...` IDs and
   detects any user-added or user-repositioned elements before every update so human edits are
   never overwritten.
3. Zero-overlap multi-archetype Slide Frame compiler: takes high-level semantic slide specs
   (NEVER raw LLM coordinates!) and compiles them into crisp Excalidraw `frame` slides laid
   out horizontally (`x = slide_idx * SLIDE_STRIDE`) with strict safe inner margins (clear of
   Excalidraw's top-left hamburger menu and bottom toolbar), bound text containers, typed
   dialectic arrows (`supports`, `contradicts`, `causes`, `assumes`, `synthesizes`, `verifies`),
   speaker/role color coding, and smooth `scrollToContent` slide switching.
4. Pure-math geometry verifier: measures exact AABB box overlaps, frame overflows, word
   density, and relational edge richness directly from the compiled Excalidraw elements.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import textwrap
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any

# Excalidraw slide frame geometry tuned for 960x570 quarter-screen viewport
SLIDE_W = 920
SLIDE_H = 520
SLIDE_STRIDE = 1800  # generous horizontal gap between slide frames

# Safe inner margins inside each slide frame (keeps clear of frame label, top-left menu, bottom toolbar)
SAFE_LEFT = 34
SAFE_RIGHT = SLIDE_W - 34
SAFE_TOP = 84       # below header title + subtitle/speaker strip
SAFE_BOTTOM = SLIDE_H - 46  # above bottom takeaway/source footer bar

_CAUSAL_WIDE_GAP = 88.0
_MIN_ARROW_LENGTH = 28.0
_FLOATING_LABEL_GAP = 8.0
_ARROW_LABEL_LIMIT = 18
_SPOTLIGHT_ELBOW_OFFSET = 28.0
_HERO_STOP_WORDS = set(
    "a an and are as at be by for from in is it of on or s that the this to was were with".split()
)

# Ulm / Swiss editorial plate: two inks (obsidian structure, optical cobalt) plus one tension
# colour (signal vermilion), a mineral brass for figures and a single deep navy anchor for the
# synthesis. `bg` is the card wash, `stroke` its 1px hairline, `datum` the 4px top datum bar
# (None = open card without a bar), `text` the ink. Every pairing holds >= 4.5:1 text contrast.
INK = "#13171d"            # obsidian ink
INK_QUIET = "#55606e"      # graphite secondary (mono metadata)
PLATE = "#f4f5f2"          # architectural alabaster slide plate
PLATE_RULE = "#c5cbc2"     # frame + footer hairline
HEADER_RULE = "#8e979f"    # razor graphite rule under the title
COMPARE_RULE = "#a7aea6"   # dashed spine between comparison columns
COBALT = "#1d54b5"         # optical cobalt
VERMILION = "#c93b1b"      # signal vermilion
BRASS = "#8f5b0a"          # bronze-ochre
NAVY = "#132238"           # deep cobalt-slate anchor

# Excalidraw native font families: 2 = Helvetica (editorial sans), 3 = Cascadia (mono index/meta).
FONT_SANS = 2
FONT_MONO = 3

ROLE_STYLES: dict[str, dict[str, Any]] = {
    # Neutral structure: framing, premises, open questions
    "question":    {"bg": "#f7f8f5", "stroke": "#949ea8", "datum": None,      "text": INK},
    "host":        {"bg": "#eaece8", "stroke": "#949ea8", "datum": INK,       "text": INK},
    "mechanism":   {"bg": "#eaece8", "stroke": "#949ea8", "datum": "#2a3340", "text": INK},
    "assumption":  {"bg": "#f7f8f5", "stroke": "#949ea8", "datum": None,      "text": INK},
    # Optical cobalt: claims and what grounds them
    "claim":       {"bg": "#dce4f2", "stroke": "#a7b8da", "datum": COBALT,    "text": INK},
    "evidence":    {"bg": "#e6edf8", "stroke": "#b3c3e2", "datum": COBALT,    "text": INK},
    "verified":    {"bg": "#e6edf8", "stroke": COBALT,    "datum": COBALT,    "text": INK},
    "contrast":    {"bg": "#e9edf3", "stroke": "#a9b4c6", "datum": "#0e2f66", "text": INK},
    # Signal vermilion: the counter-position
    "objection":   {"bg": "#f6dfd8", "stroke": "#e0ae9f", "datum": VERMILION, "text": INK},
    "tension":     {"bg": "#f6dfd8", "stroke": VERMILION, "datum": None,      "text": INK},
    # Mineral brass: figures
    "stat":        {"bg": "#f3ece0", "stroke": "#d5c29f", "datum": BRASS,     "text": INK},
    # The one full-contrast anchor
    "synthesis":   {"bg": NAVY,      "stroke": NAVY,      "datum": None,      "text": "#f2f4f0"},
}
_DOTTED_ROLES = ("assumption", "question")
_DASHED_ROLES = ("tension",)
_DATUM_H = 4.0
_SANS_ADVANCE = 0.52  # Helvetica wrap budget: real mixed-case ~0.47em, caps-heavy names ~0.55em

EDGE_STYLES: dict[str, dict[str, Any]] = {
    "supports":    {"stroke": COBALT,    "style": "solid",  "width": 2.0},
    "verifies":    {"stroke": COBALT,    "style": "solid",  "width": 2.0},
    "causes":      {"stroke": "#2a3340", "style": "solid",  "width": 2.0},
    "leads_to":    {"stroke": "#2a3340", "style": "solid",  "width": 2.0},
    "contradicts": {"stroke": VERMILION, "style": "dashed", "width": 2.5},
    "risk":        {"stroke": VERMILION, "style": "dashed", "width": 2.5},
    "contrasts":   {"stroke": "#5f6a78", "style": "dashed", "width": 2.0},
    "assumes":     {"stroke": "#5f6a78", "style": "dotted", "width": 2.0},
    "synthesizes": {"stroke": NAVY,      "style": "solid",  "width": 2.0},
    "questions":   {"stroke": "#5f6a78", "style": "dotted", "width": 2.0},
    "refines":     {"stroke": "#2a3340", "style": "solid",  "width": 1.5},
}


@dataclass
class SlideNode:
    id: str
    label: str
    role: str = "claim"          # claim|host|evidence|verified|stat|objection|tension|assumption|synthesis|mechanism|question
    detail: str = ""             # optional compact 2nd line (e.g. "90,000+ UK Biobank" or "Speaker claim")
    speaker: str = ""            # optional short tag ("Hinton", "Walker", "Bartlett", "Wiki")
    lane: str = ""               # optional column/side hint ("left"|"right"|"center"|"top"|"bottom")


@dataclass
class SlideEdge:
    src: str
    dst: str
    relation: str = "causes"     # supports|verifies|causes|contradicts|contrasts|assumes|synthesizes|questions|refines
    label: str = ""              # ultra-short verb label (1-3 words, e.g. "10,000x faster", "but", "verified")


@dataclass
class SlideSpec:
    slide_id: str
    slide_num: int
    title: str
    archetype: str = "dialectic"  # dialectic|causal_chain|stat_spotlight|comparison_matrix|concept_map
    subtitle: str = ""            # e.g. timestamp + topic tag "06:10 · Digital vs Biological Learning"
    hero_stat: str = ""           # optional big figure for stat_spotlight (e.g. "57% higher risk")
    hero_caption: str = ""        # short context for hero_stat
    takeaway: str = ""            # 1-line audience takeaway pinned at bottom strip
    source_badge: str = ""        # e.g. "Wiki: UK Biobank (500k participants)"
    nodes: list[SlideNode] = field(default_factory=list)
    edges: list[SlideEdge] = field(default_factory=list)


def _stable_seed(key: str) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 2_000_000_000


def _word_truncate(text: str, max_chars: int) -> str:
    s = " ".join((text or "").split()).strip()
    if len(s) <= max_chars:
        return s
    cut = s[: max_chars - 1].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return (cut if len(cut) >= max_chars // 2 else s[: max_chars - 1]) + "…"


def _speaker_words(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", (text or "").casefold())


def _hero_content_tokens(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.casefold())) - _HERO_STOP_WORDS


def _hero_target(spec: SlideSpec, nodes: list[SlideNode]) -> SlideNode:
    hero_tokens = _hero_content_tokens(f"{spec.hero_stat} {spec.hero_caption}")

    def score(node: SlideNode) -> tuple[int, int]:
        role = (node.role or "").lower()
        preference = 2 if role in ("claim", "thesis", "stat") else int(role != "synthesis")
        shared = hero_tokens & _hero_content_tokens(f"{node.label} {node.detail}")
        return len(shared), preference

    best = max(nodes, key=score)
    if score(best)[0]:
        return best
    return next((node for node in nodes if (node.role or "").lower() != "synthesis"), nodes[0])


def _arrow_label_text(edge: SlideEdge) -> str:
    return _word_truncate(edge.label, _ARROW_LABEL_LIMIT)


def _ccw(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> bool:
    return (cy - ay) * (bx - ax) > (by - ay) * (cx - ax)


def _segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    p4: tuple[float, float],
) -> bool:
    return (_ccw(p1[0], p1[1], p3[0], p3[1], p4[0], p4[1]) != _ccw(p2[0], p2[1], p3[0], p3[1], p4[0], p4[1])) and (
        _ccw(p1[0], p1[1], p2[0], p2[1], p3[0], p3[1]) != _ccw(p1[0], p1[1], p2[0], p2[1], p4[0], p4[1])
    )


def _segment_hits_box(
    p1: tuple[float, float],
    p2: tuple[float, float],
    box: tuple[float, float, float, float],
    pad: float = 4.0,
) -> bool:
    bx, by, bw, bh = box
    x0, y0, x1, y1 = bx - pad, by - pad, bx + bw + pad, by + bh + pad
    if max(p1[0], p2[0]) <= x0 or min(p1[0], p2[0]) >= x1:
        return False
    if max(p1[1], p2[1]) <= y0 or min(p1[1], p2[1]) >= y1:
        return False
    # Check endpoint interior or edge intersection
    for px, py in (p1, p2):
        if x0 < px < x1 and y0 < py < y1:
            return True
    edges = [
        ((x0, y0), (x1, y0)),
        ((x1, y0), (x1, y1)),
        ((x1, y1), (x0, y1)),
        ((x0, y1), (x0, y0)),
    ]
    return any(_segments_intersect(p1, p2, e0, e1) for e0, e1 in edges)


def _arrow_label_center(points: list[tuple[float, float]]) -> tuple[float, float]:
    # Excalidraw attaches bound text to the middle vertex or the middle segment.
    mid = len(points) // 2
    x, y = points[mid]
    if len(points) % 2 == 0:
        prev_x, prev_y = points[mid - 1]
        x, y = (x + prev_x) * 0.5, (y + prev_y) * 0.5
    return x, y


def _is_short_horizontal_arrow(path: list[tuple[float, float]]) -> bool:
    return (
        len(path) == 2
        and abs(round(path[1][1] - path[0][1], 1)) <= 12.0
        and abs(round(path[1][0] - path[0][0], 1)) < 150.0
    )


def _arrow_label_rect(
    path: list[tuple[float, float]], size: tuple[float, float], gap: float | None = None,
) -> tuple[float, float, float, float]:
    x, y = _arrow_label_center(path)
    w, h = size
    return x - w * 0.5, y - (h * 0.5 if gap is None else h + gap), w, h


def _rects_overlap(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return min(ax + aw, bx + bw) > max(ax, bx) and min(ay + ah, by + bh) > max(ay, by)


def _arrow_paths_cross(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> bool:
    return any(
        _segments_intersect(a0, a1, b0, b1)
        for a0, a1 in zip(a, a[1:])
        for b0, b1 in zip(b, b[1:])
    )


def _route_arrow_points(
    src_id: str,
    dst_id: str,
    slots: dict[str, tuple[float, float, float, float]],
    ox: float,
    *,
    label_size: tuple[float, float] | None,
    placed_labels: list[tuple[float, float, float, float]],
    placed_paths: list[list[tuple[float, float]]],
    allow_detours: bool = False,
) -> list[tuple[float, float]]:
    """Choose a route with room for its label and a distinct approach to its target."""
    a = slots[src_id]
    b = slots[dst_id]
    others = [r for nid, r in slots.items() if nid not in (src_id, dst_id)]
    p0, p1 = _edge_anchor_points(a, b)

    # Try routing via distinct lanes in the center corridor or safe outer gutters to cleanly bypass blocking boxes!
    acx, acy = a[0] + a[2] * 0.5, a[1] + a[3] * 0.5
    bcx, bcy = b[0] + b[2] * 0.5, b[1] + b[3] * 0.5
    center_x = ox + SLIDE_W * 0.5
    # Offset left-side vs right-side center-corridor arrows laterally (+/- 34px) and spread target ports on wide boxes
    # so two top-row -> bottom-synthesis arrows run parallel cleanly instead of crossing/smudging labels!
    on_left = acx < center_x
    inner_edge = a[0] + a[2] if on_left else a[0]
    corridor_half_width = center_x - inner_edge if on_left else inner_edge - center_x
    lane_offset = 34.0
    if label_size and corridor_half_width > 0:
        lane_offset = min(lane_offset, max(0.0, corridor_half_width - label_size[0] * 0.5 - 4.0))
    side_lane_dx = -lane_offset if on_left else lane_offset
    lane_x = center_x + side_lane_dx
    port_offset = -54.4 if on_left else 54.4
    target_port_x = max(b[0] + 36.0, min(b[0] + b[2] - 36.0, b[0] + b[2] * 0.5 + port_offset))

    # Keep outer gutters strictly >= 56px inside the slide frame so bound arrow labels NEVER cross frame borders!
    left_gutter = ox + 56.0
    right_gutter = ox + SLIDE_W - 58.0
    top_gutter = max(SAFE_TOP - 8.0, min(a[1], b[1]) - 18.0)
    bot_gutter = min(SAFE_BOTTOM + 6.0, max(a[1] + a[3], b[1] + b[3]) + 18.0)

    # Compute clean vertical corridor left of right-side stack (ideal for stat_spotlight bypasses!)
    mid_corridor_x = min(a[0], b[0]) - 24.0
    if mid_corridor_x < ox + SAFE_LEFT + 12.0:
        mid_corridor_x = center_x

    inner_port_x = a[0] + a[2] + 6.0 if on_left else a[0] - 6.0
    near_corner_y = a[1] + a[3] - 10.0 if bcy > acy else a[1] + 10.0
    corner_port_x = a[0] + a[2] - 24.0 if on_left else a[0] + 24.0
    corner_port_y = a[1] + a[3] + 6.0 if bcy > acy else a[1] - 6.0
    lane_y = (acy + bcy) * 0.5 + (-14.0 if on_left else 14.0)
    target_port_y = b[1] - 6.0 if bcy > acy else b[1] + b[3] + 6.0

    # Candidate 3-point & 4-point waypoints (side-separated center lanes first, then inner/outer gutters!)
    candidates: list[list[tuple[float, float]]] = [
        [p0, p1],
        [(inner_port_x, acy), (lane_x, lane_y), (target_port_x, target_port_y)],
        # Clear an incoming cross-column arrow by exiting nearer the destination row.
        [(inner_port_x, near_corner_y), (lane_x, lane_y), (target_port_x, target_port_y)],
        [(corner_port_x, corner_port_y), (lane_x, lane_y), (target_port_x, target_port_y)],
        # Classic center vertical corridor
        [
            (inner_port_x, acy),
            (center_x, (acy + bcy) * 0.5),
            (bcx, target_port_y),
        ],
        # Inner-left corridor beside a stacked column (e.g. stat_spotlight right column)
        [(a[0] - 6.0, acy), (mid_corridor_x, (acy + bcy) * 0.5), (b[0] - 6.0, bcy)],
        # Over-top arc (cleanly skips middle box in horizontal causal_chain!)
        [(acx, a[1] - 6.0), (acx, top_gutter), (bcx, top_gutter), (bcx, b[1] - 6.0)],
        # Under-row arc (cleanly passes through horizontal gutter between top & bottom rows!)
        [(acx, a[1] + a[3] + 6.0), (acx, bot_gutter), (bcx, bot_gutter), (bcx, b[1] + b[3] + 6.0)],
        # Safe outer right/left gutters (58px inside frame border!)
        [(a[0] + a[2] + 6.0, acy), (right_gutter, (acy + bcy) * 0.5), (b[0] + b[2] + 6.0, bcy)],
        [(a[0] - 6.0, acy), (left_gutter, (acy + bcy) * 0.5), (b[0] - 6.0, bcy)],
    ]

    all_obstacles = list(others)
    # Include inset src/dst boxes so routed paths never slice through their own endpoints either!
    for end_box in (a, b):
        if end_box[2] > 20 and end_box[3] > 20:
            all_obstacles.append((end_box[0] + 8.0, end_box[1] + 8.0, end_box[2] - 16.0, end_box[3] - 16.0))

    def route_cost(path: list[tuple[float, float]]) -> tuple[int, bool, int]:
        hits = sum(
            _segment_hits_box(p_i, p_j, ob, pad=2.0)
            for p_i, p_j in zip(path, path[1:])
            for ob in all_obstacles
        )
        length = sum(math.dist(p_i, p_j) for p_i, p_j in zip(path, path[1:]))
        conflicts = sum(
            _arrow_paths_cross(path, other)
            or math.dist(path[-1], other[-1]) < 16.0
            or math.dist(path[0], other[-1]) < 16.0
            or math.dist(path[-1], other[0]) < 16.0
            for other in placed_paths
        )
        label_conflicts = 0
        if label_size:
            gap = _FLOATING_LABEL_GAP if _is_short_horizontal_arrow(path) else None
            label = _arrow_label_rect(path, label_size, gap)
            x, y, w, h = label
            label_conflicts = sum(_rects_overlap(label, prior) for prior in placed_labels)
            label_conflicts += sum(_rects_overlap(label, box) for box in slots.values())
            label_conflicts += x < ox + 4 or x + w > ox + SLIDE_W - 4 or y < SAFE_TOP - 8 or y + h > SAFE_BOTTOM + 6
        return hits, length < _MIN_ARROW_LENGTH, conflicts + label_conflicts

    min_gutter_x = ox + SAFE_LEFT + 14.0
    max_gutter_x = ox + SAFE_RIGHT - 14.0
    for path in candidates:
        # Keep the waypoints clear of the border while retaining the box perimeter ports.
        path[1:-1] = [(min(max(x, min_gutter_x), max_gutter_x), y) for x, y in path[1:-1]]

    if allow_detours:
        # Try direct routes via different ports along the facing sides.
        if a[0] == b[0]:
            candidates.extend(
                [(a[0] + a[2] * fraction, p0[1]), (b[0] + b[2] * fraction, p1[1])]
                for fraction in (0.25, 0.75, 0.15, 0.85)
            )
        elif a[1] == b[1]:
            candidates.extend(
                [(p0[0], a[1] + a[3] * fraction), (p1[0], b[1] + b[3] * fraction)]
                for fraction in (0.25, 0.75)
            )
    best = min(candidates, key=route_cost)
    best_cost = route_cost(best)
    if not allow_detours or best_cost == (0, False, 0):
        return best

    # Try waypoints in the spaces between card boundaries.
    def side_ports(box: tuple[float, float, float, float]) -> list[tuple[float, float]]:
        x, y, w, h = box
        return [(x - 6, y + h / 2), (x + w + 6, y + h / 2), (x + w / 2, y - 6), (x + w / 2, y + h + 6)]

    def lane_centers(bounds: set[float]) -> list[float]:
        guides = sorted(bounds)
        return [(lo + hi) / 2 for lo, hi in zip(guides, guides[1:]) if hi - lo > 4]

    xs = lane_centers({ox + 2, ox + SLIDE_W - 2} | {edge for x, _, w, _ in slots.values() for edge in (x, x + w)})
    ys = lane_centers({SAFE_TOP - 8, SAFE_BOTTOM + 6} | {edge for _, y, _, h in slots.values() for edge in (y, y + h)})
    waypoints = sorted(
        ((x, y) for x in xs for y in ys),
        key=lambda point: math.dist(p0, point) + math.dist(point, p1),
    )
    start_ports, end_ports = side_ports(a), side_ports(b)
    for waypoint in waypoints:
        if label_size and any(_rects_overlap(_arrow_label_rect([waypoint], label_size), box) for box in slots.values()):
            continue
        for start in start_ports:
            for end in end_ports:
                path = [start, waypoint, end]
                cost = route_cost(path)
                if cost == (0, False, 0):
                    return path
                if cost < best_cost:
                    best, best_cost = path, cost
    return best


def _balanced_wrap(text: str, width: int) -> list[str]:
    """Wrap at `width`, then narrow the measure while the line count holds so no line is a widow."""
    lines = textwrap.wrap(text, width=width)
    if len(lines) < 2:
        return lines
    best = lines
    for w in range(width - 1, max(8, width // 2) - 1, -1):
        trial = textwrap.wrap(text, width=w)
        if len(trial) != len(lines):
            break
        best = trial
    return best


def _fit_node_text(
    label: str,
    detail: str,
    box_w: float,
    box_h: float,
    max_size: int = 16,
    advance: float = 0.57,
) -> tuple[str, int, float, float]:
    """
    Zero-truncation adaptive node text fitter: wraps `label` and optional `detail` and selects
    the largest readable font size (`max_size` down to 12) whose wrapped text fits strictly inside
    `(box_w - 14, box_h - 10)` WITHOUT silently chopping off words! `advance` is the face's
    average glyph width in em (0.57 suits the hand-drawn face, 0.52 caps-heavy Helvetica).
    """
    clean_label = " ".join((label or "").split()).strip()
    clean_detail = " ".join((detail or "").split()).strip()

    for font_sz in (sz for sz in (22, 20, 18, 17, 16, 15, 14, 13, 12) if sz <= max(12, max_size)):
        # Same advance as the width check below, so wrapping never overshoots its own test.
        max_chars = max(14, int((box_w - 24.0) / (font_sz * advance)))
        l_lines = _balanced_wrap(clean_label, max_chars) or [clean_label]
        all_lines = list(l_lines)
        if clean_detail:
            d_lines = _balanced_wrap(f"— {clean_detail}", max_chars)
            all_lines.extend(d_lines)
        txt = "\n".join(all_lines)
        _, th = _estimate_text_box(txt, font_sz)
        tw = round(max(24.0, max(len(ln) for ln in all_lines) * font_sz * advance + 10.0), 1)
        if tw <= box_w - 14.0 and th <= box_h - 10.0:
            return txt, font_sz, tw, th

    # Extreme fallback at 12px: word-boundary truncate cleanly only if text is genuinely huge
    font_sz = 12
    max_chars = max(16, int((box_w - 22.0) / (font_sz * 0.56)))
    max_lines = max(2, int((box_h - 12.0) / (font_sz * 1.28)))
    l_lines = textwrap.wrap(clean_label, width=max_chars)[: max(1, max_lines - (1 if clean_detail else 0))]
    all_lines = list(l_lines)
    if clean_detail and len(all_lines) < max_lines:
        rem = max_lines - len(all_lines)
        d_lines = textwrap.wrap(f"— {clean_detail}", width=max_chars)[:rem]
        all_lines.extend(d_lines)
    txt = "\n".join(all_lines)
    tw, th = _estimate_text_box(txt, font_sz)
    return txt, font_sz, min(tw, box_w - 12.0), min(th, box_h - 10.0)


def _base_el(el_id: str, el_type: str, frame_id: str | None, idx: int, **extra: Any) -> dict[str, Any]:
    now = int(time.time() * 1000)
    # Lexicographic fractional-style index for Excalidraw element ordering
    order_index = f"a{idx:04d}"
    d: dict[str, Any] = {
        "id": el_id,
        "type": el_type,
        "x": 0,
        "y": 0,
        "width": 100,
        "height": 60,
        "angle": 0,
        "strokeColor": INK,
        "backgroundColor": "transparent",
        "fillStyle": "solid",
        "strokeWidth": 1,
        "strokeStyle": "solid",
        "roughness": 0,  # architectural drafting precision, never the hand-drawn wobble
        "opacity": 100,
        "groupIds": [],
        "frameId": frame_id,
        "index": order_index,
        "roundness": None,  # sharp plate corners
        "seed": _stable_seed(el_id),
        "version": 2,
        "versionNonce": _stable_seed(f"{el_id}:{now // 1000}"),
        "isDeleted": False,
        "boundElements": None,
        "updated": now,
        "link": None,
        "locked": False,
    }
    d.update(extra)
    return d


def _text_el(
    el_id: str, frame_id: str, idx: int, text: str, *, x: float, y: float, width: float, height: float,
    font_size: float, family: int = FONT_SANS, color: str = INK, align: str = "left",
    valign: str = "top", line_height: float = 1.2, container_id: str | None = None, **extra: Any,
) -> dict[str, Any]:
    return _base_el(
        el_id, "text", frame_id, idx,
        x=round(x, 1), y=round(y, 1), width=round(width, 1), height=round(height, 1),
        text=text, originalText=text, fontSize=font_size, fontFamily=family,
        textAlign=align, verticalAlign=valign, containerId=container_id,
        lineHeight=line_height, autoResize=True, strokeColor=color, **extra,
    )


def _plate_el(
    el_id: str, frame_id: str, idx: int, x: float, y: float, w: float, h: float, fill: str,
    stroke: str = "transparent", **extra: Any,
) -> dict[str, Any]:
    """A crisp filled polygon (closed Excalidraw `line`) for plates, datum bars and rules.

    Lines are decoration to the geometry verifier, so plates and datum bars never count as
    content boxes in overlap, crossing or frame checks.
    """
    pts = [[0, 0], [round(w, 1), 0], [round(w, 1), round(h, 1)], [0, round(h, 1)], [0, 0]]
    return _base_el(
        el_id, "line", frame_id, idx,
        x=round(x, 1), y=round(y, 1), width=round(w, 1), height=round(h, 1), points=pts,
        polygon=True, backgroundColor=fill, strokeColor=stroke, strokeWidth=1, **extra,
    )


def _rule_el(el_id: str, frame_id: str, idx: int, x: float, y: float, w: float, color: str, **extra: Any) -> dict[str, Any]:
    return _base_el(
        el_id, "line", frame_id, idx, x=round(x, 1), y=round(y, 1), width=round(w, 1), height=0,
        points=[[0, 0], [round(w, 1), 0]], strokeColor=color, strokeWidth=1, **extra,
    )


def _sans_w(text: str, font_size: float) -> float:
    # Conservative Helvetica advance for mixed-case English (real average ~0.50em).
    return max(len(ln) for ln in text.split("\n")) * font_size * 0.55


def _mono_w(text: str, font_size: float) -> float:
    # Cascadia advance is 1200/2048 em; round up for safety.
    return max(len(ln) for ln in text.split("\n")) * font_size * 0.6


def _estimate_text_box(text: str, font_size: int) -> tuple[float, float]:
    lines = text.split("\n") or [""]
    longest = max(len(ln) for ln in lines)
    # Conservative routing/fit estimate (sized for the wider hand-drawn face, kept so slot and
    # label geometry stay byte-stable); Helvetica (fontFamily 2) renders ~12% narrower.
    w = max(24.0, longest * font_size * 0.57 + 10.0)
    h = max(font_size * 1.25, len(lines) * font_size * 1.28)
    return round(w, 1), round(h, 1)


def _compute_slots(spec: SlideSpec, ox: float, oy: float) -> dict[str, tuple[float, float, float, float]]:
    """
    Deterministic non-overlapping slot geometry inside slide frame `(ox, oy, SLIDE_W, SLIDE_H)`.
    Every slot stays strictly inside `[ox+SAFE_LEFT, ox+SAFE_RIGHT] x [oy+SAFE_TOP, oy+SAFE_BOTTOM]`.
    """
    nodes = spec.nodes[:8]  # hard cap at 8 nodes per slide for 3-second broadcast scannability
    n = len(nodes)
    if n == 0:
        return {}

    inner_x = ox + SAFE_LEFT
    inner_y = oy + SAFE_TOP
    inner_w = SAFE_RIGHT - SAFE_LEFT   # 852 px
    inner_h = SAFE_BOTTOM - SAFE_TOP   # 390 px
    arch = (spec.archetype or "dialectic").lower()

    slots: dict[str, tuple[float, float, float, float]] = {}

    if arch == "stat_spotlight" and spec.hero_stat:
        hero_w = 276.0
        hero_gap = 76.0  # Room for the hero arrow and its floating label.
        right_x = inner_x + hero_w + hero_gap
        right_nodes = nodes[:3]
        outer_node_ids = {node.id for node in right_nodes[::2]}
        bypass_labels = [
            _estimate_text_box(label, 13)[0]
            for edge in spec.edges[:10]
            if len(right_nodes) == 3 and edge.src != edge.dst and {edge.src, edge.dst} == outer_node_ids
            and (label := _arrow_label_text(edge))
        ]
        gutter = max(
            SLIDE_W - SAFE_RIGHT + 68.0,
            _SPOTLIGHT_ELBOW_OFFSET + _FLOATING_LABEL_GAP + max(bypass_labels, default=0.0) + 4.0,
        )
        right_w = ox + SLIDE_W - gutter - right_x
        rn = len(right_nodes)
        gap = 50.0
        card_h = min(94.0, (inner_h - gap * max(0, rn - 1)) / max(1, rn))
        start_y = inner_y + (inner_h - (card_h * rn + gap * max(0, rn - 1))) * 0.5
        for i, nd in enumerate(right_nodes):
            slots[nd.id] = (right_x, start_y + i * (card_h + gap), right_w, card_h)
        return slots

    if arch == "causal_chain":
        # Top horizontal flow of 3-4 primary nodes + optional bottom evidence/implication row
        top_count = min(n, 3 if n <= 5 else 4)
        top_nodes = nodes[:top_count]
        bot_nodes = nodes[top_count:]
        gx = _CAUSAL_WIDE_GAP if top_count <= 3 else 30.0
        if top_count <= 3:
            adjacent_pairs = {frozenset((a.id, b.id)) for a, b in zip(top_nodes, top_nodes[1:])}
            long_label_widths = [
                _estimate_text_box(label, 13)[0] + 6.0
                for edge in spec.edges[:10]
                if frozenset((edge.src, edge.dst)) in adjacent_pairs and len(label := _arrow_label_text(edge)) > 13
            ]
            gx = max((gx, *long_label_widths))
        cw_top = (inner_w - gx * (top_count - 1)) / top_count
        if not bot_nodes:
            ch = min(132.0, inner_h * 0.55)
            y0 = inner_y + (inner_h - ch) * 0.45
            for i, nd in enumerate(top_nodes):
                slots[nd.id] = (inner_x + i * (cw_top + gx), y0, cw_top, ch)
        else:
            ch_top = 128.0
            ch_bot = 112.0
            y_top = inner_y + 22.0
            y_bot = inner_y + inner_h - ch_bot - 14.0
            for i, nd in enumerate(top_nodes):
                slots[nd.id] = (inner_x + i * (cw_top + gx), y_top, cw_top, ch_top)
            bc = len(bot_nodes)
            gx_b = 38.0
            cw_bot = min(340.0, (inner_w - gx_b * (bc - 1)) / bc)
            total_bw = cw_bot * bc + gx_b * (bc - 1)
            bx0 = inner_x + (inner_w - total_bw) * 0.5
            for i, nd in enumerate(bot_nodes):
                slots[nd.id] = (bx0 + i * (cw_bot + gx_b), y_bot, cw_bot, ch_bot)
        return slots

    if arch in ("dialectic", "comparison_matrix"):
        comparison = arch == "comparison_matrix"
        left_nodes: list[SlideNode] = []
        right_nodes: list[SlideNode] = []
        synth_nodes: list[SlideNode] = []

        for nd in nodes:
            r = (nd.role or "").lower()
            ln = (nd.lane or "").lower()
            bottom = (
                r == "synthesis" and n >= 5 and not synth_nodes and ln not in ("left", "right")
                if comparison
                else ln == "bottom" or (r == "synthesis" and not synth_nodes and n >= 3)
            )
            if bottom:
                synth_nodes.append(nd)
            elif ln == "left":
                left_nodes.append(nd)
            elif ln == "right":
                right_nodes.append(nd)
            elif r in ("objection", "tension", "evidence", "verified", "stat"):
                right_nodes.append(nd)
            else:
                left_nodes.append(nd)

        # Balance inferred placements while keeping comparison cards in their explicit columns.
        for larger, smaller in ((left_nodes, right_nodes), (right_nodes, left_nodes)):
            for i in reversed(range(len(larger))):
                if len(larger) - len(smaller) <= 1:
                    break
                if not comparison or (larger[i].lane or "").lower() not in ("left", "right"):
                    smaller.append(larger.pop(i))

        center_gap = 136.0  # generous middle corridor so horizontal arrows & verb labels never squeeze
        col_w = (inner_w - center_gap) / 2.0  # 358 px each
        comparison_rows = max(len(left_nodes), len(right_nodes))
        synth_h = 0.0
        if synth_nodes:
            synth_h = 80.0 if not comparison and comparison_rows <= 2 else 82.0
        avail_h = inner_h - (synth_h + 44.0 if synth_nodes else 0.0)

        def place_col(col: list[SlideNode], x0: float) -> None:
            # Comparison cards share row guides, including when one side has an unpaired row.
            m = comparison_rows if comparison else len(col)
            if m == 0:
                return
            if m <= 2:
                gy, max_ch = (64.0, 98.0) if comparison else (56.0, 96.0)
            else:
                gy, max_ch = (36.0 if comparison and m >= 4 else 50.0), 102.0
                if comparison:
                    gy = min(gy, (avail_h - 36.0 * m) / (m - 1))
            ch = min(max_ch, (avail_h - gy * (m - 1)) / m)
            total_h = ch * m + gy * (m - 1)
            y0 = inner_y + (avail_h - total_h) * 0.5
            for i, nd in enumerate(col):
                slots[nd.id] = (x0, y0 + i * (ch + gy), col_w, ch)

        place_col(left_nodes, inner_x)
        place_col(right_nodes, inner_x + col_w + center_gap)

        if synth_nodes:
            sc = len(synth_nodes)
            gx_s = 24.0
            sw = min(560.0, (inner_w - gx_s * (sc - 1)) / sc)
            sx0 = inner_x + (inner_w - (sw * sc + gx_s * (sc - 1))) * 0.5
            sy0 = inner_y + inner_h - synth_h - 6.0
            for i, nd in enumerate(synth_nodes):
                slots[nd.id] = (sx0 + i * (sw + gx_s), sy0, sw, synth_h)
        return slots

    # Default: concept_map — central hub + radial satellites (strictly non-overlapping!)
    hub = nodes[0]
    sats = nodes[1:]
    hub_w, hub_h = 240.0, 98.0
    hcx = inner_x + inner_w * 0.5
    hcy = inner_y + inner_h * 0.5
    slots[hub.id] = (hcx - hub_w * 0.5, hcy - hub_h * 0.5, hub_w, hub_h)
    if not sats:
        return slots

    # Fixed collision-free ring slots around hub
    sat_w, sat_h = 226.0, 88.0
    ring_left = inner_x + 8.0
    ring_right = inner_x + inner_w - sat_w - 8.0
    ring = [
        (ring_left, inner_y + 12.0),                                      # top-left
        (ring_right, inner_y + 12.0),                                     # top-right
        (ring_left, inner_y + inner_h - sat_h - 12.0),                     # bottom-left
        (ring_right, inner_y + inner_h - sat_h - 12.0),                    # bottom-right
        (hcx - sat_w * 0.5, inner_y),                                      # top-center
        (hcx - sat_w * 0.5, inner_y + inner_h - sat_h),                    # bottom-center
        (ring_left, hcy - sat_h * 0.5),                                   # mid-left
    ]
    for nd, (sx, sy) in zip(sats, ring):
        slots[nd.id] = (sx, sy, sat_w, sat_h)
    return slots


def _edge_anchor_points(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """
    Choose facing box perimeter ports between rect a=(x,y,w,h) and rect b=(x,y,w,h)
    such that the straight segment NEVER clips through either a's or b's own corners!
    """
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    acx, acy = ax + aw * 0.5, ay + ah * 0.5
    bcx, bcy = bx + bw * 0.5, by + bh * 0.5
    gap = 6.0

    # Strict non-overlapping side tests first (guarantees zero self-box corner slicing!)
    # 1. b is clearly below a -> exit bottom of a, enter top of b (aligned horizontally into b's top span!)
    if by >= ay + ah - 2.0:
        px0 = max(ax + 24.0, min(ax + aw - 24.0, bcx))
        px1 = max(bx + 24.0, min(bx + bw - 24.0, acx))
        return (px0, ay + ah + gap), (px1, by - gap)
    # 2. b is clearly above a -> exit top of a, enter bottom of b
    if ay >= by + bh - 2.0:
        px0 = max(ax + 24.0, min(ax + aw - 24.0, bcx))
        px1 = max(bx + 24.0, min(bx + bw - 24.0, acx))
        return (px0, ay - gap), (px1, by + bh + gap)
    # 3. b is clearly to the right of a -> exit right of a, enter left of b
    if bx >= ax + aw - 2.0:
        py0 = max(ay + 18.0, min(ay + ah - 18.0, bcy))
        py1 = max(by + 18.0, min(by + bh - 18.0, acy))
        return (ax + aw + gap, py0), (bx - gap, py1)
    # 4. b is clearly to the left of a -> exit left of a, enter right of b
    if ax >= bx + bw - 2.0:
        py0 = max(ay + 18.0, min(ay + ah - 18.0, bcy))
        py1 = max(by + 18.0, min(by + bh - 18.0, acy))
        return (ax - gap, py0), (bx + bw + gap, py1)

    dx, dy = bcx - acx, bcy - acy
    if abs(dx) >= abs(dy):
        return ((ax + aw + gap, acy), (bx - gap, bcy)) if dx >= 0 else ((ax - gap, acy), (bx + bw + gap, bcy))
    return ((acx, ay + ah + gap), (bcx, by - gap)) if dy >= 0 else ((acx, ay - gap), (bcx, by + bh + gap))


def compile_slide_elements(spec: SlideSpec, slide_index: int, primary_guest: str = "") -> list[dict[str, Any]]:
    """Compile a slide, rerouting the remaining edges after each removal."""
    ox = float(slide_index * SLIDE_STRIDE)
    slots = _compute_slots(spec, ox, 0.0)
    edges: list[tuple[int, SlideEdge]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for i, edge in enumerate(spec.edges[:10]):
        pair = min(edge.src, edge.dst), max(edge.src, edge.dst)
        if edge.src == edge.dst or edge.src not in slots or edge.dst not in slots or pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        edges.append((i, edge))
    fallback = not edges
    if fallback:
        visible_ids = list(dict.fromkeys(node.id for node in spec.nodes if node.id in slots))[:4]
        edges = [(i, SlideEdge(src, dst)) for i, (src, dst) in enumerate(zip(visible_ids, visible_ids[1:]))]

    def render(selected: list[tuple[int, SlideEdge]], *, allow_detours: bool = False) -> list[dict[str, Any]]:
        return _compile_slide_elements(
            spec, slide_index, slots, selected,
            primary_guest=primary_guest, fallback=fallback, allow_detours=allow_detours,
        )

    center_x = ox + SLIDE_W * 0.5
    left = {node_id for node_id, (x, _, w, _) in slots.items() if x + w < center_x}
    right = {node_id for node_id, (x, _, _, _) in slots.items() if x > center_x}
    synthesis = {node.id for node in spec.nodes if (node.role or "").lower() == "synthesis"}

    def removal_priority(edge: SlideEdge) -> tuple[bool, bool]:
        across_columns = (edge.src in left and edge.dst in right) or (edge.src in right and edge.dst in left)
        contrast = (edge.relation or "").lower() in ("contrasts", "contradicts") and across_columns
        return edge.dst in synthesis, contrast

    def violations(geom: dict[str, Any]) -> int:
        return sum(geom[key] for key in (
            "overlap_pairs", "frame_overflows", "arrow_box_crossings", "arrow_arrow_crossings", "arrow_label_collisions",
            "arrow_label_box_collisions", "arrowhead_collisions", "short_arrow_stubs",
        ))

    elements = render(edges)
    geometry = analyze_slide_geometry(elements)
    minimum = 0 if geometry["arrow_count"] > len(edges) else 1
    if not violations(geometry) or not edges:
        return elements

    trial = render(edges, allow_detours=True)
    trial_geometry = analyze_slide_geometry(trial)
    if not violations(trial_geometry):
        return trial

    def try_removal(i: int) -> tuple[tuple[int, bool, bool, int], list[dict[str, Any]], dict[str, Any]]:
        edge_index, edge = edges[i]
        trial = render(edges[:i] + edges[i + 1:])
        geom = analyze_slide_geometry(trial)
        return (violations(geom), *removal_priority(edge), -edge_index), trial, geom

    original_edges = edges.copy()
    while violations(geometry) and len(edges) > minimum:
        best_index, (_, elements, geometry) = min(
            enumerate(try_removal(i) for i in range(len(edges))), key=lambda candidate: candidate[1][0]
        )
        edges.pop(best_index)
    if violations(geometry) and len(edges) == 1:
        # If the greedy sequence leaves a difficult edge, try a wider route before giving it up.
        alternatives = [item for item in original_edges if item[0] != edges[0][0]]
        alternatives.sort(key=lambda item: removal_priority(item[1]), reverse=True)
        for edge in edges + alternatives:
            trial = render([edge], allow_detours=True)
            geom = analyze_slide_geometry(trial)
            if not violations(geom):
                return trial
            if violations(geom) < violations(geometry):
                elements, geometry = trial, geom
    return elements


def _compile_slide_elements(
    spec: SlideSpec,
    slide_index: int,
    slots: dict[str, tuple[float, float, float, float]],
    edges: list[tuple[int, SlideEdge]],
    *,
    primary_guest: str = "",
    fallback: bool = False,
    allow_detours: bool = False,
) -> list[dict[str, Any]]:
    ox = float(slide_index * SLIDE_STRIDE)
    oy = 0.0
    fid = f"ag_frame_{spec.slide_id}"
    elements: list[dict[str, Any]] = []
    seq = slide_index * 200

    def next_seq() -> int:
        nonlocal seq
        seq += 1
        return seq

    # 1. Native Excalidraw Frame (acts as a real Presentation Slide!) + locked alabaster plate
    frame_name = f"Slide {spec.slide_num} · {spec.title[:48]}"
    elements.append(
        _base_el(
            fid,
            "frame",
            None,
            next_seq(),
            x=ox,
            y=oy,
            width=SLIDE_W,
            height=SLIDE_H,
            name=frame_name,
            customData={"spec_edges_count": len(spec.edges)},
            strokeColor=PLATE_RULE,
            strokeWidth=1,
        )
    )
    # Locked so clicks and drags pass through to the cards and to human drawings.
    elements.append(
        _plate_el(f"ag_plate_{spec.slide_id}", fid, next_seq(), ox, oy, SLIDE_W, SLIDE_H, PLATE,
                  stroke=PLATE_RULE, locked=True, customData={"decoration": "plate"})
    )

    # 2. Editorial header: display title, quiet mono timestamp on the title baseline, one rule.
    title_fs = 25
    title_txt = _word_truncate(spec.title or f"Slide {spec.slide_num}", 56)
    title_w = min(_sans_w(title_txt, title_fs) + 4.0, SAFE_RIGHT - SAFE_LEFT)
    sub_fs = 12
    sub_txt = ""
    sub_w = 0.0
    if spec.subtitle:
        sub_budget = int((SAFE_RIGHT - SAFE_LEFT - 10) / (sub_fs * 0.6))
        sub_txt = _word_truncate(spec.subtitle, sub_budget)
        sub_w = _mono_w(sub_txt, sub_fs) + 2.0
    inline_sub = bool(sub_txt) and title_w + 28.0 + sub_w <= SAFE_RIGHT - SAFE_LEFT
    title_y = oy + (26.0 if inline_sub or not sub_txt else 14.0)
    elements.append(
        _text_el(f"ag_title_{spec.slide_id}", fid, next_seq(), title_txt,
                 x=ox + SAFE_LEFT, y=title_y, width=title_w, height=title_fs * 1.2, font_size=title_fs)
    )
    if sub_txt:
        # Excalidraw baselines: Helvetica sits 21.75px into a 25px/1.2 line, Cascadia 11.4px into 12px/1.2.
        sub_y = title_y + 10.4 if inline_sub else title_y + 37.0
        sub_x = ox + SAFE_RIGHT - sub_w if inline_sub else ox + SAFE_LEFT
        elements.append(
            _text_el(f"ag_sub_{spec.slide_id}", fid, next_seq(), sub_txt,
                     x=sub_x, y=sub_y, width=sub_w, height=sub_fs * 1.2, font_size=sub_fs,
                     family=FONT_MONO, color=INK_QUIET, align="right" if inline_sub else "left")
        )
    elements.append(
        _rule_el(f"ag_div_{spec.slide_id}", fid, next_seq(), ox + SAFE_LEFT, oy + 70.0,
                 SAFE_RIGHT - SAFE_LEFT, HEADER_RULE)
    )

    # 3. Optional Hero Stat Card (for stat_spotlight archetype)
    hero_rect: tuple[float, float, float, float] | None = None
    hero_box: dict[str, Any] | None = None
    if (spec.archetype or "").lower() == "stat_spotlight" and spec.hero_stat:
        hx = ox + SAFE_LEFT
        hy = oy + SAFE_TOP + 26.0
        hw = 276.0
        hh = 266.0
        hero_rect = (hx, hy, hw, hh)
        hero_group = [f"ag_grp_{spec.slide_id}_hero"]
        hero_box = _base_el(
            f"ag_hero_{spec.slide_id}",
            "rectangle",
            fid,
            next_seq(),
            x=hx,
            y=hy,
            width=hw,
            height=hh,
            backgroundColor=ROLE_STYLES["stat"]["bg"],
            strokeColor=ROLE_STYLES["stat"]["stroke"],
            strokeWidth=1,
            groupIds=hero_group,
        )
        elements.append(hero_box)
        elements.append(
            _plate_el(f"ag_herodatum_{spec.slide_id}", fid, next_seq(), hx, hy, hw, 6.0, BRASS,
                      groupIds=hero_group, customData={"decoration": "datum", "datumFor": hero_box["id"]})
        )
        stat_txt = _word_truncate(spec.hero_stat, 22)
        stat_fs = 56 if len(stat_txt) <= 7 else (44 if len(stat_txt) <= 10 else (32 if len(stat_txt) <= 15 else 26))
        stw = min(_sans_w(stat_txt, stat_fs) + 8.0, hw - 32.0)
        elements.append(
            _text_el(f"ag_heroval_{spec.slide_id}", fid, next_seq(), stat_txt,
                     x=hx + (hw - stw) * 0.5, y=hy + 64.0, width=stw, height=stat_fs * 1.15,
                     font_size=stat_fs, color=BRASS, align="center", valign="middle",
                     line_height=1.15, groupIds=hero_group)
        )
        # Hairline between the figure and what it measures.
        elements.append(
            _rule_el(f"ag_herorule_{spec.slide_id}", fid, next_seq(), hx + hw * 0.5 - 24.0,
                     hy + 64.0 + stat_fs * 1.15 + 16.0, 48.0, BRASS, groupIds=hero_group)
        )
        if spec.hero_caption:
            cap_txt, cap_fs, cw, ch = _fit_node_text(spec.hero_caption, "", hw - 40.0, 96.0, 16, _SANS_ADVANCE)
            cw = min(cw, hw - 32.0)
            elements.append(
                _text_el(f"ag_herocap_{spec.slide_id}", fid, next_seq(), cap_txt,
                         x=hx + (hw - cw) * 0.5, y=hy + 64.0 + stat_fs * 1.15 + 34.0, width=cw, height=ch,
                         font_size=cap_fs, align="center", line_height=1.25, groupIds=hero_group)
            )

    # 4. Compute deterministic non-overlapping node slots
    arch_low = (spec.archetype or "dialectic").lower()
    center_x = ox + SLIDE_W * 0.5
    left_slots = [slot for slot in slots.values() if slot[0] + slot[2] < center_x]
    right_slots = [slot for slot in slots.values() if slot[0] > center_x]
    compare_spine: float | None = None
    if arch_low == "comparison_matrix" and left_slots and right_slots:
        compare_spine = center_x
        column_slots = left_slots + right_slots
        top = min(y for _, y, _, _ in column_slots)
        height = max(y + h for _, y, _, h in column_slots) - top
        elements.append(
            _base_el(
                f"ag_compare_div_{spec.slide_id}",
                "line",
                fid,
                next_seq(),
                x=center_x,
                y=top,
                width=0,
                height=height,
                points=[[0, 0], [0, height]],
                strokeColor=COMPARE_RULE,
                strokeStyle="dashed",
                strokeWidth=1,
            )
        )

    node_box_ids: dict[str, str] = {}
    box_elements: dict[str, dict[str, Any]] = {}

    visible_nodes = [nd for nd in spec.nodes[:8] if nd.id in slots]
    subtitle_words = set(_speaker_words(spec.subtitle or ""))
    guest_words = _speaker_words(primary_guest)
    source_tags = {"wiki", "verified", "study", "source"}
    speakers: dict[str, tuple[str, bool]] = {}
    debate_speakers: set[str] = set()
    guest_cards = 0
    other_speaker_roles: list[str] = []
    for nd in visible_nodes:
        speaker = " ".join((nd.speaker or "").split())
        role = (nd.role or "claim").lower()
        name_words = _speaker_words(speaker)
        surname = name_words[-1] if name_words else ""
        label_words = _speaker_words(nd.label)
        full_name = " ".join(name_words)
        already_named = bool(full_name) and f" {full_name} " in f" {' '.join(label_words)} "
        if len(surname) >= 4:
            already_named = already_named or surname in label_words or surname in _speaker_words(nd.detail)
        is_primary = bool(guest_words) and (name_words == guest_words or surname == guest_words[-1])
        speakers[nd.id] = speaker, already_named or is_primary
        if name_words and speaker.casefold() not in source_tags:
            debate_speakers.add(full_name)
            if surname in subtitle_words:
                guest_cards += 1
            else:
                other_speaker_roles.append(role)
    guest_interview = guest_cards >= 3 and other_speaker_roles == ["question"]
    show_speaker_prefix = bool(guest_words) or (len(debate_speakers) >= 2 and not guest_interview)

    # Detect identical left/right roles in comparison_matrix so opposing columns always get clean visual contrast!
    left_roles = {
        (nd.role or "claim").lower()
        for nd in visible_nodes
        if slots[nd.id] in left_slots
    }

    def node_copy(nd: SlideNode) -> str:
        speaker, suppress_prefix = speakers[nd.id]
        use_prefix = speaker and not suppress_prefix and (show_speaker_prefix or speaker.casefold() in source_tags)
        return f"[{speaker}] {nd.label}" if use_prefix else nd.label

    def node_inset(nd: SlideNode) -> float:
        return 0.0 if (nd.role or "claim").lower() in ("synthesis", "question", "assumption", "tension") else _DATUM_H

    # One body size per slide (the largest every card can hold) so the plate reads as one typeset
    # page; the synthesis anchor is set on its own, one step larger where it fits.
    body_nodes = [nd for nd in visible_nodes if (nd.role or "").lower() != "synthesis"]
    def fits_at(nd: SlideNode, size: int) -> bool:
        x, y, w, h = slots[nd.id]
        return _fit_node_text(node_copy(nd), nd.detail, w - 18.0, h - node_inset(nd) - 8.0, size, _SANS_ADVANCE)[1] == size

    # The fitter's wrap budget is not monotonic in size, so test each size on every card.
    body_size = next((size for size in (20, 18, 17, 16, 15, 14, 13) if all(fits_at(nd, size) for nd in body_nodes)), 12)

    for nd in visible_nodes:
        sx, sy, sw, sh = slots[nd.id]
        role = (nd.role or "claim").lower()
        if (
            arch_low == "comparison_matrix"
            and sx > center_x
            and role in left_roles
            and role in ("claim", "mechanism", "host")
        ):
            pal = ROLE_STYLES["contrast"]
        else:
            pal = ROLE_STYLES.get(role, ROLE_STYLES["claim"])
        box_id = f"ag_node_{spec.slide_id}_{nd.id}"
        txt_id = f"ag_ntxt_{spec.slide_id}_{nd.id}"
        node_box_ids[nd.id] = box_id

        datum = pal.get("datum")
        top_inset = _DATUM_H if datum else 0.0
        size_cap = 22 if role == "synthesis" else body_size
        # Left-aligned editorial copy with a 16px measure inset; the datum bar takes the top 4px.
        wrapped, font_sz, tw_n, th_n = _fit_node_text(node_copy(nd), nd.detail, sw - 18.0, sh - top_inset - 8.0, size_cap, _SANS_ADVANCE)
        text_w = min(tw_n, sw - 32.0)
        text_h = min(th_n, sh - top_inset - 12.0)

        stroke_style = "dotted" if role in _DOTTED_ROLES else ("dashed" if role in _DASHED_ROLES else "solid")
        stroke_w = 1.5 if role in ("verified", "tension") or stroke_style == "dotted" else 1.0
        group = [f"ag_grp_{spec.slide_id}_{nd.id}"]

        box_el = _base_el(
            box_id,
            "rectangle",
            fid,
            next_seq(),
            x=round(sx, 1),
            y=round(sy, 1),
            width=round(sw, 1),
            height=round(sh, 1),
            backgroundColor=pal["bg"],
            strokeColor=pal["stroke"],
            strokeStyle=stroke_style,
            strokeWidth=stroke_w,
            groupIds=group,
            boundElements=[{"id": txt_id, "type": "text"}],
            customData={"role": role},
        )
        txt_el = _text_el(
            txt_id, fid, next_seq(), wrapped,
            x=sx + 16.0,
            y=sy + top_inset + max(6.0, (sh - top_inset - text_h) * 0.5),
            width=text_w,
            height=text_h,
            font_size=font_sz,
            color=pal["text"],
            align="left",
            valign="middle",
            line_height=1.22,
            container_id=box_id,
            groupIds=group,
        )
        elements.append(box_el)
        if datum:
            elements.append(
                _plate_el(f"ag_datum_{spec.slide_id}_{nd.id}", fid, next_seq(), sx, sy, sw, _DATUM_H, datum,
                          groupIds=group, customData={"decoration": "datum", "datumFor": box_id})
            )
        elements.append(txt_el)
        box_elements[nd.id] = box_el

    # 5. Route arrows and reserve the space used by their labels.
    placed_labels: list[tuple[float, float, float, float]] = []
    placed_paths: list[list[tuple[float, float]]] = []

    def add_arrow_label(
        label_id: str,
        label: str,
        rect: tuple[float, float, float, float],
        font_size: int,
        color: str,
        container_id: str | None,
    ) -> None:
        x, y, w, h = rect
        placed_labels.append(rect)
        if container_id is None and compare_spine is not None and x < compare_spine < x + w:
            # Excalidraw masks bound labels but not free text: knock the dashed spine out behind it.
            elements.append(
                _plate_el(label_id.replace("ag_albl_", "ag_lblmask_", 1), fid, next_seq(), x - 3.0, y, w + 6.0, h, PLATE,
                          locked=True, customData={"decoration": "mask"})
            )
        elements.append(
            _base_el(
                label_id,
                "text",
                fid,
                next_seq(),
                x=round(x, 1),
                y=round(y, 1),
                width=w,
                height=h,
                text=label,
                originalText=label,
                fontSize=font_size,
                fontFamily=2,
                textAlign="center",
                verticalAlign="middle",
                containerId=container_id,
                lineHeight=1.15,
                autoResize=True,
                strokeColor=color,
                roundness=None,
            )
        )

    if hero_box is not None and hero_rect and visible_nodes:
        owner = _hero_target(spec, visible_nodes)
        hx, hy, hw, hh = hero_rect
        tx, ty, _, th = slots[owner.id]
        # Use facing side ports so the floating label clears even the steepest hero arrow.
        hero_port_y = min(max(ty + th / 2, hy + 8.0), hy + hh - 8.0)
        target_port_y = min(max(hero_port_y, ty + 8.0), ty + th - 8.0)
        p0, p1 = (hx + hw + 6.0, hero_port_y), (tx - 6.0, target_port_y)
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        hero_path = [p0, p1]
        hero_arr_id = f"ag_heroarr_{spec.slide_id}"
        hero_color = BRASS
        elements.append(
            _base_el(
                hero_arr_id,
                "arrow",
                fid,
                next_seq(),
                x=round(p0[0], 1),
                y=round(p0[1], 1),
                width=round(abs(dx), 1),
                height=round(abs(dy), 1),
                points=[[0, 0], [round(dx, 1), round(dy, 1)]],
                startBinding={"elementId": hero_box["id"], "focus": 0, "gap": 6},
                endBinding={"elementId": node_box_ids[owner.id], "focus": 0, "gap": 6},
                startArrowhead=None,
                endArrowhead="arrow",
                strokeColor=hero_color,
                strokeWidth=2,
            )
        )
        hero_box["boundElements"] = [{"id": hero_arr_id, "type": "arrow"}]
        box_elements[owner.id]["boundElements"].append({"id": hero_arr_id, "type": "arrow"})
        placed_paths.append(hero_path)
        anchors = _arrow_label_rect(hero_path, _estimate_text_box("anchors", 13), 12.0)
        add_arrow_label(f"ag_albl_{spec.slide_id}_hero", "anchors", anchors, 13, hero_color, None)

    routing_slots = {**slots, hero_box["id"]: hero_rect} if hero_box is not None and hero_rect else slots
    spotlight_rows = {node_id: i for i, node_id in enumerate(slots)} if hero_rect else {}
    for e_idx, edge in edges:
        arr_id = f"ag_arr_{spec.slide_id}_{e_idx}"
        rel = (edge.relation or "causes").lower()
        es = EDGE_STYLES.get(rel, EDGE_STYLES["causes"])

        lbl_txt = _arrow_label_text(edge)
        label_font_size = 13
        label_size = _estimate_text_box(lbl_txt, label_font_size) if lbl_txt else None
        if label_size and arch_low == "causal_chain" and label_size[0] > _CAUSAL_WIDE_GAP:
            left, right = sorted((slots[edge.src], slots[edge.dst]))
            gap = right[0] - left[0] - left[2]
            if left[1] == right[1] and math.isclose(gap, _CAUSAL_WIDE_GAP):
                # Keep longer verb labels in the gap between adjacent cards.
                while label_size[0] > gap:
                    label_font_size -= 1
                    label_size = _estimate_text_box(lbl_txt, label_font_size)
        spotlight_bypass = (
            bool(spotlight_rows) and abs(spotlight_rows[edge.src] - spotlight_rows[edge.dst]) >= 2
        )
        if spotlight_bypass:
            ax, ay, aw, ah = slots[edge.src]
            bx, by, bw, bh = slots[edge.dst]
            elbow_x = max(ax + aw, bx + bw) + _SPOTLIGHT_ELBOW_OFFSET
            start_y, end_y = ay + ah / 2, by + bh / 2
            path = [(ax + aw + 6, start_y), (elbow_x, start_y), (elbow_x, end_y), (bx + bw + 6, end_y)]
        else:
            path = _route_arrow_points(
                edge.src, edge.dst, routing_slots, ox,
                label_size=label_size, placed_labels=placed_labels, placed_paths=placed_paths,
                allow_detours=allow_detours,
            )
        placed_paths.append(path)
        x0, y0 = path[0]
        rel_pts = [[round(x - x0, 1), round(y - y0, 1)] for x, y in path]
        xs, ys = zip(*rel_pts)
        lbl_id = f"ag_albl_{spec.slide_id}_{e_idx}"
        floating = spotlight_bypass or _is_short_horizontal_arrow(path)
        orthogonal = all(abs(b[0] - a[0]) < 0.5 or abs(b[1] - a[1]) < 0.5 for a, b in zip(path, path[1:]))
        container_id = None if floating else arr_id

        arr_el = _base_el(
            arr_id,
            "arrow",
            fid,
            next_seq(),
            x=round(x0, 1),
            y=round(y0, 1),
            width=max(round(max(xs) - min(xs), 1), 1.0),
            height=max(round(max(ys) - min(ys), 1), 1.0),
            points=rel_pts,
            roundness=None if orthogonal else {"type": 2},
            startBinding={"elementId": node_box_ids[edge.src], "focus": 0, "gap": 6},
            endBinding={"elementId": node_box_ids[edge.dst], "focus": 0, "gap": 6},
            startArrowhead=None,
            endArrowhead="arrow",
            strokeColor=es["stroke"],
            strokeStyle=es["style"],
            strokeWidth=es["width"],
            customData={"synthetic": fallback},
            boundElements=[{"id": lbl_id, "type": "text"}] if label_size and container_id else None,
        )
        elements.append(arr_el)
        box_elements[edge.src]["boundElements"].append({"id": arr_id, "type": "arrow"})
        box_elements[edge.dst]["boundElements"].append({"id": arr_id, "type": "arrow"})

        if label_size:
            if spotlight_bypass:
                label_x, label_y = _arrow_label_center(path)
                w, h = label_size
                rect = label_x + _FLOATING_LABEL_GAP, label_y - h / 2, w, h
            else:
                gap = _FLOATING_LABEL_GAP if floating else None
                rect = _arrow_label_rect(path, label_size, gap)
            add_arrow_label(lbl_id, lbl_txt, rect, label_font_size, es["stroke"], container_id)

    # 6. Takeaway strip: hairline, editorial punchline left, cobalt mono reference right.
    inner = SAFE_RIGHT - SAFE_LEFT
    ref_txt = ""
    if spec.source_badge:
        source, sep, reference = spec.source_badge.partition(":")
        ref_budget = int((inner - 10) / (11 * 0.6))
        if sep and source in ("Google AI", "Google"):
            ref_txt = _word_truncate(f"Ref: Google AI · {reference.strip()}", ref_budget)
        elif sep and source in ("Web", "DDG"):
            ref_txt = _word_truncate(f"Ref: Web · {reference.strip()}", ref_budget)
        else:
            clean_ref = reference if sep and source in ("Wiki", "Wikipedia") else spec.source_badge
            ref_txt = f"Ref: Wikipedia · {_word_truncate(clean_ref, 52)}"
    take_txt = _word_truncate(spec.takeaway, int(inner / (13 * 0.55))) if spec.takeaway else ""
    if take_txt or ref_txt:
        # Largest pair that shares one line; otherwise stack the reference under the takeaway.
        take_fs, ref_fs, stacked = 13, 11, True
        for t_fs, r_fs in ((14, 12), (14, 11), (13, 11)):
            if (_sans_w(take_txt, t_fs) if take_txt else 0.0) + (_mono_w(ref_txt, r_fs) if ref_txt else 0.0) + 28.0 <= inner:
                take_fs, ref_fs, stacked = t_fs, r_fs, False
                break
        rule_y = oy + SLIDE_H - (40.0 if stacked else 36.0)
        elements.append(_rule_el(f"ag_footrule_{spec.slide_id}", fid, next_seq(), ox + SAFE_LEFT, rule_y, inner, PLATE_RULE))
        line_y = rule_y + (5.0 if stacked else 9.0)
        if take_txt:
            take_w = min(_sans_w(take_txt, take_fs) + 4.0, inner)
            elements.append(
                _text_el(f"ag_takeaway_{spec.slide_id}", fid, next_seq(), take_txt,
                         x=ox + SAFE_LEFT, y=line_y, width=take_w, height=take_fs * 1.2, font_size=take_fs)
            )
        if ref_txt:
            ref_w = min(_mono_w(ref_txt, ref_fs) + 2.0, inner)
            # Shared baseline with the takeaway (Helvetica 0.87em vs Cascadia 0.95em ascent in a 1.2 line).
            ref_y = line_y + take_fs * 0.87 - ref_fs * 0.95 if take_txt and not stacked else line_y
            if take_txt and stacked:
                ref_y = line_y + take_fs * 1.2 + 1.0
            elements.append(
                _text_el(f"ag_footer_{spec.slide_id}", fid, next_seq(), ref_txt,
                         x=ox + SAFE_RIGHT - ref_w, y=ref_y, width=ref_w, height=ref_fs * 1.2,
                         font_size=ref_fs, family=FONT_MONO, color=COBALT, align="right")
            )

    return elements


def analyze_slide_geometry(elements: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Pure deterministic geometric quality check on compiled Excalidraw slide elements:
    - Exact AABB overlap count between sibling rectangle boxes
    - Frame overflow count for boxes, arrows, and arrow labels
    - Node count, requested and rendered edges, relational ratio, word density
    """
    frames = [e for e in elements if e.get("type") == "frame"]
    boxes = [e for e in elements if e.get("type") == "rectangle"]
    arrows = [e for e in elements if e.get("type") == "arrow"]
    texts = [e for e in elements if e.get("type") == "text"]
    rendered_spec_edges_count = sum(
        arrow["id"].startswith("ag_arr_") and not (arrow.get("customData") or {}).get("synthetic")
        for arrow in arrows
    )
    spec_edges_count = sum(
        (frame.get("customData") or {}).get("spec_edges_count", 0) for frame in frames
    )
    if not any("spec_edges_count" in (frame.get("customData") or {}) for frame in frames):
        spec_edges_count = rendered_spec_edges_count  # Older compiled scenes lack the requested edge count.
    dropped_edges = max(0, spec_edges_count - rendered_spec_edges_count)
    arrow_paths = {
        arr["id"]: [(arr["x"] + x, arr["y"] + y) for x, y in (arr.get("points") or [])]
        for arr in arrows
    }
    box_map = {b["id"]: (b["x"], b["y"], b["width"], b["height"]) for b in boxes}

    overlaps = 0
    for i in range(len(boxes)):
        a = boxes[i]
        ax0, ay0, ax1, ay1 = a["x"], a["y"], a["x"] + a["width"], a["y"] + a["height"]
        for j in range(i + 1, len(boxes)):
            b = boxes[j]
            bx0, by0, bx1, by1 = b["x"], b["y"], b["x"] + b["width"], b["y"] + b["height"]
            if min(ax1, bx1) - max(ax0, bx0) > 1.0 and min(ay1, by1) - max(ay0, by0) > 1.0:
                overlaps += 1

    overflows = 0
    label_rects: list[tuple[float, float, float, float]] = []
    arrow_label_collisions = 0
    arrow_label_box_collisions = 0
    for t in texts:
        container = t.get("containerId")
        if path := arrow_paths.get(container):
            rect = _arrow_label_rect(path, (t["width"], t["height"]))
        elif not container and t["id"].startswith("ag_albl_"):
            rect = t["x"], t["y"], t["width"], t["height"]
        else:
            continue
        arrow_label_collisions += sum(_rects_overlap(rect, prior) for prior in label_rects)
        arrow_label_box_collisions += sum(_rects_overlap(rect, box) for box in box_map.values())
        label_rects.append(rect)

    label_frame_overflows = 0
    if frames:
        f = frames[0]
        fx0, fy0, fx1, fy1 = f["x"], f["y"], f["x"] + f["width"], f["y"] + f["height"]
        for b in boxes:
            if (
                b["x"] < fx0 + 4
                or b["y"] < fy0 + 4
                or b["x"] + b["width"] > fx1 - 4
                or b["y"] + b["height"] > fy1 - 4
            ):
                overflows += 1
        overflows += sum(
            any(not (fx0 + 2 <= px <= fx1 - 2 and fy0 + 2 <= py <= fy1 - 2) for px, py in path)
            for path in arrow_paths.values()
        )
        label_frame_overflows = sum(
            x < fx0 + 2 or x + w > fx1 - 2 or y < fy0 + 2 or y + h > fy1 - 2
            for x, y, w, h in label_rects
        )

    short_arrow_stubs = 0
    arrow_crossings = 0
    paths = list(arrow_paths.values())
    arrow_arrow_crossings = sum(
        _arrow_paths_cross(path, other)
        for i, path in enumerate(paths)
        for other in paths[:i]
    )
    arrowhead_collisions = 0
    target_ports: dict[str, list[tuple[float, float]]] = {}
    for arr in arrows:
        s_id = (arr.get("startBinding") or {}).get("elementId")
        e_id = (arr.get("endBinding") or {}).get("elementId")
        abs_pts = arrow_paths[arr["id"]]
        if e_id and abs_pts and arr.get("endArrowhead"):
            ports = target_ports.setdefault(e_id, [])
            arrowhead_collisions += sum(math.dist(abs_pts[-1], port) < 12.0 for port in ports)
            ports.append(abs_pts[-1])
        total_len = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(abs_pts, abs_pts[1:]))
        if total_len < _MIN_ARROW_LENGTH:
            short_arrow_stubs += 1
        for seg_a, seg_b in zip(abs_pts, abs_pts[1:]):
            for bid, brect in box_map.items():
                if bid in (s_id, e_id):
                    # Also detect self-box corner slicing! Inset source/target box by 8px; a clean perimeter arrow never enters its interior.
                    bx, by, bw, bh = brect
                    if bw > 20 and bh > 20:
                        inset = (bx + 8.0, by + 8.0, bw - 16.0, bh - 16.0)
                        if _segment_hits_box(seg_a, seg_b, inset, pad=0.0):
                            arrow_crossings += 1
                    continue
                if _segment_hits_box(seg_a, seg_b, brect, pad=2.0):
                    arrow_crossings += 1

    box_texts = [t for t in texts if t.get("containerId") in box_map]
    word_counts = [len((t.get("text") or "").split()) for t in box_texts]
    avg_words = round(sum(word_counts) / len(word_counts), 2) if word_counts else 0.0
    max_words = max(word_counts) if word_counts else 0

    return {
        "box_count": len(boxes),
        "arrow_count": len(arrows),
        "spec_edges_count": spec_edges_count,
        "rendered_spec_edges_count": rendered_spec_edges_count,
        "dropped_edges": dropped_edges,
        "relational_ratio": round(len(arrows) / max(1, len(boxes)), 2),
        "overlap_pairs": overlaps,
        "frame_overflows": overflows + label_frame_overflows,
        "label_frame_overflows": label_frame_overflows,
        "arrow_label_collisions": arrow_label_collisions,
        "arrow_label_box_collisions": arrow_label_box_collisions,
        "short_arrow_stubs": short_arrow_stubs,
        "arrow_box_crossings": arrow_crossings,
        "arrow_arrow_crossings": arrow_arrow_crossings,
        "arrowhead_collisions": arrowhead_collisions,
        "avg_words_per_node": avg_words,
        "max_words_in_node": max_words,
        "clean_geometry": (
            overlaps == 0
            and overflows == 0
            and label_frame_overflows == 0
            and arrow_label_collisions == 0
            and arrow_label_box_collisions == 0
            and short_arrow_stubs == 0
            and arrow_crossings == 0
            and arrow_arrow_crossings == 0
            and arrowhead_collisions == 0
            and dropped_edges == 0
        ),
    }


verify_slide_geometry = analyze_slide_geometry


# ---------------------------------------------------------------------------
# Stock Excalidraw Live CDP Client (connects to unmodified https://excalidraw.com)
# ---------------------------------------------------------------------------

_FIND_API_JS = r"""
(() => {
  if (window.__omarchyExcalAPI && typeof window.__omarchyExcalAPI.updateScene === "function") {
    return window.__omarchyExcalAPI;
  }
  const root = document.querySelector("#root") || document.body;
  const fkey = Object.keys(root).find(k => k.startsWith("__reactContainer") || k.startsWith("__reactFiber"));
  if (!fkey) return null;
  const seen = new Set();
  let found = null;
  function walk(node, depth) {
    if (!node || depth > 140 || seen.has(node) || found) return;
    seen.add(node);
    for (const obj of [node.stateNode, node.memoizedProps, node.memoizedState]) {
      if (!obj || typeof obj !== "object") continue;
      for (const c of [obj.api, obj.excalidrawAPI, obj.current, obj]) {
        if (c && typeof c === "object" && typeof c.updateScene === "function" && typeof c.getSceneElements === "function") {
          found = c;
          return;
        }
      }
    }
    walk(node.child, depth + 1);
    walk(node.sibling, depth + 1);
  }
  walk(root[fkey], 0);
  if (found) window.__omarchyExcalAPI = found;
  return found;
})()
"""


class CDPClient:
    """Minimal zero-dependency async/sync Chrome DevTools Protocol client over websockets."""

    def __init__(self, port: int, host: str = "127.0.0.1", url_substring: str = ""):
        self.host = host
        self.port = port
        self.url_substring = url_substring
        self._msg_id = 0

    def _discover_ws_url(self) -> str:
        url = f"http://{self.host}:{self.port}/json"
        with urllib.request.urlopen(url, timeout=5) as r:
            tabs = json.loads(r.read().decode("utf-8"))
        pages = [t for t in tabs if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
        if self.url_substring:
            for t in pages:
                if self.url_substring.lower() in (t.get("url") or "").lower():
                    return t["webSocketDebuggerUrl"]
        if pages:
            return pages[0]["webSocketDebuggerUrl"]
        raise RuntimeError(f"No debuggable Chromium page found on {self.host}:{self.port}")

    async def _eval_async(self, expr: str, timeout: float = 12.0) -> Any:
        import websockets  # installed in venv; fallback check below

        ws_url = self._discover_ws_url()
        async with websockets.connect(ws_url, max_size=16 * 1024 * 1024, open_timeout=5) as ws:
            self._msg_id += 1
            mid = self._msg_id
            await ws.send(
                json.dumps(
                    {
                        "id": mid,
                        "method": "Runtime.evaluate",
                        "params": {
                            "expression": expr,
                            "returnByValue": True,
                            "awaitPromise": True,
                        },
                    }
                )
            )
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                raw = await asyncio.wait_for(ws.recv(), timeout=max(0.5, deadline - time.monotonic()))
                msg = json.loads(raw)
                if msg.get("id") == mid:
                    if "error" in msg:
                        raise RuntimeError(f"CDP error: {msg['error']}")
                    res = msg.get("result") or {}
                    if res.get("exceptionDetails"):
                        raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
                    return (res.get("result") or {}).get("value")
        raise TimeoutError(f"CDP Runtime.evaluate timed out after {timeout}s")

    def eval_js(self, expr: str, timeout: float = 12.0) -> Any:
        return asyncio.run(self._eval_async(expr, timeout=timeout))

    async def _call_method_async(self, method: str, params: dict[str, Any] | None = None, timeout: float = 12.0) -> Any:
        import websockets

        ws_url = self._discover_ws_url()
        async with websockets.connect(ws_url, max_size=16 * 1024 * 1024, open_timeout=5) as ws:
            self._msg_id += 1
            mid = self._msg_id
            await ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                raw = await asyncio.wait_for(ws.recv(), timeout=max(0.5, deadline - time.monotonic()))
                msg = json.loads(raw)
                if msg.get("id") == mid:
                    if "error" in msg:
                        raise RuntimeError(f"CDP error: {msg['error']}")
                    return msg.get("result")
        raise TimeoutError(f"CDP {method} timed out after {timeout}s")

    def call_method(self, method: str, params: dict[str, Any] | None = None, timeout: float = 12.0) -> Any:
        return asyncio.run(self._call_method_async(method, params, timeout=timeout))


class ExcalidrawLiveBridge:
    """
    Drives an open stock `https://excalidraw.com` tab over CDP while preserving human edits.
    """

    def __init__(self, cdp_port: int = 19224, host: str = "127.0.0.1"):
        self.cdp = CDPClient(port=cdp_port, host=host, url_substring="excalidraw.com")
        self._slides: dict[str, tuple[int, SlideSpec, list[dict[str, Any]]]] = {}
        self._active_slide_id: str | None = None
        self._last_agent_positions: dict[str, tuple[float, float]] = {}

    def wait_ready(self, timeout_s: float = 20.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                ok = self.cdp.eval_js(f"Boolean({_FIND_API_JS})")
                if ok:
                    return True
            except Exception:
                pass
            time.sleep(0.4)
        return False

    def get_scene_elements(self) -> list[dict[str, Any]]:
        js = f"""(() => {{
            const api = {_FIND_API_JS};
            if (!api) return [];
            return api.getSceneElements().filter(e => !e.isDeleted);
        }})()"""
        return self.cdp.eval_js(js) or []

    def reset_deck(self, *, clear_all: bool = False) -> dict[str, Any]:
        """Clear prior agent slides while preserving user-drawn elements (unless `clear_all=True`)."""
        self._slides.clear()
        self._active_slide_id = None
        self._last_agent_positions.clear()
        keep_expr = "[]" if clear_all else 'api.getSceneElements().filter(e => !e.isDeleted && !(e.id || "").startsWith("ag_"))'
        js = f"""(() => {{
            const api = {_FIND_API_JS};
            if (!api) return {{ ok: false, reason: "no_api" }};
            const existing = {keep_expr};
            api.updateScene({{
                elements: existing,
                appState: {{
                    viewBackgroundColor: "#ffffff",
                    zenModeEnabled: true,
                    viewModeEnabled: false,
                    gridSize: null,
                }}
            }});
            return {{ ok: true, preserved_user_elements: existing.length }};
        }})()"""
        return self.cdp.eval_js(js) or {"ok": False}

    def upsert_slide(
        self,
        spec: SlideSpec,
        *,
        focus: bool = True,
        animate: bool = True,
        primary_guest: str = "",
    ) -> dict[str, Any]:
        """
        Insert or update a slide frame in the live Excalidraw deck, preserving:
          - any human-added elements (non-`ag_` IDs), AND
          - any agent boxes whose `(x, y)` the human manually dragged!
        """
        if spec.slide_id in self._slides:
            slide_idx = self._slides[spec.slide_id][0]
        else:
            slide_idx = len(self._slides)

        compiled = compile_slide_elements(spec, slide_idx, primary_guest=primary_guest)
        geom = analyze_slide_geometry(compiled)
        self._slides[spec.slide_id] = (slide_idx, spec, compiled)
        if focus:
            self._active_slide_id = spec.slide_id

        # Assemble full deck across all slides in deterministic slide order
        all_agent_els: list[dict[str, Any]] = []
        for _sid, (_sidx, _sspec, sels) in sorted(self._slides.items(), key=lambda kv: kv[1][0]):
            all_agent_els.extend(sels)

        payload_json = json.dumps(all_agent_els)
        last_pos_json = json.dumps(self._last_agent_positions)
        focus_fid = f"ag_frame_{self._active_slide_id}" if (focus and self._active_slide_id) else ""

        js = f"""(() => {{
            const api = {_FIND_API_JS};
            if (!api) return {{ ok: false, reason: "no_api" }};
            const current = api.getSceneElements().filter(e => !e.isDeleted);
            const lastPos = {last_pos_json};
            const pinnedUserMoved = new Map();
            const userAdded = [];
            for (const el of current) {{
                const id = String(el.id || "");
                if (!id.startsWith("ag_")) {{
                    userAdded.push(el);
                }} else if (el.type === "rectangle" && lastPos[id]) {{
                    const [lx, ly] = lastPos[id];
                    if (Math.hypot((el.x || 0) - lx, (el.y || 0) - ly) > 8) {{
                        pinnedUserMoved.set(id, {{ x: el.x, y: el.y, dx: el.x - lx, dy: el.y - ly }});
                    }}
                }}
            }}
            const incoming = {payload_json};
            const merged = incoming.map(el => {{
                const pin = pinnedUserMoved.get(el.id);
                if (pin) {{
                    return {{ ...el, x: pin.x, y: pin.y }};
                }}
                // A card's datum bar and bound text travel with the card the human dragged.
                const owner = pinnedUserMoved.get(el.containerId || (el.customData || {{}}).datumFor || "");
                if (owner) {{
                    return {{ ...el, x: el.x + owner.dx, y: el.y + owner.dy }};
                }}
                return el;
            }}).concat(userAdded);

            const focusId = {json.dumps(focus_fid)};
            let vpAppState = {{
                viewBackgroundColor: "#ffffff",
                zenModeEnabled: true,
                viewModeEnabled: false,
                frameRendering: {{ enabled: true, clip: true, name: true, outline: true }},
            }};
            if (focusId) {{
                const targetFrame = merged.find(e => e.id === focusId);
                if (targetFrame) {{
                    const st = typeof api.getAppState === "function" ? api.getAppState() : {{}};
                    const vw = Number(st.width || window.innerWidth || 940);
                    const vh = Number(st.height || window.innerHeight || 560);
                    // Reserve top 28px (frame title) + bottom 104px (Excalidraw undo/toolbar) + side 32px margins
                    const padX = 32;
                    const padTop = 30;
                    const padBot = 104;
                    const availW = Math.max(200, vw - padX * 2);
                    const availH = Math.max(200, vh - padTop - padBot);
                    const zoomVal = Math.max(0.4, Math.min(1.15, Math.min(availW / targetFrame.width, availH / targetFrame.height)));
                    const frameCx = targetFrame.x + targetFrame.width * 0.5;
                    const frameCy = targetFrame.y + targetFrame.height * 0.5;
                    const desiredScreenCx = vw * 0.5;
                    const desiredScreenCy = padTop + availH * 0.5;
                    vpAppState.zoom = {{ value: Number(zoomVal.toFixed(4)) }};
                    vpAppState.scrollX = Number((desiredScreenCx / zoomVal - frameCx).toFixed(1));
                    vpAppState.scrollY = Number((desiredScreenCy / zoomVal - frameCy).toFixed(1));
                }}
            }}

            api.updateScene({{
                elements: merged,
                appState: vpAppState,
            }});
            const recordedPos = {{}};
            for (const el of api.getSceneElements()) {{
                if (!el.isDeleted && el.type === "rectangle" && String(el.id || "").startsWith("ag_")) {{
                    recordedPos[el.id] = [el.x, el.y];
                }}
            }}
            return {{
                ok: true,
                total_elements: api.getSceneElements().filter(e => !e.isDeleted).length,
                user_added_preserved: userAdded.length,
                user_moved_pinned: pinnedUserMoved.size,
                recorded_pos: recordedPos,
                ls_bytes: (localStorage.getItem("excalidraw") || "").length,
            }};
        }})()"""

        res = self.cdp.eval_js(js) or {"ok": False}
        if isinstance(res, dict) and isinstance(res.get("recorded_pos"), dict):
            self._last_agent_positions = {k: (float(v[0]), float(v[1])) for k, v in res["recorded_pos"].items()}
            res.pop("recorded_pos", None)
        res["geometry"] = geom
        res["slide_index"] = slide_idx
        res["slide_id"] = spec.slide_id
        return res

    def focus_slide(self, slide_id: str, *, animate: bool = True) -> bool:
        """Pan/zoom the Excalidraw viewport cleanly onto an existing slide frame."""
        focus_fid = f"ag_frame_{slide_id}"
        js = f"""(() => {{
            const api = {_FIND_API_JS};
            if (!api) return false;
            const targetFrame = api.getSceneElements().find(e => e.id === {json.dumps(focus_fid)});
            if (!targetFrame) return false;
            const st = typeof api.getAppState === "function" ? api.getAppState() : {{}};
            const vw = Number(st.width || window.innerWidth || 940);
            const vh = Number(st.height || window.innerHeight || 560);
            const padX = 32, padTop = 30, padBot = 74;
            const availW = Math.max(200, vw - padX * 2);
            const availH = Math.max(200, vh - padTop - padBot);
            const zoomVal = Math.max(0.4, Math.min(1.15, Math.min(availW / targetFrame.width, availH / targetFrame.height)));
            const scrollX = Number((vw * 0.5 / zoomVal - (targetFrame.x + targetFrame.width * 0.5)).toFixed(1));
            const scrollY = Number(((padTop + availH * 0.5) / zoomVal - (targetFrame.y + targetFrame.height * 0.5)).toFixed(1));
            api.updateScene({{ appState: {{ zoom: {{ value: Number(zoomVal.toFixed(4)) }}, scrollX, scrollY }} }});
            return true;
        }})()"""
        ok = bool(self.cdp.eval_js(js))
        if ok:
            self._active_slide_id = slide_id
        return ok
