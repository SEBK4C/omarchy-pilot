"""
Mathematical non-overlapping callout layout solver for screen annotations.

Given a set of highlighted target bounding boxes on a `(screen_w, screen_h)` viewport,
computes non-overlapping positions `(card_x, card_y, card_w, card_h)` for each callout
card plus optimal sliding-port leader-line anchors `(anchor_x, anchor_y) -> (port_x, port_y)`:

1. Estimates each card's exact rendered `(width, height)` from title + wrapped explanation.
2. Registers hard obstacles:
   - Every highlight target box (padded so cards never obscure the box or its halo)
   - Top desktop bar safe zone (`y < top_margin`)
   - Bottom-right Pilot HUD safe zone (`x > W - 250, y > H - 104`)
3. Sorts targets top-to-bottom (`y_center`) to preserve vertical reading order and
   prevent leader-line crossings.
4. Evaluates candidate slots around each target (left, right, below, above, aligned
   corners, plus open-gutter rails on the left/right/center seam and slide offsets
   past obstacles) using an explicit geometric penalty:
     - Hard penalty for overlapping any target box, placed card, top bar, or HUD
     - Penalty for crossing an already-routed leader line segment
     - Smooth proximity cost (preferring short, horizontally aligned leaders)
5. Runs iterative AABB Minimum-Translation-Vector (MTV) separation relaxation so
   even crowded clusters push cleanly apart with strictly zero overlap.
6. Chooses optimal facing perimeter ports on the target box and card for crisp
   cubic Bezier leader lines.
"""
from __future__ import annotations

import math
import textwrap
from dataclasses import dataclass
from typing import Any

PALETTE = ["#3B82F6", "#10B981", "#F59E0B", "#A855F7"]


@dataclass
class Rect:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) * 0.5

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) * 0.5

    def expanded(self, pad: float) -> Rect:
        return Rect(self.x0 - pad, self.y0 - pad, self.x1 + pad, self.y1 + pad)

    def translated(self, dx: float, dy: float) -> Rect:
        return Rect(self.x0 + dx, self.y0 + dy, self.x1 + dx, self.y1 + dy)


def overlap_area(a: Rect, b: Rect) -> float:
    ix = min(a.x1, b.x1) - max(a.x0, b.x0)
    if ix <= 0:
        return 0.0
    iy = min(a.y1, b.y1) - max(a.y0, b.y0)
    if iy <= 0:
        return 0.0
    return ix * iy


def _ccw(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> bool:
    return (cy - ay) * (bx - ax) > (by - ay) * (cx - ax)


def segments_intersect(p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float], p4: tuple[float, float]) -> bool:
    a, b, c, d = p1, p2, p3, p4
    return (_ccw(a[0], a[1], c[0], c[1], d[0], d[1]) != _ccw(b[0], b[1], c[0], c[1], d[0], d[1])) and (
        _ccw(a[0], a[1], b[0], b[1], c[0], c[1]) != _ccw(a[0], a[1], b[0], b[1], d[0], d[1])
    )


def segment_intersects_rect(p1: tuple[float, float], p2: tuple[float, float], r: Rect) -> bool:
    """Return True if segment p1->p2 passes through the interior of rectangle r."""
    # Quick AABB reject
    if max(p1[0], p2[0]) <= r.x0 or min(p1[0], p2[0]) >= r.x1:
        return False
    if max(p1[1], p2[1]) <= r.y0 or min(p1[1], p2[1]) >= r.y1:
        return False
    edges = [
        ((r.x0, r.y0), (r.x1, r.y0)),
        ((r.x1, r.y0), (r.x1, r.y1)),
        ((r.x1, r.y1), (r.x0, r.y1)),
        ((r.x0, r.y1), (r.x0, r.y0)),
    ]
    return any(segments_intersect(p1, p2, e0, e1) for e0, e1 in edges)


def estimate_card_size(title: str, explanation: str, max_width: int = 330) -> tuple[int, int]:
    """Conservative pixel estimate for an opaque callout card with 15px title + 13px body."""
    title = (title or "").strip()
    explanation = (explanation or "").strip()

    if not explanation:
        w = max(170, min(max_width, int(len(title) * 9.5) + 54))
        return w, 46

    # Body wraps at ~42 chars for 330px width (accounting for padding + 4px accent bar)
    char_per_line = max(24, int((max_width - 36) / 7.4))
    wrapped = textwrap.wrap(explanation, width=char_per_line) or [explanation]
    longest = max(len(title) * 1.15, max(len(ln) for ln in wrapped))
    w = max(230, min(max_width, int(longest * 7.6) + 46))

    # Re-wrap at chosen width to get accurate height
    cpl = max(22, int((w - 36) / 7.4))
    lines = textwrap.wrap(explanation, width=cpl) or [explanation]
    title_h = 26 if title else 0
    body_h = len(lines) * 19
    h = 24 + title_h + (6 if title and explanation else 0) + body_h
    return int(w), int(max(64, h))


def clamp_rect(r: Rect, safe: Rect) -> Rect:
    w, h = r.w, r.h
    x0 = max(safe.x0, min(safe.x1 - w, r.x0))
    y0 = max(safe.y0, min(safe.y1 - h, r.y0))
    return Rect(x0, y0, x0 + w, y0 + h)


def compute_leader_ports(box: Rect, card: Rect) -> tuple[tuple[float, float], tuple[float, float], str]:
    """
    Choose facing perimeter ports between `box` and `card` so the leader line
    exits the box cleanly without passing through either rectangle.
    Returns ((anchor_x, anchor_y), (port_x, port_y), side).
    """
    # Determine dominant relative direction
    dx = card.cx - box.cx
    dy = card.cy - box.cy

    if card.x1 <= box.x0 + 4:
        # Card is to the LEFT of box
        ay = max(box.y0 + 14, min(box.y1 - 14, card.cy))
        cy = max(card.y0 + 16, min(card.y1 - 16, ay))
        return (box.x0, ay), (card.x1, cy), "left"
    if card.x0 >= box.x1 - 4:
        # Card is to the RIGHT of box
        ay = max(box.y0 + 14, min(box.y1 - 14, card.cy))
        cy = max(card.y0 + 16, min(card.y1 - 16, ay))
        return (box.x1, ay), (card.x0, cy), "right"
    if card.y1 <= box.y0 + 4:
        # Card is ABOVE box
        ax = max(box.x0 + 18, min(box.x1 - 18, card.cx))
        cx = max(card.x0 + 18, min(card.x1 - 18, ax))
        return (ax, box.y0), (cx, card.y1), "top"
    if card.y0 >= box.y1 - 4:
        # Card is BELOW box
        ax = max(box.x0 + 18, min(box.x1 - 18, card.cx))
        cx = max(card.x0 + 18, min(card.x1 - 18, ax))
        return (ax, box.y1), (cx, card.y0), "bottom"

    # Fallback based on dominant axis
    if abs(dx) >= abs(dy):
        if dx < 0:
            return (box.x0, box.cy), (card.x1, card.cy), "left"
        return (box.x1, box.cy), (card.x0, card.cy), "right"
    if dy < 0:
        return (box.x0 + box.w * 0.5, box.y0), (card.cx, card.y1), "top"
    return (box.x0 + box.w * 0.5, box.y1), (card.cx, card.y0), "bottom"


def _candidate_positions(box: Rect, cw: float, ch: float, safe: Rect, gap: float = 24.0) -> list[Rect]:
    """Generate rich candidate callout rectangles around `box` plus open-gutter rails."""
    cands: list[tuple[float, float]] = [
        # 1. Immediate left & right (vertically centered, top-aligned, bottom-aligned)
        (box.x0 - gap - cw, box.cy - ch * 0.5),
        (box.x1 + gap, box.cy - ch * 0.5),
        (box.x0 - gap - cw, box.y0),
        (box.x1 + gap, box.y0),
        (box.x0 - gap - cw, box.y1 - ch),
        (box.x1 + gap, box.y1 - ch),
        # 2. Immediate below & above (left-aligned, centered, right-aligned)
        (box.x0, box.y1 + gap),
        (box.cx - cw * 0.5, box.y1 + gap),
        (box.x1 - cw, box.y1 + gap),
        (box.x0, box.y0 - gap - ch),
        (box.cx - cw * 0.5, box.y0 - gap - ch),
        (box.x1 - cw, box.y0 - gap - ch),
        # 3. Diagonal / stepped offsets
        (box.x0 - gap - cw, box.y0 - ch * 0.6),
        (box.x0 - gap - cw, box.y1 - ch * 0.4),
        (box.x1 + gap, box.y0 - ch * 0.6),
        (box.x1 + gap, box.y1 - ch * 0.4),
        # 4. Outer boundary-labeling rails (left gutter, right gutter, center split-screen gutter)
        (safe.x0 + 8, box.cy - ch * 0.5),
        (safe.x1 - cw - 8, box.cy - ch * 0.5),
        (safe.cx - cw - 16, box.cy - ch * 0.5),
        (safe.cx + 16, box.cy - ch * 0.5),
        # 5. Vertical scan steps along left/right of box to escape tightly stacked cards
        (box.x0 - gap - cw, safe.y0 + 12),
        (box.x0 - gap - cw, safe.y0 + safe.h * 0.25),
        (box.x0 - gap - cw, safe.y0 + safe.h * 0.50),
        (box.x0 - gap - cw, safe.y0 + safe.h * 0.72),
        (safe.x0 + 8, safe.y0 + 12),
        (safe.x0 + 8, safe.y0 + safe.h * 0.30),
        (safe.x0 + 8, safe.y0 + safe.h * 0.58),
        (safe.x1 - cw - 8, safe.y0 + 12),
        (safe.x1 - cw - 8, safe.y0 + safe.h * 0.30),
        (safe.x1 - cw - 8, safe.y0 + safe.h * 0.58),
    ]
    seen: set[tuple[int, int]] = set()
    out: list[Rect] = []
    for x, y in cands:
        r = clamp_rect(Rect(x, y, x + cw, y + ch), safe)
        key = (int(round(r.x0)), int(round(r.y0)))
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def solve_annotation_layout(
    overlays: list[dict[str, Any]],
    screen_w: int,
    screen_h: int,
    *,
    top_bar_h: int = 38,
    hud_w: int = 250,
    hud_h: int = 104,
    margin: int = 18,
    card_gap: float = 14.0,
    box_pad: float = 12.0,
) -> list[dict[str, Any]]:
    """
    Compute non-overlapping callout card positions and leader-line geometry for all `overlays`.
    Returns a new list of enriched overlay dicts with:
      index, color, card_x, card_y, card_w, card_h, anchor_x, anchor_y, port_x, port_y, side
    """
    if not overlays:
        return []

    safe = Rect(margin, top_bar_h + 6, screen_w - margin, screen_h - margin)
    hud_zone = Rect(screen_w - hud_w, screen_h - hud_h, screen_w, screen_h)
    top_zone = Rect(0, 0, screen_w, top_bar_h)

    # Sort indices top-to-bottom so vertically stacked targets never cross leader lines
    indexed = list(enumerate(overlays))
    indexed.sort(key=lambda pair: ((float(pair[1]["y0"]) + float(pair[1]["y1"])) * 0.5, float(pair[1]["x0"])))

    target_rects: dict[int, Rect] = {}
    padded_targets: list[Rect] = []
    for orig_idx, ov in indexed:
        r = Rect(float(ov["x0"]), float(ov["y0"]), float(ov["x1"]), float(ov["y1"]))
        target_rects[orig_idx] = r
        padded_targets.append(r.expanded(box_pad))

    placed_cards: list[Rect] = []
    placed_leaders: list[tuple[tuple[float, float], tuple[float, float]]] = []
    solved_by_orig: dict[int, dict[str, Any]] = {}

    for seq_num, (orig_idx, ov) in enumerate(indexed, start=1):
        box = target_rects[orig_idx]
        title = str(ov.get("title") or "")
        expl = str(ov.get("explanation") or "")
        cw, ch = estimate_card_size(title, expl)

        candidates = _candidate_positions(box, cw, ch, safe, gap=26.0)

        # Also add candidates stacked cleanly below/above already-placed cards on the open side
        for pc in placed_cards:
            for extra_x, extra_y in (
                (pc.x0, pc.y1 + card_gap),
                (pc.x0, pc.y0 - card_gap - ch),
                (pc.x0 - card_gap - cw, pc.y0),
                (pc.x1 + card_gap, pc.y0),
            ):
                candidates.append(clamp_rect(Rect(extra_x, extra_y, extra_x + cw, extra_y + ch), safe))

        best_rect = candidates[0]
        best_cost = float("inf")

        for cand in candidates:
            cost = 0.0
            # Hard obstacle penalties
            cost += 120_000.0 * overlap_area(cand, hud_zone)
            cost += 120_000.0 * overlap_area(cand, top_zone)
            for t in padded_targets:
                cost += 50_000.0 * overlap_area(cand, t)
            for pc in placed_cards:
                cost += 90_000.0 * overlap_area(cand, pc.expanded(card_gap * 0.5))

            # Leader geometry cost + crossing & card-piercing penalties
            anchor, port, _ = compute_leader_ports(box, cand)
            dist = math.hypot(port[0] - anchor[0], port[1] - anchor[1])
            crossings = sum(1 for la, lp in placed_leaders if segments_intersect(anchor, port, la, lp))
            pierces_existing = sum(1 for pc in placed_cards if segment_intersects_rect(anchor, port, pc))
            pierced_by_existing = sum(1 for la, lp in placed_leaders if segment_intersects_rect(la, lp, cand))
            cost += 12_000.0 * (pierces_existing + pierced_by_existing)
            cost += 6_000.0 * crossings
            cost += 1.4 * dist + 0.5 * abs(cand.cy - box.cy)

            if cost < best_cost:
                best_cost = cost
                best_rect = cand

        placed_cards.append(best_rect)
        anchor, port, side = compute_leader_ports(box, best_rect)
        placed_leaders.append((anchor, port))

        enriched = dict(ov)
        enriched["index"] = seq_num
        enriched["color"] = ov.get("color") or PALETTE[(seq_num - 1) % len(PALETTE)]
        solved_by_orig[orig_idx] = (enriched, best_rect, box)

    # Iterative AABB separation pass (push any remaining overlapping cards strictly apart)
    ordered_keys = [orig_idx for orig_idx, _ in indexed]
    rects = [solved_by_orig[k][1] for k in ordered_keys]
    boxes = [solved_by_orig[k][2] for k in ordered_keys]

    for _ in range(40):
        moved = False
        # 1. Separate card-card pairs
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                a = rects[i].expanded(card_gap * 0.5)
                b = rects[j].expanded(card_gap * 0.5)
                ox = min(a.x1, b.x1) - max(a.x0, b.x0)
                oy = min(a.y1, b.y1) - max(a.y0, b.y0)
                if ox > 0 and oy > 0:
                    moved = True
                    if oy <= ox:
                        push = oy * 0.55
                        if rects[i].cy <= rects[j].cy:
                            rects[i] = clamp_rect(rects[i].translated(0, -push), safe)
                            rects[j] = clamp_rect(rects[j].translated(0, push), safe)
                        else:
                            rects[i] = clamp_rect(rects[i].translated(0, push), safe)
                            rects[j] = clamp_rect(rects[j].translated(0, -push), safe)
                    else:
                        push = ox * 0.55
                        if rects[i].cx <= rects[j].cx:
                            rects[i] = clamp_rect(rects[i].translated(-push, 0), safe)
                            rects[j] = clamp_rect(rects[j].translated(push, 0), safe)
                        else:
                            rects[i] = clamp_rect(rects[i].translated(push, 0), safe)
                            rects[j] = clamp_rect(rects[j].translated(-push, 0), safe)

        # 2. Push any card out of HUD zone or target boxes
        for i in range(len(rects)):
            for obs in [hud_zone] + padded_targets:
                ox = min(rects[i].x1, obs.x1) - max(rects[i].x0, obs.x0)
                oy = min(rects[i].y1, obs.y1) - max(rects[i].y0, obs.y0)
                if ox > 0 and oy > 0:
                    moved = True
                    if ox < oy:
                        dx = -ox - 4 if rects[i].cx < obs.cx else ox + 4
                        rects[i] = clamp_rect(rects[i].translated(dx, 0), safe)
                    else:
                        dy = -oy - 4 if rects[i].cy < obs.cy else oy + 4
                        rects[i] = clamp_rect(rects[i].translated(0, dy), safe)
        if not moved:
            break

    # Finalize ports & output in reading order
    result: list[dict[str, Any]] = []
    for k, r, b in zip(ordered_keys, rects, boxes):
        enriched = solved_by_orig[k][0]
        anchor, port, side = compute_leader_ports(b, r)
        enriched.update({
            "card_x": round(r.x0, 1),
            "card_y": round(r.y0, 1),
            "card_w": round(r.w, 1),
            "card_h": round(r.h, 1),
            "anchor_x": round(anchor[0], 1),
            "anchor_y": round(anchor[1], 1),
            "port_x": round(port[0], 1),
            "port_y": round(port[1], 1),
            "side": side,
        })
        result.append(enriched)
    return result
