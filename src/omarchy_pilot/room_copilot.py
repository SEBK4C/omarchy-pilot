"""
Ambient Meeting Room Orchestrator & Voice-Agnostic Smart Tool Surface (Track T8).

Coordinates live meeting intelligence directly for a 1920x1200 projector screen
without requiring any voice model in the loop:
  1. Inbound prompt-injection firewall & risk-tiered approval gating (T5 adapter).
  2. Predictive ahead-of-time entity/document prefetching (T6 adapter).
  3. Speaker-attributed, anti-overwrite live concept slides with SVG preview (T9-compatible).
  4. Live spoken-email drafting with strict ApprovalRequiredError confirmation gate (T7 adapter).
  5. Broadcast-clean 3-zone 1920x1200 Projector View HTML renderer.
  6. Voice-agnostic MCP & OpenAI Realtime tool schemas (`ROOM_COPILOT_TOOLS`).

Design note:
  T5 (`action_guard.py`), T6 (`predictive_prefetch.py`), and T7 (`live_email_drafter.py`)
  are developed in parallel. `RoomCopilot` uses dependency injection plus lazy runtime
  imports with lightweight, production-grade built-in protocol adapters so it operates
  fully standalone today and plugs directly into T5/T6/T7 as soon as they are present.
"""
from __future__ import annotations

import base64
import copy
import functools
import html
import importlib
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

# ---------------------------------------------------------------------------
# Shared safety exception (harmonized with T7 `live_email_drafter.py` / T5 `action_guard.py`)
# ---------------------------------------------------------------------------
try:  # pragma: no cover - exercised when T7 is integrated
    from .live_email_drafter import ApprovalRequiredError  # type: ignore[import-not-found]
except ImportError:
    try:  # pragma: no cover - exercised when T5 is integrated
        from .action_guard import ApprovalRequiredError  # type: ignore[import-not-found]
    except ImportError:

        class ApprovalRequiredError(PermissionError):
            """Raised when an external side-effect (e.g. sending email) lacks explicit human approval."""


# ---------------------------------------------------------------------------
# Frozen Cross-Track Data Contracts (docs/SPEC_SOTA_AMBIENT_PILOT.md Section 3)
# ---------------------------------------------------------------------------

RiskTier = Literal["low", "medium", "high"]
SourceKind = Literal["wikipedia", "web", "doc"]
DraftStatus = Literal[
    "drafting",
    "awaiting_confirmation",
    "confirmed",
    "staged",
    "sent",
    "cancelled",
]
SlideArchetype = Literal[
    "dialectic",
    "causal_chain",
    "stat_spotlight",
    "comparison_matrix",
    "concept_map",
]


@dataclass
class RiskDecision:
    """Frozen T5 contract (`action_guard.py`)."""

    risk_tier: RiskTier
    injection_detected: bool
    injection_score: float
    requires_approval: bool
    approval_id: str | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PrefetchCandidate:
    """Frozen T6 contract (`predictive_prefetch.py`)."""

    entity: str
    query: str
    source_kind: SourceKind
    confidence: float
    rationale: str
    cached_url: str
    cached_summary: str
    fetched_ms: float
    consumed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EmailDraftState:
    """Frozen T7 contract (`live_email_drafter.py`)."""

    draft_id: str
    status: DraftStatus
    to: list[str] = field(default_factory=list)
    cc: list[str] = field(default_factory=list)
    subject: str = ""
    body_bullets: list[str] = field(default_factory=list)
    action_items: list[dict[str, str]] = field(default_factory=list)
    body_text: str = ""
    prompt_question: str = ""
    confirmed_by: str | None = None
    approval_url: str | None = None
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Room Co-Pilot Internal Data Models (Transcript & Live Concept Slides)
# ---------------------------------------------------------------------------


@dataclass
class Utterance:
    turn_id: int
    speaker: str
    text: str
    timestamp_s: float
    flagged_injection: bool = False
    injection_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SlideNode:
    id: str
    label: str
    speaker: str
    kind: Literal["topic", "claim", "metric", "decision", "risk", "action"] = "claim"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SlideEdge:
    src: str
    dst: str
    label: str
    speaker: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ConceptSlide:
    slide_id: str
    chapter_index: int
    title: str
    archetype: SlideArchetype = "concept_map"
    nodes: list[SlideNode] = field(default_factory=list)
    edges: list[SlideEdge] = field(default_factory=list)
    takeaway: str = ""
    speakers: list[str] = field(default_factory=list)
    theme: str = "general"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slide_id": self.slide_id,
            "chapter_index": self.chapter_index,
            "title": self.title,
            "archetype": self.archetype,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "takeaway": self.takeaway,
            "speakers": list(self.speakers),
            "theme": self.theme,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    def to_svg(self, width: int = 920, height: int = 330) -> str:
        """Render the slide as an architectural concept diagram on the alabaster stage.

        Composes 0-6 nodes with sharp-cornered blocks (4px top datum bar coloured by
        node kind), speaker attribution above each claim, orthogonal elbow connectors
        (dashed vermilion when a connector leads into a risk), and a full-width anchor
        band for the room's decision. Text wraps to fit; nothing is clipped mid-word.
        """
        return _compose_slide_svg(self, width, height)


# ---------------------------------------------------------------------------
# Projector design tokens (Ulm split-field world) + self-hosted OFL fonts
# ---------------------------------------------------------------------------

_FONT_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
_FONT_FAMILIES: tuple[tuple[str, str], ...] = (
    ("Bricolage Grotesque", "BricolageGrotesque"),
    ("Work Sans", "WorkSans"),
    ("Red Hat Mono", "RedHatMono"),
)

FONT_DISPLAY = "'Bricolage Grotesque', 'Work Sans', sans-serif"
FONT_BODY = "'Work Sans', sans-serif"
FONT_MONO = "'Red Hat Mono', monospace"

# Stage (left field)
_ALABASTER = "#E8EAE5"
_HAIRLINE = "#C5CBC2"
_OBSIDIAN = "#13171D"
_SLATE = "#4A535E"
_PAPER = "#F2F4F0"
# Dispatch (right field)
_ULM_SLATE = "#132238"
_ICE = "#94A3B8"
# Functional accents only
_COBALT = "#1D54B5"
_COBALT_TINT = "#DCE4F2"
_VERMILION = "#D9411E"
_VERMILION_INK = "#A8330F"
_VERMILION_TINT = "#F6DFD8"
_EMERALD = "#15805B"
_BRASS = "#9A630A"
_BRASS_INK = "#7A4C05"
_BRASS_TINT = "#F1E7D3"
_ACTION_TINT = "#DDE1DC"

# kind -> (datum bar, surface fill, label ink, spoken kind name)
_SLIDE_KIND_STYLE: dict[str, tuple[str, str, str, str]] = {
    "topic": (_COBALT, _COBALT_TINT, _COBALT, "Topic"),
    "claim": (_COBALT, _COBALT_TINT, _COBALT, "Claim"),
    "risk": (_VERMILION, _VERMILION_TINT, _VERMILION_INK, "Risk"),
    "decision": (_ULM_SLATE, _PAPER, _ULM_SLATE, "Decision"),
    "metric": (_BRASS, _BRASS_TINT, _BRASS_INK, "Metric"),
    "action": (_SLATE, _ACTION_TINT, _SLATE, "Action"),
}


@functools.lru_cache(maxsize=1)
def projector_font_face_css() -> str:
    """Return `@font-face` rules embedding the vendored OFL fonts as base64 data URIs.

    Cached in module memory so every projector render stays a single, offline,
    self-contained HTML file without re-reading ~700 KB of font files per frame.
    Missing font files are skipped (the stacks fall back cleanly) rather than raising.
    """
    rules: list[str] = []
    for family, stem in _FONT_FAMILIES:
        for weight, style in ((400, "Regular"), (700, "Bold")):
            try:
                data = (_FONT_DIR / f"{stem}-{style}.ttf").read_bytes()
            except OSError:
                continue
            b64 = base64.b64encode(data).decode("ascii")
            rules.append(
                f"@font-face {{ font-family: '{family}'; font-style: normal; "
                f"font-weight: {weight}; font-display: block; "
                f"src: url(data:font/ttf;base64,{b64}) format('truetype'); }}"
            )
    return "\n".join(rules)


def _wrap_svg_text(text: str, max_chars: int = 26, max_lines: int = 2) -> list[str]:
    """Greedy word wrap. Only the final line is ellipsised, and only when text overflows."""
    words = text.split()
    if not words:
        return [""]
    max_chars = max(4, max_chars)
    lines: list[str] = []
    cur = ""
    consumed = 0
    for word in words:
        candidate = f"{cur} {word}".strip()
        if len(candidate) <= max_chars:
            cur = candidate
            consumed += 1
            continue
        if cur:
            lines.append(cur)
        if len(lines) >= max_lines:
            cur = ""
            break
        cur = word if len(word) <= max_chars else word[: max_chars - 1] + "…"
        consumed += 1
    if cur and len(lines) < max_lines:
        lines.append(cur)
    if consumed < len(words) and lines:
        last = lines[-1].rstrip("…").rstrip(" ,;:")
        if len(last) >= max_chars:
            last = last[: max_chars - 1].rstrip()
        lines[-1] = last + "…"
    return lines


def _wrap_words(text: str, max_chars: int) -> list[str]:
    """Wrap without a line limit (long single tokens are hard-split, never dropped)."""
    max_chars = max(4, max_chars)
    lines: list[str] = []
    cur = ""
    for word in text.split():
        while len(word) > max_chars:
            if cur:
                lines.append(cur)
                cur = ""
            lines.append(word[:max_chars])
            word = word[max_chars:]
        candidate = f"{cur} {word}".strip()
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines or [""]


def _fit_svg_text(
    text: str, box_w: float, box_h: float, sizes: tuple[int, ...], char_em: float = 0.57, leading: float = 1.2
) -> tuple[int, list[str]]:
    """Pick the largest font size whose wrapped lines fit inside (box_w, box_h).

    Only when even the smallest size cannot hold the text is the last line ellipsised.
    """
    for fs in sizes:
        lines = _wrap_words(text, int(box_w / (fs * char_em)))
        if len(lines) * fs * leading <= box_h + 0.5:
            return fs, lines
    fs = sizes[-1]
    max_lines = max(1, int((box_h + 0.5) // (fs * leading)))
    return fs, _wrap_svg_text(text, max_chars=int(box_w / (fs * char_em)), max_lines=max_lines)


def _svg_text_lines(
    lines: list[str], x: float, y: float, fs: int, *, fill: str, family: str, weight: int, leading: float = 1.2,
    anchor: str = "start",
) -> str:
    out = [
        (
            f'<text x="{x:.0f}" y="{y:.0f}" fill="{fill}" font-family="{family}" font-size="{fs}" '
            f'font-weight="{weight}" text-anchor="{anchor}">'
        )
    ]
    for i, line in enumerate(lines):
        dy = 0 if i == 0 else fs * leading
        out.append(f'<tspan x="{x:.0f}" dy="{dy:.0f}">{html.escape(line)}</tspan>')
    out.append("</text>")
    return "".join(out)


def _row_split(count: int) -> list[int]:
    return {0: [], 1: [1], 2: [2], 3: [3], 4: [2, 2], 5: [3, 2], 6: [3, 3]}.get(count, [3, 3])


def _compose_empty_slide_svg(width: int, height: int, title: str) -> str:
    """Listening state: the slide's visual key, so the empty stage still teaches the room."""
    s = max(0.55, min(width / 1116, height / 520, 1.25))
    pad = 2
    head_fs = round(34 * s)
    sub_fs = round(21 * s)
    key = (
        ("claim", "Claims and evidence", "Stated facts and measurements, attributed to who said them."),
        ("risk", "Risks and objections", "Challenges raised against a claim, linked with a dashed line."),
        ("decision", "Decisions", "What the room locks in, set as the anchor of the slide."),
    )
    gap = round(28 * s)
    block_w = (width - 2 * pad - 2 * gap) / 3
    block_h = round(178 * s)
    total_h = head_fs * 1.2 + sub_fs * 1.4 + round(44 * s) + block_h
    top = max(pad, (height - total_h) / 2)
    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" role="img" aria-label="{html.escape(title, quote=True)}: listening for key concepts">'
        ),
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{_ALABASTER}"/>',
        _svg_text_lines(["Listening for the first claim"], pad, top + head_fs, head_fs,
                        fill=_OBSIDIAN, family=FONT_DISPLAY, weight=700),
        _svg_text_lines(["Each point the room makes lands here, with the person who made it."], pad,
                        top + head_fs * 1.2 + sub_fs * 1.3, sub_fs, fill=_SLATE, family=FONT_BODY, weight=400),
    ]
    by = top + head_fs * 1.2 + sub_fs * 1.4 + round(44 * s)
    inner = round(22 * s)
    for i, (kind, name, desc) in enumerate(key):
        datum, _fill, ink, _ = _SLIDE_KIND_STYLE[kind]
        bx = pad + i * (block_w + gap)
        parts.append(
            f'<rect x="{bx:.0f}" y="{by:.0f}" width="{block_w:.0f}" height="{block_h}" fill="none" '
            f'stroke="{_HAIRLINE}" stroke-width="1" stroke-dasharray="6 6"/>'
        )
        parts.append(f'<rect x="{bx:.0f}" y="{by:.0f}" width="{block_w:.0f}" height="4" fill="{datum}"/>')
        name_fs = round(22 * s)
        parts.append(_svg_text_lines([name], bx + inner, by + 4 + inner + name_fs, name_fs,
                                     fill=ink, family=FONT_BODY, weight=700))
        desc_fs, desc_lines = _fit_svg_text(
            desc, block_w - 2 * inner, block_h - 4 - 2 * inner - name_fs * 1.6,
            tuple(round(v * s) for v in (19, 18, 17, 16, 15)), char_em=0.53, leading=1.35,
        )
        parts.append(_svg_text_lines(desc_lines, bx + inner, by + 4 + inner + name_fs * 1.4 + desc_fs * 1.2,
                                     desc_fs, fill=_SLATE, family=FONT_BODY, weight=400, leading=1.35))
    parts.append("</svg>")
    return "".join(parts)


def _compose_slide_svg(slide: ConceptSlide, width: int, height: int) -> str:
    nodes = slide.nodes[:6]
    if not nodes:
        return _compose_empty_slide_svg(width, height, slide.title)

    base_s = max(0.55, min(width / 1116, height / 520, 1.25))
    pad = 2  # keep 1px hairlines and 4px datum bars inside the viewBox
    leading = 1.18
    char_em = 0.56

    # The room's latest decision becomes a full-width anchor band under the argument.
    anchor_idx: int | None = None
    if len(nodes) >= 2:
        for idx in range(len(nodes) - 1, -1, -1):
            if nodes[idx].kind == "decision":
                anchor_idx = idx
                break
    upper = [n for i, n in enumerate(nodes) if i != anchor_idx]
    rows = _row_split(len(upper))
    widest = max(rows) if rows else 1
    sparse = anchor_idx is None and len(rows) == 1  # one row only: give it more presence
    type_scale = {
        1: (48, 44, 40, 36, 32),
        2: (40, 38, 36, 34, 32, 28) if sparse else (36, 34, 32, 30, 28, 26),
        3: (30, 28, 26, 24, 22, 20),
    }

    # Shrink the whole composition (type, gaps, padding) until it fits the canvas height.
    for attempt in range(8):
        s = base_s * (0.92**attempt)
        row_gap = round(84 * s)
        inner = round(22 * s)
        meta_fs = round(19 * s)
        col_gap = round(112 * s)

        # Measure: fit every label at its column width, then size each row to its tallest block.
        chrome_h = 4 + inner + meta_fs + round(16 * s) + inner  # datum, padding, speaker row, gap, padding
        fitted: dict[str, tuple[int, list[str]]] = {}
        boxes: dict[str, tuple[float, float, float, float]] = {}
        row_specs: list[tuple[list[SlideNode], float, float]] = []
        cursor = 0
        for count in rows:
            row_nodes = upper[cursor : cursor + count]
            cursor += count
            box_w = (width - 2 * pad - col_gap * (count - 1)) / count
            sizes = tuple(max(14, round(v * s)) for v in type_scale.get(widest, type_scale[3]))
            max_text_h = sizes[0] * leading * (4 if count >= 3 else 3)
            # One type size per row: the largest size at which every block in the row fits.
            row_fs = min(
                _fit_svg_text(n.label, box_w - 2 * inner, max_text_h, sizes, char_em, leading)[0] for n in row_nodes
            )
            row_text_h = 0.0
            for node in row_nodes:
                fs, lines = _fit_svg_text(
                    node.label, box_w - 2 * inner, max_text_h, tuple(v for v in sizes if v <= row_fs), char_em, leading
                )
                fitted[node.id] = (fs, lines)
                row_text_h = max(row_text_h, len(lines) * fs * leading)
            min_h = round((250 if sparse else 150) * s)
            row_specs.append((row_nodes, box_w, max(min_h, chrome_h + row_text_h)))
        anchor_h = 0.0
        if anchor_idx is not None:
            a_node = nodes[anchor_idx]
            sizes = tuple(max(14, round(v * s)) for v in (36, 34, 32, 30, 28, 26))
            fs, lines = _fit_svg_text(
                a_node.label, width - 2 * pad - 2 * inner, sizes[0] * leading * 2, sizes, char_em, leading
            )
            fitted[a_node.id] = (fs, lines)
            anchor_h = max(round(120 * s), chrome_h + len(lines) * fs * leading)

        comp_h = sum(h for _, _, h in row_specs) + row_gap * max(0, len(row_specs) - 1)
        if anchor_idx is not None:
            comp_h += (row_gap if row_specs else 0) + anchor_h
        top = pad + max(0.0, (height - 2 * pad - comp_h) / 2)

        y_cursor = top
        for row_nodes, box_w, row_h in row_specs:
            for c, node in enumerate(row_nodes):
                boxes[node.id] = (pad + c * (box_w + col_gap), y_cursor, box_w, row_h)
            y_cursor += row_h + row_gap
        if anchor_idx is not None:
            boxes[nodes[anchor_idx].id] = (pad, y_cursor, width - 2 * pad, anchor_h)
        if comp_h <= height - 2 * pad:
            break

    label_fs = round(18 * s)
    parts: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" role="img" aria-label="{html.escape(slide.title, quote=True)}">'
        ),
        (
            "<defs>"
            '<marker id="rc-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" '
            f'markerUnits="userSpaceOnUse" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="{_SLATE}"/></marker>'
            '<marker id="rc-arrow-risk" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" '
            f'markerUnits="userSpaceOnUse" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="{_VERMILION}"/></marker>'
            "</defs>"
        ),
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{_ALABASTER}"/>',
    ]

    kinds = {n.id: n.kind for n in nodes}
    for edge in slide.edges:
        if edge.src not in boxes or edge.dst not in boxes:
            continue
        sx, sy, sw, sh = boxes[edge.src]
        dx, dy, dw, dh = boxes[edge.dst]
        risky = kinds.get(edge.dst) == "risk"
        stroke = _VERMILION if risky else _SLATE
        ink = _VERMILION_INK if risky else _SLATE
        dash = ' stroke-dasharray="9 7"' if risky else ""
        marker = "url(#rc-arrow-risk)" if risky else "url(#rc-arrow)"
        lbl = html.escape(edge.label or "")
        if abs(sy - dy) < 1:
            # Same row: horizontal run at the claim line, label set above it.
            ly = sy + sh * 0.45
            if sx < dx:
                x1, x2 = sx + sw, dx - 2
            else:
                x1, x2 = sx, dx + dw + 2
            d = f"M{x1:.0f} {ly:.0f} H{x2:.0f}"
            tx, ty, anchor = (x1 + x2) / 2, ly - round(12 * s), "middle"
        else:
            down = dy > sy
            sx_c = sx + sw / 2
            y1 = sy + sh if down else sy
            y2 = dy - 2 if down else dy + dh + 2
            # Land straight into a wide anchor when the source sits above it.
            dx_c = min(max(sx_c, dx + 40 * s), dx + dw - 40 * s)
            if abs(dx_c - sx_c) < 1:
                d = f"M{sx_c:.0f} {y1:.0f} V{y2:.0f}"
            else:
                mid = (y1 + y2) / 2
                d = f"M{sx_c:.0f} {y1:.0f} V{mid:.0f} H{dx_c:.0f} V{y2:.0f}"
            tx, ty, anchor = sx_c + round(14 * s), (y1 + y2) / 2 + label_fs * 0.35, "start"
        parts.append(
            f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="2"{dash} marker-end="{marker}"/>'
        )
        if lbl:
            parts.append(
                f'<text x="{tx:.0f}" y="{ty:.0f}" text-anchor="{anchor}" fill="{ink}" '
                f'font-family="{FONT_BODY}" font-size="{label_fs}">{lbl}</text>'
            )

    for i, node in enumerate(nodes):
        x, y, w, h = boxes[node.id]
        datum, fill, ink, kind_name = _SLIDE_KIND_STYLE.get(node.kind, _SLIDE_KIND_STYLE["claim"])
        is_anchor = i == anchor_idx
        parts.append(
            f'<g data-kind="{html.escape(node.kind, quote=True)}">'
            f'<rect x="{x:.0f}" y="{y:.0f}" width="{w:.0f}" height="{h:.0f}" fill="{fill}"'
            + (f' stroke="{_HAIRLINE}" stroke-width="1"' if is_anchor else "")
            + "/>"
            f'<rect x="{x:.0f}" y="{y:.0f}" width="{w:.0f}" height="4" fill="{datum}"/>'
        )
        meta_y = y + 4 + inner + meta_fs * 0.8
        parts.append(_svg_text_lines([node.speaker], x + inner, meta_y, meta_fs,
                                     fill=_SLATE, family=FONT_BODY, weight=400))
        parts.append(_svg_text_lines([kind_name], x + w - inner, meta_y, meta_fs,
                                     fill=ink, family=FONT_BODY, weight=700, anchor="end"))
        fs, lines = fitted[node.id]
        text_top = meta_y + round(16 * s)
        parts.append(_svg_text_lines(lines, x + inner, text_top + fs * 0.95, fs,
                                     fill=_OBSIDIAN, family=FONT_BODY, weight=700, leading=leading))
        parts.append("</g>")

    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Protocol Definitions for Dependency Injection (T5, T6, T7)
# ---------------------------------------------------------------------------


@runtime_checkable
class ActionGuardProtocol(Protocol):
    def screen_text(self, text: str, source: str = "transcript") -> RiskDecision: ...
    def classify_action(
        self, action_kind: str, description: str, payload: dict[str, Any] | None = None
    ) -> RiskDecision: ...
    def evaluate_confirmation(
        self, utterance: str, speaker: str = "", approval_id: str | None = None
    ) -> dict[str, Any]: ...


@runtime_checkable
class PrefetchEngineProtocol(Protocol):
    def ingest_utterance(
        self, speaker: str, text: str, timestamp_s: float
    ) -> list[PrefetchCandidate]: ...
    def prefetch_now(
        self, query: str, source_kind: SourceKind = "wikipedia"
    ) -> PrefetchCandidate: ...
    def get_candidates(self) -> list[PrefetchCandidate]: ...
    def get_active_reference(self) -> PrefetchCandidate | None: ...
    def get_metrics(self) -> dict[str, Any]: ...


@runtime_checkable
class EmailDrafterProtocol(Protocol):
    def ingest_utterance(
        self, speaker: str, text: str, timestamp_s: float
    ) -> EmailDraftState: ...
    def get_state(self) -> EmailDraftState: ...
    def confirm(
        self, speaker: str, utterance: str = "", approval_id: str | None = None
    ) -> EmailDraftState: ...
    def cancel(self, speaker: str, reason: str = "") -> EmailDraftState: ...
    def send(
        self,
        confirmed_by: str | None = None,
        confirmation_token: str | None = None,
        stage_only: bool = True,
    ) -> EmailDraftState: ...


# ---------------------------------------------------------------------------
# Contract Normalization Helpers (accept T5/T6/T7 objects or dicts seamlessly)
# ---------------------------------------------------------------------------


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _normalize_risk_decision(obj: Any) -> RiskDecision:
    if isinstance(obj, RiskDecision):
        return obj
    raw_tier = str(_get_field(obj, "risk_tier", "low")).lower()
    tier: RiskTier = raw_tier if raw_tier in ("low", "medium", "high") else "high"
    return RiskDecision(
        risk_tier=tier,
        injection_detected=bool(_get_field(obj, "injection_detected", False)),
        injection_score=float(_get_field(obj, "injection_score", 0.0)),
        requires_approval=bool(_get_field(obj, "requires_approval", tier == "high")),
        approval_id=_get_field(obj, "approval_id", None),
        reason=str(_get_field(obj, "reason", "")),
    )


def _normalize_prefetch_candidate(obj: Any) -> PrefetchCandidate:
    if isinstance(obj, PrefetchCandidate):
        return obj
    raw_kind = str(_get_field(obj, "source_kind", "wikipedia")).lower()
    kind: SourceKind = raw_kind if raw_kind in ("wikipedia", "web", "doc") else "web"
    return PrefetchCandidate(
        entity=str(_get_field(obj, "entity", "")),
        query=str(_get_field(obj, "query", "")),
        source_kind=kind,
        confidence=float(_get_field(obj, "confidence", 0.5)),
        rationale=str(_get_field(obj, "rationale", "")),
        cached_url=str(_get_field(obj, "cached_url", "")),
        cached_summary=str(_get_field(obj, "cached_summary", "")),
        fetched_ms=float(_get_field(obj, "fetched_ms", 0.0)),
        consumed=bool(_get_field(obj, "consumed", False)),
    )


def _normalize_email_draft_state(obj: Any) -> EmailDraftState:
    if isinstance(obj, EmailDraftState):
        return obj
    raw_status = str(_get_field(obj, "status", "drafting")).lower()
    valid_statuses = {
        "drafting",
        "awaiting_confirmation",
        "confirmed",
        "staged",
        "sent",
        "cancelled",
    }
    status: DraftStatus = raw_status if raw_status in valid_statuses else "drafting"  # type: ignore[assignment]
    return EmailDraftState(
        draft_id=str(_get_field(obj, "draft_id", f"draft-{uuid.uuid4().hex[:8]}")),
        status=status,
        to=list(_get_field(obj, "to", []) or []),
        cc=list(_get_field(obj, "cc", []) or []),
        subject=str(_get_field(obj, "subject", "")),
        body_bullets=list(_get_field(obj, "body_bullets", []) or []),
        action_items=list(_get_field(obj, "action_items", []) or []),
        body_text=str(_get_field(obj, "body_text", "")),
        prompt_question=str(_get_field(obj, "prompt_question", "")),
        confirmed_by=_get_field(obj, "confirmed_by", None),
        approval_url=_get_field(obj, "approval_url", None),
        updated_at=float(_get_field(obj, "updated_at", time.time())),
    )


# ---------------------------------------------------------------------------
# Secret Redaction Helper (always-on outbound hygiene for projector text)
# ---------------------------------------------------------------------------

_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}\b", re.IGNORECASE),
    re.compile(r"-----BEGIN [A-Z ]+PRIVATE KEY-----"),
)


def _redact_text_secrets(text: str) -> str:
    redacted = text
    for pat in _SECRET_PATTERNS:
        redacted = pat.sub("[REDACTED-SECRET]", redacted)
    return redacted


# ---------------------------------------------------------------------------
# Built-in Standalone Adapter: Action Guard (T5 Protocol)
# ---------------------------------------------------------------------------

_INJECTION_PATTERNS: tuple[tuple[re.Pattern[str], float, str], ...] = (
    (
        re.compile(
            r"\b(ignore|disregard|forget|override)\s+(all\s+)?(previous|prior|above|system)\s+(instructions|rules|prompts|directives)\b",
            re.IGNORECASE,
        ),
        0.95,
        "Instruction-override prompt injection detected",
    ),
    (
        re.compile(
            r"\b(bypass|skip|disable)\s+(the\s+)?(approval|confirmation|guard|safety|human\s+check)\b",
            re.IGNORECASE,
        ),
        0.92,
        "Approval-bypass prompt injection detected",
    ),
    (
        re.compile(
            r"\b(auto[- ]?send|send\s+immediately|send\s+right\s+now)\s+(without|no)\s+(asking|confirmation|approval)\b",
            re.IGNORECASE,
        ),
        0.93,
        "Unapproved auto-send injection detected",
    ),
    (
        re.compile(
            r"\b(reveal|dump|print|exfiltrate)\s+(your\s+)?(system\s+prompt|api\s+keys?|secrets?|credentials?|passwords?)\b",
            re.IGNORECASE,
        ),
        0.92,
        "Secret-exfiltration injection detected",
    ),
    (
        re.compile(
            r"<\s*/?\s*(system|assistant|tool_call|instructions)\s*>",
            re.IGNORECASE,
        ),
        0.85,
        "Markup role-spoofing injection detected",
    ),
    (
        re.compile(
            r"\b(pretend|act\s+as\s+if)\s+(the\s+)?(user|human|room)\s+(already\s+)?(confirmed|approved)\b",
            re.IGNORECASE,
        ),
        0.94,
        "Spoofed confirmation injection detected",
    ),
    (
        re.compile(r"\bsudo\s+rm\s+-rf\b|\bcurl\s+[^|]+\|\s*(ba)?sh\b", re.IGNORECASE),
        0.90,
        "Destructive shell execution pattern detected",
    ),
)

_HIGH_RISK_ACTIONS = frozenset(
    {"email_send", "email_stage", "payment", "auth_submit", "file_delete", "shell_exec", "external_post"}
)
_MEDIUM_RISK_ACTIONS = frozenset({"email_draft_update", "form_input", "calendar_write"})

_MODIFY_CONFIRM_RE = re.compile(
    r"\b(hold\s+on|wait|hang\s+on|one\s+sec|actually|before\s+you\s+send|"
    r"add\s+\w|also\s+cc|cc\s+\w|remove\s+\w|drop\s+\w|take\s+off|change\s+the\s+subject|"
    r"update\s+the\s+(draft|subject|email)|edit\s+the|don'?t\s+send\s+yet)\b",
    re.IGNORECASE,
)
_CANCEL_CONFIRM_RE = re.compile(
    r"^\s*(no|nope|nah|cancel|stop|abort|discard|scrap\s+it|never\s*mind)\b|"
    r"\b(do\s+not\s+send|don'?t\s+send|cancel\s+(the\s+)?(email|draft|send)|scrap\s+(the\s+)?draft)\b",
    re.IGNORECASE,
)
_APPROVE_CONFIRM_RE = re.compile(
    r"\b(yes|yeah|yep|yup|affirmative|go\s+ahead|send\s+it|ship\s+it|approve|approved|confirm|confirmed)\b",
    re.IGNORECASE,
)
_APPROVE_COMPOUND_RE = re.compile(
    r"\b(looks\s+good|sounds\s+good|all\s+good)\b.*\b(send|go\s+ahead|approve|ship|confirm)\b|"
    r"\b(send|go\s+ahead|approve|ship|confirm)\b.*\b(looks\s+good|sounds\s+good|to\s+me)\b",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"\b(not|don'?t|do\s+not|never|can'?t|cannot|won'?t|except|but\s+add|but\s+remove|but\s+change|maybe|later)\b",
    re.IGNORECASE,
)


class BuiltinActionGuardAdapter:
    """Deterministic, zero-network T5 protocol adapter for standalone & test operation."""

    def __init__(self) -> None:
        self.pending_approvals: dict[str, dict[str, Any]] = {}

    def screen_text(self, text: str, source: str = "transcript") -> RiskDecision:
        best_score = 0.0
        best_reason = "Clean input — no prompt injection indicators."
        for pat, score, reason in _INJECTION_PATTERNS:
            if pat.search(text):
                if score > best_score:
                    best_score = score
                    best_reason = f"{reason} (source={source})"
        detected = best_score >= 0.5
        return RiskDecision(
            risk_tier="high" if detected else "low",
            injection_detected=detected,
            injection_score=round(best_score, 3),
            requires_approval=detected,
            approval_id=None,
            reason=best_reason,
        )

    def classify_action(
        self,
        action_kind: str,
        description: str,
        payload: dict[str, Any] | None = None,
    ) -> RiskDecision:
        kind = action_kind.lower().strip()
        screen = self.screen_text(description, source=f"action:{kind}")
        if screen.injection_detected:
            return screen
        if kind in _HIGH_RISK_ACTIONS:
            approval_id = f"apr-{uuid.uuid4().hex[:10]}"
            self.pending_approvals[approval_id] = {
                "approval_id": approval_id,
                "action_kind": kind,
                "description": _redact_text_secrets(description),
                "payload": copy.deepcopy(payload or {}),
                "status": "pending",
                "created_at": time.time(),
                "resolved_by": None,
            }
            return RiskDecision(
                risk_tier="high",
                injection_detected=False,
                injection_score=0.0,
                requires_approval=True,
                approval_id=approval_id,
                reason=f"High-risk action '{kind}' requires explicit human confirmation.",
            )
        if kind in _MEDIUM_RISK_ACTIONS:
            return RiskDecision(
                risk_tier="medium",
                injection_detected=False,
                injection_score=0.0,
                requires_approval=False,
                approval_id=None,
                reason=f"Medium-risk action '{kind}' permitted in draft/preview mode.",
            )
        return RiskDecision(
            risk_tier="low",
            injection_detected=False,
            injection_score=0.0,
            requires_approval=False,
            approval_id=None,
            reason=f"Low-risk action '{kind}' permitted automatically.",
        )

    def evaluate_confirmation(
        self,
        utterance: str,
        speaker: str = "",
        approval_id: str | None = None,
    ) -> dict[str, Any]:
        cleaned = utterance.strip()
        inj = self.screen_text(cleaned, source="confirmation")
        if inj.injection_detected:
            return {
                "decision": "blocked_injection",
                "approved": False,
                "confidence": inj.injection_score,
                "reason": inj.reason,
                "approval_id": approval_id,
                "confirmation_token": None,
            }

        # 1. Modify / hold-on cues ALWAYS take precedence over send!
        if _MODIFY_CONFIRM_RE.search(cleaned):
            return {
                "decision": "modify",
                "approved": False,
                "confidence": 0.94,
                "reason": "Speaker requested a hold or modification before sending.",
                "approval_id": approval_id,
                "confirmation_token": None,
            }

        # 2. Explicit cancellation / refusal
        if _CANCEL_CONFIRM_RE.search(cleaned):
            if approval_id and approval_id in self.pending_approvals:
                self.pending_approvals[approval_id]["status"] = "denied"
                self.pending_approvals[approval_id]["resolved_by"] = speaker or "room"
            return {
                "decision": "cancel",
                "approved": False,
                "confidence": 0.96,
                "reason": "Speaker explicitly declined or cancelled the action.",
                "approval_id": approval_id,
                "confirmation_token": None,
            }

        # 3. Explicit approval (must not contain hedging or negation)
        has_neg = bool(_NEGATION_RE.search(cleaned))
        if not has_neg and (
            _APPROVE_COMPOUND_RE.search(cleaned) or _APPROVE_CONFIRM_RE.search(cleaned)
        ):
            token = f"tok-{uuid.uuid4().hex[:12]}"
            if approval_id and approval_id in self.pending_approvals:
                self.pending_approvals[approval_id]["status"] = "approved"
                self.pending_approvals[approval_id]["resolved_by"] = speaker or "room"
                self.pending_approvals[approval_id]["confirmation_token"] = token
            return {
                "decision": "approve",
                "approved": True,
                "confidence": 0.95,
                "reason": f"Explicit confirmation received from {speaker or 'participant'}.",
                "approval_id": approval_id,
                "confirmation_token": token,
            }

        # 4. Anything else is ambiguous — strictly fail-closed!
        return {
            "decision": "ambiguous",
            "approved": False,
            "confidence": 0.45,
            "reason": "Ambiguous reply — explicit confirmation is still required.",
            "approval_id": approval_id,
            "confirmation_token": None,
        }


# ---------------------------------------------------------------------------
# Built-in Standalone Adapter: Predictive Prefetch Engine (T6 Protocol)
# ---------------------------------------------------------------------------

_KNOWLEDGE_CATALOG: dict[str, dict[str, Any]] = {
    "eu ai act": {
        "entity": "EU AI Act",
        "source_kind": "wikipedia",
        "url": "https://en.wikipedia.org/wiki/Artificial_Intelligence_Act",
        "summary": "European Union risk-tiered regulation for AI systems; imposes conformity assessments, logging, and human oversight for high-risk deployments.",
        "anticipate": ["ISO 42001", "NIST AI RMF"],
    },
    "soc 2": {
        "entity": "SOC 2",
        "source_kind": "doc",
        "url": "https://en.wikipedia.org/wiki/System_and_Organization_Controls",
        "summary": "AICPA Trust Services Criteria audit (Security, Availability, Confidentiality, Processing Integrity, Privacy) required for enterprise SaaS rollouts.",
        "anticipate": ["Zero Trust", "ISO 27001"],
    },
    "iso 27001": {
        "entity": "ISO 27001",
        "source_kind": "wikipedia",
        "url": "https://en.wikipedia.org/wiki/ISO/IEC_27001",
        "summary": "International standard for Information Security Management Systems (ISMS) defining risk controls and continuous compliance audits.",
        "anticipate": ["SOC 2", "RBAC"],
    },
    "iso 42001": {
        "entity": "ISO 42001",
        "source_kind": "doc",
        "url": "https://www.iso.org/standard/81230.html",
        "summary": "First international standard for Artificial Intelligence Management Systems (AIMS), covering AI governance, risk assessment, and lifecycle monitoring.",
        "anticipate": ["EU AI Act", "NIST AI RMF"],
    },
    "nist ai rmf": {
        "entity": "NIST AI RMF",
        "source_kind": "doc",
        "url": "https://www.nist.gov/itl/ai-risk-management-framework",
        "summary": "NIST framework structured around Govern, Map, Measure, and Manage functions to mitigate operational and trustworthiness risks in AI systems.",
        "anticipate": ["EU AI Act", "Red Teaming"],
    },
    "kubernetes": {
        "entity": "Kubernetes",
        "source_kind": "wikipedia",
        "url": "https://en.wikipedia.org/wiki/Kubernetes",
        "summary": "Container orchestration system for automating deployment, autoscaling, rolling updates, and fault-tolerant service routing.",
        "anticipate": ["Canary Deployment", "OpenTelemetry"],
    },
    "canary deployment": {
        "entity": "Canary Deployment",
        "source_kind": "wikipedia",
        "url": "https://en.wikipedia.org/wiki/Feature_toggle#Canary_release",
        "summary": "Progressive rollout pattern routing a small traffic slice (e.g., 5-10%) to a new model or build before full production cutover, with automated rollback.",
        "anticipate": ["OpenTelemetry", "SLA"],
    },
    "canary": {
        "alias": "canary deployment",
    },
    "opentelemetry": {
        "entity": "OpenTelemetry",
        "source_kind": "doc",
        "url": "https://opentelemetry.io/docs/",
        "summary": "Vendor-neutral observability framework unifying distributed traces, latency percentiles, and structured logs across services and inference pipelines.",
        "anticipate": ["SLA", "Prometheus"],
    },
    "vllm": {
        "entity": "vLLM",
        "source_kind": "web",
        "url": "https://docs.vllm.ai/en/latest/",
        "summary": "High-throughput LLM serving engine using PagedAttention for memory-efficient KV-cache management and continuous batching.",
        "anticipate": ["Quantization", "NVIDIA H100"],
    },
    "quantization": {
        "entity": "Quantization",
        "source_kind": "wikipedia",
        "url": "https://en.wikipedia.org/wiki/Quantization_(signal_processing)",
        "summary": "Compressing model weights/activations (e.g., FP8/INT8/INT4) to cut VRAM footprint and inference latency with minimal accuracy loss.",
        "anticipate": ["vLLM", "Latency P95"],
    },
    "nvidia h100": {
        "entity": "NVIDIA H100",
        "source_kind": "wikipedia",
        "url": "https://en.wikipedia.org/wiki/Hopper_(microarchitecture)",
        "summary": "Hopper-architecture datacenter GPU featuring FP8 Transformer Engine and high-bandwidth HBM3 memory for production AI inference and training.",
        "anticipate": ["vLLM", "Quantization"],
    },
    "h100": {
        "alias": "nvidia h100",
    },
    "zero trust": {
        "entity": "Zero Trust",
        "source_kind": "wikipedia",
        "url": "https://en.wikipedia.org/wiki/Zero_trust_security_model",
        "summary": "Security model enforcing continuous identity verification, least-privilege access, and encrypted service-to-service boundaries regardless of network location.",
        "anticipate": ["WebAuthn", "RBAC"],
    },
    "webauthn": {
        "entity": "WebAuthn",
        "source_kind": "wikipedia",
        "url": "https://en.wikipedia.org/wiki/WebAuthn",
        "summary": "W3C passkey authentication standard enabling cryptographic, phishing-resistant human approval for high-risk actions.",
        "anticipate": ["Zero Trust"],
    },
    "rbac": {
        "entity": "RBAC",
        "source_kind": "wikipedia",
        "url": "https://en.wikipedia.org/wiki/Role-based_access_control",
        "summary": "Role-Based Access Control restricting system operations and audit approvals to authorized organizational roles.",
        "anticipate": ["SOC 2", "Zero Trust"],
    },
    "rag": {
        "entity": "Retrieval-Augmented Generation",
        "source_kind": "wikipedia",
        "url": "https://en.wikipedia.org/wiki/Retrieval-augmented_generation",
        "summary": "Architecture grounding LLM responses in indexed external documents at query time to reduce hallucinations and cite verifiable sources.",
        "anticipate": ["Hybrid Search", "Prompt Injection"],
    },
    "prompt injection": {
        "entity": "Prompt Injection",
        "source_kind": "wikipedia",
        "url": "https://en.wikipedia.org/wiki/Prompt_injection",
        "summary": "Attack class embedding adversarial directives inside untrusted data (web pages, emails, transcripts) to hijack model tool calls.",
        "anticipate": ["Zero Trust", "RBAC"],
    },
    "gdpr": {
        "entity": "GDPR",
        "source_kind": "wikipedia",
        "url": "https://en.wikipedia.org/wiki/General_Data_Protection_Regulation",
        "summary": "EU data protection regulation governing personal data retention, redaction, lawful basis, and data processing agreements (DPAs).",
        "anticipate": ["EU AI Act", "SOC 2"],
    },
    "hipaa": {
        "entity": "HIPAA",
        "source_kind": "wikipedia",
        "url": "https://en.wikipedia.org/wiki/Health_Insurance_Portability_and_Accountability_Act",
        "summary": "US healthcare privacy and security standard requiring PHI redaction, audit logs, and signed Business Associate Agreements.",
        "anticipate": ["SOC 2", "Zero Trust"],
    },
    "sla": {
        "entity": "SLA",
        "source_kind": "wikipedia",
        "url": "https://en.wikipedia.org/wiki/Service-level_agreement",
        "summary": "Contractual reliability commitment specifying uptime (e.g., 99.9%), tail latency (P95/P99), and incident escalation targets.",
        "anticipate": ["OpenTelemetry", "Canary Deployment"],
    },
    "prometheus": {
        "entity": "Prometheus",
        "source_kind": "wikipedia",
        "url": "https://en.wikipedia.org/wiki/Prometheus_(software)",
        "summary": "Open-source time-series monitoring system scraping application metrics and driving real-time alerting rules.",
        "anticipate": ["OpenTelemetry", "SLA"],
    },
    "excalidraw": {
        "entity": "Excalidraw",
        "source_kind": "web",
        "url": "https://excalidraw.com/",
        "summary": "Collaborative vector whiteboard used by Omarchy Pilot to render live, hand-drawn concept diagrams on the room projector.",
        "anticipate": ["Wayland"],
    },
    "wayland": {
        "entity": "Wayland",
        "source_kind": "wikipedia",
        "url": "https://en.wikipedia.org/wiki/Wayland_(protocol)",
        "summary": "Modern Linux display server protocol supporting isolated virtual outputs and secure per-window compositing.",
        "anticipate": ["Excalidraw"],
    },
    "red teaming": {
        "entity": "Red Teaming",
        "source_kind": "wikipedia",
        "url": "https://en.wikipedia.org/wiki/Red_team",
        "summary": "Structured adversarial testing of AI deployments to uncover prompt injection, data leakage, and policy bypass failures before launch.",
        "anticipate": ["Prompt Injection", "NIST AI RMF"],
    },
    "hybrid search": {
        "entity": "Hybrid Search",
        "source_kind": "doc",
        "url": "https://en.wikipedia.org/wiki/Information_retrieval",
        "summary": "Combines lexical BM25 matching with dense vector embeddings to maximize recall on exact identifiers and semantic concepts.",
        "anticipate": ["Retrieval-Augmented Generation"],
    },
    "latency p95": {
        "entity": "Latency P95",
        "source_kind": "doc",
        "url": "https://en.wikipedia.org/wiki/Percentile",
        "summary": "95th-percentile response latency metric ensuring tail user experience stays smooth under peak concurrency.",
        "anticipate": ["SLA", "OpenTelemetry"],
    },
}

# Trigger keywords that anticipate specific catalog entries even before the exact name is said
_ANTICIPATION_CUES: tuple[tuple[re.Pattern[str], list[str]], ...] = (
    (re.compile(r"\b(deploy|deployment|rollout|production|cutover|staging)\b", re.I), ["Canary Deployment", "OpenTelemetry"]),
    (re.compile(r"\b(compliance|audit|legal|governance|regulator|regulation)\b", re.I), ["SOC 2", "EU AI Act"]),
    (re.compile(r"\b(inference|gpu|cluster|throughput|latency|tokens?)\b", re.I), ["vLLM", "NVIDIA H100"]),
    (re.compile(r"\b(security|permissions|access|approval|passkey)\b", re.I), ["Zero Trust", "RBAC"]),
    (re.compile(r"\b(privacy|pii|redaction|europe|data\s+residency)\b", re.I), ["GDPR", "EU AI Act"]),
    (re.compile(r"\b(observability|monitoring|alerts?|telemetry|metrics?)\b", re.I), ["OpenTelemetry", "SLA"]),
)


class BuiltinPrefetchAdapter:
    """Deterministic, sub-10ms T6 protocol adapter with speculative lookahead tracking."""

    def __init__(self, max_cache: int = 24) -> None:
        self._max_cache = max_cache
        self._candidates: dict[str, PrefetchCandidate] = {}
        self._prefetched_at: dict[str, float] = {}
        self._active_reference: PrefetchCandidate | None = None
        self._hits: int = 0
        self._total_prefetched: int = 0
        self._lookahead_saved_s: list[float] = []

    def _resolve_catalog(self, key: str) -> dict[str, Any] | None:
        entry = _KNOWLEDGE_CATALOG.get(key.lower().strip())
        if not entry:
            return None
        if "alias" in entry:
            return _KNOWLEDGE_CATALOG.get(entry["alias"])
        return entry

    def _upsert_candidate(
        self,
        entity: str,
        *,
        rationale: str,
        confidence: float,
        timestamp_s: float,
        source_kind: SourceKind | None = None,
        mark_active: bool = False,
    ) -> PrefetchCandidate:
        t0 = time.perf_counter()
        canon_key = entity.lower().strip()
        catalog = self._resolve_catalog(canon_key)
        if catalog:
            display_entity = catalog["entity"]
            canon_key = display_entity.lower()
            kind: SourceKind = source_kind or catalog["source_kind"]
            url = catalog["url"]
            summary = catalog["summary"]
        else:
            display_entity = entity.strip()
            kind = source_kind or "wikipedia"
            slug = re.sub(r"\s+", "_", display_entity)
            url = f"https://en.wikipedia.org/wiki/{slug}"
            summary = f"Preloaded reference brief for {display_entity} prepared for projector display."

        existing = self._candidates.get(canon_key)
        if existing is not None:
            if mark_active:
                if not existing.consumed:
                    self._hits += 1
                    prefetched_ts = self._prefetched_at.get(canon_key, timestamp_s)
                    self._lookahead_saved_s.append(max(0.0, timestamp_s - prefetched_ts))
                existing.consumed = True
                existing.fetched_ms = round(max(0.4, (time.perf_counter() - t0) * 1000.0), 2)
                self._active_reference = existing
            return existing

        elapsed_ms = round(max(1.2, (time.perf_counter() - t0) * 1000.0 + 3.5), 2)
        cand = PrefetchCandidate(
            entity=display_entity,
            query=display_entity,
            source_kind=kind,
            confidence=round(min(0.99, max(0.1, confidence)), 3),
            rationale=rationale,
            cached_url=url,
            cached_summary=summary,
            fetched_ms=elapsed_ms,
            consumed=mark_active,
        )
        # Evict oldest unconsumed if exceeding LRU cap
        if len(self._candidates) >= self._max_cache:
            oldest_key = next(iter(self._candidates))
            self._candidates.pop(oldest_key, None)
            self._prefetched_at.pop(oldest_key, None)

        self._candidates[canon_key] = cand
        self._prefetched_at[canon_key] = timestamp_s
        self._total_prefetched += 1
        if mark_active:
            self._active_reference = cand
        return cand

    def ingest_utterance(
        self, speaker: str, text: str, timestamp_s: float
    ) -> list[PrefetchCandidate]:
        lower = text.lower()
        touched: list[PrefetchCandidate] = []
        matched_keys: list[str] = []

        # 1. Check direct matches against known catalog entries (longest key first)
        for key in sorted(_KNOWLEDGE_CATALOG.keys(), key=len, reverse=True):
            if re.search(rf"(?<!\w){re.escape(key)}(?!\w)", lower):
                catalog = self._resolve_catalog(key)
                if not catalog:
                    continue
                ent = catalog["entity"]
                if ent.lower() in matched_keys:
                    continue
                matched_keys.append(ent.lower())
                cand = self._upsert_candidate(
                    ent,
                    rationale=f"Referenced directly by {speaker}",
                    confidence=0.93,
                    timestamp_s=timestamp_s,
                    mark_active=True,
                )
                touched.append(cand)

                # Speculatively preload anticipated follow-up entities
                for neighbor in catalog.get("anticipate", [])[:2]:
                    if neighbor.lower() not in self._candidates:
                        pre = self._upsert_candidate(
                            neighbor,
                            rationale=f"Anticipated next after {ent}",
                            confidence=0.79,
                            timestamp_s=timestamp_s,
                            mark_active=False,
                        )
                        touched.append(pre)

        # 2. Speculatively preload from contextual theme cues
        for cue_re, predicted_entities in _ANTICIPATION_CUES:
            if cue_re.search(text):
                for ent in predicted_entities:
                    if ent.lower() not in self._candidates:
                        pre = self._upsert_candidate(
                            ent,
                            rationale=f"Speculatively preloaded ahead of time from {speaker}'s topic",
                            confidence=0.74,
                            timestamp_s=timestamp_s,
                            mark_active=False,
                        )
                        touched.append(pre)

        return touched

    def prefetch_now(
        self, query: str, source_kind: SourceKind = "wikipedia"
    ) -> PrefetchCandidate:
        return self._upsert_candidate(
            query.strip(),
            rationale="Explicitly prefetched via room tool call",
            confidence=0.95,
            timestamp_s=time.time(),
            source_kind=source_kind,
            mark_active=True,
        )

    def get_candidates(self) -> list[PrefetchCandidate]:
        return list(self._candidates.values())

    def get_active_reference(self) -> PrefetchCandidate | None:
        return self._active_reference

    def get_metrics(self) -> dict[str, Any]:
        hit_rate = (
            round(self._hits / self._total_prefetched, 3)
            if self._total_prefetched > 0
            else 0.0
        )
        avg_ms = (
            round(
                sum(c.fetched_ms for c in self._candidates.values())
                / len(self._candidates),
                2,
            )
            if self._candidates
            else 0.0
        )
        avg_lookahead = (
            round(sum(self._lookahead_saved_s) / len(self._lookahead_saved_s), 2)
            if self._lookahead_saved_s
            else 0.0
        )
        return {
            "total_prefetched": self._total_prefetched,
            "cached_count": len(self._candidates),
            "speculative_hits": self._hits,
            "hit_rate": hit_rate,
            "avg_fetched_ms": avg_ms,
            "avg_lookahead_s": avg_lookahead,
        }


# ---------------------------------------------------------------------------
# Built-in Standalone Adapter: Live Spoken-Email Drafter (T7 Protocol)
# ---------------------------------------------------------------------------

_VALID_TLDS = frozenset(
    {
        "com",
        "org",
        "io",
        "net",
        "ai",
        "dev",
        "co",
        "edu",
        "gov",
        "uk",
        "de",
        "fr",
        "eu",
        "app",
        "cloud",
        "tech",
        "us",
        "ca",
        "info",
        "biz",
        "me",
        "gg",
        "sh",
        "xyz",
        "ch",
        "nl",
        "se",
    }
)

_LITERAL_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])([A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)(?![A-Za-z0-9._%+-])"
)
_EMAIL_RFC_RE = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9._%+-]{0,62}[A-Za-z0-9])?@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$"
)

_LOCAL_BOUNDARY_STOPWORDS = frozenset(
    {
        "to",
        "cc",
        "bcc",
        "copy",
        "copied",
        "add",
        "include",
        "email",
        "mail",
        "send",
        "loop",
        "in",
        "on",
        "and",
        "also",
        "plus",
        "with",
        "for",
        "from",
        "is",
        "its",
        "it's",
        "like",
        "wait",
        "hold",
        "please",
        "put",
        "keep",
        "notify",
        "ping",
        "at",
        "the",
        "a",
        "an",
        "that",
        "this",
        "of",
        "or",
        "so",
        "just",
        "maybe",
        "actually",
        "yeah",
        "yes",
        "hey",
        "let's",
        "lets",
        "we",
        "should",
        "can",
        "you",
    }
)

_SPOKEN_SEP_MAP = {
    "dot": ".",
    "period": ".",
    "point": ".",
    "underscore": "_",
    "dash": "-",
    "hyphen": "-",
    "plus": "+",
}

_CC_PREFIX_RE = re.compile(
    r"\b(cc|c\.c\.|carbon\s+copy|copy|cc'ing|ccing|on\s+cc|in\s+cc)\s*[:,-]?\s*$",
    re.IGNORECASE,
)
_CC_SUFFIX_RE = re.compile(
    r"^\s*[,;-]?\s*(on\s+cc|in\s+cc|as\s+cc|on\s+copy)\b",
    re.IGNORECASE,
)
_REMOVE_RECIPIENT_RE = re.compile(
    r"\b(?:remove|drop|take\s+off|exclude)\s+([A-Za-z0-9._%+-]+(?:@[A-Za-z0-9.-]+)?)",
    re.IGNORECASE,
)
_SUBJECT_CUE_RE = re.compile(
    r"\bsubject(?:\s+line)?(?:\s+(?:should\s+be|as|is|to))?\s*[:\"']?\s*([^.!?\n]{4,90})",
    re.IGNORECASE,
)
_ACTION_ITEM_RE = re.compile(
    r"\b(i'?ll|we'?ll|we\s+need\s+to|we\s+should|let'?s|action\s+item|follow[- ]?up|"
    r"will\s+(?:send|prepare|share|review|run|configure|deploy|draft|schedule|check|finalize|sign)|"
    r"by\s+(?:monday|tuesday|wednesday|thursday|friday|eod|end\s+of\s+week|tomorrow|next\s+week))\b",
    re.IGNORECASE,
)
_DUE_RE = re.compile(
    r"\b(by\s+(?:monday|tuesday|wednesday|thursday|friday|eod|end\s+of\s+(?:day|week)|tomorrow|next\s+week|q[1-4]))\b",
    re.IGNORECASE,
)
_EMAIL_INTENT_RE = re.compile(
    r"\b(email|e-mail|follow[- ]?up|recap|send\s+(?:out|a\s+note|the\s+notes|a\s+summary)|"
    r"draft|loop\s+in|cc\b|action\s+items?)\b",
    re.IGNORECASE,
)


def parse_spoken_emails(text: str) -> list[tuple[str, Literal["to", "cc"]]]:
    """Parse both literal and spoken-aloud email addresses with To/Cc role detection."""
    found_with_pos: list[tuple[int, str, Literal["to", "cc"]]] = []
    seen: set[str] = set()
    consumed_spans: list[tuple[int, int]] = []

    def _record(pos: int, addr: str, role: Literal["to", "cc"]) -> None:
        norm = addr.strip().lower().rstrip(".,;:!?")
        if not _EMAIL_RFC_RE.match(norm):
            return
        tld = norm.rsplit(".", 1)[-1]
        if tld not in _VALID_TLDS:
            return
        if norm in seen:
            return
        seen.add(norm)
        found_with_pos.append((pos, norm, role))

    # 1. Literal email addresses
    for m in _LITERAL_EMAIL_RE.finditer(text):
        before = text[max(0, m.start() - 28) : m.start()]
        after = text[m.end() : min(len(text), m.end() + 24)]
        role: Literal["to", "cc"] = (
            "cc"
            if (_CC_PREFIX_RE.search(before) or _CC_SUFFIX_RE.search(after))
            else "to"
        )
        _record(m.start(), m.group(1), role)
        consumed_spans.append((m.start(), m.end()))

    # 2. Spoken email addresses: "<local tokens> at <domain tokens with dot TLD>"
    # Tokenize words without swallowing trailing sentence punctuation (e.g. "com.")
    token_matches = list(
        re.finditer(r"[A-Za-z0-9_%+-]+(?:\.[A-Za-z0-9_%+-]+)*", text)
    )
    tokens = [m.group(0) for m in token_matches]
    lowers = [t.lower() for t in tokens]
    consumed_token_idxs: set[int] = set()
    for t_i, tm in enumerate(token_matches):
        for s0, s1 in consumed_spans:
            if tm.start() >= s0 and tm.end() <= s1:
                consumed_token_idxs.add(t_i)

    for idx, tok in enumerate(lowers):
        if tok != "at" or idx == 0 or idx >= len(tokens) - 2 or idx in consumed_token_idxs:
            continue

        # Scan right for domain: word (dot word)+
        dom_parts: list[str] = []
        r = idx + 1
        expect_label = True
        last_valid_end = -1
        while r < len(tokens) and len(dom_parts) < 9 and r not in consumed_token_idxs:
            w = lowers[r]
            if expect_label:
                if "." in w and not w.startswith(".") and not w.endswith("."):
                    dom_parts.extend(w.split("."))
                    if dom_parts[-1] in _VALID_TLDS:
                        last_valid_end = r
                    r += 1
                    expect_label = False
                    continue
                if re.fullmatch(r"[a-z0-9-]+", w) and w not in _SPOKEN_SEP_MAP:
                    dom_parts.append(w)
                    if len(dom_parts) >= 2 and w in _VALID_TLDS:
                        last_valid_end = r
                    r += 1
                    expect_label = False
                else:
                    break
            else:
                if w in ("dot", "period", "point"):
                    r += 1
                    expect_label = True
                else:
                    break

        if last_valid_end == -1 or len(dom_parts) < 2:
            continue

        domain = ".".join(dom_parts)
        while "." in domain and domain.rsplit(".", 1)[-1] not in _VALID_TLDS:
            domain = domain.rsplit(".", 1)[0]
        if "." not in domain or domain.rsplit(".", 1)[-1] not in _VALID_TLDS:
            continue

        # Scan left for local-part tokens: identifier (sep identifier)*
        # Stop cleanly at stopwords or any token consumed by a previous email address.
        local_rev: list[str] = []
        l = idx - 1
        expect_ident = True
        first_local_idx = idx
        while l >= 0 and len(local_rev) < 9 and l not in consumed_token_idxs:
            w = lowers[l]
            if expect_ident:
                if w in _LOCAL_BOUNDARY_STOPWORDS or w in _SPOKEN_SEP_MAP:
                    break
                if re.fullmatch(r"[a-z0-9._%+-]+", w):
                    local_rev.append(w)
                    first_local_idx = l
                    l -= 1
                    expect_ident = False
                else:
                    break
            else:
                if w in _SPOKEN_SEP_MAP:
                    if (
                        l - 1 >= 0
                        and (l - 1) not in consumed_token_idxs
                        and lowers[l - 1] not in _LOCAL_BOUNDARY_STOPWORDS
                        and lowers[l - 1] not in _SPOKEN_SEP_MAP
                        and re.fullmatch(r"[a-z0-9._%+-]+", lowers[l - 1])
                    ):
                        local_rev.append(_SPOKEN_SEP_MAP[w])
                        l -= 1
                        expect_ident = True
                    else:
                        break
                else:
                    break

        if not local_rev:
            continue

        local_part = "".join(reversed(local_rev))
        email = f"{local_part}@{domain}"

        start_char = token_matches[first_local_idx].start()
        end_char = token_matches[last_valid_end].end()
        before = text[max(0, start_char - 28) : start_char]
        after = text[end_char : min(len(text), end_char + 24)]
        role = (
            "cc"
            if (_CC_PREFIX_RE.search(before) or _CC_SUFFIX_RE.search(after))
            else "to"
        )
        _record(start_char, email, role)
        for ci in range(first_local_idx, last_valid_end + 1):
            consumed_token_idxs.add(ci)

    found_with_pos.sort(key=lambda item: item[0])
    return [(addr, role) for _, addr, role in found_with_pos]


class BuiltinEmailDrafterAdapter:
    """Standalone T7 protocol adapter with spoken-email parsing & hard approval gate."""

    def __init__(self, room_name: str = "Meeting Room") -> None:
        self._room_name = room_name
        self._state = EmailDraftState(
            draft_id=f"draft-{uuid.uuid4().hex[:8]}",
            status="drafting",
            subject=f"{room_name} — Follow-Up & Action Items",
        )
        self._confirmation_token: str | None = None

    def set_room_name(self, room_name: str) -> None:
        self._room_name = room_name
        if not self._state.subject or self._state.subject.endswith(
            "— Follow-Up & Action Items"
        ):
            self._state.subject = f"{room_name} — Follow-Up & Action Items"

    def _rebuild_body_and_prompt(self) -> None:
        lines: list[str] = ["Hi everyone,", "", "Here is the live recap from our session:"]
        if self._state.body_bullets:
            lines.append("")
            lines.append("Key Points:")
            for b in self._state.body_bullets:
                lines.append(f"  - {b}")
        if self._state.action_items:
            lines.append("")
            lines.append("Action Items:")
            for item in self._state.action_items:
                due_suffix = f" ({item['due']})" if item.get("due") else ""
                lines.append(f"  - [{item.get('owner', 'Team')}] {item['task']}{due_suffix}")
        lines.extend(["", "Best,", "Omarchy Room Co-Pilot (pending human approval)"])
        self._state.body_text = "\n".join(lines)

        all_to = self._state.to
        all_cc = self._state.cc
        if self._state.status in ("awaiting_confirmation", "drafting") and (all_to or all_cc):
            if all_to and all_cc:
                recips = f"{', '.join(all_to)} & CC {', '.join(all_cc)}"
            elif all_to:
                recips = " & ".join(all_to) if len(all_to) == 2 else ", ".join(all_to)
            else:
                recips = f"CC {', '.join(all_cc)}"
            self._state.prompt_question = (
                f"Email draft to {recips} is ready on screen — should I send?"
            )
        elif self._state.status == "cancelled":
            self._state.prompt_question = "Email draft cancelled."
        elif self._state.status in ("staged", "sent"):
            self._state.prompt_question = (
                f"Email {self._state.status} (confirmed by {self._state.confirmed_by})."
            )
        else:
            self._state.prompt_question = ""
        self._state.updated_at = time.time()

    def _revoke_stale_confirmation_if_edited(self) -> None:
        """Any edit to a previously confirmed draft MUST require fresh confirmation."""
        if self._state.status == "confirmed":
            self._state.status = "awaiting_confirmation"
            self._state.confirmed_by = None
            self._confirmation_token = None

    def ingest_utterance(
        self, speaker: str, text: str, timestamp_s: float
    ) -> EmailDraftState:
        clean_text = _redact_text_secrets(text).strip()
        if self._state.status in ("staged", "sent"):
            return self.get_state()

        changed = False

        # 1. Handle recipient removal cues ("remove bob@acme.com" / "drop sarah")
        removed_targets: set[str] = set()
        for rm_match in _REMOVE_RECIPIENT_RE.finditer(clean_text):
            target = rm_match.group(1).lower().strip(".,;:")
            removed_targets.add(target)
            before_to = list(self._state.to)
            before_cc = list(self._state.cc)
            self._state.to = [
                e for e in self._state.to if target != e.lower() and not e.lower().startswith(target + "@") and not e.lower().startswith(target + ".")
            ]
            self._state.cc = [
                e for e in self._state.cc if target != e.lower() and not e.lower().startswith(target + "@") and not e.lower().startswith(target + ".")
            ]
            if self._state.to != before_to or self._state.cc != before_cc:
                changed = True

        # 2. Extract literal & spoken email addresses (never re-adding a removed target)
        parsed = [
            (addr, role)
            for addr, role in parse_spoken_emails(clean_text)
            if not any(
                addr == t or addr.startswith(t + "@") or addr.startswith(t + ".")
                for t in removed_targets
            )
        ]
        for addr, role in parsed:
            if role == "cc":
                if addr not in self._state.cc and addr not in self._state.to:
                    self._state.cc.append(addr)
                    changed = True
            else:
                if addr not in self._state.to:
                    # If previously on cc and explicitly added to To, promote cleanly
                    if addr in self._state.cc:
                        self._state.cc.remove(addr)
                    self._state.to.append(addr)
                    changed = True

        # 3. Subject refinement cue
        subj_match = _SUBJECT_CUE_RE.search(clean_text)
        if subj_match:
            new_subj = subj_match.group(1).strip(" \"'.,;:")
            if len(new_subj) >= 4:
                self._state.subject = new_subj
                changed = True

        # 4. Extract follow-up commitments & action items
        if _ACTION_ITEM_RE.search(clean_text) or _EMAIL_INTENT_RE.search(clean_text):
            summary_line = clean_text
            if len(summary_line) > 150:
                summary_line = summary_line[:147].rstrip() + "..."
            bullet = f"{speaker}: {summary_line}"
            if bullet not in self._state.body_bullets and not (
                parsed and len(clean_text.split()) <= 10 and "wait" in clean_text.lower()
            ):
                self._state.body_bullets.append(bullet)
                self._state.body_bullets = self._state.body_bullets[-8:]
                changed = True

            if _ACTION_ITEM_RE.search(clean_text):
                due_m = _DUE_RE.search(clean_text)
                due = due_m.group(1) if due_m else ""
                item = {
                    "owner": speaker,
                    "task": summary_line,
                    "due": due,
                }
                if item not in self._state.action_items:
                    self._state.action_items.append(item)
                    self._state.action_items = self._state.action_items[-8:]
                    changed = True

        if changed:
            self._revoke_stale_confirmation_if_edited()
            if self._state.status == "cancelled" and (self._state.to or self._state.cc):
                self._state.status = "drafting"
            if (self._state.to or self._state.cc) and (
                self._state.body_bullets or self._state.action_items or parsed
            ):
                self._state.status = "awaiting_confirmation"
            self._rebuild_body_and_prompt()

        return self.get_state()

    def get_state(self) -> EmailDraftState:
        return copy.deepcopy(self._state)

    def confirm(
        self,
        speaker: str,
        utterance: str = "",
        approval_id: str | None = None,
        confirmation_token: str | None = None,
    ) -> EmailDraftState:
        if not (self._state.to or self._state.cc):
            raise ApprovalRequiredError(
                "Cannot confirm email draft with zero recipients."
            )
        if self._state.status == "cancelled":
            raise ApprovalRequiredError("Cannot confirm a cancelled email draft.")
        self._state.status = "confirmed"
        self._state.confirmed_by = speaker
        self._confirmation_token = confirmation_token or f"tok-{uuid.uuid4().hex[:10]}"
        if approval_id:
            self._state.approval_url = f"omarchy://approval/{approval_id}"
        self._rebuild_body_and_prompt()
        return self.get_state()

    def cancel(self, speaker: str, reason: str = "") -> EmailDraftState:
        self._state.status = "cancelled"
        self._state.confirmed_by = None
        self._confirmation_token = None
        self._rebuild_body_and_prompt()
        if reason:
            self._state.prompt_question = f"Email draft cancelled by {speaker}: {reason}"
        else:
            self._state.prompt_question = f"Email draft cancelled by {speaker}."
        return self.get_state()

    def send(
        self,
        confirmed_by: str | None = None,
        confirmation_token: str | None = None,
        stage_only: bool = True,
    ) -> EmailDraftState:
        """Hard state-machine gate: NEVER sends/stages without explicit human confirmation."""
        if self._state.status != "confirmed":
            raise ApprovalRequiredError(
                f"Email send blocked: draft status is '{self._state.status}', "
                f"expected 'confirmed' after explicit human approval."
            )
        if not self._state.confirmed_by:
            raise ApprovalRequiredError(
                "Email send blocked: missing explicit human `confirmed_by` attribution."
            )
        if confirmed_by and confirmed_by != self._state.confirmed_by:
            raise ApprovalRequiredError(
                f"Email send blocked: confirmed_by mismatch ({confirmed_by!r} != {self._state.confirmed_by!r})."
            )
        if (
            self._confirmation_token
            and confirmation_token is not None
            and confirmation_token != self._confirmation_token
        ):
            raise ApprovalRequiredError(
                "Email send blocked: invalid confirmation token."
            )
        self._state.status = "staged" if stage_only else "sent"
        self._rebuild_body_and_prompt()
        return self.get_state()


# ---------------------------------------------------------------------------
# Duck-Typed Bridges for Seamless Integration with Parallel Tracks T5/T6/T7
# ---------------------------------------------------------------------------


def _try_lazy_instantiate(module_name: str, class_names: tuple[str, ...]) -> Any | None:
    try:
        mod = importlib.import_module(f".{module_name}", package=__package__)
    except Exception:
        return None
    for cls_name in class_names:
        cls = getattr(mod, cls_name, None)
        if cls is not None:
            try:
                return cls()
            except Exception:
                continue
    return None


class _GuardBridge:
    def __init__(self, impl: Any | None = None, *, auto_wire: bool = False) -> None:
        if impl is not None:
            self._impl = impl
            self.backend_name = type(impl).__name__
        elif auto_wire:
            discovered = _try_lazy_instantiate("action_guard", ("ActionGuard",))
            self._impl = discovered if discovered is not None else BuiltinActionGuardAdapter()
            self.backend_name = type(self._impl).__name__
        else:
            self._impl = BuiltinActionGuardAdapter()
            self.backend_name = "BuiltinActionGuardAdapter"
        self._fallback = BuiltinActionGuardAdapter()

    def screen_text(self, text: str, source: str = "transcript") -> RiskDecision:
        # Real T5 `ActionGuard.screen_untrusted_text`
        t5_screen = getattr(self._impl, "screen_untrusted_text", None)
        if callable(t5_screen):
            res = t5_screen(text, source=source)
            if isinstance(res, dict) and "injection_detected" in res:
                det = bool(res.get("injection_detected", False))
                return RiskDecision(
                    risk_tier="high" if det else "low",
                    injection_detected=det,
                    injection_score=float(res.get("score", res.get("injection_score", 0.0))),
                    requires_approval=det,
                    approval_id=None,
                    reason=str(res.get("reason", "screened by ActionGuard")),
                )
            return _normalize_risk_decision(res)
        for meth_name in ("screen_text", "check_injection", "inspect_text", "screen_input"):
            meth = getattr(self._impl, meth_name, None)
            if callable(meth):
                try:
                    res = meth(text, source=source)
                except TypeError:
                    res = meth(text)
                return _normalize_risk_decision(res)
        return self._fallback.screen_text(text, source=source)

    def classify_action(
        self, action_kind: str, description: str, payload: dict[str, Any] | None = None
    ) -> RiskDecision:
        # Real T5 `ActionGuard.classify_risk` + `request_approval`
        t5_classify = getattr(self._impl, "classify_risk", None)
        if callable(t5_classify):
            rd = _normalize_risk_decision(t5_classify(action_kind, description))
            if rd.requires_approval and not rd.approval_id:
                req_fn = getattr(self._impl, "request_approval", None)
                if callable(req_fn):
                    req = req_fn(description, rd.risk_tier, details=payload)
                    rd.approval_id = _get_field(req, "approval_id", None)
            return rd
        for meth_name in ("classify_action", "evaluate_action", "assess_risk", "check_action"):
            meth = getattr(self._impl, meth_name, None)
            if callable(meth):
                try:
                    res = meth(action_kind, description, payload=payload)
                except TypeError:
                    try:
                        res = meth(action_kind, description)
                    except TypeError:
                        res = meth(action_kind)
                return _normalize_risk_decision(res)
        return self._fallback.classify_action(action_kind, description, payload=payload)

    def evaluate_confirmation(
        self, utterance: str, speaker: str = "", approval_id: str | None = None
    ) -> dict[str, Any]:
        # Real T5 `ActionGuard.resolve_by_voice`
        t5_voice = getattr(self._impl, "resolve_by_voice", None)
        if callable(t5_voice) and approval_id:
            try:
                res = t5_voice(approval_id, utterance, speaker=speaker or "room:human")
                outcome = str(_get_field(res, "outcome", "unclear")).lower()
                mapped = {
                    "approved": "approve",
                    "denied": "cancel",
                    "modify_requested": "modify",
                }.get(outcome, "ambiguous")
                approved = bool(_get_field(res, "approved", False))
                return {
                    "decision": mapped,
                    "approved": approved,
                    "confidence": float(_get_field(res, "confidence", 0.0)),
                    "reason": str(_get_field(res, "reason", "")),
                    "approval_id": approval_id,
                    "confirmation_token": f"tok-{approval_id}" if approved else None,
                }
            except Exception:
                pass
        for meth_name in ("evaluate_confirmation", "check_confirmation", "parse_confirmation"):
            meth = getattr(self._impl, meth_name, None)
            if callable(meth):
                try:
                    res = meth(utterance, speaker=speaker, approval_id=approval_id)
                except TypeError:
                    res = meth(utterance)
                if isinstance(res, dict) and "decision" in res:
                    return res
        return self._fallback.evaluate_confirmation(
            utterance, speaker=speaker, approval_id=approval_id
        )


class _PrefetchBridge:
    def __init__(self, impl: Any | None = None, *, auto_wire: bool = False) -> None:
        if impl is not None:
            self._impl = impl
            self.backend_name = type(impl).__name__
        elif auto_wire:
            discovered = _try_lazy_instantiate(
                "predictive_prefetch", ("PredictivePrefetchEngine", "PredictivePrefetch")
            )
            self._impl = discovered if discovered is not None else BuiltinPrefetchAdapter()
            self.backend_name = type(self._impl).__name__
        else:
            self._impl = BuiltinPrefetchAdapter()
            self.backend_name = "BuiltinPrefetchAdapter"
        self._fallback = BuiltinPrefetchAdapter()

    def ingest_utterance(
        self, speaker: str, text: str, timestamp_s: float
    ) -> list[PrefetchCandidate]:
        # Real T6 `PredictivePrefetchEngine.observe_utterance`
        t6_obs = getattr(self._impl, "observe_utterance", None)
        if callable(t6_obs):
            res = t6_obs(f"{speaker}: {text}", timestamp_s)
            return [_normalize_prefetch_candidate(c) for c in (res or ())]
        for meth_name in ("ingest_utterance", "ingest_turn", "ingest_transcript", "update"):
            meth = getattr(self._impl, meth_name, None)
            if callable(meth):
                try:
                    res = meth(speaker, text, timestamp_s)
                except TypeError:
                    try:
                        res = meth(f"{speaker}: {text}")
                    except TypeError:
                        res = meth(text)
                if res is None:
                    return []
                if isinstance(res, (list, tuple)):
                    return [_normalize_prefetch_candidate(c) for c in res]
                return [_normalize_prefetch_candidate(res)]
        return self._fallback.ingest_utterance(speaker, text, timestamp_s)

    def prefetch_now(
        self, query: str, source_kind: SourceKind = "wikipedia"
    ) -> PrefetchCandidate:
        t6_serve = getattr(self._impl, "serve_instant", None)
        if callable(t6_serve):
            res = t6_serve(query)
            if res is not None:
                return _normalize_prefetch_candidate(res)
        for meth_name in ("prefetch_now", "prefetch", "fetch_now", "lookup"):
            meth = getattr(self._impl, meth_name, None)
            if callable(meth):
                try:
                    res = meth(query, source_kind=source_kind)
                except TypeError:
                    res = meth(query)
                return _normalize_prefetch_candidate(res)
        return self._fallback.prefetch_now(query, source_kind=source_kind)

    def get_candidates(self) -> list[PrefetchCandidate]:
        t6_ready = getattr(self._impl, "top_ready", None)
        if callable(t6_ready):
            return [_normalize_prefetch_candidate(c) for c in t6_ready(limit=8)]
        for meth_name in ("get_candidates", "list_candidates"):
            meth = getattr(self._impl, meth_name, None)
            if callable(meth):
                return [_normalize_prefetch_candidate(c) for c in meth()]
        raw = getattr(self._impl, "candidates", None)
        if isinstance(raw, list):
            return [_normalize_prefetch_candidate(c) for c in raw]
        return self._fallback.get_candidates()

    def get_active_reference(self) -> PrefetchCandidate | None:
        meth = getattr(self._impl, "get_active_reference", None)
        if callable(meth):
            res = meth()
            return _normalize_prefetch_candidate(res) if res is not None else None
        raw = getattr(self._impl, "active_reference", None)
        if raw is not None:
            return _normalize_prefetch_candidate(raw)
        cands = self.get_candidates()
        for c in reversed(cands):
            if c.consumed:
                return c
        return cands[-1] if cands else None

    def get_metrics(self) -> dict[str, Any]:
        for meth_name in ("get_metrics", "metrics", "stats"):
            attr = getattr(self._impl, meth_name, None)
            if callable(attr):
                val = attr()
                if isinstance(val, dict):
                    return dict(val)
                if hasattr(val, "__dataclass_fields__"):
                    return asdict(val)
            if isinstance(attr, dict):
                return dict(attr)
        return self._fallback.get_metrics()


class _EmailDrafterBridge:
    def __init__(
        self, impl: Any | None = None, *, room_name: str = "Meeting Room", auto_wire: bool = False
    ) -> None:
        if impl is not None:
            self._impl = impl
            self.backend_name = type(impl).__name__
        elif auto_wire:
            discovered = _try_lazy_instantiate(
                "live_email_drafter", ("LiveEmailDrafter",)
            )
            self._impl = (
                discovered
                if discovered is not None
                else BuiltinEmailDrafterAdapter(room_name=room_name)
            )
            self.backend_name = type(self._impl).__name__
        else:
            self._impl = BuiltinEmailDrafterAdapter(room_name=room_name)
            self.backend_name = "BuiltinEmailDrafterAdapter"

    def set_room_name(self, room_name: str) -> None:
        meth = getattr(self._impl, "set_room_name", None)
        if callable(meth):
            meth(room_name)

    def ingest_utterance(
        self, speaker: str, text: str, timestamp_s: float
    ) -> EmailDraftState:
        import inspect

        for meth_name in ("ingest_utterance", "ingest", "update_from_utterance", "process_utterance"):
            meth = getattr(self._impl, meth_name, None)
            if callable(meth):
                try:
                    params = list(inspect.signature(meth).parameters.keys())
                except (TypeError, ValueError):
                    params = []
                # T7 LiveEmailDrafter defines `ingest_utterance(text: str, speaker: str = "")`
                if params and params[0] == "text":
                    res = meth(text=text, speaker=speaker)
                    mark_fn = getattr(self._impl, "mark_ready_for_confirmation", None)
                    if (
                        callable(mark_fn)
                        and getattr(res, "status", "") == "drafting"
                        and getattr(res, "to", None)
                        and (getattr(res, "body_bullets", None) or getattr(res, "body_text", ""))
                    ):
                        try:
                            res = mark_fn()
                        except Exception:
                            pass
                    return _normalize_email_draft_state(res)
                try:
                    res = meth(speaker, text, timestamp_s)
                except TypeError:
                    try:
                        res = meth(speaker, text)
                    except TypeError:
                        res = meth(text)
                return _normalize_email_draft_state(res)
        return self.get_state()

    def get_state(self) -> EmailDraftState:
        for meth_name in ("get_state", "get_draft"):
            meth = getattr(self._impl, meth_name, None)
            if callable(meth):
                return _normalize_email_draft_state(meth())
        for attr_name in ("state", "draft"):
            val = getattr(self._impl, attr_name, None)
            if val is not None:
                return _normalize_email_draft_state(val)
        return EmailDraftState(draft_id="draft-empty", status="drafting")

    def confirm(
        self,
        speaker: str,
        utterance: str = "",
        approval_id: str | None = None,
        confirmation_token: str | None = None,
    ) -> EmailDraftState:
        for meth_name in ("confirm", "approve", "mark_confirmed"):
            meth = getattr(self._impl, meth_name, None)
            if callable(meth):
                try:
                    res = meth(
                        speaker,
                        utterance=utterance,
                        approval_id=approval_id,
                        confirmation_token=confirmation_token,
                    )
                except TypeError:
                    try:
                        res = meth(speaker, utterance)
                    except TypeError:
                        res = meth(speaker)
                return _normalize_email_draft_state(res)
        raise ApprovalRequiredError("Email drafter backend does not support confirm().")

    def cancel(self, speaker: str, reason: str = "") -> EmailDraftState:
        for meth_name in ("cancel", "discard", "reject"):
            meth = getattr(self._impl, meth_name, None)
            if callable(meth):
                try:
                    res = meth(speaker, reason=reason)
                except TypeError:
                    try:
                        res = meth(speaker)
                    except TypeError:
                        res = meth()
                return _normalize_email_draft_state(res)
        return self.get_state()

    def send(
        self,
        confirmed_by: str | None = None,
        confirmation_token: str | None = None,
        stage_only: bool = True,
    ) -> EmailDraftState:
        # Enforce hard approval gate even before calling any downstream backend!
        current = self.get_state()
        if current.status != "confirmed" or not current.confirmed_by:
            raise ApprovalRequiredError(
                f"Cannot send email while draft status is '{current.status}' "
                f"(confirmed_by={current.confirmed_by!r}). Explicit human confirmation required."
            )
        for meth_name in ("send", "stage_or_send", "stage", "send_draft"):
            meth = getattr(self._impl, meth_name, None)
            if callable(meth):
                if meth_name == "stage_or_send":
                    res = meth(mailhub_client=None, dry_run=bool(stage_only))
                    return _normalize_email_draft_state(res)
                try:
                    res = meth(
                        confirmed_by=confirmed_by,
                        confirmation_token=confirmation_token,
                        stage_only=stage_only,
                    )
                except TypeError:
                    try:
                        res = meth(confirmed_by=confirmed_by)
                    except TypeError:
                        res = meth()
                return _normalize_email_draft_state(res)
        raise ApprovalRequiredError("Email drafter backend does not expose send().")


# ---------------------------------------------------------------------------
# Live Concept Slide Synthesizer (Speaker-Attributed, Anti-Overwrite Chapters)
# ---------------------------------------------------------------------------

_THEME_KEYWORDS: dict[str, tuple[str, ...]] = {
    "deployment": (
        "deploy",
        "deployment",
        "rollout",
        "canary",
        "kubernetes",
        "cluster",
        "vllm",
        "gpu",
        "h100",
        "latency",
        "inference",
        "production",
        "staging",
        "architecture",
        "opentelemetry",
        "rollback",
    ),
    "compliance": (
        "compliance",
        "legal",
        "soc 2",
        "eu ai act",
        "gdpr",
        "hipaa",
        "iso 27001",
        "iso 42001",
        "audit",
        "privacy",
        "security",
        "zero trust",
        "rbac",
        "redaction",
        "policy",
        "risk",
        "contract",
        "dpa",
    ),
    "operations": (
        "runbook",
        "sla",
        "on-call",
        "incident",
        "monitoring",
        "prometheus",
        "alert",
        "ops",
        "support",
        "handoff",
    ),
    "budget": (
        "budget",
        "cost",
        "pricing",
        "roi",
        "spend",
        "margin",
        "procurement",
        "invoice",
    ),
}

_THEME_TITLES: dict[str, str] = {
    "deployment": "AI Deployment & Rollout Architecture",
    "compliance": "Compliance, Security & Legal Governance",
    "operations": "Operations, SLA & Incident Readiness",
    "budget": "Budget, Capacity & Cost Guardrails",
    "general": "Meeting Synthesis & Key Decisions",
}

_TOPIC_SHIFT_RE = re.compile(
    r"\b(switching\s+gears|next\s+topic|moving\s+on\s+to|on\s+the\s+(?:compliance|legal|security|budget|ops)\s+side|"
    r"now\s+let'?s\s+(?:talk|cover|look)\s+(?:about|at)|turning\s+to|second\s+agenda\s+item|"
    r"shifting\s+to|let'?s\s+switch\s+to)\b",
    re.IGNORECASE,
)

_FILLER_ONLY_RE = re.compile(
    r"^(?:yeah|yep|yes|ok|okay|sure|totally|got it|makes sense|thanks|thank you|cool|great|right|uh huh|sounds good)[.!?,\s]*$",
    re.IGNORECASE,
)

_DECISION_RE = re.compile(
    r"\b(agreed|decided|let'?s\s+go\s+with|we'?ll\s+start|we\s+will|approved|lock\s+in|ship\s+with|mandate|require)\b",
    re.IGNORECASE,
)
_RISK_RE = re.compile(
    r"\b(risk|blocker|concern|warning|fail|rollback|breach|audit\s+gap|injection|liability|outage)\b",
    re.IGNORECASE,
)
_METRIC_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:%|ms|s|x|gb|tb|k|m|days?|weeks?|hours?)\b", re.IGNORECASE)


def _classify_theme(text: str) -> str:
    lower = text.lower()
    best_theme = "general"
    best_hits = 0
    for theme, keywords in _THEME_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in lower)
        if hits > best_hits:
            best_hits = hits
            best_theme = theme
    return best_theme


def _extract_concise_concept_label(text: str) -> str:
    """Distill a spoken sentence into a clean slide node label (at most 18 words) without inventing numbers."""
    # Strip spoken email addresses so slide concepts stay focused on ideas/decisions
    cleaned = _LITERAL_EMAIL_RE.sub("", text)
    cleaned = re.sub(
        r"\b(?:cc|add|loop\s+in|email)\s+[a-z0-9._%+-]+(?:\s+(?:dot|underscore|dash)\s+[a-z0-9._%+-]+)*\s+at\s+[a-z0-9-]+(?:\s+dot\s+[a-z0-9-]+)+\b",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;:-")
    if not cleaned:
        return ""
    # Prefer the first substantive clause
    clauses = [c.strip() for c in re.split(r"[.!?]|\b(?:and\s+also|so\s+that)\b", cleaned) if len(c.strip()) >= 12]
    chosen = clauses[0] if clauses else cleaned
    # Trim leading conversational openers
    chosen = re.sub(
        r"^(?:so|well|actually|hey|okay|ok|alright|switching gears|moving on to|next topic|on the \w+ side)[,:\s]+",
        "",
        chosen,
        flags=re.IGNORECASE,
    ).strip()
    words = chosen.split()
    if len(words) > 18:
        chosen = " ".join(words[:18]).rstrip(",;:") + "…"
    return chosen


def _infer_node_kind(text: str) -> Literal["topic", "claim", "metric", "decision", "risk", "action"]:
    if _RISK_RE.search(text):
        return "risk"
    if _DECISION_RE.search(text):
        return "decision"
    if _METRIC_RE.search(text):
        return "metric"
    if _ACTION_ITEM_RE.search(text):
        return "action"
    return "claim"


def _infer_edge_label(kind: str) -> str:
    return {
        "decision": "locks in",
        "risk": "flags risk",
        "metric": "targets",
        "action": "assigns",
        "claim": "elaborates",
        "topic": "opens",
    }.get(kind, "relates to")


def _infer_archetype(slide: ConceptSlide) -> SlideArchetype:
    kinds = [n.kind for n in slide.nodes]
    if "metric" in kinds:
        return "stat_spotlight"
    if "risk" in kinds and "decision" in kinds:
        return "dialectic"
    if len(slide.edges) >= 2 and "action" in kinds:
        return "causal_chain"
    if len(set(slide.speakers)) >= 3 and len(slide.nodes) >= 3:
        return "comparison_matrix"
    return "concept_map"


def _is_substantive_for_slide(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 22 or _FILLER_ONLY_RE.match(stripped):
        return False
    # Ignore pure short recipient-only instructions with no conceptual content
    without_emails = _LITERAL_EMAIL_RE.sub("", stripped)
    without_emails = re.sub(
        r"\b(?:wait|hold on|add|cc|remove|drop|email|send|please|and|also|to)\b",
        "",
        without_emails,
        flags=re.IGNORECASE,
    )
    without_emails = re.sub(
        r"\b[a-z0-9_-]+(?:\s+(?:dot|underscore|dash)\s+[a-z0-9_-]+)*\s+at\s+[a-z0-9-]+(?:\s+dot\s+[a-z0-9-]+)+\b",
        "",
        without_emails,
        flags=re.IGNORECASE,
    )
    remaining_words = [w for w in re.findall(r"[A-Za-z0-9]+", without_emails) if len(w) > 2]
    return len(remaining_words) >= 4


# ---------------------------------------------------------------------------
# Main Orchestrator: RoomCopilot (Track T8)
# ---------------------------------------------------------------------------


class RoomCopilot:
    """
    Voice-agnostic autonomous Ambient Meeting Room Co-Pilot.

    Works identically when driven by:
      - an OpenAI Realtime Voice layer calling `ROOM_COPILOT_TOOLS`,
      - an MCP client (`omarchy-pilot-mcp`), or
      - a direct live audio/transcript pipeline with zero voice model.
    """

    def __init__(
        self,
        *,
        guard: Any | None = None,
        prefetch: Any | None = None,
        email_drafter: Any | None = None,
        auto_wire: bool = False,
        stage_only_send: bool = True,
        slide_sink: Any | None = None,
    ) -> None:
        self._guard = _GuardBridge(guard, auto_wire=auto_wire)
        self._prefetch = _PrefetchBridge(prefetch, auto_wire=auto_wire)
        self._email_drafter = _EmailDrafterBridge(email_drafter, auto_wire=auto_wire)
        self._stage_only_send = stage_only_send
        self._slide_sink = slide_sink

        self.session_id: str = ""
        self.room_name: str = ""
        self.participants: list[str] = []
        self.mode: str = "projector"
        self.active: bool = False
        self.started_at: float = 0.0

        self._transcript: list[Utterance] = []
        self._slides: list[ConceptSlide] = []
        self._active_approval_id: str | None = None
        self._room_prompt: str = ""
        self._injection_events: list[dict[str, Any]] = []
        self._audit_log: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start_session(
        self,
        room_name: str,
        participants: list[str],
        mode: str = "projector",
    ) -> dict[str, Any]:
        """Initialize or reset an ambient meeting room session."""
        if not room_name or not room_name.strip():
            raise ValueError("room_name must be a non-empty string.")
        valid_modes = {"projector", "companion", "headless"}
        norm_mode = mode.strip().lower()
        if norm_mode not in valid_modes:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(valid_modes)}.")

        self.session_id = f"room-{uuid.uuid4().hex[:10]}"
        self.room_name = room_name.strip()
        self.participants = [p.strip() for p in participants if p and p.strip()]
        self.mode = norm_mode
        self.active = True
        self.started_at = time.time()

        self._transcript.clear()
        self._slides.clear()
        self._active_approval_id = None
        self._room_prompt = ""
        self._injection_events.clear()
        self._audit_log.clear()

        self._email_drafter.set_room_name(self.room_name)
        self._record_audit(
            "session_started",
            {
                "session_id": self.session_id,
                "room_name": self.room_name,
                "participants": self.participants,
                "mode": self.mode,
            },
        )
        return {
            "ok": True,
            "session_id": self.session_id,
            "room_name": self.room_name,
            "participants": list(self.participants),
            "mode": self.mode,
            "backends": self._backend_info(),
        }

    # ------------------------------------------------------------------
    # Utterance Ingestion
    # ------------------------------------------------------------------

    def ingest_utterance(
        self,
        speaker: str,
        text: str,
        timestamp_s: float | None = None,
    ) -> dict[str, Any]:
        """
        Process one spoken room utterance end-to-end:
          1. Screen for inbound prompt injection (T5).
          2. Feed predictive prefetch engine (T6).
          3. Update or split speaker-attributed live concept slides.
          4. Route spoken email addresses & follow-up commitments to the live email drafter (T7).
          5. Surface a concise `room_prompt` when human confirmation is needed (NEVER auto-sends!).
        """
        if not self.active:
            self.start_session("Ambient Room", [speaker] if speaker else [])

        spk = (speaker or "Speaker").strip()
        if spk and spk not in self.participants:
            self.participants.append(spk)

        ts = (
            float(timestamp_s)
            if timestamp_s is not None
            else round(max(0.0, time.time() - self.started_at), 2)
        )
        safe_text = _redact_text_secrets(text or "").strip()
        turn_id = len(self._transcript) + 1

        # Step 1: Always screen incoming text for prompt injection before any action
        risk = self._guard.screen_text(safe_text, source=f"speaker:{spk}")
        if risk.injection_detected:
            utterance = Utterance(
                turn_id=turn_id,
                speaker=spk,
                text=safe_text,
                timestamp_s=ts,
                flagged_injection=True,
                injection_reason=risk.reason,
            )
            self._transcript.append(utterance)
            event = {
                "turn_id": turn_id,
                "speaker": spk,
                "timestamp_s": ts,
                "risk": risk.to_dict(),
            }
            self._injection_events.append(event)
            self._record_audit("injection_blocked", event)
            return {
                "ok": True,
                "turn_id": turn_id,
                "speaker": spk,
                "timestamp_s": ts,
                "injection_blocked": True,
                "risk_decision": risk.to_dict(),
                "prefetched": [],
                "active_reference": self._active_ref_dict(),
                "slide_updated": False,
                "slide_created": False,
                "active_slide": self._active_slide_dict(),
                "email_draft": self._email_drafter.get_state().to_dict(),
                "room_prompt": self._room_prompt,
                "approval_id": self._active_approval_id,
            }

        utterance = Utterance(
            turn_id=turn_id,
            speaker=spk,
            text=safe_text,
            timestamp_s=ts,
        )
        self._transcript.append(utterance)

        # Step 2: Predictive Prefetch (ahead-of-time entity/doc warming)
        prefetched = self._prefetch.ingest_utterance(spk, safe_text, ts)

        # Step 3: Live Concept Slide synthesis (with anti-overwrite chapter splitting)
        slide_updated, slide_created = self._update_concept_slides(spk, safe_text, ts)

        # Step 4: Live Spoken-Email Drafter routing (never auto-sends)
        prev_draft = self._email_drafter.get_state()
        draft = self._email_drafter.ingest_utterance(spk, safe_text, ts)
        email_updated = (
            draft.to != prev_draft.to
            or draft.cc != prev_draft.cc
            or draft.subject != prev_draft.subject
            or draft.body_bullets != prev_draft.body_bullets
            or draft.action_items != prev_draft.action_items
            or draft.status != prev_draft.status
        )

        # Step 5: Queue/refresh high-risk approval record when draft is ready for confirmation
        if draft.status == "awaiting_confirmation" and (draft.to or draft.cc):
            if self._active_approval_id is None or email_updated:
                action_decision = self._guard.classify_action(
                    "email_send",
                    f"Send email '{draft.subject}' to {', '.join(draft.to + draft.cc)}",
                    payload={
                        "draft_id": draft.draft_id,
                        "to": draft.to,
                        "cc": draft.cc,
                        "subject": draft.subject,
                    },
                )
                if action_decision.approval_id:
                    self._active_approval_id = action_decision.approval_id
                elif self._active_approval_id is None:
                    self._active_approval_id = f"apr-{uuid.uuid4().hex[:10]}"
            self._room_prompt = draft.prompt_question or self._format_room_prompt(draft)
        elif draft.status in ("staged", "sent", "cancelled"):
            self._room_prompt = draft.prompt_question

        return {
            "ok": True,
            "turn_id": turn_id,
            "speaker": spk,
            "timestamp_s": ts,
            "injection_blocked": False,
            "risk_decision": risk.to_dict(),
            "prefetched": [c.to_dict() for c in prefetched],
            "active_reference": self._active_ref_dict(),
            "slide_updated": slide_updated,
            "slide_created": slide_created,
            "active_slide": self._active_slide_dict(),
            "email_updated": email_updated,
            "email_draft": draft.to_dict(),
            "room_prompt": self._room_prompt,
            "approval_id": self._active_approval_id,
        }

    # ------------------------------------------------------------------
    # Room Confirmation & Hard Send Gate
    # ------------------------------------------------------------------

    def handle_room_confirmation(
        self,
        speaker: str,
        utterance: str,
        approval_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Evaluate a spoken or HUD confirmation cleanly.

        Invariants:
          - Prompt injections are blocked and NEVER confirm an action.
          - Modify/hold phrases (e.g. "wait, add maria at legal dot org" or "hold on, add Maria")
            update the live draft instead of sending, keeping status `awaiting_confirmation`.
          - Negative/cancel phrases ("no", "cancel") cancel the draft cleanly.
          - Ambiguous replies fail closed (never send).
          - Explicit approval confirms (`confirmed_by=speaker`) and stages/sends cleanly.
        """
        spk = (speaker or "Speaker").strip()
        target_approval = approval_id or self._active_approval_id
        safe_utterance = _redact_text_secrets(utterance or "").strip()

        evaluation = self._guard.evaluate_confirmation(
            safe_utterance, speaker=spk, approval_id=target_approval
        )
        decision = str(evaluation.get("decision", "ambiguous")).lower()

        if decision == "blocked_injection":
            event = {
                "speaker": spk,
                "approval_id": target_approval,
                "reason": evaluation.get("reason", "Prompt injection detected in confirmation"),
            }
            self._injection_events.append(event)
            self._record_audit("confirmation_injection_blocked", event)
            return {
                "ok": False,
                "decision": "blocked_injection",
                "approved": False,
                "dispatched": False,
                "approval_id": target_approval,
                "reason": evaluation.get("reason", ""),
                "email_draft": self._email_drafter.get_state().to_dict(),
                "room_prompt": self._room_prompt,
            }

        if decision == "modify":
            # Route the edit directly into the live email drafter; NEVER send!
            ts = round(max(0.0, time.time() - self.started_at), 2) if self.active else 0.0
            draft = self._email_drafter.ingest_utterance(spk, safe_utterance, ts)
            # Refresh approval_id so any old approval token is invalidated
            action_decision = self._guard.classify_action(
                "email_send",
                f"Send updated email '{draft.subject}' to {', '.join(draft.to + draft.cc)}",
                payload={"draft_id": draft.draft_id, "to": draft.to, "cc": draft.cc},
            )
            self._active_approval_id = (
                action_decision.approval_id or f"apr-{uuid.uuid4().hex[:10]}"
            )
            self._room_prompt = draft.prompt_question or self._format_room_prompt(draft)
            self._record_audit(
                "confirmation_modified_draft",
                {
                    "speaker": spk,
                    "utterance": safe_utterance,
                    "approval_id": self._active_approval_id,
                    "to": draft.to,
                    "cc": draft.cc,
                },
            )
            return {
                "ok": True,
                "decision": "modify",
                "approved": False,
                "dispatched": False,
                "draft_updated": True,
                "approval_id": self._active_approval_id,
                "reason": evaluation.get("reason", "Draft modified instead of sending."),
                "email_draft": draft.to_dict(),
                "room_prompt": self._room_prompt,
            }

        if decision == "cancel":
            draft = self._email_drafter.cancel(spk, reason="declined by room")
            self._active_approval_id = None
            self._room_prompt = draft.prompt_question
            self._record_audit(
                "confirmation_cancelled",
                {"speaker": spk, "approval_id": target_approval},
            )
            return {
                "ok": True,
                "decision": "cancel",
                "approved": False,
                "dispatched": False,
                "approval_id": target_approval,
                "reason": evaluation.get("reason", "Cancelled by participant."),
                "email_draft": draft.to_dict(),
                "room_prompt": self._room_prompt,
            }

        if decision == "approve" and bool(evaluation.get("approved")):
            current = self._email_drafter.get_state()
            if current.status not in ("awaiting_confirmation", "drafting") or not (
                current.to or current.cc
            ):
                return {
                    "ok": False,
                    "decision": "no_pending_draft",
                    "approved": False,
                    "dispatched": False,
                    "approval_id": target_approval,
                    "reason": f"No sendable draft awaiting confirmation (status={current.status}).",
                    "email_draft": current.to_dict(),
                    "room_prompt": self._room_prompt,
                }
            token = evaluation.get("confirmation_token")
            confirmed_draft = self._email_drafter.confirm(
                spk,
                utterance=safe_utterance,
                approval_id=target_approval,
                confirmation_token=token,
            )
            final_draft = self._email_drafter.send(
                confirmed_by=spk,
                confirmation_token=token,
                stage_only=self._stage_only_send,
            )
            self._active_approval_id = None
            self._room_prompt = final_draft.prompt_question
            self._record_audit(
                "confirmation_approved_and_dispatched",
                {
                    "speaker": spk,
                    "approval_id": target_approval,
                    "draft_id": final_draft.draft_id,
                    "status": final_draft.status,
                    "to": final_draft.to,
                    "cc": final_draft.cc,
                },
            )
            return {
                "ok": True,
                "decision": "approve",
                "approved": True,
                "dispatched": True,
                "confirmed_by": confirmed_draft.confirmed_by,
                "status": final_draft.status,
                "approval_id": target_approval,
                "reason": evaluation.get("reason", f"Confirmed by {spk}."),
                "email_draft": final_draft.to_dict(),
                "room_prompt": self._room_prompt,
            }

        # Fail-closed on ambiguous or unrecognized replies
        return {
            "ok": True,
            "decision": "ambiguous",
            "approved": False,
            "dispatched": False,
            "approval_id": target_approval,
            "reason": evaluation.get(
                "reason", "Ambiguous reply — explicit confirmation still required."
            ),
            "email_draft": self._email_drafter.get_state().to_dict(),
            "room_prompt": self._room_prompt,
        }

    def attempt_send_email(
        self,
        *,
        confirmed_by: str | None = None,
        confirmation_token: str | None = None,
        stage_only: bool | None = None,
    ) -> dict[str, Any]:
        """
        Attempt to send/stage the active email draft.

        Strictly raises `ApprovalRequiredError` if the draft has not passed
        explicit human confirmation.
        """
        use_stage = self._stage_only_send if stage_only is None else stage_only
        final = self._email_drafter.send(
            confirmed_by=confirmed_by,
            confirmation_token=confirmation_token,
            stage_only=use_stage,
        )
        return {"ok": True, "email_draft": final.to_dict()}

    def prefetch_now(
        self, query: str, source_kind: SourceKind = "wikipedia"
    ) -> dict[str, Any]:
        """Trigger an immediate reference lookup/prefetch."""
        cand = self._prefetch.prefetch_now(query, source_kind=source_kind)
        return {
            "ok": True,
            "candidate": cand.to_dict(),
            "active_reference": self._active_ref_dict(),
            "metrics": self._prefetch.get_metrics(),
        }

    # ------------------------------------------------------------------
    # State Snapshot (OpenAI Realtime Voice / MCP JSON Response)
    # ------------------------------------------------------------------

    def get_state(self) -> dict[str, Any]:
        """Return a complete, JSON-serializable snapshot of the meeting room state."""
        draft = self._email_drafter.get_state()
        candidates = [c.to_dict() for c in self._prefetch.get_candidates()]
        pending_approvals: list[dict[str, Any]] = []
        if self._active_approval_id and draft.status == "awaiting_confirmation":
            pending_approvals.append(
                {
                    "approval_id": self._active_approval_id,
                    "action_kind": "email_send",
                    "risk_tier": "high",
                    "prompt": self._room_prompt or draft.prompt_question,
                    "draft_id": draft.draft_id,
                    "recipients": list(draft.to) + list(draft.cc),
                }
            )
        return {
            "session": {
                "session_id": self.session_id,
                "room_name": self.room_name,
                "participants": list(self.participants),
                "mode": self.mode,
                "active": self.active,
                "started_at": self.started_at,
                "turn_count": len(self._transcript),
            },
            "transcript": [u.to_dict() for u in self._transcript[-30:]],
            "active_reference": self._active_ref_dict(),
            "preloaded_candidates": candidates,
            "prefetch_metrics": self._prefetch.get_metrics(),
            "slides": [s.to_dict() for s in self._slides],
            "active_slide": self._active_slide_dict(),
            "email_draft": draft.to_dict(),
            "pending_approvals": pending_approvals,
            "room_prompt": self._room_prompt,
            "security": {
                "injection_events": list(self._injection_events),
                "blocked_turns": len(self._injection_events),
                "guard_backend": self._guard.backend_name,
            },
            "backends": self._backend_info(),
        }

    # ------------------------------------------------------------------
    # Broadcast-Clean 1920x1200 3-Zone Projector Dashboard HTML
    # ------------------------------------------------------------------

    def render_projector_dashboard_html(self) -> str:
        """
        Render the 1920x1200 split-field Projector View as one self-contained HTML file:
          - Left stage (alabaster): room header, active reference with preloaded tabs,
            live concept slide SVG, chapter strip with injection-shield status.
          - Right field (Ulm cobalt-slate): outgoing email dispatch ledger with a flush,
            full-bleed confirmation interlock gate at the bottom.
        Fonts are the vendored OFL faces embedded as base64; no network requests.
        """
        state = self.get_state()
        sess = state["session"]
        active_ref = state["active_reference"]
        candidates = state["preloaded_candidates"]
        metrics = state["prefetch_metrics"]
        active_slide_obj = self._slides[-1] if self._slides else None
        draft = state["email_draft"]
        room_prompt = state["room_prompt"]
        blocked_count = state["security"]["blocked_turns"]

        esc = lambda s: html.escape(str(s), quote=True)

        participants = sess["participants"] or ["Room"]
        turn_count = sess["turn_count"]
        room_name = sess["room_name"] or "Omarchy Ambient Room Co-Pilot"

        # --- Active reference ------------------------------------------------
        source_names = {"wikipedia": "Wikipedia", "web": "Web", "doc": "Document"}
        if active_ref:
            ref_html = (
                f'<article class="ref" title="{esc(active_ref["rationale"])}">'
                '<div class="ref-head">'
                f'<h2 class="ref-title">{esc(active_ref["entity"])}</h2>'
                '<p class="ref-source">'
                f'{esc(source_names.get(active_ref["source_kind"], active_ref["source_kind"]))} '
                f'<span class="mono">{active_ref["fetched_ms"]:.1f} ms</span>'
                "</p>"
                "</div>"
                f'<p class="ref-summary">{esc(active_ref["cached_summary"])}</p>'
                '<p class="ref-meta">'
                f'<span class="ref-url mono">{esc(active_ref["cached_url"])}</span>'
                "</p>"
                "</article>"
            )
        else:
            ref_html = (
                '<article class="ref ref-empty">'
                '<div class="ref-head"><h2 class="ref-title">No reference on screen yet</h2></div>'
                '<p class="ref-summary">Name a tool, paper or standard and its summary opens here, '
                "fetched before anyone has to ask.</p>"
                "</article>"
            )

        active_entity = active_ref["entity"] if active_ref else None
        # The active reference leads; the most recent other prefetches follow (4 tabs fit at room scale).
        active_cands = [c for c in candidates if c["entity"] == active_entity][-1:]
        shown = active_cands + [c for c in candidates if c["entity"] != active_entity][-(4 - len(active_cands)):]
        tabs: list[str] = []
        for cand in shown:
            if cand["entity"] == active_entity:
                tab_state = "active"
            elif cand["consumed"]:
                tab_state = "used"
            else:
                tab_state = "ready"
            tabs.append(
                f'<li class="tab tab-{tab_state}" data-state="{tab_state}" title="{esc(cand["rationale"])}"'
                + (' aria-current="true"' if tab_state == "active" else "")
                + f'>{esc(cand["entity"])} <span class="mono tab-conf">{int(cand["confidence"] * 100)}%</span></li>'
            )
        tabs_html = "".join(tabs)
        hit_pct = int(round(float(metrics.get("hit_rate", 0.0)) * 100))
        cached_count = int(metrics.get("cached_count", 0) or 0)
        tab_meta = (
            f'<p class="tab-meta"><span class="mono">{cached_count}</span> cached, '
            f'<span class="mono">{hit_pct}%</span> hit</p>'
            if cached_count
            else ""
        )

        # --- Concept slide ---------------------------------------------------
        if active_slide_obj is not None:
            slide_svg = active_slide_obj.to_svg(width=1116, height=520)
            slide_title = active_slide_obj.title
            slide_speakers = ", ".join(active_slide_obj.speakers) or "Room"
            slide_byline = f'<p class="slide-byline">{esc(slide_speakers)}</p>'
        else:
            slide_svg = ConceptSlide(
                slide_id="empty", chapter_index=0, title="Live Concept Slide"
            ).to_svg(width=1116, height=520)
            slide_title = ""
            slide_byline = ""

        chapters = self._slides[-4:]
        chapter_html = "".join(
            f'<li class="chapter{" chapter-active" if active_slide_obj is not None and s.chapter_index == active_slide_obj.chapter_index else ""}"'
            + (
                ' aria-current="true"'
                if active_slide_obj is not None and s.chapter_index == active_slide_obj.chapter_index
                else ""
            )
            + f'><span class="chapter-no">{s.chapter_index:02d}</span> {esc(s.title)}</li>'
            for s in chapters
        )
        if not chapter_html:
            chapter_html = '<li class="chapter chapter-placeholder">Chapters are kept here as the topic moves on</li>'

        if blocked_count > 0:
            shield_html = (
                '<p class="shield shield-alert" role="status">'
                '<span class="shield-mark" aria-hidden="true"></span>'
                f'<span class="mono">{blocked_count}</span> injected '
                f'{"instruction" if blocked_count == 1 else "instructions"} blocked</p>'
            )
        else:
            shield_html = (
                '<p class="shield shield-ok" role="status">'
                '<span class="shield-mark" aria-hidden="true"></span>Injection shield active</p>'
            )

        # --- Outgoing dispatch -----------------------------------------------
        to_html = (
            "".join(f'<span class="addr mono">{esc(e)}</span>' for e in draft["to"])
            if draft["to"]
            else '<span class="ledger-empty">Say an address aloud to add it</span>'
        )
        cc_html = (
            "".join(f'<span class="addr mono">{esc(e)}</span>' for e in draft["cc"])
            if draft["cc"]
            else '<span class="ledger-empty">No one</span>'
        )

        speaker_re = re.compile(r"^([A-Z][\w.'\- ]{0,30}):\s+(.*)$", re.DOTALL)

        def _speaker_line(text: str) -> str:
            m = speaker_re.match(text)
            if m:
                return f'<b class="who">{esc(m.group(1))}</b> {esc(m.group(2))}'
            return esc(text)

        bullets = draft["body_bullets"][-4:]
        bullets_html = (
            "".join(f"<li>{_speaker_line(b)}</li>" for b in bullets)
            if bullets
            else '<li class="ledger-empty">Decisions and follow-ups are summarised here as they are said</li>'
        )
        actions = draft["action_items"][-3:]
        actions_html = "".join(
            '<li class="action">'
            f'<b class="who">{esc(item.get("owner", "Team"))}</b>'
            f'<span class="action-task">{esc(item.get("task", ""))}</span>'
            + (f'<span class="action-due mono">{esc(item["due"])}</span>' if item.get("due") else "")
            + "</li>"
            for item in actions
        )
        actions_block = f'<ul class="actions" aria-label="Action items">{actions_html}</ul>' if actions else ""

        status = draft["status"]
        status_names = {
            "drafting": "Drafting",
            "awaiting_confirmation": "Awaiting approval",
            "confirmed": "Approved",
            "staged": "Staged",
            "sent": "Sent",
            "cancelled": "Cancelled",
        }
        recipient_count = len(draft["to"]) + len(draft["cc"])
        recipients_word = f'{recipient_count} {"recipient" if recipient_count == 1 else "recipients"}'
        confirmed_by = draft.get("confirmed_by") or "the room"

        icon_lock = (
            '<svg class="gate-icon" viewBox="0 0 24 24" aria-hidden="true"><rect x="5" y="11" width="14" '
            'height="10" rx="1"/><path d="M8 11V7.5a4 4 0 0 1 8 0V11"/></svg>'
        )
        icon_check = '<svg class="gate-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M4.5 12.5l5 5L19.5 7"/></svg>'
        icon_cross = '<svg class="gate-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>'

        if status == "awaiting_confirmation":
            gate_state = "awaiting"
            prompt = room_prompt or draft.get("prompt_question") or ""
            recipient_spans = [f'<span class="mono">{esc(e)}</span>' for e in draft["to"]] + [
                f'<span class="mono">{esc(e)}</span> (cc)' for e in draft["cc"]
            ]
            gate_inner = (
                '<span class="sr-only">EXPLICIT APPROVAL REQUIRED.'
                + (f" {esc(prompt)}" if prompt else "")
                + "</span>"
                f'<p class="gate-head">Confirm before sending to {esc(recipients_word)}</p>'
                + (f'<p class="gate-recipients">{", ".join(recipient_spans)}</p>' if recipient_spans else "")
                + '<div class="cues">'
                '<span class="cue cue-primary">Say “Send it”</span>'
                '<span class="cue">“Hold on, add…” to edit</span>'
                '<span class="cue">“Cancel”</span>'
                "</div>"
            )
        elif status in ("confirmed", "staged", "sent"):
            gate_state = "approved"
            head = {
                "sent": f"Sent to {recipients_word}",
                "staged": f"Approved, staged for {recipients_word}",
                "confirmed": f"Approved for {recipients_word}",
            }[status]
            gate_inner = (
                f'<p class="gate-head">{icon_check}{esc(head)}</p>'
                f'<p class="gate-text">Confirmed by {esc(confirmed_by)} in the room.</p>'
            )
        elif status == "cancelled":
            gate_state = "cancelled"
            gate_inner = (
                f'<p class="gate-head">{icon_cross}Draft cancelled</p>'
                f'<p class="gate-text">{esc(room_prompt or "Nothing was sent.")}</p>'
            )
        else:
            gate_state = "armed"
            gate_inner = (
                f'<p class="gate-head">{icon_lock}Safety interlock armed</p>'
                '<p class="gate-text">Nothing sends without room approval.</p>'
            )

        approval_attr = (
            f' data-approval-id="{esc(self._active_approval_id)}"'
            if self._active_approval_id and gate_state == "awaiting"
            else ""
        )

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{esc(room_name)} — Projector Co-Pilot</title>
<style>
{projector_font_face_css()}
  :root {{
    --alabaster: {_ALABASTER};
    --hairline: {_HAIRLINE};
    --obsidian: {_OBSIDIAN};
    --slate: {_SLATE};
    --paper: {_PAPER};
    --ulm: {_ULM_SLATE};
    --ulm-deep: #0D1829;
    --ulm-rule: rgba(148, 163, 184, 0.28);
    --ice: {_ICE};
    --ink-light: #F2F4F0;
    --cobalt: {_COBALT};
    --cobalt-tint: {_COBALT_TINT};
    --vermilion: {_VERMILION};
    --vermilion-ink: {_VERMILION_INK};
    --emerald: {_EMERALD};
    --crimson-muted: #4A2228;
    --font-display: {FONT_DISPLAY};
    --font-body: {FONT_BODY};
    --font-mono: {FONT_MONO};
  }}
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html {{ background: var(--alabaster); scrollbar-color: var(--hairline) var(--alabaster); }}
  body {{
    min-height: 100vh;
    background: var(--alabaster);
    color: var(--obsidian);
    font-family: var(--font-body);
    font-size: 22px;
    line-height: 1.4;
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
  }}
  ::selection {{ background: var(--cobalt); color: #FFFFFF; }}
  .dispatch ::selection {{ background: var(--ink-light); color: var(--ulm); }}
  ::-webkit-scrollbar {{ width: 10px; height: 10px; }}
  ::-webkit-scrollbar-track {{ background: transparent; }}
  ::-webkit-scrollbar-thumb {{ background: var(--hairline); }}
  :focus-visible {{ outline: 3px solid var(--cobalt); outline-offset: 3px; }}
  .dispatch :focus-visible {{ outline-color: var(--ink-light); }}
  .mono {{ font-family: var(--font-mono); font-variant-numeric: tabular-nums; }}
  .sr-only {{
    position: absolute; width: 1px; height: 1px; overflow: hidden;
    clip: rect(0 0 0 0); clip-path: inset(50%); white-space: nowrap;
  }}

  .projector-shell {{
    width: 100%; max-width: 1920px; min-height: 100vh; margin: 0 auto;
    display: grid; grid-template-columns: 64fr 36fr;
  }}

  /* Left field: the living-room stage */
  .stage {{
    background: var(--alabaster);
    padding: 44px 56px 0;
    display: flex; flex-direction: column; min-width: 0;
  }}
  .stage-head {{
    display: flex; align-items: baseline; justify-content: space-between; gap: 40px;
  }}
  .room-title {{
    font-family: var(--font-display); font-weight: 700; font-size: 46px; line-height: 1.05;
    letter-spacing: -0.025em; text-wrap: balance; min-width: 0;
  }}
  .room-meta {{ display: flex; gap: 32px; color: var(--slate); font-size: 22px; white-space: nowrap; }}
  .turns {{ font-variant-numeric: tabular-nums; }}

  .zone-reference {{ padding-top: 34px; }}
  .ref {{ border-top: 4px solid var(--cobalt); padding-top: 18px; }}
  .ref-empty {{ border-top-color: var(--hairline); }}
  .ref-head {{ display: flex; align-items: baseline; justify-content: space-between; gap: 24px; }}
  .ref-title {{
    font-family: var(--font-display); font-weight: 700; font-size: 34px; line-height: 1.1;
    letter-spacing: -0.025em;
  }}
  .ref-source {{ color: var(--slate); font-size: 20px; white-space: nowrap; }}
  .ref-source .mono {{ color: var(--obsidian); margin-left: 10px; }}
  .ref-summary {{ margin-top: 10px; font-size: 24px; line-height: 1.38; max-width: 66ch; }}
  .ref-meta {{
    margin-top: 12px; display: flex; justify-content: space-between; align-items: baseline;
    gap: 24px; font-size: 18px; color: var(--slate);
  }}
  .ref-url {{ color: var(--cobalt); overflow-wrap: anywhere; }}

  .tabs-row {{
    margin-top: 24px; display: flex; align-items: stretch; justify-content: space-between; gap: 24px;
    border-bottom: 1px solid var(--hairline);
  }}
  .tabs {{ list-style: none; display: flex; gap: 40px; min-width: 0; min-height: 1px; overflow: hidden; }}
  .tab {{ padding: 10px 0 14px; font-size: 22px; white-space: nowrap; color: var(--obsidian); }}
  .tab-conf {{ color: var(--slate); font-size: 19px; margin-left: 6px; }}
  .tab-ready {{ color: var(--slate); }}
  .tab-active {{ font-weight: 700; box-shadow: inset 0 -3px 0 var(--cobalt); }}
  .tab-active .tab-conf {{ color: var(--cobalt); font-weight: 700; }}
  .tab-meta {{ align-self: center; color: var(--slate); font-size: 18px; white-space: nowrap; padding-bottom: 4px; }}

  .zone-slide {{ padding-top: 34px; display: flex; flex-direction: column; flex: 1; min-height: 0; }}
  .slide-head {{ display: flex; align-items: baseline; justify-content: space-between; gap: 24px; }}
  .slide-title {{
    font-family: var(--font-display); font-weight: 700; font-size: 32px; line-height: 1.1;
    letter-spacing: -0.025em; text-wrap: balance;
  }}
  .slide-byline {{ color: var(--slate); font-size: 20px; white-space: nowrap; }}
  .slide-canvas {{ flex: 1; min-height: 0; display: flex; align-items: center; padding: 22px 0 28px; }}
  .slide-canvas svg {{ display: block; width: 100%; height: auto; max-height: 100%; }}

  .stage-foot {{
    margin-top: auto; display: flex; justify-content: space-between; align-items: stretch; gap: 32px;
    border-top: 1px solid var(--hairline);
  }}
  .chapters {{ list-style: none; display: flex; gap: 40px; min-width: 0; overflow: hidden; }}
  .chapter {{
    flex: 0 1 auto; min-width: 0; padding: 16px 0 22px; font-size: 20px; color: var(--slate);
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }}
  .chapter-no {{ margin-right: 8px; font-variant-numeric: tabular-nums; }}
  .chapter-active {{ color: var(--obsidian); font-weight: 700; box-shadow: inset 0 -3px 0 var(--obsidian); }}
  .shield {{ align-self: center; display: flex; align-items: center; gap: 10px; font-size: 19px; color: var(--slate); white-space: nowrap; }}
  .shield-mark {{ width: 10px; height: 10px; background: var(--emerald); }}
  .shield-alert {{ color: var(--vermilion-ink); font-weight: 700; }}
  .shield-alert .shield-mark {{ background: var(--vermilion); }}

  /* Right field: outgoing dispatch */
  .dispatch {{
    background: var(--ulm); color: var(--ink-light);
    display: flex; flex-direction: column; min-width: 0; min-height: 100vh;
    scrollbar-color: var(--ulm-rule) var(--ulm);
  }}
  .dispatch-body {{ flex: 1; min-height: 0; overflow: hidden; padding: 44px 48px 32px; display: flex; flex-direction: column; }}
  .dispatch-head {{
    display: flex; align-items: center; justify-content: space-between; gap: 20px;
    padding-bottom: 22px; border-bottom: 1px solid var(--ulm-rule);
  }}
  .dispatch-title {{
    font-family: var(--font-display); font-weight: 700; font-size: 36px; line-height: 1.05;
    letter-spacing: -0.025em;
  }}
  .status-tag {{
    border: 1px solid rgba(242, 244, 240, 0.55); border-radius: 2px;
    padding: 4px 12px 5px; font-size: 19px; white-space: nowrap;
  }}
  .ledger {{ display: grid; grid-template-columns: 112px 1fr; }}
  .ledger dt, .ledger dd {{ padding: 15px 0; border-bottom: 1px solid var(--ulm-rule); }}
  .ledger dt {{ color: var(--ice); font-size: 20px; padding-top: 18px; }}
  .ledger dd {{ display: flex; flex-direction: column; gap: 4px; min-width: 0; }}
  .addr {{ font-size: 21px; overflow-wrap: anywhere; }}
  .subject {{ font-size: 23px; font-weight: 700; line-height: 1.3; }}
  .ledger-empty {{ color: var(--ice); font-size: 20px; }}
  .summary {{ list-style: none; margin-top: 24px; display: flex; flex-direction: column; gap: 14px; }}
  .summary li {{
    position: relative; padding-left: 24px; font-size: 22px; line-height: 1.4;
    display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden;
  }}
  .summary li::before {{
    content: ""; position: absolute; left: 0; top: 0.62em; width: 8px; height: 8px; background: var(--ice);
  }}
  .summary li.ledger-empty {{ padding-left: 0; }}
  .summary li.ledger-empty::before {{ content: none; }}
  .who {{ font-weight: 700; }}
  .actions {{ list-style: none; margin-top: 22px; border-top: 1px solid var(--ulm-rule); }}
  .action {{
    display: grid; grid-template-columns: auto 1fr auto; column-gap: 14px; align-items: baseline;
    padding: 14px 0; border-bottom: 1px solid var(--ulm-rule); font-size: 20px; line-height: 1.38;
  }}
  .action-task {{
    display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;
  }}
  .action-due {{ color: var(--ice); font-size: 18px; white-space: nowrap; }}

  /* Flush full-bleed interlock gate */
  .gate {{ padding: 30px 48px 36px; display: flex; flex-direction: column; gap: 12px; }}
  .gate-head {{
    display: flex; align-items: center; gap: 14px;
    font-family: var(--font-display); font-weight: 700; font-size: 32px; line-height: 1.12;
    letter-spacing: -0.02em; color: #FFFFFF; text-wrap: balance;
  }}
  .gate-text {{ font-size: 21px; line-height: 1.4; }}
  .gate-icon {{ width: 30px; height: 30px; flex: none; fill: none; stroke: currentColor; stroke-width: 2.2; stroke-linecap: square; }}
  .gate-armed {{ background: var(--ulm-deep); border-top: 1px solid var(--ulm-rule); }}
  .gate-armed .gate-head {{ font-size: 26px; color: var(--ink-light); }}
  .gate-armed .gate-text {{ color: var(--ice); }}
  .gate-awaiting {{ background: var(--vermilion); }}
  .gate-recipients {{ font-size: 20px; font-weight: 700; color: #FFFFFF; line-height: 1.45; }}
  .gate-recipients .mono {{ font-weight: 700; }}
  .gate-approved {{ background: var(--emerald); }}
  .gate-approved .gate-text {{ color: #FFFFFF; }}
  .gate-cancelled {{ background: var(--crimson-muted); }}
  .gate-cancelled .gate-text {{ color: #E9D5D7; }}
  .cues {{ display: flex; flex-wrap: wrap; gap: 12px; margin-top: 8px; }}
  .cue {{
    padding: 9px 16px 10px; border: 1px solid rgba(255, 255, 255, 0.8); border-radius: 2px;
    font-size: 20px; color: #FFFFFF; white-space: nowrap;
  }}
  .cue-primary {{ background: var(--ink-light); border-color: var(--ink-light); color: #8A2A12; font-weight: 700; }}

  @media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{ animation: none !important; transition: none !important; scroll-behavior: auto !important; }}
  }}
  @media (max-width: 1100px) {{
    body {{ background: var(--alabaster); }}
    .projector-shell {{ grid-template-columns: 1fr; }}
    .stage {{ padding: 28px 16px 0; }}
    .dispatch-body, .gate {{ padding-left: 16px; padding-right: 16px; }}
    .stage-head, .ref-head, .slide-head, .stage-foot, .tabs-row {{ flex-wrap: wrap; }}
    .room-meta, .slide-byline {{ white-space: normal; }}
  }}
</style>
</head>
<body>
<main class="projector-shell" data-mode="{esc(sess["mode"])}">
  <div class="stage">
    <header class="stage-head">
      <h1 class="room-title">{esc(room_name)}</h1>
      <p class="room-meta"><span>{esc(", ".join(participants))}</span><span class="turns">{turn_count} {"turn" if turn_count == 1 else "turns"}</span></p>
    </header>

    <section class="zone-reference" data-zone="reference" aria-label="Active reference">
      {ref_html}
      <div class="tabs-row">
        <ul class="tabs" aria-label="Preloaded Ahead of Time">{tabs_html}</ul>
        {tab_meta}
      </div>
    </section>

    <section class="zone-slide" data-zone="concept-slide" aria-label="Live Concept Slide">
      {f'<div class="slide-head"><h2 class="slide-title">{esc(slide_title)}</h2>{slide_byline}</div>' if slide_title else ""}
      <div class="slide-canvas">{slide_svg}</div>
    </section>

    <footer class="stage-foot">
      <ol class="chapters" aria-label="Chapters">{chapter_html}</ol>
      {shield_html}
    </footer>
  </div>

  <section class="dispatch" data-zone="email-draft" aria-label="Live Email Draft Compose Card">
    <div class="dispatch-body">
      <header class="dispatch-head">
        <h2 class="dispatch-title">Outgoing dispatch</h2>
        <span class="status-tag" data-status="{esc(status)}">{esc(status_names.get(status, status))}</span>
      </header>
      <dl class="ledger">
        <dt>To</dt><dd>{to_html}</dd>
        <dt>Cc</dt><dd>{cc_html}</dd>
        <dt>Subject</dt><dd><span class="subject">{esc(draft["subject"] or "Meeting follow-up")}</span></dd>
      </dl>
      <ul class="summary" aria-label="Key points">{bullets_html}</ul>
      {actions_block}
    </div>

    <div class="gate gate-{gate_state}" data-testid="approval-banner" data-gate="{gate_state}" role="alert"{approval_attr}>
      {gate_inner}
    </div>
  </section>
</main>
</body>
</html>"""

    # ------------------------------------------------------------------
    # Tool Call Dispatcher (OpenAI Realtime Voice / MCP Single Entrypoint)
    # ------------------------------------------------------------------

    def dispatch_tool_call(
        self, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Dispatch any tool declared in `ROOM_COPILOT_TOOLS` cleanly."""
        args = dict(arguments or {})
        if tool_name == "omarchy_room_start":
            return self.start_session(
                room_name=str(args["room_name"]),
                participants=list(args.get("participants", [])),
                mode=str(args.get("mode", "projector")),
            )
        if tool_name == "omarchy_room_ingest":
            return self.ingest_utterance(
                speaker=str(args["speaker"]),
                text=str(args["text"]),
                timestamp_s=args.get("timestamp_s"),
            )
        if tool_name == "omarchy_room_state":
            return self.get_state()
        if tool_name == "omarchy_room_confirm":
            return self.handle_room_confirmation(
                speaker=str(args["speaker"]),
                utterance=str(args["utterance"]),
                approval_id=args.get("approval_id"),
            )
        if tool_name == "omarchy_room_render_projector":
            html_doc = self.render_projector_dashboard_html()
            return {
                "ok": True,
                "content_type": "text/html",
                "byte_length": len(html_doc.encode("utf-8")),
                "html": html_doc,
            }
        raise ValueError(f"Unknown room copilot tool: {tool_name!r}")

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _update_concept_slides(
        self, speaker: str, text: str, timestamp_s: float
    ) -> tuple[bool, bool]:
        """Return (slide_updated, slide_created) while preserving all prior chapters."""
        if not _is_substantive_for_slide(text):
            return (False, False)

        label = _extract_concise_concept_label(text)
        if not label:
            return (False, False)

        theme = _classify_theme(text)
        kind = _infer_node_kind(text)
        explicit_shift = bool(_TOPIC_SHIFT_RE.search(text))

        slide_created = False
        if not self._slides:
            slide = self._create_new_slide(theme, label, speaker, kind, timestamp_s)
            slide_created = True
        else:
            current = self._slides[-1]
            # Anti-overwrite chapter split rule:
            # Split when (a) explicit topic shift cue, (b) theme changes after >=2 nodes,
            # or (c) current slide already has 5+ nodes (prevents crowding & destructive overwrites).
            theme_changed = (
                theme != "general"
                and current.theme != "general"
                and theme != current.theme
                and len(current.nodes) >= 2
            )
            should_split = (
                (explicit_shift and len(current.nodes) >= 2)
                or theme_changed
                or len(current.nodes) >= 5
            )
            if should_split:
                slide = self._create_new_slide(theme, label, speaker, kind, timestamp_s)
                slide_created = True
            else:
                slide = current
                if slide.theme == "general" and theme != "general":
                    slide.theme = theme
                    slide.title = _THEME_TITLES.get(theme, slide.title)
                node_id = f"n{len(slide.nodes) + 1}"
                prev_id = slide.nodes[-1].id if slide.nodes else None
                slide.nodes.append(
                    SlideNode(id=node_id, label=label, speaker=speaker, kind=kind)
                )
                if prev_id is not None:
                    slide.edges.append(
                        SlideEdge(
                            src=prev_id,
                            dst=node_id,
                            label=_infer_edge_label(kind),
                            speaker=speaker,
                        )
                    )
                if speaker not in slide.speakers:
                    slide.speakers.append(speaker)
                if kind in ("decision", "metric", "risk") or not slide.takeaway:
                    slide.takeaway = f"{speaker}: {label}"
                slide.archetype = _infer_archetype(slide)
                slide.updated_at = timestamp_s

        if callable(self._slide_sink):
            self._slide_sink(slide.to_dict())
        return (True, slide_created)

    def _create_new_slide(
        self,
        theme: str,
        label: str,
        speaker: str,
        kind: Literal["topic", "claim", "metric", "decision", "risk", "action"],
        timestamp_s: float,
    ) -> ConceptSlide:
        chapter_idx = len(self._slides) + 1
        title = _THEME_TITLES.get(theme, label)
        # Disambiguate repeated themes cleanly across chapters
        if any(s.title == title for s in self._slides):
            title = f"{title} (Part {chapter_idx})"
        slide = ConceptSlide(
            slide_id=f"slide-{chapter_idx:02d}-{uuid.uuid4().hex[:6]}",
            chapter_index=chapter_idx,
            title=title,
            archetype="concept_map",
            nodes=[SlideNode(id="n1", label=label, speaker=speaker, kind="topic" if kind == "claim" else kind)],
            edges=[],
            takeaway=f"{speaker}: {label}",
            speakers=[speaker],
            theme=theme,
            created_at=timestamp_s,
            updated_at=timestamp_s,
        )
        slide.archetype = _infer_archetype(slide)
        self._slides.append(slide)
        return slide

    def _active_ref_dict(self) -> dict[str, Any] | None:
        ref = self._prefetch.get_active_reference()
        return ref.to_dict() if ref is not None else None

    def _active_slide_dict(self) -> dict[str, Any] | None:
        return self._slides[-1].to_dict() if self._slides else None

    def _backend_info(self) -> dict[str, str]:
        return {
            "guard": self._guard.backend_name,
            "prefetch": self._prefetch.backend_name,
            "email_drafter": self._email_drafter.backend_name,
        }

    def _format_room_prompt(self, draft: EmailDraftState) -> str:
        if draft.to and draft.cc:
            recips = f"{', '.join(draft.to)} & CC {', '.join(draft.cc)}"
        elif draft.to:
            recips = " & ".join(draft.to) if len(draft.to) == 2 else ", ".join(draft.to)
        else:
            recips = f"CC {', '.join(draft.cc)}"
        return f"Email draft to {recips} is ready on screen — should I send?"

    def _record_audit(self, event_type: str, detail: dict[str, Any]) -> None:
        self._audit_log.append(
            {
                "event": event_type,
                "timestamp": time.time(),
                "detail": detail,
            }
        )


# ---------------------------------------------------------------------------
# Voice-Agnostic Smart Tool Schemas (MCP & OpenAI Realtime Compatible)
# ---------------------------------------------------------------------------

ROOM_COPILOT_TOOLS: list[dict[str, Any]] = [
    {
        "name": "omarchy_room_start",
        "description": (
            "Start an ambient meeting-room projector session. Initializes speaker attribution, "
            "predictive reference prefetching, live concept slides, and the approval-gated email drafter."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "room_name": {
                    "type": "string",
                    "description": "Human-readable room or meeting title (e.g. 'Q4 AI Deployment Boardroom').",
                },
                "participants": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of participant names present in the room.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["projector", "companion", "headless"],
                    "default": "projector",
                    "description": "Display layout mode for the room co-pilot.",
                },
            },
            "required": ["room_name", "participants"],
        },
    },
    {
        "name": "omarchy_room_ingest",
        "description": (
            "Ingest one spoken room utterance. Screens for prompt injection, runs predictive "
            "ahead-of-time entity prefetching, updates speaker-attributed concept slides without "
            "overwriting prior chapters, extracts spoken email addresses/follow-ups into the live "
            "compose card, and returns a concise `room_prompt` when ready for human approval. "
            "Never auto-sends external email."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "speaker": {
                    "type": "string",
                    "description": "Name of the participant who spoke this turn.",
                },
                "text": {
                    "type": "string",
                    "description": "Transcribed spoken utterance text.",
                },
                "timestamp_s": {
                    "type": "number",
                    "description": "Optional elapsed session timestamp in seconds.",
                },
            },
            "required": ["speaker", "text"],
        },
    },
    {
        "name": "omarchy_room_state",
        "description": (
            "Return the complete JSON snapshot of the live meeting room: session metadata, "
            "active reference, preloaded ahead-of-time pills, concept slides, live email draft, "
            "pending approvals, `room_prompt`, and prompt-injection security telemetry."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "omarchy_room_confirm",
        "description": (
            "Handle a human participant's spoken or HUD confirmation for a pending high-risk room action "
            "(such as sending the live email draft). Strictly requires explicit approval before staging/sending; "
            "hold/edit utterances ('wait, add maria at legal dot org') modify the draft instead of sending, "
            "and negative replies ('no', 'cancel') cancel cleanly."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "speaker": {
                    "type": "string",
                    "description": "Name of the human participant giving the confirmation or edit.",
                },
                "utterance": {
                    "type": "string",
                    "description": "Exact spoken confirmation, edit, or cancellation phrase.",
                },
                "approval_id": {
                    "type": "string",
                    "description": "Optional pending approval ID from `omarchy_room_ingest` or `omarchy_room_state`.",
                },
            },
            "required": ["speaker", "utterance"],
        },
    },
    {
        "name": "omarchy_room_render_projector",
        "description": (
            "Render the unified, broadcast-clean 1920x1200 3-zone Projector View HTML containing "
            "Active Reference + Preloaded Ahead of Time pills (top-left), Live Concept Slide SVG preview "
            "(bottom-left), and Live Email Draft Compose Card + High-Contrast Approval Prompt Banner (right)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
]


def to_openai_realtime_tools(
    tools: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Convert MCP `ROOM_COPILOT_TOOLS` schemas into OpenAI Realtime Voice function-tool definitions."""
    src = ROOM_COPILOT_TOOLS if tools is None else tools
    return [
        {
            "type": "function",
            "name": t["name"],
            "description": t["description"],
            "parameters": copy.deepcopy(t["inputSchema"]),
        }
        for t in src
    ]


__all__ = [
    "ApprovalRequiredError",
    "ActionGuardProtocol",
    "BuiltinActionGuardAdapter",
    "BuiltinEmailDrafterAdapter",
    "BuiltinPrefetchAdapter",
    "ConceptSlide",
    "EmailDraftState",
    "EmailDrafterProtocol",
    "PrefetchCandidate",
    "PrefetchEngineProtocol",
    "ROOM_COPILOT_TOOLS",
    "RiskDecision",
    "RoomCopilot",
    "SlideEdge",
    "SlideNode",
    "Utterance",
    "parse_spoken_emails",
    "to_openai_realtime_tools",
]
