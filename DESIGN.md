# Design System — Ulm Precision Instrument

This document records the built visual world of `omarchy-pilot` across its human-facing surfaces: the **1920x1200 Ambient Room Projector View**, the **Omarchy Native Wayland Overlay & Top-Bar Widget**, and the **Interactive Audited Action Gallery**. Stock Excalidraw slides (`excalidraw_bridge.py`) intentionally preserve native Excalidraw hand-drawn visual language by default.

## Visual World

Rooted in European industrial information design (Ulm School / Otl Aicher architectural wayfinding, Dieter Rams / Braun instrument restraint, and Vitsoe anodized wall systems). Every surface uses flat architectural fields, hairline divisions, disciplined typographic scale, and strict semantic color — never dark-navy SaaS card stacks, glowing neon badges, or cartoon pastel boxes.

## Color System

| Role | Token | Hex | Surface / Usage | Contrast |
|---|---|---|---|---|
| Primary Stage Ground | `--stage-ground` | `#E8EAE5` | Anodized architectural alabaster (Projector left stage, light gallery) | — |
| Secondary Plate Ground | `--plate-ground` | `#F4F5F2` | Excalidraw slide plate & elevated paper surface | — |
| Deep Dispatch Ground | `--dispatch-ground` | `#132238` | Full-bleed Ulm cobalt-slate (Projector dispatch column, synthesis anchor, dark overlay card) | 15.1:1 vs `#F2F4F0` |
| Deep Interlock Base | `--interlock-idle` | `#0D1829` | Armed idle safety interlock strip | 16.4:1 vs `#F2F4F0` |
| Primary Ink (Light) | `--ink` | `#13171D` | Headings, claims, primary copy on light grounds | 15.4:1 on `#E8EAE5` |
| Secondary Ink (Light) | `--ink-muted` | `#4A535E` | Participants, captions, secondary metadata | 6.8:1 on `#E8EAE5` |
| Primary Ink (Dark) | `--ink-inverse` | `#F2F4F0` | Text on deep cobalt-slate and signal bars | ≥ 5.2:1 |
| Hairline Rule | `--rule` | `#C5CBC2` | Structural 1px architectural divisions (light) | — |
| Dark Hairline Rule | `--rule-dark` | `#2B4162` | Structural 1px divisions on `#132238` | — |
| Optical Cobalt | `--cobalt` | `#1D54B5` | Grounded claims, active reference datum, verified evidence (`#DCE4F2` wash) | 6.6:1 on `#E8EAE5` |
| Steel Cobalt | `--cobalt-hud` | `#3B74D4` | Active optical viewfinder & click-ripple accent on dark desktop overlays | — |
| International Signal Vermilion | `--vermilion` | `#D9411E` | Armed confirmation gate, risks/objections, viewfinder alert brackets (`#F6DFD8` wash) | — |
| Vermilion Text Fill | `--vermilion-fill` | `#C43A19` | Full-width `REDACTED · ROTATE` and confirmation signal bands with `#F2F4F0` ink | 5.2:1 vs white |
| Anodized Emerald | `--emerald` | `#15805B` | `AUDIT SAFE` band, confirmed dispatch, active injection shield, ready status | 4.9:1 vs white |
| Signal Ochre | `--ochre` | `#C27803` | Paused state, quantitative stat accent (`#8F5B0A` / `#F3ECE0` wash on slides) | — |

## Typography

Self-hosted OFL fonts vendored in [`src/omarchy_pilot/assets/fonts/`](src/omarchy_pilot/assets/fonts) (zero external CDN requests; 100% offline-capable):

- **Display (`Bricolage Grotesque`, Regular/Bold):** Room titles, slide headings, section headers, and interlock headlines (`letter-spacing: -0.025em`).
- **Body (`Work Sans`, Regular/Bold):** Claims, summaries, bullets, action items, and controls (room-legible from 3–4 m on the projector).
- **Technical Data (`Red Hat Mono`, Regular/Bold, `tabular-nums`):** Strictly for timestamps, latencies (`0.4 ms`), percentages (`79%`), frame counters (`01 / 04`), URLs, and email addresses — never used as decorative headings.
- **Native Excalidraw Slides (`excalidraw_bridge.py`):** Preserve stock Excalidraw's native hand-drawn visual language (`fontFamily: 1`, `roughness: 1`, rounded native boxes, soft role palette) by default so live slides feel native inside unmodified Excalidraw.
- **Native Omarchy Bar (`Panel.qml`):** Inherits live Omarchy `bar.fontFamily` and `Commons.Color.foreground` so it remains native to any active Omarchy desktop theme.

## Signature Moves

1. **Committed Split-Field Boundary (`room_copilot.py`):** 64% anodized alabaster room stage (thinking/evidence) meeting a full-bleed 36% deep cobalt-slate column (outgoing external actions), terminated by a flush full-bleed Signal Vermilion physical interlock when confirmation is armed.
2. **Top Datum Bars (`room_copilot.py`, `excalidraw_bridge.py`):** 3–4px top-edge semantic datum rules encode role polarity (Cobalt = grounded/claim, Vermilion = risk/objection, Charcoal = decision/synthesis, Ochre = metric) alongside explicit non-color cues (border style, label).
3. **Optical Viewfinder Corner Brackets (`shell.qml`, `Panel.qml`, `controller.py` gallery):** Precision 4-corner L-brackets frame active target regions, close inward over 300 ms on click, animate subtly in the bar icon while acting, and frame audited replay screenshots.

## Surface Modes & Craft Floor

- **Projector View (`Experience`):** Zero nested rounded cards, zero ALL-CAPS eyebrow labels above headings, zero neon glows, zero gradient button washes, and zero clipped claims across 0–6 diagram nodes.
- **Excalidraw Slides (`Canvas`):** Zero overlaps, zero crossings, zero overflows across all five archetypes (`dialectic`, `causal_chain`, `stat_spotlight`, `comparison_matrix`, `concept_map`), preserving native Excalidraw hand-drawn visual language and human edits cleanly.
- **HUD Overlay, Top-Bar Panel & Action Gallery (`Operate`):** Unmapped and click-through (`mask: Region {}`) when idle; native Omarchy top-bar controls; `prefers-reduced-motion` respected; custom scrollbars, focus rings, and keyboard controls (`←`/`→`, `Space`, `Home`/`End`, `1`/`2`/`4`) in the gallery.
