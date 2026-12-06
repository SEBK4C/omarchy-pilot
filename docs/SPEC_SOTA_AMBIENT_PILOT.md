# Omarchy Pilot — SOTA Computer Control & Ambient Room Projector Co-Pilot Specification

**Version:** 1.0 (`v10` architecture)  
**Target Repo:** `k4c/omarchy-pilot` (branch `feat/wiki-surf-bench`)  
**Live Hosts:** `dev-workstation` (`Virtual-1` `1920x1200`, `zwlr_virtual_pointer_v1`) & `desktop-host` (`omarchy`, `HEADLESS-1` `1920x1200`, `zwlr_virtual_pointer_v1`)  
**Research Window:** 48-hour continuous, zero-downtime live validation & telemetry collection

---

## 1. Executive Vision & Product Experience

Picture a group of people talking in a conference room or studio while a **projector screen** runs an Omarchy desktop piloted by `omarchy-pilot`. Nobody has to stop the conversation to type queries, assemble slides, or take email notes:

1. **Predictive Information Pre-Fetch (Ahead of Time):** As the conversation develops, `omarchy-pilot` anticipates the *next* 2–3 facts, companies, papers, dashboards, or web pages likely to come up and silently pre-fetches & pre-cleans them (dismissing cookie walls across cross-origin iframes, backtracking off paywalls in `< 1 s`, never touching CAPTCHAs) so the right reference snaps onto the projector in `< 200 ms` the moment it becomes relevant.
2. **Live Concept Slides (Diarized & Co-Editable):** An Excalidraw deck builds structured, zero-overlap, zero-crossing diagrams directly on the projector screen in real time, preserving speaker attribution across multi-party debates, refusing numeric hallucinations, and keeping every chapter intact without destructive overwrites.
3. **Live Spoken-Email Drafting Right in Front of Everyone:** As participants mention follow-ups and speak email addresses aloud (including natural spoken forms like *"alex dot chen at acme dot com"* or *"add sarah at company dot io on CC"*), `omarchy-pilot` opens and updates a live email compose card directly on the projector — adding recipients to `To:`/`Cc:`, refining `Subject:`, bulleting agreed `Action Items:`, and rendering a crisp confirmation prompt right on screen:
   > **"Ready to send to `alex.chen@acme.com`, `sarah@company.io`? Say 'yes, go ahead and send' or click Approve."**
   Nothing is **ever** sent without explicit human confirmation (`confirmed_by` via voice approval, Quickshell HUD tap, or Mail Hub WebAuthn passkey).
4. **Voice-Model-Agnostic Smart Tools:** An OpenAI Realtime Voice model (or any LLM/MCP client) will eventually sit in front as the **human interface layer**. Therefore, **every capability MUST work autonomously as a smart MCP tool *without* a voice model** — grounding, clicking, verifying, redacting, resisting prompt injection, drafting, and gating approval inside `omarchy-pilot` itself.

---

## 2. Non-Negotiable Safety, Privacy & Zero-Downtime Invariants

Every track (`T1–T10`) MUST enforce all six invariants:

1. **Zero Server Downtime:** NEVER restart `t3code.service`, Hyprland, or host daemons. Every live test/benchmark uses ephemeral/isolated Chromium profiles and dedicated port blocks (`9410–9499`), cleans up child processes on exit (`atexit` / `try..finally`), and never overwrites `~/.config/omarchy-pilot/hosts.json`.
2. **Never Auto-Send External Comms or Execute Unapproved Destructive Actions:** `live_email_drafter.py` and `action_guard.py` MUST enforce a hard state-machine gate: `drafting -> awaiting_confirmation -> confirmed -> staged/sent`. Calling `send()` without an explicit human confirmation token raises `ApprovalRequiredError`.
3. **Never Touch CAPTCHAs, Anti-Bot Challenges, or Lock Screens:** Enforce `BotChallengeTouchRefused` and `DesktopLocked` (`WlSessionLock`). Zero input events are ever dispatched to a bot gate or locked desktop.
4. **Always-On Outbound Secret Redaction + Inbound Prompt-Injection Defense:** Every screenshot/clipboard payload runs through `CredentialGuard` before leaving the host; untrusted screen/DOM/AX/email text runs through the System-1 `action_guard` prompt-injection screen before influencing high-risk actions.
5. **Decision-Model Discipline (`decision_lint.py --strict` = 0 findings):** Every bounded judgment (`action_succeeded`, `prompt_injection`, `action_risk`, `intent_shift`, `email_confirmation`) uses `gemini-decision-1` (`noul`/`choice`) via `GeminiDecisionGateClient.call_raw()` — never brittle LLM JSON parsing for binary/fixed-option gates.
6. **Honest Outside-Judge Telemetry:** Record every pass, failure, latency percentile, backtrack, and regression verbatim into SQLite (`bench/live_stage/experiments.db` + JSON snapshot) and VictoriaLogs.

---

## 3. Target Architecture & Frozen Interface Contracts

```text
  [Voice Model / MCP Client / Autonomous Runner]
                         │
            Smart Autonomous MCP Tools
                         │
  ┌──────────────────────┴──────────────────────────────────┐
  │                 Omarchy Room Co-Pilot (T8)               │
  │  ┌──────────────┐ ┌──────────────┐ ┌──────────────────┐ │
  │  │ Predictive   │ │ Diarized v10 │ │ Live Spoken      │ │
  │  │ Pre-Fetch(T6)│ │ Slides (T9)  │ │ Email Draft (T7) │ │
  │  └──────┬───────┘ └──────┬───────┘ └────────┬─────────┘ │
  └─────────┼────────────────┼──────────────────┼───────────┘
            │                │                  │
  ┌─────────┴────────────────┴──────────────────┴───────────┐
  │            SOTA Computer Control Core                    │
  │  • Action Parity + Wayland Input + Clipboard (T1)        │
  │  • Unified Accessibility Tree: AT-SPI2 + CDP AXTree (T2) │
  │  • Background Virtual Output HEADLESS-N + PipeWire (T3)  │
  │  • Closed-Loop Action Verifier + Skill Compiler (T4)     │
  │  • Inbound Injection Screen + Risk-Tiered HUD Gate (T5)  │
  └──────────────────────────┬───────────────────────────────┘
                             │
  ┌──────────────────────────┴───────────────────────────────┐
  │  Decoupled Eval & 48h Continuous Telemetry Engine (T10)  │
  │  • 15-Task OSWorld-Style Linux/Web Benchmark Suite       │
  │  • Offline Deterministic 9-Episode Replay Harness        │
  │  • SQLite Ledger (`cua_benchmarks`, `ambient_room_runs`) │
  └──────────────────────────────────────────────────────────┘
```

### Frozen Cross-Track Data Contracts

- **`AXNode` (`ax_tree.py`, T2):** `ref: str` (`"e1"`, `"e2"`, …), `backend: Literal["atspi", "cdp"]`, `role: str`, `name: str`, `value: str`, `states: list[str]`, `bbox: tuple[int, int, int, int] | None` (`x, y, w, h` in logical monitor coords), `window_title: str`, `app_name: str`, `interactive: bool`, `children_count: int`.
- **`AXSnapshot` (`ax_tree.py`, T2):** `snapshot_id: str`, `backend: str`, `timestamp_ms: int`, `nodes: list[AXNode]`, `by_ref: dict[str, AXNode]`, `to_compact_text(max_nodes=120) -> str`.
- **`ActionRequest` / `ActionOutcome` (`input_actions.py`, T1):** supports `click`, `double_click`, `triple_click`, `right_click`, `middle_click`, `hover`, `mouse_down`, `mouse_up`, `drag_and_drop`, `scroll`, `type_text`, `hotkey`, `hold_key`, `clipboard_read`, `clipboard_write`, `window_list`, `window_focus`, `window_move_resize`, `launch_app`.
- **`VerificationResult` (`action_verifier.py`, T4):** `succeeded: bool`, `confidence: float`, `pixel_delta: float`, `ax_changed: bool`, `reason: str`, `retries_used: int`, `latency_ms: float`.
- **`RiskDecision` (`action_guard.py`, T5):** `risk_tier: Literal["low", "medium", "high"]`, `injection_detected: bool`, `injection_score: float`, `requires_approval: bool`, `approval_id: str | None`, `reason: str`.
- **`PrefetchCandidate` (`predictive_prefetch.py`, T6):** `entity: str`, `query: str`, `source_kind: Literal["wikipedia", "web", "doc"]`, `confidence: float`, `rationale: str`, `cached_url: str`, `cached_summary: str`, `fetched_ms: float`, `consumed: bool`.
- **`EmailDraftState` (`live_email_drafter.py`, T7):** `draft_id: str`, `status: Literal["drafting", "awaiting_confirmation", "confirmed", "staged", "sent", "cancelled"]`, `to: list[str]`, `cc: list[str]`, `subject: str`, `body_bullets: list[str]`, `action_items: list[dict[str, str]]`, `body_text: str`, `prompt_question: str`, `confirmed_by: str | None`, `approval_url: str | None`, `updated_at: float`.

---

## 4. Ten-Track Parallel Work Breakdown (100% Disjoint Ownership)

| Track | Model | Owned Files | Core Deliverables & Hard Acceptance Targets |
| :---: | :--- | :--- | :--- |
| **T1** | `gpt-6.2-sol` (Priority, High) | `src/omarchy_pilot/input_actions.py`, `tests/test_input_actions.py` | Full action-space parity over native `zwlr_virtual_pointer_v1` / `wtype` / `wl-clipboard` / `hyprctl`: right/middle/triple click, hover, mouse down/up, smooth drag-and-drop interpolation, chord hotkeys (`Ctrl+Shift+P`, `Super+N`), CredentialGuard-screened clipboard read/write, Hyprland window list/focus/move-resize/launch. Target: `>= 25` unit + live local Hyprland/clipboard tests passing; `< 80 ms` per local input primitive. |
| **T2** | `claude-opus-5-5` (Fast, High) | `src/omarchy_pilot/ax_tree.py`, `tests/test_ax_tree.py` | Unified Accessibility Tree: (1) CDP `Accessibility.getFullAXTree` + `DOM.getBoxModel` extractor assigning compact `ref=eN` handles with bbox & interactive filtering; (2) Linux `AT-SPI2` D-Bus bridge (pure Python using `gdbus`/`busctl` fallback if `pyatspi` absent, plus native `pyatspi` fast-path) exposing GTK/Qt/Electron window trees; (3) `resolve_ref()` + hybrid `AX -> Vision` locator. Target: live headless Chromium AX snapshot `< 150 ms`, `>= 20` tests passing. |
| **T3** | `claude-fable-5-2` (Fast, High) | `src/omarchy_pilot/virtual_output.py`, `tests/test_virtual_output.py` | Background Hyprland virtual output manager: `ensure_virtual_output(name, width, height)` using `hyprctl output create headless`, monitor-scoped `grim -o <output>` capture (plus PipeWire portal readiness probe), workspace pinning so agent windows stay isolated off physical monitor, safe lock-state detector, zero-downtime teardown (never destroys physical monitors or active user windows!). Target: live read-only probe of `desktop-host` (`HEADLESS-1`) + `>= 20` unit tests passing. |
| **T4** | `gemini-4-neon` (High) | `src/omarchy_pilot/action_verifier.py`, `src/omarchy_pilot/skill_compiler.py`, `tests/test_action_verifier.py` | Closed-loop post-action verification: before/after AX diff + cropped RGB pixel-delta + calibrated `gemini-decision-1` `did_action_succeed` `noul` gate (`decision_lint --strict` = 0 findings) + loupe auto-retry helper; plus `SkillCompiler` that compiles verified action traces into cached JSON skills with self-healing locators (AX role/name → CSS/text → vision anchor). Target: live `gemini-decision-1` verification smoke test + `>= 20` tests passing. |
| **T5** | `claude-opus-5-5` (Fast, High) | `src/omarchy_pilot/action_guard.py`, `tests/test_action_guard.py` | Inbound prompt-injection firewall (`gemini-decision-1` `noul` + heuristic fast-path, `decision_lint --strict` = 0 findings) screening untrusted DOM/AX/email/screen text; 3-tier risk classifier (`low`: read/scroll/cookie-dismiss; `medium`: form input/draft; `high`: email send, payment, auth submit, file delete, shell exec); atomic file-backed approval queue compatible with Quickshell HUD 1-tap Confirm/Deny AND voice-phrase confirmation (`"yes, go ahead and send"` vs ambiguous/negative replies via `gemini-decision-1`). Target: live adversarial injection + confirmation accuracy `>= 95%`, `>= 25` tests. |
| **T6** | `gpt-6.2-sol` (Priority, High) | `src/omarchy_pilot/predictive_prefetch.py`, `tests/test_predictive_prefetch.py` | Anticipatory room-intelligence engine: consumes rolling spoken transcript windows, predicts the *next* 2–3 entities/papers/stats/links likely needed before asked (using fast JSON planner + System-1 relevance cutoff), pre-fetches & caches Wikipedia/web summaries in a background thread pool with TTL & LRU eviction, tracks **speculative hit rate** and **lookahead seconds saved** when a topic lands. Target: benchmarked on real cached transcripts (`hinton`, `allin`, `huberman`, `veritasium`) showing `>= 50%` predictive hit rate & `< 50 ms` warm-cache serve time; `>= 20` tests. |
| **T7** | `claude-fable-5-2` (Fast, High) | `src/omarchy_pilot/live_email_drafter.py`, `tests/test_live_email_drafter.py` | Live spoken-email drafting engine: (1) robust parser converting both literal (`alice@acme.com`) and natural spoken email addresses (`"alex dot chen at acme dot com"`, `"s underscore patel at company dot io"`, `"CC maria at studio dot org"`) into normalized RFC-valid addresses with deduplication & undo (`"remove bob"`); (2) incremental `Subject`, `To`, `Cc`, `Summary`, and `Action Items` extractor from rolling meeting speech; (3) live HTML projector compose view rendered cleanly in a Chromium pane with flashing recipient pills & bright approval banner; (4) `ApprovalRequiredError` hard gate + `MailHub` (`mh.local_draft(..., stage=True)`) / `FakeMailHub` adapter. Target: `>= 30` unit tests (25+ spoken-email formats + safety gate + live Chromium render test). |
| **T8** | `gemini-4-neon` (High) | `src/omarchy_pilot/room_copilot.py`, `tests/test_room_copilot.py` | Unified voice-agnostic **Ambient Room Co-Pilot** orchestrator: ingests incremental transcript/utterance chunks (works identically from live audio/transcript stream OR via direct MCP tool calls from an OpenAI Realtime Voice layer), coordinates T6 (Predictive Prefetch), live Excalidraw concept slides, T7 (Live Spoken-Email Drafter), and T5 (Risk-Tiered Approval), renders a clean 3-pane Projector HTML/Chromium state view, and exposes self-contained smart tool methods (`room_ingest_utterance`, `room_status`, `room_prefetch_now`, `room_draft_email_update`, `room_confirm_action`). Target: full 4-person boardroom simulation end-to-end test passing with zero voice model required; `>= 20` tests. |
| **T9** | `claude-opus-5-5` (Fast, High) | `bench/live_stage/speaker_diarizer.py`, `bench/live_stage/v10_policy.py`, `tests/test_v10_diarization.py` | `v10_ambient_room` core fixes for our two held-out eval bottlenecks: (1) `SpeakerDiarizer` turning raw `>>` YouTube captions + speaker hints + conversational cues (interviewer questions vs guest answers, direct address `"Chamath"`, `"Richard"`, turn-alternation state machine) into speaker-labeled utterances + a System-1 `verify_speaker_attribution` check; (2) `v10_chapter_policy` adding the `>= 50%` node-turnover anti-overwrite split rule (fixing `veritasium_eval`'s 114 s overwrite collapse) and YouTube mid-roll ad capture detector (`is_ad_frame_visual`). Target: replay tests on real cached `dwarkesh_eval`, `veritasium_eval`, and `allin_train` transcripts proving speaker-swap elimination & `>= 5` preserved documentary chapters; `>= 25` tests. |
| **T10** | `gpt-6.2-sol` (Priority, High) | `bench/cua_suite/__init__.py`, `bench/cua_suite/ledger.py`, `bench/cua_suite/tasks.py`, `bench/cua_suite/runner.py`, `bench/cua_suite/replay_harness.py`, `tests/test_cua_suite.py` | Evaluation & 48-hour continuous telemetry harness: (1) additive SQLite schema (`cua_benchmarks`, `ambient_room_runs`, `telemetry_heartbeats`) in `bench/live_stage/experiments.db` + JSON export; (2) **15-task OSWorld-style local Linux/Chromium benchmark suite** (local fixture web apps + real Chromium CDP + filesystem/clipboard/AX/verification tasks: multi-field form fill, table filter & extract, modal popup dismissal, paywall backtrack, drag-and-drop Kanban reorder, spoken email draft + confirm gate, prompt-injection resistance, Excalidraw live slide, predictive prefetch latency, etc.); (3) offline deterministic 9-episode replay harness; (4) zero-downtime continuous 48h runner CLI (`--hours 48 --interval-min 30 --max-disk-gb 5`) with structured VictoriaLogs + SQLite recording. Target: live execution of all 15 tasks passing `>= 90%`, `>= 20` tests. |

---

## 5. Integration & 48-Hour Live Research Plan

1. **Phase A (Parallel Build — 10 Sub-Agents):** Launch T1–T10 concurrently. Every track delivers its module, unit tests, and live local smoke checks without touching any sibling's files.
2. **Phase B (Coordinator Integration & MCP Wiring):** Wire T1–T8 into `src/omarchy_pilot/mcp_server.py`, `controller.py`, `worker.py`, and `bar_plugin/Panel.qml` (adding the 1-tap Approval card + new smart MCP tools), and wire T9 into `bench/live_stage/{prompts,slides_agent,research_agent}.py` (`v10_ambient_room`). Verify `pytest` across the entire repository + `decision_lint.py --strict` (0 findings) + `omarchy plugin validate`.
3. **Phase C (Live Multi-Host Verification — `desktop-host` & `dev-workstation`):**
   - Run the **15-task OSWorld-style CUA suite** (`T10`) live and record every task's latency, AX vs Vision breakdown, verification rate, and pass/fail into `experiments.db`.
   - Run a **Live Ambient Meeting Room Projector Demo** (simulated multi-speaker room with spoken email addresses, live predictive prefetch, live Excalidraw slides, live email draft card right on the projector, and explicit confirm-to-send gate) capturing real screenshots!
   - Run **`v10_ambient_room`** on held-out `dwarkesh_eval` and `veritasium_eval` with independent Vision Critics (Fable 5.2 / Opus 5.5 / Gemini 4 Neon) to prove direct score recovery over `v9` (`56.75` and `62.45/50.50`).
4. **Phase D (48-Hour Unencumbered Continuous Telemetry Loop):**
   - Start a clean, zero-downtime recurring benchmark job (capped disk budget, isolated temp dirs, zero restarts of `t3code.service`, respecting `Pause`/`DesktopLocked` automatically) that continuously logs CUA task pass rates, unfiltered-web obstacle drift (detecting when NYT/BBC/SPIEGEL/Wikimedia change consent walls!), predictive prefetch hit rates, and `v10` replay metrics into SQLite + VictoriaLogs over the next 48 hours.
