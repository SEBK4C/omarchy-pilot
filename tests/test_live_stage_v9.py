"""
Unit tests for the v9_broadcast_prime live-stage policies.

Covers slide-spec parsing, primary-guest extraction, the v9 chapter policy (anti-over-split, near-duplicate
merging, fast quantitative-bet pivots), contiguous subtitle windows, edge-verifier repair wiring, and the
research agent's anti-starvation and `unfiltered_web` inheritance. Two end-to-end simulations drive the real
`run_slides_agent` loop with a fake clock, gate, stage and LLM so the wiring itself is checked, and the same
run on v8 proves older strategies stay reproducible.
"""
from __future__ import annotations

import json
import pathlib
import re
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
from PIL import Image

from bench.live_stage import research_agent, slides_agent
from bench.live_stage.bus import read_bus_events
from bench.live_stage.prompts import STRATEGIES, V8_BROADCAST_ZENITH, V9_BROADCAST_PRIME, load_strategy
from bench.live_stage.research_agent import _lookup_decision, _resolve_unfiltered_web
from bench.live_stage.slides_agent import (
    _apply_edge_verdicts,
    _build_edge_items,
    _chapter_open_start,
    _extract_primary_guest,
    _is_near_duplicate,
    _new_quant_figures,
    _normalize_edge_verdicts,
    _parse_slide_spec,
    _prime_chapter_policy,
    _prime_gate_action,
    _quant_bet_pivot,
    _takeaway_overlap,
    _verify_and_repair_edges,
    _with_subtitle_end,
)
from bench.live_stage.transcript_clock import EpisodeSpec, format_mmss
from omarchy_pilot.excalidraw_bridge import SlideEdge, SlideNode, SlideSpec


def _parse(raw: Any) -> SlideSpec:
    return _parse_slide_spec(
        raw, slide_id="s1", slide_num=1, subtitle="00:00–00:30 · Slide 1", fallback_archetype="dialectic", max_nodes=6
    )


def _spec(
    title: str = "Backpropagation Learning",
    *,
    archetype: str = "dialectic",
    takeaway: str = "",
    hero_stat: str = "",
    nodes: list[SlideNode] | None = None,
    edges: list[SlideEdge] | None = None,
) -> SlideSpec:
    return SlideSpec(
        slide_id="s1",
        slide_num=1,
        title=title,
        archetype=archetype,
        takeaway=takeaway,
        hero_stat=hero_stat,
        nodes=nodes if nodes is not None else [
            SlideNode("n1", "Gradient signal", "claim"),
            SlideNode("n2", "Weight update", "mechanism"),
            SlideNode("n3", "Error surface", "evidence"),
        ],
        edges=edges or [],
    )


# --------------------------------------------------------------------------------------------- strategy


def test_v9_strategy_registered_and_tuned() -> None:
    cfg = load_strategy("v9_broadcast_prime")
    assert cfg is STRATEGIES["v9_broadcast_prime"] is V9_BROADCAST_PRIME
    assert cfg.poll_interval_video_s == 14.0
    assert cfg.min_slide_dwell_video_s == 32.0
    assert cfg.research_cooldown_video_s == 12.0
    assert cfg.cutoffs["needs_lookup"] == 0.30
    assert cfg.cutoffs["topic_shifted"] == 0.44
    # Every other cutoff is inherited unchanged, and v8 itself is untouched.
    for k, v in V8_BROADCAST_ZENITH.cutoffs.items():
        if k not in ("needs_lookup", "topic_shifted"):
            assert cfg.cutoffs[k] == v
    assert V8_BROADCAST_ZENITH.cutoffs["needs_lookup"] == 0.40
    assert cfg.research_system_prompt == V8_BROADCAST_ZENITH.research_system_prompt


def test_v9_slides_prompt_appends_rules_24_to_27() -> None:
    p = V9_BROADCAST_PRIME.slides_system_prompt
    assert p.startswith(V8_BROADCAST_ZENITH.slides_system_prompt)
    added = p[len(V8_BROADCAST_ZENITH.slides_system_prompt):]
    for n, key in ((24, "SUBJECT FIDELITY"), (25, "FULL NUMERIC TRAJECTORY"),
                   (26, "HOST QUESTIONS VS GUEST EVIDENCE"), (27, "CHECK EVERY ARROW")):
        assert f"{n}. {key}" in added
    assert "Host asks:" in added
    # No episode hardcoding: no show names or specific guests in the new rules.
    for banned in ("Hinton", "Bartlett", "Diary", "All-In", "Dwarkesh", "Sutton", "Huberman"):
        assert banned not in added


# ------------------------------------------------------------------------------------- _parse_slide_spec


SPEC_DICT = {
    "title": "Digital vs Biological Learning",
    "archetype": "comparison_matrix",
    "takeaway": "Digital copies share weights instantly.",
    "nodes": [
        {"id": "a", "label": "Digital Intelligence", "role": "claim", "lane": "left"},
        {"id": "b", "label": "Biological Intelligence", "role": "claim", "lane": "right"},
    ],
    "edges": [{"src": "a", "dst": "b", "relation": "outperforms", "label": "outperforms"}],
}


def test_parse_slide_spec_dict() -> None:
    s = _parse(SPEC_DICT)
    assert s.title == "Digital vs Biological Learning"
    assert s.archetype == "comparison_matrix"
    assert [n.id for n in s.nodes] == ["a", "b"]
    assert [(e.src, e.dst, e.relation) for e in s.edges] == [("a", "b", "outperforms")]


def test_parse_slide_spec_one_element_list() -> None:
    s = _parse([SPEC_DICT])
    assert s.title == "Digital vs Biological Learning"
    assert len(s.nodes) == 2 and len(s.edges) == 1


def test_parse_slide_spec_list_of_specs_takes_first_even_without_nodes_key_first() -> None:
    s = _parse([{"title": "Only Title", "takeaway": "x"}, SPEC_DICT])
    assert s.title == "Only Title"
    assert s.nodes == []  # spec-shaped but empty; the caller skips empty specs


def test_parse_slide_spec_bare_node_list() -> None:
    s = _parse([{"id": "n1", "label": "Claim A"}, {"id": "n2", "label": "Claim B", "role": "Objection"}, "junk"])
    assert [n.label for n in s.nodes] == ["Claim A", "Claim B"]
    assert s.nodes[1].role == "objection"
    assert s.title == "Topic 1"
    assert s.archetype == "dialectic"


@pytest.mark.parametrize("raw", [None, 42, "a string", 3.5, True])
def test_parse_slide_spec_invalid_scalar(raw: Any) -> None:
    s = _parse(raw)
    assert s.nodes == [] and s.edges == []
    assert s.title == "Topic 1"


def test_parse_slide_spec_non_list_nodes_and_edges_are_ignored() -> None:
    s = _parse({"title": "T", "nodes": "not a list", "edges": {"src": "a"}})
    assert s.nodes == [] and s.edges == []


# -------------------------------------------------------------------------------- _extract_primary_guest


@pytest.mark.parametrize(
    ("hint", "expected"),
    [
        # Host & guest interviews (DOAC, Lex) -> the guest, even with commas inside the role parenthetical.
        ("Steven Bartlett (host) & Geoffrey Hinton (guest)", "Geoffrey Hinton"),
        ("Steven Bartlett (Host) & Geoffrey Hinton (Guest, AI Pioneer)", "Geoffrey Hinton"),
        ("Lex Fridman (Host) & Andrej Karpathy (Guest, ex-Tesla AI Director, OpenAI founding member)", "Andrej Karpathy"),
        ("Ben Gilbert & David Rosenthal (Hosts) & Jensen Huang (Guest, NVIDIA CEO)", "Jensen Huang"),
        # Solo lecturers / narrators -> that speaker.
        ("Andrew Huberman", "Andrew Huberman"),
        ("Derek Muller", "Derek Muller"),
        ("Andrew Huberman (Host, Stanford Neuroscientist) — solo episode", "Andrew Huberman"),
        ("Derek Muller (Host, Veritasium) & physicist interviewees (narrated documentary)", "Derek Muller"),
        # Multi-panel and unmarked 1v1 debates -> "" so every speaker tag stays visible.
        ("Chamath Palihapitiya, David Sacks, Jason Calacanis & David Friedberg (Hosts)", ""),
        ("Chamath Palihapitiya, David Sacks, Jason Calacanis and David Friedberg", ""),
        ("Dwarkesh Patel & Richard Sutton", ""),
        ("Dwarkesh Patel vs Richard Sutton", ""),
        ("Dwarkesh Patel and Richard Sutton", ""),
        ("Alice Smith (guest) & Bob Jones (guest)", ""),
        ("", ""),
    ],
)
def test_extract_primary_guest(hint: str, expected: str) -> None:
    assert _extract_primary_guest(hint) == expected


# ------------------------------------------------------------------------------------ overlap helpers


def test_takeaway_overlap() -> None:
    assert _takeaway_overlap("", "anything here") == 0.0
    assert _takeaway_overlap("Backprop needs global error signals", "Backprop needs global error signals") == 1.0
    assert _takeaway_overlap("Brains learn locally", "Regulation lags behind capability") == 0.0
    # Short words (<4 chars) never count.
    assert _takeaway_overlap("AI is big", "AI is new") == 0.0


def test_near_duplicate_detection() -> None:
    active = _spec("Backpropagation Learning Mechanism", takeaway="Gradients flow backward through layers")
    assert _is_near_duplicate(active, _spec("Backpropagation Learning Explained"))
    assert _is_near_duplicate(active, _spec("Totally Different", takeaway="Gradients flow backward through layers"))
    assert not _is_near_duplicate(active, _spec("Superintelligence Timeline Odds", takeaway="Experts disagree"))
    # Stop-word-only titles must not count as a full match.
    assert not _is_near_duplicate(_spec("AI"), _spec("The AI"))


# ------------------------------------------------------------------------------- quantitative-bet trigger


def test_new_quant_figures_detects_unseen_figures_only() -> None:
    active = _spec(hero_stat="", nodes=[SlideNode("n1", "Capex $100B", "stat")])
    window = (
        "[01:02] spending went from $100B to $300B and soon $600 billion\n"
        "[01:10] I put the odds at 10 to 20 percent, maybe 15%"
    )
    figs = _new_quant_figures(active, window)
    assert "$100B" not in figs  # already on the slide
    assert "$600 billion" in figs
    assert any(re.match(r"10 to 20 percent", f) for f in figs)
    assert "15%" in figs
    # Timestamps are never mistaken for figures.
    assert not any(f.startswith("01") for f in figs)


def test_new_quant_figures_ignores_certainty_idiom_and_plain_numbers() -> None:
    active = _spec()
    assert _new_quant_figures(active, "I'm 100% sure, I have 3 kids and 2 dogs") == []
    assert _new_quant_figures(active, "about 7 billion people") == ["7 billion"]


def test_quant_bet_pivot_guards() -> None:
    window = "the risk is 10-20% over the next decade"
    assert _quant_bet_pivot(_spec(), window, dwell_s=17.9) == []
    assert _quant_bet_pivot(_spec(), window, dwell_s=18.0) == ["10-20%"]
    assert _quant_bet_pivot(_spec(archetype="stat_spotlight"), window, dwell_s=40.0) == []
    assert _quant_bet_pivot(_spec(hero_stat="10–20%"), window, dwell_s=40.0) == []
    assert _quant_bet_pivot(None, window, dwell_s=40.0) == []


# ----------------------------------------------------------------------------------- v9 gate policy


def _gate(action: str, active: SlideSpec | None, *, dwell: float, p_shift: float, text: str = "plain talk") -> tuple:
    return _prime_gate_action(
        action, active, dwell_s=dwell, p_topic_shifted=p_shift, new_utterance=text, min_dwell_s=32.0, max_nodes=6
    )


def test_v9_anti_oversplit_downgrades_weak_early_shift() -> None:
    a = _spec()
    assert _gate("new_slide", a, dwell=20.0, p_shift=0.30)[:2] == ("update_slide", "anti_oversplit")
    # Strong shift but still inside the minimum dwell -> min_dwell keeps the chapter.
    assert _gate("new_slide", a, dwell=20.0, p_shift=0.80)[:2] == ("update_slide", "min_dwell")
    # After the dwell the gate's new_slide stands.
    assert _gate("new_slide", a, dwell=33.0, p_shift=0.80)[:2] == ("new_slide", "")
    # Weak shift past 32s is no longer an "early" split.
    assert _gate("new_slide", a, dwell=33.0, p_shift=0.30)[:2] == ("new_slide", "")
    # A full slide may split before the minimum dwell when the shift is real.
    full = _spec(nodes=[SlideNode(f"n{i}", f"Node {i}") for i in range(6)])
    assert _gate("new_slide", full, dwell=20.0, p_shift=0.80)[:2] == ("new_slide", "")
    # The opening slide is never downgraded.
    assert _gate("new_slide", None, dwell=0.0, p_shift=0.0)[:2] == ("new_slide", "")


def test_v9_completed_chapter_still_advances() -> None:
    a = _spec(nodes=[SlideNode(f"n{i}", f"Node {i}") for i in range(4)])
    assert _gate("update_slide", a, dwell=64.0, p_shift=0.34)[:2] == ("new_slide", "chapter_complete")
    assert _gate("update_slide", a, dwell=63.0, p_shift=0.90)[:2] == ("update_slide", "")


def test_v9_quant_bet_pivot_overrides_dwell_and_oversplit() -> None:
    a = _spec()
    text = "[02:10] he thinks there's a 10 to 20 percent chance this wipes us out"
    action, reason, figs = _gate("update_slide", a, dwell=19.0, p_shift=0.10, text=text)
    assert (action, reason) == ("new_slide", "quant_bet") and figs == ["10 to 20 percent"]
    action, reason, _ = _gate("new_slide", a, dwell=19.0, p_shift=0.10, text=text)
    assert (action, reason) == ("new_slide", "quant_bet")
    # Never resurrects a gate "skip", and never fires before 18s.
    assert _gate("skip", a, dwell=40.0, p_shift=0.10, text=text)[0] == "skip"
    assert _gate("update_slide", a, dwell=12.0, p_shift=0.10, text=text)[0] == "update_slide"


def test_v9_near_duplicate_new_slide_merges() -> None:
    active = _spec("Backpropagation Learning Mechanism", takeaway="Gradients flow backward through every layer")
    dup = _spec("Backpropagation Learning Details", takeaway="Something else entirely here")
    kw = dict(action="new_slide", p_topic_shifted=0.9, quant_pivot=False)
    assert _prime_chapter_policy(active, dup, 35.0, **kw) == "merge"
    # Past 42s a similar-looking chapter may stand on its own.
    assert _prime_chapter_policy(active, dup, 42.0, **kw) == "split"
    # A quantitative-bet pivot is never merged away.
    assert _prime_chapter_policy(active, dup, 35.0, **{**kw, "quant_pivot": True}) == "split"
    other = _spec("Superintelligence Timeline Odds", takeaway="Nobody really knows when")
    assert _prime_chapter_policy(active, other, 35.0, **kw) == "split"


def test_v9_update_policy_blocks_early_weak_or_duplicate_promotion() -> None:
    active = _spec("Backpropagation Learning", nodes=[SlideNode(f"n{i}", f"Gradient part {i}") for i in range(4)])
    draft = _spec("Superintelligence Timeline", nodes=[SlideNode(f"n{i}", f"Timeline item {i}") for i in range(4)])
    kw = dict(action="update_slide", quant_pivot=False)
    # v8 would promote at 30s; v9 keeps it when the shift evidence is weak before 32s.
    assert slides_agent._zenith_chapter_policy(active, draft, 30.5) == "promote"
    assert _prime_chapter_policy(active, draft, 30.5, p_topic_shifted=0.20, **kw) == "keep"
    assert _prime_chapter_policy(active, draft, 30.5, p_topic_shifted=0.60, **kw) == "promote"
    # Same takeaway -> a duplicate, so no promotion before 42s.
    active.takeaway = draft.takeaway = "Timelines shrink as compute scales"
    assert _prime_chapter_policy(active, draft, 36.0, p_topic_shifted=0.60, **kw) == "keep"
    # Locking stays v8-identical.
    same = _spec("Backpropagation Learning Rule", archetype="causal_chain")
    assert _prime_chapter_policy(active, same, 10.0, p_topic_shifted=0.1, **kw) == "lock"


# ----------------------------------------------------------------------------- subtitle contiguity


def test_chapter_open_start() -> None:
    assert _chapter_open_start(28.0, 42.0, prime=True, has_active=True) == 42.0
    assert _chapter_open_start(0.0, 4.0, prime=True, has_active=False) == 0.0  # first chapter
    assert _chapter_open_start(28.0, 42.0, prime=False, has_active=True) == 28.0  # v1-v8 unchanged


def test_v9_subtitle_windows_are_contiguous_and_non_overlapping() -> None:
    # Simulate opens at these ticks; the last update of each chapter happened 14s before the next open.
    opens = [0.0, 46.0, 104.0, 150.0]
    end_t = 190.0
    subs: list[str] = []
    for i, t in enumerate(opens):
        win_start = max(0.0, t - 14.0)
        start = _chapter_open_start(win_start, t, prime=True, has_active=i > 0)
        sub = f"{format_mmss(start)}–{format_mmss(t)} · Slide {i + 1} · Guest"
        if subs:
            subs[-1] = _with_subtitle_end(subs[-1], t)  # previous chapter's final capture
        subs.append(sub)
    subs[-1] = _with_subtitle_end(subs[-1], end_t)
    ranges = [re.match(r"(\d\d:\d\d)–(\d\d:\d\d)", s).groups() for s in subs]
    assert ranges == [("00:00", "00:46"), ("00:46", "01:44"), ("01:44", "02:30"), ("02:30", "03:10")]
    for (_, prev_end), (next_start, _) in zip(ranges, ranges[1:]):
        assert prev_end == next_start


# -------------------------------------------------------------------------------- edge verification


def _edge_spec() -> SlideSpec:
    return _spec(
        nodes=[
            SlideNode("bio", "Biological Intelligence"),
            SlideNode("dig", "Digital Intelligence"),
            SlideNode("ev", "Weight sharing"),
        ],
        edges=[
            SlideEdge("bio", "dig", "outperforms", "outperforms"),
            SlideEdge("ev", "dig", "supports", ""),
            SlideEdge("ev", "bio", "contrasts", "differs"),
        ],
    )


def test_build_edge_items_reads_as_sentences() -> None:
    items = _build_edge_items(_edge_spec())
    assert items[0] == {"id": "e0", "src_label": "Biological Intelligence", "label": "outperforms",
                        "dst_label": "Digital Intelligence"}
    assert items[1]["label"] == "supports"  # falls back to relation when the label is empty


def test_reversed_edge_is_flipped() -> None:
    s = _edge_spec()
    n = _apply_edge_verdicts(s, {"e0": ("reversed", 0.80)})
    assert n == 1
    assert (s.edges[0].src, s.edges[0].dst) == ("dig", "bio")
    # Below the 0.55 confidence floor nothing changes.
    s2 = _edge_spec()
    assert _apply_edge_verdicts(s2, {"e0": ("reversed", 0.50)}) == 0
    assert s2.edges[0].src == "bio"


def test_unsupported_assertive_edge_is_dropped_when_others_remain() -> None:
    s = _edge_spec()
    n = _apply_edge_verdicts(s, {"e1": ("unsupported", 0.70), "e2": ("unsupported", 0.99)})
    assert n == 1  # e2 is 'contrasts' (not assertive) and stays
    assert [(e.src, e.dst, e.relation) for e in s.edges] == [("bio", "dig", "outperforms"), ("ev", "bio", "contrasts")]
    s2 = _edge_spec()
    assert _apply_edge_verdicts(s2, {"e1": ("unsupported", 0.60)}) == 0  # below 0.65


def test_unsupported_sole_edge_is_relabeled_not_dropped() -> None:
    s = _spec(nodes=[SlideNode("a", "A"), SlideNode("b", "B")], edges=[SlideEdge("a", "b", "causes", "drives")])
    assert _apply_edge_verdicts(s, {"e0": ("unsupported", 0.9)}) == 1
    assert len(s.edges) == 1 and (s.edges[0].relation, s.edges[0].label) == ("contrasts", "contrasts")


def test_unsupported_never_drops_every_edge() -> None:
    s = _spec(nodes=[SlideNode("a", "A"), SlideNode("b", "B"), SlideNode("c", "C")],
              edges=[SlideEdge("a", "b", "causes", "x"), SlideEdge("b", "c", "supports", "y")])
    assert _apply_edge_verdicts(s, {"e0": ("unsupported", 0.9), "e1": ("unsupported", 0.9)}) == 2
    assert len(s.edges) == 1 and s.edges[0].relation == "contrasts"


@pytest.mark.parametrize(
    "result",
    [
        {"e0": {"verdict": "reversed", "confidence": 0.9}},
        {"e0": "reversed"},
        {"e0": ("reversed", 0.9)},
        [{"id": "e0", "verdict": "reversed", "confidence": 0.9}],
        [{"edge_id": "e0", "choice": "Reversed", "conf": 0.9}],
        [SimpleNamespace(id="e0", verdict="reversed", confidence=0.9)],
        {"verdicts": [{"id": "e0", "verdict": "reversed", "confidence": 0.9}]},
        SimpleNamespace(answers={"e0": {"verdict": "reversed", "confidence": 0.9}}),
    ],
)
def test_normalize_edge_verdicts_shapes(result: Any) -> None:
    assert _normalize_edge_verdicts(result)["e0"][0] == "reversed"


def test_verify_and_repair_edges_wiring_and_safety() -> None:
    calls: list[tuple] = []

    class Gate:
        def verify_slide_edges(self, transcript_window: str, edges: list[dict[str, str]]) -> dict[str, Any]:
            calls.append((transcript_window, edges))
            return {"e0": {"verdict": "reversed", "confidence": 0.9}, "e1": {"verdict": "unsupported", "confidence": 0.8}}

    s = _edge_spec()
    assert _verify_and_repair_edges(Gate(), s, "speech", {"x": 1.0}) == 2
    assert calls[0][0] == "speech" and [e["id"] for e in calls[0][1]] == ["e0", "e1", "e2"]
    assert [(e.src, e.dst) for e in s.edges] == [("dig", "bio"), ("ev", "bio")]

    class Boom:
        def verify_slide_edges(self, *a: Any, **k: Any) -> Any:
            raise RuntimeError("decision model down")

    s2 = _edge_spec()
    assert _verify_and_repair_edges(Boom(), s2, "speech", {}) == 0
    assert _verify_and_repair_edges(object(), s2, "speech", {}) == 0  # sibling API not landed yet
    assert [(e.src, e.dst) for e in s2.edges] == [(e.src, e.dst) for e in _edge_spec().edges]


# ----------------------------------------------------------------------------- research anti-starvation


def _decide(gen: int, action: str, p: float, *, shifted: bool = False, since: float = 0.0, cooldown: bool = True):
    return _lookup_decision(
        gen=gen, gate_action=action, p_needs_lookup=p, slide_shifted=shifted, cooldown_ok=cooldown,
        since_pane_change_s=since,
    )


def test_research_v9_slide_shift_floor_is_010() -> None:
    assert _decide(9, "skip", 0.12, shifted=True) == (True, "slide_shift")
    assert _decide(9, "skip", 0.09, shifted=True) == (False, "low_signal")  # pure banter
    # v8 keeps the 0.30 floor on a new chapter (reproducible).
    assert _decide(8, "skip", 0.12, shifted=True) == (False, "low_signal")
    assert _decide(8, "skip", 0.31, shifted=True) == (True, "slide_shift")


def test_research_v9_staleness_valve() -> None:
    assert _decide(9, "skip", 0.15, since=50.0) == (True, "staleness")
    assert _decide(9, "skip", 0.15, since=49.9) == (False, "no_signal")
    assert _decide(9, "skip", 0.13, since=80.0) == (False, "no_signal")
    assert _decide(8, "skip", 0.50, since=500.0) == (False, "no_signal")


def test_research_gate_path_and_cooldown() -> None:
    for gen in (7, 8, 9):
        assert _decide(gen, "lookup", 0.31) == (True, "gate")
        assert _decide(gen, "lookup", 0.25) == (False, "low_signal")
        assert _decide(gen, "lookup", 0.9, cooldown=False) == (False, "cooldown")
    assert _decide(9, "skip", 0.9, shifted=True, since=99.0, cooldown=False) == (False, "cooldown")


def test_resolve_unfiltered_web() -> None:
    assert _resolve_unfiltered_web(False, {"unfiltered_web": True}) is True
    assert _resolve_unfiltered_web(True, {"unfiltered_web": False}) is True
    assert _resolve_unfiltered_web(False, {}) is False
    assert _resolve_unfiltered_web(False, None) is False


def _fake_episode(**kw: Any) -> EpisodeSpec:
    base = dict(
        episode_id="fake", name="Fake Show", youtube_id="FAKEID00000",
        speaker_hint="Steven Bartlett (Host) & Geoffrey Hinton (Guest, AI Pioneer)", start_s=0.0, end_s=100.0,
    )
    return EpisodeSpec(**{**base, **kw})


def _research_stage() -> mock.MagicMock:
    st = mock.MagicMock()
    st.navigate_wikipedia.return_value = {}
    return st


def test_research_agent_inherits_unfiltered_web_from_clock(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "clock.json").write_text(json.dumps(
        {"ready": True, "done": True, "start_s": 0.0, "currentTime": 0.0, "unfiltered_web": True}
    ))
    order: list[str] = []
    nav = mock.MagicMock()
    nav_cls = mock.MagicMock()
    nav_cls.for_stage.side_effect = lambda *a, **k: order.append("for_stage") or nav

    real_read = research_agent.read_json_safe

    def tracking_read(p: pathlib.Path) -> Any:
        order.append("clock")
        return real_read(p)

    monkeypatch.setattr(research_agent, "EPISODES", {"fake": _fake_episode()})
    monkeypatch.setattr(research_agent, "load_transcript_segments", lambda _yid: [])
    monkeypatch.setattr(research_agent, "build_whole_video_digest", lambda *a, **k: {})
    monkeypatch.setattr(research_agent, "GeminiDecisionGateClient", mock.MagicMock)
    monkeypatch.setattr(research_agent, "OmarchyBroadcastStage", lambda host: _research_stage())
    monkeypatch.setattr(research_agent, "MultiSourceNavigator", nav_cls)
    monkeypatch.setattr(research_agent, "fetch_wikipedia_grounding", lambda _t: None)
    monkeypatch.setattr(research_agent, "read_json_safe", tracking_read)

    summary = research_agent.run_research_agent(
        run_dir=tmp_path, episode_id="fake", strategy_ref="v9_broadcast_prime", host="x", unfiltered_web=False
    )
    assert summary["unfiltered_web"] is True
    assert nav_cls.for_stage.call_count == 1
    assert order.index("clock") < order.index("for_stage")  # navigator is built only after clock.json
    nav.handler.dismiss_or_backtrack.assert_called_once()


def test_research_agent_stays_clean_without_flag(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "clock.json").write_text(json.dumps({"ready": True, "done": True, "start_s": 0.0}))
    nav_cls = mock.MagicMock()
    monkeypatch.setattr(research_agent, "EPISODES", {"fake": _fake_episode()})
    monkeypatch.setattr(research_agent, "load_transcript_segments", lambda _yid: [])
    monkeypatch.setattr(research_agent, "build_whole_video_digest", lambda *a, **k: {})
    monkeypatch.setattr(research_agent, "GeminiDecisionGateClient", mock.MagicMock)
    monkeypatch.setattr(research_agent, "OmarchyBroadcastStage", lambda host: _research_stage())
    monkeypatch.setattr(research_agent, "MultiSourceNavigator", nav_cls)
    monkeypatch.setattr(research_agent, "fetch_wikipedia_grounding", lambda _t: None)
    summary = research_agent.run_research_agent(
        run_dir=tmp_path, episode_id="fake", strategy_ref="v9_broadcast_prime", host="x"
    )
    assert summary["unfiltered_web"] is False
    nav_cls.for_stage.assert_not_called()


# ---------------------------------------------------------- end-to-end simulated slides-agent runs (fakes)


_CHAPTER_TOPICS = ["Backpropagation Gradient", "Superintelligence Timeline", "Regulation Policy", "Labour Market"]


class _FakeExcal:
    def __init__(self, accepts_guest: bool) -> None:
        self.calls: list[dict[str, Any]] = []
        self.accepts_guest = accepts_guest

    def wait_ready(self, timeout_s: float = 0.0) -> bool:
        return True

    def _record(self, spec: SlideSpec, **kw: Any) -> dict[str, Any]:
        self.calls.append({"slide_id": spec.slide_id, "subtitle": spec.subtitle, **kw})
        return {"ok": True, "geometry": {"overlap_pairs": 0, "arrow_box_crossings": 0, "arrow_arrow_crossings": 0,
                                         "arrowhead_collisions": 0, "frame_overflows": 0}}


class _GuestExcal(_FakeExcal):
    def upsert_slide(self, spec: SlideSpec, *, focus: bool = True, animate: bool = True, primary_guest: str = "") -> dict:
        return self._record(spec, animate=animate, primary_guest=primary_guest)


class _LegacyExcal(_FakeExcal):
    def upsert_slide(self, spec: SlideSpec, *, focus: bool = True, animate: bool = True) -> dict:
        return self._record(spec, animate=animate)


class _FakeStage:
    def __init__(self, excal: _FakeExcal, png: pathlib.Path) -> None:
        self.excal = excal
        self.png = png
        self.ready_calls: list[float] = []

    def ensure_youtube_frame_ready_for_capture(self, t: float, *, video_url: str, playback_rate: float = 2.0) -> dict:
        self.ready_calls.append(t)
        return {"ready": True}

    def capture_stage_bundle(self, shots_dir: pathlib.Path, tag: str) -> dict:
        return {"paths": {"excalidraw": str(self.png), "full": str(self.png)}}


class _FakeGate:
    def __init__(self, with_verifier: bool) -> None:
        self.verify_calls = 0
        if with_verifier:
            self.verify_slide_edges = self._verify  # type: ignore[attr-defined]

    def evaluate_dialectic(self, *, current_slide_title: str, **_: Any) -> Any:
        action = "new_slide"  # a trigger-happy gate: v9 policy must still keep chapters intact
        return SimpleNamespace(action=action, latency_ms=1.0, answers={
            "p_substance": 0.9, "p_topic_shifted": 0.9, "archetype": "dialectic"})

    def evaluate_visual_hygiene(self, *_a: Any, **_k: Any) -> Any:
        return SimpleNamespace(action="pass", latency_ms=1.0, answers={})

    def _verify(self, transcript_window: str, edges: list[dict[str, str]], **_: Any) -> Any:
        self.verify_calls += 1
        return [{"id": e["id"], "verdict": "reversed", "confidence": 0.9} for e in edges]


def _run_sim(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    strategy: str,
    *,
    excal: _FakeExcal,
    gate: _FakeGate,
    ticks: list[float],
    end_t: float,
    duplicate_chapter_two: bool = False,
) -> tuple[dict[str, Any], _FakeStage]:
    png = tmp_path / "blank.png"
    Image.new("RGB", (8, 8), "white").save(png)
    stage = _FakeStage(excal, png)
    segments = [
        {"start": float(t), "dur": 1.0, "text": f"the speaker keeps explaining the learning mechanism in detail {t}"}
        for t in range(0, int(end_t) + 4)
    ]
    clocks = [{"ready": True, "done": False, "start_s": 0.0, "currentTime": 0.0}]
    clocks += [{"ready": True, "done": False, "start_s": 0.0, "currentTime": t} for t in ticks]
    clocks += [{"ready": True, "done": True, "start_s": 0.0, "currentTime": end_t}]
    it = iter(clocks)

    def fake_clock(_p: pathlib.Path) -> dict[str, Any]:
        return next(it, clocks[-1])

    def fake_llm(*, user_prompt: str, **_: Any) -> tuple[dict[str, Any], float]:
        m = re.search(r"(CREATE NEW|UPDATE EXISTING) SLIDE #(\d+)", user_prompt)
        num = int(m.group(2))
        if duplicate_chapter_two and m.group(1) == "CREATE NEW" and num == 2:
            num = 1  # the LLM restates chapter 1 under a "new" slide
        topic = _CHAPTER_TOPICS[(num - 1) % len(_CHAPTER_TOPICS)]
        return {
            "title": topic,
            "archetype": "dialectic",
            "takeaway": f"{topic} explained by the guest",
            "nodes": [
                {"id": "n1", "label": f"{topic} cause", "role": "claim"},
                {"id": "n2", "label": f"{topic} effect", "role": "evidence"},
                {"id": "n3", "label": f"{topic} caveat", "role": "objection"},
            ],
            "edges": [{"src": "n1", "dst": "n2", "relation": "causes", "label": "drives"}],
        }, 5.0

    monkeypatch.setattr(slides_agent, "EPISODES", {"fake": _fake_episode(end_s=end_t)})
    monkeypatch.setattr(slides_agent, "load_transcript_segments", lambda _yid: segments)
    monkeypatch.setattr(slides_agent, "build_whole_video_digest", lambda *a, **k: {"attribution": "Geoffrey Hinton"})
    monkeypatch.setattr(slides_agent, "GeminiDecisionGateClient", lambda: gate)
    monkeypatch.setattr(slides_agent, "OmarchyBroadcastStage", lambda host: stage)
    monkeypatch.setattr(slides_agent, "read_json_safe", fake_clock)
    monkeypatch.setattr(slides_agent, "call_fast_json", fake_llm)
    monkeypatch.setattr(slides_agent.time, "sleep", lambda _s: None)
    summary = slides_agent.run_slides_agent(run_dir=tmp_path, episode_id="fake", strategy_ref=strategy, host="x")
    return summary, stage


def _subtitle_range(sub: str) -> tuple[str, str]:
    return re.match(r"(\d\d:\d\d)–(\d\d:\d\d)", sub).groups()  # type: ignore[union-attr]


TICKS = [0.0, 14.0, 28.0, 42.0, 56.0, 70.0, 84.0, 98.0]


def test_e2e_v9_contiguous_chapters_edge_repair_and_primary_guest(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    excal, gate = _GuestExcal(accepts_guest=True), _FakeGate(with_verifier=True)
    summary, stage = _run_sim(tmp_path, monkeypatch, "v9_broadcast_prime", excal=excal, gate=gate,
                              ticks=TICKS, end_t=100.0)
    canon = summary["canonical_slides"]
    # The gate shouts new_slide every tick; v9 keeps each chapter >= 32s: opens at 0, 42, 84.
    assert [c["title"] for c in canon] == _CHAPTER_TOPICS[:3]
    ranges = [_subtitle_range(c["spec"]["subtitle"]) for c in canon]
    assert ranges == [("00:00", "00:42"), ("00:42", "01:24"), ("01:24", "01:40")]
    for (_, end), (start, _) in zip(ranges, ranges[1:]):
        assert end == start  # contiguous, never overlapping
    # Every LLM spec went through the edge verifier and the reversed arrow was flipped.
    assert gate.verify_calls == summary["total_updates"] == 8
    assert summary["edge_repairs"] == 8
    assert all(c["spec"]["edges"][0]["src"] == "n2" for c in canon)
    # primary_guest reaches the bridge on every upsert (animated updates and final subtitle refreshes).
    assert summary["primary_guest"] == "Geoffrey Hinton"
    assert excal.calls and all(c["primary_guest"] == "Geoffrey Hinton" for c in excal.calls)
    # Each canonical final capture checked the live video frame first.
    assert stage.ready_calls == [42.0, 84.0, 100.0]
    assert summary["chapter_policy_events"].get("min_dwell", 0) >= 4
    on_disk = json.loads((tmp_path / "slides_summary.json").read_text())
    assert on_disk["edge_repairs"] == 8
    assert [e["slide_num"] for e in read_bus_events(tmp_path, kind="slide_update")] == [1, 1, 1, 2, 2, 2, 3, 3]


def test_e2e_v9_near_duplicate_new_slide_is_merged(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    excal, gate = _LegacyExcal(accepts_guest=False), _FakeGate(with_verifier=False)
    summary, _ = _run_sim(tmp_path, monkeypatch, "v9_broadcast_prime", excal=excal, gate=gate,
                          ticks=[0.0, 20.0, 36.0, 50.0], end_t=52.0, duplicate_chapter_two=True)
    # t=36: gate says new_slide past the 32s dwell, but the draft restates chapter 1 -> merged as an update.
    # t=50: the same restatement after 42s is allowed to stand as its own chapter.
    assert summary["chapter_policy_events"].get("near_duplicate_merge") == 1
    assert [e["slide_num"] for e in read_bus_events(tmp_path, kind="slide_update")] == [1, 1, 1, 2]
    assert summary["unique_slides"] == 2
    assert summary["edge_repairs"] == 0  # no verifier on this gate: never crashes, never repairs
    assert all("primary_guest" not in c for c in excal.calls)  # legacy bridge signature still works


def test_e2e_v8_is_unchanged(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    excal, gate = _GuestExcal(accepts_guest=True), _FakeGate(with_verifier=True)
    summary, _ = _run_sim(tmp_path, monkeypatch, "v8_broadcast_zenith", excal=excal, gate=gate,
                          ticks=TICKS, end_t=100.0)
    canon = summary["canonical_slides"]
    assert len(canon) == 3
    # v8 opens a chapter at the speech window (last update), so its subtitle still starts before the open tick.
    assert _subtitle_range(canon[1]["spec"]["subtitle"])[0] == "00:28"
    assert gate.verify_calls == 0 and summary["edge_repairs"] == 0
    assert all(c["primary_guest"] == "" for c in excal.calls)  # default, i.e. never passed on v8
    assert summary["primary_guest"] == ""
