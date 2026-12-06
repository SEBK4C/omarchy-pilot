"""
Unit tests for Omarchy Broadcast Stage, Excalidraw Live Slide Compiler, Decision Gates,
and Live Stage Multi-Agent Grounding & Namesake Guards.
"""
from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys
from dataclasses import replace
from unittest import mock

import pytest

from bench.live_stage.llm_client import _person_name_mismatch, fetch_wikipedia_grounding
from bench.live_stage.prompts import STRATEGIES, load_strategy
from bench.live_stage.slides_agent import _should_promote_chapter, _title_word_overlap, find_ungrounded_numbers
from omarchy_pilot.decision_gates import (
    DIALECTIC_QUESTIONS,
    RESEARCH_QUESTIONS,
    VISUAL_HYGIENE_QUESTIONS,
    GeminiDecisionGateClient,
)
from omarchy_pilot.excalidraw_bridge import (
    ExcalidrawLiveBridge,
    SAFE_LEFT,
    SAFE_RIGHT,
    SLIDE_STRIDE,
    SLIDE_W,
    SlideEdge,
    SlideNode,
    SlideSpec,
    _route_arrow_points,
    analyze_slide_geometry,
    compile_slide_elements,
    verify_slide_geometry,
)


def _sample_specs() -> list[SlideSpec]:
    return [
        SlideSpec(
            slide_id="s1",
            slide_num=1,
            title="Digital vs Biological Learning",
            archetype="comparison_matrix",
            subtitle="05:30–06:45 · Slide 1 · Geoffrey Hinton · Diary of a CEO",
            takeaway="AI uses backpropagation; real brain update rules stay unknown.",
            source_badge="Wiki: Backpropagation",
            nodes=[
                SlideNode("n1", "Bio Brain Learning", "claim", detail="Slow speech bandwidth", lane="left"),
                SlideNode("n2", "Unknown Update Rule", "claim", detail="Mechanism unclear", lane="left"),
                SlideNode("n3", "AI Neural Nets", "claim", detail="Instant weight copy", lane="right"),
                SlideNode("n4", "Backprop Verified", "claim", detail="Gradient updates", lane="right"),
            ],
            edges=[
                SlideEdge("n1", "n3", "contrasts", "differs"),
                SlideEdge("n2", "n4", "contrasts", "outperforms"),
                SlideEdge("n1", "n2", "causes", "drives"),
            ],
        ),
        SlideSpec(
            slide_id="s2",
            slide_num=2,
            title="Existential Risk Odds",
            archetype="stat_spotlight",
            subtitle="08:20–09:30 · Slide 2 · Geoffrey Hinton · Diary of a CEO",
            hero_stat="10–20%",
            hero_caption="Hinton's gut estimate of AI takeover",
            takeaway="Hinton rejects both zero-risk optimism and certain doom.",
            source_badge="Wiki: Existential risk from artificial intelligence",
            nodes=[
                SlideNode("n1", "LeCun: AI stays obedient", "claim", detail="Optimist (<1%)", speaker="Yann LeCun"),
                SlideNode("n2", "Yudkowsky: Certain doom", "objection", detail="Doomer (~100%)", speaker="Eliezer Yudkowsky"),
                SlideNode("n3", "Rejects both extremes", "synthesis", detail="Middle-ground odds", speaker="Geoffrey Hinton"),
            ],
            edges=[
                SlideEdge("n1", "n3", "contrasts", "optimist"),
                SlideEdge("n2", "n3", "contradicts", "doomer"),
                SlideEdge("n1", "n2", "contradicts", "opposes"),
            ],
        ),
        SlideSpec(
            slide_id="s3",
            slide_num=3,
            title="Two Kinds of AI Risk",
            archetype="dialectic",
            subtitle="07:06–08:15 · Slide 3 · Geoffrey Hinton · Diary of a CEO",
            takeaway="Human misuse and superintelligence demand distinct defenses.",
            nodes=[
                SlideNode("n1", "Human Misuse Risk", "claim", detail="Near-term harm", lane="left"),
                SlideNode("n2", "Disinfo & Cyber Attacks", "mechanism", lane="left"),
                SlideNode("n3", "Superintelligence Risk", "objection", detail="Existential threat", lane="right"),
                SlideNode("n4", "Loss of Human Control", "tension", lane="right"),
                SlideNode("n5", "Distinct Strategies Needed", "synthesis", lane="bottom"),
            ],
            edges=[
                SlideEdge("n1", "n2", "causes", "drives"),
                SlideEdge("n3", "n4", "causes", "triggers"),
                SlideEdge("n1", "n5", "synthesizes", "near-term"),
                SlideEdge("n3", "n5", "synthesizes", "existential"),
            ],
        ),
        SlideSpec(
            slide_id="s4",
            slide_num=4,
            title="How Neural Nets Learn",
            archetype="causal_chain",
            subtitle="06:00–06:30 · Slide 4 · Geoffrey Hinton",
            takeaway="Error gradients iteratively refine digital network weights.",
            nodes=[
                SlideNode("n1", "Prediction Error", "claim"),
                SlideNode("n2", "Gradient Signal", "mechanism"),
                SlideNode("n3", "Weight Updates", "evidence"),
                SlideNode("n4", "Rapid Scaling", "synthesis"),
            ],
            edges=[
                SlideEdge("n1", "n2", "causes", "drives"),
                SlideEdge("n2", "n3", "causes", "updates"),
                SlideEdge("n1", "n3", "supports", "feedback"),
            ],
        ),
        SlideSpec(
            slide_id="s5",
            slide_num=5,
            title="Sleep Banking Dynamics",
            archetype="concept_map",
            subtitle="14:40–15:30 · Slide 5 · Matthew Walker",
            takeaway="Pre-loading sleep builds reserve but is not a free lunch.",
            nodes=[
                SlideNode("n1", "Sleep Banking", "claim"),
                SlideNode("n2", "Pre-Load Rest", "mechanism"),
                SlideNode("n3", "Walter Reed Lab", "evidence"),
                SlideNode("n4", "Not a Free Lunch", "objection"),
            ],
            edges=[
                SlideEdge("n1", "n2", "causes", "uses"),
                SlideEdge("n1", "n3", "verifies", "studied"),
                SlideEdge("n1", "n4", "contradicts", "limits"),
            ],
        ),
    ]


@pytest.mark.parametrize("spec", _sample_specs(), ids=lambda s: s.archetype)
def test_all_five_archetypes_have_clean_geometry(spec: SlideSpec) -> None:
    elements = compile_slide_elements(spec, spec.slide_num - 1)
    geom = verify_slide_geometry(elements)
    assert geom["overlap_pairs"] == 0
    assert geom["frame_overflows"] == 0
    assert geom["label_frame_overflows"] == 0
    assert geom["arrow_label_collisions"] == 0
    assert geom["short_arrow_stubs"] == 0
    assert geom["arrow_box_crossings"] == 0
    assert geom["arrow_arrow_crossings"] == 0
    assert geom["clean_geometry"] is True
    edge_labels = {e["text"] for e in elements if e["id"].startswith("ag_albl_")}
    expected_labels = {edge.label for edge in spec.edges}
    if spec.hero_stat:
        expected_labels.add("anchors")
    assert edge_labels == expected_labels


def test_slide_frames_are_spaced_for_the_live_viewport() -> None:
    assert SLIDE_STRIDE >= 1800
    spec = _sample_specs()[0]
    frame = next(e for e in compile_slide_elements(spec, 1) if e["type"] == "frame")
    assert frame["x"] == SLIDE_STRIDE


@pytest.mark.parametrize("labels", [("generates", "triggers"), ("makes faster", "drives")])
def test_causal_chain_routes_between_adjacent_cards_on_one_horizontal_line(
    labels: tuple[str, str],
) -> None:
    spec = _sample_specs()[3]
    spec.nodes = spec.nodes[:3]
    spec.edges = [
        SlideEdge("n1", "n2", "causes", labels[0]),
        SlideEdge("n2", "n3", "causes", labels[1]),
    ]
    elements = compile_slide_elements(spec, 2)
    arrows = [e for e in elements if e["type"] == "arrow"]
    assert len(arrows) == 2
    for arrow in arrows:
        assert arrow["points"] == [[0, 0], [76.0, 0]]
    incoming, outgoing = arrows
    assert outgoing["y"] == incoming["y"]
    assert math.dist((incoming["x"] + 76.0, incoming["y"]), (outgoing["x"], outgoing["y"])) >= 16
    floating = [e for e in elements if e["id"].startswith("ag_albl_")]
    assert tuple(label["text"] for label in floating) == labels
    for label, arrow in zip(floating, arrows):
        assert label["containerId"] is None
        assert arrow["boundElements"] is None
        assert label["x"] + label["width"] / 2 == pytest.approx(arrow["x"] + 38.0, abs=0.1)
        assert label["y"] + label["height"] == pytest.approx(arrow["y"] - 8.0, abs=0.1)
    assert verify_slide_geometry(elements)["clean_geometry"]


def test_geometry_checks_floating_arrow_label_collisions_and_overflow() -> None:
    spec = _sample_specs()[3]
    elements = compile_slide_elements(spec, 0)
    first, second = [e for e in elements if e["id"] in ("ag_albl_s4_0", "ag_albl_s4_1")]
    card = next(e for e in elements if e["id"] == "ag_node_s4_n1")
    first.update(x=card["x"] + 2, y=card["y"] + 2)
    second.update(x=first["x"], y=first["y"])
    geometry = verify_slide_geometry(elements)
    assert geometry["arrow_label_collisions"] == 1
    assert geometry["arrow_label_box_collisions"] == 2
    first["x"] = 1
    assert verify_slide_geometry(elements)["label_frame_overflows"] == 1


@pytest.mark.parametrize("reverse_order", [False, True])
def test_arrow_router_separates_incoming_and_outgoing_ports(reverse_order: bool) -> None:
    # Both direct routes would use the same top port of n2.
    slots = {
        "n1": (60.0, 100.0, 120.0, 80.0),
        "n2": (540.0, 220.0, 120.0, 80.0),
        "n3": (300.0, 100.0, 120.0, 80.0),
    }
    edges = [("n1", "n2"), ("n2", "n3")]
    if reverse_order:
        edges.reverse()
    paths = []
    for src, dst in edges:
        paths.append(_route_arrow_points(
            src, dst, slots, 0.0, label_size=None, placed_labels=[], placed_paths=paths,
        ))
    incoming, outgoing = reversed(paths) if reverse_order else paths
    assert math.dist(incoming[-1], outgoing[0]) >= 16


def test_concept_map_keeps_arrow_waypoints_inside_its_frame() -> None:
    spec = _sample_specs()[4]
    elements = compile_slide_elements(spec, 3)
    frame = next(e for e in elements if e["type"] == "frame")
    arrows = [e for e in elements if e["type"] == "arrow"]
    assert len(arrows) == 3
    for arrow in arrows:
        for i, (dx, dy) in enumerate(arrow["points"]):
            x, y = arrow["x"] + dx, arrow["y"] + dy
            assert frame["x"] + 2 <= x <= frame["x"] + frame["width"] - 2
            assert frame["y"] + 2 <= y <= frame["y"] + frame["height"] - 2
            if 0 < i < len(arrow["points"]) - 1:
                assert frame["x"] + SAFE_LEFT + 14 <= x <= frame["x"] + SAFE_RIGHT - 14
    assert verify_slide_geometry(elements)["clean_geometry"]

    # An interior waypoint alone can overflow even with endpoints and label inside.
    arrow = arrows[0]
    arrow["points"] = [
        arrow["points"][0],
        [frame["x"] + 1 - arrow["x"], 0],
        [frame["x"] + 300 - arrow["x"], 0],
        arrow["points"][-1],
    ]
    geometry = verify_slide_geometry(elements)
    assert geometry["label_frame_overflows"] == 0
    assert geometry["frame_overflows"] == 1
    assert not geometry["clean_geometry"]


def test_geometry_flags_a_27_pixel_arrow_stub() -> None:
    spec = _sample_specs()[4]
    elements = compile_slide_elements(spec, 0)
    arrow = next(e for e in elements if e["type"] == "arrow")
    arrow["points"] = [[0, 0], [27, 0]]
    assert verify_slide_geometry(elements)["short_arrow_stubs"] == 1


def test_dense_concept_map_reroutes_its_only_edge() -> None:
    spec = _sample_specs()[4]
    spec.nodes = [SlideNode(f"n{i}", f"Concept {i}") for i in range(8)]
    spec.edges = [SlideEdge("n1", "n6", "supports", "relates to")]
    elements = compile_slide_elements(spec, 0)
    geometry = verify_slide_geometry(elements)
    assert geometry["arrow_count"] == 1
    assert geometry["clean_geometry"] is True


def test_stat_spotlight_hero_can_target_a_synthesis_that_matches_best() -> None:
    spec = _sample_specs()[1]
    spec.hero_caption = "Middle-ground odds"
    elements = compile_slide_elements(spec, 0)
    hero_arr = next(e for e in elements if e["id"] == f"ag_heroarr_{spec.slide_id}")
    assert hero_arr["endBinding"]["elementId"] == f"ag_node_{spec.slide_id}_n3"
    label = next(e for e in elements if e["id"] == f"ag_albl_{spec.slide_id}_hero")
    assert label["text"] == "anchors"
    assert label["containerId"] is None
    midpoint_y = hero_arr["y"] + hero_arr["points"][1][1] / 2
    assert label["y"] + label["height"] < min(hero_arr["y"], hero_arr["y"] + hero_arr["points"][1][1])
    assert label["y"] + label["height"] == pytest.approx(midpoint_y - 12, abs=0.1)

    node_texts = [
        e["text"]
        for e in elements
        if e.get("type") == "text" and str(e.get("containerId") or "").startswith("ag_node_")
    ]
    assert not any("[Yann LeCun]" in t for t in node_texts)
    assert not any("[Eliezer Yudkowsky]" in t for t in node_texts)
    assert any("[Geoffrey Hinton]" in t for t in node_texts)
    # Footer uses honest `Ref: Wikipedia ·` phrasing, never `Source:`
    footer = next(e for e in elements if e["id"] == f"ag_footer_{spec.slide_id}")
    assert "Ref: Wikipedia · Existential risk from artificial intelligence" in footer["text"]
    assert "Source:" not in footer["text"]


@pytest.mark.parametrize(
    ("hero_stat", "hero_caption", "target"),
    [
        ("40%", "Share of Treasury issuance", "n2"),
        ("Unknown", "No matching words", "n1"),
    ],
)
def test_stat_spotlight_keeps_right_stack_edges_and_routes_around_middle_card(
    hero_stat: str, hero_caption: str, target: str,
) -> None:
    spec = SlideSpec(
        slide_id="spotlight",
        slide_num=3,
        title="Treasury demand",
        archetype="stat_spotlight",
        hero_stat=hero_stat,
        hero_caption=hero_caption,
        nodes=[
            SlideNode("n1", "Demand changes", "claim"),
            SlideNode("n2", "Auction demand", "stat", detail="40% of Treasury issuance"),
            SlideNode("n3", "Treasury issuance", "synthesis", detail="40%"),
        ],
        edges=[
            SlideEdge("n1", "n2", "supports", "seeks"),
            SlideEdge("n3", "n1", "explains", "frames the outcome"),
        ],
    )
    elements = compile_slide_elements(spec, 2)
    frame = next(e for e in elements if e["type"] == "frame")
    cards = sorted((e for e in elements if e["id"].startswith("ag_node_")), key=lambda e: e["y"])
    assert all(lower["y"] - (upper["y"] + upper["height"]) >= 48 for upper, lower in zip(cards, cards[1:]))
    hero = next(e for e in elements if e["id"] == "ag_heroarr_spotlight")
    assert hero["endBinding"]["elementId"] == f"ag_node_spotlight_{target}"
    vertical = next(e for e in elements if e["id"] == "ag_arr_spotlight_0")
    assert vertical["points"] == [[0, 0], [0, 38.0]]
    elbow = next(e for e in elements if e["id"] == "ag_arr_spotlight_1")
    assert len(elbow["points"]) == 4
    elbow_x = elbow["x"] + elbow["points"][1][0]
    assert elbow["points"][1][0] == elbow["points"][2][0]
    assert elbow_x == pytest.approx(max(e["x"] + e["width"] for e in cards) + 28, abs=0.1)
    assert elbow_x < frame["x"] + frame["width"]
    label = next(e for e in elements if e["id"] == "ag_albl_spotlight_1")
    assert label["text"] == "frames the outcome"
    assert label["containerId"] is None
    geometry = analyze_slide_geometry(elements)
    assert geometry["arrow_count"] == 3
    assert geometry["spec_edges_count"] == geometry["rendered_spec_edges_count"] == 2
    assert geometry["dropped_edges"] == 0
    assert geometry["clean_geometry"]


def test_comparison_matrix_auto_contrasts_identical_column_roles() -> None:
    spec = _sample_specs()[0]
    elements = compile_slide_elements(spec, 0)
    left_box = next(e for e in elements if e["id"] == "ag_node_s1_n1")
    right_box = next(e for e in elements if e["id"] == "ag_node_s1_n3")
    assert left_box["backgroundColor"] != right_box["backgroundColor"]
    assert left_box["strokeColor"] != right_box["strokeColor"]


@pytest.mark.parametrize(
    ("node_count", "last_role", "expect_bottom"),
    [(3, "synthesis", False), (4, "synthesis", False), (5, "claim", False), (5, "synthesis", True)],
)
def test_comparison_matrix_aligns_columns_around_divider(
    node_count: int, last_role: str, expect_bottom: bool
) -> None:
    spec = _sample_specs()[0]
    lanes = ("left", "right", "left", "right")
    spec.nodes = [
        SlideNode(f"n{i + 1}", f"Comparison item {i + 1}", lane=lanes[i])
        for i in range(node_count - 1)
    ] + [SlideNode(f"n{node_count}", "Final observation", role=last_role, lane="bottom")]
    spec.edges = [SlideEdge("n1", "n2", "contrasts", "differs")]
    elements = compile_slide_elements(spec, 2)
    divider = next(e for e in elements if e["id"] == "ag_compare_div_s1")
    center_x = 2 * SLIDE_STRIDE + SLIDE_W / 2
    assert divider["x"] == center_x
    assert divider["type"] == "line"
    assert divider["strokeStyle"] == "dashed"
    assert divider["strokeColor"] == "#a7aea6"
    assert divider["points"] == [[0, 0], [0, divider["height"]]]

    boxes = [e for e in elements if e["type"] == "rectangle"]
    left = [e for e in boxes if e["x"] + e["width"] < center_x]
    right = [e for e in boxes if e["x"] > center_x]
    bottom = [e for e in boxes if e not in left and e not in right]
    assert len(bottom) == int(expect_bottom)
    assert abs(len(left) - len(right)) <= 1
    assert sorted(e["y"] for e in left)[:1] == sorted(e["y"] for e in right)[:1]
    assert all(e["y"] >= divider["y"] + divider["height"] for e in bottom)
    assert verify_slide_geometry(elements)["clean_geometry"]


@pytest.mark.parametrize("left_count", [1, 2])
def test_comparison_matrix_keeps_explicit_cards_in_their_columns(left_count: int) -> None:
    spec = _sample_specs()[0]
    left = [SlideNode(f"left{i}", f"Left item {i}", lane="left") for i in range(left_count)]
    right = [
        SlideNode("right0", "Initial objection", role="objection", lane="right"),
        SlideNode("right1", "Supporting data", role="evidence", lane="right"),
        SlideNode("right2", "Final observation", role="synthesis", lane="right"),
    ]
    spec.nodes = left + right
    spec.edges = [
        SlideEdge("left0", "right0", "contrasts", "differs"),
        SlideEdge("right0", "right1", "supports", "explains"),
        SlideEdge("right1", "right2", "synthesizes", "concludes"),
    ]
    elements = compile_slide_elements(spec, 1)
    cards = {e["id"]: e for e in elements if e["id"].startswith("ag_node_")}
    mid = SLIDE_STRIDE + SLIDE_W / 2
    for node in left:
        card = cards[f"ag_node_s1_{node.id}"]
        assert card["x"] + card["width"] < mid
    for node in right:
        assert cards[f"ag_node_s1_{node.id}"]["x"] > mid
    assert analyze_slide_geometry(elements)["clean_geometry"]


def test_comparison_matrix_reroutes_conflicting_edges_without_pruning() -> None:
    spec = _sample_specs()[0]
    spec.nodes = [
        SlideNode("n1", "Artificial experience", "mechanism", lane="left"),
        SlideNode("n2", "Limited training data", "objection", lane="right"),
        SlideNode("n3", "Experience drives learning", "synthesis", lane="bottom"),
        SlideNode("n4", "Hundreds of repetitions", "evidence", lane="left"),
    ]
    spec.edges = [
        SlideEdge("n1", "n2", "contrasts", "contrasts"),
        SlideEdge("n1", "n3", "supports", "anchors"),
        SlideEdge("n2", "n3", "questions", "lacks"),
        SlideEdge("n4", "n1", "supports", "verifies"),
    ]
    elements = compile_slide_elements(spec, 0)
    assert verify_slide_geometry(elements)["clean_geometry"] is True
    assert {e["text"] for e in elements if e["id"].startswith("ag_albl_")} == {
        "contrasts", "anchors", "lacks", "verifies",
    }
    arrow_ids = {e["id"] for e in elements if e["type"] == "arrow"}
    bound_arrow_ids = {
        binding["id"] for e in elements for binding in e.get("boundElements") or [] if binding["type"] == "arrow"
    }
    assert bound_arrow_ids == arrow_ids


def test_geometry_reports_spec_edges_lost_to_pruning() -> None:
    spec = _sample_specs()[0]
    spec.nodes = [
        SlideNode(f"{lane}{i}", f"{lane.title()} item {i}", lane=lane)
        for lane in ("left", "right")
        for i in range(3)
    ]
    spec.edges = [
        SlideEdge(f"left{i}", f"right{j}", "contrasts", "compares")
        for i in range(3)
        for j in range(3)
    ]
    geometry = analyze_slide_geometry(compile_slide_elements(spec, 0))
    assert geometry["spec_edges_count"] == 9
    assert 0 < geometry["rendered_spec_edges_count"] < 9
    assert geometry["dropped_edges"] == 9 - geometry["rendered_spec_edges_count"]
    assert geometry["arrow_arrow_crossings"] == 0
    assert not geometry["clean_geometry"]


def test_geometry_excludes_automatic_edges_from_spec_counts() -> None:
    spec = _sample_specs()[3]
    spec.edges = []
    geometry = analyze_slide_geometry(compile_slide_elements(spec, 0))
    assert geometry["arrow_count"] > 0
    assert geometry["spec_edges_count"] == geometry["rendered_spec_edges_count"] == geometry["dropped_edges"] == 0
    assert geometry["clean_geometry"]


@pytest.mark.parametrize(
    ("archetype", "label", "floating"),
    [
        ("causal_chain", "frames the outcome", True),
        ("dialectic", "lacks mechanism", False),
        ("dialectic", "frames the outcome", False),
    ],
)
def test_arrows_preserve_multi_word_labels_through_18_characters(
    archetype: str, label: str, floating: bool,
) -> None:
    spec = _sample_specs()[3] if archetype == "causal_chain" else _sample_specs()[2]
    spec.nodes = spec.nodes[:3] if archetype == "causal_chain" else [spec.nodes[i] for i in (0, 2, 4)]
    spec.edges = [SlideEdge("n1", "n2" if floating else "n5", "supports", label)]
    elements = compile_slide_elements(spec, 0)
    arrow_label = next(e for e in elements if e["id"].startswith("ag_albl_"))
    assert arrow_label["text"] == label
    assert (arrow_label["containerId"] is None) is floating
    assert arrow_label["fontSize"] >= 12
    assert analyze_slide_geometry(elements)["clean_geometry"]


@pytest.mark.parametrize("primary_guest", ["", "geoffrey HINTON", "Hinton"])
def test_primary_guest_hides_only_redundant_speaker_tags(primary_guest: str) -> None:
    spec = _sample_specs()[1]
    spec.nodes[0].label = "Yann LeCun: AI stays obedient"
    spec.nodes[1].label = "Certain doom"
    texts = {
        e["id"]: e["text"]
        for e in compile_slide_elements(spec, 0, primary_guest=primary_guest)
        if e["id"].startswith("ag_ntxt_")
    }
    assert texts["ag_ntxt_s2_n1"].startswith("Yann LeCun:")
    assert texts["ag_ntxt_s2_n2"].startswith("[Eliezer Yudkowsky]")
    assert texts["ag_ntxt_s2_n3"].startswith("Rejects" if primary_guest else "[Geoffrey Hinton]")


def test_live_bridge_passes_the_primary_guest_to_the_compiler() -> None:
    bridge = ExcalidrawLiveBridge()
    spec = _sample_specs()[1]
    with mock.patch.object(bridge.cdp, "eval_js", return_value={"ok": True}) as eval_js:
        result = bridge.upsert_slide(spec, focus=False, primary_guest="Hinton")

    scene_script = eval_js.call_args.args[0]
    assert "[Geoffrey Hinton]" not in scene_script
    assert result["geometry"]["clean_geometry"]


def test_all_in_debate_preserves_each_unnamed_speaker() -> None:
    spec = _sample_specs()[0]
    spec.subtitle = "Taxes and deficits · All-In"
    spec.nodes[0].speaker = spec.nodes[1].speaker = "David Sacks"
    spec.nodes[2].speaker = spec.nodes[3].speaker = "Chamath Palihapitiya"
    elements = compile_slide_elements(spec, 0)
    texts = [e["text"] for e in elements if e["id"].startswith("ag_ntxt_")]
    assert [text.split("]", 1)[0] + "]" for text in texts] == [
        "[David Sacks]", "[David Sacks]", "[Chamath Palihapitiya]", "[Chamath Palihapitiya]",
    ]


def test_debate_tags_both_speakers_unless_the_card_names_them() -> None:
    spec = _sample_specs()[0]
    spec.subtitle = "14:05–15:25 · Slide 1 · Richard Sutton · Dwarkesh Podcast"
    spec.nodes[0].speaker = "Dwarkesh Patel"
    spec.nodes[1].speaker = "Dwarkesh Patel"
    spec.nodes[1].detail = "Patel asks how models learn"
    spec.nodes[2].speaker = "Richard Sutton"
    spec.nodes[3].speaker = "Richard Sutton"
    spec.nodes[3].role = "mechanism"
    texts = {e["id"]: e["text"] for e in compile_slide_elements(spec, 0) if e["type"] == "text"}
    assert texts["ag_ntxt_s1_n1"].startswith("[Dwarkesh Patel]")
    assert texts["ag_ntxt_s1_n2"].startswith("Unknown Update Rule")
    assert texts["ag_ntxt_s1_n3"].startswith("[Richard Sutton]")
    assert texts["ag_ntxt_s1_n4"].startswith("[Richard Sutton]")


@pytest.mark.parametrize("host_prompt", [False, True])
def test_single_guest_keeps_speaker_tags_off_the_slide(host_prompt: bool) -> None:
    spec = _sample_specs()[0]
    for node in spec.nodes:
        node.speaker = "Geoffrey Hinton"
    if host_prompt:
        spec.nodes[0].speaker = "Steven Bartlett"
        spec.nodes[0].role = "question"
    node_texts = [e["text"] for e in compile_slide_elements(spec, 0) if e["id"].startswith("ag_ntxt_")]
    assert len(node_texts) == 4
    assert all(not text.startswith("[") for text in node_texts)


@pytest.mark.parametrize(
    ("badge", "source"),
    [
        ("Google AI", "Google AI"),
        ("Google", "Google AI"),
        ("Web", "Web"),
        ("DDG", "Web"),
        ("Wiki", "Wikipedia"),
        ("Wikipedia", "Wikipedia"),
    ],
)
def test_footer_identifies_the_reference_source(badge: str, source: str) -> None:
    spec = _sample_specs()[0]
    spec.takeaway = ""
    spec.source_badge = f"{badge}: Backpropagation"
    footer = next(e for e in compile_slide_elements(spec, 0) if e["id"] == "ag_footer_s1")
    assert footer["text"] == f"Ref: {source} · Backpropagation"


def test_dialectic_top_row_arrows_keep_separate_synthesis_ports_and_labels() -> None:
    spec = _sample_specs()[2]
    elements = compile_slide_elements(spec, 2)
    synth_id = "ag_node_s3_n5"
    incoming = [e for e in elements if e["type"] == "arrow" and e["endBinding"]["elementId"] == synth_id]
    assert len(incoming) == 2
    assert {e["startBinding"]["elementId"] for e in incoming} == {"ag_node_s3_n1", "ag_node_s3_n3"}
    target_x = [e["x"] + e["points"][-1][0] for e in incoming]
    assert abs(target_x[0] - target_x[1]) >= 48
    labels = [e["text"] for e in elements if e.get("containerId") in {a["id"] for a in incoming}]
    assert labels == ["near-term", "existential"]
    geometry = verify_slide_geometry(elements)
    assert geometry["arrow_arrow_crossings"] == 0
    assert geometry["arrow_label_collisions"] == 0

    # Two-point bound labels sit at the shaft midpoint, even with separate endpoints.
    incoming[0].update(x=2 * SLIDE_STRIDE + 20, y=180, points=[[0, 0], [300, 160]])
    incoming[1].update(x=2 * SLIDE_STRIDE + 320, y=180, points=[[0, 0], [-300, 160]])
    assert verify_slide_geometry(elements)["arrow_label_collisions"] >= 1
    assert verify_slide_geometry(elements)["arrow_arrow_crossings"] >= 1


def test_dialectic_synthesis_route_clears_an_incoming_cross_column_arrow() -> None:
    spec = SlideSpec(
        slide_id="s1",
        slide_num=1,
        title="From Human Design to Alien Decisions",
        nodes=[
            SlideNode("n1", "Human Design", "claim", lane="left"),
            SlideNode("n2", "Alien Decisions", "tension", lane="right"),
            SlideNode("n3", "AlphaGo Case Study", "evidence", lane="right"),
            SlideNode("n4", "Fundamental Divergence", "synthesis", lane="bottom"),
        ],
        edges=[
            SlideEdge("n1", "n2", "contrasts", "evolves"),
            SlideEdge("n3", "n2", "supports", "verifies"),
            SlideEdge("n2", "n4", "synthesizes", "defines"),
        ],
    )
    assert verify_slide_geometry(compile_slide_elements(spec, 0))["clean_geometry"]


def test_numeric_grounding_firewall_catches_pretraining_hallucinations() -> None:
    spec = SlideSpec(
        slide_id="s1",
        slide_num=1,
        title="Digital Learning",
        nodes=[
            SlideNode("n1", "10,000 copies sync weights", "claim"),
            SlideNode("n2", "10 to 20 percent risk", "stat"),
        ],
    )
    transcript = "I think there is a 10 to 20 percent chance that AI takes over within thirty years."
    bad = find_ungrounded_numbers(spec, transcript, "")
    assert "10,000" in bad
    assert "10" not in bad
    assert "20" not in bad


def test_namesake_collision_guard_blocks_frank_lloyd_wright() -> None:
    assert _person_name_mismatch("Kenneth Wright (scientist)", "Frank Lloyd Wright") is True
    assert _person_name_mismatch("Kenneth P. Wright Jr.", "Frank Lloyd Wright") is True
    assert _person_name_mismatch("Yann LeCun", "Yann LeCun") is False
    assert _person_name_mismatch("Geoffrey Hinton", "Geoffrey Hinton") is False
    assert _person_name_mismatch("Go (game)", "Go (game)") is False


def test_title_word_overlap_distinguishes_churn_from_new_chapter() -> None:
    # Near-duplicate Bio vs Digital churn -> high overlap (stay on same slide!)
    assert _title_word_overlap("Digital vs Biological Learning", "Biological vs Digital Learning") >= 0.9
    # Genuine chapter shift -> low overlap (auto-promote!)
    assert _title_word_overlap("Digital vs Biological Learning", "Two Kinds of AI Risk") < 0.2


def test_chapter_promotion_requires_dwell_and_a_developed_slide() -> None:
    active = _sample_specs()[2]
    stat = replace(_sample_specs()[1], title=active.title)
    new_topic = replace(active, title="Existential Risk Odds")
    assert not _should_promote_chapter(active, stat, 41.9)
    assert _should_promote_chapter(active, stat, 42.0)
    assert not _should_promote_chapter(active, replace(stat, hero_stat=""), 42.0)
    assert not _should_promote_chapter(replace(active, archetype=stat.archetype), stat, 42.0)
    assert not _should_promote_chapter(active, new_topic, 55.9)
    assert _should_promote_chapter(active, new_topic, 56.0)
    assert not _should_promote_chapter(replace(active, nodes=active.nodes[:3]), stat, 56.0)
    assert not _should_promote_chapter(active, replace(active, archetype="comparison_matrix"), 70.0)


def test_decision_gates_questions_schema_and_offline_policy() -> None:
    # Verify every choice question has an `other` exit and no noul question carries `criteria`
    for qset in (DIALECTIC_QUESTIONS, RESEARCH_QUESTIONS, VISUAL_HYGIENE_QUESTIONS):
        for qname, qdef in qset.items():
            if qdef["type"] == "noul":
                assert "criteria" not in qdef, f"noul question {qname} must not define criteria"
            elif qdef["type"] == "choice":
                assert "other" in qdef["criteria"], f"choice question {qname} must define 'other'"

    # Verify offline deterministic decision policy
    client = GeminiDecisionGateClient(api_key="test-key-never-called")
    with mock.patch.object(
        client,
        "_call",
        return_value=(
            {
                "answers": {
                    "has_substance": {"noul": 0.88},
                    "topic_shifted": {"noul": 0.72},
                    "archetype": {"choice": "dialectic", "confidence": 0.79},
                }
            },
            245.0,
        ),
    ):
        tr = client.evaluate_dialectic(
            current_slide_title="Digital vs Biological Learning",
            current_node_count=4,
            seconds_on_slide=45.0,
            new_utterance="There are two completely different kinds of AI risk.",
        )
        assert tr.action == "new_slide"
        assert tr.answers["archetype"] == "dialectic"


def test_strategies_registry_loads_all_versions() -> None:
    for name in (
        "v1_baseline", "v2_dialectic_grounded", "v3_broadcast_tufte",
        "v4_broadcast_pro", "v5_broadcast_master", "v6_broadcast_omni",
    ):
        cfg = load_strategy(name)
        assert cfg is STRATEGIES[name]
        assert cfg.version == name
        assert cfg.slides_system_prompt
        assert cfg.research_system_prompt
    prompt = load_strategy("v6_broadcast_omni").slides_system_prompt
    assert "Never repeat an edge label on a slide" in prompt
    assert "CONCRETE MECHANISM & TAKEAWAY" in prompt
    assert "STAT SPOTLIGHT PROMOTION" in prompt
    assert "NO REDUNDANT GUEST PREFIX" in prompt
