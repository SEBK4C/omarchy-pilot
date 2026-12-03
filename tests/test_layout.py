"""Automated geometric unit tests for non-overlapping annotation layout."""
from omarchy_pilot.layout import Rect, overlap_area, segment_intersects_rect, solve_annotation_layout


def test_tightly_stacked_split_screen_cards_zero_overlap():
    # Exact reproduction of the 3 tightly stacked Berlin Ramen cards on the right half of 1920x1080!
    stacked = [
        {
            "id": "c1",
            "x0": 980, "y0": 170, "x1": 1880, "y1": 265,
            "title": "Classic Pork Broth",
            "explanation": "Choose Cocolo for rich tonkotsu or classic shoyu. Arrive early for dinner.",
            "color": "#3B82F6",
        },
        {
            "id": "c2",
            "x0": 980, "y0": 278, "x1": 1880, "y1": 374,
            "title": "Sapporo Miso Pick",
            "explanation": "Choose Takumi for hearty miso broth and springy curly noodles imported from Sapporo.",
            "color": "#10B981",
        },
        {
            "id": "c3",
            "x0": 980, "y0": 388, "x1": 1880, "y1": 486,
            "title": "Vegan and Meat Options",
            "explanation": "Hako is a good fit for a group with mixed preferences: shio, shoyu, and vegan tantanmen.",
            "color": "#F59E0B",
        },
    ]

    solved = solve_annotation_layout(stacked, 1920, 1080)
    assert len(solved) == 3

    card_rects = [Rect(s["card_x"], s["card_y"], s["card_x"] + s["card_w"], s["card_y"] + s["card_h"]) for s in solved]
    box_rects = [Rect(s["x0"], s["y0"], s["x1"], s["y1"]) for s in solved]
    hud_zone = Rect(1920 - 250, 1080 - 104, 1920, 1080)

    # 1. Strictly ZERO overlap between any pair of callout cards
    for i in range(len(card_rects)):
        for j in range(i + 1, len(card_rects)):
            assert overlap_area(card_rects[i], card_rects[j]) == 0.0, f"Cards {i} and {j} overlapped!"

    # 2. Strictly ZERO overlap between any callout card and any highlighted target box
    for i, cr in enumerate(card_rects):
        for j, br in enumerate(box_rects):
            assert overlap_area(cr, br) == 0.0, f"Card {i} overlapped target box {j}!"
        assert overlap_area(cr, hud_zone) == 0.0, f"Card {i} overlapped HUD safe zone!"
        assert cr.x0 >= 16 and cr.y0 >= 40 and cr.x1 <= 1904 and cr.y1 <= 1064

    # 3. Cards pushed cleanly to the left of the stacked right-pane cards, preserving vertical order
    for s in solved:
        assert s["side"] == "left", f"Expected left side placement, got {s['side']}"
    assert card_rects[0].cy < card_rects[1].cy < card_rects[2].cy


def test_cluster_in_center_and_bottom_right_avoids_hud():
    overlays = [
        {"id": "a", "x0": 1500, "y0": 880, "x1": 1750, "y1": 960, "title": "Near HUD", "explanation": "Should dodge the lower-right Pilot HUD cleanly."},
        {"id": "b", "x0": 700, "y0": 450, "x1": 920, "y1": 520, "title": "Center Left", "explanation": "Primary control panel action."},
        {"id": "c", "x0": 930, "y0": 455, "x1": 1160, "y1": 525, "title": "Center Right", "explanation": "Adjacent sibling control next to Center Left."},
    ]
    solved = solve_annotation_layout(overlays, 1920, 1080)
    cards = [Rect(s["card_x"], s["card_y"], s["card_x"] + s["card_w"], s["card_y"] + s["card_h"]) for s in solved]
    boxes = [Rect(s["x0"], s["y0"], s["x1"], s["y1"]) for s in solved]
    hud = Rect(1920 - 250, 1080 - 104, 1920, 1080)

    for i in range(len(cards)):
        assert overlap_area(cards[i], hud) == 0.0
        for j in range(len(boxes)):
            assert overlap_area(cards[i], boxes[j]) == 0.0
        for j in range(i + 1, len(cards)):
            assert overlap_area(cards[i], cards[j]) == 0.0


def test_bottom_right_stacked_cards_zero_leader_piercing():
    ov = [
        {"id": "1", "x0": 941, "y0": 691, "x1": 1882, "y1": 810, "title": "Classic Pork Broth", "explanation": "Go for rich tonkotsu and casual counter seating at a longtime Berlin staple."},
        {"id": "2", "x0": 960, "y0": 799, "x1": 1882, "y1": 918, "title": "Sapporo Miso Ramen", "explanation": "Go for hearty miso broth and springy curly noodles imported from Sapporo."},
        {"id": "3", "x0": 960, "y0": 940, "x1": 1882, "y1": 1026, "title": "Vegan and Meat Options", "explanation": "Vegan tantanmen and meat-based broths make Hako great for groups."},
    ]
    solved = solve_annotation_layout(ov, 1920, 1080)
    cards = [Rect(s["card_x"], s["card_y"], s["card_x"] + s["card_w"], s["card_y"] + s["card_h"]) for s in solved]
    for i, s in enumerate(solved):
        for j, c in enumerate(cards):
            if i != j:
                assert overlap_area(cards[i], c) == 0.0
                assert not segment_intersects_rect((s["anchor_x"], s["anchor_y"]), (s["port_x"], s["port_y"]), c)


if __name__ == "__main__":
    test_tightly_stacked_split_screen_cards_zero_overlap()
    test_cluster_in_center_and_bottom_right_avoids_hud()
    test_bottom_right_stacked_cards_zero_leader_piercing()
    print("ALL LAYOUT GEOMETRY TESTS PASSED (0 px^2 overlap, 0 leader piercings)!")
