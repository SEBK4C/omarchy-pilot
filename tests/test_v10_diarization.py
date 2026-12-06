"""
Tests for track T9 (`v10_ambient_room`): `bench/live_stage/speaker_diarizer.py` and `bench/live_stage/v10_policy.py`.

Real-data replays (skipped when the gitignored caches are absent):

* Transcripts in `bench/live_stage/transcripts/` (the `yt-transcript --json` cache):
  - `dwarkesh_eval` 775-1015 s: hand-labeled sentences from the window v9 got wrong (Dwarkesh's imitation and
    "LLM next-token prediction is short-horizon RL" arguments vs Sutton's "No, of course not" / "There's
    nothing" rejections). Labels were read from the transcript and from the v9 critics' notes
    (`experiments.db`, critic claude-fable-5-2: "the host's analogy; the guest rejects it at 15:47").
  - `allin_train` 3005-3245 s: `>>` turn boundaries, direct address, rebuttal callback, concession, backchannels.
  - `veritasium_eval` 645-885 s: `- [Derek]` / `- ` caption markers.
* The recorded v9 run `runs/live_stage/v9_veritasium_eval` gave the tick times, gate actions, slide titles,
  archetypes and `p_topic_shifted` used in the chapter replay. The run did not record node content for
  intermediate states, so each tick's draft nodes are derived from the transcript spoken since the previous
  tick (top-3 salient sentences, plus active nodes the new speech still talks about). Both the real v9
  policy (`slides_agent._prime_chapter_policy`) and v10 run on the same drafts.
* Real YouTube pane captures from v7-v9 runs (`runs/live_stage/*/shots/*_youtube.png`).

Model calls are mocked: those tests check the wiring and the policy, not the model's accuracy.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import pathlib
import re
import subprocess
import sys
from typing import Any

import pytest
from PIL import Image, ImageDraw

from bench.live_stage import slides_agent
from bench.live_stage import v10_policy as P
from bench.live_stage.podcast_catalog import EXTRA_EPISODES
from bench.live_stage.prompts import V9_BROADCAST_PRIME
from bench.live_stage.speaker_diarizer import (
    MAX_CLAIMS_PER_CALL,
    SPEAKER_VERIFY_QUESTIONS,
    UNIDENTIFIED_PANELIST,
    DiarizedTurn,
    diarize_transcript_window,
    format_diarized_window,
    parse_diarized_text,
    parse_speaker_roles,
    speaker_turn_index,
    verify_speaker_attribution,
)
from bench.live_stage.transcript_clock import TRANSCRIPT_DIR
from omarchy_pilot.excalidraw_bridge import SlideNode, SlideSpec

REPO = pathlib.Path(__file__).resolve().parents[1]
RUNS = REPO / "runs" / "live_stage"
LINT_CANDIDATES = [
    *sorted(
        pathlib.Path.home().glob(
            ".t3code/userdata/providers/antigravity/*/config/skills/decision-models/scripts/decision_lint.py"
        )
    ),
    pathlib.Path.home() / ".claude/skills/decision-models/scripts/decision_lint.py",
]
LINT = next((p for p in LINT_CANDIDATES if p.is_file()), None)

DWARKESH = "Dwarkesh Patel"
SUTTON = "Richard Sutton"
CHAMATH = "Chamath Palihapitiya"
JASON = "Jason Calacanis"


def _segments(youtube_id: str) -> list[dict[str, Any]]:
    path = TRANSCRIPT_DIR / f"{youtube_id}.json"
    if not path.is_file():
        pytest.skip(f"transcript cache {path.name} absent (gitignored); fetch with yt-transcript --json {youtube_id}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return [{"start": float(s["start"]), "dur": float(s.get("dur", 0.0)), "text": str(s["text"])}
            for s in data.get("segments") or [] if str(s.get("text", "")).strip()]


def _diarize(episode_id: str, initial: str | None) -> list[DiarizedTurn]:
    ep = EXTRA_EPISODES[episode_id]
    return diarize_transcript_window(_segments(ep.youtube_id), ep.start_s, ep.end_s, ep.speaker_hint, initial)


def _speaker_of(turns: list[DiarizedTurn], snippet: str) -> DiarizedTurn:
    i = speaker_turn_index(turns, snippet)
    assert i >= 0, f"snippet not found: {snippet!r}"
    return turns[i]


# ---------------------------------------------------------------------------------------------------------
# parse_speaker_roles
# ---------------------------------------------------------------------------------------------------------


def test_roles_interview_dwarkesh():
    r = parse_speaker_roles(EXTRA_EPISODES["dwarkesh_eval"].speaker_hint)
    assert r["mode"] == "interview"
    assert r["host"] == DWARKESH and r["guests"] == [SUTTON]
    assert r["aliases"]["richard"] == SUTTON and r["aliases"]["dwarkesh"] == DWARKESH


def test_roles_panel_allin_and_ambiguous_davids():
    r = parse_speaker_roles(EXTRA_EPISODES["allin_train"].speaker_hint)
    assert r["mode"] == "panel"
    assert r["panelists"] == [CHAMATH, "David Sacks", JASON, "David Friedberg"]
    assert r["hosts"] == r["panelists"]  # "(Hosts)" covers every untagged name before it
    assert r["aliases"]["chamath"] == CHAMATH and r["aliases"]["jason"] == JASON
    assert "david" in r["ambiguous_aliases"] and "david" not in r["aliases"]
    assert r["aliases"]["sax"] == "David Sacks"


def test_roles_solo_panel_documentary_and_debate():
    assert parse_speaker_roles(EXTRA_EPISODES["huberman_train"].speaker_hint)["mode"] == "solo"
    acq = parse_speaker_roles(EXTRA_EPISODES["acquired_train"].speaker_hint)
    assert acq["mode"] == "panel" and acq["hosts"] == ["Ben Gilbert", "David Rosenthal"]
    assert acq["guests"] == ["Jensen Huang"]
    ver = parse_speaker_roles(EXTRA_EPISODES["veritasium_eval"].speaker_hint)
    assert ver["mode"] == "interview" and ver["host"] == "Derek Muller" and ver["unnamed_guest"] == "Interviewee"
    assert parse_speaker_roles("Sam Harris vs Jordan Peterson")["mode"] == "debate_2p"
    assert parse_speaker_roles("Steven Bartlett (Host) & Geoffrey Hinton (Guest, AI Pioneer)")["guests"] == ["Geoffrey Hinton"]


# ---------------------------------------------------------------------------------------------------------
# dwarkesh_eval 775-1015 s: the v9 speaker swap
# ---------------------------------------------------------------------------------------------------------

DWARKESH_GOLD: list[tuple[str, str]] = [
    ("They get their lunch eaten", SUTTON),
    ("Give me a sense of what the scalable method is", DWARKESH),
    ("The scalable method is you learn from experience", SUTTON),
    ("Large language models are trying to get by without", SUTTON),
    ("Maybe it's interesting to compare this to humans", DWARKESH),
    ("Kids will initially learn from imitation", DWARKESH),
    ("You don't think so?", DWARKESH),
    ("No, of course not.", SUTTON),
    ("Really?", DWARKESH),
    ("I think kids just watch people", DWARKESH),
    ("How old are these kids?", SUTTON),
    ("What about the first six months?", SUTTON),
    ("they see their mother's mouth sound", DWARKESH),
    ("of the imitation they do increases", DWARKESH),
    ("a lot of imitation learning happening with humans", DWARKESH),
    ("It's surprising you can have such a different point of view", SUTTON),
    ("There are no examples for that", SUTTON),
    ("I agree. That doesn't explain everything", DWARKESH),
    ("it's very short-horizon RL", DWARKESH),
    ("similar to how a kid will try to say a word", DWARKESH),
    ("The large language models are learning from training data", SUTTON),
    ("It's not learning from experience", SUTTON),
    ("There's never any training data that says", SUTTON),
    ("I think this is more of a semantic distinction", DWARKESH),
    ("What do you call school?", DWARKESH),
    ("School is much later", SUTTON),
    ("I shouldn't have said never", SUTTON),
    ("I don't know, I think I would even say that about school", DWARKESH),
    ("It seems like a training phase", DWARKESH),
    ("There's nothing where you have training of what you should do", SUTTON),
]


@pytest.fixture(scope="module")
def dwarkesh_turns() -> list[DiarizedTurn]:
    return _diarize("dwarkesh_eval", SUTTON)


def test_dwarkesh_every_hand_labeled_sentence(dwarkesh_turns):
    wrong = [(snip, gold, _speaker_of(dwarkesh_turns, snip).speaker) for snip, gold in DWARKESH_GOLD
             if _speaker_of(dwarkesh_turns, snip).speaker != gold]
    assert not wrong, f"{len(wrong)}/{len(DWARKESH_GOLD)} mislabeled: {wrong}"


def test_dwarkesh_imitation_claim_and_rejection_are_different_adjacent_turns(dwarkesh_turns):
    q = speaker_turn_index(dwarkesh_turns, "Kids will initially learn from imitation")
    a = speaker_turn_index(dwarkesh_turns, "No, of course not.")
    assert a == q + 1
    assert dwarkesh_turns[q].speaker == DWARKESH and dwarkesh_turns[a].speaker == SUTTON
    assert dwarkesh_turns[a].text == "No, of course not."
    assert "answers_question" in dwarkesh_turns[a].cues


def test_dwarkesh_short_horizon_rl_is_host_analogy_and_guest_rejects_it(dwarkesh_turns):
    rl = _speaker_of(dwarkesh_turns, "short-horizon RL")
    rej = speaker_turn_index(dwarkesh_turns, "The large language models are learning from training data")
    assert rl.speaker == DWARKESH
    assert dwarkesh_turns[rej].speaker == SUTTON
    assert dwarkesh_turns[rej - 1] is rl  # the rejection answers the analogy directly
    assert _speaker_of(dwarkesh_turns, "There's nothing where you have training").speaker == SUTTON


def test_dwarkesh_turns_alternate_and_every_line_is_labeled(dwarkesh_turns):
    assert all(a.speaker != b.speaker for a, b in zip(dwarkesh_turns, dwarkesh_turns[1:]))
    text = format_diarized_window(dwarkesh_turns)
    lines = text.splitlines()
    assert len(lines) == len(dwarkesh_turns) >= 14
    assert all(re.match(r"^\[\d\d:\d\d\] \[(Dwarkesh Patel|Richard Sutton)( \(est\.\))?\]", ln) for ln in lines)
    assert lines[0].startswith("[12:56] [Richard Sutton] never any reason")
    assert parse_diarized_text(text)[1] == (DWARKESH, "Give me a sense of what the scalable method is.")


def test_dwarkesh_concessions_kept_with_the_right_speaker(dwarkesh_turns):
    conc = {t.speaker: t for t in dwarkesh_turns if t.is_concession}
    assert "I shouldn't have said never" in conc[SUTTON].text
    assert any(t.is_concession and t.text.startswith("I agree.") and t.speaker == DWARKESH for t in dwarkesh_turns)
    assert "(concedes) School is much later. Okay, I shouldn't have said never." in format_diarized_window(dwarkesh_turns)


def test_dwarkesh_without_initial_speaker_still_separates_the_swap(dwarkesh_turns):
    turns = _diarize("dwarkesh_eval", None)
    for snip in ("No, of course not.", "The large language models are learning", "short-horizon RL",
                 "Kids will initially learn from imitation"):
        assert _speaker_of(turns, snip).speaker == _speaker_of(dwarkesh_turns, snip).speaker


def test_local_attribution_flags_the_real_v9_swaps(dwarkesh_turns):
    # Node label // detail and speaker tag as drawn on the v9_dwarkesh_eval canonical slides.
    claims = [
        {"id": "s1_n2", "claim": "Scalable Learning Methods: Learn from experience", "speaker": SUTTON},
        {"id": "s3_n1", "claim": "Infants imitate mouth movements: Mimicking mother's sounds", "speaker": SUTTON},
        {"id": "s4_n1", "claim": "LLMs make token guesses: Early training errors", "speaker": SUTTON},
        {"id": "x", "claim": "Quantum annealing beats transformers", "speaker": SUTTON},
    ]
    res = verify_speaker_attribution(format_diarized_window(dwarkesh_turns), claims, gate=None)
    v = res["verdicts"]
    assert res["source"] == "local"
    assert v["s1_n2"]["verdict"] == "accurate"
    assert v["s3_n1"]["verdict"] == "swapped" and v["s3_n1"]["suggested_speaker"] == DWARKESH
    assert v["s4_n1"]["verdict"] == "swapped" and v["s4_n1"]["suggested_speaker"] == DWARKESH
    assert v["x"]["verdict"] == "ungrounded"


# ---------------------------------------------------------------------------------------------------------
# allin_train 3005-3245 s and veritasium_eval 645-885 s: caption markers
# ---------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def allin_turns() -> list[DiarizedTurn]:
    return _diarize("allin_train", CHAMATH)


def test_allin_one_turn_per_caption_marker(allin_turns):
    ep = EXTRA_EPISODES["allin_train"]
    markers = sum(s["text"].count(">>") for s in _segments(ep.youtube_id) if ep.start_s <= s["start"] <= ep.end_s)
    assert markers == 7
    assert len(allin_turns) == markers + 1  # the window opens mid-turn
    assert allin_turns[0].speaker == CHAMATH and "This complex is too big to fail." in allin_turns[0].text


def test_allin_direct_address_names_the_challenger_not_chamath(allin_turns):
    t = _speaker_of(allin_turns, "you could actually argue the opposite")
    assert t.speaker == JASON and t.label == "[Jason Calacanis (est.)]"  # Chamath's turn addressed "maybe Jason"
    assert t.speaker != CHAMATH


def test_allin_rebuttal_callback_returns_to_chamath(allin_turns):
    t = _speaker_of(allin_turns, "I'm not debating revenue traction at all")
    assert t.speaker == CHAMATH and "rebuts_challenge" in t.cues
    assert "I'm saying something more structural" in t.text


def test_allin_concession_preserved_and_never_given_a_guessed_name(allin_turns):
    q = speaker_turn_index(allin_turns, "Haven't you been saying")
    c = speaker_turn_index(allin_turns, "In the face of new evidence")
    assert c > q
    assert allin_turns[q].is_question and not allin_turns[q].is_concession
    conc = allin_turns[c]
    assert conc.is_concession and "still the biggest risk factor" in conc.text
    assert conc.speaker == UNIDENTIFIED_PANELIST and CHAMATH in conc.not_speakers
    line = next(ln for ln in format_diarized_window(allin_turns).splitlines() if "In the face of new evidence" in ln)
    assert "(concedes)" in line and "[Other panelist (not Chamath Palihapitiya)]" in line


def test_allin_backchannels_flagged(allin_turns):
    back = [t.text for t in allin_turns if t.is_backchannel]
    assert "Yeah." in back and "were made" in back
    assert "(interjects) Yeah." in format_diarized_window(allin_turns)


def test_veritasium_dash_markers_and_named_labels():
    turns = _diarize("veritasium_eval", "Derek Muller")
    assert _speaker_of(turns, "In 1942, 23-year-old").speaker == "Derek Muller"
    assert _speaker_of(turns, "In 1942, 23-year-old").confidence == "explicit"
    assert _speaker_of(turns, "Robert Oppenheimer, who was David Bohm's PhD advisor").speaker == "David"
    assert _speaker_of(turns, "He briefly joined the American branch").speaker == "Interviewee"
    assert _speaker_of(turns, "Just as he was about to finish his dissertation").speaker == "Interviewee"
    t = _speaker_of(turns, "When Bohm relocated once more")
    assert t.speaker == "Derek Muller" and t.label == "[Derek Muller (est.)]"
    assert _speaker_of(turns, "For a long time, I was thinking").speaker == "Interviewee"


def test_synthetic_marker_and_label_parsing():
    segs = [
        {"start": 1.0, "text": ">> So what is the bitter lesson? >> It's that scale wins."},
        {"start": 3.0, "text": "[Music]"},
        {"start": 4.0, "text": "- [SUTTON] Search and learning scale."},
        {"start": 6.0, "text": ">> Richard, do you agree? >> Yes."},
    ]
    turns = diarize_transcript_window(segs, 0, 10, "Dwarkesh Patel (Host) & Richard Sutton (Guest)", DWARKESH)
    assert [t.speaker for t in turns] == [DWARKESH, SUTTON, SUTTON, DWARKESH, SUTTON]
    assert turns[2].confidence == "explicit"
    assert not any("Music" in t.text for t in turns)


# ---------------------------------------------------------------------------------------------------------
# verify_speaker_attribution with a mocked Gemini Decision 1 client
# ---------------------------------------------------------------------------------------------------------


class FakeGate:
    model = "gemini-decision-1"

    def __init__(self, answers: dict[str, Any] | None = None, exc: Exception | None = None):
        self.answers, self.exc, self.calls = answers or {}, exc, []

    def call_raw(self, input_payload, questions, timeout=20):
        self.calls.append({"input": input_payload, "questions": questions, "timeout": timeout})
        if self.exc:
            raise self.exc
        return {"answers": self.answers}, 231.0


def _lint_module():
    if LINT is None:
        pytest.skip("decision_lint.py not found")
    spec = importlib.util.spec_from_file_location("decision_lint", LINT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["decision_lint"] = mod
    spec.loader.exec_module(mod)
    return mod


DIARIZED = (
    "[14:02] [Dwarkesh Patel] Kids will initially learn from imitation. You don't think so?\n"
    "[14:10] [Richard Sutton] No, of course not.\n"
    "[15:43] [Richard Sutton (est.)] The large language models are learning from training data."
)


def test_verify_speaker_one_batched_request_and_cutoff():
    gate = FakeGate({
        "claim_0": {"choice": "swapped", "confidence": 0.91},
        "claim_1": {"choice": "accurate", "confidence": 0.55},
        "claim_2": {"choice": "ungrounded", "confidence": 0.88},
    })
    claims = [
        {"id": "n1", "claim": "Kids learn from imitation", "speaker": "Richard Sutton"},
        {"id": "n2", "claim": "LLMs learn from training data", "speaker": "Richard Sutton"},
        {"id": "n3", "claim": "Imitation is \"useless\"", "speaker": "Dwarkesh Patel"},
        {"id": "n4", "claim": "", "speaker": "Richard Sutton"},
    ]
    res = verify_speaker_attribution(DIARIZED, claims, gate)
    assert len(gate.calls) == 1 and set(gate.calls[0]["questions"]) == {"claim_0", "claim_1", "claim_2"}
    assert gate.calls[0]["input"].startswith("Speaker-labeled transcript:\n[14:02] [Dwarkesh Patel]")
    v = res["verdicts"]
    assert v["n1"]["verdict"] == "swapped" and v["n1"]["confident"] and v["n1"]["suggested_speaker"] == DWARKESH
    assert v["n2"]["verdict"] == "review" and v["n2"]["model_verdict"] == "accurate" and not v["n2"]["confident"]
    assert v["n3"]["verdict"] == "ungrounded"
    assert res["unchecked"] == ["n4"] and res["latency_ms"] == 231.0 and res["error"] is None
    q = gate.calls[0]["questions"]["claim_2"]
    assert '"' not in q["instructions"].split('claim "', 1)[1].split('" to', 1)[0]  # quotes in claims are neutralized


def test_verify_speaker_filled_request_passes_decision_lint_strict():
    lint = _lint_module()
    gate = FakeGate({})
    verify_speaker_attribution(DIARIZED, [{"id": "n1", "claim": "Kids learn from imitation", "speaker": SUTTON}], gate)
    findings = lint.lint(gate.calls[0]["questions"], gate.calls[0]["input"])
    assert findings == []
    assert lint.lint(SPEAKER_VERIFY_QUESTIONS) == []


def test_verify_speaker_gate_failure_is_review_not_guess():
    gate = FakeGate(exc=RuntimeError("Gemini Decision 1 HTTP 503"))
    res = verify_speaker_attribution(DIARIZED, [{"id": "n1", "claim": "Kids learn from imitation", "speaker": SUTTON}], gate)
    assert res["error"].startswith("RuntimeError: Gemini Decision 1 HTTP 503")
    assert res["verdicts"]["n1"]["verdict"] == "review"
    assert res["verdicts"]["n1"]["local"]["verdict"] == "swapped"  # the local evidence is still reported


def test_verify_speaker_caps_claims_per_call():
    gate = FakeGate({})
    claims = [{"id": f"n{i}", "claim": f"Kids learn from imitation {i}", "speaker": SUTTON} for i in range(MAX_CLAIMS_PER_CALL + 3)]
    res = verify_speaker_attribution(DIARIZED, claims, gate)
    assert len(gate.calls[0]["questions"]) == MAX_CLAIMS_PER_CALL
    assert len(res["unchecked"]) == MAX_CLAIMS_PER_CALL + 3  # 3 over the cap + 8 the fake never answered


# ---------------------------------------------------------------------------------------------------------
# v10_chapter_policy
# ---------------------------------------------------------------------------------------------------------


def _spec(title: str, labels: list[str], *, takeaway: str = "", archetype: str = "causal_chain", hero: str = "") -> SlideSpec:
    return SlideSpec(slide_id="s", slide_num=1, title=title, archetype=archetype, takeaway=takeaway, hero_stat=hero,
                     nodes=[SlideNode(id=f"n{i}", label=lab) for i, lab in enumerate(labels, 1)])


ACTIVE = _spec("Bohm's Post-War Academic Exile", ["Bohm assistant professor at Princeton",
                                                  "House Un-American Activities Committee hearing",
                                                  "Princeton lets professorship lapse"])
DRAFT = _spec("Bohm's Academic Exile", ["Princeton lets professorship lapse", "Oppenheimer advises leaving country",
                                       "Bohm destined for obscurity"])


def test_node_replacement_ratio():
    assert P.node_replacement_ratio(ACTIVE, ACTIVE) == 0.0
    assert P.node_replacement_ratio(ACTIVE, DRAFT) == pytest.approx(2 / 3)
    assert P.node_replacement_ratio(ACTIVE, _spec("x", ["Quantum tunnelling experiment", "Bristol laboratory work"])) == 1.0
    assert P.node_replacement_ratio(_spec("x", ["Lonely node here"]), DRAFT) == 0.0  # nothing to protect yet


def test_anti_overwrite_promotes_after_22s():
    assert P.title_word_overlap(ACTIVE.title, DRAFT.title) == pytest.approx(0.6)
    ex = P.explain_v10_chapter_policy(ACTIVE, DRAFT, 22.0, 0.12)
    assert ex["policy"] == "promote" and ex["reason"] == "anti_overwrite"
    # v9 on the same input: near-duplicate title and weak shift -> update in place (the overwrite)
    assert slides_agent._prime_chapter_policy(ACTIVE, DRAFT, 22.0, action="update_slide",
                                              p_topic_shifted=0.12, quant_pivot=False) != "promote"


def test_anti_overwrite_boundaries():
    assert P.v10_chapter_policy(ACTIVE, DRAFT, 21.9, 0.12) != "promote"
    same_title = dataclasses.replace(DRAFT, title=ACTIVE.title)  # overlap 1.0 >= 0.65: archetype lock instead
    assert P.v10_chapter_policy(ACTIVE, same_title, 40.0, 0.12) == "lock"
    half = _spec("Bohm's Academic Exile", ["Bohm assistant professor at Princeton", "Oppenheimer advises leaving",
                                           "Bristol move"])
    active2 = _spec("Bohm's Post-War Academic Exile", ["Bohm assistant professor at Princeton",
                                                      "House Un-American Activities Committee hearing"])
    assert P.node_replacement_ratio(active2, half) == 0.5
    assert P.v10_chapter_policy(active2, half, 30.0, 0.12) != "promote"  # exactly half is not "more than half"


def test_full_turnover_rule_for_short_complete_chapter():
    groves = _spec("Bohm's Security Clearance Denied", ["General Leslie Groves vets recruits",
                                                       "Groves deems Bohm security risk",
                                                       "Banned from Manhattan Project"])
    diss = _spec("Bohm's Dissertation Crisis", ["Berkeley dissertation topic classified", "No clearance to write it up",
                                               "Oppenheimer certifies the work"])
    assert P.explain_v10_chapter_policy(groves, diss, 15.2, 0.47)["reason"] == "full_turnover"
    assert P.v10_chapter_policy(groves, diss, 15.2, 0.32) == "keep"  # weak shift evidence: too early to split
    assert P.v10_chapter_policy(groves, diss, 13.0, 0.47) == "keep"


def test_near_duplicate_guard_and_quant_bet():
    a = _spec("Imitation vs Experience", ["Kids imitate sounds", "Infants try actions"], takeaway="Kids learn by imitation first")
    restated = _spec("Learning by Imitation", ["Other words entirely", "Unrelated wording here"],
                     takeaway="Kids learn by imitation first, then experience")
    assert P.v10_chapter_policy(a, restated, 25.0, 0.5) == "merge_duplicate"
    assert P.v10_chapter_policy(a, restated, 25.0, 0.5, action="new_slide") == "merge_duplicate"
    assert P.v10_chapter_policy(a, restated, 33.0, 0.5, action="new_slide") == "promote"
    assert P.v10_chapter_policy(a, restated, 25.0, 0.5, quant_bet=True) == "promote"


def test_archetype_hysteresis_and_v8_promotion():
    a = _spec("Sleep Apnea Heart Risk", ["Apnea raises heart risk", "UK Biobank cohort", "Oxygen drops"], archetype="dialectic")
    d = _spec("Sleep Apnea and Heart Risk", ["Apnea raises heart risk", "UK Biobank cohort", "Oxygen drops"], archetype="concept_map")
    assert P.v10_chapter_policy(a, d, 40.0, 0.2) == "lock"
    shift = _spec("Melatonin Supplements", ["Apnea raises heart risk", "UK Biobank cohort", "Oxygen drops"])
    assert P.explain_v10_chapter_policy(a, shift, 40.0, 0.6)["reason"] == "chapter_shift"
    assert P.v10_chapter_policy(a, shift, 31.0, 0.2) == "keep"  # v9: no weak-evidence promotion before 32 s


def test_helpers_match_v9_slides_agent():
    pairs = [(ACTIVE, DRAFT), (DRAFT, ACTIVE), (ACTIVE, ACTIVE),
             (_spec("A b", ["x"], takeaway="Scalable learning wins"), _spec("", ["y"], takeaway="learning wins at scale"))]
    for a, b in pairs:
        assert P.title_word_overlap(a.title, b.title) == slides_agent._title_word_overlap(a.title, b.title)
        assert P.takeaway_overlap(a.takeaway, b.takeaway) == slides_agent._takeaway_overlap(a.takeaway, b.takeaway)
        assert P.is_near_duplicate(a, b) == slides_agent._is_near_duplicate(a, b)
        assert P.node_label_overlap(a, b) == slides_agent._node_label_overlap(a, b)


# ---------------------------------------------------------------------------------------------------------
# veritasium_eval replay: recorded v9 ticks, v9 vs v10 policy on the same drafts
# ---------------------------------------------------------------------------------------------------------

# (video_t, gate action, LLM title, archetype, p_topic_shifted) from runs/live_stage/v9_veritasium_eval/slides_summary.json
V9_VERITASIUM_TICKS = [
    (654.07, "new_slide", "Do Potentials Influence Reality?", "dialectic", 0.5859),
    (669.15, "update_slide", "Do Potentials Influence Reality?", "dialectic", 0.0598),
    (698.32, "update_slide", "Potentials vs. Physical Reality", "concept_map", 0.0642),
    (737.14, "new_slide", "Potentials: Math Trick or Reality?", "dialectic", 0.6674),
    (770.82, "new_slide", "Bohm's Security Clearance Denied", "causal_chain", 0.7991),
    (785.98, "update_slide", "Bohm's Dissertation Crisis", "causal_chain", 0.4724),
    (801.04, "update_slide", "Bohm's Post-War Academic Exile", "causal_chain", 0.3236),
    (816.13, "update_slide", "Bohm's Academic Exile", "causal_chain", 0.125),
    (850.57, "update_slide", "Bohm's Academic Exile and Departure", "causal_chain", 0.3116),
]
VERITASIUM_BEATS = {
    "potentials": {"potential", "potentials"},
    "groves_manhattan": {"groves", "manhattan"},
    "dissertation_classified": {"dissertation", "classified"},
    "huac_princeton": {"princeton", "committee", "investigation"},
    "exile_brazil_israel": {"brazil", "israel", "outcast"},
    "aharonov": {"aharonov"},
}
_STOP = set("that this with from were when there their they them have would could which what about after into then "
            "than been being also even just only most more much some such very well".split())


def _words(t: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+", t.lower().replace("'s", "")) if len(w) >= 4 and w not in _STOP]


def _surrogate_draft(title: str, archetype: str, speech: str, active: SlideSpec | None, update: bool) -> SlideSpec:
    """Deterministic stand-in for the LLM draft: top-3 salient new sentences + active nodes still being discussed."""
    sents = [s.strip() for s in re.findall(r"[^.!?]+[.!?]?", speech) if len(_words(s)) >= 3]

    def salience(s: str) -> float:
        return sum(w[:1].isupper() for w in s.split()[1:]) + sum(c.isdigit() for c in s) / 2 + len(_words(s)) / 8

    top = sorted(sorted(sents, key=salience, reverse=True)[:3], key=sents.index)
    new = [" ".join(_words(s)[:7]) for s in top]
    spoken = set(_words(speech))
    carried = [n.label for n in (active.nodes if active is not None and update else [])
               if len(set(n.label.split()) & spoken) >= 2][:2]
    labels = (carried + [n for n in new if all(len(set(n.split()) & set(c.split())) < 3 for c in carried)])[:4]
    return _spec(title, labels, archetype=archetype)


def _replay(policy: str) -> tuple[list[SlideSpec], list[str]]:
    ep = EXTRA_EPISODES["veritasium_eval"]
    segs = _segments(ep.youtube_id)
    slides: list[SlideSpec] = []
    reasons: list[str] = []
    active, opened, prev_t = None, 0.0, ep.start_s
    for t, action, title, arch, p in V9_VERITASIUM_TICKS:
        speech = " ".join(s["text"] for s in segs if prev_t < s["start"] <= t)
        draft = _surrogate_draft(title, arch, speech, active, action == "update_slide")
        if active is None:
            slides.append(draft)
            opened = t
        else:
            dwell = t - opened
            if policy == "v9":
                pol = slides_agent._prime_chapter_policy(active, draft, dwell, action=action,
                                                         p_topic_shifted=p, quant_pivot=False)
                new = pol == "split" or pol == "promote"
                reasons.append(pol)
            else:
                ex = P.explain_v10_chapter_policy(active, draft, dwell, p, action=action)
                new = ex["policy"] == "promote"
                reasons.append(ex["reason"])
            if new:
                slides.append(draft)
                opened = t
            else:
                slides[-1] = draft
        active, prev_t = draft, t
    return slides, reasons


def _beats(slides: list[SlideSpec]) -> set[str]:
    got: set[str] = set()
    for s in slides:
        ws = {w for n in s.nodes for w in n.label.split()}
        got |= {b for b, keys in VERITASIUM_BEATS.items() if ws & keys}
    return got


def test_veritasium_replay_v9_reproduces_the_collapse():
    slides, _ = _replay("v9")
    assert len(slides) == 3  # the recorded run also ended with 3 slides
    assert slides[-1].title == "Bohm's Academic Exile and Departure"
    lost = {"groves_manhattan", "huac_princeton"} - _beats(slides)
    assert lost == {"groves_manhattan", "huac_princeton"}  # what the critics said was erased


def test_veritasium_replay_v10_preserves_five_chapters():
    slides, reasons = _replay("v10")
    assert len(slides) >= 5
    beats = _beats(slides)
    assert {"potentials", "groves_manhattan", "huac_princeton", "aharonov"} <= beats
    assert len(beats) >= 5
    titles = [s.title for s in slides]
    assert "Bohm's Security Clearance Denied" in titles and "Bohm's Post-War Academic Exile" in titles
    assert "anti_overwrite" in reasons and "full_turnover" in reasons
    # the Potentials opening is never split by the new rules (no over-split)
    assert sum("Potential" in t for t in titles) == 2


# ---------------------------------------------------------------------------------------------------------
# YouTube ad / broken frame
# ---------------------------------------------------------------------------------------------------------

W, H = 941, 1059
PLAYER = (0, 48, W, 598)


def _page(fill_player) -> Image.Image:
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, W, 47), fill=(15, 15, 15))  # header
    fill_player(im, d)
    d.text((10, 610), "Do we know how magnets work yet?", fill=(10, 10, 10))
    return im


def _scene(im: Image.Image, d: ImageDraw.ImageDraw) -> None:
    for y in range(PLAYER[1], PLAYER[3]):
        for x in range(0, W, 8):
            d.line((x, y, x + 7, y), fill=((x * 3 + y) % 200 + 30, (y * 2) % 180 + 40, (x + y * 5) % 160 + 60))
    d.ellipse((440, 300, 500, 360), fill=(255, 204, 0))  # Veritasium's yellow ball: yellow, not at the edge


def _live(im, d):
    _scene(im, d)
    d.rectangle((0, PLAYER[3] - 4, 400, PLAYER[3] - 2), fill=(255, 0, 0))  # red content progress bar


def _ad(im, d):
    _scene(im, d)
    d.rectangle((0, PLAYER[3] - 4, 160, PLAYER[3] - 2), fill=(255, 204, 0))  # yellow ad progress bar
    d.rounded_rectangle((20, 480, 240, 520), 8, fill=(40, 40, 40))
    d.text((30, 492), "Sponsored · 1 of 2   Learn more", fill=(255, 255, 255))


def _black(im, d):
    d.rectangle(PLAYER, fill=(0, 0, 0))


def _error(im, d):
    d.rectangle(PLAYER, fill=(40, 40, 40))
    d.ellipse((300, 300, 340, 340), outline=(255, 255, 255), width=3)
    d.rectangle((355, 305, 640, 318), fill=(240, 240, 240))  # "Something went wrong. Refresh or try again later."
    d.rectangle((355, 325, 420, 336), fill=(240, 240, 240))  # "Learn more"


def _spinner(im, d):
    d.rectangle(PLAYER, fill=(0, 0, 0))
    d.arc((450, 300, 490, 340), 0, 270, fill=(255, 255, 255), width=4)


def _dark_scene(im, d):
    d.rectangle(PLAYER, fill=(0, 0, 0))
    d.rectangle((300, 520, 640, 540), fill=(250, 250, 250))  # a white caption line on a dark shot


def test_frame_black_is_decisive_without_model():
    gate = FakeGate({})
    r = P.detect_youtube_ad_or_broken_frame(_page(_black), gate)
    assert r["verdict"] == "black_or_blank" and r["is_broken"] and not r["needs_review"]
    assert r["source"] == "visual" and gate.calls == []


def test_frame_error_card():
    r = P.detect_youtube_ad_or_broken_frame(_page(_error))
    assert r["verdict"] == "error_or_loading" and r["is_broken"] and r["confidence"] >= P.VISUAL_DECISIVE


def test_frame_ad_progress_bar_on_page_and_on_cropped_player():
    r = P.detect_youtube_ad_or_broken_frame(_page(_ad))
    assert r["verdict"] == "commercial_ad" and r["is_ad"] and r["visual"]["ad_bar"]["length_px"] >= 150
    crop = _page(_ad).crop(PLAYER)  # landscape input is taken as the player itself
    assert P.detect_youtube_ad_or_broken_frame(crop)["verdict"] == "commercial_ad"


def test_frame_live_needs_model_to_confirm():
    r = P.detect_youtube_ad_or_broken_frame(_page(_live))
    assert r["verdict"] == "live_episode" and r["visual"]["ad_bar"] is None
    assert r["needs_review"] and not r["is_live"]  # pixels alone cannot confirm a live picture
    gate = FakeGate({"youtube_frame": {"choice": "live_episode", "confidence": 0.93}})
    r = P.detect_youtube_ad_or_broken_frame(_page(_live), gate)
    assert r["is_live"] and r["source"] == "visual+model" and r["confidence"] == 0.93
    block = gate.calls[0]["input"][1]
    assert block["type"] == "image" and block["mime_type"] == "image/jpeg"
    assert gate.calls[0]["questions"] is P.YOUTUBE_FRAME_QUESTIONS


def test_frame_spinner_goes_to_model_and_model_paths():
    assert P.detect_youtube_ad_or_broken_frame(_page(_spinner))["is_broken"]  # a thin spinner on black
    r = P.detect_youtube_ad_or_broken_frame(_page(_dark_scene))
    assert r["verdict"] == "error_or_loading" and r["needs_review"]  # could be a dark shot: not decisive
    ad = P.detect_youtube_ad_or_broken_frame(_page(_live), FakeGate({"youtube_frame": {"choice": "commercial_ad", "confidence": 0.9}}))
    assert ad["is_ad"] and not ad["needs_review"]
    low = P.detect_youtube_ad_or_broken_frame(_page(_live), FakeGate({"youtube_frame": {"choice": "live_episode", "confidence": 0.6}}))
    assert low["verdict"] == "review" and low["needs_review"] and not low["is_live"]
    other = P.detect_youtube_ad_or_broken_frame(_page(_live), FakeGate({"youtube_frame": {"choice": "other", "confidence": 0.97}}))
    assert other["verdict"] == "review"
    err = P.detect_youtube_ad_or_broken_frame(_page(_live), FakeGate(exc=TimeoutError("timed out")))
    assert err["verdict"] == "review" and err["error"].startswith("TimeoutError")


REAL_FRAMES = {
    # critic-confirmed: German "Trader Webinar" mid-roll while clock.json said isAd=false
    "v9_veritasium_eval/shots/slide_01_final_737s_youtube.png": "commercial_ad",
    # critic-confirmed: Deutsche Bahn "Sponsored · 1 of 2"
    "v9_hinton/shots/slide_05_final_548s_youtube.png": "commercial_ad",
    # critic-confirmed: "Something went wrong. Refresh or try again later."
    "v7_hinton/shots/slide_01_final_455s_youtube.png": "error_or_loading",
    "v9_hinton/shots/wiki_01_373s_youtube.png": "error_or_loading",
    # live episode with an "Includes paid promotion" chip: must not be called an ad
    "v9_veritasium_eval/shots/slide_01_open_654s_youtube.png": "live_episode",
}


@pytest.mark.parametrize("rel,expected", sorted(REAL_FRAMES.items()))
def test_frame_real_captures(rel, expected):
    path = RUNS / rel
    if not path.is_file():
        pytest.skip(f"{rel} absent (runs/ is gitignored)")
    r = P.detect_youtube_ad_or_broken_frame(Image.open(path))
    assert r["verdict"] == expected
    if expected != "live_episode":
        assert not r["needs_review"] and r["source"] == "visual"
    assert r["latency_ms"] < 250


# ---------------------------------------------------------------------------------------------------------
# Lint, strategy overrides
# ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("module", ["bench/live_stage/speaker_diarizer.py", "bench/live_stage/v10_policy.py"])
def test_decision_lint_strict_zero_findings(module):
    if LINT is None:
        pytest.skip("decision_lint.py not found")
    proc = subprocess.run([sys.executable, str(LINT), "--strict", "--py", str(REPO / module)],
                          capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    counts = re.findall(r": (\d+) finding\(s\)", proc.stdout)
    assert counts and all(c == "0" for c in counts), proc.stdout


def test_youtube_questions_lint_clean_programmatically():
    lint = _lint_module()
    assert lint.lint(P.YOUTUBE_FRAME_QUESTIONS) == []
    assert "other" in P.YOUTUBE_FRAME_QUESTIONS["youtube_frame"]["criteria"]


def test_v10_strategy_overrides_apply_to_v9():
    before = dataclasses.asdict(V9_BROADCAST_PRIME)
    ov = P.build_v10_strategy_overrides(V9_BROADCAST_PRIME)
    v10 = dataclasses.replace(V9_BROADCAST_PRIME, **ov)
    assert v10.version == "v10_ambient_room" and v10.min_slide_dwell_video_s == 22.0
    assert {**V9_BROADCAST_PRIME.cutoffs}.items() <= v10.cutoffs.items()
    assert v10.cutoffs["youtube_frame"] == P.YOUTUBE_FRAME_CUTOFF and "speaker_attribution" in v10.cutoffs
    assert v10.slides_system_prompt.startswith(V9_BROADCAST_PRIME.slides_system_prompt)
    assert "SPEAKER LABELS" in v10.slides_system_prompt and "NEVER ERASE A BEAT" in v10.slides_system_prompt
    assert dataclasses.asdict(V9_BROADCAST_PRIME) == before  # the base is not mutated
    assert P.build_v10_strategy_overrides() == ov  # default base is V9_BROADCAST_PRIME
