"""Tests for the live-stage SQLite experiment tracker and the famous-podcast catalog."""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import fields
from pathlib import Path
from urllib.parse import urlparse

import pytest

from bench.live_stage import experiment_db as edb
from bench.live_stage.podcast_catalog import (
    EPISODE_PROVENANCE,
    EXTRA_EPISODES,
    OBSTRUCTION_COURSE,
    OBSTRUCTION_TYPES,
    PODCAST_SHOW_MAP,
    all_episodes,
    google_search_url,
    verify_episode_window,
)
from bench.live_stage.transcript_clock import EPISODES, EpisodeSpec

REPO_RUNS = Path(__file__).resolve().parents[1] / "runs" / "live_stage"


def _critique(score: float, axis: float = 7.0, **extra) -> dict:
    return {
        "strategy": "v6_unfiltered",
        "episode_id": "lex_train",
        "composite_score": score,
        "axes": {a: {"score": axis, "rationale": "r"} for a in edb.CRITIQUE_AXES},
        "top_defects": ["arrow crossing on slide 2", "late pivot"],
        **extra,
    }


def _make_run(root: Path, name: str = "v6_lex_karpathy", *, metrics_name: str = "metrics.json",
              critics: dict[str, float] | None = None, plain_critique: float | None = 71.0,
              research_extra: dict | None = None) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / metrics_name).write_text(json.dumps({
        "episode_id": "lex_train", "split": "train", "strategy": "v6_unfiltered",
        "wall_seconds": 121.5, "slides_count": 3, "slide_updates": 9, "lookups_count": 4,
        "slides_mean_ms": 2500.0, "slides_p95_ms": 3100.0, "research_mean_ms": 3300.0,
        "zero_overlap_rate": 1.0, "zero_crossing_rate": 0.67, "zero_overflow_rate": 1.0,
        "slides_hygiene_pass_rate": 0.9, "research_hygiene_pass_rate": 0.75,
    }))
    (d / "slides_summary.json").write_text(json.dumps({"agent": "slides", "unique_slides": 3, "total_updates": 9}))
    research = {
        "agent": "research", "lookup_count": 4, "mean_total_ms": 3300.0,
        "lookups": [
            {"article_title": "Language model", "obstruction": {"type": "cookie", "dismissed_ok": True}},
            {"article_title": "NYT", "obstruction": {"type": "paywall", "action_taken": "backtrack",
                                                      "backtracked_to": "https://en.wikipedia.org/wiki/GPT"}},
            {"article_title": "Bengio 2003", "google_ai_fallback": True},
        ],
        **(research_extra or {}),
    }
    (d / "research_summary.json").write_text(json.dumps(research))
    (d / "clock.json").write_text(json.dumps({"updated_ts": 1796397659.821}))
    if plain_critique is not None:
        (d / "vision_critique.json").write_text(json.dumps(_critique(plain_critique)))
    for model, score in (critics or {}).items():
        (d / f"vision_critique_{model}.json").write_text(json.dumps(_critique(score, axis=score / 10)))
    return d


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    return edb.init_db(tmp_path / "exp.db")


def _q(db: Path, sql: str, *args):
    with sqlite3.connect(db) as c:
        return c.execute(sql, args).fetchall()


# --------------------------------------------------------------------------- schema

def test_init_db_creates_three_normalized_tables(db: Path):
    tables = {r[0] for r in _q(db, "SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"runs", "critiques", "obstruction_drills"} <= tables
    run_cols = [r[1] for r in _q(db, "PRAGMA table_info(runs)")]
    assert run_cols == list(edb.RUN_COLUMNS)
    crit_cols = {r[1] for r in _q(db, "PRAGMA table_info(critiques)")}
    assert set(edb.CRITIQUE_AXES) | {"run_id", "critic_model", "composite_score", "top_defects_json"} <= crit_cols
    fks = _q(db, "PRAGMA foreign_key_list(critiques)")
    assert fks and fks[0][2] == "runs"
    edb.init_db(db)  # re-init is harmless


def test_critique_requires_existing_run(db: Path):
    with pytest.raises(sqlite3.IntegrityError):
        edb.record_critique("ghost_run", "claude-opus-5-5", _critique(50), db_path=db)


# --------------------------------------------------------------------------- runs

def test_record_run_reads_metrics_fallback_and_counts_obstructions(tmp_path: Path, db: Path):
    d = _make_run(tmp_path / "runs")
    row = edb.record_run_from_dir(d, unfiltered_web=True, llm_model="gemini-4-neon", db_path=db)
    assert row["run_id"] == "v6_lex_karpathy"
    assert row["podcast_show"] == "Lex Fridman Podcast"  # resolved via PODCAST_SHOW_MAP
    assert row["split"] == "train" and row["host"] == "waffle" and row["unfiltered_web"] == 1
    assert row["slides_hygiene_rate"] == 0.9 and row["research_hygiene_rate"] == 0.75
    assert (row["obstructions_detected"], row["obstructions_dismissed"],
            row["paywall_backtracks"], row["google_ai_fallbacks"]) == (2, 1, 1, 1)
    assert row["created_at"].startswith("2026-12-04")
    assert row["critics"] == [edb.DEFAULT_CRITIC_MODEL]


def test_summary_json_and_explicit_counters_take_precedence(tmp_path: Path, db: Path):
    d = _make_run(tmp_path / "runs", "v6_x", metrics_name="summary.json",
                  research_extra={"obstructions_detected": 7, "paywall_backtracks": 3})
    row = edb.record_run_from_dir(d, podcast_show="Custom Show", db_path=db)
    assert row["podcast_show"] == "Custom Show"
    assert row["obstructions_detected"] == 7 and row["paywall_backtracks"] == 3
    assert row["obstructions_dismissed"] == 1  # still tallied from lookups


def test_record_run_is_idempotent_and_preserves_created_at(tmp_path: Path, db: Path):
    d = _make_run(tmp_path / "runs", critics={"claude-opus-5-5": 80.0})
    edb.record_run_from_dir(d, notes="first", db_path=db)
    first_created = _q(db, "SELECT created_at FROM runs")[0][0]
    (d / "clock.json").write_text(json.dumps({"updated_ts": 1.0}))  # would change created_at
    edb.record_run_from_dir(d, notes="second", db_path=db)
    edb.record_run_from_dir(d, notes="second", db_path=db)
    assert _q(db, "SELECT COUNT(*) FROM runs") == [(1,)]
    assert _q(db, "SELECT COUNT(*) FROM critiques") == [(2,)]
    assert _q(db, "SELECT notes, created_at FROM runs") == [("second", first_created)]


def test_run_dir_without_metadata_is_rejected(tmp_path: Path, db: Path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError):
        edb.record_run_from_dir(tmp_path / "empty", db_path=db)


# --------------------------------------------------------------------------- critiques

def test_multi_model_critic_files_are_all_recorded(tmp_path: Path, db: Path):
    d = _make_run(tmp_path / "runs", critics={"claude-opus-5-5": 82.0, "claude-fable-5-2": 78.0, "gpt-6.2-sol": 74.0})
    row = edb.record_run_from_dir(d, db_path=db)
    assert sorted(row["critics"]) == sorted([edb.DEFAULT_CRITIC_MODEL, "claude-opus-5-5", "claude-fable-5-2", "gpt-6.2-sol"])
    got = dict(_q(db, "SELECT critic_model, composite_score FROM critiques"))
    assert got == {"gemini-4-neon": 71.0, "claude-opus-5-5": 82.0, "claude-fable-5-2": 78.0, "gpt-6.2-sol": 74.0}
    defects = json.loads(_q(db, "SELECT top_defects_json FROM critiques LIMIT 1")[0][0])
    assert defects == ["arrow crossing on slide 2", "late pivot"]
    assert _q(db, "SELECT visual_craft FROM critiques WHERE critic_model='claude-opus-5-5'") == [(8.2,)]


def test_record_critique_upserts_one_row_per_critic(tmp_path: Path, db: Path):
    edb.record_run_from_dir(_make_run(tmp_path / "runs", plain_critique=None), db_path=db)
    edb.record_critique("v6_lex_karpathy", "claude-opus-5-5", _critique(60), critic_thread="t-1", db_path=db)
    edb.record_critique("v6_lex_karpathy", "claude-opus-5-5", _critique(65), critic_thread="t-2", db_path=db)
    assert _q(db, "SELECT composite_score, critic_thread FROM critiques") == [(65.0, "t-2")]
    with pytest.raises(ValueError):
        edb.record_critique("v6_lex_karpathy", "x", {"axes": {}}, db_path=db)


def test_leaderboard_and_progression(tmp_path: Path, db: Path):
    root = tmp_path / "runs"
    for name, strat, ep, score in [("v1_a", "v1_baseline", "hinton_train", 30.0),
                                   ("v5_a", "v5_master", "hinton_train", 74.0),
                                   ("v5_b_eval", "v5_master", "harari_eval", 66.0),
                                   ("v10_a", "v10_future", "hinton_train", 90.0)]:
        d = root / name
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps({"strategy": strat, "episode_id": ep, "wall_seconds": 100}))
        (d / "vision_critique.json").write_text(json.dumps(_critique(score)))
    (root / "v6_uncritiqued").mkdir()
    (root / "v6_uncritiqued" / "metrics.json").write_text(json.dumps({"strategy": "v6_x", "episode_id": "lex_train"}))
    (root / "not_a_run").mkdir()  # skipped with a warning, not fatal
    assert len(edb.backfill_existing_runs(root, db_path=db)) == 5

    board = edb.get_leaderboard(db)
    assert [r["run_id"] for r in board] == ["v10_a", "v5_a", "v5_b_eval", "v1_a", "v6_uncritiqued"]
    assert board[0]["rank"] == 1 and board[-1]["rank"] is None
    assert board[2]["split"] == "eval" and board[2]["podcast_show"] == "Diary of a CEO"

    prog = edb.get_progression_series(db)
    assert prog["strategies"] == ["v1_baseline", "v5_master", "v6_x", "v10_future"]  # numeric, not lexical
    assert [p["composite"] for p in prog["series"]["hinton_train"]] == [30.0, 74.0, None, 90.0]
    assert prog["mean_by_strategy"] == [30.0, 70.0, None, 90.0]
    assert prog["eval_episodes"] == ["harari_eval"]
    assert prog["axes_by_strategy"]["v5_master"]["visual_craft"] == 7.0


# --------------------------------------------------------------------------- drills

def test_obstruction_drill_recording_and_export(tmp_path: Path, db: Path):
    stop = OBSTRUCTION_COURSE[4]
    kw = {"drill_suite": "v6_unfiltered_course", "site_name": stop["site_name"], "url": stop["url"],
              "expected_type": stop["expected_type"], "detected_class": "paywall_deadend", "action_taken": "backtrack",
              "backtracked_to": "https://en.wikipedia.org/wiki/Nvidia", "resolution_ms": 1830.5, "db_path": db}
    edb.record_obstruction_drill(**kw)
    edb.record_obstruction_drill(**{**kw, "final_hygiene_pass": True})  # upsert, same suite+url
    rows = _q(db, "SELECT expected_type, action_taken, final_hygiene_pass FROM obstruction_drills")
    assert rows == [(stop["expected_type"], "backtrack", 1)]
    with pytest.raises(ValueError):
        edb.record_obstruction_drill(**{**kw, "expected_type": "captcha"})

    out = tmp_path / "snap.json"
    data = edb.export_json(db, out)
    assert json.loads(out.read_text())["obstruction_drills"][0]["resolution_ms"] == 1830.5
    assert set(data) >= {"runs", "critiques", "obstruction_drills", "leaderboard"}


def test_cli_backfill_and_leaderboard(tmp_path: Path, capsys):
    _make_run(tmp_path / "runs", critics={"claude-opus-5-5": 80.0})
    db = tmp_path / "cli.db"
    assert edb.main(["--db", str(db), "backfill", "--runs-root", str(tmp_path / "runs")]) == 0
    out = capsys.readouterr().out
    assert "backfilled 1 runs" in out and "v6_lex_karpathy" in out and "75.50" in out


@pytest.mark.skipif(not (REPO_RUNS / "v5_hinton").is_dir(), reason="local benchmark runs not present")
def test_backfill_real_runs_is_idempotent(tmp_path: Path):
    db = tmp_path / "real.db"
    edb.backfill_existing_runs(REPO_RUNS, db_path=db)
    n1 = _q(db, "SELECT (SELECT COUNT(*) FROM runs), (SELECT COUNT(*) FROM critiques)")
    edb.backfill_existing_runs(REPO_RUNS, db_path=db)
    assert _q(db, "SELECT (SELECT COUNT(*) FROM runs), (SELECT COUNT(*) FROM critiques)") == n1
    board = {r["run_id"]: r for r in edb.get_leaderboard(db)}
    assert board["v5_hinton"]["composite_mean"] == 74.5
    assert board["v5_harari_eval"]["split"] == "eval"
    assert board["v1_hinton"]["composite_mean"] < board["v5_hinton"]["composite_mean"]


# --------------------------------------------------------------------------- catalog

YT_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")


def test_extra_episodes_match_episode_spec():
    assert 5 <= len(EXTRA_EPISODES) <= 6
    assert set(EXTRA_EPISODES).issubset(set(EPISODES))  # wired cleanly into EPISODES
    assert len(all_episodes()) == 9
    spec_fields = {f.name for f in fields(EpisodeSpec)}
    for eid, ep in EXTRA_EPISODES.items():
        assert isinstance(ep, EpisodeSpec) and ep.episode_id == eid
        assert spec_fields == set(vars(ep))
        assert YT_ID.match(ep.youtube_id), ep.youtube_id
        assert ep.end_s - ep.start_s == pytest.approx(240.0)
        assert ep.split in ("train", "eval") and ep.split in eid
        assert urlparse(ep.initial_wiki).netloc == "en.wikipedia.org"
        assert eid in PODCAST_SHOW_MAP and eid in EPISODE_PROVENANCE
    assert {e.split for e in EXTRA_EPISODES.values()} == {"train", "eval"}
    assert len({e.youtube_id for e in all_episodes().values()}) == len(all_episodes())


def test_show_map_covers_every_episode_and_target_shows():
    assert set(all_episodes()) <= set(PODCAST_SHOW_MAP)
    shows = set(PODCAST_SHOW_MAP.values())
    assert {"Diary of a CEO", "Lex Fridman Podcast", "Huberman Lab", "Dwarkesh Podcast"} <= shows
    assert PODCAST_SHOW_MAP["dwarkesh_eval"] == "Dwarkesh Podcast"


def test_obstruction_course_schema():
    assert set(OBSTRUCTION_TYPES) == set(edb.DRILL_TYPES)
    assert {o["expected_type"] for o in OBSTRUCTION_COURSE} == set(OBSTRUCTION_TYPES)
    for o in OBSTRUCTION_COURSE:
        assert {"site_name", "url", "expected_type", "verified"} <= set(o)
        u = urlparse(o["url"])
        assert u.scheme == "https" and u.netloc and "{" not in o["url"]
        assert o.get("pairs_with") in (None, *all_episodes())
    assert len({o["url"] for o in OBSTRUCTION_COURSE}) == len(OBSTRUCTION_COURSE)
    assert google_search_url("Bengio 2003 LM").endswith("q=Bengio+2003+LM&hl=en")


@pytest.mark.parametrize("eid", sorted(EXTRA_EPISODES))
def test_cached_transcript_windows_are_rich_and_sponsor_free(eid: str):
    r = verify_episode_window(EXTRA_EPISODES[eid])
    if not r["cached"]:
        pytest.skip("transcript cache is gitignored; run yt-transcript to populate")
    assert r["window_segments"] == EPISODE_PROVENANCE[eid]["window_segments"]
    assert r["transcript_segments"] == EPISODE_PROVENANCE[eid]["transcript_segments"]
    assert r["window_words"] >= 550  # ~2.3+ words/s: content-packed speech, not silence
    assert r["sponsor_hits"] == []
