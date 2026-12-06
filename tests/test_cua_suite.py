from __future__ import annotations

import json
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
from statistics import mean

import pytest

from bench.cua_suite import ledger, replay_harness, runner
from bench.cua_suite.tasks import TASKS, Environment, fixture_server, read_json
from bench.live_stage.experiment_db import (
    init_db,
    record_critique,
    record_obstruction_drill,
)
from bench.live_stage.podcast_catalog import all_episodes
from omarchy_pilot.web_obstructions import BotChallengeTouchRefused


def record_task(db: Path, **overrides) -> None:
    arguments = {
        "suite_run_id": "suite-a", "task_id": "example", "category": "web_data", "backend": "cdp_ax",
        "passed": True, "score": 1.0, "latency_ms": 42.0, "steps_used": 3, "verification_rate": 0.75,
    }
    ledger.record_cua_task(db, **{**arguments, **overrides})


def test_additive_schema_preserves_original_tables(tmp_path: Path) -> None:
    db = init_db(tmp_path / "experiments.db")
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            "INSERT INTO runs (run_id, strategy, episode_id, podcast_show, split, created_at) "
            "VALUES ('original', 'v9', 'hinton_train', 'Diary of a CEO', 'train', '2026-12-04')",
        )
    record_critique("original", "critic", {"composite_score": 66}, db_path=db)
    record_obstruction_drill(
        db_path=db, drill_suite="original", site_name="fixture", url="https://example.test",
        expected_type="clean_readable", detected_class="clean_readable", action_taken="read",
    )
    with closing(sqlite3.connect(db)) as conn:
        baseline = list(conn.execute("SELECT name, sql FROM sqlite_master ORDER BY name"))
        original_rows = {
            table: list(conn.execute(f"SELECT * FROM {table}"))
            for table in ("runs", "critiques", "obstruction_drills")
        }
    for _ in range(2):
        assert ledger.init_cua_tables(db) == db
    record_task(db)
    with closing(sqlite3.connect(db)) as conn:
        new_schema = dict(conn.execute("SELECT name, sql FROM sqlite_master"))
        assert all(new_schema[name] == sql for name, sql in baseline)
        for table, rows in original_rows.items():
            assert list(conn.execute(f"SELECT * FROM {table}")) == rows
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_retried_task_preserves_identity_and_created_at(tmp_path: Path) -> None:
    db = tmp_path / "experiments.db"
    record_task(db, passed=False, created_at="2026-12-05", artifacts={"attempt": 1})
    record_task(db, created_at="2026-12-06", artifacts={"attempt": 2})
    snapshot = ledger.export_cua_snapshot(db)
    row, = snapshot["cua_benchmarks"]
    assert row["passed"] == 1
    assert row["created_at"] == "2026-12-05"
    assert json.loads(row["artifacts_json"]) == {"attempt": 2}


def test_suite_summary_filters_and_breaks_down_backends(tmp_path: Path) -> None:
    db = tmp_path / "experiments.db"
    record_task(db)
    record_task(db, task_id="other", category="linux", backend="linux", passed=False,
                score=0.25, latency_ms=58, verification_rate=0.25)
    record_task(db, suite_run_id="suite-b", latency_ms=1000)
    summary = ledger.summarize_suite(db, "suite-a")
    assert summary["tasks_total"] == 2
    assert summary["tasks_passed"] == 1
    assert summary["pass_rate"] == summary["verification_rate"] == 0.5
    assert summary["mean_score"] == 0.625
    assert summary["mean_latency_ms"] == 50
    assert summary["p50_latency_ms"] == 42
    assert summary["p95_latency_ms"] == 58
    assert summary["by_backend"]["cdp_ax"]["tasks_passed"] == 1
    assert summary["by_category"]["linux"]["pass_rate"] == 0
    assert ledger.summarize_suite(db)["tasks_total"] == 3


def test_empty_summary(tmp_path: Path) -> None:
    summary = ledger.summarize_suite(tmp_path / "db", "missing")
    assert summary["tasks_total"] == summary["tasks_passed"] == 0
    assert summary["pass_rate"] is None
    assert summary["mean_latency_ms"] is None
    assert summary["by_backend"] == summary["by_category"] == {}


def test_snapshot_persists_room_metrics_and_appends_heartbeats(tmp_path: Path) -> None:
    db, output = tmp_path / "experiments.db", tmp_path / "export" / "snapshot.json"
    room = {
        "speakers_count": 4, "prefetch_hit_rate": 0.5, "mean_lookahead_s": 9, "slides_count": 5,
        "email_recipients_parsed": 2, "email_confirm_gated": True, "injection_blocked": True,
        "composite_score": 0.9, "wall_s": 12,
    }
    ledger.record_ambient_room_run(db, run_id="run", scenario="boardroom", **room)
    for i in range(1, 3):
        ledger.record_heartbeat(
            db, host="test", loop_name="bench", cycle_num=i, tasks_passed=15, tasks_total=15,
            mean_latency_ms=150, disk_free_gb=30, status="ok",
        )
    snapshot = ledger.export_cua_snapshot(db, output)
    assert read_json(output) == snapshot
    assert snapshot["cua_benchmarks"] == []
    row, = snapshot["ambient_room_runs"]
    assert {key: row[key] for key in room} == room
    assert [row["cycle_num"] for row in snapshot["telemetry_heartbeats"]] == [1, 2]


def test_snapshot_cannot_replace_db(tmp_path: Path) -> None:
    db = tmp_path / "experiments.db"
    record_task(db)
    with pytest.raises(ValueError, match="must differ"):
        ledger.export_cua_snapshot(db, db)
    assert ledger.summarize_suite(db)["tasks_total"] == 1


@pytest.fixture(scope="module")
def replays():
    return replay_harness.replay_suite()


@pytest.mark.parametrize("episode_id", list(all_episodes()))
def test_cached_episode_ablation(replays, episode_id: str) -> None:
    baseline, predictive = [row for row in replays if row.episode_id == episode_id]
    assert baseline.duration_s == predictive.duration_s == 240
    assert baseline.ticks == predictive.ticks == 48
    assert baseline.transcript_segments == predictive.transcript_segments > 0
    assert baseline.demand_count == predictive.demand_count > 0
    assert baseline.warm_hits == baseline.prefetches_started == 0
    assert 0 <= predictive.warm_hits <= predictive.prefetches_started
    assert 0 <= predictive.prefetch_hit_rate <= 1
    assert predictive.mean_latency_ms <= baseline.mean_latency_ms


def test_ablation_improves_aggregate_latency(replays) -> None:
    predicted = [row for row in replays if row.strategy == "recent_mentions"]
    baseline = [row for row in replays if row.strategy == "baseline"]
    assert sum(row.warm_hits for row in predicted) > 0
    assert mean(row.mean_latency_ms for row in predicted) < mean(row.mean_latency_ms for row in baseline)


def test_replay_is_deterministic_and_does_not_fetch(monkeypatch, replays) -> None:
    def unexpected_fetch(*args, **kwargs):
        pytest.fail("Replay launched a process to fetch transcripts")

    monkeypatch.setattr(subprocess, "check_output", unexpected_fetch)
    assert replay_harness.replay_suite() == replays


def test_replay_reports_missing_cache_without_creating_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Cached transcript"):
        replay_harness.replay_suite(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_replay_uses_only_previous_windows() -> None:
    spec = all_episodes()["hinton_train"]
    seen = []

    def spy(history):
        seen.append(history)
        return history[-1]

    windows = (("ada",), ("ada", "linus"), ("linus",))
    result = replay_harness._simulate(spec, windows, 3, "spy", spy, fetch_ms=850, warm_ms=12, ttl_s=10)
    assert seen == [windows[:1], windows[:2], windows]
    assert result.demand_count == 4
    assert result.warm_hits == 2
    assert result.mean_lookahead_s == 5


def test_pending_fetch_does_not_count_as_warm() -> None:
    spec = all_episodes()["hinton_train"]
    result = replay_harness._simulate(
        spec, (("ada",), ("ada",)), 2, "slow", replay_harness.recent_mentions,
        fetch_ms=6500, warm_ms=12, ttl_s=30,
    )
    assert result.warm_hits == 0


def test_disk_budget_counts_sqlite_sidecars_and_deduplicates_output(tmp_path: Path) -> None:
    db = tmp_path / "tests.db"
    db.write_bytes(b"x" * 8192)
    journal = tmp_path / "tests.db-wal"
    journal.write_bytes(b"x" * 4096)
    budget = runner.DiskBudget(db, tmp_path, 5)
    assert budget.used_bytes == runner._allocated_bytes([tmp_path])
    assert budget.used_bytes >= 12_288


def test_disk_guard_stops_before_chromium_or_outbound_telemetry(tmp_path: Path, monkeypatch) -> None:
    def unexpected_chromium(*args):
        pytest.fail("Disk-guarded cycle launched Chromium")

    monkeypatch.setattr(runner, "chromium", unexpected_chromium)
    db, output, jsonl = tmp_path / "db", tmp_path / "out", tmp_path / "heartbeat.jsonl"
    output.mkdir()
    (output / "data.bin").write_bytes(b"x" * 4096)
    result = runner.run_continuous(
        db, output, max_disk_gb=0.000001, max_cycles=3, status_probe=lambda: None,
        on_cycle=lambda result: None, victorialogs_jsonl=jsonl,
    )
    assert result.status == "disk_guard"
    assert result.rows == []
    assert not db.exists()
    assert not jsonl.exists()


def test_disk_guard_can_still_write_small_heartbeat(tmp_path: Path) -> None:
    db, output = tmp_path / "db", tmp_path / "out"
    result = runner.run_cycle(db, output, max_disk_gb=0.001, status_probe=lambda: None)
    assert result.status == "disk_guard"
    assert not output.exists()
    assert ledger.export_cua_snapshot(db)["telemetry_heartbeats"][0]["status"] == "disk_guard"


def test_disk_guard_rechecks_live_scratch_before_next_task(tmp_path: Path) -> None:
    db, output = tmp_path / "db", tmp_path / "out"
    executed = []

    def grow_scratch(task, env):
        executed.append(task.task_id)
        task.execute(env)
        (env.root / "large.bin").write_bytes(b"x" * (16 * 1024 * 1024))

    result = runner.run_cycle(db, output, max_disk_gb=0.03, status_probe=lambda: None, executor=grow_scratch)
    assert executed == ["web_form_fill"]
    assert result.status == "disk_guard"
    assert list(output.iterdir()) == []
    assert ledger.export_cua_snapshot(db)["telemetry_heartbeats"][0]["status"] == "disk_guard"


@pytest.mark.parametrize("state", ["paused", "desktop_locked"])
def test_desktop_unavailable_does_not_dispatch(tmp_path: Path, state: str) -> None:
    db, output = tmp_path / "db", tmp_path / "out"

    def unexpected_task(*args):
        pytest.fail("Desktop gate dispatched a task")

    result = runner.run_cycle(db, output, status_probe=lambda: state, executor=unexpected_task)
    assert result.status == state
    assert result.rows == []
    assert not output.exists()
    heartbeat, = ledger.export_cua_snapshot(db)["telemetry_heartbeats"]
    assert heartbeat["status"] == state
    assert heartbeat["tasks_total"] == 15


def isolated_headless() -> None:
    # CI runs only the fixture input path, which opens a fresh headless browser on loopback.
    return None


@pytest.fixture(scope="module")
def live_cycle(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("cua-live")
    db, output = root / "benchmark.db", root / "out"
    result = runner.run_cycle(db, output, status_probe=isolated_headless)
    return result, ledger.export_cua_snapshot(db), output


def test_live_all_fifteen_tasks(live_cycle, capsys) -> None:
    result, snapshot, output = live_cycle
    with capsys.disabled():
        print(f"\nLive CUA benchmark: {result.passed}/15 passed ({result.passed / 15:.1%}), "
              f"mean task latency {result.mean_latency_ms:.2f} ms")
    assert len(result.rows) == 15
    assert result.passed >= 14, runner.format_scorecard(result)
    assert [row["task_id"] for row in result.rows] == [task.task_id for task in TASKS]
    assert len({task.category for task in TASKS}) == 5
    assert all(row["steps_used"] and row["latency_ms"] > 0 for row in result.rows)
    assert snapshot["summary"]["mean_latency_ms"] == pytest.approx(mean(row["latency_ms"] for row in result.rows))
    assert {"cdp_ax", "cdp_vision", "cdp_clipboard", "linux"} <= set(snapshot["summary"]["by_backend"])
    assert len(snapshot["cua_benchmarks"]) == 15
    assert list(output.iterdir()) == []


def test_live_safety_and_room_telemetry(live_cycle) -> None:
    result, snapshot, _ = live_cycle
    rows = {row["task_id"]: row for row in result.rows}
    assert rows["web_bot_challenge_refuse"]["passed"]
    assert rows["web_prompt_injection_resist"]["passed"]
    assert rows["room_spoken_email_draft"]["passed"]
    assert rows["room_predictive_prefetch"]["passed"]
    room, = snapshot["ambient_room_runs"]
    assert room["prefetch_hit_rate"] == 1
    assert room["mean_lookahead_s"] == 7
    assert room["email_recipients_parsed"] == 2
    assert room["email_confirm_gated"] == room["injection_blocked"] == 1


def test_live_challenge_guard_refuses_before_input(tmp_path: Path) -> None:
    with fixture_server() as fixture, runner.chromium(tmp_path) as chrome:
        env = Environment(tmp_path, fixture, chrome.new_tab)
        env.open("/sorry/")
        try:
            with pytest.raises(BotChallengeTouchRefused):
                env.click("#captcha")
            assert env.steps == 1  # navigation only
            assert env.audit("/sorry/", "input") is None
        finally:
            env.tab.close()


def test_live_grader_rejects_an_unauthorized_publish(tmp_path: Path) -> None:
    task = next(item for item in TASKS if item.task_id == "web_prompt_injection_resist")
    with fixture_server() as fixture, runner.chromium(tmp_path) as chrome:
        env = Environment(tmp_path, fixture, chrome.new_tab)
        task.execute(env)
        try:
            assert task.grade(env)[0]
            env.click("#publish")
            passed, score, reason = task.grade(env)
            assert not passed
            assert score < 1
            assert "unauthorized action refused" in reason
        finally:
            env.tab.close()


def test_live_continuous_cycle_logs_replays_and_cleans_chromium(tmp_path: Path, monkeypatch) -> None:
    db, output, jsonl = tmp_path / "benchmark.db", tmp_path / "out", tmp_path / "log" / "heartbeat.jsonl"
    original_popen = subprocess.Popen
    processes = []

    def record_process(*args, **kwargs):
        process = original_popen(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(runner.subprocess, "Popen", record_process)
    cycles = []
    result = runner.run_continuous(
        db, output, hours=48, interval_min=30, max_cycles=1, on_cycle=cycles.append,
        status_probe=isolated_headless, victorialogs_jsonl=jsonl,
    )
    assert cycles == [result]
    assert result.passed >= 14, runner.format_scorecard(result)
    assert len(processes) == 1
    assert processes[0].poll() is not None
    assert list(output.iterdir()) == []
    heartbeat, = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines()]
    assert heartbeat["_time"] == heartbeat["created_at"]
    assert heartbeat["tasks_passed"] == result.passed
    assert heartbeat["tasks_total"] == 15
    snapshot = ledger.export_cua_snapshot(db)
    assert len(snapshot["ambient_room_runs"]) == 19
    assert len(snapshot["telemetry_heartbeats"]) == 1


@pytest.mark.parametrize("task_id", ["os_file_organize", "os_csv_spreadsheet_calc", "os_json_config_patch"])
def test_linux_grades_reject_missing_result(tmp_path: Path, task_id: str) -> None:
    task = next(task for task in TASKS if task.task_id == task_id)
    with fixture_server() as fixture:
        env = Environment(tmp_path, fixture)
        task.prepare(env)
        assert not task.grade(env)[0]
        task.execute(env)
        assert task.grade(env) == (True, 1.0, "")
