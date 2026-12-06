"""Additive storage for the CUA suite, using the live-stage SQLite connection conventions."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from datetime import UTC, datetime
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from bench.live_stage.experiment_db import DEFAULT_DB_PATH, connect

SCHEMA = """
CREATE TABLE IF NOT EXISTS cua_benchmarks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    suite_run_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    category TEXT NOT NULL,
    backend TEXT NOT NULL,
    passed INTEGER NOT NULL CHECK (passed IN (0, 1)),
    score REAL NOT NULL,
    latency_ms REAL NOT NULL,
    steps_used INTEGER NOT NULL,
    verification_rate REAL NOT NULL,
    error_msg TEXT NOT NULL DEFAULT '',
    artifacts_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    UNIQUE (suite_run_id, task_id)
);
CREATE TABLE IF NOT EXISTS ambient_room_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    scenario TEXT NOT NULL,
    speakers_count INTEGER,
    prefetch_hit_rate REAL,
    mean_lookahead_s REAL,
    slides_count INTEGER,
    email_recipients_parsed INTEGER,
    email_confirm_gated INTEGER CHECK (email_confirm_gated IN (0, 1)),
    injection_blocked INTEGER CHECK (injection_blocked IN (0, 1)),
    composite_score REAL,
    wall_s REAL,
    created_at TEXT NOT NULL,
    UNIQUE (run_id, scenario)
);
CREATE TABLE IF NOT EXISTS telemetry_heartbeats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    host TEXT NOT NULL,
    loop_name TEXT NOT NULL,
    cycle_num INTEGER NOT NULL,
    tasks_passed INTEGER NOT NULL,
    tasks_total INTEGER NOT NULL,
    mean_latency_ms REAL,
    disk_free_gb REAL NOT NULL,
    status TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
"""


def utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def init_cua_tables(db_path: Path | str = DEFAULT_DB_PATH) -> Path:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(path)) as conn, conn:
        conn.executescript(SCHEMA)
    return path


def _record(db_path: Path | str, table: str, values: dict[str, Any], key: tuple[str, ...] = ()) -> None:
    path = init_cua_tables(db_path)
    columns = ", ".join(values)
    placeholders = ", ".join("?" for _ in values)
    statement = f"INSERT INTO {table} ({columns}) VALUES ({placeholders})"
    if key:
        updates = ", ".join(f"{col}=excluded.{col}" for col in values if col not in (*key, "created_at"))
        statement += f" ON CONFLICT ({', '.join(key)}) DO UPDATE SET {updates}"
    with closing(connect(path)) as conn, conn:
        conn.execute(statement, tuple(values.values()))


def record_cua_task(
    db_path: Path | str, *, suite_run_id: str, task_id: str, category: str,
    backend: str, passed: bool, score: float, latency_ms: float, steps_used: int,
    verification_rate: float, error_msg: str = "", artifacts: dict[str, Any] | None = None,
    created_at: str | None = None,
) -> None:
    row = {
        "suite_run_id": suite_run_id, "task_id": task_id, "category": category, "backend": backend,
        "passed": int(passed), "score": score, "latency_ms": latency_ms, "steps_used": steps_used,
        "verification_rate": verification_rate, "error_msg": error_msg,
        "artifacts_json": json.dumps(artifacts or {}, sort_keys=True, allow_nan=False),
        "created_at": created_at or utcnow(),
    }
    _record(db_path, "cua_benchmarks", row, ("suite_run_id", "task_id"))


def record_ambient_room_run(
    db_path: Path | str, *, run_id: str, scenario: str, speakers_count: int | None = None,
    prefetch_hit_rate: float | None = None, mean_lookahead_s: float | None = None,
    slides_count: int | None = None, email_recipients_parsed: int | None = None,
    email_confirm_gated: bool | None = None, injection_blocked: bool | None = None,
    composite_score: float | None = None, wall_s: float | None = None, created_at: str | None = None,
) -> None:
    row = {
        "run_id": run_id, "scenario": scenario, "speakers_count": speakers_count,
        "prefetch_hit_rate": prefetch_hit_rate, "mean_lookahead_s": mean_lookahead_s,
        "slides_count": slides_count, "email_recipients_parsed": email_recipients_parsed,
        "email_confirm_gated": email_confirm_gated, "injection_blocked": injection_blocked,
        "composite_score": composite_score, "wall_s": wall_s, "created_at": created_at or utcnow(),
    }
    _record(db_path, "ambient_room_runs", row, ("run_id", "scenario"))


def record_heartbeat(
    db_path: Path | str, *, host: str, loop_name: str, cycle_num: int, tasks_passed: int,
    tasks_total: int, mean_latency_ms: float | None, disk_free_gb: float, status: str, notes: str = "",
    created_at: str | None = None,
) -> None:
    row = {
        "host": host, "loop_name": loop_name, "cycle_num": cycle_num, "tasks_passed": tasks_passed,
        "tasks_total": tasks_total, "mean_latency_ms": mean_latency_ms, "disk_free_gb": disk_free_gb,
        "status": status, "notes": notes, "created_at": created_at or utcnow(),
    }
    _record(db_path, "telemetry_heartbeats", row)


def latency_percentiles(latencies: Iterable[float]) -> dict[str, float | None]:
    samples = sorted(latencies)
    return {
        f"p{pct}_latency_ms": samples[ceil(len(samples) * pct / 100) - 1] if samples else None
        for pct in (50, 95)
    }


def _summarize(conn: sqlite3.Connection, suite_run_id: str | None) -> dict[str, Any]:
    where = "" if suite_run_id is None else "WHERE suite_run_id = ?"
    args = () if suite_run_id is None else (suite_run_id,)
    metrics = """COUNT(*) AS tasks_total, COALESCE(SUM(passed), 0) AS tasks_passed,
        AVG(CAST(passed AS REAL)) AS pass_rate, AVG(score) AS mean_score,
        AVG(latency_ms) AS mean_latency_ms, AVG(verification_rate) AS verification_rate"""
    result = dict(conn.execute(f"SELECT {metrics} FROM cua_benchmarks {where}", args).fetchone())
    samples = list(conn.execute(f"SELECT category, backend, latency_ms FROM cua_benchmarks {where}", args))
    result.update(latency_percentiles(row["latency_ms"] for row in samples))
    result["suite_run_id"] = suite_run_id
    for field in ("category", "backend"):
        groups = {}
        latencies: dict[str, list[float]] = {}
        for sample in samples:
            latencies.setdefault(sample[field], []).append(sample["latency_ms"])
        for row in conn.execute(
            f"SELECT {field}, {metrics} FROM cua_benchmarks {where} GROUP BY {field} ORDER BY {field}", args,
        ):
            stats = dict(row)
            label = stats.pop(field)
            groups[label] = {**stats, **latency_percentiles(latencies[label])}
        result[f"by_{field}"] = groups
    return result


def summarize_suite(db_path: Path | str, suite_run_id: str | None = None) -> dict[str, Any]:
    with closing(connect(init_cua_tables(db_path))) as conn:
        conn.execute("BEGIN")
        return _summarize(conn, suite_run_id)


def export_cua_snapshot(db_path: Path | str, out_path: Path | str | None = None) -> dict[str, Any]:
    path = Path(out_path) if out_path is not None else None
    if path is not None:
        db = Path(db_path).resolve()
        if path.resolve() in {Path(f"{db}{suffix}") for suffix in ("", "-wal", "-shm", "-journal")}:
            raise ValueError("Snapshot path must differ from the ledger database and SQLite sidecars")
    with closing(connect(init_cua_tables(db_path))) as conn:
        conn.execute("BEGIN")
        data = {
            table: [dict(row) for row in conn.execute(f"SELECT * FROM {table} ORDER BY id")]
            for table in ("cua_benchmarks", "ambient_room_runs", "telemetry_heartbeats")
        }
        data["summary"] = _summarize(conn, None)
    data["exported_at"] = utcnow()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
                temp = Path(handle.name)
                json.dump(data, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
            os.replace(temp, path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
    return data
