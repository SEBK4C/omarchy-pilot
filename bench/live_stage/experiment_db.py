"""
SQLite experiment tracker for the live-stage benchmark.

Three normalized tables:

* ``runs``               one row per benchmark run (``runs/live_stage/<run_id>/``)
* ``critiques``          one row per (run, critic model); multi-model critics welcome
* ``obstruction_drills`` one row per unfiltered-web obstacle-course stop

Every write is an idempotent upsert, so ``backfill_existing_runs()`` can be re-run at will.

CLI::

    python -m bench.live_stage.experiment_db backfill
    python -m bench.live_stage.experiment_db leaderboard
    python -m bench.live_stage.experiment_db progression
    python -m bench.live_stage.experiment_db record-run runs/live_stage/v6_lex --podcast-show "Lex Fridman Podcast"
    python -m bench.live_stage.experiment_db export-json [out.json]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sqlite3
import sys
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "experiments.db"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_ROOT = REPO_ROOT / "runs" / "live_stage"
DEFAULT_CRITIC_MODEL = "gemini-4-neon"  # director.py's vision critic wrote every vision_critique.json to date

CRITIQUE_AXES = (
    "factual_accuracy",
    "audience_takeaway",
    "dialectic_structure",
    "visual_craft",
    "topic_cadence",
    "research_synergy",
)
DRILL_TYPES = ("dismissible_popup", "paywall_deadend", "clean_readable", "google_ai_overview")

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id                 TEXT PRIMARY KEY,
    strategy               TEXT NOT NULL,
    episode_id             TEXT NOT NULL,
    podcast_show           TEXT NOT NULL,
    split                  TEXT NOT NULL CHECK (split IN ('train', 'eval')),
    host                   TEXT DEFAULT 'waffle',
    unfiltered_web         INTEGER DEFAULT 0,
    llm_model              TEXT DEFAULT '',
    wall_seconds           REAL,
    slides_count           INTEGER,
    slide_updates          INTEGER,
    lookups_count          INTEGER,
    slides_mean_ms         REAL,
    slides_p95_ms          REAL,
    research_mean_ms       REAL,
    zero_overlap_rate      REAL,
    zero_crossing_rate     REAL,
    zero_overflow_rate     REAL,
    slides_hygiene_rate    REAL,
    research_hygiene_rate  REAL,
    obstructions_detected  INTEGER DEFAULT 0,
    obstructions_dismissed INTEGER DEFAULT 0,
    paywall_backtracks     INTEGER DEFAULT 0,
    google_ai_fallbacks    INTEGER DEFAULT 0,
    run_dir                TEXT,
    notes                  TEXT DEFAULT '',
    created_at             TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS critiques (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    critic_model        TEXT NOT NULL,
    composite_score     REAL NOT NULL,
    factual_accuracy    REAL,
    audience_takeaway   REAL,
    dialectic_structure REAL,
    visual_craft        REAL,
    topic_cadence       REAL,
    research_synergy    REAL,
    top_defects_json    TEXT,
    critic_thread       TEXT DEFAULT '',
    created_at          TEXT NOT NULL,
    UNIQUE (run_id, critic_model)
);
CREATE TABLE IF NOT EXISTS obstruction_drills (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    drill_suite        TEXT NOT NULL,
    site_name          TEXT NOT NULL,
    url                TEXT NOT NULL,
    expected_type      TEXT NOT NULL CHECK (expected_type IN
                         ('dismissible_popup', 'paywall_deadend', 'clean_readable', 'google_ai_overview')),
    detected_class     TEXT NOT NULL,
    action_taken       TEXT NOT NULL,
    dismissed_ok       INTEGER DEFAULT 0,
    backtracked_to     TEXT DEFAULT '',
    resolution_ms      REAL,
    final_hygiene_pass INTEGER DEFAULT 0,
    screenshot_path    TEXT DEFAULT '',
    created_at         TEXT NOT NULL,
    UNIQUE (drill_suite, url)
);
CREATE INDEX IF NOT EXISTS idx_runs_episode ON runs(episode_id);
CREATE INDEX IF NOT EXISTS idx_critiques_run ON critiques(run_id);
"""

RUN_COLUMNS = (
    "run_id", "strategy", "episode_id", "podcast_show", "split", "host", "unfiltered_web", "llm_model",
    "wall_seconds", "slides_count", "slide_updates", "lookups_count", "slides_mean_ms", "slides_p95_ms",
    "research_mean_ms", "zero_overlap_rate", "zero_crossing_rate", "zero_overflow_rate",
    "slides_hygiene_rate", "research_hygiene_rate", "obstructions_detected", "obstructions_dismissed",
    "paywall_backtracks", "google_ai_fallbacks", "run_dir", "notes", "created_at",
)


# ---------------------------------------------------------------------------------------
# Connection / init
# ---------------------------------------------------------------------------------------

def _utcnow() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def connect(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> Path:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(db_path)) as conn, conn:
        conn.executescript(SCHEMA)
    return db_path


def _upsert(conn: sqlite3.Connection, table: str, row: dict[str, Any], conflict: Iterable[str],
            keep_on_update: Iterable[str] = ("created_at",)) -> None:
    cols = list(row)
    keep = set(conflict) | set(keep_on_update)
    updates = ", ".join(f"{c}=excluded.{c}" for c in cols if c not in keep)
    sql = (
        f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))}) "
        f"ON CONFLICT ({', '.join(conflict)}) DO " + (f"UPDATE SET {updates}" if updates else "NOTHING")
    )
    conn.execute(sql, [row[c] for c in cols])


# ---------------------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------------------

def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _first(*values: Any) -> Any:
    for v in values:
        if v is not None:
            return v
    return None


def _run_created_at(run_dir: Path) -> str:
    """Stable timestamp for a run: clock.json's last tick, else the newest summary file's mtime."""
    ts = _read_json(run_dir / "clock.json").get("updated_ts")
    if not isinstance(ts, (int, float)):
        files = [p for p in (run_dir / n for n in ("summary.json", "metrics.json", "slides_summary.json")) if p.is_file()]
        ts = max((p.stat().st_mtime for p in files), default=None)
    if ts is None:
        return _utcnow()
    return dt.datetime.fromtimestamp(float(ts), dt.UTC).isoformat(timespec="seconds")


def _count_obstructions(research: dict[str, Any]) -> dict[str, int]:
    """Use explicit counters when the research agent wrote them, else tally per-lookup records."""
    out = {k: research.get(k) for k in ("obstructions_detected", "obstructions_dismissed",
                                        "paywall_backtracks", "google_ai_fallbacks")}
    lookups = research.get("lookups") or []
    tally = {"obstructions_detected": 0, "obstructions_dismissed": 0, "paywall_backtracks": 0, "google_ai_fallbacks": 0}
    for lk in lookups:
        obs = lk.get("obstruction") or lk.get("obstructions") or []
        for o in ([obs] if isinstance(obs, dict) else obs):
            if not isinstance(o, dict):
                continue
            tally["obstructions_detected"] += 1
            if o.get("dismissed_ok") or o.get("dismissed"):
                tally["obstructions_dismissed"] += 1
            if o.get("backtracked_to") or o.get("action_taken") == "backtrack":
                tally["paywall_backtracks"] += 1
        if lk.get("google_ai_fallback") or lk.get("source") == "google_ai_overview":
            tally["google_ai_fallbacks"] += 1
    return {k: int(out[k]) if isinstance(out[k], (int, float)) else tally[k] for k in tally}


def _infer_split(run_id: str, episode_id: str, *declared: Any) -> str:
    for d in declared:
        if d in ("train", "eval"):
            return d
    return "eval" if ("eval" in run_id or episode_id.endswith("_eval")) else "train"


def _show_for(episode_id: str) -> str:
    try:
        from .podcast_catalog import PODCAST_SHOW_MAP
    except ImportError:  # pragma: no cover - catalog import is best effort
        return "unknown"
    return PODCAST_SHOW_MAP.get(episode_id, "unknown")


def _portable_run_dir(run_dir: Path | str) -> str:
    """Normalize repo-local run paths to portable relative paths so snapshots never leak user home dirs."""
    raw = str(run_dir)
    try:
        return Path(raw).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        marker = "/runs/live_stage/"
        if marker in raw:
            return "runs/live_stage/" + raw.split(marker, 1)[1]
        return raw


def record_run_from_dir(
    run_dir: Path | str,
    *,
    podcast_show: str | None = None,
    unfiltered_web: bool = False,
    llm_model: str = "",
    notes: str = "",
    host: str = "waffle",
    run_id: str | None = None,
    default_critic_model: str = DEFAULT_CRITIC_MODEL,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """
    Upsert one run from its directory, plus every critique found there.

    Reads ``summary.json`` (falling back to director.py's ``metrics.json``), ``slides_summary.json``,
    ``research_summary.json``, ``vision_critique.json`` and every ``vision_critique_<model>.json``.
    Returns the stored run row plus the list of critic models recorded.
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)
    run_id = run_id or run_dir.name
    summary = _read_json(run_dir / "summary.json") or _read_json(run_dir / "metrics.json")
    slides = _read_json(run_dir / "slides_summary.json")
    research = _read_json(run_dir / "research_summary.json")
    critique_files = _critique_files(run_dir)
    first_crit = _read_json(critique_files[0][1]) if critique_files else {}

    strategy = _first(summary.get("strategy"), slides.get("strategy"), research.get("strategy"), first_crit.get("strategy"))
    episode_id = _first(summary.get("episode_id"), slides.get("episode_id"), research.get("episode_id"),
                        first_crit.get("episode_id"))
    if not strategy or not episode_id:
        raise ValueError(f"{run_dir}: cannot determine strategy/episode_id (no summary/metrics/critique JSON)")

    obstructions = _count_obstructions(research)
    for k in obstructions:  # summary-level counters win (v6 stage writes them there)
        if isinstance(summary.get(k), (int, float)):
            obstructions[k] = int(summary[k])

    row: dict[str, Any] = {
        "run_id": run_id,
        "strategy": strategy,
        "episode_id": episode_id,
        "podcast_show": podcast_show or summary.get("podcast_show") or _show_for(episode_id),
        "split": _infer_split(run_id, episode_id, summary.get("split"), first_crit.get("split")),
        "host": summary.get("host") or host,
        "unfiltered_web": int(bool(unfiltered_web or summary.get("unfiltered_web"))),
        "llm_model": llm_model or summary.get("llm_model") or "",
        "wall_seconds": summary.get("wall_seconds"),
        "slides_count": _first(summary.get("slides_count"), slides.get("unique_slides")),
        "slide_updates": _first(summary.get("slide_updates"), slides.get("total_updates")),
        "lookups_count": _first(summary.get("lookups_count"), research.get("lookup_count")),
        "slides_mean_ms": _first(summary.get("slides_mean_ms"), slides.get("mean_total_ms")),
        "slides_p95_ms": _first(summary.get("slides_p95_ms"), slides.get("p95_total_ms")),
        "research_mean_ms": _first(summary.get("research_mean_ms"), research.get("mean_total_ms")),
        "zero_overlap_rate": _first(summary.get("zero_overlap_rate"), slides.get("zero_overlap_rate")),
        "zero_crossing_rate": _first(summary.get("zero_crossing_rate"), slides.get("zero_crossing_rate")),
        "zero_overflow_rate": _first(summary.get("zero_overflow_rate"), slides.get("zero_overflow_rate")),
        "slides_hygiene_rate": _first(summary.get("slides_hygiene_pass_rate"), slides.get("hygiene_pass_rate")),
        "research_hygiene_rate": _first(summary.get("research_hygiene_pass_rate"), research.get("hygiene_pass_rate")),
        **obstructions,
        "run_dir": _portable_run_dir(run_dir),
        "notes": notes,
        "created_at": _run_created_at(run_dir),
    }
    init_db(db_path)
    with closing(connect(db_path)) as conn, conn:
        _upsert(conn, "runs", row, conflict=("run_id",))
    critics = []
    for model, path in critique_files:
        crit = _read_json(path)
        if "composite_score" not in crit:
            continue
        model = crit.get("critic_model") or model or default_critic_model
        record_critique(run_id, model, crit, critic_thread=str(crit.get("critic_thread", "")), db_path=db_path,
                        created_at=dt.datetime.fromtimestamp(path.stat().st_mtime, dt.UTC).isoformat(timespec="seconds"))
        critics.append(model)
    return {**row, "critics": critics}


def _critique_files(run_dir: Path) -> list[tuple[str, Path]]:
    """[(critic_model or '', path)] — plain vision_critique.json first, then vision_critique_<model>.json."""
    out: list[tuple[str, Path]] = []
    plain = run_dir / "vision_critique.json"
    if plain.is_file():
        out.append(("", plain))
    for p in sorted(run_dir.glob("vision_critique_*.json")):
        out.append((p.stem[len("vision_critique_"):], p))
    return out


# ---------------------------------------------------------------------------------------
# Critiques & drills
# ---------------------------------------------------------------------------------------

def _axis_score(axes: dict[str, Any], name: str) -> float | None:
    v = axes.get(name)
    if isinstance(v, dict):
        v = v.get("score")
    return float(v) if isinstance(v, (int, float)) else None


def record_critique(
    run_id: str,
    critic_model: str,
    critique_dict: dict[str, Any],
    *,
    critic_thread: str = "",
    created_at: str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Upsert one critic's verdict on one run. The run must already exist."""
    if "composite_score" not in critique_dict:
        raise ValueError("critique_dict needs composite_score")
    axes = critique_dict.get("axes") or {}
    row = {
        "run_id": run_id,
        "critic_model": critic_model,
        "composite_score": float(critique_dict["composite_score"]),
        **{a: _axis_score(axes, a) for a in CRITIQUE_AXES},
        "top_defects_json": json.dumps(critique_dict.get("top_defects") or [], ensure_ascii=False),
        "critic_thread": critic_thread,
        "created_at": created_at or _utcnow(),
    }
    init_db(db_path)
    with closing(connect(db_path)) as conn, conn:
        _upsert(conn, "critiques", row, conflict=("run_id", "critic_model"))


def record_obstruction_drill(
    *,
    drill_suite: str,
    site_name: str,
    url: str,
    expected_type: str,
    detected_class: str,
    action_taken: str,
    dismissed_ok: bool = False,
    backtracked_to: str = "",
    resolution_ms: float | None = None,
    final_hygiene_pass: bool = False,
    screenshot_path: str = "",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Upsert one obstacle-course stop (unique per drill_suite + url)."""
    if expected_type not in DRILL_TYPES:
        raise ValueError(f"expected_type must be one of {DRILL_TYPES}, got {expected_type!r}")
    row = {
        "drill_suite": drill_suite, "site_name": site_name, "url": url, "expected_type": expected_type,
        "detected_class": detected_class, "action_taken": action_taken, "dismissed_ok": int(bool(dismissed_ok)),
        "backtracked_to": backtracked_to, "resolution_ms": resolution_ms,
        "final_hygiene_pass": int(bool(final_hygiene_pass)), "screenshot_path": screenshot_path,
        "created_at": _utcnow(),
    }
    init_db(db_path)
    with closing(connect(db_path)) as conn, conn:
        _upsert(conn, "obstruction_drills", row, conflict=("drill_suite", "url"))


# ---------------------------------------------------------------------------------------
# Backfill & queries
# ---------------------------------------------------------------------------------------

def backfill_existing_runs(
    runs_root: Path | str = DEFAULT_RUNS_ROOT,
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Scan every ``runs_root/*`` run directory into the DB. Safe to re-run (upserts)."""
    runs_root = Path(runs_root)
    if not runs_root.is_absolute() and not runs_root.exists():
        runs_root = REPO_ROOT / runs_root
    recorded = []
    for d in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        try:
            recorded.append(record_run_from_dir(d, db_path=db_path))
        except ValueError as exc:
            print(f"skip {d.name}: {exc}", file=sys.stderr)
    return recorded


def _version_key(strategy_or_run: str) -> tuple[int, str]:
    m = re.match(r"v(\d+)", strategy_or_run or "")
    return (int(m.group(1)) if m else 10**6, strategy_or_run or "")


def get_leaderboard(db_path: Path | str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Runs ranked by mean composite across critics; uncritiqued runs sink to the bottom."""
    init_db(db_path)
    axis_avgs = ", ".join(f"AVG(c.{a}) AS {a}" for a in CRITIQUE_AXES)
    sql = f"""
        SELECT r.run_id, r.strategy, r.episode_id, r.podcast_show, r.split, r.host, r.unfiltered_web,
               r.wall_seconds, r.slides_count, r.slide_updates, r.lookups_count,
               r.slides_hygiene_rate, r.research_hygiene_rate,
               COUNT(c.id) AS n_critics, AVG(c.composite_score) AS composite_mean,
               MIN(c.composite_score) AS composite_min, MAX(c.composite_score) AS composite_max,
               GROUP_CONCAT(c.critic_model, ',') AS critic_models, {axis_avgs}
        FROM runs r LEFT JOIN critiques c ON c.run_id = r.run_id
        GROUP BY r.run_id
        ORDER BY (COUNT(c.id) = 0), composite_mean DESC, r.run_id
    """
    with closing(connect(db_path)) as conn:
        rows = [dict(r) for r in conn.execute(sql)]
    for i, r in enumerate(rows, 1):
        r["rank"] = i if r["n_critics"] else None
        r["critic_models"] = sorted((r["critic_models"] or "").split(",")) if r["critic_models"] else []
        if r["composite_mean"] is not None:
            r["composite_mean"] = round(r["composite_mean"], 2)
    return rows


def get_progression_series(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, Any]:
    """
    Chart-ready strategy progression: strategies in version order, one composite series per
    episode (None where an episode wasn't run/critiqued), and the mean-by-strategy line.
    """
    board = get_leaderboard(db_path)
    strategies = sorted({r["strategy"] for r in board}, key=_version_key)
    episodes = sorted({r["episode_id"] for r in board})
    by = {(r["strategy"], r["episode_id"]): r for r in board}
    series = {
        ep: [
            {
                "strategy": s,
                "run_id": by[(s, ep)]["run_id"] if (s, ep) in by else None,
                "composite": by[(s, ep)]["composite_mean"] if (s, ep) in by else None,
                "split": by[(s, ep)]["split"] if (s, ep) in by else None,
            }
            for s in strategies
        ]
        for ep in episodes
    }
    mean_by_strategy, axes_by_strategy = [], {}
    for s in strategies:
        scored = [r for r in board if r["strategy"] == s and r["composite_mean"] is not None]
        mean_by_strategy.append(round(sum(r["composite_mean"] for r in scored) / len(scored), 2) if scored else None)
        axes_by_strategy[s] = {
            a: (round(sum(r[a] for r in scored if r[a] is not None) / max(1, sum(r[a] is not None for r in scored)), 2)
                if any(r[a] is not None for r in scored) else None)
            for a in CRITIQUE_AXES
        }
    return {
        "strategies": strategies,
        "episodes": episodes,
        "series": series,
        "mean_by_strategy": mean_by_strategy,
        "axes_by_strategy": axes_by_strategy,
        "eval_episodes": sorted({r["episode_id"] for r in board if r["split"] == "eval"}),
    }


def export_json(db_path: Path | str = DEFAULT_DB_PATH, out_path: Path | str | None = None) -> dict[str, Any]:
    """Dump all three tables (plus leaderboard) as plain JSON; write to ``out_path`` if given."""
    init_db(db_path)
    with closing(connect(db_path)) as conn:
        data: dict[str, Any] = {
            t: [dict(r) for r in conn.execute(f"SELECT * FROM {t} ORDER BY {order}")]
            for t, order in (("runs", "run_id"), ("critiques", "run_id, critic_model"),
                             ("obstruction_drills", "drill_suite, id"))
        }
    for r in data["runs"]:
        if r.get("run_dir"):
            r["run_dir"] = _portable_run_dir(r["run_dir"])
    for c in data["critiques"]:
        c["top_defects"] = json.loads(c.pop("top_defects_json") or "[]")
    data["leaderboard"] = get_leaderboard(db_path)
    data["exported_at"] = _utcnow()
    if out_path:
        Path(out_path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return data


def format_leaderboard(rows: list[dict[str, Any]]) -> str:
    hdr = f"{'#':>2}  {'run_id':16s} {'strategy':22s} {'show':16s} {'split':5s} {'score':>6s} {'n':>2s}  " \
          f"{'fact':>4s} {'take':>4s} {'dial':>4s} {'vis':>4s} {'cad':>4s} {'res':>4s}  {'wall_s':>6s}"
    lines = [hdr, "-" * len(hdr)]
    f = lambda v: "  - " if v is None else f"{v:4.1f}"
    for r in rows:
        score = "    -" if r["composite_mean"] is None else f"{r['composite_mean']:6.2f}"
        lines.append(
            f"{(r['rank'] or '-'):>2}  {r['run_id']:16s} {r['strategy'][:22]:22s} {r['podcast_show'][:16]:16s} "
            f"{r['split']:5s} {score:>6s} {r['n_critics']:>2d}  "
            + " ".join(f(r[a]) for a in CRITIQUE_AXES)
            + f"  {r['wall_seconds'] if r['wall_seconds'] is not None else '-':>6}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.live_stage.experiment_db", description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", default=str(DEFAULT_DB_PATH), help=f"SQLite path (default {DEFAULT_DB_PATH})")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("init")
    b = sub.add_parser("backfill", help="scan runs/live_stage/* into the DB")
    b.add_argument("--runs-root", default=str(DEFAULT_RUNS_ROOT))
    sub.add_parser("leaderboard")
    sub.add_parser("progression")
    e = sub.add_parser("export-json")
    e.add_argument("out", nargs="?", default=None)
    r = sub.add_parser("record-run")
    r.add_argument("run_dir")
    r.add_argument("--podcast-show")
    r.add_argument("--unfiltered-web", action="store_true")
    r.add_argument("--llm-model", default="")
    r.add_argument("--host", default="waffle")
    r.add_argument("--notes", default="")
    c = sub.add_parser("record-critique")
    c.add_argument("run_id")
    c.add_argument("critic_model")
    c.add_argument("critique_json")
    c.add_argument("--critic-thread", default="")
    args = ap.parse_args(argv)
    db = Path(args.db)

    if args.cmd in (None, "leaderboard"):
        print(format_leaderboard(get_leaderboard(db)))
    elif args.cmd == "init":
        print(init_db(db))
    elif args.cmd == "backfill":
        done = backfill_existing_runs(args.runs_root, db_path=db)
        print(f"backfilled {len(done)} runs into {db}")
        print(format_leaderboard(get_leaderboard(db)))
    elif args.cmd == "progression":
        print(json.dumps(get_progression_series(db), indent=2))
    elif args.cmd == "export-json":
        data = export_json(db, args.out)
        if not args.out:
            print(json.dumps(data, indent=2, ensure_ascii=False))
        else:
            print(f"wrote {args.out}: {len(data['runs'])} runs, {len(data['critiques'])} critiques, "
                  f"{len(data['obstruction_drills'])} drills")
    elif args.cmd == "record-run":
        row = record_run_from_dir(args.run_dir, podcast_show=args.podcast_show, unfiltered_web=args.unfiltered_web,
                                  llm_model=args.llm_model, host=args.host, notes=args.notes, db_path=db)
        print(json.dumps(row, indent=2))
    elif args.cmd == "record-critique":
        record_critique(args.run_id, args.critic_model, _read_json(Path(args.critique_json)),
                        critic_thread=args.critic_thread, db_path=db)
        print(f"recorded {args.critic_model} critique for {args.run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
