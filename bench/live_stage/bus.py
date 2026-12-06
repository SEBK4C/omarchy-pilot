"""
Shared File-Backed Live Stage Bus (`clock.json` + `stage_bus.jsonl`).

Allows independent headless T3 Code agent sessions (Research Agent, Slides Agent, Stage Director)
to coordinate in real time at 2x playback speed while leaving a complete, replayable audit log.
"""
from __future__ import annotations

import json
import os
import pathlib
import tempfile
import time
from typing import Any


def atomic_write_json(path: pathlib.Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def read_json_safe(path: pathlib.Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def append_bus_event(run_dir: pathlib.Path, kind: str, payload: dict[str, Any]) -> None:
    bus_path = run_dir / "stage_bus.jsonl"
    bus_path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": round(time.time(), 3), "kind": kind, **payload}
    with bus_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def read_bus_events(run_dir: pathlib.Path, kind: str | None = None) -> list[dict[str, Any]]:
    bus_path = run_dir / "stage_bus.jsonl"
    if not bus_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in bus_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if kind is None or obj.get("kind") == kind:
            out.append(obj)
    return out
