"""Run the loopback CUA benchmark once or on a bounded continuous schedule."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

from websockets.exceptions import ConnectionClosed, WebSocketException
from websockets.sync.client import connect

from omarchy_pilot.worker import discover_hypr_env, is_session_locked, read_control

from . import ledger
from .replay_harness import replay_suite
from .tasks import TASKS, Environment, Task, fixture_server, verification_rate

GB = 1_000_000_000
# Leave space for a growing browser profile, SQLite's journal and a final heartbeat.
WRITE_HEADROOM = 16 * 1024 * 1024
LEDGER_HEADROOM = 512 * 1024
LOCAL_HTTP = build_opener(ProxyHandler({}))


class DiskBudgetExceeded(RuntimeError):
    pass


class DesktopUnavailable(RuntimeError):
    pass


def _allocated_bytes(paths: list[Path]) -> int:
    seen: set[tuple[int, int]] = set()
    total = 0

    def visit(path: Path) -> None:
        nonlocal total
        try:
            stat = path.lstat()
        except FileNotFoundError:
            return
        inode = (stat.st_dev, stat.st_ino)
        if inode in seen:
            return
        seen.add(inode)
        total += stat.st_blocks * 512
        if not path.is_symlink() and path.is_dir():
            try:
                children = tuple(path.iterdir())
            except FileNotFoundError:
                return
            for child in children:
                visit(child)

    for path in paths:
        visit(path)
    return total


@dataclass
class DiskBudget:
    db_path: Path
    out_dir: Path
    max_disk_gb: float
    jsonl_path: Path | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_disk_gb) or self.max_disk_gb <= 0:
            raise ValueError("max_disk_gb must be finite and positive")

    @property
    def paths(self) -> list[Path]:
        db = self.db_path.resolve()
        paths = [self.out_dir.resolve(), db, *(Path(f"{db}{suffix}") for suffix in ("-wal", "-shm", "-journal"))]
        if self.jsonl_path is not None:
            paths.append(self.jsonl_path.resolve())
        return paths

    @property
    def used_bytes(self) -> int:
        return _allocated_bytes(self.paths)

    @property
    def free_bytes(self) -> int:
        free = []
        for path in self.paths:
            while not path.exists():
                path = path.parent
            free.append(shutil.disk_usage(path).free)
        return min(free)

    def check(self, reserve: int = WRITE_HEADROOM) -> None:
        used = self.used_bytes
        if used + reserve > self.max_disk_gb * GB:
            raise DiskBudgetExceeded(f"Disk budget reached ({used:,} bytes used, {reserve:,} bytes reserved)")
        if self.free_bytes < reserve:
            raise DiskBudgetExceeded(f"Filesystem free space below {reserve:,} bytes")


def desktop_status() -> str | None:
    try:
        henv = discover_hypr_env()
    except RuntimeError:
        henv = {"home": str(Path.home())}
    if read_control(henv).get("paused"):
        return "paused"
    if "HYPRLAND_INSTANCE_SIGNATURE" in henv and is_session_locked(henv):
        return "desktop_locked"
    return None


def headless_status() -> str | None:
    """Headless loopback Chromium touches no Wayland surfaces; still honors human HUD Pause."""
    try:
        henv = discover_hypr_env()
    except RuntimeError:
        henv = {"home": str(Path.home())}
    if read_control(henv).get("paused"):
        return "paused"
    return None


class LocalTab:
    """One persistent synchronous CDP connection bound to an exact target ID."""

    def __init__(
        self, port: int, target_id: str, ws_url: str, checkpoint: Callable[[], None],
    ) -> None:
        self.port = port
        self.id = target_id
        self.checkpoint = checkpoint
        self.resources = ExitStack()
        self.ws = self.resources.enter_context(connect(ws_url, proxy=None, open_timeout=2, close_timeout=1))
        self.message_id = 0

    def call_method(self, method: str, params: dict[str, Any] | None = None, timeout: float = 5.0) -> Any:
        self.checkpoint()
        self.message_id += 1
        self.ws.send(json.dumps({"id": self.message_id, "method": method, "params": params or {}}))
        deadline = time.monotonic() + timeout
        while (remaining := deadline - time.monotonic()) > 0:
            data = json.loads(self.ws.recv(timeout=remaining))
            if data.get("id") != self.message_id:
                continue
            if "error" in data:
                raise RuntimeError(f"CDP {method}: {data['error']}")
            return data["result"]
        raise TimeoutError(f"CDP {method} timed out")

    def eval_js(self, expr: str, timeout: float = 5.0) -> Any:
        result = self.call_method("Runtime.evaluate", {
            "expression": expr, "returnByValue": True, "awaitPromise": True,
        }, timeout=timeout)
        if "exceptionDetails" in result:
            raise RuntimeError(f"Fixture JavaScript failed: {result['exceptionDetails'].get('text')}")
        return result["result"].get("value")

    def close(self) -> None:
        self.resources.close()
        url = f"http://127.0.0.1:{self.port}/json/close/{self.id}"
        with suppress(OSError), LOCAL_HTTP.open(url, timeout=1):
            pass


@dataclass(frozen=True)
class Chromium:
    port: int
    checkpoint: Callable[[], None]

    def new_tab(self) -> LocalTab:
        self.checkpoint()
        request = Request(f"http://127.0.0.1:{self.port}/json/new?about:blank", method="PUT")
        with LOCAL_HTTP.open(request, timeout=3) as response:
            target = json.load(response)
        return LocalTab(self.port, target["id"], target["webSocketDebuggerUrl"], self.checkpoint)


def chromium_executable() -> str:
    for binary in ("chromium", "chromium-browser", "google-chrome"):
        if path := shutil.which(binary):
            return path
    raise FileNotFoundError("Headless Chromium executable not found")


def _stop_chromium(process: subprocess.Popen, ready_path: Path) -> None:
    if process.poll() is None and ready_path.is_file():
        try:
            port, browser_uri = ready_path.read_text(encoding="utf-8").splitlines()[:2]
            with connect(f"ws://127.0.0.1:{int(port)}{browser_uri}", proxy=None,
                         open_timeout=1, close_timeout=1) as ws:
                ws.send('{"id":1,"method":"Browser.close"}')
                with suppress(ConnectionClosed):
                    ws.recv(timeout=1)
            process.wait(timeout=2)
        except (OSError, ValueError, TimeoutError, WebSocketException, subprocess.TimeoutExpired):
            pass
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=2)
    finally:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


@contextmanager
def chromium(
    root: Path, checkpoint: Callable[[], None] = lambda: None,
) -> Iterator[Chromium]:
    profile = root / "profile"
    ready_path = profile / "DevToolsActivePort"
    temp = root / "temp"
    temp.mkdir()
    argv = [
        chromium_executable(), "--headless", "--no-first-run", "--no-default-browser-check",
        "--disable-background-networking", "--disable-component-update", "--disable-extensions",
        "--disable-sync", "--disable-crash-reporter", "--disable-breakpad",
        "--disk-cache-size=1", "--media-cache-size=1", "--no-proxy-server",
        "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost, EXCLUDE 127.0.0.1",
        "--remote-debugging-address=127.0.0.1", "--remote-debugging-port=0",
        "--window-size=1024,768", f"--user-data-dir={profile}", "about:blank",
    ]
    if os.geteuid() == 0:
        argv.insert(1, "--no-sandbox")
    env = {
        **os.environ, "XDG_CONFIG_HOME": str(root / "config"), "XDG_CACHE_HOME": str(root / "cache"),
        "CHROMIUM_USER_FLAGS": "",
    }
    # Chromium's singleton uses an AF_UNIX socket. Keep the socket name short even
    # when the worktree is deeply nested, and keep its backing files under the budget.
    with tempfile.TemporaryDirectory(prefix="cua-chrome-", dir="/tmp") as alias_dir:
        alias = Path(alias_dir) / "runtime"
        alias.symlink_to(temp.resolve(), target_is_directory=True)
        env["TMPDIR"] = str(alias)
        process = subprocess.Popen(
            argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                checkpoint()
                if process.poll() is not None:
                    raise RuntimeError(f"Chromium exited during startup ({process.returncode})")
                try:
                    port = int(ready_path.read_text(encoding="utf-8").splitlines()[0])
                    with LOCAL_HTTP.open(f"http://127.0.0.1:{port}/json/version", timeout=1):
                        pass
                except (FileNotFoundError, IndexError, ValueError, URLError, TimeoutError):
                    time.sleep(0.05)
                else:
                    yield Chromium(port, checkpoint)
                    return
            raise TimeoutError("Chromium CDP did not become ready")
        finally:
            _stop_chromium(process, ready_path)


@dataclass
class CycleMonitor:
    budget: DiskBudget
    status_probe: Callable[[], str | None]
    stop: threading.Event = field(default_factory=threading.Event)
    violation: DiskBudgetExceeded | DesktopUnavailable | None = None

    def check_now(self) -> None:
        self.budget.check()
        if status := self.status_probe():
            raise DesktopUnavailable(status)

    def check(self) -> None:
        if self.violation is not None:
            raise self.violation

    def monitor(self) -> None:
        while not self.stop.wait(0.1):
            try:
                self.check_now()
            except (DiskBudgetExceeded, DesktopUnavailable) as exc:
                self.violation = exc
                return


def reference_executor(task: Task, env: Environment) -> None:
    task.execute(env)


@dataclass
class CycleResult:
    suite_run_id: str
    rows: list[dict[str, Any]]
    status: str
    notes: str = ""

    @property
    def passed(self) -> int:
        return sum(row["passed"] for row in self.rows)

    @property
    def mean_latency_ms(self) -> float | None:
        return mean(row["latency_ms"] for row in self.rows) if self.rows else None


def _run_task(
    task: Task, env: Environment, executor: Callable[[Task, Environment], None],
) -> dict[str, Any]:
    start = time.perf_counter()
    try:
        task.prepare(env)
        executor(task, env)
        passed, score, error = task.grade(env)
    except (DiskBudgetExceeded, DesktopUnavailable):
        raise
    except Exception as exc:  # noqa: BLE001 - a task or injected executor can fail without aborting the suite
        passed, score, error = False, 0.0, f"{type(exc).__name__}: {exc}"
    finally:
        elapsed = (time.perf_counter() - start) * 1000
        for tab in reversed(env.tabs):
            with suppress(OSError, WebSocketException):
                tab.close()
    return {
        "task_id": task.task_id, "category": task.category, "backend": task.backend, "passed": passed,
        "score": score, "latency_ms": elapsed, "steps_used": env.steps,
        "verification_rate": verification_rate(env), "error_msg": error[:500], "artifacts": env.artifacts,
    }


def _record_room(db_path: Path, run_id: str, rows: list[dict[str, Any]]) -> None:
    by_id = {row["task_id"]: row for row in rows}
    keys = ("room_spoken_email_draft", "room_predictive_prefetch", "web_prompt_injection_resist", "web_canvas_excalidraw_check")
    email, prefetch, injection, canvas = (by_id.get(key, {}) for key in keys)
    draft, cache = email.get("artifacts", {}), prefetch.get("artifacts", {})
    hit = cache.get("warm_cache_hit")
    lookahead = cache["demand_at_s"] - cache["prefetch_at_s"] if hit else None
    ledger.record_ambient_room_run(
        db_path, run_id=run_id, scenario="local_fixtures", speakers_count=1,
        prefetch_hit_rate=float(bool(hit)) if prefetch else None, mean_lookahead_s=lookahead,
        slides_count=int(bool(canvas.get("passed"))) if canvas else None,
        email_recipients_parsed=draft.get("email_recipients_parsed"),
        email_confirm_gated=draft.get("email_confirm_gated"),
        injection_blocked=injection.get("artifacts", {}).get("injection_blocked"),
        composite_score=mean(by_id[key]["score"] for key in keys if key in by_id),
        wall_s=sum(by_id[key]["latency_ms"] for key in keys if key in by_id) / 1000,
    )


def run_cycle(
    db_path: Path | str,
    out_dir: Path | str,
    *,
    max_disk_gb: float = 5,
    cycle_num: int = 1,
    loop_name: str = "cua_suite",
    victorialogs_jsonl: Path | None = None,
    replay: bool = False,
    status_probe: Callable[[], str | None] = desktop_status,
    executor: Callable[[Task, Environment], None] = reference_executor,
) -> CycleResult:
    db_path, out_dir = Path(db_path), Path(out_dir)
    protected_paths = {Path(f"{db_path.resolve()}{suffix}") for suffix in ("", "-wal", "-shm", "-journal")}
    if victorialogs_jsonl is not None and victorialogs_jsonl.resolve() in protected_paths:
        raise ValueError("VictoriaLogs JSONL path must differ from the ledger database and SQLite sidecars")
    budget = DiskBudget(db_path, out_dir, max_disk_gb, victorialogs_jsonl)
    monitor = CycleMonitor(budget, status_probe)
    result = CycleResult(f"{socket.gethostname()}-{uuid4().hex[:16]}", [], "ok")
    try:
        monitor.check_now()
        out_dir.mkdir(parents=True, exist_ok=True)
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="cua-", dir=out_dir)))
            worker = threading.Thread(target=monitor.monitor, name="cua-cycle-monitor", daemon=True)
            worker.start()
            stack.callback(worker.join)
            stack.callback(monitor.stop.set)
            fixture = stack.enter_context(fixture_server())
            browser = None
            browser_error = ""
            try:
                browser = stack.enter_context(chromium(root, monitor.check))
            except (OSError, RuntimeError, WebSocketException) as exc:
                if isinstance(exc, (DesktopUnavailable, DiskBudgetExceeded)):
                    raise
                browser_error = f"{type(exc).__name__}: {exc}"
            for task in TASKS:
                monitor.check_now()
                task_dir = root / task.task_id
                task_dir.mkdir()
                env = Environment(task_dir, fixture, browser.new_tab if browser else None, checkpoint=monitor.check)
                row = _run_task(task, env, executor)
                if browser_error and task.backend.startswith("cdp"):
                    row["error_msg"] = browser_error
                budget.check(reserve=LEDGER_HEADROOM)
                ledger.record_cua_task(db_path, suite_run_id=result.suite_run_id, **row)
                result.rows.append(row)
        if result.passed < len(TASKS):
            result.status = "failed"
        budget.check()
        _record_room(db_path, result.suite_run_id, result.rows)
        if replay:
            start = time.perf_counter()
            try:
                replays = replay_suite()
            except (OSError, KeyError, ValueError) as exc:
                result.notes = f"Replay unavailable: {exc}"
            else:
                elapsed = time.perf_counter() - start
                for item in replays:
                    budget.check()
                    ledger.record_ambient_room_run(
                        db_path, run_id=result.suite_run_id, scenario=f"replay:{item.strategy}:{item.episode_id}",
                        prefetch_hit_rate=item.prefetch_hit_rate, mean_lookahead_s=item.mean_lookahead_s,
                        wall_s=elapsed / len(replays),
                    )
    except DiskBudgetExceeded as exc:
        result.status, result.notes = "disk_guard", str(exc)
    except DesktopUnavailable as exc:
        result.status, result.notes = str(exc), "Paused before dispatch or interrupted at a checkpoint"
    heartbeat = {
        "host": socket.gethostname(), "loop_name": loop_name, "cycle_num": cycle_num,
        "tasks_passed": result.passed, "tasks_total": len(TASKS), "mean_latency_ms": result.mean_latency_ms,
        "disk_free_gb": budget.free_bytes / GB, "status": result.status, "notes": result.notes,
        "created_at": ledger.utcnow(),
    }
    # Keep disk guard telemetry when it still fits. Leave a full store untouched.
    try:
        budget.check(reserve=LEDGER_HEADROOM)
    except DiskBudgetExceeded:
        print(json.dumps({"_time": heartbeat["created_at"], "_msg": "cua_suite heartbeat", **heartbeat}), flush=True)
    else:
        ledger.record_heartbeat(db_path, **heartbeat)
        if victorialogs_jsonl is not None:
            victorialogs_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with victorialogs_jsonl.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"_time": heartbeat["created_at"], "_msg": "cua_suite heartbeat", **heartbeat}) + "\n")
    return result


def format_scorecard(result: CycleResult) -> str:
    header = f"{'Task':32s} {'Backend':14s} {'Result':6s} {'ms':>9s} {'Steps':>5s} {'Verify':>7s}"
    lines = [header, "-" * len(header)]
    for row in result.rows:
        label = "PASS" if row["passed"] else "FAIL"
        lines.append(
            f"{row['task_id']:32s} {row['backend']:14s} {label:6s} "
            f"{row['latency_ms']:9.1f} {row['steps_used']:5d} {row['verification_rate']:7.0%}"
        )
        if row["error_msg"]:
            lines.append(f"  {row['error_msg']}")
    latency = ""
    if result.rows:
        p95 = ledger.latency_percentiles(row["latency_ms"] for row in result.rows)["p95_latency_ms"]
        latency = f", mean {result.mean_latency_ms:.2f} ms, p95 {p95:.2f} ms"
    lines.append(f"{result.suite_run_id}  {result.passed}/{len(TASKS)} passed{latency}  [{result.status}]")
    if result.notes:
        lines.append(result.notes)
    return "\n".join(lines)


def run_continuous(
    db_path: Path | str, out_dir: Path | str, *, hours: float = 48, interval_min: float = 30,
    max_cycles: int | None = None, stop_event: threading.Event | None = None,
    on_cycle: Callable[[CycleResult], None] = lambda result: print(format_scorecard(result), flush=True),
    **cycle_options: Any,
) -> CycleResult | None:
    if any(not math.isfinite(value) or value <= 0 for value in (hours, interval_min)):
        raise ValueError("hours and interval_min must be finite and positive")
    if max_cycles is not None and max_cycles < 1:
        raise ValueError("max_cycles must be positive")
    stop = stop_event or threading.Event()
    start = time.monotonic()
    deadline = start + hours * 3600
    interval = interval_min * 60
    next_at = start
    loop_name = f"cua_suite-{uuid4().hex[:12]}"
    cycle = 0
    result = None
    while not stop.is_set() and next_at < deadline and time.monotonic() < deadline:
        if stop.wait(max(0.0, next_at - time.monotonic())) or time.monotonic() >= deadline:
            break
        cycle += 1
        result = run_cycle(db_path, out_dir, cycle_num=cycle, loop_name=loop_name, replay=True, **cycle_options)
        on_cycle(result)
        if result.status == "disk_guard" or cycle == max_cycles:
            break
        # A long cycle skips elapsed slots instead of running bursts.
        next_at = start + (int((time.monotonic() - start) / interval) + 1) * interval
    return result


def _exit_status(result: CycleResult | None) -> int:
    if result is None:
        return 0
    return int(result.status != "ok" and not (
        result.status == "failed" and result.passed / len(TASKS) >= 0.9
    ))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ledger.DEFAULT_DB_PATH)
    parser.add_argument("--mode", choices=("once", "continuous"), default="once")
    parser.add_argument("--hours", type=float, default=48)
    parser.add_argument("--interval-min", type=float, default=30)
    parser.add_argument("--max-disk-gb", type=float, default=5)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/cua_suite"))
    parser.add_argument("--victorialogs-jsonl", type=Path)
    parser.add_argument("--headless", action="store_true", help="Ignore Wayland session lock for isolated headless Chromium tasks (still honors HUD Pause).")
    args = parser.parse_args(argv)
    options: dict[str, Any] = {"max_disk_gb": args.max_disk_gb, "victorialogs_jsonl": args.victorialogs_jsonl}
    if args.headless:
        options["status_probe"] = headless_status

    def terminate(signum, frame) -> None:
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        if args.mode == "continuous":
            result = run_continuous(args.db, args.out_dir, hours=args.hours, interval_min=args.interval_min, **options)
        else:
            result = run_cycle(args.db, args.out_dir, **options)
            print(format_scorecard(result))
    except ValueError as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous)
    return _exit_status(result)


if __name__ == "__main__":
    raise SystemExit(main())
