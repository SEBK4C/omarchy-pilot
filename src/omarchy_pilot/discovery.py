"""
Which machines does this controller have virtual-desktop access to?

Tailscale answers "who is on the tailnet and online" (`tailscale status --json`, a local
call). It does not carry any "this is a pilot desktop" flag: peers expose only name, OS,
online state, tags and addresses. So access is established the only way that proves it,
by running the worker's `--probe` handshake over SSH, and the rules for who gets probed are
strict, because a probe is a login on someone's machine:

  * known hosts (hosts.json, plus hosts enrolled by an earlier probe or `install-hud`)
    are re-checked automatically, but only while Tailscale says they are online;
  * other tailnet peers are only ever *listed* as candidates, and only if they are Linux,
    online, in our own tailnet and have a documented SSH path (a `Host` block in
    ~/.ssh/config). They are probed when named explicitly, or when they match the
    operator's `discovery.auto_probe` globs / `discovery.tags` in hosts.json;
  * a peer with no documented SSH path is never contacted. No guessing of users or keys.

A successful probe enrolls the machine, so from then on it is simply a known host.
"""
from __future__ import annotations

import fnmatch
import glob
import json
import os
import pathlib
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .hosts import ENROLLED_PATH, HOSTS_CONFIG_PATH, _local_hostname, load_host_registry

CACHE_PATH = pathlib.Path(os.environ.get("XDG_CACHE_HOME", pathlib.Path.home() / ".cache")) / "omarchy-pilot" / "discovery.json"
READY_TTL_S = 300
FAIL_TTL_S = 120
MAX_EXPLICIT_PROBES = 4
LOCAL = ("local", "localhost", "127.0.0.1")


# ---- Tailscale: identity and liveness only ----------------------------------
def tailnet() -> dict[str, Any]:
    """Self + peers from the local tailscaled. `available: False` when Tailscale is absent."""
    exe = shutil.which("tailscale")
    if not exe:
        return {"available": False, "reason": "tailscale CLI not installed", "peers": []}
    try:
        raw = subprocess.run([exe, "status", "--json"], capture_output=True, text=True, timeout=8).stdout
        st = json.loads(raw)
    except Exception as e:
        return {"available": False, "reason": f"tailscale status failed: {e}", "peers": []}
    suffix = (st.get("MagicDNSSuffix") or "").lower()

    def node(p: dict, is_self: bool = False) -> dict[str, Any]:
        dns = (p.get("DNSName") or "").rstrip(".").lower()
        return {
            "name": dns.split(".")[0] if dns else (p.get("HostName") or "").lower(),
            "hostname": p.get("HostName") or "",
            "dns": dns,
            "ips": p.get("TailscaleIPs") or [],
            "os": (p.get("OS") or "").lower(),
            "online": True if is_self else bool(p.get("Online")),
            "tags": p.get("Tags") or [],
            "same_tailnet": bool(suffix) and dns.endswith("." + suffix),
            "self": is_self,
        }

    me = node(st.get("Self") or {}, True)
    peers = [node(p) for p in (st.get("Peer") or {}).values()]
    return {"available": True, "suffix": suffix, "self": me, "peers": peers}


# ---- SSH: the documented access map -----------------------------------------
def ssh_hosts(config_path: pathlib.Path | None = None) -> list[dict[str, Any]]:
    """
    `Host` blocks from ~/.ssh/config as [{aliases, hostname, user}]. Parsed as text on
    purpose: `ssh -G` would execute the config's `Match exec` hooks once per host.
    """
    root = config_path or (pathlib.Path.home() / ".ssh" / "config")
    blocks: list[dict[str, Any]] = []
    seen: set[str] = set()

    def read(path: pathlib.Path):
        if str(path) in seen or not path.is_file():
            return
        seen.add(str(path))
        current: dict[str, Any] | None = None
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            key, _, value = line.replace("=", " ", 1).partition(" ")
            key, value = key.lower(), value.strip()
            if key == "include":
                for pattern in value.split():
                    pattern = os.path.expanduser(pattern)
                    if not os.path.isabs(pattern):
                        pattern = str(root.parent / pattern)
                    for inc in sorted(glob.glob(pattern)):
                        read(pathlib.Path(inc))
            elif key == "host":
                names = [n.lower() for n in value.split() if not any(ch in n for ch in "*?!")]
                current = {"aliases": names, "hostname": None, "user": None, "port": None} if names else None
                if current:
                    blocks.append(current)
            elif key == "match":
                current = None
            elif current is not None and key == "hostname":
                current["hostname"] = value.lower()
            elif current is not None and key == "user":
                current["user"] = value
            elif current is not None and key == "port":
                current["port"] = value

    read(root)
    # `User git` blocks are forge endpoints (git push), not shells.
    return [b for b in blocks if (b["user"] or "").lower() != "git"]


def ssh_target_for(peer: dict[str, Any], blocks: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The documented SSH alias that leads to this tailnet peer, if there is one."""
    ids = {peer["name"], peer["dns"], peer["hostname"].lower(), *[ip.lower() for ip in peer["ips"]]} - {""}
    for b in blocks:
        names = set(b["aliases"]) | ({b["hostname"]} if b["hostname"] else set())
        if names & ids:
            alias = peer["name"] if peer["name"] in b["aliases"] else b["aliases"][0]
            return {"target": alias, "user": b["user"]}
    return None


# ---- the probe: the one thing that proves access -----------------------------
def probe(target: str, timeout_s: float = 25.0) -> dict[str, Any]:
    """Run `worker.py --probe` locally or over SSH. Never raises; returns a node report."""
    from .controller import worker_command

    local_argv, remote_cmd = worker_command("--probe")
    argv = local_argv if target in LOCAL else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", target, remote_cmd]
    t0 = time.perf_counter()
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"ready": False, "unreachable": True, "error": f"probe timed out after {timeout_s:.0f}s"}
    ms = round((time.perf_counter() - t0) * 1000)
    lines = [ln for ln in out.stdout.strip().splitlines() if ln.startswith("{")]
    if not lines:
        err = (out.stderr or out.stdout).strip().splitlines()
        return {"ready": False, "unreachable": True, "error": (err[-1] if err else f"ssh exit {out.returncode}")[:300], "probe_ms": ms}
    try:
        report = json.loads(lines[-1])
    except ValueError:
        return {"ready": False, "unreachable": True, "error": "unparseable probe output", "probe_ms": ms}
    report["probe_ms"] = ms
    return report


def classify(report: dict[str, Any]) -> tuple[str, list[str]]:
    """access: ready | paused | no-session | unreachable, plus what to fix."""
    notes: list[str] = []
    if report.get("unreachable"):
        return "unreachable", [report.get("error", "ssh failed")]
    if not report.get("ready"):
        return "no-session", [report.get("error", "no Hyprland session")]
    tools = report.get("tools") or {}
    missing = [t for t in ("grim", "wtype") if not tools.get(t, True)]
    if missing:
        notes.append(f"missing on the machine: {', '.join(missing)}")
    if not report.get("pointer_ready"):
        notes.append(f"no pointer backend: {report.get('pointer_error')}")
    hud = report.get("hud") or {}
    if not hud.get("installed"):
        notes.append("HUD not installed (omarchy-pilot --host <name> install-hud, or the omarchy-pilot-node package)")
    elif not hud.get("on_screen"):
        notes.append("HUD installed but not on screen (omarchy-pilot-node setup)")
    if missing or not report.get("pointer_ready"):
        return "no-session", notes
    return ("paused" if report.get("paused") else "ready"), notes


# ---- cache + enrollment -------------------------------------------------------
def _load(path: pathlib.Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save(path: pathlib.Path, data: dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def enroll(name: str, target: str, report: dict[str, Any], peer: dict[str, Any] | None = None, source: str = "discovered"):
    """Remember a machine that proved it is a pilot desktop. hosts.json always wins over this file."""
    data = _load(ENROLLED_PATH)
    hosts = data.setdefault("hosts", {})
    aliases = {name.lower(), target.lower(), str(report.get("hostname", "")).lower()}
    if peer:
        aliases |= {peer["dns"], *[ip.lower() for ip in peer["ips"]]}
    prior = hosts.get(name.lower(), {})
    hosts[name.lower()] = {
        "name": name,
        "target": target,
        "label": (report.get("hud") or {}).get("label") or report.get("hostname") or name,
        "aliases": sorted(a for a in aliases if a),
        "description": f"Omarchy desktop of {report.get('user', '?')} ({source} {time.strftime('%Y-%m-%d')})",
        "source": source,
        "first_seen": prior.get("first_seen") or int(time.time()),
    }
    _save(ENROLLED_PATH, data)


def _selector() -> dict[str, list[str]]:
    cfg = _load(HOSTS_CONFIG_PATH).get("discovery") or {}
    env = [p for p in os.environ.get("OMARCHY_PILOT_AUTO_PROBE", "").split(",") if p.strip()]
    return {"auto_probe": [p.strip().lower() for p in (cfg.get("auto_probe") or []) + env], "tags": cfg.get("tags") or []}


def _matches(peer: dict[str, Any], sel: dict[str, list[str]]) -> bool:
    return any(fnmatch.fnmatch(peer["name"], pat) for pat in sel["auto_probe"]) or bool(set(peer["tags"]) & set(sel["tags"]))


def discover(probe_names: list[str] | None = None, refresh: bool = False, include_candidates: bool = True) -> dict[str, Any]:
    """
    Merge the registry, the tailnet and (cached) probes into one view:
      hosts       machines with a known access path, each with `access` and the node report;
      candidates  tailnet peers that could be probed (not contacted yet).
    """
    tn = tailnet()
    blocks = ssh_hosts()
    registry = load_host_registry()
    cache = _load(CACHE_PATH)
    probes: dict[str, Any] = cache.setdefault("probes", {})
    sel = _selector()
    now = time.time()
    local_name = _local_hostname().lower()
    all_nodes = ([tn["self"]] if tn.get("available") else []) + tn.get("peers", [])

    def peer_for(entry: dict[str, Any]) -> dict[str, Any] | None:
        if not tn.get("available"):
            return None
        if entry["target"] in LOCAL:
            return tn["self"]
        keys = {entry["target"].lower(), entry["name"].lower(), *entry.get("aliases", [])}
        for b in blocks:                                  # follow the SSH alias to its HostName
            if entry["target"].lower() in b["aliases"]:
                keys |= set(b["aliases"]) | ({b["hostname"]} if b["hostname"] else set())
        return next((p for p in all_nodes if {p["name"], p["dns"], *p["ips"]} & keys), None)

    # 1. what to probe
    jobs: dict[str, dict[str, Any]] = {}                 # ssh target -> job
    hosts_view: list[dict[str, Any]] = []
    known_peers: set[str] = set()
    for entry in registry.values():
        peer = peer_for(entry)
        if peer:
            known_peers.add(peer["dns"] or peer["name"])
        view = {**entry, "tailnet": _tn_view(peer), "peer": peer}
        hosts_view.append(view)
        if peer is not None and not peer["online"]:
            view["access"], view["notes"] = "offline", ["Tailscale reports this machine offline; not contacted"]
            continue
        jobs[entry["target"]] = {"view": view}

    asked = list(dict.fromkeys(n.strip().lower() for n in (probe_names or []) if n and n.strip()))
    wanted = asked[:MAX_EXPLICIT_PROBES]
    # A friendly name like "desktop-host" may be both a registry name (-> the desktop VM) and a tailnet peer (the hypervisor).
    # A known host's name always means the known host; reach the other one by its full DNS name.
    registry_names = {x for e in registry.values() for x in (e["name"].lower(), e["target"].lower(), *e.get("aliases", []))}
    peer_wanted = set(wanted) - registry_names
    refused: list[dict[str, str]] = [
        {"name": n, "reason": f"over the limit of {MAX_EXPLICIT_PROBES} explicit probes per call; not contacted"}
        for n in asked[MAX_EXPLICIT_PROBES:]
    ]
    candidates: list[dict[str, Any]] = []
    other_linux = 0
    for peer in tn.get("peers", []):
        if (peer["dns"] or peer["name"]) in known_peers:
            continue
        named = bool({peer["name"], peer["dns"], *peer["ips"]} & peer_wanted)
        if peer["os"] != "linux" or not peer["same_tailnet"]:
            if named:
                refused.append({"name": peer["name"], "reason": "not a Linux machine in this tailnet; not contacted"})
            continue
        path = ssh_target_for(peer, blocks)
        if not path:
            other_linux += 1
            if named:
                refused.append({"name": peer["name"], "reason": "no documented SSH path (add a Host block to ~/.ssh/config or an entry to hosts.json); not contacted"})
            continue
        if not peer["online"]:
            if named:
                refused.append({"name": peer["name"], "reason": "offline on the tailnet; not contacted"})
            continue
        cand = {
            "name": peer["name"], "target": path["target"], "ssh_user": path["user"], "tailnet": _tn_view(peer), "access": "unprobed",
            # what to pass in `probe`: the short name, unless a known host already answers to it
            "probe_as": peer["dns"] if peer["name"] in registry_names else peer["name"],
        }
        if named or _matches(peer, sel):
            jobs[path["target"]] = {"view": cand, "peer": peer, "new": True}
        else:
            candidates.append(cand)
    seen_names = {p["name"] for p in tn.get("peers", [])} | {p["dns"] for p in tn.get("peers", [])} | {local_name, "local"}
    for w in wanted:
        if w not in seen_names and not any(w in (v["name"].lower(), v["target"].lower(), *v.get("aliases", [])) for v in hosts_view):
            if tn.get("available"):
                refused.append({"name": w, "reason": "not a peer on this tailnet"})
            elif any(w in b["aliases"] for b in blocks):   # no Tailscale here: an SSH config alias is the access map
                jobs[w] = {"view": {"name": w, "target": w, "tailnet": None, "access": "unprobed"}, "new": True}
            else:
                refused.append({"name": w, "reason": "unknown host and no documented SSH path"})

    # 2. probe (cached; explicit names and refresh always go to the machine)
    def run(target: str) -> dict[str, Any]:
        c = probes.get(target)
        explicit = target.lower() in wanted or jobs[target]["view"]["name"].lower() in wanted
        if c and not refresh and not explicit:
            ttl = READY_TTL_S if c["report"].get("ready") else FAIL_TTL_S
            if now - c["checked_at"] < ttl:
                return {**c, "cached": True}
        return {"report": probe(target), "checked_at": now, "cached": False}

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = dict(zip(jobs, pool.map(run, jobs)))

    discovered: list[dict[str, Any]] = []
    for target, res in results.items():
        job = jobs[target]
        view = job["view"]
        report = res["report"]
        probes[target] = {"report": report, "checked_at": res["checked_at"]}
        view["access"], view["notes"] = classify(report)
        view["checked_s_ago"] = round(now - res["checked_at"])
        for k in ("hostname", "user", "monitor", "pointer_backend", "hud", "paused", "worker_version", "probe_ms"):
            if k in report:
                view[k] = report[k]
        if job.get("new"):
            if report.get("ready"):
                enroll(view["name"], target, report, job.get("peer"))
                view["source"] = "discovered"
                view["label"] = (report.get("hud") or {}).get("label") or view["name"]
                hosts_view.append(view)
                discovered.append(view)
            else:
                candidates.append(view)
    _save(CACHE_PATH, cache)

    for v in hosts_view:
        v.pop("peer", None)
    out: dict[str, Any] = {
        "controller": local_name,
        "tailnet": {"available": tn.get("available", False), "suffix": tn.get("suffix"), "reason": tn.get("reason")},
        "hosts": sorted(hosts_view, key=lambda v: (v.get("access") != "ready", v["name"])),
        "ready": [v["name"] for v in hosts_view if v.get("access") == "ready"],
        "newly_enrolled": [v["name"] for v in discovered],
    }
    if include_candidates:
        out["candidates"] = candidates
        out["not_listed"] = f"{other_linux} other Linux peers have no documented SSH path and are never contacted"
    if refused:
        out["refused"] = refused
    return out


def _tn_view(peer: dict[str, Any] | None) -> dict[str, Any] | None:
    if not peer:
        return None
    return {"dns": peer["dns"], "ip": (peer["ips"] or [None])[0], "online": peer["online"], "tags": peer["tags"]}
