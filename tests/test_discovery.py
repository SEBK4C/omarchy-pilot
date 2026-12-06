"""
Discovery is allowed to log into machines, so its tests are about restraint:
which machines get contacted, and which never do. Tailscale, SSH config and the probe
are all faked; `contacted` records every login the code would have made.
"""
import atexit
import json
import os
import pathlib
import shutil
import tempfile
import pytest

_TMP = tempfile.mkdtemp(prefix="pilot-discovery-test-")
atexit.register(shutil.rmtree, _TMP, True)

from omarchy_pilot import discovery, hosts  # noqa: E402

@pytest.fixture(autouse=True)
def _isolate_discovery_env(monkeypatch):
    monkeypatch.setenv("HOME", _TMP)
    monkeypatch.setenv("XDG_STATE_HOME", f"{_TMP}/state")
    monkeypatch.setenv("XDG_CACHE_HOME", f"{_TMP}/cache")
    monkeypatch.delenv("OMARCHY_PILOT_AUTO_PROBE", raising=False)
    monkeypatch.setattr(hosts, "HOSTS_CONFIG_PATH", pathlib.Path(_TMP, ".config", "omarchy-pilot", "hosts.json"))
    monkeypatch.setattr(discovery, "HOSTS_CONFIG_PATH", pathlib.Path(_TMP, ".config", "omarchy-pilot", "hosts.json"))
    monkeypatch.setattr(hosts, "ENROLLED_PATH", pathlib.Path(_TMP, "state", "omarchy-pilot", "enrolled.json"))
    monkeypatch.setattr(discovery, "ENROLLED_PATH", pathlib.Path(_TMP, "state", "omarchy-pilot", "enrolled.json"))
    monkeypatch.setattr(discovery, "CACHE_PATH", pathlib.Path(_TMP, "cache", "omarchy-pilot", "probe-cache.json"))
    monkeypatch.setattr(discovery, "tailnet", discovery.tailnet)
    monkeypatch.setattr(discovery, "probe", discovery.probe)
    monkeypatch.setattr(hosts, "_local_hostname", hosts._local_hostname)
    monkeypatch.setattr(discovery, "_local_hostname", discovery._local_hostname)
    yield

SUFFIX = "example-net.ts.net"
LOCAL = "c2-box"


def peer(name, os_="linux", online=True, tags=(), suffix=SUFFIX, ip=None):
    return {
        "name": name, "hostname": name, "dns": f"{name}.{suffix}", "ips": [ip or f"100.64.0.{abs(hash(name)) % 250 + 1}"],
        "os": os_, "online": online, "tags": list(tags), "same_tailnet": suffix == SUFFIX, "self": False,
    }


PEERS = [
    peer("desk-vm"),                       # known host (hosts.json: "studio" -> ssh alias desk-vm)
    peer("hypervisor"),                    # server with a documented SSH path
    peer("studio"),                        # a PEER that happens to share the registry name "studio"
    peer("new-omarchy"),                   # a new desktop with a documented SSH path
    peer("laptop-off", online=False),      # documented path, offline
    peer("logs"),                          # service sidecar: no SSH path
    peer("friend-box", suffix="other-net.ts.net"),   # shared in from another tailnet
    peer("macbook", os_="macos"),
    peer("forge"),                         # `User git` endpoint
]
SSH_CONFIG = """
Host desk-vm desk-vm.example-net.ts.net
    HostName desk-vm.example-net.ts.net
    User root
Host hypervisor
    HostName hypervisor.example-net.ts.net
    User root
Host studio-hv
    HostName studio.example-net.ts.net
Host new-omarchy
    User me
Host laptop-off
Host friend-box
    HostName friend-box.other-net.ts.net
Host forge
    HostName forge.example-net.ts.net
    User git
    Port 2222
Host *
    ServerAliveInterval 30
Match exec "touch %s/match-exec-ran"
    User nobody
""" % _TMP

READY = {"ready": True, "hostname": "x", "user": "me", "pointer_ready": True, "pointer_backend": "zwlr_virtual_pointer_v1",
         "tools": {"grim": True, "wtype": True, "quickshell": True}, "hud": {"installed": "package", "on_screen": True, "label": None},
         "monitor": {"width": 1920, "height": 1080, "scale": 1.0}, "paused": False}
NO_SESSION = {"ready": False, "hostname": "x", "error": "No active Hyprland session found under /run/user/*/hypr"}

contacted: list[str] = []
answers: dict[str, dict] = {}


def setup():
    contacted.clear()
    answers.clear()
    # Always isolate paths into _TMP even if omarchy_pilot.hosts was imported earlier in the pytest process!
    hosts.HOSTS_CONFIG_PATH = discovery.HOSTS_CONFIG_PATH = pathlib.Path(_TMP, ".config", "omarchy-pilot", "hosts.json")
    hosts.ENROLLED_PATH = discovery.ENROLLED_PATH = pathlib.Path(_TMP, "state", "omarchy-pilot", "enrolled.json")
    discovery.CACHE_PATH = pathlib.Path(_TMP, "cache", "omarchy-pilot", "probe-cache.json")
    for p in (hosts.ENROLLED_PATH, discovery.CACHE_PATH):
        if p.exists():
            p.unlink()
    cfg = pathlib.Path(_TMP, ".ssh")
    cfg.mkdir(exist_ok=True)
    (cfg / "config").write_text(SSH_CONFIG)
    hosts.HOSTS_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    hosts.HOSTS_CONFIG_PATH.write_text(json.dumps({"hosts": {
        "studio": {"target": "desk-vm", "label": "studio desk", "aliases": ["desk"]},
    }}))
    me = {**peer(LOCAL), "self": True}
    discovery.tailnet = lambda: {"available": True, "suffix": SUFFIX, "self": me, "peers": [dict(p) for p in PEERS]}
    hosts._local_hostname = lambda: LOCAL
    discovery._local_hostname = lambda: LOCAL

    def fake_probe(target, timeout_s=25.0):
        contacted.append(target)
        return dict(answers.get(target, READY if target in ("local", "desk-vm") else NO_SESSION))

    discovery.probe = fake_probe


def test_ssh_config_is_read_as_text_and_forge_endpoints_are_dropped():
    setup()
    blocks = discovery.ssh_hosts()
    aliases = {a for b in blocks for a in b["aliases"]}
    assert "forge" not in aliases, "a `User git` block is not a shell"
    assert "*" not in aliases and "desk-vm" in aliases and "new-omarchy" in aliases
    assert not os.path.exists(f"{_TMP}/match-exec-ran"), "reading the config must not run Match exec hooks"


def test_default_run_contacts_only_known_online_hosts():
    setup()
    res = discovery.discover()
    assert sorted(contacted) == ["desk-vm", "local"], contacted
    assert res["ready"] == [LOCAL, "studio"] or sorted(res["ready"]) == sorted([LOCAL, "studio"])
    names = {c["name"] for c in res["candidates"]}
    assert names == {"hypervisor", "studio", "new-omarchy"}, names      # listed, not contacted
    assert all(c["access"] == "unprobed" for c in res["candidates"])


def test_named_probe_enrolls_a_desktop_and_leaves_servers_as_candidates():
    setup()
    answers["new-omarchy"] = {**READY, "hostname": "new-omarchy"}
    res = discovery.discover(probe_names=["new-omarchy", "hypervisor"])
    assert sorted(contacted) == ["desk-vm", "hypervisor", "local", "new-omarchy"], contacted
    assert res["newly_enrolled"] == ["new-omarchy"]
    assert "new-omarchy" in res["ready"]
    hv = next(c for c in res["candidates"] if c["name"] == "hypervisor")
    assert hv["access"] == "no-session"
    # enrolled -> a known host from now on: resolvable by tailnet name, DNS name and IP
    assert hosts.resolve_host("new-omarchy")[0] == "new-omarchy"
    assert hosts.resolve_host(f"new-omarchy.{SUFFIX}")[0] == "new-omarchy"
    contacted.clear()
    res2 = discovery.discover(refresh=True)
    assert "new-omarchy" in contacted and "hypervisor" not in contacted, contacted
    assert "new-omarchy" in res2["ready"]


def test_machines_without_a_documented_path_are_never_contacted_even_when_named():
    setup()
    res = discovery.discover(probe_names=["logs", "friend-box", "macbook", "laptop-off"])
    res2 = discovery.discover(probe_names=["forge", "not-a-peer"], refresh=True)
    assert set(contacted) == {"desk-vm", "local"}, f"contacted something it must not: {contacted}"
    reasons = {r["name"]: r["reason"] for r in res["refused"] + res2["refused"]}
    assert "no documented SSH path" in reasons["logs"]
    assert "not a Linux machine in this tailnet" in reasons["friend-box"]      # shared in from another tailnet
    assert "not a Linux machine in this tailnet" in reasons["macbook"]
    assert "offline" in reasons["laptop-off"]
    assert "not a peer" in reasons["not-a-peer"]
    assert "no documented SSH path" in reasons["forge"]     # a `User git` endpoint is not a shell


def test_a_known_host_name_never_selects_a_same_named_peer():
    setup()
    discovery.discover(probe_names=["studio"])        # "studio" = hosts.json entry -> desk-vm
    assert "studio-hv" not in contacted, "probed the peer that merely shares the registry name"
    assert contacted.count("desk-vm") == 1
    contacted.clear()
    discovery.discover(probe_names=[f"studio.{SUFFIX}"])   # the peer, by its unambiguous DNS name
    assert "studio-hv" in contacted


def test_offline_known_host_is_not_contacted_and_explicit_probes_are_capped():
    setup()
    for p in PEERS:
        if p["name"] == "desk-vm":
            p["online"] = False
    try:
        res = discovery.discover(probe_names=["hypervisor", "new-omarchy", "a", "b", "c", "d", "e"])
        assert "desk-vm" not in contacted
        assert next(h for h in res["hosts"] if h["name"] == "studio")["access"] == "offline"
        assert len([c for c in contacted if c != "local"]) <= discovery.MAX_EXPLICIT_PROBES
        assert any("over the limit" in r["reason"] for r in res["refused"])
    finally:
        for p in PEERS:
            if p["name"] == "desk-vm":
                p["online"] = True


def test_auto_probe_selector_and_cache():
    setup()
    cfg = json.loads(hosts.HOSTS_CONFIG_PATH.read_text())
    cfg["discovery"] = {"auto_probe": ["*omarchy*"]}
    hosts.HOSTS_CONFIG_PATH.write_text(json.dumps(cfg))
    answers["new-omarchy"] = {**READY, "hostname": "new-omarchy"}
    res = discovery.discover()
    assert "new-omarchy" in contacted and "hypervisor" not in contacted
    assert res["newly_enrolled"] == ["new-omarchy"]
    contacted.clear()
    discovery.discover()                                   # within the TTL: nothing is contacted again
    assert contacted == [], contacted


def test_versions_agree():
    import re
    import omarchy_pilot
    root = pathlib.Path(omarchy_pilot.__file__).resolve().parent
    v = omarchy_pilot.__version__
    assert f'NODE_VERSION = "{v}"' in (root / "worker.py").read_text()
    assert f'VERSION = "{v}"' in (root / "node_setup.py").read_text()
    pyproject = root.parent.parent / "pyproject.toml"
    if pyproject.is_file():
        assert re.search(rf'^version = "{re.escape(v)}"$', pyproject.read_text(), re.M)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok  ", name)
    print("ALL DISCOVERY TESTS PASSED")
