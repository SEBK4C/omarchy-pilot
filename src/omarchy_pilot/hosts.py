"""
Multi-Omarchy host registry & alias resolution.

Lets users and T3 agents say natural names like:
  - "desktop-host" or "omarchy" -> SSH target `omarchy` (a remote Omarchy desktop VM)
  - "dev-workstation" or "local" -> local Omarchy desktop (when running on dev-workstation)
  - Any custom host defined in ~/.config/omarchy-pilot/hosts.json
  - Any machine enrolled by tailnet discovery or `install-hud`
    (~/.local/state/omarchy-pilot/enrolled.json, machine-written; hosts.json wins)
"""
from __future__ import annotations

import json
import os
import pathlib
import socket
from typing import Any

HOSTS_CONFIG_PATH = pathlib.Path.home() / ".config" / "omarchy-pilot" / "hosts.json"
ENROLLED_PATH = pathlib.Path(
    os.environ.get("XDG_STATE_HOME", pathlib.Path.home() / ".local" / "state")
) / "omarchy-pilot" / "enrolled.json"


def _local_hostname() -> str:
    return socket.gethostname().strip()


def load_host_registry() -> dict[str, dict[str, Any]]:
    local_name = _local_hostname()
    registry: dict[str, dict[str, Any]] = {
        local_name.lower(): {
            "name": local_name,
            "target": "local",
            "label": local_name,
            "aliases": ["local", "localhost", local_name.lower()],
            "description": f"Local Omarchy desktop ({local_name})",
            "source": "local",
        },
    }

    # Enrolled first, hosts.json second: what the operator wrote by hand always wins.
    for path, source in ((ENROLLED_PATH, "enrolled"), (HOSTS_CONFIG_PATH, "registry")):
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            taken = {e["target"] for e in registry.values()}
            for key, entry in (data.get("hosts") or {}).items():
                if not isinstance(entry, dict):
                    continue
                target = entry.get("target", key)
                if target.lower() == local_name.lower():
                    target = "local"
                if source == "registry":
                    # the same machine enrolled under another name: the hand-written entry replaces it
                    for k in [k for k, e in registry.items() if e["target"] == target and e.get("source") != "registry"]:
                        del registry[k]
                elif target in taken:
                    continue
                registry[key.lower()] = {
                    "name": entry.get("name", key),
                    "target": target,
                    "label": entry.get("label", entry.get("name", key)),
                    "aliases": [a.lower() for a in entry.get("aliases", [])],
                    "description": entry.get("description", f"Omarchy host {key}"),
                    "source": entry.get("source", source) if source == "enrolled" else "registry",
                }
        except Exception:
            pass

    return registry


def resolve_host(requested: str | None) -> tuple[str, str]:
    """
    Resolve a friendly host name/alias to `(connection_target, display_label)`.
    `connection_target` is either `"local"` or an SSH host string.
    """
    local_name = _local_hostname()
    if not requested or requested.strip().lower() in ("local", "localhost", "127.0.0.1", local_name.lower()):
        return "local", local_name

    needle = requested.strip().lower()
    registry = load_host_registry()

    if needle in registry:
        e = registry[needle]
        return e["target"], e["label"]

    for e in registry.values():
        if needle in e.get("aliases", []) or needle == e["name"].lower() or needle == e["label"].lower():
            return e["target"], e["label"]

    # Fallback: treat directly as an SSH host name
    return requested.strip(), requested.strip()


def list_hosts() -> list[dict[str, Any]]:
    registry = load_host_registry()
    return list(registry.values())
