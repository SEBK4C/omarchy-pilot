"""CLI entrypoint for `omarchy-pilot`."""
from __future__ import annotations

import argparse
import base64
import json
import os
import pathlib
import subprocess

from . import __version__
from .controller import OmarchyPilot, PKG_DIR, PilotPaused
from .hosts import list_hosts, resolve_host


def _hud_assets_dir() -> pathlib.Path:
    packaged = PKG_DIR / "hud_assets"
    if packaged.is_dir():
        return packaged
    return PKG_DIR.parent.parent / "hud"


def _bar_plugin_dir() -> pathlib.Path:
    return PKG_DIR / "bar_plugin"


def install_hud(host: str, label: str | None = None, bindings: bool = True) -> dict:
    """
    Make a machine controllable: native Omarchy top-bar widget + click-through overlay +
    hotkeys + user service, done by node_setup.py as the desktop user. Locally it is
    imported; remotely the same file is piped over SSH. A machine that already has the
    matching omarchy-pilot-node package keeps using the packaged assets.
    """
    from . import discovery, node_setup

    target, default_label = resolve_host(host)
    display_label = (label or default_label).strip()
    assets_dir = _hud_assets_dir()
    bar_dir = _bar_plugin_dir()
    payload = {
        "assets": {n: (assets_dir / n).read_text(encoding="utf-8") for n in ("shell.qml", "omarchy-pilot-hud.service", "omarchy-pilot-hud-cmd")},
        "bar_assets": {n: (bar_dir / n).read_text(encoding="utf-8") for n in ("manifest.json", "Panel.qml")} if bar_dir.is_dir() else None,
        "label": display_label,
        "version": __version__,
        "bindings": bindings,
    }
    if target in ("local", "localhost", "127.0.0.1"):
        packaged = (
            pathlib.Path(node_setup.SHARE, "hud", "shell.qml").is_file()
            and pathlib.Path(node_setup.SHARE, "bar-plugin", "manifest.json").is_file()
        )
        res = node_setup.setup(
            label=display_label,
            assets=None if packaged else payload["assets"],
            bindings=bindings,
            version=__version__,
            bar_assets=None if packaged else payload["bar_assets"],
        )
    else:
        src = base64.b64encode((PKG_DIR / "node_setup.py").read_bytes()).decode("ascii")
        remote = f"python3 -c \"import base64; exec(base64.b64decode('{src}'))\" setup-from-stdin"
        out = subprocess.run(["ssh", "-o", "BatchMode=yes", target, remote], input=json.dumps(payload), capture_output=True, text=True)
        lines = [ln for ln in out.stdout.strip().splitlines() if ln.startswith("{")]
        if not lines:
            raise SystemExit(f"install-hud on {target} failed: {(out.stderr or out.stdout).strip()[-400:]}")
        res = json.loads(lines[-1])
    if not res.get("ok"):
        raise SystemExit(f"install-hud on {target} failed: {res.get('error')}")

    # Installing from here is an enrollment: the machine shows up in `hosts` / discovery from now on.
    report = discovery.probe(target)
    res["access"], res["notes"] = discovery.classify(report)
    known = {e["target"] for e in list_hosts()}
    if report.get("ready") and target not in known:
        discovery.enroll(host.strip().lower(), target, report, source="install-hud")
        res["enrolled"] = True
    return res


def main():
    p = argparse.ArgumentParser(prog="omarchy-pilot", description="Audited fast computer control for Omarchy")
    p.add_argument("--version", action="version", version=f"omarchy-pilot {__version__}")
    p.add_argument("--host", default=os.environ.get("OMARCHY_PILOT_HOST", "local"), help="'local', alias (e.g. 'desktop-host', 'dev-workstation'), or SSH host")
    p.add_argument("--planner", default=os.environ.get("OMARCHY_PILOT_PLANNER", "gpt-6.2-sol"))
    p.add_argument("--agent", default=None, help="Name shown on this agent's pill in the HUD (default: $OMARCHY_PILOT_AGENT)")
    p.add_argument(
        "--backend",
        default=os.environ.get("OMARCHY_PILOT_BACKEND", "openrouter-hybrid"),
        choices=["openrouter-hybrid", "openrouter-liquid-grid", "liquid-direct"],
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("hosts", help="List known Omarchy hosts and aliases (no network)")

    p_disc = sub.add_parser(
        "discover",
        help="Which machines do I have desktop access to? Known hosts are re-checked; other tailnet peers are only listed",
    )
    p_disc.add_argument("--probe", action="append", default=[], metavar="NAME",
                        help="Also log into this tailnet peer and check it (repeatable). It is enrolled if it is a pilot desktop")
    p_disc.add_argument("--refresh", action="store_true", help="Ignore the 5-minute probe cache")
    p_disc.add_argument("--json", action="store_true")

    p_hud = sub.add_parser("install-hud", help="Install & enable the HUD, hotkeys and user service on --host (and enroll it)")
    p_hud.add_argument("--label", default=None, help="Host label displayed in the Omarchy top bar (e.g. 'omarchy · desktop-host')")
    p_hud.add_argument("--no-bindings", action="store_true", help="Do not touch ~/.config/hypr/bindings")

    sub.add_parser("pause", help="Freeze every agent on --host (resume happens on the machine itself)")
    sub.add_parser("status", help="Node report for --host: session, pointer, HUD, paused")

    p_shot = sub.add_parser("screenshot", help="Capture screen, run CredentialGuard, audit log, push to HUD")
    p_shot.add_argument("--title", default="Screen Audit Snapshot")
    p_shot.add_argument("--out", default=None)

    p_click = sub.add_parser("click", help="Locate target via decision box and click")
    p_click.add_argument("--target", required=True)
    p_click.add_argument("--type", dest="type_text", default=None)
    p_click.add_argument("--submit", action="store_true")
    p_click.add_argument("--window", default=None, help="Only look at / act in the window whose class or title contains this")

    p_ann = sub.add_parser("annotate", help="Explain current screen with live glowing boxes + text callouts")
    p_ann.add_argument("--topic", required=True)

    sub.add_parser("clear", help="Clear live overlay boxes")

    args = p.parse_args()

    if args.cmd == "hosts":
        print(json.dumps(list_hosts(), indent=2))
        return

    if args.cmd == "discover":
        from .discovery import discover

        res = discover(probe_names=args.probe, refresh=args.refresh)
        if args.json:
            print(json.dumps(res, indent=2))
            return
        tn = res["tailnet"]
        print(f"controller: {res['controller']}   tailnet: {tn['suffix'] if tn['available'] else 'unavailable (' + str(tn.get('reason')) + ')'}")
        print("\nDesktop access:")
        for h in res["hosts"]:
            mon = h.get("monitor") or {}
            size = f"{mon.get('width')}x{mon.get('height')}@{mon.get('scale')}" if mon else ""
            print(f"  {h['access']:<11} {h['name']:<16} target={h['target']:<10} {('user=' + h['user']) if h.get('user') else '':<12} {size:<16} {h.get('source', '')}")
            for n in h.get("notes") or []:
                print(f"              - {n}")
        if res.get("newly_enrolled"):
            print(f"\nNewly enrolled: {', '.join(res['newly_enrolled'])}")
        if res.get("candidates"):
            print("\nTailnet peers with a documented SSH path, not contacted (check one with: omarchy-pilot discover --probe NAME):")
            print("  " + ", ".join(c.get("probe_as", c["name"]) for c in res["candidates"]))
        if res.get("refused"):
            for r in res["refused"]:
                print(f"\nNot probed: {r['name']}: {r['reason']}")
        print(f"\n{res.get('not_listed', '')}")
        return

    if args.cmd == "install-hud":
        res = install_hud(args.host, label=args.label, bindings=not args.no_bindings)
        print(json.dumps(res, indent=2))
        return

    target, _ = resolve_host(args.host)

    if args.cmd == "status":
        from .discovery import classify, probe

        report = probe(target)
        report["access"], report["notes"] = classify(report)
        print(json.dumps(report, indent=2))
        return

    out_dir = pathlib.Path(args.out) if getattr(args, "out", None) else None
    with OmarchyPilot(host=target, backend_name=args.backend, planner_key=args.planner, out_dir=out_dir, agent_name=args.agent) as pilot:
        try:
            if args.cmd == "pause":
                print(json.dumps(pilot.pause(by="cli"), indent=2))
                print("Paused. Resume on the machine: HUD ▶ Resume, Super+Shift+Escape, or `omarchy-pilot-hud-cmd resume`.")
            elif args.cmd == "screenshot":
                _, safe, audit, cap_ms, _ = pilot.capture_safe("snapshot")
                entry = pilot.record_frame(
                    step_id="snapshot",
                    title=args.title,
                    summary=f"Captured in {cap_ms:.0f}ms; credential_audit={audit.reason}",
                    safe_img=safe,
                    audit=audit,
                    latency_ms=audit.latency_ms,
                    models=audit.check_model,
                )
                pilot.save_report()
                print(json.dumps(entry, indent=2))
            elif args.cmd == "click":
                entry = pilot.locate_and_click(args.target, type_text=args.type_text, submit=args.submit, window_scope=args.window)
                pilot.save_report()
                print(json.dumps(entry, indent=2))
            elif args.cmd == "annotate":
                res = pilot.annotate_topic(args.topic)
                pilot.save_report()
                print(json.dumps({"headline": res["plan"].headline, "overview": res["plan"].overview, "overlays": res["overlays"]}, indent=2))
            elif args.cmd == "clear":
                pilot.clear_live_overlays()
                print("Cleared live overlays.")
        except PilotPaused as e:
            raise SystemExit(f"paused: {e}")


if __name__ == "__main__":
    main()
