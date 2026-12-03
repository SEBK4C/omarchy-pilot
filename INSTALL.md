# Installing `omarchy-pilot` on Any Omarchy Machine

`omarchy-pilot` works out of the box on any **Omarchy Linux (Arch + Hyprland + Quickshell)** desktop with just an **OpenRouter API key** (`OPENROUTER_API_KEY`).

---

## 1. Prerequisites (Pre-installed on Omarchy)

- **Hyprland** (`hyprctl`)
- **Omarchy Shell / Quickshell** (`omarchy-shell`, `quickshell`) — hosts the native Omarchy top-bar widget (`k4c.omarchy-pilot`) and the zero-footprint click-through live highlight overlay
- **`grim`** (Wayland screenshots) and **`wtype`** (Wayland keyboard typing)
- **Python 3.11+** and **`uv`** (installed automatically by `install.sh` if missing)
- An **OpenRouter API key** (used for both fast System-2 planning and System-1 `/api/alpha/decisions` bounding-box grounding + `liquid/d1.3-ultra` credential leak screening)

---

## 2. One-Command Install (Local Omarchy Desktop)

From a clone:

```bash
git clone https://github.com/SEBK4C/omarchy-pilot.git ~/Projects/omarchy-pilot
cd ~/Projects/omarchy-pilot
./install.sh
```

Or install directly without cloning:

```bash
uv tool install git+https://github.com/SEBK4C/omarchy-pilot.git
omarchy-pilot install-hud --label "$(hostname)"
```

### Arch packages

Two packages are built from `packaging/arch/PKGBUILD`:

| Package | For | Contents |
|---|---|---|
| `omarchy-pilot-node` (any, ~36 kB) | every desktop you want controlled | Native Omarchy top-bar widget (`k4c.omarchy-pilot`), click-through overlay, `omarchy-pilot-hud-cmd`, `omarchy-pilot-node`, user unit. Depends on `hyprland quickshell grim wtype python`. |
| `omarchy-pilot` (x86_64 / aarch64) | the machine that drives them | `omarchy-pilot`, `omarchy-pilot-mcp`, with Python dependencies vendored under `/usr/lib/omarchy-pilot`, each pinned to the sha256 in `uv.lock`. |

```bash
packaging/arch/build-local.sh                       # builds both from the current commit, writes out/SHA256SUMS
sudo pacman -U packaging/arch/out/omarchy-pilot-node-*.pkg.tar.* packaging/arch/out/omarchy-pilot-0*.pkg.tar.*
omarchy-pilot-node setup                            # as your desktop user: top-bar widget + overlay + hotkeys
```

`omarchy-pilot-node setup` installs and validates the `k4c.omarchy-pilot` top-bar widget, places it beside `omarchy.agents`, starts the click-through overlay service, and adds one marked block to `~/.config/hypr/bindings.lua` (or `bindings.conf`) validated with `hyprctl reload` + `hyprctl configerrors` (rolling back on any error). It replaces Omarchy's `Super+Shift+,` ("dismiss all notifications") with "previous audit step"; pass `--no-bindings` to leave your keys alone. Any key already taken by something else is skipped and reported.

A controller can also push the bar widget and overlay to a machine that has no package, over SSH: `omarchy-pilot --host <name> install-hud`.

### Pointer backend

Clicks use Hyprland's `zwlr_virtual_pointer_v1` Wayland protocol: no root, no `/dev/uinput`, no udev rule. `/dev/uinput` is only a fallback for compositors without that protocol; if you need it:

```bash
echo 'KERNEL=="uinput", MODE="0660", GROUP="input", OPTIONS+="static_node=uinput"' \
  | sudo tee /etc/udev/rules.d/99-omarchy-pilot-uinput.rules
sudo usermod -aG input "$USER" && sudo udevadm control --reload-rules && sudo udevadm trigger /dev/uinput
```

---

## 3. Configure Your OpenRouter API Key

Add to `~/.bashrc` (or `~/.config/environment.d/omarchy-pilot.conf`):

```bash
export OPENROUTER_API_KEY="sk-or-v1-..."
```

Test it:

```bash
omarchy-pilot screenshot --title "First Audited Capture"
omarchy-pilot annotate --topic "Highlight the main elements on this screen"
```

You will immediately see:
- Glowing highlight boxes + non-overlapping callouts drawn natively over Hyprland (click-through, invisible when idle)
- The **Omarchy Pilot widget in your top bar** showing your host name and status — left-click to open the dropdown menu with connected agents, **Pause / Resume**, **Clear**, redacted screenshot preview (`AUDIT SAFE` / `REDACTED · ROTATE`), and scrollable history; right-click to pause/resume immediately
- Local audit logs written to `~/.local/state/omarchy-pilot/audit.jsonl`

---

## 4. Register as an MCP Server (T3 Code, Claude Code, Codex)

### T3 Code
In T3 Code, register `omarchy-pilot` as an MCP server (or ask your T3 agent to call `t3_mcp_server_update`):
- **Name:** `omarchy-pilot`
- **Command:** `omarchy-pilot-mcp` (full path, e.g. `~/.local/bin/omarchy-pilot-mcp` or `/usr/bin/omarchy-pilot-mcp`)
- **Env:**
  - `OPENROUTER_API_KEY`: `${OPENROUTER_API_KEY}`
  - `OMARCHY_PILOT_HOST`: `local` *(or a default alias like `desktop-host`)*

### Claude Code / Generic MCP JSON
```json
{
  "mcpServers": {
    "omarchy-pilot": {
      "command": "omarchy-pilot-mcp",
      "env": {
        "OPENROUTER_API_KEY": "${OPENROUTER_API_KEY}"
      }
    }
  }
}
```

---

## 5. Multi-Omarchy Fleet Control (e.g., `desktop-host`, `dev-workstation`, Projector Nodes)

Create `~/.config/omarchy-pilot/hosts.json` to map friendly names to SSH hosts or `local`:

```json
{
  "hosts": {
    "dev-workstation": {
      "target": "local",
      "label": "dev-workstation",
      "aliases": ["local", "pc", "desktop"],
      "description": "Primary Omarchy desktop"
    },
    "desktop-host": {
      "target": "omarchy",
      "label": "omarchy · desktop-host",
      "aliases": ["omarchy", "projector"],
      "description": "Remote Omarchy desktop VM"
    }
  }
}
```

Deploy the top-bar widget & overlay with each machine's readable bar label:

```bash
omarchy-pilot --host dev-workstation install-hud --label "dev-workstation"
omarchy-pilot --host desktop-host    install-hud --label "omarchy · desktop-host"
```

You rarely need to write this file: `install-hud` enrolls the machine it installs to, and `omarchy-pilot discover --probe <tailnet-name>` enrolls any pilot desktop it finds (see "Discovery" in the README). Hand-written entries always win over enrolled ones.

Now you can tell any AI agent:
- *"Open Wikipedia on **desktop-host** and highlight the key architecture diagram"*
- *"Screenshot and audit **dev-workstation**"*

---

## 6. Optional: Automatic VictoriaLogs Audit Shipping

Every capture is always audited by `CredentialGuard` (`liquid/d1.3-ultra` + `~typesafe/jev-latest`). When any visible password, API key, token, or password manager is detected, the region is blurred + shielded with `REDACTED - ROTATE CREDENTIAL` **before** saving to disk, HUD, or chat, and flagged with `rotation_required: true`.

By default, structured audit records (zero secret values) append to `~/.local/state/omarchy-pilot/audit.jsonl`. To also stream them automatically to **VictoriaLogs**:

```bash
export OMARCHY_PILOT_VICTORIALOGS_URL="https://logs.example.com/insert/jsonline?_stream_fields=host,unit&_msg_field=message&_time_field=timestamp"
# Optional mTLS or Bearer auth:
export OMARCHY_PILOT_VLOG_CERT="$HOME/.config/fleet-logging/client.crt"
export OMARCHY_PILOT_VLOG_KEY="$HOME/.config/fleet-logging/client.key"
# or: export OMARCHY_PILOT_VLOG_TOKEN="..."
```

*(If `~/.config/fleet-logging/vector.yaml` already defines a VictoriaLogs sink on the machine, `omarchy-pilot` auto-discovers it automatically.)*

---

## 7. Baking Into Future Omarchy Builds / Provisioning Scripts

Add these lines to any Omarchy provisioning script:

```bash
# Install omarchy-pilot CLI, MCP server, native top-bar widget, and click-through overlay
uv tool install --force git+https://github.com/SEBK4C/omarchy-pilot.git
omarchy-pilot install-hud --label "$(hostname)"
```
