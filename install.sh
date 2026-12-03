#!/usr/bin/env bash
# Universal one-command installer for omarchy-pilot on any Omarchy Linux (Hyprland) machine.
# Usage:
#   ./install.sh                                # install from local checkout
#   OMARCHY_PILOT_REPO=https://github.com/SEBK4C/omarchy-pilot.git bash install.sh
#   OMARCHY_PILOT_LABEL="omarchy · desktop-host" ./install.sh
set -euo pipefail

REPO_URL="${OMARCHY_PILOT_REPO:-https://github.com/SEBK4C/omarchy-pilot.git}"
HOST_LABEL="${OMARCHY_PILOT_LABEL:-$(hostname)}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd || true)"

echo "==> Installing omarchy-pilot (label: ${HOST_LABEL})"

# 1. Ensure uv is installed
if ! command -v uv >/dev/null 2>&1; then
  echo "==> Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# 2. Install omarchy-pilot CLI & MCP server into ~/.local/bin
if [ -n "$SCRIPT_DIR" ] && [ -f "$SCRIPT_DIR/pyproject.toml" ]; then
  echo "==> Installing from local checkout: $SCRIPT_DIR"
  uv tool install --force --editable "$SCRIPT_DIR"
elif [ -n "$REPO_URL" ]; then
  echo "==> Installing from git repo: $REPO_URL"
  uv tool install --force "git+${REPO_URL}"
else
  echo "ERROR: Run from a checkout of omarchy-pilot or set OMARCHY_PILOT_REPO=<git-url>" >&2
  exit 1
fi

export PATH="$HOME/.local/bin:$PATH"

# 3. Install & enable native Omarchy top-bar widget + click-through overlay
if command -v quickshell >/dev/null 2>&1 && [ -d "/run/user/$(id -u)/hypr" ]; then
  echo "==> Installing & enabling Omarchy Pilot top-bar widget + overlay (label: ${HOST_LABEL})..."
  omarchy-pilot --host local install-hud --label "$HOST_LABEL"
else
  echo "==> Skipping HUD setup (no active Hyprland/Quickshell session detected; run 'omarchy-pilot install-hud' once logged into Hyprland)."
fi

cat <<EOF

====================================================================
omarchy-pilot installed!

Next steps:
  1. Set your OpenRouter API key:
       export OPENROUTER_API_KEY="sk-or-v1-..."

  2. Quick test (captures screen, runs CredentialGuard, updates top-bar menu):
       omarchy-pilot screenshot --title "Hello Omarchy"

  3. Register MCP server in your AI client (T3 Code / Claude / Codex):
       command: $(command -v omarchy-pilot-mcp)
       env:     OPENROUTER_API_KEY=\${OPENROUTER_API_KEY}

  4. Other machines (optional):
       omarchy-pilot discover                 # which desktops can I reach?
       omarchy-pilot --host <name> install-hud

  Pause every agent on this desktop at any time: Super+Shift+Escape, or right-click the top-bar widget.
====================================================================
EOF
