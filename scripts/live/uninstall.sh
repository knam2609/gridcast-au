#!/bin/bash
# M7 step 4: stop the live worker and remove its launchd agent (the worktree is kept).
#   usage: uninstall.sh AGENT_LABEL
set -euo pipefail
label="$1"
plist="$HOME/Library/LaunchAgents/$label.plist"
launchctl bootout "gui/$(id -u)/$label" 2>/dev/null || true
rm -f "$plist"
echo "removed $label"
