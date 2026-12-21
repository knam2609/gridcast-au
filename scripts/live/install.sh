#!/bin/bash
# M7 step 4: install the live worker's launchd agent and start it. The user runs this (make
# live-install), because it adds a login item. The worker runs the feeds only until go-live.
#   usage: install.sh WORKTREE AGENT_LABEL LOG_DIR
set -euo pipefail
wt="$1"
label="$2"
logs="$3"
if [ ! -x "$wt/.venv/bin/gridcast" ] || [ ! -x "$wt/scripts/live/worker.sh" ]; then
    echo "REFUSED: no synced worktree at $wt (make live-worktree first)" >&2
    exit 1
fi
plist="$HOME/Library/LaunchAgents/$label.plist"
mkdir -p "$logs" "$HOME/Library/LaunchAgents"
sed -e "s|@LABEL@|$label|g" -e "s|@WORKTREE@|$wt|g" -e "s|@LOGS@|$logs|g" \
    "$(dirname "$0")/agent.plist.in" >"$plist"
plutil -lint "$plist" >/dev/null
domain="gui/$(id -u)"
launchctl bootout "$domain/$label" 2>/dev/null || true
launchctl bootstrap "$domain" "$plist"
echo "installed $plist (worktree $wt at $(git -C "$wt" rev-parse --short HEAD))"
echo "log: $logs/live-worker.log; check it with make live-status"
