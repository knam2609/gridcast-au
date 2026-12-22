#!/bin/bash
# M7 steps 4 and 5: install one of the live launchd agents and start it: the worker (make
# live-install) or the host watcher (make notify-install). The user runs this, because it adds
# a login item. The worker runs the feeds only until go-live.
#   usage: install.sh WORKTREE AGENT_LABEL LOG_DIR [worker|notify]
set -euo pipefail
wt="$1"
label="$2"
logs="$3"
agent="${4:-worker}"
case "$agent" in
worker) template="agent.plist.in" log="live-worker.log" ;;
notify) template="notify.plist.in" log="monitor-notify.log" ;;
*)
    echo "REFUSED: the agent is worker or notify, not $agent" >&2
    exit 1
    ;;
esac
if [ ! -x "$wt/.venv/bin/gridcast" ] || [ ! -x "$wt/scripts/live/$agent.sh" ]; then
    echo "REFUSED: no synced worktree with scripts/live/$agent.sh at $wt (make live-worktree first)" >&2
    exit 1
fi
# launchd must run a pinned commit: not a branch someone is working on, nor uncommitted code
if git -C "$wt" symbolic-ref -q HEAD >/dev/null; then
    echo "REFUSED: $wt is on a branch, not pinned at a commit (make live-worktree first)" >&2
    exit 1
fi
if [ -n "$(git -C "$wt" status --porcelain --untracked-files=no)" ]; then
    echo "REFUSED: $wt has uncommitted changes" >&2
    exit 1
fi
# the agent reads and writes tables of this commit's migrations; it never migrates by itself
if ! (cd "$wt" && set -a && . ./.env && set +a &&
    ./.venv/bin/alembic current --check-heads >/dev/null 2>&1); then
    echo "REFUSED: the database is unreachable or not at this commit's migration (make db-up migrate first)" >&2
    exit 1
fi
plist="$HOME/Library/LaunchAgents/$label.plist"
mkdir -p "$logs" "$HOME/Library/LaunchAgents"
sed -e "s|@LABEL@|$label|g" -e "s|@WORKTREE@|$wt|g" -e "s|@LOGS@|$logs|g" \
    "$(dirname "$0")/$template" >"$plist"
plutil -lint "$plist" >/dev/null
domain="gui/$(id -u)"
launchctl bootout "$domain/$label" 2>/dev/null || true
launchctl bootstrap "$domain" "$plist"
echo "installed $plist (worktree $wt at $(git -C "$wt" rev-parse --short HEAD))"
echo "log: $logs/$log"
