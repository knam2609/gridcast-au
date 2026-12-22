#!/bin/bash
# M7 step 5: launchd's entry point for the host watcher (docs/plans/m7_plan.md §2.5), one pass a
# minute. Runs from the worktree it lives in, as worker.sh does.
set -euo pipefail
cd "$(dirname "$0")/../.."
set -a
. ./.env
set +a
exec ./.venv/bin/gridcast monitor-notify
