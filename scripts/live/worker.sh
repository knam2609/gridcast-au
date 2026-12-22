#!/bin/bash
# M7 step 4: launchd's entry point for the live worker (docs/plans/m7_plan.md §1, "Decided in
# step 3" and "in step 4"). Runs from the worktree it lives in, with that worktree's
# environment (synced from its uv.lock) and the main checkout's .env (linked).
set -euo pipefail
cd "$(dirname "$0")/../.."
set -a
. ./.env
set +a
exec ./.venv/bin/gridcast live-worker --mode "${GRIDCAST_LIVE_MODE:-feeds}"
