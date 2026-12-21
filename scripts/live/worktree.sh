#!/bin/bash
# M7 step 4: create the live worker's git worktree at a commit, or move it there, and sync its
# environment from that commit's uv.lock (docs/plans/m7_plan.md §1, "Decided in step 3").
# Refuses uncommitted changes, in this checkout or in the worktree. If the agent is loaded,
# it is restarted, so the worker runs the new commit.
#   usage: worktree.sh WORKTREE [COMMIT] [AGENT_LABEL]
set -euo pipefail
wt="$1"
commit="${2:-HEAD}"
label="${3:-}"
repo="$(git rev-parse --show-toplevel)"
if [ -n "$(git -C "$repo" status --porcelain --untracked-files=no)" ]; then
    echo "REFUSED: $repo has uncommitted changes" >&2
    exit 1
fi
sha="$(git -C "$repo" rev-parse --verify "${commit}^{commit}")"
if [ -e "$wt" ]; then
    if [ -n "$(git -C "$wt" status --porcelain --untracked-files=no)" ]; then
        echo "REFUSED: the worktree $wt has uncommitted changes" >&2
        exit 1
    fi
    git -C "$wt" checkout --quiet --detach "$sha"
else
    git -C "$repo" worktree add --detach "$wt" "$sha"
fi
ln -sfn "$repo/.env" "$wt/.env"
# the default groups, as in the checkout where O2 passed: the same environment, not a slimmer one
(cd "$wt" && uv sync --frozen --quiet)
echo "worktree $wt at $(git -C "$wt" rev-parse --short HEAD)"
if [ -n "$label" ] && launchctl print "gui/$(id -u)/$label" >/dev/null 2>&1; then
    launchctl kickstart -k "gui/$(id -u)/$label"
    echo "restarted the agent $label"
fi
