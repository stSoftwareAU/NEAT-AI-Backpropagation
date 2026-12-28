#!/usr/bin/env bash
# Fail when a workflow job both runs a script and holds a push credential
# (issue #258), or pushes without NEAT-AI-core's shared action.
#
# Family Sync refreshes scripts from NEAT-AI-core `Develop` before anyone in
# this repository has reviewed them, and the version bump and auto-format jobs
# run those copies. A job that can also push, or that is given a secret, would
# hand both to that code. So scripts run in a job with read-only access, and a
# second job commits the patch it hands over.
#
# A job "runs a script" when a line of it starts `./scripts/` or `cargo`, and
# "holds a push credential" when it, or the workflow's default permissions,
# grants `contents: write`, or when it names one of the push secrets.
#
# Also fail when a workflow pushes, or mints a push token, itself. The one push
# recipe is NEAT-AI-core's `bot-push` action (NEAT-AI-core#1105); a second copy
# would miss its fixes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKFLOWS_DIR="${1:-$REPO_ROOT/.github/workflows}"
EXIT_CODE=0

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Usage: check-push-job-isolation.sh [WORKFLOWS_DIR]"
  exit 0
fi

if [[ ! -d "$WORKFLOWS_DIR" ]]; then
  echo "FAIL: workflows directory not found: $WORKFLOWS_DIR" >&2
  exit 2
fi

# Names of the jobs in workflow $1 that break the rule, one per line.
exposed_jobs() {
  awk '
    function report() { if (job != "" && runs && pushes) print job }
    /^[[:space:]]*#/ { next }
    /^permissions:[[:space:]]*write-all/ { default_write = 1 }
    /^jobs:/ { in_jobs = 1; next }
    !in_jobs && /^[[:space:]]+contents:[[:space:]]*write/ { default_write = 1 }
    !in_jobs { next }
    /^  [A-Za-z0-9_-]+:[[:space:]]*$/ {
      report()
      job = $1
      sub(/:$/, "", job)
      runs = 0
      pushes = default_write
      next
    }
    /^    permissions:[[:space:]]*$/ { pushes = 0 }
    /(^|[[:space:]])(\.\/scripts\/|cargo[[:space:]])/ { runs = 1 }
    /contents:[[:space:]]*write|write-all/ { granted[job] = 1 }
    /secrets\.(ACTIONS_PUSH|GITHUB_TOKEN)/ { granted[job] = 1 }
    { if (granted[job]) pushes = 1 }
    END { report() }
  ' "$1"
}

CHECKED=0
shopt -s nullglob
for workflow in "$WORKFLOWS_DIR"/*.yml "$WORKFLOWS_DIR"/*.yaml; do
  CHECKED=$((CHECKED + 1))
  exposed="$(exposed_jobs "$workflow")"
  if [[ -n "$exposed" ]]; then
    echo "FAIL $workflow: job(s) run a script while holding a push credential: ${exposed//$'\n'/, } — run it with contents: read and hand the push job a patch (issue #258)" >&2
    EXIT_CODE=1
  fi
  if grep -vE '^[[:space:]]*#' "$workflow" |
    grep -E 'actions/create-github-app-token@|(^|[[:space:]])git([[:space:]]+-[^[:space:]]+([[:space:]]+[^-[:space:]][^[:space:]]*)?)*[[:space:]]+push([[:space:]]|$)' >/dev/null; then
    echo "FAIL $workflow: pushes, or mints a push token, itself — use stSoftwareAU/NEAT-AI-core/.github/actions/bot-push (NEAT-AI-core#1105)" >&2
    EXIT_CODE=1
  fi
done
shopt -u nullglob

if [[ "$CHECKED" -eq 0 ]]; then
  echo "FAIL: no workflow found in $WORKFLOWS_DIR" >&2
  exit 2
fi
if [[ "$EXIT_CODE" -eq 0 ]]; then
  echo "OK   no job in $CHECKED workflow(s) both runs a script and holds a push credential, or pushes by itself"
fi
exit "$EXIT_CODE"
