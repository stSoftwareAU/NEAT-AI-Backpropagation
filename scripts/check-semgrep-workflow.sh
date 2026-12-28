#!/usr/bin/env bash
# Validate the Semgrep SAST scanning workflow (Issue #43).
#
# CodeQL reads this crate's Rust with GitHub's own query packs; Semgrep reads
# the same tree with a second, independently maintained rule set, including the
# shell and workflow YAML CodeQL's Rust analysis never looks at. A SAST job is
# only worth having if a finding actually blocks the merge, so the workflow
# must:
#   1. Run on `pull_request` events covering the default branch (`Develop`),
#      so a finding is raised before the code reaches a branch anyone pulls.
#   2. Scan through NEAT-AI-core's shared Semgrep action at a 40-character
#      commit SHA (NEAT-AI-core#1106). The Semgrep version and digest, the rule
#      set and failing on a crashed scan live there, so core checks them.
#   3. Keep the verdict blocking: no `continue-on-error: true`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKFLOW="${1:-$REPO_ROOT/.github/workflows/semgrep.yml}"
EXIT_CODE=0

usage() {
  cat <<'EOF'
Usage: check-semgrep-workflow.sh [WORKFLOW_PATH]

Exits 0 when the workflow satisfies every rule listed in the script header,
1 when a rule is broken, and 2 when the workflow cannot be read.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ ! -f "$WORKFLOW" ]]; then
  echo "FAIL: Semgrep workflow not found: $WORKFLOW" >&2
  echo "      Pull requests get no SAST scan — commit .github/workflows/semgrep.yml" >&2
  exit 2
fi

ok() { echo "OK   $WORKFLOW: $*"; }
fail() {
  echo "FAIL $WORKFLOW: $*" >&2
  EXIT_CODE=1
}

# 1. Pull-request trigger covering the default branch.
if grep -qE '^[[:space:]]*pull_request:' "$WORKFLOW"; then
  # Either an explicit `Develop` entry or a `*` wildcard covers the default
  # branch; a list naming only other branches does not.
  if grep -qE '^[[:space:]]*branches:.*(Develop|\*)' "$WORKFLOW" ||
    grep -qE '^[[:space:]]*-[[:space:]]*["'\'']?(Develop|\*)["'\'']?[[:space:]]*$' "$WORKFLOW"; then
    ok "pull_request trigger covers the Develop default branch"
  else
    fail "pull_request trigger does not cover Develop — PRs onto the default branch would go unscanned"
  fi
else
  fail "no pull_request trigger — a finding would only surface after merge"
fi

# 2. The shared action, at a commit SHA. Any SHA passes, so a Dependabot bump
#    of the pin needs no change here.
ACTION='stSoftwareAU/NEAT-AI-core/.github/actions/semgrep'
if grep -qE "^[[:space:]]*(-[[:space:]]*)?uses:[[:space:]]*${ACTION//./\\.}@[0-9a-f]{40}([[:space:]]+#.*)?[[:space:]]*\$" "$WORKFLOW"; then
  ok "the scan runs through $ACTION at a commit SHA"
else
  fail "no step 'uses: $ACTION@<40-character commit SHA>' — the job would report green without the family's scan"
fi

# 3. The scan's verdict reaches the runner.
if grep -qE '^[[:space:]]*continue-on-error:[[:space:]]*true' "$WORKFLOW"; then
  fail "continue-on-error: true — the job's failures would not block the merge"
fi

exit "$EXIT_CODE"
