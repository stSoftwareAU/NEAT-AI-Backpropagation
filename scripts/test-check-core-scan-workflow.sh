#!/usr/bin/env bash
# Tests for scripts/check-core-scan-workflow.sh (Issues #42 and #43). Every case
# runs once for each scan.
#
# Each case writes a fixture workflow to a temporary directory, runs the real
# checker against it, and asserts the exit code (and, where it matters, that
# the failure names the rule that broke).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHECKER="$SCRIPT_DIR/check-core-scan-workflow.sh"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

PASSED=0
FAILED=0

if [[ ! -x "$CHECKER" ]]; then
  echo "FAIL: checker not found or not executable: $CHECKER" >&2
  exit 2
fi

# write_workflow NAME <<'YAML' … YAML  → echoes the fixture path.
write_workflow() {
  local path="$WORK_DIR/$1.yml"
  cat >"$path"
  printf '%s' "$path"
}

# expect_exit DESCRIPTION EXPECTED_CODE WORKFLOW_PATH [EXPECTED_OUTPUT_SUBSTRING]
expect_exit() {
  local description="$1" expected="$2" workflow="$3" needle="${4:-}"
  local output status=0
  output="$("$CHECKER" "$SCAN" "$workflow" 2>&1)" || status=$?
  if [[ "$status" -ne "$expected" ]]; then
    echo "FAIL $SCAN: $description: expected exit $expected, got $status" >&2
    printf '%s\n' "$output" >&2
    FAILED=$((FAILED + 1))
    return
  fi
  if [[ -n "$needle" && "$output" != *"$needle"* ]]; then
    echo "FAIL $SCAN: $description: output did not mention '$needle'" >&2
    printf '%s\n' "$output" >&2
    FAILED=$((FAILED + 1))
    return
  fi
  echo "OK   $SCAN: $description"
  PASSED=$((PASSED + 1))
}

SHA='02b576d512f8c638f9839d4ab398fdd2267a1e5b'

# workflow NAME BRANCHES USES [EXTRA_JOB_LINE] → echoes the fixture path.
workflow() {
  write_workflow "$1" <<YAML
name: Scan
on:
  pull_request:
    branches: $2
permissions:
  contents: read
jobs:
  scan:
    runs-on: ubuntu-latest
${4:-    timeout-minutes: 20}
    steps:
      - uses: $3
YAML
}

# A workflow with no pull_request trigger → echoes the fixture path.
no_pr() {
  write_workflow no-pr <<YAML
name: Scan
on:
  push:
    branches: [Develop]
jobs:
  scan:
    runs-on: ubuntu-latest
    steps:
      - uses: $ACTION@$SHA
YAML
}

for SCAN in gitleaks semgrep; do
  ACTION="stSoftwareAU/NEAT-AI-core/.github/actions/$SCAN"
  expect_exit "accepts the committed workflow" 0 \
    "$SCRIPT_DIR/../.github/workflows/$SCAN.yml"
  expect_exit "accepts the shared action at a commit SHA" 0 \
    "$(workflow valid '[Develop]' "$ACTION@$SHA  # v0.48.5")"
  # A Dependabot bump writes another SHA; the checker must not need an edit too.
  expect_exit "accepts another commit SHA and wildcard base branches" 0 \
    "$(workflow bumped '["*"]' "$ACTION@${SHA//0/f}")"

  expect_exit "reports a missing workflow with exit 2" 2 \
    "$WORK_DIR/absent.yml" "not found"

  expect_exit "rejects a workflow with no pull_request trigger" 1 "$(no_pr)" "pull_request"
  expect_exit "rejects a pull_request trigger that skips the default branch" 1 \
    "$(workflow wrong-branch '[main]' "$ACTION@$SHA")" "does not cover Develop"

  expect_exit "rejects a workflow that never runs the shared scan" 1 \
    "$(workflow no-scan '[Develop]' "actions/checkout@$SHA")" "commit SHA"
  expect_exit "rejects the shared action at a movable tag" 1 \
    "$(workflow tag '[Develop]' "$ACTION@v0.48.5")" "commit SHA"
  expect_exit "rejects the shared action at a branch" 1 \
    "$(workflow branch '[Develop]' "$ACTION@Develop")" "commit SHA"
  expect_exit "rejects a commented-out scan" 1 \
    "$(workflow commented '[Develop]' "actions/checkout@$SHA
        # - uses: $ACTION@$SHA")" "commit SHA"
  expect_exit "rejects continue-on-error, which lets a finding merge" 1 \
    "$(workflow continue-on-error '[Develop]' "$ACTION@$SHA" '    continue-on-error: true')" \
    "continue-on-error"

  expect_exit "rejects another shared action" 1 \
    "$(workflow other '[Develop]' "stSoftwareAU/NEAT-AI-core/.github/actions/markdown-lint@$SHA")" "commit SHA"
done

echo "check-core-scan-workflow tests: $PASSED passed, $FAILED failed"
if [[ "$FAILED" -ne 0 ]]; then
  exit 1
fi
