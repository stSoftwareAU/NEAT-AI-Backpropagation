#!/usr/bin/env bash
# Tests for scripts/check-push-job-isolation.sh (issue #258).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CHECKER="$SCRIPT_DIR/check-push-job-isolation.sh"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

PASSED=0
FAILED=0

# expect_exit DESCRIPTION EXPECTED_CODE WORKFLOWS_DIR [NEEDLE]
expect_exit() {
  local description="$1" expected="$2" workflows="$3" needle="${4:-}"
  local output status=0
  output="$("$CHECKER" "$workflows" 2>&1)" || status=$?
  if [[ "$status" -eq "$expected" && "$output" == *"$needle"* ]]; then
    echo "OK   $description"
    PASSED=$((PASSED + 1))
  else
    echo "FAIL $description: expected exit $expected and '$needle', got $status" >&2
    printf '%s\n' "$output" >&2
    FAILED=$((FAILED + 1))
  fi
}

# write_workflow NAME (body on stdin) → its workflows directory
write_workflow() {
  mkdir -p "$WORK_DIR/$1"
  cat >"$WORK_DIR/$1/sync.yml"
  printf '%s' "$WORK_DIR/$1"
}

expect_exit "accepts the committed workflows" 0 "$REPO_ROOT/.github/workflows"

split="$(write_workflow split <<'YAML'
permissions:
  contents: read
jobs:
  sync:
    steps:
      - run: ./scripts/family-pins.sh
  push:
    needs: sync
    permissions:
      contents: read
    steps:
      - uses: stSoftwareAU/NEAT-AI-core/.github/actions/bot-push@6cecdd36dbd6706e423c9ab640fc34e14858c074
        with:
          app-private-key: ${{ secrets.ACTIONS_PUSH_APP_PRIVATE_KEY }}
YAML
)"
expect_exit "accepts scripts and push in separate jobs" 0 "$split"

job_grant="$(write_workflow job-grant <<'YAML'
permissions:
  contents: read
jobs:
  sync:
    permissions:
      contents: write
    steps:
      - run: ./scripts/family-pins.sh
YAML
)"
expect_exit "rejects a script in a job that can write" 1 "$job_grant" "sync"

inherited="$(write_workflow inherited <<'YAML'
permissions:
  contents: write
jobs:
  format:
    steps:
      - run: |
          cargo update -p neat-core
YAML
)"
expect_exit "rejects a script in a job that inherits write access" 1 "$inherited" "format"

secret="$(write_workflow secret <<'YAML'
permissions:
  contents: read
jobs:
  bump:
    steps:
      - run: ./scripts/auto-version.sh
      - uses: stSoftwareAU/NEAT-AI-core/.github/actions/bot-push@6cecdd36dbd6706e423c9ab640fc34e14858c074
        with:
          app-private-key: ${{ secrets.ACTIONS_PUSH_APP_PRIVATE_KEY }}
YAML
)"
expect_exit "rejects a script in a job given a push secret" 1 "$secret" "bump"

own_push="$(write_workflow own-push <<'YAML'
permissions:
  contents: read
jobs:
  push:
    permissions:
      contents: write
    steps:
      - run: git -c core.hooksPath=/dev/null push origin "HEAD:$PR_HEAD_REF"
YAML
)"
expect_exit "rejects a workflow that pushes by itself" 1 "$own_push" "bot-push"

own_mint="$(write_workflow own-mint <<'YAML'
permissions:
  contents: read
jobs:
  push:
    steps:
      - uses: actions/create-github-app-token@bcd2ba49218906704ab6c1aa796996da409d3eb1 # v3
YAML
)"
expect_exit "rejects a workflow that mints its own push token" 1 "$own_mint" "bot-push"

mkdir "$WORK_DIR/empty"
expect_exit "an empty workflows directory is not a pass" 2 "$WORK_DIR/empty"

echo "check-push-job-isolation tests: $PASSED passed, $FAILED failed"
if [[ "$FAILED" -ne 0 ]]; then
  exit 1
fi
