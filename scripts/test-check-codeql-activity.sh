#!/usr/bin/env bash
# Tests for scripts/check-codeql-activity.sh (Issue #293).
#
# A fake `gh` on PATH answers the two API endpoints from fixture files, so no
# network access and no `gh` authentication are needed. Run timestamps are
# relative to now, with an hour of margin either side of the age limit.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHECKER="$SCRIPT_DIR/check-codeql-activity.sh"
WORK_DIR="$(mktemp -d)"
BIN_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR" "$BIN_DIR"' EXIT

PASSED=0
FAILED=0

if [[ ! -x "$CHECKER" ]]; then
  echo "FAIL: checker not found or not executable: $CHECKER" >&2
  exit 2
fi

cat >"$BIN_DIR/gh" <<'GH'
#!/usr/bin/env bash
base="repos/OWNER/REPO/actions/workflows/codeql.yml"
file=""
case "${2:-}" in
  "$base") file="$FAKE_GH_DIR/workflow.json" ;;
  "$base/runs?branch=Develop&per_page=100") file="$FAKE_GH_DIR/runs.json" ;;
esac
if [[ "${1:-}" == "api" && -n "$file" && -f "$file" ]]; then
  cat "$file"
  exit 0
fi
echo '{"message":"Not Found","documentation_url":"https://docs.github.com/rest/actions/workflows#get-a-workflow","status":"404"}'
echo 'gh: Not Found (HTTP 404)' >&2
exit 1
GH
chmod +x "$BIN_DIR/gh"

# ago HOURS → an API-style UTC timestamp that many hours before now.
ago() {
  python3 -c 'import datetime, sys
now = datetime.datetime.now(datetime.timezone.utc)
then = now - datetime.timedelta(hours=int(sys.argv[1]))
print(then.strftime("%Y-%m-%dT%H:%M:%SZ"))' "$1"
}

workflow() {
  printf '{"id":333894522,"name":"CodeQL","path":".github/workflows/codeql.yml","state":"%s","updated_at":"2027-01-02T12:55:46.000Z"}' "$1"
}

# run EVENT CREATED_AT [CONCLUSION]
run() {
  printf '{"id":53300351525,"event":"%s","status":"completed","conclusion":"%s","created_at":"%s","head_branch":"Develop"}' \
    "$1" "${3:-success}" "$2"
}

# runs [RUN_JSON...]
runs() {
  local joined="" item
  for item in "$@"; do
    joined="${joined:+$joined,}$item"
  done
  printf '{"total_count":71,"workflow_runs":[%s]}' "$joined"
}

# fixture NAME WORKFLOW_JSON RUNS_JSON → echoes the fixture directory.
# An empty payload leaves the file out, so the fake `gh` answers 404.
fixture() {
  local dir="$WORK_DIR/$1"
  mkdir -p "$dir"
  if [[ -n "$2" ]]; then printf '%s\n' "$2" >"$dir/workflow.json"; fi
  if [[ -n "$3" ]]; then printf '%s\n' "$3" >"$dir/runs.json"; fi
  printf '%s' "$dir"
}

report_fail() {
  echo "FAIL $1" >&2
  printf '%s\n' "$2" >&2
  FAILED=$((FAILED + 1))
}

# expect_exit DESCRIPTION EXPECTED_CODE FIXTURE_DIR [NEEDLE...]
# A needle starting with `!` must be absent from the output.
expect_exit() {
  local description="$1" expected="$2" dir="$3"
  shift 3
  local output status=0 needle
  output="$(PATH="$BIN_DIR:$PATH" FAKE_GH_DIR="$dir" \
    CODEQL_ACTIVITY_REPO="OWNER/REPO" "$CHECKER" 2>&1)" || status=$?
  if [[ "$status" -ne "$expected" ]]; then
    report_fail "$description: expected exit $expected, got $status" "$output"
    return
  fi
  for needle in "$@"; do
    if [[ "$needle" == '!'* ]]; then
      if [[ "$output" == *"${needle#?}"* ]]; then
        report_fail "$description: output should not mention '${needle#?}'" "$output"
        return
      fi
    elif [[ "$output" != *"$needle"* ]]; then
      report_fail "$description: output did not mention '$needle'" "$output"
      return
    fi
  done
  echo "OK   $description"
  PASSED=$((PASSED + 1))
}

ENABLE="gh workflow enable codeql.yml -R OWNER/REPO"
DISPATCH="gh workflow run codeql.yml -R OWNER/REPO --ref Develop"

active="$(workflow active)"
recent="$(ago 1)"
old="$(ago 2000)"
fault_time="2026-09-27T05:23:02Z"

expect_exit "accepts an active workflow with a recent run" 0 \
  "$(fixture ok "$active" "$(runs "$(run workflow_dispatch "$recent")")")" \
  "is active" "OK"
expect_exit "accepts a run 7 days 23 hours old" 0 \
  "$(fixture under "$active" "$(runs "$(run schedule "$(ago 191)")")")" "OK"
stale="$(ago 193)"
expect_exit "rejects a run 8 days 1 hour old" 1 \
  "$(fixture over "$active" "$(runs "$(run schedule "$stale")")")" \
  "$stale" "8.0 days old" "$DISPATCH"
expect_exit "rejects a manually disabled workflow" 1 \
  "$(fixture manual "$(workflow disabled_manually)" "$(runs "$(run push "$recent")")")" \
  "disabled_manually" "$ENABLE" '!the limit is' "!$DISPATCH"
expect_exit "rejects a workflow disabled for inactivity" 1 \
  "$(fixture inactivity "$(workflow disabled_inactivity)" "$(runs "$(run push "$recent")")")" \
  "disabled_inactivity" "$ENABLE"
expect_exit "reports both halves of the issue #293 fault" 1 \
  "$(fixture fault "$(workflow disabled_manually)" "$(runs "$(run push "$fault_time")")")" \
  "disabled_manually" "$ENABLE" "$fault_time" "days old" "$DISPATCH"
expect_exit "rejects a workflow with no Develop run" 1 \
  "$(fixture none "$active" "$(runs)")" "no Develop run" "$DISPATCH"
expect_exit "ignores a recent pull_request run" 1 \
  "$(fixture pr "$active" "$(runs "$(run pull_request "$recent")" "$(run push "$old")")")" \
  "$old" "$DISPATCH"
expect_exit "takes the newest run whatever the order" 0 \
  "$(fixture order "$active" "$(runs "$(run push "$old")" "$(run schedule "$recent")")")" "OK"
expect_exit "does not judge a run's conclusion" 0 \
  "$(fixture failed "$active" "$(runs "$(run push "$recent" failure)")")" "OK"

good_runs="$(runs "$(run push "$recent")")"
expect_exit "reports a missing state with exit 2" 2 \
  "$(fixture no-state '{"id":1}' "$good_runs")" "'state'"
expect_exit "reports missing workflow_runs with exit 2" 2 \
  "$(fixture no-runs "$active" '{"total_count":0}')" "'workflow_runs'"
expect_exit "reports a run without created_at with exit 2" 2 \
  "$(fixture no-created "$active" "$(runs '{"event":"push"}')")" "'created_at'"
expect_exit "reports a run without event with exit 2" 2 \
  "$(fixture no-event "$active" "$(runs "{\"created_at\":\"$recent\"}")")" "'event'"
expect_exit "reports a bad timestamp with exit 2" 2 \
  "$(fixture bad-time "$active" "$(runs "$(run push yesterday)")")" \
  "'created_at'" "yesterday"
expect_exit "reports invalid JSON with exit 2" 2 \
  "$(fixture bad-json "$active" '{ not json')" "not valid JSON"
expect_exit "reports a failed workflow call with its cause" 2 \
  "$(fixture gh-workflow "" "$good_runs")" "could not read the workflow" "HTTP 404"
expect_exit "reports a failed runs call with its cause" 2 \
  "$(fixture gh-runs "$active" "")" "could not read the Develop runs" "HTTP 404"

status=0
output="$(PATH="$BIN_DIR:$PATH" "$CHECKER" surplus 2>&1)" || status=$?
if [[ "$status" -eq 2 && "$output" == *"Usage:"* ]]; then
  echo "OK   rejects an unexpected argument"
  PASSED=$((PASSED + 1))
else
  report_fail "rejects an unexpected argument: got exit $status" "$output"
fi

echo "check-codeql-activity tests: $PASSED passed, $FAILED failed"
if [[ "$FAILED" -ne 0 ]]; then
  exit 1
fi
