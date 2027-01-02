#!/usr/bin/env bash
# Check that CodeQL is switched on and still running (Issue #293).
#
# A workflow can be disabled in the repository's Actions settings without any
# file changing, so this checker asks the GitHub API:
#
#   1. codeql.yml's `state` is `active`.
#   2. Its newest `Develop` run, pull-request runs excluded (a fork's branch can
#      also be called `Develop`), is no more than 8 days old: the weekly
#      schedule plus a day for GitHub starting a scheduled run late.
#
# A run's conclusion is deliberately not judged — a failed run is already red on
# Develop, and judging it here would block the very pull request that repairs
# the workflow.
#
# Usage:
#   ./scripts/check-codeql-activity.sh
#
# Exit codes: 0 policy satisfied, 1 policy broken, 2 the API could not be read.
set -euo pipefail

REPO="${CODEQL_ACTIVITY_REPO:-stSoftwareAU/NEAT-AI-Backpropagation}"

usage() {
  cat <<'USAGE'
Usage: check-codeql-activity.sh

Reads the CodeQL workflow's state and `Develop` runs with `gh`.

Exits 0 when the workflow is active and has run recently, 1 when it is not,
and 2 when the answer cannot be read.

Environment:
  CODEQL_ACTIVITY_REPO  owner/repo to query  (default stSoftwareAU/NEAT-AI-Backpropagation)
USAGE
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ "$#" -ne 0 ]]; then
  usage >&2
  exit 2
fi

if ! command -v python3 &>/dev/null; then
  echo "FAIL: python3 is required to parse the CodeQL workflow's state" >&2
  exit 2
fi

if ! command -v gh &>/dev/null; then
  echo "FAIL: gh is required to read the CodeQL workflow — install: https://cli.github.com" >&2
  exit 2
fi

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

# fetch DESCRIPTION ENDPOINT OUTPUT_FILE
fetch() {
  if ! gh api "$2" >"$3" 2>"$WORK_DIR/gh.err"; then
    echo "FAIL: could not read $1 for $REPO" >&2
    sed 's/^/      /' "$WORK_DIR/gh.err" >&2
    exit 2
  fi
}

fetch "the workflow codeql.yml" \
  "repos/$REPO/actions/workflows/codeql.yml" "$WORK_DIR/workflow.json"
fetch "the Develop runs of codeql.yml" \
  "repos/$REPO/actions/workflows/codeql.yml/runs?branch=Develop&per_page=100" \
  "$WORK_DIR/runs.json"

python3 - "$WORK_DIR/workflow.json" "$WORK_DIR/runs.json" "$REPO" <<'PY'
"""Judge the CodeQL workflow's state and the age of its newest Develop run."""
import datetime
import json
import sys

workflow_path, runs_path, repo = sys.argv[1:4]
MAX_AGE_DAYS = 8

exit_code = 0


def ok(message):
    print("OK   {}: {}".format(repo, message))


def fail(message, repair):
    global exit_code
    print("FAIL {}: {}".format(repo, message), file=sys.stderr)
    print("     repair (needs write access): {}".format(repair), file=sys.stderr)
    exit_code = 1


def unreadable(message):
    print("FAIL {}: {}".format(repo, message), file=sys.stderr)
    sys.exit(2)


def load(path, what):
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError) as error:
        unreadable("{} is not valid JSON — {}".format(what, error))
    if not isinstance(payload, dict):
        unreadable("{} is not a JSON object".format(what))
    return payload


state = load(workflow_path, "the workflow payload").get("state")
if not isinstance(state, str):
    unreadable("the workflow payload has no string 'state'")

runs = load(runs_path, "the runs payload").get("workflow_runs")
if not isinstance(runs, list):
    unreadable("the runs payload has no list 'workflow_runs'")

created = []
for run in runs:
    for field in ("event", "created_at"):
        if not isinstance(run, dict) or not isinstance(run.get(field), str):
            unreadable("a workflow run has no string '{}'".format(field))
    try:
        moment = datetime.datetime.strptime(run["created_at"], "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        unreadable(
            "a workflow run has an unparsable 'created_at': {}".format(
                run["created_at"]
            )
        )
    if run["event"] != "pull_request":
        created.append(
            (moment.replace(tzinfo=datetime.timezone.utc), run["created_at"])
        )

# 1. The workflow is switched on.
if state == "active":
    ok("codeql.yml is active")
else:
    fail(
        "codeql.yml is not enabled — its state is '{}'".format(state),
        "gh workflow enable codeql.yml -R {}".format(repo),
    )

# 2. It has run on Develop recently.
dispatch = "gh workflow run codeql.yml -R {} --ref Develop".format(repo)
if not created:
    fail("codeql.yml has no Develop run (pull-request runs excluded)", dispatch)
else:
    newest, stamp = max(created)
    age = datetime.datetime.now(datetime.timezone.utc) - newest
    message = "the newest Develop run of codeql.yml ({}) is {:.1f} days old".format(
        stamp, age.total_seconds() / 86400
    )
    if age > datetime.timedelta(days=MAX_AGE_DAYS):
        fail("{}; the limit is {}".format(message, MAX_AGE_DAYS), dispatch)
    else:
        ok(message)

sys.exit(exit_code)
PY
