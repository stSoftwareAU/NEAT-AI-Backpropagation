#!/usr/bin/env bash
# WHAT-tests for crate version no-downgrade (Issue #87).
#
# Covers:
#   * behind  → fail
#   * equal   → pass
#   * ahead   → pass
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHECKER="$SCRIPT_DIR/check-crate-version-no-downgrade.sh"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

PASSED=0
FAILED=0

if [[ ! -x "$CHECKER" ]]; then
  echo "FAIL: checker not found or not executable: $CHECKER" >&2
  exit 2
fi

# expect_exit DESCRIPTION EXPECTED_CODE COMMAND...
expect_exit() {
  local description="$1" expected="$2"
  shift 2
  local output status=0
  output="$("$@" 2>&1)" || status=$?
  if [[ "$status" -ne "$expected" ]]; then
    echo "FAIL $description: expected exit $expected, got $status" >&2
    printf '%s\n' "$output" >&2
    FAILED=$((FAILED + 1))
    return
  fi
  echo "OK   $description"
  PASSED=$((PASSED + 1))
}

# One checker case per row: BASE|HEAD|EXPECTED EXIT|DESCRIPTION. `|` separates
# for the same reason as the build-affecting-paths table — a description may carry any
# punctuation. Expected exit 0 = the head version is acceptable, 1 = it is a
# downgrade the checker must refuse.
CHECKER_CASES=$(
  cat <<'EOF'
0.1.18|0.1.17|1|behind fails
0.1.18|0.1.18|0|equal passes
0.1.18|0.1.19|0|ahead passes
0.2.0|0.1.99|1|minor-behind fails (sort -V)
EOF
)

SAW_PASS_CASE=0
SAW_FAIL_CASE=0
while IFS= read -r row; do
  IFS='|' read -r base head expected description <<<"$row"
  if [[ -z "$base" || -z "$head" || -z "$expected" || -z "$description" ]]; then
    echo "FAIL: malformed case row: '$row'" >&2
    exit 2
  fi
  expect_exit "checker: $description" "$expected" \
    "$CHECKER" --base-version "$base" --head-version "$head"
  if [[ "$expected" -eq 0 ]]; then
    SAW_PASS_CASE=1
  else
    SAW_FAIL_CASE=1
  fi
done <<<"$CHECKER_CASES"

# An emptied or mis-parsed table would otherwise run no cases and still report
# a pass, so both sides of the checker's contract must have been exercised.
if [[ "$SAW_PASS_CASE" -eq 1 && "$SAW_FAIL_CASE" -eq 1 ]]; then
  echo "OK   checker: both accept and reject cases ran"
  PASSED=$((PASSED + 1))
else
  echo "FAIL: checker case table exercised only one side of the contract" >&2
  FAILED=$((FAILED + 1))
fi

# Issue #177: the crate version comes from `[package]`, not the first
# `version =` line in the file. A `[dependencies.<x>]` table ahead of
# `[package]` used to be read as the crate version on both sides.
SCOPED="$WORK_DIR/scoped"
mkdir -p "$SCOPED/backpropagation/src" "$SCOPED/scripts"
cp "$CHECKER" "$SCRIPT_DIR/crate-version.sh" "$SCRIPT_DIR/runlib.sh" "$SCOPED/scripts/"
cd "$SCOPED"
git init -q -b Develop
git config user.name "test"
git config user.email "test@example.com"
cat >backpropagation/Cargo.toml <<'EOF'
[dependencies.serde]
version = "9.9.9"

[package]
name = "neat_ai_backpropagation"
version = "0.1.10"
edition = "2021"
EOF
echo '// stub' >backpropagation/src/lib.rs
git add backpropagation
git commit -q -m "base Develop 0.1.10, dependency table first"

git checkout -q -b behind-scoped
sed -i.bak 's/version = "0.1.10"/version = "0.1.9"/' backpropagation/Cargo.toml
rm -f backpropagation/Cargo.toml.bak
git add backpropagation/Cargo.toml
git commit -q -m "take older version behind a dependency table"
expect_exit "checker: [package] version read past a dependency table" 1 \
  "$SCOPED/scripts/check-crate-version-no-downgrade.sh" --base-ref Develop

echo
echo "Passed: $PASSED  Failed: $FAILED"
if [[ "$FAILED" -ne 0 ]]; then
  exit 1
fi
exit 0
