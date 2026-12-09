#!/usr/bin/env bash
# Local gate — mirrors `.github/workflows/ci.yml` quality checks.
set -euo pipefail

if [ -f "$HOME/.cargo/env" ]; then
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env"
fi

# The outer owner keeps Cargo scratch alive through the entire command, even
# when this script installs its own EXIT trap for reports or temporary data.
CLEANUP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/." && pwd -P)"
if [[ "${NEAT_CARGO_CLEANUP_ROOT:-}" != "$CLEANUP_ROOT" && "${1:-}" != --help && "${1:-}" != -h ]]; then
  exec bash "$CLEANUP_ROOT/scripts/cargo-build-cleanup.sh" "$CLEANUP_ROOT" -- bash "${BASH_SOURCE[0]}" "$@"
fi

export RUSTFLAGS="-D warnings"

python3 scripts/test_cargo_cleanup.py

echo "Pre-deployment Quality Check (NEAT-AI-Backpropagation)"
echo "====================================================="

echo "Checking bash script syntax..."
find . -name "*.sh" -type f -not -path "./target/*" -not -path "./.git/*" -exec bash -n {} \;

echo "Running shellcheck on bash scripts..."
if ! command -v shellcheck &>/dev/null; then
  echo "shellcheck is required — install: https://github.com/koalaman/shellcheck#installing"
  exit 1
fi
SHELLCHECK_FAILED=0
while IFS= read -r script; do
  echo "  shellcheck: $script"
  if ! shellcheck -x -s bash "$script"; then
    SHELLCHECK_FAILED=1
  fi
done < <(find . -name "*.sh" -type f -not -path "./target/*" -not -path "./.git/*")
if [[ "$SHELLCHECK_FAILED" -ne 0 ]]; then
  echo "shellcheck: FAILED"
  exit 1
fi
echo "shellcheck: all scripts passed"

echo "Validating auto-format PR workflow..."
./scripts/test-check-auto-format-workflow.sh
./scripts/check-auto-format-workflow.sh

echo "Validating version-increment PR workflow (runlib contract)..."
./scripts/test-check-version-increment-workflow.sh
./scripts/check-version-increment-workflow.sh

echo "Validating the shared push-branch-changes composite action (issue #164)..."
./scripts/test-push-branch-changes-action.sh
./scripts/test-check-push-branch-changes-action.sh
./scripts/check-push-branch-changes-action.sh

echo "Validating the family-sync workflow that keeps the copied helpers canonical..."
./scripts/test-check-family-sync-workflow.sh
./scripts/check-family-sync-workflow.sh

echo "Validating the canonical-copies drift gate..."
./scripts/test-check-canonical-copies.sh

# Reads NEAT-AI-core Develop over https, falling back — loudly — to a sibling
# checkout. Neither reachable is exit 2, never a pass.
echo "Gating on drift from the canonical NEAT-AI-core copies..."
./scripts/check-canonical-copies.sh

echo "Validating every build-affecting change bumps the crate version (issue #95)..."
./scripts/test-bump-backpropagation-version.sh

echo "Validating crate version never downgrades vs Develop (issue #87)..."
./scripts/test-check-crate-version-no-downgrade.sh
./scripts/check-crate-version-no-downgrade.sh

echo "Linting GitHub Actions workflows (actionlint)..."
if ! command -v actionlint &>/dev/null; then
  echo "actionlint is required — install: https://github.com/rhysd/actionlint/blob/main/docs/install.md"
  exit 1
fi
actionlint -no-color

echo "Validating the actionlint workflow-lint gate..."
./scripts/test-check-actionlint-gate.sh
./scripts/check-actionlint-gate.sh

echo "Validating CodeQL code-scanning workflow..."
./scripts/test-check-codeql-workflow.sh
./scripts/check-codeql-workflow.sh

echo "Validating Gitleaks secrets-detection workflow..."
./scripts/test-check-gitleaks-workflow.sh
./scripts/check-gitleaks-workflow.sh

echo "Validating Semgrep SAST scanning workflow..."
./scripts/test-check-semgrep-workflow.sh
./scripts/check-semgrep-workflow.sh

echo "Validating Markdown Lint workflow..."
./scripts/test-check-markdown-lint-workflow.sh
./scripts/check-markdown-lint-workflow.sh

echo "Validating confirmed cross-repo defects stay durably recorded (issue #140)..."
./scripts/test-check-cross-repo-defect-record.sh
./scripts/check-cross-repo-defect-record.sh

echo "Validating no public file references a private repository (issue #171)..."
./scripts/test-check-no-private-repo-references.sh
./scripts/check-no-private-repo-references.sh

echo "Validating Renovate dependency-update config..."
./scripts/test-check-renovate-config.sh
./scripts/check-renovate-config.sh

echo "Validating dependency review is enabled on pull requests..."
./scripts/test-check-dependency-review.sh
./scripts/check-dependency-review.sh

echo "Validating cargo-audit installs a prebuilt binary..."
./scripts/test-check-cargo-audit-workflow.sh
./scripts/check-cargo-audit-workflow.sh

echo "Validating default-branch protection policy..."
./scripts/test-check-branch-protection.sh
if command -v gh &>/dev/null && gh auth status &>/dev/null; then
  # Advisory: branch protection is a repository setting outside the checkout,
  # so only an administrator can repair drift — see CONTRIBUTING.md.
  if ! ./scripts/check-branch-protection.sh; then
    echo "WARNING: Develop branch protection does not satisfy the committed policy"
    echo "         — a repository administrator must apply it (CONTRIBUTING.md)"
  fi
else
  echo "gh unavailable or unauthenticated — skipping the live branch-protection check"
fi

echo "Running codespell preflight..."
if ! ./scripts/spell-check.sh; then
  echo "spell-check: FAILED — fix the typos above or update .codespellrc"
  exit 1
fi

echo "Running licence and dependency audit (cargo-deny)..."
if ! command -v cargo-deny &>/dev/null; then
  echo "cargo-deny is required — install: cargo install cargo-deny --locked"
  exit 1
fi
cargo deny check

echo "Verifying Cargo.lock against the published crates.io index (issue #148)..."
./scripts/test-check-lockfile-integrity.sh
./scripts/check-lockfile-integrity.sh

echo "Validating scripts/runlib.sh already-installed contract (issue #152)..."
./scripts/test-runlib.sh

echo "Validating the shared synthetic corpus generator (issue #178)..."
./scripts/test-generate-synthetic-corpus.sh

echo "Validating the cohort scoring benchmark's input handling (issue #225)..."
./scripts/test-run-cohort-scoring-benchmark.sh

echo "Checking formatting..."
cargo fmt --all -- --check

echo "Running linter..."
cargo clippy --workspace --all-targets --all-features -- \
  -D warnings \
  -D clippy::filter_next \
  -D clippy::collapsible_if

echo "Running tests..."
cargo test --workspace --all-features -- --test-threads=2 -q

echo "Building documentation..."
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

echo "All quality checks passed!"
