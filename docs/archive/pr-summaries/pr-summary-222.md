# Rust build cleanup (#222)

## Summary

Use the canonical core cleanup owner for normal build/run scripts, including
nested benchmark and quality builds. Preserve installed artefacts, shared
operator targets and reusable experiment data.

## Evidence

The new quality-entrypoint tests first failed because compiler output remained
after success and failure. The canonical lifecycle suite covers interruption,
abandonment, concurrency and shared-target preservation.

## Test Plan

Run `python3 scripts/test_cargo_cleanup.py`, the local runlib contract tests,
and shell syntax/lint checks. Full Rust/GPU gates require the repository toolchain
and native dependencies.


## Validation results

- The quality-entrypoint lifecycle suite passes all three tests (owned output
  after success/failure, and shared-target preservation).
- Changed shell scripts pass Bash syntax checks and whitespace checks.
- The full quality gate was attempted and stopped because Cargo is not installed
  in the execution environment. Rust compilation and GPU execution are unverified.
- Runlib contract: 22 passing assertions; canonical-copy gate: 11 passing
  cases; family-sync workflow gate: 22 passing cases.
