## Summary

Benchmarked `rust_scorer --cohort` (NEAT-AI-scorer#683) on the candidates that
one existing `sweep` run and one existing `blocks` run emit. The candidates were
scored three ways: one scorer process per candidate (the path `blocks --scorer`
uses today, and the ordinary paired verification), one directory call (the path
`score_creatures`/`ladder` uses), and one `--cohort` call. This PR adds the
benchmark script `scripts/run-cohort-scoring-benchmark.sh` and records the
measured result in the README section "Cohort scoring of sweep and block
candidates (issue #225)" and in `CHANGELOG.md`. It changes no Rust or product
code. Closes #225.

## Spec

### Intent and Rationale

- The issue asks whether scoring near-clone candidates as a cohort pays off. The
  benchmark reuses the existing accumulate pass, step scales and candidates, with
  no extra scan and no new gradient or scorer code. It measures score parity,
  scoring time, fallback cost and realised gain per elapsed hour, for dense
  (`sweep`: every gene moves) and sparse (`blocks`: one region moves) updates.

### Essential Design Decisions

- No product code changes. The improvement is real, but small at the level the
  issue judges it: realised gain per elapsed hour rises about 2% over directory
  mode, because the single accumulate pass dominates the elapsed time.
  `blocks --scorer` scores each candidate in its own process so it can charge
  per-candidate scorer seconds to the issue #108 arm comparison. `ladder` cannot
  pass `--cohort` to a scorer built before #683 without breaking it. So the
  benchmark script stays as the reproducible record, and the code path does not
  change. This is an assumption: the issue says "keep only measured improvement",
  and the measured improvement belongs to the external scorer, not to this
  crate.
- Parity is the script's gate. It exits 1 when cohort scores differ from
  standalone scores by more than `1e-6` relative. It also exits 1 when a
  `--cost MAE` run does not print the `[cohort] fallback to directory mode` line.
- The synthetic creature has seeded random weights (3 × 48 `IDENTITY` neurons).
  A symmetric creature hash-conses whole layers into one neuron, which overstated
  sharing in a first prototype run (0.04x activations, even for dense sweeps).
- Recurrent creatures are skipped safely without new code, because `sweep` and
  `blocks` already refuse them (`backpropagation/tests/forward_only_guard.rs`).
  The non-MSE cost case is measured through the scorer's own fallback. The
  65,536-node union limit is documented but was not exercised.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@7578cef1f123 — since 2026-12-07T00:54:53Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- The `rust_scorer` used was built from NEAT-AI-scorer commit `c6af5d9` with
  thin LTO (`CARGO_PROFILE_RELEASE_LTO=thin`, 16 codegen units). The timings come
  from a shared, parallel container host and are indicative only.
- "Scorer #683" in the issue is stSoftwareAU/NEAT-AI-scorer#683 (closed):
  "Delta scoring: score a cohort of near-clones in one corpus pass".

## Evidence

This change is backend and CLI only (a benchmark script and docs). Output of
`scripts/run-cohort-scoring-benchmark.sh /tmp/scorer-src-225/target/release/rust_scorer`
on the head, with 12,500 records and the median of 3 rounds:

| Candidates | Creatures | Standalone | Directory | Cohort | Activations vs directory | Max rel. diff cohort vs standalone | Gain/h standalone / directory / cohort |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `sweep` (dense) | 9 | 0.129 s | 0.075 s | 0.045 s | 1.00x | 0.0 | 104.9 / 108.4 / 110.3 |
| `blocks` (sparse) | 11 | 0.159 s | 0.077 s | 0.048 s | 0.66x | 0.0 | 9.51 / 9.99 / 10.17 |

The accumulate pass took 1.59 s (`sweep`) and 1.58 s (`blocks`). The ranking was
identical in every mode. The `--cost MAE` fallback took 0.10–0.11 s.

```mermaid
flowchart LR
    C[creature + corpus] --> A1[sweep: accumulate once] --> S1[8 step-scale candidates]
    C --> A2[blocks: accumulate once] --> S2[10 region candidates]
    S1 & S2 --> M{score the same files}
    M --> P[standalone: 1 process each]
    M --> D[directory: 1 call]
    M --> K[--cohort: 1 call]
    K --> G[parity gate vs standalone]
```

## Test Plan

- `shellcheck -x -s bash scripts/run-cohort-scoring-benchmark.sh` and `bash -n`
  both passed.
- `scripts/run-cohort-scoring-benchmark.sh` ran end to end on the head and exited
  0. The parity gate and the fallback assertion both held.
- `scripts/check-no-private-repo-references.sh`,
  `scripts/check-cross-repo-defect-record.sh`, `scripts/spell-check.sh` and
  `markdownlint-cli2 README.md CHANGELOG.md` all passed.
- `./quality.sh < /dev/null` exited 1, in
  `scripts/test-push-branch-changes-action.sh`. Its temporary-repository pushes
  were refused by the worker's own pre-push hook (`core.hooksPath` set on the
  command line to `/tmp/vibe-pre-push-…/hooks`, with the error
  `[PRE_PUSH_BLOCKED] … could not find Cargo.toml in /tmp/tmp.…/work`). This is a
  worker environment fault in a test this diff does not touch. Quality stops at
  that step, so I ran the later steps that cover the changed files, listed above.
  The later Rust test and `cargo deny` steps were not run here; CI runs them, and
  this diff has no Rust or dependency change.
- No tests were added or edited. The deliverable is a benchmark script and its
  recorded result, and no product behaviour changes.

## Not done / remaining risk

- The union-limit fallback (more than 65,536 nodes) was not exercised. The
  production creature was not benchmarked, because it is private. Sweep and block
  candidates generated by `train --step-scale-ladder` were not re-measured.
