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

The script treats a caller-supplied `CREATURE` or `DATA_DIR` as read-only input,
and the new `scripts/test-run-cohort-scoring-benchmark.sh` covers that.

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
- Supplied inputs are read, never written. `DATA_DIR` and `CREATURE` are
  generated only when unset, and only inside `OUT`, which the script owns. A
  supplied `DATA_DIR` must exist and hold `*.bin` files, and a supplied
  `CREATURE` must be a non-empty file; otherwise the script exits 2 before it
  writes anything. A supplied path that equals, sits inside or contains a
  directory the run clears or writes (`OUT/sweep`, `blocks`, `sweep-score`,
  `blocks-score`, `corpus-seed`, `data`) is also refused with exit 2. The
  default corpus is rebuilt each run. The earlier gate on `0.bin` is gone,
  because a real corpus may hold named files (`A-2007.bin`) or start at `1.bin`.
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

- New `scripts/test-run-cohort-scoring-benchmark.sh` (20 checks, all passed)
  runs the script's real preparation step with `PREPARE_ONLY=1`, which stops
  before the cargo build, and compares file names and checksums afterwards. It
  covers: a corpus of named files without `0.bin`, one starting at `1.bin` and
  one holding `0.bin`, each unchanged; a missing, empty or `*.bin`-less
  `DATA_DIR` and a missing `CREATURE`, each refused with exit 2 and nothing
  created; a `DATA_DIR` inside `OUT/sweep` and one containing `OUT`, each
  refused and left intact; and the default run, which rebuilds `OUT/data`
  (removing a stale file) and writes the creature. It is wired into
  `quality.sh` and the CI workflow.
- `shellcheck -x -s bash` on the benchmark script, the new test and
  `quality.sh` is clean. `scripts/spell-check.sh` and
  `markdownlint-cli2 README.md CHANGELOG.md` passed.
- The earlier end-to-end run of `scripts/run-cohort-scoring-benchmark.sh` on the
  synthetic inputs (parity gate and fallback assertion both held) produced the
  table above. The input handling changed afterwards, and the generated inputs
  are the same (same generator, seed and file count), so the numbers stand. The
  script was not re-run end to end after this change, because no `rust_scorer`
  build is available in this container.
- `./quality.sh` was not run to completion. An earlier run stopped in
  `scripts/test-push-branch-changes-action.sh` because the worker's own
  pre-push hook refused that test's temporary-repository pushes, an environment
  fault in a test this diff does not touch. CI runs the full gate.
- No existing test was removed or weakened.

## Not done / remaining risk

- The union-limit fallback (more than 65,536 nodes) was not exercised. The
  production creature was not benchmarked, because it is private. Sweep and block
  candidates generated by `train --step-scale-ladder` were not re-measured.
