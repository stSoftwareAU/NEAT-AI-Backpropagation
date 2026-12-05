## Summary

The repository's run entry points now reclaim the Cargo output they own.
The production install (`scripts/runlib.sh`, the canonical NEAT-AI-core copy)
already removed the checkout's `target/` after a successful install. The seven
`scripts/run-*.sh` entry points, though, ran `cargo build --release` straight
into `<checkout>/target` and never reclaimed it. They now build through a new
helper, `scripts/owned-target.sh`. The helper runs a private copy of the
binary and reclaims `<checkout>/target` after a build that succeeds, fails or
is interrupted (INT/TERM). It keeps the directory, with a stderr line giving
the reason, when the directory is caller-provided or shared, when a live cargo
build holds a lock in it, or when a run's creature, data or output lives inside
it. The removal itself reuses runlib's `_runlib_remove_target`.

Part of stSoftwareAU/NEAT-AI#4212. Closes #222.

## Spec

### Intent and Rationale

- Unattended GRQ hosts rotate between tasks, so a release `target/` (fat LTO) left behind by every experiment run adds up across checkouts. runlib already reclaimed the output on its install path; the gap was the direct `cargo build` paths in `scripts/run-*.sh`.
- The helper copies the binary out of `target/` before reclaiming it. A long run therefore never depends on `target/` staying put, so concurrent runs of the same checkout don't need markers.
- The reclaim reuses runlib's `_runlib_remove_target` (measure, `rm -rf`, `[crate] removed <dir> (freed N bytes)`) rather than a second copy of it. `scripts/runlib.sh` itself is untouched because the copy contract forbids editing it downstream.

### Essential Design Decisions

- Only `<checkout>/target` is owned. This is stricter than runlib, which removes any target inside the checkout: any other directory cargo resolves (a `CARGO_TARGET_DIR` or `[build] target-dir`, even one inside the checkout) belongs to the caller and is kept. Setting one is how a developer keeps an incremental cache between runs.
- An active build is detected by probing cargo's own `flock` locks (`.cargo-*lock` files up to two levels below the target). Any failure of the probe, including a missing `python3`, keeps the directory: it fails closed and is never deleted unchecked.
- Next-run cleanup: a run killed before its trap could fire (SIGKILL, power loss) leaves `target/`. The next run's build reuses it as its incremental cache and reclaims it afterwards. A failed runlib install keeps `target/` and writes no stamp, so the next install rebuilds and reclaims it. There is no separate sweeper.
- `./quality.sh`, CI and plain `cargo build`/`cargo test` are development paths. They deliberately keep `target/` as their incremental cache, and this PR does not change them.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@814ec8c5384d — since 2026-12-05T07:00:19Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- Observed with the real cargo 1.99.1: a release build writes `target/release/.cargo-lock`, `.cargo-build-lock` and `.cargo-artifact-lock`. While Python held `fcntl.flock(LOCK_EX)` on `.cargo-lock`, `cargo build --release` printed `Blocking waiting for file lock on artifact directory` and was stopped by `timeout 5`, so cargo's lock is flock(2) and the probe sees it.
- This worker host exports a shared `CARGO_TARGET_DIR` (`/var/tmp/vibe-cargo-target/...`), which is exactly the caller-provided case the helper keeps.
- `scripts/check-canonical-copies.sh` confirmed `scripts/runlib.sh` is byte-identical to NEAT-AI-core `Develop`.

## Evidence

Backend/CLI change only, with no UI files.

Audit of the build entry points:

| Entry point | Build output | Cleanup |
| --- | --- | --- |
| `scripts/runlib.sh` (GRQ install) | `cargo metadata` target dir | Removed after a successful install (`scripts/runlib.sh:1238`). Kept when outside the checkout, with a log line (`scripts/runlib.sh:942`). Kept on failure, and the stamp is not written, so the next install reclaims it. Unchanged here. |
| `scripts/run-*.sh` (7 scripts) | was `<checkout>/target`, never reclaimed | Now `owned_target_build` reclaims it after success, failure or INT/TERM |
| `./quality.sh`, CI, `cargo test` | `target/` | Kept on purpose as the development cache |

```mermaid
flowchart TD
  A["run script: owned_target_build"] --> B["cargo build --release"]
  B -->|"fails or is interrupted"| R["EXIT trap: reclaim"]
  B -->|"succeeds"| C["copy binary to a private dir, set BIN"]
  C --> R2["reclaim, straight after the build"]
  R --> D{"reclaim checkout target/"}
  R2 --> D
  D -->|"not <checkout>/target"| K1["kept: caller-provided or shared"]
  D -->|"holds a protected path"| K2["kept: the run must not lose it"]
  D -->|"a cargo process holds a lock"| K3["kept: active cargo build"]
  D -->|"otherwise"| X["_runlib_remove_target: removed, freed bytes logged"]
```

Destructive-operation inventory: the helper `rm -rf`s only the resolved `<checkout>/target`. It checks first that no live cargo lock is held in it and that no protected path (`$OUT`, `$CREATURE`, `$DATA_DIR`, and `$SRC_BIN` for the production-win script) is inside it. Everything else is out of reach because only that one directory is removed: installed artefacts and stamps under `$CARGO_HOME`, toolchains, training data, `.backprop/` output, and shared target directories. Accepted as lost: the incremental build cache in `<checkout>/target`, so the next run rebuilds from scratch.

## Test Plan

- Added `scripts/test-owned-target.sh`, wired into `quality.sh` and `ci.yml` (Project Validation job, which has Rust and python3). It drives the real helper in its own bash process. A cargo shim mirrors the two cargo commands the helper uses: `metadata` prints `target_directory`, and `build` writes the binary and cargo's three lock files.
  - a: a successful build reclaims `target/` (the exact `removed … (freed N bytes)` line), the binary runs from its private copy, and the copy is removed at exit. The installed `$CARGO_HOME/bin` executable and a protected path outside `target/` survive. The unheld lock files are the positive control for case f.
  - b: a failed build (exit 101) still reclaims `target/` and keeps exit 101.
  - c: a TERM during the build reclaims `target/`, exits 143 and never runs the binary.
  - d: a `target/` left by a hard-killed run is reclaimed by the next run.
  - e and e2: a caller-provided target outside the checkout, and a non-`target` directory inside it, are both kept with the `caller-provided or shared` reason.
  - f: a live `flock` on `target/release/.cargo-lock` keeps `target/` with the `an active cargo build holds` reason.
  - g: a protected path inside `target/` keeps it and its contents.
  - h and h2: real cargo on a tiny crate. Without `CARGO_TARGET_DIR` the checkout `target/` is reclaimed; with a shared `CARGO_TARGET_DIR` it is kept.
- Result on the final head: `=== summary: 47 passed, 0 failed ===`.
- Existing coverage recorded: `scripts/test-runlib.sh` asserts that runlib removes `target/` after a successful install ("target/ is removed after a successful install"). This repository does not test runlib's outside-checkout keep or its failure keep; both were verified by reading the canonical code cited above. The canonical copy is tested in NEAT-AI-core.
- No existing test was edited.
- `./quality.sh < /dev/null` failed in one stage, `scripts/test-push-branch-changes-action.sh` (`FAIL commits every tracked change when no paths are given` and three more). Its fixture `git push` calls are refused by the worker's own pre-push guard (`[PRE_PUSH_BLOCKED] Could not compare the failed CI cargo check against the PR base`). This is a worker environment fault in a stage this diff does not touch. Every other stage was run from a copy of `quality.sh` with only that stage's three lines removed, and printed `All quality checks passed!`. The stage's two static validators (`test-check-push-branch-changes-action.sh` and `check-push-branch-changes-action.sh`) passed when run on their own.

Not done or not checked: the seven run scripts were not run end to end, because they need production creatures, data and a `rust_scorer`. Their build-and-reclaim path is covered through the helper they now call, and each passes `bash -n` and `shellcheck -x`. Nothing was run on macOS; the shell avoids GNU-only forms (`pwd -P` rather than `realpath`, `du -sk` through runlib). A cargo started in the moment between the lock probe and the removal can lose its target; this is marked `SIMPLE-ON-PURPOSE` in `scripts/owned-target.sh`.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
