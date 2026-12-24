# PR summary: Issue #248

## Summary

Adds a Bayes by Backprop experiment to the Rust `train` loop, with the ordinary
trainer as the control. **The result is null for the question the issue asks:**
on the plateau fixture the new mode clearly beats ordinary training, but the
same optimiser with no weight distribution does just as well.

- **Default change:** a `train` run that names no mode now draws one per run;
  one in four is `variational`. The issue asks for unset choices to be drawn.
  Opt out with `--variational-mode ordinary` or
  `"variational":{"mode":"ordinary"}`.
- Only the mean-weight clone leaves the trainer, through the existing accept
  gate. The posterior is dropped when the run ends.
- Every run writes `variational-run.json`; a creature the experiment changed
  also gains a `variationalBackpropagation` tag.

Closes #248

## Spec

### Intent and Rationale

- Find out whether learning a distribution over weights helps a mature network
  leave a plateau, and be able to say no.
- `point-estimate` (same subset, minibatches and Adam step, no weight noise)
  was added because comparing with ordinary training alone changes the optimiser
  and the distribution together, and would have credited the wrong one.
- Runs are attributable: `enabled`, `contributed` and `verifiedWinner` are
  separate, and a sampled training loss never counts as an improvement.

### Essential Design Decisions

- Prior `N(parent weight, s_p²)`, likelihood variance fixed at the incumbent's
  baseline MSE, KL scaled by `1/(N·O)`. Weights only; every bias is held.
- An option the new modes cannot honour (step-scale ladder, trust region, `MAE`,
  weight decay, `disableWeightAdjustment`) keeps a drawn mode ordinary and
  refuses an explicit one. The other ignored options, such as `stepScale`, are
  listed in `unusedRunOptions`.
- An estimated 1 GiB memory limit lowers drawn `samples` and refuses explicit
  ones. An explicit trainable fraction raises a drawn weight cap.
- `best.json` and `journal.jsonl` are written before the diagnostics, so a
  deadline or a diagnostics error cannot lose them.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@dbb88774c0d8 — since 2026-12-24T03:19:37Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- `neat-core`'s propagate loop proposes target values, not `dLoss/dw`, so it
  cannot drive the reparameterisation estimator.
- `neat-core`'s `apply_derivative` is not the true derivative for Mish (0.56
  against 0.6 at 0) and is capped or approximate for StdInverse, Exponential,
  LogSigmoid, Tan and Step. `exact_derivative` covers those here; core is
  unchanged.
- No existing experiment opt-out was found in this repository, so the ordinary
  mode is the opt-out.

## Evidence

```mermaid
flowchart TD
    A[train run] --> B{mode: explicit or drawn}
    B -- ordinary, 3 in 4 draws --> C[existing accumulate and apply]
    B -- variational --> D[sample weights, Adam on mean and scale]
    D --> E[mean-weight clone]
    C --> F{existing gate: slice MSE or scorer}
    E --> F
    F -- accept --> G[best.json]
    F -- reject --> H[roll back, halve the step]
    G --> I[variational-run.json]
    H --> I
```

`variational_benchmark`: 24 paired seeds, 8 epochs, two generated fixtures.

| fixture | arm | verified wins | total verified gain | held-out error, parent → clone |
| --- | --- | --- | --- | --- |
| plateau | ordinary | 5 | 2.951e-4 | 0.050798 → 0.050781 |
| plateau | jitter | 24 | 1.676e-2 | 0.050798 → 0.050052 |
| plateau | point-estimate | 24 | 2.405e-1 | 0.050798 → 0.040908 |
| plateau | variational | 24 | 2.395e-1 | 0.050798 → 0.040937 |
| negative-control | ordinary | 16 | 1.427e-4 | 0.092716 → 0.092705 |
| negative-control | jitter | 13 | 5.170e-4 | 0.092716 → 0.092858 |
| negative-control | point-estimate | 11 | 1.131e-3 | 0.092716 → 0.093160 |
| negative-control | variational | 13 | 1.155e-3 | 0.092716 → 0.093080 |

- **Plateau:** `variational` against `point-estimate` is 8 wins to 16 losses on
  verified gain (p = 0.15) and 10 to 14 on held-out error (p = 0.54). The gain
  comes from minibatch Adam on exact gradients.
- **Negative control:** the target is noise. Verified wins still occur on the
  training corpus while held-out error rises for every new arm, so a verified
  win is not proof of better generalisation.
- The real `rust_scorer` (NEAT-AI-scorer at 81fd11d) gave the same wins and
  findings on an earlier commit of this branch. The final commit was re-run with
  the built-in scorer only, with unchanged results.
- **Control parity:** for seeds 1 to 3, from both starting creatures, 12 epochs
  in ordinary mode gave a byte-identical `best.json` to the base-branch binary,
  and an identical `journal.jsonl` apart from the crate version. From the fresh
  creature, all 12 epochs were accepted.
- Time, peak memory and hourly rates are in the README. They were taken on a
  shared, parallel host and are indicative only.

Owner step: run
`cargo run --release -p neat_ai_backpropagation --example variational_benchmark`
on a quiet machine if the time or gain-per-hour figures matter.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Integrate with the standalone epoch loop, sampling, deadline, rollback and tagging in `backpropagation/src/{train,sampling,acceptance,tags}.rs` … Report actual coverage, exclusions and resource limits. — evidence: `backpropagation/tests/variational_training.rs::a_standalone_cli_run_draws_everything_and_reports_the_record` — reviewer: met
- **met** — Use a diagonal Gaussian posterior over trainable weights … Verify the estimator independently against finite differences or an analytic toy problem. — evidence: `backpropagation/src/variational/run.rs::optimising_recovers_the_conjugate_posterior` — reviewer: met
- **met** — Support full eligible-weight coverage on a small network and sparse bounded trials on larger ones … Never label a sampled training loss as a verified improvement. — evidence: `backpropagation/tests/variational_training.rs::only_full_corpus_scores_make_a_verified_winner` — reviewer: met
- **met** — Include Rust tests for the zero-variance limit of predictions, KL at equal distributions, gradient correctness, fixed draws, frozen parameters, rollback, interruption, deterministic export/reload and unchanged control … Document how to replay or disable it. — evidence: `backpropagation/src/variational/run.rs::a_zero_variance_posterior_predicts_like_its_means` — reviewer: met
- **met** — Implement in Rust in the existing execution path … No per-record or per-thread redraws or perturbation of unrelated RNG streams. — evidence: `backpropagation/tests/variational_training.rs::overriding_one_setting_leaves_the_other_draws_alone` — reviewer: met
- **met** — Write a structured run record even for control, no candidate, rejection or timeout … Never claim a gain for merely being enabled. — evidence: `backpropagation/src/variational/record.rs::outcomes_follow_attempts_accepts_and_scores` — reviewer: met
- **met** — Add deterministic replay, partial override, invalid input, control parity and attribution tests … Report a null result honestly. — evidence: `backpropagation/tests/variational_training.rs::an_unseeded_capped_run_replays_from_its_two_seeds` — reviewer: met
- **unrequested** — `point-estimate`, a fourth mode and benchmark arm — evidence: `backpropagation/src/variational/settings.rs` — reviewer: unrequested — reason: without it the benchmark would credit the optimiser's gain to the weight distribution; it is never drawn.
- **unrequested** — `jitter` is a trainer mode, not only a benchmark arm — evidence: `backpropagation/src/variational/settings.rs` — reviewer: unrequested — reason: the matched noise control must pass the same gate; it is never drawn.
- **unrequested** — the `maxWeights` setting — evidence: `backpropagation/src/variational/settings.rs` — reviewer: unrequested — reason: it is the conservative resource budget the issue asks the draws to include.
- **unrequested** — the `unusedRunOptions` record field — evidence: `backpropagation/src/train.rs` — reviewer: unrequested — reason: records existing options the mode ignores, in the spirit of recording inapplicable settings.
- **unrequested** — the `nonFiniteEpoch` journal line — evidence: `backpropagation/src/train.rs` — reviewer: unrequested — reason: otherwise a rolled-back epoch leaves an unexplained gap in the journal.
- **unrequested** — the `variational` capability block — evidence: `backpropagation/src/ffi.rs` — reviewer: unrequested — reason: additive; every other optional request field is advertised the same way.

The issue was reviewed four times. The first three passes returned partial
verdicts (explicit settings overridden by a draw, memory reported but not
limited, provenance truncated, attempts lost on a timeout). Each was fixed, and
the verdicts above are from the fourth pass. One further commit followed it: the
fix for the defect that pass found, where `contributed` was true though no weight
had moved.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — docs left stale by the change (capability JSON, `completedEpochs` wording, `runId` contents, error docs) — evidence: `README.md` — reason: fixed in this diff
- **violation** — the non-finite path skipped the `targetError` stop and the journal — evidence: `backpropagation/src/train.rs` — reason: fixed in this diff
- **violation** — held-out results could go missing with no reason, and I/O errors were swallowed — evidence: `backpropagation/src/variational/record.rs` — reason: fixed in this diff
- **violation** — branches with no test (RMSE, output weights, memory limit, diagnostics error, ladder timeout counts) — evidence: `backpropagation/tests/train_deadline.rs` — reason: fixed in this diff
- **violation** — refusal tests asserted only a field or file name — evidence: `backpropagation/src/variational/settings.rs` — reason: fixed in this diff
- **violation** — unit tests asserted private state — evidence: `backpropagation/src/variational/run.rs` — reason: fixed in this diff
- **clean** — dummy tests, test-only production members, dead code, fail loud, persisted shape, no wall-clock assertions, workflow invariants, secrets and path handling, Australian English.

Two choices kept against optional advice:

- `the_linear_estimator_matches_the_hand_formula_and_the_objective` and
  `optimising_recovers_the_conjugate_posterior` call private functions, because
  Adam hides the gradient's size from every public result and the issue asks for
  the estimator to be checked.
- `cap_means` repeats the clamp in `neat-core`'s private `limit_weight`.

## Test Plan

- **New:** `backpropagation/tests/variational_training.rs` (34 tests), unit
  tests in `backpropagation/src/variational/`, two in
  `backpropagation/src/train.rs`, one in `backpropagation/src/main.rs`, one in
  `backpropagation/tests/train_deadline.rs`, and the verdict and parser tests in
  `backpropagation/examples/variational_benchmark.rs`.
- **Edited, pinned to ordinary mode with no assertion changed or removed**,
  because an unset mode is now drawn: `creature_identity.rs`, `ffi_abi.rs`,
  `forward_only_guard.rs`, `native_deadline.rs`, `observation_width.rs`,
  `record_sampling.rs`, `restored_backprop/common.rs`,
  `scorer_guided_acceptance.rs`, `step_scale_ladder.rs`, `target_error.rs`,
  `trace_store.rs`, `train_cost.rs`, `train_deadline.rs`,
  `train_output_weights.rs`, `trained_creature_validation.rs` and
  `trust_region_budget.rs`, all under `backpropagation/tests/`.
  `train_deadline.rs` also gained attempt-count assertions.
- **Seen failing without the fix:** weight caps and unjudged attempts (switched
  off in a scratch copy, exactly three tests failed), replay `runId`, the
  explicit fraction over a drawn cap, `targetError` after a non-finite epoch,
  held-out validation, diagnostics order, zero learning rate, provenance
  history, and `contributed` with no moved weight. Not every new test was seen
  failing.
- **Guards kept on the new path:** width and topology checks, frozen weights,
  the deadline, the accept gate, `targetError`, and the output gate. No
  backtracking: a halved posterior mean is not the posterior mean, so a proposal
  gets one attempt.
- **Branch outcomes:** ordinary, variational, jitter and point estimate; mode
  explicit, drawn and constrained; epoch proposed, expired and non-finite; run
  outcomes `noCandidate`, `unjudged`, `rejected`, `acceptedUnverified`,
  `acceptedNotVerifiedBetter` and `verifiedWinner`; diagnostics complete, cut by
  the deadline, over memory, and failed.
- **Results on the final code:** `cargo test --workspace --all-features` 541
  passed, 0 failed; `cargo fmt --check`, clippy, `cargo doc`, markdownlint and
  spell check pass.
- **`./quality.sh` does not complete here.** It stops at
  `scripts/test-push-branch-changes-action.sh`, which pushes to throwaway local
  remotes; the sandbox's push guard refuses them (`PRE_PUSH_BLOCKED`). This
  change touches neither that script nor the action it tests. Every other step
  was run one by one and passed: the workflow, dependency and script checks one
  commit before the final code change, and the Rust and docs checks after it.
- The three older experiment scripts now pin `--variational-mode ordinary`, so
  that their arms stay comparable.

## Merge verification

Pending: CI, including the push-action test that could not run here, and review.

Not done or not checked:

- No production-size creature or real corpus was tried. Both fixtures are small
  and synthetic (2 inputs, 6 hidden neurons).
- Timings have not been repeated on a quiet machine.

Remaining risks:

- One in four unpinned runs now uses the new mode, and accepted candidates can
  overfit the training corpus, as the negative control shows.
- The memory limit is an estimate, not a measured cap.
- The corpus fingerprint covers file names and sizes, not contents.
