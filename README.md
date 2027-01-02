![NEAT-AI-Backpropagation](https://raw.githubusercontent.com/stSoftwareAU/NEAT-AI/Develop/docs/brand/social-previews/neat-ai-backpropagation.png)

# NEAT-AI-Backpropagation

Experimental standalone Rust backpropagation for **production** NEAT-AI
creatures. The reverse-topological loop lives in sibling
[NEAT-AI-core](https://github.com/stSoftwareAU/NEAT-AI-core). This crate
owns the creature / `.bin` bridge, apply step, and a `trainDir`-style
epoch loop.

TypeScript backpropagation orchestration in
[NEAT-AI](https://github.com/stSoftwareAU/NEAT-AI) stays until this
program proves numerical parity **and** a measured learning win on the
GRQ production creature and corpus. Tiny identity-chain fixtures are
unit regression only — they are not a win.

## The neat-core pin

`neat-core` is a **git dependency pinned to a NEAT-AI-core release tag**
(issue #153), declared in
[`backpropagation/Cargo.toml`](./backpropagation/Cargo.toml):

```toml
neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v0.22.2" }
```

Cargo fetches that tag itself, so the workspace builds with **no NEAT-AI-core
checkout beside this repository** — nothing in CI clones the sibling any more.

The pin moves only through this repository's own pull request, and it is moved
automatically on every one of them:
[`scripts/family-pins.sh`](./scripts/family-pins.sh) — run by the family-sync
job — resolves NEAT-AI-core's newest released `v*` tag, rewrites the pin when it
is behind, and re-locks `Cargo.lock`. A remote that cannot be listed fails the
job rather than leaving a stale pin looking current.

Because `backpropagation/Cargo.toml` and `Cargo.lock` are both in
[`scripts/build-affecting-paths.sh`](./scripts/build-affecting-paths.sh), a
moved pin re-triggers `version-increment.yml` and the patch version follows it
— the pin never moves at an unchanged crate version. A breaking core release is
caught where it actually breaks: the PR that moves the pin fails to compile, or
fails its tests, instead of being acknowledged in a separate baseline file (the
retired `neat-core.expected-version` gate).

```mermaid
flowchart TD
    A["PR opened / updated"] --> B["family-sync job"]
    B --> C["family-pins.sh:<br/>newest v* tag on NEAT-AI-core"]
    C -- "pin already current" --> D["no commit"]
    C -- "pin behind" --> E["rewrite tag + cargo update<br/>commit Cargo.toml + Cargo.lock"]
    C -- "remote unlistable" --> F["job fails"]
    E --> G["version-increment.yml<br/>bumps the patch"]
    G --> H["ci.yml builds against the new release"]
```

A sibling checkout is still handy for local cross-repo work, and the
canonical-copy drift gate reads one when it is there:

```text
parent/
  NEAT-AI-core/
  NEAT-AI-Backpropagation/
  NEAT-AI/            # optional TypeScript dual-run
  NEAT-AI-scorer/     # optional rust_scorer
```

Toolchain: [`rust-toolchain.toml`](./rust-toolchain.toml) (`1.99.0`).

### Installed artefacts (`scripts/runlib.sh`)

GRQ builds this crate through [`scripts/runlib.sh`](./scripts/runlib.sh)
(sibling #152 / GRQ#4774). **Run it from the repository root** — it resolves
the workspace from the current directory, not from its own location, and exits
non-zero (`no Cargo.toml in <dir>`) anywhere else. It installs both artefacts
under `~/.cargo` (or `$CARGO_HOME`, when set) and prints the CLI path on
stdout:

| Artefact | Path |
| -------- | ---- |
| CLI binary | `~/.cargo/bin/neat_ai_backpropagation` |
| FFI cdylib | `~/.cargo/lib/libneat_ai_backpropagation.{dylib,so}` |
| Version stamps | `~/.cargo/bin/.neat_ai_backpropagation.version` and `~/.cargo/lib/.neat_ai_backpropagation.version` |

A second run whose stamps match the crate version prints
`[neat_ai_backpropagation] already installed v<x>`, compiles nothing and
prints the same CLI path. `target/` is removed after a successful build.

#### Canonical copies and family sync

Two helpers have **one home** each — the same path on
[NEAT-AI-core](https://github.com/stSoftwareAU/NEAT-AI-core) `Develop`:
[`scripts/runlib.sh`](./scripts/runlib.sh) (core `#680`) and
[`scripts/family-pins.sh`](./scripts/family-pins.sh) (core `#681`). Both copies
here are byte-identical and are never edited: behaviour changes are made in
NEAT-AI-core and re-copied outward.
[`.github/workflows/family-sync.yml`](./.github/workflows/family-sync.yml)
is the copy — on every PR it fetches core's `Develop` copies, refreshes either
that differs, then runs `scripts/family-pins.sh` and commits the refreshed
helpers together with any moved pin. The fetched scripts run in a job that can
only read the repository and holds no secret; a second job commits the patch it
hands over, limited to the paths the sync owns. `version-increment.yml` and
`auto-format.yml` are split the same way. All three push with a short-lived
GitHub App token and nothing else — see
[Bot push credential](./CONTRIBUTING.md#bot-push-credential). A fetch error
fails the job rather than passing a stale copy off as synced.
[`scripts/check-family-sync-workflow.sh`](./scripts/check-family-sync-workflow.sh)
fails CI when that job is misdeclared, and
[`scripts/check-canonical-copies.sh`](./scripts/check-canonical-copies.sh)
fails CI when either committed copy has drifted from core `Develop` by so much
as a byte — the sync job is skipped on fork PRs, so the content is gated
separately from the workflow's shape. It reads `Develop` over https, the same
source the sync job copies from, so a local run and CI compare against the same
bytes; a failed fetch falls back — loudly — to a `../NEAT-AI-core` sibling
checkout, and with neither it exits 2, because an unverified copy must not look
like a verified one.

```mermaid
flowchart LR
    core["NEAT-AI-core Develop<br/>runlib.sh + family-pins.sh"] -->|curl --fail| job["family-sync job<br/>(pull_request)"]
    branch["PR branch copies + pin"] --> job
    job -->|copies current, pin current| same["no commit"]
    job -->|copy differs or pin behind| push["commit + rebase + push<br/>copies + Cargo.toml + Cargo.lock"]
    job -->|fetch or pin error| red["job fails"]
```

Refreshing either script is not a source change — neither is in
[`scripts/build-affecting-paths.sh`](./scripts/build-affecting-paths.sh),
so a sync-only commit bumps no version. A moved pin is a source change, and
does.

[Core `#690`](https://github.com/stSoftwareAU/NEAT-AI-core/pull/690) has
landed (core 0.21.1) and the refreshed copy is committed here, so the
canonical script now reads a manifest's single `[[bin]]` table directly —
this crate's shape — and an already-installed run skips with no `cargo`
command at all.

### Build profiles

Workspace root [`Cargo.toml`](./Cargo.toml) follows the fleet rule
(issue #88): **dev compiles as fast as practical; release is fully
optimised** (compile time irrelevant). Stable Rust only.

| Profile | Settings |
| ------- | -------- |
| `dev` | `debug = "line-tables-only"` (panic file:line without full DWARF; `opt-level = 0` and incremental stay) |
| `release` | `opt-level = 3`, `lto = "fat"`, `codegen-units = 1` (workspace-wide) |

Same-host binaries also get `-C target-cpu=native` from
[`.cargo/config.toml`](./.cargo/config.toml) (non-`wasm32` only). GRQ
hosts build with `cargo build --release` on the machine that runs the
artefact. An exported `RUSTFLAGS` **replaces** that config list — do not
set both unless you re-include `target-cpu=native`.

## CLI

```bash
cargo run -p neat_ai_backpropagation --release -- train \
  ~/src/GRQ-cluster/network.json \
  /tmp/grq-train-slice \
  --epochs 4 --max-records 2048 --seed 1 \
  --scorer ../NEAT-AI-scorer/target/release/rust_scorer \
  --output-dir .backprop --trace-store .backprop/traces
```

`--version` reports `CARGO_PKG_VERSION`. Train journals that version in
`journal.jsonl`.

`train` measures MSE on the **applied** creature and keeps the apply
only when post-apply MSE is strictly lower than the best so far
(rollback otherwise). `--accept-always` keeps the candidate anyway
(for a later full-corpus `rust_scorer` check). `--acceptance scorer`
makes the scorer the judge instead (issue #104, below).

### Scorer-guided acceptance (issue #104)

Slice MSE is not the objective evolution optimises — `NEAT-AI-scorer`
is. On an evolved production creature a candidate can lower training
MSE and lower the real score, so `train` can also put the scorer in the
accept/rollback loop rather than only reporting it afterwards:

```bash
cargo run -p neat_ai_backpropagation --release -- train \
  ~/src/GRQ-cluster/network.json /tmp/grq-train-slice \
  --acceptance scorer --min-score-improvement 1e-6 \
  --scorer ../NEAT-AI-scorer/target/release/rust_scorer
```

| Flag | Default | Meaning |
| ---- | ------- | ------- |
| `--acceptance` | `mse` | `mse` keeps the historical loop; `scorer` makes `rust_scorer` the judge |
| `--min-score-improvement` | `1e-6` | Minimum `candidate − incumbent` fitness to keep an apply — the production win margin |
| `--mse-pre-screen` | off | Drop a candidate whose slice MSE did not fall *before* paying for a scorer run |

Under `--acceptance scorer`:

- The **baseline is scored before the loop**, so epoch 1 has a real
  incumbent fitness to beat.
- Every attempted candidate — including each backtracking step — is
  scored and journalled as a `"kind":"candidate"` line carrying
  `incumbentMse`, `candidateMse`, `mseDelta`, `baselineScore`,
  `candidateScore`, `scoreDelta`, `stepScale`, `realisedStepScale`, the
  realised `update` norms (#109) and `acceptReason`.
- MSE is demoted to a journalled diagnostic. `--mse-pre-screen` turns it
  back into a **gate in front of the scorer**: a candidate MSE rejects is
  never scored, so a scorer win MSE disagreed with is lost. Use it only
  when a scorer run is too expensive to spend on every candidate.
- `--accept-always` is **refused**, since keeping every candidate would
  silently disable the gate; `--acceptance scorer` without `--scorer`
  fails loudly rather than falling back to MSE; and
  `--min-score-improvement` / `--mse-pre-screen` on an
  `--acceptance mse` run are refused rather than silently ignored.
- The run header journals the run's own `baselineScore`. Each candidate
  line's `baselineScore` is the **incumbent** it was judged against,
  which moves with every accept.
- The baseline is scored from the same normalised serialisation the
  candidates use (MSE mode scores the source file bytes), so the in-loop
  comparison is like for like.
- The accepted candidate's score is reused as the run's `bestScore` —
  the winner is never re-scored just to learn the same number.

```mermaid
flowchart TD
    A[accumulate epoch] --> B[apply at step scale]
    B --> C[forward MSE — diagnostic]
    C --> D{--mse-pre-screen<br/>and MSE rose?}
    D -- yes --> R[rollback: msePreScreenRejected]
    D -- no --> E[rust_scorer on the candidate]
    E --> F{score − incumbent<br/>≥ --min-score-improvement?}
    F -- yes --> G[keep: scoreImproved]
    F -- no --> H{backtracks left?}
    H -- yes --> I[step ÷ 2] --> B
    H -- no --> J[rollback: scoreNotImproved]
```

`scripts/run-scorer-guided-experiment.sh <rust_scorer>` runs one corpus
through both modes and prints the two verdicts. On its generated corpus
(a slice that contradicts 98% of the records) the MSE loop accepted a
candidate that cut slice MSE `14.839 → 3.490` while `rust_scorer`
fitness **fell** `0.7032 → −0.3324`; scorer-guided acceptance rejected
the same candidate and held the fitness. Point it at the production
creature and corpus with `CREATURE=` / `DATA_DIR=` to repeat the
comparison there.

### Scored step-scale ladder (issue #106)

The backtracking line search halves the step until the judge is satisfied and
stops at the **first** candidate that passes. That is only right if the judge
is monotonic along the backprop direction — on an evolved production creature
the scorer optimum may sit at a much smaller step, or at a step whose slice MSE
is slightly worse. `--step-scale-ladder` replaces "halve until something
passes" with "score the whole grid and keep the best":

```bash
cargo run -p neat_ai_backpropagation --release -- train \
  ~/src/GRQ-cluster/network.json /tmp/grq-train-slice \
  --acceptance scorer --step-scale-ladder \
  --scorer ../NEAT-AI-scorer/target/release/rust_scorer
```

| Flag | Default | Meaning |
| ---- | ------- | ------- |
| `--step-scale-ladder` | off | Comma-separated grid; the bare flag selects `0.0001,0.00025,0.0005,0.001,0.0025,0.005,0.01` |

- **One accumulation, many candidates.** The epoch accumulates once — the
  expensive corpus pass — then applies that same learning at every rung. A rung
  costs an apply, a slice-MSE pass and a share of one scorer call.
- **One batch scorer call per epoch.** `rust_scorer` scores a *directory* of
  creatures, so the whole ladder is scored in a single invocation and each
  result is matched back by file stem. A candidate the scorer did not report
  fails the run rather than shifting scores onto the wrong rung.
- **Best, not first.** The winner is the highest fitness, and it is kept only
  when it clears `--min-score-improvement`. A rung that improved but lost to a
  better rung is journalled as `scoreNotBest`. Ties keep the smaller step.
- **No winner leaves the incumbent unchanged**, exactly as a dry line search
  does.
- **Every rung is journalled** as a `"kind":"candidate"` line carrying its own
  `stepScale`, `candidateMse`, `mseDelta`, `candidateScore` and `scoreDelta`;
  the epoch line adds `ladderRungs`, and the run header records the grid.
- MSE stays a diagnostic. `--mse-pre-screen` still applies: a rung whose slice
  MSE did not fall is dropped before the batch is scored (the issue's optional
  catastrophic rejection).
- The ladder **supersedes** `--max-backtracks` — its rungs are the epoch's
  attempts, so a ladder epoch journals `"backtracks":0`. It requires
  `--acceptance scorer`, and a rung outside `(0, 1]` (or non-finite) is refused
  rather than silently rewritten by the applier.

```mermaid
flowchart TD
    A[accumulate epoch — once] --> B[apply at every rung of the ladder]
    B --> C[forward MSE per rung — diagnostic]
    C --> D{--mse-pre-screen<br/>and MSE rose?}
    D -- yes --> R[drop rung: msePreScreenRejected]
    D -- no --> E[one rust_scorer call for the whole grid]
    E --> F[pick the highest fitness]
    F --> G{best − incumbent<br/>≥ --min-score-improvement?}
    G -- yes --> H[keep it: scoreImproved<br/>losing rungs: scoreNotBest]
    G -- no --> I[incumbent unchanged: scoreNotImproved]
```

`scripts/run-step-scale-ladder-experiment.sh <rust_scorer>` runs the same
corpus, seed and epoch budget through both searches and prints each one's
accepted epochs, scorer gain, wall clock and wins/hour. Point it at production
with `CREATURE=` / `DATA_DIR=` to repeat the comparison on real GRQ history.

### Train step size (issue #39)

Every gene's proposal is computed as if the other genes hold still, so
moving all of them the whole way at once overshoots on a large creature —
thousands of genes move together on the GRQ network. The defaults are
therefore measured rather than full-jump:

> `--step-scale` is a **per-gene** factor, so it does not describe a
> fixed-sized whole-creature step. The `0.01` default was measured when the
> GRQ creature carried roughly 16.6k parameters; the creature has since grown
> to thousands of neurons and tens of thousands of synapses, and the same
> per-gene step now moves a much larger aggregate distance. Use the
> [trust-region update budget](#trust-region-update-budget-issue-109) below to
> bound that aggregate directly — the step scale on its own is not a size
> guarantee at any creature size.

| Flag | Default | Why |
| ---- | ------- | --- |
| `--step-scale` | `0.01` | Top of the measured step-scale grid; `1.0` raised production MSE 0.6515 → 0.7505 |
| `--max-backtracks` | `6` | Line search (#38) halves further on a rejected apply |
| `--maximum-bias-adjustment-scale` | `1.0` | ±10 (the `BackpropConfig` / TypeScript parity default) is huge per gene |
| `--maximum-weight-adjustment-scale` | `1.0` | as above |

`BackpropConfig::default()` keeps the ±10 clamps of the TypeScript
trainer; only the trainer CLI caps at ±1.

These steps and the line search below belong to the ordinary trainer. A
[variational epoch](#variational-weights-experiment-issue-248)
(any non-ordinary mode) uses neither.

```mermaid
flowchart LR
    A[accumulate epoch] --> B["apply at --step-scale (0.01)"]
    B --> C{post-apply MSE lower?}
    C -- yes --> D[keep candidate]
    C -- no --> E{backtracks left?}
    E -- yes --> F[step ÷ 2] --> B
    E -- no --> G[rollback]
```

### Trust-region update budget (issue #109)

`--step-scale` scales each gene's own proposal, so the size of the move the
*whole creature* makes grows with the number and magnitude of the genes that
move. A fixed step scale is therefore not a fixed-sized optimisation step as a
creature evolves. `train` now measures the update it is about to apply and,
when a budget is configured, rescales that whole update to fit:

```bash
cargo run -p neat_ai_backpropagation --release -- train \
  ~/src/GRQ-cluster/network.json /tmp/grq-train-slice \
  --step-scale 0.01 --trust-region-l2 0.5 \
  --acceptance scorer --scorer ../NEAT-AI-scorer/target/release/rust_scorer
```

| Flag | Default | Budget it bounds |
| ---- | ------- | ---------------- |
| `--trust-region-l2` | off | L2 norm of the whole-creature delta |
| `--trust-region-rms` | off | RMS per-gene delta |
| `--trust-region-relative-rms` | off | RMS *relative* change (`Δ / value`) |
| `--trust-region-bias-l2` | off | L2 norm of the bias genes alone |
| `--trust-region-weight-l2` | off | L2 norm of the weight genes alone |
| `--trust-region-max-genes` | off | Genes one update may move (largest kept) |

- **Fixed-step parity is the default.** With no `--trust-region-*` flag an
  ordinary epoch's candidate is exactly what the step scale alone produces,
  byte for byte — the budget has to be asked for.
- **The step scale stays an input.** The trust region only ever *shrinks* it:
  the proposal is built at `--step-scale`, measured, and re-applied at
  `step × scale` when a budget binds. It never amplifies a small step.
- **The tightest budget wins.** Each budget yields its own rescale factor and
  the smallest is used, so the update satisfies every configured budget at
  once.
- **`--trust-region-max-genes` is an L0 budget**: the largest moves are kept
  and every other gene is held at its incumbent value, with ties broken by gene
  order so the same proposal always trims to the same candidate. The trim runs
  *before* the rescale, since keeping only the largest moves raises RMS — so a
  gene budget and a norm budget hold together rather than one undoing the
  other.
- **A clipped step is the same step for every caller.** A budget clips every
  step above it to the same update, so the realised step is snapped down to 12
  significant digits: a step-scale ladder's clipped rungs produce one identical
  candidate, scored once rather than once per rung, and the backtracking line
  search halves the step it *realised* instead of re-applying the same
  candidate until the request finally falls below the budget.
- **Measured before apply, journalled after.** Every epoch line carries
  `stepScale` (what was requested), `realisedStepScale` (what was applied),
  `updateScale` (the factor the budget imposed), `trimmedGenes` and an
  `update` object — changed genes, `l1`, `l2`, `rms`, `maxAbs`,
  `relativeL2`, `relativeRms` — reported for the whole update and split by
  `biases` / `weights` and `hidden` / `output`. Scorer-guided candidate lines
  carry the same fields per attempt or ladder rung, so a realised update norm
  sits beside the `scoreDelta` it produced.
- **An unusable budget is refused**, not ignored: a zero, negative or
  non-finite budget (or `--trust-region-max-genes 0`) fails before the corpus
  is read, and a budget cannot bound a non-finite update norm.

```mermaid
flowchart TD
    A[accumulate epoch] --> B["apply at --step-scale → proposal"]
    B --> C[measure the update:<br/>changed genes, L1 / L2 / RMS, relative]
    C --> D{within every<br/>configured budget?}
    D -- yes --> F[candidate as proposed]
    D -- no --> E["re-apply at step × budget ÷ measured"] --> F
    F --> G{--trust-region-max-genes<br/>exceeded?}
    G -- yes --> H[hold all but the largest moves] --> I
    G -- no --> I[candidate creature]
    I --> J[journal requested step,<br/>realised step and realised norms]
```

`scripts/run-trust-region-experiment.sh <rust_scorer>` runs the same creature,
corpus, seed and epoch budget through an unbudgeted control arm and one arm per
`BUDGETS=` entry, printing each arm's accepted epochs, scorer gain, realised
update norm, wall clock and wins/hour. Point it at production with
`CREATURE=` / `DATA_DIR=` to choose a budget on a current production-size
creature.

### Variational weights experiment (issue #248)

An experiment with Bayes by Backprop
([Blundell et al., 2015](https://proceedings.mlr.press/v37/blundell15.html))
inside the existing epoch loop. The ordinary trainer is the control. Only a
deterministic mean-weight creature leaves the run; the posterior is dropped at
the end.

**This changes the default.** A `train` run (CLI or C ABI) that names no mode
draws one per run: three in four stay `ordinary`, one in four is `variational`.
The draw is seeded by `--variational-seed`, else the run `--seed` / `"seed"`,
else a fresh seed that is recorded (record sampling still uses seed `1`). A
caller that always passes the same seed therefore always draws the same arm.

```bash
cargo run -p neat_ai_backpropagation --release -- train \
  ~/src/GRQ-cluster/network.json /tmp/grq-train-slice \
  --variational-mode variational --seed 7 \
  --scorer ../NEAT-AI-scorer/target/release/rust_scorer
```

| Flag | Range | Drawn from (when unset) |
| ---- | ----- | ----------------------- |
| `--variational-mode` | `ordinary`, `variational`, `jitter`, `point-estimate` | `ordinary` 3 : `variational` 1 |
| `--variational-trainable-fraction` | (0, 1] | `0.1`, `0.25`, `1.0` |
| `--variational-prior-scale` | [1e-12, 1000] | `0.05`, `0.2`, `1.0` |
| `--variational-posterior-scale` | [1e-12, 1000] | `0.001`, `0.005`, `0.02` |
| `--variational-kl-strength` | [0, 1000000] | `0.01`, `0.1`, `1.0` |
| `--variational-samples` | 1 to 64 | `1`, `2`, `4` |
| `--variational-max-weights` | 1 to 1000000 | `1024`, `4096` |
| `--variational-seed` | 64-bit unsigned | run seed, else fresh |
| `--variational-held-out` | data directory | none (evaluated only) |

The C ABI takes the same settings as camelCase fields nested under
`"variational"`: `mode`, `trainableFraction`, `priorScale`, `posteriorScale`,
`klStrength`, `samples`, `maxWeights`, `seed` and `heldOut`. An out-of-range
value is refused, even when the effective mode ignores it. The CLI mode
`point-estimate` is `pointEstimate` in JSON, the run record and the tag.

An explicit `trainableFraction` wins over a drawn `maxWeights`: the cap is
raised to what the fraction wants (at most 1000000) and recorded as
`constrained`. An explicit `maxWeights` still caps it, and a drawn cap still
caps a drawn fraction.

The held-out directory is checked before training: it must hold `.bin` files,
each a non-zero whole number of records.

- **Opt out** with `--variational-mode ordinary`, or
  `"variational":{"mode":"ordinary"}`. `best.json` and `journal.jsonl` are then
  byte-identical to the trainer without the experiment; `variational-run.json`
  is the only extra file.
- **Replay** with `--seed <runSeed> --variational-seed <settings.seed>` plus
  the recorded setting values, and the same creature, data and run flags.
- **Replay identity** (`runId`) hashes the experiment and crate versions, the
  run seed, the effective setting values and experiment seed (not their
  sources), the backprop config, apply options, trust region, ladder,
  acceptance settings, `acceptAlways`, `maxBacktracks`, cost, output weights,
  `targetError`, record sampling, epochs, the record budget, the creature text
  and the corpus fingerprint. The deadline, output directory, scorer path,
  trace store and held-out directory are left out.

#### The model

- Prior `N(m_i, s_p²)` per trained weight, centred on the parent's weight
  `m_i`; `s_p` is the prior scale.
- Posterior `N(μ_i, σ_i²)` with `w = μ + σε` and `σ = softplus(ρ)`. `μ` starts
  at the parent's weight and `σ` at the posterior scale.
- Gaussian likelihood with `τ²` fixed at the incumbent's baseline MSE.
- Objective `J = E[mean e_r / (2τ²)] + λ·KL(q‖p) / (N·O)` over `N` records and
  `O` outputs, where `e_r` is the record's (output-weighted) MSE and `λ` the KL
  strength. Each minibatch keeps the same KL weight.
- Adam updates `μ` and `ρ`. A minibatch holds at least 8 records, bar the last
  of an epoch.
- The forward pass is `neat-core`'s `activate_and_trace`, and its
  `apply_derivative` is reused where it is the true derivative. Its propagate
  loop is **not** used: it proposes target values, not `dLoss/dw`, which the
  reparameterisation estimator needs.

#### In the epoch loop

- One pass over the same record sample, in at most 64 optimiser steps.
- The mean-weight clone is judged once by the ordinary gate (slice MSE or
  scorer), with no backtracking.
- A rejected proposal rolls the posterior back and halves the step (`jitter`
  keeps its step). A non-finite value also rolls back and halves the step (no
  effect under `jitter`). That epoch journals a `nonFiniteEpoch` line with
  `epoch` and `incumbentMse`, still honours `targetError`, and is not counted
  in `completedEpochs`.
- The deadline is read after each record; an unfinished minibatch is dropped,
  and with no completed step there is no candidate.

```mermaid
flowchart TD
    A[epoch: one pass over the sample] --> B[sample weights per minibatch]
    B --> C[pathwise gradient → Adam step on μ, ρ]
    C --> D[mean-weight clone]
    D --> E{ordinary gate accepts?}
    E -- yes --> F[keep clone and posterior]
    E -- no --> G[roll back posterior, step ÷ 2]
    C -- non-finite --> G
```

#### Limits

- Weights only; every bias is held.
- Never trained: frozen synapses, weights outside `--outputs-only` /
  `--hidden-only`, `IF` condition links, and links into `STEP`, `BIPOLAR` or
  constant neurons. At most `maxWeights` weights are trained.
- The pathwise gradient is approximate across `IF` branch switches.
- The step-scale ladder, a trust-region budget, cost `MAE`,
  `disableWeightAdjustment`, a non-zero L1/L2 weight decay or no eligible weight
  cannot run it. A drawn mode is
  then recorded as `constrained` to `ordinary`; an explicit non-ordinary mode is
  refused.
- `maximumWeightAdjustmentScale` and `limitWeightScale` bind every non-ordinary
  mode as they do the ordinary trainer: each mean's move from the incumbent's
  weight, then its magnitude, is clamped before the proposal.
- A non-ordinary mode does not use `stepScale`, `maxBacktracks`, the bias
  clamps, `generations`, `plankConstant` (bar the reported update statistics),
  `disableBiasAdjustment`, the L1/L2 bias decays, `sparseRatio`,
  `normaliseGradients` or `trainingMutationRate`. The learning rate only counts
  through its schedule relative to the initial rate; an initial rate of 0 moves
  nothing. `jitter` ignores the rate altogether. `unusedRunOptions` in the run
  record lists them.
- The estimated memory of a training epoch may not exceed 1 GiB
  (`MEMORY_LIMIT_BYTES`): the posterior and optimiser state twice, the minibatch
  arrays and the compiled networks held at once (16 bytes a synapse, 192 a
  neuron; one network for `point-estimate` and `jitter`, `samples` for
  `variational`). Over it, drawn `samples` are lowered to fit and recorded as
  `constrained`; explicit `samples`, or not even one sample fitting, cannot run
  (a drawn mode is constrained to `ordinary`, an explicit one refused). A
  posterior predictive report holds 17 networks and is skipped, with a memory
  reason in `diagnosticsSkipped`, when it would exceed the limit.
- Trace-store traces hold no accumulated learning for these epochs.

#### Run record and provenance

Each `train` run writes `<output-dir>/variational-run.json`, whatever its mode.
A request refused before training starts writes none, and leaves any earlier
run's file in place.

| Field | Meaning |
| ----- | ------- |
| `runId`, `settings` | Replay identity; each value with its source (`explicit`, `drawn`, `constrained`: forced to what the run can or must honour) |
| `noiseVariance` | The `τ²` used (at least `1e-12`) |
| `coverage`, `usage`, `epochs` | Trained and excluded weights, work done, per-epoch results |
| `status` | `completed`, `timedOut`, or `incomplete` (the run failed part-way) |
| `enabled` | The effective mode was not `ordinary` |
| `contributed` | An accepted non-ordinary epoch moved a weight off the incumbent it replaced |
| `attempts`, `unjudgedAttempts` | Candidates built, and those of them the deadline cut before a verdict |
| `elapsedMs`, `trainingMs` | Wall time of the whole run, and up to the diagnostics |
| `outcome` | `noCandidate` (nothing built), `unjudged` (none accepted, every candidate unjudged), `rejected` (at least one judged, none accepted), `acceptedUnverified`, `acceptedNotVerifiedBetter` or `verifiedWinner` |
| `verifiedWinner` | `rust_scorer` over the full corpus, for both parent and exported clone, gained at least `1e-6` |
| `heldOut`, `predictive` | Diagnostics; never used to fit or accept |
| `diagnosticsSkipped` | Which diagnostics the deadline, a timeout or the memory limit skipped, else `null` |
| `unusedRunOptions` | Run options the effective mode does not use; empty for `ordinary` |
| `usage.estimatedPeakBytes`, `usage.memoryLimitBytes` | The training-epoch memory estimate and its limit |
| `usage.posteriorBytes`, `usage.minibatchBytes` | Posterior and optimiser state; per-sample weights, gradients and noise of a minibatch: samples × (2 × total weights + trainable) × 8 (one sample for `point-estimate`, 0 for `jitter`) |

`minibatchBytes` excludes compiled networks. The 1 GiB limit under
[Limits](#limits) covers both; `processPeakRssKb` is what the process used.

`best.json` and `journal.jsonl` are written before the diagnostics. An I/O
error in them fails the run, leaving both on disk and the record `incomplete`,
with the run's totals and outcome.

`sampledLoss` is never evidence of improvement. The corpus fingerprint is
`NEAT-AI-core`'s corpus identity. It covers the widths and each file's name,
size and first and last 64 bytes, so a change in the middle of a file that keeps
its size is missed.

When `contributed` is true (an accepted non-ordinary epoch moved a weight), the
creature gains a `variationalBackpropagation` tag: newest entry first. The newest 16 are
kept in full and older ones as their run ID only; none is dropped, and an
unrecognised entry stays verbatim. Tags
are excluded from the creature `uuid`, so the tag is not part of structural
identity.

#### Controls

Neither control is ever drawn; both pass through the same gate.

- `jitter` moves the chosen weights by random noise at the posterior scale, with
  no gradient. It isolates what random moves alone get past the gate.
- `point-estimate` has the same trainable subset, minibatches, Adam mean step
  and KL mean term (MAP) as `variational`, but no weight noise (`ε = 0`), one
  network per minibatch and no `ρ` step. It isolates the optimiser from the
  weight distribution. The posterior scale only sets its step; `samples` does
  not apply. Its `sampledLoss` is the loss at the means, and it records no `kl`
  or `predictive`.

#### Benchmark

```bash
cargo build --release -p neat_ai_backpropagation && cargo run --release \
  -p neat_ai_backpropagation --example variational_benchmark -- \
  [--out DIR] [--scorer PATH] [--trainer PATH] [--pairs N] [--epochs E]
```

- Two generated fixtures: `plateau` (a learnable target, from an already matured
  creature) and `negative-control` (pure noise, so any win is luck or
  overfitting).
- Four arms (`ordinary`, `jitter`, `point-estimate`, `variational`) share each
  starting creature, corpus, seed and budget, with a separate held-out set.
  `--pairs` defaults to 24 (at most 120).
- `variational` is compared seed by seed with each of the others on verified
  gain, and with `point-estimate` on held-out error too, because verified gain
  is scored on the training corpus.
- Verdict: every comparison is paired seed by seed (more wins than losses,
  two-sided sign test p < 0.05, ties dropped). It is a null result unless
  `variational` beats both `ordinary` and `jitter` on verified gain. The weight
  distribution is credited only if `variational` also beats `point-estimate`
  in both verified gain and held-out error. Failing that, the minibatch
  optimiser is credited if `point-estimate` itself beats both `ordinary` and
  `jitter`; otherwise the result is unresolved, with no evidence for the
  distribution.
- Without `--scorer` the example scores with `neat-core`'s score formula over
  the whole corpus.

##### Results

**Null result for the Bayesian question.** On `plateau`, `variational` reliably
beats `ordinary` and `jitter` (24 wins / 0 ties / 0 losses against each), but
`point-estimate` (same optimiser, no weight noise) does as well, so the gain
comes from minibatch Adam on exact gradients, not from the weight distribution.
On `negative-control`, `variational` does not reliably beat both `ordinary`
(13/4/7, p = 2.632e-1) and `jitter` (10/7/7, p = 6.291e-1): null again. Held-out
error rose for every non-`ordinary` arm there while training-corpus wins were
still "verified": a verified win on that fixture is overfitting.

`plateau`:

| arm | attempts | verified wins | total verified gain | gain/hour | mean ms | peak RSS MB | held-out parent → clone | predictive MSE | predictive std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ordinary | 208 | 5 | 2.951e-4 | 2.856e0 | 16 | 3.8 | 0.050798 → 0.050781 | n/a | n/a |
| jitter | 192 | 24 | 1.676e-2 | 2.218e2 | 11 | 3.7 | 0.050798 → 0.050052 | n/a | n/a |
| point-estimate | 192 | 24 | 2.405e-1 | 2.144e3 | 17 | 3.8 | 0.050798 → 0.040908 | n/a | n/a |
| variational | 192 | 24 | 2.395e-1 | 1.677e3 | 21 | 3.8 | 0.050798 → 0.040937 | 0.040845 | 1.620e-2 |

`negative-control`:

| arm | attempts | verified wins | total verified gain | gain/hour | mean ms | peak RSS MB | held-out parent → clone | predictive MSE | predictive std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ordinary | 192 | 16 | 1.427e-4 | 1.142e0 | 19 | 3.8 | 0.092716 → 0.092705 | n/a | n/a |
| jitter | 192 | 13 | 5.170e-4 | 7.722e0 | 10 | 3.8 | 0.092716 → 0.092858 | n/a | n/a |
| point-estimate | 192 | 11 | 1.131e-3 | 1.036e1 | 16 | 3.8 | 0.092716 → 0.093160 | n/a | n/a |
| variational | 192 | 13 | 1.155e-3 | 7.993e0 | 22 | 3.8 | 0.092716 → 0.093080 | 0.093076 | 1.513e-2 |

`variational` minus `point-estimate`, seed by seed (wins/ties/losses; a
held-out win is a lower error):

| fixture | verified gain | held-out error |
| --- | --- | --- |
| `plateau` | 8/0/16, p = 1.516e-1 | 10/0/14, p = 5.413e-1 |
| `negative-control` | 10/10/4, p = 1.796e-1 | 17/0/7, p = 6.391e-2 |

Timings (training time, `trainingMs`) and hourly rates are indicative only
(shared parallel host). On
`plateau` the posterior predictive MSE (0.040845) is slightly below the
mean-weight clone's (0.040937); on `negative-control` they barely differ
(0.093076 and 0.093080). The real `rust_scorer` (NEAT-AI-scorer at commit
81fd11d) gave the same wins and findings. Two small synthetic fixtures
(2 inputs, 6 hidden) say nothing about production-size creatures.

### Train record sampling (issue #77)

`train --max-records N` is a **rate**, not a prefix. NEAT-AI forwards
`TrainOptions.trainingSampleRate` as `--max-records`, and its TypeScript
`selectFileSampleIndexes` draws the same fraction from *every* `.bin`
file. Taking the first *N* records in scan order instead would over-fit
the earliest files of the corpus and never look at the later years, so
`train` ports the TypeScript selection:

1. Total the records across the directory, then resolve the cap to a rate
   of `N / total_records` (capped at `1.0`).
2. Per file, shuffle the record indexes with a `--seed`-derived RNG,
   take `ceil(file_records × rate)` of them, and **sort the take
   ascending** so disk reads stay sequential.
3. Use that one sample for the whole run — baseline MSE, every epoch's
   accumulate, and every candidate's post-apply MSE — so an accept /
   rollback decision always compares like with like.

Because the per-file take is ceiled, the realised count can exceed `N` by
at most one record per file. That is the TypeScript behaviour and the
contract this crate matches.

| Flag | Effect |
| ---- | ------ |
| `--max-records N` | Sample a rate of `N / total_records` from every file |
| `--seed S` | Reproducible draw — same seed, same records, same MSE |
| `--disable-random-samples` | Skip the shuffle: each file's leading prefix (NEAT-AI `disableRandomSamples`) |

The header line of `journal.jsonl` records `maxRecords`,
`sampledRecords`, `totalRecords` and `disableRandomSamples`, so a remote
runner can audit which slice an epoch scored.

```mermaid
flowchart TD
    A["--max-records N"] --> B["rate = N / total records"]
    B --> C{"--disable-random-samples?"}
    C -- no --> D["shuffle indexes<br/>(seeded by --seed)"]
    C -- yes --> E[keep 0..n order]
    D --> F["take ceil(file records × rate)"]
    E --> F
    F --> G[sort ascending]
    G --> H[one sample per run]
    H --> I[accumulate]
    H --> J[before / after MSE]
```

### Train trace store (issue #78)

`train --trace-store DIR` is NEAT-AI's `TrainOptions.traceStore`. The
TypeScript trainer snapshots `creature.traceJSON()` whenever an
iteration makes the network worse, and those snapshots are how a failed
fine-tune gets diagnosed gene by gene. `train` writes the same wire
format, so a Rust epoch is as debuggable as a TypeScript one:

| Epoch outcome | Artifact |
| ------------- | -------- |
| Lowered the best MSE | `<output-dir>/best-trace.json` (beside `best.json`) |
| Did not | `<store>/failed/epoch-<N>.json` |

Only an epoch that judged a candidate files a trace.

The split keys off the MSE, not off the accept flag, so under
`--accept-always` a kept-but-worse candidate is still filed as a failed
candidate. Without `--trace-store` no trace is written at all.

A trace is a NEAT-AI `CreatureTrace`: the ordinary UUID-only creature
export with a `trace` object added to every gene the epoch accumulated.
Neuron `trace` is NEAT-AI's `NeuronState` (`count`, `totalBias`,
`totalAdjustedBias`, `hintValue`, `maximumActivation`,
`minimumActivation`, `totalActivation`, `totalErrorAbsolute`,
`noChange`); synapse `trace` is its `SynapseState` (`count`, the
positive / negative activation and adjusted-value masses, and their
counts). A gene with a zero accumulation count carries no `trace` key,
matching `traceJSON()`'s own `if (state.count)` guard, and — as in
TypeScript — constant neurons are never traced.

The genes in the artifact are the **candidate** the epoch produced (the
creature that was measured better or worse); the `trace` state is the
accumulation over the incumbent that proposed it. That is the same
pairing NEAT-AI writes, and it is what makes a rejected candidate
readable: the weights that were tried, beside the evidence that argued
for them.

```mermaid
flowchart TD
    A[epoch: accumulate on incumbent] --> B[apply → candidate]
    B --> C{post-apply MSE lower<br/>than best so far?}
    C -- yes --> D["&lt;output-dir&gt;/best-trace.json"]
    C -- no --> E["&lt;store&gt;/failed/epoch-N.json"]
    A -. per-gene trace state .-> D
    A -. per-gene trace state .-> E
```

NEAT-AI's `RustTrainDirBridge` drives both ends of that store (issue #81):
it passes `TrainOptions.traceStore` through as `--trace-store`, and reads
`<output-dir>/best-trace.json` back as `TrainingResult.trace` instead of
synthesising one from `best.json`. An older binary that predates the flag
fails the run loudly with clap's unknown-argument error — rebuild this
crate rather than dropping the option.

`--learning-rate` is the *initial* rate; `--learning-rate-strategy`
(`fixed`, `decay`, `adaptive`, `warm-restart`) plus `--learning-rate-decay`
schedule it per epoch, and each epoch's resolved rate is journalled as
`learningRate`. `decay` multiplies by the decay factor each epoch; `adaptive`
decays by its square root and then boosts ×1.1 while the error improves, ×1.3
on a plateau, or cuts by up to half when it worsens (capped at 1);
`warm-restart` follows a cosine from the initial rate down to
`initial × decay^10` and restarts every 10 epochs. `--normalise-gradients` divides multi-path gradients by
`sqrt(path count)` (NEAT-AI #1872) so dense graphs stop multi-counting a
neuron's signal.
Recurrent / re-entrant creatures are refused by `train` (CLI and C ABI)
through the shared `creature_io::load_forward_only_creature` loader
(issue #54).

### Output validation gate (issue #94)

No trained creature leaves this crate uncertified. `train` validates the
creature it finishes with through `neat_core::creature_validate` — the shared definition of
a valid creature (NEAT-AI#3800). Nothing is re-implemented here.

Backpropagation moves values rather than topology, so the failure it is
most likely to produce is numeric: a diverged run whose biases go `NaN`
or infinite. Such a creature serialises its biases as `null` and only
breaks later, in whatever tries to load it. The gate stops it at the
point it was produced, naming the run, neat-core's `reason` and message,
and the offending neuron or synapse index.

```mermaid
flowchart TD
    A[epochs finish] --> B[validate::TrainedTopology::assert_valid]
    B -- Ok --> C[scorer → best.json → TrainResult]
    B -- ValidationFailure --> D[run fails loudly<br/>no best.json written]
```

`validate::TrainedTopology` pins the source creature's neuron and synapse
counts and passes them as `ValidateOptions::neurons` / `connections`, so
the check also proves training preserved the topology;
`forward_only: true` holds the output to the same feed-forward contract
the loader demanded of the input. The gate runs **once per completed
run** — not per epoch, and not on load: an externally-supplied creature
is not this crate's bug to report, and the per-epoch `candidate.json`
dumps are working state rather than a returned creature.

### Creature identity — no inherited `uuid` (issue #101)

A creature-level `uuid` is a **content hash**: NEAT-AI derives it as a v5
UUID over the creature's neurons (`uuid`, `type`, `bias`, `squash`,
`frozen`), its synapses (`fromUUID`, `toUUID`, `weight`, `type`,
`frozen`) and `input`. Backpropagation's whole job is to move biases and
weights, so a trained creature never has its source creature's identity.

`best.json` — and the identical bytes returned as `bestCreatureJson` —
therefore carry **no top-level `uuid`**. The consumer derives it from the
content it actually received, which is what `neat_core`'s exporter
already does everywhere else in this crate. Emitting the source uuid
would be worse than useless: NEAT-AI's `makeUUID` short-circuits on a
uuid that is already present and never recomputes it, and `Fitness`
deduplicates its evaluation queue by uuid — so a trained creature wearing
its parent's identity can be handed a score it never earned.

Two things are deliberately **not** dropped:

- **`tags`** are excluded from the uuid hash, so pedigree tags
  (`name`, `lamarck`, `intelligentDesign`, …) survive the round trip
  alongside the `score` / `error` / `backpropagation` stamps and the
  `variationalBackpropagation` provenance (issue #248).
- **Per-neuron `uuid`** is a stable identity label and an *input* to the
  creature hash, not the hash itself — it is preserved verbatim.

```mermaid
flowchart LR
    A["source creature<br/>uuid: abc…<br/>tags: name, lamarck"] --> B[train moves<br/>biases + weights]
    B --> C["best.json / bestCreatureJson<br/>no uuid<br/>tags: name, lamarck, score, error"]
    C --> D[consumer re-derives<br/>uuid from content]
```

### Train deadline and partial results (issue #213)

`train` can be bounded by a wall-clock deadline, so a caller gets control
back in time instead of waiting for the whole corpus. The core entry point
is `run_train_until(req, deadline: Option<&Deadline>)`. `run_train(req)` is
unchanged and equals `run_train_until(req, None)`: with no deadline, the
existing unbounded behaviour, acceptance and validation apply.

`Deadline` (module `deadline`) is an absolute instant in milliseconds since
the Unix epoch, held as a `u64`. `Deadline::at_epoch_ms(ms)` reads the system
clock; `Deadline::with_clock(ms, clock)` injects a clock for deterministic
tests. A deadline is expired once the clock reads `ms` or later. A system
clock before 1970 reads `0`, so it never expires early, and overflow
saturates.

The deadline is **cooperative**. Nothing preempts a running scorer process
or a single batch; the run notices expiry only at the check points below.
Expiry starts no new unbounded scan, and a timed-out run never re-scores the
corpus.

The candidate branch `issue-neat-ai-4073-train-deadline` checked the deadline
only at epoch boundaries (a check before each epoch). That is not sufficient,
so the deadline is checked inside the epoch, at the check points below.

```mermaid
flowchart TD
    A["check: entry"] --> B["check: each 32-record batch<br/>of baseline error"]
    B --> C["check: epoch top"]
    C --> D["check: each accumulated record"]
    D --> E["check: each 32-record batch of candidate error<br/>(plain MSE and each ladder rung)"]
    E --> F["check: before each backtracking retry"]
    F --> G["check: before every external scorer launch"]
    G --> H["Completed, or TimedOut<br/>with a timedOut journal line"]
```

The chain is simplified: the record, batch and retry checks repeat.
Any check that finds the deadline expired stops the run as `TimedOut` at
that point. The exception is the post-training variational diagnostics
(issue #248): they are skipped and recorded in `diagnosticsSkipped`, and the
status is not changed.

When expiry cuts accumulation short under plain MSE acceptance, the learning
from the records already read is applied **once**, with no backtracking. If
accumulation completed but the deadline expired before or during the candidate
error scan, the epoch's learning is applied **once** instead, again with no
backtracking. Either way the candidate is verified over the first *N* records,
where *N* = min(records read, 256), and the epoch is journalled with
`partial: true`. That is a bounded comparison of two actual measurements, not
a full-corpus figure.

Under plain MSE the partial candidate is kept **only if it lowers the error on
those same *N* records**. The one exception is `--accept-always`
(`accept_always`), which keeps the verified candidate even when it did not
lower the error. `--accept-always` is refused under scorer acceptance, so the
exception does not arise there.

Scorer-guided and ladder modes do not take this path. In scorer-guided
acceptance, an interrupted candidate scan keeps the incumbent and records no
epoch. In ladder mode, each rung's candidate error scan is also interrupted per
32-record batch. A rung whose scan is cut short is never judged on its partial
figure, so the epoch is dropped and the incumbent kept. Previously accepted
weights are always retained.

When a scorer is configured but a timeout leaves changed weights without a
best-creature score, `best.json` removes the input's `score`, `error` and
`backpropagation` tags. Other tags are preserved; the old measurements do not
describe the changed weights.

`TrainResult` carries `baseline` and `best`, each an `ErrorMeasure`, in
place of `baseline_mse` and `best_mse`:

| Variant | Meaning |
| ------- | ------- |
| `Full { mse, records }` | The whole selection was measured |
| `Partial { mse, records }` | Only the first *N* records were measured; not comparable to a `Full` figure |
| `Unmeasured` | Nothing was scored; no error value is invented |

`TrainResult` also carries `status: TrainStatus`, either `Completed` or
`TimedOut { phase, completed_epochs, weights_changed }`. The `phase` is one of
`start`, `baselineEvaluation`, `epochStart`, `accumulation`,
`candidateEvaluation`, `backtracking` or `scoring`. `completed_epochs` counts
the journalled non-partial epochs that judged a candidate (not
`nonFiniteEpoch` lines), including one whose backtracking search was cut short;
partial epochs are journalled but not counted. To tell whether a run timed out,
read `TrainResult.status`.

A timed-out run ends `journal.jsonl` with a final line `"kind":"timedOut"`
carrying the keys `phase`, `completedEpochs`, `weightsChanged` and
`deadlineEpochMs`. Only a timed-out run writes that line. Epoch lines gain
`partial`, which defaults to `false` when absent.

The CLI keeps its `train: baseline_mse=… best_mse=…` line format and prints
`n/a` where there is no full measurement.

#### Deadline in the C ABI and CLI (issue #214)

The C ABI and the CLI expose the same absolute deadline, in whole
milliseconds since the Unix epoch, as a non-negative integer:

- C ABI: request field `"deadlineEpochMs"`. `null` or omitted is unbounded.
- CLI: `train --deadline-epoch-ms <MS>`, same unit and semantics.

The deadline is absolute, so a caller forwards it without restarting a
budget. A value of `0` or `1` is already expired, and expiry before any work
returns an honest no-progress result. A negative, fractional, string or other
non-integer value is rejected. The C ABI returns
`NEAT_BACKPROP_ERR_INVALID_ARGUMENT` with a message that begins
`invalid train request JSON` and names `deadlineEpochMs`. The CLI fails with
a clap error that names `--deadline-epoch-ms` and exits non-zero.

The deadline is cooperative, with the same check points as the #213 section
above. A running 32-record batch or scorer process is not preempted.

Every response and every `train` run carries the new fields:

- `timedOut` (bool) and `timeout`, which is `null` unless the run timed out.
  Otherwise `timeout` is `{"phase", "completedEpochs", "weightsChanged",
  "deadlineEpochMs"}`.
- `completedEpochs` counts journalled non-partial epochs that judged a
  candidate (not `nonFiniteEpoch` lines), including rejected
  epochs and an epoch whose backtracking was cut short by the deadline. A
  deterministic rejected epoch can stop a run before the requested count.
- `baselineMeasure` and `bestMeasure`, each one of the kinds below.

| Measure | Meaning | `baselineMse` / `bestMse` |
| ------- | ------- | ------------------------- |
| `{"kind":"full","mse","records"}` | The whole selection was measured | number |
| `{"kind":"partial","mse","records"}` | Mean over only the first `records`; not comparable to a full-corpus figure | `null` |
| `{"kind":"unmeasured"}` | Nothing was scored; no value is invented | `null` |

Without a deadline, `baselineMse` and `bestMse` are always numbers, as before.
A timed-out run still returns OK with the best creature found so far. Its
`bestCreatureJson` holds the learned weights from accepted partial epochs, and
equals the input when `weightsChanged` is false.

The CLI writes `<output-dir>/result.json` on every `train` run. It holds the
same JSON object as the C ABI response. Every run also writes
`variational-run.json` (issue #248). `train` leaves stdout empty. A
timed-out CLI run prints a line to stderr and exits `0`. A `capabilities`
subcommand prints the capability JSON to stdout.

##### Capability probe

`const char *neat_backprop_capabilities(void)` returns this static JSON. The
CLI prints the same JSON from `capabilities`:

```json
{"abiVersion":1,"version":"<crate version>","capabilities":{"cost":{"version":1,"requestField":"cost","cliFlag":"--cost","values":["MSE","MAE","RMSE"]},"deadline":{"version":1,"requestField":"deadlineEpochMs","cliFlag":"--deadline-epoch-ms","unit":"epochMilliseconds","resultFile":"result.json"},"outputWeights":{"version":1,"requestField":"outputWeights","cliFlag":"--output-weights","costs":["MSE","RMSE"]},"targetError":{"version":1,"requestField":"targetError","cliFlag":"--target-error"},"variational":{"version":1,"requestField":"variational","cliFlag":"--variational-mode","modes":["ordinary","variational","jitter","pointEstimate"],"resultFile":"variational-run.json"}}}
```

The ABI version stays `1`, because the change is additive. A caller must not
send `deadlineEpochMs` or `--deadline-epoch-ms` unless it has probed for the
capability. An old library lacks the symbol and rejects unknown request
fields. An old CLI lacks the `capabilities` subcommand and rejects unknown
flags.

##### Compatibility matrix

| Caller | Engine | Deadline sent | Outcome |
| ------ | ------ | ------------- | ------- |
| Old | Old | No, the caller cannot send one | Legacy behaviour |
| Old | New | No, the caller does not know the field | Legacy deadline behaviour (unbounded). The new response fields are additive and ignored. The variational mode is still drawn (issue #248) |
| New | Old | Must not be sent. The probe finds no `neat_backprop_capabilities` symbol | The old engine rejects `deadlineEpochMs` as an unknown field. The caller must probe and diagnose. The fallback lives in the NEAT-AI adapter, not in this repository |
| New | New | Yes, once the probe reports `deadline` version `1` | A bounded run. A timed-out run returns OK with the best creature so far |

```mermaid
flowchart TD
    P["Caller probes capability"] --> Q{"deadline v1 reported?"}
    Q -->|no| L["Send no deadline<br/>(unbounded, as before)"]
    Q -->|yes| R["Send absolute deadlineEpochMs"]
    R --> S["Engine checks at the issue 213 points"]
    S --> T{"Deadline expired?"}
    T -->|no| U["Completed: timedOut false, timeout null"]
    T -->|yes| V["OK with timedOut true<br/>and the best creature so far"]
```

Native coverage: `backpropagation/tests/native_deadline.rs` runs the real C
ABI, the built `cdylib` (loaded with `dlopen` in a child process) and the real
CLI against one productive fixture, each under an outer timeout, so a hang
fails the test rather than stalling the suite.

## C ABI — in-process `trainDir` (issue #84)

NEAT-AI reached this crate by **spawning** the CLI, which costs a process
launch and a JSON temp directory on every memetic `trainDir`. The crate
also ships a `cdylib` exposing the same `train` contract as C symbols a
Deno FFI (or any C) caller can `dlopen`:

```bash
cargo build --release -p neat_ai_backpropagation
# target/release/libneat_ai_backpropagation.{dylib,so,dll}
```

Declarations live in
[`include/neat_ai_backpropagation.h`](./include/neat_ai_backpropagation.h);
the implementation is `backpropagation/src/ffi.rs`.

| Symbol | Purpose |
| ------ | ------- |
| `neat_backprop_abi_version() -> uint32_t` | Wire-contract revision (currently `1`) |
| `neat_backprop_version() -> const char *` | Static NUL-terminated crate version |
| `neat_backprop_capabilities() -> const char *` | Static NUL-terminated capability JSON; probe before sending `deadlineEpochMs` (issue #214) |
| `neat_backprop_train(request, request_len, out) -> int32_t` | One `trainDir` run |
| `neat_backprop_buffer_free(buffer)` | Release a buffer the library produced |

Requests and responses are UTF-8 JSON carried in owned buffers with
explicit lengths (`NeatBackpropBuffer { data, len, capacity }`), so the
caller never guesses a length and never mixes allocators — every buffer
goes back through `neat_backprop_buffer_free`.

The request takes the creature as **JSON text** (`creatureJson`, UUID-only
export), not a path, so nothing round-trips through a temporary file.
Every other field is optional and defaults to the matching CLI `train`
flag — `epochs`, `maxRecords`, `seed`, `disableRandomSamples`,
`learningRate`, `learningRateStrategy`, `learningRateDecay`,
`normaliseGradients`, `maximumBiasAdjustmentScale`,
`maximumWeightAdjustmentScale`, `stepScale`, `trustRegion`,
`stepScaleLadder`, `outputsOnly`, `hiddenOnly`, `acceptance`,
`minScoreImprovement`, `msePreScreen`, `acceptAlways`, `maxBacktracks`,
`scorer`, `traceStore`, `variational` — so the sampling (#77), trace-store (#78),
scorer-guided acceptance (#104), step-scale ladder (#106) and
trust-region budget (#109) work is reachable from the ABI, not only from
the CLI. An unknown field is rejected rather than ignored.

`variational` (issue #248) controls the
[variational weights experiment](#variational-weights-experiment-issue-248).
Omitting it does **not** keep the previous behaviour: the mode is drawn. Send
`"variational":{"mode":"ordinary"}` to pin the ordinary trainer, and probe the
`variational` capability first, as an older library rejects the field.

`deadlineEpochMs` (issue #214) is the one optional field with no CLI
default. It is an absolute deadline in whole milliseconds since the Unix
epoch, a non-negative integer. `null` or omitted is unbounded. Any other
value is rejected with status `1`. See
[Deadline in the C ABI and CLI](#deadline-in-the-c-abi-and-cli-issue-214).

`cost` (NEAT-AI #4241) picks the error the run measures: `"MSE"` (the
default), `"MAE"` or `"RMSE"`, matching NEAT-AI's cost names. The CLI
takes the same names as `train --cost`. The cost decides the baseline, every
candidate and the best epoch; the gradient stays plain target − activation, as
it was in NEAT-AI's TypeScript trainer. `baselineMse` and `bestMse` then hold
that cost's error, and the response and the journal's run header echo `cost`.

- RMSE is the square root of the mean squared error over the records, the
  scorer's definition, so it ranks candidates exactly as MSE does. NEAT-AI's
  TypeScript RMSE averaged per-record RMSEs, which weighs large errors less.
- A cost other than MSE applies only under plain acceptance. Scorer-guided
  acceptance judges with the scorer's own cost, so the pair is refused.
- An unknown name is rejected as an invalid request, never read as MSE.
- Probe the `cost` capability before sending `cost`: an older library rejects
  the field.

`outputWeights` weights each output of a multi-output creature, such as one
forecast per horizon with each horizon on its own scale. It takes one
positive, finite weight per creature output; the CLI takes the same as
`train --output-weights w1,w2,…`. Output `i`'s squared error is multiplied by
its weight, then the mean is taken over outputs (`neat-core`'s
`weighted_mse_record`). The weights apply to judging and to training alike:
the baseline, every candidate and the best are measured with the weighted
cost, and each output's blame is seeded as `w · (target − activation)`, so the
gradient descends the same weighted MSE.

- Weights apply to cost `"MSE"` and `"RMSE"` (the square root of the weighted
  mean). Any other cost is refused, as are weights under scorer-guided
  acceptance and weights that are not one positive, finite weight per output.
  Nothing is silently ignored.
- Every weight `1.0` trains exactly as no weights: the same figures and the
  same creature, bit for bit.
- The response and the journal's run header echo `outputWeights` beside
  `cost`; an unweighted run carries no `outputWeights` key.
- Probe the `outputWeights` capability before sending the field: an older
  library rejects it.

`targetError` (NEAT-AI #4241) stops the run early. After each epoch, once the
best error so far, measured with `cost`, is at or below `targetError`, the run
stops. At least one epoch always runs, and a partial or unmeasured best never
stops it. Omitted or `null` runs every epoch. A negative or non-finite value is
refused. The CLI takes the same value as `train --target-error`, and the
journal's run header echoes it. Probe the `targetError` capability before
sending it: an older library rejects the field.

The response carries `bestCreatureJson` (the exact bytes written to
`best.json`), `acceptedEpochs`, the `bestPath` / `journalPath` written, the
trace artefact paths when a store was requested, and the scorer results when
a scorer was supplied. It always carries `timedOut`, `timeout`,
`completedEpochs`, `baselineMeasure` and `bestMeasure`, and `baselineMse` and
`bestMse`, which are nullable from issue #214. A `baselineMse` or `bestMse`
is a number only when its measure is `full`, and is `null` for `partial` or
`unmeasured` (see the table in the deadline section above). Without a
deadline both are always numbers, as before.

Failure is loud at every step: a null pointer, non-UTF-8 bytes, malformed
JSON, a trainer error, or a panic caught at the boundary all return a
non-zero status **and** put the message in the same out buffer. There is
no silent fallback — a caller must never treat an empty buffer as success.

```mermaid
sequenceDiagram
    participant Deno as NEAT-AI (Deno FFI)
    participant Lib as libneat_ai_backpropagation
    participant Train as run_train
    Deno->>Lib: neat_backprop_train(request JSON bytes, out)
    Lib->>Lib: decode request (unknown field or invalid deadlineEpochMs → status 1)
    Lib->>Train: TrainCreature::Json + TrainRequest
    Train-->>Lib: TrainResult / Err(message)
    Lib-->>Deno: status + owned buffer (response JSON or error)
    Deno->>Lib: neat_backprop_buffer_free(out)
```

| Status | Meaning |
| ------ | ------- |
| `0` `NEAT_BACKPROP_OK` | Buffer holds the response JSON |
| `1` `NEAT_BACKPROP_ERR_INVALID_ARGUMENT` | Null / non-UTF-8 / malformed request, or an invalid `deadlineEpochMs` |
| `2` `NEAT_BACKPROP_ERR_TRAIN_FAILED` | The trainer failed; buffer holds its message |
| `3` `NEAT_BACKPROP_ERR_PANIC` | A panic was caught at the boundary |

Retiring the process spawn on the NEAT-AI side (`RustTrainDirBridge.ts`)
is a follow-up in that repository; this crate only owns the library it
`dlopen`s.

## Production win record

[`docs/production-win.json`](./docs/production-win.json) keeps the recorded
result on the GRQ production creature and corpus: forward MSE parity with the
TypeScript trainer on 256 records of `A-2007.bin`, and a full-corpus
`rust_scorer` win of Δ `+2.84e-5` (score `0.347586415202` →
`0.347614794359`, 2,262,277 records). The `compare` / `diff` / `sweep`
harness that produced it has since been removed; `train` with `--scorer` is
how a new win is measured.

## Dependency updates

Dependabot ([`.github/dependabot.yml`](./.github/dependabot.yml)) raises the
updates of everything this repository pins from outside: crates.io
dependencies, GitHub Actions and the hash-pinned codespell. Each new release
waits **seven days** (`cooldown`) first, so a freshly-hijacked one is not
proposed while it is still being caught upstream. Two things skip the wait:

- **Security updates**, which Dependabot raises as soon as the advisory lands.
- **stSoftwareAU's own actions**, because a new release is how a fix reaches
  this repository.

`neat-core` is ignored outright. It is a release-tag pin that
[`scripts/family-pins.sh`](./scripts/family-pins.sh) moves on every PR
(issue #153).

```mermaid
flowchart LR
    A[external release] --> B{"published ≥ 7 days ago?"}
    B -- no --> C[held by Dependabot]
    C --> B
    B -- yes --> D[Dependabot PR]
    S[security advisory] --> D
    E[stSoftwareAU action release] --> D
    F[neat-core release tag] --> G[family-sync<br/>family-pins.sh]
    D --> H["ci.yml — cargo-deny, clippy, tests"]
    G --> H
    H --> I[merge]
```

`scripts/check-dependabot-config.py` gates that policy in `quality.sh` and CI:
it fails if crates, actions or codespell stop being updated, if an external
release could skip or shorten the wait, if our own actions are held back, or if
Dependabot is left to move `neat-core`.

## Lockfile integrity

Dependabot's wait governs which *versions* arrive; it says nothing about
whether `Cargo.lock` still describes what crates.io published. Nothing reports
that divergence. `cargo` does not compile a substituted entry — it re-resolves
against the crate's real manifest and silently rewrites the lockfile back, and
under `--locked` it refuses with a generic "cannot update the lock file" error
that names no crate. So a substituted sub-dependency and a legitimate upstream
rename look identical to a reviewer, which is how issue #148 spent a triage
cycle on `serde_json` swapping `ryu` for `zmij` (a real, same-author rename).

`scripts/check-lockfile-integrity.sh` makes the comparison explicit. It fetches the crates.io
sparse index for every registry package in the lockfile and fails unless, for
each one, the recorded sha256 matches the registry's `cksum` for that exact
version and every recorded dependency is genuinely declared (normal or build
kind, honouring `package` renames) by that version's published manifest.
Dangling references, non-crates.io sources and missing checksums fail too.

```mermaid
flowchart LR
    A[Cargo.lock] --> B["check-lockfile-integrity.sh"]
    C["index.crates.io<br/>cksum + declared deps"] --> B
    B -->|match| D[verified]
    B -->|"substituted, altered or unpublished"| E["exit 1 — quality.sh and CI fail"]
    B -->|index unreachable| F["exit 2 — unverified, never a pass"]
```

An unreachable index is exit 2, not a pass: an unverified lockfile must never
look like a verified one. `scripts/test-check-lockfile-integrity.sh` drives the
gate offline against fixture lockfiles and index snapshots, so the rules
themselves are tested without the network.

## Dependency review

[`security.yml`](./.github/workflows/security.yml) runs two complementary
advisory gates on every pull request. `rustsec/audit-check` scans the resolved
graph as a whole; `actions/dependency-review-action` scans the *diff* — the
crates the PR itself adds or upgrades — and comments the summary on the PR.

```mermaid
flowchart LR
    A[PR to Develop] --> B["ci.yml security job<br/>include-dependency-review: true"]
    B --> C["rustsec/audit-check<br/>resolved graph"]
    B --> D["dependency-review-action<br/>crates this PR adds"]
    D --> E[advisory summary<br/>commented on the PR]
    C --> F[ci-required]
    D --> F
    F --> G[merge]
```

`scripts/check-dependency-review.sh` gates that policy in `quality.sh` and CI:
it fails if the step is missing or pinned to a movable tag, if the
`include-dependency-review` input stops defaulting to `true`, if any caller
passes `include-dependency-review: false`, or if no caller reaches the
reusable workflow on a `pull_request` event.

`rustsec/audit-check` compiles `cargo-audit` from source (~186s) whenever the
binary is missing from `PATH`, so `security.yml` first installs the prebuilt,
checksum-verified binary with `taiki-e/install-action` — the same action
`ci.yml` uses for `cargo-deny`. The audit itself, its `token:` and its failure
on an advisory are unchanged. `scripts/check-cargo-audit-workflow.sh` gates
that shape in `quality.sh` and CI: it fails if the audit step is removed,
unpinned or loses its `token:`, or if the SHA-pinned `cargo-audit` install is
missing or runs after the audit (issue #204).

## Code scanning

`security.yml` only asks whether a *dependency* carries a known advisory.
[`codeql.yml`](./.github/workflows/codeql.yml) analyses this crate's own
Rust with CodeQL's `security-and-quality` queries, and runs on a weekly
schedule as well as on pull requests — so a newly published query pack is
applied even in a week with no PR.

```mermaid
flowchart LR
    A[PR to Develop] --> C[codeql.yml]
    B["weekly cron<br/>Mon 04:30 UTC"] --> C
    P[push to Develop] --> C
    C --> D["CodeQL init<br/>(rust, build-mode none)"]
    D --> E[analyse]
    E --> F[Security tab<br/>code scanning alerts]
```

`scripts/check-codeql-workflow.sh` gates that policy in `quality.sh` and CI:
it fails if the workflow is missing, skips `Develop`, has no schedule (or one
slower than weekly), cannot upload results (`security-events: write`), does
not analyse Rust, is missing either CodeQL step, or pins an action to a
movable tag instead of a commit SHA. It also fails if CI no longer runs the
activity check below in a way that can fail the build.

The workflow can also be switched off in the repository's Actions settings
without any file changing. The timestamps suggest that switching CodeQL default
setup on does that, and that switching default setup off again does not switch
the workflow back on. No CodeQL analysis ran here between 2026-09-27 and
2027-01-02 (issue #293). `scripts/check-codeql-activity.sh` asks the GitHub API
and fails CI on every non-draft pull request, and `quality.sh` where `gh` is
signed in, when the workflow is not active or its newest `Develop` run is more
than 8 days old. It does not judge whether that run passed. To repair it (needs
write access):

```bash
gh workflow enable codeql.yml -R stSoftwareAU/NEAT-AI-Backpropagation
gh workflow run codeql.yml -R stSoftwareAU/NEAT-AI-Backpropagation --ref Develop
```

## Secrets detection

CodeQL reads code, not credentials. A secret committed by accident cannot be
undone by a revert — it has to be rotated — so
[`gitleaks.yml`](./.github/workflows/gitleaks.yml) scans the pull request diff
before it reaches `Develop`.

The scan is NEAT-AI-core's shared action, pinned to a core commit SHA
(NEAT-AI-core#1116). The one gitleaks version the family runs lives there, and so
does failing the job when the scan cannot see the pull request's commits. It is
the free, open-source program and needs no licence or secret, so a pull request
from Dependabot is scanned the same way.

```mermaid
flowchart LR
    A[PR to Develop] --> B["NEAT-AI-core's gitleaks action<br/>pinned by commit SHA"]
    B --> D["leak found → job fails"]
    B --> E["scan could not run → job fails"]
```

`scripts/check-core-scan-workflow.sh gitleaks` gates that policy in `quality.sh`
and CI: it fails if the workflow is missing, does not run on pull requests to
`Develop`, does not call core's action at a commit SHA, or neuters the verdict
with `continue-on-error: true`.

## Static analysis (Semgrep)

CodeQL and Semgrep read the same tree with independently maintained rules, so a
pattern one engine misses the other still has a chance of catching.
[`semgrep.yml`](./.github/workflows/semgrep.yml) scans the repository with
Semgrep's `p/default` rules on every pull request and, unlike the Rust-only
CodeQL analysis, also reads its shell scripts and workflow YAML. The scan is
NEAT-AI-core's shared action, pinned to a core commit SHA (NEAT-AI-core#1106).
The one Semgrep version the family runs lives there, and so does failing the job
when Semgrep itself crashes.

```mermaid
flowchart LR
    A[PR to Develop] --> B["NEAT-AI-core's Semgrep action<br/>pinned by commit SHA"]
    B --> D["finding → job fails"]
    B --> E["semgrep error → job fails"]
```

`scripts/check-core-scan-workflow.sh semgrep` gates that policy in `quality.sh`
and CI: it fails if the workflow is missing, does not run on pull requests to
`Develop`, does not call the shared action at a commit SHA, or neuters the
verdict with `continue-on-error: true`.

## Workflow linting

Workflow YAML is the one thing no other gate reads — clippy, shellcheck and
codespell all stop at the repository's own sources, so an invalid expression or
an unknown `runs-on` used to surface only the next time the workflow ran. The
`workflow-lint` job in [`ci.yml`](./.github/workflows/ci.yml) runs
[`actionlint`](https://github.com/rhysd/actionlint) over
`.github/workflows`, and feeds the `ci-required` aggregator so a lint failure
blocks the merge. `actionlint` also pipes every `run:` block through the
runner's shellcheck, which the `shell-checks` job never sees (it only walks
`*.sh` files).

```mermaid
flowchart LR
    A[PR to Develop] --> B["workflow-lint<br/>actionlint -color"]
    A --> C[validation]
    C --> D["check-actionlint-gate.sh<br/>the gate is still wired up"]
    B --> E[ci-required]
    D --> E
    E --> F[merge]
```

The linter is installed from a version-pinned release whose SHA-256 is
verified in the job, so a hijacked `actionlint` release cannot run unnoticed.
`scripts/check-actionlint-gate.sh` gates the policy itself in `quality.sh` and
CI: it fails if no job invokes `actionlint`, if the invocation is neutered
(`continue-on-error: true`, `|| true`), if the job runs without
`set -euo pipefail`, if no other job lists it in `needs:` (a lint that gates
nothing), or if the linter is pulled from an unpinned or unverified source.

Run it locally with the rest of the gate — `quality.sh` invokes `actionlint`
directly, so install it first (`brew install actionlint`, or see the
[install docs](https://github.com/rhysd/actionlint/blob/main/docs/install.md)).

**Dependabot alerts and security updates** are a repository *setting*, not a
committed file, so they cannot be enabled from the checkout — see
[SECURITY.md](./SECURITY.md#automated-scanning).

## Markdown linting

[`.markdownlint-cli2.yaml`](./.markdownlint-cli2.yaml) has been committed since
the README rewrite, but nothing in CI read it: the structural rules it keeps on
(heading hierarchy, list indentation, fencing) were advisory, so every
hand-written README, CHANGELOG and audit note drifted on its own.
[`markdown-lint.yml`](./.github/workflows/markdown-lint.yml) runs
[`markdownlint-cli2`](https://github.com/DavidAnson/markdownlint-cli2) against
that config on every pull request, and a violation blocks the merge. The job
calls NEAT-AI-core's shared Markdown lint action (NEAT-AI-core#1079), pinned
to a core commit SHA like every other action, with the core release that SHA
is in a trailing comment, so Dependabot
([`.github/dependabot.yml`](./.github/dependabot.yml)) moves both to each new
core release (NEAT-AI-core#1081).

The job reports; it never rewrites. `--fix` would edit the runner's throwaway
checkout and exit 0, merging the violation unfixed while the job read green.
`markdownlint-cli2` is installed at an exact version for the same reason the
actions are pinned to commit SHAs — a hijacked release must not run unreviewed
code in CI.

```mermaid
flowchart LR
    A[PR to Develop] --> B["setup-node<br/>26.15.1"]
    B --> C["npm install -g<br/>markdownlint-cli2@0.23.3"]
    C --> D["markdownlint-cli2<br/>globs + rules from<br/>.markdownlint-cli2.yaml"]
    D --> E["violation → job fails"]
```

`scripts/check-markdown-lint-workflow.sh` gates that policy in `quality.sh` and
CI: it fails if the workflow is missing, does not run on pull requests to
`Develop`, never invokes a lint (a step merely *named* for one, or an install
with no invocation; core's shared action counts only at a commit SHA), rewrites instead of reporting (`--fix`, the action's
`fix: true`), neuters the verdict (`|| true`, `continue-on-error: true`), runs
the CLI outside strict bash, or pulls the action or the linter from an unpinned
source.

## Local quality

```bash
./quality.sh < /dev/null
```

See [CONTRIBUTING.md](./CONTRIBUTING.md) for the version-bump contract
(same as NEAT-AI-Lamarck / GRQ `runlib.sh`).

## Automatic Rust build cleanup

The normal quality, benchmark and experiment scripts use the canonical
NEAT-AI-core `scripts/cargo-build-cleanup.sh` owner. Compiler output lives in
unique locked `.rust-build-targets` directories and is removed on success,
failure and catchable interruption. Later runs reclaim at most 32 abandoned
owned directories. Active descendants retain the lock after a parent is killed.

Explicit Cargo targets, configured shared targets and pre-existing `target/`
content are preserved. Installed programs, training data, fuzz corpora, profile
data and Criterion baselines are not compiler scratch. Cleanup reports bytes
reclaimed or a preservation reason. Raw `cargo` commands remain caller-owned;
use `bash scripts/cargo-build-cleanup.sh "$PWD" -- cargo test` for a direct
command with automatic cleanup. Canonical helper changes are made in NEAT-AI-core
and copied unchanged by family sync.
