# Contributing to NEAT-AI-Backpropagation

Thanks for improving **NEAT-AI-Backpropagation** — an experimental standalone
backpropagation trainer for already-fit NEAT-AI creatures. This guide
summarises how to build, test, and submit changes.

## Repository layout

This repository builds on its own: `neat-core` is a git dependency pinned to a
NEAT-AI-core release tag in
[`backpropagation/Cargo.toml`](./backpropagation/Cargo.toml), so cargo fetches
it and **no sibling checkout is required** (issue #153).

A sibling layout is still convenient for cross-repo work, and the
canonical-copy drift gate reads `../NEAT-AI-core` when it is present:

```text
parent/
  NEAT-AI-core/
  NEAT-AI-Backpropagation/
  NEAT-AI/                 # optional, TypeScript dual-run
  NEAT-AI-scorer/          # optional, rust_scorer
```

## Prerequisites

- **Rust** — pinned in [`rust-toolchain.toml`](./rust-toolchain.toml).
  Workspace profiles: fast `dev` (`debug = "line-tables-only"`), fully
  optimised `release` (`opt-level = 3`, fat LTO, `codegen-units = 1`),
  plus same-host `-C target-cpu=native` in [`.cargo/config.toml`](./.cargo/config.toml)
  (see README **Build profiles**, issue #88).
- **shellcheck** — lints bash scripts
- **actionlint** — lints GitHub Actions workflow YAML (`brew install actionlint`)
- **cargo-deny** — `cargo install cargo-deny --locked`
- **codespell** — `pip install --user codespell`
- **python3** — used by `scripts/check-branch-protection.sh`,
  `scripts/check-codeql-activity.sh`,
  `scripts/check-dependabot-config.py` (with PyYAML),
  `scripts/run-scorer-guided-experiment.sh`,
  `scripts/run-step-scale-ladder-experiment.sh` and
  `scripts/run-trust-region-experiment.sh`

## Local gate

```bash
./quality.sh < /dev/null
```

This mirrors CI: shellcheck, actionlint, the auto-format workflow validator, the
version-increment workflow validator, the bot push credential validator, the
CodeQL workflow validator, the CodeQL activity check, the validator of the
Gitleaks and Semgrep workflows, the Markdown Lint workflow validator, the
Dependabot config validator, the branch-protection policy checker, codespell,
cargo-deny, fmt `--check`, clippy with warnings denied, tests, and rustdoc.

## Branch protection

`Develop` is protected by a repository **ruleset**. The policy is deliberate,
and `./scripts/check-branch-protection.sh` verifies it against the live API:

| Rule | Setting | Why |
| ---- | ------- | --- |
| `pull_request` | required | No direct pushes to `Develop`; every change is reviewable before it merges. |
| `required_approving_review_count` | ≥ 1 | A single account cannot merge its own change. |
| `require_code_owner_review` | on | [`.github/CODEOWNERS`](./.github/CODEOWNERS) is advisory without it. `auto-format.yml`, `family-sync.yml` and `version-increment.yml` hand the push secrets to NEAT-AI-core's shared `bot-push` action at a pinned commit, so an unreviewed edit to a caller — or to that pin — is an unreviewed secret grab. |
| `required_status_checks` | `CI Required Checks` | The `ci-required` aggregator in [`ci.yml`](./.github/workflows/ci.yml) only gates merges when it is registered as required. |
| `non_fast_forward` | required | Merged history on `Develop` cannot be rewritten by a force-push. |

**Signed commits are not required.** Auto Format and Version Increment push
unsigned bot commits back to PR branches, so requiring signatures would block
the repository's own automation.

Rulesets are a repository *setting*, not a committed file — the same situation
as Dependabot alerts in [SECURITY.md](./SECURITY.md#automated-scanning). Only an
administrator can change one, so the checker is **advisory** in `quality.sh` and
in CI: drift is printed as a loud `FAIL` (and a CI warning annotation) rather
than blocking every merge behind a setting contributors cannot fix. Run it any
time:

```bash
./scripts/check-branch-protection.sh < /dev/null
```

An administrator repairs drift by patching the ruleset (id from
`gh api repos/stSoftwareAU/NEAT-AI-Backpropagation/rulesets`):

```bash
gh api --method PUT \
  repos/stSoftwareAU/NEAT-AI-Backpropagation/rulesets/RULESET_ID \
  --input ruleset.json   # existing rules, plus the table above
```

Code scanning runs in GitHub Actions, not locally — see
[Code scanning](./README.md#code-scanning). Changing
[`.github/workflows/codeql.yml`](./.github/workflows/codeql.yml) must keep
`./scripts/check-codeql-workflow.sh` green. If
`./scripts/check-codeql-activity.sh` reports it off or stale, run
`gh workflow enable codeql.yml -R stSoftwareAU/NEAT-AI-Backpropagation`, then
`gh workflow run codeql.yml -R stSoftwareAU/NEAT-AI-Backpropagation --ref Develop`.

Every pull request diff is scanned for committed secrets — see
[Secrets detection](./README.md#secrets-detection). Changing
[`.github/workflows/gitleaks.yml`](./.github/workflows/gitleaks.yml) must keep
`./scripts/check-core-scan-workflow.sh gitleaks` green.

Every pull request is also scanned by Semgrep — see
[Static analysis](./README.md#static-analysis-semgrep). Changing
[`.github/workflows/semgrep.yml`](./.github/workflows/semgrep.yml) must keep
`./scripts/check-core-scan-workflow.sh semgrep` green.

Every pull request's Markdown is linted against
[`.markdownlint-cli2.yaml`](./.markdownlint-cli2.yaml) — see
[Markdown linting](./README.md#markdown-linting). Changing
[`.github/workflows/markdown-lint.yml`](./.github/workflows/markdown-lint.yml)
must keep `./scripts/check-markdown-lint-workflow.sh` green.

A defect this repository confirms in a **sibling** repo cannot be filed from
here — the agent write allowlist refuses `gh issue create` against any other
repo — so it must be recorded in
[`docs/audit/issue-35-neat-ai-core-duplication.md`](./docs/audit/issue-35-neat-ai-core-duplication.md)
rather than only in an archived PR summary, which nothing links to and which can
be pruned. `./scripts/check-cross-repo-defect-record.sh` keeps every "Confirmed
cross-repo defect" section complete enough to re-file upstream from the record
alone: two or more source citations, how the defect was confirmed, the PR it was
folded in from, its upstream filing status, and a Filing status row for every
sibling repo it names.

`Cargo.lock` records what each resolved crate depends on, and nothing reports
it when that list stops matching the manifest the crate actually published:
`cargo` silently re-resolves and rewrites the lockfile back, or refuses under
`--locked` with an error that names no crate. A substituted sub-dependency and
a legitimate upstream rename therefore read the same to a reviewer
(issue #148). `./scripts/check-lockfile-integrity.sh` fetches the crates.io
sparse index for every registry package in the lockfile and fails when a
checksum or a recorded dependency name disagrees with the published record. It
needs network access to `index.crates.io`; an unreachable index exits 2 rather
than passing, because an unverified lockfile must not look like a verified one.

External updates arrive as Dependabot PRs after a seven-day wait — see
[Dependency updates](./README.md#dependency-updates). Changing
[`.github/dependabot.yml`](./.github/dependabot.yml) must keep
`./scripts/check-dependabot-config.py` green.

On each PR the **Auto Format** workflow
([`.github/workflows/auto-format.yml`](./.github/workflows/auto-format.yml))
runs `cargo fmt --all` and `cargo update -p neat-core`, holds any crates.io
version that newly locks until it is 24 hours old, then pushes the changed
sources and lockfile back to the PR branch.

The `neat-core` pin itself is moved by the **Family Sync** workflow
([`.github/workflows/family-sync.yml`](./.github/workflows/family-sync.yml)),
which runs [`scripts/family-pins.sh`](./scripts/family-pins.sh) on every PR:
the tag in [`backpropagation/Cargo.toml`](./backpropagation/Cargo.toml) is
rewritten to NEAT-AI-core's newest release, `Cargo.lock` follows, and the patch
version is bumped behind it. Run the script yourself to move the pin locally —
it is idempotent, so a pin already on the newest release is left alone.

There is no separate breaking-bump acknowledgement any more: the retired
`neat-core.expected-version` baseline duplicated what the pinned build already
proves, and went red on every PR whenever core released a new pre-1.0 minor
(issue #156). A core release this crate cannot consume now fails the PR that
moves the pin, in the build and the tests.

## Bot push credential

`auto-format.yml`, `family-sync.yml` and `version-increment.yml` push to pull
request branches without anyone starting or approving them. Each calls
NEAT-AI-core's shared `bot-push` action with the push App's client id and
private key. The action mints a GitHub App token for each push, limited to this
repository and to writing its contents. GitHub expires the token within the
hour, so there is no token to renew. A push made with it starts the pull
request's checks, which a push with `GITHUB_TOKEN` would not.

There is no second credential. When the App's secrets are missing, or GitHub
refuses the token, the job fails and nothing is pushed. The exception is a run
Dependabot started: GitHub withholds the secrets there, so the action leaves the
change out with a warning, for a later pull request to carry.

[`scripts/check-push-credentials.py`](./scripts/check-push-credentials.py) fails
CI if a workflow reads the shared `ACTIONS_PUSH` token again, allows a fallback,
hides a failed push or gives one of these workflows a write scope.

An administrator sets this up once:

1. Use a GitHub App with **Contents: read and write** and no other write
   permission. Install it only on the repositories whose bot jobs use it.
2. Store its client id and private key as the Actions secrets
   `ACTIONS_PUSH_APP_CLIENT_ID` and `ACTIONS_PUSH_APP_PRIVATE_KEY`, available to
   this repository.

To see whether both names are there, without reading any value:

```bash
repo=stSoftwareAU/NEAT-AI-Backpropagation
gh api "repos/$repo/actions/secrets" --jq '.secrets[].name'
gh api "repos/$repo/actions/organization-secrets" --jq '.secrets[].name'
```

## Version bumping

**Every binary-affecting change must bump the patch version in
[`backpropagation/Cargo.toml`](./backpropagation/Cargo.toml)** (and keep
`Cargo.lock` in sync). Remote runners follow the shared version-marker
convention that this repository's own
[`scripts/runlib.sh`](./scripts/runlib.sh) implements: they compare the
installed `neat_ai_backpropagation` version marker against `Cargo.toml` and
skip rebuilding when the two match. Forgetting to bump leaves stale binaries
on remote machines.

CI also runs a **Version Increment** workflow
([`.github/workflows/version-increment.yml`](./.github/workflows/version-increment.yml))
that auto-increments the patch on a pull request when any **build-affecting
path** has changed — but only if the PR branch is not already *ahead* of
Develop (the same approach the sibling repositories in this family take).
Bumping locally keeps the version correct and avoids an extra bot commit.

The build-affecting set is declared once, in
[`scripts/build-affecting-paths.sh`](./scripts/build-affecting-paths.sh), and
is shared by the bump workflow and its validator. The bump itself is
[`scripts/auto-version.sh`](./scripts/auto-version.sh), a byte-for-byte copy of
NEAT-AI-core's:

| Path | Why it changes the artefact |
| --- | --- |
| `backpropagation/src/**` | Crate sources. |
| `backpropagation/build.rs` | How the library is linked. |
| `backpropagation/Cargo.toml` | Dependencies, features, crate types. |
| `Cargo.toml` | Workspace profiles (`opt-level`, LTO) and lints. |
| `Cargo.lock` | Resolved dependency versions. |
| `.cargo/config.toml` | `rustflags` such as `target-cpu=native`. |
| `rust-toolchain.toml` | Compiler channel/version. |
| `include/**` | The C ABI header consumers compile against. |

`scripts/check-version-increment-workflow.sh` fails the PR if the workflow's
`paths:` filter drops one of these — a path missing from the filter never
starts the job, so remotes would keep a stale library.

**Never ship a crate version behind `origin/Develop`.** A merge conflict that
silently takes Develop's older `version` used to look like “already bumped”
and skip the bot — remotes would then rebuild an older `trainDir` / FFI
binary. `scripts/check-crate-version-no-downgrade.sh` (and `auto-version.sh`)
refuse that with `sort -V`; `quality.sh` runs the gate on every PR.

Docs-only or CI-config-only changes do not need a bump. Record notable changes
under **[Unreleased]** in [`CHANGELOG.md`](./CHANGELOG.md).

## Production proof

Tiny identity-chain fixtures are unit regression only. A claimed win must use
the production creature and real `.bin` records — see the README production
win protocol.
