## Summary

CodeQL is scanning this repository again, and CI now fails if it is switched off
or stops running.

- **Scanning restored (repository setting, not in this diff).** I re-enabled
  `codeql.yml` and started it on `Develop`. The
  [run](https://github.com/stSoftwareAU/NEAT-AI-Backpropagation/actions/runs/53300351525)
  passed and its analysis was uploaded with 0 results.
- **The gap is now reported.** `scripts/check-codeql-activity.sh` asks the GitHub
  API and fails when the workflow's state is not `active`, or when its newest
  `Develop` run is more than 8 days old. `ci.yml` runs it in the `validation`
  job. `quality.sh` runs it where `gh` is signed in.
- **The check cannot quietly drop out.** `scripts/check-codeql-workflow.sh` has a
  new rule 7: a merge-gating CI job must run the activity check in a way that can
  fail.

`README.md`, `SECURITY.md`, `CONTRIBUTING.md` and `CHANGELOG.md` describe the
check and how to repair a failure.

Closes #293

## Spec

### Intent and Rationale

- The old check read only the workflow file, so it could not see a repository setting. Only the API can answer "is it on, and is it running?"
- The check sits in CI because CodeQL's own workflow cannot report that it is disabled.

### Essential Design Decisions

- It blocks the merge, unlike the advisory branch-protection check: anyone with write access can repair it with the two commands the failure prints.
- It does not judge whether the newest run passed. Judging that would block the pull request that repairs a broken workflow.
- Assumption: "about a week" is 8 days, which is the weekly schedule plus a day for GitHub starting it late.
- Pull-request runs do not count, because a fork's branch can also be called `Develop`. An unreadable or malformed API answer is exit 2, never a pass.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@5ff37ed03ef5 — since 2027-01-01T16:41:20Z (issue opened) — 2 overlapping, 0 cited by an owner, 0 delivered by this issue — INCOMPLETE: `codeql.yml` is named without a directory and is not a file at the root of Develop, so it was not checked
- Classification: **actionable**. #287 only moves the `codeql-action` pins and #297 only changes bot push credentials. The unchecked name is `.github/workflows/codeql.yml`; of the `Develop` commits since the issue opened, only #287 touches it.
- The workflow was not disabled on purpose: PR #209 calls it the only CodeQL analysis here, stSoftwareAU/VibeCoder#2716 chose this setup for the family, and the same workflow is active in NEAT-AI, NEAT-AI-core, NEAT-AI-Discovery and NEAT-AI-scorer.
- This account may not read the default-setup setting (HTTP 403). The successful upload shows that default setup is not blocking this workflow.

## Evidence

No visual surface changes. This is a repository setting, CI and shell scripts.

| | Before | After |
| --- | --- | --- |
| Workflow state (API) | `disabled_manually` since 2026-09-27 | `active` |
| Newest `Develop` run | 2026-09-27T05:23:02Z | 2027-01-02T12:55:53Z, `success` |
| Newest CodeQL analysis | 2026-09-27T07:53:56Z | 2027-01-02T12:59:42Z, CodeQL 2.27.7, 0 results |

```mermaid
flowchart LR
    A[PR to Develop] --> B["ci.yml validation job"]
    B --> C["check-codeql-activity.sh"]
    C -->|"state, newest Develop run"| D[GitHub API]
    D -->|"active and at most 8 days old"| E[pass]
    D -->|"switched off or stale"| F["exit 1, prints the repair command"]
    D -->|"unreadable"| G["exit 2, never a pass"]
```

## Test Plan

- `./quality.sh` passed on the code commit. That includes both live checks against this repository.
- Added `scripts/test-check-codeql-activity.sh` (19 cases, all pass). A fake `gh` answers only the two exact endpoints, with payloads cut down from live API output. Before the checker existed, the test failed because it was missing.
  - Passes: an active workflow with a recent run, a run 7 days 23 hours old, runs listed out of order, a recent run that failed.
  - Exit 1: 8 days 1 hour old, `disabled_manually`, `disabled_inactivity`, no `Develop` run, only a recent pull-request run, and this issue's exact state, which reports both faults.
  - Exit 2: each missing field, a bad timestamp, invalid JSON, either API call failing (with `gh`'s own error quoted), an unexpected argument.
- Extended `scripts/test-check-codeql-workflow.sh` (22 cases, all pass). The 13 existing expectations are unchanged; those cases now also pass a valid CI fixture. New cases: valid CI, the check absent, commented out, downgraded to a warning, wrapped onto `|| true`, `continue-on-error`, no `actions: read`, a job nothing waits on, a missing CI file.
- Rule 7 over every workflow here: it accepts only `ci.yml`, and it rejects `ci.yml` as it stands on `Develop`. No false positives or negatives.
- Not checked: the scripts on macOS, and the new CI step with the workflow's own token, which first runs on this pull request.
- Known limit: rule 7 does not read `if:` conditions, so an `if: false` on the step would pass it.
