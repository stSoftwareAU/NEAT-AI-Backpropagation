## Summary

Auto Format, Family Sync and Version Increment now push only with the
short-lived GitHub App token that NEAT-AI-core's `bot-push` action mints. They
no longer pass it the shared `ACTIONS_PUSH` token or let it fall back to
`GITHUB_TOKEN`, and their `commit` jobs drop from `contents: write` to
`contents: read`. A new check, `scripts/check-push-credentials.py`, holds every
workflow to this in CI and in `quality.sh`.

Closes #283

**Owner step — set up the push App, ideally before merging.** The names
`ACTIONS_PUSH_APP_CLIENT_ID` and `ACTIONS_PUSH_APP_PRIVATE_KEY` are in neither
the repository secrets nor the organisation secrets this repository can see.
Until an administrator adds them, a bot job that has a change to push fails.
Formatting fixes, `neat-core` pin moves and automatic version bumps then stay
off the branch. Those jobs are not required checks, so pull requests can still
merge. The steps are in `CONTRIBUTING.md` → "Bot push credential".

## Spec

### Intent and Rationale

- A bot commit must start the pull request's checks. A push with `GITHUB_TOKEN`
  does not, so these three jobs need an App token rather than the native one.
- The pinned `bot-push` action already mints a token for one repository, with
  `contents: write` only, on every push. The callers only had to stop offering
  it other credentials, so no shared logic is copied here.

### Essential Design Decisions

- No credential means a red job: `allow-github-token: "false"`, no `push-pat`,
  and no `if:` or `continue-on-error` that could hide it.
- Runs started by Dependabot keep the behaviour #296 gave them. GitHub withholds
  the secrets there, so the action leaves the change out with a warning.
- The credential and write-scope rules live in one Python check that parses the
  YAML. The three shell checks lose their old rules, which required
  `contents: write` and, in two of them, `ACTIONS_PUSH`.
- Triggers, job order, patch hand-over, action pins and add-paths are unchanged.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@8347bce394b1 — since
  2027-01-01T07:26:28Z (issue opened) — 3 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**. #282, #284 and #296
  touch these files but leave the shared token in place.
- `quality.sh` already failed on Develop, for two reasons unrelated to this
  issue, and both are fixed here so the gate can run. `test_cargo_cleanup.py` is
  taken unchanged from open PR #295 (issue #294), and one shellcheck 0.11.0
  false positive in `test-build-affecting-paths.sh` is silenced.
- VibeCoder#6566, the managed credential contract, is still open. This follows
  what its text and the merged #6567 policy ask for.

## Evidence

CI configuration only; there is no visual surface.

```mermaid
flowchart LR
    A["Job with scripts<br/>contents: read, no secret"] -- patch --> B["commit job<br/>contents: read"]
    B --> C{"bot-push mints<br/>an App token"}
    C -- "minted: this repository,<br/>contents: write" --> D["Push starts<br/>the PR's checks"]
    C -- "refused or not set up" --> E["Job fails,<br/>nothing pushed"]
```

- The new check reports 12 problems on the base branch's workflows, four in each
  of the three files: the shared token, `push-pat`, the missing
  `allow-github-token` and the write scope. It reports none at the head.
- NEAT-AI-core's own tests of the action
  (`tests/scripts/bot_push_action.bats`) were run at the pinned commit
  `abb24d37`, and all 18 pass. They cover a successful push, a failure when there
  is no credential, and the token's one-repository, contents-only scope.
- VibeCoder's file-scoped workflow checks report nothing on the three workflows
  or `ci.yml`, and its list of shared-credential workflows is now empty. On the
  base branch it named all three.
- `./quality.sh` passed. Its branch-protection step still prints the existing
  advisory that `require_code_owner_review` is off.

Not checked: a live App push, because the App is not set up yet.

## Test Plan

- Added `scripts/test-check-push-credentials.py`: 22 tests, all passing. Each
  changes one thing in a copy of the committed workflows and asserts the exact
  rule reported. They cover:
  - the shared token in several spellings, in a script and in a composite action;
  - unnamed or inherited secrets;
  - missing or swapped App inputs, and the `GITHUB_TOKEN` fallback;
  - hidden failures, write scopes, lost triggers and unreadable files;
  - look-alikes that must pass.
- `scripts/test-check-auto-format-workflow.sh` (7 pass) and
  `scripts/test-check-family-sync-workflow.sh` (19 pass): the "rejects a push
  with no ACTIONS_PUSH fallback" case is removed, because the issue requires the
  opposite ("no longer depend on shared-credential paths").
  `test_rejects_a_writer_given_the_shared_token_back` and
  `test_rejects_a_wrong_app_input` now protect the credential. The auto-format
  tests gain a `write-all` case. Fixtures use the new wiring.
- `scripts/test-check-version-increment-workflow.sh` (12 pass): "no contents:
  write permission fails" becomes "permissions: write-all fails", because the
  job no longer needs write access. `test_rejects_a_write_scope` covers the rest.
- `scripts/test-check-push-job-isolation.sh` (8 pass): the accepted fixture uses
  the new wiring; no assertion changed.
- `scripts/test_cargo_cleanup.py` (3 pass, 3 failures on the base branch): stubs
  Python checks as well as shell ones; its assertions are unchanged.
- `scripts/test-build-affecting-paths.sh` (15 pass): one shellcheck directive.
