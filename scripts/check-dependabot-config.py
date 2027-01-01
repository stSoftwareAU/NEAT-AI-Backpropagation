#!/usr/bin/env python3
"""Validate the Dependabot dependency-update policy in .github/dependabot.yml.

GitHub checks the file's schema on every pull request. This checks the policy:

  1. `cargo`, `github-actions` and the hash-pinned `pip` tools are each updated,
     with no `allow` list or zero pull-request limit that silently stops them.
  2. Every external release waits at least seven days. Seven is the floor of
     Semgrep's `dependabot-missing-cooldown` rule. Dependabot never applies the
     wait to a security update.
  3. Only stSoftwareAU's own modules skip the wait, and its actions do: a new
     release is how a fix reaches this repository (Issue #261).
  4. `neat-core` is ignored, because `scripts/family-pins.sh` moves that pin on
     every pull request (Issue #153). Nothing else is: `ignore` would also stop
     its security updates.

Usage: check-dependabot-config.py [CONFIG_PATH]

Exit codes: 0 policy satisfied, 1 a rule is broken, 2 the config cannot be read.
"""
from pathlib import Path
import sys

try:
    import yaml
except ImportError:
    sys.exit("FAIL: PyYAML is required (python3 -m pip install pyyaml)")

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / ".github/dependabot.yml"
MINIMUM_DAYS = 7
INTERNAL_ACTIONS = "stSoftwareAU/*"
# Every ecosystem this repository pins, and the directory its pins live in.
REQUIRED = {
    "cargo": "/",
    "github-actions": "/",
    "pip": "/.github/requirements",
}


def entry_problems(ecosystem, entry):
    """Yield every way one `updates:` entry breaks the policy."""
    if entry.get("open-pull-requests-limit") == 0:
        yield "open-pull-requests-limit 0 switches its version updates off"
    if "allow" in entry:
        yield "an allow list would leave the other dependencies without updates"

    cooldown = entry.get("cooldown") or {}
    waits = {"default-days": cooldown.get("default-days")}
    waits.update({k: v for k, v in cooldown.items() if k.startswith("semver-")})
    for key, days in waits.items():
        if not isinstance(days, int) or days < MINIMUM_DAYS:
            yield f"cooldown.{key} must be at least {MINIMUM_DAYS} days, not {days!r}"
    if "include" in cooldown:
        yield "cooldown.include would leave every dependency it omits unheld"

    exclude = cooldown.get("exclude") or []
    for name in exclude:
        if not name.startswith("stSoftwareAU/"):
            yield f"{name} is external and may not skip the cooldown"
    if ecosystem == "github-actions" and INTERNAL_ACTIONS not in exclude:
        yield f"cooldown.exclude must list {INTERNAL_ACTIONS}"

    ignored = entry.get("ignore") or []
    for rule in ignored:
        if rule.get("dependency-name") != "neat-core":
            yield f"ignoring {rule.get('dependency-name')} also stops its security updates"
    if ecosystem == "cargo" and {"dependency-name": "neat-core"} not in ignored:
        yield "must ignore every neat-core release; scripts/family-pins.sh moves that pin"


def problems(config):
    """Yield every way the whole config breaks the policy."""
    if not isinstance(config, dict):
        yield "the file must be a mapping"
        return
    if config.get("version") != 2:
        yield "version must be 2"
    found = {}
    for entry in config.get("updates") or []:
        ecosystem = entry.get("package-ecosystem")
        found.setdefault(ecosystem, []).append(entry.get("directory"))
        for problem in entry_problems(ecosystem, entry):
            yield f"{ecosystem}: {problem}"
    for ecosystem, directory in REQUIRED.items():
        if directory not in found.get(ecosystem, []):
            yield f"no {ecosystem} entry for {directory}, so nothing updates it"


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CONFIG
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        print(f"FAIL: Dependabot config not found: {path}", file=sys.stderr)
        return 2
    try:
        broken = list(problems(yaml.safe_load(text)))
    except yaml.YAMLError as error:
        broken = [f"not valid YAML: {error}"]
    for problem in broken:
        print(f"FAIL {path}: {problem}", file=sys.stderr)
    if broken:
        return 1
    print(f"OK   {path}: every dependency is updated, after the release wait")
    return 0


if __name__ == "__main__":
    sys.exit(main())
