#!/usr/bin/env python3
"""Tests for scripts/check-dependabot-config.py.

Each case changes one thing in the repository's own .github/dependabot.yml,
runs the real checker on the result and asserts which rule it names.
"""
import copy
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parent.parent
CHECKER = ROOT / "scripts/check-dependabot-config.py"
CONFIG = ROOT / ".github/dependabot.yml"


class DependabotConfigTests(unittest.TestCase):
    def setUp(self):
        self.config = copy.deepcopy(yaml.safe_load(CONFIG.read_text(encoding="utf-8")))

    def entry(self, ecosystem):
        return next(
            e for e in self.config["updates"] if e["package-ecosystem"] == ecosystem
        )

    def check_text(self, text):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "dependabot.yml"
            path.write_text(text, encoding="utf-8")
            return self.check_path(path)

    @staticmethod
    def check_path(path):
        return subprocess.run(
            [sys.executable, str(CHECKER), str(path)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def assert_rejected(self, needle):
        result = self.check_text(yaml.safe_dump(self.config))
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(needle, result.stderr)

    def assert_accepted(self):
        result = self.check_text(yaml.safe_dump(self.config))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_accepts_the_committed_config(self):
        self.assert_accepted()

    def test_accepts_a_longer_wait(self):
        self.entry("cargo")["cooldown"]["default-days"] = 14
        self.assert_accepted()

    def test_reports_a_missing_config_with_exit_2(self):
        result = self.check_path(ROOT / "does-not-exist.yml")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("not found", result.stderr)

    def test_rejects_malformed_yaml(self):
        result = self.check_text("updates: [\n")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("not valid YAML", result.stderr)

    def test_rejects_a_config_that_is_not_a_mapping(self):
        result = self.check_text("- cargo\n")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("must be a mapping", result.stderr)

    def test_rejects_another_schema_version(self):
        self.config["version"] = 1
        self.assert_rejected("version")

    def test_rejects_an_ecosystem_that_is_no_longer_updated(self):
        for ecosystem in ("cargo", "github-actions", "pip"):
            with self.subTest(ecosystem=ecosystem):
                self.setUp()
                self.config["updates"].remove(self.entry(ecosystem))
                self.assert_rejected(f"no {ecosystem} entry")

    def test_rejects_an_entry_pointed_at_the_wrong_directory(self):
        self.entry("pip")["directory"] = "/"
        self.assert_rejected("no pip entry")

    def test_rejects_an_entry_whose_updates_are_switched_off(self):
        self.entry("cargo")["open-pull-requests-limit"] = 0
        self.assert_rejected("open-pull-requests-limit")

    def test_rejects_an_allow_list_that_narrows_an_entry(self):
        self.entry("github-actions")["allow"] = [
            {"dependency-name": "stSoftwareAU/NEAT-AI-core*"}
        ]
        self.assert_rejected("allow")

    def test_rejects_an_entry_with_no_wait(self):
        for ecosystem in ("cargo", "github-actions", "pip"):
            with self.subTest(ecosystem=ecosystem):
                self.setUp()
                del self.entry(ecosystem)["cooldown"]
                self.assert_rejected("cooldown.default-days")

    def test_rejects_a_wait_shorter_than_seven_days(self):
        self.entry("cargo")["cooldown"]["default-days"] = 6
        self.assert_rejected("cooldown.default-days")

    def test_rejects_a_wait_that_is_not_a_number_of_days(self):
        self.entry("cargo")["cooldown"]["default-days"] = "soon"
        self.assert_rejected("soon")

    def test_rejects_a_shorter_wait_for_one_kind_of_release(self):
        self.entry("cargo")["cooldown"]["semver-patch-days"] = 1
        self.assert_rejected("semver-patch-days")

    def test_rejects_an_include_list_that_leaves_the_rest_unheld(self):
        self.entry("cargo")["cooldown"]["include"] = ["serde"]
        self.assert_rejected("cooldown.include")

    def test_rejects_an_external_dependency_excluded_from_the_wait(self):
        self.entry("cargo")["cooldown"]["exclude"] = ["clap"]
        self.assert_rejected("clap")

    def test_rejects_holding_back_our_own_actions(self):
        del self.entry("github-actions")["cooldown"]["exclude"]
        self.assert_rejected("stSoftwareAU/*")

    def test_rejects_leaving_the_neat_core_pin_to_dependabot(self):
        del self.entry("cargo")["ignore"]
        self.assert_rejected("neat-core")

    def test_rejects_ignoring_only_some_neat_core_releases(self):
        self.entry("cargo")["ignore"] = [
            {"dependency-name": "neat-core", "versions": ["1.x"]}
        ]
        self.assert_rejected("neat-core")

    def test_rejects_ignoring_an_external_dependency(self):
        self.entry("cargo")["ignore"].append({"dependency-name": "serde"})
        self.assert_rejected("serde")


if __name__ == "__main__":
    unittest.main()
