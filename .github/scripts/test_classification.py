"""Exercise shared and native classification using real Git history."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT / ".ecosystem/scripts/ci_policy.py"
NATIVE = ROOT / ".github/scripts/native_ci.py"


class ClassificationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.git("init", "-q")
        self.git("config", "user.name", "CI fixture")
        self.git("config", "user.email", "ci-fixture@example.invalid")
        self.write("README.md", "# Existing documentation\n")
        self.write("src/empyrical/stats.py", "value = 1\n")
        self.write("src/empyrical/utils.py", "value = 1\n")
        self.write("docs/source/index.rst", "Title\n=====\n")
        self.git("add", ".")
        self.git("commit", "-qm", "base")
        self.base = self.git("rev-parse", "HEAD")
        target = self.root / ".ecosystem/scripts/ci_policy.py"
        target.parent.mkdir(parents=True)
        shutil.copyfile(SHARED, target)

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True).strip()

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    def classify(self):
        # Keep the checked-out policy script outside the fixture's actual diff.
        self.git("add", "-A", "--", ".", ":(exclude).ecosystem")
        self.git("commit", "-qm", "change")
        head = self.git("rev-parse", "HEAD")
        event = self.root / "event.json"
        event.write_text(
            json.dumps(
                {"pull_request": {"base": {"sha": self.base}, "head": {"sha": head}}}
            )
        )
        output = self.root / "output.txt"
        output.touch()
        env = {
            **os.environ,
            "GITHUB_EVENT_NAME": "pull_request",
            "GITHUB_EVENT_PATH": str(event),
            "GITHUB_SHA": head,
            "GITHUB_WORKSPACE": str(self.root),
            "GITHUB_OUTPUT": str(output),
        }
        subprocess.run(
            ["python3", str(SHARED), "classify"],
            cwd=self.root,
            env=env,
            check=True,
        )
        values = dict(line.split("=", 1) for line in output.read_text().splitlines())
        env["DOCS_ONLY"] = values["docs_only"]
        subprocess.run(
            ["python3", str(NATIVE)],
            cwd=self.root,
            env=env,
            check=True,
        )
        return dict(line.split("=", 1) for line in output.read_text().splitlines())

    def test_readme_change_selects_docs_only(self):
        self.write("README.md", "# Revised documentation\n")
        outputs = self.classify()
        self.assertEqual(outputs["docs_only"], "true")
        self.assertEqual(outputs["platform_risk"], "false")
        self.assertEqual(outputs["linkcheck"], "true")

    def test_numerical_change_selects_linux_without_platform_tests(self):
        self.write("src/empyrical/stats.py", "value = 2\n")
        outputs = self.classify()
        self.assertEqual(outputs["docs_only"], "false")
        self.assertEqual(outputs["platform_risk"], "false")

    def test_rename_platform_code_into_docs_remains_code(self):
        (self.root / "docs").mkdir(exist_ok=True)
        self.git("mv", "src/empyrical/utils.py", "docs/guide.md")
        outputs = self.classify()
        self.assertEqual(outputs["docs_only"], "false")
        self.assertEqual(outputs["platform_risk"], "true")

    def test_standalone_security_prose_is_selected_and_included(self):
        self.write("SECURITY.md", "# Security\n\n[Report](https://example.com)\n")
        (self.root / "docs/source").mkdir(parents=True, exist_ok=True)
        outputs = self.classify()
        self.assertEqual(outputs["docs_only"], "true")
        self.assertEqual(outputs["linkcheck"], "true")
        self.assertEqual(json.loads(outputs["standalone_prose"]), ["SECURITY.md"])
        subprocess.run(
            ["python3", str(NATIVE), "prepare-docs"],
            cwd=self.root,
            env={**os.environ, "STANDALONE_PROSE": outputs["standalone_prose"]},
            check=True,
        )
        self.assertIn(
            ".. mdinclude:: ../../SECURITY.md",
            (self.root / "docs/source/ci-linkcheck-0.rst").read_text(),
        )
