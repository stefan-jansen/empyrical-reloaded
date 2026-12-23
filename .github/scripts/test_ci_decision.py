"""Exercise the actual aggregate script against complete and invalid needs data."""

import json
import os
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JOBS = {
    "classify",
    "docs",
    "quality",
    "build",
    "linux-tests",
    "platform-tests",
}


class DecisionTests(unittest.TestCase):
    def run_decision(self, outcomes, docs="true", platform="false"):
        env = {
            **os.environ,
            "DOCS_ONLY": docs,
            "PLATFORM_RISK": platform,
            "NEEDS_JSON": json.dumps(
                {job: {"result": result} for job, result in outcomes.items()}
            ),
        }
        return subprocess.run(
            ["bash", ".github/scripts/ci_decision.sh"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_prose_and_code_partitions_pass(self):
        cases = [
            ("true", "false", {"classify", "docs"}),
            ("false", "false", JOBS - {"platform-tests"}),
            ("false", "true", JOBS),
        ]
        for docs, platform, required in cases:
            with self.subTest(docs=docs, platform=platform):
                outcomes = {
                    job: "success" if job in required else "skipped" for job in JOBS
                }
                result = self.run_decision(outcomes, docs, platform)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_missing_failed_cancelled_and_unexpected_results_rejected(self):
        valid = {
            job: "success" if job in {"classify", "docs"} else "skipped" for job in JOBS
        }
        cases = [
            {job: result for job, result in valid.items() if job != "docs"},
            {**valid, "docs": "failure"},
            {**valid, "docs": "cancelled"},
            {**valid, "docs": "skipped"},
            {**valid, "platform-tests": "success"},
            {**valid, "unclassified-job": "success"},
        ]
        for outcomes in cases:
            with self.subTest(outcomes=outcomes):
                self.assertNotEqual(self.run_decision(outcomes).returncode, 0)
        self.assertNotEqual(self.run_decision(valid, docs="").returncode, 0)

    def test_platform_risk_requires_success_on_both_os_lanes(self):
        outcomes = dict.fromkeys(JOBS, "success")
        for job in ("platform-tests", "linux-tests"):
            with self.subTest(job=job):
                result = self.run_decision(
                    {**outcomes, job: "skipped"}, docs="false", platform="true"
                )
                self.assertNotEqual(result.returncode, 0)
