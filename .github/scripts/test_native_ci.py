import unittest

from native_ci import linkcheck_selection, platform_risk


class NativeSelectionTests(unittest.TestCase):
    def test_pure_numerical_change_avoids_scarce_os_runners(self):
        self.assertEqual(
            platform_risk(["src/empyrical/stats.py", "tests/test_stats.py"], False),
            False,
        )

    def test_platform_sensitive_file_in_either_side_of_rename(self):
        self.assertEqual(
            platform_risk(["src/empyrical/utils.py", "docs/old.rst"], False),
            True,
        )

    def test_packaging_workflow_and_unknown_paths_fail_safe(self):
        for path in ("pyproject.toml", ".github/workflows/ci_tests.yml", "new.file"):
            with self.subTest(path=path):
                self.assertEqual(platform_risk([path], False), True)
        self.assertEqual(platform_risk(None, False), True)

    def test_prose_only_does_not_trigger_runtime(self):
        self.assertEqual(platform_risk(["README.md"], True), False)

    def test_changed_rendered_pages_select_actual_linkcheck_pages(self):
        pages = {"index", "contributing", "migration", "stats"}
        self.assertEqual(
            linkcheck_selection(["README.md", "docs/source/migration.rst"], pages),
            (True, "^contributing$,^stats$"),
        )
        self.assertEqual(
            linkcheck_selection(["src/empyrical/stats.py"], pages), (False, "")
        )
        self.assertEqual(linkcheck_selection(None, pages), (True, ""))

    def test_unmapped_prose_checks_all_pages(self):
        self.assertEqual(
            linkcheck_selection([".github/ISSUE_TEMPLATE.md"], {"index"}), (True, "")
        )

    def test_docs_configuration_uses_strict_html_without_unrelated_link_crawl(self):
        self.assertEqual(
            linkcheck_selection(["docs/source/conf.py"], {"index"}), (False, "")
        )


if __name__ == "__main__":
    unittest.main()
