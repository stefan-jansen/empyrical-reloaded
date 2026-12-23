"""Select Empyrical platform checks from shared diff classification."""

import os
import re
import sys
from pathlib import Path

NUMERICAL_MODULES = {
    "src/empyrical/stats.py",
    "src/empyrical/perf_attrib.py",
    "src/empyrical/periods.py",
    "src/empyrical/deprecate.py",
}
PLATFORM_TESTS = {
    "tests/conftest.py",
    "tests/test_return_cache.py",
    "tests/test_fama_french.py",
    "tests/test_yahoo_errors.py",
    "tests/test_yahoo_returns.py",
    "tests/test_data/famafrench-provider-response.json",
    "tests/test_data/yahoo-adjustment-provider.json",
}
PROSE_PAGES = {"README.md": "index", "CONTRIBUTING.md": "contributing"}


def platform_risk(paths, docs_only):
    """Unknown or platform-sensitive changes require native platform tests."""
    if docs_only:
        return False
    if not paths:
        return True
    for path in paths:
        if path in PLATFORM_TESTS:
            return True
        if (
            path in NUMERICAL_MODULES
            or path.startswith("tests/")
            or path in PROSE_PAGES
            or path.endswith((".md", ".rst"))
        ):
            continue
        # Utilities, package metadata, or workflow changes may affect
        # installation, timestamps, caching, or dependencies on other OSes.
        return True
    return False


def linkcheck_selection(paths, docnames):
    """Validate links in affected Sphinx pages; a missing diff checks every page."""
    if not paths:
        return True, ""
    pages = set()
    for path in paths:
        if path in PROSE_PAGES:
            pages.add(PROSE_PAGES[path])
        elif path.startswith("docs/source/") and path.endswith((".rst", ".md")):
            pages.add(Path(path).relative_to("docs/source").with_suffix("").as_posix())
        elif path.endswith((".rst", ".md")):
            return True, ""
    if not pages:
        return False, ""
    excluded = sorted(set(docnames) - pages)
    return True, ",".join(f"^{re.escape(page)}$" for page in excluded)


def main():
    root = Path.cwd()
    sys.path.insert(0, str(root / ".ecosystem/scripts"))
    from ci_policy import changed_paths

    paths = changed_paths()
    docs_only = os.environ["DOCS_ONLY"]
    if docs_only not in ("true", "false"):
        raise ValueError("missing or invalid shared docs_only classification")
    platform = platform_risk(paths, docs_only == "true")
    docnames = {
        path.relative_to(root / "docs/source").with_suffix("").as_posix()
        for path in (root / "docs/source").rglob("*")
        if path.suffix in (".rst", ".md")
    }
    linkcheck, exclude = linkcheck_selection(paths, docnames)
    with open(os.environ["GITHUB_OUTPUT"], "a") as outputs:
        outputs.write(f"platform_risk={str(platform).lower()}\n")
        outputs.write(f"linkcheck={str(linkcheck).lower()}\n")
        outputs.write(f"linkcheck_exclude={exclude}\n")


if __name__ == "__main__":
    main()
