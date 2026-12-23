"""Select Empyrical platform checks from shared diff classification."""

import json
import os
import re
import subprocess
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
PROSE_PAGES = {
    "README.md": "docs/source/index.rst",
    "CONTRIBUTING.md": "docs/source/contributing.rst",
}


def changed_paths():
    """Select both sides of renames from the contributor and actual checkout diffs."""
    try:
        event = os.environ["GITHUB_EVENT_NAME"]
        if event not in {"pull_request", "push"}:
            return None
        payload = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes())
        if event == "pull_request":
            base = payload["pull_request"]["base"]["sha"]
            head = payload["pull_request"]["head"]["sha"]
        else:
            base, head = payload["before"], payload["after"]
        if not all(
            re.fullmatch("[0-9a-f]{40}", sha) and int(sha, 16) for sha in (base, head)
        ):
            return None
        checkout = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
        revisions = [
            f"{base}...{head}" if event == "pull_request" else f"{base}..{head}"
        ]
        if checkout != head:
            if event != "pull_request":
                return None
            parents = subprocess.check_output(
                ["git", "show", "-s", "--format=%P", "HEAD"], text=True
            ).split()
            if parents != [base, head]:
                return None
            revisions.append(f"{base}..{checkout}")
        paths = set()
        for revision in revisions:
            diff = subprocess.check_output(
                ["git", "diff", "--no-renames", "--name-only", "-z", revision, "--"]
            )
            names = diff.decode("utf-8").split("\0")[:-1]
            if not names:
                return None
            paths.update(names)
        return paths
    except (
        KeyError,
        TypeError,
        ValueError,
        OSError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"Uncertain native diff: {exc}", file=sys.stderr)
        return None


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


def standalone_pages(paths, root):
    """Find changed prose that the regular Sphinx build does not include."""
    sys.path.insert(0, str(root / ".ecosystem/scripts"))
    from ci_policy import prose

    if paths is None:
        paths = [
            path.relative_to(root).as_posix()
            for path in list(root.glob("*")) + list((root / "docs").rglob("*"))
            if path.is_file()
        ]
    return sorted(
        path
        for path in paths
        if path not in PROSE_PAGES
        and not path.startswith("docs/source/")
        and prose(path.encode("utf-8"))
        and (root / path).is_file()
    )


def linkcheck_selection(paths, docfiles, standalone=()):
    """Select actual Sphinx source files; missing diff checks every page."""
    if not paths:
        return True, []
    selected = {
        PROSE_PAGES.get(path, path)
        for path in paths
        if PROSE_PAGES.get(path, path) in docfiles
    }
    selected.update(
        f"docs/source/ci-linkcheck-{index}.rst" for index in range(len(standalone))
    )
    return bool(selected), sorted(selected)


def prepare_docs(root, paths):
    """Include standalone prose for validation, without editing existing pages."""
    for index, name in enumerate(paths):
        path = root / name
        if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"invalid standalone prose path: {name!r}")
        if any(character in name for character in "\r\n"):
            raise ValueError(f"unsupported standalone prose path: {name!r}")
        directive = "mdinclude" if path.suffix == ".md" else "include"
        wrapper = root / "docs/source" / f"ci-linkcheck-{index}.rst"
        with wrapper.open("x") as output:
            output.write(f":orphan:\n\n.. {directive}:: ../../{name}\n")


def main():
    root = Path.cwd()
    if sys.argv[1:] == ["prepare-docs"]:
        prepare_docs(root, json.loads(os.environ["STANDALONE_PROSE"]))
        return
    paths = changed_paths()
    docs_only = os.environ["DOCS_ONLY"]
    if docs_only not in ("true", "false") or (docs_only == "true" and not paths):
        raise ValueError("missing or invalid shared docs_only classification")
    platform = platform_risk(paths, docs_only == "true")
    docfiles = {
        path.relative_to(root).as_posix()
        for path in (root / "docs/source").rglob("*")
        if path.suffix in (".rst", ".md")
    }
    standalone = standalone_pages(paths, root)
    linkcheck, files = linkcheck_selection(paths, docfiles, standalone)
    with open(os.environ["GITHUB_OUTPUT"], "a") as outputs:
        outputs.write(f"platform_risk={str(platform).lower()}\n")
        outputs.write(f"linkcheck={str(linkcheck).lower()}\n")
        outputs.write(f"linkcheck_files={json.dumps(files)}\n")
        outputs.write(f"standalone_prose={json.dumps(standalone)}\n")


if __name__ == "__main__":
    main()
