#!/usr/bin/env python3
"""Select the test files a PR changed, for changed-test mode.

This is the *selector* half of run_check.sh's `--changed-tests` mode. It asks
GitHub (via `gh pr view`) which files a PR touched, keeps only the ones that
are test files under the project's test root, and prints each surviving path on
its own line. run_check.sh feeds those paths into the existing per-bucket loop
(one changed file == one bucket), so the heavy machinery — failure isolation,
the reference-tests overlay, bucket_helper.py merge, score.py — is reused as-is.

Why this is deliberately tiny (vs. test_script_verl_pytest.sh's matrix builder):
Megatron uses build_megatron.py to produce ONE unified NGC image shared by all
three labels, so there is NO need to parse workflow YAML for per-file image /
setup resolution. The only thing we need from the PR is the *list* of changed
unit-test files. Everything else (image, torchrun nproc=8, conftest injection)
is already handled by run_check.sh.

Subcommand:

  select --repo OWNER/REPO --pr N [--root PREFIX]
        Print one changed test file path per line to stdout.

Filter rules (mirrors test_script_verl_pytest.sh's changed_pytest_files):
  - path starts with --root       (default "tests/unit_tests/", Megatron's tree)
  - path ends with ".py"
  - basename starts with "test"  (so conftest.py / __init__.py / utils.py are
    excluded — they are support files, not test modules)
  - changeType != "DELETED"      (a deleted test file can't be run)

--root exists because the prefix used to be hardcoded, and a project whose
tests live anywhere else got an empty selection — which the caller reads as
"this PR changed no tests" and turns into a no-denominator skip with exit 0.
That failure is silent in both directions: nothing is measured, and nothing
reports an error. The default keeps Megatron's behaviour byte-identical; other
projects pass their [test].changed_test_root.

Intentional NON-rules for changed-test mode:
  - test_ignore from megatron.toml is NOT consulted here. If a PR changed a
    test file, we run it, even if that file appears in test_ignore. test_ignore
    is reserved for the legacy full-suite path; changed mode ignores it
    entirely. (run_check.sh likewise must not turn test_ignore into pytest
    --ignore flags in changed mode.)

Exit codes (so the caller can distinguish the three outcomes):
  0  success. stdout has the changed unit-test files, one per line. An EMPTY
     stdout with exit 0 means "no changed unit-test files" -> the caller should
     do a no-denominator skip (do NOT spin up the 8-GPU container).
  2  the `gh` query failed (non-zero return, missing/garbage JSON, gh not on
     PATH, auth/network error). This is NOT an empty set — the caller must
     treat it as a hard error and abort, never as a skip.

Pure stdlib + the `gh` CLI. (The config-loading convention used by
bucket_helper.py is intentionally not imported: this selector never needs the
toml — its whole point is to bypass toml-derived buckets/ignores.)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import PurePosixPath

# Distinct exit code for "gh query failed", so run_check.sh can tell a genuine
# empty changed-test set (exit 0, no stdout) apart from an infrastructure
# failure (exit 2) and refuse to silently skip on the latter.
EXIT_GH_FAILURE = 2


def _is_changed_unit_test(path: str, change_type: str, root: str) -> bool:
    """Apply the changed-test filter to one PR file entry.

    Mirrors the verl changed_pytest_files filter, scoped to `root` and with the
    support-file exclusions made explicit via the basename-starts-with-"test"
    rule (drops conftest.py / __init__.py / utils.py and any other non-test
    helper).
    """
    if change_type == "DELETED":
        return False
    if not path.startswith(root):
        return False
    if not path.endswith(".py"):
        return False
    name = PurePosixPath(path).name
    if not name.startswith("test"):
        return False
    return True


def _fetch_pr_files(repo: str, pr: str) -> list[dict]:
    """Return PR file entries (path + changeType) via `gh pr view ... --json files`.

    Raises RuntimeError on any failure (non-zero gh, gh missing, non-JSON,
    unexpected shape) so the caller can map it to EXIT_GH_FAILURE rather than
    confusing it with an empty changed-test set.
    """
    try:
        proc = subprocess.run(
            ["gh", "pr", "view", str(pr),
             "--repo", repo,
             "--json", "files"],
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as e:
        raise RuntimeError(f"`gh` CLI not found on PATH: {e}") from e

    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        raise RuntimeError(
            f"`gh pr view {pr} --repo {repo} --json files` failed "
            f"(exit {proc.returncode}): {stderr}"
        )

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"could not parse gh JSON output: {e}") from e

    files = data.get("files")
    if files is None:
        # gh returned JSON but without a `files` key — treat as failure rather
        # than as "PR changed zero files", which would be an unfounded skip.
        raise RuntimeError("gh JSON output missing 'files' key")
    if not isinstance(files, list):
        raise RuntimeError("gh JSON 'files' is not a list")
    return files


def cmd_select(args) -> int:
    try:
        files = _fetch_pr_files(args.repo, args.pr)
    except RuntimeError as e:
        print(f"changed_tests: error: {e}", file=sys.stderr)
        return EXIT_GH_FAILURE

    # A root without a trailing slash would make "tests" match "tests_helpers/".
    root = args.root if args.root.endswith("/") else args.root + "/"

    selected: list[str] = []
    seen: set[str] = set()
    for item in files:
        if not isinstance(item, dict):
            continue
        path = item.get("path") or ""
        change_type = item.get("changeType") or ""
        if _is_changed_unit_test(path, change_type, root) and path not in seen:
            seen.add(path)
            selected.append(path)

    # Empty stdout + exit 0 == "no changed test files" -> no-denominator
    # skip on the caller's side. Non-empty == one path per line.
    for path in selected:
        print(path)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser(
        "select",
        help="Print changed test files (one per line) for a PR",
    )
    ps.add_argument("--repo", required=True, help="GitHub repo, e.g. NVIDIA/Megatron-LM")
    ps.add_argument("--pr", required=True, help="Pull request number")
    ps.add_argument(
        "--root",
        default="tests/unit_tests/",
        help="Only keep changed files under this path prefix "
             "(default: tests/unit_tests/, i.e. Megatron's tree). Callers pass "
             "the project's [test].changed_test_root.",
    )
    ps.set_defaults(func=cmd_select)

    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
